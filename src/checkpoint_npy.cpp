#include <carbon/detail/checkpoint/npy.h>

#include <carbon/logging.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace carbon::checkpoint_detail::npy {

namespace {

constexpr std::uint16_t kZipVersion = 45;
constexpr std::uint16_t kDosDate = (1 << 5) | 1;  // 1980-01-01
constexpr std::uint32_t kLocalSig = 0x04034b50U;
constexpr std::uint32_t kCentralSig = 0x02014b50U;
constexpr std::uint32_t kZip64EndSig = 0x06064b50U;
constexpr std::uint32_t kZip64LocatorSig = 0x07064b50U;
constexpr std::uint32_t kEndSig = 0x06054b50U;
constexpr std::uint32_t kMax32 = 0xFFFFFFFFU;

template <typename U>
void
put_le(std::string& out,
       U value) {
  for (size_t i = 0; i < sizeof(U); ++i) {
    out.push_back(static_cast<char>((static_cast<std::uint64_t>(value) >> (8U * i)) & 0xFFU));
  }
}

template <typename U>
[[nodiscard]] auto
get_le(const char* p) -> U {
  std::uint64_t value = 0;
  for (size_t i = 0; i < sizeof(U); ++i) {
    value |= static_cast<std::uint64_t>(static_cast<unsigned char>(p[i])) << (8U * i);
  }
  return static_cast<U>(value);
}

[[nodiscard]] auto
shape_to_string(const std::vector<std::uint64_t>& shape) -> std::string {
  std::string s = "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    s += (i > 0U ? ", " : "") + std::to_string(shape[i]);
  }
  return s + ")";
}

[[nodiscard]] auto
parse_dict(const std::string& dict,
           const std::string& what) -> Header {
  Header h;
  const size_t descr_key = dict.find("'descr'");
  if (descr_key == std::string::npos) {
    log::throw_with_log<std::runtime_error>("checkpoint: {} npy header has no 'descr'", what);
  }
  const size_t descr_open = dict.find('\'', dict.find(':', descr_key) + 1);
  const size_t descr_close =
      descr_open == std::string::npos ? std::string::npos : dict.find('\'', descr_open + 1);
  if (descr_close == std::string::npos) {
    log::throw_with_log<std::runtime_error>("checkpoint: {} npy header has a malformed 'descr'",
                                            what);
  }
  h.descr = dict.substr(descr_open + 1, descr_close - descr_open - 1);

  const size_t fortran_key = dict.find("'fortran_order'");
  if (fortran_key == std::string::npos) {
    log::throw_with_log<std::runtime_error>("checkpoint: {} npy header has no 'fortran_order'",
                                            what);
  }
  size_t fortran_value = dict.find(':', fortran_key) + 1;
  while (fortran_value < dict.size() && dict[fortran_value] == ' ') {
    ++fortran_value;
  }
  h.fortran_order = dict.compare(fortran_value, 4, "True") == 0;

  const size_t shape_key = dict.find("'shape'");
  const size_t shape_open =
      shape_key == std::string::npos ? std::string::npos : dict.find('(', shape_key);
  const size_t shape_close =
      shape_open == std::string::npos ? std::string::npos : dict.find(')', shape_open);
  if (shape_close == std::string::npos) {
    log::throw_with_log<std::runtime_error>("checkpoint: {} npy header has a malformed 'shape'",
                                            what);
  }
  const std::string dims = dict.substr(shape_open + 1, shape_close - shape_open - 1);
  size_t start = 0;
  while (start < dims.size()) {
    size_t end = dims.find(',', start);
    if (end == std::string::npos) {
      end = dims.size();
    }
    const std::string token = dims.substr(start, end - start);
    if (token.find_first_not_of(' ') != std::string::npos) {
      h.shape.push_back(std::strtoull(token.c_str(), nullptr, 10));
    }
    start = end + 1;
  }
  return h;
}

}  // namespace

auto
crc32_update(std::uint32_t crc,
             const void* data,
             size_t n) noexcept -> std::uint32_t {
  static const std::array<std::uint32_t, 256> table = [] {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256U; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1U) != 0U ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
      }
      t[i] = c;
    }
    return t;
  }();
  const auto* p = static_cast<const unsigned char*>(data);
  crc = ~crc;
  for (size_t i = 0; i < n; ++i) {
    crc = table[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8U);
  }
  return ~crc;
}

auto
make_header(std::string_view descr,
            const std::vector<std::uint64_t>& shape) -> std::string {
  std::string dict = "{'descr': '" + std::string(descr) + "', 'fortran_order': False, 'shape': (";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0U) {
      dict += ", ";
    }
    dict += std::to_string(shape[i]);
  }
  if (shape.size() == 1U) {
    dict += ",";
  }
  dict += "), }";
  const size_t unpadded = 10U + dict.size() + 1U;
  dict.append((64U - unpadded % 64U) % 64U, ' ');
  dict.push_back('\n');

  std::string header;
  header.push_back(static_cast<char>(0x93));
  header += "NUMPY";
  header.push_back(1);
  header.push_back(0);
  put_le<std::uint16_t>(header, static_cast<std::uint16_t>(dict.size()));
  return header + dict;
}

auto
read_header(std::istream& in,
            const std::string& what) -> Header {
  char preamble[12] = {};
  in.read(preamble, 10);
  if (!in || static_cast<unsigned char>(preamble[0]) != 0x93U ||
      std::memcmp(preamble + 1, "NUMPY", 5) != 0) {
    log::throw_with_log<std::runtime_error>("checkpoint: {} is not a .npy array", what);
  }
  const int major = static_cast<unsigned char>(preamble[6]);
  size_t preamble_size = 10;
  std::uint64_t dict_size = 0;
  if (major == 1) {
    dict_size = get_le<std::uint16_t>(preamble + 8);
  } else if (major == 2 || major == 3) {
    in.read(preamble + 10, 2);
    preamble_size = 12;
    dict_size = get_le<std::uint32_t>(preamble + 8);
  } else {
    log::throw_with_log<std::runtime_error>("checkpoint: {} uses unsupported .npy version {}", what,
                                            major);
  }
  if (dict_size > (1U << 24U)) {
    log::throw_with_log<std::runtime_error>("checkpoint: {} has an implausible .npy header", what);
  }
  std::string dict(dict_size, '\0');
  in.read(dict.data(), static_cast<std::streamsize>(dict_size));
  if (!in) {
    log::throw_with_log<std::runtime_error>("checkpoint: {} has a truncated .npy header", what);
  }
  Header h = parse_dict(dict, what);
  h.raw.assign(preamble, preamble_size);
  h.raw += dict;
  return h;
}

void
require_array(const Header& header,
              std::string_view descr,
              const std::vector<std::uint64_t>& shape,
              const std::string& what) {
  const std::string& found = header.descr;
  const bool little_or_native = !found.empty() && found[0] != '>';
  const bool same_type = found.size() == descr.size() && !descr.empty() &&
                         found.compare(1, std::string::npos, descr.substr(1)) == 0;
  if (!little_or_native || !same_type) {
    log::throw_with_log<std::invalid_argument>("checkpoint: {} has dtype '{}', expected '{}'", what,
                                               found, descr);
  }
  if (header.fortran_order) {
    log::throw_with_log<std::invalid_argument>(
        "checkpoint: {} is Fortran-ordered; save it in C order", what);
  }
  if (header.shape != shape) {
    log::throw_with_log<std::invalid_argument>("checkpoint: {} has shape {}, expected {}", what,
                                               shape_to_string(header.shape),
                                               shape_to_string(shape));
  }
}

NpzWriter::NpzWriter(const std::string& path)
    : path_(path),
      out_(path,
           std::ios::binary | std::ios::trunc) {
  if (!out_) {
    log::throw_with_log<std::runtime_error>("checkpoint: failed to open '{}' for writing", path);
  }
}

NpzWriter::~NpzWriter() {
  if (!finished_) {
    CARBON_LOG_WARN("checkpoint: npz '{}' closed without finish(); the archive is incomplete",
                    path_);
  }
}

void
NpzWriter::begin_entry(const std::string& name) {
  if (in_entry_ || finished_) {
    log::throw_with_log<std::logic_error>("checkpoint: npz '{}' entry '{}' started out of order",
                                          path_, name);
  }
  entry_offset_ = static_cast<std::uint64_t>(out_.tellp());
  entry_size_ = 0;
  entry_crc_ = 0;
  // CRC and the ZIP64 sizes are placeholders here; end_entry patches them in place.
  std::string local;
  put_le<std::uint32_t>(local, kLocalSig);
  put_le<std::uint16_t>(local, kZipVersion);
  put_le<std::uint16_t>(local, 0);
  put_le<std::uint16_t>(local, 0);
  put_le<std::uint16_t>(local, 0);
  put_le<std::uint16_t>(local, kDosDate);
  put_le<std::uint32_t>(local, 0);
  put_le<std::uint32_t>(local, kMax32);
  put_le<std::uint32_t>(local, kMax32);
  put_le<std::uint16_t>(local, static_cast<std::uint16_t>(name.size()));
  put_le<std::uint16_t>(local, 20);
  local += name;
  put_le<std::uint16_t>(local, 0x0001);
  put_le<std::uint16_t>(local, 16);
  put_le<std::uint64_t>(local, 0);
  put_le<std::uint64_t>(local, 0);
  out_.write(local.data(), static_cast<std::streamsize>(local.size()));
  written_.push_back({name, 0, 0, entry_offset_});
  in_entry_ = true;
}

void
NpzWriter::write(const void* data,
                 size_t n) {
  out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
  entry_crc_ = crc32_update(entry_crc_, data, n);
  entry_size_ += n;
}

void
NpzWriter::end_entry() {
  if (!in_entry_) {
    log::throw_with_log<std::logic_error>("checkpoint: npz '{}' end_entry without begin", path_);
  }
  Written& w = written_.back();
  w.crc = entry_crc_;
  w.size = entry_size_;
  const auto end = out_.tellp();
  std::string crc;
  put_le<std::uint32_t>(crc, entry_crc_);
  out_.seekp(static_cast<std::streamoff>(entry_offset_ + 14U));
  out_.write(crc.data(), static_cast<std::streamsize>(crc.size()));
  std::string sizes;
  put_le<std::uint64_t>(sizes, entry_size_);
  put_le<std::uint64_t>(sizes, entry_size_);
  out_.seekp(static_cast<std::streamoff>(entry_offset_ + 30U + w.name.size() + 4U));
  out_.write(sizes.data(), static_cast<std::streamsize>(sizes.size()));
  out_.seekp(end);
  in_entry_ = false;
}

void
NpzWriter::finish() {
  if (in_entry_) {
    end_entry();
  }
  const auto central_offset = static_cast<std::uint64_t>(out_.tellp());
  std::string central;
  for (const auto& w : written_) {
    put_le<std::uint32_t>(central, kCentralSig);
    put_le<std::uint16_t>(central, kZipVersion);
    put_le<std::uint16_t>(central, kZipVersion);
    put_le<std::uint16_t>(central, 0);
    put_le<std::uint16_t>(central, 0);
    put_le<std::uint16_t>(central, 0);
    put_le<std::uint16_t>(central, kDosDate);
    put_le<std::uint32_t>(central, w.crc);
    put_le<std::uint32_t>(central, kMax32);
    put_le<std::uint32_t>(central, kMax32);
    put_le<std::uint16_t>(central, static_cast<std::uint16_t>(w.name.size()));
    put_le<std::uint16_t>(central, 28);
    put_le<std::uint16_t>(central, 0);
    put_le<std::uint16_t>(central, 0);
    put_le<std::uint16_t>(central, 0);
    put_le<std::uint32_t>(central, 0);
    put_le<std::uint32_t>(central, kMax32);
    central += w.name;
    put_le<std::uint16_t>(central, 0x0001);
    put_le<std::uint16_t>(central, 24);
    put_le<std::uint64_t>(central, w.size);
    put_le<std::uint64_t>(central, w.size);
    put_le<std::uint64_t>(central, w.offset);
  }
  const std::uint64_t zip64_end_offset = central_offset + central.size();

  std::string end;
  put_le<std::uint32_t>(end, kZip64EndSig);
  put_le<std::uint64_t>(end, 44);
  put_le<std::uint16_t>(end, kZipVersion);
  put_le<std::uint16_t>(end, kZipVersion);
  put_le<std::uint32_t>(end, 0);
  put_le<std::uint32_t>(end, 0);
  put_le<std::uint64_t>(end, written_.size());
  put_le<std::uint64_t>(end, written_.size());
  put_le<std::uint64_t>(end, central.size());
  put_le<std::uint64_t>(end, central_offset);

  put_le<std::uint32_t>(end, kZip64LocatorSig);
  put_le<std::uint32_t>(end, 0);
  put_le<std::uint64_t>(end, zip64_end_offset);
  put_le<std::uint32_t>(end, 1);

  put_le<std::uint32_t>(end, kEndSig);
  put_le<std::uint16_t>(end, 0);
  put_le<std::uint16_t>(end, 0);
  put_le<std::uint16_t>(end, static_cast<std::uint16_t>(written_.size()));
  put_le<std::uint16_t>(end, static_cast<std::uint16_t>(written_.size()));
  put_le<std::uint32_t>(end, kMax32);
  put_le<std::uint32_t>(end, kMax32);
  put_le<std::uint16_t>(end, 0);

  out_.write(central.data(), static_cast<std::streamsize>(central.size()));
  out_.write(end.data(), static_cast<std::streamsize>(end.size()));
  out_.flush();
  finished_ = true;
  if (!out_.good()) {
    log::throw_with_log<std::runtime_error>("checkpoint: write to '{}' failed", path_);
  }
  out_.close();
}

auto
read_zip_directory(std::ifstream& in,
                   const std::string& path) -> std::map<std::string,
                                                        ZipEntry> {
  in.seekg(0, std::ios::end);
  const auto file_size = static_cast<std::uint64_t>(in.tellg());
  const std::uint64_t tail_size = std::min<std::uint64_t>(file_size, 22U + 65535U);
  std::string tail(tail_size, '\0');
  in.seekg(static_cast<std::streamoff>(file_size - tail_size), std::ios::beg);
  in.read(tail.data(), static_cast<std::streamsize>(tail_size));

  int64_t eocd = -1;
  for (int64_t i = static_cast<int64_t>(tail_size) - 22; i >= 0; --i) {
    if (get_le<std::uint32_t>(tail.data() + i) == kEndSig) {
      eocd = i;
      break;
    }
  }
  if (!in || eocd < 0) {
    log::throw_with_log<std::runtime_error>("checkpoint: '{}' is not a zip/npz archive", path);
  }
  const std::uint64_t eocd_offset = file_size - tail_size + static_cast<std::uint64_t>(eocd);
  std::uint64_t num_entries = get_le<std::uint16_t>(tail.data() + eocd + 10);
  std::uint64_t central_size = get_le<std::uint32_t>(tail.data() + eocd + 12);
  std::uint64_t central_offset = get_le<std::uint32_t>(tail.data() + eocd + 16);

  if (num_entries == 0xFFFFU || central_size == kMax32 || central_offset == kMax32) {
    char locator[20];
    in.seekg(static_cast<std::streamoff>(eocd_offset - 20U), std::ios::beg);
    in.read(locator, 20);
    if (!in || get_le<std::uint32_t>(locator) != kZip64LocatorSig) {
      log::throw_with_log<std::runtime_error>(
          "checkpoint: '{}' has no ZIP64 end-of-directory locator", path);
    }
    char record[56];
    in.seekg(static_cast<std::streamoff>(get_le<std::uint64_t>(locator + 8)), std::ios::beg);
    in.read(record, 56);
    if (!in || get_le<std::uint32_t>(record) != kZip64EndSig) {
      log::throw_with_log<std::runtime_error>(
          "checkpoint: '{}' has a corrupt ZIP64 end-of-directory record", path);
    }
    num_entries = get_le<std::uint64_t>(record + 32);
    central_size = get_le<std::uint64_t>(record + 40);
    central_offset = get_le<std::uint64_t>(record + 48);
  }
  if (central_offset + central_size > file_size) {
    log::throw_with_log<std::runtime_error>("checkpoint: '{}' has a truncated central directory",
                                            path);
  }

  std::string central(central_size, '\0');
  in.seekg(static_cast<std::streamoff>(central_offset), std::ios::beg);
  in.read(central.data(), static_cast<std::streamsize>(central_size));
  if (!in) {
    log::throw_with_log<std::runtime_error>("checkpoint: '{}' has a truncated central directory",
                                            path);
  }

  std::map<std::string, ZipEntry> entries;
  size_t p = 0;
  for (std::uint64_t n = 0; n < num_entries; ++n) {
    if (p + 46U > central.size() || get_le<std::uint32_t>(central.data() + p) != kCentralSig) {
      log::throw_with_log<std::runtime_error>("checkpoint: '{}' has a corrupt central directory",
                                              path);
    }
    const char* h = central.data() + p;
    ZipEntry e;
    e.method = get_le<std::uint16_t>(h + 10);
    e.crc = get_le<std::uint32_t>(h + 16);
    std::uint64_t compressed = get_le<std::uint32_t>(h + 20);
    e.size = get_le<std::uint32_t>(h + 24);
    const auto name_length = get_le<std::uint16_t>(h + 28);
    const auto extra_length = get_le<std::uint16_t>(h + 30);
    const auto comment_length = get_le<std::uint16_t>(h + 32);
    e.local_offset = get_le<std::uint32_t>(h + 42);
    if (p + 46U + name_length + extra_length + comment_length > central.size()) {
      log::throw_with_log<std::runtime_error>("checkpoint: '{}' has a corrupt central directory",
                                              path);
    }
    const std::string name(h + 46, name_length);

    const char* extra = h + 46 + name_length;
    for (size_t x = 0; x + 4U <= static_cast<size_t>(extra_length);) {
      const auto id = get_le<std::uint16_t>(extra + x);
      const auto size = get_le<std::uint16_t>(extra + x + 2);
      if (id == 0x0001U) {
        const char* q = extra + x + 4;
        const char* q_end = q + size;
        if (e.size == kMax32 && q + 8 <= q_end) {
          e.size = get_le<std::uint64_t>(q);
          q += 8;
        }
        if (compressed == kMax32 && q + 8 <= q_end) {
          compressed = get_le<std::uint64_t>(q);
          q += 8;
        }
        if (e.local_offset == kMax32 && q + 8 <= q_end) {
          e.local_offset = get_le<std::uint64_t>(q);
        }
      }
      x += 4U + size;
    }
    if (e.method == 0U && compressed != e.size) {
      log::throw_with_log<std::runtime_error>(
          "checkpoint: '{}' entry '{}' is stored but its sizes disagree", path, name);
    }
    entries[name] = e;
    p += 46U + name_length + extra_length + comment_length;
  }
  return entries;
}

auto
zip_entry_data_offset(std::ifstream& in,
                      const ZipEntry& entry,
                      const std::string& path) -> std::uint64_t {
  char local[30];
  in.seekg(static_cast<std::streamoff>(entry.local_offset), std::ios::beg);
  in.read(local, 30);
  if (!in || get_le<std::uint32_t>(local) != kLocalSig) {
    log::throw_with_log<std::runtime_error>("checkpoint: '{}' has a corrupt local zip header",
                                            path);
  }
  return entry.local_offset + 30U + get_le<std::uint16_t>(local + 26) +
         get_le<std::uint16_t>(local + 28);
}

}  // namespace carbon::checkpoint_detail::npy
