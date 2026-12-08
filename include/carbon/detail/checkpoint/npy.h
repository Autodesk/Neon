#pragma once

/**
 * @file detail/checkpoint/npy.h
 * @brief Minimal NumPy @c .npy / @c .npz support for checkpoint payloads (port of Neon's
 *        @c mFieldCheckpoint.cpp helpers, made streaming).
 *
 * @c .npy : format 1.0 header, C order, little-endian. @c .npz : stored (uncompressed) zip
 * with ZIP64 records always present, as @c numpy.savez writes, so an entry may exceed 4 GiB.
 * Entries are streamed: the CRC and sizes are patched into the local header once an entry
 * ends, so a writer never holds a whole array in memory.
 */

#include <carbon/export.h>

#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace carbon::checkpoint_detail::npy {

/** NumPy @c descr of @p T ( @c '<f4' , @c '|u1' , ...). */
template <typename T>
[[nodiscard]] constexpr auto
descr() noexcept -> const char*;

// clang-format off
template <> [[nodiscard]] constexpr auto descr<float>()         noexcept -> const char* { return "<f4"; }
template <> [[nodiscard]] constexpr auto descr<double>()        noexcept -> const char* { return "<f8"; }
template <> [[nodiscard]] constexpr auto descr<std::int8_t>()   noexcept -> const char* { return "|i1"; }
template <> [[nodiscard]] constexpr auto descr<std::int16_t>()  noexcept -> const char* { return "<i2"; }
template <> [[nodiscard]] constexpr auto descr<std::int32_t>()  noexcept -> const char* { return "<i4"; }
template <> [[nodiscard]] constexpr auto descr<std::int64_t>()  noexcept -> const char* { return "<i8"; }
template <> [[nodiscard]] constexpr auto descr<std::uint8_t>()  noexcept -> const char* { return "|u1"; }
template <> [[nodiscard]] constexpr auto descr<std::uint16_t>() noexcept -> const char* { return "<u2"; }
template <> [[nodiscard]] constexpr auto descr<std::uint32_t>() noexcept -> const char* { return "<u4"; }
template <> [[nodiscard]] constexpr auto descr<std::uint64_t>() noexcept -> const char* { return "<u8"; }
// clang-format on

/** CRC-32 (zip polynomial) of @p n bytes at @p data , continuing from @p crc . */
[[nodiscard]] CARBON_API auto
crc32_update(std::uint32_t crc,
             const void* data,
             size_t n) noexcept -> std::uint32_t;

/** Full @c .npy preamble + dict, padded so the data starts on a 64-byte boundary. */
[[nodiscard]] CARBON_API auto
make_header(std::string_view descr,
            const std::vector<std::uint64_t>& shape) -> std::string;

struct Header {
  std::string descr;
  bool fortran_order{false};
  std::vector<std::uint64_t> shape;
  std::string raw;  ///< Every byte consumed (preamble + dict), for CRC verification.
};

/** Parse a @c .npy header at the stream position. Throws @c std::runtime_error on garbage. */
[[nodiscard]] CARBON_API auto
read_header(std::istream& in,
            const std::string& what) -> Header;

/**
 * Throw @c std::invalid_argument unless @p header is a C-order array of @p descr (byte-order
 * prefixes @c '<' , @c '|' and @c '=' all accepted on this little-endian host) and @p shape .
 */
CARBON_API void
require_array(const Header& header,
              std::string_view descr,
              const std::vector<std::uint64_t>& shape,
              const std::string& what);

/** Streaming writer for a stored @c .npz archive. */
class CARBON_API NpzWriter {
public:
  explicit NpzWriter(const std::string& path);
  ~NpzWriter();

  NpzWriter(const NpzWriter&) = delete;
  NpzWriter&
  operator=(const NpzWriter&) = delete;
  NpzWriter(NpzWriter&&) = delete;
  NpzWriter&
  operator=(NpzWriter&&) = delete;

  /** Start entry @p name (e.g. @c "level_0.npy" ). */
  void
  begin_entry(const std::string& name);

  void
  write(const void* data,
        size_t n);

  void
  end_entry();

  /** Write the central directory and close the file. */
  void
  finish();

private:
  struct Written {
    std::string name;
    std::uint32_t crc;
    std::uint64_t size;
    std::uint64_t offset;
  };

  std::string path_;
  std::ofstream out_;
  std::vector<Written> written_{};
  bool in_entry_{false};
  bool finished_{false};
  std::uint64_t entry_offset_{0};
  std::uint64_t entry_size_{0};
  std::uint32_t entry_crc_{0};
};

struct ZipEntry {
  std::uint16_t method{0};
  std::uint32_t crc{0};
  std::uint64_t size{0};
  std::uint64_t local_offset{0};
};

/** Parse the central directory of the zip at @p path (ZIP64 aware). */
[[nodiscard]] CARBON_API auto
read_zip_directory(std::ifstream& in,
                   const std::string& path) -> std::map<std::string,
                                                        ZipEntry>;

/** Byte offset of @p entry 's data (past its local header). */
[[nodiscard]] CARBON_API auto
zip_entry_data_offset(std::ifstream& in,
                      const ZipEntry& entry,
                      const std::string& path) -> std::uint64_t;

}  // namespace carbon::checkpoint_detail::npy
