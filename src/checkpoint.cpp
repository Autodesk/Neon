#include <carbon/detail/checkpoint/core.h>

#include <carbon/distributed.h>
#include <carbon/logging.h>
#include <carbon/system.h>

#include <rapidjson/document.h>
#include <rapidjson/error/en.h>
#include <rapidjson/prettywriter.h>
#include <rapidjson/stringbuffer.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace carbon {

namespace checkpoint_detail {

namespace {

namespace fs = std::filesystem;

constexpr char kTopologyMagic[8] = {'C', 'A', 'R', 'B', 'T', 'O', 'P', 'O'};
constexpr std::uint32_t kTopologyVersion = 1U;
constexpr std::uint32_t kTopologyEndianness = 0x12345678U;

/**
 * Flush @p path 's contents (or, for @p is_directory, its directory entries) to stable storage.
 *
 * Best-effort and deliberately non-throwing: this hardens the commit against power loss, and a
 * platform or filesystem that cannot honour it should not fail an otherwise complete
 * checkpoint. The C++ standard library has no fsync equivalent, so this is POSIX-only; on other
 * platforms the rename still gives atomicity, just not durability.
 */
void
fsync_path(const fs::path& path,
           bool is_directory) {
#if defined(__unix__) || defined(__APPLE__)
  const int flags = is_directory ? O_RDONLY | O_DIRECTORY : O_RDONLY;
  const int fd = ::open(path.c_str(), flags);
  if (fd < 0) {
    CARBON_LOG_DEBUG("checkpoint: fsync skipped, could not open '{}'", path.string());
    return;
  }
  if (::fsync(fd) != 0) {
    CARBON_LOG_DEBUG("checkpoint: fsync('{}') failed", path.string());
  }
  ::close(fd);
#else
  (void)path;
  (void)is_directory;
#endif
}

/**
 * Read the full contents of a file as a string. Used for manifest.json (small,
 * always fits in memory). Throws std::runtime_error on open failure.
 */
[[nodiscard]] auto
slurp_file(const fs::path& path) -> std::string {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    log::throw_with_log<std::runtime_error>("checkpoint: failed to open '{}' for reading",
                                            path.string());
  }
  std::ostringstream oss;
  oss << in.rdbuf();
  return oss.str();
}

void
require_safe_manifest_file(std::string_view file,
                           const char* what) {
  // The writer derives these from names already vetted by require_safe_field_name, but the
  // reader takes them from JSON on disk, and field_shard_path feeds them straight to
  // fs::path::operator/ — which *replaces* the directory outright when the right-hand side is
  // absolute. So an edited or corrupt manifest could otherwise redirect the reader to any path
  // on the host and load it into a field buffer. Vet them on the way in with the same rules the
  // writer applies to names.
  const auto reject = [&](const char* why) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint::read_manifest: {} '{}' {}; the manifest must reference plain shard "
        "filenames within the checkpoint directory",
        what, std::string(file), why);
  };
  if (file.empty()) {
    reject("is empty");
  }
  if (file.find('/') != std::string_view::npos || file.find('\\') != std::string_view::npos) {
    reject("contains a path separator");
  }
  if (file == "." || file == "..") {
    reject("is a directory reference");
  }
  if (fs::path(std::string(file)).is_absolute()) {
    reject("is an absolute path");
  }
}

[[nodiscard]] auto
require_string(const rapidjson::Value& v,
               const char* field_name,
               const char* what) -> std::string {
  if (!v.HasMember(field_name) || !v[field_name].IsString()) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint::read_manifest: {} missing or wrong type for '{}'", what, field_name);
  }
  return std::string(v[field_name].GetString(), v[field_name].GetStringLength());
}

[[nodiscard]] auto
require_int(const rapidjson::Value& v,
            const char* field_name,
            const char* what) -> int64_t {
  if (!v.HasMember(field_name) || !v[field_name].IsInt64()) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint::read_manifest: {} missing or wrong type for '{}'", what, field_name);
  }
  return v[field_name].GetInt64();
}

template <typename Dst,
          size_t N>
void
read_int_array(const rapidjson::Value& v,
               const char* field_name,
               Dst (&dst)[N],
               const char* what) {
  if (!v.HasMember(field_name) || !v[field_name].IsArray() || v[field_name].Size() != N) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint::read_manifest: {} missing '{}' (array of {})", what, field_name, N);
  }
  for (rapidjson::SizeType i = 0; i < N; ++i) {
    const auto& e = v[field_name][i];
    if (!e.IsInt64()) {
      log::throw_with_log<std::runtime_error>(
          "checkpoint::read_manifest: {} '{}'[{}] is not an integer", what, field_name,
          static_cast<int>(i));
    }
    dst[i] = static_cast<Dst>(e.GetInt64());
  }
}

template <typename T>
void
put_raw(std::ostream& out,
        const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
void
get_raw(std::istream& in,
        T& value) {
  in.read(reinterpret_cast<char*>(&value), sizeof(T));
}

[[nodiscard]] auto
grid_kind_from_name(std::string_view name) -> GridKind {
  for (const GridKind k :
       {GridKind::Dense, GridKind::DenseDisg, GridKind::Block, GridKind::Mgrid}) {
    if (name == grid_kind_name(k)) {
      return k;
    }
  }
  log::throw_with_log<std::runtime_error>("checkpoint::read_manifest: unknown grid kind '{}'",
                                          name);
}

[[nodiscard]] auto
is_brick_kind(GridKind kind) noexcept -> bool {
  return kind == GridKind::Block || kind == GridKind::Mgrid;
}

[[nodiscard]] auto
same_grid_identity(const GridInfo& a,
                   const GridInfo& b) noexcept -> bool {
  return a.kind == b.kind && std::equal(a.extent, a.extent + 3, b.extent) && a.depth == b.depth &&
         a.ref_factor == b.ref_factor && std::equal(a.brick, a.brick + 3, b.brick) &&
         std::equal(a.user_block, a.user_block + 3, b.user_block);
}

}  // namespace

auto
grid_kind_name(GridKind kind) noexcept -> const char* {
  switch (kind) {
    case GridKind::Dense:
      return "dense";
    case GridKind::DenseDisg:
      return "dense_disg";
    case GridKind::Block:
      return "block";
    case GridKind::Mgrid:
      return "mgrid";
  }
  return "unknown";
}

auto
format_name(CheckpointFormat format) noexcept -> const char* {
  switch (format) {
    case CheckpointFormat::Bin:
      return "bin";
    case CheckpointFormat::Npy:
      return "npy";
    case CheckpointFormat::Npz:
      return "npz";
  }
  return "unknown";
}

auto
format_from_name(std::string_view name) -> CheckpointFormat {
  for (const CheckpointFormat f :
       {CheckpointFormat::Bin, CheckpointFormat::Npy, CheckpointFormat::Npz}) {
    if (name == format_name(f)) {
      return f;
    }
  }
  log::throw_with_log<std::invalid_argument>(
      "checkpoint: unknown format '{}' (expected 'bin', 'npy' or 'npz')", name);
}

void
sort_topology(Topology& topology) {
  const size_t words = topology.word_count;
  for (auto& level : topology.levels) {
    const size_t n = level.brick_count();
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0});
    const auto key = [&](size_t i) {
      return std::make_tuple(level.origins[3 * i + 2], level.origins[3 * i + 1],
                             level.origins[3 * i]);
    };
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return key(a) < key(b);
    });
    TopologyLevel sorted;
    sorted.origins.reserve(level.origins.size());
    sorted.masks.reserve(level.masks.size());
    for (const size_t i : order) {
      sorted.origins.insert(sorted.origins.end(), level.origins.begin() + 3 * i,
                            level.origins.begin() + 3 * i + 3);
      sorted.masks.insert(sorted.masks.end(), level.masks.begin() + words * i,
                          level.masks.begin() + words * (i + 1));
    }
    level = std::move(sorted);
  }
}

auto
topology_id(const Topology& topology) -> std::uint64_t {
  std::uint64_t hash = 14695981039346656037ULL;
  const auto mix = [&hash](const void* data, size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) {
      hash ^= static_cast<std::uint64_t>(p[i]);
      hash *= 1099511628211ULL;
    }
  };
  const GridInfo& g = topology.grid;
  const auto kind = static_cast<std::int32_t>(g.kind);
  mix(&kind, sizeof(kind));
  mix(g.extent, sizeof(g.extent));
  mix(&g.depth, sizeof(g.depth));
  mix(&g.ref_factor, sizeof(g.ref_factor));
  mix(g.brick, sizeof(g.brick));
  mix(g.user_block, sizeof(g.user_block));
  for (const auto& level : topology.levels) {
    const std::uint64_t n = level.brick_count();
    mix(&n, sizeof(n));
    mix(level.origins.data(), level.origins.size() * sizeof(std::int32_t));
    mix(level.masks.data(), level.masks.size() * sizeof(std::uint32_t));
  }
  return hash;
}

void
write_topology_file(const std::string& path,
                    const Topology& topology) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    log::throw_with_log<std::runtime_error>("checkpoint: failed to open '{}' for writing", path);
  }
  const GridInfo& g = topology.grid;
  out.write(kTopologyMagic, sizeof(kTopologyMagic));
  put_raw(out, kTopologyVersion);
  put_raw(out, kTopologyEndianness);
  put_raw(out, static_cast<std::int32_t>(g.kind));
  put_raw(out, static_cast<std::int32_t>(g.depth));
  put_raw(out, static_cast<std::int32_t>(g.ref_factor));
  put_raw(out, topology.word_count);
  for (int i = 0; i < 3; ++i) {
    put_raw(out, g.extent[i]);
  }
  for (int i = 0; i < 3; ++i) {
    put_raw(out, static_cast<std::int32_t>(g.brick[i]));
  }
  for (int i = 0; i < 3; ++i) {
    put_raw(out, static_cast<std::int32_t>(g.user_block[i]));
  }
  put_raw(out, static_cast<std::uint32_t>(topology.levels.size()));
  for (const auto& level : topology.levels) {
    put_raw(out, static_cast<std::uint64_t>(level.brick_count()));
    out.write(reinterpret_cast<const char*>(level.origins.data()),
              static_cast<std::streamsize>(level.origins.size() * sizeof(std::int32_t)));
    out.write(reinterpret_cast<const char*>(level.masks.data()),
              static_cast<std::streamsize>(level.masks.size() * sizeof(std::uint32_t)));
  }
  out.flush();
  if (!out.good()) {
    log::throw_with_log<std::runtime_error>("checkpoint: write to '{}' failed", path);
  }
}

auto
read_topology_file(const std::string& path) -> Topology {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    log::throw_with_log<std::runtime_error>("checkpoint: failed to open topology '{}'", path);
  }
  in.seekg(0, std::ios::end);
  const auto file_size = static_cast<std::uint64_t>(in.tellg());
  in.seekg(0, std::ios::beg);

  char magic[8] = {};
  in.read(magic, sizeof(magic));
  std::uint32_t version = 0;
  std::uint32_t endianness = 0;
  get_raw(in, version);
  get_raw(in, endianness);
  if (!in || std::memcmp(magic, kTopologyMagic, sizeof(magic)) != 0) {
    log::throw_with_log<std::runtime_error>("checkpoint: '{}' is not a carbon topology file", path);
  }
  if (version != kTopologyVersion || endianness != kTopologyEndianness) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint: topology '{}' has version {} / endianness 0x{:x}; this build reads version "
        "{} written on a host of the same byte order",
        path, version, endianness, kTopologyVersion);
  }

  Topology t;
  std::int32_t kind = 0;
  std::int32_t depth = 0;
  std::int32_t ref = 0;
  get_raw(in, kind);
  get_raw(in, depth);
  get_raw(in, ref);
  get_raw(in, t.word_count);
  for (int i = 0; i < 3; ++i) {
    get_raw(in, t.grid.extent[i]);
  }
  for (int i = 0; i < 3; ++i) {
    std::int32_t v = 0;
    get_raw(in, v);
    t.grid.brick[i] = v;
  }
  for (int i = 0; i < 3; ++i) {
    std::int32_t v = 0;
    get_raw(in, v);
    t.grid.user_block[i] = v;
  }
  std::uint32_t n_levels = 0;
  get_raw(in, n_levels);
  if (!in || kind < 0 || kind > static_cast<std::int32_t>(GridKind::Mgrid) || depth < 1 ||
      n_levels != static_cast<std::uint32_t>(depth) || t.word_count == 0U ||
      t.word_count > 1U << 16U) {
    log::throw_with_log<std::runtime_error>("checkpoint: topology '{}' has a corrupt header", path);
  }
  t.grid.kind = static_cast<GridKind>(kind);
  t.grid.depth = depth;
  t.grid.ref_factor = ref;

  const std::uint64_t brick_bytes =
      3U * sizeof(std::int32_t) + static_cast<std::uint64_t>(t.word_count) * sizeof(std::uint32_t);
  t.levels.resize(n_levels);
  for (auto& level : t.levels) {
    std::uint64_t n = 0;
    get_raw(in, n);
    const auto pos = static_cast<std::uint64_t>(in.tellg());
    if (!in || n > (file_size - pos) / brick_bytes) {
      log::throw_with_log<std::runtime_error>("checkpoint: topology '{}' is truncated", path);
    }
    level.origins.resize(3U * n);
    level.masks.resize(static_cast<size_t>(t.word_count) * n);
    in.read(reinterpret_cast<char*>(level.origins.data()),
            static_cast<std::streamsize>(level.origins.size() * sizeof(std::int32_t)));
    in.read(reinterpret_cast<char*>(level.masks.data()),
            static_cast<std::streamsize>(level.masks.size() * sizeof(std::uint32_t)));
    if (!in) {
      log::throw_with_log<std::runtime_error>("checkpoint: topology '{}' is truncated", path);
    }
  }
  return t;
}

auto
read_global_topology(std::string_view dir,
                     const Manifest& manifest) -> Topology {
  const auto& file = manifest.grid.topology_file;
  if (file.empty()) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint: manifest in '{}' records no topology file (grid kind '{}')", std::string(dir),
        grid_kind_name(manifest.grid.kind));
  }
  const fs::path base = fs::path(std::string(dir)) / file;
  if (manifest.world_size <= 1) {
    return read_topology_file(base.string());
  }
  Topology merged;
  for (int r = 0; r < manifest.world_size; ++r) {
    Topology shard = read_topology_file(base.string() + ".rank" + std::to_string(r));
    if (r == 0) {
      merged = std::move(shard);
      continue;
    }
    if (!same_grid_identity(shard.grid, merged.grid) || shard.word_count != merged.word_count) {
      log::throw_with_log<std::runtime_error>(
          "checkpoint: topology shard {} in '{}' describes a different grid than shard 0", r,
          std::string(dir));
    }
    for (size_t l = 0; l < merged.levels.size(); ++l) {
      auto& dst = merged.levels[l];
      auto& src = shard.levels[l];
      dst.origins.insert(dst.origins.end(), src.origins.begin(), src.origins.end());
      dst.masks.insert(dst.masks.end(), src.masks.begin(), src.masks.end());
    }
  }
  sort_topology(merged);
  return merged;
}

BrickLattice::BrickLattice(const Topology& topology)
    : word_count_(topology.word_count) {
  const GridInfo& g = topology.grid;
  std::copy(g.brick, g.brick + 3, brick_);
  if (brick_[0] <= 0 || brick_[1] <= 0 || brick_[2] <= 0) {
    log::throw_with_log<std::runtime_error>("checkpoint: topology has a non-positive brick size");
  }
  int64_t spacing = 1;
  levels_.resize(topology.levels.size());
  for (size_t l = 0; l < topology.levels.size(); ++l) {
    Level& dst = levels_[l];
    const TopologyLevel& src = topology.levels[l];
    for (int a = 0; a < 3; ++a) {
      dst.extent[a] = (g.extent[a] + spacing - 1) / spacing;
      dst.candidates[a] = (dst.extent[a] + brick_[a] - 1) / brick_[a];
    }
    dst.slot.assign(static_cast<size_t>(dst.candidates[0] * dst.candidates[1] * dst.candidates[2]),
                    -1);
    for (size_t b = 0; b < src.brick_count(); ++b) {
      const int32_t* o = src.origins.data() + 3 * b;
      int64_t c[3];
      for (int a = 0; a < 3; ++a) {
        if (o[a] < 0 || o[a] % brick_[a] != 0 || o[a] / brick_[a] >= dst.candidates[a]) {
          log::throw_with_log<std::runtime_error>(
              "checkpoint: topology level {} brick origin ({}, {}, {}) is off the brick lattice", l,
              o[0], o[1], o[2]);
        }
        c[a] = o[a] / brick_[a];
      }
      dst.slot[static_cast<size_t>((c[2] * dst.candidates[1] + c[1]) * dst.candidates[0] + c[0])] =
          static_cast<std::int32_t>(b);
    }
    dst.masks = src.masks;
    spacing *= std::max(g.ref_factor, 1);
  }
}

auto
BrickLattice::is_active(int level,
                        int64_t x,
                        int64_t y,
                        int64_t z) const noexcept -> bool {
  if (level < 0 || static_cast<size_t>(level) >= levels_.size()) {
    return false;
  }
  const Level& lv = levels_[static_cast<size_t>(level)];
  if (x < 0 || y < 0 || z < 0 || x >= lv.extent[0] || y >= lv.extent[1] || z >= lv.extent[2]) {
    return false;
  }
  const int64_t bx = x / brick_[0];
  const int64_t by = y / brick_[1];
  const int64_t bz = z / brick_[2];
  const std::int32_t s =
      lv.slot[static_cast<size_t>((bz * lv.candidates[1] + by) * lv.candidates[0] + bx)];
  if (s < 0) {
    return false;
  }
  const auto pitch = static_cast<std::uint32_t>(
      (x - bx * brick_[0]) + brick_[0] * ((y - by * brick_[1]) + brick_[1] * (z - bz * brick_[2])));
  const std::uint32_t word = lv.masks[static_cast<size_t>(s) * word_count_ + pitch / 32U];
  return ((word >> (pitch % 32U)) & 1U) != 0U;
}

auto
load_rebuild_spec(std::string_view dir,
                  const System& system,
                  GridKind kind,
                  const int (&brick)[3],
                  const int (&user_block)[3]) -> RebuildSpec {
  RebuildSpec spec;
  spec.manifest = read_manifest(dir);
  const Manifest& m = spec.manifest;
  if (!m.has_grid || m.grid.kind != kind) {
    log::throw_with_log<std::invalid_argument>("checkpoint: '{}' holds a '{}' grid, not a '{}'",
                                               std::string(dir), grid_kind_name(m.grid.kind),
                                               grid_kind_name(kind));
  }
  GridInfo expected = m.grid;
  std::copy(brick, brick + 3, expected.brick);
  std::copy(user_block, user_block + 3, expected.user_block);
  validate_manifest(m, expected, system);
  const Topology topology = read_global_topology(dir, m);
  if (topology_id(topology) != m.grid.topology_id) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint: topology in '{}' hashes to {} but the manifest records {}; the topology "
        "files are corrupt or from another checkpoint",
        std::string(dir), topology_id(topology), m.grid.topology_id);
  }
  if (!same_grid_identity(topology.grid, m.grid)) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint: topology header in '{}' disagrees with the manifest's grid", std::string(dir));
  }
  spec.lattice = std::make_shared<const BrickLattice>(topology);
  return spec;
}

auto
world_rank(const System& system) -> int {
#ifdef CARBON_HAVE_MPI_NCCL
  if (const auto* d = system.distributed(); d != nullptr) {
    return d->world_rank();
  }
#else
  (void)system;
#endif
  return 0;
}

auto
world_size(const System& system) -> int {
#ifdef CARBON_HAVE_MPI_NCCL
  if (const auto* d = system.distributed(); d != nullptr) {
    return d->world_size();
  }
#else
  (void)system;
#endif
  return 1;
}

void
barrier(const System& system) {
#ifdef CARBON_HAVE_MPI_NCCL
  if (const auto* d = system.distributed(); d != nullptr) {
    d->barrier();
  }
#else
  (void)system;
#endif
}

auto
field_shard_path(std::string_view dir,
                 std::string_view file,
                 const System& system) -> std::string {
  std::string result = (fs::path(std::string(dir)) / std::string(file)).string();
#ifdef CARBON_HAVE_MPI_NCCL
  if (const auto* d = system.distributed(); d != nullptr) {
    result += ".rank" + std::to_string(d->world_rank());
  }
#else
  (void)system;
#endif
  return result;
}

void
ensure_directory(std::string_view dir,
                 const System& system) {
  // Rank 0 creates the directory; log at the point of failure, join the barrier, and only then
  // throw — throwing before the barrier would leave every peer blocked in it.
  std::error_code ec;
  if (world_rank(system) == 0) {
    fs::create_directories(fs::path(std::string(dir)), ec);
    if (ec) {
      CARBON_LOG_ERROR("checkpoint: failed to create directory '{}': {} (throwing after barrier)",
                       std::string(dir), ec.message());
    }
  }
  // Synchronise: every reader / shard writer needs to see the directory before it
  // tries to open files inside it. No-op single-process.
  barrier(system);
  if (ec) {
    log::throw_with_log<std::runtime_error>("checkpoint: failed to create directory '{}': {}",
                                            std::string(dir), ec.message());
  }
}

void
require_safe_field_name(std::string_view name) {
  if (name.empty()) {
    log::throw_with_log<std::invalid_argument>("checkpoint: field name must not be empty");
  }
  if (name.find('/') != std::string_view::npos || name.find('\\') != std::string_view::npos) {
    log::throw_with_log<std::invalid_argument>(
        "checkpoint: field name '{}' must not contain path separators ('/' or '\\\\')", name);
  }
  if (name == "." || name == "..") {
    log::throw_with_log<std::invalid_argument>(
        "checkpoint: field name '{}' must not be '.' or '..'", name);
  }
  if (name == "manifest" || name == "topology") {
    log::throw_with_log<std::invalid_argument>(
        "checkpoint: field name '{}' is reserved (clashes with the checkpoint's own files)", name);
  }
}

void
write_manifest(std::string_view dir,
               const Manifest& manifest) {
  rapidjson::Document doc;
  doc.SetObject();
  auto& alloc = doc.GetAllocator();

  const auto int_array = [&alloc](const auto* values, size_t n) {
    rapidjson::Value arr(rapidjson::kArrayType);
    for (size_t i = 0; i < n; ++i) {
      arr.PushBack(rapidjson::Value(static_cast<int64_t>(values[i])).Move(), alloc);
    }
    return arr;
  };

  doc.AddMember("schema_version",
                rapidjson::Value(static_cast<unsigned>(manifest.schema_version)).Move(), alloc);
  doc.AddMember("step", rapidjson::Value(manifest.step).Move(), alloc);
  doc.AddMember("time", rapidjson::Value(manifest.time).Move(), alloc);
  doc.AddMember("global_extent", int_array(manifest.global_extent, 3), alloc);
  doc.AddMember("world_size", rapidjson::Value(manifest.world_size).Move(), alloc);

  if (manifest.has_grid) {
    const GridInfo& g = manifest.grid;
    rapidjson::Value grid(rapidjson::kObjectType);
    grid.AddMember("kind", rapidjson::Value(grid_kind_name(g.kind), alloc).Move(), alloc);
    grid.AddMember("extent", int_array(g.extent, 3), alloc);
    if (is_brick_kind(g.kind)) {
      grid.AddMember("depth", rapidjson::Value(g.depth).Move(), alloc);
      grid.AddMember("ref_factor", rapidjson::Value(g.ref_factor).Move(), alloc);
      grid.AddMember("brick", int_array(g.brick, 3), alloc);
      grid.AddMember("user_block", int_array(g.user_block, 3), alloc);
      grid.AddMember("blocks_per_level",
                     int_array(g.blocks_per_level.data(), g.blocks_per_level.size()), alloc);
      grid.AddMember("topology_file", rapidjson::Value(g.topology_file.c_str(), alloc).Move(),
                     alloc);
      // A 64-bit id does not survive a JSON number round trip in every reader (Python's
      // json is fine, JavaScript is not), so it is stored as a decimal string.
      grid.AddMember("topology_id",
                     rapidjson::Value(std::to_string(g.topology_id).c_str(), alloc).Move(), alloc);
    }
    doc.AddMember("grid", grid, alloc);
  }

  rapidjson::Value fields(rapidjson::kArrayType);
  for (const auto& e : manifest.fields) {
    rapidjson::Value entry(rapidjson::kObjectType);
    entry.AddMember("name", rapidjson::Value(e.name.c_str(), alloc).Move(), alloc);
    entry.AddMember("dtype", rapidjson::Value(e.dtype.c_str(), alloc).Move(), alloc);
    entry.AddMember("components", rapidjson::Value(e.components).Move(), alloc);
    entry.AddMember("file", rapidjson::Value(e.file.c_str(), alloc).Move(), alloc);
    entry.AddMember("format", rapidjson::Value(e.format.c_str(), alloc).Move(), alloc);
    if (e.level >= 0) {
      entry.AddMember("level", rapidjson::Value(e.level).Move(), alloc);
    }
    fields.PushBack(entry, alloc);
  }
  doc.AddMember("fields", fields, alloc);

  rapidjson::StringBuffer buffer;
  rapidjson::PrettyWriter<rapidjson::StringBuffer> writer(buffer);
  doc.Accept(writer);

  // The presence of manifest.json is the commit marker (see the class docs on
  // CheckpointWriter), so it has to appear whole or not at all. Stage to a sibling temp file,
  // make its contents durable, then rename: rename within a directory is atomic, so the marker
  // becomes visible only once complete.
  const fs::path dir_path = fs::path(std::string(dir));
  const fs::path path = dir_path / "manifest.json";
  const fs::path tmp_path = dir_path / "manifest.json.tmp";

  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      log::throw_with_log<std::runtime_error>("checkpoint: failed to open '{}' for writing",
                                              tmp_path.string());
    }
    out << buffer.GetString();
    out.flush();
    if (!out.good()) {
      log::throw_with_log<std::runtime_error>("checkpoint: write to '{}' failed",
                                              tmp_path.string());
    }
  }

  fsync_path(tmp_path, /*is_directory=*/false);

  std::error_code ec;
  fs::rename(tmp_path, path, ec);
  if (ec) {
    fs::remove(tmp_path, ec);
    log::throw_with_log<std::runtime_error>("checkpoint: failed to commit manifest '{}': {}",
                                            path.string(), ec.message());
  }

  // Without this the rename can still be lost to a power failure even though the file contents
  // were synced: the directory entry lives in its own block.
  fsync_path(dir_path, /*is_directory=*/true);
}

auto
read_manifest(std::string_view dir) -> Manifest {
  const fs::path path = fs::path(std::string(dir)) / "manifest.json";
  if (!fs::exists(path)) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint::read_manifest: '{}' does not exist (no committed checkpoint)", path.string());
  }
  const std::string text = slurp_file(path);

  rapidjson::Document doc;
  doc.Parse(text.c_str(), text.size());
  if (doc.HasParseError()) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint::read_manifest: '{}' is not valid JSON: {} (offset {})", path.string(),
        rapidjson::GetParseError_En(doc.GetParseError()), doc.GetErrorOffset());
  }
  if (!doc.IsObject()) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint::read_manifest: '{}' top-level value is not an object", path.string());
  }

  Manifest m;

  if (!doc.HasMember("schema_version") || !doc["schema_version"].IsUint()) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint::read_manifest: '{}' missing 'schema_version' (uint)", path.string());
  }
  m.schema_version = doc["schema_version"].GetUint();
  if (m.schema_version < kMinSchemaVersion || m.schema_version > kSchemaVersion) {
    log::throw_with_log<std::invalid_argument>(
        "checkpoint: manifest '{}' has schema_version {}; this build reads {} to {}", path.string(),
        m.schema_version, kMinSchemaVersion, kSchemaVersion);
  }

  m.step = require_int(doc, "step", "manifest");
  if (!doc.HasMember("time") || !doc["time"].IsNumber()) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint::read_manifest: '{}' missing 'time' (number)", path.string());
  }
  m.time = doc["time"].GetDouble();
  read_int_array(doc, "global_extent", m.global_extent, "manifest");

  if (!doc.HasMember("world_size") || !doc["world_size"].IsInt()) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint::read_manifest: '{}' missing 'world_size' (int)", path.string());
  }
  m.world_size = doc["world_size"].GetInt();

  // Schema 1 predates the grid object; every schema-1 checkpoint was written from a Dense.
  m.grid.kind = GridKind::Dense;
  std::copy(m.global_extent, m.global_extent + 3, m.grid.extent);
  if (m.schema_version >= 2U) {
    if (!doc.HasMember("grid") || !doc["grid"].IsObject()) {
      log::throw_with_log<std::runtime_error>(
          "checkpoint::read_manifest: '{}' missing 'grid' (object)", path.string());
    }
    const auto& g = doc["grid"];
    m.has_grid = true;
    m.grid.kind = grid_kind_from_name(require_string(g, "kind", "grid"));
    read_int_array(g, "extent", m.grid.extent, "grid");
    if (is_brick_kind(m.grid.kind)) {
      m.grid.depth = static_cast<int>(require_int(g, "depth", "grid"));
      m.grid.ref_factor = static_cast<int>(require_int(g, "ref_factor", "grid"));
      read_int_array(g, "brick", m.grid.brick, "grid");
      read_int_array(g, "user_block", m.grid.user_block, "grid");
      if (!g.HasMember("blocks_per_level") || !g["blocks_per_level"].IsArray()) {
        log::throw_with_log<std::runtime_error>(
            "checkpoint::read_manifest: grid missing 'blocks_per_level' (array)");
      }
      for (const auto& v : g["blocks_per_level"].GetArray()) {
        if (!v.IsUint64()) {
          log::throw_with_log<std::runtime_error>(
              "checkpoint::read_manifest: grid 'blocks_per_level' entry is not an integer");
        }
        m.grid.blocks_per_level.push_back(v.GetUint64());
      }
      m.grid.topology_file = require_string(g, "topology_file", "grid");
      require_safe_manifest_file(m.grid.topology_file, "grid 'topology_file'");
      const std::string id = require_string(g, "topology_id", "grid");
      try {
        size_t used = 0;
        m.grid.topology_id = std::stoull(id, &used);
        if (used != id.size()) {
          throw std::invalid_argument(id);
        }
      } catch (const std::exception&) {
        log::throw_with_log<std::runtime_error>(
            "checkpoint::read_manifest: grid 'topology_id' '{}' is not a decimal integer", id);
      }
    }
  }

  if (!doc.HasMember("fields") || !doc["fields"].IsArray()) {
    log::throw_with_log<std::runtime_error>(
        "checkpoint::read_manifest: '{}' missing 'fields' (array)", path.string());
  }
  const auto& fields = doc["fields"];
  m.fields.reserve(fields.Size());
  for (rapidjson::SizeType i = 0; i < fields.Size(); ++i) {
    const auto& f = fields[i];
    if (!f.IsObject()) {
      log::throw_with_log<std::runtime_error>(
          "checkpoint::read_manifest: '{}' fields[{}] is not an object", path.string(),
          static_cast<int>(i));
    }
    FieldEntry e;
    e.name = require_string(f, "name", "manifest field entry");
    e.dtype = require_string(f, "dtype", "manifest field entry");
    if (!f.HasMember("components") || !f["components"].IsInt()) {
      log::throw_with_log<std::runtime_error>(
          "checkpoint::read_manifest: '{}' fields[{}] missing 'components' (int)", path.string(),
          static_cast<int>(i));
    }
    e.components = f["components"].GetInt();
    e.file = require_string(f, "file", "manifest field entry");
    const std::string what = "fields[" + std::to_string(i) + "] 'file' entry";
    require_safe_manifest_file(e.file, what.c_str());
    if (m.schema_version >= 2U) {
      e.format = require_string(f, "format", "manifest field entry");
      (void)format_from_name(e.format);
      if (f.HasMember("level")) {
        e.level = static_cast<int>(require_int(f, "level", "manifest field entry"));
      }
    }
    m.fields.push_back(std::move(e));
  }

  return m;
}

void
validate_manifest(const Manifest& manifest,
                  const GridInfo& grid,
                  const System& system) {
  const GridInfo& stored = manifest.grid;
  const bool both_cartesian = !is_brick_kind(stored.kind) && !is_brick_kind(grid.kind);
  if (stored.kind != grid.kind && !both_cartesian) {
    log::throw_with_log<std::invalid_argument>(
        "checkpoint: checkpoint was written from a '{}' grid and cannot be loaded into a '{}'",
        grid_kind_name(stored.kind), grid_kind_name(grid.kind));
  }
  if (!std::equal(stored.extent, stored.extent + 3, grid.extent)) {
    log::throw_with_log<std::invalid_argument>(
        "checkpoint: manifest extent ({}, {}, {}) does not match the grid's ({}, {}, {})",
        stored.extent[0], stored.extent[1], stored.extent[2], grid.extent[0], grid.extent[1],
        grid.extent[2]);
  }
  if (is_brick_kind(grid.kind) && !same_grid_identity(stored, grid)) {
    log::throw_with_log<std::invalid_argument>(
        "checkpoint: checkpoint brick layout (depth {}, ref_factor {}, brick {}x{}x{}, user block "
        "{}x{}x{}) does not match the grid's (depth {}, ref_factor {}, brick {}x{}x{}, user block "
        "{}x{}x{})",
        stored.depth, stored.ref_factor, stored.brick[0], stored.brick[1], stored.brick[2],
        stored.user_block[0], stored.user_block[1], stored.user_block[2], grid.depth,
        grid.ref_factor, grid.brick[0], grid.brick[1], grid.brick[2], grid.user_block[0],
        grid.user_block[1], grid.user_block[2]);
  }
  const int ws = world_size(system);
  if (manifest.world_size != ws) {
    log::throw_with_log<std::invalid_argument>(
        "checkpoint: manifest world_size {} does not match this run's {} — restart with the "
        "same number of ranks the checkpoint was written under",
        manifest.world_size, ws);
  }
}

auto
find_field(const Manifest& manifest,
           std::string_view name) -> const FieldEntry& {
  for (const auto& e : manifest.fields) {
    if (e.name == name) {
      return e;
    }
  }
  std::ostringstream avail;
  for (size_t i = 0; i < manifest.fields.size(); ++i) {
    if (i > 0U) {
      avail << ", ";
    }
    avail << '\'' << manifest.fields[i].name << '\'';
  }
  log::throw_with_log<std::out_of_range>(
      "checkpoint: field '{}' not present in manifest; available: [{}]", name, avail.str());
}

WriterCore::WriterCore(std::string_view dir,
                       System system,
                       GridInfo grid,
                       int64_t step,
                       double time)
    : dir_(dir),
      system_(std::move(system)),
      grid_(std::move(grid)),
      step_(step),
      time_(time) {
  ensure_directory(dir_, system_);
}

WriterCore::~WriterCore() {
  if (!committed_ && !entries_.empty()) {
    CARBON_LOG_WARN(
        "CheckpointWriter('{}') destroyed with {} field(s) added but no commit() — manifest.json "
        "was not written; the checkpoint will be treated as in-flight by readers",
        dir_, entries_.size());
  }
}

auto
WriterCore::path_for(std::string_view file) const -> std::string {
  return field_shard_path(dir_, file, system_);
}

void
WriterCore::check_new_field(std::string_view name) const {
  require_safe_field_name(name);
  for (const auto& e : entries_) {
    if (e.name == name) {
      log::throw_with_log<std::invalid_argument>(
          "CheckpointWriter::add: field '{}' already added to checkpoint '{}'", name, dir_);
    }
  }
}

void
WriterCore::add_entry(FieldEntry entry) {
  entries_.push_back(std::move(entry));
}

void
WriterCore::write_topology(const Topology& local) {
  grid_.topology_file = "topology.bin";
  write_topology_file(path_for(grid_.topology_file), local);
}

void
WriterCore::commit() {
  if (committed_) {
    return;
  }
  // First barrier: every rank's per-shard writes are flushed before rank 0 emits the
  // manifest marker. Single-process: no-op.
  barrier(system_);

  if (world_rank(system_) == 0) {
    Manifest manifest;
    manifest.schema_version = kSchemaVersion;
    manifest.step = step_;
    manifest.time = time_;
    std::copy(grid_.extent, grid_.extent + 3, manifest.global_extent);
    manifest.world_size = world_size(system_);
    manifest.has_grid = true;
    manifest.grid = grid_;
    if (!grid_.topology_file.empty()) {
      // Every rank wrote only its own bricks; the id and per-level counts describe the
      // whole grid, so rank 0 merges the shards (all on disk after the barrier above).
      const Topology global = read_global_topology(dir_, manifest);
      manifest.grid.topology_id = topology_id(global);
      manifest.grid.blocks_per_level.clear();
      for (const auto& level : global.levels) {
        manifest.grid.blocks_per_level.push_back(level.brick_count());
      }
    }
    manifest.fields = entries_;
    write_manifest(dir_, manifest);
  }

  // Second barrier: every peer rank that immediately constructs a CheckpointReader
  // must observe rank 0's manifest.
  barrier(system_);
  committed_ = true;
}

ReaderCore::ReaderCore(std::string_view dir,
                       System system,
                       const GridInfo& grid)
    : dir_(dir),
      system_(std::move(system)) {
  manifest_ = read_manifest(dir_);
  validate_manifest(manifest_, grid, system_);
}

auto
ReaderCore::path_for(std::string_view file) const -> std::string {
  return field_shard_path(dir_, file, system_);
}

void
ReaderCore::verify_local_topology(const Topology& local) const {
  bool same = false;
  std::exception_ptr read_error;
  try {
    const Topology stored = read_topology_file(path_for(manifest_.grid.topology_file));
    same = same_grid_identity(stored.grid, local.grid) && stored.word_count == local.word_count &&
           stored.levels.size() == local.levels.size();
    for (size_t l = 0; same && l < stored.levels.size(); ++l) {
      same = stored.levels[l].origins == local.levels[l].origins &&
             stored.levels[l].masks == local.levels[l].masks;
    }
  } catch (...) {
    read_error = std::current_exception();
  }
#ifdef CARBON_HAVE_MPI_NCCL
  // Collective verdict: a rank whose shard matches must not proceed into a collective that a
  // mismatching rank never joins.
  bool all_same = same;
  if (const auto* d = system_.distributed(); d != nullptr) {
    all_same = d->all_ranks_equal(same ? 1U : 0U) && same;
  }
#else
  const bool all_same = same;
#endif
  if (read_error) {
    std::rethrow_exception(read_error);
  }
  if (!all_same) {
    log::throw_with_log<std::invalid_argument>(
        "checkpoint: the grid's brick topology does not match checkpoint '{}' (topology id {}); "
        "rebuild the grid from the checkpoint with load_block / load_mgrid",
        dir_, manifest_.grid.topology_id);
  }
}

}  // namespace checkpoint_detail

}  // namespace carbon
