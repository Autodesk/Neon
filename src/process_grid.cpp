#include <carbon/process_grid.h>
#ifdef CARBON_HAVE_MPI_NCCL
#include <carbon/distributed.h>
#endif

#include <carbon/logging.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <limits>
#include <set>
#include <utility>

namespace carbon {

namespace {

constexpr std::array<int, 3> kAxisOrderZYX{2, 1, 0};

[[nodiscard]] auto
prime_factors_descending(int32_t n) -> std::vector<int32_t> {
  std::vector<int32_t> factors;
  for (int32_t p = 2; static_cast<int64_t>(p) * p <= n; ++p) {
    while (n % p == 0) {
      factors.push_back(p);
      n /= p;
    }
  }
  if (n > 1) {
    factors.push_back(n);
  }
  std::sort(factors.begin(), factors.end(), [](int32_t a, int32_t b) {
    return a > b;
  });
  return factors;
}

[[nodiscard]] auto
factorized_dims(int32_t world_size,
                DecompositionMode mode) -> int32_3d {
  std::array<int32_t, 3> dims{1, 1, 1};
  std::array<bool, 3> free_axis{false, false, false};

  switch (mode) {
    case DecompositionMode::Slab:
      free_axis[2] = true;
      break;
    case DecompositionMode::Pencil:
      free_axis[1] = true;
      free_axis[2] = true;
      break;
    case DecompositionMode::Brick:
      free_axis[0] = true;
      free_axis[1] = true;
      free_axis[2] = true;
      break;
    case DecompositionMode::Custom:
      log::throw_with_log<std::invalid_argument>(
          "carbon::ProcessGrid::make: Custom mode requires ProcessGrid::custom()");
      return {1, 1, 1};
  }

  for (const int32_t factor : prime_factors_descending(world_size)) {
    int best_axis = -1;
    for (const int axis : kAxisOrderZYX) {
      if (!free_axis[axis]) {
        continue;
      }
      if (best_axis < 0 || dims[axis] < dims[best_axis]) {
        best_axis = axis;
      }
    }
    if (best_axis < 0) {
      log::throw_with_log<std::invalid_argument>(
          "carbon::ProcessGrid::make: decomposition mode {} has no free axis",
          static_cast<int>(mode));
      return {1, 1, 1};
    }
    dims[best_axis] *= factor;
  }

  return {dims[0], dims[1], dims[2]};
}

#ifdef CARBON_HAVE_MPI_NCCL
[[nodiscard]] auto
linear_rank(int32_3d c, int32_3d d) -> int32_t {
  return static_cast<int32_t>((static_cast<int64_t>(c.x) * d.y + c.y) * d.z + c.z);
}

[[nodiscard]] auto
coords_from_linear(int32_t rank, int32_3d dims) -> int32_3d {
  const int32_t z = rank % dims.z;
  const int32_t y = (rank / dims.z) % dims.y;
  const int32_t x = rank / (dims.y * dims.z);
  return {x, y, z};
}

// [[nodiscard]] auto
// choose_local_dims(int32_3d dims, int local_size) -> int32_3d {
//   bool found = false;
//   int32_3d best{1, 1, 1};
//   double best_score = std::numeric_limits<double>::infinity();
//   for (int x = 1; x <= dims.x; ++x) {
//     if (dims.x % x != 0) continue;
//     for (int y = 1; y <= dims.y; ++y) {
//       if (dims.y % y != 0) continue;
//       for (int z = 1; z <= dims.z; ++z) {
//         if (dims.z % z != 0 || x * y * z != local_size) continue;
//         const double fx = static_cast<double>(x) / dims.x;
//         const double fy = static_cast<double>(y) / dims.y;
//         const double fz = static_cast<double>(z) / dims.z;
//         const double hi = std::max({fx, fy, fz});
//         const double lo = std::min({fx, fy, fz});
//         // Prefer a compact, balanced node tile. The tiny deterministic tie
//         // breaker favours larger Z-locality, then Y, then X.
//         const double score = hi / lo - 1.0e-9 * z - 1.0e-12 * y;
//         if (!found || score < best_score) {
//           found = true;
//           best_score = score;
//           best = {x, y, z};
//         }
//       }
//     }
//   }
//   if (!found) {
//     log::throw_with_log<std::invalid_argument>(
//         "ProcessGrid::topology_aware: cannot factor local_size {} into process-grid dims ({}, {}, "
//         "{}); provide a compatible process grid or local shape",
//         local_size, dims.x, dims.y, dims.z);
//   }
//   return best;
// }

[[nodiscard]] auto
choose_local_dims(int32_3d dims, int local_size) -> int32_3d {
  bool found = false;
  int32_3d best{1, 1, 1};
  double best_score = std::numeric_limits<double>::infinity();
  for (int x = 1; x <= dims.x; ++x) {
    if (dims.x % x != 0) continue;
    for (int y = 1; y <= dims.y; ++y) {
      if (dims.y % y != 0) continue;
      for (int z = 1; z <= dims.z; ++z) {
        if (dims.z % z != 0 || x * y * z != local_size) continue;
          const int max_local = std::max({x, y, z});
          const int min_local = std::min({x, y, z});

          // Prefer compact node-local tiles.
          const double shape_score =
              static_cast<double>(max_local) / min_local;

          // Secondary criterion: prefer a balanced distribution
          // relative to the global process grid.
          const double fx = static_cast<double>(x) / dims.x;
          const double fy = static_cast<double>(y) / dims.y;
          const double fz = static_cast<double>(z) / dims.z;

          const double hi = std::max({fx, fy, fz});
          const double lo = std::min({fx, fy, fz});

          const double fraction_score = hi / lo;

          // Primary: compact local tile.
          // Secondary: balanced fraction.
          // Final deterministic tie-break: preserve the existing axis ordering.
          const double score =shape_score + 1.0e-3 * fraction_score;


        if (!found || score < best_score) {
          found = true;
          best_score = score;
          best = {x, y, z};
        }
      }
    }
  }
  if (!found) {
    log::throw_with_log<std::invalid_argument>(
        "ProcessGrid::topology_aware: cannot factor local_size {} into process-grid dims ({}, {}, "
        "{}); provide a compatible process grid or local shape",
        local_size, dims.x, dims.y, dims.z);
  }
  return best;
}

// Z-curve key: interleaved coordinate bits, z lowest so that Z stays the fastest axis.
[[nodiscard]] auto
morton_key(int32_3d c) -> std::uint64_t {
  std::uint64_t key = 0;
  for (int bit = 0; bit < 21; ++bit) {
    key |= static_cast<std::uint64_t>((c.z >> bit) & 1) << (3 * bit);
    key |= static_cast<std::uint64_t>((c.y >> bit) & 1) << (3 * bit + 1);
    key |= static_cast<std::uint64_t>((c.x >> bit) & 1) << (3 * bit + 2);
  }
  return key;
}

// Node-grid coordinate of every node, indexed by node_id. Sorting real coordinates (instead of
// decoding node_id bits) also works when the node grid is not a power of two.
[[nodiscard]] auto
node_coordinates(int32_3d node_dims,
                 RankMappingPolicy policy) -> std::vector<int32_3d> {
  std::vector<int32_3d> coords;
  for (int32_t x = 0; x < node_dims.x; ++x) {
    for (int32_t y = 0; y < node_dims.y; ++y) {
      for (int32_t z = 0; z < node_dims.z; ++z) {
        coords.push_back(int32_3d{x, y, z});
      }
    }
  }
  if (policy == RankMappingPolicy::MortonNodeTile) {
    std::sort(coords.begin(), coords.end(), [](const int32_3d& a, const int32_3d& b) {
      return morton_key(a) < morton_key(b);
    });
  }
  return coords;
}

#endif

}  // namespace

auto
ProcessGrid::make(int32_t world_size,
                  DecompositionMode mode) -> ProcessGrid {
  if (world_size <= 0) {
    log::throw_with_log<std::invalid_argument>(
        "carbon::ProcessGrid::make: world_size must be > 0 (got {})", world_size);
    return ProcessGrid{};
  }
  if (mode == DecompositionMode::Custom) {
    log::throw_with_log<std::invalid_argument>(
        "carbon::ProcessGrid::make: Custom mode requires ProcessGrid::custom()");
    return ProcessGrid{};
  }
  return ProcessGrid{factorized_dims(world_size, mode), mode};
}

auto
ProcessGrid::custom(int32_t world_size,
                    int32_t px,
                    int32_t py,
                    int32_t pz) -> ProcessGrid {
  if (world_size <= 0) {
    log::throw_with_log<std::invalid_argument>(
        "carbon::ProcessGrid::custom: world_size must be > 0 (got {})", world_size);
    return ProcessGrid{};
  }
  if (px <= 0 || py <= 0 || pz <= 0) {
    log::throw_with_log<std::invalid_argument>(
        "carbon::ProcessGrid::custom: all dimensions must be > 0 (got px={}, py={}, pz={})", px, py,
        pz);
    return ProcessGrid{};
  }

  const int64_t xy = static_cast<int64_t>(px) * py;
  if (xy > world_size) {
    log::throw_with_log<std::invalid_argument>(
        "carbon::ProcessGrid::custom: px*py ({}) exceeds world_size ({})", xy, world_size);
    return ProcessGrid{};
  }
  const int64_t xyz = xy * pz;
  if (xyz != world_size) {
    log::throw_with_log<std::invalid_argument>(
        "carbon::ProcessGrid::custom: px*py*pz ({}) != world_size ({})", xyz, world_size);
    return ProcessGrid{};
  }

  return ProcessGrid{int32_3d{px, py, pz}, DecompositionMode::Custom};
}

#ifdef CARBON_HAVE_MPI_NCCL
auto
ProcessGrid::topology_aware(const Distributed& distributed,
                            DecompositionMode mode,
                            RankMappingPolicy policy) -> ProcessGrid {
  if (policy == RankMappingPolicy::Identity) {
    return make(distributed.world_size(), mode);
  }
  const int32_3d dims = factorized_dims(distributed.world_size(), mode);
  const int32_3d local_dims = choose_local_dims(dims, distributed.local_size());
  return topology_aware(distributed, mode, local_dims, policy);
}

auto
ProcessGrid::topology_aware(const Distributed& distributed,
                            DecompositionMode mode,
                            int32_3d local_dims,
                            RankMappingPolicy policy) -> ProcessGrid {
  ProcessGrid grid = make(distributed.world_size(), mode);
  if (policy == RankMappingPolicy::Identity) {
    return grid;
  }
  const int32_3d dims = grid.dims();
  if (local_dims.x <= 0 || local_dims.y <= 0 || local_dims.z <= 0 ||
      dims.x % local_dims.x != 0 || dims.y % local_dims.y != 0 ||
      dims.z % local_dims.z != 0 ||
      static_cast<int64_t>(local_dims.x) * local_dims.y * local_dims.z !=
          distributed.local_size()) {
    log::throw_with_log<std::invalid_argument>(
        "ProcessGrid::topology_aware: local shape ({}, {}, {}) must divide process grid ({}, {}, "
        "{}) and have volume local_size {}",
        local_dims.x, local_dims.y, local_dims.z, dims.x, dims.y, dims.z,
        distributed.local_size());
  }

  const std::vector<RankTopology> topology = distributed.rank_topology();
  std::set<int> leaders;
  for (const RankTopology& entry : topology) {
    if (entry.local_size != distributed.local_size()) {
      log::throw_with_log<std::invalid_argument>(
          "ProcessGrid::topology_aware: heterogeneous node sizes are not supported yet "
          "(rank reports local_size {}, this rank reports {})",
          entry.local_size, distributed.local_size());
    }
    leaders.insert(entry.node_leader_world_rank);
  }
  const int node_count = static_cast<int>(leaders.size());
  const int32_3d node_dims{dims.x / local_dims.x, dims.y / local_dims.y,
                           dims.z / local_dims.z};
  if (static_cast<int64_t>(node_dims.x) * node_dims.y * node_dims.z != node_count ||
      static_cast<int64_t>(node_count) * distributed.local_size() != distributed.world_size()) {
    log::throw_with_log<std::invalid_argument>(
        "ProcessGrid::topology_aware: node grid ({}, {}, {}) has volume {}, but MPI reports {} "
        "nodes and {} ranks; topology must be homogeneous and tile the process grid exactly",
        node_dims.x, node_dims.y, node_dims.z,
        static_cast<int64_t>(node_dims.x) * node_dims.y * node_dims.z, node_count,
        distributed.world_size());
  }

  const std::vector<int> ordered_leaders(leaders.begin(), leaders.end());
  std::vector<int32_t> logical_to_world(static_cast<size_t>(distributed.world_size()), -1);
  const std::vector<int32_3d> node_coords = node_coordinates(node_dims, policy);
  for (int world_rank = 0; world_rank < distributed.world_size(); ++world_rank) {
    const RankTopology& loc = topology[static_cast<size_t>(world_rank)];
    const auto it = std::lower_bound(ordered_leaders.begin(), ordered_leaders.end(),
                                     loc.node_leader_world_rank);
    if (it == ordered_leaders.end() || *it != loc.node_leader_world_rank ||
        loc.local_rank < 0 || loc.local_rank >= distributed.local_size()) {
      log::throw_with_log<std::logic_error>(
          "ProcessGrid::topology_aware: invalid topology record for world rank {}", world_rank);
    }
    const int node_id = static_cast<int>(it - ordered_leaders.begin());
    const int32_3d node_coord = node_coords[static_cast<size_t>(node_id)];
    const int32_3d local_coord = coords_from_linear(loc.local_rank, local_dims);
    const int32_3d logical_coord{node_coord.x * local_dims.x + local_coord.x,
                                 node_coord.y * local_dims.y + local_coord.y,
                                 node_coord.z * local_dims.z + local_coord.z};
    const int32_t logical = linear_rank(logical_coord, dims);
    if (logical < 0 || static_cast<size_t>(logical) >= logical_to_world.size() ||
        logical_to_world[static_cast<size_t>(logical)] != -1) {
      log::throw_with_log<std::logic_error>(
          "ProcessGrid::topology_aware: topology produced duplicate/invalid logical rank {}",
          logical);
    }
    logical_to_world[static_cast<size_t>(logical)] = world_rank;
  }
  return grid.with_rank_mapping(std::move(logical_to_world));
}

auto
ProcessGrid::with_rank_mapping(std::vector<int32_t> logical_to_world) const -> ProcessGrid {
  const int32_t size = world_size();
  if (logical_to_world.size() != static_cast<size_t>(size)) {
    log::throw_with_log<std::invalid_argument>(
        "ProcessGrid::with_rank_mapping: mapping size {} does not match world_size {}",
        logical_to_world.size(), size);
  }
  std::vector<int32_t> world_to_logical(static_cast<size_t>(size), -1);
  for (int32_t logical = 0; logical < size; ++logical) {
    const int32_t physical = logical_to_world[static_cast<size_t>(logical)];
    if (physical < 0 || physical >= size ||
        world_to_logical[static_cast<size_t>(physical)] != -1) {
      log::throw_with_log<std::invalid_argument>(
          "ProcessGrid::with_rank_mapping: entry {} maps to invalid or duplicate world rank {}",
          logical, physical);
    }
    world_to_logical[static_cast<size_t>(physical)] = logical;
  }
  ProcessGrid result = *this;
  result.logical_to_world_ = std::move(logical_to_world);
  result.world_to_logical_ = std::move(world_to_logical);
  return result;
}
#endif

auto
ProcessGrid::coords_of(int32_t rank) const -> int32_3d {
  if (rank < 0 || rank >= world_size()) {
    log::throw_with_log<std::out_of_range>(
        "carbon::ProcessGrid::coords_of: rank {} out of range [0, {})", rank, world_size());
    return {-1, -1, -1};
  }

#ifdef CARBON_HAVE_MPI_NCCL
  const int32_t logical_rank = world_to_logical_.empty()
                                   ? rank
                                   : world_to_logical_[static_cast<size_t>(rank)];
#else
  const int32_t logical_rank = rank;
#endif
  const int32_t pz = logical_rank % dims_.z;
  const int32_t py = (logical_rank / dims_.z) % dims_.y;
  const int32_t px = logical_rank / (dims_.y * dims_.z);
  return {px, py, pz};
}

auto
ProcessGrid::rank_of(int32_3d coords) const -> int32_t {
  if (coords.x < 0 || coords.x >= dims_.x || coords.y < 0 || coords.y >= dims_.y || coords.z < 0 ||
      coords.z >= dims_.z) {
    log::throw_with_log<std::out_of_range>(
        "carbon::ProcessGrid::rank_of: coords ({}, {}, {}) outside grid ({}, {}, {})", coords.x,
        coords.y, coords.z, dims_.x, dims_.y, dims_.z);
    return -1;
  }

  const int32_t logical_rank = static_cast<int32_t>(
      (static_cast<int64_t>(coords.x) * dims_.y + coords.y) * dims_.z + coords.z);
#ifdef CARBON_HAVE_MPI_NCCL
  return logical_to_world_.empty()
             ? logical_rank
             : logical_to_world_[static_cast<size_t>(logical_rank)];
#else
  return logical_rank;
#endif
}

}  // namespace carbon