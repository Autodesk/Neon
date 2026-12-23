#pragma once

#include <carbon/export.h>
#include <carbon/integer3d.h>

#include <cstdint>
#include <vector>

namespace carbon {

#ifdef CARBON_HAVE_MPI_NCCL
class Distributed;
#endif

/**
 * Axis index used by per-axis process-grid and boundary queries.
 */
enum class Axis : std::uint8_t {
  X = 0,
  Y = 1,
  Z = 2,
};

/**
 * How the global domain is split across ranks.
 *
 * @c Slab reproduces carbon's historical Z-only layout: @c (Px,Py,Pz)=(1,1,P).
 * @c Pencil and @c Brick expose Y and X as additional split axes.
 */
enum class DecompositionMode : std::uint8_t {
  Slab = 0,
  Pencil = 1,
  Brick = 2,
  Custom = 3,
};

/** How @c ProcessGrid::topology_aware assigns MPI ranks to logical grid positions. */
enum class RankMappingPolicy : std::uint8_t {
  Identity = 0,         ///< Logical rank == MPI world rank, as in @c ProcessGrid::make.
  CompactNodeTile = 1,  ///< One compact tile per node; nodes placed row-major, Z fastest.
  MortonNodeTile = 2,   ///< One compact tile per node; nodes placed along a Morton (Z) curve.
};

/**
 * Rank <-> process-coordinate mapping for a 3D decomposition.
 *
 * Coordinates are stored as @c (px,py,pz) and ranks are assigned in row-major order with
 * Z fastest:
 * @code
 * rank = px * (Py * Pz) + py * Pz + pz
 * @endcode
 * Consequently @c Slab (Px=Py=1) has @c rank == pz, matching carbon's existing Z-only
 * partitioning.
 *
 * @par Auto-factorization
 * @ref make splits @p world_size across the axes that are free for the requested mode. Prime
 * factors are assigned largest-first to the currently smallest free axis, considering Z before Y
 * before X. This keeps the grid balanced while keeping Z as the fastest-varying axis. Call
 * @ref custom when an exact grid is required.
 *
 * @par Host-only
 * This type is a host-side layout description; it is not copied into device memory. It performs
 * bounds checks and throws rather than returning sentinels.
 */
class CARBON_API ProcessGrid {
public:
  /** Default: a one-rank slab, @c (1,1,1). */
  ProcessGrid() noexcept = default;

  /**
   * Auto-factorize @p world_size into a grid matching @p mode.
   *
   * @throws std::invalid_argument if @p world_size <= 0, or if @p mode is @c Custom (use
   *         @ref custom instead).
   */
  [[nodiscard]] static auto
  make(int32_t world_size,
       DecompositionMode mode) -> ProcessGrid;

  /**
   * Build an exact @c (Px,Py,Pz) grid.
   *
   * @throws std::invalid_argument if @p world_size <= 0, any dimension is <= 0, or
   *         @c px*py*pz != world_size.
   */
  [[nodiscard]] static auto
  custom(int32_t world_size,
         int32_t px,
         int32_t py,
         int32_t pz) -> ProcessGrid;

#ifdef CARBON_HAVE_MPI_NCCL
  /**
   * Build a topology-aware mapping for an MPI run. The process-grid dimensions
   * are selected by @ref make; ranks on each node are placed in a compact
   * sub-grid of that process grid. All ranks must call this collectively.
   *
   * The automatic local sub-grid is the most compact one that divides the
   * process grid; balance of (local_dims / process_grid_dims) breaks ties.
   */
  [[nodiscard]] static auto
  topology_aware(const Distributed& distributed,
                 DecompositionMode mode,
                 RankMappingPolicy policy = RankMappingPolicy::CompactNodeTile) -> ProcessGrid;

  /**
   * Topology-aware mapping with an explicitly selected node-local process-grid
   * shape. The local dimensions must multiply to local_size and divide the
   * global process-grid dimensions axis by axis. All ranks call collectively.
   */
  [[nodiscard]] static auto
  topology_aware(const Distributed& distributed,
                 DecompositionMode mode,
                 int32_3d local_dims,
                 RankMappingPolicy policy = RankMappingPolicy::CompactNodeTile) -> ProcessGrid;

  /**
   * Return a copy with an explicit logical-rank -> MPI-world-rank permutation.
   * The vector is indexed by logical row-major rank and stores its physical
   * MPI_COMM_WORLD rank. It must be a permutation of [0, world_size()).
   */
  [[nodiscard]] auto
  with_rank_mapping(std::vector<int32_t> logical_to_world) const -> ProcessGrid;
#endif

  /** Process-grid dimensions as @c (Px,Py,Pz). */
  [[nodiscard]] auto
  dims() const noexcept -> int32_3d {
    return dims_;
  }

  /** Decomposition mode supplied at construction (@c Custom for @ref custom). */
  [[nodiscard]] auto
  mode() const noexcept -> DecompositionMode {
    return mode_;
  }

  /** Total number of ranks, @c Px*Py*Pz. */
  [[nodiscard]] auto
  world_size() const noexcept -> int32_t {
    return static_cast<int32_t>(dims_.volume());
  }

  /** True when @c Px == Py == 1, i.e. the historical Z-slab layout. */
  [[nodiscard]] auto
  is_slab() const noexcept -> bool {
    return dims_.x == 1 && dims_.y == 1;
  }

  /**
   * Map an MPI world rank (or local GPU index in a non-MPI run) to process
   * coordinates. With a rank permutation, the input is always the physical
   * world rank; the returned coordinates are logical domain coordinates.
   *
   * @throws std::out_of_range if @p rank is outside @c [0,world_size()).
   */
  [[nodiscard]] auto
  coords_of(int32_t rank) const -> int32_3d;

  /**
   * Map logical process coordinates back to the physical world rank (or local
   * GPU index when using the identity mapping).
   *
   * @throws std::out_of_range if any coordinate is outside its axis' grid extent.
   */
  [[nodiscard]] auto
  rank_of(int32_3d coords) const -> int32_t;

private:
  ProcessGrid(int32_3d dims,
              DecompositionMode mode) noexcept
      : dims_(dims),
        mode_(mode) {}

  int32_3d dims_{1, 1, 1};
  DecompositionMode mode_{DecompositionMode::Slab};
#ifdef CARBON_HAVE_MPI_NCCL
  // Empty vectors mean identity mapping. Otherwise both vectors are full
  // permutations: logical_to_world_[logical] = physical world rank.
  std::vector<int32_t> logical_to_world_{};
  std::vector<int32_t> world_to_logical_{};
#endif
};

}  // namespace carbon