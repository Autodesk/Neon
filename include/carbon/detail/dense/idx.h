#pragma once

#include <carbon/cuda_annotation.h>
#include <carbon/integer3d.h>

#include <stdint.h>

namespace carbon::detail::dense {

/**
 * Per-axis index type of the dense grid: extents, cell coordinates, neighbour candidates and
 * global z. Memory offsets and element counts are @c int64_t; widen every term to @c int64_t
 * before multiplying (see @c Span::linear_offset). Grids whose per-axis values do not fit are
 * rejected on the host when the @c Span is built (see @c Span::checked).
 */
using dense_index_t = std::int32_t;
using dense_index_3d = Integer3d<dense_index_t>;

/**
 * Local logical indices for a CUDA thread (or cell): @c (ix, iy, iz) from @c threadIdx / @c
 * blockIdx mapping, plus the component-0 element offset of that cell in the slab buffer.
 * Global coordinates (including slab z-origin) live on @ref Span because they are shared by
 * every field over the same grid / slab — see @c Span::global_location.
 *
 * @par Why is this a class wrapping @c dense_index_3d?
 *
 * For the dense grid this looks redundant: a @c dense_index_3d would already do. The wrapper exists so
 * that the kernel-facing @c Idx type can grow per grid family without changing the
 * @c Partition::read API. Sparse/block/multi-resolution grids (mirroring Neon's @c bGrid /
 * @c mGrid abstractions) need to carry extra fields next to @c (ix, iy, iz) — typically a block
 * id, a refinement level, an in-block bitmask offset, and similar — and they all need to flow
 * into device code through the same @c Idx slot. By making @c Idx an opaque class today (instead
 * of @c dense_index_3d), kernels written against the dense grid keep compiling unchanged when those
 * other grids land and start specialising the @c Idx type. Treat it as a reserved extension
 * point.
 *
 * The stored @c offset is the component-0 element address of @c cell in the slab:
 * @c cell.z * xy_slab_elements + cell.y * haloed.x + cell.x . It is valid for every field of
 * the partition (pitch is grid-level). Component @c c adds @c c * linear_storage_elements().
 * Only @ref Span constructs @c Idx so the offset cannot go stale relative to the cell.
 */
class Idx {
  dense_index_3d cell_{};
  int64_t offset_{};

public:
  CARBON_HD constexpr Idx() noexcept = default;

  /**
   * @p cell is buffer-relative; @p offset is its component-0 element address in the slab.
   * Prefer @c Span::make_idx / @c Span::set_and_validate over building this by hand.
   */
  CARBON_HD constexpr Idx(dense_index_3d cell,
                          int64_t offset) noexcept
      : cell_(cell),
        offset_(offset) {}

  /** Local extent holding @c (ix, iy, iz). */
  [[nodiscard]] CARBON_HD constexpr auto
  cell() const noexcept -> dense_index_3d {
    return cell_;
  }

  /** Component-0 element offset of @ref cell in the slab buffer. */
  [[nodiscard]] CARBON_HD constexpr auto
  offset() const noexcept -> int64_t {
    return offset_;
  }
};

static_assert(sizeof(Idx) == 24,
              "dense::Idx (cell + offset) is mirrored byte for byte by libcarbonpy's "
              "CarbonDenseIdx (Warp kernels and SubGrid lane tables)");

}  // namespace carbon::detail::dense
