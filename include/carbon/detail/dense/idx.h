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
 * blockIdx mapping. Global coordinates (including slab z-origin) live on @ref Span because they
 * are shared by every field over the same grid / slab — see @c Span::global_location.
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
 */
class Idx {
  dense_index_3d cell_{};

public:
  CARBON_HD constexpr Idx() noexcept = default;

  /** @p ix, @p iy, @p iz are the computed local grid indices for this thread. */
  CARBON_HD constexpr Idx(dense_index_t ix,
                          dense_index_t iy,
                          dense_index_t iz) noexcept
      : cell_{ix,
              iy,
              iz} {}

  CARBON_HD constexpr explicit Idx(dense_index_3d cell) noexcept
      : cell_(cell) {}

  /** Local extent holding @c (ix, iy, iz). */
  [[nodiscard]] CARBON_HD constexpr auto
  cell() const noexcept -> dense_index_3d {
    return cell_;
  }
};

static_assert(sizeof(Idx) == 3 * sizeof(dense_index_t),
              "dense::Idx is stored verbatim in SubGrid lane tables read by libcarbonpy");

}  // namespace carbon::detail::dense
