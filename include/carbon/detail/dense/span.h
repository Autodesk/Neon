#pragma once

#include <carbon/boundary_mode.h>
#include <carbon/data_view.h>
#include <carbon/detail/dense/idx.h>
#include <carbon/detail/validated_idx.h>
#include <carbon/floating3d.h>

#include <cassert>
#include <cstdint>
#include <limits>
#ifndef __CUDACC_RTC__
#include <stdexcept>
#include <string>
#endif
#include <type_traits>

namespace carbon::detail::dense {

/**
 * Result of @ref Span::set_and_validate: the buffer-relative @ref Idx and a flag indicating
 * whether the originating launch-grid thread fell inside @c iter_extent(view). Aliased to the
 * cross-family @c carbon::detail::Validated template (see
 * @c include/carbon/detail/validated_idx.h ) so every grid family's
 * value-returning @c set_and_validate shares the same return carrier shape;
 * the local @c ValidatedIdx spelling is preserved as a source-compat alias.
 */
using ValidatedIdx = ::carbon::detail::Validated<Idx>;

/**
 * Layout of one GPU's dense subvolume expressed in @b storage (haloed) terms: 3D haloed extent,
 * elements per XY plane (pitch in elements), global z-index where the slab's storage starts, and
 * the halo thickness on each z side.
 *
 * Convention:
 * - @c haloed_extent() is the full storage extent, equal to
 *   @c (owned.x, owned.y, owned.z + 2 * halo_z()) . When the grid has no stencil, @c halo_z() is
 *   0 and @c haloed_extent() equals @ref logic_extent().
 * - @c z_offset() is the @b buffer z-origin: buffer-local @c z=0 maps to global
 *   @c z = z_offset(); the lower halo occupies @c [z_offset(), z_offset() + halo_z()),
 *   owned cells @c [z_offset() + halo_z(), z_offset() + halo_z() + logic_extent().z), and the
 *   upper halo the remaining @c halo_z() layers.
 * - @c xy_slab_elements() is the number of T-sized elements between two adjacent z planes in
 *   the haloed buffer (may include pitch padding). Because carbon's current halo is z-only, the
 *   minimum value is @c haloed_extent().x * haloed_extent().y . The haloed extent is the only
 *   reference frame here — there is no separate "logical" pitch, since halos do not pad XY.
 * - @c global_extent() is the full Cartesian grid extent shared by every slab. In @c Open mode
 *   @c Partition::neighbour tests the neighbour's global z against it alone: a halo cell at an
 *   interior slab boundary maps to a real global cell, while one past the top/bottom face of a
 *   non-toroidal grid does not.
 *
 * Kernels that iterate owned cells should drive their loop bounds from @ref logic_extent().
 * Pointer math (@ref linear_offset, @ref linear_storage_elements) uses the haloed view.
 *
 * Per-axis quantities (extents, @c z_offset, @c halo_z) are @ref dense_index_t; only
 * @c xy_slab_elements and the element offsets/counts derived from it are @c int64_t. Build spans
 * from host-side @c int64_t values through @ref checked, which guarantees that every
 * intermediate of @ref neighbour_idx and @ref global_location also fits @ref dense_index_t.
 */
class Span {
  dense_index_3d haloed_extent_{};
  dense_index_3d global_extent_{};
  int64_t xy_slab_elements_{};
  dense_index_t z_offset_{};
  dense_index_t halo_z_{};
  BoundaryMode boundary_mode_{BoundaryMode::Open};
  float32_3d origin_{};
  float spacing_{1.0F};

public:
  CARBON_HD constexpr Span() noexcept = default;

  /**
   * Construct a span over its @b storage (haloed) extent.
   *
   * @param haloed_extent     Storage extent: @c (owned.x, owned.y, owned.z + 2 * halo_z). When
   *                          @p halo_z is 0, this also equals @ref logic_extent().
   * @param global_extent     Full Cartesian grid extent shared by every slab. For a single-slab
   *                          grid this equals @c (haloed_extent.x, haloed_extent.y,
   *                          haloed_extent.z - 2 * halo_z). @c Partition::neighbour tests z
   *                          neighbours against it in @c Open mode, which rejects halo cells
   *                          past the top/bottom of a non-toroidal grid.
   * @param xy_slab_elements  Elements per XY plane (pitch, in elements).
   * @param z_offset          Global z-index of buffer-local @c z=0 (the start of the lower halo).
   * @param halo_z            Halo thickness on each z side; must satisfy
   *                          @c haloed_extent.z >= 2 * halo_z. Default 0 (no halo).
   * @param boundary_mode     Boundary semantics propagated from the owning @c Dense; consumed by
   *                          @c Partition::neighbour and the halo exchange. Defaults to
   *                          @c BoundaryMode::Open (today's behaviour).
   * @param origin            Physical-space origin of global cell @c (0,0,0)'s corner (same
   *                          convention as @c global_location on integer indices).
   * @param spacing           Isotropic cell spacing along every axis (must be finite and > 0).
   */
  CARBON_HD constexpr Span(dense_index_3d haloed_extent,
                           dense_index_3d global_extent,
                           int64_t xy_slab_elements,
                           dense_index_t z_offset,
                           dense_index_t halo_z = 0,
                           BoundaryMode boundary_mode = BoundaryMode::Open,
                           float32_3d origin = {},
                           float spacing = 1.0F) noexcept
      : haloed_extent_(haloed_extent),
        global_extent_(global_extent),
        xy_slab_elements_(xy_slab_elements),
        z_offset_(z_offset),
        halo_z_(halo_z),
        boundary_mode_(boundary_mode),
        origin_(origin),
        spacing_(spacing) {}

  /**
   * Largest per-axis extent a span accepts. Leaves room for the widest @c int8_3d neighbour
   * offset so @c cell + offset in @ref neighbour_idx cannot overflow @ref dense_index_t.
   */
  static constexpr int64_t max_extent = std::numeric_limits<dense_index_t>::max() - 256;

#ifndef __CUDACC_RTC__
  /**
   * Host-side factory taking @c int64_t geometry. Throws @c std::overflow_error when a per-axis
   * value does not fit @ref dense_index_t: any component of @p haloed_extent or
   * @p global_extent, @p halo_z, or the global z range @c |z_offset| + haloed_extent.z must be
   * <= @ref max_extent. Same parameters as the constructor.
   */
  [[nodiscard]] static auto
  checked(int64_3d haloed_extent,
          int64_3d global_extent,
          int64_t xy_slab_elements,
          int64_t z_offset,
          int64_t halo_z = 0,
          BoundaryMode boundary_mode = BoundaryMode::Open,
          float32_3d origin = {},
          float spacing = 1.0F) -> Span {
    const auto narrow = [](int64_t v, const char* what) -> dense_index_t {
      if (v < -max_extent || v > max_extent) {
        throw std::overflow_error(std::string("dense::Span: ") + what + " = " + std::to_string(v) +
                                  " does not fit the 32-bit dense index (limit " +
                                  std::to_string(max_extent) + ")");
      }
      return static_cast<dense_index_t>(v);
    };
    const auto narrow_3d = [&](int64_3d v, const char* what) -> dense_index_3d {
      return {narrow(v.x, what), narrow(v.y, what), narrow(v.z, what)};
    };
    const int64_t z_reach = (z_offset < 0 ? -z_offset : z_offset) + haloed_extent.z;
    narrow(z_reach, "|z_offset| + haloed_extent.z");
    return Span(narrow_3d(haloed_extent, "haloed_extent"),
                narrow_3d(global_extent, "global_extent"), xy_slab_elements,
                narrow(z_offset, "z_offset"), narrow(halo_z, "halo_z"), boundary_mode, origin,
                spacing);
  }
#endif  // __CUDACC_RTC__

  /** Storage extent (includes halo layers on z when @ref halo_z is non-zero). */
  [[nodiscard]] CARBON_HD constexpr auto
  haloed_extent() const noexcept -> dense_index_3d {
    return haloed_extent_;
  }

  /** Full Cartesian grid extent shared by every slab. */
  [[nodiscard]] CARBON_HD constexpr auto
  global_extent() const noexcept -> dense_index_3d {
    return global_extent_;
  }

  /**
   * Owned-cell extent: @c (haloed.x, haloed.y, haloed.z - 2 * halo_z). Independent of
   * @ref DataView — this is the storage-side owned region and is the same for every view.
   * Use @ref iter_extent if you need the iteration shape for a specific @ref DataView.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  logic_extent() const noexcept -> dense_index_3d {
    return dense_index_3d(haloed_extent_.x, haloed_extent_.y, haloed_extent_.z - 2 * halo_z_);
  }

  /**
   * Iteration extent for @p view, i.e. the shape of the launch grid the user should iterate
   * over (paired with @ref set_and_validate to translate a thread (ix, iy, iz) into a
   * buffer-relative @ref Idx). @c x and @c y are always @c haloed_extent().x / .y; only @c z
   * differs by view, and the split is purely geometric — there is no special-casing on the
   * GPU/rank count, so @c "Internal + Boundary == Standard" holds in single- and multi-GPU
   * runs alike.
   *
   * Let @c B = halo_z() and @c Lz = logic_extent().z (owned z-thickness):
   *
   * - @c Standard: iteration extent z = @c Lz. Covers every owned cell exactly once.
   * - @c Internal: iteration extent z = @c max(Lz - 2 * B, 0). Covers the inner band of
   *   owned cells that does not depend on data outside the slab. With @c B == 0 this
   *   collapses to @c Standard.
   * - @c Boundary: iteration extent z = @c (B == 0) ? 0 : 2 * B. Covers the lower and upper
   *   bands of owned cells (one halo-thick slab on each side) that depend on neighbouring
   *   slab data through halo exchange. The two bands are folded into a single 1D
   *   thread-z domain @c [0, 2*B): threads with @c z < B map to the lower band, threads
   *   with @c z >= B map to the upper band. With @c B == 0 the band is empty.
   *
   * The ranges are non-overlapping, so dispatching Internal and Boundary back-to-back
   * (in any order) writes every owned cell exactly once — same coverage as a single
   * Standard launch. The owning @ref Dense rejects geometries with @c B > 0 && Lz < 2*B
   * at construction so the upper / lower bands cannot collide here.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  iter_extent(::carbon::DataView view) const noexcept -> dense_index_3d {
    const dense_index_t lz = haloed_extent_.z - 2 * halo_z_;
    switch (view) {
      case ::carbon::DataView::Standard:
        return dense_index_3d(haloed_extent_.x, haloed_extent_.y, lz);
      case ::carbon::DataView::Internal: {
        const dense_index_t inner = lz - 2 * halo_z_;
        return dense_index_3d(haloed_extent_.x, haloed_extent_.y, inner > 0 ? inner : 0);
      }
      case ::carbon::DataView::Boundary:
        return dense_index_3d(haloed_extent_.x, haloed_extent_.y, halo_z_ > 0 ? 2 * halo_z_ : 0);
    }
    return dense_index_3d(haloed_extent_.x, haloed_extent_.y, lz);
  }

  /** Elements per XY plane (pitch in elements), same for halo and owned layers. */
  [[nodiscard]] CARBON_HD constexpr auto
  xy_slab_elements() const noexcept -> int64_t {
    return xy_slab_elements_;
  }

  /** Global z-index of buffer-local @c z=0 (start of lower halo when @ref halo_z is non-zero). */
  [[nodiscard]] CARBON_HD constexpr auto
  z_offset() const noexcept -> dense_index_t {
    return z_offset_;
  }

  /** Halo thickness on each z side (0 when the grid carries no stencil). */
  [[nodiscard]] CARBON_HD constexpr auto
  halo_z() const noexcept -> dense_index_t {
    return halo_z_;
  }

  /** Boundary semantics this span was built with (propagated from the owning @c Dense). */
  [[nodiscard]] CARBON_HD constexpr auto
  boundary_mode() const noexcept -> BoundaryMode {
    return boundary_mode_;
  }

  /** Physical-space origin at global integer cell @c (0,0,0) (cell-corner convention). */
  [[nodiscard]] CARBON_HD constexpr auto
  origin() const noexcept -> float32_3d {
    return origin_;
  }

  /** Isotropic spacing between adjacent cell corners along @c x, @c y, and @c z. */
  [[nodiscard]] CARBON_HD constexpr auto
  spacing() const noexcept -> float {
    return spacing_;
  }

  /**
   * Contiguous element count for this slab's storage: @c haloed_extent().z layers times
   * @c xy_slab_elements() per layer. Matches the buffer sizing used by
   * @c Dense::newField (lower halo + owned + upper halo).
   */
  [[nodiscard]] CARBON_HD constexpr auto
  linear_storage_elements() const noexcept -> int64_t {
    return static_cast<int64_t>(haloed_extent_.z) * xy_slab_elements_;
  }

  /**
   * Canonical (cross-family) spelling for the per-component buffer pitch:
   * same value as the no-arg @ref linear_storage_elements above, named to
   * match @c block::Span::per_card_elements (carbon's "per cardinality
   * plane" terminology) and @c dense_disg::Span::per_card_elements . New
   * cross-grid code should prefer this spelling; the historical no-arg
   * @c linear_storage_elements stays as a source-compat alias.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  per_card_elements() const noexcept -> int64_t {
    return linear_storage_elements();
  }

  /**
   * Total per-slab buffer elements for @p components cardinality planes —
   * @c per_card_elements() * components . Mirrors the @c (int) -arity overload
   * on @c block::Span and @c dense_disg::Span so a generic kernel impl that
   * wants the full per-slab allocation size can spell it the same way across
   * grid families.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  linear_storage_elements(int components) const noexcept -> int64_t {
    return per_card_elements() * static_cast<int64_t>(components);
  }

  /**
   * Build an @ref Idx for local coordinates @p (ix, iy, iz). Typical use: pass indices derived
   * from @c blockIdx / @c threadIdx. The slab's z-origin is not carried on @ref Idx; use
   * @ref global_location on this span when global coordinates are needed.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  make_idx(dense_index_t ix,
           dense_index_t iy,
           dense_index_t iz) const noexcept -> Idx;

  /** Same as @ref make_idx(cell.x, cell.y, cell.z). */
  [[nodiscard]] CARBON_HD constexpr auto
  make_idx(dense_index_3d cell) const noexcept -> Idx;

  /**
   * Global location of @p idx within the grid: @c (cell.x, cell.y, cell.z + z_offset()).
   * Use @c .z on the result if only the global z is needed.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  global_location(const Idx& idx) const noexcept -> dense_index_3d;

  /**
   * Element offset (in units of @c T) from the start of a partition buffer to the cell at @p idx
   * for component @p component_id, using this span's SoA dense layout:
   * @c component_id * linear_storage_elements() + iz * xy_slab_elements() + iy * haloed_extent().x + ix.
   *
   * Matches Neon's @c dPartition::getPitch with its default pitch. No bounds checking.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  linear_offset(const Idx& idx,
                int component_id = 0) const noexcept -> int64_t;

  /**
   * Translate view-local coordinates @p (ix, iy, iz) into a buffer-relative @ref Idx for
   * @p view, without checking them against @c iter_extent(view). x and y are passed through
   * verbatim, while z is shifted into the owned / halo buffer layout for @p view:
   *
   * - @c Standard: @c bz = halo_z + iz.
   * - @c Internal: @c bz = 2 * halo_z + iz (skip past the halo plus the lower boundary band).
   * - @c Boundary: lower band (@c iz < halo_z) → @c bz = halo_z + iz; upper band
   *   (@c iz >= halo_z) → @c bz = (Lz - halo_z) + iz, where @c Lz is @c logic_extent().z.
   *
   * The result is defined only for coordinates inside @c iter_extent(view); use
   * @ref set_and_validate when that is not already guaranteed.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  set(::carbon::DataView view,
      dense_index_t ix,
      dense_index_t iy,
      dense_index_t iz) const noexcept -> Idx;

  /**
   * Translate a launch-grid thread @p (ix, iy, iz) into a buffer-relative @ref Idx for @p view
   * and report whether the thread falls inside @c iter_extent(view). Mirrors Neon's
   * @c dSpan::setAndValidate.
   *
   * The returned @c Idx is the one @ref set builds, in the same buffer-relative coordinate
   * system as @ref linear_offset / @ref global_location.
   *
   * The @c valid flag in the returned @ref ValidatedIdx is @c true iff every component of
   * @c (ix, iy, iz) is within @c iter_extent(view); kernels should early-out on a @c false
   * return. With @c halo_z == 0 the Boundary path produces no valid threads (its iteration
   * extent is zero on z).
   */
  [[nodiscard]] CARBON_HD constexpr auto
  set_and_validate(::carbon::DataView view,
                   dense_index_t ix,
                   dense_index_t iy,
                   dense_index_t iz) const noexcept -> ValidatedIdx;

private:
  /** Component-0 element address of @p cell: @c z * xy_slab + y * haloed.x + x. */
  [[nodiscard]] CARBON_HD constexpr auto
  cell_offset_(dense_index_3d cell) const noexcept -> int64_t {
    return static_cast<int64_t>(cell.z) * xy_slab_elements_ +
           static_cast<int64_t>(cell.y) * static_cast<int64_t>(haloed_extent_.x) +
           static_cast<int64_t>(cell.x);
  }
};

[[nodiscard]] CARBON_HD constexpr auto
Span::make_idx(dense_index_t ix,
               dense_index_t iy,
               dense_index_t iz) const noexcept -> Idx {
  return make_idx(dense_index_3d{ix, iy, iz});
}

[[nodiscard]] CARBON_HD constexpr auto
Span::make_idx(dense_index_3d cell) const noexcept -> Idx {
  return Idx(cell, cell_offset_(cell));
}

[[nodiscard]] CARBON_HD constexpr auto
Span::global_location(const Idx& idx) const noexcept -> dense_index_3d {
  const dense_index_3d cell = idx.cell();
  return {cell.x, cell.y, cell.z + z_offset_};
}

[[nodiscard]] CARBON_HD constexpr auto
Span::linear_offset(const Idx& idx,
                    int component_id) const noexcept -> int64_t {
#ifndef NDEBUG
  assert(idx.offset() == cell_offset_(idx.cell()));
#endif
  return static_cast<int64_t>(component_id) * linear_storage_elements() + idx.offset();
}

[[nodiscard]] CARBON_HD constexpr auto
Span::set(::carbon::DataView view,
          dense_index_t ix,
          dense_index_t iy,
          dense_index_t iz) const noexcept -> Idx {
  dense_index_t bz = 0;
  switch (view) {
    case ::carbon::DataView::Standard:
      bz = halo_z_ + iz;
      break;
    case ::carbon::DataView::Internal:
      bz = 2 * halo_z_ + iz;
      break;
    case ::carbon::DataView::Boundary: {
      const dense_index_t lz = haloed_extent_.z - 2 * halo_z_;
      bz = (iz < halo_z_) ? (halo_z_ + iz) : (lz - halo_z_ + iz);
      break;
    }
  }
  return make_idx(ix, iy, bz);
}

[[nodiscard]] CARBON_HD constexpr auto
Span::set_and_validate(::carbon::DataView view,
                       dense_index_t ix,
                       dense_index_t iy,
                       dense_index_t iz) const noexcept -> ValidatedIdx {
  const dense_index_3d ext = iter_extent(view);
  const bool ok = (ix >= 0 && iy >= 0 && iz >= 0 && ix < ext.x && iy < ext.y && iz < ext.z);
  return ValidatedIdx{set(view, ix, iy, iz), ok};
}

/**
 * Result of resolving a neighbour offset against a @c Span: the neighbour's @c Idx and a
 * @c valid flag indicating whether the neighbour is reachable (inside the global Cartesian grid
 * in @c Open mode, inside the buffer in @c PeriodicZ mode). Internal helper struct for
 * @ref neighbour_idx; not part of the user-facing API.
 */
struct NeighbourIdx {
  Idx idx{};
  bool valid{false};
};

/**
 * Internal helper: resolve @p (idx + offset) against @p span and report whether the result is
 * reachable. The shape-and-bounds half of @c Partition::neighbour, factored out so the
 * partition's @c neighbour() member is purely the data-access half (pointer dereference +
 * SoA stride math via @c Span::linear_offset).
 *
 * One unsigned compare per axis with a non-zero offset (the rule of Neon's @c dGrid):
 * - @b x and @b y: @c (cell + offset) must be inside @c span.haloed_extent(), which is also the
 *   global extent on those axes (no x/y halos).
 * - @b z, @c Open: @c gz = bz + span.z_offset() must lie in @c [0, span.global_extent().z).
 *   No separate buffer test is needed: a neighbour inside the global grid is either owned or in
 *   a halo plane filled by the exchange, and one outside it lies past a domain face.
 * - @b z, @c PeriodicZ: @c bz must lie in @c [0, span.haloed_extent().z).
 * - An axis whose offset is zero stays on the centre cell and is not tested.
 *
 * Preconditions (asserted in debug builds):
 * - @p idx is an owned cell, as produced by @c Span::set / @c set_and_validate .
 * - The stencil reach does not exceed @c halo_z: every neighbour inside the global grid is
 *   inside the buffer. @c Dense sizes @c halo_z from its @c Stencil, so a kernel that stays
 *   within its declared stencil satisfies this; reading further on a multi-slab grid is
 *   undefined behaviour in release builds.
 *
 * Lives at namespace scope (not on @c Span) so the Span class's public surface stays minimal;
 * grid families that need different resolution semantics (block grids, sparse grids) provide
 * their own @c neighbour_idx overload taking their own @c Span and @c Idx types and ADL picks
 * the right one inside their family's @c Partition.
 *
 * Boundary modes are chosen at compile time by @p Mode, which must match the span's
 * @c boundary_mode() (asserted in debug builds where the two modes disagree):
 * - @c BoundaryMode::Open (default): out-of-domain reads return @c valid = false (no
 *   neighbour); z is tested against the global grid only.
 * - @c BoundaryMode::PeriodicZ: the z-axis wraps. A halo cell whose global z lies outside
 *   @c [0, global_extent.z) is still reachable because the halo exchange has filled it with
 *   the wrapped data; we accept the buffer-local @c bz and return @c valid = true. (X and Y
 *   stay Open: carbon's storage is z-haloed only, so x/y out-of-domain reads remain invalid.)
 */
template <::carbon::BoundaryMode Mode = ::carbon::BoundaryMode::Open>
[[nodiscard]] CARBON_HD constexpr auto
neighbour_idx(const Span& span,
              const Idx& idx,
              ::carbon::int8_3d offset) noexcept -> NeighbourIdx {
  // One unsigned compare per axis covers both 0 <= b and b < n (n >= 0).
  const auto in_range = [](dense_index_t b, dense_index_t n) {
    using U = std::make_unsigned_t<dense_index_t>;
    return static_cast<U>(b) < static_cast<U>(n);
  };
  const dense_index_3d cell = idx.cell();
  const dense_index_3d haloed = span.haloed_extent();
  const dense_index_t global_z = span.global_extent().z;
  const dense_index_t bx = cell.x + offset.x;
  const dense_index_t by = cell.y + offset.y;
  const dense_index_t bz = cell.z + offset.z;
  const bool in_global_z = in_range(bz + span.z_offset(), global_z);
#ifndef NDEBUG
  assert(in_range(cell.x, haloed.x) && in_range(cell.y, haloed.y) &&
         in_range(cell.z + span.z_offset(), global_z) && "neighbour_idx: idx is not an owned cell");
  assert((!in_global_z || in_range(bz, haloed.z)) && "neighbour_idx: stencil reach exceeds halo_z");
  // Outside the global z range Open and PeriodicZ disagree, so the mode must match the span.
  assert((in_global_z || span.boundary_mode() == Mode) &&
         "neighbour_idx: Mode does not match span.boundary_mode()");
#endif
  bool z_ok = false;
  if constexpr (Mode == ::carbon::BoundaryMode::Open) {
    z_ok = in_global_z;
  } else {
    // The halo exchange has wrapped the data into the halo planes, so the buffer is the domain.
    z_ok = in_range(bz, haloed.z);
  }
  const bool x_ok = offset.x == 0 || in_range(bx, haloed.x);
  const bool y_ok = offset.y == 0 || in_range(by, haloed.y);
  if (!x_ok || !y_ok || (offset.z != 0 && !z_ok)) {
    return {};
  }
  const int64_t ngh_offset = idx.offset() + static_cast<int64_t>(offset.x) +
                             static_cast<int64_t>(offset.y) * static_cast<int64_t>(haloed.x) +
                             static_cast<int64_t>(offset.z) * span.xy_slab_elements();
  return NeighbourIdx{Idx({bx, by, bz}, ngh_offset), true};
}

}  // namespace carbon::detail::dense
