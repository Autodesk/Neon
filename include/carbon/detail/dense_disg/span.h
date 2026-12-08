#pragma once

#include <carbon/boundary_mode.h>
#include <carbon/data_view.h>
#include <carbon/detail/dense_disg/idx.h>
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

namespace carbon::detail::dense_disg {

/**
 * Result of @ref Span::set_and_validate : a buffer-relative @ref Idx (with the disg region
 * fields already populated) and a flag indicating whether the originating launch-grid
 * thread fell inside @c iter_extent(view) . Aliased to the cross-family
 * @c carbon::detail::Validated template so every grid family's value-returning
 * @c set_and_validate shares the same return carrier shape (see
 * @c detail/validated_idx.h ); the local @c ValidatedIdx spelling is preserved
 * as a source-compat alias.
 */
using ValidatedIdx = ::carbon::detail::Validated<Idx>;

/**
 * Layout of one GPU's @b disaggregated dense subvolume. Mirrors Neon's @c dSpan (under
 * @c Neon-disg/libNeonDomain/include/Neon/domain/details/dGridDisg/dSpan.h ) and pairs with
 * @ref Idx + @ref Partition to form the disg port of carbon's dense primitives.
 *
 * @par Disaggregated z layout
 *
 * Each slab's storage is split into five physically disjoint z-regions, indexed below in
 * the @b owned-after-shift coordinate system (the haloed-buffer z system, where buffer-z=0
 * is the lower ghost):
 *
 * @code
 *   region            firstZ  zDim                 storage span (in xy planes)
 *   ---------------   ------  -------------------  ----------------------------------
 *   Lower ghost       0       1                    [0           ,   C            )
 *   Down boundary     1       1                    [   C        ,  2C            )
 *   Internal          2       Lz - 2               [  2C        ,  2C + C(Lz-2)  )
 *   Up boundary       Lz      1                    [Lz·C        ,  Lz·C + C      )
 *   Upper ghost       Lz+1    1                    [(Lz+1)·C    , (Lz+1)·C + C   )
 * @endcode
 *
 * where @c Lz is the @b owned z-thickness ( @c haloed_extent.z - 2·halo_z , equivalently
 * Neon's @c mMaxZInDomain ) and @c C is the per-cell component count. The total storage
 * is @c (Lz + 2)·C·xy_pitch elements per slab — same byte count as the aggregated dense
 * grid, just regrouped: each region's data is laid out per-cardinality, so the internal
 * block becomes a card-major SoA while the thin boundary / ghost slabs stay AoS-like.
 *
 * The pitch formula consumed by @ref Partition is:
 * @code
 *   addr = idx.offset_local_no_card()
 *        + xy_pitch * (idx.region_first_z() * components + card * idx.region_z_dim())
 * @endcode
 * mirroring Neon's @c dPartition::getPitch with its default pitch.
 *
 * @par Hard invariants
 *
 * The disg layout pins both the ghost radius and the boundary radius to 1 (the block
 * decomposition above does not generalise to thicker boundaries without changing the
 * region count). @c set_and_validate and @ref linear_offset assume @c halo_z == 1 ;
 * carbon's owning grid wrapper enforces this at construction.
 *
 * Per-axis quantities (extents, @c z_offset, @c halo_z, the cell on @ref Idx) are
 * @ref dense_index_t . Only @c xy_slab_elements and the element offsets derived from it
 * are @c int64_t . Build spans from host-side @c int64_t values through @ref checked .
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
  /** Both ghost radius and boundary radius are pinned to 1 for the disaggregated layout. */
  static constexpr dense_index_t ghost_radius = 1;
  static constexpr dense_index_t boundary_radius = 1;

  /**
   * Largest per-axis extent a span accepts. Leaves room for an @c int8_3d neighbour
   * offset so @c cell + offset in @ref neighbour_idx cannot overflow @ref dense_index_t.
   */
  static constexpr int64_t max_extent = std::numeric_limits<dense_index_t>::max() - 256;

  CARBON_HD constexpr Span() noexcept = default;

  /**
   * @param haloed_extent     Storage extent: @c (owned.x, owned.y, owned.z + 2 * halo_z) .
   *                          @c halo_z must equal @ref ghost_radius (the only supported
   *                          radius in the disaggregated layout).
   * @param global_extent     Full Cartesian grid extent shared by every slab.
   * @param xy_slab_elements  Elements per XY plane (pitch in elements). Equals
   *                          @c haloed_extent.x * haloed_extent.y for the canonical
   *                          single-buffer layout.
   * @param z_offset          Global z-index of buffer-local @c z=0 (start of the lower
   *                          ghost slab).
   * @param halo_z            Halo thickness on each z side. Must equal @ref ghost_radius .
   * @param boundary_mode     Boundary semantics propagated from the owning grid; consumed
   *                          by the @c HaloDisg adjacency builder (PeriodicZ pairs the
   *                          top slab's upper face with the bottom slab's lower face) and
   *                          reserved for a future @c Partition::neighbour overload —
   *                          today @c dense_disg::Partition is read/write-only.
   * @param origin            Physical-space origin of global cell @c (0,0,0)'s corner.
   * @param spacing           Isotropic cell spacing (finite and > 0).
   */
  CARBON_HD constexpr Span(dense_index_3d haloed_extent,
                           dense_index_3d global_extent,
                           int64_t xy_slab_elements,
                           dense_index_t z_offset,
                           dense_index_t halo_z = ghost_radius,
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

#ifndef __CUDACC_RTC__
  /**
   * Host-side factory taking @c int64_t geometry. Throws @c std::overflow_error when a
   * per-axis value does not fit @ref dense_index_t : any component of @p haloed_extent or
   * @p global_extent , @p halo_z , or the global z range @c |z_offset| + haloed_extent.z
   * must be <= @ref max_extent . Same parameters as the constructor.
   */
  [[nodiscard]] static auto
  checked(int64_3d haloed_extent,
          int64_3d global_extent,
          int64_t xy_slab_elements,
          int64_t z_offset,
          int64_t halo_z = ghost_radius,
          BoundaryMode boundary_mode = BoundaryMode::Open,
          float32_3d origin = {},
          float spacing = 1.0F) -> Span {
    const auto narrow = [](int64_t v, const char* what) -> dense_index_t {
      if (v < -max_extent || v > max_extent) {
        throw std::overflow_error(
            std::string("dense_disg::Span: ") + what + " = " + std::to_string(v) +
            " does not fit the 32-bit dense index (limit " + std::to_string(max_extent) + ")");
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

  [[nodiscard]] CARBON_HD constexpr auto
  haloed_extent() const noexcept -> dense_index_3d {
    return haloed_extent_;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  global_extent() const noexcept -> dense_index_3d {
    return global_extent_;
  }

  /** Owned-cell extent (Lz on z): @c (haloed.x, haloed.y, haloed.z - 2 * halo_z) . */
  [[nodiscard]] CARBON_HD constexpr auto
  logic_extent() const noexcept -> dense_index_3d {
    return dense_index_3d(haloed_extent_.x, haloed_extent_.y, haloed_extent_.z - 2 * halo_z_);
  }

  /**
   * Iteration extent for @p view , i.e. the shape of the launch grid the user should
   * iterate over. Mirrors Neon's @c dGrid_imp.h population of @c span.mSpanDim per
   * @c DataView : Standard covers every owned slab, Internal covers the inner band that
   * is independent of neighbour data ( @c Lz - 2·boundary_radius ), and Boundary covers
   * exactly the two boundary slabs ( @c 2·boundary_radius ).
   *
   * @c Internal + @c Boundary together cover every owned cell exactly once, same as a
   * single @c Standard launch.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  iter_extent(::carbon::DataView view) const noexcept -> dense_index_3d {
    const dense_index_t lz = haloed_extent_.z - 2 * halo_z_;
    switch (view) {
      case ::carbon::DataView::Standard:
        return dense_index_3d(haloed_extent_.x, haloed_extent_.y, lz);
      case ::carbon::DataView::Internal: {
        const dense_index_t inner = lz - 2 * boundary_radius;
        return dense_index_3d(haloed_extent_.x, haloed_extent_.y, inner > 0 ? inner : 0);
      }
      case ::carbon::DataView::Boundary:
        return dense_index_3d(haloed_extent_.x, haloed_extent_.y, 2 * boundary_radius);
    }
    return dense_index_3d(haloed_extent_.x, haloed_extent_.y, lz);
  }

  [[nodiscard]] CARBON_HD constexpr auto
  xy_slab_elements() const noexcept -> int64_t {
    return xy_slab_elements_;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  z_offset() const noexcept -> dense_index_t {
    return z_offset_;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  halo_z() const noexcept -> dense_index_t {
    return halo_z_;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  boundary_mode() const noexcept -> BoundaryMode {
    return boundary_mode_;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  origin() const noexcept -> float32_3d {
    return origin_;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  spacing() const noexcept -> float {
    return spacing_;
  }

  /**
   * Total storage elements per slab: @c (Lz + 2) * components * xy_slab_elements() ,
   * matching the five-region map in the class docs. Multiply by @c sizeof(T) for bytes.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  linear_storage_elements(int components) const noexcept -> int64_t {
    return per_card_elements() * static_cast<int64_t>(components);
  }

  /**
   * Canonical (cross-family) spelling for the per-component buffer pitch:
   * @c haloed_extent_.z * xy_slab_elements_ , i.e. one cardinality plane's
   * worth of storage. Matches @c block::Span::per_card_elements and
   * @c dense::Span::per_card_elements ; new cross-grid code should prefer
   * this spelling over computing @c linear_storage_elements(1) .
   */
  [[nodiscard]] CARBON_HD constexpr auto
  per_card_elements() const noexcept -> int64_t {
    return static_cast<int64_t>(haloed_extent_.z) * xy_slab_elements_;
  }

  /**
   * Global location of @p idx within the grid: @c (cell.x, cell.y, cell.z + z_offset()) .
   * Note that the cell's @c z is in the haloed-buffer coordinate system, so adding
   * @c z_offset() lands directly in global coordinates.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  global_location(const Idx& idx) const noexcept -> dense_index_3d;

  /**
   * Element offset (in units of @c T ) from the start of a partition buffer to the cell
   * at @p idx for component @p component_id , using the disaggregated pitch:
   * @code
   *   addr = idx.offset_local_no_card()
   *        + xy_slab_elements() * (idx.region_first_z() * components
   *                                + component_id * idx.region_z_dim());
   * @endcode
   * Mirrors Neon's @c dPartition::getPitch . No bounds checking.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  linear_offset(const Idx& idx,
                int components,
                int component_id = 0) const noexcept -> int64_t;

  /**
   * Translate a launch-grid thread @p (ix, iy, iz) into a buffer-relative @ref Idx for
   * @p view and report whether the thread falls inside @c iter_extent(view) . Mirrors
   * Neon's @c dSpan::setAndValidate verbatim, including the per-region precomputation
   * of @c offset_local_no_card / @c region_first_z / @c region_z_dim that
   * @ref Partition::read consumes. Boundary semantics:
   *
   * - @c Standard: @c iz ∈ [0, Lz) ; the cell is shifted to buffer-z @c iz + 1 . If the
   *   resulting buffer-z lies strictly inside the internal band ( @c bz > 1 && bz < Lz )
   *   the cell maps into the internal SoA region; otherwise it maps into the down /
   *   up boundary slab.
   * - @c Internal: @c iz ∈ [0, Lz - 2) ; the cell is shifted to buffer-z @c iz + 2 and
   *   always maps into the internal SoA region.
   * - @c Boundary: @c iz ∈ [0, 2) ; @c iz == 0 maps to the down boundary ( @c bz = 1 ),
   *   @c iz == 1 maps to the up boundary ( @c bz = Lz ).
   *
   * The returned @ref Idx is in the same buffer-relative coordinate system as
   * @ref linear_offset / @ref global_location .
   */
  [[nodiscard]] CARBON_HD constexpr auto
  set_and_validate(::carbon::DataView view,
                   dense_index_t ix,
                   dense_index_t iy,
                   dense_index_t iz) const noexcept -> ValidatedIdx;
};

[[nodiscard]] CARBON_HD constexpr auto
Span::global_location(const Idx& idx) const noexcept -> dense_index_3d {
  const dense_index_3d cell = idx.cell();
  return {cell.x, cell.y, cell.z + z_offset_};
}

[[nodiscard]] CARBON_HD constexpr auto
Span::linear_offset(const Idx& idx,
                    int components,
                    int component_id) const noexcept -> int64_t {
  return idx.offset_local_no_card() +
         xy_slab_elements_ *
             (static_cast<int64_t>(idx.region_first_z()) * components +
              static_cast<int64_t>(component_id) * static_cast<int64_t>(idx.region_z_dim()));
}

/**
 * Result of resolving a neighbour offset against a disg @c Span : the neighbour's
 * disaggregated @ref Idx (with the per-region fields populated) and a @c valid flag
 * indicating whether the neighbour is reachable (inside the global Cartesian grid in
 * @c Open mode, inside the buffer in @c PeriodicZ mode). Internal helper struct; not
 * part of the user-facing API.
 */
struct NeighbourIdx {
  Idx idx{};
  bool valid{false};
};

/**
 * Internal helper: resolve @p (idx + offset) against @p span and report whether the
 * result is reachable, populating the disaggregated-pitch metadata on the resulting
 * @ref Idx so @ref Partition::read works without an extra recomputation. Same reachability
 * rule as @c carbon::detail::dense::neighbour_idx ; afterwards the buffer-z is classified
 * into a region and @c offset_local_no_card / @c region_first_z / @c region_z_dim are filled.
 *
 * One unsigned compare per axis with a non-zero offset:
 * - @b x and @b y: @c (cell + offset) must be inside @c span.haloed_extent() , which is also
 *   the global extent on those axes (no x/y halos).
 * - @b z, @c Open: @c gz = bz + span.z_offset() must lie in @c [0, span.global_extent().z) .
 *   A neighbour inside the global grid is either owned or in a halo plane filled by the
 *   exchange; one outside it lies past a domain face.
 * - @b z, @c PeriodicZ: @c bz must lie in @c [0, span.haloed_extent().z) . The halo exchange
 *   has wrapped the data into those planes.
 * - An axis whose offset is zero stays on the centre cell and is not tested.
 *
 * @p Mode is the compile-time boundary mode and must match @c span.boundary_mode() (asserted
 * in debug builds where the two disagree). The default is @c Open . Preconditions, asserted
 * in debug builds: @p idx is an owned cell, and the stencil reach does not exceed @c halo_z .
 * Reading further on a multi-slab grid is undefined in release builds.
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
  assert((in_global_z || span.boundary_mode() == Mode) &&
         "neighbour_idx: Mode does not match span.boundary_mode()");
#endif
  bool z_ok = false;
  if constexpr (Mode == ::carbon::BoundaryMode::Open) {
    z_ok = in_global_z;
  } else {
    z_ok = in_range(bz, haloed.z);
  }
  const bool x_ok = offset.x == 0 || in_range(bx, haloed.x);
  const bool y_ok = offset.y == 0 || in_range(by, haloed.y);
  if (!x_ok || !y_ok || (offset.z != 0 && !z_ok)) {
    return {};
  }
  // Classify bz into the five-region map (see Span class docs). lz here is the owned
  // z-thickness ( @c haloed.z - 2 * halo_z ) — the buffer-z range is @c [0, lz + 2) .
  const dense_index_t lz = haloed.z - 2 * span.halo_z();
  int64_t offset_local_no_card =
      static_cast<int64_t>(bx) + static_cast<int64_t>(by) * static_cast<int64_t>(haloed.x);
  int32_t region_first_z = bz;
  int32_t region_z_dim = 1;
  if (bz > 1 && bz < lz) {
    region_first_z = 2;
    region_z_dim = lz - 2;
    offset_local_no_card += static_cast<int64_t>(bz - 2) * span.xy_slab_elements();
  }
  return NeighbourIdx{Idx(bx, by, bz, offset_local_no_card, region_first_z, region_z_dim), true};
}

/**
 * Internal helper: build the disaggregated @ref Idx for @p (idx + offset) with @b no
 * validity check. Twin of @ref neighbour_idx minus the buffer-bounds and global-domain
 * tests — the caller guarantees the neighbour is in-buffer (e.g. via a precomputed wall
 * mask). Backs @c Partition::read_pull so a pull-stream kernel can address the shifted
 * cell branch-free while still going through the correct five-region pitch classification
 * (the classification itself is inherent to the disg layout, not extra per-neighbour work).
 */
[[nodiscard]] CARBON_HD constexpr auto
pull_idx(const Span& span,
         const Idx& idx,
         ::carbon::int8_3d offset) noexcept -> Idx {
  const dense_index_3d cell = idx.cell();
  const dense_index_3d haloed = span.haloed_extent();
  const dense_index_t bx = cell.x + offset.x;
  const dense_index_t by = cell.y + offset.y;
  const dense_index_t bz = cell.z + offset.z;
  const dense_index_t lz = haloed.z - 2 * span.halo_z();
  int64_t offset_local_no_card =
      static_cast<int64_t>(bx) + static_cast<int64_t>(by) * static_cast<int64_t>(haloed.x);
  int32_t region_first_z = bz;
  int32_t region_z_dim = 1;
  if (bz > 1 && bz < lz) {
    region_first_z = 2;
    region_z_dim = lz - 2;
    offset_local_no_card += static_cast<int64_t>(bz - 2) * span.xy_slab_elements();
  }
  return Idx(bx, by, bz, offset_local_no_card, region_first_z, region_z_dim);
}

[[nodiscard]] CARBON_HD constexpr auto
Span::set_and_validate(::carbon::DataView view,
                       dense_index_t ix,
                       dense_index_t iy,
                       dense_index_t iz) const noexcept -> ValidatedIdx {
  const dense_index_3d ext = iter_extent(view);
  const bool ok = (ix >= 0 && iy >= 0 && iz >= 0 && ix < ext.x && iy < ext.y && iz < ext.z);
  const dense_index_t lz = haloed_extent_.z - 2 * halo_z_;
  const dense_index_t xy = haloed_extent_.x;
  const int64_t xy_off =
      static_cast<int64_t>(ix) + static_cast<int64_t>(iy) * static_cast<int64_t>(xy);

  dense_index_t bz = 0;
  int64_t offset_local_no_card = 0;
  int32_t region_first_z = 0;
  int32_t region_z_dim = 1;

  switch (view) {
    case ::carbon::DataView::Standard: {
      bz = iz + ghost_radius;
      offset_local_no_card = xy_off;
      region_first_z = bz;
      region_z_dim = 1;
      if (bz > 1 && bz < lz) {
        region_first_z = 2;
        region_z_dim = lz - 2;
        offset_local_no_card += static_cast<int64_t>(bz - 2) * xy_slab_elements_;
      }
      break;
    }
    case ::carbon::DataView::Internal: {
      bz = iz + 2;
      region_first_z = 2;
      region_z_dim = lz - 2;
      offset_local_no_card = xy_off + static_cast<int64_t>(iz) * xy_slab_elements_;
      break;
    }
    case ::carbon::DataView::Boundary: {
      bz = (iz == 0) ? 1 : lz;
      region_first_z = bz;
      region_z_dim = 1;
      offset_local_no_card = xy_off;
      break;
    }
  }

  return ValidatedIdx{Idx(ix, iy, bz, offset_local_no_card, region_first_z, region_z_dim), ok};
}

}  // namespace carbon::detail::dense_disg
