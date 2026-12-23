#pragma once

#include <carbon/boundary_mode_distributed.h>
#include <carbon/cuda_annotation.h>
#include <carbon/data_view.h>
#include <carbon/detail/validated_idx.h>
#include <carbon/floating3d.h>
#include <carbon/integer3d.h>

#include <carbon/process_grid.h>

#include <cassert>
#include <cstdint>
#include <limits>
#ifndef __CUDACC_RTC__
#include <stdexcept>
#include <string>
#endif
#include <type_traits>

namespace carbon::detail::dense_distributed {

/**
 * Per-axis index type, shared with @c carbon::detail::dense : extents, cell coordinates, chunk
 * offsets, halos and neighbour candidates. Memory offsets and element counts are @c int64_t;
 * widen every term to @c int64_t before multiplying. Spans whose per-axis values do not fit are
 * rejected on the host by @c Span::checked.
 */
using dense_index_t = std::int32_t;
using dense_index_3d = Integer3d<dense_index_t>;

/**
 * Buffer-relative cell coordinates @c (ix, iy, iz) plus the component-0 element offset of that
 * cell in the chunk buffer: @c lead_pad + cell.z * xy_slab_elements + cell.y * y_stride + cell.x .
 * Same layout as @c dense::Idx . The offset is valid for every field of the partition (pitch is
 * grid-level); component @c c adds @c c * linear_storage_elements() . Only @ref Span constructs
 * @c Idx so the offset cannot go stale relative to the cell.
 */
class Idx {
  dense_index_3d cell_{};
  int64_t offset_{};

public:
  CARBON_HD constexpr Idx() noexcept = default;

  /**
   * @p cell is buffer-relative; @p offset is its component-0 element address in the buffer.
   * Prefer @c Span::make_idx / @c Span::set_and_validate over building this by hand.
   */
  CARBON_HD constexpr Idx(dense_index_3d cell,
                          int64_t offset) noexcept
      : cell_(cell),
        offset_(offset) {}

  [[nodiscard]] CARBON_HD constexpr auto
  cell() const noexcept -> dense_index_3d {
    return cell_;
  }

  /** Component-0 element offset of @ref cell in the chunk buffer. */
  [[nodiscard]] CARBON_HD constexpr auto
  offset() const noexcept -> int64_t {
    return offset_;
  }
};

static_assert(sizeof(Idx) == 24,
              "dense_distributed::Idx is a 32-bit cell plus a 64-bit offset");

/**
 * Result of @ref Span::set_and_validate: the buffer-relative @ref Idx and a flag indicating
 * whether the originating launch-grid thread fell inside @c iter_extent(view). Aliased to the
 * cross-family @c carbon::detail::Validated template (see
 * @c include/carbon/detail/validated_idx.h ) so every grid family's
 * value-returning @c set_and_validate shares the same return carrier shape;
 * the local @c ValidatedIdx spelling is preserved as a source-compat alias.
 */
using ValidatedIdx = ::carbon::detail::Validated<Idx>;

/** Compile-time storage-map selector for device-kernel specialisation. */
enum class StorageKind : uint8_t {
  Slab = 0,
  Pencil = 1,
  Brick = 2
};

/**
 * Box of owned cells, in @b buffer-relative coordinates, that one kernel launch iterates over.
 *
 * A @ref DataView is realised on the host as one (Standard, Internal) or several (Boundary)
 * windows; the kernel itself never sees the view. @c origin is the buffer coordinate of the
 * box's first cell and @c extent its size; an axis with a non-positive extent makes the box empty.
 */
struct ViewWindow {
  dense_index_3d origin{};
  dense_index_3d extent{};

  [[nodiscard]] CARBON_HD constexpr auto
  empty() const noexcept -> bool {
    return extent.x <= 0 || extent.y <= 0 || extent.z <= 0;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  volume() const noexcept -> int64_t {
    return empty() ? 0
                   : static_cast<int64_t>(extent.x) * static_cast<int64_t>(extent.y) *
                         static_cast<int64_t>(extent.z);
  }
};

/** Up to six non-empty, pairwise-disjoint @ref ViewWindow boxes (the Boundary shell needs six). */
struct ViewWindowSet {
  static constexpr int kMaxWindows = 6;
  ViewWindow windows[kMaxWindows]{};
  int count{0};

  /** Append @p w unless it is empty. */
  CARBON_HD constexpr void
  push(const ViewWindow& w) noexcept {
    if (!w.empty() && count < kMaxWindows) {
      windows[count++] = w;
    }
  }

  [[nodiscard]] CARBON_HD constexpr auto
  total_volume() const noexcept -> int64_t {
    int64_t v = 0;
    for (int i = 0; i < count; ++i) {
      v += windows[i].volume();
    }
    return v;
  }
};

/**
 * The Boundary shell as six disjoint boxes over the owned extent. Per axis the low / high band
 * thickness is clamped so the two never overlap (a chunk thinner than @c 2 * halo is shell
 * entirely and @c Internal is empty). Box order: Z-low, Z-high (full XY); Y-low, Y-high
 * (full X, middle Z); X-low, X-high (middle Y, middle Z).
 */
struct ShellBands {
  dense_index_3d lo{};
  dense_index_3d hi{};
  int64_t vol[6]{};
  int64_t prefix[7]{};
  int64_t total{0};
};

/**
 * Layout of one GPU's dense subvolume expressed in @b storage (haloed) terms: per-axis haloed
 * extent, elements per XY plane (pitch in elements), global coordinate where the chunk's storage
 * starts, and the halo thickness on each axis.
 *
 * Convention:
 * - @c haloed_extent() is the full storage extent, equal to
 *   @c owned + 2 * halo() component-wise. When the grid has no stencil, @c halo() is zero and
 *   @c haloed_extent() equals @ref logic_extent().
 * - @c offset() is the @b buffer origin: buffer-local @c (0,0,0) maps to global
 *   @c offset(); the lower halo on each axis occupies @c [offset(), offset() + halo()), owned
 *   cells follow, and the upper halo the remaining @c halo() layers.
 * - @c xy_slab_elements() is the number of T-sized elements between two adjacent z planes in
 *   the haloed buffer. It is at least @c haloed_extent().x * haloed_extent().y ; halos are
 *   included in the extent. When storage padding is active ( @ref LayoutOptions::pad_rows or
 *   brick auto-padding via @ref LayoutOptions::auto_pad_brick ) it is
 *   @c y_stride() * haloed_extent().y , with each row rounded up to the requested alignment.
 * - @c global_extent() is the full Cartesian grid extent shared by every chunk. It is needed to
 *   distinguish, in @c Partition::neighbour, an in-buffer halo cell that maps to a real global
 *   cell (interior chunk boundary) from one that lies outside the global domain (an open face).
 *
 * Kernels that iterate owned cells should drive their loop bounds from @ref logic_extent().
 * Pointer math (@ref linear_offset, @ref linear_storage_elements) uses the haloed view.
 *
 * Per-axis quantities (extents, offset, halo, window) are @ref dense_index_t; the pitches and the
 * element offsets/counts derived from them are @c int64_t. Build spans from host-side @c int64_t
 * values through @ref checked, which guarantees that every intermediate of @ref neighbour_idx
 * and @ref global_location also fits @ref dense_index_t.
 */
class Span {
  dense_index_3d haloed_extent_{};
  dense_index_3d global_extent_{};
  int64_t xy_slab_elements_{};
  int64_t y_stride_{};
  int64_t component_stride_{};
  int64_t lead_pad_{};
  dense_index_3d offset_{};
  dense_index_3d halo_{};
  // Per-axis buffer range [valid_lo_, valid_lo_ + valid_extent_) a neighbour may land in (see
  // neighbour_idx). Derived from the fields above at construction.
  dense_index_3d valid_lo_{};
  dense_index_3d valid_extent_{};
  BoundaryModeDistributed boundary_mode_{BoundaryModeDistributed::Open};
  bool legacy_slab_{false};
  float32_3d origin_{};
  float spacing_{1.0F};
  StorageKind kind_{StorageKind::Brick};
  // Box this span instance iterates over. Defaults to the Standard window (all owned cells); the
  // launcher swaps it per launch via with_window(). Carried *in the span* (not as a separate kernel
  // argument) because that is the encoding ptxas turns into the leanest address math -- see
  // dense_grid_kernel.
  dense_index_3d window_origin_{};
  dense_index_3d window_extent_{};

public:
  CARBON_HD constexpr Span() noexcept = default;

  CARBON_HD constexpr Span(dense_index_3d haloed_extent,
                           dense_index_3d global_extent,
                           int64_t xy_slab_elements,
                           dense_index_3d offset,
                           dense_index_3d halo = {},
                           BoundaryModeDistributed boundary_mode = BoundaryModeDistributed::Open,
                           bool legacy_slab = false,
                           float32_3d origin = {},
                           float spacing = 1.0F,
                           int64_t y_stride = 0,
                           int64_t component_stride = 0,
                           int64_t lead_pad = 0) noexcept
      : haloed_extent_(haloed_extent),
        global_extent_(global_extent),
        xy_slab_elements_(xy_slab_elements),
        y_stride_(y_stride > 0 ? y_stride : static_cast<int64_t>(haloed_extent.x)),
        component_stride_(component_stride > 0 ? component_stride
                                               : lead_pad + static_cast<int64_t>(haloed_extent.z) *
                                                                xy_slab_elements),
        lead_pad_(lead_pad),
        offset_(offset),
        halo_(halo),
        boundary_mode_(boundary_mode),
        legacy_slab_(legacy_slab),
        origin_(origin),
        spacing_(spacing),
        kind_(compute_kind_(haloed_extent,
                            global_extent,
                            offset,
                            halo)),
        window_origin_(halo),
        window_extent_(dense_index_3d{haloed_extent.x - 2 * halo.x,
                                      haloed_extent.y - 2 * halo.y,
                                      haloed_extent.z - 2 * halo.z}) {
    set_valid_axis_(haloed_extent.x, global_extent.x, offset.x,
                    is_periodic(boundary_mode, ::carbon::Axis::X), valid_lo_.x, valid_extent_.x);
    set_valid_axis_(haloed_extent.y, global_extent.y, offset.y,
                    is_periodic(boundary_mode, ::carbon::Axis::Y), valid_lo_.y, valid_extent_.y);
    set_valid_axis_(haloed_extent.z, global_extent.z, offset.z,
                    is_periodic(boundary_mode, ::carbon::Axis::Z), valid_lo_.z, valid_extent_.z);
  }

  /**
   * Construct a span over its @b storage (haloed) extent.
   *
   * @param haloed_extent     Storage extent: @c owned + 2 * halo(), component-wise. When
   *                          @p halo is zero this equals @ref logic_extent().
   * @param global_extent     Full Cartesian grid extent shared by every chunk. Used by
   *                          @c Partition::neighbour to distinguish in-domain reads from
   *                          out-of-domain halo cells on an open face.
   * @param xy_slab_elements  Elements per XY plane (pitch, in elements).
   * @param offset            Global coordinate of buffer-local @c (0,0,0).
   * @param halo              Halo thickness on each axis; must satisfy
   *                          @c logic_extent() >= 0. Default 0 (no halo).
   * @param boundary_mode     Per-axis boundary semantics propagated from the owning @c DenseDistributed;
   *                          consumed by @c Partition::neighbour and the halo exchange.
   *                          Defaults to @c BoundaryModeDistributed::Open.
   * @param legacy_slab       Selects the historical two-band z-only Boundary mapping. This is valid
   *                          only when @c halo.x == halo.y == 0 and @c logic_extent().z >=
   *                          2 * halo.z; @c DenseDistributed passes true only for legacy slabs.
   *                          Defaults to false, so z-only non-legacy chunks use the compact shell.
   * @param origin            Physical-space origin of global cell @c (0,0,0)'s corner (same
   *                          convention as @c global_location on integer indices).
   * @param spacing           Isotropic cell spacing along every axis (must be finite and > 0).
   * @param y_stride          Elements between adjacent y rows. Default 0 keeps the historical
   *                          @c haloed_extent.x stride. DenseDistributed passes the padded value
   *                          when storage padding is active.
   * @param component_stride  Elements per component plane, including any lead pad and tail
   *                          padding. Default 0 derives the historical
   *                          @c haloed_extent.z * xy_slab_elements pitch.
   * @param lead_pad          Elements before buffer @c x == 0 in each component plane. Default 0.
   *                          With padding active it aligns the Internal view start (buffer
   *                          @c x == 2 * halo.x ) to the row alignment.
   */
  /** Z-only convenience overload: equivalent to full @c offset={0,0,z_offset} and
   *  @c halo={0,0,halo_z}. @p legacy_slab defaults to false; pass true for a legacy z-slab. */
  CARBON_HD constexpr Span(dense_index_3d haloed_extent,
                           dense_index_3d global_extent,
                           int64_t xy_slab_elements,
                           dense_index_t z_offset,
                           dense_index_t halo_z = 0,
                           BoundaryModeDistributed boundary_mode = BoundaryModeDistributed::Open,
                           bool legacy_slab = false,
                           float32_3d origin = {},
                           float spacing = 1.0F,
                           int64_t y_stride = 0,
                           int64_t component_stride = 0,
                           int64_t lead_pad = 0) noexcept
      : Span(haloed_extent,
             global_extent,
             xy_slab_elements,
             dense_index_3d{0,
                            0,
                            z_offset},
             dense_index_3d{0,
                            0,
                            halo_z},
             boundary_mode,
             legacy_slab,
             origin,
             spacing,
             y_stride,
             component_stride,
             lead_pad) {}

  /**
   * Largest per-axis extent a span accepts. Leaves room for the widest @c int8_3d neighbour
   * offset so @c cell + offset in @ref neighbour_idx cannot overflow @ref dense_index_t.
   */
  static constexpr int64_t max_extent = std::numeric_limits<dense_index_t>::max() - 256;

#ifndef __CUDACC_RTC__
  /**
   * Host-side factory taking @c int64_t geometry. Throws @c std::overflow_error when a per-axis
   * value does not fit @ref dense_index_t: every component of @p haloed_extent,
   * @p global_extent, @p offset and @p halo, and the per-axis global reach of the buffer
   * @c |offset| + haloed_extent , must be <= @ref max_extent. Same parameters as the full
   * constructor.
   */
  [[nodiscard]] static auto
  checked(int64_3d haloed_extent,
          int64_3d global_extent,
          int64_t xy_slab_elements,
          int64_3d offset,
          int64_3d halo = {},
          BoundaryModeDistributed boundary_mode = BoundaryModeDistributed::Open,
          bool legacy_slab = false,
          float32_3d origin = {},
          float spacing = 1.0F,
          int64_t y_stride = 0,
          int64_t component_stride = 0,
          int64_t lead_pad = 0) -> Span {
    const auto narrow = [](int64_t v, const char* what) -> dense_index_t {
      if (v < -max_extent || v > max_extent) {
        throw std::overflow_error(
            std::string("dense_distributed::Span: ") + what + " = " + std::to_string(v) +
            " does not fit the 32-bit dense index (limit " + std::to_string(max_extent) + ")");
      }
      return static_cast<dense_index_t>(v);
    };
    const auto narrow_3d = [&](int64_3d v, const char* what) -> dense_index_3d {
      return {narrow(v.x, what), narrow(v.y, what), narrow(v.z, what)};
    };
    const auto reach = [](int64_t o, int64_t n) {
      return (o < 0 ? -o : o) + n;
    };
    narrow(reach(offset.x, haloed_extent.x), "|offset.x| + haloed_extent.x");
    narrow(reach(offset.y, haloed_extent.y), "|offset.y| + haloed_extent.y");
    narrow(reach(offset.z, haloed_extent.z), "|offset.z| + haloed_extent.z");
    return Span(narrow_3d(haloed_extent, "haloed_extent"),
                narrow_3d(global_extent, "global_extent"), xy_slab_elements,
                narrow_3d(offset, "offset"), narrow_3d(halo, "halo"), boundary_mode, legacy_slab,
                origin, spacing, y_stride, component_stride, lead_pad);
  }
#endif  // __CUDACC_RTC__

  /** Storage extent (includes halo layers on every axis where @ref halo() is non-zero). */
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
   * Owned-cell extent: @c haloed_extent() - 2 * halo(), component-wise. Independent of
   * @ref DataView — this is the storage-side owned region and is the same for every view.
   * Use @ref iter_extent if you need the iteration shape for a specific @ref DataView.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  logic_extent() const noexcept -> dense_index_3d {
    return dense_index_3d{haloed_extent_.x - 2 * halo_.x, haloed_extent_.y - 2 * halo_.y,
                          haloed_extent_.z - 2 * halo_.z};
  }

  /**
   * First buffer cell, per axis, that @ref neighbour_idx accepts. With @ref valid_extent this is
   * the buffer @c [0, haloed_extent()) on a periodic axis (the exchange has wrapped the opposite
   * face into the halo) and the buffer clipped to the global domain
   * @c [-offset(), global_extent() - offset()) on an open axis.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  valid_lo() const noexcept -> dense_index_3d {
    return valid_lo_;
  }

  /** Per-axis length of the range starting at @ref valid_lo (zero when empty). */
  [[nodiscard]] CARBON_HD constexpr auto
  valid_extent() const noexcept -> dense_index_3d {
    return valid_extent_;
  }

  /**
   * Iteration extent for @p view, i.e. the shape of the launch grid the user should iterate
   * over (paired with @ref set_and_validate to translate a thread (ix, iy, iz) into a
   * buffer-relative @ref Idx). The split is purely geometric — there is no special-casing on
   * the GPU/rank count, so @c "Internal + Boundary == Standard" holds in single- and multi-GPU
   * runs alike.
   *
   * - @c Standard: @c logic_extent(). Covers every owned cell exactly once.
   * - @c Internal: @c max(owned - 2 * halo(), 0) component-wise. Covers the inner region that
   *   does not depend on data outside the chunk. Zero halo on an axis leaves that axis whole.
   * - @c Boundary: the owned cells that are not in @c Internal (the shell of thickness
   *   @c halo() ). Legacy z-only chunks ( @c legacy_slab == true and @c halo.x == halo.y == 0 )
   *   use the compact @c 2 * halo.z z-band domain. Non-legacy z-only chunks (for example a
   *   pencil/brick or periodic-X/Y slab with a z-only stencil) and multi-axis chunks use a
   *   @b compact shell domain: the shell is split into six non-overlapping slabs (Z faces over
   *   the full XY extent, then Y faces over the middle Z range, then X faces over the middle Y
   *   and Z ranges), and @c iter_extent is a 2-D @c (W, ceil(S / W), 1) launch box over the @c S
   *   shell cells. @ref set_and_validate maps the linear thread index to its cell and returns
   *   @c valid=false only for the padded tail ( @c < W trailing threads), so a Boundary launch
   *   runs ~ @c S threads instead of one per owned cell. Because of that mapping, consecutive
   *   Boundary threads are @b not spatial neighbours: a kernel must not assume that thread
   *   @c (ix, iy, iz) addresses cell @c (ix, iy, iz) on this view (Standard and Internal keep
   *   that property).
   *
   * The ranges are non-overlapping, so dispatching Internal and Boundary back-to-back
   * (in any order) writes every owned cell exactly once — same coverage as a single
   * Standard launch.
   *
   * Returned as @c int64_3d (a launch shape, not a cell): the Boundary box is derived from a
   * shell cell count, which is not bounded by @ref max_extent.
   */
  template <::carbon::DataView View>
  [[nodiscard]] CARBON_HD constexpr auto
  iter_extent() const noexcept -> int64_3d {
    const int64_3d owned(logic_extent());
    if constexpr (View == ::carbon::DataView::Standard) {
      return owned;
    } else if constexpr (View == ::carbon::DataView::Internal) {
      const int64_t ix = owned.x - 2 * halo_.x;
      const int64_t iy = owned.y - 2 * halo_.y;
      const int64_t iz = owned.z - 2 * halo_.z;
      return int64_3d{ix > 0 ? ix : 0, iy > 0 ? iy : 0, iz > 0 ? iz : 0};
    } else {
      if (legacy_slab_ && halo_.x == 0 && halo_.y == 0) {
        return int64_3d{owned.x, owned.y, halo_.z > 0 ? 2 * static_cast<int64_t>(halo_.z) : 0};
      }
      const int64_t shell = make_shell_bands_(haloed_extent_, halo_).total;
      if (shell == 0) {
        return int64_3d{0, 0, 0};
      }
      const int64_t w = shell >= kShellRowWidth ? kShellRowWidth : shell;
      return int64_3d{w, (shell + w - 1) / w, 1};
    }
  }

  [[nodiscard]] CARBON_HD constexpr auto
  iter_extent(::carbon::DataView view) const noexcept -> int64_3d {
    switch (view) {
      case ::carbon::DataView::Standard:
        return iter_extent<::carbon::DataView::Standard>();
      case ::carbon::DataView::Internal:
        return iter_extent<::carbon::DataView::Internal>();
      case ::carbon::DataView::Boundary:
        return iter_extent<::carbon::DataView::Boundary>();
    }
    return int64_3d(logic_extent());
  }

  /**
   * Elements per XY plane (pitch in elements), same for halo and owned layers. With row padding
   * enabled this is @c y_stride * haloed_extent().y rather than the minimum @c x * y.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  xy_slab_elements() const noexcept -> int64_t {
    return xy_slab_elements_;
  }

  /** Elements between adjacent y rows (at least @c haloed_extent().x). */
  [[nodiscard]] CARBON_HD constexpr auto
  y_stride() const noexcept -> int64_t {
    return y_stride_;
  }

  /** Elements before buffer @c x == 0 in each component plane (zero when unpadded). */
  [[nodiscard]] CARBON_HD constexpr auto
  lead_pad() const noexcept -> int64_t {
    return lead_pad_;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  offset() const noexcept -> dense_index_3d {
    return offset_;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  x_offset() const noexcept -> dense_index_t {
    return offset_.x;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  y_offset() const noexcept -> dense_index_t {
    return offset_.y;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  z_offset() const noexcept -> dense_index_t {
    return offset_.z;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  halo() const noexcept -> dense_index_3d {
    return halo_;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  halo_x() const noexcept -> dense_index_t {
    return halo_.x;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  halo_y() const noexcept -> dense_index_t {
    return halo_.y;
  }

  [[nodiscard]] CARBON_HD constexpr auto
  halo_z() const noexcept -> dense_index_t {
    return halo_.z;
  }

  /** Buffer-relative first cell of the box this span iterates over (see @ref with_window). */
  [[nodiscard]] CARBON_HD constexpr auto
  window_origin() const noexcept -> dense_index_3d {
    return window_origin_;
  }

  /** Per-axis size of the box this span iterates over (see @ref with_window). */
  [[nodiscard]] CARBON_HD constexpr auto
  window_extent() const noexcept -> dense_index_3d {
    return window_extent_;
  }

  /** Copy of this span that iterates over @p w instead. Everything else is unchanged. */
  [[nodiscard]] CARBON_HD constexpr auto
  with_window(const ViewWindow& w) const noexcept -> Span {
    Span s{*this};
    s.window_origin_ = w.origin;
    s.window_extent_ = w.extent;
    return s;
  }

  /** All owned cells: origin @c halo(), extent @c logic_extent(). */
  [[nodiscard]] CARBON_HD constexpr auto
  standard_window() const noexcept -> ViewWindow {
    return ViewWindow{halo_, logic_extent()};
  }

  /** Owned cells at least @c halo() away from every owned face (empty if the chunk is too thin). */
  [[nodiscard]] CARBON_HD constexpr auto
  internal_window() const noexcept -> ViewWindow {
    const dense_index_3d n = logic_extent();
    const dense_index_t ex = n.x - 2 * halo_.x;
    const dense_index_t ey = n.y - 2 * halo_.y;
    const dense_index_t ez = n.z - 2 * halo_.z;
    return ViewWindow{dense_index_3d{2 * halo_.x, 2 * halo_.y, 2 * halo_.z},
                      dense_index_3d{ex > 0 ? ex : 0, ey > 0 ? ey : 0, ez > 0 ? ez : 0}};
  }

  /** Per-axis low / high Boundary band thickness and box volumes (see @ref ShellBands). */
  [[nodiscard]] CARBON_HD constexpr auto
  shell_bands() const noexcept -> ShellBands {
    return make_shell_bands_(haloed_extent_, halo_);
  }

  /**
   * Owned cells within @c halo() of an owned face, as up to six disjoint boxes (empty ones
   * omitted). Same partition as the compact shell decoded by @ref set_and_validate: Z-low, Z-high
   * (full XY); Y-low, Y-high (full X, middle Z); X-low, X-high (middle Y, middle Z). A slab
   * (halo.x == halo.y == 0) yields just the two Z boxes.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  boundary_windows() const noexcept -> ViewWindowSet {
    const dense_index_3d n = logic_extent();
    const ShellBands b = make_shell_bands_(haloed_extent_, halo_);
    const dense_index_t mz = n.z - b.lo.z - b.hi.z;
    const dense_index_t my = n.y - b.lo.y - b.hi.y;
    const dense_index_3d h = halo_;
    ViewWindowSet set;
    set.push(ViewWindow{dense_index_3d{h.x, h.y, h.z}, dense_index_3d{n.x, n.y, b.lo.z}});
    set.push(
        ViewWindow{dense_index_3d{h.x, h.y, h.z + n.z - b.hi.z}, dense_index_3d{n.x, n.y, b.hi.z}});
    set.push(ViewWindow{dense_index_3d{h.x, h.y, h.z + b.lo.z}, dense_index_3d{n.x, b.lo.y, mz}});
    set.push(ViewWindow{dense_index_3d{h.x, h.y + n.y - b.hi.y, h.z + b.lo.z},
                        dense_index_3d{n.x, b.hi.y, mz}});
    set.push(ViewWindow{dense_index_3d{h.x, h.y + b.lo.y, h.z + b.lo.z},
                        dense_index_3d{b.lo.x, my, mz}});
    set.push(ViewWindow{dense_index_3d{h.x + n.x - b.hi.x, h.y + b.lo.y, h.z + b.lo.z},
                        dense_index_3d{b.hi.x, my, mz}});
    return set;
  }

  /** The window(s) that realise @p view on this span. */
  [[nodiscard]] CARBON_HD constexpr auto
  view_windows(::carbon::DataView view) const noexcept -> ViewWindowSet {
    ViewWindowSet set;
    switch (view) {
      case ::carbon::DataView::Standard:
        set.push(standard_window());
        return set;
      case ::carbon::DataView::Internal:
        set.push(internal_window());
        return set;
      case ::carbon::DataView::Boundary:
        return boundary_windows();
    }
    return set;
  }

  /** Boundary semantics this span was built with (propagated from the owning @c DenseDistributed). */
  [[nodiscard]] CARBON_HD constexpr auto
  boundary_mode() const noexcept -> BoundaryModeDistributed {
    return boundary_mode_;
  }

  /**
   * Runtime storage/decomposition kind used to stamp a @ref TypedSpan at kernel entry.
   *
   * - @c Slab: no x/y halo and a chunk that spans the full global x/y domain with buffer x/y
   *   origin zero. This is the legacy z-slab case.
   * - @c Pencil: no x halo but a y halo.
   * - @c Brick: an x halo (and therefore no Slab/Pencil Boundary launch).
   *
   * Spans that do not satisfy the Slab invariant (for example a translated, halo-free subvolume)
   * deliberately report @c Brick.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  storage_kind() const noexcept -> StorageKind {
    return kind_;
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
   * Contiguous element count for one component plane: the component stride, including any lead
   * pad and tail padding. Matches the buffer sizing used by @c DenseDistributed::newField
   * (lower halo + owned + upper halo, plus optional storage padding).
   */
  [[nodiscard]] CARBON_HD constexpr auto
  linear_storage_elements() const noexcept -> int64_t {
    return component_stride_;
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
   * Build an @ref Idx for buffer-relative coordinates @p (ix, iy, iz), including its component-0
   * element offset. The chunk origin is not carried on @ref Idx; use @ref global_location on
   * this span when global coordinates are needed.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  make_idx(dense_index_t ix,
           dense_index_t iy,
           dense_index_t iz) const noexcept -> Idx;

  /** Same as @ref make_idx(cell.x, cell.y, cell.z). */
  [[nodiscard]] CARBON_HD constexpr auto
  make_idx(dense_index_3d cell) const noexcept -> Idx;

  /**
   * Global location of @p idx within the grid: @c cell + offset(), component-wise. On a periodic
   * axis a halo cell maps outside @c [0, global_extent()) .
   */
  [[nodiscard]] CARBON_HD constexpr auto
  global_location(const Idx& idx) const noexcept -> dense_index_3d;

  /**
   * Element offset (in units of @c T) from the start of a partition buffer to the cell at @p idx
   * for component @p component_id, using this span's SoA dense layout:
   * @c component_id * linear_storage_elements() + idx.offset() , where the stored offset is
   * @c lead_pad() + iz * xy_slab_elements() + iy * y_stride() + ix .
   *
   * Matches Neon's @c dPartition::getPitch with its default pitch. No bounds checking.
   */
  [[nodiscard]] CARBON_HD constexpr auto
  linear_offset(const Idx& idx,
                int component_id = 0) const noexcept -> int64_t;

  /**
   * Translate a launch-grid thread @p (ix, iy, iz) into a buffer-relative @ref Idx for @p view
   * and report whether the thread falls inside @c iter_extent(view). Mirrors Neon's
   * @c dSpan::setAndValidate.
   *
   * The returned @c Idx is in the same buffer-relative coordinate system as
   * @ref linear_offset / @ref global_location: every axis is shifted into the owned / halo
   * buffer layout for @p view.
   *
   * - @c Standard: @c b = halo() + i.
   * - @c Internal: @c b = 2 * halo() + i (skip past the halo plus the boundary band).
   * - @c Boundary: legacy z-only chunks ( @c legacy_slab == true ) use the compact lower/upper z
   *   bands; non-legacy chunks decode the linear shell index @c t = iy * iter_extent.x + ix into
   *   an owned cell (see @ref iter_extent ) and return @c valid=false for the padded tail.
   *
   * The @c valid flag in the returned @ref ValidatedIdx is @c true iff every component of
   * @c (ix, iy, iz) is within @c iter_extent(view); kernels should early-out on a @c false
   * return.
   */
  template <::carbon::DataView View>
  [[nodiscard]] CARBON_HD constexpr auto
  set_and_validate(int64_t ix,
                   int64_t iy,
                   int64_t iz) const noexcept -> ValidatedIdx;

  [[nodiscard]] CARBON_HD constexpr auto
  set_and_validate(::carbon::DataView view,
                   int64_t ix,
                   int64_t iy,
                   int64_t iz) const noexcept -> ValidatedIdx;

private:
  /** Row width of the 2-D Boundary launch box (two full 64-wide blocks per row). */
  static constexpr int64_t kShellRowWidth = 128;

  /** Component-0 element address of @p cell: @c lead_pad + z * xy_slab + y * y_stride + x. */
  [[nodiscard]] CARBON_HD constexpr auto
  cell_offset_(dense_index_3d cell) const noexcept -> int64_t {
    return lead_pad_ + static_cast<int64_t>(cell.z) * xy_slab_elements_ +
           static_cast<int64_t>(cell.y) * y_stride_ + static_cast<int64_t>(cell.x);
  }

  /**
   * Buffer range one axis accepts in @ref neighbour_idx: the whole buffer @c [0, haloed) when the
   * axis is periodic, otherwise the buffer clipped to the global domain
   * @c [-offset, global - offset) . Computed in @c int64_t; the result lies within the buffer.
   */
  static CARBON_HD constexpr void
  set_valid_axis_(dense_index_t haloed,
                  dense_index_t global,
                  dense_index_t offset,
                  bool periodic,
                  dense_index_t& lo,
                  dense_index_t& extent) noexcept {
    int64_t l = 0;
    int64_t h = haloed;
    if (!periodic) {
      const int64_t g_lo = -static_cast<int64_t>(offset);
      const int64_t g_hi = static_cast<int64_t>(global) - static_cast<int64_t>(offset);
      l = g_lo > l ? g_lo : l;
      h = g_hi < h ? g_hi : h;
    }
    if (h < l) {
      h = l;
    }
    if (l > haloed) {
      l = haloed;
      h = haloed;
    }
    lo = static_cast<dense_index_t>(l);
    extent = static_cast<dense_index_t>(h - l);
  }

  [[nodiscard]] static CARBON_HD constexpr auto
  make_shell_bands_(dense_index_3d haloed_extent,
                    dense_index_3d halo) noexcept -> ShellBands {
    const dense_index_3d n{haloed_extent.x - 2 * halo.x, haloed_extent.y - 2 * halo.y,
                           haloed_extent.z - 2 * halo.z};
    ShellBands b;
    b.lo = dense_index_3d{halo.x < n.x ? halo.x : n.x, halo.y < n.y ? halo.y : n.y,
                          halo.z < n.z ? halo.z : n.z};
    const dense_index_t rx = n.x - b.lo.x;
    const dense_index_t ry = n.y - b.lo.y;
    const dense_index_t rz = n.z - b.lo.z;
    b.hi = dense_index_3d{halo.x < rx ? halo.x : rx, halo.y < ry ? halo.y : ry,
                          halo.z < rz ? halo.z : rz};
    // Volumes in int64: the per-axis extents fit dense_index_t, their products need not.
    const int64_3d w(n);
    const int64_3d lo(b.lo);
    const int64_3d hi(b.hi);
    const int64_t mz = w.z - lo.z - hi.z;  // middle extents (>= 0 by the clamps)
    const int64_t my = w.y - lo.y - hi.y;
    b.vol[0] = w.x * w.y * lo.z;
    b.vol[1] = w.x * w.y * hi.z;
    b.vol[2] = w.x * lo.y * mz;
    b.vol[3] = w.x * hi.y * mz;
    b.vol[4] = lo.x * my * mz;
    b.vol[5] = hi.x * my * mz;
    b.prefix[0] = 0;
    for (int i = 0; i < 6; ++i) {
      b.prefix[i + 1] = b.prefix[i] + b.vol[i];
    }
    b.total = b.prefix[6];
    return b;
  }

  [[nodiscard]] static CARBON_HD constexpr auto
  compute_kind_(dense_index_3d haloed_extent,
                dense_index_3d global_extent,
                dense_index_3d offset,
                dense_index_3d halo) noexcept -> StorageKind {
    if (halo.x != 0) {
      return StorageKind::Brick;
    }
    if (halo.y != 0) {
      return StorageKind::Pencil;
    }
    if (offset.x == 0 && offset.y == 0 && haloed_extent.x == global_extent.x &&
        haloed_extent.y == global_extent.y) {
      return StorageKind::Slab;
    }
    return StorageKind::Brick;
  }

  /** Owned-local cell of linear shell index @p t in [0, bands.total); x varies fastest. */
  [[nodiscard]] CARBON_HD constexpr auto
  shell_cell_(const ShellBands& b,
              int64_t t) const noexcept -> dense_index_3d {
    const dense_index_3d n = logic_extent();
    int box = 0;
    while (box < 5 && t >= b.prefix[box + 1]) {
      ++box;
    }
    t -= b.prefix[box];
    dense_index_t bx = 0;  // box origin
    dense_index_t by = 0;
    dense_index_t bz = 0;
    dense_index_t w = n.x;  // box XY footprint
    dense_index_t h = n.y;
    switch (box) {
      case 0:
        break;
      case 1:
        bz = n.z - b.hi.z;
        break;
      case 2:
        bz = b.lo.z;
        h = b.lo.y;
        break;
      case 3:
        by = n.y - b.hi.y;
        bz = b.lo.z;
        h = b.hi.y;
        break;
      case 4:
        by = b.lo.y;
        bz = b.lo.z;
        w = b.lo.x;
        h = n.y - b.lo.y - b.hi.y;
        break;
      default:
        bx = n.x - b.hi.x;
        by = b.lo.y;
        bz = b.lo.z;
        w = b.hi.x;
        h = n.y - b.lo.y - b.hi.y;
        break;
    }
    // t < box volume, so t % w, (t / w) % h and t / (w * h) all fit dense_index_t.
    const int64_t x = t % w;
    const int64_t r = t / w;
    return dense_index_3d{bx + static_cast<dense_index_t>(x),
                          by + static_cast<dense_index_t>(r % h),
                          bz + static_cast<dense_index_t>(r / h)};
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
  return {cell.x + offset_.x, cell.y + offset_.y, cell.z + offset_.z};
}

[[nodiscard]] CARBON_HD constexpr auto
Span::linear_offset(const Idx& idx,
                    int component_id) const noexcept -> int64_t {
#ifndef NDEBUG
  assert(idx.offset() == cell_offset_(idx.cell()));
#endif
  return static_cast<int64_t>(component_id) * component_stride_ + idx.offset();
}

template <::carbon::DataView View>
[[nodiscard]] CARBON_HD constexpr auto
Span::set_and_validate(int64_t ix,
                       int64_t iy,
                       int64_t iz) const noexcept -> ValidatedIdx {
  const int64_3d ext = iter_extent<View>();
  if (ix < 0 || iy < 0 || iz < 0 || ix >= ext.x || iy >= ext.y || iz >= ext.z) {
    return ValidatedIdx{Idx{}, false};
  }
  // Past the range check every thread coordinate is below an owned extent, so it fits.
  const auto jx = static_cast<dense_index_t>(ix);
  const auto jy = static_cast<dense_index_t>(iy);
  const auto jz = static_cast<dense_index_t>(iz);

  if constexpr (View == ::carbon::DataView::Standard) {
    return ValidatedIdx{make_idx(halo_.x + jx, halo_.y + jy, halo_.z + jz), true};
  } else if constexpr (View == ::carbon::DataView::Internal) {
    return ValidatedIdx{make_idx(2 * halo_.x + jx, 2 * halo_.y + jy, 2 * halo_.z + jz), true};
  } else {
    if (legacy_slab_ && halo_.x == 0 && halo_.y == 0) {
      const dense_index_t owned_z = logic_extent().z;
      const dense_index_t bz = (jz < halo_.z) ? (halo_.z + jz) : (owned_z - halo_.z + jz);
      return ValidatedIdx{make_idx(jx, jy, bz), true};
    }

    // Compact shell: thread (ix, iy) is the linear shell index t (iz is 0 by the range check
    // above); the padded tail of the last row is invalid.
    const ShellBands bands = make_shell_bands_(haloed_extent_, halo_);
    const int64_t t = iy * ext.x + ix;
    if (t >= bands.total) {
      return ValidatedIdx{Idx{}, false};
    }
    const dense_index_3d c = shell_cell_(bands, t);
    return ValidatedIdx{make_idx(halo_.x + c.x, halo_.y + c.y, halo_.z + c.z), true};
  }
}

[[nodiscard]] CARBON_HD constexpr auto
Span::set_and_validate(::carbon::DataView view,
                       int64_t ix,
                       int64_t iy,
                       int64_t iz) const noexcept -> ValidatedIdx {
  switch (view) {
    case ::carbon::DataView::Standard:
      return set_and_validate<::carbon::DataView::Standard>(ix, iy, iz);
    case ::carbon::DataView::Internal:
      return set_and_validate<::carbon::DataView::Internal>(ix, iy, iz);
    case ::carbon::DataView::Boundary:
      return set_and_validate<::carbon::DataView::Boundary>(ix, iy, iz);
  }
  return ValidatedIdx{Idx{}, false};
}

/**
 * Result of resolving a neighbour offset against a @c Span: the neighbour's @c Idx and a
 * @c valid flag indicating whether the neighbour is reachable (in-buffer @b and inside the
 * global Cartesian grid, or in an exchanged periodic halo). Internal helper struct for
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
 * One unsigned compare per axis with a non-zero offset, as in @c dense::neighbour_idx : the
 * neighbour's buffer coordinate must lie in @c [span.valid_lo(), span.valid_lo() +
 * span.valid_extent()) . The span precomputes that range per axis from its boundary mode:
 * - @b Open axis: the buffer @c [0, haloed_extent()) clipped to the global domain
 *   @c [-offset(), global_extent() - offset()) . This rejects halo cells past an open face and,
 *   on a split axis, cells beyond the chunk's halo (with halo 0, the neighbouring rank's cells).
 *   On a legacy z-slab this is exactly Dense's global z test.
 * - @b Periodic axis ( @c PeriodicX / @c PeriodicY / @c PeriodicZ , any combination): the whole
 *   buffer. A halo cell whose global coordinate lies outside @c [0, global_extent) is reachable
 *   because the halo exchange has filled it with the wrapped data.
 * - An axis whose offset is zero stays on the centre cell and is not tested.
 *
 * Precondition (asserted in debug builds): @p idx is an owned cell, as produced by
 * @c Span::make_idx over a window or @c Span::set_and_validate .
 *
 * Lives at namespace scope (not on @c Span) so the Span class's public surface stays minimal;
 * grid families that need different resolution semantics (block grids, sparse grids) provide
 * their own @c neighbour_idx overload taking their own @c Span and @c Idx types and ADL picks
 * the right one inside their family's @c Partition.
 */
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
  const dense_index_3d lo = span.valid_lo();
  const dense_index_3d n = span.valid_extent();
  const dense_index_t bx = cell.x + offset.x;
  const dense_index_t by = cell.y + offset.y;
  const dense_index_t bz = cell.z + offset.z;
#ifndef NDEBUG
  const dense_index_3d halo = span.halo();
  const dense_index_3d owned = span.logic_extent();
  assert(in_range(cell.x - halo.x, owned.x) && in_range(cell.y - halo.y, owned.y) &&
         in_range(cell.z - halo.z, owned.z) && "neighbour_idx: idx is not an owned cell");
#endif
  const bool x_ok = offset.x == 0 || in_range(bx - lo.x, n.x);
  const bool y_ok = offset.y == 0 || in_range(by - lo.y, n.y);
  const bool z_ok = offset.z == 0 || in_range(bz - lo.z, n.z);
  if (!x_ok || !y_ok || !z_ok) {
    return {};
  }
  const int64_t ngh_offset = idx.offset() + static_cast<int64_t>(offset.x) +
                             static_cast<int64_t>(offset.y) * span.y_stride() +
                             static_cast<int64_t>(offset.z) * span.xy_slab_elements();
  return NeighbourIdx{Idx({bx, by, bz}, ngh_offset), true};
}

/**
 * Device-launch wrapper that stamps @p Kind onto a @ref Span so the Pencil / Brick Boundary
 * kernels and user code can @c if constexpr -specialise on the decomposition. Constructed from
 * the runtime @ref Span at kernel entry; user lambdas should take the span as @c auto .
 */
template <StorageKind Kind>
struct TypedSpan : Span {
  static constexpr StorageKind kind = Kind;

  CARBON_HD constexpr TypedSpan() noexcept = default;
  CARBON_HD constexpr explicit TypedSpan(Span span) noexcept
      : Span(span) {}
};

}  // namespace carbon::detail::dense_distributed
