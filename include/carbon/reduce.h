#pragma once

/**
 * Public surface for grid-wide reductions: associative-commutative operators (with identity)
 * and the @ref ReductionResult handle that holds the post-reduction scalar on both the
 * device and the host.
 *
 * @ref ReductionResult is carbon's "PatternScalar" analogue: a per-@ref DataView, per-GPU
 * sink that is build-once / launch-many. It owns the device + host scratch the three-stage
 * reduction pipeline (per-GPU stage-1, intra-process combine, optional cross-rank
 * @c ncclAllReduce) writes into.
 *
 * Storage layout (one @c T scalar each, except the per-GPU partial vector):
 *
 * - One @c T per local GPU per @ref DataView as the @b stage-1 output
 *   ( @ref gpu_partial ). Per-view copies let Partial Internal and Partial Boundary
 *   run concurrently (TwoWay OCC) without racing the same scratch.
 * - One @c T per @ref DataView slot, on the rank-local root GPU, as the @b stage-2/3
 *   final ( @ref device_data ).
 * - One @c T per @ref DataView slot on the host, mirroring the device view ( @ref host_data ).
 * - One @c T-per-local-GPU @b stage-2 staging buffer per @ref DataView on the rank-local
 *   root GPU; only allocated when @c gpu_count > 1 (the combine kernel reads it back
 *   into the matching per-view final slot).
 *
 * The no-arg accessors ( @c device_data() , @c host_data() , @c sync() , ...) all default
 * to @ref DataView::Standard , so call sites that only ever launch a Standard-view
 * reduction (the common case for plain @c Kernel::reduce ) never need to thread a
 * @c DataView argument through. The per-view slots themselves are always allocated
 * regardless of @c gpu_count or rank topology.
 *
 * Pipeline stages (executed by the @c carbon::Kernel returned by @c Kernel::reduce /
 * @c Dense::make_reduce_kernel — see @c carbon/kernel.h ):
 *
 * 1. @b Stage-1 (per-GPU map+reduce). Each local GPU runs the user's per-cell device
 *    lambda over @c span.iter_extent(view) and collapses to one @c T into
 *    @c gpu_partial(view, g) . The loading lambda may also perform stencil reads and field
 *    writes in the same launch (fused map/stencil + reduce). Backed by CUB/hipcub
 *    (CUDA/HIP) or @c sycl::reduction (SYCL). With @ref ReduceFinalize::BlockAtomic , each
 *    CUDA/HIP block (SYCL work-group) atomically adds into the per-GPU scalar and stage-1.5
 *    @c DeviceReduce is skipped (floating-point sums may differ run-to-run vs the default
 *    path).
 * 2. @b Stage-2 (intra-process combine). Per-GPU partials are peer-copied into the
 *    rank-local root GPU's per-view stage-2 staging buffer and combined via the user's
 *    @c Op into @c device_data(view) . Skipped when @c gpu_count == 1 (the per-GPU
 *    partial is transferred straight into the per-view final).
 * 3. @b Stage-3 (cross-rank allreduce). When @c System::distributed() is set, an in-place
 *    @c ncclAllReduce on @c device_data(view) replicates the result on every rank's root
 *    GPU. Gated on @c CARBON_HAVE_MPI_NCCL ; mapping the user's @c Op to the matching
 *    @c ncclRedOp_t is via @ref reduce::nccl_op (added in step 5; carbon today restricts
 *    the cross-rank case to operators that have a specialisation).
 * 4. @b D→H copy of @c device_data(view) into @c host_data(view) , so that
 *    @c result.sync(stream); result.host_value(view); is enough on the user side.
 *
 * Header-only (host code; no @c __device__ symbols here) so application TUs that only
 * declare @ref ReductionResult or pass a built-in @c reduce::Sum<T> do not need nvcc.
 */

#include <carbon/cpu.h>
#include <carbon/cuda_annotation.h>
#include <carbon/data_view.h>
#include <carbon/detail/allocation.h>
#include <carbon/detail/backend/select.h>
#if CARBON_BACKEND_IS_CUDALIKE
#include <carbon/detail/backend/cuda_like.h>
#elif CARBON_BACKEND_IS_SYCL
#include <sycl/sycl.hpp>
#endif
#include <carbon/detail/event.h>
#include <carbon/detail/event_group.h>
#include <carbon/detail/gpu.h>
#include <carbon/detail/gpu_group.h>
#include <carbon/detail/stream.h>
#include <carbon/logging.h>
#include <carbon/system.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace carbon {

namespace reduce {

/**
 * Sum reduction operator. Identity is the value-initialised @c T (zero for arithmetic
 * types). Operator is plain @c +. Trivially copyable so it can be passed by value into
 * @c __global__ kernels and into @c cub::DeviceReduce::Reduce; @c CARBON_HD on every
 * member so the same instance can be invoked from host code (cross-GPU / cross-rank
 * combine in later iterations) and device code.
 *
 * Mirrors the contract of @c cub::Sum but carries an explicit @ref identity so the same
 * type can drive both stages of the carbon pipeline (the per-block reset and the
 * @c cub::DeviceReduce initial value) without the caller having to spell the zero
 * separately.
 */
template <typename T>
struct Sum {
  [[nodiscard]] CARBON_HD constexpr auto
  identity() const noexcept -> T {
    return T{};
  }

  [[nodiscard]] CARBON_HD constexpr auto
  operator()(T a,
             T b) const noexcept -> T {
    return a + b;
  }
};

/**
 * Minimum reduction operator. Identity is @c std::numeric_limits<T>::max() (the largest
 * representable value for @p T ), chosen so that @c min(identity, x) == x for every
 * representable @p x — including negative values and floating-point @c nan / @c inf
 * (the standard @c < ordering between @c nan and @c max() is unordered, so kernels
 * using this operator on float types must avoid producing nans, same caveat as
 * @c cub::Min ).
 *
 * Mirrors the contract of @c cub::Min . Trivially copyable so it can be passed by
 * value into kernels and into @c cub::DeviceReduce::Reduce . @c operator() is
 * @c CARBON_HD because the per-thread combine in @c dense_grid_reduce_kernel calls it
 * directly on device; @c identity() is host-only because @c std::numeric_limits<T>::max()
 * is a host-only constexpr in libstdc++ and the carbon reduce pipeline only ever
 * invokes it from the host (the resulting @c T is then passed by value as the @c init
 * kernel argument).
 */
template <typename T>
struct Min {
  [[nodiscard]] constexpr auto
  identity() const noexcept -> T {
    return std::numeric_limits<T>::max();
  }

  [[nodiscard]] CARBON_HD constexpr auto
  operator()(T a,
             T b) const noexcept -> T {
    return (b < a) ? b : a;
  }
};

/**
 * Maximum reduction operator. Identity is @c std::numeric_limits<T>::lowest() (the
 * algebraically smallest representable value, including the negative end of float
 * types — @b not @c min() , which would return the smallest positive value for
 * floats and break the @c max(identity, x) == x invariant on negatives).
 *
 * Mirrors the contract of @c cub::Max . Same host-only @c identity() rationale as
 * @ref Min ; @c operator() is @c CARBON_HD .
 */
template <typename T>
struct Max {
  [[nodiscard]] constexpr auto
  identity() const noexcept -> T {
    return std::numeric_limits<T>::lowest();
  }

  [[nodiscard]] CARBON_HD constexpr auto
  operator()(T a,
             T b) const noexcept -> T {
    return (a < b) ? b : a;
  }
};

/**
 * Product reduction operator. Identity is @c T{1} (the multiplicative neutral element
 * for arithmetic types). Beware overflow on signed integer products over a sizeable
 * grid — the same caveat applies as to any product reduction; use floating-point
 * @p T or a saturating user @c Op when the value range warrants it.
 */
template <typename T>
struct Prod {
  [[nodiscard]] CARBON_HD constexpr auto
  identity() const noexcept -> T {
    return T{1};
  }

  [[nodiscard]] CARBON_HD constexpr auto
  operator()(T a,
             T b) const noexcept -> T {
    return a * b;
  }
};

/**
 * How stage-1 block partials are folded into the per-GPU scalar written before
 * stage-2 / D→H copy.
 */
enum class ReduceFinalize : unsigned char {
  /** Block partials array + @c cub::DeviceReduce::Reduce (default). */
  DeviceReduce = 0,
  /**
   * Each CUDA/HIP block (SYCL work-group) atomically adds its block sum into the per-GPU
   * output scalar (NVIDIA @c jacobi_kernel style). Skips @c DeviceReduce on the partials
   * buffer. Only supported with @ref Sum and @c T in @c {float, double, int32_t, int64_t} on
   * plain @c Dense / @c DenseDistributed grids. Floating-point sums are not
   * bitwise-deterministic across launches (atomic add order varies).
   */
  BlockAtomic = 1,
};

/**
 * Where the async D→H copy of the final scalar runs relative to the reduce launch.
 */
enum class ReduceHostCopy : unsigned char {
  /** D→H in the same reduce launch (default; prior behaviour). */
  Inline = 0,
  /** Reduce ends on the device scalar; host copy is a separate @c ScalarReadback kernel. */
  Deferred = 1,
};

/** Skeleton OCC split: full launch, view partial (no D→H), or merge Internal+Boundary. */
enum class ReduceLaunchMode : unsigned char {
  Full = 0,
  Partial = 1,
  Merge = 2,
};

/**
 * Optional knobs on @c Kernel::reduce / @c Dense::make_reduce_kernel .
 */
struct ReduceOptions {
  ReduceFinalize finalize = ReduceFinalize::DeviceReduce;
  ReduceHostCopy host_copy = ReduceHostCopy::Inline;
  /**
   * CUDA/HIP @c Dense / @c DenseDistributed stage-1 threads per block. @c 0 selects the
   * library default (@c 256 for 1D flat tiling, or @c 32 when @c stage1_threads_y is set for
   * 2D grid tiling). Supported 1D values: @c 32 … @c 1024 (powers of two). With
   * @c stage1_threads_y @c > 0, @c stage1_threads is the X dimension and
   * @c stage1_threads_y is the second dimension over flattened @c (y, z); all @c y and
   * @c z cells are covered. For @c y == 1 this is the NVIDIA Jacobi-style @c 32x32 @c x/z
   * launch shape. Ignored on SYCL; unsupported on @c DenseDisg and @c Block grids.
   */
  unsigned stage1_threads = 0U;
  /**
   * @c 0 = 1D flat reduce; @c >0 = 2D CUDA/HIP block over @c x and flattened @c (y, z).
   */
  unsigned stage1_threads_y = 0U;
};

[[nodiscard]] inline auto
is_supported_dense_reduce_thread_count(unsigned n) -> bool {
  switch (n) {
    case 32U:
    case 64U:
    case 128U:
    case 256U:
    case 512U:
    case 1024U:
      return true;
    default:
      return false;
  }
}

/** Validates @p requested for @c ReduceOptions::stage1_threads ( @c 0 → default 256 ). */
[[nodiscard]] inline auto
normalize_dense_stage1_threads(unsigned requested) -> int {
  if (requested == 0U) {
    return 256;
  }
  if (!is_supported_dense_reduce_thread_count(requested)) {
    throw std::invalid_argument(
        "reduce::normalize_dense_stage1_threads: unsupported stage1_threads (use 0 or a "
        "power-of-two 32–1024)");
  }
  return static_cast<int>(requested);
}

/** Validates a 2D block (@c bx × @c by , product ≤ 1024). */
[[nodiscard]] inline auto
normalize_dense_stage1_block_2d(unsigned bx,
                                unsigned by) -> std::pair<int,
                                                          int> {
  if (bx == 0U) {
    bx = 32U;
  }
  if (!is_supported_dense_reduce_thread_count(bx) || !is_supported_dense_reduce_thread_count(by)) {
    throw std::invalid_argument(
        "reduce::normalize_dense_stage1_block_2d: bx/by must be powers-of-two in 32–1024");
  }
  if (static_cast<unsigned>(bx) * static_cast<unsigned>(by) > 1024U) {
    throw std::invalid_argument("reduce::normalize_dense_stage1_block_2d: bx*by must be <= 1024");
  }
  return {static_cast<int>(bx), static_cast<int>(by)};
}

/**
 * Slot ring size for @ref ReductionResult . Use @c slots = 2 with
 * @c ReduceHostCopy::Deferred and @ref ReductionResult::wait_value lag @c 1 for
 * pipelined host consumption (Neon @c PatternScalar style).
 */
struct ReductionResultOptions {
  size_t slots = 1U;
};

}  // namespace reduce

/**
 * @par PatternScalar hazard protocol (device + host slots)
 * Device-scalar and host-scalar resources participate in the @ref Skeleton conflict
 * scan via @ref AccessToken::ResourceKind . A deferred reduce exposes a
 * @c scalar_readback_factory so the skeleton inserts @c Kernel::scalar_readback on a
 * detached copy stream; the reduce→readback RAW edge is a cross-stream event. Before
 * reusing a ring slot, @c begin_launch_slot waits @c slotDone on the compute stream
 * (WAR across runs, including two skeletons sharing one @ref ReductionResult ). Host
 * reads use @ref ReductionResult::wait_value / @ref ReductionResult::ready , which
 * wait on @c slotDone only (not a full pipeline drain). With @c slots > 1 , the host
 * must consume values at least @c slots launches behind the writer or debug builds
 * may throw from @c record_readback_done .
 */

/**
 * Per-@ref DataView, per-GPU reduction destination. See the header-level docstring for
 * the allocation layout and the three-stage pipeline that consumes it.
 *
 * Lifetime model: build once, launch many times. A @c carbon::Kernel created via
 * @c Dense::make_reduce_kernel captures this destination by raw pointer and writes into
 * its slots on every @c launch ; the @ref ReductionResult must outlive every such
 * @c launch . Each launch overwrites the slot for the @ref DataView it was given (no
 * accumulation across launches); @ref mark_fresh records which slots are valid so
 * @ref host_value_combined can fold the right partials.
 *
 * @par Storage layout vs. kernel kinds
 * The per-view + per-GPU storage is allocated unconditionally so the same destination
 * type backs every reducer kind. @c ReduceKernelImpl (returned by @c Kernel::reduce
 * / @c Dense::make_reduce_kernel ) launches over @c DataView::Standard and uses all
 * three pipeline stages (per-GPU stage 1, intra-process combine in stage 2,
 * cross-rank @c ncclAllReduce / @c MPI_Allreduce in stage 3 when
 * @c System::distributed is set). @c UniversalReduceKernelImpl (returned by
 * @c Kernel::reduce_universal ) writes into the slot matching the @c DataView the
 * launch was given. Multi-GPU and multi-rank are both supported by both kernel
 * kinds today; the only runtime checks the ctors apply are @c gpu_count > 0 and
 * @c dst.gpu_count() @c == @c grid.gpu_count() .
 */
template <typename T>
class ReductionResult {
public:
  static constexpr size_t kViewCount = 3U;

private:
  struct SharedState {
    size_t slot_count{1U};
    /** Number of reduce launches over every view (monotonic). */
    size_t launch_cursor{0U};
    /**
     * Per-view launch count; launch @c n of view @c v uses ring slot @c n % slot_count of
     * that view, so views launched alternately (TwoWay Partial Internal / Boundary, then
     * Merge into Standard) never share a slot index.
     */
    std::array<size_t, kViewCount> view_cursor{};
    /**
     * Per-view, per-GPU launch counts. Equal to @c view_cursor after every node-level
     * launch; the graph-level executor advances entry @c g from GPU @c g 's thread only,
     * so device consumers on that GPU pick the replica slot of the launch their thread
     * issued.
     */
    std::array<std::vector<size_t>, kViewCount> gpu_view_cursor{};
    /** View of the most recent launch (see @ref active_slot ). */
    size_t current_view{0U};
    /** Per-view count of launches consumed by @ref wait_value (debug WAR check). */
    std::array<size_t, kViewCount> last_host_consumed{};
    std::uint64_t device_uid{0U};
    std::uint64_t host_uid{0U};
    /** Per-view, per-GPU stage-1 outputs — concurrent Partial Internal/Boundary safe. */
    std::array<std::vector<detail::Allocation<T>>, kViewCount> gpu_partials_{};
    /**
     * Per-view stage-2 staging on root (empty when @c gpu_count == 1). Kept for the
     * legacy staging-copy combine path / SYCL; the CUDA peer-pointer combine uses
     * @c stage2_partial_ptrs_ instead.
     */
    std::array<detail::Allocation<T>, kViewCount> stage2_staging_{};
    /**
     * Per-view device array of @c gpu_count pointers to each @c gpu_partials_[v][g]
     * (stored as @c std::uintptr_t on the root GPU). Filled once at construction so
     * stage-2 can fold partials via UVA peer loads instead of N serial peer copies.
     */
    std::array<detail::Allocation<std::uintptr_t>, kViewCount> stage2_partial_ptrs_{};
    /**
     * Per-view device array on the root GPU mirroring @c device_replicas_ addresses
     * ( @c slot_count × @c gpu_count entries, 0 for the root GPU). Lets one root kernel
     * write every replica through peer stores instead of N-1 peer copies.
     */
    std::array<detail::Allocation<std::uintptr_t>, kViewCount> replica_ptrs_{};
    size_t gpu_count_{0U};
    std::array<std::vector<detail::Allocation<T>>, kViewCount> device_slots_{};
    /**
     * Per-view, per-slot, per-GPU replicas of the final scalar (empty when
     * @c gpu_count == 1). Indexing: @c device_replicas_[view][slot * gpu_count + g] .
     * Root GPU @c g == root_local_gpu is unused (readers use @c device_slots_ ).
     */
    std::array<std::vector<detail::Allocation<T>>, kViewCount> device_replicas_{};
    std::array<std::vector<detail::Allocation<T>>, kViewCount> host_slots_{};
    std::array<std::vector<detail::Event>, kViewCount> slot_done_{};
    /** Event recorded on the root stream after a multi-GPU scalar broadcast. */
    std::array<std::vector<detail::Event>, kViewCount> broadcast_done_{};
    /**
     * Per-view, per-GPU "stage-1 partial written" events (empty when @c gpu_count == 1),
     * each created on its own GPU. Recorded on @c stream[g] after stage 1 and waited by
     * the stage-2 consumer(s); reused across launches.
     */
    std::array<std::vector<detail::Event>, kViewCount> stage1_done_{};
    /**
     * Per-view, per-destination-GPU inbox of the replicated combine (empty when
     * @c gpu_count == 1): @c 2 × @c gpu_count values and epochs on GPU @c d . Source GPU
     * @c s publishes launch @c e 's partial into entry @c (e & 1) * gpu_count + s of
     * every inbox, then stores @c e into the matching epoch; each GPU folds its own inbox
     * once every epoch has reached @c e (no cross-GPU events).
     */
    std::array<std::vector<detail::Allocation<T>>, kViewCount> inbox_values_{};
    std::array<std::vector<detail::Allocation<std::uint64_t>>, kViewCount> inbox_epochs_{};
    /**
     * Per-view, per-GPU device counter advanced inside @c publish_combine_kernel .
     * Lives on device so CUDA-graph replay increments a fresh epoch each launch
     * (a host-side counter baked into the graph node would reuse one epoch forever).
     */
    std::array<std::vector<detail::Allocation<std::uint64_t>>, kViewCount> inbox_epoch_counter_{};
    /** Per-view, per-GPU host mirror of launch counts (optional diagnostics; not graph-safe). */
    std::array<std::vector<std::uint64_t>, kViewCount> inbox_launches_{};
    std::array<bool, kViewCount> fresh_{};
    int root_local_gpu{0};
    const System* sys{nullptr};
  };

public:
  /**
   * Allocate per-view per-GPU partials ( @c 3 @c × @c gpu_count scalars), the per-view
   * final slots ( @c 3 @c × @c slot_count scalars on the rank-local root GPU), pinned
   * host mirrors per slot, and (when @c gpu_count > 1 ) a per-view stage-2 staging buffer.
   *
   * @throws std::runtime_error when @c sys.gpu_group() is empty.
   */
  explicit ReductionResult(const System& sys)
      : ReductionResult(sys,
                        reduce::ReductionResultOptions{}) {}

  explicit ReductionResult(const System& sys,
                           reduce::ReductionResultOptions options) {
    const auto& gpu_group = sys.gpu_group();
    const size_t gpu_count = gpu_group.size();
    if (gpu_count == 0U) {
      log::throw_with_log<std::runtime_error>(
          "ReductionResult: System has no GPUs (gpu_group().size() == 0)");
    }
    if (options.slots == 0U) {
      log::throw_with_log<std::invalid_argument>("ReductionResult: slots must be >= 1");
    }

    auto state = std::make_shared<SharedState>();
    state->slot_count = options.slots;
    state->device_uid = reinterpret_cast<std::uint64_t>(&state->device_uid);
    state->host_uid = reinterpret_cast<std::uint64_t>(&state->host_uid);

    state->gpu_count_ = gpu_count;
    for (auto& cursors : state->gpu_view_cursor) {
      cursors.assign(gpu_count, 0U);
    }
    const detail::Gpu& root = gpu_group.devices()[state->root_local_gpu];
    for (size_t v = 0; v < kViewCount; ++v) {
      state->gpu_partials_[v].reserve(gpu_count);
      for (size_t g = 0; g < gpu_count; ++g) {
        const detail::Gpu& gpu = gpu_group.devices()[g];
        state->gpu_partials_[v].push_back(
            gpu.template buffer<T>(1U, /*relative_gpu_id=*/static_cast<int>(g)));
      }
      state->device_slots_[v].reserve(state->slot_count);
      state->host_slots_[v].reserve(state->slot_count);
      state->broadcast_done_[v].reserve(state->slot_count);
      if (gpu_count > 1U) {
        state->device_replicas_[v].resize(state->slot_count * gpu_count);
      }
      for (size_t s = 0; s < state->slot_count; ++s) {
        state->device_slots_[v].push_back(
            root.template buffer<T>(1U, /*relative_gpu_id=*/state->root_local_gpu));
        state->host_slots_[v].push_back(Cpu::pinned_buffer<T>(1U));
        state->slot_done_[v].push_back(root.event());
        state->broadcast_done_[v].push_back(root.event());
        if (gpu_count > 1U) {
          for (size_t g = 0; g < gpu_count; ++g) {
            if (static_cast<int>(g) == state->root_local_gpu) {
              continue;
            }
            const detail::Gpu& gpu = gpu_group.devices()[g];
            state->device_replicas_[v][s * gpu_count + g] =
                gpu.template buffer<T>(1U, /*relative_gpu_id=*/static_cast<int>(g));
          }
        }
      }
      state->fresh_[v] = false;
      if (gpu_count > 1U) {
        state->stage1_done_[v].reserve(gpu_count);
        for (size_t g = 0; g < gpu_count; ++g) {
          state->stage1_done_[v].push_back(gpu_group.devices()[g].event());
        }
        state->stage2_staging_[v] =
            root.template buffer<T>(gpu_count, /*relative_gpu_id=*/state->root_local_gpu);
        state->stage2_partial_ptrs_[v] = root.template buffer<std::uintptr_t>(
            gpu_count, /*relative_gpu_id=*/state->root_local_gpu);
        state->replica_ptrs_[v] = root.template buffer<std::uintptr_t>(
            state->slot_count * gpu_count, /*relative_gpu_id=*/state->root_local_gpu);
        state->inbox_values_[v].reserve(gpu_count);
        state->inbox_epochs_[v].reserve(gpu_count);
        state->inbox_epoch_counter_[v].reserve(gpu_count);
        for (size_t g = 0; g < gpu_count; ++g) {
          const detail::Gpu& gpu = gpu_group.devices()[g];
          state->inbox_values_[v].push_back(
              gpu.template buffer<T>(2U * gpu_count, /*relative_gpu_id=*/static_cast<int>(g)));
          state->inbox_epochs_[v].push_back(gpu.template buffer<std::uint64_t>(
              2U * gpu_count, /*relative_gpu_id=*/static_cast<int>(g)));
          state->inbox_epoch_counter_[v].push_back(
              gpu.template buffer<std::uint64_t>(1U, /*relative_gpu_id=*/static_cast<int>(g)));
        }
        state->inbox_launches_[v].assign(gpu_count, 0U);
      }
    }
    state->sys = &sys;
    state_ = std::move(state);

    // One-shot H→D of the per-GPU partial and replica pointer tables onto the root GPU
    // (peer-combine and peer-broadcast paths). Host staging stays alive until the wait.
    if (gpu_count > 1U) {
      System sys_mut = sys;  // stream() is non-const; System is a shallow handle.
      Stream upload = sys_mut.stream();
      std::vector<detail::Allocation<std::uintptr_t>> staging;
      staging.reserve(2U * kViewCount);
      for (size_t v = 0; v < kViewCount; ++v) {
        auto& host_ptrs = staging.emplace_back(Cpu::pinned_buffer<std::uintptr_t>(gpu_count));
        for (size_t g = 0; g < gpu_count; ++g) {
          host_ptrs.data()[g] =
              reinterpret_cast<std::uintptr_t>(state_->gpu_partials_[v][g].data());
        }
        sys_mut.async_copy(host_ptrs, state_->stage2_partial_ptrs_[v],
                           gpu_count * sizeof(std::uintptr_t), upload);

        const size_t n_rep = state_->slot_count * gpu_count;
        auto& host_reps = staging.emplace_back(Cpu::pinned_buffer<std::uintptr_t>(n_rep));
        for (size_t i = 0; i < n_rep; ++i) {
          const auto& rep = state_->device_replicas_[v][i];
          host_reps.data()[i] =
              rep.data() == nullptr ? 0U : reinterpret_cast<std::uintptr_t>(rep.data());
        }
        sys_mut.async_copy(host_reps, state_->replica_ptrs_[v], n_rep * sizeof(std::uintptr_t),
                           upload);
        for (const auto& epochs : state_->inbox_epochs_[v]) {
          sys_mut.async_memset(epochs, 0, epochs.size() * sizeof(std::uint64_t), upload);
        }
        for (const auto& counter : state_->inbox_epoch_counter_[v]) {
          sys_mut.async_memset(counter, 0, sizeof(std::uint64_t), upload);
        }
      }
      upload.wait();
    }
  }

  /** Completed reduce launches (monotonic); used by readback to pick the active slot. */
  [[nodiscard]] auto
  launch_cursor() const noexcept -> size_t {
    return state_->launch_cursor;
  }

  /** Number of reduce launches of @p view (the unit of @ref wait_value 's @c lag ). */
  [[nodiscard]] auto
  launch_count(DataView view) const noexcept -> size_t {
    return state_->view_cursor[index_(view)];
  }

  [[nodiscard]] auto
  system() const noexcept -> const System& {
    return *state_->sys;
  }

  // ---- Public scalar accessors ---------------------------------------------------------
  //
  // Default DataView::Standard so existing code that only ever reduces over the full
  // owned domain stays source-compatible. The allocations they return are still 1
  // element of T regardless of view.

  /** Stable uid for device-scalar dependency tokens (shared across copies of this handle). */
  [[nodiscard]] auto
  device_uid() const noexcept -> std::uint64_t {
    return state_->device_uid;
  }

  /** Stable uid for host-scalar dependency tokens. */
  [[nodiscard]] auto
  host_uid() const noexcept -> std::uint64_t {
    return state_->host_uid;
  }

  [[nodiscard]] auto
  slot_count() const noexcept -> size_t {
    return state_->slot_count;
  }

  /**
   * Ring slot of the @em current (most recent) reduce launch, in that launch's view (set
   * by @ref begin_launch_slot ). With @c slots == 1 this is always @c 0 .
   */
  [[nodiscard]] auto
  active_slot() const noexcept -> size_t {
    return active_slot(static_cast<DataView>(state_->current_view));
  }

  /** Ring slot of the most recent launch of @p view . */
  [[nodiscard]] auto
  active_slot(DataView view) const noexcept -> size_t {
    const size_t c = state_->view_cursor[index_(view)];
    return c == 0U ? 0U : (c - 1U) % state_->slot_count;
  }

  /** Pointer to the device scalar for @p view in its active slot (stage 2/3 target on root). */
  [[nodiscard]] auto
  device_data(DataView view = DataView::Standard) const noexcept -> T* {
    return state_->device_slots_[index_(view)][active_slot(view)].data();
  }

  /**
   * Device scalar readable on @p local_gpu after @ref broadcast_to_local_gpus .
   * Root GPU returns the canonical stage-2/3 slot; other GPUs return their replica.
   */
  [[nodiscard]] auto
  device_data_local(DataView view,
                    size_t local_gpu) const -> T* {
    if (local_gpu >= state_->gpu_count_) {
      log::throw_with_log<std::out_of_range>(
          "ReductionResult::device_data_local: local_gpu {} >= gpu_count {}", local_gpu,
          state_->gpu_count_);
    }
    if (state_->gpu_count_ == 1U || static_cast<int>(local_gpu) == state_->root_local_gpu) {
      return device_data(view);
    }
    const size_t idx = active_slot_local(view, local_gpu) * state_->gpu_count_ + local_gpu;
    return state_->device_replicas_[index_(view)][idx].data();
  }

  /** Ring slot of @p view 's latest launch as seen by GPU @p local_gpu (see @c gpu_view_cursor ). */
  [[nodiscard]] auto
  active_slot_local(DataView view,
                    size_t local_gpu) const noexcept -> size_t {
    if (state_->gpu_count_ == 1U || static_cast<int>(local_gpu) == state_->root_local_gpu) {
      return active_slot(view);
    }
    const size_t c = state_->gpu_view_cursor[index_(view)][local_gpu];
    return c == 0U ? 0U : (c - 1U) % state_->slot_count;
  }

  /**
   * After stage-2/3 have written the root scalar, peer-copy it to every non-root GPU's
   * replica and make each non-root stream wait for the root broadcast event. No-op when
   * @c gpu_count == 1 .
   */
  auto
  broadcast_to_local_gpus(DataView view,
                          const Stream& stream) -> void {
    if (state_->gpu_count_ <= 1U) {
      return;
    }
    const size_t slot = active_slot(view);
    const size_t root = static_cast<size_t>(state_->root_local_gpu);
    const size_t v = index_(view);
    const auto& src = state_->device_slots_[v][slot];
    const detail::Event& bcast_evt = state_->broadcast_done_[v][slot];
    System sys = *state_->sys;

    // Mark root scalar ready, then each non-root stream waits and peer-Gets its replica.
#if CARBON_BACKEND_IS_CUDALIKE
    {
      const detail::gpu_error_t err = detail::gpu_event_record(bcast_evt.get(), stream[root].get());
      if (err != detail::gpu_success) {
        log::throw_with_log<std::runtime_error>(
            "ReductionResult::broadcast_to_local_gpus: record failed: {}",
            detail::gpu_error_string(err));
      }
    }
    for (size_t g = 0; g < state_->gpu_count_; ++g) {
      if (g == root) {
        continue;
      }
      const detail::gpu_error_t err =
          detail::gpu_stream_wait_event(stream[g].get(), bcast_evt.get(), /*flags=*/0U);
      if (err != detail::gpu_success) {
        log::throw_with_log<std::runtime_error>(
            "ReductionResult::broadcast_to_local_gpus: wait failed: {}",
            detail::gpu_error_string(err));
      }
      const auto& dst_alloc = state_->device_replicas_[v][slot * state_->gpu_count_ + g];
      sys.async_copy(src, dst_alloc, sizeof(T), stream, PeerCopyMode::Get);
    }
#elif CARBON_BACKEND_IS_SYCL
    bcast_evt.event() =
        stream[root].queue().AdaptiveCpp_enqueue_custom_operation([](sycl::interop_handle&) {
        });
    for (size_t g = 0; g < state_->gpu_count_; ++g) {
      if (g == root) {
        continue;
      }
      (void)stream[g].queue().AdaptiveCpp_enqueue_custom_operation(
          [](sycl::interop_handle&) {
          },
          std::vector<sycl::event>{bcast_evt.event()});
      const auto& dst_alloc = state_->device_replicas_[v][slot * state_->gpu_count_ + g];
      sys.async_copy(src, dst_alloc, sizeof(T), stream, PeerCopyMode::Get);
    }
#endif
  }

#if CARBON_BACKEND_IS_CUDALIKE
  /**
   * Ordering half of a broadcast whose replica writes were already enqueued on the root
   * stream (peer-store kernel): record the broadcast event on the root stream and make
   * every non-root stream wait on it. No-op when @c gpu_count == 1 .
   */
  auto
  signal_broadcast(DataView view,
                   const Stream& stream) -> void {
    if (state_->gpu_count_ <= 1U) {
      return;
    }
    const size_t root = static_cast<size_t>(state_->root_local_gpu);
    const detail::Event& bcast_evt = state_->broadcast_done_[index_(view)][active_slot(view)];
    detail::gpu_error_t err = detail::gpu_event_record(bcast_evt.get(), stream[root].get());
    for (size_t g = 0; g < state_->gpu_count_ && err == detail::gpu_success; ++g) {
      if (g != root) {
        err = detail::gpu_stream_wait_event(stream[g].get(), bcast_evt.get(), /*flags=*/0U);
      }
    }
    if (err != detail::gpu_success) {
      log::throw_with_log<std::runtime_error>("ReductionResult::signal_broadcast: {}",
                                              detail::gpu_error_string(err));
    }
  }
#endif

  /**
   * Root-GPU device table of replica addresses for the active slot ( @c gpu_count
   * entries; 0 for the root GPU). Empty allocation when single-GPU.
   */
  [[nodiscard]] auto
  active_replica_ptrs(DataView view) const noexcept -> const std::uintptr_t* {
    const auto& table = state_->replica_ptrs_[index_(view)];
    if (table.data() == nullptr) {
      return nullptr;
    }
    return table.data() + active_slot(view) * state_->gpu_count_;
  }

  /** Host mirror for @p view in @p slot (default: active slot of @p view ). */
  [[nodiscard]] auto
  host_data(DataView view = DataView::Standard,
            size_t slot = static_cast<size_t>(-1)) const noexcept -> T* {
    const size_t s = (slot == static_cast<size_t>(-1)) ? active_slot(view) : slot;
    return state_->host_slots_[index_(view)][s].data();
  }

  /** Device allocation for @p view in the active slot. */
  [[nodiscard]] auto
  device_allocation(DataView view = DataView::Standard) const noexcept
      -> const detail::Allocation<T>& {
    return state_->device_slots_[index_(view)][active_slot(view)];
  }

  [[nodiscard]] auto
  device_allocation(DataView view,
                    size_t slot) const noexcept -> const detail::Allocation<T>& {
    return state_->device_slots_[index_(view)][slot];
  }

  /** Host allocation for @p view in @p slot (default: active slot). */
  [[nodiscard]] auto
  host_allocation(DataView view = DataView::Standard,
                  size_t slot = static_cast<size_t>(-1)) const noexcept
      -> const detail::Allocation<T>& {
    const size_t s = (slot == static_cast<size_t>(-1)) ? active_slot(view) : slot;
    return state_->host_slots_[index_(view)][s];
  }

  [[nodiscard]] auto
  slot_done_event(DataView view,
                  size_t slot) const noexcept -> const detail::Event& {
    return state_->slot_done_[index_(view)][slot];
  }

  /**
   * Read the most recently synced reduction result for @p view. Only meaningful after a
   * @c launch into that view followed by @ref sync ; calling this before either is not
   * undefined behaviour but returns whatever @c new[] gave the host slot.
   */
  [[nodiscard]] auto
  host_value(DataView view = DataView::Standard) const -> T {
    return *host_data(view);
  }

  /**
   * Block until the pinned host slot for launch @c (cursor - 1 - lag) is ready, then return
   * its value. @p lag = 0 is the most recent launch; @p lag = 1 is one launch behind
   * (pipelined convergence checks).
   */
  [[nodiscard]] auto
  wait_value(DataView view = DataView::Standard,
             size_t lag = 0U) const -> T {
    const size_t v = index_(view);
    const size_t launches = state_->view_cursor[v];
    if (launches == 0U) {
      log::throw_with_log<std::runtime_error>(
          "ReductionResult::wait_value: no reduction launch of this view has started yet");
    }
    if (lag >= launches) {
      log::throw_with_log<std::out_of_range>(
          "ReductionResult::wait_value: lag {} >= completed launches {}", lag, launches);
    }
    const size_t launch_idx = launches - 1U - lag;
    const size_t slot = launch_idx % state_->slot_count;
    state_->slot_done_[v][slot].synchronize();  // host wait on readback
    state_->last_host_consumed[v] = launch_idx + 1U;
    return *state_->host_slots_[index_(view)][slot].data();
  }

  /**
   * Return the host slot for launch @c (cursor - 1 - lag) without synchronising
   * @c slot_done . Caller must already have waited for that launch (e.g. a
   * post-@c cudaGraphLaunch event on the Skeleton origin stream — graph-captured
   * @c slot_done events are not host-synchronisable).
   */
  [[nodiscard]] auto
  value_at_lag(DataView view = DataView::Standard,
               size_t lag = 0U) const -> T {
    const size_t v = index_(view);
    const size_t launches = state_->view_cursor[v];
    if (launches == 0U) {
      log::throw_with_log<std::runtime_error>(
          "ReductionResult::value_at_lag: no reduction launch of this view has started yet");
    }
    if (lag >= launches) {
      log::throw_with_log<std::out_of_range>(
          "ReductionResult::value_at_lag: lag {} >= completed launches {}", lag, launches);
    }
    const size_t launch_idx = launches - 1U - lag;
    const size_t slot = launch_idx % state_->slot_count;
    state_->last_host_consumed[v] = launch_idx + 1U;
    return *state_->host_slots_[v][slot].data();
  }

  /** Non-blocking: @c true when @ref wait_value would not block for the same @p lag . */
  [[nodiscard]] auto
  ready(DataView view = DataView::Standard,
        size_t lag = 0U) const -> bool {
    const size_t launches = state_->view_cursor[index_(view)];
    if (launches == 0U || lag >= launches) {
      return false;
    }
    const size_t launch_idx = launches - 1U - lag;
    const size_t slot = launch_idx % state_->slot_count;
    return state_->slot_done_[index_(view)][slot].query();
  }

  /**
   * Combine every fresh per-view host slot through @p op and return the result. Useful
   * after launching @c Internal and @c Boundary separately (and mirroring Neon's
   * @c std == int + bd reduction split) so the user does not have to remember which
   * slots were written.
   *
   * If only one slot is fresh, returns that slot's value verbatim. If no slot is fresh,
   * returns @c op.identity() . Order of combination is Standard, Internal, Boundary; the
   * @p op is required to be associative + commutative so the order does not change the
   * result.
   */
  template <typename Op = reduce::Sum<T>>
  [[nodiscard]] auto
  host_value_combined(Op op = {}) const -> T {
    T acc = op.identity();
    for (size_t v = 0; v < kViewCount; ++v) {
      if (state_->fresh_[v]) {
        acc = op(acc, *host_data(static_cast<DataView>(v)));
      }
    }
    return acc;
  }

  // ---- Stream sync ---------------------------------------------------------------------

  /**
   * Block until every operation queued on @p stream has completed, then return. After
   * @ref sync , @ref host_value reflects the most recent reduction launch into the
   * matching slot.
   *
   * Accepts any stream-group size: in single-GPU / one-rank-per-GPU mode the group has
   * one stream; in multi-GPU mode it has one stream per local GPU and the wait drains
   * every per-GPU stream before returning.
   *
   * @throws std::runtime_error when the underlying backend sync fails.
   */
  auto
  sync(const Stream& stream) const -> void {
    stream.wait();
  }

  // ---- Slot freshness ------------------------------------------------------------------

  /** True if the slot for @p view has been written by a launch since construction. */
  [[nodiscard]] auto
  fresh(DataView view) const noexcept -> bool {
    return state_->fresh_[index_(view)];
  }

  /**
   * Mark the slot for @p view as written. Called by the reduce @c KernelImpl at the end
   * of each successful launch; user code typically does not call this directly.
   */
  auto
  mark_fresh(DataView view) noexcept -> void {
    state_->fresh_[index_(view)] = true;
  }

  /**
   * @brief Reserve the next ring slot at reduce launch entry; waits @p stream on the
   *        prior readback to that slot when reusing it.
   *
   * Called from reduce @c KernelImpl launch paths only.
   */
  auto
  begin_launch_slot(DataView view,
                    const Stream& stream) -> size_t {
    const size_t v = index_(view);
    const size_t slot = state_->view_cursor[v] % state_->slot_count;
    // slots==1: skip stream-wait on the prior slot_done. That wait is what makes a
    // multi-slot ring safe for overlapped host lag-1 reads; with one slot the host must
    // drain between Skeleton::run calls. Skipping also keeps CUDA-graph capture legal
    // when the prior slot_done was recorded outside the capture (e.g. CG init reduce).
    if (state_->slot_count > 1U && state_->view_cursor[v] >= state_->slot_count) {
      wait_slot_done_on_stream_(view, slot, stream);
    }
    state_->view_cursor[v] += 1U;
    state_->launch_cursor += 1U;
    state_->current_view = v;
    state_->gpu_view_cursor[v].assign(state_->gpu_count_, state_->view_cursor[v]);
    return slot;
  }

  /**
   * @brief Per-GPU share of @ref begin_launch_slot for the graph-level executor: the root
   *        GPU's thread advances the shared cursor (and waits the root stream on the slot's
   *        prior readback); every other GPU's thread advances only its own cursor.
   */
  auto
  begin_launch_slot_gpu(DataView view,
                        const Stream& stream,
                        size_t local_gpu) -> size_t {
    const size_t v = index_(view);
    if (static_cast<int>(local_gpu) != state_->root_local_gpu) {
      state_->gpu_view_cursor[v][local_gpu] += 1U;
      return active_slot_local(view, local_gpu);
    }
    const size_t slot = state_->view_cursor[v] % state_->slot_count;
    if (state_->slot_count > 1U && state_->view_cursor[v] >= state_->slot_count) {
      wait_slot_done_on_stream_(view, slot, stream);
    }
    state_->view_cursor[v] += 1U;
    state_->launch_cursor += 1U;
    state_->current_view = v;
    state_->gpu_view_cursor[v][local_gpu] = state_->view_cursor[v];
    return slot;
  }

  auto
  record_readback_done(DataView view,
                       size_t slot,
                       const Stream& stream) -> void {
#ifndef NDEBUG
    const size_t v = index_(view);
    if (state_->view_cursor[v] > 0U && state_->slot_count > 1U) {
      const size_t launch_idx = state_->view_cursor[v] - 1U;
      const size_t min_consumed =
          launch_idx + 1U >= state_->slot_count ? launch_idx + 1U - state_->slot_count : 0U;
      if (min_consumed > 0U && state_->last_host_consumed[v] < min_consumed) {
        log::throw_with_log<std::logic_error>(
            "ReductionResult: readback would overwrite pinned host slot {} before the host "
            "consumed launch {} (last consumed launch index {}); use wait_value with lag or "
            "increase ReductionResultOptions::slots",
            slot, launch_idx, state_->last_host_consumed[v]);
      }
    }
#else
    (void)view;
    (void)slot;
#endif
    record_slot_done_on_stream_(view, slot, stream);
  }

  // ---- Internal accessors for the reduce KernelImpl -----------------------------------
  //
  // These are public because the impls live in a separate translation unit (and are
  // templates that need to instantiate the body inline) but they are not part of the
  // user-facing surface. Treat as detail::-grade API.

  /**
   * Per-view, per-GPU partial scalar; each local GPU's stage-1 output for @p view lands
   * here. Indexed by @c relative_gpu_id (0..gpu_count-1). Separate buffers per view so
   * concurrent Partial Internal / Partial Boundary launches do not race.
   */
  [[nodiscard]] auto
  gpu_partial(DataView view,
              size_t local_gpu) const -> const detail::Allocation<T>& {
    if (local_gpu >= state_->gpu_count_) {
      log::throw_with_log<std::out_of_range>(
          "ReductionResult::gpu_partial: local_gpu {} >= gpu_count {}", local_gpu,
          state_->gpu_count_);
    }
    return state_->gpu_partials_[index_(view)][local_gpu];
  }

  /** @overload Defaults to @ref DataView::Standard . */
  [[nodiscard]] auto
  gpu_partial(size_t local_gpu) const -> const detail::Allocation<T>& {
    return gpu_partial(DataView::Standard, local_gpu);
  }

  /**
   * Per-view stage-2 staging buffer on the rank-local root GPU; size @c gpu_count .
   * Empty (no underlying allocation) when @c gpu_count == 1 because no peer copies are
   * needed.
   */
  [[nodiscard]] auto
  stage2_staging(DataView view = DataView::Standard) const noexcept
      -> const detail::Allocation<T>& {
    return state_->stage2_staging_[index_(view)];
  }

  /**
   * Per-view device pointer table on the root GPU: @c gpu_count entries, each the
   * device address of @ref gpu_partial for that local GPU (as @c std::uintptr_t).
   * Used by the CUDA peer-pointer stage-2 combine.
   */
  [[nodiscard]] auto
  stage2_partial_ptrs(DataView view = DataView::Standard) const noexcept
      -> const detail::Allocation<std::uintptr_t>& {
    return state_->stage2_partial_ptrs_[index_(view)];
  }

  /** Per-GPU "stage-1 partial written" events for @p view (empty when single-GPU). */
  [[nodiscard]] auto
  stage1_done_events(DataView view = DataView::Standard) const noexcept
      -> const std::vector<detail::Event>& {
    return state_->stage1_done_[index_(view)];
  }

  /** Replicated-combine inbox values on GPU @p local_gpu (see @c inbox_values_ ). */
  [[nodiscard]] auto
  inbox_values(DataView view,
               size_t local_gpu) const noexcept -> T* {
    return state_->inbox_values_[index_(view)][local_gpu].data();
  }

  /** Replicated-combine inbox epochs on GPU @p local_gpu (see @c inbox_values_ ). */
  [[nodiscard]] auto
  inbox_epochs(DataView view,
               size_t local_gpu) const noexcept -> std::uint64_t* {
    return state_->inbox_epochs_[index_(view)][local_gpu].data();
  }

  /**
   * Device counter advanced inside @c publish_combine_kernel for GPU @p local_gpu .
   * Pass this pointer into the combine launch (not a host-side epoch integer) so
   * CUDA-graph replay increments a fresh epoch each time.
   */
  [[nodiscard]] auto
  inbox_epoch_counter(DataView view,
                      size_t local_gpu) noexcept -> std::uint64_t* {
    return state_->inbox_epoch_counter_[index_(view)][local_gpu].data();
  }

  /**
   * Host-side bookkeeping mirror of replicated-combine launches (diagnostics).
   * Not used as the kernel epoch — see @ref inbox_epoch_counter .
   */
  auto
  advance_inbox_epoch(DataView view,
                      size_t local_gpu) noexcept -> std::uint64_t {
    return ++state_->inbox_launches_[index_(view)][local_gpu];
  }

  /** Number of local GPUs this destination spans (== @c sys.gpu_group().size() ). */
  [[nodiscard]] auto
  gpu_count() const noexcept -> size_t {
    return state_->gpu_count_;
  }

  /** Logical root GPU for stage-2/3 writes (currently always 0). */
  [[nodiscard]] auto
  root_local_gpu() const noexcept -> int {
    return state_->root_local_gpu;
  }

  /** Device scalar for @p view at @p slot (readback source). */
  [[nodiscard]] auto
  device_data_at(DataView view,
                 size_t slot) const noexcept -> T* {
    return state_->device_slots_[index_(view)][slot].data();
  }

private:
  [[nodiscard]] static auto
  index_(DataView v) noexcept -> size_t {
    return static_cast<size_t>(v);
  }

  std::shared_ptr<SharedState> state_{};

  auto
  wait_slot_done_on_stream_(DataView view,
                            size_t slot,
                            const Stream& stream) const -> void {
    const size_t root = static_cast<size_t>(state_->root_local_gpu);
    if (root >= stream.size()) {
      log::throw_with_log<std::invalid_argument>(
          "ReductionResult::wait_slot_done: root gpu {} >= stream size {}", root, stream.size());
    }
    const detail::Event& evt = state_->slot_done_[index_(view)][slot];
#if CARBON_BACKEND_IS_CUDALIKE
    const detail::gpu_error_t err =
        detail::gpu_stream_wait_event(stream[root].get(), evt.get(), /*flags=*/0U);
    if (err != detail::gpu_success) {
      log::throw_with_log<std::runtime_error>("ReductionResult: gpu_stream_wait_event failed: {}",
                                              detail::gpu_error_string(err));
    }
#elif CARBON_BACKEND_IS_SYCL
    (void)stream[root].queue().AdaptiveCpp_enqueue_custom_operation(
        [](sycl::interop_handle&) {
        },
        std::vector<sycl::event>{evt.event()});
#else
    (void)view;
    (void)slot;
    (void)stream;
#endif
  }

  auto
  record_slot_done_on_stream_(DataView view,
                              size_t slot,
                              const Stream& stream) const -> void {
    const size_t root = static_cast<size_t>(state_->root_local_gpu);
    if (root >= stream.size()) {
      log::throw_with_log<std::invalid_argument>(
          "ReductionResult::record_readback_done: root gpu {} >= stream size {}", root,
          stream.size());
    }
    const detail::Event& evt = state_->slot_done_[index_(view)][slot];
#if CARBON_BACKEND_IS_CUDALIKE
    const detail::gpu_error_t err = detail::gpu_event_record(evt.get(), stream[root].get());
    if (err != detail::gpu_success) {
      log::throw_with_log<std::runtime_error>("ReductionResult: gpu_event_record failed: {}",
                                              detail::gpu_error_string(err));
    }
#elif CARBON_BACKEND_IS_SYCL
    evt.event() =
        stream[root].queue().AdaptiveCpp_enqueue_custom_operation([](sycl::interop_handle&) {
        });
#else
    (void)view;
    (void)slot;
    (void)stream;
#endif
  }
};

}  // namespace carbon
