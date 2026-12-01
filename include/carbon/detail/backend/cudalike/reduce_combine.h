#pragma once

/**
 * Stage-2 intra-process combine machinery for the multi-GPU reduce path (CUDA backend).
 *
 * Stage 2 takes one @c T per local GPU (carbon's @c ReductionResult::gpu_partial(g) ,
 * each on the matching GPU) and folds them through the user's @c Op into a single @c T
 * on the rank-local root GPU (@c ReductionResult::device_data(view) ). The fold is run
 * by a tiny one-thread @c __global__ over a contiguous staging buffer
 * ( @c ReductionResult::stage2_staging() , size @c gpu_count , on the root GPU); each
 * per-GPU partial is peer-copied into its slot before the fold launches.
 *
 * Two helpers live here:
 *
 * - @ref combine_partials_kernel — the one-thread @c __global__ that walks the staging
 *   buffer left-to-right, accumulating through @c Op . Callers always launch
 *   @c <<<1, 1>>> ; the loop is sequential because @c gpu_count is 1–8 in practice and
 *   serial @c Op is cheap relative to the peer copies that fed the buffer.
 *
 * - @ref sync_root_after_nonroot — fan-in cross-stream ordering: makes
 *   @c stream[root] wait until every other per-GPU stream has reached the same point.
 *   Carbon's public @c StreamGroup::wait_for is a per-i (zip) primitive, which doesn't
 *   model the gather pattern this stage needs, so the impl drops to the raw CUDA API
 *   inline. Uses scratch @c gpu_event_t s allocated and destroyed in place — the host
 *   side of the call is fast (microseconds) and the events do not survive the launch.
 *
 * Include from @c .cu translation units (or any TU compiled with nvcc).
 */

#include <carbon/cuda_annotation.h>
#include <carbon/detail/backend/cudalike/stream.h>
#include <carbon/logging.h>
#include <carbon/system.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#if CARBON_BACKEND_IS_CUDALIKE
#include <carbon/detail/backend/cuda_like.h>
#endif

namespace carbon::detail::dense {

#if CARBON_CUDALIKE_DEVICE_TU

/**
 * @brief Sequentially fold @p src [0..@p n -1] through @p op into @c *dst .
 *
 * Launched as @c <<<1, 1, 0, stream>>> . Only thread 0 runs the loop; every other
 * grid/block configuration would just race on @c *dst with no benefit since
 * @p n == @c gpu_count is small (1–8 in practice).
 *
 * @tparam T   Reduction value type.
 * @tparam Op  Binary reduction functor; same instance the user passed to
 *             @c make_reduce_kernel . Must be commutative-associative and provide
 *             @c identity() .
 *
 * @param src  Pointer to @p n contiguous @c T s on the same GPU as @p dst (the rank-local
 *             root GPU's stage-2 staging buffer).
 * @param dst  Pointer to one @c T on the same GPU as @p src ; receives the fold.
 * @param n    Number of partials to combine ( @c gpu_count ); must be >= 1.
 * @param op   Reduction operator (passed by value, captured into the kernel).
 */
template <typename T,
          typename Op>
__global__ void
combine_partials_kernel(const T* src,
                        T* dst,
                        int n,
                        Op op,
                        T init) {
  if (blockIdx.x == 0U && threadIdx.x == 0U) {
    T acc = init;
    for (int i = 0; i < n; ++i) {
      acc = op(acc, src[i]);
    }
    *dst = acc;
  }
}

/**
 * @brief Host-side launcher for @ref combine_partials_kernel .
 *
 * Always issues @c <<<1, 1, 0, stream>>> on @p device_id . Sets the current CUDA device
 * to @p device_id first because the @c <<<>>> launch syntax dispatches to the current
 * device, not to whatever device owns @p stream — passing a stream from a different
 * device would produce @c gpu_error_invalid_resource_handle . Returns immediately on
 * @p n == 0 (degenerate empty grid; nothing to combine). Throws @c std::runtime_error
 * on launch failure.
 */
template <typename T,
          typename Op>
inline auto
launch_combine_partials(int device_id,
                        gpu_stream_t stream,
                        const T* src,
                        T* dst,
                        int n,
                        Op op) -> void {
  if (n <= 0) {
    return;
  }
  const gpu_error_t set_err = gpu_set_device(device_id);
  if (set_err != gpu_success) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "launch_combine_partials: gpu_set_device({}) failed: {} (cudaError {})", device_id,
        gpu_error_string(set_err), static_cast<int>(set_err));
  }
  combine_partials_kernel<T, Op><<<1, 1, 0, stream>>>(src, dst, n, op, op.identity());
  const gpu_error_t err = gpu_get_last_error();
  if (err != gpu_success) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "launch_combine_partials: combine_partials_kernel launch failed on device {}: {} "
        "(cudaError {})",
        device_id, gpu_error_string(err), static_cast<int>(err));
  }
}

/**
 * @brief Fold @p n per-GPU partials by reading each @c srcs[i] through UVA/peer access.
 *
 * Replaces N serial 8-byte peer @c cudaMemcpyAsync copies into a staging buffer: the root
 * GPU kernel loads @c *srcs[i] directly (peer access must already be enabled on the
 * @c GpuGroup). @p srcs itself lives on the root GPU (array of device pointers).
 */
template <typename T,
          typename Op>
__global__ void
combine_partials_peer_kernel(const T* const* srcs,
                             T* dst,
                             int n,
                             Op op,
                             T init) {
  if (blockIdx.x == 0U && threadIdx.x == 0U) {
    T acc = init;
    for (int i = 0; i < n; ++i) {
      acc = op(acc, *srcs[i]);
    }
    *dst = acc;
  }
}

/**
 * @brief Host-side launcher for @ref combine_partials_peer_kernel .
 */
template <typename T,
          typename Op>
inline auto
launch_combine_partials_peer(int device_id,
                             gpu_stream_t stream,
                             const T* const* srcs_on_root,
                             T* dst,
                             int n,
                             Op op) -> void {
  if (n <= 0) {
    return;
  }
  const gpu_error_t set_err = gpu_set_device(device_id);
  if (set_err != gpu_success) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "launch_combine_partials_peer: gpu_set_device({}) failed: {} (cudaError {})", device_id,
        gpu_error_string(set_err), static_cast<int>(set_err));
  }
  combine_partials_peer_kernel<T, Op><<<1, 1, 0, stream>>>(srcs_on_root, dst, n, op, op.identity());
  const gpu_error_t err = gpu_get_last_error();
  if (err != gpu_success) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "launch_combine_partials_peer: combine_partials_peer_kernel launch failed on device "
        "{}: {} (cudaError {})",
        device_id, gpu_error_string(err), static_cast<int>(err));
  }
}

/**
 * @brief Fold @p n peer partials into @c *dst and also store the result into every
 *        non-null @c replicas[i] (peer stores). Combine and broadcast in one launch.
 *
 * @p srcs is a device pointer table (any GPU that can read it); @p replicas may be
 * @c nullptr (no broadcast).
 */
template <typename T,
          typename Op>
__global__ void
combine_partials_peer_bcast_kernel(const T* const* srcs,
                                   T* dst,
                                   const std::uintptr_t* replicas,
                                   int n,
                                   Op op,
                                   T init) {
  if (blockIdx.x == 0U && threadIdx.x == 0U) {
    T acc = init;
    for (int i = 0; i < n; ++i) {
      acc = op(acc, *srcs[i]);
    }
    *dst = acc;
    if (replicas != nullptr) {
      for (int i = 0; i < n; ++i) {
        if (replicas[i] != 0U) {
          *reinterpret_cast<T*>(replicas[i]) = acc;
        }
      }
    }
  }
}

/** @brief Copy @c *src into every non-null @c replicas[i] (peer stores), one thread. */
template <typename T>
__global__ void
broadcast_scalar_kernel(const T* src,
                        const std::uintptr_t* replicas,
                        int n) {
  if (blockIdx.x == 0U && threadIdx.x == 0U) {
    const T v = *src;
    for (int i = 0; i < n; ++i) {
      if (replicas[i] != 0U) {
        *reinterpret_cast<T*>(replicas[i]) = v;
      }
    }
  }
}

/**
 * @brief Host launcher for @ref combine_partials_peer_bcast_kernel on @p device_id .
 *        Sets the current device (the @c <<<>>> launch targets the current device).
 */
template <typename T,
          typename Op>
inline auto
launch_combine_partials_peer_bcast(int device_id,
                                   gpu_stream_t stream,
                                   const T* const* srcs,
                                   T* dst,
                                   const std::uintptr_t* replicas,
                                   int n,
                                   Op op) -> void {
  if (n <= 0) {
    return;
  }
  gpu_error_t err = gpu_set_device(device_id);
  if (err == gpu_success) {
    combine_partials_peer_bcast_kernel<T, Op>
        <<<1, 1, 0, stream>>>(srcs, dst, replicas, n, op, op.identity());
    err = gpu_get_last_error();
  }
  if (err != gpu_success) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "launch_combine_partials_peer_bcast: launch failed on device {}: {} (cudaError {})",
        device_id, gpu_error_string(err), static_cast<int>(err));
  }
}

/** @brief Host launcher for @ref broadcast_scalar_kernel on @p device_id . */
template <typename T>
inline auto
launch_broadcast_scalar(int device_id,
                        gpu_stream_t stream,
                        const T* src,
                        const std::uintptr_t* replicas,
                        int n) -> void {
  if (n <= 0 || replicas == nullptr) {
    return;
  }
  gpu_error_t err = gpu_set_device(device_id);
  if (err == gpu_success) {
    broadcast_scalar_kernel<T><<<1, 1, 0, stream>>>(src, replicas, n);
    err = gpu_get_last_error();
  }
  if (err != gpu_success) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "launch_broadcast_scalar: launch failed on device {}: {} (cudaError {})", device_id,
        gpu_error_string(err), static_cast<int>(err));
  }
}

/** Largest local GPU count the replicated combine supports (inbox pointers go by value). */
inline constexpr int kMaxInboxGpus = 16;

/** Every GPU's inbox (values + epochs), passed to @ref publish_combine_kernel by value. */
template <typename T>
struct InboxSet {
  T* values[kMaxInboxGpus];
  unsigned long long* epochs[kMaxInboxGpus];
};

/**
 * @brief Replicated combine of one reduce launch on GPU @p self , one thread.
 *
 * Atomically advances @p epoch_counter on device (so CUDA-graph replay does not
 * reuse a host-baked epoch), publishes @c *partial into entry
 * @c (epoch & 1) * n + self of every GPU's inbox, fences, stores @p epoch into the
 * matching epoch entries, spins until its own inbox holds @p epoch for every source,
 * then folds left-to-right through @p op. A non-null @p host_out (pinned, UVA) also
 * receives the result.
 *
 * The epoch-parity double buffer is reuse-safe without host or event ordering: GPU @c h
 * overwrites parity @c p at launch @c e+2 only after its own combine of @c e+1 , which
 * waited for every GPU's publish of @c e+1 , each issued after that GPU's combine of
 * @c e on the same stream.
 */
template <typename T,
          typename Op>
__global__ void
publish_combine_kernel(const T* partial,
                       InboxSet<T> inboxes,
                       int n,
                       int self,
                       unsigned long long* epoch_counter,
                       T* out,
                       T* host_out,
                       Op op,
                       T init) {
  if (blockIdx.x != 0U || threadIdx.x != 0U) {
    return;
  }
  // atomicAdd returns the previous value; epoch is 1-based like the old host counter.
  const unsigned long long epoch = atomicAdd(epoch_counter, 1ULL) + 1ULL;
  const int base = static_cast<int>(epoch & 1ULL) * n;
  const T v = *partial;
  for (int d = 0; d < n; ++d) {
    inboxes.values[d][base + self] = v;
  }
  __threadfence_system();
  for (int d = 0; d < n; ++d) {
    *reinterpret_cast<volatile unsigned long long*>(&inboxes.epochs[d][base + self]) = epoch;
  }
  const volatile unsigned long long* own_epochs = inboxes.epochs[self] + base;
  const T* own_values = inboxes.values[self] + base;
  for (int s = 0; s < n; ++s) {
    while (own_epochs[s] < epoch) {
    }
  }
  __threadfence();
  T acc = init;
  for (int s = 0; s < n; ++s) {
    if constexpr (std::is_arithmetic_v<T>) {
      acc = op(acc, *reinterpret_cast<const volatile T*>(own_values + s));
    } else {
      acc = op(acc, own_values[s]);
    }
  }
  *out = acc;
  if (host_out != nullptr) {
    *host_out = acc;
  }
}

/** @brief Host launcher for @ref publish_combine_kernel ; returns the launch status. */
template <typename T,
          typename Op>
inline auto
launch_publish_combine(int device_id,
                       gpu_stream_t stream,
                       const T* partial,
                       const InboxSet<T>& inboxes,
                       int n,
                       int self,
                       unsigned long long* epoch_counter,
                       T* out,
                       T* host_out,
                       Op op) -> gpu_error_t {
  gpu_error_t err = gpu_set_device(device_id);
  if (err == gpu_success) {
    publish_combine_kernel<T, Op><<<1, 1, 0, stream>>>(partial, inboxes, n, self, epoch_counter,
                                                       out, host_out, op, op.identity());
    err = gpu_get_last_error();
  }
  return err;
}

/**
 * @brief @c *out = op(op(init, *a), *b) , one thread (TwoWay merge on one GPU); also into
 *        a non-null pinned @p host_out .
 */
template <typename T,
          typename Op>
__global__ void
merge_pair_kernel(const T* a,
                  const T* b,
                  T* out,
                  T* host_out,
                  Op op,
                  T init) {
  if (blockIdx.x == 0U && threadIdx.x == 0U) {
    const T v = op(op(init, *a), *b);
    *out = v;
    if (host_out != nullptr) {
      *host_out = v;
    }
  }
}

/** @brief Host launcher for @ref merge_pair_kernel ; returns the launch status. */
template <typename T,
          typename Op>
inline auto
launch_merge_pair(int device_id,
                  gpu_stream_t stream,
                  const T* a,
                  const T* b,
                  T* out,
                  T* host_out,
                  Op op) -> gpu_error_t {
  gpu_error_t err = gpu_set_device(device_id);
  if (err == gpu_success) {
    merge_pair_kernel<T, Op><<<1, 1, 0, stream>>>(a, b, out, host_out, op, op.identity());
    err = gpu_get_last_error();
  }
  return err;
}

#endif  // CARBON_CUDALIKE_DEVICE_TU

#if CARBON_BACKEND_IS_CUDALIKE

/**
 * @brief Cross-stream fan-in: @c streams[root] waits until every other per-GPU stream
 *        in @p streams has reached the current submission point.
 *
 * For each non-root @p i , records a one-shot @c gpu_event_disable_timing event on
 * @c streams[i] then immediately calls @c gpu_stream_wait_event on @c streams[root] for
 * it. Events are destroyed before the function returns; the wait itself is on-device
 * (no host fence). Empty groups and groups of size <= 1 are no-ops.
 *
 * Carbon's public @c StreamGroup::wait_for is a per-i (zip) primitive — it pairs
 * @c streams[i] with @c events[i] — which is the natural shape for the halo exchange
 * but does not model this gather. The reduce path needs the fan-in for stage 2 and is
 * the only intra-detail caller, so the helper lives here rather than in the public
 * stream_group.h .
 *
 * @throws std::runtime_error on any underlying CUDA failure. Best-effort drain: every
 *         non-root stream is attempted before the throw so a failure on one GPU does
 *         not leave straggler events around.
 */
inline auto
sync_root_after_nonroot(const ::carbon::System& sys,
                        const ::carbon::Stream& streams,
                        size_t root) -> void {
  const size_t n = streams.size();
  if (n <= 1U) {
    return;
  }
  if (root >= n) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "sync_root_after_nonroot: root index {} out of range for {} streams", root, n);
  }
  // A CUDA event must be *created* on the same device that owns the stream it
  // is recorded on, otherwise gpu_event_record returns invalid-resource-handle.
  // The caller's current device is arbitrary here (e.g. the reduce stage-1
  // fan-out issues its per-GPU launches from an OpenMP team, so which device is
  // current on return is unspecified), so pin the device to each stream's GPU
  // before its create+record. Restore the caller's current device on exit.
  int prev_device = 0;
  const gpu_error_t get_err = gpu_get_device(&prev_device);
  std::vector<gpu_event_t> events;
  events.reserve(n);
  gpu_error_t first_err = get_err;

  for (size_t i = 0; i < n; ++i) {
    if (i == root) {
      events.push_back(nullptr);
      continue;
    }
    const gpu_error_t set_err = gpu_set_device(sys.gpu_group().devices()[i].device_id());
    if (set_err != gpu_success) {
      if (first_err == gpu_success) {
        first_err = set_err;
      }
      events.push_back(nullptr);
      continue;
    }
    gpu_event_t ev = nullptr;
    gpu_error_t err = gpu_event_create_with_flags(&ev, gpu_event_disable_timing);
    if (err != gpu_success) {
      if (first_err == gpu_success) {
        first_err = err;
      }
      events.push_back(nullptr);
      continue;
    }
    err = gpu_event_record(ev, streams[i].get());
    if (err != gpu_success && first_err == gpu_success) {
      first_err = err;
    }
    err = gpu_stream_wait_event(streams[root].get(), ev, 0);
    if (err != gpu_success && first_err == gpu_success) {
      first_err = err;
    }
    events.push_back(ev);
  }

  (void)gpu_set_device(prev_device);

  for (gpu_event_t ev : events) {
    if (ev != nullptr) {
      const gpu_error_t err = gpu_event_destroy(ev);
      if (err != gpu_success && first_err == gpu_success) {
        first_err = err;
      }
    }
  }

  if (first_err != gpu_success) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "sync_root_after_nonroot: CUDA error: {} (cudaError {})", gpu_error_string(first_err),
        static_cast<int>(first_err));
  }
}

/**
 * @brief Record @p events [g] on @c streams[g] (the per-GPU "stage-1 done" point).
 *
 * @p events [g] must have been created on GPU @c g ; recording needs no current-device
 * switch. Throws on the first failure after attempting every GPU.
 */
inline auto
record_per_gpu(const ::carbon::Stream& streams,
               const std::vector<Event>& events,
               size_t first,
               size_t last) -> void {
  gpu_error_t first_err = gpu_success;
  for (size_t g = first; g < last; ++g) {
    const gpu_error_t err = gpu_event_record(events[g].get(), streams[g].get());
    if (err != gpu_success && first_err == gpu_success) {
      first_err = err;
    }
  }
  if (first_err != gpu_success) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "record_per_gpu: gpu_event_record failed: {} (cudaError {})", gpu_error_string(first_err),
        static_cast<int>(first_err));
  }
}

/**
 * @brief @c streams[waiter] waits for every @p events [g] , @c g != @p waiter .
 *
 * Cross-device waits need no current-device switch. The events must already have been
 * recorded on the host (a wait on a never-recorded event is a no-op).
 */
inline auto
wait_all_but(const ::carbon::Stream& streams,
             const std::vector<Event>& events,
             size_t waiter) -> void {
  gpu_error_t first_err = gpu_success;
  for (size_t g = 0; g < events.size(); ++g) {
    if (g == waiter) {
      continue;
    }
    const gpu_error_t err = gpu_stream_wait_event(streams[waiter].get(), events[g].get(), 0);
    if (err != gpu_success && first_err == gpu_success) {
      first_err = err;
    }
  }
  if (first_err != gpu_success) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "wait_all_but: gpu_stream_wait_event failed: {} (cudaError {})",
        gpu_error_string(first_err), static_cast<int>(first_err));
  }
}

/**
 * @brief Persistent-event variant of the fan-in: record @p events [g] on every non-root
 *        stream and make @c streams[root] wait on them. No event create/destroy and no
 *        device switches per call.
 */
inline auto
sync_root_after_nonroot(const ::carbon::Stream& streams,
                        size_t root,
                        const std::vector<Event>& events) -> void {
  const size_t n = streams.size();
  if (n <= 1U) {
    return;
  }
  if (root >= n || events.size() != n) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "sync_root_after_nonroot: root {} / {} events for {} streams", root, events.size(), n);
  }
  gpu_error_t first_err = gpu_success;
  for (size_t g = 0; g < n; ++g) {
    if (g == root) {
      continue;
    }
    gpu_error_t err = gpu_event_record(events[g].get(), streams[g].get());
    if (err == gpu_success) {
      err = gpu_stream_wait_event(streams[root].get(), events[g].get(), 0);
    }
    if (err != gpu_success && first_err == gpu_success) {
      first_err = err;
    }
  }
  if (first_err != gpu_success) {
    ::carbon::log::throw_with_log<std::runtime_error>(
        "sync_root_after_nonroot: CUDA error: {} (cudaError {})", gpu_error_string(first_err),
        static_cast<int>(first_err));
  }
}

#endif  // CARBON_BACKEND_IS_CUDALIKE

}  // namespace carbon::detail::dense
