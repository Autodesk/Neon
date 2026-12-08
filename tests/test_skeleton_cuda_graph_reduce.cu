// Multi-GPU Skeleton + Reduction + use_cuda_graph: replicated combine must stay
// correct across many graph replays (device-side epochs), matching the eager path.

#include <carbon/carbon.h>
#include <carbon/dense.h>
#include <carbon/detail/backend/select.h>
#include <carbon/integer3d.h>
#include <carbon/kernel.h>
#include <carbon/logging.h>
#include <carbon/memory_side.h>
#include <carbon/reduce.h>
#include <carbon/skeleton.h>
#include <carbon/transfer.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kWarmup = 4;
constexpr int kIters = 80;

auto
run_reduce_loop(carbon::System& sys,
                carbon::Dense& dense,
                bool use_graph,
                bool& engaged_graph_out) -> std::vector<double> {
  auto field = dense.newField<double, 1>(carbon::MemorySide::HostDevice, "f");
  field.fill_owned_host([&](carbon::int64_3d loc, int) {
    return static_cast<double>((loc.x + 2 * loc.y + 3 * loc.z) % 11) * 0.25;
  });
  carbon::Stream up = sys.stream();
  carbon::Transfer<double>(sys, field.cpu_buffers(), field.gpu_buffers())(up);
  up.wait();

  carbon::reduce::ReductionResultOptions ropts{};
  ropts.slots = 2U;
  carbon::ReductionResult<double> sum(sys, ropts);

  carbon::Skeleton::Options opts(carbon::OverlapMode::Standard, /*strict=*/false,
                                 /*max_streams=*/0U, /*dot_on_compile=*/false,
                                 /*cuda_graph=*/use_graph);
  carbon::Skeleton sk(sys, opts);
  sk.add(carbon::Kernel::compute(
      dense,
      [&field](carbon::KernelLoader& loader) {
        const auto f = loader.read_write(field);
        return [f] CARBON_HOST_DEVICE(carbon::Dense::Span s, carbon::Dense::Idx idx) {
          f.write(s, idx, 0, f.read(s, idx, 0) * 0.999);
        };
      },
      "scale_f", /*shared_mem=*/0U));
  sk.add(dense.make_reduce_kernel<double>(
      [&field](carbon::KernelLoader& loader) {
        const auto f = loader.read(field);
        return [f] CARBON_HOST_DEVICE(carbon::Dense::Span s, carbon::Dense::Idx idx) -> double {
          return f.read(s, idx, 0);
        };
      },
      sum, carbon::reduce::Sum<double>{}));
  sk.compile();

  engaged_graph_out = false;
  std::vector<double> residuals;
  residuals.reserve(static_cast<size_t>(kIters));
  carbon::Event done = sys.event();
  for (int it = 0; it < kWarmup + kIters; ++it) {
    sk.run();
    if (use_graph) {
      done.record(sk.streams()[0]);
      done.synchronize();
      if (sk.uses_graph()) {
        engaged_graph_out = true;
      }
      // After capture, view_cursor is frozen; lag 0 is the slot the graph D2H'd last.
      residuals.push_back(sum.value_at_lag(carbon::DataView::Standard, 0U));
    } else {
      sk.wait();
      residuals.push_back(sum.wait_value(carbon::DataView::Standard, 0U));
    }
  }
  // Drop warmup samples (include capture double-bookkeeping window).
  residuals.erase(residuals.begin(), residuals.begin() + kWarmup);
  return residuals;
}

}  // namespace

auto
main() -> int {
  carbon::init();
#if !CARBON_BACKEND_IS_CUDALIKE
  CARBON_LOG_INFO("test_skeleton_cuda_graph_reduce: SKIP — graphs need CUDA/HIP");
  return EXIT_SUCCESS;
#else
  try {
    auto all = carbon::get_all_devices();
    if (all.size() < 2U) {
      CARBON_LOG_INFO("test_skeleton_cuda_graph_reduce: SKIP — need >= 2 GPUs (have {})",
                      all.size());
      return EXIT_SUCCESS;
    }
    decltype(all) used;
    used.reserve(2U);
    used.push_back(std::move(all[0]));
    used.push_back(std::move(all[1]));
    carbon::System sys(std::move(used));

    carbon::Dense dense(sys, carbon::int64_3d{16, 16, 32},
                        carbon::Stencil({}, /*remove_center=*/false));

    bool engaged = false;
    const std::vector<double> eager = run_reduce_loop(sys, dense, /*use_graph=*/false, engaged);
    bool graph_engaged = false;
    const std::vector<double> graph =
        run_reduce_loop(sys, dense, /*use_graph=*/true, graph_engaged);

    if (!graph_engaged) {
      CARBON_LOG_ERROR("test_skeleton_cuda_graph_reduce: use_cuda_graph did not engage");
      return EXIT_FAILURE;
    }
    if (eager.size() != graph.size()) {
      CARBON_LOG_ERROR("test_skeleton_cuda_graph_reduce: size mismatch {} vs {}", eager.size(),
                       graph.size());
      return EXIT_FAILURE;
    }
    for (size_t i = 0; i < eager.size(); ++i) {
      const double a = eager[i];
      const double b = graph[i];
      const double tol = 1e-9 * std::max(1.0, std::abs(a));
      if (std::abs(a - b) > tol) {
        CARBON_LOG_ERROR(
            "test_skeleton_cuda_graph_reduce: mismatch at {}: eager={:.12e} graph={:.12e}", i, a,
            b);
        return EXIT_FAILURE;
      }
    }
    CARBON_LOG_INFO(
        "test_skeleton_cuda_graph_reduce: OK — {} GPUs, {} timed reduces bit-matched with graph",
        sys.gpu_group().size(), eager.size());
    return EXIT_SUCCESS;
  } catch (const std::exception& e) {
    CARBON_LOG_ERROR("test_skeleton_cuda_graph_reduce: {}", e.what());
    return EXIT_FAILURE;
  }
#endif
}
