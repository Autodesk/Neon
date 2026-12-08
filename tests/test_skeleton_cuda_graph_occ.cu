// Multi-stream OCC + Options::use_cuda_graph: Standard overlap stencil schedule
// must engage the explicit launch-order graph builder and stay bit-identical to
// the eager path.

#include <carbon/carbon.h>
#include <carbon/dense.h>
#include <carbon/detail/backend/select.h>
#include <carbon/integer3d.h>
#include <carbon/kernel.h>
#include <carbon/logging.h>
#include <carbon/memory_side.h>
#include <carbon/skeleton.h>
#include <carbon/stencil.h>
#include <carbon/transfer.h>

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kIters = 80;

auto
make_stencil_step(carbon::Dense& dense,
                  carbon::Dense::Field<float,
                                       1>& in,
                  carbon::Dense::Field<float,
                                       1>& out,
                  std::string name) -> carbon::Kernel {
  return carbon::Kernel::compute(
      dense,
      [&in, &out](carbon::KernelLoader& loader) {
        const auto i = loader.read_stencil(in);
        const auto o = loader.write(out);
        return [i, o] CARBON_HOST_DEVICE(carbon::Dense::Span s, carbon::Dense::Idx idx) {
          const float c = i.read(s, idx, 0);
          constexpr auto kMode = carbon::BoundaryMode::PeriodicZ;
          const auto zp = i.neighbour<kMode>(s, idx, carbon::int8_3d{0, 0, +1}, 0);
          const auto zm = i.neighbour<kMode>(s, idx, carbon::int8_3d{0, 0, -1}, 0);
          const float up = zp.valid ? zp.value : c;
          const float dn = zm.valid ? zm.value : c;
          o.write(s, idx, 0, 0.5F * c + 0.25F * up + 0.25F * dn);
        };
      },
      std::move(name),
      /*shared_mem=*/0U);
}

auto
download_field(carbon::System& sys,
               carbon::Dense::Field<float,
                                    1>& field) -> std::vector<float> {
  carbon::Stream dl = sys.stream();
  carbon::Transfer<float>(sys, field.gpu_buffers(), field.cpu_buffers())(dl);
  dl.wait();
  std::vector<float> flat;
  for (size_t g = 0; g < field.cpu_buffers().size(); ++g) {
    const float* src = field.cpu_buffers()[g].data();
    const size_t n = field.cpu_buffers()[g].size();
    for (size_t i = 0; i < n; ++i) {
      flat.push_back(src[i]);
    }
  }
  return flat;
}

auto
run_occ(carbon::System& sys,
        carbon::Dense& dense,
        bool use_graph,
        bool& engaged_graph_out,
        size_t& num_streams_out) -> std::vector<float> {
  auto a = dense.newField<float, 1>(carbon::MemorySide::HostDevice, "a");
  auto b = dense.newField<float, 1>(carbon::MemorySide::HostDevice, "b");
  a.fill_owned_host([&](carbon::int64_3d loc, int) {
    return static_cast<float>((loc.x + 3 * loc.y + 5 * loc.z) % 13) * 0.1F;
  });
  b.fill_owned_host([&](carbon::int64_3d, int) {
    return 0.0F;
  });

  carbon::Stream up = sys.stream();
  carbon::Transfer<float>(sys, a.cpu_buffers(), a.gpu_buffers())(up);
  carbon::Transfer<float>(sys, b.cpu_buffers(), b.gpu_buffers())(up);
  up.wait();

  carbon::Skeleton::Options opts(carbon::OverlapMode::Standard, /*strict=*/false,
                                 /*max_streams=*/0U, /*dot_on_compile=*/false,
                                 /*cuda_graph=*/use_graph);
  carbon::Skeleton sk_ab(sys, opts);
  sk_ab.add(make_stencil_step(dense, a, b, "step_ab"));
  carbon::Skeleton sk_ba(sys, opts);
  sk_ba.add(make_stencil_step(dense, b, a, "step_ba"));
  sk_ab.compile();
  sk_ba.compile();
  num_streams_out = sk_ab.num_streams();

  engaged_graph_out = false;
  for (int it = 0; it < kIters; ++it) {
    carbon::Skeleton& sk = (it % 2 == 0) ? sk_ab : sk_ba;
    sk.run();
    sk.wait();
    if (use_graph && sk.uses_graph()) {
      engaged_graph_out = true;
    }
  }
  return download_field(sys, a);
}

}  // namespace

auto
main() -> int {
  carbon::init();
#if !CARBON_BACKEND_IS_CUDALIKE
  CARBON_LOG_INFO("test_skeleton_cuda_graph_occ: SKIP — graphs need CUDA/HIP");
  return 0;
#else
  auto all = carbon::get_all_devices();
  if (all.empty()) {
    CARBON_LOG_INFO("test_skeleton_cuda_graph_occ: SKIP — no devices");
    return 0;
  }
  // Keep at most 2 devices so the test stays light; 1 GPU still exercises
  // multi-stream Standard OCC.
  const size_t n_use = all.size() >= 2U ? 2U : all.size();
  decltype(all) used;
  used.reserve(n_use);
  for (size_t i = 0; i < n_use; ++i) {
    used.push_back(std::move(all[i]));
  }
  carbon::System sys(std::move(used));

  carbon::Stencil stencil(std::vector<carbon::int32_3d>{{0, 0, -1}, {0, 0, 1}},
                          /*remove_center=*/true);
  const carbon::int64_3d global{16, 16, 8 * static_cast<int64_t>(n_use)};
  carbon::Dense dense(sys, global, std::move(stencil), carbon::BoundaryMode::PeriodicZ);

  bool engaged_eager = false;
  size_t streams_eager = 0U;
  const auto eager = run_occ(sys, dense, /*use_graph=*/false, engaged_eager, streams_eager);

  bool engaged_graph = false;
  size_t streams_graph = 0U;
  const auto graph = run_occ(sys, dense, /*use_graph=*/true, engaged_graph, streams_graph);

  if (streams_eager < 2U || streams_graph < 2U) {
    CARBON_LOG_ERROR(
        "test_skeleton_cuda_graph_occ: expected multi-stream OCC schedule, got {} / {}",
        streams_eager, streams_graph);
    return 1;
  }
  if (!engaged_graph) {
    CARBON_LOG_ERROR("test_skeleton_cuda_graph_occ: use_cuda_graph did not engage uses_graph()");
    return 1;
  }
  if (eager.size() != graph.size()) {
    CARBON_LOG_ERROR("test_skeleton_cuda_graph_occ: size mismatch {} vs {}", eager.size(),
                     graph.size());
    return 1;
  }
  for (size_t i = 0; i < eager.size(); ++i) {
    if (eager[i] != graph[i]) {
      CARBON_LOG_ERROR("test_skeleton_cuda_graph_occ: mismatch at {}: eager={} graph={}", i,
                       eager[i], graph[i]);
      return 1;
    }
  }
  CARBON_LOG_INFO(
      "test_skeleton_cuda_graph_occ: OK — {} GPUs, {} streams, {} cells bit-identical with graph",
      n_use, streams_graph, eager.size());
  return 0;
#endif
}
