// SkeletonExecutor::GraphLevel parity: a CG-like device-scalar pipeline (stencil + auto
// halo, Full / Partial / Merge reduces, read_scalar consumers) run repeatedly under every
// OverlapMode must produce bit-identical scalars with the node-level and the graph-level
// executor. Runs back to back without host drains (lag-1 readback) to exercise the
// replicated-combine epoch ring and the per-step host flags.

#include "test_domain.h"

#include <carbon/carbon.h>
#include <carbon/dense.h>
#include <carbon/devices.h>
#include <carbon/kernel.h>
#include <carbon/logging.h>
#include <carbon/reduce.h>
#include <carbon/skeleton.h>
#include <carbon/stencil.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {

using Field = carbon::Dense::Field<double, 1>;
using Span = carbon::Dense::Span;
using Idx = carbon::Dense::Idx;

constexpr int kRuns = 12;

auto
seed(carbon::System& sys,
     Field& f,
     double scale) -> void {
  f.fill_owned_host([scale](carbon::int64_3d c, int) {
    return scale * static_cast<double>((c.x * 7 + c.y * 3 + c.z * 5) % 11 + 1);
  });
  carbon::Stream up = sys.stream();
  carbon::Transfer<double>(sys, f.cpu_buffers(), f.gpu_buffers())(up);
  up.wait();
}

auto
dot_kernel(carbon::Dense& grid,
           Field& a,
           Field& b,
           carbon::ReductionResult<double>& dst,
           std::string name) -> carbon::Kernel {
  return carbon::Kernel::reduce<double>(
      grid,
      [&a, &b](carbon::KernelLoader& loader) {
        const auto ap = loader.read(a);
        const auto bp = loader.read(b);
        return [ap, bp] CARBON_HOST_DEVICE(Span s, Idx idx) -> double {
          return ap.read(s, idx, 0) * bp.read(s, idx, 0);
        };
      },
      dst, carbon::reduce::Sum<double>{}, std::move(name));
}

/** out := 6 in - sum of the six neighbours (zero outside the domain). */
auto
laplace_kernel(carbon::Dense& grid,
               Field& in_field,
               Field& out_field,
               std::string name) -> carbon::Kernel {
  return carbon::Kernel::compute(
      grid,
      [&in_field, &out_field](carbon::KernelLoader& loader) {
        const auto in = loader.read_stencil(in_field);
        auto out = loader.write(out_field);
        return [in, out] CARBON_HOST_DEVICE(Span sp, Idx idx) -> void {
          // Unrolled: a std::array range-for in a device lambda miscompiles here (nvcc #20015).
          const auto xp = in.neighbour(sp, idx, carbon::int8_3d{1, 0, 0}, 0);
          const auto xm = in.neighbour(sp, idx, carbon::int8_3d{-1, 0, 0}, 0);
          const auto yp = in.neighbour(sp, idx, carbon::int8_3d{0, 1, 0}, 0);
          const auto ym = in.neighbour(sp, idx, carbon::int8_3d{0, -1, 0}, 0);
          const auto zp = in.neighbour(sp, idx, carbon::int8_3d{0, 0, 1}, 0);
          const auto zm = in.neighbour(sp, idx, carbon::int8_3d{0, 0, -1}, 0);
          double acc = 6.0 * in.read(sp, idx, 0);
          acc -= xp.valid ? xp.value : 0.0;
          acc -= xm.valid ? xm.value : 0.0;
          acc -= yp.valid ? yp.value : 0.0;
          acc -= ym.valid ? ym.value : 0.0;
          acc -= zp.valid ? zp.value : 0.0;
          acc -= zm.valid ? zm.value : 0.0;
          out.write(sp, idx, 0, acc);
        };
      },
      std::move(name));
}

/** Scalars observed by one configuration, compared bitwise across executors. */
auto
run_config(carbon::System& sys,
           carbon::Dense& grid,
           carbon::OverlapMode mode,
           carbon::SkeletonExecutor executor,
           bool& graph_active) -> std::vector<double> {
  Field p = grid.newField<double, 1>(carbon::MemorySide::HostDevice, "p");
  Field s = grid.newField<double, 1>(carbon::MemorySide::HostDevice, "s");
  Field u = grid.newField<double, 1>(carbon::MemorySide::HostDevice, "u");
  Field r = grid.newField<double, 1>(carbon::MemorySide::HostDevice, "r");
  Field w = grid.newField<double, 1>(carbon::MemorySide::HostDevice, "w");
  seed(sys, p, 1.0);
  seed(sys, s, 0.0);
  seed(sys, u, 0.0);
  seed(sys, r, 0.5);
  seed(sys, w, 0.0);

  const carbon::reduce::ReductionResultOptions ring{.slots = 2U};
  carbon::ReductionResult<double> rr(sys, ring);
  carbon::ReductionResult<double> pap(sys, ring);
  carbon::ReductionResult<double> usum(sys, ring);

  carbon::Skeleton::Options opts(mode);
  opts.executor = executor;

  {
    carbon::Skeleton init(sys, opts);
    init.add(dot_kernel(grid, r, r, rr, "rr0"));
    init.run();
    init.wait();
    (void)rr.wait_value();
  }

  carbon::Skeleton sk(sys, opts);
  sk.add(laplace_kernel(grid, p, s, "s:=Ap"));
  sk.add(dot_kernel(grid, p, s, pap, "pAp"));
  sk.add(carbon::Kernel::compute(
      grid,
      [&u, &r, &p, &s, &rr, &pap](carbon::KernelLoader& loader) {
        auto up = loader.read_write(u);
        auto rp = loader.read_write(r);
        const auto pp = loader.read(p);
        const auto sp = loader.read(s);
        const auto cur = loader.read_scalar(rr);
        const auto den = loader.read_scalar(pap);
        return [up, rp, pp, sp, cur, den] CARBON_HOST_DEVICE(Span sv, Idx idx) -> void {
          const double alpha = cur.value() / den.value();
          up.write(sv, idx, 0, up.read(sv, idx, 0) + alpha * pp.read(sv, idx, 0));
          rp.write(sv, idx, 0, rp.read(sv, idx, 0) - alpha * sp.read(sv, idx, 0));
        };
      },
      "x+=ap;r-=as"));
  sk.add(dot_kernel(grid, r, r, rr, "rr"));
  sk.add(carbon::Kernel::compute(
      grid,
      [&p, &r](carbon::KernelLoader& loader) {
        auto pp = loader.read_write(p);
        const auto rp = loader.read(r);
        return [pp, rp] CARBON_HOST_DEVICE(Span sv, Idx idx) -> void {
          pp.write(sv, idx, 0, rp.read(sv, idx, 0) + 0.25 * pp.read(sv, idx, 0));
        };
      },
      "p:=r+p/4"));
  // Second exchange of p in the same run: per-GPU only behind a reduce with a host fan-in.
  sk.add(laplace_kernel(grid, p, w, "w:=Ap"));
  sk.add(dot_kernel(grid, u, w, usum, "uw"));
  sk.compile();
  graph_active = sk.graph_level_executor_active();

  // Lag-by-one readback of the Standard view, as cg_poisson does with device scalars.
  std::vector<double> seen;
  carbon::ReductionResult<double>* const results[3] = {&rr, &pap, &usum};
  for (int i = 0; i < kRuns; ++i) {
    sk.run();
    if (i > 0) {
      for (auto* r : results) {
        seen.push_back(r->wait_value(carbon::DataView::Standard, 1U));
      }
    }
  }
  sk.wait();
  seen.push_back(rr.wait_value());
  seen.push_back(pap.wait_value());
  seen.push_back(usum.wait_value());
  return seen;
}

}  // namespace

int
main() {
  // The env override would force the node-level baseline onto the graph-level executor.
  ::unsetenv("CARBON_SKELETON_EXECUTOR");
  try {
    carbon::init();
    std::vector<carbon::detail::Gpu> gpus = carbon::get_all_devices();
    if (gpus.size() < 2U) {
      CARBON_LOG_INFO("test_skeleton_graph_executor: <2 GPUs, skip");
      return EXIT_SUCCESS;
    }
    carbon::System sys(gpus);
    carbon::Stencil stencil(
        std::vector<carbon::int32_3d>{
            {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}},
        /*remove_center=*/true);
    const int64_t depth = carbon::test::dense_slab_z(24, gpus.size(), stencil.radius());
    carbon::Dense grid(sys, {12, 10, depth}, stencil);

    const std::array<carbon::OverlapMode, 4> modes{
        carbon::OverlapMode::None, carbon::OverlapMode::Standard, carbon::OverlapMode::Extended,
        carbon::OverlapMode::TwoWayExtended};
    int failures = 0;
    for (const carbon::OverlapMode mode : modes) {
      bool node_graph = false;
      bool graph_graph = false;
      const std::vector<double> node =
          run_config(sys, grid, mode, carbon::SkeletonExecutor::NodeLevel, node_graph);
      const std::vector<double> graph =
          run_config(sys, grid, mode, carbon::SkeletonExecutor::GraphLevel, graph_graph);
      const int m = static_cast<int>(mode);
      if (node_graph || !graph_graph) {
        CARBON_LOG_ERROR("mode {}: executor engagement node={} graph={} (want false/true)", m,
                         node_graph, graph_graph);
        ++failures;
      }
      for (const double v : node) {
        if (!std::isfinite(v)) {
          CARBON_LOG_ERROR("mode {}: non-finite scalar {} (pipeline diverged)", m, v);
          ++failures;
          break;
        }
      }
      if (node.size() != graph.size() ||
          std::memcmp(node.data(), graph.data(), node.size() * sizeof(double)) != 0) {
        for (size_t i = 0; i < node.size() && i < graph.size(); ++i) {
          if (std::memcmp(&node[i], &graph[i], sizeof(double)) != 0) {
            CARBON_LOG_ERROR("mode {}: scalar {} differs: node {:.17g} graph {:.17g}", m, i,
                             node[i], graph[i]);
            break;
          }
        }
        ++failures;
      } else {
        CARBON_LOG_INFO("mode {}: {} scalars bit-identical (last rr {:.17g})", m, node.size(),
                        node[node.size() - 3U]);
      }
    }
    if (failures != 0) {
      CARBON_LOG_ERROR("test_skeleton_graph_executor: {} failure(s)", failures);
      return EXIT_FAILURE;
    }
    CARBON_LOG_INFO("test_skeleton_graph_executor: PASS ({} GPUs)", gpus.size());
    return EXIT_SUCCESS;
  } catch (const std::exception& ex) {
    CARBON_LOG_ERROR("test_skeleton_graph_executor: {}", ex.what());
    return EXIT_FAILURE;
  }
}
