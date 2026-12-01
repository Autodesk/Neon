// KernelLoader::read_scalar: a reduce writes a device scalar, a following compute
// kernel reads it in the same Skeleton (OverlapMode None and Standard).

#include <carbon/carbon.h>
#include <carbon/cuda_annotation.h>
#include <carbon/dense.h>
#include <carbon/kernel.h>
#include <carbon/logging.h>
#include <carbon/memory_side.h>
#include <carbon/reduce.h>
#include <carbon/skeleton.h>
#include <carbon/stencil.h>
#include <carbon/system.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

namespace {

constexpr int64_t kWidth = 16;
constexpr int64_t kHeight = 8;
constexpr int64_t kDepth = 8;

[[nodiscard]] auto
make_stencil() -> carbon::Stencil {
  return carbon::Stencil(
      std::vector<carbon::int32_3d>{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}},
      /*remove_center=*/true);
}

using Dense = carbon::Dense;
using Span = Dense::Span;
using Idx = Dense::Idx;
using Field = Dense::Field<float, 1>;

[[nodiscard]] auto
build_map_sum(Dense& dense,
              Field& field,
              carbon::ReductionResult<float>& out,
              std::string name) -> carbon::Kernel {
  return carbon::Kernel::reduce(
      dense,
      [&field](carbon::KernelLoader& loader) {
        const auto in = loader.read(field);
        return [in] CARBON_HOST_DEVICE(Span s, Idx idx) -> float {
          return in.read(s, idx, 0);
        };
      },
      out, carbon::reduce::Sum<float>{}, std::move(name));
}

[[nodiscard]] auto
build_stencil_sum(Dense& dense,
                  Field& field,
                  carbon::ReductionResult<float>& out,
                  std::string name) -> carbon::Kernel {
  return carbon::Kernel::reduce(
      dense,
      [&field](carbon::KernelLoader& loader) {
        const auto in = loader.read_stencil(field);
        return [in] CARBON_HOST_DEVICE(Span s, Idx idx) -> float {
          return in.read(s, idx, 0);
        };
      },
      out, carbon::reduce::Sum<float>{}, std::move(name));
}

// y := scale * x, with scale from the device scalar of @p sum.
[[nodiscard]] auto
build_scale_by_scalar(Dense& dense,
                      Field& x,
                      Field& y,
                      carbon::ReductionResult<float>& sum,
                      std::string name) -> carbon::Kernel {
  return carbon::Kernel::compute(
      dense,
      [&x, &y, &sum](carbon::KernelLoader& loader) {
        const auto xp = loader.read(x);
        const auto yp = loader.write(y);
        const auto scale = loader.read_scalar(sum);
        return [xp, yp, scale] CARBON_HOST_DEVICE(Span s, Idx idx) {
          yp.write(s, idx, 0, scale.value() * xp.read(s, idx, 0));
        };
      },
      std::move(name));
}

[[nodiscard]] auto
fields_match(const Dense& dense,
             const Field& got,
             float expected) -> bool {
  for (size_t g = 0; g < dense.gpu_count(); ++g) {
    const Span& span = dense.spans()[g];
    const float* h = got.cpu_buffers()[g].data();
    const carbon::int64_3d owned = span.logic_extent();
    for (int64_t iz = 0; iz < owned.z; ++iz) {
      for (int64_t iy = 0; iy < owned.y; ++iy) {
        for (int64_t ix = 0; ix < owned.x; ++ix) {
          const auto vi = span.set_and_validate(carbon::DataView::Standard, ix, iy, iz);
          if (!vi.valid) {
            continue;
          }
          const int64_t off = span.linear_offset(vi.idx, 0);
          if (std::fabs(h[off] - expected) > 1.0e-4F) {
            return false;
          }
        }
      }
    }
  }
  return true;
}

[[nodiscard]] auto
has_edge(const carbon::Skeleton& sk,
         size_t from,
         size_t to) -> bool {
  const auto& succs = sk.min_edges()[from];
  return std::find(succs.begin(), succs.end(), to) != succs.end();
}

[[nodiscard]] auto
run_pipeline(carbon::System& sys,
             Dense& dense,
             Field& x,
             Field& y,
             carbon::OverlapMode mode,
             bool stencil_reduce) -> int {
  carbon::ReductionResult<float> sum(sys);
  carbon::Skeleton sk(sys, carbon::Skeleton::Options{mode});
  if (stencil_reduce) {
    sk.add(x.make_halo_kernel("halo_x"));
    sk.add(build_stencil_sum(dense, x, sum, "sum_x"));
  } else {
    sk.add(build_map_sum(dense, x, sum, "sum_x"));
  }
  sk.add(build_scale_by_scalar(dense, x, y, sum, "y:=sum*x"));
  sk.compile();

  // The last user kernel must depend on the reduce (RAW on ScalarDevice).
  const auto& eff = sk.effective_kernels();
  size_t reduce_idx = static_cast<size_t>(-1);
  size_t scale_idx = static_cast<size_t>(-1);
  for (size_t i = 0; i < eff.size(); ++i) {
    if (eff[i].name() == "sum_x" ||
        std::string{eff[i].name()}.find("sum_x") == 0) {
      reduce_idx = i;
    }
    if (eff[i].name() == "y:=sum*x") {
      scale_idx = i;
    }
  }
  if (reduce_idx == static_cast<size_t>(-1) || scale_idx == static_cast<size_t>(-1)) {
    CARBON_LOG_ERROR("test_reduce_scalar_read: could not find sum_x / y:=sum*x in effective "
                     "kernels (mode={}, stencil={})",
                     static_cast<int>(mode), stencil_reduce);
    return EXIT_FAILURE;
  }
  // With OCC split, Partial Internal/Boundary + Merge replace the reduce; the scale
  // must still wait on the Merge (or the unsplit reduce under None).
  bool ok_edge = false;
  for (size_t i = 0; i < eff.size(); ++i) {
    if (eff[i].name() == "sum_x" || std::string{eff[i].name()}.find("sum_x") == 0) {
      if (has_edge(sk, i, scale_idx)) {
        ok_edge = true;
        break;
      }
    }
  }
  if (!ok_edge) {
    CARBON_LOG_ERROR(
        "test_reduce_scalar_read: missing ScalarDevice RAW edge from sum_x to y:=sum*x "
        "(mode={}, stencil={})\n{}",
        static_cast<int>(mode), stencil_reduce, sk.export_launch_order());
    return EXIT_FAILURE;
  }

  sk.run();
  sk.wait();
  carbon::Stream st = sys.stream();
  sum.sync(st);
  st.wait();

  const float expected_sum = sum.host_value();
  carbon::Transfer<float>(sys, y.gpu_buffers(), y.cpu_buffers())(st);
  st.wait();

  // x was filled with 1.0 on every owned cell, so y should be expected_sum everywhere.
  if (!fields_match(dense, y, expected_sum)) {
    CARBON_LOG_ERROR(
        "test_reduce_scalar_read: y field mismatch (expected all cells = {}, mode={}, "
        "stencil={})",
        expected_sum, static_cast<int>(mode), stencil_reduce);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

}  // namespace

int
main() {
  carbon::init();
  if (carbon::device_count() <= 0) {
    CARBON_LOG_ERROR("test_reduce_scalar_read: no CUDA devices");
    return EXIT_FAILURE;
  }

  // One GPU: the scalar lives on the only device (Gpu is not default-constructible,
  // so shrink with pop_back rather than resize).
  std::vector<carbon::detail::Gpu> one = carbon::get_all_devices();
  while (one.size() > 1U) {
    one.pop_back();
  }
  carbon::System sys(one);
  Dense dense(sys, {kWidth, kHeight, kDepth}, make_stencil());
  Field x = dense.newField<float, 1>(carbon::MemorySide::HostDevice, "x");
  Field y = dense.newField<float, 1>(carbon::MemorySide::HostDevice, "y");
  x.fill_owned_host([](carbon::int64_3d, int) {
    return 1.0F;
  });
  y.fill_owned_host([](carbon::int64_3d, int) {
    return 0.0F;
  });
  carbon::Stream st = sys.stream();
  carbon::Transfer<float>(sys, x.cpu_buffers(), x.gpu_buffers())(st);
  carbon::Transfer<float>(sys, y.cpu_buffers(), y.gpu_buffers())(st);
  st.wait();

  if (run_pipeline(sys, dense, x, y, carbon::OverlapMode::None, /*stencil_reduce=*/false) !=
      EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  if (run_pipeline(sys, dense, x, y, carbon::OverlapMode::Standard, /*stencil_reduce=*/true) !=
      EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }

  // Multi-GPU device-scalar coverage lives in test_reduce_scalar_multi_gpu.cu
  // (broadcast_to_local_gpus + read_scalar on every local GPU).

  return EXIT_SUCCESS;
}
