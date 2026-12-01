// Multi-GPU ReductionResult device scalars via KernelLoader::read_scalar.
//
// After a reduce, every local GPU must see the merged scalar in a follow-on
// compute kernel (broadcast_to_local_gpus). Skips with fewer than 2 devices.

#include <carbon/carbon.h>
#include <carbon/cpu.h>
#include <carbon/cuda_annotation.h>
#include <carbon/dense.h>
#include <carbon/kernel.h>
#include <carbon/logging.h>
#include <carbon/memory_side.h>
#include <carbon/reduce.h>
#include <carbon/skeleton.h>
#include <carbon/system.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

using Dense = carbon::Dense;
using Span = Dense::Span;
using Idx = Dense::Idx;
using Field = Dense::Field<double, 1>;

}  // namespace

int
main() {
  carbon::init();
  if (carbon::device_count() < 2) {
    CARBON_LOG_INFO("test_reduce_scalar_multi_gpu: <2 devices, skipping");
    return EXIT_SUCCESS;
  }

  carbon::System sys(carbon::get_all_devices());
  Dense dense(sys, carbon::int64_3d{16, 16, 32});
  carbon::Stream stream = sys.stream();

  carbon::ReductionResult<double> result(sys);
  Field out = dense.newField<double, 1>(carbon::MemorySide::Device, "scalar_out");

  carbon::Skeleton sk(sys);
  sk.add(carbon::Kernel::reduce(
      dense,
      [](carbon::KernelLoader&) {
        return [] CARBON_HOST_DEVICE(Span, Idx) -> double {
          return 1.0;
        };
      },
      result, carbon::reduce::Sum<double>{}, "sum_ones"));
  sk.add(carbon::Kernel::compute(
      dense,
      [&result, &out](carbon::KernelLoader& loader) {
        const auto sc = loader.read_scalar(result);
        auto o = loader.write(out);
        return [sc, o] CARBON_HOST_DEVICE(Span s, Idx idx) {
          o.write(s, idx, 0, sc.value());
        };
      },
      "write_scalar"));
  sk.compile();
  sk.run();
  sk.wait();

  result.sync(stream);
  stream.wait();
  const double want = result.host_value();
  const double expect_cells = static_cast<double>(16 * 16 * 32);
  if (std::abs(want - expect_cells) > 1e-6) {
    CARBON_LOG_ERROR("test_reduce_scalar_multi_gpu: host total {} != {}", want, expect_cells);
    return EXIT_FAILURE;
  }

  for (size_t g = 0; g < sys.gpu_group().size(); ++g) {
    const size_t n = out.gpu_buffers()[g].size();
    auto host = carbon::Cpu::pinned_buffer<double>(n);
    sys.async_copy(out.gpu_buffers()[g], host, n * sizeof(double), stream);
    stream.wait();
    if (std::abs(host.data()[0] - want) > 1e-9) {
      CARBON_LOG_ERROR("test_reduce_scalar_multi_gpu: GPU {} cell0 {} != {}", g, host.data()[0],
                       want);
      return EXIT_FAILURE;
    }
  }

  CARBON_LOG_INFO("test_reduce_scalar_multi_gpu: PASS ({} GPUs, scalar={})", sys.gpu_group().size(),
                  want);
  return EXIT_SUCCESS;
}
