#include <carbon/carbon.h>
#include <carbon/dense.h>
#include <carbon/kernel.h>
#include <carbon/logging.h>
#include <carbon/qcriterion.h>

#include "expect_throw.h"

#include <stdexcept>
#include <vector>

// KernelLoader::read_stencil rejects a Dense field split into several z-slabs when the grid has
// no z halo: Dense neighbour reads trust the halo to cover the stencil, so the reads across a
// slab interface would leave the buffer. A single slab, or a grid built with a Stencil, is
// accepted.
namespace {

auto
make_zavg_kernel(carbon::Dense& dense,
                 carbon::Dense::Field<float,
                                      1>& in,
                 carbon::Dense::Field<float,
                                      1>& out) -> carbon::Kernel {
  return carbon::Kernel::compute(
      dense,
      [&in, &out](carbon::KernelLoader& loader) {
        const auto src = loader.read_stencil(in);
        const auto dst = loader.write(out);
        return [src, dst] CARBON_HOST_DEVICE(carbon::Dense::Span s, carbon::Dense::Idx idx) {
          const auto zp = src.neighbour(s, idx, carbon::int8_3d{0, 0, 1}, 0);
          const auto zm = src.neighbour(s, idx, carbon::int8_3d{0, 0, -1}, 0);
          dst.write(s, idx, 0, zp.valid && zm.valid ? 0.5F * (zp.value + zm.value) : 0.0F);
        };
      },
      "zavg");
}

}  // namespace

int
main() {
  carbon::init();
  if (carbon::device_count() <= 0) {
    return 0;
  }
  const carbon::int64_3d extent{8, 4, 8};
  const carbon::Stencil radius1(
      std::vector<carbon::int32_3d>{
          {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}},
      /*remove_center=*/true);

  std::vector<carbon::detail::Gpu> one = carbon::get_all_devices();
  one.erase(one.begin() + 1, one.end());
  {
    carbon::System sys(one);
    carbon::Dense dense(sys, extent);
    auto velocity = dense.newField<float, 3>(carbon::MemorySide::Device);
    auto q = dense.newField<float, 1>(carbon::MemorySide::Device);
    CARBON_EXPECT_NOTHROW(carbon::make_qcriterion_kernel(dense, velocity, q));
    CARBON_EXPECT_NOTHROW(make_zavg_kernel(dense, q, q));
  }

  if (carbon::device_count() < 2) {
    CARBON_LOG_INFO("test_stencil_halo_guard: fewer than 2 devices, skipping the multi-slab cases");
    return 0;
  }
  std::vector<carbon::detail::Gpu> two = carbon::get_all_devices();
  two.erase(two.begin() + 2, two.end());
  carbon::System sys(two);
  {
    carbon::Dense dense(sys, extent);
    auto velocity = dense.newField<float, 3>(carbon::MemorySide::Device);
    auto in = dense.newField<float, 1>(carbon::MemorySide::Device);
    auto out = dense.newField<float, 1>(carbon::MemorySide::Device);
    CARBON_EXPECT_THROW(carbon::make_qcriterion_kernel(dense, velocity, out),
                        std::invalid_argument);
    CARBON_EXPECT_THROW(make_zavg_kernel(dense, in, out), std::invalid_argument);
  }
  {
    carbon::Dense dense(sys, extent, radius1);
    auto velocity = dense.newField<float, 3>(carbon::MemorySide::Device);
    auto in = dense.newField<float, 1>(carbon::MemorySide::Device);
    auto out = dense.newField<float, 1>(carbon::MemorySide::Device);
    carbon::Stream stream = sys.stream();
    carbon::make_qcriterion_kernel(dense, velocity, out).launch(stream);
    make_zavg_kernel(dense, in, out).launch(stream);
    stream.wait();
  }
  return 0;
}
