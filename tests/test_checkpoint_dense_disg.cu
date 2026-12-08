// carbon::CheckpointWriter / CheckpointReader on carbon::DenseDisg (single-process).
//
// Writes a float scalar and an int32 x3 field from a DenseDisg over every GPU, then reloads them
// into the same grid and into a one-GPU DenseDisg of the same extent (the native payload is in
// global z order, so a single-process checkpoint is independent of the GPU count). A Dense
// reader accepts the checkpoint (the two families share the native file); npy / level options
// are rejected.

#include <carbon/carbon.h>
#include <carbon/checkpoint.h>
#include <carbon/dense.h>
#include <carbon/dense_disg.h>
#include <carbon/memory_side.h>
#include <carbon/stencil.h>

#include "test_checkpoint_util.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace ct = carbon::test;

constexpr int kSentinel = -7777;

#define REQUIRE(cond, ...)                                              \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "test_checkpoint_dense_disg: " __VA_ARGS__); \
      std::fprintf(stderr, "\n");                                       \
      return 1;                                                         \
    }                                                                   \
  } while (false)

// Per-cell offset into a DenseDisg host mirror (see test_native_io_disg.cu).
[[nodiscard]] auto
disg_addr(const carbon::DenseDisg::Span& span,
          int64_t bz,
          int64_t x,
          int64_t y,
          int c,
          int components) -> int64_t {
  const int64_t lz = span.logic_extent().z;
  const int64_t xdim = span.haloed_extent().x;
  const int64_t xy = span.xy_slab_elements();
  int64_t region_first_z = 0;
  int64_t region_z_dim = 1;
  int64_t off = x + y * xdim;
  if (bz <= 1 || bz >= lz) {
    region_first_z = bz;
  } else {
    region_first_z = 2;
    region_z_dim = lz - 2;
    off += (bz - 2) * xy;
  }
  return off + xy * (region_first_z * static_cast<int64_t>(components) +
                     static_cast<int64_t>(c) * region_z_dim);
}

[[nodiscard]] auto
encode(int64_t x,
       int64_t y,
       int64_t gz,
       int c) -> std::int32_t {
  return static_cast<std::int32_t>(gz * 100000 + y * 1000 + x * 10 + c);
}

/** Visit every cell of every slab: @c fn(value&, x, y, global_z, c, is_halo) . */
template <typename T,
          int C,
          typename Fn>
void
for_each_cell(const carbon::DenseDisg& disg,
              carbon::DenseDisg::Field<T,
                                       C>& field,
              Fn&& fn) {
  for (size_t g = 0; g < disg.spans().size(); ++g) {
    const auto& span = disg.spans()[g];
    const auto haloed = span.haloed_extent();
    const int64_t halo_z = span.halo_z();
    const int64_t lim_z = span.logic_extent().z;
    // Global z of owned row bz is z_offset + bz - halo_z.
    const int64_t z0 = span.z_offset() - halo_z;
    T* h = field.cpu_buffers()[g].data();
    for (int64_t bz = 0; bz < haloed.z; ++bz) {
      const bool is_halo = bz < halo_z || bz >= halo_z + lim_z;
      for (int64_t y = 0; y < haloed.y; ++y) {
        for (int64_t x = 0; x < haloed.x; ++x) {
          for (int c = 0; c < C; ++c) {
            fn(h[disg_addr(span, bz, x, y, c, C)], x, y, z0 + bz, c, is_halo);
          }
        }
      }
    }
  }
}

template <typename T,
          int C>
void
seed(const carbon::DenseDisg& disg,
     carbon::DenseDisg::Field<T,
                              C>& field,
     bool owned) {
  for_each_cell<T, C>(
      disg, field, [owned](T& v, int64_t x, int64_t y, int64_t z, int c, bool halo) {
        v = (owned && !halo) ? static_cast<T>(encode(x, y, z, c)) : static_cast<T>(kSentinel);
      });
}

template <typename T,
          int C>
[[nodiscard]] auto
mismatches(const carbon::DenseDisg& disg,
           carbon::DenseDisg::Field<T,
                                    C>& field) -> size_t {
  size_t bad = 0;
  for_each_cell<T, C>(disg, field, [&bad](T& v, int64_t x, int64_t y, int64_t z, int c, bool halo) {
    const T want = halo ? static_cast<T>(kSentinel) : static_cast<T>(encode(x, y, z, c));
    if (v != want) {
      if (bad < 4U) {
        std::fprintf(stderr, "  (%lld,%lld,%lld) c=%d got %g want %g halo=%d\n",
                     static_cast<long long>(x), static_cast<long long>(y),
                     static_cast<long long>(z), c, static_cast<double>(v),
                     static_cast<double>(want), static_cast<int>(halo));
      }
      ++bad;
    }
  });
  return bad;
}

auto
run() -> int {
  carbon::init();
  if (carbon::device_count() < 1) {
    std::printf("test_checkpoint_dense_disg: no CUDA devices, skipping\n");
    return 0;
  }
  carbon::System sys(carbon::get_all_devices());
  const size_t n_gpus = sys.gpu_group().size();
  const carbon::int64_3d global{4, 5, 4 * static_cast<int64_t>(n_gpus)};
  const carbon::DenseDisg disg(sys, global, /*halo_z=*/1);

  auto s = disg.newField<float, 1>(carbon::MemorySide::Host);
  auto v = disg.newField<std::int32_t, 3>(carbon::MemorySide::Host);
  seed<float, 1>(disg, s, /*owned=*/true);
  seed<std::int32_t, 3>(disg, v, /*owned=*/true);

  const fs::path dir = "carbon_checkpoint_dense_disg_test";
  fs::remove_all(dir);
  {
    carbon::CheckpointWriter w(dir.string(), disg, /*step=*/11, /*time=*/2.0);
    w.add("s", s).add("v", v);
    REQUIRE(ct::throws<std::invalid_argument>("npy on DenseDisg",
                                              [&] {
                                                w.add("s_npy", s, carbon::CheckpointFormat::Npy);
                                              }),
            "npy must be rejected on DenseDisg");
    REQUIRE(ct::throws<std::invalid_argument>("level on DenseDisg",
                                              [&] {
                                                w.add("s_l0", s, carbon::CheckpointFormat::Bin, 0);
                                              }),
            "a level must be rejected on DenseDisg");
    w.commit();
  }

  const carbon::System sys1 = ct::single_gpu_system();
  const carbon::DenseDisg disg1(sys1, global, /*halo_z=*/1);
  for (const carbon::DenseDisg* target : {&disg, &disg1}) {
    carbon::CheckpointReader r(dir.string(), *target);
    REQUIRE(r.step() == 11 && r.time() == 2.0, "step / time did not round-trip");
    auto s2 = target->newField<float, 1>(carbon::MemorySide::Host);
    auto v2 = target->newField<std::int32_t, 3>(carbon::MemorySide::Host);
    seed<float, 1>(*target, s2, /*owned=*/false);
    seed<std::int32_t, 3>(*target, v2, /*owned=*/false);
    r.load("s", s2);
    r.load("v", v2);
    const size_t gpus = target->spans().size();
    REQUIRE((mismatches<float, 1>(*target, s2) == 0U), "s mismatches on %zu GPU(s)", gpus);
    REQUIRE((mismatches<std::int32_t, 3>(*target, v2) == 0U), "v mismatches on %zu GPU(s)", gpus);
  }

  carbon::Stencil stencil(std::vector<carbon::int32_3d>{{0, 0, -1}, {0, 0, 1}},
                          /*remove_center=*/true);
  const carbon::Dense dense(sys, global, std::move(stencil));
  {
    carbon::CheckpointReader r(dir.string(), dense);
    auto sd = dense.newField<float, 1>(carbon::MemorySide::Host);
    r.load("s", sd);
  }

  fs::remove_all(dir);
  std::printf("test_checkpoint_dense_disg: ok (%zu GPUs)\n", n_gpus);
  return 0;
}

}  // namespace

int
main() {
  try {
    return run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_checkpoint_dense_disg: unexpected exception: %s\n", e.what());
    return 1;
  }
}
