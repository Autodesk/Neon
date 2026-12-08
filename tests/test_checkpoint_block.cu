// carbon::CheckpointWriter / CheckpointReader on a sparse carbon::Block, plus the
// checkpoint::load_block grid rebuild.
//
//   1. Build a sparse Block on every GPU (a spherical octant: whole bricks dropped at the far
//      corner, partial bricks on the surface, a partial brick row at the top in z) and write a
//      float x3 field as bin and an int32 field as npy.
//   2. Reload into fresh fields on the same grid and compare every owned brick.
//   3. Rebuild the grid with load_block on all GPUs and on one GPU: identical bricks and masks,
//      and the fields load into the rebuilt grids at the right voxels.
//   4. Negative paths: a grid with different bricks, a different brick size, a Dense grid, a
//      Block-invalid format / level, a truncated payload.

#include <carbon/block.h>
#include <carbon/carbon.h>
#include <carbon/checkpoint.h>
#include <carbon/dense.h>
#include <carbon/memory_side.h>
#include <carbon/stencil.h>

#include "test_checkpoint_util.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using SB = carbon::detail::block::DefaultStaticBlock;
using BlockGrid = carbon::Block<SB>;
namespace fs = std::filesystem;
namespace ct = carbon::test;

#define REQUIRE(cond, ...)                                         \
  do {                                                             \
    if (!(cond)) {                                                 \
      std::fprintf(stderr, "test_checkpoint_block: " __VA_ARGS__); \
      std::fprintf(stderr, "\n");                                  \
      return 1;                                                    \
    }                                                              \
  } while (false)

[[nodiscard]] auto
encode_u(int64_t x,
         int64_t y,
         int64_t z,
         int c) -> float {
  return static_cast<float>(z * 10000 + y * 100 + x) + 0.25F * static_cast<float>(c);
}

[[nodiscard]] auto
encode_rho(int64_t x,
           int64_t y,
           int64_t z,
           int /*c*/) -> std::int32_t {
  return static_cast<std::int32_t>(-(z * 10000 + y * 100 + x));
}

[[nodiscard]] auto
make_block(carbon::System sys,
           const carbon::int64_3d& extent,
           bool full) -> BlockGrid {
  const int64_t r2 = (extent.x * extent.x + extent.y * extent.y + extent.z * extent.z) / 2;
  return BlockGrid(std::move(sys), extent, [full, r2](const carbon::int64_3d& v) -> bool {
    return full || v.x * v.x + v.y * v.y + v.z * v.z < r2;
  });
}

auto
run() -> int {
  carbon::init();
  auto devices = carbon::get_all_devices();
  if (devices.empty()) {
    std::printf("test_checkpoint_block: no CUDA devices, skipping\n");
    return 0;
  }
  const size_t n_gpus = devices.size();
  carbon::System sys(carbon::detail::GpuGroup{std::move(devices)});
  const carbon::System sys1 = ct::single_gpu_system();

  const int64_t brick_rows = 2 * static_cast<int64_t>(std::max<size_t>(n_gpus, 2U));
  const carbon::int64_3d extent{20, 12, SB::MemZ * brick_rows + 3};
  const BlockGrid block = make_block(sys, extent, /*full=*/false);
  REQUIRE(block.block_count() > 0U, "the sparse grid has no bricks");

  auto u = block.newField<float, 3>(carbon::MemorySide::Host, "u");
  auto rho = block.newField<std::int32_t, 1>(carbon::MemorySide::Host, "rho");
  ct::fill_bricks<SB, 3>(block, u.cpu_buffers(), encode_u);
  ct::fill_bricks<SB, 1>(block, rho.cpu_buffers(), encode_rho);

  const fs::path dir = "carbon_checkpoint_block_test";
  fs::remove_all(dir);
  {
    carbon::CheckpointWriter w(dir.string(), block, /*step=*/7, /*time=*/1.5);
    w.add("u", u).add("rho", rho, carbon::CheckpointFormat::Npy);

    REQUIRE(ct::throws<std::invalid_argument>("npz on a Block",
                                              [&] {
                                                w.add("u_npz", u, carbon::CheckpointFormat::Npz);
                                              }),
            "npz must be rejected on a Block");
    REQUIRE(ct::throws<std::invalid_argument>("level on a Block",
                                              [&] {
                                                w.add("u_l0", u, carbon::CheckpointFormat::Bin, 0);
                                              }),
            "a level must be rejected on a Block");
    REQUIRE(ct::throws<std::invalid_argument>("duplicate name",
                                              [&] {
                                                w.add("u", u);
                                              }),
            "a duplicate field name must be rejected");
    w.commit();
  }
  for (const char* f : {"manifest.json", "topology.bin", "u.bin", "rho.npy"}) {
    REQUIRE(fs::exists(dir / f), "%s missing after commit", f);
  }
  const auto brick_bytes = static_cast<std::uintmax_t>(SB::VoxelCount) * sizeof(float) * 3U;
  REQUIRE(fs::file_size(dir / "u.bin") == brick_bytes * block.block_count(),
          "u.bin has %ju bytes, expected %ju",
          static_cast<std::uintmax_t>(fs::file_size(dir / "u.bin")),
          brick_bytes * block.block_count());

  // 2. Same-grid round trip.
  {
    carbon::CheckpointReader r(dir.string(), block);
    REQUIRE(r.step() == 7 && r.time() == 1.5, "step / time did not round-trip");
    REQUIRE(r.topology_id() != 0U, "a Block checkpoint must carry a topology id");
    REQUIRE(r.field_entry("rho").format == "npy", "rho should be recorded as npy");
    auto u2 = block.newField<float, 3>(carbon::MemorySide::Host);
    auto rho2 = block.newField<std::int32_t, 1>(carbon::MemorySide::Host);
    r.load("u", u2);
    r.load("rho", rho2);
    REQUIRE((ct::count_brick_mismatches<SB, 3>("u", block, u2.cpu_buffers(), encode_u) == 0U),
            "u mismatches after the round trip");
    REQUIRE((ct::count_brick_mismatches<SB, 1>("rho", block, rho2.cpu_buffers(), encode_rho) == 0U),
            "rho mismatches after the round trip");
    auto wrong = block.newField<double, 3>(carbon::MemorySide::Host);
    REQUIRE(ct::throws<std::invalid_argument>("dtype mismatch",
                                              [&] {
                                                r.load("u", wrong);
                                              }),
            "a dtype mismatch must be rejected");
  }

  // 3. Rebuild on every GPU and on one GPU; both load the fields at the right voxels.
  for (const carbon::System* target : {static_cast<const carbon::System*>(&sys), &sys1}) {
    const BlockGrid rebuilt = carbon::checkpoint::load_block<SB>(*target, dir.string());
    REQUIRE(rebuilt.gpu_count() == target->gpu_group().size(), "rebuilt grid has the wrong GPUs");
    REQUIRE(rebuilt.block_count() == block.block_count(), "rebuilt grid has %u bricks, want %u",
            rebuilt.block_count(), block.block_count());
    REQUIRE(ct::same_topology(rebuilt, block), "rebuilt grid has different bricks or masks");
    carbon::CheckpointReader r(dir.string(), rebuilt);
    auto u3 = rebuilt.newField<float, 3>(carbon::MemorySide::Host);
    auto rho3 = rebuilt.newField<std::int32_t, 1>(carbon::MemorySide::Host);
    r.load("u", u3);
    r.load("rho", rho3);
    REQUIRE((ct::count_brick_mismatches<SB, 3>("u (rebuilt)", rebuilt, u3.cpu_buffers(),
                                               encode_u) == 0U),
            "u mismatches on the rebuilt %zu-GPU grid", rebuilt.gpu_count());
    REQUIRE((ct::count_brick_mismatches<SB, 1>("rho (rebuilt)", rebuilt, rho3.cpu_buffers(),
                                               encode_rho) == 0U),
            "rho mismatches on the rebuilt %zu-GPU grid", rebuilt.gpu_count());
  }

  // 4. Negative paths.
  {
    const BlockGrid full = make_block(sys, extent, /*full=*/true);
    REQUIRE(ct::throws<std::invalid_argument>("topology mismatch",
                                              [&] {
                                                carbon::CheckpointReader r(dir.string(), full);
                                              }),
            "a grid with different bricks must be rejected");

    using SB4 = carbon::detail::block::StaticBlock<4, 4, 4>;
    const carbon::Block<SB4> small(sys, extent, [](const carbon::int64_3d&) {
      return true;
    });
    REQUIRE(ct::throws<std::invalid_argument>("brick mismatch",
                                              [&] {
                                                carbon::CheckpointReader r(dir.string(), small);
                                              }),
            "a grid with a different brick size must be rejected");
    REQUIRE(ct::throws<std::invalid_argument>("rebuild brick mismatch",
                                              [&] {
                                                (void)carbon::checkpoint::load_block<SB4>(
                                                    sys, dir.string());
                                              }),
            "load_block with a different brick size must be rejected");
    REQUIRE(ct::throws<std::invalid_argument>("rebuild as Mgrid",
                                              [&] {
                                                (void)carbon::checkpoint::load_mgrid(sys,
                                                                                     dir.string());
                                              }),
            "load_mgrid on a Block checkpoint must be rejected");

    carbon::Stencil stencil(std::vector<carbon::int32_3d>{{0, 0, -1}, {0, 0, 1}},
                            /*remove_center=*/true);
    const carbon::Dense dense(sys, extent, std::move(stencil));
    REQUIRE(ct::throws<std::invalid_argument>("Dense reader",
                                              [&] {
                                                carbon::CheckpointReader r(dir.string(), dense);
                                              }),
            "a Dense reader on a Block checkpoint must be rejected");

    fs::resize_file(dir / "u.bin", fs::file_size(dir / "u.bin") - 4U);
    carbon::CheckpointReader r(dir.string(), block);
    auto u4 = block.newField<float, 3>(carbon::MemorySide::Host);
    REQUIRE(ct::throws<std::runtime_error>("truncated payload",
                                           [&] {
                                             r.load("u", u4);
                                           }),
            "a truncated payload must be rejected");
  }

  fs::remove_all(dir);
  std::printf("test_checkpoint_block: ok (%zu GPUs, %u bricks)\n", n_gpus, block.block_count());
  return 0;
}

}  // namespace

int
main() {
  try {
    return run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_checkpoint_block: unexpected exception: %s\n", e.what());
    return 1;
  }
}
