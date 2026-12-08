// carbon::CheckpointWriter / CheckpointReader on a sparse carbon::Block under MPI
// (one rank per GPU).
//
//   1. Every rank writes its own payload and topology shard (<file>.rank<N>); rank 0 merges the
//      topology shards into the global brick count and topology id at commit.
//   2. Every rank reloads its bricks into fresh fields.
//   3. load_block reads every rank's topology shard and rebuilds the same per-rank bricks.
//   4. A grid with different bricks is rejected on every rank (the verdict is collective).

#include <carbon/block.h>
#include <carbon/carbon.h>
#include <carbon/checkpoint.h>
#include <carbon/distributed.h>
#include <carbon/memory_side.h>

#include "test_checkpoint_util.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>

namespace {

using SB = carbon::detail::block::DefaultStaticBlock;
using BlockGrid = carbon::Block<SB>;
namespace fs = std::filesystem;
namespace ct = carbon::test;

#define REQUIRE(cond, ...)                                                 \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "test_checkpoint_block_dist: rank %d: ", rank); \
      std::fprintf(stderr, __VA_ARGS__);                                   \
      std::fprintf(stderr, "\n");                                          \
      return 1;                                                            \
    }                                                                      \
  } while (false)

[[nodiscard]] auto
encode(int64_t x,
       int64_t y,
       int64_t z,
       int c) -> float {
  return static_cast<float>(z * 10000 + y * 100 + x) + 0.25F * static_cast<float>(c);
}

[[nodiscard]] auto
make_block(const carbon::System& sys,
           const carbon::int64_3d& extent,
           bool full) -> BlockGrid {
  const int64_t r2 = (extent.x * extent.x + extent.y * extent.y + extent.z * extent.z) / 2;
  return BlockGrid(sys, extent, [full, r2](const carbon::int64_3d& v) -> bool {
    return full || v.x * v.x + v.y * v.y + v.z * v.z < r2;
  });
}

auto
run(const std::shared_ptr<const carbon::Distributed>& distributed) -> int {
  const int rank = distributed->world_rank();
  const int world = distributed->world_size();
  const carbon::System sys(distributed);

  const carbon::int64_3d extent{20, 12, SB::MemZ * 2 * static_cast<int64_t>(world) + 3};
  const BlockGrid block = make_block(sys, extent, /*full=*/false);
  auto u = block.newField<float, 3>(carbon::MemorySide::Host, "u");
  ct::fill_bricks<SB, 3>(block, u.cpu_buffers(), encode);

  const fs::path dir = "carbon_checkpoint_block_dist_test";
  if (rank == 0) {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  {
    carbon::CheckpointWriter w(dir.string(), block, /*step=*/5, /*time=*/0.75);
    w.add("u", u).add("u_npy", u, carbon::CheckpointFormat::Npy).commit();
  }
  const std::string shard = ".rank" + std::to_string(rank);
  for (const std::string f : {"topology.bin", "u.bin", "u_npy.npy"}) {
    REQUIRE(fs::exists(dir / (f + shard)), "%s%s missing", f.c_str(), shard.c_str());
  }

  {
    carbon::CheckpointReader r(dir.string(), block);
    REQUIRE(r.topology_id() != 0U, "missing topology id");
    for (const char* name : {"u", "u_npy"}) {
      auto u2 = block.newField<float, 3>(carbon::MemorySide::Host);
      r.load(name, u2);
      REQUIRE((ct::count_brick_mismatches<SB, 3>(name, block, u2.cpu_buffers(), encode) == 0U),
              "%s mismatches", name);
    }
  }

  {
    const BlockGrid rebuilt = carbon::checkpoint::load_block<SB>(sys, dir.string());
    REQUIRE(ct::same_topology(rebuilt, block), "rebuilt grid has different bricks on this rank");
    carbon::CheckpointReader r(dir.string(), rebuilt);
    auto u3 = rebuilt.newField<float, 3>(carbon::MemorySide::Host);
    r.load("u", u3);
    REQUIRE(
        (ct::count_brick_mismatches<SB, 3>("u (rebuilt)", rebuilt, u3.cpu_buffers(), encode) == 0U),
        "u mismatches on the rebuilt grid");
  }

  {
    const BlockGrid full = make_block(sys, extent, /*full=*/true);
    REQUIRE(ct::throws<std::invalid_argument>("topology mismatch",
                                              [&] {
                                                carbon::CheckpointReader r(dir.string(), full);
                                              }),
            "a grid with different bricks must be rejected");
  }

  distributed->barrier();
  if (rank == 0) {
    fs::remove_all(dir);
    std::printf("test_checkpoint_block_dist: ok (%d ranks)\n", world);
  }
  return 0;
}

}  // namespace

int
main() {
  carbon::init();
  auto distributed = std::make_shared<const carbon::Distributed>();
  if (distributed->world_size() < 2 || carbon::device_count() < 1) {
    std::printf("test_checkpoint_block_dist: needs >= 2 ranks with a GPU, skipping\n");
    return 0;
  }
  try {
    return run(distributed);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_checkpoint_block_dist: rank %d: unexpected exception: %s\n",
                 distributed->world_rank(), e.what());
    return 1;
  }
}
