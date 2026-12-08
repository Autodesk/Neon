// carbon::CheckpointWriter / CheckpointReader on a 2-level carbon::MultiResBlock under MPI
// (one rank per GPU): per-rank npz / single-level shards, and load_mgrid rebuilding the same
// per-rank tower from every rank's topology shard.

#include <carbon/carbon.h>
#include <carbon/checkpoint.h>
#include <carbon/distributed.h>
#include <carbon/memory_side.h>
#include <carbon/mgrid.h>

#include "test_checkpoint_util.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>

namespace {

using SB = carbon::DefaultMultiResBlock;
using Mgrid = carbon::MultiResBlock<SB>;
namespace fs = std::filesystem;
namespace ct = carbon::test;

constexpr int kDepth = 2;
constexpr float kDefault = 9.5F;

#define REQUIRE(cond, ...)                                                 \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "test_checkpoint_mgrid_dist: rank %d: ", rank); \
      std::fprintf(stderr, __VA_ARGS__);                                   \
      std::fprintf(stderr, "\n");                                          \
      return 1;                                                            \
    }                                                                      \
  } while (false)

[[nodiscard]] auto
encode(int level,
       int64_t x,
       int64_t y,
       int64_t z,
       int c) -> float {
  return static_cast<float>(level * 1000000 + z * 10000 + y * 100 + x) +
         0.25F * static_cast<float>(c);
}

/** Mismatches over the tower; levels other than @p only_level hold @c kDefault when it is set. */
[[nodiscard]] auto
tower_mismatches(const char* what,
                 const Mgrid& mg,
                 const Mgrid::Field<float,
                                    2>& f,
                 int only_level = -1) -> size_t {
  size_t bad = 0;
  for (int l = 0; l < mg.depth(); ++l) {
    const bool is_default = only_level != -1 && l != only_level;
    bad += ct::count_brick_mismatches<SB, 2>(what, mg.grid(l), f.level_field(l).cpu_buffers(),
                                             [&](int64_t x, int64_t y, int64_t z, int c) {
                                               return is_default ? kDefault : encode(l, x, y, z, c);
                                             });
  }
  return bad;
}

auto
run(const std::shared_ptr<const carbon::Distributed>& distributed) -> int {
  const int rank = distributed->world_rank();
  const int world = distributed->world_size();
  const carbon::System sys(distributed);

  // finest.z is a multiple of MemZ * R^(depth-1) = 16, one coarsest brick row per rank or more.
  const carbon::int64_3d finest{24, 16, 16 * 2 * static_cast<int64_t>(world)};
  const int64_t r2 = (finest.x * finest.x + finest.y * finest.y + finest.z * finest.z) / 3;
  const Mgrid mg(
      sys, finest, kDepth,
      [r2](int level, const carbon::int64_3d& v) -> bool {
        return level == 1 ? v.x >= 4 : v.x * v.x + v.y * v.y + v.z * v.z < r2;
      },
      /*ref_factor=*/2);
  auto u = mg.newField<float, 2>(carbon::MemorySide::Host, "u");
  for (int l = 0; l < kDepth; ++l) {
    ct::fill_bricks<SB, 2>(mg.grid(l), u.level_field(l).cpu_buffers(),
                           [l](int64_t x, int64_t y, int64_t z, int c) {
                             return encode(l, x, y, z, c);
                           });
  }

  const fs::path dir = "carbon_checkpoint_mgrid_dist_test";
  if (rank == 0) {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  {
    carbon::CheckpointWriter w(dir.string(), mg);
    w.add("u", u, carbon::CheckpointFormat::Npz)
        .add("u_l1", u, carbon::CheckpointFormat::Npy, 1)
        .commit();
  }

  const auto verify = [&](const Mgrid& target, const char* label) -> int {
    for (int l = 0; l < kDepth; ++l) {
      REQUIRE(ct::same_topology(target.grid(l), mg.grid(l)), "%s: level %d bricks differ", label,
              l);
    }
    carbon::CheckpointReader r(dir.string(), target);
    auto u2 = target.newField<float, 2>(carbon::MemorySide::Host);
    r.load("u", u2);
    REQUIRE(tower_mismatches("u", target, u2) == 0U, "%s: u mismatches", label);
    auto u3 = target.newField<float, 2>(carbon::MemorySide::Host);
    r.load("u_l1", u3, kDefault);
    REQUIRE(tower_mismatches("u_l1", target, u3, 1) == 0U, "%s: u_l1 mismatches", label);
    return 0;
  };
  if (verify(mg, "original") != 0) {
    return 1;
  }
  if (verify(carbon::checkpoint::load_mgrid<SB>(sys, dir.string()), "rebuilt") != 0) {
    return 1;
  }

  distributed->barrier();
  if (rank == 0) {
    fs::remove_all(dir);
    std::printf("test_checkpoint_mgrid_dist: ok (%d ranks)\n", world);
  }
  return 0;
}

}  // namespace

int
main() {
  carbon::init();
  auto distributed = std::make_shared<const carbon::Distributed>();
  if (distributed->world_size() < 2 || carbon::device_count() < 1) {
    std::printf("test_checkpoint_mgrid_dist: needs >= 2 ranks with a GPU, skipping\n");
    return 0;
  }
  try {
    return run(distributed);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_checkpoint_mgrid_dist: rank %d: unexpected exception: %s\n",
                 distributed->world_rank(), e.what());
    return 1;
  }
}
