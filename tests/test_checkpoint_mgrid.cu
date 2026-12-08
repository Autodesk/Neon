// carbon::CheckpointWriter / CheckpointReader on a 3-level carbon::MultiResBlock, plus the
// checkpoint::load_mgrid tower rebuild.
//
//   1. Every level, in bin, npy and npz: reload into fresh fields and compare every brick.
//   2. A single stored level (bin and npz): the other levels take the default value, which is
//      required; out-of-range levels are rejected.
//   3. Rebuild the tower with load_mgrid on every GPU and on one GPU: identical bricks per
//      level, and the fields load into the rebuilt towers.
//   4. A tower with different bricks or a different depth is rejected.

#include <carbon/carbon.h>
#include <carbon/checkpoint.h>
#include <carbon/memory_side.h>
#include <carbon/mgrid.h>

#include "test_checkpoint_util.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using SB = carbon::DefaultMultiResBlock;
using Mgrid = carbon::MultiResBlock<SB>;
namespace fs = std::filesystem;
namespace ct = carbon::test;
namespace npy = carbon::checkpoint_detail::npy;

constexpr int kDepth = 3;

#define REQUIRE(cond, ...)                                         \
  do {                                                             \
    if (!(cond)) {                                                 \
      std::fprintf(stderr, "test_checkpoint_mgrid: " __VA_ARGS__); \
      std::fprintf(stderr, "\n");                                  \
      return 1;                                                    \
    }                                                              \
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

[[nodiscard]] auto
encode_i(int level,
         int64_t x,
         int64_t y,
         int64_t z,
         int /*c*/) -> std::int32_t {
  return static_cast<std::int32_t>(-(level * 1000000 + z * 10000 + y * 100 + x));
}

[[nodiscard]] auto
make_mgrid(carbon::System sys,
           const carbon::int64_3d& finest,
           int depth,
           bool full) -> Mgrid {
  const int64_t r2 = (finest.x * finest.x + finest.y * finest.y + finest.z * finest.z) / 3;
  return Mgrid(
      std::move(sys), finest, depth,
      [full, r2](int level, const carbon::int64_3d& v) -> bool {
        if (full || level == 2) {
          return true;
        }
        if (level == 1) {
          return v.x >= 4;
        }
        return v.x * v.x + v.y * v.y + v.z * v.z < r2;
      },
      /*ref_factor=*/2);
}

template <typename T,
          int C,
          typename Enc>
void
fill(const Mgrid& mg,
     typename Mgrid::template Field<T,
                                    C>& f,
     Enc enc) {
  for (int l = 0; l < mg.depth(); ++l) {
    ct::fill_bricks<SB, C>(mg.grid(l), f.level_field(l).cpu_buffers(),
                           [&](int64_t x, int64_t y, int64_t z, int c) {
                             return enc(l, x, y, z, c);
                           });
  }
}

/** Mismatches of level @p l against @p enc , or against @p fill_value when it is set. */
template <typename T,
          int C,
          typename Enc>
[[nodiscard]] auto
level_mismatches(const char* what,
                 const Mgrid& mg,
                 const typename Mgrid::template Field<T,
                                                      C>& f,
                 int l,
                 Enc enc,
                 std::optional<T> fill_value = std::nullopt) -> size_t {
  return ct::count_brick_mismatches<SB, C>(what, mg.grid(l), f.level_field(l).cpu_buffers(),
                                           [&](int64_t x, int64_t y, int64_t z, int c) {
                                             return fill_value ? *fill_value : enc(l, x, y, z, c);
                                           });
}

template <typename T,
          int C,
          typename Enc>
[[nodiscard]] auto
tower_mismatches(const char* what,
                 const Mgrid& mg,
                 const typename Mgrid::template Field<T,
                                                      C>& f,
                 Enc enc) -> size_t {
  size_t bad = 0;
  for (int l = 0; l < mg.depth(); ++l) {
    bad += level_mismatches<T, C>(what, mg, f, l, enc);
  }
  return bad;
}

[[nodiscard]] auto
npz_entries(const fs::path& path) -> std::vector<std::string> {
  std::ifstream in(path, std::ios::binary);
  std::vector<std::string> names;
  for (const auto& [name, entry] : npy::read_zip_directory(in, path.string())) {
    names.push_back(name);
  }
  return names;
}

auto
run() -> int {
  carbon::init();
  auto devices = carbon::get_all_devices();
  if (devices.empty()) {
    std::printf("test_checkpoint_mgrid: no CUDA devices, skipping\n");
    return 0;
  }
  const size_t n_gpus = devices.size();
  carbon::System sys(carbon::detail::GpuGroup{std::move(devices)});
  const carbon::System sys1 = ct::single_gpu_system();

  // finest.z is a multiple of MemZ * R^(depth-1) = 32 with one coarsest brick row per GPU.
  const carbon::int64_3d finest{24, 16, 32 * static_cast<int64_t>(std::max<size_t>(n_gpus, 2U))};
  const Mgrid mg = make_mgrid(sys, finest, kDepth, /*full=*/false);
  for (int l = 0; l < kDepth; ++l) {
    REQUIRE(mg.grid(l).block_count() > 0U, "level %d has no bricks", l);
  }

  auto u = mg.newField<float, 3>(carbon::MemorySide::Host, "u");
  auto q = mg.newField<std::int32_t, 1>(carbon::MemorySide::Host, "q");
  fill<float, 3>(mg, u, encode);
  fill<std::int32_t, 1>(mg, q, encode_i);

  const fs::path dir = "carbon_checkpoint_mgrid_test";
  fs::remove_all(dir);
  {
    carbon::CheckpointWriter w(dir.string(), mg, /*step=*/3, /*time=*/0.5);
    w.add("u", u)
        .add("q", q, carbon::CheckpointFormat::Npy)
        .add("u_npz", u, carbon::CheckpointFormat::Npz)
        .add("u_l1", u, carbon::CheckpointFormat::Bin, 1)
        .add("u_l2_npz", u, carbon::CheckpointFormat::Npz, 2);
    for (const int bad_level : {kDepth, -2}) {
      REQUIRE(ct::throws<std::invalid_argument>("invalid level",
                                                [&] {
                                                  w.add("bad", u, carbon::CheckpointFormat::Bin,
                                                        bad_level);
                                                }),
              "level %d must be rejected", bad_level);
    }
    w.commit();
  }
  REQUIRE((npz_entries(dir / "u_npz.npz") ==
           std::vector<std::string>{"level_0.npy", "level_1.npy", "level_2.npy"}),
          "u_npz.npz does not hold one entry per level");
  REQUIRE((npz_entries(dir / "u_l2_npz.npz") == std::vector<std::string>{"level_2.npy"}),
          "u_l2_npz.npz should hold only level 2");

  // 1 + 2. Same-tower round trips.
  {
    carbon::CheckpointReader r(dir.string(), mg);
    REQUIRE(r.step() == 3 && r.time() == 0.5, "step / time did not round-trip");
    REQUIRE(r.field_entry("u_l1").level == 1, "u_l1 should record level 1");
    for (const char* name : {"u", "u_npz"}) {
      auto u2 = mg.newField<float, 3>(carbon::MemorySide::Host);
      r.load(name, u2);
      REQUIRE((tower_mismatches<float, 3>(name, mg, u2, encode) == 0U), "%s mismatches", name);
    }
    auto q2 = mg.newField<std::int32_t, 1>(carbon::MemorySide::Host);
    r.load("q", q2);
    REQUIRE((tower_mismatches<std::int32_t, 1>("q", mg, q2, encode_i) == 0U), "q mismatches");

    constexpr float kDefault = -3.5F;
    for (const auto& [name, stored] :
         std::vector<std::pair<const char*, int>>{{"u_l1", 1}, {"u_l2_npz", 2}}) {
      auto u3 = mg.newField<float, 3>(carbon::MemorySide::Host);
      r.load(name, u3, kDefault);
      for (int l = 0; l < kDepth; ++l) {
        REQUIRE((level_mismatches<float, 3>(
                     name, mg, u3, l, encode,
                     l == stored ? std::nullopt : std::optional<float>(kDefault)) == 0U),
                "%s level %d mismatches", name, l);
      }
      REQUIRE(ct::throws<std::invalid_argument>("single level without default",
                                                [&] {
                                                  r.load(name, u3);
                                                }),
              "%s: a single-level load needs a default", name);
    }
  }

  // 3. Rebuild the tower on every GPU and on one GPU.
  for (const carbon::System* target : {static_cast<const carbon::System*>(&sys), &sys1}) {
    const Mgrid rebuilt = carbon::checkpoint::load_mgrid<SB>(*target, dir.string());
    REQUIRE(rebuilt.depth() == kDepth && rebuilt.ref_factor() == 2, "rebuilt tower shape differs");
    for (int l = 0; l < kDepth; ++l) {
      REQUIRE(ct::same_topology(rebuilt.grid(l), mg.grid(l)),
              "rebuilt level %d has different bricks or masks", l);
    }
    carbon::CheckpointReader r(dir.string(), rebuilt);
    auto u4 = rebuilt.newField<float, 3>(carbon::MemorySide::Host);
    r.load("u_npz", u4);
    REQUIRE((tower_mismatches<float, 3>("u (rebuilt)", rebuilt, u4, encode) == 0U),
            "u mismatches on the rebuilt %zu-GPU tower", rebuilt.gpu_count());
  }

  // 4. Mismatched towers.
  {
    const Mgrid full = make_mgrid(sys, finest, kDepth, /*full=*/true);
    REQUIRE(ct::throws<std::invalid_argument>("topology mismatch",
                                              [&] {
                                                carbon::CheckpointReader r(dir.string(), full);
                                              }),
            "a tower with different bricks must be rejected");
    const Mgrid shallow = make_mgrid(sys, finest, kDepth - 1, /*full=*/false);
    REQUIRE(ct::throws<std::invalid_argument>("depth mismatch",
                                              [&] {
                                                carbon::CheckpointReader r(dir.string(), shallow);
                                              }),
            "a tower with a different depth must be rejected");
  }

  fs::remove_all(dir);
  std::printf("test_checkpoint_mgrid: ok (%zu GPUs, %u/%u/%u bricks)\n", n_gpus,
              mg.grid(0).block_count(), mg.grid(1).block_count(), mg.grid(2).block_count());
  return 0;
}

}  // namespace

int
main() {
  try {
    return run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_checkpoint_mgrid: unexpected exception: %s\n", e.what());
    return 1;
  }
}
