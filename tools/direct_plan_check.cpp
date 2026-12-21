// Host-only consistency check of the Pencil / Brick *Direct* halo-exchange plans.
//
// For many process grids and global sizes (including uneven splits and one-cell-thick chunks) it
//   1. builds the real per-rank plans (halo_pack::build_{pencil,brick}_direct_pack_plan),
//   2. checks the NCCL pairing contract: with no tags, the i-th Send a->b (in sort_msgs order) must
//      meet the i-th Recv at b from a with the same element count and the same key, and no op may
//      be left unmatched (an unmatched or mismatched op is a hang in NCCL),
//   3. executes the real gather / scatter code on synthetic data over a simulated network, and
//      verifies every halo cell that a lattice population actually needs holds the right value,
//      and that no halo cell ever receives a wrong value.
//
// Build (no GPU, no MPI):
//   g++ -std=c++20 -O1 -I include tools/direct_plan_check.cpp src/process_grid.cpp \
//       -lspdlog -lfmt -o direct_plan_check
//
// Usage: direct_plan_check [--verbose] [--max-ranks N] [--self-test]
//   --self-test        break the recv predicate on purpose (data check must flag it)
//   --self-test-count  make only the receiver skip a population (pairing check must flag it)
#include <carbon/boundary_mode_distributed.h>
#include <carbon/detail/dense_distributed/layout.h>
#include <carbon/detail/halo_pack_plan.h>
#include <carbon/process_grid.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace carbon;
namespace hp = carbon::detail::halo_pack;
namespace dd = carbon::detail::dense_distributed;

namespace {

struct Vel {
  int x, y, z;
};

// D3Q19 velocity set (rest + 6 faces + 12 edges). No corner (+-1,+-1,+-1) velocities.
std::vector<Vel>
q19() {
  std::vector<Vel> v{{0, 0, 0}};
  for (int x = -1; x <= 1; ++x) {
    for (int y = -1; y <= 1; ++y) {
      for (int z = -1; z <= 1; ++z) {
        const int n = std::abs(x) + std::abs(y) + std::abs(z);
        if (n == 1 || n == 2) {
          v.push_back({x, y, z});
        }
      }
    }
  }
  return v;
}

// D3Q27 (adds the 8 corner velocities) to make sure corner messages are exercised.
std::vector<Vel>
q27() {
  std::vector<Vel> v;
  for (int x = -1; x <= 1; ++x) {
    for (int y = -1; y <= 1; ++y) {
      for (int z = -1; z <= 1; ++z) {
        v.push_back({x, y, z});
      }
    }
  }
  return v;
}

enum class Semantic { Standard, LatticeBidirectional, LatticeOneWay };

const char*
semantic_name(Semantic s) {
  switch (s) {
    case Semantic::Standard:
      return "Standard(1 comp, 27-pt)";
    case Semantic::LatticeBidirectional:
      return "LatticeDistributed";
    case Semantic::LatticeOneWay:
      return "Lattice(one-way)";
  }
  return "?";
}

constexpr std::uint32_t kSentinel = 0xDEADBEEFU;

// --self-test: deliberately break the recv predicate (recv(d) := send(d) instead of send(-d)); the
// check must then report failures, proving it can detect a send/recv asymmetry.
bool g_mutate = false;
// --self-test-count: make only the *receiver* skip one population, so message sizes disagree between
// the two ends of a pair. Real NCCL would hang or corrupt memory; the check must report it.
bool g_mutate_count = false;

std::uint32_t
truth(int64_t gx, int64_t gy, int64_t gz, int c) {
  std::uint64_t h = static_cast<std::uint64_t>(gx) * 0x9E3779B97F4A7C15ULL;
  h ^= static_cast<std::uint64_t>(gy) * 0xC2B2AE3D27D4EB4FULL + (h << 6) + (h >> 2);
  h ^= static_cast<std::uint64_t>(gz) * 0x165667B19E3779F9ULL + (h << 6) + (h >> 2);
  h ^= static_cast<std::uint64_t>(c + 1) * 0xD6E8FEB86659FD93ULL + (h << 6) + (h >> 2);
  auto v = static_cast<std::uint32_t>(h ^ (h >> 32));
  return v == kSentinel ? 1U : v;
}

struct RankData {
  dd::RankChunk chunk;
  hp::AxisGeometry geom;
  int64_t comp_stride{};
  std::vector<std::uint32_t> field;
  std::vector<std::uint32_t> stage;
  hp::AxisPackPlan plan;
};

struct Case {
  int32_t px, py, pz;
  int64_t nx, ny, nz;
  BoundaryModeDistributed boundary;
  Semantic sem;
  bool q27;
  bool brick;
};

std::string
describe(const Case& c) {
  char buf[256];
  std::snprintf(buf, sizeof buf, "%s grid %dx%dx%d global %ldx%ldx%ld periodic=%u %s %s",
                c.brick ? "brick" : "pencil", c.px, c.py, c.pz, static_cast<long>(c.nx),
                static_cast<long>(c.ny), static_cast<long>(c.nz),
                static_cast<unsigned>(static_cast<std::uint8_t>(c.boundary)), semantic_name(c.sem),
                c.q27 ? "Q27" : "Q19");
  return buf;
}

int64_t
wrap(int64_t v, int64_t n) {
  return ((v % n) + n) % n;
}

// Returns an empty string on success, otherwise a description of the first problem.
std::string
run_case(const Case& cs) {
  const ProcessGrid pg = ProcessGrid::custom(cs.px * cs.py * cs.pz, cs.px, cs.py, cs.pz);
  const int ranks = pg.world_size();
  const int64_3d global{cs.nx, cs.ny, cs.nz};
  const std::vector<Vel> vel = cs.sem == Semantic::Standard ? std::vector<Vel>{{0, 0, 0}}
                               : cs.q27                       ? q27()
                                                              : q19();
  const int comps = static_cast<int>(vel.size());

  const auto periodic = [&](int axis) {
    return is_periodic(cs.boundary, axis == 0 ? Axis::X : axis == 1 ? Axis::Y : Axis::Z);
  };
  const int32_t dims[3] = {cs.px, cs.py, cs.pz};
  int64_t halo_v[3];
  for (int a = 0; a < 3; ++a) {
    halo_v[a] = (dims[a] > 1 || periodic(a)) ? 1 : 0;
  }
  if (cs.brick && halo_v[0] == 0) {
    return "skip";
  }
  if (!cs.brick && (halo_v[0] != 0 || halo_v[1] == 0 || halo_v[2] == 0)) {
    return "skip";
  }
  const int64_3d halo{halo_v[0], halo_v[1], halo_v[2]};

  const bool bidirectional = cs.sem == Semantic::LatticeBidirectional;
  const auto velocity = [&](int c, int axis) {
    const Vel& v = vel[static_cast<size_t>(c)];
    return axis == 0 ? v.x : axis == 1 ? v.y : v.z;
  };
  const auto crosses = [&](int32_t sign, int v) {
    if (sign == 0) {
      return true;
    }
    return bidirectional ? v != 0 : (sign > 0 ? v > 0 : v < 0);
  };
  // Same predicates as HaloDistributed (halo_distributed.h).
  const auto direct_send = [&](int c, int32_t dx, int32_t dy, int32_t dz) -> bool {
    if (cs.sem == Semantic::Standard) {
      return true;
    }
    return crosses(dx, velocity(c, 0)) && crosses(dy, velocity(c, 1)) &&
           crosses(dz, velocity(c, 2));
  };
  const auto direct_recv = [&](int c, int32_t dx, int32_t dy, int32_t dz) -> bool {
    if (g_mutate_count && c == 1) {
      return false;
    }
    return g_mutate ? direct_send(c, dx, dy, dz) : direct_send(c, -dx, -dy, -dz);
  };

  std::vector<RankData> rd(static_cast<size_t>(ranks));
  for (int r = 0; r < ranks; ++r) {
    RankData& d = rd[static_cast<size_t>(r)];
    const int32_3d coords = pg.coords_of(r);
    try {
      d.chunk = dd::rank_chunk(global, pg, coords, halo);
    } catch (const std::exception& e) {
      return std::string("skip: ") + e.what();
    }
    d.geom = hp::AxisGeometry{d.chunk.owned, d.chunk.halo, d.chunk.haloed, d.chunk.xy_pitch};
    d.comp_stride = d.chunk.haloed.z * d.chunk.xy_pitch;
    try {
      if (cs.brick) {
        d.plan = hp::build_brick_direct_pack_plan(pg, cs.boundary, coords, r, d.geom, comps,
                                                  d.comp_stride, direct_send, direct_recv, 0);
      } else {
        d.plan = hp::build_pencil_direct_pack_plan(
            pg, cs.boundary, coords, r, d.geom, comps, d.comp_stride,
            [&](int c, int32_t dy, int32_t dz) { return direct_send(c, 0, dy, dz); },
            [&](int c, int32_t dy, int32_t dz) { return direct_recv(c, 0, dy, dz); }, 0);
      }
    } catch (const std::exception& e) {
      return std::string("plan build threw on rank ") + std::to_string(r) + ": " + e.what();
    }
    hp::sort_msgs(d.plan.msgs);
  }

  // ---- 2. NCCL pairing contract -------------------------------------------------------------
  // sends[a][b] / recvs[b][a]: ordered op lists per directed pair.
  std::map<std::pair<int, int>, std::vector<const hp::PackMsg*>> sends, recvs;
  for (int r = 0; r < ranks; ++r) {
    for (const hp::PackMsg& m : rd[static_cast<size_t>(r)].plan.msgs) {
      if (m.op == hp::MsgOp::Send) {
        sends[{r, m.peer}].push_back(&m);
      } else {
        recvs[{m.peer, r}].push_back(&m);  // keyed (src, dst)
      }
    }
  }
  for (const auto& [pair, list] : sends) {
    const auto it = recvs.find(pair);
    const size_t nr = it == recvs.end() ? 0 : it->second.size();
    if (nr != list.size()) {
      return "UNMATCHED: rank " + std::to_string(pair.first) + " posts " +
             std::to_string(list.size()) + " send(s) to rank " + std::to_string(pair.second) +
             " but that rank posts " + std::to_string(nr) + " recv(s) from it";
    }
    for (size_t i = 0; i < list.size(); ++i) {
      if (list[i]->count != it->second[i]->count) {
        return "SIZE MISMATCH: send #" + std::to_string(i) + " " + std::to_string(pair.first) +
               "->" + std::to_string(pair.second) + " has " + std::to_string(list[i]->count) +
               " elements, matching recv has " + std::to_string(it->second[i]->count);
      }
      if (list[i]->key != it->second[i]->key) {
        return "KEY MISMATCH: send #" + std::to_string(i) + " " + std::to_string(pair.first) +
               "->" + std::to_string(pair.second) + " pairs with a recv of a different message";
      }
    }
  }
  for (const auto& [pair, list] : recvs) {
    if (sends.find(pair) == sends.end()) {
      return "UNMATCHED: rank " + std::to_string(pair.second) + " posts " +
             std::to_string(list.size()) + " recv(s) from rank " + std::to_string(pair.first) +
             " that never sends to it";
    }
  }

  // ---- 3. execute gather -> network -> scatter on synthetic data ----------------------------
  for (int r = 0; r < ranks; ++r) {
    RankData& d = rd[static_cast<size_t>(r)];
    d.field.assign(static_cast<size_t>(d.comp_stride) * static_cast<size_t>(comps), kSentinel);
    d.stage.assign(d.plan.stage_elems, 0U);
    const int64_3d o = d.chunk.offset;
    for (int c = 0; c < comps; ++c) {
      for (int64_t z = 0; z < d.chunk.haloed.z; ++z) {
        for (int64_t y = 0; y < d.chunk.haloed.y; ++y) {
          for (int64_t x = 0; x < d.chunk.haloed.x; ++x) {
            const bool owned = x >= d.chunk.halo.x && x < d.chunk.halo.x + d.chunk.owned.x &&
                               y >= d.chunk.halo.y && y < d.chunk.halo.y + d.chunk.owned.y &&
                               z >= d.chunk.halo.z && z < d.chunk.halo.z + d.chunk.owned.z;
            if (owned) {
              d.field[static_cast<size_t>(c * d.comp_stride + z * d.chunk.xy_pitch +
                                          y * d.chunk.haloed.x + x)] =
                  truth(o.x + x, o.y + y, o.z + z, c);
            }
          }
        }
      }
    }
  }
  const auto run_steps = [&](RankData& d, const std::vector<hp::PackStep>& steps, bool gather) {
    for (const hp::PackStep& s : steps) {
      const hp::PackLaunchShape sh = hp::pack_launch_shape(s.args);
      for (uint32_t bz = 0; bz < sh.grid_z; ++bz) {
        for (uint32_t by = 0; by < sh.grid_y; ++by) {
          for (uint32_t bx = 0; bx < sh.grid_x; ++bx) {
            for (uint32_t tx = 0; tx < sh.block_x; ++tx) {
              if (gather) {
                hp::pack_gather_thread<std::uint32_t>(d.field.data(), d.stage.data() + s.stage_offset,
                                                      s.args, bx, by, bz, tx, sh.block_x, sh.grid_y);
              } else {
                hp::pack_scatter_thread<std::uint32_t>(d.stage.data() + s.stage_offset,
                                                       d.field.data(), s.args, bx, by, bz, tx,
                                                       sh.block_x, sh.grid_y);
              }
            }
          }
        }
      }
    }
  };
  for (RankData& d : rd) {
    run_steps(d, d.plan.gathers, true);
  }
  for (const auto& [pair, list] : sends) {
    for (size_t i = 0; i < list.size(); ++i) {
      const hp::PackMsg* s = list[i];
      const hp::PackMsg* r = recvs.at(pair)[i];
      RankData& a = rd[static_cast<size_t>(pair.first)];
      RankData& b = rd[static_cast<size_t>(pair.second)];
      std::memcpy(b.stage.data() + r->first, a.stage.data() + s->first,
                  s->count * sizeof(std::uint32_t));
    }
  }
  for (RankData& d : rd) {
    run_steps(d, d.plan.scatters, false);
  }

  // ---- verify --------------------------------------------------------------------------------
  // A halo cell h is *needed* for population c iff the cell h + v_c is owned (pull streaming reads
  // f_c from p - v_c). For the scalar Standard case every owned cell reads all 26 neighbours.
  for (int r = 0; r < ranks; ++r) {
    RankData& d = rd[static_cast<size_t>(r)];
    const int64_3d o = d.chunk.offset;
    const auto is_owned = [&](int64_t x, int64_t y, int64_t z) {
      return x >= d.chunk.halo.x && x < d.chunk.halo.x + d.chunk.owned.x && y >= d.chunk.halo.y &&
             y < d.chunk.halo.y + d.chunk.owned.y && z >= d.chunk.halo.z &&
             z < d.chunk.halo.z + d.chunk.owned.z;
    };
    for (int c = 0; c < comps; ++c) {
      for (int64_t z = 0; z < d.chunk.haloed.z; ++z) {
        for (int64_t y = 0; y < d.chunk.haloed.y; ++y) {
          for (int64_t x = 0; x < d.chunk.haloed.x; ++x) {
            if (is_owned(x, y, z)) {
              continue;
            }
            const int64_t gx = o.x + x, gy = o.y + y, gz = o.z + z;
            // Exterior halo on an open axis: never written, never needed.
            const bool outside = (!periodic(0) && (gx < 0 || gx >= cs.nx)) ||
                                 (!periodic(1) && (gy < 0 || gy >= cs.ny)) ||
                                 (!periodic(2) && (gz < 0 || gz >= cs.nz));
            const std::uint32_t got = d.field[static_cast<size_t>(
                c * d.comp_stride + z * d.chunk.xy_pitch + y * d.chunk.haloed.x + x)];
            if (outside) {
              if (got != kSentinel) {
                return "OVERWRITE: rank " + std::to_string(r) + " comp " + std::to_string(c) +
                       " exterior halo cell was written";
              }
              continue;
            }
            bool needed = false;
            if (cs.sem == Semantic::Standard) {
              for (int dz = -1; dz <= 1 && !needed; ++dz)
                for (int dy = -1; dy <= 1 && !needed; ++dy)
                  for (int dx = -1; dx <= 1 && !needed; ++dx)
                    needed = is_owned(x + dx, y + dy, z + dz);
            } else {
              const Vel& v = vel[static_cast<size_t>(c)];
              needed = is_owned(x + v.x, y + v.y, z + v.z);
            }
            const std::uint32_t want =
                truth(wrap(gx, cs.nx), wrap(gy, cs.ny), wrap(gz, cs.nz), c);
            if (needed && got != want) {
              return "WRONG/MISSING HALO: rank " + std::to_string(r) + " comp " +
                     std::to_string(c) + " halo cell (" + std::to_string(x) + "," +
                     std::to_string(y) + "," + std::to_string(z) + ") " +
                     (got == kSentinel ? "was never filled" : "holds the wrong value");
            }
            if (!needed && got != kSentinel && got != want) {
              return "CORRUPT: rank " + std::to_string(r) + " comp " + std::to_string(c) +
                     " halo cell (" + std::to_string(x) + "," + std::to_string(y) + "," +
                     std::to_string(z) + ") was written with a wrong value";
            }
          }
        }
      }
    }
  }
  return "";
}

}  // namespace

int
main(int argc, char** argv) {
  bool verbose = false;
  int max_ranks = 64;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--verbose") == 0) {
      verbose = true;
    } else if (std::strcmp(argv[i], "--self-test") == 0) {
      g_mutate = true;
    } else if (std::strcmp(argv[i], "--self-test-count") == 0) {
      g_mutate_count = true;
    } else if (std::strcmp(argv[i], "--max-ranks") == 0 && i + 1 < argc) {
      max_ranks = std::atoi(argv[++i]);
    }
  }

  const BoundaryModeDistributed open = BoundaryModeDistributed::Open;
  const std::vector<BoundaryModeDistributed> modes = {
      open,
      BoundaryModeDistributed::PeriodicX,
      BoundaryModeDistributed::PeriodicZ,
      BoundaryModeDistributed::PeriodicX | BoundaryModeDistributed::PeriodicY |
          BoundaryModeDistributed::PeriodicZ,
  };
  // extra per-axis cells on top of "one cell per rank": 0 = one-cell-thick chunks, 1 = uneven.
  const std::vector<int> extras = {0, 1, 5, 13};

  int ran = 0, skipped = 0, failed = 0;
  std::map<std::string, int> failure_kinds;
  for (const int32_t px : {1, 2, 3, 4, 5}) {
    for (const int32_t py : {1, 2, 3, 4, 5}) {
      for (const int32_t pz : {1, 2, 3, 4, 5}) {
        if (px * py * pz > max_ranks || px * py * pz == 1) {
          continue;
        }
        for (const bool brick : {true, false}) {
          for (const BoundaryModeDistributed bm : modes) {
            for (const Semantic sem : {Semantic::Standard, Semantic::LatticeBidirectional,
                                       Semantic::LatticeOneWay}) {
              for (const bool use27 : {false, true}) {
                if (sem == Semantic::Standard && use27) {
                  continue;
                }
                for (const int extra : extras) {
                  // Keep the sweep size reasonable: vary the extra only on a subset.
                  if (extra > 1 && (px * py * pz) > 18) {
                    continue;
                  }
                  Case cs{px, py, pz, px + extra * (px > 1 ? 1 : 0) + (px == 1 ? 3 : 0),
                          py + extra * (py > 1 ? 1 : 0) + (py == 1 ? 3 : 0),
                          pz + extra * (pz > 1 ? 1 : 0) + (pz == 1 ? 3 : 0),
                          bm, sem, use27, brick};
                  const std::string err = run_case(cs);
                  if (err == "skip" || err.rfind("skip:", 0) == 0) {
                    ++skipped;
                    continue;
                  }
                  ++ran;
                  if (!err.empty()) {
                    ++failed;
                    failure_kinds[err.substr(0, err.find(':'))]++;
                    if (failed <= 15 || verbose) {
                      std::printf("FAIL  %s\n      -> %s\n", describe(cs).c_str(), err.c_str());
                    }
                  } else if (verbose) {
                    std::printf("ok    %s\n", describe(cs).c_str());
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  std::printf("\ncases run: %d, skipped (not applicable): %d, FAILED: %d\n", ran, skipped, failed);
  for (const auto& [k, n] : failure_kinds) {
    std::printf("  %-22s %d\n", k.c_str(), n);
  }
  if (g_mutate || g_mutate_count) {
    std::printf("self-test: %s\n", failed > 0 ? "OK (the injected asymmetry was detected)"
                                               : "BAD (the injected asymmetry was NOT detected)");
    return failed > 0 ? 0 : 1;
  }
  return failed == 0 ? 0 : 1;
}
