#pragma once

// Shared helpers for the Block / Mgrid checkpoint tests: per-voxel brick fill / verify over a
// field's host mirror, canonical topology comparison, and an exception-type check.

#include <carbon/carbon.h>
#include <carbon/checkpoint.h>
#include <carbon/devices.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <utility>

namespace carbon::test {

/** A @c System on the first visible GPU only. */
[[nodiscard]] inline auto
single_gpu_system() -> System {
  auto devices = get_all_devices();
  devices.erase(devices.begin() + 1, devices.end());
  return System(detail::GpuGroup{std::move(devices)});
}

/** Linear host index of component @p c of local voxel @c (x, y, z) in owned brick @p b . */
template <typename SB,
          int C>
[[nodiscard]] constexpr auto
brick_index(uint32_t b,
            int c,
            int x,
            int y,
            int z) noexcept -> size_t {
  return (static_cast<size_t>(b) * C + static_cast<size_t>(c)) * SB::VoxelCount +
         static_cast<size_t>(x + SB::MemX * (y + SB::MemY * z));
}

/** Visit every component of every voxel of every owned brick: @c fn(ptr_to_value, gx, gy, gz, c) . */
template <typename SB,
          int C,
          typename T,
          typename Fn>
void
for_each_brick_value(const Block<SB>& grid,
                     const Buffer<T>& host,
                     Fn&& fn) {
  for (size_t g = 0; g < grid.gpu_count(); ++g) {
    T* data = host[g].data();
    for (uint32_t b = 0; b < grid.block_count(g); ++b) {
      const int32_3d o = grid.host_origins(g)[b];
      for (int c = 0; c < C; ++c) {
        for (int z = 0; z < SB::MemZ; ++z) {
          for (int y = 0; y < SB::MemY; ++y) {
            for (int x = 0; x < SB::MemX; ++x) {
              fn(data[brick_index<SB, C>(b, c, x, y, z)], int64_t{o.x} + x, int64_t{o.y} + y,
                 int64_t{o.z} + z, c);
            }
          }
        }
      }
    }
  }
}

template <typename SB,
          int C,
          typename T,
          typename Enc>
void
fill_bricks(const Block<SB>& grid,
            Buffer<T>& host,
            Enc&& enc) {
  for_each_brick_value<SB, C>(grid, host, [&](T& v, int64_t x, int64_t y, int64_t z, int c) {
    v = enc(x, y, z, c);
  });
}

/** Number of stored values that differ from @p enc ; logs the first few. */
template <typename SB,
          int C,
          typename T,
          typename Enc>
[[nodiscard]] auto
count_brick_mismatches(const char* what,
                       const Block<SB>& grid,
                       const Buffer<T>& host,
                       Enc&& enc) -> size_t {
  size_t bad = 0;
  for_each_brick_value<SB, C>(grid, host, [&](T& v, int64_t x, int64_t y, int64_t z, int c) {
    const T want = enc(x, y, z, c);
    if (v != want) {
      if (bad < 4U) {
        std::fprintf(stderr, "%s: (%lld,%lld,%lld) c=%d got %g want %g\n", what,
                     static_cast<long long>(x), static_cast<long long>(y),
                     static_cast<long long>(z), c, static_cast<double>(v),
                     static_cast<double>(want));
      }
      ++bad;
    }
  });
  return bad;
}

/** True when @p a and @p b hold the same bricks (origins + activity masks), in any GPU split. */
template <typename SB>
[[nodiscard]] auto
same_topology(const Block<SB>& a,
              const Block<SB>& b) -> bool {
  const auto ta = checkpoint_detail::topology_level(a, checkpoint_detail::canonical_bricks(a));
  const auto tb = checkpoint_detail::topology_level(b, checkpoint_detail::canonical_bricks(b));
  return ta.origins == tb.origins && ta.masks == tb.masks;
}

/** Run @p fn and report whether it threw exactly @p E (any other exception is a failure). */
template <typename E,
          typename Fn>
[[nodiscard]] auto
throws(const char* what,
       Fn&& fn) -> bool {
  try {
    fn();
  } catch (const E&) {
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s: threw an unexpected exception: %s\n", what, e.what());
    return false;
  }
  std::fprintf(stderr, "%s: did not throw\n", what);
  return false;
}

}  // namespace carbon::test
