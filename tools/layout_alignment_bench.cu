// Does x-halo row-pitch / origin misalignment explain the slower brick Internal kernel?
//
// Profiles of the LBM benchmark (8 GPUs, 512^3 per GPU) show the Internal kernel is ~29% slower with
// a Brick decomposition (halo.x = 1: rows of 514 elements, first Internal cell at buffer x = 2) than
// with Pencil (halo.x = 0: rows of 512, Internal starts at x = 0). The kernel code is identical; only
// the strides and the window origin differ. This benchmark reproduces the kernel's *memory access
// pattern* (D3Q19 pull-streaming: 19 loads at -c_q offsets + 19 stores, fp32, 64x8x1 blocks, the same
// strides the library's Cursor uses) and changes nothing but the layout, so it isolates the effect:
//
//   pencil_like        rows 512, window x in [0, 512)                      (aligned, the fast case)
//   brick_default      rows 514, window x in [2, 512)                      (what the library does today)
//   brick_pitch_pad    rows padded to 544 (multiple of 32), origin x = 2   (pitch fixed, origin not)
//   brick_pad_lead     rows 544 + lead pad so buffer x = 2 is 128 B aligned (pitch AND origin fixed)
//   brick_default_al   rows 514, warps start at a 32-aligned x, lanes masked  (origin only)
//   brick_pad_al       rows 544, warps start at x = 0, lanes < 2 masked         (pitch + origin, no lead pad)
//
// Reading the result:
//   * brick_default ~ pencil_like           -> alignment is NOT the cause; look at concurrency
//                                             (NCCL kernels sharing the GPU) or something else.
//   * brick_default slower and the padded variants recover it -> layout alignment IS the cause;
//                                             pad the x pitch / align the Internal origin in the library.
//   * only brick_pad_lead / brick_pad_al recover it -> both pitch and origin matter.
//
// Build:  nvcc -O3 -std=c++17 -arch=sm_90 tools/layout_alignment_bench.cu -o layout_alignment_bench
//         (sm_80 for A100, sm_90 for H100/GH200)
// Run:    ./layout_alignment_bench [--n 512] [--iters 20] [--warmup 3]
// Memory: 2 x 19 fields of ~(n+2)^3 floats (about 5.4 GB at n = 512). Use --n 384 on small GPUs.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(call)                                                                              \
  do {                                                                                           \
    cudaError_t err_ = (call);                                                                   \
    if (err_ != cudaSuccess) {                                                                   \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__,            \
                   cudaGetErrorString(err_));                                                    \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

namespace {

constexpr int kQ = 19;

// D3Q19 velocities.
struct Velocities {
  int c[kQ][3];
  Velocities() {
    int n = 0;
    for (int x = -1; x <= 1; ++x) {
      for (int y = -1; y <= 1; ++y) {
        for (int z = -1; z <= 1; ++z) {
          const int s = std::abs(x) + std::abs(y) + std::abs(z);
          if (s <= 2) {
            c[n][0] = x;
            c[n][1] = y;
            c[n][2] = z;
            ++n;
          }
        }
      }
    }
  }
};

struct Layout {
  const char* name;
  int64_t haloed_x;   // logical row length (elements)
  int64_t y_stride;   // row pitch (elements)
  int64_t lead_pad;   // elements before cell (0,0,0)
  int64_t x0;         // first window x (buffer coordinates)
  int64_t nx_w;       // window width in x
  bool aligned_lanes; // warps start at a 32-aligned x and lanes outside the window are masked
};

struct Params {
  int64_t lead;
  int64_t xy;      // z stride
  int64_t y_stride;
  int64_t comp;    // component stride
  int x0, nx_w, y0, ny_w, z0, x_aligned;
};

__constant__ int64_t d_off[kQ];  // cx + cy * y_stride + cz * xy for the current layout

template <bool kAlignedLanes>
__global__ void __launch_bounds__(512)
step(const float* __restrict__ in, float* __restrict__ out, Params p) {
  const int ix = blockIdx.x * blockDim.x + threadIdx.x;
  const int iy = blockIdx.y * blockDim.y + threadIdx.y;
  int x;
  if (kAlignedLanes) {
    x = p.x_aligned + ix;
    if (x < p.x0 || x >= p.x0 + p.nx_w) {
      return;
    }
  } else {
    if (ix >= p.nx_w) {
      return;
    }
    x = p.x0 + ix;
  }
  if (iy >= p.ny_w) {
    return;
  }
  const int y = p.y0 + iy;
  const int z = p.z0 + static_cast<int>(blockIdx.z);
  const int64_t idx = p.lead + static_cast<int64_t>(z) * p.xy + static_cast<int64_t>(y) * p.y_stride + x;

  float f[kQ];
#pragma unroll
  for (int q = 0; q < kQ; ++q) {
    f[q] = in[static_cast<int64_t>(q) * p.comp + idx - d_off[q]];  // pull from x - c_q
  }
  float rho = 0.0F;
#pragma unroll
  for (int q = 0; q < kQ; ++q) {
    rho += f[q];
  }
  const float eq = rho * (1.0F / static_cast<float>(kQ));
#pragma unroll
  for (int q = 0; q < kQ; ++q) {
    out[static_cast<int64_t>(q) * p.comp + idx] = f[q] + 0.6F * (eq - f[q]);
  }
}

int64_t
round_up(int64_t v, int64_t a) {
  return (v + a - 1) / a * a;
}

}  // namespace

int
main(int argc, char** argv) {
  int n = 512;
  int iters = 20;
  int warmup = 3;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--n") && i + 1 < argc) {
      n = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) {
      iters = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) {
      warmup = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "usage: %s [--n N] [--iters I] [--warmup W]\n", argv[0]);
      return 1;
    }
  }
  const int64_t N = n;
  const int64_t hy = N + 2;  // y and z always carry a halo (as in pencil and brick)
  const int64_t hz = N + 2;

  // Windows: y and z start at 2 (halo + first interior layer), 508 wide at n = 512 (n - 2 here).
  const int y0 = 2, z0 = 2;
  const int ny_w = n - 2, nz_w = n - 2;

  const std::vector<Layout> layouts = {
      {"pencil_like", N, N, 0, 0, N, false},
      {"brick_default", N + 2, N + 2, 0, 2, N - 2, false},
      {"brick_pitch_pad", N + 2, round_up(N + 2, 32), 0, 2, N - 2, false},
      {"brick_pad_lead", N + 2, round_up(N + 2, 32), 30, 2, N - 2, false},
      {"brick_default_al", N + 2, N + 2, 0, 2, N - 2, true},
      {"brick_pad_al", N + 2, round_up(N + 2, 32), 0, 2, N - 2, true},
  };

  Velocities vel;
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device: %s, n = %d, D3Q19 fp32 pull+store, %d iterations (+%d warm-up)\n", prop.name, n,
              iters, warmup);
  std::printf("%-18s %8s %8s %6s %4s | %9s %9s %8s %7s\n", "layout", "Hx", "ystride", "lead", "x0",
              "ms/iter", "Mcells/s", "GB/s", "vs-pen");

  double pencil_ms = 0.0;
  for (const Layout& L : layouts) {
    const int64_t xy = L.y_stride * hy;
    // Component stride: whole plane count, rounded to 32 elements so every population array starts
    // 128 B aligned when the layout is padded (unpadded layouts keep the natural size).
    int64_t comp = L.lead_pad + xy * hz;
    if (L.y_stride % 32 == 0) {
      comp = round_up(comp, 32);
    }
    const size_t bytes = static_cast<size_t>(comp) * kQ * sizeof(float);
    float *in = nullptr, *out = nullptr;
    if (cudaMalloc(&in, bytes) != cudaSuccess || cudaMalloc(&out, bytes) != cudaSuccess) {
      std::printf("%-18s skipped: cannot allocate 2 x %.2f GB (use --n)\n", L.name,
                  static_cast<double>(bytes) / 1e9);
      cudaGetLastError();
      cudaFree(in);
      continue;
    }
    CHECK(cudaMemset(in, 0x3f, bytes));
    CHECK(cudaMemset(out, 0, bytes));

    int64_t off[kQ];
    for (int q = 0; q < kQ; ++q) {
      off[q] = vel.c[q][0] + static_cast<int64_t>(vel.c[q][1]) * L.y_stride + static_cast<int64_t>(vel.c[q][2]) * xy;
    }
    CHECK(cudaMemcpyToSymbol(d_off, off, sizeof off));

    Params p{};
    p.lead = L.lead_pad;
    p.xy = xy;
    p.y_stride = L.y_stride;
    p.comp = comp;
    p.x0 = static_cast<int>(L.x0);
    p.nx_w = static_cast<int>(L.nx_w);
    p.y0 = y0;
    p.ny_w = ny_w;
    p.z0 = z0;
    p.x_aligned = static_cast<int>(L.x0 / 32 * 32);

    const int width = L.aligned_lanes ? static_cast<int>(L.x0 - p.x_aligned + L.nx_w) : static_cast<int>(L.nx_w);
    const dim3 block(64, 8, 1);
    const dim3 grid((width + 63) / 64, (ny_w + 7) / 8, nz_w);

    auto launch = [&]() {
      if (L.aligned_lanes) {
        step<true><<<grid, block>>>(in, out, p);
      } else {
        step<false><<<grid, block>>>(in, out, p);
      }
    };
    for (int i = 0; i < warmup; ++i) {
      launch();
    }
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    CHECK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) {
      launch();
    }
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms = 0.0F;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    ms /= static_cast<float>(iters);

    const double cells = static_cast<double>(L.nx_w) * ny_w * nz_w;
    const double mcells = cells / (ms * 1e3);
    const double gbs = cells * kQ * 2.0 * sizeof(float) / (ms * 1e6);
    if (pencil_ms == 0.0) {
      pencil_ms = ms / cells;  // time per cell of the first (pencil_like) layout
    }
    const double rel = (ms / cells) / pencil_ms;
    std::printf("%-18s %8lld %8lld %6lld %4lld | %9.3f %9.1f %8.1f %6.2fx\n", L.name,
                static_cast<long long>(L.haloed_x), static_cast<long long>(L.y_stride),
                static_cast<long long>(L.lead_pad), static_cast<long long>(L.x0), ms, mcells, gbs, rel);
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    CHECK(cudaFree(in));
    CHECK(cudaFree(out));
  }
  std::printf("\n'vs-pen' is time per cell relative to pencil_like (1.00x = as fast as the aligned layout).\n"
              "The profiled brick Internal kernel is ~1.29x slower per cell than pencil's on MareNostrum 5.\n");
  return 0;
}
