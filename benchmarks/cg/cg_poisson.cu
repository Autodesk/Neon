// Unified Conjugate-Gradient 3D Poisson solver across every carbon grid, every
// transport and every CG formulation. This is the merge of the former
// cg_poisson_unified.cu (grids / transports / scheduling knobs) and
// cg_experiments.cu (algorithmic variants, fp32). Companion to
// @c jacobi_unified.cu : same Skeleton-only main loop, same per-cell device
// lambdas reused verbatim across:
//
//   - Grids:     carbon::Dense             (original, Z-slab only)
//                carbon::DenseDistributed  (slab / pencil / brick decomposition)
//                carbon::DenseDisg
//                carbon::Block<DefaultStaticBlock>
//   - Backends:  CUDA  (default, nvcc)
//                SYCL  (AdaptiveCpp -DCARBON_BACKEND=Sycl)
//   - Transports: single-GPU, multi-GPU same node, cross-rank NCCL/RCCL/oneCCL
//                 (the latter with -DCARBON_ENABLE_MPI=ON + mpiexec)
//
// PDE
// ---
//   -Laplacian(u) = 0     on a 3D Cartesian box (Dense / DenseDistributed / DenseDisg) or on the
//                         retained sphere of the @c Block predicate.
//
//   Boundary conditions are encoded topologically:
//     - cells whose @c (0,0,-1) neighbour is invalid (south cap / lower z-face)
//       are Dirichlet at @c bd_min ;
//     - cells whose @c (0,0,+1) neighbour is invalid (north cap / upper z-face)
//       are Dirichlet at @c bd_max ;
//     - cells with a missing x/y face neighbour drop that term from the
//       Laplacian sum (the same implicit Neumann handling Neon uses).
//
//   On Dense / DenseDistributed / DenseDisg with open boundaries the south + north faces
//   collapse to the global @c z=0 and @c z=Nz-1 planes, so the analytical
//   solution is the linear-z ramp
//       @c u(x, y, z) = bd_min + (bd_max - bd_min) * z / (Nz - 1) .
//   On Block with the bundled sphere predicate the "south cap" is the lower
//   hemisphere shell and the "north cap" is the upper hemisphere shell, so the
//   analytical solution is no longer linear-z; the example still reports the
//   final residual norm purely as a sanity-of-convergence check.
//
// Discretization (matches Neon's @c LaplacianMatVec):
//   free cell:      @c (A x)[c] = (n_valid * x[c] - sum_valid_nghs(x)) / h^2
//   Dirichlet cell: @c (A x)[c] = x[c]                    (identity row)
//   Solver:         standard CG with Dirichlet BCs folded into the iterate
//                   ( @c b == 0 , @c r = (Free) ? b : x , then @c r -= A x ).
//
// Solver variants (--impl)
// ------------------------
//   cg            Classic CG (default). Scalar residency chosen by --scalars host|device
//                 (host = mid-iteration alpha sync, device = unrolled iteration pair with
//                 device alpha/beta); --fused-dots fuses the dot products into the matvec /
//                 axpy kernels. Every grid.
//   single        Alias of  --impl cg --scalars device                (cg_experiments name)
//   single_fused  Alias of  --impl cg --scalars device --fused-dots   (cg_experiments name)
//   chronopoulos  Chronopoulos-Gear CG: one combined (gamma, delta) reduction per iteration,
//                 host alpha/beta (one host sync per iteration). Every grid.
//   pipelined     Pipelined CG (Ghysels-Vanroose): one Skeleton, device alpha/beta, unrolled
//                 pair, the dots run concurrently with q := A w. Needs one local GPU per
//                 process, not available on --grid block (alpha is carried through a
//                 Sum reduction that assumes nx*ny*nz reduced cells).
//
// Precision: --precision double (default) | single. fp32 is only instantiated for
// --grid dense, --grid dense_distributed and --grid disg_distributed (compile time); the
// other grids are fp64.
//
// What Skeleton buys
// ------------------
// The CG phases (e.g. "init", "iter_pre" = update_p + matvec + dot pAp, "iter_post" =
// update_x_r + dot rTr) are each a @c carbon::Skeleton . The
// @c loader.read_stencil(in) annotation on @c matvec triggers an auto-inserted
// halo for the stencil read on every cycle, so the same source line exchanges:
//   - nothing on single-GPU,
//   - cross-GPU intra-process via @c Transfer<T> on multi-GPU same node,
//   - cross-rank via NCCL / RCCL / oneCCL when @c sys.distributed() is set.
//
// Overlap mode
// ------------
// Same four modes as @c jacobi_unified.cu , selected via @c --overlap :
//   - @c none            (default): halos run serially before each stencil step.
//   - @c standard        : Internal+Boundary split, halo concurrent with Internal.
//   - @c extended        : Standard plus one step of propagation.
//   - @c two-way-extended: Extended in both directions.
//
// CLI (run with --help for the authoritative list)
// ---
//   --impl {cg|single|single_fused|chronopoulos|pipelined}   (default: cg)
//   --precision {double|single}                              (default: double)
//   --grid {dense|dense_distributed|disg|block|disg_distributed}
//                                Grid family (default: dense). dense is the
//                                original Z-slab-only grid; dense_distributed
//                                honours --decomposition.
//   --nx N --ny N --nz N         Grid extents (default 16 16 32; nz >= 2)
//   --max_iter N                 Hard cap on CG iterations (default 4 * nz)
//   --iters_per_rep N            Timed iterations per repetition; sets
//                                max_iter = warmup + reps * N
//   --tol_rel R / --tol_abs R    Relative / absolute residual tolerance
//   --bd_min R --bd_max R        Dirichlet z-face values (default +1, -1)
//   --precision {fp32|fp64}      Solver field / arithmetic precision (default fp64).
//                                fp32 uses float fields, float reductions and
//                                float CG scalars; the default tolerances are
//                                tuned for fp64, so pass --tol_rel / --tol_abs
//                                (e.g. 1e-5 / 1e-6) to converge in fp32.
//   --report_every N             Log every N iterations (default 25)
//   --warmup N                   Iterations excluded from timing (default 10)
//   --reps N                     Split the timed iterations into N equal repetitions
//   --overlap {none|standard|extended|two-way-extended}
//   --decomposition {slab|pencil|brick}, --halo-exchange {staged|direct}, --hp-halo
//   --scalars {host|device}, --fused-dots, --sync-check, --block-atomic,
//   --executor {node|graph}, --cuda-graph          (--impl cg / single / single_fused)
//   --profile-steps              Per-phase timings (host-drained; --impl cg only)
//   --report path / --label text Write a carbon-cg-report-v1 JSON (rank 0).
//   --dot / --dot-out prefix / --dot-matrix   Skeleton DAG dumps.
//   --vtk-out path               Dump u and grad u as VTK (Dense / DenseDistributed).
//   --help                       Print this help and exit.
//
// Build + run
// -----------
//   ./carbon_example_cg_poisson_unified                  # default: dense, 1 GPU, classic CG
//   ./carbon_example_cg_poisson_unified --impl pipelined --precision single --nz 256
//   ./carbon_example_cg_poisson_unified --grid disg --nx 32 --ny 32 --nz 64
//   ./carbon_example_cg_poisson_unified --grid block --nx 32 --ny 32 --nz 32
//   ./carbon_example_cg_poisson_unified --grid dense --overlap standard
//   mpiexec -n 2 ./carbon_example_cg_poisson_unified --grid dense --nz 64
//   mpiexec -n 8 ./carbon_example_cg_poisson_unified --grid dense_distributed --nx 32 --ny 32 --nz 32 --decomposition brick
//
// Block + MPI cross-rank stencil parity is covered by
// tests/test_block_dist_stencil_parity.cu (see jacobi_unified.cu header).

#include <carbon/block.h>
#include <carbon/carbon.h>
#include <carbon/cuda_annotation.h>
#include <carbon/dense.h>
#include <carbon/dense_disg.h>
#include <carbon/dense_disg_distributed.h>
#include <carbon/dense_distributed.h>
#include <carbon/detail/backend/select.h>
#include <carbon/devices.h>
#include <carbon/integer3d.h>
#include <carbon/io.h>  // write_vtk / write_vtk_multiblock_index
#include <carbon/kernel.h>
#include <carbon/logging.h>
#include <carbon/memory_side.h>
#include <carbon/process_grid.h>
#include <carbon/reduce.h>
#include <carbon/skeleton.h>
#include <carbon/stencil.h>
#include <carbon/system.h>

#ifdef CARBON_HAVE_MPI_NCCL
#include <carbon/distributed.h>
#endif

#include <clipp.h>

#include "bench_report.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define CARBON_HALO_NVTX_PUSH(name) ::nvtxRangePushA(name)
#define CARBON_HALO_NVTX_POP() ::nvtxRangePop()
#elif __has_include(<nvToolsExt.h>)
#include <nvToolsExt.h>
#define CARBON_HALO_NVTX_PUSH(name) ::nvtxRangePushA(name)
#define CARBON_HALO_NVTX_POP() ::nvtxRangePop()
#else
#define CARBON_HALO_NVTX_PUSH(name) ((void)0)
#define CARBON_HALO_NVTX_POP() ((void)0)
#endif

namespace {

using SB = carbon::detail::block::DefaultStaticBlock;
using BlockGrid = carbon::Block<SB>;

struct SampleStats {
  size_t n = 0;
  double min = 0.0;
  double max = 0.0;
  double mean = 0.0;
  double stddev = 0.0;
  double median = 0.0;
};

[[nodiscard]] auto
compute_sample_stats(std::vector<double> values) -> SampleStats {
  SampleStats stats;
  stats.n = values.size();
  if (values.empty()) {
    return stats;
  }

  std::sort(values.begin(), values.end());
  stats.min = values.front();
  stats.max = values.back();
  stats.mean = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(stats.n);

  if (stats.n > 1U) {
    double sum_sq = 0.0;
    for (double value : values) {
      const double delta = value - stats.mean;
      sum_sq += delta * delta;
    }
    stats.stddev = std::sqrt(sum_sq / static_cast<double>(stats.n - 1U));
  }

  const size_t mid = stats.n / 2U;
  stats.median = (stats.n % 2U == 0U) ? 0.5 * (values[mid - 1U] + values[mid]) : values[mid];
  return stats;
}

struct PhaseAccumulator {
  std::string label;
  std::vector<double> milliseconds;
};

using SkeletonProfile = std::vector<PhaseAccumulator>;

[[nodiscard]] auto
profile_step_label(const carbon::Skeleton::ProfileStep& step) -> std::string {
  std::string label = step.name;
  if (step.user_kernel_index == carbon::Skeleton::kNoKernel) {
    label = "[auto] " + label;
  }
  if (step.view != carbon::DataView::Standard) {
    label += std::string{" ["} + std::string{carbon::to_string(step.view)} + ']';
  }
  switch (step.reduce_mode) {
    case carbon::reduce::ReduceLaunchMode::Partial:
      label += " [partial]";
      break;
    case carbon::reduce::ReduceLaunchMode::Merge:
      label += " [merge]";
      break;
    case carbon::reduce::ReduceLaunchMode::Full:
      break;
  }
  label += " (s" + std::to_string(step.stream_index) + ')';
  return label;
}

[[nodiscard]] auto
profile_phase_label(const carbon::Skeleton::ProfilePhase& phase) -> std::string {
  std::string label;
  for (size_t i = 0; i < phase.steps.size(); ++i) {
    if (i != 0U) {
      label += " + ";
    }
    label += profile_step_label(phase.steps[i]);
  }
  if (phase.steps.size() > 1U) {
    label = "[overlap] " + label;
  }
  return label;
}

auto
record_profile_samples(SkeletonProfile& profile,
                       const std::vector<carbon::Skeleton::ProfilePhase>& phases) -> void {
  if (profile.size() < phases.size()) {
    profile.resize(phases.size());
  }
  for (size_t i = 0; i < phases.size(); ++i) {
    if (profile[i].label.empty()) {
      profile[i].label = profile_phase_label(phases[i]);
    }
    profile[i].milliseconds.push_back(phases[i].milliseconds);
  }
}

auto
print_profile_summary(std::string_view grid_tag,
                      std::string_view skeleton_tag,
                      const SkeletonProfile& profile) -> void {
  if (profile.empty()) {
    CARBON_LOG_INFO("cg_poisson_unified[{}]: profile {}: no phases recorded", grid_tag,
                    skeleton_tag);
    return;
  }

  double total_mean = 0.0;
  size_t phases_with_samples = 0;
  for (size_t i = 0; i < profile.size(); ++i) {
    if (profile[i].milliseconds.empty()) {
      continue;
    }
    ++phases_with_samples;
    const SampleStats stats = compute_sample_stats(profile[i].milliseconds);
    total_mean += stats.mean;
    CARBON_LOG_INFO(
        "cg_poisson_unified[{}]: profile {} phase {}: mean={:.4f} ms, std={:.4f}, median={:.4f} "
        "min={:.4f} max={:.4f} n={} steps=[{}]",
        grid_tag, skeleton_tag, i, stats.mean, stats.stddev, stats.median, stats.min, stats.max,
        stats.n, profile[i].label);
  }
  if (phases_with_samples != 0U) {
    CARBON_LOG_INFO("cg_poisson_unified[{}]: profile {} total phase mean={:.4f} ms", grid_tag,
                    skeleton_tag, total_mean);
  }
}

// ---- CG formulation / precision selectors -----------------------------------

enum class Impl : unsigned char {
  Cg = 0,            // classic CG; residency via --scalars, --fused-dots
  Single = 1,        // alias: Cg + --scalars device
  SingleFused = 2,   // alias: Cg + --scalars device + --fused-dots
  Chronopoulos = 3,  // Chronopoulos-Gear, host alpha/beta
  Pipelined = 4,     // Ghysels-Vanroose, device alpha/beta, unrolled pair
};

enum class Precision : unsigned char {
  Double = 0,
  Single = 1,
};

[[nodiscard]] auto
impl_name(Impl i) -> const char* {
  switch (i) {
    case Impl::Cg:
      return "cg";
    case Impl::Single:
      return "single";
    case Impl::SingleFused:
      return "single_fused";
    case Impl::Chronopoulos:
      return "chronopoulos";
    case Impl::Pipelined:
      return "pipelined";
  }
  return "?";
}

[[nodiscard]] auto
parse_impl(std::string_view s) -> std::optional<Impl> {
  if (s == "cg" || s == "classic" || s.empty()) {
    return Impl::Cg;
  }
  if (s == "single") {
    return Impl::Single;
  }
  if (s == "single_fused" || s == "single-fused") {
    return Impl::SingleFused;
  }
  if (s == "chronopoulos" || s == "chronopoulos_gear" || s == "cggear" || s == "cg_gear") {
    return Impl::Chronopoulos;
  }
  if (s == "pipelined" || s == "pipe_cg" || s == "pipelined_cg" || s == "pipe-cg") {
    return Impl::Pipelined;
  }
  return std::nullopt;
}

[[nodiscard]] auto
precision_name(Precision p) -> const char* {
  switch (p) {
    case Precision::Double:
      return "double";
    case Precision::Single:
      return "single";
  }
  return "?";
}

[[nodiscard]] auto
parse_precision(std::string_view s) -> std::optional<Precision> {
  if (s == "double" || s == "fp64" || s == "f64" || s.empty()) {
    return Precision::Double;
  }
  if (s == "single" || s == "float" || s == "fp32" || s == "f32") {
    return Precision::Single;
  }
  return std::nullopt;
}

[[nodiscard]] auto
parse_overlap_mode(std::string_view s) -> std::optional<carbon::OverlapMode> {
  if (s == "none" || s.empty()) {
    return carbon::OverlapMode::None;
  }
  if (s == "standard") {
    return carbon::OverlapMode::Standard;
  }
  if (s == "extended") {
    return carbon::OverlapMode::Extended;
  }
  if (s == "two-way-extended" || s == "two_way_extended" || s == "twoway") {
    return carbon::OverlapMode::TwoWayExtended;
  }
  return std::nullopt;
}

[[nodiscard]] auto
parse_decomposition_mode(std::string_view s) -> std::optional<carbon::DecompositionMode> {
  if (s == "slab" || s.empty()) {
    return carbon::DecompositionMode::Slab;
  }
  if (s == "pencil") {
    return carbon::DecompositionMode::Pencil;
  }
  if (s == "brick") {
    return carbon::DecompositionMode::Brick;
  }
  return std::nullopt;
}

[[nodiscard]] auto
overlap_mode_name(carbon::OverlapMode m) -> const char* {
  switch (m) {
    case carbon::OverlapMode::None:
      return "none";
    case carbon::OverlapMode::Standard:
      return "standard";
    case carbon::OverlapMode::Extended:
      return "extended";
    case carbon::OverlapMode::TwoWayExtended:
      return "two-way-extended";
  }
  return "?";
}

[[nodiscard]] auto
decomposition_mode_name(carbon::DecompositionMode m) -> const char* {
  switch (m) {
    case carbon::DecompositionMode::Slab:
      return "slab";
    case carbon::DecompositionMode::Pencil:
      return "pencil";
    case carbon::DecompositionMode::Brick:
      return "brick";
  }
  return "?";
}

// ---- Options / CLI ----------------------------------------------------------

struct Options {
  std::string impl_raw = "cg";
  Impl impl = Impl::Cg;
  std::string precision_raw = "double";
  Precision precision = Precision::Double;
  std::string grid_kind = "dense";
  int64_t nx = 16;
  int64_t ny = 16;
  int64_t nz = 32;
  size_t max_iter = 0;       // 0 = auto -> 4 * nz (ignored when --iters_per_rep is set)
  size_t iters_per_rep = 0;  // 0 = derived from (max_iter - warmup) / reps
  double tol_rel = 1e-10;
  double tol_abs = 1e-12;
  double bd_min = 1.0;
  double bd_max = -1.0;
  int report_every = 25;
  size_t warmup = 10;
  std::string overlap_raw;
  carbon::OverlapMode overlap = carbon::OverlapMode::None;  // resolved from overlap_raw
  bool dump_dot = false;
  bool show_help = false;
  std::string dec;
  std::string dot_out_prefix;
  bool dot_matrix = false;
  std::string vtk_path;
  bool profile_steps = false;
  std::string halo_exchange = "staged";
  bool hp_halo = false;
  int64_t reps = 1;
  std::string report_path;
  std::string label;
  /** --impl cg only: host = mid-iter alpha sync; device = single Skeleton, unrolled pair, device
   *  alpha/beta. Empty = resolved from --impl (host for cg / chronopoulos, device otherwise). */
  std::string scalars;
  /** Device scalars only: drain and read the residual after every pair (no async readback). */
  bool sync_check = false;
  /** Skeleton host issue model: node | graph (default: graph). */
  std::string executor = "graph";
  /** Fuse pAp into s:=Ap and rr into x+=ap;r-=as (device scalars; separate series vs Neon). */
  bool fused_dots = false;
  /** ReduceFinalize::BlockAtomic on CG reductions (non-deterministic FP; separate series). */
  bool block_atomic = false;
  /** Capture / explicitly build a CUDA graph for the iteration Skeleton(s). */
  bool cuda_graph = false;
};

// Build a clipp parser bound directly to @p opts.
[[nodiscard]] auto
build_cli(Options& opts) -> clipp::group {
  using clipp::integer;
  using clipp::number;
  using clipp::option;
  using clipp::value;

  return clipp::group(
      (option("-h", "--help").set(opts.show_help) % "Show this help message and exit"),
      (option("--impl") & value("name", opts.impl_raw)) %
          "CG formulation: cg (default) | single | single_fused | chronopoulos | pipelined. "
          "single / single_fused are aliases of cg with --scalars device [--fused-dots]",
      (option("--precision") & value("dtype", opts.precision_raw)) %
          "double (default) | single (aliases fp64 / fp32 / float); single is only instantiated "
          "for --grid dense, dense_distributed and disg_distributed",
      (option("--grid") & value("kind", opts.grid_kind)) %
          "Grid family: dense | disg | block | dense_distributed | disg_distributed  "
          "(default: dense)",
      (option("--nx") & integer("nx", opts.nx)) % "Grid x extent (default 16)",
      (option("--ny") & integer("ny", opts.ny)) % "Grid y extent (default 16)",
      (option("--nz") & integer("nz", opts.nz)) % "Grid z extent (default 32, must be >= 2)",
      (option("--max_iter") & integer("max_iter", opts.max_iter)) %
          "Maximum CG iterations (default 4 * nz; ignored when --iters_per_rep is set)",
      (option("--iters_per_rep") & integer("n", opts.iters_per_rep)) %
          "Timed iterations per repetition (with --reps; sets max_iter = warmup + reps * n)",
      (option("--tol_rel") & number("tol_rel", opts.tol_rel)) %
          "Relative tolerance ||r||/||r0|| (default 1e-10)",
      (option("--tol_abs") & number("tol_abs", opts.tol_abs)) %
          "Absolute tolerance ||r|| (default 1e-12)",
      (option("--bd_min") & number("bd_min", opts.bd_min)) %
          "Dirichlet value at z=0 face / lower cap (default +1.0)",
      (option("--bd_max") & number("bd_max", opts.bd_max)) %
          "Dirichlet value at z=Nz-1 face / upper cap (default -1.0)",
      (option("--report_every") & integer("n", opts.report_every)) %
          "Log every N iterations (default 25)",
      (option("--warmup") & integer("n", opts.warmup)) %
          "Iterations excluded from timing statistics (default 10)",
      (option("--overlap") & value("mode", opts.overlap_raw)) %
          "Skeleton overlap mode: none | standard | extended | two-way-extended (default: "
          "none)",
      (option("--profile-steps").set(opts.profile_steps) %
       "Report per-phase kernel timings (--impl cg only). With --overlap none each phase is one "
       "scheduled launch; with overlap, each overlapped region is one phase and its makespan is "
       "reported. Inserts host drains at phase boundaries, so use without this flag for "
       "headline performance numbers."),
      (option("--dot").set(opts.dump_dot) %
       "Dump inferred main-loop Skeleton DAGs as GraphViz DOT on stdout"),
      (option("--dot-out") & value("prefix", opts.dot_out_prefix)) %
          "Write launch-matrix DOT + launch-order files as prefix_<tag>.dot / .txt "
          "(tag = init | neon_iter | iter_pair | iter_pre | iter_post | iter)",
      (option("--dot-matrix").set(opts.dot_matrix)) %
          "With --dot-out, also write kernel-list DOT files",
      (option("--vtk-out") & value("path", opts.vtk_path)) %
          "After the solve, dump the solution u and its gradient as a VTK "
          "legacy STRUCTURED_POINTS file at PATH (appends .rankN under MPI; "
          "Dense and DenseDistributed only). Off by default.",
      (option("--decomposition") & value("mode", opts.dec)) %
          "MPI decomposition: slab | pencil | brick (default: slab, only relevant for "
          "distributed runs)",
      (option("--halo-exchange") & value("staged|direct", opts.halo_exchange)) %
          "Halo exchange of --grid dense_distributed: staged (default) | direct (pencil and "
          "brick: one packed pass with edge / corner peers; slab stays staged)",
      (option("--hp-halo").set(opts.hp_halo) %
       "Run halo steps on high-priority streams (useful with --overlap standard)"),
      (option("--reps") & integer("reps", opts.reps)) %
          "Split the timed iterations (max_iter - warmup) into N equal repetitions (default 1)",
      (option("--report") & value("path", opts.report_path)) %
          "Write a carbon-cg-report-v1 JSON report to PATH (rank 0)",
      (option("--label") & value("text", opts.label)) % "Free-form label stored in the report",
      (option("--scalars") & value("host|device", opts.scalars)) %
          "CG scalar residency for --impl cg: host (default; mid-iter alpha sync) | device "
          "(single Skeleton, unrolled iteration pair, device alpha/beta; Dense multi-GPU "
          "supported via replicated ReductionResult scalars)",
      (option("--sync-check").set(opts.sync_check) %
       "Drain every Skeleton before reading a host scalar (default: wait only on the reduce "
       "readback event). With --scalars device this also checks the current residual instead of "
       "the previous pair's (may run one extra pair after convergence)"),
      (option("--executor") & value("node|graph", opts.executor)) %
          "Skeleton host issue model: graph (default; one OpenMP team per run) | "
          "node (one OpenMP fork per multi-GPU launch)",
      (option("--fused-dots").set(opts.fused_dots) %
       "Fuse <p,Ap> into s:=Ap and <r,r> into x+=ap;r-=as (device scalars only; fewer "
       "field passes; plotted as a separate series vs Neon)"),
      (option("--block-atomic").set(opts.block_atomic) %
       "Use ReduceFinalize::BlockAtomic for CG reductions (skips cub::DeviceReduce; "
       "floating-point sums are not bitwise-deterministic)"),
      (option("--cuda-graph").set(opts.cuda_graph) %
       "Build/replay a CUDA graph for the CG iteration Skeleton(s) (--impl cg / single / "
       "single_fused). Multi-stream OCC captures the full launch-order issue path; "
       "single-stream uses stream capture. Device-scalar async residual uses post-launch "
       "events (ReductionResult slot events recorded inside the graph are not "
       "host-synchronisable)."));
}

// Parse + validate. Resolves --impl / --scalars / --fused-dots / --overlap / the iteration
// counts so the solvers never re-validate.
[[nodiscard]] auto
parse_cli(int argc,
          char** argv,
          Options& opts) -> bool {
  auto cli = build_cli(opts);
  if (!clipp::parse(argc, argv, cli) || opts.show_help) {
    auto fmt = clipp::doc_formatting{}.doc_column(31);
    std::cout << clipp::make_man_page(cli, argv[0], fmt) << '\n';
    return false;
  }

  const auto fail = [](const std::string& msg) -> bool {
    std::cerr << "cg_poisson_unified: " << msg << '\n';
    return false;
  };

  if (opts.nx <= 0 || opts.ny <= 0 || opts.nz < 2) {
    return fail("nx, ny must be > 0 and nz must be >= 2");
  }

  const auto impl = parse_impl(opts.impl_raw);
  if (!impl) {
    return fail("unknown --impl '" + opts.impl_raw +
                "' (expected cg|single|single_fused|chronopoulos|pipelined)");
  }
  opts.impl = *impl;

  const auto prec = parse_precision(opts.precision_raw);
  if (!prec) {
    return fail("unknown --precision '" + opts.precision_raw + "' (expected double|single)");
  }
  opts.precision = *prec;

  const auto overlap = parse_overlap_mode(opts.overlap_raw);
  if (!overlap) {
    return fail("unknown --overlap '" + opts.overlap_raw +
                "' (expected none|standard|extended|two-way-extended)");
  }
  opts.overlap = *overlap;

  if (opts.executor != "node" && opts.executor != "graph") {
    return fail("unknown --executor '" + opts.executor + "' (expected node|graph)");
  }

  // Scalar residency / dot fusion are properties of the formulation.
  const std::string impl_str = impl_name(opts.impl);
  switch (opts.impl) {
    case Impl::Cg:
      break;
    case Impl::Single:
    case Impl::SingleFused:
      if (opts.scalars.empty()) {
        opts.scalars = "device";
      }
      if (opts.scalars != "device") {
        return fail("--impl " + impl_str + " requires --scalars device");
      }
      if (opts.impl == Impl::SingleFused) {
        opts.fused_dots = true;
      } else if (opts.fused_dots) {
        return fail("--impl single with --fused-dots: use --impl single_fused");
      }
      break;
    case Impl::Chronopoulos:
    case Impl::Pipelined: {
      const char* want = (opts.impl == Impl::Chronopoulos) ? "host" : "device";
      if (opts.scalars.empty()) {
        opts.scalars = want;
      }
      if (opts.scalars != want) {
        return fail("--impl " + impl_str + " uses --scalars " + want);
      }
      if (opts.fused_dots) {
        return fail("--fused-dots only applies to --impl cg / single_fused");
      }
      if (opts.cuda_graph) {
        return fail("--cuda-graph is only supported for --impl cg / single / single_fused");
      }
      if (opts.profile_steps) {
        return fail("--profile-steps is only supported for --impl cg");
      }
      if (opts.sync_check) {
        return fail("--sync-check is only supported for --impl cg / single / single_fused");
      }
      break;
    }
  }
  if (opts.scalars.empty()) {
    opts.scalars = "host";
  }
  if (opts.scalars != "host" && opts.scalars != "device") {
    return fail("unknown --scalars '" + opts.scalars + "' (expected host|device)");
  }
  if (opts.fused_dots && opts.scalars != "device") {
    return fail("--fused-dots requires --scalars device");
  }
  if (opts.fused_dots && opts.overlap == carbon::OverlapMode::TwoWayExtended) {
    // A fused write+reduce is both a stencil consumer and a Map writer; TwoWay's
    // forward-split then builds a step-graph cycle. Use --overlap extended or below.
    return fail("--fused-dots is not supported with --overlap two-way-extended");
  }

  // Iteration counts.
  if (opts.reps < 1) {
    return fail("--reps must be >= 1");
  }
  if (opts.iters_per_rep > 0U) {
    opts.max_iter = opts.warmup + static_cast<size_t>(opts.reps) * opts.iters_per_rep;
  } else if (opts.max_iter == 0U) {
    opts.max_iter = static_cast<size_t>(opts.nz) * 4U;
  }
  if (opts.report_every <= 0) {
    opts.report_every = 1;
  }
  if (opts.warmup > opts.max_iter) {
    opts.warmup = opts.max_iter;
  }
  const auto timed = static_cast<int64_t>(opts.max_iter - opts.warmup);
  if (timed % opts.reps != 0) {
    return fail("--reps must divide the " + std::to_string(timed) +
                " timed iterations (max_iter - warmup; got " + std::to_string(opts.reps) + ")");
  }
  opts.iters_per_rep = static_cast<size_t>(timed / opts.reps);
  return true;
}

// Sphere predicate for Block, mirroring jacobi_unified.cu. Retained cells form
// an inscribed sphere of radius 0.42 * max(nx, ny, nz). The CG solver then
// sees Dirichlet on the lower / upper polar caps and Neumann on the
// equatorial belt.
[[nodiscard]] auto
sphere_predicate(int64_t nmax,
                 const carbon::int64_3d& gc) -> bool {
  const double cx = (static_cast<double>(nmax) - 1.0) * 0.5;
  const double cy = (static_cast<double>(nmax) - 1.0) * 0.5;
  const double cz = (static_cast<double>(nmax) - 1.0) * 0.5;
  const double r = static_cast<double>(nmax) * 0.42;
  const double dx = static_cast<double>(gc.x) - cx;
  const double dy = static_cast<double>(gc.y) - cy;
  const double dz = static_cast<double>(gc.z) - cz;
  return (dx * dx + dy * dy + dz * dz) <= (r * r);
}

// ---- Kernel builders (grid- and precision-agnostic via Kernel::compute / Kernel::reduce) ----
//
// Every builder is <Grid, T>; T cannot be deduced from the Field parameter, so callers always
// spell out <Grid, T>.

// Initialise @c u with the BC values:
//   south face (!zm.valid) -> bd_min
//   north face (!zp.valid) -> bd_max
//   everything else        -> 0
// Topology probes through @c loader.write(u) -> @c partition.neighbour are
// safe even before any write: @c .valid is determined by Span+offset only, not
// by the buffer's contents.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_init_u(const Grid& grid,
             typename Grid::template Field<T, 1>& u,
             double bd_min,
             double bd_max,
             std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  const T bd0 = static_cast<T>(bd_min);
  const T bd1 = static_cast<T>(bd_max);
  return carbon::Kernel::compute(
      grid,
      [&u, bd0, bd1](carbon::KernelLoader& loader) {
        auto u_p = loader.write(u);
        return [u_p, bd0, bd1] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          const auto zm = u_p.neighbour(s, idx, carbon::int8_3d{0, 0, -1}, 0);
          if (!zm.valid) {
            u_p.write(s, idx, 0, bd0);
            return;
          }
          const auto zp = u_p.neighbour(s, idx, carbon::int8_3d{0, 0, 1}, 0);
          if (!zp.valid) {
            u_p.write(s, idx, 0, bd1);
            return;
          }
          u_p.write(s, idx, 0, T{0});
        };
      },
      std::move(name));
}

// Set @p field to @p value on every owned (and active, for Block) cell.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_set_const(const Grid& grid,
                typename Grid::template Field<T, 1>& field,
                T value,
                std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&field, value](carbon::KernelLoader& loader) {
        auto out = loader.write(field);
        return [out, value] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          out.write(s, idx, 0, value);
        };
      },
      std::move(name));
}

// Per-cell discrete Laplacian shared by the plain and the fused (matvec + dot) kernels.
// Topological BC handling (south / north face = identity row) lets the same code work on
// Dense, DenseDistributed, DenseDisg, and Block without an explicit boundary-mask field.
template <typename Span,
          typename Idx,
          typename Part,
          typename T>
[[nodiscard]] CARBON_HOST_DEVICE auto
laplacian_at(const Part& in_p,
             Span s,
             Idx idx,
             T invh2) -> T {
  const T center = in_p.read(s, idx, 0);
  const auto zm = in_p.neighbour(s, idx, carbon::int8_3d{0, 0, -1}, 0);
  const auto zp = in_p.neighbour(s, idx, carbon::int8_3d{0, 0, 1}, 0);
  if (!zm.valid || !zp.valid) {
    return center;
  }
  const auto xp = in_p.neighbour(s, idx, carbon::int8_3d{1, 0, 0}, 0);
  const auto xm = in_p.neighbour(s, idx, carbon::int8_3d{-1, 0, 0}, 0);
  const auto yp = in_p.neighbour(s, idx, carbon::int8_3d{0, 1, 0}, 0);
  const auto ym = in_p.neighbour(s, idx, carbon::int8_3d{0, -1, 0}, 0);
  T sum = T{0};
  int n_valid = 0;
  if (xp.valid) {
    sum += xp.value;
    ++n_valid;
  }
  if (xm.valid) {
    sum += xm.value;
    ++n_valid;
  }
  if (yp.valid) {
    sum += yp.value;
    ++n_valid;
  }
  if (ym.valid) {
    sum += ym.value;
    ++n_valid;
  }
  sum += zp.value;
  ++n_valid;
  sum += zm.value;
  ++n_valid;
  return (static_cast<T>(n_valid) * center - sum) * invh2;
}

// Discrete Laplacian: out = A * in. Halo on @c in auto-inserted by Skeleton via @c read_stencil.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_matvec(const Grid& grid,
             typename Grid::template Field<T, 1>& in,
             typename Grid::template Field<T, 1>& out,
             T invh2,
             std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&in, &out, invh2](carbon::KernelLoader& loader) {
        const auto in_p = loader.read_stencil(in);
        auto out_p = loader.write(out);
        return [in_p, out_p, invh2] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          out_p.write(s, idx, 0, laplacian_at(in_p, s, idx, invh2));
        };
      },
      std::move(name));
}

// r := (Dirichlet) ? u : b   — Dirichlet detected topologically.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_init_r(const Grid& grid,
             typename Grid::template Field<T, 1>& r,
             typename Grid::template Field<T, 1>& u,
             typename Grid::template Field<T, 1>& b,
             std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&r, &u, &b](carbon::KernelLoader& loader) {
        auto r_p = loader.write(r);
        const auto u_p = loader.read(u);
        const auto b_p = loader.read(b);
        return [r_p, u_p, b_p] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          const auto zm = u_p.neighbour(s, idx, carbon::int8_3d{0, 0, -1}, 0);
          const auto zp = u_p.neighbour(s, idx, carbon::int8_3d{0, 0, 1}, 0);
          const bool is_dirichlet = (!zm.valid || !zp.valid);
          r_p.write(s, idx, 0, is_dirichlet ? u_p.read(s, idx, 0) : b_p.read(s, idx, 0));
        };
      },
      std::move(name));
}

// r := r - s.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_axpy_minus(const Grid& grid,
                 typename Grid::template Field<T, 1>& r,
                 typename Grid::template Field<T, 1>& s_field,
                 std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&r, &s_field](carbon::KernelLoader& loader) {
        auto r_p = loader.read_write(r);
        const auto s_p = loader.read(s_field);
        return [r_p, s_p] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          r_p.write(s, idx, 0, r_p.read(s, idx, 0) - s_p.read(s, idx, 0));
        };
      },
      std::move(name));
}

// p := r (one-shot, right before the iteration loop).
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_copy_p_from_r(const Grid& grid,
                    typename Grid::template Field<T, 1>& p,
                    typename Grid::template Field<T, 1>& r,
                    std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&p, &r](carbon::KernelLoader& loader) {
        auto p_p = loader.write(p);
        const auto r_p = loader.read(r);
        return [p_p, r_p] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          p_p.write(s, idx, 0, r_p.read(s, idx, 0));
        };
      },
      std::move(name));
}

// y := x + beta * y  with host @p beta_host captured @b by reference so the device closure
// picks up the latest host value at every launch. Used for p := r + beta p (classic /
// chronopoulos) and s := w + beta s (chronopoulos). NOT CUDA-graph safe (value frozen at
// capture) — host-scalar paths only.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_axpy_beta_host(const Grid& grid,
                     typename Grid::template Field<T, 1>& y,
                     typename Grid::template Field<T, 1>& x,
                     T& beta_host,
                     std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&y, &x, &beta_host](carbon::KernelLoader& loader) {
        auto y_p = loader.read_write(y);
        const auto x_p = loader.read(x);
        const T beta = beta_host;
        return [y_p, x_p, beta] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          y_p.write(s, idx, 0, x_p.read(s, idx, 0) + beta * y_p.read(s, idx, 0));
        };
      },
      std::move(name));
}

// x := x + alpha * p ; r := r - alpha * s ; same alpha-by-reference trick.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_update_x_r_host(const Grid& grid,
                      typename Grid::template Field<T, 1>& u,
                      typename Grid::template Field<T, 1>& r,
                      typename Grid::template Field<T, 1>& p,
                      typename Grid::template Field<T, 1>& s_field,
                      T& alpha_host,
                      std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&u, &r, &p, &s_field, &alpha_host](carbon::KernelLoader& loader) {
        auto x_p = loader.read_write(u);
        auto r_p = loader.read_write(r);
        const auto p_p = loader.read(p);
        const auto s_p = loader.read(s_field);
        const T alpha = alpha_host;
        return [x_p, r_p, p_p, s_p, alpha] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          x_p.write(s, idx, 0, x_p.read(s, idx, 0) + alpha * p_p.read(s, idx, 0));
          r_p.write(s, idx, 0, r_p.read(s, idx, 0) - alpha * s_p.read(s, idx, 0));
        };
      },
      std::move(name));
}

// Device-scalar UpdateP: beta = 0 when rr_old is still cleared (first CG step), else
// rr_cur / rr_old. Do not bake a host `first_iter` bool into the device lambda — under
// CUDA graphs that value is frozen at capture (always true) and CG never applies beta.
// (Relies on ReductionResult being zero-initialised.)
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_update_p_device(const Grid& grid,
                      typename Grid::template Field<T, 1>& p,
                      typename Grid::template Field<T, 1>& r,
                      carbon::ReductionResult<T>& rr_cur,
                      carbon::ReductionResult<T>& rr_old,
                      std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&p, &r, &rr_cur, &rr_old](carbon::KernelLoader& loader) {
        auto p_p = loader.read_write(p);
        const auto r_p = loader.read(r);
        const auto cur = loader.read_scalar(rr_cur);
        const auto old = loader.read_scalar(rr_old);
        return [p_p, r_p, cur, old] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          const T old_v = old.value();
          const T beta = (old_v == T{0}) ? T{0} : (cur.value() / old_v);
          p_p.write(s, idx, 0, r_p.read(s, idx, 0) + beta * p_p.read(s, idx, 0));
        };
      },
      std::move(name));
}

// Device-scalar UpdateXandR: alpha = rr_cur / pAp.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_update_x_r_device(const Grid& grid,
                        typename Grid::template Field<T, 1>& u,
                        typename Grid::template Field<T, 1>& r,
                        typename Grid::template Field<T, 1>& p,
                        typename Grid::template Field<T, 1>& s_field,
                        carbon::ReductionResult<T>& rr_cur,
                        carbon::ReductionResult<T>& pAp,
                        std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&u, &r, &p, &s_field, &rr_cur, &pAp](carbon::KernelLoader& loader) {
        auto x_p = loader.read_write(u);
        auto r_p = loader.read_write(r);
        const auto p_p = loader.read(p);
        const auto s_p = loader.read(s_field);
        const auto cur = loader.read_scalar(rr_cur);
        const auto pap = loader.read_scalar(pAp);
        return [x_p, r_p, p_p, s_p, cur, pap] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          const T alpha = cur.value() / pap.value();
          x_p.write(s, idx, 0, x_p.read(s, idx, 0) + alpha * p_p.read(s, idx, 0));
          r_p.write(s, idx, 0, r_p.read(s, idx, 0) - alpha * s_p.read(s, idx, 0));
        };
      },
      std::move(name));
}

// <r, r>
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_reduce_rTr(const Grid& grid,
                 typename Grid::template Field<T, 1>& r,
                 carbon::ReductionResult<T>& dst,
                 std::string name,
                 carbon::reduce::ReduceOptions reduce_opts = {}) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&r](carbon::KernelLoader& loader) {
        const auto r_p = loader.read(r);
        return [r_p] CARBON_HOST_DEVICE(Span s, Idx idx) -> T {
          const T v = r_p.read(s, idx, 0);
          return v * v;
        };
      },
      dst, carbon::reduce::Sum<T>{}, std::move(name), /*shared_mem=*/0U, reduce_opts);
}

// <p, s>
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_reduce_pAp(const Grid& grid,
                 typename Grid::template Field<T, 1>& p,
                 typename Grid::template Field<T, 1>& s_field,
                 carbon::ReductionResult<T>& dst,
                 std::string name,
                 carbon::reduce::ReduceOptions reduce_opts = {}) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&p, &s_field](carbon::KernelLoader& loader) {
        const auto p_p = loader.read(p);
        const auto s_p = loader.read(s_field);
        return [p_p, s_p] CARBON_HOST_DEVICE(Span s, Idx idx) -> T {
          return p_p.read(s, idx, 0) * s_p.read(s, idx, 0);
        };
      },
      dst, carbon::reduce::Sum<T>{}, std::move(name), /*shared_mem=*/0U, reduce_opts);
}

// <w, r>
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_reduce_wr(const Grid& grid,
                typename Grid::template Field<T, 1>& w,
                typename Grid::template Field<T, 1>& r,
                carbon::ReductionResult<T>& dst,
                std::string name,
                carbon::reduce::ReduceOptions reduce_opts = {}) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&w, &r](carbon::KernelLoader& loader) {
        const auto w_p = loader.read(w);
        const auto r_p = loader.read(r);
        return [w_p, r_p] CARBON_HOST_DEVICE(Span s, Idx idx) -> T {
          return w_p.read(s, idx, 0) * r_p.read(s, idx, 0);
        };
      },
      dst, carbon::reduce::Sum<T>{}, std::move(name), /*shared_mem=*/0U, reduce_opts);
}

// s := Ap and contribute p*s to a fused reduce (device-scalar --fused-dots). Stencil reduce,
// OCC-splittable. The centre value comes from the stencil partition (no second read of p).
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_matvec_pAp(const Grid& grid,
                 typename Grid::template Field<T, 1>& p,
                 typename Grid::template Field<T, 1>& s_field,
                 T invh2,
                 carbon::ReductionResult<T>& dst,
                 carbon::reduce::ReduceOptions reduce_opts,
                 std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&p, &s_field, invh2](carbon::KernelLoader& loader) {
        const auto in_p = loader.read_stencil(p);
        auto out_p = loader.write(s_field);
        return [in_p, out_p, invh2] CARBON_HOST_DEVICE(Span s, Idx idx) -> T {
          const T center = in_p.read(s, idx, 0);
          const T ap = laplacian_at(in_p, s, idx, invh2);
          out_p.write(s, idx, 0, ap);
          return center * ap;
        };
      },
      dst, carbon::reduce::Sum<T>{}, std::move(name), /*shared_mem=*/0U, reduce_opts);
}

// x+=ap; r-=as and contribute r*r (device-scalar --fused-dots).
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_update_x_r_rr_device(const Grid& grid,
                           typename Grid::template Field<T, 1>& u,
                           typename Grid::template Field<T, 1>& r,
                           typename Grid::template Field<T, 1>& p,
                           typename Grid::template Field<T, 1>& s_field,
                           carbon::ReductionResult<T>& rr_cur,
                           carbon::ReductionResult<T>& pAp,
                           carbon::ReductionResult<T>& rr_next,
                           carbon::reduce::ReduceOptions reduce_opts,
                           std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&u, &r, &p, &s_field, &rr_cur, &pAp](carbon::KernelLoader& loader) {
        auto u_p = loader.read_write(u);
        auto r_p = loader.read_write(r);
        const auto p_p = loader.read(p);
        const auto s_p = loader.read(s_field);
        const auto cur = loader.read_scalar(rr_cur);
        const auto pap = loader.read_scalar(pAp);
        return [u_p, r_p, p_p, s_p, cur, pap] CARBON_HOST_DEVICE(Span s, Idx idx) -> T {
          const T alpha = cur.value() / pap.value();
          u_p.write(s, idx, 0, u_p.read(s, idx, 0) + alpha * p_p.read(s, idx, 0));
          const T rn = r_p.read(s, idx, 0) - alpha * s_p.read(s, idx, 0);
          r_p.write(s, idx, 0, rn);
          return rn * rn;
        };
      },
      rr_next, carbon::reduce::Sum<T>{}, std::move(name), /*shared_mem=*/0U, reduce_opts);
}

// One classic CG iteration with device alpha/beta (appended twice for the unrolled pair).
template <typename Grid,
          typename T>
auto
append_device_iteration(carbon::Skeleton& sk,
                        Grid& grid,
                        typename Grid::template Field<T, 1>& u,
                        typename Grid::template Field<T, 1>& r,
                        typename Grid::template Field<T, 1>& p,
                        typename Grid::template Field<T, 1>& s_field,
                        T invh2,
                        carbon::ReductionResult<T>& rr_cur,
                        carbon::ReductionResult<T>& rr_old,
                        carbon::ReductionResult<T>& pAp,
                        bool fused_dots,
                        carbon::reduce::ReduceOptions reduce_opts) -> void {
  sk.add(build_update_p_device<Grid, T>(grid, p, r, rr_cur, rr_old, "p:=r+beta*p"));
  if (fused_dots) {
    sk.add(build_matvec_pAp<Grid, T>(grid, p, s_field, invh2, pAp, reduce_opts, "s:=Ap,<p,Ap>"));
    sk.add(build_update_x_r_rr_device<Grid, T>(grid, u, r, p, s_field, rr_cur, pAp, rr_old,
                                               reduce_opts, "x+=ap;r-=as,<r,r>"));
  } else {
    sk.add(build_matvec<Grid, T>(grid, p, s_field, invh2, "s:=Ap"));
    sk.add(build_reduce_pAp<Grid, T>(grid, p, s_field, pAp, "pAp:=<p,s>", reduce_opts));
    sk.add(build_update_x_r_device<Grid, T>(grid, u, r, p, s_field, rr_cur, pAp, "x+=ap;r-=as"));
    sk.add(build_reduce_rTr<Grid, T>(grid, r, rr_old, "delta:=<r,r>", reduce_opts));
  }
}

// Pipelined CG step (Ghysels-Vanroose), device alpha/beta: z,s,p updates + x+=alpha*p;
// r-=alpha*s; w-=alpha*z. The Sum reduction stashes alpha (each of the N cells contributes
// alpha / N) in alpha_out for the next step, so N must equal the number of reduced cells.
// First step is detected on-device (gamma_old still cleared), not with a host flag, so the
// kernel stays CUDA-graph safe (see build_update_p_device).
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_pipe_step_device(const Grid& grid,
                       typename Grid::template Field<T, 1>& u,
                       typename Grid::template Field<T, 1>& r,
                       typename Grid::template Field<T, 1>& w,
                       typename Grid::template Field<T, 1>& p,
                       typename Grid::template Field<T, 1>& s_field,
                       typename Grid::template Field<T, 1>& q,
                       typename Grid::template Field<T, 1>& z,
                       carbon::ReductionResult<T>& gamma_cur,
                       carbon::ReductionResult<T>& gamma_old,
                       carbon::ReductionResult<T>& delta,
                       carbon::ReductionResult<T>& alpha_old,
                       carbon::ReductionResult<T>& alpha_out,
                       T inv_n_global,
                       std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&u, &r, &w, &p, &s_field, &q, &z, &gamma_cur, &gamma_old, &delta, &alpha_old,
       inv_n_global](carbon::KernelLoader& loader) {
        auto x_p = loader.read_write(u);
        auto r_p = loader.read_write(r);
        auto w_p = loader.read_write(w);
        auto p_p = loader.read_write(p);
        auto s_p = loader.read_write(s_field);
        auto z_p = loader.read_write(z);
        const auto q_p = loader.read(q);
        const auto g_cur = loader.read_scalar(gamma_cur);
        const auto g_old = loader.read_scalar(gamma_old);
        const auto dlt = loader.read_scalar(delta);
        const auto a_old = loader.read_scalar(alpha_old);
        return [x_p, r_p, w_p, p_p, s_p, z_p, q_p, g_cur, g_old, dlt, a_old,
                inv_n_global] CARBON_HOST_DEVICE(Span s, Idx idx) -> T {
          const T gamma = g_cur.value();
          const T del = dlt.value();
          const T g_prev = g_old.value();
          const bool first = (g_prev == T{0});
          const T beta = first ? T{0} : (gamma / g_prev);
          const T alpha = first ? (gamma / del) : (gamma / (del - beta * gamma / a_old.value()));
          const T qv = q_p.read(s, idx, 0);
          const T wv = w_p.read(s, idx, 0);
          const T rv = r_p.read(s, idx, 0);
          z_p.write(s, idx, 0, qv + beta * z_p.read(s, idx, 0));
          s_p.write(s, idx, 0, wv + beta * s_p.read(s, idx, 0));
          p_p.write(s, idx, 0, rv + beta * p_p.read(s, idx, 0));
          const T pv = p_p.read(s, idx, 0);
          const T sv = s_p.read(s, idx, 0);
          const T zv = z_p.read(s, idx, 0);
          x_p.write(s, idx, 0, x_p.read(s, idx, 0) + alpha * pv);
          r_p.write(s, idx, 0, rv - alpha * sv);
          w_p.write(s, idx, 0, wv - alpha * zv);
          return alpha * inv_n_global;
        };
      },
      alpha_out, carbon::reduce::Sum<T>{}, std::move(name));
}

// One pipelined step: gamma, delta are independent of q:=Aw, so OCC / multi-stream can
// overlap the reductions with the matvec.
template <typename Grid,
          typename T>
auto
append_pipe_iteration_device(carbon::Skeleton& sk,
                             Grid& grid,
                             typename Grid::template Field<T, 1>& u,
                             typename Grid::template Field<T, 1>& r,
                             typename Grid::template Field<T, 1>& w,
                             typename Grid::template Field<T, 1>& p,
                             typename Grid::template Field<T, 1>& s_field,
                             typename Grid::template Field<T, 1>& q,
                             typename Grid::template Field<T, 1>& z,
                             T invh2,
                             carbon::ReductionResult<T>& gamma_cur,
                             carbon::ReductionResult<T>& gamma_old,
                             carbon::ReductionResult<T>& delta,
                             carbon::ReductionResult<T>& alpha_old,
                             carbon::ReductionResult<T>& alpha_out,
                             T inv_n_global,
                             carbon::reduce::ReduceOptions reduce_opts) -> void {
  sk.add(build_reduce_rTr<Grid, T>(grid, r, gamma_cur, "gamma:=<r,r>", reduce_opts));
  sk.add(build_reduce_wr<Grid, T>(grid, w, r, delta, "delta:=<w,r>", reduce_opts));
  sk.add(build_matvec<Grid, T>(grid, w, q, invh2, "q:=Aw"));
  sk.add(build_pipe_step_device<Grid, T>(grid, u, r, w, p, s_field, q, z, gamma_cur, gamma_old,
                                         delta, alpha_old, alpha_out, inv_n_global,
                                         "pipe_step(alpha)"));
}

// Chronopoulos-Gear scalar recurrence. Returns false on breakdown (non-positive gamma /
// delta, or a vanishing denominator).
template <typename T>
[[nodiscard]] auto
update_chronopoulos_scalars(T gamma_new,
                            T delta,
                            T& gamma_old,
                            T& alpha,
                            T& beta,
                            bool first_iter) -> bool {
  if (!(gamma_new > T{0}) || !(delta > T{0})) {
    return false;
  }
  if (first_iter) {
    beta = T{0};
    alpha = gamma_new / delta;
  } else {
    beta = gamma_new / gamma_old;
    const T denom = delta - beta * gamma_new / alpha;
    if (!(std::abs(denom) > T{0})) {
      return false;
    }
    alpha = gamma_new / denom;
  }
  gamma_old = gamma_new;
  return true;
}

// Convert the solution to a (float) HostDevice field for VTK export.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_solution_to_float(const Grid& grid,
                        typename Grid::template Field<T, 1>& u,
                        typename Grid::template Field<float, 1>& u_out,
                        std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&u, &u_out](carbon::KernelLoader& loader) {
        const auto u_p = loader.read(u);
        auto out_p = loader.write(u_out);
        return [u_p, out_p] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          out_p.write(s, idx, 0, static_cast<float>(u_p.read(s, idx, 0)));
        };
      },
      std::move(name));
}

// Central-difference gradient of the solution (for the VTK vector field).
// Dirichlet rows (zm or zp missing) -> zero vector: their u is the prescribed
// boundary value, so an interior-difference there is not meaningful.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_gradient(const Grid& grid,
               typename Grid::template Field<T, 1>& u,
               typename Grid::template Field<float, 3>& grad,
               T inv2h,
               std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&u, &grad, inv2h](carbon::KernelLoader& loader) {
        const auto u_p = loader.read_stencil(u);
        auto g_p = loader.write(grad);
        return [u_p, g_p, inv2h] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          const auto zm = u_p.neighbour(s, idx, carbon::int8_3d{0, 0, -1}, 0);
          const auto zp = u_p.neighbour(s, idx, carbon::int8_3d{0, 0, 1}, 0);
          if (!zm.valid || !zp.valid) {
            g_p.write(s, idx, 0, 0.0F);
            g_p.write(s, idx, 1, 0.0F);
            g_p.write(s, idx, 2, 0.0F);
            return;
          }
          const auto xp = u_p.neighbour(s, idx, carbon::int8_3d{1, 0, 0}, 0);
          const auto xm = u_p.neighbour(s, idx, carbon::int8_3d{-1, 0, 0}, 0);
          const auto yp = u_p.neighbour(s, idx, carbon::int8_3d{0, 1, 0}, 0);
          const auto ym = u_p.neighbour(s, idx, carbon::int8_3d{0, -1, 0}, 0);
          const float gx =
              (xp.valid && xm.valid) ? static_cast<float>((xp.value - xm.value) * inv2h) : 0.0F;
          const float gy =
              (yp.valid && ym.valid) ? static_cast<float>((yp.value - ym.value) * inv2h) : 0.0F;
          const float gz = static_cast<float>((zp.value - zm.value) * inv2h);
          g_p.write(s, idx, 0, gx);
          g_p.write(s, idx, 1, gy);
          g_p.write(s, idx, 2, gz);
        };
      },
      std::move(name));
}

// ---- Run context / results / JSON report ------------------------------------

// Run setup recorded in the --report JSON.
struct RunContext {
  int world_size = 1;
  int world_rank = 0;
  std::string decomposition = "n/a";
  std::optional<carbon::int32_3d> process_grid;
};

// CG outcome and per-iteration wall times (ms, warmup excluded) for the --report JSON.
struct CgResults {
  size_t iterations = 0;
  bool converged = false;
  double r0_norm = 0.0;
  double final_r_norm = 0.0;
  std::vector<double> iteration_ms;
  /** Host time spent inside Skeleton::run() per iteration (ms, warmup excluded). Empty when the
   *  driver does not measure it (pipelined). */
  std::vector<double> issue_ms;
  /** Per-phase profile samples (ms) from Skeleton::run_profile(). Filled only when
   *  --profile-steps is set on a classic-CG run; empty for every other variant. */
  SkeletonProfile iter_pre_profile;
  SkeletonProfile iter_post_profile;
};

// Throughput is in MDOF/s: domain cells x timed iterations / timed seconds / 1e6 (every
// iteration does one matvec and the vector updates over every cell). Repetition i covers timed
// iterations [i * k, (i + 1) * k), k = opts.iters_per_rep; a run that converged early keeps
// only its complete repetitions.
[[nodiscard]] auto
write_cg_report(const Options& opts,
                const RunContext& ctx,
                const carbon::System& sys,
                std::string_view overlap,
                const CgResults& res) -> bool {
  using carbon::bench::json_escape;
  if (res.iteration_ms.empty()) {
    CARBON_LOG_ERROR("cg_poisson_unified: no timed iterations, not writing --report '{}'",
                     opts.report_path);
    return false;
  }
  const double cells =
      static_cast<double>(opts.nx) * static_cast<double>(opts.ny) * static_cast<double>(opts.nz);
  const size_t local_gpus = sys.gpu_group().size();
  const size_t gpu_count = static_cast<size_t>(ctx.world_size) * local_gpus;
  const double timing_seconds =
      std::accumulate(res.iteration_ms.begin(), res.iteration_ms.end(), 0.0) / 1.0e3;
  const auto timed = static_cast<double>(res.iteration_ms.size());
  const double mdofs = cells * timed / timing_seconds / 1.0e6;
  const SampleStats stats = compute_sample_stats(res.iteration_ms);

  const size_t iters_per_rep = opts.iters_per_rep;
  std::vector<double> rep_seconds;
  std::vector<double> rep_mdofs;
  std::vector<double> rep_median_ms;
  for (size_t begin = 0; iters_per_rep > 0U && begin + iters_per_rep <= res.iteration_ms.size();
       begin += iters_per_rep) {
    const std::vector<double> rep(
        res.iteration_ms.begin() + static_cast<std::ptrdiff_t>(begin),
        res.iteration_ms.begin() + static_cast<std::ptrdiff_t>(begin + iters_per_rep));
    const double seconds = std::accumulate(rep.begin(), rep.end(), 0.0) / 1.0e3;
    rep_seconds.push_back(seconds);
    rep_mdofs.push_back(cells * static_cast<double>(iters_per_rep) / seconds / 1.0e6);
    rep_median_ms.push_back(compute_sample_stats(rep).median);
  }
  const auto write_list = [](std::ostream& out, const std::vector<double>& v) {
    out << "[";
    for (size_t i = 0; i < v.size(); ++i) {
      out << (i == 0 ? "" : ", ") << v[i];
    }
    out << "]";
  };
  

  // Emits one profile's phase array and returns the sum of the phase means.
  const auto write_profile_phases = [](std::ostream& out, const SkeletonProfile& profile) -> double {
    double total_mean = 0.0;
    bool first = true;
    out << "[";
    for (size_t i = 0; i < profile.size(); ++i) {
      if (profile[i].milliseconds.empty()) {
        continue;
      }
      const SampleStats s = compute_sample_stats(profile[i].milliseconds);
      total_mean += s.mean;
      if (!first) {
        out << ", ";
      }
      first = false;
      out << "{\"index\": " << i
          << ", \"label\": \"" << json_escape(profile[i].label) << "\""
          << ", \"n\": " << s.n
          << ", \"mean_ms\": " << s.mean
          << ", \"min_ms\": " << s.min
          << ", \"max_ms\": " << s.max
          << ", \"median_ms\": " << s.median
          << ", \"stddev_ms\": " << s.stddev
          << "}";
    }
    out << "]";
    return total_mean;
  };

  std::ofstream out(opts.report_path);
  if (!out.is_open()) {
    CARBON_LOG_ERROR("cg_poisson_unified: failed to open --report path '{}'", opts.report_path);
    return false;
  }
  out << std::setprecision(10);
  out << "{\n";
  out << "  \"schema\": \"carbon-cg-report-v1\",\n";
  out << "  \"benchmark\": \"cg_poisson\",\n";
  out << "  \"timestamp_utc\": \"" << carbon::bench::utc_timestamp_now() << "\",\n";
  out << "  \"config\": {\n";
  out << "    \"nx\": " << opts.nx << ",\n";
  out << "    \"ny\": " << opts.ny << ",\n";
  out << "    \"nz\": " << opts.nz << ",\n";
  out << "    \"max_iter\": " << opts.max_iter << ",\n";
  out << "    \"warmup\": " << opts.warmup << ",\n";
  out << "    \"reps\": " << opts.reps << ",\n";
  out << "    \"tol_rel\": " << opts.tol_rel << ",\n";
  out << "    \"tol_abs\": " << opts.tol_abs << ",\n";
  out << "    \"grid\": \"" << json_escape(opts.grid_kind) << "\",\n";
  out << "    \"decomposition\": \"" << json_escape(ctx.decomposition) << "\",\n";
  out << "    \"halo_exchange\": \"" << json_escape(opts.halo_exchange) << "\",\n";
  if (ctx.process_grid) {
    const carbon::int32_3d d = *ctx.process_grid;
    out << "    \"process_grid\": [" << d.x << ", " << d.y << ", " << d.z << "],\n";
  } else {
    out << "    \"process_grid\": null,\n";
  }
  out << "    \"overlap\": \"" << json_escape(std::string(overlap)) << "\",\n";
  out << "    \"hp_halo\": " << (opts.hp_halo ? "true" : "false") << ",\n";
  out << "    \"executor\": \"" << json_escape(opts.executor) << "\",\n";
  out << "    \"fused_dots\": " << (opts.fused_dots ? "true" : "false") << ",\n";
  out << "    \"cuda_graph\": " << (opts.cuda_graph ? "true" : "false") << ",\n";
  out << "    \"block_atomic\": " << (opts.block_atomic ? "true" : "false") << ",\n";
  out << "    \"impl\": \"" << impl_name(opts.impl) << "\",\n";
  out << "    \"precision\": \"" << precision_name(opts.precision) << "\",\n";
  out << "    \"scalars\": \"" << json_escape(opts.scalars) << "\",\n";
  out << "    \"label\": \"" << json_escape(opts.label) << "\"\n";
  out << "  },\n";
  out << "  \"system\": {\n";
  out << "    \"backend\": \"" << CARBON_BACKEND_NAME << "\",\n";
  out << "    \"distributed\": " << (ctx.world_size > 1 ? "true" : "false") << ",\n";
  out << "    \"gpu_count\": " << gpu_count << ",\n";
  out << "    \"local_gpu_count\": " << local_gpus << ",\n";
  out << "    \"world_size\": " << ctx.world_size << ",\n";
  out << "    \"gpus\": [\n";
  const auto& devices = sys.gpu_group().devices();
  for (size_t i = 0; i < devices.size(); ++i) {
    const auto& props = devices[i].properties();
    out << "      {\"device_id\": " << devices[i].device_id() << ", \"name\": \""
        << json_escape(props.name) << "\", \"compute_capability\": \"" << props.compute_major << "."
        << props.compute_minor << "\"}" << (i + 1 == devices.size() ? "" : ",") << "\n";
  }
  out << "    ]\n";
  out << "  },\n";
  out << "  \"results\": {\n";
  out << "    \"iterations\": " << res.iterations << ",\n";
  out << "    \"converged\": " << (res.converged ? "true" : "false") << ",\n";
  out << std::setprecision(17);
  out << "    \"r0_norm\": " << res.r0_norm << ",\n";
  out << "    \"final_residual\": " << res.final_r_norm << ",\n";
  out << std::setprecision(10);
  out << "    \"timed_iters\": " << res.iteration_ms.size() << ",\n";
  out << "    \"timing_seconds\": " << timing_seconds << ",\n";
  out << "    \"cells\": " << static_cast<int64_t>(cells) << ",\n";
  out << "    \"mdofs\": " << mdofs << ",\n";
  out << "    \"mdofs_per_gpu\": " << mdofs / static_cast<double>(gpu_count) << ",\n";
  // LBM MLUPS analogues (1 DOF/cell ⇒ MDOF/s = million cells/s).
  out << "    \"mcells_per_sec\": " << mdofs << ",\n";
  out << "    \"mcells_per_sec_per_gpu\": " << mdofs / static_cast<double>(gpu_count) << ",\n";
  out << "    \"iteration_ms\": {\"median\": " << stats.median << ", \"mean\": " << stats.mean
      << ", \"min\": " << stats.min << ", \"max\": " << stats.max
      << ", \"stddev\": " << stats.stddev << "},\n";
  if (!res.issue_ms.empty()) {
    const SampleStats issue = compute_sample_stats(res.issue_ms);
    out << "    \"issue_ms\": {\"median\": " << issue.median << ", \"mean\": " << issue.mean
        << ", \"min\": " << issue.min << ", \"max\": " << issue.max << "},\n";
  } else {
    out << "    \"issue_ms\": null,\n";  
  }

  if (!res.iter_pre_profile.empty() || !res.iter_post_profile.empty()) {
    out << "    \"profile_steps\": {\n";
    out << "      \"perturbs_timing\": true,\n";
    out << "      \"iter_pre\": {\"phases\": ";
    const double pre_total = write_profile_phases(out,res.iter_pre_profile);
    out << ", \"total_mean_ms\": " << pre_total << "},\n";
    out << "      \"iter_post\": {\"phases\": ";
    const double post_total = write_profile_phases(out,res.iter_post_profile);
    out << ", \"total_mean_ms\": " << post_total << "}\n";
    out << "    },\n";
  }
  out << "    \"repetitions\": {\n";
  out << "      \"count\": " << rep_seconds.size() << ",\n";
  out << "      \"iters_per_rep\": " << iters_per_rep << ",\n";
  out << "      \"seconds\": ";
  write_list(out, rep_seconds);
  out << ",\n      \"mdofs\": ";
  write_list(out, rep_mdofs);
  out << ",\n      \"median_ms\": ";
  write_list(out, rep_median_ms);
  out << "\n    }\n";
  out << "  }\n";
  out << "}\n";
  out.close();
  if (out.fail()) {
    CARBON_LOG_ERROR("cg_poisson_unified: failed to write --report path '{}'", opts.report_path);
    return false;
  }
  CARBON_LOG_INFO("cg_poisson_unified: wrote JSON report to {}", opts.report_path);
  return true;
}

// ---- Helpers shared by every solver variant ---------------------------------

[[nodiscard]] auto
make_iter_options(const Options& opts) -> carbon::Skeleton::Options {
  carbon::Skeleton::Options iter_opts(
      opts.overlap, opts.hp_halo ? carbon::StreamPriority::High : carbon::StreamPriority::Normal);
  iter_opts.executor = opts.executor == "graph" ? carbon::SkeletonExecutor::GraphLevel
                                                : carbon::SkeletonExecutor::NodeLevel;
  iter_opts.use_cuda_graph = opts.cuda_graph;
  return iter_opts;
}

[[nodiscard]] auto
make_reduce_options(const Options& opts) -> carbon::reduce::ReduceOptions {
  carbon::reduce::ReduceOptions reduce_opts{};
  if (opts.block_atomic) {
    reduce_opts.finalize = carbon::reduce::ReduceFinalize::BlockAtomic;
  }
  return reduce_opts;
}

// --dot: print one Skeleton's inferred DAG.
auto
log_skeleton_dag(std::string_view grid_tag,
                 std::string_view label,
                 const std::string& dot_name,
                 carbon::Skeleton& sk) -> void {
  CARBON_LOG_INFO("cg_poisson_unified[{}]: --- {} DAG ---\n{}", grid_tag, label,
                  sk.export_dot(dot_name));
}

// --dot-out: launch-matrix DOT + launch-order listing (+ kernel-list DOT with --dot-matrix).
auto
export_skeleton_files(const Options& opts,
                      carbon::Skeleton& sk,
                      const char* tag) -> void {
  const std::string base = opts.dot_out_prefix + "_" + tag;
  if (!sk.export_launch_matrix_dot_file(base + ".dot", std::string{"cg_"} + tag)) {
    CARBON_LOG_ERROR("cg_poisson_unified: failed to write {}.dot", base);
  }
  if (!sk.export_launch_order_file(base + ".txt")) {
    CARBON_LOG_ERROR("cg_poisson_unified: failed to write {}.txt", base);
  }
  if (opts.dot_matrix) {
    if (!sk.export_kernel_list_dot_file(base + "_kernels.dot", std::string{"cg_"} + tag)) {
      CARBON_LOG_ERROR("cg_poisson_unified: failed to write {}_kernels.dot", base);
    }
  }
}

[[nodiscard]] auto
ms_between(std::chrono::steady_clock::time_point a,
           std::chrono::steady_clock::time_point b) -> double {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// Rank-0 epilogue: convergence line, timing statistics, the machine-readable MDOFS= line and the
// optional JSON report. Returns false only when the report could not be written.
[[nodiscard]] auto
finish_run(const Options& opts,
           const RunContext& ctx,
           const carbon::System& sys,
           std::string_view grid_tag,
           const CgResults& res) -> bool {
  if (ctx.world_rank != 0) {
    return true;
  }
  if (res.converged) {
    CARBON_LOG_INFO("cg_poisson_unified[{}]: CONVERGED at iter {}  ||r||={:.6e}", grid_tag,
                    res.iterations, res.final_r_norm);
  } else {
    CARBON_LOG_INFO("cg_poisson_unified[{}]: STOPPED at iter {}  ||r||={:.6e}  (tolerance not met)",
                    grid_tag, res.iterations, res.final_r_norm);
  }

  if (res.iteration_ms.empty()) {
    CARBON_LOG_INFO("cg_poisson_unified[{}]: no timed iterations (warmup={}, max_iter={})",
                    grid_tag, opts.warmup, opts.max_iter);
  } else {
    const SampleStats stats = compute_sample_stats(res.iteration_ms);
    CARBON_LOG_INFO(
        "cg_poisson_unified[{}]: iteration ms: n={} warmup={} min={:.3f} max={:.3f} "
        "mean={:.3f} std={:.3f} median={:.3f}",
        grid_tag, stats.n, opts.warmup, stats.min, stats.max, stats.mean, stats.stddev,
        stats.median);
    const double total_ms = std::accumulate(res.iteration_ms.begin(), res.iteration_ms.end(), 0.0);
    const double mdofs = static_cast<double>(opts.nx) * static_cast<double>(opts.ny) *
                         static_cast<double>(opts.nz) * static_cast<double>(stats.n) /
                         (total_ms * 1.0e3);
    const double issue_median =
        res.issue_ms.empty() ? 0.0 : compute_sample_stats(res.issue_ms).median;
    std::cout << "MDOFS=" << mdofs << " ITER_MS=" << stats.median << " ISSUE_MS=" << issue_median
              << std::endl;
  }

  if (!opts.report_path.empty() &&
      !write_cg_report(opts, ctx, sys, overlap_mode_name(opts.overlap), res)) {
    return false;
  }
  return true;
}

// Process exit code: hitting max_iter counts as success (benchmark runs use a fixed iteration
// budget); otherwise the final residual has to meet the target.
[[nodiscard]] auto
cg_exit_code(const Options& opts,
             const RunContext& ctx,
             std::string_view grid_tag,
             const CgResults& res,
             double abs_target) -> int {
  if (res.iterations >= opts.max_iter) {
    if (ctx.world_rank == 0) {
      CARBON_LOG_INFO("cg_poisson_unified[{}]: halted at max_iter={}, convergence status: {}",
                      grid_tag, opts.max_iter, res.converged);
    }
    return EXIT_SUCCESS;
  }
  return (res.final_r_norm <= abs_target) ? EXIT_SUCCESS : EXIT_FAILURE;
}

// ---- Optional VTK dump ------------------------------------------------------
// Same pattern as benchmarks/lbm_ldc: build a small Skeleton that materialises the solution
// (and a gradient) into HostDevice fields, download them, then write via
// carbon::io::write_vtk. Only carbon::Dense and carbon::DenseDistributed have a VTK writer;
// DenseDisg and Block are skipped with a warning (matching LBM). Returns false on failure.
template <typename Grid,
          typename T>
[[nodiscard]] auto
maybe_write_vtk(Grid& grid,
                carbon::System& sys,
                typename Grid::template Field<T, 1>& u,
                const Options& opts,
                std::string_view grid_tag,
                int world_rank) -> bool {
  if (opts.vtk_path.empty()) {
    return true;
  }
  if constexpr (std::is_same_v<Grid, carbon::Dense> ||
                std::is_same_v<Grid, carbon::DenseDistributed>) {
    auto u_scalar = grid.template newField<float, 1>(carbon::MemorySide::HostDevice, "u");
    auto grad_field = grid.template newField<float, 3>(carbon::MemorySide::HostDevice, "grad_u");

    carbon::Skeleton vtk_sk(sys);
    vtk_sk.add(build_solution_to_float<Grid, T>(grid, u, u_scalar, "vtk_u"));
    // h = 1 -> inv2h = 0.5
    vtk_sk.add(build_gradient<Grid, T>(grid, u, grad_field, static_cast<T>(0.5), "vtk_grad"));
    try {
      vtk_sk.compile();
      vtk_sk.run();
      vtk_sk.wait();
    } catch (const std::exception& e) {
      CARBON_LOG_ERROR("cg_poisson_unified: VTK kernel failed: {}", e.what());
      return false;
    }

    carbon::Stream dl_stream = sys.stream();
    try {
      carbon::Transfer<float>(sys, u_scalar.gpu_buffers(), u_scalar.cpu_buffers())(dl_stream);
      carbon::Transfer<float>(sys, grad_field.gpu_buffers(), grad_field.cpu_buffers())(dl_stream);
      dl_stream.wait();
    } catch (const std::exception& e) {
      CARBON_LOG_ERROR("cg_poisson_unified: VTK download failed: {}", e.what());
      return false;
    }

    try {
      carbon::io::write_vtk(opts.vtk_path, grid, u_scalar, grad_field);
      // Master .vtm alongside the per-rank shards (no-op on single rank).
      carbon::io::write_vtk_multiblock_index(opts.vtk_path, grid);
    } catch (const std::exception& e) {
      CARBON_LOG_ERROR("cg_poisson_unified: write_vtk('{}') failed: {}", opts.vtk_path, e.what());
      return false;
    }
    if (world_rank == 0) {
      CARBON_LOG_INFO("cg_poisson_unified[{}]: wrote VTK (u + grad_u) to {}", grid_tag,
                      opts.vtk_path);
    }
    return true;
  } else {
    if (world_rank == 0) {
      CARBON_LOG_WARN(
          "cg_poisson_unified[{}]: --vtk-out is only supported for --grid dense and "
          "--grid dense_distributed (no VTK writer for {}); skipping dump.",
          grid_tag, grid_tag);
    }
    return true;
  }
}

// ---- Solver: classic CG (--impl cg | single | single_fused) -----------------

template <typename Grid,
          typename T>
auto
run_cg_classic(Grid& grid,
               carbon::System& sys,
               const Options& opts,
               std::string_view grid_tag,
               const RunContext& ctx) -> int {
  using Field = typename Grid::template Field<T, 1>;
  const int world_rank = ctx.world_rank;

  const bool device_scalars = (opts.scalars == "device");
  if (device_scalars &&
      ((opts.warmup % 2U) != 0U || ((opts.max_iter - opts.warmup) % 2U) != 0U)) {
    CARBON_LOG_ERROR(
        "cg_poisson_unified: --scalars device needs even --warmup and even timed "
        "iters (max_iter - warmup); got warmup={} max_iter={}",
        opts.warmup, opts.max_iter);
    return EXIT_FAILURE;
  }
  if (opts.cuda_graph && !device_scalars && world_rank == 0) {
    CARBON_LOG_WARN(
        "cg_poisson_unified[{}]: --cuda-graph with --scalars host bakes alpha/beta into the "
        "captured graph at capture time; use --scalars device",
        grid_tag);
  }

  Field u = grid.template newField<T, 1>(carbon::MemorySide::Device, "u");
  Field b = grid.template newField<T, 1>(carbon::MemorySide::Device, "b");
  Field p = grid.template newField<T, 1>(carbon::MemorySide::Device, "p");
  Field r = grid.template newField<T, 1>(carbon::MemorySide::Device, "r");
  Field s_field = grid.template newField<T, 1>(carbon::MemorySide::Device, "s");

  // h = 1, so invh2 = 1. Matches the upstream Neon LaplacianMatVec scaling.
  constexpr T invh2 = T{1};

  T alpha_host = T{0};
  T beta_host = T{0};

  const carbon::reduce::ReduceOptions reduce_opts = make_reduce_options(opts);
  carbon::reduce::ReductionResultOptions scalar_opts{};
  if (device_scalars) {
    // Lagged wait_value needs a 2-slot ring. CUDA graphs freeze the device/host
    // pointers that read_scalar / D2H bake at capture — a ring leaves consumers
    // stuck on the capture-time slot while producers write the other. Force one
    // slot when graphing; residual checks sync each pair (no lag-1 pipeline).
    scalar_opts.slots = opts.cuda_graph ? 1U : 2U;
  }
  carbon::ReductionResult<T> delta_new(sys, scalar_opts);
  carbon::ReductionResult<T> delta_old(sys, scalar_opts);
  carbon::ReductionResult<T> pAp(sys, scalar_opts);

  carbon::Stream stream = sys.stream();

  // Initialisation skeleton:
  //   zero b/p/r/s ; init u with topological BCs ; r := (Dir) ? u : b ;
  //   matvec(u -> s) ; r -= s ; reduce <r,r> ; p := r .
  // The matvec inserts an auto-halo on u because @c init_u writes u and
  // @c matvec read_stencil-s it. Single-GPU runs collapse the halo to a no-op.
  carbon::Skeleton init(sys);
  init.add(build_set_const<Grid, T>(grid, b, T{0}, "set_b=0"));
  init.add(build_set_const<Grid, T>(grid, p, T{0}, "set_p=0"));
  init.add(build_set_const<Grid, T>(grid, r, T{0}, "set_r=0"));
  init.add(build_set_const<Grid, T>(grid, s_field, T{0}, "set_s=0"));
  init.add(build_init_u<Grid, T>(grid, u, opts.bd_min, opts.bd_max, "init_u"));
  init.add(build_init_r<Grid, T>(grid, r, u, b, "init_r"));
  init.add(build_matvec<Grid, T>(grid, u, s_field, invh2, "s:=Ax"));
  init.add(build_axpy_minus<Grid, T>(grid, r, s_field, "r-=s"));
  init.add(build_reduce_rTr<Grid, T>(grid, r, delta_new, "delta:=<r,r>", reduce_opts));
  init.add(build_copy_p_from_r<Grid, T>(grid, p, r, "p:=r"));
  init.compile();

  // Neon UpdateP-first CG iteration (gd-Neon CG.cpp), host scalars:
  //   updateP → matVec → pAp → updateXandR → rTr
  // Carbon multi-GPU ReductionResult scalars live on the root GPU only, so alpha
  // cannot be consumed device-side mid-graph on Dense CudaCopy. Split the Neon
  // sequence at the host alpha sync while keeping UpdateP first in the OCC
  // Skeleton — Extended / TwoWayExtended can then overlap UpdateP's Internal
  // map with the matVec halo (map-before-stencil window).
  //   iter_pre  : update_p (beta_host) ; matvec(p -> s) ; reduce <p,s>
  //   host      : alpha_host = delta_new / pAp
  //   iter_post : update_x_r (alpha_host) ; reduce <r,r>
  const carbon::OverlapMode overlap_mode = opts.overlap;
  const carbon::Skeleton::Options iter_opts = make_iter_options(opts);

  carbon::Skeleton iter_pair(sys, iter_opts);
  if (device_scalars) {
    append_device_iteration<Grid, T>(iter_pair, grid, u, r, p, s_field, invh2, delta_new,
                                     delta_old, pAp, opts.fused_dots, reduce_opts);
    append_device_iteration<Grid, T>(iter_pair, grid, u, r, p, s_field, invh2, delta_old,
                                     delta_new, pAp, opts.fused_dots, reduce_opts);
    iter_pair.compile();
  }

  // Full Neon-ordered iteration Skeleton (DOT / launch-order only for host path).
  carbon::Skeleton cg_iter_neon(sys, iter_opts);
  cg_iter_neon.add(build_axpy_beta_host<Grid, T>(grid, p, r, beta_host, "p:=r+beta*p"));
  cg_iter_neon.add(build_matvec<Grid, T>(grid, p, s_field, invh2, "s:=Ap"));
  cg_iter_neon.add(build_reduce_pAp<Grid, T>(grid, p, s_field, pAp, "pAp:=<p,s>", reduce_opts));
  cg_iter_neon.add(build_update_x_r_host<Grid, T>(grid, u, r, p, s_field, alpha_host, "x+=ap;r-=as"));
  cg_iter_neon.add(build_reduce_rTr<Grid, T>(grid, r, delta_new, "delta:=<r,r>", reduce_opts));
  cg_iter_neon.compile();

  carbon::Skeleton iter_pre(sys, iter_opts);
  iter_pre.add(build_axpy_beta_host<Grid, T>(grid, p, r, beta_host, "p:=r+beta*p"));
  iter_pre.add(build_matvec<Grid, T>(grid, p, s_field, invh2, "s:=Ap"));
  iter_pre.add(build_reduce_pAp<Grid, T>(grid, p, s_field, pAp, "pAp:=<p,s>", reduce_opts));
  iter_pre.compile();

  carbon::Skeleton iter_post(sys, iter_opts);
  iter_post.add(build_update_x_r_host<Grid, T>(grid, u, r, p, s_field, alpha_host, "x+=ap;r-=as"));
  iter_post.add(build_reduce_rTr<Grid, T>(grid, r, delta_new, "delta:=<r,r>", reduce_opts));
  iter_post.compile();

  if (world_rank == 0) {
    CARBON_LOG_INFO(
        "cg_poisson_unified[{}]: impl={} scalars={} init.kernels={}/{} neon_iter.kernels={}/{} "
        "iter_pre.kernels={}/{} iter_post.kernels={}/{} iter_pair.kernels={}/{} "
        "overlap={} hp_halo={}",
        grid_tag, impl_name(opts.impl), opts.scalars, init.size(), init.effective_kernels().size(),
        cg_iter_neon.size(), cg_iter_neon.effective_kernels().size(), iter_pre.size(),
        iter_pre.effective_kernels().size(), iter_post.size(), iter_post.effective_kernels().size(),
        iter_pair.size(), iter_pair.effective_kernels().size(), overlap_mode_name(overlap_mode),
        opts.hp_halo);
    if (opts.dump_dot) {
      log_skeleton_dag(grid_tag, "init", "cg_init", init);
      log_skeleton_dag(grid_tag, "neon_iter", "cg_neon_iter", cg_iter_neon);
      log_skeleton_dag(grid_tag, "iter_pre", "cg_iter_pre", iter_pre);
      log_skeleton_dag(grid_tag, "iter_post", "cg_iter_post", iter_post);
    }
    if (!opts.dot_out_prefix.empty()) {
      export_skeleton_files(opts, init, "init");
      export_skeleton_files(opts, cg_iter_neon, "neon_iter");
      if (device_scalars) {
        export_skeleton_files(opts, iter_pair, "iter_pair");
      } else {
        export_skeleton_files(opts, iter_pre, "iter_pre");
        export_skeleton_files(opts, iter_post, "iter_post");
      }
      CARBON_LOG_INFO("cg_poisson_unified[{}]: wrote Skeleton exports under prefix '{}'", grid_tag,
                      opts.dot_out_prefix);
    }
  }

  init.run();
  init.wait();
  delta_new.sync(stream);
  stream.wait();

  const double delta_init = static_cast<double>(delta_new.host_value());
  const double r0_norm = std::sqrt(std::max(0.0, delta_init));
  const double abs_target = std::max(opts.tol_abs, opts.tol_rel * r0_norm);
  if (world_rank == 0) {
    CARBON_LOG_INFO("cg_poisson_unified[{}]: ||r_0|| = {:.6e}, target ||r|| = {:.6e}", grid_tag,
                    r0_norm, abs_target);
  }

  double delta_new_h = delta_init;
  double delta_old_h = 0.0;
  size_t iter = 0;
  bool converged = (r0_norm <= abs_target);
  std::vector<double> iteration_ms;
  std::vector<double> issue_ms;
  SkeletonProfile iter_pre_profile;
  SkeletonProfile iter_post_profile;

  if (device_scalars) {
    // Unrolled pair: each iter_pair.run() advances two CG iterations without a host
    // mid-α sync. Residual after an even count of iterations lands in delta_new.
    //
    // Default (async readback): after enqueuing pair k the host waits only for pair k-1's
    // residual (wait_value lag 1, slots = 2), so pair k's launches overlap pair k-1's GPU
    // work. On convergence pair k has already been enqueued; it runs to completion and is
    // counted. --sync-check restores the drain-every-pair behaviour.
    //
    // CUDA graphs bake ReductionResult slot indices / slot_done events at capture, so
    // lag-1 pipelining cannot rotate host slots across replays. After each
    // cudaGraphLaunch, record+sync a fresh origin-stream event and peek lag 0 (the
    // single host slot the graph D2H's every replay).
    const bool async_check = !opts.sync_check;
    const bool graph_async = opts.cuda_graph && async_check;
    carbon::Event graph_pair_done = sys.event();
    for (; iter + 1 < opts.max_iter && !converged; iter += 2) {
      CARBON_HALO_NVTX_PUSH("cg_iter_pair");
      const auto iter_t0 = std::chrono::steady_clock::now();
      const bool collect_timing = iter >= opts.warmup;
      iter_pair.run();
      const auto issue_t1 = std::chrono::steady_clock::now();
      size_t checked_iter = iter + 2;
      if (graph_async) {
        graph_pair_done.record(iter_pair.streams()[0]);
        graph_pair_done.synchronize();
        delta_new_h =
            static_cast<double>(delta_new.value_at_lag(carbon::DataView::Standard, /*lag=*/0U));
      } else if (async_check) {
        delta_new_h =
            static_cast<double>(delta_new.wait_value(carbon::DataView::Standard, /*lag=*/1U));
        checked_iter = iter;
      } else {
        iter_pair.wait();
        delta_new.sync(stream);
        stream.wait();
        delta_new_h = static_cast<double>(delta_new.host_value());
      }
      const auto iter_t1 = std::chrono::steady_clock::now();
      if (collect_timing) {
        const double pair_ms = ms_between(iter_t0, iter_t1);
        iteration_ms.push_back(pair_ms * 0.5);
        iteration_ms.push_back(pair_ms * 0.5);
        const double pair_issue_ms = ms_between(iter_t0, issue_t1);
        issue_ms.push_back(pair_issue_ms * 0.5);
        issue_ms.push_back(pair_issue_ms * 0.5);
      }
      const double r_norm = std::sqrt(std::max(0.0, delta_new_h));
      if (world_rank == 0 && checked_iter > 0U &&
          (checked_iter % static_cast<size_t>(opts.report_every) == 0U || r_norm <= abs_target)) {
        CARBON_LOG_INFO("cg_poisson_unified[{}]: iter {:5d}  ||r||={:.6e}  (device scalars)",
                        grid_tag, checked_iter, r_norm);
      }
      if (r_norm <= abs_target) {
        converged = true;
      }
      CARBON_HALO_NVTX_POP();
    }
    if (graph_async) {
      // Already drained each pair above; nothing left to wait on.
    } else if (async_check && iter > 0U) {
      // Drain the last enqueued pair; its time belongs to the timed window.
      const auto drain_t0 = std::chrono::steady_clock::now();
      delta_new_h =
          static_cast<double>(delta_new.wait_value(carbon::DataView::Standard, /*lag=*/0U));
      iter_pair.wait();
      const double drain_ms = ms_between(drain_t0, std::chrono::steady_clock::now());
      if (!iteration_ms.empty()) {
        iteration_ms[iteration_ms.size() - 2U] += drain_ms * 0.5;
        iteration_ms.back() += drain_ms * 0.5;
      }
    }
  }

  // Host scalars: mid-α sync. Default waits only on the reduce's readback event
  // (wait_value) so GPU work past the scalar can stay in flight; --sync-check and
  // --profile-steps drain every stream as before.
  for (; !device_scalars && iter < opts.max_iter && !converged; ++iter) {
    CARBON_HALO_NVTX_PUSH("cg_iter");
    const auto iter_t0 = std::chrono::steady_clock::now();
    const bool collect_timing = iter >= opts.warmup;
    const bool drain = opts.sync_check || opts.profile_steps;

    beta_host = (delta_old_h > 0.0) ? static_cast<T>(delta_new_h / delta_old_h) : T{0};
    double iter_issue_ms = 0.0;

    if (opts.profile_steps) {
      const auto phases = iter_pre.run_profile();
      iter_pre.wait();
      if (collect_timing) {
        record_profile_samples(iter_pre_profile, phases);
      }
    } else {
      const auto issue_t0 = std::chrono::steady_clock::now();
      iter_pre.run();
      iter_issue_ms += ms_between(issue_t0, std::chrono::steady_clock::now());
      if (drain) {
        iter_pre.wait();
      }
    }
    const auto host_scalar = [&](carbon::ReductionResult<T>& rr) -> double {
      if (drain) {
        rr.sync(stream);
        stream.wait();
        return static_cast<double>(rr.host_value());
      }
      return static_cast<double>(rr.wait_value());
    };
    const double pAp_h = host_scalar(pAp);
    if (!(pAp_h > 0.0)) {
      if (world_rank == 0) {
        CARBON_LOG_ERROR(
            "cg_poisson_unified[{}]: numerical issue at iter {}: <p,Ap>={:.6e} (not > 0)", grid_tag,
            iter, pAp_h);
      }
      return EXIT_FAILURE;
    }
    alpha_host = static_cast<T>(delta_new_h / pAp_h);

    if (opts.profile_steps) {
      const auto phases = iter_post.run_profile();
      iter_post.wait();
      if (collect_timing) {
        record_profile_samples(iter_post_profile, phases);
      }
    } else {
      const auto issue_t0 = std::chrono::steady_clock::now();
      iter_post.run();
      iter_issue_ms += ms_between(issue_t0, std::chrono::steady_clock::now());
      if (drain) {
        iter_post.wait();
      }
    }
    delta_old_h = delta_new_h;
    delta_new_h = host_scalar(delta_new);
    const auto iter_t1 = std::chrono::steady_clock::now();
    if (collect_timing) {
      iteration_ms.push_back(ms_between(iter_t0, iter_t1));
      if (!opts.profile_steps) {
        issue_ms.push_back(iter_issue_ms);
      }
    }
    const double r_norm = std::sqrt(std::max(0.0, delta_new_h));

    if (world_rank == 0 &&
        ((iter + 1) % static_cast<size_t>(opts.report_every) == 0U || r_norm <= abs_target)) {
      CARBON_LOG_INFO(
          "cg_poisson_unified[{}]: iter {:5d}  ||r||={:.6e}  alpha={:+.3e}  beta={:+.3e}", grid_tag,
          iter + 1, r_norm, static_cast<double>(alpha_host), static_cast<double>(beta_host));
    }
    if (r_norm <= abs_target) {
      converged = true;
    }
    CARBON_HALO_NVTX_POP();
  }

  CgResults res;
  res.iterations = iter;
  res.converged = converged;
  res.r0_norm = r0_norm;
  res.final_r_norm = std::sqrt(std::max(0.0, delta_new_h));
  res.iteration_ms = std::move(iteration_ms);
  res.issue_ms = std::move(issue_ms);
  res.iter_pre_profile = std::move(iter_pre_profile);
  res.iter_post_profile = std::move(iter_post_profile);


  if (!finish_run(opts, ctx, sys, grid_tag, res)) {
    return EXIT_FAILURE;
  }
  if (world_rank == 0 && opts.profile_steps) {
    CARBON_LOG_INFO(
        "cg_poisson_unified[{}]: step profile (host-drained phase makespans; "
        "timing is perturbed by --profile-steps)",
        grid_tag);
    print_profile_summary(grid_tag, "iter_pre", res.iter_pre_profile);
    print_profile_summary(grid_tag, "iter_post", res.iter_post_profile);
  }
  if (!maybe_write_vtk<Grid, T>(grid, sys, u, opts, grid_tag, world_rank)) {
    return EXIT_FAILURE;
  }
  return cg_exit_code(opts, ctx, grid_tag, res, abs_target);
}

// ---- Solver: Chronopoulos-Gear CG (--impl chronopoulos) ---------------------
//
// Body: p,s updates → x,r → w := A r → combined (gamma, delta) sync point. Host alpha/beta,
// one host sync per iteration (always drains; --sync-check is a no-op here).

template <typename Grid,
          typename T>
auto
run_cg_chronopoulos(Grid& grid,
                    carbon::System& sys,
                    const Options& opts,
                    std::string_view grid_tag,
                    const RunContext& ctx) -> int {
  using Field = typename Grid::template Field<T, 1>;
  const int world_rank = ctx.world_rank;

  Field u = grid.template newField<T, 1>(carbon::MemorySide::Device, "u");
  Field b = grid.template newField<T, 1>(carbon::MemorySide::Device, "b");
  Field p = grid.template newField<T, 1>(carbon::MemorySide::Device, "p");
  Field r = grid.template newField<T, 1>(carbon::MemorySide::Device, "r");
  Field s_field = grid.template newField<T, 1>(carbon::MemorySide::Device, "s");
  Field w = grid.template newField<T, 1>(carbon::MemorySide::Device, "w");

  constexpr T invh2 = T{1};
  T alpha = T{0};
  T beta = T{0};
  T gamma_old = T{0};

  const carbon::reduce::ReduceOptions reduce_opts = make_reduce_options(opts);
  carbon::ReductionResult<T> gamma_rr(sys);
  carbon::ReductionResult<T> delta_wr(sys);
  carbon::Stream stream = sys.stream();
  const carbon::Skeleton::Options iter_opts = make_iter_options(opts);

  carbon::Skeleton init(sys);
  init.add(build_set_const<Grid, T>(grid, b, T{0}, "set_b=0"));
  init.add(build_set_const<Grid, T>(grid, p, T{0}, "set_p=0"));
  init.add(build_set_const<Grid, T>(grid, r, T{0}, "set_r=0"));
  init.add(build_set_const<Grid, T>(grid, s_field, T{0}, "set_s=0"));
  init.add(build_set_const<Grid, T>(grid, w, T{0}, "set_w=0"));
  init.add(build_init_u<Grid, T>(grid, u, opts.bd_min, opts.bd_max, "init_u"));
  init.add(build_init_r<Grid, T>(grid, r, u, b, "init_r"));
  init.add(build_matvec<Grid, T>(grid, u, s_field, invh2, "s:=Ax"));
  init.add(build_axpy_minus<Grid, T>(grid, r, s_field, "r-=s"));
  init.add(build_matvec<Grid, T>(grid, r, w, invh2, "w:=Ar"));
  init.add(build_reduce_rTr<Grid, T>(grid, r, gamma_rr, "gamma:=<r,r>", reduce_opts));
  init.add(build_reduce_wr<Grid, T>(grid, w, r, delta_wr, "delta:=<w,r>", reduce_opts));
  init.compile();

  carbon::Skeleton iter_sk(sys, iter_opts);
  iter_sk.add(build_axpy_beta_host<Grid, T>(grid, p, r, beta, "p:=r+beta*p"));
  iter_sk.add(build_axpy_beta_host<Grid, T>(grid, s_field, w, beta, "s:=w+beta*s"));
  iter_sk.add(build_update_x_r_host<Grid, T>(grid, u, r, p, s_field, alpha, "x+=ap;r-=as"));
  iter_sk.add(build_matvec<Grid, T>(grid, r, w, invh2, "w:=Ar"));
  iter_sk.add(build_reduce_rTr<Grid, T>(grid, r, gamma_rr, "gamma:=<r,r>", reduce_opts));
  iter_sk.add(build_reduce_wr<Grid, T>(grid, w, r, delta_wr, "delta:=<w,r>", reduce_opts));
  iter_sk.compile();

  if (world_rank == 0) {
    CARBON_LOG_INFO(
        "cg_poisson_unified[{}]: impl={} scalars={} init.kernels={}/{} iter.kernels={}/{} "
        "overlap={} hp_halo={}",
        grid_tag, impl_name(opts.impl), opts.scalars, init.size(), init.effective_kernels().size(),
        iter_sk.size(), iter_sk.effective_kernels().size(), overlap_mode_name(opts.overlap),
        opts.hp_halo);
    if (opts.dump_dot) {
      log_skeleton_dag(grid_tag, "init", "cg_init", init);
      log_skeleton_dag(grid_tag, "chronopoulos iter", "cg_chronopoulos", iter_sk);
    }
    if (!opts.dot_out_prefix.empty()) {
      export_skeleton_files(opts, init, "init");
      export_skeleton_files(opts, iter_sk, "iter");
    }
  }

  init.run();
  init.wait();
  gamma_rr.sync(stream);
  delta_wr.sync(stream);
  stream.wait();
  const T gamma0_t = gamma_rr.host_value();
  const T delta0_t = delta_wr.host_value();
  const double gamma0 = static_cast<double>(gamma0_t);
  const double r0_norm = std::sqrt(std::max(0.0, gamma0));
  const double abs_target = std::max(opts.tol_abs, opts.tol_rel * r0_norm);
  bool converged = (r0_norm <= abs_target);
  // Init seeds alpha, beta, gamma_old for the first body step; subsequent updates use the
  // recurrence (first_iter = false).
  if (!converged &&
      !update_chronopoulos_scalars(gamma0_t, delta0_t, gamma_old, alpha, beta, /*first_iter=*/true)) {
    CARBON_LOG_ERROR("cg_poisson_unified[{}]: chronopoulos init scalars failed", grid_tag);
    return EXIT_FAILURE;
  }
  if (world_rank == 0) {
    CARBON_LOG_INFO("cg_poisson_unified[{}]: ||r_0|| = {:.6e}, target ||r|| = {:.6e}", grid_tag,
                    r0_norm, abs_target);
  }

  double gamma_h = gamma0;
  size_t iter = 0;
  std::vector<double> iteration_ms;
  std::vector<double> issue_ms;

  for (; iter < opts.max_iter && !converged; ++iter) {
    CARBON_HALO_NVTX_PUSH("cg_iter");
    const auto iter_t0 = std::chrono::steady_clock::now();
    const bool collect_timing = iter >= opts.warmup;

    iter_sk.run();
    const auto issue_t1 = std::chrono::steady_clock::now();
    iter_sk.wait();
    gamma_rr.sync(stream);
    delta_wr.sync(stream);
    stream.wait();
    const T gamma_t = gamma_rr.host_value();
    const T delta_t = delta_wr.host_value();
    const auto iter_t1 = std::chrono::steady_clock::now();
    if (collect_timing) {
      iteration_ms.push_back(ms_between(iter_t0, iter_t1));
      issue_ms.push_back(ms_between(iter_t0, issue_t1));
    }

    gamma_h = static_cast<double>(gamma_t);
    const double r_norm = std::sqrt(std::max(0.0, gamma_h));
    if (world_rank == 0 &&
        ((iter + 1) % static_cast<size_t>(opts.report_every) == 0U || r_norm <= abs_target)) {
      CARBON_LOG_INFO("cg_poisson_unified[{}]: iter {:5d}  ||r||={:.6e}  (chronopoulos)",
                      grid_tag, iter + 1, r_norm);
    }
    if (r_norm <= abs_target) {
      // Converged: do not advance the recurrence (gamma may be exactly 0 here).
      converged = true;
    } else if (!update_chronopoulos_scalars(gamma_t, delta_t, gamma_old, alpha, beta,
                                            /*first_iter=*/false)) {
      CARBON_HALO_NVTX_POP();
      if (world_rank == 0) {
        CARBON_LOG_ERROR(
            "cg_poisson_unified[{}]: chronopoulos scalar update failed at iter {} "
            "(gamma={:.6e}, delta={:.6e})",
            grid_tag, iter, gamma_h, static_cast<double>(delta_t));
      }
      return EXIT_FAILURE;
    }
    CARBON_HALO_NVTX_POP();
  }

  CgResults res;
  res.iterations = iter;
  res.converged = converged;
  res.r0_norm = r0_norm;
  res.final_r_norm = std::sqrt(std::max(0.0, gamma_h));
  res.iteration_ms = std::move(iteration_ms);
  res.issue_ms = std::move(issue_ms);

  if (!finish_run(opts, ctx, sys, grid_tag, res)) {
    return EXIT_FAILURE;
  }
  if (!maybe_write_vtk<Grid, T>(grid, sys, u, opts, grid_tag, world_rank)) {
    return EXIT_FAILURE;
  }
  return cg_exit_code(opts, ctx, grid_tag, res, abs_target);
}

// ---- Solver: pipelined CG (--impl pipelined) --------------------------------
//
// One Skeleton, two unrolled pipelined steps (gamma/alpha ping-pong). Each step is
// gamma, delta, q := A w + one fused pipe_step kernel (device alpha/beta, no host sync).
// The step's own gamma is the residual *before* its update, so the true residual is measured
// with a separate reduction at the end of warmup and of every repetition; the timed region
// ends before that reduction. Convergence is therefore only checked at those boundaries.

template <typename Grid,
          typename T>
auto
run_cg_pipelined(Grid& grid,
                 carbon::System& sys,
                 const Options& opts,
                 std::string_view grid_tag,
                 const RunContext& ctx) -> int {
  using Field = typename Grid::template Field<T, 1>;
  const int world_rank = ctx.world_rank;

  if (sys.gpu_group().size() > 1U) {
    CARBON_LOG_ERROR(
        "cg_poisson_unified[{}]: --impl pipelined needs one GPU per process (got {} local GPUs)",
        grid_tag, sys.gpu_group().size());
    return EXIT_FAILURE;
  }
  if ((opts.warmup % 2U) != 0U || (opts.iters_per_rep % 2U) != 0U) {
    CARBON_LOG_ERROR(
        "cg_poisson_unified[{}]: --impl pipelined needs even --warmup and even iters_per_rep "
        "(got warmup={}, iters_per_rep={})",
        grid_tag, opts.warmup, opts.iters_per_rep);
    return EXIT_FAILURE;
  }

  Field u = grid.template newField<T, 1>(carbon::MemorySide::Device, "u");
  Field b = grid.template newField<T, 1>(carbon::MemorySide::Device, "b");
  Field p = grid.template newField<T, 1>(carbon::MemorySide::Device, "p");
  Field r = grid.template newField<T, 1>(carbon::MemorySide::Device, "r");
  Field s_field = grid.template newField<T, 1>(carbon::MemorySide::Device, "s");
  Field w = grid.template newField<T, 1>(carbon::MemorySide::Device, "w");
  Field q = grid.template newField<T, 1>(carbon::MemorySide::Device, "q");
  Field z = grid.template newField<T, 1>(carbon::MemorySide::Device, "z");

  constexpr T invh2 = T{1};
  const T inv_n_global =
      T{1} / static_cast<T>(static_cast<double>(opts.nx) * static_cast<double>(opts.ny) *
                            static_cast<double>(opts.nz));

  const carbon::reduce::ReduceOptions reduce_opts = make_reduce_options(opts);
  carbon::ReductionResult<T> gamma0(sys);
  carbon::ReductionResult<T> gamma1(sys);
  carbon::ReductionResult<T> delta(sys);
  carbon::ReductionResult<T> alpha0(sys);
  carbon::ReductionResult<T> alpha1(sys);
  carbon::ReductionResult<T> resid(sys);
  carbon::Stream stream = sys.stream();
  const carbon::Skeleton::Options iter_opts = make_iter_options(opts);

  carbon::Skeleton init(sys);
  init.add(build_set_const<Grid, T>(grid, b, T{0}, "set_b=0"));
  init.add(build_set_const<Grid, T>(grid, p, T{0}, "set_p=0"));
  init.add(build_set_const<Grid, T>(grid, r, T{0}, "set_r=0"));
  init.add(build_set_const<Grid, T>(grid, s_field, T{0}, "set_s=0"));
  init.add(build_set_const<Grid, T>(grid, w, T{0}, "set_w=0"));
  init.add(build_set_const<Grid, T>(grid, q, T{0}, "set_q=0"));
  init.add(build_set_const<Grid, T>(grid, z, T{0}, "set_z=0"));
  init.add(build_init_u<Grid, T>(grid, u, opts.bd_min, opts.bd_max, "init_u"));
  init.add(build_init_r<Grid, T>(grid, r, u, b, "init_r"));
  init.add(build_matvec<Grid, T>(grid, u, s_field, invh2, "s:=Ax"));
  init.add(build_axpy_minus<Grid, T>(grid, r, s_field, "r-=s"));
  init.add(build_matvec<Grid, T>(grid, r, w, invh2, "w:=Ar"));
  init.add(build_reduce_rTr<Grid, T>(grid, r, gamma0, "gamma0:=<r,r>", reduce_opts));
  init.compile();

  // gamma/alpha ping-pong; first step is detected on-device (gamma_old still cleared).
  carbon::Skeleton iter_pair(sys, iter_opts);
  append_pipe_iteration_device<Grid, T>(iter_pair, grid, u, r, w, p, s_field, q, z, invh2, gamma0,
                                        gamma1, delta, alpha1, alpha0, inv_n_global, reduce_opts);
  append_pipe_iteration_device<Grid, T>(iter_pair, grid, u, r, w, p, s_field, q, z, invh2, gamma1,
                                        gamma0, delta, alpha0, alpha1, inv_n_global, reduce_opts);
  iter_pair.compile();

  // True-residual probe, built once (kept out of the timed region).
  carbon::Skeleton norm(sys);
  norm.add(build_reduce_rTr<Grid, T>(grid, r, resid, "resid:=<r,r>", reduce_opts));
  norm.compile();

  if (world_rank == 0) {
    CARBON_LOG_INFO(
        "cg_poisson_unified[{}]: impl={} scalars={} overlap={} hp_halo={} max_iter={} "
        "warmup={} reps={} x {}",
        grid_tag, impl_name(opts.impl), opts.scalars, overlap_mode_name(opts.overlap),
        opts.hp_halo, opts.max_iter, opts.warmup, opts.reps, opts.iters_per_rep);
    if (opts.dump_dot) {
      log_skeleton_dag(grid_tag, "init", "cg_init", init);
      log_skeleton_dag(grid_tag, "pipelined iter_pair", "cg_pipe_pair", iter_pair);
    }
    if (!opts.dot_out_prefix.empty()) {
      export_skeleton_files(opts, init, "init");
      export_skeleton_files(opts, iter_pair, "iter_pair");
    }
  }

  init.run();
  init.wait();
  gamma0.sync(stream);
  stream.wait();
  const double gamma_init = static_cast<double>(gamma0.host_value());
  const double r0_norm = std::sqrt(std::max(0.0, gamma_init));
  const double abs_target = std::max(opts.tol_abs, opts.tol_rel * r0_norm);
  if (world_rank == 0) {
    CARBON_LOG_INFO("cg_poisson_unified[{}]: ||r_0|| = {:.6e}, target ||r|| = {:.6e}", grid_tag,
                    r0_norm, abs_target);
  }

  double gamma_h = gamma_init;
  size_t iter = 0;
  bool converged = (r0_norm <= abs_target);
  std::vector<double> iteration_ms;

  const auto sync_true_residual = [&]() {
    norm.run();
    norm.wait();
    resid.sync(stream);
    stream.wait();
    gamma_h = static_cast<double>(resid.host_value());
  };

  {
    const size_t pairs = opts.warmup / 2U;
    for (size_t i = 0; i < pairs && !converged; ++i) {
      iter_pair.run();
      iter += 2;
    }
    iter_pair.wait();
    if (iter > 0U) {
      sync_true_residual();
      converged = (std::sqrt(std::max(0.0, gamma_h)) <= abs_target);
    }
  }

  for (int64_t rep = 0; rep < opts.reps && !converged; ++rep) {
    CARBON_HALO_NVTX_PUSH("cg_rep");
    const auto t0 = std::chrono::steady_clock::now();
    const size_t pairs = opts.iters_per_rep / 2U;
    for (size_t i = 0; i < pairs; ++i) {
      iter_pair.run();
    }
    iter_pair.wait();
    const auto t1 = std::chrono::steady_clock::now();
    iter += opts.iters_per_rep;
    sync_true_residual();  // untimed bookkeeping
    const double per_iter = ms_between(t0, t1) / static_cast<double>(opts.iters_per_rep);
    for (size_t i = 0; i < opts.iters_per_rep; ++i) {
      iteration_ms.push_back(per_iter);
    }
    const double r_norm = std::sqrt(std::max(0.0, gamma_h));
    converged = (r_norm <= abs_target);
    if (world_rank == 0) {
      CARBON_LOG_INFO("cg_poisson_unified[{}]: rep {}/{}  ||r||={:.6e}  {:.3f} ms/iter",
                      grid_tag, rep + 1, opts.reps, r_norm, per_iter);
    }
    CARBON_HALO_NVTX_POP();
  }

  CgResults res;
  res.iterations = iter;
  res.converged = converged;
  res.r0_norm = r0_norm;
  res.final_r_norm = std::sqrt(std::max(0.0, gamma_h));
  res.iteration_ms = std::move(iteration_ms);

  if (!finish_run(opts, ctx, sys, grid_tag, res)) {
    return EXIT_FAILURE;
  }
  if (!maybe_write_vtk<Grid, T>(grid, sys, u, opts, grid_tag, world_rank)) {
    return EXIT_FAILURE;
  }
  return cg_exit_code(opts, ctx, grid_tag, res, abs_target);
}

// ---- Dispatch ---------------------------------------------------------------

template <typename Grid,
          typename T>
auto
run_solver(Grid& grid,
           carbon::System& sys,
           const Options& opts,
           std::string_view grid_tag,
           const RunContext& ctx) -> int {
  switch (opts.impl) {
    case Impl::Cg:
    case Impl::Single:
    case Impl::SingleFused:
      return run_cg_classic<Grid, T>(grid, sys, opts, grid_tag, ctx);
    case Impl::Chronopoulos:
      return run_cg_chronopoulos<Grid, T>(grid, sys, opts, grid_tag, ctx);
    case Impl::Pipelined:
      if constexpr (std::is_same_v<Grid, BlockGrid>) {
        // alpha travels through a Sum reduction of N copies of alpha / N; Block retains only the
        // sphere, so the reduced cell count is not nx*ny*nz.
        CARBON_LOG_ERROR("cg_poisson_unified: --impl pipelined is not supported on --grid block");
        return EXIT_FAILURE;
      } else {
        return run_cg_pipelined<Grid, T>(grid, sys, opts, grid_tag, ctx);
      }
  }
  return EXIT_FAILURE;
}

// fp32 is only instantiated where kAllowSingle is true (compile time: every Grid x T pair
// instantiates ~40 kernels).
template <typename Grid,
          bool kAllowSingle>
auto
run_grid(Grid& grid,
         carbon::System& sys,
         const Options& opts,
         std::string_view grid_tag,
         const RunContext& ctx) -> int {
  if (opts.precision == Precision::Single) {
    if constexpr (kAllowSingle) {
      return run_solver<Grid, float>(grid, sys, opts, grid_tag, ctx);
    } else {
      CARBON_LOG_ERROR(
          "cg_poisson_unified: --precision single is only instantiated for --grid dense, "
          "dense_distributed or disg_distributed (got {})",
          grid_tag);
      return EXIT_FAILURE;
    }
  }
  return run_solver<Grid, double>(grid, sys, opts, grid_tag, ctx);
}

}  // namespace

auto
main(int argc,
     char** argv) -> int {
  carbon::init();

  Options opts;
  if (!parse_cli(argc, argv, opts)) {
    return opts.show_help ? EXIT_SUCCESS : EXIT_FAILURE;
  }

#ifdef CARBON_HAVE_MPI_NCCL
  // Decomposition only matters for distributed (MPI + NCCL/RCCL/oneCCL) runs.
  // Without CARBON_HAVE_MPI_NCCL every run is single-rank, so --decomposition
  // is accepted but ignored and no validation is performed.
  const auto dec_opt = parse_decomposition_mode(opts.dec);
  if (!dec_opt) {
    CARBON_LOG_ERROR(
        "cg_poisson_unified: unknown --decomposition '{}' (expected slab|pencil|brick)", opts.dec);
    return EXIT_FAILURE;
  }
  const carbon::DecompositionMode dec_mode = *dec_opt;
#else
  const carbon::DecompositionMode dec_mode = carbon::DecompositionMode::Slab;
#endif

  // --impl pipelined reads device scalars that live on the root GPU only: one GPU per process.
  const auto make_local_gpus = [&]() -> std::vector<carbon::detail::Gpu> {
    std::vector<carbon::detail::Gpu> gpus = carbon::get_all_devices();
    if (opts.impl == Impl::Pipelined) {
      while (gpus.size() > 1U) {
        gpus.pop_back();
      }
    }
    return gpus;
  };

#ifdef CARBON_HAVE_MPI_NCCL
  auto distributed = std::make_shared<const carbon::Distributed>();
  const int world_size = distributed->world_size();
  const int world_rank = distributed->world_rank();
  carbon::System sys =
      (world_size > 1) ? carbon::System(distributed) : carbon::System(make_local_gpus());
  const bool is_distributed = (world_size > 1);
#else
  carbon::System sys(make_local_gpus());
  const int world_size = 1;
  const int world_rank = 0;
  const bool is_distributed = false;
#endif

  if (sys.gpu_group().size() == 0U) {
    CARBON_LOG_ERROR("cg_poisson_unified: no devices visible");
    return EXIT_FAILURE;
  }
  if (opts.impl == Impl::Pipelined && world_rank == 0 && carbon::get_all_devices().size() > 1U &&
      world_size == 1) {
    CARBON_LOG_INFO(
        "cg_poisson_unified: --impl pipelined uses 1 GPU (device scalars are root-GPU only); "
        "set CUDA_VISIBLE_DEVICES to pick a different one");
  }

  if (world_rank == 0) {
    CARBON_LOG_INFO(
        "cg_poisson_unified: impl={} precision={} grid={} nx={} ny={} nz={} max_iter={} "
        "tol_rel={:.1e} tol_abs={:.1e} bd_min={:+.3f} bd_max={:+.3f} backend={} gpus_local={} "
        "world_size={} distributed={} decomposition={}",
        impl_name(opts.impl), precision_name(opts.precision), opts.grid_kind, opts.nx, opts.ny,
        opts.nz, opts.max_iter, opts.tol_rel, opts.tol_abs, opts.bd_min, opts.bd_max,
#if CARBON_BACKEND_IS_SYCL
        "SYCL",
#else
        "CUDA",
#endif
        sys.gpu_group().size(), world_size, is_distributed,
        is_distributed ? decomposition_mode_name(dec_mode) : "n/a");
  }

  const carbon::int64_3d global{opts.nx, opts.ny, opts.nz};

  // Build the process grid for distributed DenseDistributed runs from --decomposition.
  // ProcessGrid::make performs a balanced prime-factorization of world_size
  // across the free axes of the mode (1 for slab, 2 for pencil, 3 for brick).
  // Single-GPU / single-rank runs keep the grid-less constructors and the
  // auto-inserted halo collapses to a no-op. The original Dense is Z-slab only
  // and splits z across ranks by itself, so it never takes a process grid.
  std::optional<carbon::ProcessGrid> pg;
  if (is_distributed &&
      (opts.grid_kind == "dense_distributed" || opts.grid_kind == "disg_distributed")) {
#ifdef CARBON_HAVE_MPI_NCCL
    pg.emplace(carbon::ProcessGrid::topology_aware(*distributed, dec_mode, carbon::RankMappingPolicy::MortonNodeTile));
#else
    pg.emplace(carbon::ProcessGrid::make(world_size, dec_mode));
#endif
    const carbon::int32_3d dims = pg->dims();
    if (world_rank == 0) {
      CARBON_LOG_INFO("cg_poisson_unified: process_grid={}x{}x{} (world_size={})", dims.x, dims.y,
                      dims.z, world_size);
    }
  }

  RunContext ctx;
  ctx.world_size = world_size;
  ctx.world_rank = world_rank;
  ctx.decomposition = is_distributed ? decomposition_mode_name(dec_mode) : "n/a";
  if (pg) {
    ctx.process_grid = pg->dims();
  }

  // 6-point face stencil -> halo_z = 1 .
  carbon::Stencil stencil(
      std::vector<carbon::int32_3d>{
          {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}},
      /*remove_center=*/true);

  try {
    if (opts.grid_kind == "dense") {
      if (is_distributed && dec_mode != carbon::DecompositionMode::Slab) {
        CARBON_LOG_ERROR(
            "cg_poisson_unified: --grid dense only supports --decomposition slab; use "
            "--grid dense_distributed for pencil/brick");
        return EXIT_FAILURE;
      }
      carbon::Dense dense(sys, global, stencil);
      return run_grid<carbon::Dense, /*kAllowSingle=*/true>(dense, sys, opts, "dense", ctx);
    }
    if (opts.grid_kind == "dense_distributed") {
      if (opts.halo_exchange != "staged" && opts.halo_exchange != "direct") {
        CARBON_LOG_ERROR(
            "cg_poisson_unified: unknown --halo-exchange '{}' (expected staged|direct)",
            opts.halo_exchange);
        return EXIT_FAILURE;
      }
      const carbon::HaloExchangeMode halo_exchange = opts.halo_exchange == "direct"
                                                         ? carbon::HaloExchangeMode::Direct
                                                         : carbon::HaloExchangeMode::Staged;
      std::optional<carbon::DenseDistributed> dense_distributed;
      if (pg) {
        dense_distributed.emplace(sys, global, *pg, stencil, carbon::BoundaryModeDistributed::Open,
                                  carbon::float32_3d{}, 1.0F, std::nullopt, halo_exchange);
      } else {
        dense_distributed.emplace(sys, global, stencil, carbon::BoundaryModeDistributed::Open,
                                  carbon::float32_3d{}, 1.0F, std::nullopt, halo_exchange);
      }
      return run_grid<carbon::DenseDistributed, /*kAllowSingle=*/true>(
          *dense_distributed, sys, opts, "dense_distributed", ctx);
    }
    if (opts.grid_kind == "disg") {
      std::optional<carbon::DenseDisg> disg;
      // if (pg) {
      //   disg.emplace(sys, global, /*halo_z=*/1, *pg);
      // } else {
      //   disg.emplace(sys, global, /*halo_z=*/1);
      // }
      disg.emplace(sys, global, /*halo_z=*/1);

      return run_grid<carbon::DenseDisg, /*kAllowSingle=*/false>(*disg, sys, opts, "disg", ctx);
    }
    if (opts.grid_kind == "block") {
      const int64_t nmax = std::max({opts.nx, opts.ny, opts.nz});
      const auto predicate = [nmax](const carbon::int64_3d& gc) -> bool {
        return sphere_predicate(nmax, gc);
      };
      std::optional<BlockGrid> block;
      // if (pg) {
      //   block.emplace(sys, global, predicate, "cg_poisson_unified_block", *pg);
      // } else {
      //   block.emplace(sys, global, predicate, "cg_poisson_unified_block");
      // }
      block.emplace(sys, global, predicate, "cg_poisson_unified_block");

      return run_grid<BlockGrid, /*kAllowSingle=*/false>(*block, sys, opts, "block", ctx);
    }
    if (opts.grid_kind == "disg_distributed") {
      std::optional<carbon::DenseDisgDistributed> disg_distributed;
      if (pg) {
        // (System, int64_3d, ProcessGrid, Stencil)
        disg_distributed.emplace(sys, global, *pg, stencil);
      } else {
        // (System, int64_3d, Stencil)
        disg_distributed.emplace(sys, global, stencil);
      }
      return run_grid<carbon::DenseDisgDistributed, /*kAllowSingle=*/true>(
          *disg_distributed, sys, opts, "disg_distributed", ctx);
    }
    CARBON_LOG_ERROR(
        "cg_poisson_unified: unknown --grid '{}' (expected "
        "dense|dense_distributed|disg|block|disg_distributed)",
        opts.grid_kind);
    return EXIT_FAILURE;
  } catch (const std::exception& e) {
    CARBON_LOG_ERROR("cg_poisson_unified: failed: {}", e.what());
    return EXIT_FAILURE;
  }
}