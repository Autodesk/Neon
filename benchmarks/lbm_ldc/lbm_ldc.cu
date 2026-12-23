// Carbon LBM lid-driven cavity benchmark — port of
// Neon/benchmarks/lbm-lid-driven-cavity-flow on top of carbon::Skeleton.
//
// Models a unit-cube cavity with bounce-back walls on the -x/+x, -y/+y, -z
// faces and a moving lid (u = (ulb, 0, 0)) on the +y face. Each iteration
// is wrapped in a 1-kernel carbon::Skeleton (the halo on the input
// population is auto-inserted by Skeleton::compile because the iteration
// kernel calls loader.read_stencil(fIn)). Two skeletons (one per
// ping-pong direction) are precompiled before the timing loop so the hot
// loop is a tight `sk.run(); sk.wait();` pair with no allocation /
// no recompilation.
//
// Lattice + collision are runtime-selectable via CLI:
//   --lattice {q19,q27}   : D3Q19 (default) or D3Q27.
//   --collision {bgk,kbc} : BGK SRT (default) or KBC entropic stabilisation
//                           (Karlin-Bösch-Chikatamarla, 2014). KBC requires
//                           D3Q27 — the moment matrix and shear-decomposition
//                           table needed by the entropic step are only
//                           defined for the full 27-velocity lattice.
//   --precision {fp32,fp64}: float (default) or double populations and
//                           collision arithmetic.
//   --grid {dense,disg,dense_distributed,disg_distributed} and
//   --decomposition {slab,pencil,brick}: grid family and, for the two
//                           distributed grids, the ProcessGrid split.
//
// Headline metric is MLUPS — Million Lattice Updates Per Second — computed
// over the post-warmup iterations only:
//
//     MLUPS = (N^3 * iters_timed) / (1e6 * elapsed_seconds)
//
// CLI (clipp; same one-shot man page as examples/cg_poisson_unified.cu).

#include "src/cell_type.h"
#include "src/d3q19.h"
#include "src/d3q27.h"
#include "src/lbm_kernels.h"

#include <carbon/carbon.h>
#include <carbon/cuda_annotation.h>
#include <carbon/dense.h>
#include <carbon/dense_disg.h>
#include <carbon/dense_disg_distributed.h>
#include <carbon/dense_distributed.h>
// CARBON_BACKEND_NAME is "cuda" or "sycl" depending on which backend the
// library was configured with. Stamped into the JSON report's system block
// so a sweep that drives both backends from the same scripts/ directory
// can colour-code them without resorting to filename heuristics.
#include <carbon/detail/backend/select.h>
#ifdef CARBON_HAVE_MPI_NCCL
#include <carbon/distributed.h>
#endif
#include <carbon/integer3d.h>
#include <carbon/io.h>
#include <carbon/kernel.h>
#include <carbon/logging.h>
#include <carbon/memory_side.h>
#include <carbon/process_grid.h>
#include <carbon/reduce.h>
#include <carbon/skeleton.h>
#include <carbon/stencil.h>

#include <clipp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define LBM_NVTX_PUSH(name) ::nvtxRangePushA(name)
#define LBM_NVTX_POP() ::nvtxRangePop()
#elif __has_include(<nvToolsExt.h>)
#include <nvToolsExt.h>
#define LBM_NVTX_PUSH(name) ::nvtxRangePushA(name)
#define LBM_NVTX_POP() ::nvtxRangePop()
#else
#define LBM_NVTX_PUSH(name) ((void)0)
#define LBM_NVTX_POP() ((void)0)
#endif

namespace {

using carbon::bench::lbm::BgkCollision;
using carbon::bench::lbm::Classification;
using carbon::bench::lbm::D3Q19;
using carbon::bench::lbm::D3Q27;
using carbon::bench::lbm::encode_cell;
using carbon::bench::lbm::KbcCollision;
using carbon::bench::lbm::LbmParameters;
using carbon::bench::lbm::make_compute_wall_mask_kernel;
using carbon::bench::lbm::make_iteration_kernel;
using carbon::bench::lbm::make_iteration_kernel_d3q19_bgk_fast;
using carbon::bench::lbm::make_macroscopic_kernel;

struct Options {
  // Cubic-domain shorthand
  int64_t n = 128;

  // Explicit global dimensions
  int64_t nx = 0;
  int64_t ny = 0;
  int64_t nz = 0;

  // Track which CLI arguments were explicitly supplied
  bool n_set = false;
  bool nx_set = false;
  bool ny_set = false;
  bool nz_set = false;

  int64_t iters = 1000;
  int64_t warmup = 100;
  int64_t reps = 1;
  double re = 100.0;
  double ulb = 0.05;
  bool ulb_set = false;
  int64_t report_every = 100;
  bool no_warmup_skip = false;
  std::string lattice = "q19";
  std::string collision = "bgk";
  // Floating-point type of the populations and of the collision arithmetic:
  // "fp32" (float, default) or "fp64" (double, 2x the memory and traffic).
  std::string precision = "fp32";
  // Grid family the benchmark runs on. "dense" is carbon::Dense (aggregated
  // Cartesian z-slabs); "disg" is carbon::DenseDisg (the disaggregated,
  // five-region-per-slab lattice-Boltzmann layout); "dense_distributed" is
  // carbon::DenseDistributed, which honours --decomposition and exchanges
  // halos along all decomposed axes; "disg_distributed" is
  // carbon::DenseDisgDistributed (disaggregated layout on a ProcessGrid;
  // slab, pencil and brick). All run the identical hot kernel — the only
  // differences are the per-slab storage layout and the auto-inserted halo
  // family (Halo / HaloDisg / HaloDistributed / HaloDisgDistributed).
  std::string grid = "dense";
  std::string decomposition = "slab";
  std::string report_path = "";
  std::string label = "";
  std::string vtk_path = "";
  // Skeleton OCC mode applied to both ping-pong skeletons. "none" (default,
  // single-stream Standard launch) keeps the existing baseline behaviour;
  // "standard" enables the carbon::Skeleton OCC rewrite that splits the
  // stencil node into Internal + Boundary halves and overlaps the halo with
  // the Internal launch on a second stream — the default-OFF state of
  // OverlapMode is the dominant reason multi-GPU regresses below 1-GPU on
  // PCIe-only hosts (the halo serialises behind every iteration).
  // "extended" / "twoway-extended" are the more aggressive OCC modes; in
  // the LBM iteration there is only one stencil node so they degenerate to
  // "standard" but are exposed here for symmetry with carbon::OverlapMode.
  std::string overlap = "none";
  // Create the OCC halo stream with the greatest driver priority
  // (carbon::Skeleton::Options::halo_stream_priority = High). The halo's gather /
  // NCCL / scatter kernels and the Boundary half inherit it, so they get SMs ahead of
  // the Internal half's pending blocks. Only meaningful with --overlap != none.
  bool hp_halo = false;
  // carbon::HaloExchangeMode for --grid dense_distributed: "staged" (default, X -> Y -> Z passes)
  // or "direct" (Pencil only: one gather / NCCL group / scatter with diagonal peers).
  std::string halo_exchange = "staged";
  // Opt-in padded storage layout for --grid dense_distributed (LayoutOptions::pad_rows).
  // bool pad_rows = false;
  // int64_t row_alignment = 32;
  // int64_t component_alignment = 64;

  std::string export_dot_path = "";
  std::string export_dot_png_path = "";
  // CSV of every rank's cross-rank halo messages of one sk_ab iteration, read from the
  // compiled skeleton.
  std::string export_transfers_path = "";
  // Stop after compiling the skeletons and writing the exports; no solver iterations.
  bool compile_only = false;
  // Opt in to carbon::Skeleton CUDA-graph capture + replay of each ping-pong
  // skeleton. Engaged only for single-GPU / single-stream schedules (the
  // OverlapMode::None single-GPU case); a no-op fallback otherwise.
  bool cuda_graph = false;
  // After the timed loop, Sum-reduce the final population field and print
  // CHECKSUM=<total mass> and MOMENTUM_X=<total x-momentum>. Both are invariant
  // across grid families and decompositions when the streaming/collision is
  // numerically identical (same hot kernel; only the storage layout + halo
  // family differ). Mass is close to conserved by construction, so a broken
  // halo can leave it unchanged; the lid-driven x-momentum is not.
  bool checksum = false;
  bool show_help = false;
  /** Limit to first N visible CUDA devices (-1 = all visible). Same as jacobi_nvidia -gpus. */
  int n_gpus = -1;
};

[[nodiscard]] auto
build_cli(Options& opts) -> clipp::group {
  using clipp::integer;
  using clipp::number;
  using clipp::option;
  using clipp::value;
  return clipp::group(
      (option("-h", "--help").set(opts.show_help) % "Show this help message and exit"),
      (option("--n") & integer("n", opts.n).set(opts.n_set)) %
          "Cubic domain: nx = ny = nz = n (default 128)",
      (option("--nx") & integer("nx", opts.nx).set(opts.nx_set)) % "Global domain size along x",
      (option("--ny") & integer("ny", opts.ny).set(opts.ny_set)) % "Global domain size along y",
      (option("--nz") & integer("nz", opts.nz).set(opts.nz_set)) % "Global domain size along z",
      (option("--iters") & integer("iters", opts.iters)) %
          "Total iterations including warmup (default 1000)",
      (option("--warmup") & integer("warmup", opts.warmup)) %
          "Warmup iterations excluded from timing (default 100)",
      (option("--reps") & integer("reps", opts.reps)) %
          "Split the timed iterations into N equal repetitions, each closed by a GPU drain "
          "and (under MPI) a barrier, and report per-repetition MLUPS plus "
          "mean/min/max/stddev (default 1). Timed iterations must divide by N.",
      (option("--re") & number("re", opts.re)) % "Reynolds number (default 1e2)",
      (option("--ulb") & number("ulb", opts.ulb).set(opts.ulb_set)) %
          "Override lid velocity in lattice units (default 0.05)",
      (option("--lattice") & value("q19|q27", opts.lattice)) %
          "Lattice stencil: q19 (D3Q19, default) or q27 (D3Q27)",
      (option("--collision") & value("bgk|kbc", opts.collision)) %
          "Collision model: bgk (default) or kbc (entropic; D3Q27 only)",
      (option("--precision") & value("fp32|fp64", opts.precision)) %
          "Population / arithmetic precision: fp32 (float, default) or fp64 (double)",
      (option("--grid") & value("dense|disg|dense_distributed|disg_distributed", opts.grid)) %
          "Grid family: dense (carbon::Dense, default), disg (carbon::DenseDisg, "
          "the disaggregated five-region LBM layout), dense_distributed "
          "(carbon::DenseDistributed, honours --decomposition), or disg_distributed "
          "(carbon::DenseDisgDistributed, disaggregated + ProcessGrid). "
          "Same hot kernel on all.",
      (option("--decomposition") & value("slab|pencil|brick", opts.decomposition)) %
          "Process decomposition for --grid dense_distributed|disg_distributed "
          "(default: slab). slab splits z; pencil splits y and z; brick splits all three "
          "axes. Auto-factorized across ranks; ignored for dense/disg, which are slab-only.",
      (option("-gpus", "--gpus") & integer("n", opts.n_gpus)) %
          "Use the first N visible CUDA devices (-1 = all visible; default -1). "
          "Combine with CUDA_VISIBLE_DEVICES to pick physical GPUs.",
      (option("--report-every") & integer("n", opts.report_every)) %
          "Log progress every N iterations (default 100; 0 silences)",
      (option("--report") & value("path", opts.report_path)) %
          "Write a structured JSON report to PATH on success "
          "(consumed by scripts/lbm-sweep-run.sh and the plotters)",
      (option("--label") & value("string", opts.label)) %
          "Free-form label written into the JSON report under config.label "
          "(useful for tagging sweeps)",
      (option("--vtk-out") & value("path", opts.vtk_path)) %
          "After the timed loop, run the macroscopic kernel and dump rho + u "
          "as a VTK legacy STRUCTURED_POINTS file at PATH (carbon::io::write_vtk; "
          "appends .rankN under MPI). Off by default — adds ~one kernel + a "
          "GPU->host copy of size cells*16B.",
      (option("--overlap") & value("none|standard|extended|twoway-extended", opts.overlap)) %
          "Skeleton OCC mode (default 'none'). 'standard' splits the stencil "
          "node into Internal + Boundary so the halo overlaps with Internal on "
          "a second stream — improves multi-GPU significantly on PCIe-only "
          "hosts where halo otherwise blocks compute.",
      option("--hp-halo").set(opts.hp_halo) %
          "Create the OCC halo stream with the highest driver priority (Skeleton "
          "Options::halo_stream_priority = High) so the halo gather / NCCL / scatter and "
          "Boundary kernels get SMs before Internal's pending blocks. Only meaningful with "
          "--overlap != none.",
      (option("--halo-exchange") & value("staged|direct", opts.halo_exchange)) %
          "Halo exchange of --grid dense_distributed (default 'staged'). 'direct' exchanges "
          "faces and YZ edges with all eight neighbours in one packed pass on pencil spans; "
          "other decompositions keep the staged passes.",
      // option("--pad-rows").set(opts.pad_rows) %
      //     "Pad DenseDistributed rows to 32 elements and component planes to 64 elements "
      //     "(128 B / 256 B for fp32) for better coalescing. Requires --grid dense_distributed.",
      // (option("--row-alignment") & integer("n", opts.row_alignment)) %
      //     "Row alignment in elements for --pad-rows (default 32). Only takes effect with "
      //     "--pad-rows; e.g. 8 gives y_stride=520 on Q19 brick, 1024 gives y_stride=1024. "
      //     "Requires --grid dense_distributed.",
      // (option("--component-alignment") & integer("n", opts.component_alignment)) %
      //     "Component-plane alignment in elements for --pad-rows (default 64). Must be a "
      //     "multiple of --row-alignment. Only takes effect with --pad-rows. "
      //     "Requires --grid dense_distributed.",
      (option("--export-dot") & value("path", opts.export_dot_path)) %
          "Write the compiled Skeleton launch-matrix schedule (GraphViz .dot) for "
          "the AB ping-pong skeleton to PATH after compile.",
      (option("--export-dot-png") & value("path", opts.export_dot_png_path)) %
          "Render the launch-matrix schedule to PNG via GraphViz (requires dot on "
          "PATH). Also writes a sibling .dot file.",
      (option("--export-transfers") & value("path", opts.export_transfers_path)) %
          "Write the cross-rank halo messages of one skeleton iteration as CSV to PATH, read "
          "from the compiled skeleton (nothing is launched): one row per rank x message with "
          "its launch, NCCL group, direction, peer rank and bytes. Rank 0 also logs the "
          "rank x message matrix. Needs an mpiexec launch for cross-rank traffic. Plot with "
          "scripts/plotting/plot_transfers.py.",
      option("--compile-only").set(opts.compile_only) %
          "Exit after compiling the skeletons and writing the --export-* files, without "
          "running the solver loop.",
      option("--cuda-graph").set(opts.cuda_graph) %
          "Capture + replay each ping-pong skeleton as a CUDA graph (single-GPU / "
          "single-stream only; transparently falls back to eager launch otherwise). "
          "Collapses per-iteration host launch overhead.",
      option("--checksum").set(opts.checksum) %
          "After the loop, Sum-reduce the final population field and print "
          "CHECKSUM=<total mass> and MOMENTUM_X=<total x-momentum>. Grid-family and "
          "decomposition invariant — used to verify that all grids match numerically.",
      option("--no-warmup-skip").set(opts.no_warmup_skip) %
          "Include warmup iterations in the timing window (debug aid)");
}

[[nodiscard]] auto
parse_cli(int argc,
          char** argv,
          Options& opts) -> bool {
  auto cli = build_cli(opts);
  if (!clipp::parse(argc, argv, cli) || opts.show_help) {
    auto fmt = clipp::doc_formatting{}.doc_column(31);
    std::cout << clipp::make_man_page(cli, argv[0], fmt) << '\n';
    return opts.show_help;
  }
  const bool explicit_dims = opts.nx_set || opts.ny_set || opts.nz_set;

  // Do not allow mixing --n with --nx/--ny/--nz.
  if (opts.n_set && explicit_dims) {
    std::cerr << "lbm_ldc: --n cannot be combined with --nx, --ny, or --nz\n";
    return false;
  }

  if (explicit_dims) {
    if (!opts.nx_set || !opts.ny_set || !opts.nz_set) {
      std::cerr << "lbm_ldc: --nx, --ny, and --nz must be specified together\n";
      return false;
    }
  } else {
    // Default or explicitly requested cubic domain.
    opts.nx = opts.n;
    opts.ny = opts.n;
    opts.nz = opts.n;
  }

  // Validate dimensions.
  if (opts.nx < 4 || opts.ny < 4 || opts.nz < 4) {
    std::cerr << "lbm_ldc: nx, ny, nz must all be >= 4 (got " << opts.nx << "x" << opts.ny << "x"
              << opts.nz << ")\n";
    return false;
  }

  if (opts.iters <= 0) {
    std::cerr << "lbm_ldc: --iters must be > 0 (got " << opts.iters << ")\n";
    return false;
  }
  if (opts.warmup < 0 || opts.warmup >= opts.iters) {
    std::cerr << "lbm_ldc: --warmup must be in [0, iters) (got " << opts.warmup
              << " for iters=" << opts.iters << ")\n";
    return false;
  }
  const int64_t timed_iters = opts.no_warmup_skip ? opts.iters : opts.iters - opts.warmup;
  if (opts.reps < 1 || timed_iters % opts.reps != 0) {
    std::cerr << "lbm_ldc: --reps must be >= 1 and divide the " << timed_iters
              << " timed iterations (got " << opts.reps << ")\n";
    return false;
  }
  if (opts.lattice != "q19" && opts.lattice != "q27") {
    std::cerr << "lbm_ldc: --lattice must be q19 or q27 (got '" << opts.lattice << "')\n";
    return false;
  }
  if (opts.collision != "bgk" && opts.collision != "kbc") {
    std::cerr << "lbm_ldc: --collision must be bgk or kbc (got '" << opts.collision << "')\n";
    return false;
  }
  if (opts.precision != "fp32" && opts.precision != "fp64") {
    std::cerr << "lbm_ldc: --precision must be fp32 or fp64 (got '" << opts.precision << "')\n";
    return false;
  }
  if (opts.collision == "kbc" && opts.lattice != "q27") {
    std::cerr << "lbm_ldc: --collision kbc requires --lattice q27 "
                 "(KBC's moment basis is defined for D3Q27 only)\n";
    return false;
  }
  if (opts.grid != "dense" && opts.grid != "disg" && opts.grid != "dense_distributed" &&
      opts.grid != "disg_distributed") {
    std::cerr << "lbm_ldc: --grid must be dense, disg, dense_distributed, or "
                 "disg_distributed (got '"
              << opts.grid << "')\n";
    return false;
  }
  if (opts.decomposition != "slab" && opts.decomposition != "pencil" &&
      opts.decomposition != "brick") {
    std::cerr << "lbm_ldc: --decomposition must be slab, pencil, or brick (got '"
              << opts.decomposition << "')\n";
    return false;
  }
  if (opts.grid != "dense_distributed" && opts.grid != "disg_distributed" &&
      opts.decomposition != "slab") {
    std::cerr << "lbm_ldc: --decomposition " << opts.decomposition
              << " requires --grid dense_distributed or disg_distributed "
                 "(dense/disg are slab-only)\n";
    return false;
  }
  if (opts.overlap != "none" && opts.overlap != "standard" && opts.overlap != "extended" &&
      opts.overlap != "twoway-extended") {
    std::cerr << "lbm_ldc: --overlap must be one of "
                 "{none, standard, extended, twoway-extended} (got '"
              << opts.overlap << "')\n";
    return false;
  }
  if (opts.halo_exchange != "staged" && opts.halo_exchange != "direct") {
    std::cerr << "lbm_ldc: --halo-exchange must be staged or direct (got '" << opts.halo_exchange
              << "')\n";
    return false;
  }
  // if (opts.pad_rows) {
  //   if (opts.row_alignment <= 0) {
  //     std::cerr << "lbm_ldc: --row-alignment must be > 0 (got " << opts.row_alignment << ")\n";
  //     return false;
  //   }
  //   if (opts.component_alignment <= 0) {
  //     std::cerr << "lbm_ldc: --component-alignment must be > 0 (got "
  //               << opts.component_alignment << ")\n";
  //     return false;
  //   }
  //   if (opts.component_alignment % opts.row_alignment != 0) {
  //     std::cerr << "lbm_ldc: --component-alignment (" << opts.component_alignment
  //               << ") must be a multiple of --row-alignment (" << opts.row_alignment << ")\n";
  //     return false;
  //   }
  // }

  return true;
}

[[nodiscard]] auto
overlap_mode_from_string(std::string_view s) -> carbon::OverlapMode {
  if (s == "standard") {
    return carbon::OverlapMode::Standard;
  }
  if (s == "extended") {
    return carbon::OverlapMode::Extended;
  }
  if (s == "twoway-extended") {
    return carbon::OverlapMode::TwoWayExtended;
  }
  return carbon::OverlapMode::None;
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
decomposition_mode_name(carbon::DecompositionMode m) -> const char* {
  switch (m) {
    case carbon::DecompositionMode::Slab:
      return "slab";
    case carbon::DecompositionMode::Pencil:
      return "pencil";
    case carbon::DecompositionMode::Brick:
      return "brick";
    case carbon::DecompositionMode::Custom:
      return "custom";
  }
  return "?";
}

// Tiny RFC-3339 / ISO-8601 timestamp helper used in the JSON report.
[[nodiscard]] auto
utc_timestamp_now() -> std::string {
  const std::time_t now = std::time(nullptr);
  std::tm tm_utc{};
#if defined(_WIN32)
  gmtime_s(&tm_utc, &now);
#else
  gmtime_r(&now, &tm_utc);
#endif
  std::ostringstream oss;
  oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
  return oss.str();
}

// Minimal JSON string escape (handles ", \, control chars). Hand-rolled
// because a full rapidjson dependency would be overkill for the ~12 fields
// we emit. Keep this function private to the TU.
[[nodiscard]] auto
json_escape(const std::string& s) -> std::string {
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

// helper, anywhere after struct Options
[[nodiscard]] auto
domain_string(const Options& opts) -> std::string {
  if (opts.nx == opts.ny && opts.ny == opts.nz) {
    return std::to_string(opts.nx);  // unchanged output for cubes
  }
  return std::to_string(opts.nx) + "x" + std::to_string(opts.ny) + "x" + std::to_string(opts.nz);
}

// Equilibrium population for component q at zero velocity and rho = 1: w_q.
// The lid layer also seeds populations with the bounce-back lid-momentum
// correction (-6 * w_q * ulb * (c_q . ulid)) so the very first iteration
// sees a reasonable approximation of the steady state instead of having to
// spin up from rest. Templated on Lattice so the same init logic feeds
// either D3Q19 or D3Q27.
template <typename Lattice,
          typename Real>
[[nodiscard]] auto
init_population_value(const carbon::int64_3d& gc,
                      const carbon::int64_3d& global,
                      int q,
                      double ulb) -> Real {
  const Real w = Lattice::template w<Real>(q);
  const bool on_boundary = (gc.x == 0 || gc.x == global.x - 1 || gc.y == 0 ||
                            gc.y == global.y - 1 || gc.z == 0 || gc.z == global.z - 1);
  if (!on_boundary) {
    return w;
  }
  if (gc.y == global.y - 1) {
    // Moving lid. Mirrors Neon's init: -6 * w_q * ulb * (c_q . ulid),
    // where ulid = (1, 0, 0). c_q.x carries the sign.
    const auto cq = Lattice::c(q);
    const Real dot = static_cast<Real>(cq.x) * 1.0F;
    return static_cast<Real>(-6.0F * w * static_cast<Real>(ulb) * dot);
  }
  return Real(0);
}

[[nodiscard]] auto
init_cell_value(const carbon::int64_3d& gc,
                const carbon::int64_3d& global) -> int32_t {
  const bool on_boundary = (gc.x == 0 || gc.x == global.x - 1 || gc.y == 0 ||
                            gc.y == global.y - 1 || gc.z == 0 || gc.z == global.z - 1);
  if (!on_boundary) {
    return encode_cell(Classification::Bulk);
  }
  if (gc.y == global.y - 1) {
    return encode_cell(Classification::MovingWall);
  }
  return encode_cell(Classification::BounceBack);
}

// Build the carbon::Stencil for a given lattice — radius-1 stencil
// covering every non-center direction. Used to seed Span::halo_z so multi-
// GPU runs allocate the right z-halo on each slab. Both D3Q19 and D3Q27 have
// |c_q|_inf == 1 so radius is 1 either way; what changes is the count
// (18 for D3Q19, 26 for D3Q27).
template <typename Lattice>
[[nodiscard]] auto
make_lbm_stencil() -> carbon::Stencil {
  std::vector<carbon::int32_3d> stencil_points;
  stencil_points.reserve(Lattice::Q - 1);
  for (int q = 0; q < Lattice::Q; ++q) {
    if (q == Lattice::kCenter) {
      continue;
    }
    const auto cq = Lattice::c(q);
    stencil_points.push_back({cq.x, cq.y, cq.z});
  }
  return carbon::Stencil(stencil_points, /*remove_center=*/true);
}

// One-shot benchmark body, instantiated once per (lattice, collision) pair
// from main(). The dispatch is: parse opts, switch on the (lattice,
// collision) combo, instantiate this template, run it, return its exit
// code. This keeps all the instantiation cost on configurations the user
// actually exercises (the dispatch only calls one of the three
// instantiations for a given run).
[[nodiscard]] auto
make_single_process_system(int n_gpus_limit) -> carbon::System {
  std::vector<carbon::detail::Gpu> devices = carbon::get_all_devices();
  if (devices.empty()) {
    carbon::log::throw_with_log<std::runtime_error>("lbm_ldc: no CUDA devices visible");
  }
  if (n_gpus_limit > 0 && static_cast<size_t>(n_gpus_limit) < devices.size()) {
    devices.erase(devices.begin() + static_cast<std::ptrdiff_t>(n_gpus_limit), devices.end());
  }
  if (n_gpus_limit > 0 && static_cast<size_t>(n_gpus_limit) > devices.size()) {
    CARBON_LOG_WARN(
        "lbm_ldc: --gpus {} requested but only {} CUDA device(s) visible "
        "(check CUDA_VISIBLE_DEVICES)",
        n_gpus_limit, devices.size());
  }
  return carbon::System(std::move(devices));
}

template <typename Grid,
          typename Lattice,
          typename Collision,
          typename Real>
[[nodiscard]] auto
run_benchmark(const Options& opts,
              const std::string& lattice_name,
              const std::string& collision_name,
              carbon::DecompositionMode dec_mode) -> int {
  static_assert(std::is_same_v<Grid, carbon::Dense> || std::is_same_v<Grid, carbon::DenseDisg> ||
                    std::is_same_v<Grid, carbon::DenseDistributed> ||
                    std::is_same_v<Grid, carbon::DenseDisgDistributed>,
                "LBM benchmark supports carbon::Dense, carbon::DenseDisg, "
                "carbon::DenseDistributed, and carbon::DenseDisgDistributed only.");
#ifdef CARBON_HAVE_MPI_NCCL
  // Auto-detect MPI launches: the `Distributed` ctor invokes `MPI_Init` (a
  // no-op when already initialised) and bootstraps an `ncclComm_t` over every
  // visible rank. Under a single-process launch (no `mpiexec` wrapping)
  // `world_size() == 1` and we fall through to the local-`get_all_devices()`
  // path so the existing single-host behaviour is byte-for-byte preserved.
  // Under `mpiexec -n R` the constructor binds rank `r` to its local GPU via
  // `pin_local_device` and `System(distributed)` carries `gpu_group.size() ==
  // 1` (carbon's strict one-rank-per-GPU model).
  auto distributed = std::make_shared<const carbon::Distributed>();
  const bool use_mpi = distributed->world_size() > 1;
  carbon::System sys =
      use_mpi ? carbon::System(distributed) : make_single_process_system(opts.n_gpus);
  const int world_rank = use_mpi ? distributed->world_rank() : 0;
  const int world_size = use_mpi ? distributed->world_size() : 1;
#else
  carbon::System sys = make_single_process_system(opts.n_gpus);
  const bool use_mpi = false;
  const int world_rank = 0;
  const int world_size = 1;
#endif
  const size_t n_gpus = sys.gpu_group().size();
  const int local_gpu_count = static_cast<int>(n_gpus);
  const int total_gpu_count = use_mpi ? world_size : local_gpu_count;

  const carbon::Stencil stencil = make_lbm_stencil<Lattice>();
  const carbon::int64_3d global{opts.nx, opts.ny, opts.nz};

  std::optional<carbon::ProcessGrid> pg;
  if constexpr (std::is_same_v<Grid, carbon::DenseDistributed> ||
                std::is_same_v<Grid, carbon::DenseDisgDistributed>) {
    const int grid_world = use_mpi ? world_size : local_gpu_count;
#ifdef CARBON_HAVE_MPI_NCCL
    if (use_mpi) {
      pg.emplace(carbon::ProcessGrid::topology_aware(*distributed, dec_mode,
                                                     carbon::RankMappingPolicy::MortonNodeTile));
    } else
#endif
    {
      pg.emplace(carbon::ProcessGrid::make(grid_world, dec_mode));
    }
    if (world_rank == 0) {
      const carbon::int32_3d dims = pg->dims();
      CARBON_LOG_INFO("lbm_ldc: process_grid={}x{}x{} (world_size={})", dims.x, dims.y, dims.z,
                      grid_world);
    }
  }

  // Construct the selected grid family. Dense/DenseDisg give a radius-1 z-halo
  // (D3Q19 / D3Q27 have |c|_inf == 1); DenseDistributed / DenseDisgDistributed
  // derive per-axis halos from the same stencil and honour the requested
  // decomposition. Only one branch is instantiated per Grid, so the IIFE's
  // return type is the concrete grid type for this instantiation.
  Grid grid = [&]() -> Grid {
    if constexpr (std::is_same_v<Grid, carbon::Dense>) {
      return carbon::Dense(sys, global, stencil);
    } else if constexpr (std::is_same_v<Grid, carbon::DenseDisg>) {
      return carbon::DenseDisg(sys, global, /*halo_z=*/1);
    } else if constexpr (std::is_same_v<Grid, carbon::DenseDisgDistributed>) {
      return carbon::DenseDisgDistributed(sys, global, *pg, stencil);
    } else {
      const carbon::HaloExchangeMode halo_exchange = opts.halo_exchange == "direct"
                                                         ? carbon::HaloExchangeMode::Direct
                                                         : carbon::HaloExchangeMode::Staged;
      
                                                         const carbon::DenseDistributed::LayoutOptions layout{};

      // const carbon::DenseDistributed::LayoutOptions layout{
      //     opts.pad_rows, opts.row_alignment, opts.component_alignment};

      return carbon::DenseDistributed(sys, global, *pg, stencil,
                                      carbon::BoundaryModeDistributed::Open, carbon::float32_3d{},
                                      1.0F, std::nullopt, halo_exchange, layout);
    }
  }();

  const double ulb = opts.ulb;
  // Re = u_lb * L / nu_lb  =>  nu_lb = u_lb * L / Re. omega is the BGK
  // (or KBC, beta = omega/2) relaxation timescale tied to nu via
  // nu = (1/omega - 1/2) / 3.
  // const double nu_lb = ulb * static_cast<double>(opts.n - 1) / opts.re;

  const double characteristic_length = static_cast<double>(opts.ny - 1);
  const double nu_lb = ulb * characteristic_length / opts.re;

  const double omega = 1.0 / (3.0 * nu_lb + 0.5);
  const LbmParameters<Real> params{static_cast<Real>(ulb), static_cast<Real>(omega)};

  if (world_rank == 0) {
    // CARBON_LOG_INFO(
    //     "lbm_ldc: lattice={} collision={} precision={} grid={} N={} iters={} "
    //     "warmup={} Re={:.3g} ulb={:.4g} omega={:.4g} GPUs={} local_gpus={} ranks={} "
    //     "decomposition={} Q={} halo_exchange={} pad_rows={}",
    //     lattice_name, collision_name, opts.precision, opts.grid, domain_string(opts), opts.iters,
    //     opts.warmup, opts.re, ulb, omega, total_gpu_count, local_gpu_count, world_size,
    //     decomposition_mode_name(dec_mode), Lattice::Q, opts.halo_exchange, opts.pad_rows);
    CARBON_LOG_INFO(
        "lbm_ldc: lattice={} collision={} precision={} grid={} N={} iters={} "
        "warmup={} Re={:.3g} ulb={:.4g} omega={:.4g} GPUs={} local_gpus={} ranks={} "
        "decomposition={} Q={} halo_exchange={} ",
        lattice_name, collision_name, opts.precision, opts.grid, domain_string(opts), opts.iters,
        opts.warmup, opts.re, ulb, omega, total_gpu_count, local_gpu_count, world_size,
        decomposition_mode_name(dec_mode), Lattice::Q, opts.halo_exchange);

  }

  // Two ping-pong populations + a cell-type field. HostDevice so we can
  // seed them from the CPU via fill_owned_host then upload once.
  auto pop_a = grid.template newField<Real, Lattice::Q>(carbon::MemorySide::HostDevice, "pop_a");
  auto pop_b = grid.template newField<Real, Lattice::Q>(carbon::MemorySide::HostDevice, "pop_b");
  auto cells = grid.template newField<int32_t, 1>(carbon::MemorySide::HostDevice, "cells");
  auto cells_scratch =
      grid.template newField<int32_t, 1>(carbon::MemorySide::HostDevice, "cells_scratch");

  auto pop_filler = [&global, ulb](carbon::int64_3d gc, int q) -> Real {
    return init_population_value<Lattice, Real>(gc, global, q, ulb);
  };
  pop_a.fill_owned_host(pop_filler);
  pop_b.fill_owned_host(pop_filler);
  cells.fill_owned_host([&global](carbon::int64_3d gc, int /*c*/) {
    return init_cell_value(gc, global);
  });
  cells_scratch.fill_owned_host([&global](carbon::int64_3d gc, int /*c*/) {
    return init_cell_value(gc, global);
  });

  carbon::Stream upload_stream = sys.stream();
  try {
    carbon::Transfer<Real>(sys, pop_a.cpu_buffers(), pop_a.gpu_buffers())(upload_stream);
    carbon::Transfer<Real>(sys, pop_b.cpu_buffers(), pop_b.gpu_buffers())(upload_stream);
    carbon::Transfer<int32_t>(sys, cells.cpu_buffers(), cells.gpu_buffers())(upload_stream);
    carbon::Transfer<int32_t>(sys, cells_scratch.cpu_buffers(),
                              cells_scratch.gpu_buffers())(upload_stream);
    upload_stream.wait();
  } catch (const std::exception& e) {
    CARBON_LOG_ERROR("lbm_ldc: upload failed: {}", e.what());
    return EXIT_FAILURE;
  }

  // Precompute wall_neighbour_bits once into cells (reads cells, writes
  // cells_scratch through the auto-halo + Stencil pattern; then a peer-copy
  // publishes the result back into the canonical "cells" field).
  {
    carbon::Skeleton precompute(sys);
    precompute.add(make_compute_wall_mask_kernel<Grid, Lattice>(grid, cells, cells_scratch));
    try {
      precompute.compile();
      precompute.run();
      precompute.wait();
    } catch (const std::exception& e) {
      CARBON_LOG_ERROR("lbm_ldc: wall-mask compute failed: {}", e.what());
      return EXIT_FAILURE;
    }
    try {
      carbon::Transfer<int32_t>(sys, cells_scratch.gpu_buffers(),
                                cells.gpu_buffers())(upload_stream);
      upload_stream.wait();
    } catch (const std::exception& e) {
      CARBON_LOG_ERROR("lbm_ldc: wall-mask publish failed: {}", e.what());
      return EXIT_FAILURE;
    }
  }

  // Pick the symmetry-unrolled D3Q19+BGK fast-path when the (lattice,
  // collision) combo allows it (factored macroscopic + GO/BK eqopp = eq +
  // rho * w * 6 * c.u, mirroring Neon's lbm-flow-over-sphere SOTA path);
  // otherwise fall through to the lattice-generic body that also covers
  // (D3Q27, BGK) and (D3Q27, KBC). Selected at compile time so the two
  // ping-pong skeletons each instantiate exactly one kernel.
  auto build_iter = [&](typename Grid::template Field<Real, Lattice::Q>& fIn,
                        typename Grid::template Field<Real, Lattice::Q>& fOut, std::string name) {
    if constexpr (std::is_same_v<Lattice, D3Q19> && std::is_same_v<Collision, BgkCollision>) {
      return make_iteration_kernel_d3q19_bgk_fast<Grid, Real>(grid, fIn, fOut, cells, params,
                                                              std::move(name));
    } else {
      return make_iteration_kernel<Grid, Lattice, Collision, Real>(grid, fIn, fOut, cells, params,
                                                                   std::move(name));
    }
  };

  const carbon::Skeleton::Options sk_opts(
      overlap_mode_from_string(opts.overlap),
      /*strict_halo=*/false, /*max_streams=*/0U,
      /*log_dot_on_compile=*/false,
      /*use_cuda_graph=*/opts.cuda_graph,
      opts.hp_halo ? carbon::StreamPriority::High : carbon::StreamPriority::Normal);
  carbon::Skeleton sk_ab(sys, sk_opts);
  sk_ab.add(build_iter(pop_a, pop_b, "lbm_step_ab"));
  carbon::Skeleton sk_ba(sys, sk_opts);
  sk_ba.add(build_iter(pop_b, pop_a, "lbm_step_ba"));
  try {
    sk_ab.compile();
    sk_ba.compile();
  } catch (const std::exception& e) {
    CARBON_LOG_ERROR("lbm_ldc: skeleton compile failed: {}", e.what());
    return EXIT_FAILURE;
  }
  if (world_rank == 0) {
    CARBON_LOG_INFO(
        "lbm_ldc: skeletons compiled — sk_ab.effective_kernels={} "
        "sk_ba.effective_kernels={} (auto-halos included) streams={} overlap={} hp_halo={}",
        sk_ab.effective_kernels().size(), sk_ba.effective_kernels().size(), sk_ab.num_streams(),
        opts.overlap, opts.hp_halo);
  }

  if (!opts.export_dot_path.empty()) {
    if (!sk_ab.export_launch_matrix_dot_file(opts.export_dot_path, "lbm_sk_ab")) {
      CARBON_LOG_ERROR("lbm_ldc: --export-dot failed for {}", opts.export_dot_path);
      return EXIT_FAILURE;
    }
    CARBON_LOG_INFO("lbm_ldc: wrote launch-matrix DOT to {}", opts.export_dot_path);
  }
  if (!opts.export_dot_png_path.empty()) {
    if (!sk_ab.export_launch_matrix_dot_png(opts.export_dot_png_path, "lbm_sk_ab")) {
      CARBON_LOG_ERROR("lbm_ldc: --export-dot-png failed for {} (is graphviz dot on PATH?)",
                       opts.export_dot_png_path);
      return EXIT_FAILURE;
    }
    CARBON_LOG_INFO("lbm_ldc: wrote launch-matrix PNG to {}", opts.export_dot_png_path);
  }
  if (!opts.export_transfers_path.empty()) {
    // Collective over all ranks: every rank's messages are read from its compiled sk_ab.
    const std::string matrix = sk_ab.export_transfer_matrix_text();
    std::ostringstream about;
    about << "grid=" << opts.grid << "\ndecomposition=" << decomposition_mode_name(dec_mode);
    if (pg) {
      const carbon::int32_3d dims = pg->dims();
      about << "\nprocess_grid=" << dims.x << 'x' << dims.y << 'x' << dims.z;
    }
    about << "\nn=" << domain_string(opts) << "\nranks=" << world_size
          << "\ngpus=" << total_gpu_count << "\nlattice=" << lattice_name
          << "\ncollision=" << collision_name << "\nprecision=" << opts.precision
          << "\noverlap=" << opts.overlap;
    if (!sk_ab.export_transfer_matrix_csv_file(opts.export_transfers_path, about.str())) {
      CARBON_LOG_ERROR("lbm_ldc: --export-transfers failed for {}", opts.export_transfers_path);
      return EXIT_FAILURE;
    }
    if (world_rank == 0) {
      CARBON_LOG_INFO(
          "lbm_ldc: cross-rank halo messages of one sk_ab iteration (grid={} "
          "decomposition={}):\n{}",
          opts.grid, decomposition_mode_name(dec_mode), matrix);
      CARBON_LOG_INFO("lbm_ldc: wrote transfer matrix CSV to {}", opts.export_transfers_path);
    }
  }
  if (opts.compile_only) {
    if (world_rank == 0) {
      CARBON_LOG_INFO("lbm_ldc: --compile-only, exiting before the solver loop");
    }
    return EXIT_SUCCESS;
  }

  using Clock = std::chrono::steady_clock;
  using Seconds = std::chrono::duration<double>;
  const int64_t timed_start = opts.no_warmup_skip ? 0 : opts.warmup;
  const int64_t iters_per_rep = (opts.iters - timed_start) / opts.reps;

  // Every timing mark is taken after all ranks drained, so rank 0's window spans the
  // slowest rank and the reported MLUPS is a true global figure.
  auto drain_all_ranks = [&]() {
    sk_ab.wait();
    sk_ba.wait();
#ifdef CARBON_HAVE_MPI_NCCL
    if (use_mpi) {
      distributed->barrier();
    }
#endif
  };

  Clock::time_point timing_started{};
  Clock::time_point rep_started{};
  Clock::time_point overall_started = Clock::now();
  bool timing_running = false;
  std::vector<double> rep_seconds;
  rep_seconds.reserve(static_cast<size_t>(opts.reps));

  for (int64_t it = 0; it < opts.iters; ++it) {
    if (it > timed_start && (it - timed_start) % iters_per_rep == 0) {
      try {
        drain_all_ranks();
      } catch (const std::exception& e) {
        CARBON_LOG_ERROR("lbm_ldc: repetition drain failed at iter {}: {}", it, e.what());
        return EXIT_FAILURE;
      }
      const auto now = Clock::now();
      rep_seconds.push_back(Seconds(now - rep_started).count());
      rep_started = now;
    }
    if (it == timed_start) {
      try {
        drain_all_ranks();
      } catch (const std::exception& e) {
        CARBON_LOG_ERROR("lbm_ldc: pre-timing drain failed at iter {}: {}", it, e.what());
        return EXIT_FAILURE;
      }
      timing_started = Clock::now();
      rep_started = timing_started;
      timing_running = true;
      if (!opts.no_warmup_skip) {
        CARBON_LOG_INFO("lbm_ldc: warmup complete ({} iters), starting timing window", opts.warmup);
      }
    }
    LBM_NVTX_PUSH("Iteration step");
    carbon::Skeleton& sk = (it % 2 == 0) ? sk_ab : sk_ba;
    try {
      sk.run();
    } catch (const std::exception& e) {
      CARBON_LOG_ERROR("lbm_ldc: iter {} failed: {}", it, e.what());
      return EXIT_FAILURE;
    }
    if (opts.report_every > 0 && (it + 1) % opts.report_every == 0) {
      try {
        sk_ab.wait();
        sk_ba.wait();
      } catch (const std::exception& e) {
        CARBON_LOG_ERROR("lbm_ldc: progress sync failed at iter {}: {}", it + 1, e.what());
        return EXIT_FAILURE;
      }
      const auto now = Clock::now();
      const double elapsed_overall = Seconds(now - overall_started).count();
      if (world_rank == 0) {
        CARBON_LOG_INFO("lbm_ldc: iter {}/{} elapsed={:.3f}s", it + 1, opts.iters, elapsed_overall);
      }
    }
    LBM_NVTX_POP();
  }

  try {
    drain_all_ranks();
  } catch (const std::exception& e) {
    CARBON_LOG_ERROR("lbm_ldc: final sync failed: {}", e.what());
    return EXIT_FAILURE;
  }
  const auto timing_ended = Clock::now();
  if (!timing_running) {
    CARBON_LOG_ERROR(
        "lbm_ldc: timing window never opened (timed_start={} but the loop "
        "never reached that iteration).",
        timed_start);
    return EXIT_FAILURE;
  }
  const double timing_seconds = Seconds(timing_ended - timing_started).count();
  const int64_t timed_iters = opts.iters - timed_start;
  const double cells_per_iter =
      static_cast<double>(opts.nx) * static_cast<double>(opts.ny) * static_cast<double>(opts.nz);

  const double mlups =
      (cells_per_iter * static_cast<double>(timed_iters)) / (1.0e6 * timing_seconds);
  const double overall_seconds = Seconds(timing_ended - overall_started).count();
  rep_seconds.push_back(Seconds(timing_ended - rep_started).count());

  std::vector<double> rep_mlups;
  rep_mlups.reserve(rep_seconds.size());
  for (const double s : rep_seconds) {
    rep_mlups.push_back((cells_per_iter * static_cast<double>(iters_per_rep)) / (1.0e6 * s));
  }
  double rep_mlups_mean = 0.0;
  double rep_mlups_min = rep_mlups.front();
  double rep_mlups_max = rep_mlups.front();
  for (const double m : rep_mlups) {
    rep_mlups_mean += m;
    rep_mlups_min = std::min(rep_mlups_min, m);
    rep_mlups_max = std::max(rep_mlups_max, m);
  }
  rep_mlups_mean /= static_cast<double>(rep_mlups.size());
  double rep_mlups_var = 0.0;
  for (const double m : rep_mlups) {
    rep_mlups_var += (m - rep_mlups_mean) * (m - rep_mlups_mean);
  }
  const double rep_mlups_stddev =
      rep_mlups.size() > 1 ? std::sqrt(rep_mlups_var / static_cast<double>(rep_mlups.size() - 1))
                           : 0.0;

  // Under MPI all ranks measure the same `cells_per_iter` (= global N^3) between the
  // same barriers, so each rank's `mlups` is the global throughput. Print only on
  // rank 0 to keep the scrape-friendly headline single-shot. `total_gpu_count`
  // is the world size under MPI (one rank per GPU) and the local GPU count
  // otherwise; `local_gpu_count` stays useful on multi-GPU single-process runs.
  if (world_rank == 0) {
    CARBON_LOG_INFO(
        "lbm_ldc: DONE  lattice={} collision={} precision={} grid={} "
        "timing_window={} iters in {:.3f}s  =>  {:.2f} MLUPS ({:.2f} MLUPS/GPU)  "
        "overall={:.3f}s  GPUs={} local_gpus={} ranks={} decomposition={}",
        lattice_name, collision_name, opts.precision, opts.grid, timed_iters, timing_seconds, mlups,
        mlups / static_cast<double>(total_gpu_count), overall_seconds, total_gpu_count,
        local_gpu_count, world_size, decomposition_mode_name(dec_mode));
    std::cout << "MLUPS=" << mlups << " (cavity=" << opts.nx << "x" << opts.ny << "x" << opts.nz
              << " iters=" << timed_iters << " gpus=" << total_gpu_count
              << " local_gpus=" << local_gpu_count << " ranks=" << world_size
              << " grid=" << opts.grid << " decomposition=" << decomposition_mode_name(dec_mode)
              << " lattice=" << lattice_name << " collision=" << collision_name
              << " precision=" << opts.precision << (use_mpi ? " transport=mpi+nccl" : "") << ")"
              << '\n';
    if (opts.reps > 1) {
      CARBON_LOG_INFO(
          "lbm_ldc: {} repetitions x {} iters  =>  MLUPS mean={:.2f} min={:.2f} "
          "max={:.2f} stddev={:.2f}",
          opts.reps, iters_per_rep, rep_mlups_mean, rep_mlups_min, rep_mlups_max, rep_mlups_stddev);
    }
  }

  // Optional parity checksums over the final population field: total mass
  // (sum_q pop_q == rho per cell) and total x-momentum (sum_q c_q.x * pop_q).
  // Both must agree across grid families and decompositions when the physics is
  // numerically identical (same hot kernel; only the storage layout + auto-halo
  // family differ). Cross-rank allreduce kicks in automatically under MPI via
  // ReductionResult's stage-3 path.
  double total_mass = 0.0;
  double total_momentum_x = 0.0;
  if (opts.checksum) {
    using Span = typename Grid::Span;
    using Idx = typename Grid::Idx;
    auto& latest_pop = (opts.iters % 2 == 1) ? pop_b : pop_a;
    carbon::ReductionResult<double> mass_result(sys);
    carbon::ReductionResult<double> momentum_result(sys);
    carbon::Skeleton checksum_sk(sys);
    checksum_sk.add(carbon::Kernel::reduce<double>(
        grid,
        [&latest_pop](carbon::KernelLoader& loader) {
          const auto fin = loader.read(latest_pop);
          return [fin] CARBON_HOST_DEVICE(Span s, Idx idx) -> double {
            double acc = 0.0;
#pragma unroll
            for (int q = 0; q < Lattice::Q; ++q) {
              acc += static_cast<double>(fin.read(s, idx, q));
            }
            return acc;
          };
        },
        mass_result, carbon::reduce::Sum<double>{}, "lbm_mass_checksum", /*shared_mem=*/0U));
    checksum_sk.add(carbon::Kernel::reduce<double>(
        grid,
        [&latest_pop](carbon::KernelLoader& loader) {
          const auto fin = loader.read(latest_pop);
          return [fin] CARBON_HOST_DEVICE(Span s, Idx idx) -> double {
            double acc = 0.0;
#pragma unroll
            for (int q = 0; q < Lattice::Q; ++q) {
              acc +=
                  static_cast<double>(Lattice::c(q).x) * static_cast<double>(fin.read(s, idx, q));
            }
            return acc;
          };
        },
        momentum_result, carbon::reduce::Sum<double>{}, "lbm_momentum_x_checksum",
        /*shared_mem=*/0U));
    try {
      checksum_sk.compile();
      checksum_sk.run();
      checksum_sk.wait();
      mass_result.sync(sys.stream());
      momentum_result.sync(sys.stream());
      sys.stream().wait();
    } catch (const std::exception& e) {
      CARBON_LOG_ERROR("lbm_ldc: checksum reduction failed: {}", e.what());
      return EXIT_FAILURE;
    }
    total_mass = mass_result.host_value();
    total_momentum_x = momentum_result.host_value();
    if (world_rank == 0) {
      CARBON_LOG_INFO(
          "lbm_ldc: CHECKSUM (grid={} decomposition={} precision={}) "
          "mass={:.10g} momentum_x={:.10g}",
          opts.grid, decomposition_mode_name(dec_mode), opts.precision, total_mass,
          total_momentum_x);
      std::cout << "CHECKSUM=" << std::setprecision(12) << total_mass
                << " MOMENTUM_X=" << total_momentum_x << " (grid=" << opts.grid
                << " decomposition=" << decomposition_mode_name(dec_mode)
                << " precision=" << opts.precision << " N=" << domain_string(opts)
                << " iters=" << opts.iters << ")" << '\n';
    }
  }

  // Optional VTK dump of the final macroscopic fields (rho, u). Off the hot
  // path: only triggered with --vtk-out, runs make_macroscopic_kernel against
  // whichever ping-pong buffer holds the latest populations, downloads the
  // host mirrors, and writes via carbon::io::write_vtk (legacy
  // STRUCTURED_POINTS BINARY; one .rankN shard per rank under MPI).
  if (!opts.vtk_path.empty()) {
    // carbon::io::write_vtk has Dense and DenseDistributed overloads (the
    // legacy STRUCTURED_POINTS writer walks the aggregated dense row layout).
    // DenseDisg and DenseDisgDistributed have no VTK writer today; those runs
    // still report MLUPS, they just skip the optional VTK export.
    if constexpr (std::is_same_v<Grid, carbon::Dense> ||
                  std::is_same_v<Grid, carbon::DenseDistributed>) {
      // The hot loop alternates sk_ab (reads pop_a, writes pop_b) on even iters
      // with sk_ba (reads pop_b, writes pop_a) on odd. After `iters` iterations
      // the freshest output buffer is therefore pop_b when iters is odd and
      // pop_a otherwise.
      auto& latest_pop = (opts.iters % 2 == 1) ? pop_b : pop_a;

      // The field names propagate into the VTK SCALARS labels, so name them
      // "rho" and "u" — that's what shows up in ParaView's Pipeline Browser
      // (rather than the legacy ordinal "field_0" / "field_1") and keeps the
      // dump self-describing.
      auto rho_field = grid.template newField<Real, 1>(carbon::MemorySide::HostDevice, "rho");
      auto u_field = grid.template newField<Real, 3>(carbon::MemorySide::HostDevice, "u");

      carbon::Skeleton macro_sk(sys);
      macro_sk.add(make_macroscopic_kernel<Grid, Lattice, Real>(grid, latest_pop, cells, rho_field,
                                                                u_field, params));
      try {
        macro_sk.compile();
        macro_sk.run();
        macro_sk.wait();
      } catch (const std::exception& e) {
        CARBON_LOG_ERROR("lbm_ldc: macroscopic kernel failed: {}", e.what());
        return EXIT_FAILURE;
      }

      carbon::Stream dl_stream = sys.stream();
      try {
        carbon::Transfer<Real>(sys, rho_field.gpu_buffers(), rho_field.cpu_buffers())(dl_stream);
        carbon::Transfer<Real>(sys, u_field.gpu_buffers(), u_field.cpu_buffers())(dl_stream);
        dl_stream.wait();
      } catch (const std::exception& e) {
        CARBON_LOG_ERROR("lbm_ldc: VTK download failed: {}", e.what());
        return EXIT_FAILURE;
      }

      try {
        carbon::io::write_vtk(opts.vtk_path, grid, rho_field, u_field);
        // Drop a `.vtm` master alongside the per-rank shards so users can open
        // one file in ParaView instead of N. No-op in the single-process case.
        carbon::io::write_vtk_multiblock_index(opts.vtk_path, grid);
      } catch (const std::exception& e) {
        CARBON_LOG_ERROR("lbm_ldc: write_vtk('{}') failed: {}", opts.vtk_path, e.what());
        return EXIT_FAILURE;
      }
      CARBON_LOG_INFO("lbm_ldc: wrote VTK (rho + u) to {} after {} iters", opts.vtk_path,
                      opts.iters);
    } else {
      CARBON_LOG_WARN(
          "lbm_ldc: --vtk-out is only supported for --grid dense and "
          "dense_distributed (carbon::io::write_vtk has no {} writer); skipping VTK dump.",
          opts.grid);
    }
  }

  // Optional structured JSON report. Schema documented in
  // benchmarks/README.md and read by scripts/plotting/lbm_reports.py — bump
  // the schema string below and the reader there in lockstep when extending.
  // Effective bandwidth assumes a pull-stream + ping-pong layout: each cell
  // update reads Q populations from fIn and writes Q populations to fOut,
  // so the dominant traffic is 2 * Q * sizeof(Real) bytes per update.
  // Only rank 0 writes the report: under MPI every rank runs this block, and
  // if they all open the same --report path the writes interleave and produce
  // corrupt JSON (e.g. a duplicated trailing brace). MLUPS is a global figure
  // already reduced across ranks, so rank 0's copy is authoritative.
#ifdef CARBON_HAVE_MPI_NCCL
  const int report_rank = use_mpi ? distributed->world_rank() : 0;
#else
  const int report_rank = 0;
#endif
  if (!opts.report_path.empty() && report_rank == 0) {
    const double bytes_per_update =
        2.0 * static_cast<double>(Lattice::Q) * static_cast<double>(sizeof(Real));
    const double effective_bandwidth_gb_s = (mlups * 1.0e6 * bytes_per_update) / 1.0e9;
    std::ofstream out(opts.report_path);
    if (!out.is_open()) {
      CARBON_LOG_ERROR("lbm_ldc: failed to open --report path '{}'", opts.report_path);
      return EXIT_FAILURE;
    }
    out << std::setprecision(10);
    out << "{\n";
    out << "  \"schema\": \"carbon-lbm-report-v1\",\n";
    out << "  \"benchmark\": \"lbm_ldc\",\n";
    out << "  \"timestamp_utc\": \"" << utc_timestamp_now() << "\",\n";
    out << "  \"config\": {\n";
    if (opts.nx == opts.ny && opts.ny == opts.nz) {
      out << "    \"n\": " << opts.nx << ",\n";
    } else {
      out << "    \"nx\": " << opts.nx << ",\n";
      out << "    \"ny\": " << opts.ny << ",\n";
      out << "    \"nz\": " << opts.nz << ",\n";
    }
    out << "    \"iters\": " << opts.iters << ",\n";
    out << "    \"warmup\": " << opts.warmup << ",\n";
    out << "    \"reps\": " << opts.reps << ",\n";
    out << "    \"lattice\": \"" << json_escape(lattice_name) << "\",\n";
    out << "    \"collision\": \"" << json_escape(collision_name) << "\",\n";
    out << "    \"precision\": \"" << json_escape(opts.precision) << "\",\n";
    out << "    \"grid\": \"" << json_escape(opts.grid) << "\",\n";
    out << "    \"decomposition\": \"" << decomposition_mode_name(dec_mode) << "\",\n";
    out << "    \"halo_exchange\": \"" << json_escape(opts.halo_exchange) << "\",\n";
    // out << "    \"pad_rows\": " << (opts.pad_rows ? "true" : "false") << ",\n";
    // out << "    \"row_alignment\": " << opts.row_alignment << ",\n";
    // out << "    \"component_alignment\": " << opts.component_alignment << ",\n";
    if (pg) {
      const carbon::int32_3d dims = pg->dims();
      out << "    \"process_grid\": [" << dims.x << ", " << dims.y << ", " << dims.z << "],\n";
    } else {
      out << "    \"process_grid\": null,\n";
    }
    out << "    \"q\": " << Lattice::Q << ",\n";
    out << "    \"re\": " << opts.re << ",\n";
    out << "    \"ulb\": " << ulb << ",\n";
    out << "    \"nu_lb\": " << nu_lb << ",\n";
    out << "    \"omega\": " << omega << ",\n";
    out << "    \"no_warmup_skip\": " << (opts.no_warmup_skip ? "true" : "false") << ",\n";
    out << "    \"overlap\": \"" << json_escape(opts.overlap) << "\",\n";
    out << "    \"hp_halo\": " << (opts.hp_halo ? "true" : "false") << ",\n";
    out << "    \"cuda_graph\": " << (opts.cuda_graph ? "true" : "false") << ",\n";
    out << "    \"label\": \"" << json_escape(opts.label) << "\"\n";
    out << "  },\n";
    out << "  \"system\": {\n";
    out << "    \"backend\": \"" << CARBON_BACKEND_NAME << "\",\n";
    // `distributed` distinguishes the carbon transport path actually in use:
    //   - false : intra-process multi-GPU only (cudaMemcpyPeerAsync /
    //             SYCL queue-to-queue copy for halo).
    //   - true  : MPI/NCCL build, *and* >1 rank present at runtime — halo
    //             flows over NCCL between adjacent ranks (one rank per GPU
    //             under carbon's strict model). The single-rank case still
    //             reports false even on an MPI build, because no NCCL ever
    //             gets called.
#ifdef CARBON_HAVE_MPI_NCCL
    out << "    \"distributed\": " << (use_mpi ? "true" : "false") << ",\n";
#else
    out << "    \"distributed\": false,\n";
#endif
    out << "    \"gpu_count\": " << total_gpu_count << ",\n";
    out << "    \"local_gpu_count\": " << local_gpu_count << ",\n";
    out << "    \"world_size\": " << world_size << ",\n";
    out << "    \"rank\": " << world_rank << ",\n";
    out << "    \"gpus\": [\n";
    const auto& gpu_devices = sys.gpu_group().devices();
    for (size_t i = 0; i < gpu_devices.size(); ++i) {
      const auto& props = gpu_devices[i].properties();
      out << "      {\n";
      out << "        \"device_id\": " << gpu_devices[i].device_id() << ",\n";
      out << "        \"name\": \"" << json_escape(props.name) << "\",\n";
      out << "        \"compute_capability\": \"" << props.compute_major << "."
          << props.compute_minor << "\",\n";
      out << "        \"total_memory_bytes\": " << props.total_global_mem_bytes << ",\n";
      out << "        \"multiprocessor_count\": " << props.multiprocessor_count << "\n";
      out << "      }" << (i + 1 == gpu_devices.size() ? "" : ",") << "\n";
    }
    out << "    ]\n";
    out << "  },\n";
    out << "  \"results\": {\n";
    out << "    \"timed_iters\": " << timed_iters << ",\n";
    out << "    \"timing_seconds\": " << timing_seconds << ",\n";
    out << "    \"overall_seconds\": " << overall_seconds << ",\n";
    out << "    \"cells_per_iter\": " << static_cast<int64_t>(cells_per_iter) << ",\n";
    out << "    \"mlups\": " << mlups << ",\n";
    out << "    \"mlups_per_gpu\": " << (mlups / static_cast<double>(total_gpu_count)) << ",\n";
    out << "    \"effective_bandwidth_gb_s\": " << effective_bandwidth_gb_s << ",\n";
    if (opts.checksum) {
      out << std::setprecision(17);
      out << "    \"checksum_mass\": " << total_mass << ",\n";
      out << "    \"checksum_momentum_x\": " << total_momentum_x << ",\n";
      out << std::setprecision(10);
    }
    out << "    \"repetitions\": {\n";
    out << "      \"count\": " << opts.reps << ",\n";
    out << "      \"iters_per_rep\": " << iters_per_rep << ",\n";
    out << "      \"seconds\": [";
    for (size_t i = 0; i < rep_seconds.size(); ++i) {
      out << (i == 0 ? "" : ", ") << rep_seconds[i];
    }
    out << "],\n";
    out << "      \"mlups\": [";
    for (size_t i = 0; i < rep_mlups.size(); ++i) {
      out << (i == 0 ? "" : ", ") << rep_mlups[i];
    }
    out << "],\n";
    out << "      \"mlups_mean\": " << rep_mlups_mean << ",\n";
    out << "      \"mlups_min\": " << rep_mlups_min << ",\n";
    out << "      \"mlups_max\": " << rep_mlups_max << ",\n";
    out << "      \"mlups_stddev\": " << rep_mlups_stddev << "\n";
    out << "    }\n";
    out << "  }\n";
    out << "}\n";
    out.close();
    if (out.fail()) {
      CARBON_LOG_ERROR("lbm_ldc: failed to write --report path '{}'", opts.report_path);
      return EXIT_FAILURE;
    }
    CARBON_LOG_INFO("lbm_ldc: wrote JSON report to {}", opts.report_path);
  }
  return EXIT_SUCCESS;
}

}  // namespace

int
main(int argc,
     char** argv) {
  Options opts;
  if (!parse_cli(argc, argv, opts)) {
    return opts.show_help ? EXIT_SUCCESS : EXIT_FAILURE;
  }

  carbon::init();
  if (carbon::device_count() <= 0) {
    CARBON_LOG_ERROR("lbm_ldc: no CUDA devices visible");
    return EXIT_FAILURE;
  }

  const auto dec_opt = parse_decomposition_mode(opts.decomposition);
  if (!dec_opt) {
    CARBON_LOG_ERROR("lbm_ldc: unknown --decomposition '{}' (expected slab|pencil|brick)",
                     opts.decomposition);
    return EXIT_FAILURE;
  }
  const carbon::DecompositionMode dec_mode = *dec_opt;

  // Dispatch to the matching template instantiation. The runtime knobs
  // --grid {dense,disg,dense_distributed,disg_distributed} x --precision
  // {fp32,fp64} x --lattice {q19,q27} x --collision {bgk,kbc} select one
  // compile-time run_benchmark<Grid, Lattice, Collision, Real>. Three valid
  // (lattice, collision) combos: (q19, bgk), (q27, bgk), (q27, kbc) — (q19,
  // kbc) is rejected upstream in parse_cli because KBC's moment basis is
  // D3Q27-specific. Each grid family runs the identical hot kernel.
  auto dispatch_config = [&](auto grid_tag, auto real_tag) -> int {
    using GridT = typename decltype(grid_tag)::type;
    using RealT = typename decltype(real_tag)::type;
    if (opts.lattice == "q19" && opts.collision == "bgk") {
      return run_benchmark<GridT, D3Q19, BgkCollision, RealT>(opts, "q19", "bgk", dec_mode);
    }
    if (opts.lattice == "q27" && opts.collision == "bgk") {
      return run_benchmark<GridT, D3Q27, BgkCollision, RealT>(opts, "q27", "bgk", dec_mode);
    }
    if (opts.lattice == "q27" && opts.collision == "kbc") {
      return run_benchmark<GridT, D3Q27, KbcCollision, RealT>(opts, "q27", "kbc", dec_mode);
    }
    CARBON_LOG_ERROR(
        "lbm_ldc: unsupported (lattice='{}', collision='{}') combination — "
        "KBC requires D3Q27.",
        opts.lattice, opts.collision);
    return EXIT_FAILURE;
  };
  auto dispatch_grid = [&](auto grid_tag) -> int {
    if (opts.precision == "fp64") {
      return dispatch_config(grid_tag, std::type_identity<double>{});
    }
    return dispatch_config(grid_tag, std::type_identity<float>{});
  };

  if (opts.grid == "disg") {
    return dispatch_grid(std::type_identity<carbon::DenseDisg>{});
  }
  if (opts.grid == "dense_distributed") {
    return dispatch_grid(std::type_identity<carbon::DenseDistributed>{});
  }
  if (opts.grid == "disg_distributed") {
    return dispatch_grid(std::type_identity<carbon::DenseDisgDistributed>{});
  }
  return dispatch_grid(std::type_identity<carbon::Dense>{});
}
