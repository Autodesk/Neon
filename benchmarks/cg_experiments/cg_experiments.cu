// CG Poisson experiments: algorithmic / scheduling variants of the same solve.
//
//   --impl single           Classic CG, one Skeleton, device alpha/beta, unrolled pair
//   --impl single_fused     Same with matvec+<p,Ap> and axpy+<r,r> fused
//   --impl chronopoulos     Chronopoulos–Gear CG (one combined reduction / iter)
//   --impl pipelined        Pipelined CG (Ghysels–Vanroose): one Skeleton,
//                           device alpha/beta, unrolled pair; dots ∥ q:=Aw
//
// Dense grid only. single / single_fused / pipelined need one GPU per process
// and even warmup / iters_per_rep (device scalars + pair unroll).
// chronopoulos uses host alpha/beta (one sync per iteration).

#include <carbon/carbon.h>
#include <carbon/cuda_annotation.h>
#include <carbon/dense.h>
#include <carbon/detail/backend/select.h>
#include <carbon/devices.h>
#include <carbon/integer3d.h>
#include <carbon/kernel.h>
#include <carbon/logging.h>
#include <carbon/memory_side.h>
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
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

enum class Impl : unsigned char {
  Single = 0,
  SingleFused = 1,
  Chronopoulos = 2,
  Pipelined = 3,
};

enum class Precision : unsigned char {
  Double = 0,
  Single = 1,
};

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
impl_name(Impl i) -> const char* {
  switch (i) {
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
  if (s == "single" || s.empty()) {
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
is_fused_impl(Impl i) -> bool {
  return i == Impl::SingleFused;
}

[[nodiscard]] auto
is_pair_impl(Impl i) -> bool {
  return i == Impl::Single || i == Impl::SingleFused || i == Impl::Pipelined;
}

[[nodiscard]] auto
needs_device_scalar(Impl i) -> bool {
  return is_pair_impl(i);
}

struct Options {
  std::string impl_raw = "single";
  Impl impl = Impl::Single;
  std::string precision_raw = "double";
  Precision precision = Precision::Double;
  int64_t nx = 16;
  int64_t ny = 16;
  int64_t nz = 32;
  size_t max_iter = 0;
  double tol_rel = 1e-10;
  double tol_abs = 1e-12;
  double bd_min = 1.0;
  double bd_max = -1.0;
  size_t warmup = 10;
  size_t iters_per_rep = 0;  // 0 -> derived from max_iter / reps
  int64_t reps = 1;
  std::string overlap_raw;
  bool hp_halo = false;
  std::string report_path;
  std::string label;
  std::string dot_out_prefix;
  bool dump_dot = false;
  bool show_help = false;
};

[[nodiscard]] auto
build_cli(Options& opts) -> clipp::group {
  using clipp::integer;
  using clipp::number;
  using clipp::option;
  using clipp::value;
  return clipp::group(
      (option("-h", "--help").set(opts.show_help) % "Show help"),
      (option("--impl") & value("name", opts.impl_raw)) %
          "single | single_fused | chronopoulos | pipelined (default: single)",
      (option("--precision") & value("dtype", opts.precision_raw)) %
          "double | single (default: double; aliases: fp64, fp32, float)",
      (option("--nx") & integer("nx", opts.nx)) % "Grid x (default 16)",
      (option("--ny") & integer("ny", opts.ny)) % "Grid y (default 16)",
      (option("--nz") & integer("nz", opts.nz)) % "Grid z (default 32, >= 2)",
      (option("--max_iter") & integer("max_iter", opts.max_iter)) %
          "Max CG iterations (default 4 * nz; ignored when --iters_per_rep is set)",
      (option("--iters_per_rep") & integer("n", opts.iters_per_rep)) %
          "Timed iterations per repetition (with --reps; sets max_iter)",
      (option("--tol_rel") & number("tol_rel", opts.tol_rel)) % "Relative residual tol",
      (option("--tol_abs") & number("tol_abs", opts.tol_abs)) % "Absolute residual tol",
      (option("--bd_min") & number("bd_min", opts.bd_min)) % "Dirichlet z=0",
      (option("--bd_max") & number("bd_max", opts.bd_max)) % "Dirichlet z=Nz-1",
      (option("--warmup") & integer("n", opts.warmup)) % "Untimed iterations (default 10)",
      (option("--reps") & integer("reps", opts.reps)) % "Timed repetitions (default 1)",
      (option("--overlap") & value("mode", opts.overlap_raw)) %
          "none | standard | extended | two-way-extended (default: none)",
      (option("--hp-halo").set(opts.hp_halo) % "High-priority halo streams"),
      (option("--report") & value("path", opts.report_path)) % "carbon-cg-report-v1 JSON",
      (option("--label") & value("text", opts.label)) % "Report label",
      (option("--dot").set(opts.dump_dot) % "Print Skeleton DAGs"),
      (option("--dot-out") & value("prefix", opts.dot_out_prefix)) % "Write launch-matrix DOT");
}

[[nodiscard]] auto
parse_cli(int argc,
          char** argv,
          Options& opts) -> bool {
  auto cli = build_cli(opts);
  if (!clipp::parse(argc, argv, cli) || opts.show_help) {
    std::cout << clipp::make_man_page(cli, argv[0], clipp::doc_formatting{}.doc_column(28)) << '\n';
    return false;
  }
  if (opts.nx <= 0 || opts.ny <= 0 || opts.nz < 2) {
    std::cerr << "cg_experiments: nx, ny > 0 and nz >= 2 required\n";
    return false;
  }
  const auto impl = parse_impl(opts.impl_raw);
  if (!impl) {
    std::cerr << "cg_experiments: unknown --impl '" << opts.impl_raw
              << "' (expected single|single_fused|chronopoulos|pipelined)\n";
    return false;
  }
  opts.impl = *impl;
  const auto prec = parse_precision(opts.precision_raw);
  if (!prec) {
    std::cerr << "cg_experiments: unknown --precision '" << opts.precision_raw
              << "' (expected double|single)\n";
    return false;
  }
  opts.precision = *prec;

  if (opts.iters_per_rep > 0U) {
    opts.max_iter = opts.warmup + static_cast<size_t>(opts.reps) * opts.iters_per_rep;
  } else if (opts.max_iter == 0U) {
    opts.max_iter = static_cast<size_t>(opts.nz) * 4U;
  }
  if (opts.warmup > opts.max_iter) {
    opts.warmup = opts.max_iter;
  }
  const auto timed = static_cast<int64_t>(opts.max_iter - opts.warmup);
  if (opts.reps < 1 || timed % opts.reps != 0) {
    std::cerr << "cg_experiments: --reps must divide the " << timed << " timed iterations (got "
              << opts.reps << ")\n";
    return false;
  }
  opts.iters_per_rep = static_cast<size_t>(timed / opts.reps);
  if (is_pair_impl(opts.impl)) {
    if ((opts.warmup % 2U) != 0U || (opts.iters_per_rep % 2U) != 0U) {
      std::cerr << "cg_experiments: --impl " << impl_name(opts.impl)
                << " needs even --warmup and even iters_per_rep (got warmup=" << opts.warmup
                << ", iters_per_rep=" << opts.iters_per_rep << ")\n";
      return false;
    }
  }
  return true;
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

struct SampleStats {
  size_t n = 0;
  double min = 0.0;
  double max = 0.0;
  double mean = 0.0;
  double median = 0.0;
  double stddev = 0.0;
};

[[nodiscard]] auto
compute_sample_stats(std::vector<double> values) -> SampleStats {
  SampleStats stats;
  stats.n = values.size();
  if (stats.n == 0U) {
    return stats;
  }
  std::sort(values.begin(), values.end());
  stats.min = values.front();
  stats.max = values.back();
  stats.mean = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(stats.n);
  if (stats.n > 1U) {
    double sum_sq = 0.0;
    for (double v : values) {
      const double d = v - stats.mean;
      sum_sq += d * d;
    }
    stats.stddev = std::sqrt(sum_sq / static_cast<double>(stats.n - 1U));
  }
  const size_t mid = stats.n / 2U;
  stats.median = (stats.n % 2U == 0U) ? 0.5 * (values[mid - 1U] + values[mid]) : values[mid];
  return stats;
}

struct RunContext {
  int world_size = 1;
  int world_rank = 0;
};

struct CgResults {
  size_t iterations = 0;
  bool converged = false;
  double r0_norm = 0.0;
  double final_r_norm = 0.0;
  std::vector<double> iteration_ms;
};

[[nodiscard]] auto
write_cg_report(const Options& opts,
                const RunContext& ctx,
                const carbon::System& sys,
                std::string_view overlap,
                const CgResults& res) -> bool {
  using carbon::bench::json_escape;
  if (res.iteration_ms.empty()) {
    CARBON_LOG_ERROR("cg_experiments: no timed iterations, not writing --report '{}'",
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

  std::ofstream out(opts.report_path);
  if (!out.is_open()) {
    CARBON_LOG_ERROR("cg_experiments: failed to open --report path '{}'", opts.report_path);
    return false;
  }
  out << std::setprecision(10);
  out << "{\n";
  out << "  \"schema\": \"carbon-cg-report-v1\",\n";
  out << "  \"benchmark\": \"cg_experiments\",\n";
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
  out << "    \"grid\": \"dense\",\n";
  out << "    \"impl\": \"" << impl_name(opts.impl) << "\",\n";
  out << "    \"precision\": \"" << precision_name(opts.precision) << "\",\n";
  out << "    \"decomposition\": \"n/a\",\n";
  out << "    \"halo_exchange\": \"n/a\",\n";
  out << "    \"process_grid\": null,\n";
  out << "    \"overlap\": \"" << json_escape(std::string(overlap)) << "\",\n";
  out << "    \"hp_halo\": " << (opts.hp_halo ? "true" : "false") << ",\n";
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
  out << "    \"iteration_ms\": {\"median\": " << stats.median << ", \"mean\": " << stats.mean
      << ", \"min\": " << stats.min << ", \"max\": " << stats.max
      << ", \"stddev\": " << stats.stddev << "},\n";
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
    CARBON_LOG_ERROR("cg_experiments: failed to write --report path '{}'", opts.report_path);
    return false;
  }
  CARBON_LOG_INFO("cg_experiments: wrote JSON report to {}", opts.report_path);
  return true;
}

// ---- Kernel builders --------------------------------------------------------

template <typename Grid,
          typename T>
[[nodiscard]] auto
build_init_u(const Grid& grid,
             typename Grid::template Field<T,
                                           1>& u,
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

template <typename Grid,
          typename T>
[[nodiscard]] auto
build_set_const(const Grid& grid,
                typename Grid::template Field<T,
                                              1>& field,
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

template <typename Grid,
          typename T>
[[nodiscard]] auto
build_matvec(const Grid& grid,
             typename Grid::template Field<T,
                                           1>& in,
             typename Grid::template Field<T,
                                           1>& out,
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

template <typename Grid,
          typename T>
[[nodiscard]] auto
build_init_r(const Grid& grid,
             typename Grid::template Field<T,
                                           1>& r,
             typename Grid::template Field<T,
                                           1>& u,
             typename Grid::template Field<T,
                                           1>& b,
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

template <typename Grid,
          typename T>
[[nodiscard]] auto
build_axpy_minus(const Grid& grid,
                 typename Grid::template Field<T,
                                               1>& r,
                 typename Grid::template Field<T,
                                               1>& s_field,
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

template <typename Grid,
          typename T>
[[nodiscard]] auto
build_copy_p_from_r(const Grid& grid,
                    typename Grid::template Field<T,
                                                  1>& p,
                    typename Grid::template Field<T,
                                                  1>& r,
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

template <typename Grid,
          typename T>
[[nodiscard]] auto
build_reduce_rTr(const Grid& grid,
                 typename Grid::template Field<T,
                                               1>& r,
                 carbon::ReductionResult<T>& dst,
                 std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&r](carbon::KernelLoader& loader) {
        const auto r_p = loader.read(r);
        return [r_p] CARBON_HOST_DEVICE(Span s, Idx idx) -> double {
          const T v = r_p.read(s, idx, 0);
          return v * v;
        };
      },
      dst, carbon::reduce::Sum<T>{}, std::move(name));
}

template <typename Grid,
          typename T>
[[nodiscard]] auto
build_reduce_pAp(const Grid& grid,
                 typename Grid::template Field<T,
                                               1>& p,
                 typename Grid::template Field<T,
                                               1>& s_field,
                 carbon::ReductionResult<T>& dst,
                 std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&p, &s_field](carbon::KernelLoader& loader) {
        const auto p_p = loader.read(p);
        const auto s_p = loader.read(s_field);
        return [p_p, s_p] CARBON_HOST_DEVICE(Span s, Idx idx) -> double {
          return p_p.read(s, idx, 0) * s_p.read(s, idx, 0);
        };
      },
      dst, carbon::reduce::Sum<T>{}, std::move(name));
}

// Fused: s := A p and return <p, s> contribution (stencil reduce, OCC-splittable).
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_fused_matvec_pAp(const Grid& grid,
                       typename Grid::template Field<T,
                                                     1>& p,
                       typename Grid::template Field<T,
                                                     1>& s_field,
                       T invh2,
                       carbon::ReductionResult<T>& pAp,
                       std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&p, &s_field, invh2](carbon::KernelLoader& loader) {
        const auto in_p = loader.read_stencil(p);
        auto out_p = loader.write(s_field);
        return [in_p, out_p, invh2] CARBON_HOST_DEVICE(Span s, Idx idx) -> double {
          const T center = in_p.read(s, idx, 0);
          const T ap = laplacian_at(in_p, s, idx, invh2);
          out_p.write(s, idx, 0, ap);
          return center * ap;
        };
      },
      pAp, carbon::reduce::Sum<T>{}, std::move(name));
}

// p := r + beta p with beta from device scalars (rr_cur / rr_old).
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_update_p_device(const Grid& grid,
                      typename Grid::template Field<T,
                                                    1>& p,
                      typename Grid::template Field<T,
                                                    1>& r,
                      carbon::ReductionResult<T>& rr_cur,
                      carbon::ReductionResult<T>& rr_old,
                      bool& first_pair,
                      std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::compute(
      grid,
      [&p, &r, &rr_cur, &rr_old, &first_pair](carbon::KernelLoader& loader) {
        auto p_p = loader.read_write(p);
        const auto r_p = loader.read(r);
        const auto cur = loader.read_scalar(rr_cur);
        const auto old = loader.read_scalar(rr_old);
        const bool first = first_pair;
        return [p_p, r_p, cur, old, first] CARBON_HOST_DEVICE(Span s, Idx idx) -> void {
          const T beta = first ? T{0} : (cur.value() / old.value());
          p_p.write(s, idx, 0, r_p.read(s, idx, 0) + beta * p_p.read(s, idx, 0));
        };
      },
      std::move(name));
}

// x += alpha p, r -= alpha s with alpha = rr_cur / pAp.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_update_x_r_device(const Grid& grid,
                        typename Grid::template Field<T,
                                                      1>& u,
                        typename Grid::template Field<T,
                                                      1>& r,
                        typename Grid::template Field<T,
                                                      1>& p,
                        typename Grid::template Field<T,
                                                      1>& s_field,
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

// Fused axpy + rTr with device alpha.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_fused_update_x_r_rTr_device(const Grid& grid,
                                  typename Grid::template Field<T,
                                                                1>& u,
                                  typename Grid::template Field<T,
                                                                1>& r,
                                  typename Grid::template Field<T,
                                                                1>& p,
                                  typename Grid::template Field<T,
                                                                1>& s_field,
                                  carbon::ReductionResult<T>& rr_cur,
                                  carbon::ReductionResult<T>& pAp,
                                  carbon::ReductionResult<T>& rTr,
                                  std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&u, &r, &p, &s_field, &rr_cur, &pAp](carbon::KernelLoader& loader) {
        auto x_p = loader.read_write(u);
        auto r_p = loader.read_write(r);
        const auto p_p = loader.read(p);
        const auto s_p = loader.read(s_field);
        const auto cur = loader.read_scalar(rr_cur);
        const auto pap = loader.read_scalar(pAp);
        return [x_p, r_p, p_p, s_p, cur, pap] CARBON_HOST_DEVICE(Span s, Idx idx) -> double {
          const T alpha = cur.value() / pap.value();
          x_p.write(s, idx, 0, x_p.read(s, idx, 0) + alpha * p_p.read(s, idx, 0));
          const T rn = r_p.read(s, idx, 0) - alpha * s_p.read(s, idx, 0);
          r_p.write(s, idx, 0, rn);
          return rn * rn;
        };
      },
      rTr, carbon::reduce::Sum<T>{}, std::move(name));
}

template <typename Grid,
          typename T>
auto
append_iteration_device(carbon::Skeleton& sk,
                        Grid& grid,
                        typename Grid::template Field<T,
                                                      1>& u,
                        typename Grid::template Field<T,
                                                      1>& r,
                        typename Grid::template Field<T,
                                                      1>& p,
                        typename Grid::template Field<T,
                                                      1>& s_field,
                        T invh2,
                        carbon::ReductionResult<T>& rr_cur,
                        carbon::ReductionResult<T>& rr_old,
                        carbon::ReductionResult<T>& pAp,
                        bool& first_pair,
                        bool fused) -> void {
  sk.add(build_update_p_device<Grid, T>(grid, p, r, rr_cur, rr_old, first_pair, "p:=r+beta*p"));
  if (fused) {
    sk.add(build_fused_matvec_pAp<Grid, T>(grid, p, s_field, invh2, pAp, "s:=Ap,<p,s>"));
    sk.add(build_fused_update_x_r_rTr_device<Grid, T>(grid, u, r, p, s_field, rr_cur, pAp, rr_old,
                                                      "x+=ap;r-=as,<r,r>"));
  } else {
    sk.add(build_matvec<Grid, T>(grid, p, s_field, invh2, "s:=Ap"));
    sk.add(build_reduce_pAp<Grid, T>(grid, p, s_field, pAp, "pAp:=<p,s>"));
    sk.add(build_update_x_r_device<Grid, T>(grid, u, r, p, s_field, rr_cur, pAp, "x+=ap;r-=as"));
    sk.add(build_reduce_rTr<Grid, T>(grid, r, rr_old, "delta:=<r,r>"));
  }
}

// y := x + beta * y (host beta) — used by Chronopoulos / pipelined.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_axpy_beta_host(const Grid& grid,
                     typename Grid::template Field<T,
                                                   1>& y,
                     typename Grid::template Field<T,
                                                   1>& x,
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

template <typename Grid,
          typename T>
[[nodiscard]] auto
build_update_x_r_host(const Grid& grid,
                      typename Grid::template Field<T,
                                                    1>& u,
                      typename Grid::template Field<T,
                                                    1>& r,
                      typename Grid::template Field<T,
                                                    1>& p,
                      typename Grid::template Field<T,
                                                    1>& s_field,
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

template <typename Grid,
          typename T>
[[nodiscard]] auto
build_reduce_wr(const Grid& grid,
                typename Grid::template Field<T,
                                              1>& w,
                typename Grid::template Field<T,
                                              1>& r,
                carbon::ReductionResult<T>& dst,
                std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&w, &r](carbon::KernelLoader& loader) {
        const auto w_p = loader.read(w);
        const auto r_p = loader.read(r);
        return [w_p, r_p] CARBON_HOST_DEVICE(Span s, Idx idx) -> double {
          return w_p.read(s, idx, 0) * r_p.read(s, idx, 0);
        };
      },
      dst, carbon::reduce::Sum<T>{}, std::move(name));
}

// Pipelined step (device α/β): z,s,p updates + x+=αp; r-=αs; w-=αz.
// Returns α / n_global so the Sum reduction stashes α in alpha_out for the next step.
template <typename Grid,
          typename T>
[[nodiscard]] auto
build_pipe_step_device(const Grid& grid,
                       typename Grid::template Field<T,
                                                     1>& u,
                       typename Grid::template Field<T,
                                                     1>& r,
                       typename Grid::template Field<T,
                                                     1>& w,
                       typename Grid::template Field<T,
                                                     1>& p,
                       typename Grid::template Field<T,
                                                     1>& s_field,
                       typename Grid::template Field<T,
                                                     1>& q,
                       typename Grid::template Field<T,
                                                     1>& z,
                       carbon::ReductionResult<T>& gamma_cur,
                       carbon::ReductionResult<T>& gamma_old,
                       carbon::ReductionResult<T>& delta,
                       carbon::ReductionResult<T>& alpha_old,
                       carbon::ReductionResult<T>& alpha_out,
                       bool& first_iter,
                       T inv_n_global,
                       std::string name) -> carbon::Kernel {
  using Span = typename Grid::Span;
  using Idx = typename Grid::Idx;
  return carbon::Kernel::reduce<T>(
      grid,
      [&u, &r, &w, &p, &s_field, &q, &z, &gamma_cur, &gamma_old, &delta, &alpha_old, &first_iter,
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
        const bool first = first_iter;
        return [x_p, r_p, w_p, p_p, s_p, z_p, q_p, g_cur, g_old, dlt, a_old, first,
                inv_n_global] CARBON_HOST_DEVICE(Span s, Idx idx) -> T {
          const T gamma = g_cur.value();
          const T del = dlt.value();
          const T beta = first ? T{0} : (gamma / g_old.value());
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

template <typename Grid,
          typename T>
auto
append_pipe_iteration_device(carbon::Skeleton& sk,
                             Grid& grid,
                             typename Grid::template Field<T,
                                                           1>& u,
                             typename Grid::template Field<T,
                                                           1>& r,
                             typename Grid::template Field<T,
                                                           1>& w,
                             typename Grid::template Field<T,
                                                           1>& p,
                             typename Grid::template Field<T,
                                                           1>& s_field,
                             typename Grid::template Field<T,
                                                           1>& q,
                             typename Grid::template Field<T,
                                                           1>& z,
                             T invh2,
                             carbon::ReductionResult<T>& gamma_cur,
                             carbon::ReductionResult<T>& gamma_old,
                             carbon::ReductionResult<T>& delta,
                             carbon::ReductionResult<T>& alpha_old,
                             carbon::ReductionResult<T>& alpha_out,
                             bool& first_iter,
                             T inv_n_global) -> void {
  // γ,δ independent of q:=Aw → OCC / multi-stream can overlap reduce with matvec.
  sk.add(build_reduce_rTr<Grid, T>(grid, r, gamma_cur, "gamma:=<r,r>"));
  sk.add(build_reduce_wr<Grid, T>(grid, w, r, delta, "delta:=<w,r>"));
  sk.add(build_matvec<Grid, T>(grid, w, q, invh2, "q:=Aw"));
  sk.add(build_pipe_step_device<Grid, T>(grid, u, r, w, p, s_field, q, z, gamma_cur, gamma_old,
                                         delta, alpha_old, alpha_out, first_iter, inv_n_global,
                                         "pipe_step(alpha)"));
}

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

template <typename Grid,
          typename T>
auto
run_cg_pair(Grid& grid,
            carbon::System& sys,
            const Options& opts,
            const RunContext& ctx,
            carbon::OverlapMode overlap_mode) -> int {
  using Field = typename Grid::template Field<T, 1>;
  const int world_rank = ctx.world_rank;
  if (sys.gpu_group().size() > 1U) {
    CARBON_LOG_ERROR(
        "cg_experiments[dense]: --impl {} needs one GPU per process (got {} local GPUs)",
        impl_name(opts.impl), sys.gpu_group().size());
    return EXIT_FAILURE;
  }

  Field u = grid.template newField<T, 1>(carbon::MemorySide::Device, "u");
  Field b = grid.template newField<T, 1>(carbon::MemorySide::Device, "b");
  Field p = grid.template newField<T, 1>(carbon::MemorySide::Device, "p");
  Field r = grid.template newField<T, 1>(carbon::MemorySide::Device, "r");
  Field s_field = grid.template newField<T, 1>(carbon::MemorySide::Device, "s");

  constexpr T invh2 = T{1};
  bool first_half = true;
  bool never_first = false;
  carbon::ReductionResult<T> pAp(sys);
  carbon::ReductionResult<T> rr0(sys);
  carbon::ReductionResult<T> rr1(sys);
  carbon::Stream stream = sys.stream();
  const carbon::Skeleton::Options iter_opts(
      overlap_mode, opts.hp_halo ? carbon::StreamPriority::High : carbon::StreamPriority::Normal);

  carbon::Skeleton init(sys);
  init.add(build_set_const<Grid, T>(grid, b, T{0}, "set_b=0"));
  init.add(build_set_const<Grid, T>(grid, p, T{0}, "set_p=0"));
  init.add(build_set_const<Grid, T>(grid, r, T{0}, "set_r=0"));
  init.add(build_set_const<Grid, T>(grid, s_field, T{0}, "set_s=0"));
  init.add(build_init_u<Grid, T>(grid, u, opts.bd_min, opts.bd_max, "init_u"));
  init.add(build_init_r<Grid, T>(grid, r, u, b, "init_r"));
  init.add(build_matvec<Grid, T>(grid, u, s_field, invh2, "s:=Ax"));
  init.add(build_axpy_minus<Grid, T>(grid, r, s_field, "r-=s"));
  init.add(build_reduce_rTr<Grid, T>(grid, r, rr0, "delta:=<r,r>"));
  init.add(build_copy_p_from_r<Grid, T>(grid, p, r, "p:=r"));
  init.compile();

  carbon::Skeleton iter_pair(sys, iter_opts);
  const bool fused = is_fused_impl(opts.impl);
  append_iteration_device<Grid, T>(iter_pair, grid, u, r, p, s_field, invh2, rr0, rr1, pAp,
                                   first_half, fused);
  append_iteration_device<Grid, T>(iter_pair, grid, u, r, p, s_field, invh2, rr1, rr0, pAp,
                                   never_first, fused);
  iter_pair.compile();

  if (world_rank == 0) {
    CARBON_LOG_INFO(
        "cg_experiments[dense]: impl={} overlap={} hp_halo={} max_iter={} warmup={} "
        "reps={} x {}",
        impl_name(opts.impl), overlap_mode_name(overlap_mode), opts.hp_halo, opts.max_iter,
        opts.warmup, opts.reps, opts.iters_per_rep);
    if (opts.dump_dot) {
      CARBON_LOG_INFO("cg_experiments[dense]: --- iter_pair DAG ---\n{}",
                      iter_pair.export_dot("cg_iter_pair"));
    }
    if (!opts.dot_out_prefix.empty()) {
      const auto export_one = [&](carbon::Skeleton& sk, const char* tag) {
        const std::string base = opts.dot_out_prefix + "_" + tag;
        (void)sk.export_launch_matrix_dot_file(base + ".dot", std::string{"cg_"} + tag);
        (void)sk.export_streams_dot_file(base + "_streams.dot", std::string{"cg_"} + tag);
        (void)sk.export_launch_order_file(base + ".txt");
      };
      export_one(init, "init");
      export_one(iter_pair, "iter_pair");
    }
  }

  init.run();
  init.wait();
  rr0.sync(stream);
  stream.wait();
  const double delta_init = static_cast<double>(rr0.host_value());
  const double r0_norm = std::sqrt(std::max(0.0, delta_init));
  const double abs_target = std::max(opts.tol_abs, opts.tol_rel * r0_norm);
  if (world_rank == 0) {
    CARBON_LOG_INFO("cg_experiments[dense]: ||r_0|| = {:.6e}, target ||r|| = {:.6e}", r0_norm,
                    abs_target);
  }

  double delta_new_h = delta_init;
  size_t iter = 0;
  bool converged = (r0_norm <= abs_target);
  std::vector<double> iteration_ms;
  const auto run_pair = [&]() {
    iter_pair.run();
    first_half = false;
  };

  {
    const size_t pairs = opts.warmup / 2U;
    for (size_t i = 0; i < pairs && !converged; ++i) {
      run_pair();
      iter += 2;
    }
    iter_pair.wait();
    rr0.sync(stream);
    stream.wait();
    delta_new_h = static_cast<double>(rr0.host_value());
  }

  for (int64_t rep = 0; rep < opts.reps && !converged; ++rep) {
    const auto t0 = std::chrono::steady_clock::now();
    const size_t pairs = opts.iters_per_rep / 2U;
    for (size_t i = 0; i < pairs; ++i) {
      run_pair();
    }
    iter_pair.wait();
    rr0.sync(stream);
    stream.wait();
    delta_new_h = static_cast<double>(rr0.host_value());
    iter += opts.iters_per_rep;
    const auto t1 = std::chrono::steady_clock::now();
    const double rep_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double per_iter = rep_ms / static_cast<double>(opts.iters_per_rep);
    for (size_t i = 0; i < opts.iters_per_rep; ++i) {
      iteration_ms.push_back(per_iter);
    }
    const double r_norm = std::sqrt(std::max(0.0, delta_new_h));
    converged = (r_norm <= abs_target);
    if (world_rank == 0) {
      CARBON_LOG_INFO("cg_experiments[dense]: rep {}/{}  ||r||={:.6e}  {:.3f} ms/iter", rep + 1,
                      opts.reps, r_norm, per_iter);
    }
  }

  const double final_r_norm = std::sqrt(std::max(0.0, delta_new_h));
  if (world_rank == 0 && !iteration_ms.empty()) {
    const SampleStats stats = compute_sample_stats(iteration_ms);
    const double total_ms = std::accumulate(iteration_ms.begin(), iteration_ms.end(), 0.0);
    const double mdofs = static_cast<double>(opts.nx) * static_cast<double>(opts.ny) *
                         static_cast<double>(opts.nz) * static_cast<double>(stats.n) /
                         (total_ms * 1.0e3);
    std::cout << "MDOFS=" << mdofs << " ITER_MS=" << stats.median << std::endl;
  }
  if (!opts.report_path.empty() && world_rank == 0) {
    CgResults res;
    res.iterations = iter;
    res.converged = converged;
    res.r0_norm = r0_norm;
    res.final_r_norm = final_r_norm;
    res.iteration_ms = iteration_ms;
    if (!write_cg_report(opts, ctx, sys, overlap_mode_name(overlap_mode), res)) {
      return EXIT_FAILURE;
    }
  }
  if (world_rank == 0) {
    CARBON_LOG_INFO("cg_experiments[dense]: done iter={} converged={} ||r||={:.6e}", iter,
                    converged, final_r_norm);
  }
  if (iter >= opts.max_iter || converged) {
    return EXIT_SUCCESS;
  }
  return (final_r_norm <= abs_target) ? EXIT_SUCCESS : EXIT_FAILURE;
}

template <typename Grid,
          typename T>
auto
run_cg_chronopoulos(Grid& grid,
                    carbon::System& sys,
                    const Options& opts,
                    const RunContext& ctx,
                    carbon::OverlapMode overlap_mode) -> int {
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
  carbon::ReductionResult<T> gamma_rr(sys);
  carbon::ReductionResult<T> delta_wr(sys);
  carbon::Stream stream = sys.stream();
  const carbon::Skeleton::Options iter_opts(
      overlap_mode, opts.hp_halo ? carbon::StreamPriority::High : carbon::StreamPriority::Normal);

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
  init.add(build_reduce_rTr<Grid, T>(grid, r, gamma_rr, "gamma:=<r,r>"));
  init.add(build_reduce_wr<Grid, T>(grid, w, r, delta_wr, "delta:=<w,r>"));
  init.compile();

  // Chronopoulos–Gear body: p,s updates → x,r → w:=Ar → (γ,δ) combined sync point.
  carbon::Skeleton iter(sys, iter_opts);
  iter.add(build_axpy_beta_host<Grid, T>(grid, p, r, beta, "p:=r+beta*p"));
  iter.add(build_axpy_beta_host<Grid, T>(grid, s_field, w, beta, "s:=w+beta*s"));
  iter.add(build_update_x_r_host<Grid, T>(grid, u, r, p, s_field, alpha, "x+=ap;r-=as"));
  iter.add(build_matvec<Grid, T>(grid, r, w, invh2, "w:=Ar"));
  iter.add(build_reduce_rTr<Grid, T>(grid, r, gamma_rr, "gamma:=<r,r>"));
  iter.add(build_reduce_wr<Grid, T>(grid, w, r, delta_wr, "delta:=<w,r>"));
  iter.compile();

  if (world_rank == 0) {
    CARBON_LOG_INFO(
        "cg_experiments[dense]: impl={} overlap={} hp_halo={} max_iter={} warmup={} "
        "reps={} x {}",
        impl_name(opts.impl), overlap_mode_name(overlap_mode), opts.hp_halo, opts.max_iter,
        opts.warmup, opts.reps, opts.iters_per_rep);
    if (opts.dump_dot) {
      CARBON_LOG_INFO("cg_experiments[dense]: --- chronopoulos iter DAG ---\n{}",
                      iter.export_dot("cg_chronopoulos"));
    }
    if (!opts.dot_out_prefix.empty()) {
      const std::string base = opts.dot_out_prefix + "_iter";
      (void)iter.export_launch_matrix_dot_file(base + ".dot", "cg_chronopoulos");
      (void)iter.export_streams_dot_file(base + "_streams.dot", "cg_chronopoulos");
      (void)iter.export_launch_order_file(base + ".txt");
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
  if (!update_chronopoulos_scalars(gamma0_t, delta0_t, gamma_old, alpha, beta,
                                   /*first_iter=*/true)) {
    CARBON_LOG_ERROR("cg_experiments[dense]: chronopoulos init scalars failed");
    return EXIT_FAILURE;
  }
  if (world_rank == 0) {
    CARBON_LOG_INFO("cg_experiments[dense]: ||r_0|| = {:.6e}, target ||r|| = {:.6e}", r0_norm,
                    abs_target);
  }

  double gamma_h = gamma0;
  size_t iter_count = 0;
  bool converged = (r0_norm <= abs_target);
  // Init already seeded α,β,γ_old for the first body step; subsequent updates use the
  // recurrence (first_iter=false).
  std::vector<double> iteration_ms;

  const auto one_iter = [&]() -> bool {
    iter.run();
    iter.wait();
    gamma_rr.sync(stream);
    delta_wr.sync(stream);
    stream.wait();
    const T gamma_t = gamma_rr.host_value();
    const T delta_t = delta_wr.host_value();
    gamma_h = static_cast<double>(gamma_t);
    // Scalars for the *next* iteration (Alg. 2 uses γ_{i+1}, δ after the matvec).
    if (!update_chronopoulos_scalars(gamma_t, delta_t, gamma_old, alpha, beta,
                                     /*first_iter=*/false)) {
      if (world_rank == 0) {
        CARBON_LOG_ERROR("cg_experiments[dense]: chronopoulos scalar update failed at iter {}",
                         iter_count);
      }
      return false;
    }
    ++iter_count;
    return true;
  };

  for (; iter_count < opts.warmup && !converged;) {
    if (!one_iter()) {
      return EXIT_FAILURE;
    }
    converged = (std::sqrt(std::max(0.0, gamma_h)) <= abs_target);
  }

  for (int64_t rep = 0; rep < opts.reps && !converged; ++rep) {
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < opts.iters_per_rep; ++i) {
      if (!one_iter()) {
        return EXIT_FAILURE;
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double rep_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double per_iter = rep_ms / static_cast<double>(opts.iters_per_rep);
    for (size_t i = 0; i < opts.iters_per_rep; ++i) {
      iteration_ms.push_back(per_iter);
    }
    const double r_norm = std::sqrt(std::max(0.0, gamma_h));
    converged = (r_norm <= abs_target);
    if (world_rank == 0) {
      CARBON_LOG_INFO("cg_experiments[dense]: rep {}/{}  ||r||={:.6e}  {:.3f} ms/iter", rep + 1,
                      opts.reps, r_norm, per_iter);
    }
  }

  const double final_r_norm = std::sqrt(std::max(0.0, gamma_h));
  if (world_rank == 0 && !iteration_ms.empty()) {
    const SampleStats stats = compute_sample_stats(iteration_ms);
    const double total_ms = std::accumulate(iteration_ms.begin(), iteration_ms.end(), 0.0);
    const double mdofs = static_cast<double>(opts.nx) * static_cast<double>(opts.ny) *
                         static_cast<double>(opts.nz) * static_cast<double>(stats.n) /
                         (total_ms * 1.0e3);
    std::cout << "MDOFS=" << mdofs << " ITER_MS=" << stats.median << std::endl;
  }
  if (!opts.report_path.empty() && world_rank == 0) {
    CgResults res;
    res.iterations = iter_count;
    res.converged = converged;
    res.r0_norm = r0_norm;
    res.final_r_norm = final_r_norm;
    res.iteration_ms = iteration_ms;
    if (!write_cg_report(opts, ctx, sys, overlap_mode_name(overlap_mode), res)) {
      return EXIT_FAILURE;
    }
  }
  if (world_rank == 0) {
    CARBON_LOG_INFO("cg_experiments[dense]: done iter={} converged={} ||r||={:.6e}", iter_count,
                    converged, final_r_norm);
  }
  if (iter_count >= opts.max_iter || converged) {
    return EXIT_SUCCESS;
  }
  return (final_r_norm <= abs_target) ? EXIT_SUCCESS : EXIT_FAILURE;
}

template <typename Grid,
          typename T>
auto
run_cg_pipelined(Grid& grid,
                 carbon::System& sys,
                 const Options& opts,
                 const RunContext& ctx,
                 carbon::OverlapMode overlap_mode) -> int {
  using Field = typename Grid::template Field<T, 1>;
  const int world_rank = ctx.world_rank;
  if (sys.gpu_group().size() > 1U) {
    CARBON_LOG_ERROR(
        "cg_experiments[dense]: --impl pipelined needs one GPU per process (got {} local GPUs)",
        sys.gpu_group().size());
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
  // first_half: β=0 / α=γ/δ on the first step of the first pair only.
  bool first_half = true;
  bool never_first = false;

  carbon::ReductionResult<T> gamma0(sys);
  carbon::ReductionResult<T> gamma1(sys);
  carbon::ReductionResult<T> delta(sys);
  carbon::ReductionResult<T> alpha0(sys);
  carbon::ReductionResult<T> alpha1(sys);
  carbon::ReductionResult<T> resid(sys);
  carbon::Stream stream = sys.stream();
  const carbon::Skeleton::Options iter_opts(
      overlap_mode, opts.hp_halo ? carbon::StreamPriority::High : carbon::StreamPriority::Normal);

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
  init.add(build_reduce_rTr<Grid, T>(grid, r, gamma0, "gamma0:=<r,r>"));
  init.compile();

  // One Skeleton, two unrolled pipelined steps (γ/α ping-pong). Each step is
  // γ,δ,q:=Aw + a single fused pipe_step kernel (device α/β, no host sync).
  carbon::Skeleton iter_pair(sys, iter_opts);
  append_pipe_iteration_device<Grid, T>(iter_pair, grid, u, r, w, p, s_field, q, z, invh2, gamma0,
                                        gamma1, delta, alpha1, alpha0, first_half, inv_n_global);
  append_pipe_iteration_device<Grid, T>(iter_pair, grid, u, r, w, p, s_field, q, z, invh2, gamma1,
                                        gamma0, delta, alpha0, alpha1, never_first, inv_n_global);
  iter_pair.compile();

  if (world_rank == 0) {
    CARBON_LOG_INFO(
        "cg_experiments[dense]: impl={} overlap={} hp_halo={} max_iter={} warmup={} "
        "reps={} x {}",
        impl_name(opts.impl), overlap_mode_name(overlap_mode), opts.hp_halo, opts.max_iter,
        opts.warmup, opts.reps, opts.iters_per_rep);
    if (opts.dump_dot) {
      CARBON_LOG_INFO("cg_experiments[dense]: --- pipelined iter_pair DAG ---\n{}",
                      iter_pair.export_dot("cg_pipe_pair"));
    }
    if (!opts.dot_out_prefix.empty()) {
      const std::string base = opts.dot_out_prefix + "_iter_pair";
      (void)iter_pair.export_launch_matrix_dot_file(base + ".dot", "cg_pipe_pair");
      (void)iter_pair.export_streams_dot_file(base + "_streams.dot", "cg_pipe_pair");
      (void)iter_pair.export_launch_order_file(base + ".txt");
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
    CARBON_LOG_INFO("cg_experiments[dense]: ||r_0|| = {:.6e}, target ||r|| = {:.6e}", r0_norm,
                    abs_target);
  }

  double gamma_h = gamma_init;
  size_t iter_count = 0;
  bool converged = (r0_norm <= abs_target);
  std::vector<double> iteration_ms;

  const auto run_pair = [&]() {
    iter_pair.run();
    first_half = false;
  };

  const auto sync_true_residual = [&]() {
    carbon::Skeleton norm(sys);
    norm.add(build_reduce_rTr<Grid, T>(grid, r, resid, "resid:=<r,r>"));
    norm.compile();
    norm.run();
    norm.wait();
    resid.sync(stream);
    stream.wait();
    gamma_h = static_cast<double>(resid.host_value());
  };

  {
    const size_t pairs = opts.warmup / 2U;
    for (size_t i = 0; i < pairs && !converged; ++i) {
      run_pair();
      iter_count += 2;
    }
    iter_pair.wait();
    sync_true_residual();
  }

  for (int64_t rep = 0; rep < opts.reps && !converged; ++rep) {
    const auto t0 = std::chrono::steady_clock::now();
    const size_t pairs = opts.iters_per_rep / 2U;
    for (size_t i = 0; i < pairs; ++i) {
      run_pair();
    }
    iter_pair.wait();
    iter_count += opts.iters_per_rep;
    sync_true_residual();
    const auto t1 = std::chrono::steady_clock::now();
    const double rep_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double per_iter = rep_ms / static_cast<double>(opts.iters_per_rep);
    for (size_t i = 0; i < opts.iters_per_rep; ++i) {
      iteration_ms.push_back(per_iter);
    }
    const double r_norm = std::sqrt(std::max(0.0, gamma_h));
    converged = (r_norm <= abs_target);
    if (world_rank == 0) {
      CARBON_LOG_INFO("cg_experiments[dense]: rep {}/{}  ||r||={:.6e}  {:.3f} ms/iter", rep + 1,
                      opts.reps, r_norm, per_iter);
    }
  }

  const double final_r_norm = std::sqrt(std::max(0.0, gamma_h));
  if (world_rank == 0 && !iteration_ms.empty()) {
    const SampleStats stats = compute_sample_stats(iteration_ms);
    const double total_ms = std::accumulate(iteration_ms.begin(), iteration_ms.end(), 0.0);
    const double mdofs = static_cast<double>(opts.nx) * static_cast<double>(opts.ny) *
                         static_cast<double>(opts.nz) * static_cast<double>(stats.n) /
                         (total_ms * 1.0e3);
    std::cout << "MDOFS=" << mdofs << " ITER_MS=" << stats.median << std::endl;
  }
  if (!opts.report_path.empty() && world_rank == 0) {
    CgResults res;
    res.iterations = iter_count;
    res.converged = converged;
    res.r0_norm = r0_norm;
    res.final_r_norm = final_r_norm;
    res.iteration_ms = iteration_ms;
    if (!write_cg_report(opts, ctx, sys, overlap_mode_name(overlap_mode), res)) {
      return EXIT_FAILURE;
    }
  }
  if (world_rank == 0) {
    CARBON_LOG_INFO("cg_experiments[dense]: done iter={} converged={} ||r||={:.6e}", iter_count,
                    converged, final_r_norm);
  }
  if (iter_count >= opts.max_iter || converged) {
    return EXIT_SUCCESS;
  }
  return (final_r_norm <= abs_target) ? EXIT_SUCCESS : EXIT_FAILURE;
}

template <typename Grid,
          typename T>
auto
run_cg(Grid& grid,
       carbon::System& sys,
       const Options& opts,
       std::string_view /*grid_tag*/,
       const RunContext& ctx) -> int {
  const auto overlap_opt = parse_overlap_mode(opts.overlap_raw);
  if (!overlap_opt) {
    CARBON_LOG_ERROR("cg_experiments: unknown --overlap '{}'", opts.overlap_raw);
    return EXIT_FAILURE;
  }
  const carbon::OverlapMode overlap_mode = *overlap_opt;
  switch (opts.impl) {
    case Impl::Single:
    case Impl::SingleFused:
      return run_cg_pair<Grid, T>(grid, sys, opts, ctx, overlap_mode);
    case Impl::Chronopoulos:
      return run_cg_chronopoulos<Grid, T>(grid, sys, opts, ctx, overlap_mode);
    case Impl::Pipelined:
      return run_cg_pipelined<Grid, T>(grid, sys, opts, ctx, overlap_mode);
  }
  return EXIT_FAILURE;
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

  // Device-scalar reads (single / single_fused) are root-GPU only — one GPU per
  // process. chronopoulos / pipelined may use every visible GPU.
  const auto make_local_gpus = [&]() -> std::vector<carbon::detail::Gpu> {
    std::vector<carbon::detail::Gpu> gpus = carbon::get_all_devices();
    if (needs_device_scalar(opts.impl)) {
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
  // Dense under MPI is a z-slab across ranks; each rank uses its local GPU group.
  carbon::System sys =
      (world_size > 1) ? carbon::System(distributed) : carbon::System(make_local_gpus());
#else
  carbon::System sys(make_local_gpus());
  const int world_size = 1;
  const int world_rank = 0;
#endif

  if (sys.gpu_group().size() == 0U) {
    CARBON_LOG_ERROR("cg_experiments: no devices visible");
    return EXIT_FAILURE;
  }
  if (needs_device_scalar(opts.impl) && world_rank == 0 && carbon::get_all_devices().size() > 1U &&
      world_size == 1) {
    CARBON_LOG_INFO(
        "cg_experiments: --impl {} uses 1 GPU (device scalars are root-GPU only); "
        "set CUDA_VISIBLE_DEVICES to pick a different one",
        impl_name(opts.impl));
  }

  RunContext ctx;
  ctx.world_size = world_size;
  ctx.world_rank = world_rank;

  const carbon::int64_3d global{opts.nx, opts.ny, opts.nz};
  carbon::Stencil stencil(
      std::vector<carbon::int32_3d>{
          {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}},
      /*remove_center=*/true);

  try {
    carbon::Dense dense(sys, global, stencil);
    if (opts.precision == Precision::Single) {
      return run_cg<carbon::Dense, float>(dense, sys, opts, "dense", ctx);
    }
    return run_cg<carbon::Dense, double>(dense, sys, opts, "dense", ctx);
  } catch (const std::exception& e) {
    CARBON_LOG_ERROR("cg_experiments: failed: {}", e.what());
    return EXIT_FAILURE;
  }
}
