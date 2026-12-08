#pragma once

// Fused LBM step + density splat for render_wind_tunnel.
//
// make_iteration_render_loader returns a density loader for carbon::make_density_kernel: its
// per-cell callable runs the same pull / collide / write step as
// carbon::bench::lbm::make_iteration_kernel and then returns a render scalar computed from
// the macroscopic moments it already holds in registers, so the frame is splatted in the
// same launch as the step. The benchmark's kernels are reused read-only; the per-cell body
// below is a copy of make_iteration_kernel's, kept separate so the benchmark's hot kernel
// is untouched. render_wind_tunnel --render-bench checks that both produce the same f_out.
//
// make_population_render_loader is the cheapest unfused alternative: a Map read of the
// populations at the cell, moments, the same epilogue. It is the baseline the fused path
// has to beat.
//
// Epilogue is a device-callable functor
//   float operator()(Span, Idx, Real rho, Real ux, Real uy, Real uz) const
// returning the splat density for one Bulk cell (0 skips the cell).
//
// Loaders and per-cell bodies are named functors rather than lambdas: nvcc rejects an
// extended __host__ __device__ lambda inside a function with a deduced return type.

#include "cell_type.h"
#include "lbm_kernels.h"

#include <carbon/cuda_annotation.h>
#include <carbon/kernel.h>

#include <stdint.h>

#include <type_traits>

namespace carbon::examples::wind_tunnel {

template <typename Span,
          typename Idx,
          typename Lattice,
          typename Collision,
          typename Real,
          typename Fin,
          typename Fout,
          typename Cell,
          typename Epilogue>
struct IterationRenderOp {
  Fin fin;
  Fout fout;
  Cell cell;
  Real omega;
  Epilogue epilogue;

  CARBON_HOST_DEVICE auto
  operator()(Span s,
             Idx idx) const -> float {
    using ::carbon::bench::lbm::Classification;
    const int32_t packed = cell.read(s, idx, 0);
    if (::carbon::bench::lbm::classification_of(packed) != Classification::Bulk) {
      return 0.0F;
    }
    const uint32_t wall_bits = ::carbon::bench::lbm::wall_bits_of(packed);

    Real pop[Lattice::Q];
    if (!::carbon::bench::lbm::pull_wall_free<Lattice>(fin, s, idx, wall_bits, pop)) {
#pragma unroll
      for (int q = 0; q < Lattice::Q; ++q) {
        if (q == Lattice::kCenter) {
          pop[q] = fin.read(s, idx, q);
          continue;
        }
        const ::carbon::int8_3d off = ::carbon::bench::lbm::pull_offset<Lattice>(q);
        if (wall_bits & (1U << static_cast<uint32_t>(q))) {
          const int oq = Lattice::opp(q);
          pop[q] = fin.read(s, idx, oq) + fin.read_pull(s, idx, off, oq);
        } else {
          pop[q] = fin.read_pull(s, idx, off, q);
        }
      }
    }

    Real rho = 0.0F;
    Real mx = 0.0F;
    Real my = 0.0F;
    Real mz = 0.0F;
#pragma unroll
    for (int q = 0; q < Lattice::Q; ++q) {
      const auto cq = Lattice::c(q);
      rho += pop[q];
      mx += static_cast<Real>(cq.x) * pop[q];
      my += static_cast<Real>(cq.y) * pop[q];
      mz += static_cast<Real>(cq.z) * pop[q];
    }
    const Real inv_rho = 1.0F / rho;
    const Real ux = mx * inv_rho;
    const Real uy = my * inv_rho;
    const Real uz = mz * inv_rho;

    Collision::template apply<Lattice>(omega, rho, ux, uy, uz, pop);

#pragma unroll
    for (int q = 0; q < Lattice::Q; ++q) {
      fout.write(s, idx, q, pop[q]);
    }
    return epilogue(s, idx, rho, ux, uy, uz);
  }
};

template <typename Grid, typename Lattice, typename Collision, typename Real, typename Epilogue>
struct IterationRenderLoader {
  using PopField = typename Grid::template Field<Real, Lattice::Q>;
  using CellField = typename Grid::template Field<int32_t, 1>;

  PopField* f_in;
  PopField* f_out;
  CellField* cell_field;
  ::carbon::bench::lbm::LbmParameters<Real> params;
  ::carbon::StencilSemantic semantic;
  Epilogue epilogue;

  auto
  operator()(::carbon::KernelLoader& loader) const {
    const auto fin = loader.read_stencil(
        *f_in, ::carbon::bench::lbm::make_lattice_population_stencil<Lattice>(), semantic);
    const auto fout = loader.write(*f_out);
    const auto cell = loader.read(*cell_field);
    using Op = IterationRenderOp<typename Grid::Span, typename Grid::Idx, Lattice, Collision, Real,
                                 std::decay_t<decltype(fin)>, std::decay_t<decltype(fout)>,
                                 std::decay_t<decltype(cell)>, Epilogue>;
    return Op{fin, fout, cell, params.omega, epilogue};
  }
};

template <typename Grid,
          typename Lattice,
          typename Collision,
          typename Real,
          typename Epilogue>
[[nodiscard]] inline auto
make_iteration_render_loader(Grid& grid,
                             typename Grid::template Field<Real,
                                                           Lattice::Q>& f_in,
                             typename Grid::template Field<Real,
                                                           Lattice::Q>& f_out,
                             typename Grid::template Field<int32_t,
                                                           1>& cell_field,
                             ::carbon::bench::lbm::LbmParameters<Real> params,
                             Epilogue epilogue) -> IterationRenderLoader<Grid,
                                                                         Lattice,
                                                                         Collision,
                                                                         Real,
                                                                         Epilogue> {
  return {
      &f_in,   &f_out, &cell_field, params, ::carbon::bench::lbm::population_halo_semantic(grid),
      epilogue};
}

template <typename Span,
          typename Idx,
          typename Lattice,
          typename Real,
          typename Fin,
          typename Cell,
          typename Epilogue>
struct PopulationRenderOp {
  Fin fin;
  Cell cell;
  Epilogue epilogue;

  CARBON_HOST_DEVICE auto
  operator()(Span s,
             Idx idx) const -> float {
    using ::carbon::bench::lbm::Classification;
    const int32_t packed = cell.read(s, idx, 0);
    if (::carbon::bench::lbm::classification_of(packed) != Classification::Bulk) {
      return 0.0F;
    }
    Real rho = 0.0F;
    Real mx = 0.0F;
    Real my = 0.0F;
    Real mz = 0.0F;
#pragma unroll
    for (int q = 0; q < Lattice::Q; ++q) {
      const auto cq = Lattice::c(q);
      const Real fq = fin.read(s, idx, q);
      rho += fq;
      mx += static_cast<Real>(cq.x) * fq;
      my += static_cast<Real>(cq.y) * fq;
      mz += static_cast<Real>(cq.z) * fq;
    }
    const Real inv_rho = 1.0F / rho;
    return epilogue(s, idx, rho, mx * inv_rho, my * inv_rho, mz * inv_rho);
  }
};

template <typename Grid, typename Lattice, typename Real, typename Epilogue>
struct PopulationRenderLoader {
  using PopField = typename Grid::template Field<Real, Lattice::Q>;
  using CellField = typename Grid::template Field<int32_t, 1>;

  PopField* f;
  CellField* cell_field;
  Epilogue epilogue;

  auto
  operator()(::carbon::KernelLoader& loader) const {
    const auto fin = loader.read(*f);
    const auto cell = loader.read(*cell_field);
    using Op =
        PopulationRenderOp<typename Grid::Span, typename Grid::Idx, Lattice, Real,
                           std::decay_t<decltype(fin)>, std::decay_t<decltype(cell)>, Epilogue>;
    return Op{fin, cell, epilogue};
  }
};

template <typename Grid,
          typename Lattice,
          typename Real,
          typename Epilogue>
[[nodiscard]] inline auto
make_population_render_loader(typename Grid::template Field<Real,
                                                            Lattice::Q>& f,
                              typename Grid::template Field<int32_t,
                                                            1>& cell_field,
                              Epilogue epilogue) -> PopulationRenderLoader<Grid,
                                                                           Lattice,
                                                                           Real,
                                                                           Epilogue> {
  return {&f, &cell_field, epilogue};
}

}  // namespace carbon::examples::wind_tunnel
