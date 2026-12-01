"""Verify the XLB multires stepper on carbon.Mgrid against the single-resolution NEON stepper.

Lid-driven cavity (EquilibriumBC lid + FullwayBounceBack walls, BGK) on an N^3 box:

1. A 1-level multires grid with a fused finest-level mode (FUSION_AT_FINEST and its SFV / CFV
   split variants) runs two stream+collide sub-steps per ``step()``, the same operations as the
   single-res stepper: after K steps its f_0 must equal the single-res f_0 after 2K steps.
2. NAIVE_COLLIDE_STREAM on 1 level is collide-then-stream; from an equilibrium start its
   moments after K steps equal those of the single-res stream-then-collide after K steps.
3. A 2-level grid (the finest level covers a shell next to the walls, as in
   examples/performance/mlups_3d_multires.py) must stay finite and bounded, the lid must
   drive flow on both levels, and on the refined shell u must stay close to the single-res
   run at the same physical time.

Run: scripts/xlb-test-cuda12.sh scripts/_xlb_mres_verify.py
"""

import numpy as np

import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory, multires_grid_factory
from xlb.precision_policy import PrecisionPolicy
from xlb.operator.stepper.nse_stepper import IncompressibleNavierStokesStepper
from xlb.operator.boundary_condition import FullwayBounceBackBC, EquilibriumBC
from xlb.operator.macroscopic import Macroscopic
from xlb.helper import MultiresSimulationManager
from xlb.mres_perf_optimization_type import MresPerfOptimizationType
import warp as wp

N = 32
LID = 0.05
OMEGA = 1.6
SHELL = 4


def ldc_bcs(lid, walls):
    return [EquilibriumBC(rho=1.0, u=(LID, 0.0, 0.0), indices=lid), FullwayBounceBackBC(indices=walls)]


def box_indices(grid):
    box = grid.bounding_box_indices()
    box_no_edge = grid.bounding_box_indices(remove_edges=True)
    lid = box_no_edge["top"]
    walls = [box["bottom"][i] + box["left"][i] + box["right"][i] + box["front"][i] + box["back"][i] for i in range(3)]
    return lid, np.unique(np.array(walls), axis=-1).tolist()


def single_res(velocity_set, steps):
    """Single-res NEON stepper on one GPU; returns f_0 and (rho, u) as numpy arrays."""
    options = {"device_list": [0]}
    grid = grid_factory((N, N, N), compute_backend=ComputeBackend.NEON, velocity_set=velocity_set, backend_config=options)
    stepper = IncompressibleNavierStokesStepper(grid=grid, boundary_conditions=ldc_bcs(*box_indices(grid)), collision_type="BGK", backend_config=options)
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    for t in range(steps):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, OMEGA, t)
        f_0, f_1 = f_1, f_0
    rho = grid.create_field(cardinality=1, dtype=PrecisionPolicy.FP32FP32.store_precision)
    u = grid.create_field(cardinality=3, dtype=PrecisionPolicy.FP32FP32.store_precision)
    Macroscopic(compute_backend=ComputeBackend.NEON, precision_policy=PrecisionPolicy.FP32FP32, velocity_set=velocity_set)(f_0, rho, u)
    wp.synchronize()
    return f_0.to_numpy(), rho.to_numpy(), u.to_numpy()


def shell_levels(num_levels):
    """Per-level masks: the finest levels cover a SHELL-thick layer next to the walls."""
    levels = []
    for level in range(num_levels - 1):
        n = N // 2**level
        m = np.zeros((n, n, n), dtype=np.int32)
        m[:SHELL], m[-SHELL:], m[:, :SHELL], m[:, -SHELL:], m[:, :, :SHELL], m[:, :, -SHELL:] = 1, 1, 1, 1, 1, 1
        levels.append(m)
    n = N // 2 ** (num_levels - 1)
    levels.append(np.ones((n, n, n), dtype=np.int32))
    return levels


def multires(velocity_set, num_levels, opt, steps):
    """Multires LDC; returns the simulation manager after ``steps`` coarse steps."""
    grid = multires_grid_factory(
        (N, N, N),
        velocity_set=velocity_set,
        sparsity_pattern_list=shell_levels(num_levels),
        sparsity_pattern_origins=[(0, 0, 0)] * num_levels,
    )
    lid, walls = box_indices(grid)
    lid = [lid] + [[] for _ in range(num_levels - 1)]
    walls = [walls] + [[] for _ in range(num_levels - 1)]
    sim = MultiresSimulationManager(omega_finest=OMEGA, grid=grid, boundary_conditions=ldc_bcs(lid, walls), collision_type="BGK", mres_perf_opt=opt)
    for _ in range(steps):
        sim.step()
    sim.macro(sim.f_0, sim.bc_mask, sim.rho, sim.u, streamId=0)
    wp.synchronize()
    return sim


def main() -> None:
    velocity_set = xlb.velocity_set.D3Q19(precision_policy=PrecisionPolicy.FP32FP32, compute_backend=ComputeBackend.NEON)
    xlb.init(velocity_set=velocity_set, default_backend=ComputeBackend.NEON, default_precision_policy=PrecisionPolicy.FP32FP32)
    K = 20

    fused = (
        MresPerfOptimizationType.FUSION_AT_FINEST,
        MresPerfOptimizationType.FUSION_AT_FINEST_SFV,
        MresPerfOptimizationType.FUSION_AT_FINEST_SFV_ALL,
    )

    # 1. The fused finest-level steps on one level == single-res, two sub-steps per step.
    f_ref, rho_ref, u_ref = single_res(velocity_set, 2 * K)
    for opt in fused:
        sim = multires(velocity_set, 1, opt, K)
        err = np.abs(sim.f_0.to_numpy(0) - f_ref).max()
        print(f"[1] 1-level {opt.name} vs single-res: max|df| = {err:.3g}")
        assert err < 1e-6, (opt, err)

    # 2. NAIVE_COLLIDE_STREAM on one level: same moments as single-res after K steps.
    _, rho_ref_k, u_ref_k = single_res(velocity_set, K)
    sim = multires(velocity_set, 1, MresPerfOptimizationType.NAIVE_COLLIDE_STREAM, K)
    i = slice(1, -1)
    du = np.abs(sim.u.to_numpy(0)[:, i, i, i] - u_ref_k[:, i, i, i]).max()
    drho = np.abs(sim.rho.to_numpy(0)[:, i, i, i] - rho_ref_k[:, i, i, i]).max()
    print(f"[2] 1-level NAIVE_COLLIDE_STREAM vs single-res: interior max|du| = {du:.3g}, max|drho| = {drho:.3g}")
    assert du < 1e-5 and drho < 1e-5, (du, drho)

    # 3. Two levels: K coarse steps == 2K finest steps of physical time.
    for opt in (MresPerfOptimizationType.NAIVE_COLLIDE_STREAM,) + fused:
        sim = multires(velocity_set, 2, opt, K)
        # Boundary-cell moments depend on where in the step the state is read (bounce-back
        # cells hold reversed populations), so compare fluid cells only.
        shell = shell_levels(2)[0].astype(bool)
        shell[0], shell[-1], shell[:, 0], shell[:, -1], shell[:, :, 0], shell[:, :, -1] = False, False, False, False, False, False
        u0, u1 = sim.u.to_numpy(0), sim.u.to_numpy(1)
        rho0, rho1 = sim.rho.to_numpy(0)[0], sim.rho.to_numpy(1)[0]
        coarse_fluid = rho1 > 0  # has-child cells are zeroed by the multires macroscopic
        finite = all(np.isfinite(a).all() for a in (u0, u1, rho0, rho1))
        bounded = np.abs(u0[:, shell]).max() < LID and np.abs(u1[:, coarse_fluid]).max() < LID
        rho_ok = 0.9 < rho0[shell].min() and rho0[shell].max() < 1.1 and 0.9 < rho1[coarse_fluid].min() and rho1[coarse_fluid].max() < 1.1
        speed_fine, speed_coarse = np.abs(u0[:, shell]).max(), np.abs(u1[:, coarse_fluid]).max()
        driven = speed_fine > 1e-2 and speed_coarse > 1e-3
        rel = np.linalg.norm(u0[:, shell] - u_ref[:, shell]) / np.linalg.norm(u_ref[:, shell])
        print(
            f"[3] 2-level {opt.name}: finite={finite} bounded={bounded} rho_ok={rho_ok} driven={driven} "
            f"max|u| fine={speed_fine:.4g} coarse={speed_coarse:.4g}; fine-shell rel-L2 vs single-res = {rel:.3g}"
        )
        assert finite and bounded and rho_ok and driven, opt
        assert rel < 0.05, rel
    print("OK multires stepper")


if __name__ == "__main__":
    main()
