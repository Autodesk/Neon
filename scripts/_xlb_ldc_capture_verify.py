"""24^3 lid-driven cavity, 20 steps, on one backend; dumps rho/u/force for cross-checking.

Exercises the Carbon capture paths that close over Warp arrays (IndicesBoundaryMasker,
MomentumTransfer, ToJAX / copy_neon_to_warp). Run once per backend, then compare:

    python carbon/scripts/_xlb_ldc_capture_verify.py warp
    python carbon/scripts/_xlb_ldc_capture_verify.py neon
    python carbon/scripts/_xlb_ldc_capture_verify.py compare
"""

import os
import sys
from pathlib import Path

import numpy as np
import warp as wp

import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.precision_policy import Precision, PrecisionPolicy
from xlb.operator.stepper.nse_stepper import IncompressibleNavierStokesStepper
from xlb.operator.boundary_condition import FullwayBounceBackBC, EquilibriumBC, HalfwayBounceBackBC
from xlb.operator.macroscopic import Macroscopic
from xlb.operator.force.momentum_transfer import MomentumTransfer

GRID_SHAPE = (24, 24, 24)
N_STEPS = 20
LID_SPEED = 0.05
OBSTACLE = (8, 14)  # solid cube [lo, hi)^3 in the cavity interior
OUT_DIR = Path("/tmp/xlb_ldc_capture_verify")
BACKENDS = {"warp": ComputeBackend.WARP, "neon": ComputeBackend.NEON}


def device_list():
    """CUDA ordinals from XLB_DEVICE_LIST (e.g. "1" or "0,1"); default: every visible GPU."""
    raw = os.environ.get("XLB_DEVICE_LIST", "")
    return [int(d) for d in raw.split(",") if d.strip()] or list(range(wp.get_cuda_device_count()))


def run(backend_name: str) -> None:
    backend = BACKENDS[backend_name]
    precision = PrecisionPolicy.FP32FP32
    velocity_set = xlb.velocity_set.D3Q19(precision_policy=precision, compute_backend=backend)
    xlb.init(velocity_set=velocity_set, default_backend=backend, default_precision_policy=precision)

    options = None
    if backend == ComputeBackend.NEON:
        from carbon import SkeletonConfig

        options = {"occ": SkeletonConfig.OCC.standard(), "device_list": device_list()}
    grid = grid_factory(GRID_SHAPE, compute_backend=backend, velocity_set=velocity_set, backend_config=options)

    box = grid.bounding_box_indices()
    box_no_edge = grid.bounding_box_indices(remove_edges=True)
    lid = box_no_edge["top"]
    walls = [box["bottom"][i] + box["left"][i] + box["right"][i] + box["front"][i] + box["back"][i] for i in range(len(grid.shape))]
    walls = np.unique(np.array(walls), axis=-1).tolist()
    # Interior obstacle: exercises the masker's interior containers, and its momentum transfer is
    # well defined on both backends (the outer walls' missing directions point out of the domain,
    # where WARP streaming wraps periodically but Carbon/Neon zero-fills).
    lo, hi = OBSTACLE
    cube = np.stack(np.meshgrid(*(np.arange(lo, hi),) * 3, indexing="ij")).reshape(3, -1).tolist()
    obstacle_bc = HalfwayBounceBackBC(indices=cube)
    boundary_conditions = [EquilibriumBC(rho=1.0, u=(LID_SPEED, 0.0, 0.0), indices=lid), FullwayBounceBackBC(indices=walls), obstacle_bc]

    stepper_kwargs = {"backend_config": options} if options is not None else {}
    stepper = IncompressibleNavierStokesStepper(
        grid=grid, boundary_conditions=boundary_conditions, collision_type="BGK", **stepper_kwargs
    )
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()

    omega = 1.0
    for t in range(N_STEPS):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, t)
        f_0, f_1 = f_1, f_0
    wp.synchronize()

    momentum = MomentumTransfer(obstacle_bc, velocity_set=velocity_set, precision_policy=precision, compute_backend=backend)
    force = np.asarray(momentum(f_0, f_1, bc_mask, missing_mask))

    rho = grid.create_field(cardinality=1, dtype=precision.store_precision)
    u = grid.create_field(cardinality=3, dtype=precision.store_precision)
    Macroscopic(compute_backend=backend, precision_policy=precision, velocity_set=velocity_set)(f_0, rho, u)
    wp.synchronize()

    if backend == ComputeBackend.NEON:
        from xlb.utils import ToJAX

        rho_np = np.asarray(ToJAX("rho", 1, GRID_SHAPE)(rho))
        u_np = np.asarray(ToJAX("u", 3, GRID_SHAPE)(u))
        mask_np = np.asarray(ToJAX("bc_mask", 1, GRID_SHAPE, store_precision=Precision.UINT8)(bc_mask))
        q = velocity_set.q
        missing_np = np.asarray(ToJAX("missing_mask", q, GRID_SHAPE, store_precision=Precision.UINT8)(missing_mask))
        f0_np = np.asarray(ToJAX("f_0", q, GRID_SHAPE)(f_0))
    else:
        rho_np, u_np, mask_np, missing_np, f0_np = rho.numpy(), u.numpy(), bc_mask.numpy(), missing_mask.numpy(), f_0.numpy()

    fluid = mask_np[0] == 0
    ux_fluid = u_np[0][fluid]
    print(f"[{backend_name}] fluid cells={int(fluid.sum())} u_x[{ux_fluid.min():.5g},{ux_fluid.max():.5g}] "
          f"rho[{rho_np[0][fluid].min():.5g},{rho_np[0][fluid].max():.5g}] force={force.tolist()}")
    ok = np.isfinite(u_np).all() and np.isfinite(rho_np).all() and ux_fluid.max() > 1e-3 and np.abs(u_np[:, fluid]).max() < 0.2
    assert ok, "LDC fields are not finite/bounded or the lid did not drive flow"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / f"{backend_name}.npz", rho=rho_np, u=u_np, bc_mask=mask_np, missing_mask=missing_np, f_0=f0_np, force=force)
    print(f"[{backend_name}] {GRID_SHAPE[0]}^3 LDC {N_STEPS} steps OK")


def compare() -> None:
    ref = np.load(OUT_DIR / "warp.npz")
    cand = np.load(OUT_DIR / "neon.npz")
    mask_equal = bool((ref["bc_mask"] == cand["bc_mask"]).all())
    missing_diff = np.argwhere(ref["missing_mask"] != cand["missing_mask"])
    print(f"missing_mask mismatches={len(missing_diff)} by direction={np.bincount(missing_diff[:, 0], minlength=ref['missing_mask'].shape[0]).tolist()}")
    mask_equal = mask_equal and len(missing_diff) == 0
    fluid = ref["bc_mask"][0] == 0
    du = float(np.abs(ref["u"][:, fluid] - cand["u"][:, fluid]).max())
    drho = float(np.abs(ref["rho"][:, fluid] - cand["rho"][:, fluid]).max())
    dforce = float(np.abs(ref["force"] - cand["force"]).max())
    df0 = np.abs(ref["f_0"] - cand["f_0"])
    for bc_id in np.unique(ref["bc_mask"][0]):
        sel = ref["bc_mask"][0] == bc_id
        print(f"  bc id {int(bc_id)}: cells={int(sel.sum())} f_0 max|diff|={float(df0[:, sel].max()):.3g}")
    print(f"bc_mask identical={mask_equal}  max|du|={du:.3g}  max|drho|={drho:.3g}  max|dforce|={dforce:.3g}")
    print(f"force warp={ref['force'].tolist()} neon={cand['force'].tolist()}")
    assert mask_equal and du < 1e-5 and drho < 1e-5 and dforce < 1e-3 * max(1.0, float(np.abs(ref["force"]).max()))
    print("OK: NEON (Carbon) matches WARP reference")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "neon"
    if mode == "compare":
        compare()
    elif mode in BACKENDS:
        run(mode)
    else:
        raise SystemExit(f"usage: {Path(__file__).name} [warp|neon|compare]")
