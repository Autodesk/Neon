"""ZouHe inlet/outlet duct, 40 steps, on one backend; dumps rho/u for cross-checking.

Exercises the boundary conditions that store auxiliary data in f_1 (EncodeAuxiliaryData at
init, recovery into f_0 after every step), i.e. the stepper's read-write stencil access to
f_0. The inlet and outlet faces cross the z split between GPUs. Run once per backend:

    python carbon/scripts/_xlb_zouhe_verify.py warp
    python carbon/scripts/_xlb_zouhe_verify.py neon
    python carbon/scripts/_xlb_zouhe_verify.py compare
"""

import os
import sys
from pathlib import Path

import numpy as np
import warp as wp

import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.precision_policy import PrecisionPolicy
from xlb.operator.stepper.nse_stepper import IncompressibleNavierStokesStepper
from xlb.operator.boundary_condition import FullwayBounceBackBC, ZouHeBC
from xlb.operator.macroscopic import Macroscopic

GRID_SHAPE = (32, 16, 32)
N_STEPS = 40
INLET_SPEED = 0.02
OUT_DIR = Path("/tmp/xlb_zouhe_verify")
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
    inlet = box_no_edge["left"]
    outlet = box_no_edge["right"]
    walls = [box["bottom"][i] + box["top"][i] + box["front"][i] + box["back"][i] for i in range(len(grid.shape))]
    walls = np.unique(np.array(walls), axis=-1).tolist()
    boundary_conditions = [
        ZouHeBC("velocity", prescribed_value=(INLET_SPEED, 0.0, 0.0), indices=inlet),
        ZouHeBC("pressure", prescribed_value=1.0, indices=outlet),
        FullwayBounceBackBC(indices=walls),
    ]

    stepper_kwargs = {"backend_config": options} if options is not None else {}
    stepper = IncompressibleNavierStokesStepper(grid=grid, boundary_conditions=boundary_conditions, collision_type="BGK", **stepper_kwargs)
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()

    omega = 1.2
    for t in range(N_STEPS):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, t)
        f_0, f_1 = f_1, f_0
    wp.synchronize()

    rho = grid.create_field(cardinality=1, dtype=precision.store_precision)
    u = grid.create_field(cardinality=3, dtype=precision.store_precision)
    Macroscopic(compute_backend=backend, precision_policy=precision, velocity_set=velocity_set)(f_0, rho, u)
    wp.synchronize()

    if backend == ComputeBackend.NEON:
        from xlb.utils import ToJAX
        from xlb.precision_policy import Precision

        rho_np = np.asarray(ToJAX("rho", 1, GRID_SHAPE)(rho))
        u_np = np.asarray(ToJAX("u", 3, GRID_SHAPE)(u))
        mask_np = np.asarray(ToJAX("bc_mask", 1, GRID_SHAPE, store_precision=Precision.UINT8)(bc_mask))
    else:
        rho_np, u_np, mask_np = rho.numpy(), u.numpy(), bc_mask.numpy()

    fluid = mask_np[0] == 0
    ux = u_np[0][fluid]
    print(f"[{backend_name}] fluid cells={int(fluid.sum())} u_x[{ux.min():.5g},{ux.max():.5g}] rho[{rho_np[0][fluid].min():.5g},{rho_np[0][fluid].max():.5g}]")
    assert np.isfinite(u_np).all() and np.isfinite(rho_np).all() and ux.max() > 0.5 * INLET_SPEED, "duct flow is not finite or not driven"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / f"{backend_name}.npz", rho=rho_np, u=u_np, bc_mask=mask_np)
    print(f"[{backend_name}] {GRID_SHAPE} ZouHe duct {N_STEPS} steps OK")


def compare() -> None:
    ref = np.load(OUT_DIR / "warp.npz")
    cand = np.load(OUT_DIR / "neon.npz")
    mask_equal = bool((ref["bc_mask"] == cand["bc_mask"]).all())
    fluid = ref["bc_mask"][0] == 0
    du = float(np.abs(ref["u"][:, fluid] - cand["u"][:, fluid]).max())
    drho = float(np.abs(ref["rho"][:, fluid] - cand["rho"][:, fluid]).max())
    print(f"bc_mask identical={mask_equal}  max|du|={du:.3g}  max|drho|={drho:.3g}")
    assert mask_equal and du < 1e-5 and drho < 1e-5
    print("OK: NEON (Carbon) ZouHe matches WARP reference")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "neon"
    if mode == "compare":
        compare()
    elif mode in BACKENDS:
        run(mode)
    else:
        raise SystemExit(f"usage: {Path(__file__).name} [warp|neon|compare]")
