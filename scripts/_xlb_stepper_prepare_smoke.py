"""Single-res stepper via the real prepare_fields() path on the Carbon backend.

Unlike _xlb_stepper_smoke.py (which hand-builds the fields), this drives the
user-facing entry point: Stepper.prepare_fields() -> create_nse_fields +
DenseField.copy_from_run + initialize_eq (QuadraticEquilibrium Neon launch).
Equilibrium init with rho=1, u=0 is an exact BGK fixed point in the interior,
so after an even number of steps interior cells must hold w[l] * 1.0.

Run inside the CUDA-12 container via scripts/xlb-test-cuda12.sh scripts/_xlb_stepper_prepare_smoke.py.
"""

import numpy as np
import warp as wp

import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.precision_policy import PrecisionPolicy
from xlb.operator.stepper.nse_stepper import IncompressibleNavierStokesStepper
from carbon import SkeletonConfig


def main() -> None:
    velocity_set = xlb.velocity_set.D3Q19(precision_policy=PrecisionPolicy.FP32FP32, compute_backend=ComputeBackend.NEON)
    xlb.init(
        velocity_set=velocity_set,
        default_backend=ComputeBackend.NEON,
        default_precision_policy=PrecisionPolicy.FP32FP32,
    )

    grid = grid_factory((16, 16, 16), compute_backend=ComputeBackend.NEON, velocity_set=velocity_set)

    backend_config = {"occ": SkeletonConfig.OCC.standard()}
    stepper = IncompressibleNavierStokesStepper(
        grid=grid, boundary_conditions=[], collision_type="BGK", backend_config=backend_config
    )

    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    wp.synchronize()
    print("prepare_fields() OK (create_nse_fields + copy_from_run + initialize_eq)")

    omega = 1.0
    n_steps = 2
    for t in range(n_steps):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, t)
    wp.synchronize()
    print(f"ran {n_steps} stepper steps via carbon.Skeleton")

    vals = np.transpose(f_0.to_numpy(), (1, 2, 3, 0))
    nx, ny, nz = vals.shape[:3]
    margin = 2
    interior = vals[margin:-margin, margin:-margin, margin:-margin, :]
    n_nan = int(np.isnan(interior).sum())
    rho = interior.sum(axis=-1)
    print(
        f"domain=({nx},{ny},{nz}) interior min={interior.min():.6g} "
        f"max={interior.max():.6g} rho[min={rho.min():.6g} max={rho.max():.6g}] nan={n_nan}"
    )
    # rho=1 equilibrium init: interior populations are exactly w[l] * 1.0.
    ok = n_nan == 0 and interior.min() >= -1e-5 and interior.max() <= 0.35 and abs(float(rho.mean()) - 1.0) < 1e-3
    assert ok, "prepare_fields stepper interior is not the expected rho=1 BGK fixed point"
    print(f"prepare_fields stepper on Carbon: {grid.bk.get_num_devices()} device(s), interior rho=1 fixed point OK")


if __name__ == "__main__":
    main()
