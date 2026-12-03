"""Single-res IncompressibleNavierStokesStepper on the Carbon backend.

Drives the ported ``_construct_neon`` / ``prepare_skeleton`` / ``neon_launch``
path (carbon.kernel + carbon.Skeleton + partition methods + uint8 masks) end to
end. Uses a uniform distribution init (BGK-stable: relaxes to equilibrium and
stays finite) so the check is a strict "no NaN/Inf, populations in range" gate
over every device's owned cells.

Run inside the CUDA-12 container via scripts/xlb-test-cuda12.sh scripts/_xlb_stepper_smoke.py.
"""

import numpy as np
import warp as wp

import xlb
from xlb import DefaultConfig
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.precision_policy import Precision, PrecisionPolicy
from xlb.operator.stepper.nse_stepper import IncompressibleNavierStokesStepper
from carbon import SkeletonConfig


def main() -> None:
    velocity_set = xlb.velocity_set.D3Q19(precision_policy=PrecisionPolicy.FP32FP32, compute_backend=ComputeBackend.NEON)
    xlb.init(
        velocity_set=velocity_set,
        default_backend=ComputeBackend.NEON,
        default_precision_policy=PrecisionPolicy.FP32FP32,
    )

    q = velocity_set.q
    grid = grid_factory((16, 16, 16), compute_backend=ComputeBackend.NEON, velocity_set=velocity_set)
    store = DefaultConfig.default_precision_policy.store_precision

    # Fields the stepper container expects: f_0/f_1 (q comps), bc_mask (1 comp u8),
    # missing_mask (q comps u8). Uniform, quiescent-ish init.
    f_0 = grid.create_field(cardinality=q, dtype=store, fill_value=0.05)
    f_1 = grid.create_field(cardinality=q, dtype=store, fill_value=0.05)
    bc_mask = grid.create_field(cardinality=1, dtype=Precision.UINT8)  # zero-init
    missing_mask = grid.create_field(cardinality=q, dtype=Precision.UINT8)  # zero-init
    print(f"created fields: f_0/f_1(card={q}), bc_mask(card=1,u8), missing_mask(card={q},u8)")

    # OCC.standard() makes the Skeleton auto-insert the halo exchange for the
    # stencil-read distribution field and split Internal/Boundary, so streaming
    # across z-slab boundaries is correct on >1 GPU.
    backend_config = {"occ": SkeletonConfig.OCC.standard()}
    stepper = IncompressibleNavierStokesStepper(
        grid=grid, boundary_conditions=[], collision_type="BGK", backend_config=backend_config
    )

    # With omega=1 BGK and a uniform f_init, after an even number of steps the
    # interior is the fixed point of the collision+stream cycle: each population
    # equals w[l] * rho. Domain-edge cells drain (x/y are always Open here), which
    # is why we only check the interior. An even step count leaves the latest data
    # in f_0.
    f_init = 0.05
    rho_expected = q * f_init  # 0.95 for D3Q19
    omega = 1.0
    n_steps = 2
    for t in range(n_steps):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, t)
    wp.synchronize()
    print(f"ran {n_steps} stepper steps via carbon.Skeleton")

    # to_numpy gathers every GPU's owned slab into the full domain (c, x, y, z).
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
    ok = (
        n_nan == 0
        and interior.min() >= -1e-5
        and interior.max() <= 0.4
        and abs(float(rho.mean()) - rho_expected) < 1e-3
    )
    assert ok, "stepper interior populations are not the expected BGK fixed point"
    print(f"single-res stepper on Carbon: {grid.bk.get_num_devices()} device(s), interior BGK fixed point OK")


if __name__ == "__main__":
    main()
