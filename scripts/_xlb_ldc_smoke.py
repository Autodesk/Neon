"""Lid-driven-cavity end-to-end smoke on the Carbon backend (public name: NEON).

Mirrors examples/performance/mlups_3d.py's setup on a small grid: an
EquilibriumBC moving lid on top + FullwayBounceBackBC walls, BGK collision,
the IndicesBoundaryMasker, prepare_fields(), and the fused nse_stepper under
carbon.Skeleton with occ=standard. Validates that the masker tagged the
boundary, the sim stays finite/bounded, and the lid drives interior flow
(max u_x > 0). This is the first test to exercise boundary conditions on
Carbon end-to-end.

Run: scripts/xlb-test-cuda12.sh scripts/_xlb_ldc_smoke.py
"""

import numpy as np
import warp as wp

import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.precision_policy import PrecisionPolicy
from xlb.operator.stepper.nse_stepper import IncompressibleNavierStokesStepper
from xlb.operator.boundary_condition import FullwayBounceBackBC, EquilibriumBC
from xlb.operator.macroscopic import Macroscopic
from carbon import SkeletonConfig


def main() -> None:
    lid_speed = 0.05
    velocity_set = xlb.velocity_set.D3Q19(precision_policy=PrecisionPolicy.FP32FP32, compute_backend=ComputeBackend.NEON)
    xlb.init(
        velocity_set=velocity_set,
        default_backend=ComputeBackend.NEON,
        default_precision_policy=PrecisionPolicy.FP32FP32,
    )

    grid_shape = (24, 24, 24)
    options = {"occ": SkeletonConfig.OCC.standard(), "device_list": list(range(wp.get_cuda_device_count()))}
    grid = grid_factory(grid_shape, compute_backend=ComputeBackend.NEON, velocity_set=velocity_set, backend_config=options)

    box = grid.bounding_box_indices()
    box_no_edge = grid.bounding_box_indices(remove_edges=True)
    lid = box_no_edge["top"]
    walls = [box["bottom"][i] + box["left"][i] + box["right"][i] + box["front"][i] + box["back"][i] for i in range(len(grid.shape))]
    walls = np.unique(np.array(walls), axis=-1).tolist()

    boundary_conditions = [
        EquilibriumBC(rho=1.0, u=(lid_speed, 0.0, 0.0), indices=lid),
        FullwayBounceBackBC(indices=walls),
    ]

    stepper = IncompressibleNavierStokesStepper(
        grid=grid,
        boundary_conditions=boundary_conditions,
        collision_type="BGK",
        backend_config=options,
    )

    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    wp.synchronize()
    print("prepare_fields() OK (masker + BCs + copy_from_run + initialize_eq)")

    n_devices = grid.bk.get_num_devices()
    bc = bc_mask.to_numpy()[0]
    hist_total = np.bincount(bc.reshape(-1).astype(np.int64), minlength=256)
    total_tagged = int((bc != 0).sum())
    lid_id = boundary_conditions[0].id
    wall_id = boundary_conditions[1].id
    print(f"bc ids: lid(EquilibriumBC)={lid_id} wall(FullwayBounceBack)={wall_id}")
    print(f"expected: lid cells={len(lid[0])} wall cells={len(walls[0])}")
    print(f"bc_mask hist: id={lid_id}->{hist_total[lid_id]}, id={wall_id}->{hist_total[wall_id]}, total tagged={total_tagged}")
    assert total_tagged > 0, "masker tagged no boundary cells"

    omega = 1.0
    rho = grid.create_field(cardinality=1, dtype=PrecisionPolicy.FP32FP32.store_precision)
    u = grid.create_field(cardinality=3, dtype=PrecisionPolicy.FP32FP32.store_precision)
    macro = Macroscopic(
        compute_backend=ComputeBackend.NEON,
        precision_policy=PrecisionPolicy.FP32FP32,
        velocity_set=velocity_set,
    )

    def report(tag, cur):
        macro(cur, rho, u)
        wp.synchronize()
        m = float(np.abs(u.to_numpy()[0]).max())
        print(f"  [{tag}] max|u_x| = {m:.6g}")

    report("init", f_0)
    checkpoints = {1, 2, 5, 10, 20, 50}
    n_steps = 50
    for t in range(n_steps):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, t)
        f_0, f_1 = f_1, f_0
        if (t + 1) in checkpoints:
            report(f"step {t + 1}", f_0)
    wp.synchronize()
    print(f"ran {n_steps} LDC steps via carbon.Skeleton")

    macro(f_0, rho, u)
    wp.synchronize()

    ux = u.to_numpy()[0]
    rr = rho.to_numpy()[0]
    margin = 2
    uxi = ux[margin:-margin, margin:-margin, margin:-margin]
    rri = rr[margin:-margin, margin:-margin, margin:-margin]
    n_nan = int(np.isnan(ux).sum() + np.isnan(rr).sum())
    print(
        f"domain={ux.shape} full u_x[{ux.min():.4g},{ux.max():.4g}] "
        f"interior u_x[{uxi.min():.4g},{uxi.max():.4g}] rho[{rri.min():.4g},{rri.max():.4g}] nan={n_nan}"
    )
    ok = n_nan == 0 and uxi.max() <= 0.2 and uxi.min() >= -0.2
    ok = ok and rri.min() > 0.5 and rri.max() < 1.5
    # Lid drives positive x-flow somewhere in the interior.
    ok = ok and float(uxi.max()) > 1e-3
    assert ok, "LDC interior velocity/density is not finite/bounded or lid did not drive flow"
    print(f"LDC on Carbon: {n_devices} device(s), masker+BCs+stepper all OK, interior stable, lid drives flow")


if __name__ == "__main__":
    main()
