"""XLB multires operators on carbon.Mgrid: grid, equilibrium initializer, macroscopic.

A 2-level grid: the finest level covers an 8^3 box in the centre of a 16^3 domain, the
coarse level (8^3) covers everything. Initialising to equilibrium at rho=1, u=0 and
recomputing the moments must give rho=1 on every active cell that has no child, and
rho=0 on coarse cells refined by the finest level.

Run: scripts/xlb-test-cuda12.sh scripts/_xlb_mres_ops_smoke.py
"""

import numpy as np

import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import multires_grid_factory
from xlb.precision_policy import PrecisionPolicy
from xlb.helper.initializers import initialize_multires_eq
from xlb.operator.macroscopic import MultiresMacroscopic


def main() -> None:
    velocity_set = xlb.velocity_set.D3Q19(precision_policy=PrecisionPolicy.FP32FP32, compute_backend=ComputeBackend.NEON)
    xlb.init(velocity_set=velocity_set, default_backend=ComputeBackend.NEON, default_precision_policy=PrecisionPolicy.FP32FP32)

    n = 16
    fine = np.ones((8, 8, 8), dtype=np.int32)
    coarse = np.ones((n // 2,) * 3, dtype=np.int32)
    grid = multires_grid_factory(
        (n, n, n),
        velocity_set=velocity_set,
        sparsity_pattern_list=[fine, coarse],
        sparsity_pattern_origins=[(4, 4, 4), (0, 0, 0)],
    )
    assert grid.grid.num_levels == 2 and tuple(grid.grid.dim) == (n, n, n)

    q = velocity_set.q
    f = grid.create_field(cardinality=q, dtype=PrecisionPolicy.FP32FP32.store_precision)
    bc_mask = grid.create_field(cardinality=1, dtype=xlb.Precision.UINT8)
    rho = grid.create_field(cardinality=1, fill_value=1.0, dtype=PrecisionPolicy.FP32FP32.store_precision)
    u = grid.create_field(cardinality=3, dtype=PrecisionPolicy.FP32FP32.store_precision)
    initialize_multires_eq(f, grid, velocity_set, PrecisionPolicy.FP32FP32, ComputeBackend.NEON, rho, u)

    rho_out = grid.create_field(cardinality=1, fill_value=-1.0, dtype=PrecisionPolicy.FP32FP32.store_precision)
    u_out = grid.create_field(cardinality=3, fill_value=-1.0, dtype=PrecisionPolicy.FP32FP32.store_precision)
    MultiresMacroscopic(compute_backend=ComputeBackend.NEON, velocity_set=velocity_set)(f, bc_mask, rho_out, u_out)

    fine_rho = rho_out.update_host(0)[0]
    coarse_rho = rho_out.update_host(1)[0]
    np.testing.assert_allclose(fine_rho[4:12, 4:12, 4:12], 1.0, rtol=1e-6)
    refined = np.zeros(coarse_rho.shape, dtype=bool)
    refined[2:6, 2:6, 2:6] = True
    np.testing.assert_allclose(coarse_rho[~refined], 1.0, rtol=1e-6)
    np.testing.assert_allclose(coarse_rho[refined], 0.0, atol=1e-7)
    np.testing.assert_allclose(u_out.update_host(1)[:, ~refined], 0.0, atol=1e-6)
    print("OK multires grid + equilibrium + macroscopic")


if __name__ == "__main__":
    main()
