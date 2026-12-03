"""XLB single-res grid on the Carbon backend: init + create_field + zero/fill + read-back.

Run inside the CUDA-12 container via scripts/xlb-test-cuda12.sh scripts/_xlb_grid_smoke.py.
Exercises the config/grid rewire (ComputeBackend.NEON -> Carbon) end to end.
"""

import numpy as np

import xlb
from xlb import DefaultConfig
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.precision_policy import PrecisionPolicy


def main() -> None:
    velocity_set = xlb.velocity_set.D3Q19(
        precision_policy=PrecisionPolicy.FP32FP32, compute_backend=ComputeBackend.NEON
    )
    xlb.init(
        velocity_set=velocity_set,
        default_backend=ComputeBackend.NEON,
        default_precision_policy=PrecisionPolicy.FP32FP32,
    )

    grid = grid_factory((8, 8, 8), compute_backend=ComputeBackend.NEON, velocity_set=velocity_set)
    store = DefaultConfig.default_precision_policy.store_precision

    rho = grid.create_field(cardinality=1, dtype=store)  # zero-init
    u = grid.create_field(cardinality=3, dtype=store, fill_value=2.0)
    print("created fields: rho(card=1), u(card=3, fill=2.0)")

    u_host = u.to_numpy()
    assert u_host.shape == (3, 8, 8, 8)
    assert np.allclose(u_host, 2.0), "u fill_value read-back mismatch"

    rho_host = rho.to_numpy()
    assert rho_host.shape == (1, 8, 8, 8)
    assert np.allclose(rho_host, 0.0), "rho zero_run read-back mismatch"

    print("XLB single-res grid on Carbon: create_field + zero/fill + to_numpy OK")


if __name__ == "__main__":
    main()
