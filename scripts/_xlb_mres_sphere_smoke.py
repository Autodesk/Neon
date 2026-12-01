"""Smoke test: XLB multires flow past a sphere on carbon.Mgrid, checked against single-res WARP.

Mirrors examples/cfd/multires_flow_past_sphere_3d.py (mesher-built 4-level cuboid grid, AABB
mesh masker, RegularizedBC inlet with a profile, HybridBC sphere, KBC, CustomMultiresInitializer,
MultiresMomentumTransfer) with a generated icosphere and a short run. Fields are read back with
MultiresIO.get_fields_data instead of to_hdf5, so h5py is not needed.

The same problem is then run single-res on the WARP backend over the whole finest-level extent
for the same physical time (one multires step == 2^(levels-1) finest steps). Re is low so the
flow becomes steady; the converged drag and the velocity on the finest-level fluid cells must
agree. (Early on the drag is dominated by acoustic waves from the impulsive start, which level
interfaces reflect differently, so transient forces are not comparable.)
"""

import os
import tempfile
import time

import carbon
import numpy as np
import trimesh
import warp as wp

import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory, multires_grid_factory
from xlb.helper.initializers import CustomInitializer, CustomMultiresInitializer
from xlb.operator.boundary_condition import DoNothingBC, FullwayBounceBackBC, HybridBC, RegularizedBC
from xlb.operator.boundary_masker import MeshVoxelizationMethod
from xlb.operator.force import MultiresMomentumTransfer
from xlb.operator.force.momentum_transfer import MomentumTransfer
from xlb.operator.macroscopic import Macroscopic
from xlb.operator.stepper.nse_stepper import IncompressibleNavierStokesStepper
from xlb.precision_policy import PrecisionPolicy
from xlb.utils import MultiresIO
from xlb.utils.mesher import make_cuboid_mesh, prepare_sparsity_pattern

SPHERE_RADIUS = 5
VOXELS_ACROSS = 2 * SPHERE_RADIUS
RE = 50.0
U_MAX = 0.04
STEPS = 2000
SAMPLES = 8
# Sphere voxelization: (method, kwargs); multires_windtunnel_3d.py uses ("AABB_CLOSE", {"close_voxels": 4}).
VOXELIZATION = ("AABB", {})
PRECISION = PrecisionPolicy.FP32FP32
DOMAIN_MULTIPLIER = [
    [7, 22, 7, 7, 7, 7],
    [3, 12, 5, 5, 5, 5],
    [2, 8, 4, 4, 4, 4],
    [1, 5, 2, 2, 2, 2],
]
OMEGA = 1.0 / (3.0 * U_MAX * VOXELS_ACROSS / RE + 0.5)


def build_levels():
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    part = mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)
    voxel_size = min(part) / VOXELS_ACROSS
    mesh.apply_translation(
        [DOMAIN_MULTIPLIER[0][2 * a] * part[a] - mesh.vertices.min(axis=0)[a] for a in range(3)]
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "sphere.stl")
        mesh.export(path)
        level_data = make_cuboid_mesh(voxel_size, DOMAIN_MULTIPLIER, path)
    finest = tuple(int(s * 2 ** (len(level_data) - 1)) for s in level_data[-1][0].shape)
    return level_data, np.asarray(mesh.vertices) / voxel_size, finest


def bc_profile(finest, dtype):
    _, ny, nz = finest
    h_y, h_z = dtype(ny), dtype(nz)
    two, one, zero, u_max = dtype(2.0), dtype(1.0), dtype(0.0), dtype(U_MAX)
    u_normal = wp.types.vector(length=1, dtype=dtype)

    @wp.func
    def profile(index: wp.vec3i):
        yc = dtype(index[1]) - h_y / two
        zc = dtype(index[2]) - h_z / two
        r2 = (two * yc / h_y) ** two + (two * zc / h_z) ** two
        return u_normal(u_max * wp.max(zero, one - r2))

    return profile


def make_bcs(grid, shape, finest, sphere, wrap):
    """[walls, inlet, outlet, sphere]; ``wrap`` turns an index list into the grid's layout."""
    box = grid.bounding_box_indices(shape=shape)
    box_no_edge = grid.bounding_box_indices(shape=shape, remove_edges=True)
    walls = [box["bottom"][i] + box["top"][i] + box["front"][i] + box["back"][i] for i in range(3)]
    walls = np.unique(np.array(walls), axis=-1).tolist()
    dtype = PRECISION.compute_precision.wp_dtype
    return [
        FullwayBounceBackBC(indices=wrap(walls)),
        RegularizedBC("velocity", profile=bc_profile(finest, dtype), indices=wrap(box_no_edge["left"])),
        DoNothingBC(indices=wrap(box_no_edge["right"])),
        HybridBC(
            bc_method="nonequilibrium_regularized",
            mesh_vertices=sphere,
            voxelization_method=MeshVoxelizationMethod(*VOXELIZATION[:1], **VOXELIZATION[1]),
            use_mesh_distance=True,
        ),
    ]


def run_multires(level_data, sphere, finest):
    backend = ComputeBackend.NEON
    velocity_set = xlb.velocity_set.D3Q27(precision_policy=PRECISION, compute_backend=backend)
    xlb.init(velocity_set=velocity_set, default_backend=backend, default_precision_policy=PRECISION)

    num_levels = len(level_data)
    sparsity, origins = prepare_sparsity_pattern(level_data)
    grid = multires_grid_factory(
        finest,
        velocity_set=velocity_set,
        sparsity_pattern_list=sparsity,
        sparsity_pattern_origins=[carbon.Index_3d(*o) for o in origins],
    )
    pad = [[] for _ in range(num_levels - 1)]
    bcs = make_bcs(grid, grid.level_to_shape(num_levels - 1), finest, sphere, lambda idx: pad + [idx])
    initializer = CustomMultiresInitializer(
        bc_id=bcs[2].id,
        constant_velocity_vector=(U_MAX, 0.0, 0.0),
        velocity_set=velocity_set,
        precision_policy=PRECISION,
        compute_backend=backend,
    )
    sim = xlb.helper.MultiresSimulationManager(
        omega_finest=OMEGA,
        grid=grid,
        boundary_conditions=bcs,
        collision_type="KBC",
        initializer=initializer,
        mres_perf_opt=xlb.mres_perf_optimization_type.MresPerfOptimizationType.FUSION_AT_FINEST,
    )
    momentum_transfer = MultiresMomentumTransfer(bcs[-1], mres_perf_opt=sim.mres_perf_opt, compute_backend=backend)

    drag = []
    wp.synchronize()
    tic = time.perf_counter()
    for step in range(1, STEPS + 1):
        sim.step()
        if step % (STEPS // SAMPLES) == 0:
            wp.synchronize()
            drag.append(float(momentum_transfer(sim.f_0, sim.f_1, sim.bc_mask, sim.missing_mask)[0]))
    wp.synchronize()
    print(f"multires: {STEPS} steps in {time.perf_counter() - tic:.2f} s")

    sim.macro(sim.f_0, sim.bc_mask, sim.rho, sim.u, streamId=0)
    wp.synchronize()
    exporter = MultiresIO({"velocity": 3, "density": 1, "bc_mask": 1}, level_data)
    data = exporter.get_fields_data({"velocity": sim.u, "density": sim.rho, "bc_mask": sim.bc_mask})
    fields = {
        "u": np.stack([data[f"velocity_{c}"] for c in range(3)]),
        "rho": data["density_0"],
        "bc": data["bc_mask_0"],
        "u0": sim.u.to_numpy(0),
        "bc0": sim.bc_mask.to_numpy(0)[0],
        "active0": sim.rho.to_numpy(0)[0] != 0,
    }
    return np.asarray(drag), fields


def run_single_res(sphere, finest, steps):
    backend = ComputeBackend.WARP
    velocity_set = xlb.velocity_set.D3Q27(precision_policy=PRECISION, compute_backend=backend)
    xlb.init(velocity_set=velocity_set, default_backend=backend, default_precision_policy=PRECISION)

    grid = grid_factory(finest, compute_backend=backend, velocity_set=velocity_set)
    bcs = make_bcs(grid, finest, finest, sphere, lambda idx: idx)
    stepper = IncompressibleNavierStokesStepper(grid=grid, boundary_conditions=bcs, collision_type="KBC")
    initializer = CustomInitializer(
        bc_id=bcs[2].id,
        constant_velocity_vector=(U_MAX, 0.0, 0.0),
        velocity_set=velocity_set,
        precision_policy=PRECISION,
        compute_backend=backend,
    )
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields(initializer=initializer)
    momentum_transfer = MomentumTransfer(bcs[-1], compute_backend=backend)
    drag = []
    wp.synchronize()
    tic = time.perf_counter()
    for t in range(steps):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, OMEGA, t)
        f_0, f_1 = f_1, f_0
        if (t + 1) % (steps // SAMPLES) == 0:
            wp.synchronize()
            drag.append(float(momentum_transfer(f_0, f_1, bc_mask, missing_mask)[0]))
    wp.synchronize()
    print(f"single-res: {steps} steps in {time.perf_counter() - tic:.2f} s")

    rho = grid.create_field(cardinality=1, dtype=PRECISION.store_precision)
    u = grid.create_field(cardinality=3, dtype=PRECISION.store_precision)
    Macroscopic(compute_backend=backend, precision_policy=PRECISION, velocity_set=velocity_set)(f_0, rho, u)
    wp.synchronize()
    return np.asarray(drag), u.numpy(), bc_mask.numpy()[0]


def main():
    level_data, sphere, finest = build_levels()
    num_levels = len(level_data)
    print(f"finest extent {finest}, {num_levels} levels, omega {OMEGA:.5f}")

    # FUSION_AT_FINEST always runs two finest sub-steps, so a 1-level step is two steps too.
    finest_steps = STEPS * max(2 ** (num_levels - 1), 2)
    drag, f = run_multires(level_data, sphere, finest)
    ref_drag, ref_u, ref_bc = run_single_res(sphere, finest, finest_steps)

    u, rho = f["u"], f["rho"]
    fluid = f["bc"] == 0
    speed = np.linalg.norm(u[:, fluid], axis=0)
    fine_fluid = f["active0"] & (f["bc0"] == 0) & (ref_bc == 0)
    du = f["u0"][:, fine_fluid] - ref_u[:, fine_fluid]
    rel_u = np.linalg.norm(du) / np.linalg.norm(ref_u[:, fine_fluid])
    area = np.pi * SPHERE_RADIUS**2
    cd, ref_cd = (2.0 * d / ((0.5 * U_MAX) ** 2 * area) for d in (drag, ref_drag))
    rel_drag = abs(cd[-1] - ref_cd[-1]) / abs(ref_cd[-1])
    checks = {
        "finite": bool(np.isfinite(u).all() and np.isfinite(rho).all() and np.isfinite(drag).all()),
        "bounded": bool(speed.max() < 2 * U_MAX),
        "rho_ok": bool(np.abs(rho[fluid] - 1.0).max() < 0.1),
        "downstream": bool(u[0][fluid].mean() > 0.1 * U_MAX),
        "drag_positive": bool(drag[-1] > 0),
        "drag_converged": bool(abs(cd[-1] - cd[-2]) < 0.02 * abs(cd[-1])),
        "fine_u_matches": bool(rel_u < 0.05),
        "drag_matches": bool(rel_drag < 0.05),
    }
    print(f"CD history over {finest_steps} finest steps:")
    print("  multires   " + " ".join(f"{v:.4f}" for v in cd))
    print("  single-res " + " ".join(f"{v:.4f}" for v in ref_cd))
    print(
        f"multires: fluid cells={int(fluid.sum())} max|u|={speed.max():.4g} mean u_x={u[0][fluid].mean():.4g} "
        f"rho in [{rho[fluid].min():.4f}, {rho[fluid].max():.4f}]"
    )
    print(
        f"vs single-res: finest-level fluid cells={int(fine_fluid.sum())} rel-L2(u)={rel_u:.4g} "
        f"rel CD diff={rel_drag:.4g}"
    )
    print(checks)
    assert all(checks.values()), checks
    print("OK multires sphere")


if __name__ == "__main__":
    main()
