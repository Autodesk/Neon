#!/usr/bin/env python3
"""carbon.CheckpointWriter / CheckpointReader on Dense, Block and Mgrid (ports Neon's mres
checkpoint cases: format round trips, numpy interop, payload layout, single-level save, and
the invalid-argument / topology-mismatch rejections)."""

import json
import os
import struct
import tempfile
import unittest
from typing import Any

from _carbon_case import CarbonCase

DIM = 16
DIM_Z = 32  # two coarsest brick rows, so the tower splits over up to two GPUs
FORMATS = ("bin", "npy", "npz")
TOPOLOGY_HEADER = struct.Struct("<8sIIiiiI3q3i3iI")


def _value(level, x, y, z, c):
    return x + 10 * y + 100 * z + 1000 * level + 0.5 * c + 1.0


class CarbonCheckpoint(CarbonCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wp, carbon = cls.wp, cls.carbon

        @carbon.kernel
        def seed_level(loader, f, level: int, components: int):
            loader.set_grid(f.get_grid(), level=level)
            fh = loader.write(f)
            scale = 2**level

            @loader.compute
            def body(idx: Any):
                g = fh.global_idx(idx)
                x = carbon.ops.get_x(g) // scale
                y = carbon.ops.get_y(g) // scale
                z = carbon.ops.get_z(g) // scale
                for c in range(components):
                    fh.write(idx, c, wp.float32(x + 10 * y + 100 * z + 1000 * level) + 0.5 * wp.float32(c) + 1.0)

        @carbon.kernel
        def seed(loader, f, components: int):
            fh = loader.write(f)

            @loader.compute
            def body(idx: Any):
                g = fh.global_idx(idx)
                v = carbon.ops.get_x(g) + 10 * carbon.ops.get_y(g) + 100 * carbon.ops.get_z(g)
                for c in range(components):
                    fh.write(idx, c, wp.float32(v) + 0.5 * wp.float32(c) + 1.0)

        cls.seed_level = staticmethod(seed_level)
        cls.seed = staticmethod(seed)

    def setUp(self) -> None:
        super().setUp()
        carbon = self.carbon
        self.sys_n = self.keep(carbon.System(self.gate, devices=list(range(min(2, self.n_gpus)))))
        self.sys_1 = self.keep(carbon.System(self.gate, devices=[0]))
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        super().tearDown()
        self.tmp.cleanup()

    def _dir(self, name):
        return os.path.join(self.tmp.name, name)

    # ---- Mgrid helpers ----------------------------------------------------------------------

    def _mgrid(self, system, fine_extent=8):
        """Two levels: a fine box [0, fine_extent)^2 x [0, 4) on level 0, everything on level 1."""
        np = self.np
        level0 = np.zeros((DIM, DIM, DIM_Z), dtype=np.int32)
        level0[:fine_extent, :fine_extent, :4] = 1
        level1 = np.ones((DIM // 2, DIM // 2, DIM_Z // 2), dtype=np.int32)
        return self.keep(
            self.carbon.Mgrid(
                system, DIM, DIM, DIM_Z, sparsity_pattern_list=[level0, level1], sparsity_pattern_origins=[(0, 0, 0)] * 2
            )
        )

    def _filled(self, grid, components):
        f = self.keep(grid.new_field(components, dtype=self.wp.float32))
        for level in range(grid.depth):
            with self.seed_level(f, level, components) as k:
                k.run()
        return f

    def _levels(self, field):
        return [field.to_numpy(level) for level in range(field.get_grid().depth)]

    def _assert_levels(self, got, want, scale=1.0, default_except=None, default=None):
        np = self.np
        for level, (g, w) in enumerate(zip(got, want)):
            active = w[0] != 0
            self.assertTrue(active.any(), f"level {level} has no active cells")
            expect = w * scale if default_except is None or level == default_except else np.full_like(w, default)
            np.testing.assert_array_equal(g[:, active], expect[:, active], err_msg=f"level {level}")

    def _write(self, name, grid, fields, step=0, time=0.0):
        path = self._dir(name)
        with self.carbon.CheckpointWriter(path, grid, step=step, time=time) as w:
            for args in fields:
                w.add(*args[:2], **args[2] if len(args) > 2 else {})
        return path

    # ---- Mgrid ------------------------------------------------------------------------------

    def _mgrid_roundtrip(self, components, file_format):
        carbon = self.carbon
        grid = self._mgrid(self.sys_n)
        f = self._filled(grid, components)
        path = self._write(f"m_{components}_{file_format}", grid, [("rho", f, {"file_format": file_format})], 7, 0.25)

        with open(os.path.join(path, "manifest.json"), encoding="utf-8") as fh:
            manifest = json.load(fh)
        entry = manifest["fields"][0]
        self.assertEqual((entry["name"], entry["dtype"], entry["components"]), ("rho", "f32", components))
        self.assertEqual(entry["format"], file_format)
        self.assertTrue(os.path.exists(os.path.join(path, "rho." + file_format)))
        self.assertEqual(manifest["grid"]["kind"], "mgrid")
        if file_format == "bin":
            bricks = sum(manifest["grid"]["blocks_per_level"])
            self.assertEqual(os.path.getsize(os.path.join(path, "rho.bin")), bricks * 512 * components * 4)

        for system in (self.sys_n, self.sys_1):
            grid2 = self.keep(carbon.Mgrid.from_checkpoint(system, path))
            self.assertEqual(grid2.depth, grid.depth)
            with carbon.CheckpointReader(path, grid2) as r:
                self.assertEqual((r.step, r.time, r.field_names), (7, 0.25, ["rho"]))
                self.assertNotEqual(r.topology_id, 0)
                g = self.keep(r.new_field("rho"))
            self.assertEqual(g.components, components)
            self._assert_levels(self._levels(g), self._levels(f))

    def test_mgrid_cardinality1_roundtrip(self) -> None:
        for file_format in FORMATS:
            with self.subTest(file_format=file_format):
                self._mgrid_roundtrip(1, file_format)

    def test_mgrid_cardinality3_roundtrip(self) -> None:
        for file_format in FORMATS:
            with self.subTest(file_format=file_format):
                self._mgrid_roundtrip(3, file_format)

    def test_numpy_files_match_bin(self) -> None:
        np = self.np
        grid = self._mgrid(self.sys_n)
        f = self._filled(grid, 3)
        path = self._write("m_np", grid, [("v_" + fmt, f, {"file_format": fmt}) for fmt in FORMATS])
        with open(os.path.join(path, "manifest.json"), encoding="utf-8") as fh:
            blocks = json.load(fh)["grid"]["blocks_per_level"]
        self.assertEqual(len(blocks), grid.depth)

        raw = np.fromfile(os.path.join(path, "v_bin.bin"), dtype="<f4")
        self.assertEqual(raw.size, sum(blocks) * 8 * 8 * 8 * 3)
        npy = np.load(os.path.join(path, "v_npy.npy"), allow_pickle=False)
        self.assertEqual((npy.dtype, npy.shape), (np.float32, (sum(blocks), 8, 8, 8, 3)))
        np.testing.assert_array_equal(npy.reshape(-1), raw)
        with np.load(os.path.join(path, "v_npz.npz"), allow_pickle=False) as npz:
            self.assertEqual(sorted(npz.files), [f"level_{l}" for l in range(grid.depth)])
            levels = [npz[f"level_{l}"] for l in range(grid.depth)]
        for l, arr in enumerate(levels):
            self.assertEqual(arr.shape, (blocks[l], 8, 8, 8, 3))
        np.testing.assert_array_equal(np.concatenate(levels), npy)

    def test_load_files_written_by_numpy(self) -> None:
        np, carbon = self.np, self.carbon
        grid = self._mgrid(self.sys_n)
        f = self._filled(grid, 3)
        path = self._write("m_numpy", grid, [("a", f, {"file_format": "npy"}), ("b", f, {"file_format": "npz"})])
        npy_path, npz_path = os.path.join(path, "a.npy"), os.path.join(path, "b.npz")

        np.save(npy_path, 2.0 * np.load(npy_path))
        with np.load(npz_path) as npz:
            doubled = {k: 2.0 * npz[k] for k in npz.files}
        np.savez(npz_path, **doubled)
        with carbon.CheckpointReader(path, grid) as r:
            for name in ("a", "b"):
                with self.subTest(name=name):
                    g = self.keep(grid.new_field(3, dtype=self.wp.float32))
                    r.load(name, g)
                    self._assert_levels(self._levels(g), self._levels(f), scale=2.0)

            np.savez_compressed(npz_path, **doubled)
            g = self.keep(grid.new_field(3, dtype=self.wp.float32))
            with self.assertRaisesRegex(RuntimeError, "compressed"):
                r.load("b", g)
            np.save(npy_path, np.load(npy_path).astype(np.float64))
            with self.assertRaises(ValueError):
                r.load("a", g)

    def test_payload_lands_at_its_coordinate(self) -> None:
        """Every active voxel's value sits at (brick origin + (x, y, z)) of the stored topology."""
        np = self.np
        grid = self._mgrid(self.sys_1)
        f = self._filled(grid, 1)
        path = self._write("m_layout", grid, [("f", f, {"file_format": "npz"})])
        with open(os.path.join(path, "topology.bin"), "rb") as fh:
            raw = fh.read()
        header = TOPOLOGY_HEADER.unpack_from(raw)
        self.assertEqual(header[0], b"CARBTOPO")
        word_count, n_levels = header[6], header[-1]
        self.assertEqual(n_levels, grid.depth)
        with np.load(os.path.join(path, "f.npz"), allow_pickle=False) as npz:
            arrays = [npz[f"level_{l}"] for l in range(grid.depth)]

        offset = TOPOLOGY_HEADER.size
        for level, (arr, ref) in enumerate(zip(arrays, self._levels(f))):
            (count,) = struct.unpack_from("<Q", raw, offset)
            offset += 8
            origins = np.frombuffer(raw, dtype="<i4", count=3 * count, offset=offset).reshape(count, 3)
            offset += 12 * count + 4 * word_count * count
            self.assertEqual(arr.shape[0], count)
            self.assertTrue((np.diff(origins[:, ::-1], axis=0) != 0).any(axis=1).all(), "origins repeat")
            ex, ey, ez = ref.shape[1:]
            zz, yy, xx = np.meshgrid(np.arange(8), np.arange(8), np.arange(8), indexing="ij")
            checked = 0
            for b, (ox, oy, oz) in enumerate(origins):
                gx, gy, gz = ox + xx, oy + yy, oz + zz
                inside = (gx < ex) & (gy < ey) & (gz < ez)
                want = ref[0][gx[inside], gy[inside], gz[inside]]
                active = want != 0
                np.testing.assert_array_equal(arr[b, :, :, :, 0][inside][active], want[active])
                checked += int(active.sum())
            self.assertEqual(checked, int((ref[0] != 0).sum()), f"level {level}")

    def test_single_level_roundtrip(self) -> None:
        carbon = self.carbon
        default = -3.0
        grid = self._mgrid(self.sys_n)
        f = self._filled(grid, 3)
        for file_format in FORMATS:
            for saved in range(grid.depth):
                with self.subTest(file_format=file_format, level=saved):
                    path = self._write(
                        f"m_single_{file_format}_{saved}", grid, [("v", f, {"file_format": file_format, "level": saved})]
                    )
                    if file_format == "npz":
                        with self.np.load(os.path.join(path, "v.npz")) as npz:
                            self.assertEqual(npz.files, [f"level_{saved}"])
                    for system in (None, self.sys_1):
                        target = grid if system is None else self.keep(carbon.Mgrid.from_checkpoint(system, path))
                        with carbon.CheckpointReader(path, target) as r:
                            self.assertEqual(r.field_info("v")["level"], saved)
                            g = self.keep(target.new_field(3, dtype=self.wp.float32))
                            with self.assertRaisesRegex(ValueError, "default"):
                                r.load("v", g)
                            r.load("v", g, default_value=default)
                        self._assert_levels(self._levels(g), self._levels(f), default_except=saved, default=default)

    def test_invalid_level_rejected(self) -> None:
        grid = self._mgrid(self.sys_n)
        f = self._filled(grid, 1)
        w = self.carbon.CheckpointWriter(self._dir("m_bad_level"), grid)
        try:
            for level in (-1, grid.depth, True, 0.5):
                with self.subTest(level=level), self.assertRaises(ValueError):
                    w.add("rho", f, level=level)
        finally:
            w.delete()

    def test_invalid_format_rejected(self) -> None:
        grid = self._mgrid(self.sys_n)
        f = self._filled(grid, 1)
        w = self.carbon.CheckpointWriter(self._dir("m_bad_format"), grid)
        try:
            with self.assertRaises(ValueError):
                w.add("rho", f, file_format="hdf5")
        finally:
            w.delete()

    def test_topology_mismatch_rejected(self) -> None:
        carbon = self.carbon
        grid = self._mgrid(self.sys_n)
        f = self._filled(grid, 1)
        path = self._write("m_topo", grid, [("rho", f), ("rho_l1", f, {"level": 1})])
        other = self._mgrid(self.sys_n, fine_extent=12)
        with self.assertRaisesRegex(ValueError, "topology"):
            carbon.CheckpointReader(path, other)

    # ---- Block / Dense ----------------------------------------------------------------------

    def test_block_roundtrip_and_rebuild(self) -> None:
        carbon, np = self.carbon, self.np
        block = self.keep(carbon.Block(self.sys_n, DIM, DIM, DIM_Z))
        f = self.keep(block.new_field(2, dtype=self.wp.float32))
        with self.seed(f, 2) as k:
            k.run()
        path = self._dir("b")
        with carbon.CheckpointWriter(path, block, step=3) as w:
            w.add("u", f).add("u_npy", f, file_format="npy")
            with self.assertRaisesRegex(ValueError, "Mgrid"):
                w.add("u_npz", f, file_format="npz")
            with self.assertRaisesRegex(ValueError, "single level"):
                w.add("u_l0", f, level=0)
        self.assertEqual(np.load(os.path.join(path, "u_npy.npy")).shape[1:], (8, 8, 8, 2))

        for system in (self.sys_n, self.sys_1):
            rebuilt = self.keep(carbon.Block.from_checkpoint(system, path))
            with carbon.CheckpointReader(path, rebuilt) as r:
                self.assertEqual(r.step, 3)
                for name in ("u", "u_npy"):
                    g = self.keep(r.new_field(name))
                    np.testing.assert_array_equal(g.to_numpy(), f.to_numpy())
                with self.assertRaises(KeyError):
                    r.load("missing", g)
        with self.assertRaisesRegex(ValueError, "Mgrid"):
            carbon.Mgrid.from_checkpoint(self.sys_n, path)

    def test_dense_roundtrip_and_relayout(self) -> None:
        carbon, np = self.carbon, self.np
        n = len(self.sys_n.devices)
        dense = self.keep(carbon.Dense(self.sys_n, 8, 6, 4 * n))
        f = self.keep(dense.new_field(3, dtype=self.wp.float32))
        with self.seed(f, 3) as k:
            k.run()
        path = self._dir("d")
        with carbon.CheckpointWriter(path, dense, step=9, time=1.5) as w:
            w.add("u", f)
            with self.assertRaises(ValueError):
                w.add("u_npy", f, file_format="npy")
        dense_1 = self.keep(carbon.Dense(self.sys_1, 8, 6, 4 * n))
        for target in (dense, dense_1):
            with carbon.CheckpointReader(path, target) as r:
                self.assertEqual((r.step, r.time, r.topology_id), (9, 1.5, 0))
                g = self.keep(r.new_field("u"))
                np.testing.assert_array_equal(g.to_numpy(), f.to_numpy())
        other = self.keep(carbon.Dense(self.sys_1, 8, 6, 4 * n + 1))
        with self.assertRaisesRegex(ValueError, "extent"):
            carbon.CheckpointReader(path, other)

    def test_uncommitted_checkpoint_is_not_readable(self) -> None:
        carbon = self.carbon
        block = self.keep(carbon.Block(self.sys_1, DIM, DIM, DIM))
        f = self.keep(block.new_field(1, dtype=self.wp.float32))
        path = self._dir("b_aborted")
        with self.assertRaises(ZeroDivisionError):
            with carbon.CheckpointWriter(path, block) as w:
                w.add("u", f)
                raise ZeroDivisionError
        self.assertFalse(os.path.exists(os.path.join(path, "manifest.json")))
        with self.assertRaises(RuntimeError):
            carbon.CheckpointReader(path, block)


if __name__ == "__main__":
    unittest.main()
