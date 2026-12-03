#!/usr/bin/env python3
"""Choosing a System's GPUs with ``carbon.System(gate, devices=[...])``."""

import unittest
from typing import Any

import numpy as np

from _carbon_case import CarbonCase

NX, NY, NZ = 6, 5, 8


class CarbonSystemDevices(CarbonCase):
    needs_system = False

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wp, carbon = cls.wp, cls.carbon
        cls.visible = cls.n_gpus

        @carbon.kernel
        def stamp(loader, u, dst):
            uh = loader.write(u)
            out = loader.array(dst)

            @loader.compute
            def body(idx: Any):
                g = uh.global_idx(idx)
                x = carbon.ops.get_x(g)
                y = carbon.ops.get_y(g)
                z = carbon.ops.get_z(g)
                v = wp.float32(x + 10 * y + 100 * z)
                uh.write(idx, 0, v)
                out[x, y, z] = v

        cls.stamp = staticmethod(stamp)
        x, y, z = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
        cls.expected = (x + 10 * y + 100 * z).astype(np.float32)

    def _run(self, devices):
        """Stamp a Dense field on ``devices``; return (system device list, field, combined array)."""
        wp, carbon = self.wp, self.carbon
        with carbon.System(self.gate, devices=devices) as system:
            dense = carbon.Dense(system, NX, NY, NZ)
            u = dense.new_field(1, dtype=wp.float32)
            dst = [
                wp.zeros((NX, NY, NZ), dtype=wp.float32, device=system.get_device_name(g))
                for g in range(system.device_count)
            ]
            with self.stamp(u, dst if len(dst) > 1 else dst[0]) as k:
                self.assertEqual(sorted(k.generated.path_by_device), sorted(system.devices))
                k.run()
            field = u.to_numpy()[0]
            combined = sum(a.numpy() for a in dst)
            u.delete()
            dense.delete()
            return list(system.devices), field, combined

    def test_last_device_only(self) -> None:
        last = self.visible - 1
        devices, field, combined = self._run([last])
        self.assertEqual(devices, [last])
        np.testing.assert_array_equal(field, self.expected)
        np.testing.assert_array_equal(combined, self.expected)

    def test_reversed_order(self) -> None:
        if self.visible < 2:
            self.skipTest("needs 2 GPUs")
        devices, field, combined = self._run([1, 0])
        self.assertEqual(devices, [1, 0])
        np.testing.assert_array_equal(field, self.expected)
        np.testing.assert_array_equal(combined, self.expected)

    def test_default_is_all_visible(self) -> None:
        with self.carbon.System(self.gate) as system:
            self.assertEqual(system.devices, list(range(self.visible)))
            self.assertEqual(system.get_device_name(system.device_count - 1), f"cuda:{self.visible - 1}")

    def test_rules(self) -> None:
        wp, carbon = self.wp, self.carbon
        for bad in ([], [0, 0], [self.visible], [-1]):
            with self.assertRaises(ValueError, msg=str(bad)):
                carbon.System(self.gate, devices=bad)
        if self.visible >= 2:
            with carbon.System(self.gate, devices=[1]) as system:
                dense = carbon.Dense(system, NX, NY, NZ)
                u = dense.new_field(1, dtype=wp.float32)
                on_0 = wp.zeros((NX, NY, NZ), dtype=wp.float32, device="cuda:0")
                with self.assertRaisesRegex(ValueError, "expected cuda:1"):
                    self.stamp(u, on_0)
                u.delete()
                dense.delete()

    def test_single_process_rank_queries(self) -> None:
        with self.carbon.System(self.gate) as system:
            self.assertEqual((system.rank, system.world_size), (0, 1))
            self.assertTrue(system.all_ranks_equal(7))

    def test_distributed_needs_mpi_build(self) -> None:
        if self.gate.lib.carbonpy_has_distributed() == 1:
            self.skipTest("libcarbonpy built with MPI; covered by scripts/py-mpi-cuda12.sh")
        with self.assertRaisesRegex(RuntimeError, "CARBON_ENABLE_MPI=ON"):
            self.carbon.System.distributed(self.gate)


if __name__ == "__main__":
    unittest.main()
