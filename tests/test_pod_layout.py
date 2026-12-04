#!/usr/bin/env python3
"""Verify ctypes POD layouts match the libcarbonpy C-ABI introspection exports."""

import ctypes
import os
import sys
import unittest

from _carbon_case import _repo_root


def _field_offset(struct_cls: type, field_name: str) -> int:
    return getattr(struct_cls, field_name).offset


def _load_lib():
    root = _repo_root()
    lib_dir = os.path.join(root, "py", "carbon", "lib", f"linux_{os.uname().machine}")
    lib_path = os.path.join(lib_dir, "libcarbonpy.so")
    if not os.path.isfile(lib_path):
        raise FileNotFoundError(lib_path)
    lib = ctypes.CDLL(lib_path)
    for name in (
        "carbonpy_sizeof_dense_span",
        "carbonpy_sizeof_dense_launch_span",
        "carbonpy_offsetof_dense_launch_span_data_view",
        "carbonpy_sizeof_dense_idx",
        "carbonpy_sizeof_dense_partition_data",
        "carbonpy_sizeof_dense_partition",
        "carbonpy_offsetof_dense_partition_span",
        "carbonpy_sizeof_neighbour_value_u8",
        "carbonpy_sizeof_neighbour_value_f64",
        "carbonpy_sizeof_block_span",
        "carbonpy_offsetof_block_span_bitmask_ptr",
        "carbonpy_offsetof_block_span_connectivity_ptr",
        "carbonpy_offsetof_block_span_origins_ptr",
        "carbonpy_offsetof_block_span_block_count",
        "carbonpy_offsetof_block_span_n_internal",
        "carbonpy_offsetof_block_span_iter_block_count",
        "carbonpy_offsetof_block_span_iter_block_offset",
        "carbonpy_offsetof_block_span_mem_x",
        "carbonpy_offsetof_block_span_mem_y",
        "carbonpy_offsetof_block_span_mem_z",
        "carbonpy_sizeof_mgrid_partition",
        "carbonpy_offsetof_mgrid_partition_data_ptr",
        "carbonpy_offsetof_mgrid_partition_ref_factor",
        "carbonpy_offsetof_mgrid_partition_components",
        "carbonpy_offsetof_mgrid_partition_own_span",
        "carbonpy_offsetof_mgrid_partition_parent_data_ptr",
        "carbonpy_offsetof_mgrid_partition_parent_block_id_ptr",
        "carbonpy_offsetof_mgrid_partition_parent_span",
        "carbonpy_offsetof_mgrid_partition_child_data_ptr",
        "carbonpy_offsetof_mgrid_partition_child_block_id_ptr",
        "carbonpy_offsetof_mgrid_partition_child_span",
        "carbonpy_offsetof_mgrid_partition_level",
        "carbonpy_offsetof_mgrid_partition_level_scale",
    ):
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int
        fn.argtypes = []
    for name in (
        "carbonpy_probe_dense_span",
        "carbonpy_probe_dense_idx",
        "carbonpy_probe_dense_partition_data",
    ):
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p]
    return lib


class TestPodLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, os.path.join(_repo_root(), "py"))
        try:
            cls.lib = _load_lib()
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        from carbon import warp_types

        cls.types = warp_types
        cls.CarbonBlockSpan = warp_types.CarbonBlockSpan
        cls.CarbonMgridPartitionF32 = warp_types.CarbonMgridPartitionF32

    def _probe(self, struct_cls: type, probe) -> ctypes.Structure:
        value = struct_cls()
        self.assertEqual(probe(ctypes.addressof(value)), 0)
        return value

    def _assert_fields(self, value: ctypes.Structure, expected: dict) -> None:
        self.assertEqual({name for name, _ in type(value)._fields_}, set(expected))
        for name, want in expected.items():
            self.assertEqual(getattr(value, name), want, name)

    def test_dense_sizes(self) -> None:
        t = self.types
        self.assertEqual(ctypes.sizeof(t.CarbonDenseSpan), self.lib.carbonpy_sizeof_dense_span())
        self.assertEqual(ctypes.sizeof(t.CarbonDenseLaunchSpan), self.lib.carbonpy_sizeof_dense_launch_span())
        self.assertEqual(
            _field_offset(t.CarbonDenseLaunchSpan, "data_view"), self.lib.carbonpy_offsetof_dense_launch_span_data_view()
        )
        self.assertEqual(ctypes.sizeof(t.CarbonDenseIdx), self.lib.carbonpy_sizeof_dense_idx())
        self.assertEqual(ctypes.sizeof(t.CarbonDensePartitionData), self.lib.carbonpy_sizeof_dense_partition_data())
        for part in t.DENSE_PARTITION_TYPES:
            self.assertEqual(ctypes.sizeof(part), self.lib.carbonpy_sizeof_dense_partition())
            self.assertEqual(_field_offset(part, "span"), self.lib.carbonpy_offsetof_dense_partition_span())
        self.assertEqual(ctypes.sizeof(t.CarbonNeighbourValueU8), self.lib.carbonpy_sizeof_neighbour_value_u8())
        self.assertEqual(ctypes.sizeof(t.CarbonNeighbourValueF64), self.lib.carbonpy_sizeof_neighbour_value_f64())

    def test_dense_span_mirrors_native(self) -> None:
        span = self._probe(self.types.CarbonDenseSpan, self.lib.carbonpy_probe_dense_span)
        self._assert_fields(
            span,
            {
                "haloed_x": 11,
                "haloed_y": 12,
                "haloed_z": 13,
                "global_x": 14,
                "global_y": 15,
                "global_z": 16,
                "xy_slab_elements": 17,
                "z_offset": 18,
                "halo_z": 19,
                "boundary_mode": 1,
                "origin_x": 20.5,
                "origin_y": 21.5,
                "origin_z": 22.5,
                "spacing": 23.5,
            },
        )

    def test_dense_idx_mirrors_native(self) -> None:
        idx = self._probe(self.types.CarbonDenseIdx, self.lib.carbonpy_probe_dense_idx)
        self._assert_fields(idx, {"x": 31, "y": 32, "z": 33, "offset": 34})

    def test_dense_partition_mirrors_native(self) -> None:
        data = self._probe(self.types.CarbonDensePartitionData, self.lib.carbonpy_probe_dense_partition_data)
        self._assert_fields(
            data,
            {
                "ptr": 0x4142434445464748,
                "data_view": 2,
                "origin_x": 49.5,
                "origin_y": 50.5,
                "origin_z": 51.5,
                "spacing": 52.5,
            },
        )

    def test_block_span_layout(self) -> None:
        span = self.CarbonBlockSpan
        self.assertEqual(ctypes.sizeof(span), self.lib.carbonpy_sizeof_block_span())
        pairs = (
            ("bitmask_ptr", self.lib.carbonpy_offsetof_block_span_bitmask_ptr),
            ("connectivity_ptr", self.lib.carbonpy_offsetof_block_span_connectivity_ptr),
            ("origins_ptr", self.lib.carbonpy_offsetof_block_span_origins_ptr),
            ("block_count", self.lib.carbonpy_offsetof_block_span_block_count),
            ("n_internal", self.lib.carbonpy_offsetof_block_span_n_internal),
            ("iter_block_count", self.lib.carbonpy_offsetof_block_span_iter_block_count),
            ("iter_block_offset", self.lib.carbonpy_offsetof_block_span_iter_block_offset),
            ("mem_x", self.lib.carbonpy_offsetof_block_span_mem_x),
            ("mem_y", self.lib.carbonpy_offsetof_block_span_mem_y),
            ("mem_z", self.lib.carbonpy_offsetof_block_span_mem_z),
        )
        for field, c_fn in pairs:
            self.assertEqual(_field_offset(span, field), c_fn(), field)

    def test_mgrid_partition_layout(self) -> None:
        part = self.CarbonMgridPartitionF32
        self.assertEqual(ctypes.sizeof(part), self.lib.carbonpy_sizeof_mgrid_partition())
        pairs = (
            ("data_ptr", self.lib.carbonpy_offsetof_mgrid_partition_data_ptr),
            ("ref_factor", self.lib.carbonpy_offsetof_mgrid_partition_ref_factor),
            ("components", self.lib.carbonpy_offsetof_mgrid_partition_components),
            ("own_span", self.lib.carbonpy_offsetof_mgrid_partition_own_span),
            ("parent_data_ptr", self.lib.carbonpy_offsetof_mgrid_partition_parent_data_ptr),
            ("parent_block_id_ptr", self.lib.carbonpy_offsetof_mgrid_partition_parent_block_id_ptr),
            ("parent_span", self.lib.carbonpy_offsetof_mgrid_partition_parent_span),
            ("child_data_ptr", self.lib.carbonpy_offsetof_mgrid_partition_child_data_ptr),
            ("child_block_id_ptr", self.lib.carbonpy_offsetof_mgrid_partition_child_block_id_ptr),
            ("child_span", self.lib.carbonpy_offsetof_mgrid_partition_child_span),
            ("level", self.lib.carbonpy_offsetof_mgrid_partition_level),
            ("level_scale", self.lib.carbonpy_offsetof_mgrid_partition_level_scale),
        )
        for field, c_fn in pairs:
            self.assertEqual(_field_offset(part, field), c_fn(), field)


if __name__ == "__main__":
    unittest.main()
