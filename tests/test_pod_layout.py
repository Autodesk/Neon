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
        "carbonpy_offsetof_dense_span_ext_x",
        "carbonpy_offsetof_dense_span_ext_y",
        "carbonpy_offsetof_dense_span_ext_z",
        "carbonpy_offsetof_dense_span_logic_x",
        "carbonpy_offsetof_dense_span_logic_y",
        "carbonpy_offsetof_dense_span_logic_z",
        "carbonpy_offsetof_dense_span_pitch_xy",
        "carbonpy_offsetof_dense_span_z_offset",
        "carbonpy_offsetof_dense_span_halo_x",
        "carbonpy_offsetof_dense_span_halo_y",
        "carbonpy_offsetof_dense_span_halo_z",
        "carbonpy_offsetof_dense_span_global_x",
        "carbonpy_offsetof_dense_span_global_y",
        "carbonpy_offsetof_dense_span_global_z",
        "carbonpy_offsetof_dense_span_boundary_mode",
        "carbonpy_offsetof_dense_span_data_view",
        "carbonpy_sizeof_dense_idx",
        "carbonpy_offsetof_dense_idx_ix",
        "carbonpy_offsetof_dense_idx_iy",
        "carbonpy_offsetof_dense_idx_iz",
        "carbonpy_offsetof_dense_idx_offset",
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
    return lib


class TestPodLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, os.path.join(_repo_root(), "py"))
        try:
            cls.lib = _load_lib()
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        from carbon.warp_types import (
            CarbonBlockSpan,
            CarbonDenseIdx,
            CarbonDenseSpan,
            CarbonMgridPartitionF32,
        )

        cls.CarbonDenseSpan = CarbonDenseSpan
        cls.CarbonDenseIdx = CarbonDenseIdx
        cls.CarbonBlockSpan = CarbonBlockSpan
        cls.CarbonMgridPartitionF32 = CarbonMgridPartitionF32

    def test_dense_span_layout(self) -> None:
        span = self.CarbonDenseSpan
        self.assertEqual(ctypes.sizeof(span), self.lib.carbonpy_sizeof_dense_span())
        pairs = (
            ("ext_x", self.lib.carbonpy_offsetof_dense_span_ext_x),
            ("ext_y", self.lib.carbonpy_offsetof_dense_span_ext_y),
            ("ext_z", self.lib.carbonpy_offsetof_dense_span_ext_z),
            ("logic_x", self.lib.carbonpy_offsetof_dense_span_logic_x),
            ("logic_y", self.lib.carbonpy_offsetof_dense_span_logic_y),
            ("logic_z", self.lib.carbonpy_offsetof_dense_span_logic_z),
            ("pitch_xy", self.lib.carbonpy_offsetof_dense_span_pitch_xy),
            ("z_offset", self.lib.carbonpy_offsetof_dense_span_z_offset),
            ("halo_x", self.lib.carbonpy_offsetof_dense_span_halo_x),
            ("halo_y", self.lib.carbonpy_offsetof_dense_span_halo_y),
            ("halo_z", self.lib.carbonpy_offsetof_dense_span_halo_z),
            ("global_x", self.lib.carbonpy_offsetof_dense_span_global_x),
            ("global_y", self.lib.carbonpy_offsetof_dense_span_global_y),
            ("global_z", self.lib.carbonpy_offsetof_dense_span_global_z),
            ("boundary_mode", self.lib.carbonpy_offsetof_dense_span_boundary_mode),
            ("data_view", self.lib.carbonpy_offsetof_dense_span_data_view),
        )
        for field, c_fn in pairs:
            self.assertEqual(_field_offset(span, field), c_fn(), field)

    def test_dense_idx_layout(self) -> None:
        idx = self.CarbonDenseIdx
        self.assertEqual(ctypes.sizeof(idx), self.lib.carbonpy_sizeof_dense_idx())
        pairs = (
            ("ix", self.lib.carbonpy_offsetof_dense_idx_ix),
            ("iy", self.lib.carbonpy_offsetof_dense_idx_iy),
            ("iz", self.lib.carbonpy_offsetof_dense_idx_iz),
            ("offset", self.lib.carbonpy_offsetof_dense_idx_offset),
        )
        for field, c_fn in pairs:
            self.assertEqual(_field_offset(idx, field), c_fn(), field)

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
