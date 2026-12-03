#!/usr/bin/env python3
"""Neon mGrid activation rules for sparse Mgrid masks (host-only, no GPU needed)."""

import os
import sys
import unittest

import numpy as np

from _carbon_case import _repo_root

sys.path.insert(0, os.path.join(_repo_root(), "py"))

from carbon.multires._activation import neon_activation  # noqa: E402


def _mask(shape, *boxes):
    m = np.zeros(shape, np.int32)
    for lo, hi in boxes:
        m[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = 1
    return m


def _box(shape, lo, hi):
    return _mask(shape, (lo, hi)).astype(bool)


class MgridActivation(unittest.TestCase):
    def test_block_filling(self) -> None:
        (l0,) = neon_activation([_mask((8, 8, 8), ((3, 3, 3), (4, 4, 4)))], [(0, 0, 0)], (8, 8, 8), 2)
        np.testing.assert_array_equal(l0, _box((8, 8, 8), (2, 2, 2), (4, 4, 4)))

    def test_origin_and_clipping(self) -> None:
        (l0,) = neon_activation([np.ones((4, 4, 4), np.int32)], [(6, 0, 0)], (8, 8, 8), 2)
        np.testing.assert_array_equal(l0, _box((8, 8, 8), (6, 0, 0), (8, 4, 4)))

    def test_parent_activation(self) -> None:
        masks = [_mask((8, 8, 8), ((4, 4, 4), (5, 5, 5))), np.zeros((4, 4, 4), np.int32)]
        _, l1 = neon_activation(masks, [(0, 0, 0)] * 2, (8, 8, 8), 2)
        np.testing.assert_array_equal(l1, _box((4, 4, 4), (2, 2, 2), (3, 3, 3)))

    def test_cull_overlaps(self) -> None:
        masks = [_mask((16, 16, 16), ((4, 4, 4), (12, 12, 12))), np.ones((8, 8, 8), np.int32)]
        _, kept = neon_activation(masks, [(0, 0, 0)] * 2, (16, 16, 16), 2, cull_overlaps=False)
        np.testing.assert_array_equal(kept, np.ones((8, 8, 8), bool))
        _, culled = neon_activation(masks, [(0, 0, 0)] * 2, (16, 16, 16), 2)
        expected = np.ones((8, 8, 8), bool)
        expected[3:5, 3:5, 3:5] = False
        np.testing.assert_array_equal(culled, expected)

    def test_cull_ignores_out_of_domain_neighbours(self) -> None:
        masks = [np.ones((8, 8, 8), np.int32), np.ones((4, 4, 4), np.int32)]
        _, l1 = neon_activation(masks, [(0, 0, 0)] * 2, (8, 8, 8), 2)
        self.assertFalse(l1.any())

    def test_strong_balance(self) -> None:
        masks = [
            _mask((16, 16, 16), ((0, 0, 0), (2, 2, 2))),
            np.zeros((8, 8, 8), np.int32),
            np.ones((4, 4, 4), np.int32),
        ]
        origins = [(0, 0, 0)] * 3
        _, loose, _ = neon_activation(
            masks, origins, (16, 16, 16), 2, cull_overlaps=False, strong_balance=False
        )
        np.testing.assert_array_equal(loose, _box((8, 8, 8), (0, 0, 0), (1, 1, 1)))
        _, balanced, _ = neon_activation(masks, origins, (16, 16, 16), 2, cull_overlaps=False)
        np.testing.assert_array_equal(balanced, _box((8, 8, 8), (0, 0, 0), (2, 2, 2)))


if __name__ == "__main__":
    unittest.main()
