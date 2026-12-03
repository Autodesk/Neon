"""Shared unittest base for Carbon Python tests."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def warp_external_build_skip_reason() -> str | None:
    """Return a skip reason unless ``warp.experimental.build`` is importable."""
    if importlib.util.find_spec("warp") is None:
        return "warp module not installed"
    if importlib.util.find_spec("warp.experimental.build") is None:
        return "warp.experimental.build not available; need Warp >= 1.20 / external-source-preview"
    return None


class CarbonCase(unittest.TestCase):
    """Common gate / System / ownership for Carbon Python tests.

    Subclasses may set ``devices`` (a list of CUDA ordinals) to restrict the System.
    Host-only tests that never need a System should set ``needs_system = False``.
    """

    devices = None
    needs_system = True
    needs_warp = True

    @classmethod
    def setUpClass(cls) -> None:
        root = _repo_root()
        lib_path = os.path.join(
            root, "py", "carbon", "lib", f"linux_{os.uname().machine}", "libcarbonpy.so"
        )
        if not os.path.isfile(lib_path):
            raise unittest.SkipTest(f"libcarbonpy not built at {lib_path}")
        sys.path.insert(0, os.path.join(root, "py"))

        if cls.needs_warp:
            reason = warp_external_build_skip_reason()
            if reason:
                raise unittest.SkipTest(reason)

        import numpy as np

        import carbon

        cls.np = np
        cls.carbon = carbon
        if cls.needs_warp:
            import warp as wp

            cls.wp = wp
            cls.gate = carbon.init(enable_warp=True)
        else:
            cls.wp = None
            cls.gate = carbon.init(enable_warp=False)
        cls.n_gpus = cls.gate.lib.carbonpy_device_count()
        if cls.needs_system and cls.n_gpus <= 0:
            raise unittest.SkipTest("no CUDA devices visible")

    def setUp(self) -> None:
        self._owned = []
        self.system = None
        if self.needs_system:
            kwargs = {}
            if self.devices is not None:
                kwargs["devices"] = self.devices
            self.system = self.carbon.System(self.gate, **kwargs)

    def tearDown(self) -> None:
        for obj in reversed(self._owned):
            obj.delete()
        if self.system is not None:
            self.system.delete()
            self.system = None

    def keep(self, obj):
        self._owned.append(obj)
        return obj
