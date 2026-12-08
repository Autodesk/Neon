"""Carbon Python / NVIDIA Warp bindings (CUDA-only)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from .gate import Gate
from .index3d import Index_3d
from .system import System
from .dense import Dense, DenseField
from .block import Block, BlockField
from .checkpoint import CheckpointReader, CheckpointWriter
from .multires import Mgrid, MgridField
from .driver import CudaDriver
from .kernel import Kernel, kernel
from .loader import AccessMode, AccessPattern, ArrayHandle, Handle, Loader, ValueHandle
from .report import Report
from .skeleton import Skeleton
from .skeleton_config import OCC, SkeletonConfig
from .sub_grid import SubGrid, SubGridField

if TYPE_CHECKING:
    import warp as wp

__all__ = [
    "Gate",
    "Index_3d",
    "System",
    "Dense",
    "DenseField",
    "Block",
    "BlockField",
    "CheckpointReader",
    "CheckpointWriter",
    "Mgrid",
    "MgridField",
    "SubGrid",
    "SubGridField",
    "AccessMode",
    "AccessPattern",
    "CudaDriver",
    "ArrayHandle",
    "Handle",
    "Kernel",
    "kernel",
    "Loader",
    "ValueHandle",
    "Report",
    "Skeleton",
    "SkeletonConfig",
    "OCC",
    "init",
    "init_warp",
    "ops",
    "configure_warp_module",
    "WARP_BRANCH",
    "WARP_COMMIT",
    "WARP_REPO",
]

from . import codegen  # noqa: E402
from . import ops  # noqa: E402
from .warp_api import configure_warp_module  # noqa: E402

WARP_REPO = "https://github.com/nvlukasz/warp.git"
WARP_BRANCH = "external-source-preview"
WARP_COMMIT = "4fa2680b1"


def init_warp() -> None:
    import warp as wp

    wp.init()
    from .warp_builtins import register_carbon_warp_types

    register_carbon_warp_types()


def init(enable_warp: bool = False, distributed: bool = False) -> Gate:
    """Load libcarbonpy. Pass ``distributed=True`` before building ``System.distributed``."""
    gate = Gate(global_symbols=distributed)
    rc = gate.lib.carbonpy_init()
    if rc != 0:
        raise RuntimeError(f"carbonpy_init failed with code {rc}")
    if enable_warp:
        init_warp()
        # Configure the caller's module so its @wp.kernel definitions see Carbon headers.
        from .warp_api import configure_warp_module

        caller = __import__("sys")._getframe(1).f_globals.get("__name__")
        if caller:
            configure_warp_module(caller)
    return gate
