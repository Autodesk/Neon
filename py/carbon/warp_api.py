"""Public Warp bindings and module-scoped compilation inputs for Carbon.

Descriptors are non-owning snapshots. Kernels retain their fields until all
queued work has completed; raw descriptors must not outlive their owner.
"""

from __future__ import annotations

import sys
from pathlib import Path

import warp as wp
import warp.experimental.build

from . import ops

_INCLUDE_DIR = Path(__file__).resolve().parents[2] / "libcarbonpy" / "include"
_HEADERS = (
    "carbonpy/warp_common.h",
    "carbonpy/warp_values.h",
    "carbonpy/warp_partition_types.h",
    "carbonpy/warp_dense.h",
    "carbonpy/warp_block.h",
    "carbonpy/warp_mgrid.h",
    "carbonpy/warp_carbon.h",
    "carbonpy/warp_sub_grid.h",
)

_CONFIGURED_MODULES: set[str] = set()
_CACHED_BUILD_OPTIONS: wp.ModuleBuildOptions | None = None


NATIVE_NAMESPACE = "carbon_warp"
_OPS_NAMESPACE = f"{NATIVE_NAMESPACE}::ops"


def add_type(ctype, name: str, *, fields: dict | None = None):
    """Register a Carbon POD transport value (``carbon_warp::<name>``) with byte-snapshot semantics.

    ``fields`` exposes C++ data members as read-only attributes in kernels.
    """
    return wp.experimental.build.add_native_type(
        ctype,
        native_name=f"{NATIVE_NAMESPACE}::{name}",
        fields=fields,
        initializer="bytes",
    )


def add_builtin(name: str, *, input_types: dict, value_type, native_func: str | None = None, doc: str = ""):
    """Expose ``carbon_warp::ops::<native_func>`` as ``carbon.ops.<name>``.

    Out-params that map to C++ ``T&`` must be declared as ``wp.ref[T]``.
    """
    function = wp.experimental.build.add_builtin(
        name,
        dict(input_types),
        value_type,
        native_name=f"{_OPS_NAMESPACE}::{native_func if native_func is not None else name}",
        scope=ops,
        doc=doc,
    )
    setattr(ops, name, function)
    return function


def add_method(ctype, name: str, *, input_types: dict, value_type, native_func: str | None = None, doc: str = ""):
    """Expose ``carbon_warp::ops::<native_func>`` as ``value.<name>(...)`` on a native type.

    The C++ function must take the receiver as its first parameter.
    """
    return wp.experimental.build.add_method(
        ctype,
        name,
        dict(input_types),
        value_type,
        native_name=f"{_OPS_NAMESPACE}::{native_func if native_func is not None else name}",
        doc=doc,
    )


def _nvrtc_virtual_headers() -> dict[str, str]:
    """Jitify-derived NVRTC stdlib stubs (same set Neon uses on this Warp preview)."""
    # Prefer the stubs bundled with the Warp preview's Neon partner tree.
    candidates = [
        Path(__file__).resolve().parents[3] / "warp" / "partner" / "neon" / "py" / "neon" / "_nvrtc_headers",
        Path(__file__).resolve().parents[2] / "warp" / "partner" / "neon" / "py" / "neon" / "_nvrtc_headers",
    ]
    for root in candidates:
        init = root / "__init__.py"
        if init.is_file():
            import importlib.util

            spec = importlib.util.spec_from_file_location("carbon._nvrtc_headers", init)
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            return mod.virtual_headers()
    return {}


def build_options() -> wp.ModuleBuildOptions:
    """Return content-hashed CUDA compilation inputs for Carbon headers."""
    global _CACHED_BUILD_OPTIONS
    if _CACHED_BUILD_OPTIONS is not None:
        return _CACHED_BUILD_OPTIONS
    include_dir = str(_INCLUDE_DIR)
    dependencies = [str(_INCLUDE_DIR / h) for h in _HEADERS]
    _CACHED_BUILD_OPTIONS = wp.ModuleBuildOptions(
        extra_cuda_include_dirs=[include_dir],
        cuda_headers=["carbonpy/warp_carbon.h", "carbonpy/warp_sub_grid.h"],
        extra_cuda_headers=_nvrtc_virtual_headers(),
        extra_build_dependencies=dependencies,
    )
    return _CACHED_BUILD_OPTIONS


def configure_warp_module(module=None) -> None:
    """Apply Carbon build options and disable backward for a Warp module.

    With ``module=None``, configures the calling Python module. Idempotent:
    modules already configured are skipped so repeated ``carbon.init`` calls
    in tests do not thrash module hashes.
    """
    if module is None:
        module = sys._getframe(1).f_globals.get("__name__")
        if not module:
            raise RuntimeError("configure_warp_module: cannot resolve caller module")
    if isinstance(module, str):
        key = module
    else:
        key = getattr(module, "name", None) or getattr(module, "__name__", None) or str(module)
    if key in _CONFIGURED_MODULES:
        return
    wp.set_module_build_options(build_options(), key="carbon", module=module)
    wp.set_module_options({"enable_backward": False}, module=module)
    _CONFIGURED_MODULES.add(key)
