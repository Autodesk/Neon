"""Warp-generated ``carbon::Kernel`` objects and the ``@carbon.kernel`` factory decorator."""

from __future__ import annotations

import ctypes
import functools
import inspect
from typing import Callable, Optional

from . import codegen
from .loader import GridKind, Loader, ValueHandle, grid_kind_of

DATA_VIEW_COUNT = 3


def register_kernel_api(gate) -> None:
    lib = gate.lib
    h = gate.handle_type
    lib.carbonpy_kernel_new.argtypes = [ctypes.POINTER(h), h, ctypes.c_int, ctypes.c_char_p]
    lib.carbonpy_kernel_delete.argtypes = [ctypes.POINTER(h)]
    lib.carbonpy_kernel_set_arg.argtypes = [h, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.carbonpy_kernel_set_launch_size.argtypes = [h, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.carbonpy_kernel_set_launch_shape.argtypes = [h, ctypes.c_int, ctypes.c_int] + [ctypes.c_int64] * 3 + [
        ctypes.c_uint32
    ] * 3
    lib.carbonpy_kernel_get_launch_shape.argtypes = [h, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32)]
    lib.carbonpy_kernel_load_function.argtypes = [h, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
    lib.carbonpy_kernel_add_token.argtypes = [h, ctypes.c_int, h, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.carbonpy_kernel_run.argtypes = [h, ctypes.c_int, ctypes.c_int]
    for fn in (
        lib.carbonpy_kernel_new,
        lib.carbonpy_kernel_delete,
        lib.carbonpy_kernel_set_arg,
        lib.carbonpy_kernel_set_launch_size,
        lib.carbonpy_kernel_set_launch_shape,
        lib.carbonpy_kernel_get_launch_shape,
        lib.carbonpy_kernel_load_function,
        lib.carbonpy_kernel_add_token,
        lib.carbonpy_kernel_run,
    ):
        fn.restype = ctypes.c_int


def _span(grid, kind: GridKind, level: Optional[int], gpu: int, view: int):
    if kind == GridKind.Mgrid:
        return grid.get_span(level, gpu, view)
    return grid.get_span(gpu, view)


def _span_type(kind: GridKind) -> type:
    from .warp_types import CarbonBlockSpan, CarbonDenseSpan, CarbonSubDenseSpan

    return {GridKind.Dense: CarbonDenseSpan, GridKind.Sub: CarbonSubDenseSpan}.get(kind, CarbonBlockSpan)


def _thread_count(span, kind: GridKind) -> int:
    if kind == GridKind.Dense:
        return int(span.ext_x) * int(span.ext_y) * int(span.ext_z)
    if kind == GridKind.Sub:
        return int(span.lane_count)
    return int(span.iter_block_count) * int(span.mem_x) * int(span.mem_y) * int(span.mem_z)


class Kernel:
    """A compiled kernel over one grid: generated Warp entry point plus its access tokens.

    Arguments are the grid span followed by one partition per referenced handle; their
    values are fixed per (gpu, data view) when the kernel is built.
    """

    def __init__(self, loader: Loader, name: str, driver=None) -> None:
        if loader.compute_fn is None:
            raise RuntimeError(f"kernel {name!r} must declare a compute function with @loader.compute")
        if loader.grid is None:
            raise RuntimeError(f"kernel {name!r} must declare a grid or at least one field access")

        self.name = name
        self.grid = loader.grid
        self.level = loader.level
        self.kind = grid_kind_of(self.grid)
        self.handles = list(loader.handles)
        self.arrays = list(loader.arrays)
        self._value_slots: dict = {}
        self.gate = self.grid.system.gate
        self.handle = self.gate.handle_type()
        self.driver = driver if driver is not None else self.grid.system.driver
        if driver is None:
            self.grid.system._driver_kernels.add(self)

        lib = self.gate.lib
        devices = self.grid.system.devices
        for array in self.arrays:
            array.check_gpus(devices)
        try:
            self.generated = codegen.generate(
                loader.compute_fn, self.handles + self.arrays + loader.values, _span_type(self.kind), name, devices
            )
            args = self.generated.handles
            self._value_slots = {
                n: (slot, h)
                for slot, (n, h) in enumerate(zip(self.generated.arg_names, args), start=1)
                if isinstance(h, ValueHandle)
            }
            rc = lib.carbonpy_kernel_new(
                ctypes.byref(self.handle), self.driver.handle, 1 + len(args), self.generated.key.encode()
            )
            if rc != 0:
                raise RuntimeError("carbonpy_kernel_new failed")
            symbol = self.generated.symbol.encode()
            for gpu, device in enumerate(devices):
                rc = lib.carbonpy_kernel_load_function(
                    self.handle, gpu, self.generated.path_by_device[device].encode(), symbol
                )
                if rc != 0:
                    raise RuntimeError(f"failed to load {self.generated.key} on cuda:{device}: {rc}")
                for view in range(DATA_VIEW_COUNT):
                    span = _span(self.grid, self.kind, self.level, gpu, view)
                    self._set_arg(gpu, view, 0, span)
                    for slot, handle in enumerate(args, start=1):
                        self._set_arg(gpu, view, slot, handle.partition(gpu, view))
                    self._set_launch(gpu, view, span)
            for handle in self.handles:
                for level in handle.levels:
                    rc = lib.carbonpy_kernel_add_token(
                        self.handle,
                        int(handle.grid_kind),
                        handle.field.handle,
                        level,
                        int(handle.mode),
                        int(handle.pattern) if level == handle.levels[0] else 0,
                    )
                    if rc != 0:
                        raise RuntimeError("carbonpy_kernel_add_token failed")
            if self.kind == GridKind.Sub:
                if lib.carbonpy_kernel_set_sub_grid_region(self.handle, self.grid.handle) != 0:
                    raise RuntimeError("carbonpy_kernel_set_sub_grid_region failed")
        except BaseException:
            self.delete()
            raise

    def _set_launch(self, gpu: int, view: int, span) -> None:
        lib = self.gate.lib
        if self.kind == GridKind.Dense:
            block = (ctypes.c_uint32 * 3)()
            if lib.carbonpy_dense_get_launch_block(self.grid.handle, gpu, view, block) != 0:
                raise RuntimeError("carbonpy_dense_get_launch_block failed")
            rc = lib.carbonpy_kernel_set_launch_shape(
                self.handle, gpu, view, span.ext_x, span.ext_y, span.ext_z, *block
            )
            if rc != 0:
                raise RuntimeError(f"carbonpy_kernel_set_launch_shape failed (gpu={gpu}, view={view}): {rc}")
            return
        if lib.carbonpy_kernel_set_launch_size(self.handle, gpu, view, _thread_count(span, self.kind)) != 0:
            raise RuntimeError("carbonpy_kernel_set_launch_size failed")

    def launch_shape(self, gpu: int = 0, data_view: int = 0):
        """``(grid, block)`` triples used for (``gpu``, ``data_view``)."""
        shape = (ctypes.c_uint32 * 6)()
        if self.gate.lib.carbonpy_kernel_get_launch_shape(self.handle, gpu, data_view, shape) != 0:
            raise RuntimeError("carbonpy_kernel_get_launch_shape failed")
        return tuple(shape[:3]), tuple(shape[3:])

    def _set_arg(self, gpu: int, view: int, slot: int, value) -> None:
        rc = self.gate.lib.carbonpy_kernel_set_arg(
            self.handle, gpu, view, slot, ctypes.addressof(value), ctypes.sizeof(value)
        )
        if rc != 0:
            raise RuntimeError(f"carbonpy_kernel_set_arg failed (gpu={gpu}, view={view}, slot={slot})")

    def set(self, **values) -> None:
        """Update runtime arguments declared with ``loader.value``, by their compute-body name.

        Takes effect from the next launch, including launches replayed by a skeleton.
        """
        unknown = set(values) - set(self._value_slots)
        if unknown:
            raise KeyError(f"{self.name}: no loader.value argument named {sorted(unknown)}; have {sorted(self._value_slots)}")
        n_gpus = self.grid.system.device_count
        for name, value in values.items():
            slot, handle = self._value_slots[name]
            handle.value = handle.encode(value)
            for gpu in range(n_gpus):
                for view in range(DATA_VIEW_COUNT):
                    self._set_arg(gpu, view, slot, handle.value)

    @property
    def source_path(self):
        """The generated module backing this kernel."""
        return self.generated.source_path

    def run(self, stream_idx: int = 0, data_view: int = 0) -> None:
        rc = self.gate.lib.carbonpy_kernel_run(self.handle, stream_idx, data_view)
        if rc != 0:
            raise RuntimeError(f"carbonpy_kernel_run failed for {self.name}: {rc}")

    def delete(self) -> None:
        if self.handle.value:
            self.gate.lib.carbonpy_kernel_delete(ctypes.byref(self.handle))

    def __enter__(self) -> "Kernel":
        return self

    def __exit__(self, *exc) -> None:
        self.delete()


def kernel(factory: Optional[Callable] = None, *, name: Optional[str] = None, driver=None):
    """Turn ``factory(loader, *args, **kwargs)`` into a function returning a :class:`Kernel`.

    The factory declares field accesses on the loader (each returns a handle) and one
    compute function with ``@loader.compute``; the compute function simply uses the
    handles it closes over.
    """

    def decorate(fn: Callable) -> Callable[..., Kernel]:
        @functools.wraps(fn)
        def build(*args, **kwargs) -> Kernel:
            loader = Loader()
            fn(loader, *args, **kwargs)
            return Kernel(loader, name or fn.__name__, driver=driver)

        # Callers pass everything but the loader, so that is the signature to report.
        signature = inspect.signature(fn)
        params = list(signature.parameters.values())[1:]
        build.__signature__ = signature.replace(parameters=params)
        return build

    if factory is not None:
        return decorate(factory)
    return decorate
