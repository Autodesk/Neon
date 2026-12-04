"""Recording loader for generated Carbon kernels.

The user factory runs once against a :class:`Loader`. Each access call returns a
:class:`Handle` token; the compute function closes over those tokens, and code
generation turns every token it references into a kernel argument.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, List, Optional


class AccessMode(IntEnum):
    Read = 0
    Write = 1
    ReadWrite = 2


class AccessPattern(IntEnum):
    Map = 0
    Stencil = 1


class GridKind(IntEnum):
    Dense = 0
    Block = 1
    Mgrid = 2
    Sub = 3


def grid_kind_of(grid) -> GridKind:
    from .block import Block
    from .dense import Dense
    from .multires import Mgrid
    from .sub_grid import SubGrid

    if isinstance(grid, Dense):
        return GridKind.Dense
    if isinstance(grid, Block):
        return GridKind.Block
    if isinstance(grid, Mgrid):
        return GridKind.Mgrid
    if isinstance(grid, SubGrid):
        return GridKind.Sub
    raise TypeError(f"unsupported grid type: {type(grid)!r}")


@dataclass(eq=False)
class Handle:
    """A field access declared on the loader; becomes one partition argument."""

    field: Any
    mode: AccessMode
    pattern: AccessPattern
    grid_kind: GridKind
    level: Optional[int] = None
    parent: bool = False
    child: bool = False

    @property
    def levels(self) -> List[int]:
        """Multires levels this access touches: its own, plus the parent / child level."""
        if self.level is None:
            return [0]
        return [self.level] + [self.level + 1] * self.parent + [self.level - 1] * self.child

    @property
    def partition_type(self) -> type:
        from .warp_types import (
            BLOCK_PARTITION_BY_SUFFIX,
            DENSE_PARTITION_BY_SUFFIX,
            MGRID_PARTITION_BY_SUFFIX,
            SUB_PARTITION_BY_SUFFIX,
        )

        table = {
            GridKind.Dense: DENSE_PARTITION_BY_SUFFIX,
            GridKind.Block: BLOCK_PARTITION_BY_SUFFIX,
            GridKind.Mgrid: MGRID_PARTITION_BY_SUFFIX,
            GridKind.Sub: SUB_PARTITION_BY_SUFFIX,
        }[self.grid_kind]
        return table[self.field.builtin_suffix]

    def partition(self, gpu: int, data_view: int):
        if self.grid_kind == GridKind.Mgrid:
            return self.field.get_cross_partition(self.level, gpu, data_view)
        return self.field.get_partition(gpu, data_view)

    def __repr__(self) -> str:
        return f"Handle({self.mode.name}, {self.pattern.name}, field={type(self.field).__name__})"


_ARRAY_TYPES: dict = {}


class ArrayHandle:
    """A Warp array passed to the kernel as an argument: a list with one array per GPU,
    or a single array when the kernel runs on one GPU.

    Arrays carry no skeleton dependency; order Warp work on them explicitly.
    """

    def __init__(self, arrays) -> None:
        import warp as wp

        per_gpu = isinstance(arrays, (list, tuple))
        items = list(arrays) if per_gpu else [arrays]
        if not items or not all(isinstance(a, wp.array) for a in items):
            raise TypeError("loader.array expects a wp.array or a list with one wp.array per GPU")
        first = items[0]
        for i, a in enumerate(items):
            if not a.device.is_cuda:
                raise ValueError("loader.array needs CUDA arrays")
            if a.dtype != first.dtype or a.ndim != first.ndim:
                raise TypeError("per-GPU arrays must share dtype and ndim")
        self.arrays = items
        self.per_gpu = per_gpu
        key = (first.dtype, first.ndim)
        if key not in _ARRAY_TYPES:
            _ARRAY_TYPES[key] = wp.array(dtype=first.dtype, ndim=first.ndim)
        self.partition_type = _ARRAY_TYPES[key]

    def check_gpus(self, devices) -> None:
        """Check the arrays against the system's CUDA ordinals: array ``g`` lives on ``devices[g]``."""
        n_gpus = len(devices)
        if not self.per_gpu and n_gpus > 1:
            raise ValueError(f"loader.array: pass a list with one array per GPU ({n_gpus} GPUs)")
        if self.per_gpu and len(self.arrays) != n_gpus:
            raise ValueError(f"loader.array got {len(self.arrays)} per-GPU arrays for {n_gpus} GPUs")
        for g, a in enumerate(self.arrays):
            if a.device.ordinal != devices[g]:
                raise ValueError(f"loader.array: array {g} lives on {a.device}, expected cuda:{devices[g]}")

    def partition(self, gpu: int, data_view: int):
        return self.arrays[gpu if self.per_gpu else 0].__ctype__()

    def __repr__(self) -> str:
        return f"ArrayHandle({self.partition_type.dtype.__name__}, ndim={self.partition_type.ndim})"


def _value_dtype(value, dtype):
    import warp as wp

    if dtype is not None:
        return dtype
    if isinstance(value, bool):
        return wp.bool
    if isinstance(value, int):
        return wp.int32
    if isinstance(value, float):
        return wp.float32
    if wp.types.type_is_scalar(type(value)) or isinstance(value, ctypes.Array):
        return type(value)
    raise TypeError(f"loader.value cannot infer a Warp type for {type(value).__name__}; pass dtype=")


class ValueHandle:
    """A scalar or vector passed to the kernel as an argument, updatable with ``Kernel.set``.

    Unlike a closure constant it is not compiled into the kernel, so new values need no recompile.
    """

    def __init__(self, value, dtype=None) -> None:
        self.partition_type = _value_dtype(value, dtype)
        self.value = self.encode(value)

    def encode(self, value):
        import warp as wp

        dtype = self.partition_type
        if isinstance(value, ctypes.Array):
            value = tuple(value)
        if wp.types.type_is_scalar(dtype):
            return dtype._type_(value.value if hasattr(value, "value") else value)
        return dtype(*value) if isinstance(value, (tuple, list)) else dtype(value)

    def partition(self, gpu: int, data_view: int):
        return self.value

    def __repr__(self) -> str:
        return f"ValueHandle({getattr(self.partition_type, '__name__', self.partition_type)})"


class Loader:
    """Declares the grid, the field accesses and the compute function of a kernel."""

    def __init__(self) -> None:
        self.grid = None
        self.level: Optional[int] = None
        self.handles: List[Handle] = []
        self.arrays: List[ArrayHandle] = []
        self.values: List[ValueHandle] = []
        self.compute_fn: Optional[Callable[..., Any]] = None
        self._grid_inferred = False

    def set_grid(self, grid, level: Optional[int] = None) -> None:
        """The grid the kernel iterates over; a SubGrid runs one thread per selected cell.

        Multires grids take the ``level`` the kernel runs on.
        """
        if self.handles:
            raise RuntimeError("loader.set_grid must be called before any field access")
        kind = grid_kind_of(grid)
        if (kind == GridKind.Mgrid) != (level is not None):
            raise ValueError("loader.set_grid takes a level for multires grids, and only for them")
        if level is not None and not 0 <= level < grid.depth:
            raise ValueError(f"level {level} out of range for a {grid.depth}-level grid")
        self.grid = grid
        self.level = level

    def _field_kind(self, field) -> GridKind:
        from .sub_grid import SubGrid, SubGridField

        if isinstance(field, SubGridField):
            if self.grid is not field.get_grid():
                if self._grid_inferred and self.grid is field.get_grid().parent:
                    self.grid = field.get_grid()
                else:
                    raise ValueError(
                        f"a SubGrid field can only be loaded by kernels over its own SubGrid; "
                        f"this kernel runs over {type(self.grid).__name__}"
                    )
            return GridKind.Sub
        if isinstance(self.grid, SubGrid):
            if field.get_grid() is not self.grid.parent:
                raise ValueError("a SubGrid kernel can only load its own fields and fields of its parent grid")
            return GridKind.Dense
        if field.get_grid() is not self.grid:
            raise ValueError(
                f"field belongs to a different {type(field.get_grid()).__name__}; "
                f"this kernel runs over {type(self.grid).__name__}"
            )
        return grid_kind_of(self.grid)

    def _access(self, field, mode: AccessMode, stencil: bool, parent: bool, child: bool) -> Handle:
        if self.grid is None:
            if grid_kind_of(field.get_grid()) == GridKind.Mgrid:
                raise RuntimeError("multires kernels must call loader.set_grid(grid, level=...)")
            self.grid = field.get_grid()
            self._grid_inferred = True
        kind = self._field_kind(field)
        if kind == GridKind.Sub and stencil:
            raise ValueError("SubGrid fields have no halo and cannot be stencil-read; stencil-read parent fields")
        if kind == GridKind.Dense and stencil:
            dense_grid = field.get_grid()
            span = dense_grid.get_span(0).span
            # More than one z-slab and no halo: Dense neighbour reads would leave the slab buffer.
            if int(span.halo_z) == 0 and int(span.haloed_z) < int(span.global_z):
                raise ValueError(
                    "stencil read on a Dense grid split into several z-slabs needs a z halo; "
                    "build it with carbon.Dense(..., halo_radius=1)"
                )
        if parent or child:
            if kind != GridKind.Mgrid:
                raise ValueError("parent / child access needs a multires grid")
            if parent and self.level + 1 >= self.grid.depth:
                raise ValueError(f"level {self.level} is the coarsest level and has no parent")
            if child and self.level == 0:
                raise ValueError("level 0 is the finest level and has no child")
        handle = Handle(
            field=field,
            mode=mode,
            pattern=AccessPattern.Stencil if stencil else AccessPattern.Map,
            grid_kind=kind,
            level=self.level,
            parent=parent,
            child=child,
        )
        self.handles.append(handle)
        return handle

    # ``parent`` / ``child``: the kernel also touches the coarser / finer level of a
    # multires field through its cross-level partition, so it depends on that level too.

    def read(self, field, *, stencil: bool = False, parent: bool = False, child: bool = False) -> Handle:
        return self._access(field, AccessMode.Read, stencil, parent, child)

    def read_stencil(self, field) -> Handle:
        return self._access(field, AccessMode.Read, True, False, False)

    def write(self, field, *, parent: bool = False, child: bool = False) -> Handle:
        return self._access(field, AccessMode.Write, False, parent, child)

    def read_write(self, field, *, parent: bool = False, child: bool = False) -> Handle:
        """Same-cell read and write. Writes are always local: for neighbour reads of a field the
        kernel also writes, declare a separate ``read_stencil`` handle on it."""
        return self._access(field, AccessMode.ReadWrite, False, parent, child)

    def array(self, arrays) -> ArrayHandle:
        """Pass a list with one ``wp.array`` per GPU (a single array on one GPU) as a kernel argument."""
        handle = ArrayHandle(arrays)
        self.arrays.append(handle)
        return handle

    def value(self, value, dtype=None) -> ValueHandle:
        """Pass a scalar or vector as a runtime kernel argument; change it with ``Kernel.set``.

        ``int`` maps to ``wp.int32`` and ``float`` to ``wp.float32`` unless ``dtype`` is given.
        """
        handle = ValueHandle(value, dtype)
        self.values.append(handle)
        return handle

    def compute(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Register the per-cell compute function (decorator). Its single parameter is the cell index."""
        if self.compute_fn is not None:
            raise RuntimeError("a kernel declares exactly one compute function")
        self.compute_fn = fn
        return fn
