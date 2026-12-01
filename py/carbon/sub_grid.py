"""``carbon::SubGrid<Dense>``: a packed subset of a Dense grid's cells with compact fields.

Build one with :meth:`carbon.Dense.new_sub_grid` from a one-component ``uint8`` label
field. Kernels over a SubGrid run one thread per selected cell; inside them parent
(Dense) fields are read and written at the cell's parent location and SubGrid fields
at its lane.
"""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Iterable

from .dtypes import resolve_dtype

if TYPE_CHECKING:
    from .dense import Dense, DenseField


def register_sub_grid_api(gate) -> None:
    from .warp_types import CarbonSubDenseSpan

    lib = gate.lib
    h = gate.handle_type
    i64p = ctypes.POINTER(ctypes.c_int64)
    signatures = {
        "carbonpy_dense_sub_grid_new": [
            ctypes.POINTER(h),
            h,
            h,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_char_p,
        ],
        "carbonpy_sub_grid_delete": [ctypes.POINTER(h)],
        "carbonpy_sub_grid_count": [h, ctypes.c_int, i64p, i64p],
        "carbonpy_sub_grid_get_span": [h, ctypes.c_int, ctypes.c_int, ctypes.POINTER(CarbonSubDenseSpan)],
        "carbonpy_sub_grid_global_locations": [h, ctypes.c_int, i64p],
        "carbonpy_sub_grid_field_new": [ctypes.POINTER(h), h, ctypes.c_int, ctypes.c_int],
        "carbonpy_sub_grid_field_delete": [ctypes.POINTER(h)],
        "carbonpy_sub_grid_field_get_partition": [h, ctypes.c_int, ctypes.c_void_p],
        "carbonpy_kernel_set_sub_grid_region": [h, h],
    }
    for name, argtypes in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int


class SubGridField:
    """A packed field over a :class:`SubGrid`: ``components`` planes of one value per lane."""

    def __init__(self, sub_grid: "SubGrid", components: int, dtype) -> None:
        if not 1 <= components <= 4:
            raise ValueError("SubGrid fields support 1 to 4 components")
        self.sub_grid = sub_grid
        self.gate = sub_grid.gate
        self.components = components
        info = resolve_dtype(dtype)
        self.dtype = dtype
        self.dtype_code = info.code
        self.builtin_suffix = info.suffix
        self.handle = self.gate.handle_type()
        rc = self.gate.lib.carbonpy_sub_grid_field_new(ctypes.byref(self.handle), sub_grid.handle, components, info.code)
        if rc != 0:
            raise RuntimeError("carbonpy_sub_grid_field_new failed")

    def get_grid(self) -> "SubGrid":
        return self.sub_grid

    def get_partition(self, device: int = 0, data_view: int = 0):
        from .warp_types import SUB_PARTITION_BY_SUFFIX

        del data_view
        part = SUB_PARTITION_BY_SUFFIX[self.builtin_suffix]()
        rc = self.gate.lib.carbonpy_sub_grid_field_get_partition(self.handle, device, ctypes.byref(part))
        if rc != 0:
            raise RuntimeError("carbonpy_sub_grid_field_get_partition failed")
        return part

    def to_numpy(self):
        """Every lane of every GPU as ``(components, total_count)``, in GPU then lane order.

        Column ``k`` matches row ``k`` of :meth:`SubGrid.global_locations`.
        """
        import numpy as np
        import warp as wp

        planes = []
        for dev in range(self.sub_grid.gpu_count):
            part = self.get_partition(dev)
            n = int(part.count)
            if n == 0:
                continue
            buf = wp.array(ptr=int(part.data_ptr), dtype=self.dtype, shape=(self.components * n,), device=self.sub_grid.system.get_device_name(dev))
            planes.append(buf.numpy().reshape(self.components, n))
        if not planes:
            return np.zeros((self.components, 0), dtype=wp.dtype_to_numpy(self.dtype))
        return np.concatenate(planes, axis=1)

    def delete(self) -> None:
        if self.handle.value:
            self.gate.lib.carbonpy_sub_grid_field_delete(ctypes.byref(self.handle))

    def __enter__(self) -> "SubGridField":
        return self

    def __exit__(self, *exc) -> None:
        self.delete()


class SubGrid:
    """The cells of a Dense grid whose ``uint8`` label is in ``labels``; immutable."""

    name = "SubGrid"

    def __init__(self, parent: "Dense", label_field: "DenseField", labels: Iterable[int], name: str = "sub_grid") -> None:
        import warp as wp

        if label_field.get_grid() is not parent or label_field.dtype is not wp.uint8 or label_field.components != 1:
            raise TypeError("SubGrid labels must be a 1-component uint8 field of the parent grid")
        label_list = sorted({int(v) for v in labels})
        if not label_list or any(not 0 <= v <= 255 for v in label_list):
            raise ValueError("labels must be a non-empty set of values in [0, 255]")
        self.parent = parent
        self.system = parent.system
        self.gate = parent.gate
        self.labels = tuple(label_list)
        self.handle = self.gate.handle_type()
        values = (ctypes.c_uint8 * len(label_list))(*label_list)
        rc = self.gate.lib.carbonpy_dense_sub_grid_new(
            ctypes.byref(self.handle), parent.handle, label_field.handle, values, len(label_list), name.encode()
        )
        if rc != 0:
            raise RuntimeError("carbonpy_dense_sub_grid_new failed")

    @property
    def gpu_count(self) -> int:
        return self.system.get_num_devices()

    def count(self, gpu: int) -> int:
        n = ctypes.c_int64()
        rc = self.gate.lib.carbonpy_sub_grid_count(self.handle, gpu, ctypes.byref(n), None)
        if rc != 0:
            raise RuntimeError("carbonpy_sub_grid_count failed")
        return int(n.value)

    @property
    def total_count(self) -> int:
        return sum(self.count(g) for g in range(self.gpu_count))

    def get_span(self, device: int = 0, data_view: int = 0):
        from .warp_types import CarbonSubDenseSpan

        span = CarbonSubDenseSpan()
        rc = self.gate.lib.carbonpy_sub_grid_get_span(self.handle, device, data_view, ctypes.byref(span))
        if rc != 0:
            raise RuntimeError("carbonpy_sub_grid_get_span failed")
        return span

    def global_locations(self):
        """Global ``(x, y, z)`` of every lane as ``(total_count, 3)``, in GPU then lane order."""
        import numpy as np

        blocks = []
        for gpu in range(self.gpu_count):
            n = self.count(gpu)
            out = np.zeros((n, 3), dtype=np.int64)
            if n:
                rc = self.gate.lib.carbonpy_sub_grid_global_locations(
                    self.handle, gpu, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
                )
                if rc != 0:
                    raise RuntimeError("carbonpy_sub_grid_global_locations failed")
            blocks.append(out)
        return np.concatenate(blocks, axis=0)

    def new_field(self, components: int = 1, dtype=None) -> SubGridField:
        if dtype is None:
            import warp as wp

            dtype = wp.float32
        return SubGridField(self, components, dtype)

    def delete(self) -> None:
        if self.handle.value:
            self.gate.lib.carbonpy_sub_grid_delete(ctypes.byref(self.handle))

    def __enter__(self) -> "SubGrid":
        return self

    def __exit__(self, *exc) -> None:
        self.delete()
