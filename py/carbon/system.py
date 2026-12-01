"""Object-oriented handle for a Carbon multi-GPU System."""

from __future__ import annotations

import ctypes
import weakref
from typing import TYPE_CHECKING, List, Optional, Sequence

if TYPE_CHECKING:
    from .gate import Gate


class System:
    """Owns a ``carbon::System`` handle; the root of the grid object graph.

    ``devices`` lists the CUDA ordinals to run on (default: every visible GPU). GPU index ``g``
    of the system, as used by partitions, spans and per-GPU kernel arrays, is device
    ``devices[g]``.
    """

    def __init__(self, gate: Gate, devices: Optional[Sequence[int]] = None) -> None:
        self.gate = gate
        self.handle = gate.handle_type()
        if devices is None:
            rc = gate.lib.carbonpy_system_new(ctypes.byref(self.handle))
        else:
            ids = [int(d) for d in devices]
            visible = gate.lib.carbonpy_device_count()
            if not ids or len(set(ids)) != len(ids) or not all(0 <= d < visible for d in ids):
                raise ValueError(f"System devices must be distinct CUDA ordinals in [0, {visible}); got {list(devices)}")
            rc = gate.lib.carbonpy_system_new_devices(ctypes.byref(self.handle), (ctypes.c_int * len(ids))(*ids), len(ids))
        if rc != 0:
            raise RuntimeError("carbonpy_system_new failed")
        n = gate.lib.carbonpy_system_gpu_count(self.handle)
        self.devices: List[int] = [gate.lib.carbonpy_system_device_id(self.handle, g) for g in range(n)]
        self._driver = None
        self._driver_kernels: weakref.WeakSet = weakref.WeakSet()

    @property
    def driver(self):
        """The CUDA driver shared by kernels built without an explicit one."""
        if self._driver is None:
            from .driver import CudaDriver

            self._driver = CudaDriver(self)
        return self._driver

    @property
    def device_count(self) -> int:
        """Number of GPUs in this system."""
        return len(self.devices)

    def get_num_devices(self) -> int:
        """Neon-parity alias for ``device_count``."""
        return len(self.devices)

    def get_device_name(self, gpu: int) -> str:
        """The Warp device string of the system's GPU ``gpu``."""
        return f"cuda:{self.devices[gpu]}"

    def delete(self) -> None:
        if self._driver is not None:
            # Native kernels unload their modules through the driver, so they go first.
            for kernel in list(self._driver_kernels):
                kernel.delete()
            self._driver.delete()
            self._driver = None
        if self.handle.value:
            self.gate.lib.carbonpy_system_delete(ctypes.byref(self.handle))

    def __enter__(self) -> "System":
        return self

    def __exit__(self, *exc) -> None:
        self.delete()
