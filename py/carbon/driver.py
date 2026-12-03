"""Per-GPU CUDA contexts and stream slots used to launch generated kernels."""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gate import Gate


class CudaDriver:
    def __init__(self, system) -> None:
        self.system = system
        self.gate = system.gate
        self.handle = self.gate.handle_type()
        rc = self.gate.lib.carbonpy_cuda_driver_new(ctypes.byref(self.handle), system.handle)
        if rc != 0:
            raise RuntimeError("carbonpy_cuda_driver_new failed")

    def delete(self) -> None:
        if self.handle.value:
            self.gate.lib.carbonpy_cuda_driver_delete(ctypes.byref(self.handle))

    def __enter__(self) -> "CudaDriver":
        return self

    def __exit__(self, *exc) -> None:
        self.delete()


def register_driver_api(gate: Gate) -> None:
    lib = gate.lib
    lib.carbonpy_cuda_driver_new.argtypes = [ctypes.POINTER(gate.handle_type), gate.handle_type]
    lib.carbonpy_cuda_driver_new.restype = ctypes.c_int
    lib.carbonpy_cuda_driver_delete.argtypes = [ctypes.POINTER(gate.handle_type)]
    lib.carbonpy_cuda_driver_delete.restype = ctypes.c_int
