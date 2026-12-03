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
        self._finish_init()

    @classmethod
    def distributed(cls, gate: Gate) -> "System":
        """One-GPU System for this MPI rank (one rank per GPU; launch with ``mpirun`` / ``srun``).

        Initialises MPI unless the host application already did, and pins the rank's CUDA
        device. Dense grids built on it split z into one slab per rank. ``delete`` finalises MPI
        when this System initialised it.
        """
        if gate.lib.carbonpy_has_distributed() != 1:
            raise RuntimeError(
                "libcarbonpy was built without MPI; rebuild it with -DCARBON_ENABLE_MPI=ON "
                "(see scripts/py-mpi-cuda12.sh)"
            )
        self = cls.__new__(cls)
        self.gate = gate
        self.handle = gate.handle_type()
        if gate.lib.carbonpy_system_new_distributed(ctypes.byref(self.handle)) != 0:
            raise RuntimeError("carbonpy_system_new_distributed failed")
        self._finish_init()
        return self

    def _finish_init(self) -> None:
        n = self.gate.lib.carbonpy_system_gpu_count(self.handle)
        self.devices: List[int] = [self.gate.lib.carbonpy_system_device_id(self.handle, g) for g in range(n)]
        self._driver = None
        self._driver_kernels: weakref.WeakSet = weakref.WeakSet()

    @property
    def rank(self) -> int:
        """MPI rank of this process (0 for a single-process System)."""
        return self.gate.lib.carbonpy_system_world_rank(self.handle)

    @property
    def world_size(self) -> int:
        """Number of MPI ranks (1 for a single-process System)."""
        return self.gate.lib.carbonpy_system_world_size(self.handle)

    def all_ranks_equal(self, value: int) -> bool:
        """Collective: ``True`` on every rank iff every rank passed the same ``value``."""
        rc = self.gate.lib.carbonpy_system_all_ranks_equal(self.handle, int(value))
        if rc < 0:
            raise RuntimeError("carbonpy_system_all_ranks_equal failed")
        return rc == 1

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
