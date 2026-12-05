"""Named checkpoints of Dense, Block and Mgrid fields (``carbon::CheckpointWriter`` / ``Reader``).

A checkpoint is a directory holding ``manifest.json`` (written last, by :meth:`CheckpointWriter.commit`),
one file per field and, for Block / Mgrid, the brick topology::

    with carbon.CheckpointWriter("ckpt_100", grid, step=100, time=0.5) as w:
        w.add("rho", rho)                       # bin: raw (blocks, z, y, x, c) array
        w.add("u", u, file_format="npz")        # Mgrid: one "level_<l>" array per level
        w.add("f0", f, level=0)                 # Mgrid: just level 0

    grid = carbon.Mgrid.from_checkpoint(system, "ckpt_100")   # same bricks, any GPU count
    with carbon.CheckpointReader("ckpt_100", grid) as r:
        rho = r.new_field("rho")
        r.load("f0", f, default_value=0.0)      # other levels take the default

Block / Mgrid payloads are numpy-readable: ``np.load("ckpt_100/u.npy")`` has shape
``(blocks, MemZ, MemY, MemX, components)`` with bricks in (z, y, x) origin order, and files
rewritten by ``numpy.save`` / ``numpy.savez`` (uncompressed) load back. Dense fields are stored
in carbon's native binary format and take ``bin`` only. Errors raise ``ValueError`` (bad
arguments, or a grid / dtype / topology that does not match the checkpoint), ``KeyError`` (an
unknown field) or ``RuntimeError`` (I/O, truncated or corrupt files).
"""

from __future__ import annotations

import ctypes
import os
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .system import System

FORMATS = ("bin", "npy", "npz")

_KIND_DENSE, _KIND_BLOCK, _KIND_MGRID, _KIND_DENSE_DISG = 0, 1, 2, 3
_KIND_NAMES = {_KIND_DENSE: "Dense", _KIND_BLOCK: "Block", _KIND_MGRID: "Mgrid", _KIND_DENSE_DISG: "DenseDisg"}
_VALUE_CTYPES = {0: ctypes.c_float, 1: ctypes.c_double, 2: ctypes.c_int32, 3: ctypes.c_int64, 4: ctypes.c_uint8}
_NAME_CAPACITY = 256


def register_checkpoint_api(gate) -> None:
    lib = gate.lib
    h = gate.handle_type
    hp = ctypes.POINTER(h)
    signatures = {
        "carbonpy_checkpoint_writer_new": [hp, ctypes.c_int, h, ctypes.c_char_p, ctypes.c_int64, ctypes.c_double],
        "carbonpy_checkpoint_writer_add": [h, ctypes.c_char_p, h, ctypes.c_int, ctypes.c_int],
        "carbonpy_checkpoint_writer_commit": [h],
        "carbonpy_checkpoint_writer_delete": [hp],
        "carbonpy_checkpoint_reader_new": [hp, ctypes.c_int, h, ctypes.c_char_p],
        "carbonpy_checkpoint_reader_step": [h, ctypes.POINTER(ctypes.c_int64)],
        "carbonpy_checkpoint_reader_time": [h, ctypes.POINTER(ctypes.c_double)],
        "carbonpy_checkpoint_reader_topology_id": [h, ctypes.POINTER(ctypes.c_uint64)],
        "carbonpy_checkpoint_reader_field_count": [h, ctypes.POINTER(ctypes.c_int)],
        "carbonpy_checkpoint_reader_field_name": [h, ctypes.c_int, ctypes.c_char_p, ctypes.c_int],
        "carbonpy_checkpoint_reader_field_info": [
            h,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ],
        "carbonpy_checkpoint_reader_load": [h, ctypes.c_char_p, h, ctypes.c_void_p],
        "carbonpy_checkpoint_reader_delete": [hp],
        "carbonpy_checkpoint_grid_info": [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ],
        "carbonpy_block_new_from_checkpoint": [hp, h, ctypes.c_char_p],
        "carbonpy_mgrid_new_from_checkpoint": [hp, h, ctypes.c_char_p],
    }
    for name, argtypes in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int
    lib.carbonpy_checkpoint_last_error.argtypes = []
    lib.carbonpy_checkpoint_last_error.restype = ctypes.c_char_p


def _check(gate, rc: int, what: str) -> None:
    if rc == 0:
        return
    message = (gate.lib.carbonpy_checkpoint_last_error() or b"").decode("utf-8", "replace")
    detail = f"{what}: {message}" if message else f"{what} failed (code {rc})"
    if rc == -3:
        raise KeyError(detail)
    if rc in (-1, -2):
        raise ValueError(detail)
    raise RuntimeError(detail)


def _encode_path(directory) -> bytes:
    path = os.fspath(directory)
    if isinstance(path, bytes):
        return path
    if not path:
        raise ValueError("checkpoint directory must be a non-empty path")
    return path.encode("utf-8")


def _encode_name(name) -> bytes:
    if not isinstance(name, str) or not name:
        raise ValueError(f"checkpoint field name must be a non-empty str, got {name!r}")
    return name.encode("utf-8")


def _warp_dtype(tag: str):
    import warp as wp

    return {"f32": wp.float32, "f64": wp.float64, "i32": wp.int32, "i64": wp.int64, "u8": wp.uint8}[tag]


def _kind_of(grid) -> int:
    from .loader import GridKind, grid_kind_of

    kind = grid_kind_of(grid)
    if kind == GridKind.Sub:
        raise TypeError("checkpoints cover Dense, Block and Mgrid grids, not SubGrid")
    return int(kind)


def _require_own_field(grid, field) -> None:
    if field.get_grid() is not grid:
        raise ValueError("the field was not created on this checkpoint's grid")


def grid_info(gate, directory) -> dict:
    """The grid section of ``directory``'s manifest: ``kind``, ``extent``, ``depth``, ``ref_factor``."""
    kind = ctypes.c_int()
    extent = (ctypes.c_int64 * 3)()
    depth = ctypes.c_int()
    ref_factor = ctypes.c_int()
    rc = gate.lib.carbonpy_checkpoint_grid_info(
        _encode_path(directory), ctypes.byref(kind), extent, ctypes.byref(depth), ctypes.byref(ref_factor)
    )
    _check(gate, rc, f"checkpoint {os.fspath(directory)!r}")
    return {
        "kind": _KIND_NAMES.get(kind.value, str(kind.value)),
        "extent": tuple(int(v) for v in extent),
        "depth": depth.value,
        "ref_factor": ref_factor.value,
    }


def new_grid_from_checkpoint(cls, system: "System", directory, kind: int):
    """Rebuild a Block / Mgrid (``cls``) on ``system`` from the topology stored in ``directory``."""
    gate = system.gate
    info = grid_info(gate, directory)
    if info["kind"] != _KIND_NAMES[kind]:
        raise ValueError(f"checkpoint {os.fspath(directory)!r} holds a {info['kind']} grid, not a {_KIND_NAMES[kind]}")
    grid = cls.__new__(cls)
    grid.system = system
    grid.gate = gate
    grid.handle = gate.handle_type()
    new = gate.lib.carbonpy_block_new_from_checkpoint if kind == _KIND_BLOCK else gate.lib.carbonpy_mgrid_new_from_checkpoint
    _check(gate, new(ctypes.byref(grid.handle), system.handle, _encode_path(directory)), f"{cls.__name__}.from_checkpoint")
    return grid, info


class CheckpointWriter:
    """Write fields of one grid to the checkpoint directory ``directory``.

    Call :meth:`add` per field, then :meth:`commit`; as a context manager the checkpoint is
    committed when the block exits without an exception. Under MPI every rank makes the same
    calls in the same order (each rank writes its own shard).
    """

    def __init__(self, directory, grid, step: int = 0, time: float = 0.0) -> None:
        self.grid = grid
        self.gate = grid.gate
        self.handle = self.gate.handle_type()
        rc = self.gate.lib.carbonpy_checkpoint_writer_new(
            ctypes.byref(self.handle), _kind_of(grid), grid.handle, _encode_path(directory), int(step), float(time)
        )
        _check(self.gate, rc, "CheckpointWriter")

    def add(self, name: str, field, file_format: str = "bin", level: Optional[int] = None) -> "CheckpointWriter":
        """Store ``field`` under ``name``.

        ``file_format`` is ``"bin"`` (all grids), ``"npy"`` (Block / Mgrid) or ``"npz"`` (Mgrid).
        ``level`` stores one Mgrid level only; ``None`` stores every level.
        """
        if file_format not in FORMATS:
            raise ValueError(f"file_format must be one of {FORMATS}, got {file_format!r}")
        if level is None:
            level_code = -1
        elif isinstance(level, bool) or not isinstance(level, int) or level < 0:
            raise ValueError(f"level must be a non-negative int or None, got {level!r}")
        else:
            level_code = level
        _require_own_field(self.grid, field)
        rc = self.gate.lib.carbonpy_checkpoint_writer_add(
            self.handle, _encode_name(name), field.handle, FORMATS.index(file_format), level_code
        )
        _check(self.gate, rc, f"CheckpointWriter.add({name!r})")
        return self

    def commit(self) -> None:
        """Seal the checkpoint by writing ``manifest.json``. Idempotent."""
        _check(self.gate, self.gate.lib.carbonpy_checkpoint_writer_commit(self.handle), "CheckpointWriter.commit")

    def delete(self) -> None:
        if self.handle.value:
            self.gate.lib.carbonpy_checkpoint_writer_delete(ctypes.byref(self.handle))

    def __enter__(self) -> "CheckpointWriter":
        return self

    def __exit__(self, exc_type, *exc) -> None:
        try:
            if exc_type is None:
                self.commit()
        finally:
            self.delete()


class CheckpointReader:
    """Read a committed checkpoint into fields of ``grid``.

    The grid must match the checkpoint: same extent and, for Block / Mgrid, the same bricks
    (build it with ``Block.from_checkpoint`` / ``Mgrid.from_checkpoint``).
    """

    def __init__(self, directory, grid) -> None:
        self.grid = grid
        self.gate = grid.gate
        self.handle = self.gate.handle_type()
        rc = self.gate.lib.carbonpy_checkpoint_reader_new(
            ctypes.byref(self.handle), _kind_of(grid), grid.handle, _encode_path(directory)
        )
        _check(self.gate, rc, "CheckpointReader")

    @property
    def step(self) -> int:
        out = ctypes.c_int64()
        _check(self.gate, self.gate.lib.carbonpy_checkpoint_reader_step(self.handle, ctypes.byref(out)), "step")
        return out.value

    @property
    def time(self) -> float:
        out = ctypes.c_double()
        _check(self.gate, self.gate.lib.carbonpy_checkpoint_reader_time(self.handle, ctypes.byref(out)), "time")
        return out.value

    @property
    def topology_id(self) -> int:
        """FNV-1a 64 id of the stored brick topology (0 for Dense)."""
        out = ctypes.c_uint64()
        rc = self.gate.lib.carbonpy_checkpoint_reader_topology_id(self.handle, ctypes.byref(out))
        _check(self.gate, rc, "topology_id")
        return out.value

    @property
    def field_names(self) -> list:
        count = ctypes.c_int()
        _check(self.gate, self.gate.lib.carbonpy_checkpoint_reader_field_count(self.handle, ctypes.byref(count)), "field_names")
        names = []
        buf = ctypes.create_string_buffer(_NAME_CAPACITY)
        for i in range(count.value):
            rc = self.gate.lib.carbonpy_checkpoint_reader_field_name(self.handle, i, buf, _NAME_CAPACITY)
            _check(self.gate, rc, "field_names")
            names.append(buf.value.decode("utf-8"))
        return names

    def field_info(self, name: str) -> dict:
        """``dtype`` ("f32", ...), ``components``, ``file_format`` and ``level`` (``None`` = all) of ``name``."""
        dtype = ctypes.create_string_buffer(16)
        components, file_format, level = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        rc = self.gate.lib.carbonpy_checkpoint_reader_field_info(
            self.handle,
            _encode_name(name),
            dtype,
            16,
            ctypes.byref(components),
            ctypes.byref(file_format),
            ctypes.byref(level),
        )
        _check(self.gate, rc, f"field_info({name!r})")
        return {
            "dtype": dtype.value.decode("utf-8"),
            "components": components.value,
            "file_format": FORMATS[file_format.value],
            "level": None if level.value < 0 else level.value,
        }

    def load(self, name: str, field, default_value=None) -> None:
        """Load ``name`` into ``field``. ``default_value`` fills the Mgrid levels a single-level
        checkpoint does not store, and is then required."""
        _require_own_field(self.grid, field)
        default_ptr = None
        if default_value is not None:
            value = _VALUE_CTYPES[field.dtype_code](default_value)
            default_ptr = ctypes.cast(ctypes.pointer(value), ctypes.c_void_p)
        rc = self.gate.lib.carbonpy_checkpoint_reader_load(self.handle, _encode_name(name), field.handle, default_ptr)
        _check(self.gate, rc, f"CheckpointReader.load({name!r})")

    def new_field(self, name: str, default_value=None):
        """A new field on the grid with ``name``'s dtype and components, loaded from the checkpoint."""
        info = self.field_info(name)
        field = self.grid.new_field(info["components"], dtype=_warp_dtype(info["dtype"]))
        try:
            self.load(name, field, default_value=default_value)
        except Exception:
            field.delete()
            raise
        return field

    def delete(self) -> None:
        if self.handle.value:
            self.gate.lib.carbonpy_checkpoint_reader_delete(ctypes.byref(self.handle))

    def __enter__(self) -> "CheckpointReader":
        return self

    def __exit__(self, *exc) -> None:
        self.delete()
