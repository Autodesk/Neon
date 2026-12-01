"""Field fill / copy / host-gather kernels for Carbon grids.

Uses ``@carbon.kernel`` so the package no longer depends on the explicit span-form
``carbon.ops`` surface. Dense fill/copy write every owned cell; Block/Mgrid fill, copy
and scatter iterate active voxels only.
"""

from typing import Any

import warp as wp

from .kernel import kernel as carbon_kernel


def _dtypes():
    return (
        (wp.float32, "f32"),
        (wp.float64, "f64"),
        (wp.int32, "i32"),
        (wp.int64, "i64"),
        (wp.uint8, "u8"),
    )


def _fill_dense(dtype, suffix: str):
    @carbon_kernel(name=f"dense_fill_{suffix}")
    def fill(loader, f, fill_value, ncomp: int):
        fh = loader.write(f)
        v = loader.value(fill_value, dtype=dtype)

        @loader.compute
        def body(idx: Any):
            for c in range(ncomp):
                fh.write(idx, c, v)

    return fill


def _fill_mgrid(dtype, suffix: str):
    @carbon_kernel(name=f"mgrid_fill_{suffix}")
    def fill(loader, f, fill_value, ncomp: int, level: int):
        loader.set_grid(f.get_grid(), level=level)
        fh = loader.write(f)
        v = loader.value(fill_value, dtype=dtype)

        @loader.compute
        def body(idx: Any):
            for c in range(ncomp):
                fh.write(idx, c, v)

    return fill


def _copy_dense(suffix: str):
    @carbon_kernel(name=f"dense_copy_{suffix}")
    def copy(loader, dst, src, ncomp: int):
        dh = loader.write(dst)
        sh = loader.read(src)

        @loader.compute
        def body(idx: Any):
            for c in range(ncomp):
                dh.write(idx, c, sh.read(idx, c))

    return copy


def _copy_mgrid(suffix: str):
    @carbon_kernel(name=f"mgrid_copy_{suffix}")
    def copy(loader, dst, src, ncomp: int, level: int):
        loader.set_grid(dst.get_grid(), level=level)
        dh = loader.write(dst)
        sh = loader.read(src)

        @loader.compute
        def body(idx: Any):
            for c in range(ncomp):
                dh.write(idx, c, sh.read(idx, c))

    return copy


def _scatter_block(suffix: str):
    from . import ops

    @carbon_kernel(name=f"block_scatter_{suffix}")
    def scatter(loader, f, out_arr, ncomp: int):
        fh = loader.read(f)
        buf = loader.array(out_arr)

        @loader.compute
        def body(idx: Any):
            g = fh.global_idx(idx)
            gx = ops.get_x(g)
            gy = ops.get_y(g)
            gz = ops.get_z(g)
            for c in range(ncomp):
                buf[c, gx, gy, gz] = fh.read(idx, c)

    return scatter


def _scatter_mgrid(suffix: str):
    from . import ops

    @carbon_kernel(name=f"mgrid_scatter_{suffix}")
    def scatter(loader, f, out_arr, ncomp: int, level: int):
        loader.set_grid(f.get_grid(), level=level)
        fh = loader.read(f)
        buf = loader.array(out_arr)
        scale = 2**level

        @loader.compute
        def body(idx: Any):
            g = fh.global_idx(idx)
            gx = ops.get_x(g) // scale
            gy = ops.get_y(g) // scale
            gz = ops.get_z(g) // scale
            for c in range(ncomp):
                buf[c, gx, gy, gz] = fh.read(idx, c)

    return scatter


_DENSE_FILL = {suffix: _fill_dense(dtype, suffix) for dtype, suffix in _dtypes()}
_DENSE_COPY = {suffix: _copy_dense(suffix) for _, suffix in _dtypes()}
_BLOCK_FILL = {suffix: (None, _fill_mgrid(dtype, suffix)) for dtype, suffix in _dtypes()}
_BLOCK_COPY = {suffix: (None, _copy_mgrid(suffix)) for _, suffix in _dtypes()}
_SCATTER = {suffix: (_scatter_block(suffix), _scatter_mgrid(suffix)) for _, suffix in _dtypes()}


def _system_of(field):
    for attr in ("dense", "block", "mgrid"):
        grid = getattr(field, attr, None)
        if grid is not None:
            return grid.system
    raise TypeError(f"{type(field).__name__} has no grid")


def _run(kernel):
    with kernel as k:
        k.run()


def dense_fill(field, value) -> None:
    """Write ``value`` into every component of every owned cell of ``field``."""
    try:
        factory = _DENSE_FILL[field.builtin_suffix]
    except KeyError as exc:
        raise ValueError(f"dense_fill: unsupported dtype suffix {field.builtin_suffix!r}") from exc
    _run(factory(field, field.dtype(value), int(field.components)))


def dense_copy(dst, src) -> None:
    """Copy every component of every owned cell from ``src`` into ``dst``."""
    if dst.builtin_suffix != src.builtin_suffix:
        raise ValueError(f"dense_copy: dtype mismatch {dst.builtin_suffix!r} != {src.builtin_suffix!r}")
    if int(dst.components) != int(src.components):
        raise ValueError(f"dense_copy: component mismatch {int(dst.components)} != {int(src.components)}")
    try:
        factory = _DENSE_COPY[dst.builtin_suffix]
    except KeyError as exc:
        raise ValueError(f"dense_copy: unsupported dtype suffix {dst.builtin_suffix!r}") from exc
    _run(factory(dst, src, int(dst.components)))


def mgrid_fill(field, value, level: int) -> None:
    """Write ``value`` into every component of every active cell of ``field`` at ``level``."""
    try:
        _, factory = _BLOCK_FILL[field.builtin_suffix]
    except KeyError as exc:
        raise ValueError(f"mgrid_fill: unsupported dtype suffix {field.builtin_suffix!r}") from exc
    _run(factory(field, field.dtype(value), int(field.components), level))


def mgrid_copy(dst, src, level: int) -> None:
    """Copy every component of every active cell at ``level`` from ``src`` into ``dst``."""
    if dst.builtin_suffix != src.builtin_suffix:
        raise ValueError(f"mgrid_copy: dtype mismatch {dst.builtin_suffix!r} != {src.builtin_suffix!r}")
    if int(dst.components) != int(src.components):
        raise ValueError(f"mgrid_copy: component mismatch {int(dst.components)} != {int(src.components)}")
    try:
        _, factory = _BLOCK_COPY[dst.builtin_suffix]
    except KeyError as exc:
        raise ValueError(f"mgrid_copy: unsupported dtype suffix {dst.builtin_suffix!r}") from exc
    _run(factory(dst, src, int(dst.components), level))


def _scatter_to_numpy(field, factory, extent, level=None):
    import numpy as np

    ncomp = int(field.components)
    gx, gy, gz = extent
    np_dtype = wp.dtype_to_numpy(field.dtype)
    out = np.zeros((ncomp, gx, gy, gz), dtype=np_dtype)

    system = _system_of(field)
    devices = []
    buffers = []
    for gpu in range(system.device_count):
        device = wp.get_device(system.get_device_name(gpu))
        devices.append(device)
        buffers.append(wp.zeros((ncomp, gx, gy, gz), dtype=field.dtype, device=device))

    if level is None:
        _run(factory(field, buffers if len(buffers) > 1 else buffers[0], ncomp))
    else:
        _run(factory(field, buffers if len(buffers) > 1 else buffers[0], ncomp, level))

    for device in devices:
        wp.synchronize_device(device)
    for buf in buffers:
        out += buf.numpy()
    return out


def block_to_numpy(field):
    """Gather every active cell of a Block field into a ``(components, x, y, z)`` host array."""
    try:
        factory, _ = _SCATTER[field.builtin_suffix]
    except KeyError as exc:
        raise ValueError(f"block_to_numpy: unsupported dtype suffix {field.builtin_suffix!r}") from exc
    return _scatter_to_numpy(field, factory, field.block.extent)


def mgrid_to_numpy(field, level: int):
    """Gather every active cell at ``level`` from all devices into a host array.

    Returns an array of shape ``(components, gx, gy, gz)`` where ``(gx, gy, gz)`` is the
    level's global voxel extent. Inactive cells read back as zero.
    """
    try:
        _, factory = _SCATTER[field.builtin_suffix]
    except KeyError as exc:
        raise ValueError(f"mgrid_to_numpy: unsupported dtype suffix {field.builtin_suffix!r}") from exc
    return _scatter_to_numpy(field, factory, field.mgrid.level_extent(level), level=level)
