"""ctypes mirrors of the transport PODs in libcarbonpy/include/carbonpy/warp_partition_types.h.

Each partition and neighbour value has one class per field dtype, named like its
``carbon_warp::`` counterpart so Warp resolves methods by value type. All dtype variants
of a partition share one layout; libcarbonpy fills them type-erased.
"""

import ctypes

_DTYPE_CTYPES = {
    "f32": ctypes.c_float,
    "f64": ctypes.c_double,
    "i32": ctypes.c_int32,
    "i64": ctypes.c_int64,
    "u8": ctypes.c_uint8,
}


def _dtype_family(family: str, layout) -> dict:
    """``{suffix: <family><SUFFIX>}``, one empty subclass of ``layout`` per dtype."""
    return {suffix: type(f"{family}{suffix.upper()}", (layout,), {}) for suffix in _DTYPE_CTYPES}


class CarbonDenseSpan(ctypes.Structure):
    """Byte mirror of ``carbon::detail::dense::Span`` (one GPU's haloed slab)."""

    _fields_ = [
        ("haloed_x", ctypes.c_int32),
        ("haloed_y", ctypes.c_int32),
        ("haloed_z", ctypes.c_int32),
        ("global_x", ctypes.c_int32),
        ("global_y", ctypes.c_int32),
        ("global_z", ctypes.c_int32),
        ("xy_slab_elements", ctypes.c_int64),
        ("z_offset", ctypes.c_int32),
        ("halo_z", ctypes.c_int32),
        ("boundary_mode", ctypes.c_uint8),
        ("origin_x", ctypes.c_float),
        ("origin_y", ctypes.c_float),
        ("origin_z", ctypes.c_float),
        ("spacing", ctypes.c_float),
    ]


class CarbonDenseLaunchSpan(ctypes.Structure):
    """Dense kernel argument for one (GPU, data view): the span plus the view it iterates."""

    _fields_ = [
        ("span", CarbonDenseSpan),
        ("data_view", ctypes.c_uint8),
    ]


class CarbonDensePartitionData(ctypes.Structure):
    """Byte mirror of ``carbon::detail::dense::Partition<T, C>``."""

    _fields_ = [
        ("ptr", ctypes.c_uint64),
        ("data_view", ctypes.c_uint8),
        ("origin_x", ctypes.c_float),
        ("origin_y", ctypes.c_float),
        ("origin_z", ctypes.c_float),
        ("spacing", ctypes.c_float),
    ]


class _CarbonDensePartitionLayout(ctypes.Structure):
    _fields_ = [
        ("data", CarbonDensePartitionData),
        ("span", CarbonDenseSpan),
    ]



class CarbonBlockSpan(ctypes.Structure):
    _fields_ = [
        ("bitmask_ptr", ctypes.c_uint64),
        ("connectivity_ptr", ctypes.c_uint64),
        ("origins_ptr", ctypes.c_uint64),
        ("block_count", ctypes.c_uint32),
        ("n_internal", ctypes.c_uint32),
        ("iter_block_count", ctypes.c_uint32),
        ("iter_block_offset", ctypes.c_uint32),
        ("mem_x", ctypes.c_int32),
        ("mem_y", ctypes.c_int32),
        ("mem_z", ctypes.c_int32),
    ]


class _CarbonBlockPartitionLayout(ctypes.Structure):
    _fields_ = [
        ("data_ptr", ctypes.c_uint64),
        ("components", ctypes.c_int32),
        ("span", CarbonBlockSpan),
    ]



class _CarbonMgridPartitionLayout(ctypes.Structure):
    _fields_ = [
        ("data_ptr", ctypes.c_uint64),
        ("ref_factor", ctypes.c_int32),
        ("components", ctypes.c_int32),
        ("own_span", CarbonBlockSpan),
        ("parent_data_ptr", ctypes.c_uint64),
        ("parent_block_id_ptr", ctypes.c_uint64),
        ("parent_span", CarbonBlockSpan),
        ("child_data_ptr", ctypes.c_uint64),
        ("child_block_id_ptr", ctypes.c_uint64),
        ("child_span", CarbonBlockSpan),
        ("level", ctypes.c_int32),
        ("level_scale", ctypes.c_int32),
    ]



class CarbonIndex3(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int64),
        ("y", ctypes.c_int64),
        ("z", ctypes.c_int64),
    ]


class CarbonDenseIdx(ctypes.Structure):
    """Byte mirror of ``carbon::detail::dense::Idx``: buffer-relative cell and its offset."""

    _fields_ = [
        ("x", ctypes.c_int32),
        ("y", ctypes.c_int32),
        ("z", ctypes.c_int32),
        ("offset", ctypes.c_int64),
    ]


class CarbonBlockIdx(ctypes.Structure):
    _fields_ = [
        ("block_idx", ctypes.c_uint32),
        ("x", ctypes.c_int32),
        ("y", ctypes.c_int32),
        ("z", ctypes.c_int32),
    ]


class CarbonSubDenseSpan(ctypes.Structure):
    _fields_ = [
        ("table_ptr", ctypes.c_uint64),
        ("lane_offset", ctypes.c_int64),
        ("lane_count", ctypes.c_int64),
    ]


class CarbonSubDenseIdx(ctypes.Structure):
    _fields_ = [
        ("parent", CarbonDenseIdx),
        ("lane", ctypes.c_int64),
    ]


class _CarbonSubPartitionLayout(ctypes.Structure):
    _fields_ = [
        ("data_ptr", ctypes.c_uint64),
        ("count", ctypes.c_int64),
    ]


DENSE_PARTITION_BY_SUFFIX = _dtype_family("CarbonDensePartition", _CarbonDensePartitionLayout)
BLOCK_PARTITION_BY_SUFFIX = _dtype_family("CarbonBlockPartition", _CarbonBlockPartitionLayout)
MGRID_PARTITION_BY_SUFFIX = _dtype_family("CarbonMgridPartition", _CarbonMgridPartitionLayout)
SUB_PARTITION_BY_SUFFIX = _dtype_family("CarbonSubPartition", _CarbonSubPartitionLayout)
NEIGHBOUR_VALUE_BY_SUFFIX = {
    suffix: type(
        f"CarbonNeighbourValue{suffix.upper()}",
        (ctypes.Structure,),
        {"_fields_": [("value", ctype), ("valid", ctypes.c_bool)]},
    )
    for suffix, ctype in _DTYPE_CTYPES.items()
}

(
    CarbonDensePartitionF32,
    CarbonDensePartitionF64,
    CarbonDensePartitionI32,
    CarbonDensePartitionI64,
    CarbonDensePartitionU8,
) = DENSE_PARTITION_BY_SUFFIX.values()
(
    CarbonBlockPartitionF32,
    CarbonBlockPartitionF64,
    CarbonBlockPartitionI32,
    CarbonBlockPartitionI64,
    CarbonBlockPartitionU8,
) = BLOCK_PARTITION_BY_SUFFIX.values()
(
    CarbonMgridPartitionF32,
    CarbonMgridPartitionF64,
    CarbonMgridPartitionI32,
    CarbonMgridPartitionI64,
    CarbonMgridPartitionU8,
) = MGRID_PARTITION_BY_SUFFIX.values()
(
    CarbonSubPartitionF32,
    CarbonSubPartitionF64,
    CarbonSubPartitionI32,
    CarbonSubPartitionI64,
    CarbonSubPartitionU8,
) = SUB_PARTITION_BY_SUFFIX.values()
(
    CarbonNeighbourValueF32,
    CarbonNeighbourValueF64,
    CarbonNeighbourValueI32,
    CarbonNeighbourValueI64,
    CarbonNeighbourValueU8,
) = NEIGHBOUR_VALUE_BY_SUFFIX.values()

CarbonDensePartition = CarbonDensePartitionF32
CarbonBlockPartition = CarbonBlockPartitionF32
CarbonMgridPartition = CarbonMgridPartitionF32
CarbonNeighbourValue = CarbonNeighbourValueF32

DENSE_PARTITION_TYPES = tuple(DENSE_PARTITION_BY_SUFFIX.values())
BLOCK_PARTITION_TYPES = tuple(BLOCK_PARTITION_BY_SUFFIX.values())
MGRID_PARTITION_TYPES = tuple(MGRID_PARTITION_BY_SUFFIX.values())
NEIGHBOUR_VALUE_TYPES = tuple(NEIGHBOUR_VALUE_BY_SUFFIX.values())

WARP_PARTITION_NATIVE_NAMES = {
    cls: cls.__name__ for cls in DENSE_PARTITION_TYPES + BLOCK_PARTITION_TYPES + MGRID_PARTITION_TYPES
}
WARP_NEIGHBOUR_VALUE_NATIVE_NAMES = {cls: cls.__name__ for cls in NEIGHBOUR_VALUE_TYPES}
