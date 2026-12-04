"""Register Carbon POD types and the handle-method / free-function ops used by kernels.

The public device surface is:

- ``carbon.ops.get_x/y/z``, ``carbon.ops.ngh_idx``
- used by generated modules only: ``carbon.ops.set_and_validate`` (Dense, after
  ``carbon.launch.thread_ijk``) and ``carbon.ops.set_from_thread`` (Block, SubGrid)
- partition handle methods: ``read``, ``write``, ``global_idx``, ``neighbour``,
  ``read_ngh``, ``is_valid``, and the Mgrid cross-level / LBM ops
- neighbour-value helpers ``value``, ``value_or``, ``valid``
"""

import warp as wp

from . import warp_api
from .warp_types import (
    BLOCK_PARTITION_BY_SUFFIX,
    BLOCK_PARTITION_TYPES,
    CarbonBlockIdx,
    CarbonBlockSpan,
    CarbonDenseIdx,
    CarbonDenseLaunchSpan,
    CarbonDensePartitionData,
    CarbonDenseSpan,
    CarbonIndex3,
    DENSE_PARTITION_BY_SUFFIX,
    DENSE_PARTITION_TYPES,
    MGRID_PARTITION_BY_SUFFIX,
    MGRID_PARTITION_TYPES,
    NEIGHBOUR_VALUE_BY_SUFFIX,
    NEIGHBOUR_VALUE_TYPES,
    SUB_PARTITION_BY_SUFFIX,
    WARP_NEIGHBOUR_VALUE_NATIVE_NAMES,
    WARP_PARTITION_NATIVE_NAMES,
    CarbonSubDenseIdx,
    CarbonSubDenseSpan,
)

_SCALAR_DTYPES = (
    ("f32", wp.float32),
    ("f64", wp.float64),
    ("i32", wp.int32),
    ("i64", wp.int64),
)

# Every grid also stores uint8 (LBM masks: bc_mask / missing_mask / solid_mask).
_DTYPES = _SCALAR_DTYPES + (("u8", wp.uint8),)


def _register_carbon_builtin(
    key: str,
    *,
    input_types: dict,
    value_type,
    native_func: str | None = None,
) -> None:
    warp_api.add_builtin(key, input_types=input_types, value_type=value_type, native_func=native_func)


def _common_partition_ops(idx_type, value_type, nv_type) -> tuple:
    """``(name, inputs after the receiver, return type)`` shared by every partition kind."""
    offset = {"ox": int, "oy": int, "oz": int}
    return (
        ("global_idx", {"idx": idx_type}, CarbonIndex3),
        ("read", {"idx": idx_type, "component_id": int}, value_type),
        ("write", {"idx": idx_type, "component_id": int, "value": value_type}, None),
        ("neighbour", {"idx": idx_type, **offset, "component_id": int}, nv_type),
        (
            "read_ngh",
            {"idx": idx_type, **offset, "component_id": int, "alternative": value_type},
            value_type,
        ),
        (
            "read_ngh",
            {
                "idx": idx_type,
                "ngh": CarbonIndex3,
                "component_id": int,
                "alternative": value_type,
                "is_valid": wp.ref[wp.bool],
            },
            value_type,
        ),
    )


def _mgrid_partition_ops(value_type) -> tuple:
    """Multires ops on the cross-level partition (own level, parent and child).

    The LBM ops are left out for uint8, which has no atomic add for ``mres_lbm_store_op``.
    """
    idx = CarbonBlockIdx
    ops = (
        ("read_parent", {"idx": idx, "component_id": int}, value_type),
        ("read_child", {"idx": idx, "ox": int, "oy": int, "oz": int, "component_id": int}, value_type),
        ("has_child", {"idx": idx}, wp.bool),
        ("has_parent", {"idx": idx}, wp.bool),
        ("has_finer_ngh", {"idx": idx, "ngh": CarbonIndex3}, wp.bool),
        (
            "lbm_read_coarser_ngh",
            {
                "idx": idx,
                "ngh": CarbonIndex3,
                "card": int,
                "alternative": value_type,
                "valid": wp.ref[wp.bool],
            },
            value_type,
        ),
        (
            "mres_lbm_store_op",
            {"idx": idx, "card": int, "ngh": CarbonIndex3, "value": value_type},
            None,
        ),
    )
    if value_type == wp.uint8:
        return tuple(op for op in ops if op[0] not in ("lbm_read_coarser_ngh", "mres_lbm_store_op"))
    return ops


def _register_partition_method(part_type, name: str, inputs: dict, value_type) -> None:
    """Expose ``carbon_warp::ops::<name>(part, ...)`` as ``part.<name>(...)`` only."""
    warp_api.add_method(part_type, name, input_types=inputs, value_type=value_type)


def _register_partition_api() -> None:
    """Spanless partition methods: every partition embeds the span it addresses memory with."""
    for suffix, value_type in _DTYPES:
        part = DENSE_PARTITION_BY_SUFFIX[suffix]
        nv_type = NEIGHBOUR_VALUE_BY_SUFFIX[suffix]
        for name, inputs, ret in _common_partition_ops(CarbonDenseIdx, value_type, nv_type):
            _register_partition_method(part, name, inputs, ret)

    for suffix, value_type in _DTYPES:
        nv_type = NEIGHBOUR_VALUE_BY_SUFFIX[suffix]
        block_part = BLOCK_PARTITION_BY_SUFFIX[suffix]
        for name, inputs, ret in _common_partition_ops(CarbonBlockIdx, value_type, nv_type):
            _register_partition_method(block_part, name, inputs, ret)
        _register_partition_method(block_part, "is_valid", {"idx": CarbonBlockIdx}, wp.bool)

        mgrid_part = MGRID_PARTITION_BY_SUFFIX[suffix]
        for name, inputs, ret in _common_partition_ops(CarbonBlockIdx, value_type, nv_type):
            _register_partition_method(mgrid_part, name, inputs, ret)
        for name, inputs, ret in _mgrid_partition_ops(value_type):
            _register_partition_method(mgrid_part, name, inputs, ret)

    _register_carbon_builtin(
        "ngh_idx",
        input_types={"dx": wp.int8, "dy": wp.int8, "dz": wp.int8},
        value_type=CarbonIndex3,
    )


def _register_neighbour_value_helpers() -> None:
    for suffix, value_type in _DTYPES:
        nv_type = NEIGHBOUR_VALUE_BY_SUFFIX[suffix]
        _register_carbon_builtin(
            "value_or",
            input_types={"nv": nv_type, "alternative": value_type},
            value_type=value_type,
        )
        _register_carbon_builtin(
            "value",
            input_types={"nv": nv_type},
            value_type=value_type,
        )
        _register_carbon_builtin(
            "valid",
            input_types={"nv": nv_type},
            value_type=wp.bool,
        )


def _register_sub_grid() -> None:
    """SubGrid<Dense> span/idx/partitions; dense partitions also accept a SubGrid idx."""
    warp_api.add_type(CarbonSubDenseSpan, "CarbonSubDenseSpan")
    warp_api.add_type(CarbonSubDenseIdx, "CarbonSubDenseIdx", fields={"parent": CarbonDenseIdx, "lane": wp.int64})
    for part_type in SUB_PARTITION_BY_SUFFIX.values():
        warp_api.add_type(part_type, part_type.__name__)

    _register_carbon_builtin(
        "set_from_thread",
        input_types={"span": CarbonSubDenseSpan, "active": wp.ref[wp.bool]},
        value_type=CarbonSubDenseIdx,
    )

    for suffix, value_type in _DTYPES:
        for part_type in (DENSE_PARTITION_BY_SUFFIX[suffix], SUB_PARTITION_BY_SUFFIX[suffix]):
            warp_api.add_method(
                part_type,
                "read",
                input_types={"idx": CarbonSubDenseIdx, "component_id": int},
                value_type=value_type,
            )
            warp_api.add_method(
                part_type,
                "write",
                input_types={"idx": CarbonSubDenseIdx, "component_id": int, "value": value_type},
                value_type=None,
            )
        dense_part = DENSE_PARTITION_BY_SUFFIX[suffix]
        warp_api.add_method(
            dense_part,
            "global_idx",
            input_types={"idx": CarbonSubDenseIdx},
            value_type=CarbonIndex3,
        )
        warp_api.add_method(
            dense_part,
            "read_ngh",
            input_types={
                "idx": CarbonSubDenseIdx,
                "ox": int,
                "oy": int,
                "oz": int,
                "component_id": int,
                "alternative": value_type,
            },
            value_type=value_type,
        )


def register_carbon_warp_types() -> None:
    warp_api.add_type(CarbonDenseSpan, "CarbonDenseSpan")
    warp_api.add_type(CarbonDenseLaunchSpan, "CarbonDenseLaunchSpan")
    warp_api.add_type(CarbonDensePartitionData, "CarbonDensePartitionData")
    warp_api.add_type(CarbonBlockSpan, "CarbonBlockSpan")
    warp_api.add_type(CarbonIndex3, "CarbonIndex3")
    warp_api.add_type(CarbonDenseIdx, "CarbonDenseIdx")
    warp_api.add_type(CarbonBlockIdx, "CarbonBlockIdx")

    for part_type in DENSE_PARTITION_TYPES + BLOCK_PARTITION_TYPES + MGRID_PARTITION_TYPES:
        warp_api.add_type(part_type, WARP_PARTITION_NATIVE_NAMES[part_type])

    for nv_type in NEIGHBOUR_VALUE_TYPES:
        warp_api.add_type(nv_type, WARP_NEIGHBOUR_VALUE_NATIVE_NAMES[nv_type])

    _register_carbon_builtin("get_x", input_types={"idx": CarbonIndex3}, value_type=int)
    _register_carbon_builtin("get_y", input_types={"idx": CarbonIndex3}, value_type=int)
    _register_carbon_builtin("get_z", input_types={"idx": CarbonIndex3}, value_type=int)

    warp_api.add_launch_builtin(
        "thread_ijk",
        input_types={"ix": wp.ref[wp.int32], "iy": wp.ref[wp.int32], "iz": wp.ref[wp.int32]},
        value_type=None,
    )
    _register_carbon_builtin(
        "set_and_validate",
        input_types={
            "span": CarbonDenseLaunchSpan,
            "ix": wp.int32,
            "iy": wp.int32,
            "iz": wp.int32,
            "active": wp.ref[wp.bool],
        },
        value_type=CarbonDenseIdx,
    )
    _register_carbon_builtin(
        "set_from_thread",
        input_types={"span": CarbonBlockSpan, "active": wp.ref[wp.bool]},
        value_type=CarbonBlockIdx,
    )

    _register_neighbour_value_helpers()
    _register_partition_api()
    _register_sub_grid()
