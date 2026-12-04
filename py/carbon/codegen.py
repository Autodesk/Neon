"""Turn a closure-style compute function into a parameterized external-ABI kernel.

Warp only compiles kernels whose source it can read back from a file, so the
kernel is emitted as a real Python module under ``carbon_gen/`` and imported.
Every :class:`~carbon.loader.Handle`, :class:`~carbon.loader.ArrayHandle` and
:class:`~carbon.loader.ValueHandle` the compute function references becomes a kernel argument; every other free variable becomes a parameter of the generated
``make()`` function, which Warp then sees (and hashes) as a closure variable.
The generated source holds names only, so one file serves every set of values.
"""

from __future__ import annotations

import ast
import ctypes
import hashlib
import importlib.util
import inspect
import logging
import os
import re
import sys
import textwrap
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import warp as wp

from . import warp_api
from .loader import ArrayHandle, Handle, ValueHandle

_ARGS = (Handle, ArrayHandle, ValueHandle)

logger = logging.getLogger(__name__)

_RESERVED = frozenset(
    {
        "_carbon_span",
        "_carbon_active",
        "_carbon_ops",
        "_carbon_launch",
        "_carbon_ix",
        "_carbon_iy",
        "_carbon_iz",
        "_carbon_opts",
        "_carbon_key",
    }
)

stats: Dict[str, int] = {"files_written": 0, "compiles": 0, "memo_hits": 0}


@dataclass
class GeneratedKernel:
    key: str
    source_path: Path
    kernel: Any
    handles: List[Handle]
    symbol: str
    arg_names: List[str] = field(default_factory=list)
    path_by_device: Dict[int, str] = field(default_factory=dict)
    values: Dict[str, Any] = field(default_factory=dict)


_memo: Dict[Tuple, GeneratedKernel] = {}


def _module_options() -> dict:
    return {"extra_build_options": warp_api.build_options(), "enable_backward": False}


def _gen_dir() -> Path:
    root = os.environ.get("CARBON_GEN_PATH")
    path = Path(root) if root else Path(wp.config.kernel_cache_dir) / "carbon_gen"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sanitize(name: str) -> str:
    safe = re.sub(r"\W", "_", name).strip("_") or "kernel"
    return safe[:48]


def _has_value_return(nodes: Sequence[ast.stmt]) -> bool:
    for node in nodes:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Return) and sub.value is not None:
                return True
    return False


def _parse_compute(compute_fn: Callable) -> Tuple[str, str, str]:
    """Return (index parameter name, dedented body source, origin comment)."""
    lines, first_line = inspect.getsourcelines(compute_fn)
    source = textwrap.dedent("".join(lines))
    fn_node = ast.parse(source).body[0]
    if not isinstance(fn_node, ast.FunctionDef):
        raise TypeError("loader.compute expects a plain function")
    args = fn_node.args
    if len(args.args) != 1 or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs:
        raise TypeError(f"compute function {fn_node.name!r} must take exactly one parameter (the cell index)")

    body = list(fn_node.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
        body = body[1:]
    if not body:
        raise ValueError(f"compute function {fn_node.name!r} has an empty body")
    if _has_value_return(body):
        raise ValueError(f"compute function {fn_node.name!r} must not return a value")
    if body[0].lineno == fn_node.lineno:
        raise ValueError(f"compute function {fn_node.name!r}: the body must start on its own line")

    src_lines = source.splitlines()
    body_src = textwrap.dedent("\n".join(src_lines[body[0].lineno - 1 : fn_node.end_lineno]))
    origin = f"{inspect.getsourcefile(compute_fn)}:{first_line + body[0].lineno - 1} ({compute_fn.__qualname__})"
    return args.args[0].arg, body_src, origin


def _closes_over_handle(value: Any) -> bool:
    func = getattr(value, "func", None)
    if not callable(func):
        return False
    try:
        nonlocals = inspect.getclosurevars(func).nonlocals
    except (TypeError, ValueError):
        return False
    return any(isinstance(v, _ARGS) for v in nonlocals.values())


def _classify(
    compute_fn: Callable, handles: Sequence[Handle]
) -> Tuple[List[Tuple[str, Handle]], Dict[str, Any], List[Tuple[str, str]]]:
    """Split the compute function's free variables into handle parameters, constants and aliases.

    A handle referenced under several names is passed once, as the first name; the other names
    become ``(alias, parameter)`` pairs assigned at the top of the kernel.
    """
    closure = inspect.getclosurevars(compute_fn)
    free = {**closure.globals, **closure.nonlocals}
    for name in free:
        if name in _RESERVED:
            raise NameError(f"{name!r} is reserved by carbon code generation")

    handle_names: Dict[int, str] = {}
    aliases: List[Tuple[str, str]] = []
    consts: Dict[str, Any] = {}
    for name, value in free.items():
        if isinstance(value, _ARGS):
            if id(value) in handle_names:
                aliases.append((name, handle_names[id(value)]))
            else:
                handle_names[id(value)] = name
        else:
            if _closes_over_handle(value):
                raise ValueError(
                    f"{name!r} closes over a carbon handle; pass the handle to it as an explicit argument"
                )
            consts[name] = value

    params = [(handle_names[id(h)], h) for h in handles if id(h) in handle_names]
    unknown = set(handle_names) - {id(h) for h in handles}
    if unknown:
        raise ValueError("compute function references a handle from another loader")
    unused = [h for h in handles if id(h) not in handle_names]
    if unused:
        warnings.warn(
            f"{compute_fn.__qualname__}: {len(unused)} declared handle(s) are not used by the compute "
            "function but still create skeleton dependencies",
            stacklevel=4,
        )
    return params, dict(sorted(consts.items())), aliases


def _prologue(idx_name: str, dense: bool) -> str:
    """Map the thread to the cell index; Dense mirrors native dense_grid_kernel."""
    if dense:
        return (
            "        _carbon_active = wp.bool(False)\n"
            "        _carbon_ix = wp.int32(0)\n"
            "        _carbon_iy = wp.int32(0)\n"
            "        _carbon_iz = wp.int32(0)\n"
            "        _carbon_launch.thread_ijk(_carbon_ix, _carbon_iy, _carbon_iz)\n"
            f"        {idx_name} = _carbon_ops.set_and_validate(\n"
            "            _carbon_span, _carbon_ix, _carbon_iy, _carbon_iz, _carbon_active\n"
            "        )\n"
        )
    return (
        "        _carbon_active = wp.bool(False)\n"
        f"        {idx_name} = _carbon_ops.set_from_thread(_carbon_span, _carbon_active)\n"
    )


def _emit(
    idx_name: str,
    body_src: str,
    origin: str,
    params: List[str],
    consts: List[str],
    aliases: List[Tuple[str, str]],
    dense: bool,
) -> str:
    make_args = ["_carbon_opts", "_carbon_key", "_T_span"] + [f"_T_{p}" for p in params] + consts
    entry_args = ["_carbon_span: _T_span"] + [f"{p}: _T_{p}" for p in params]
    body = textwrap.indent(body_src, " " * 8)
    alias_lines = "".join(f"        {a} = {p}\n" for a, p in aliases)
    return (
        "# Generated by carbon.codegen; do not edit.\n"
        "import warp as wp\n"
        "from carbon import launch as _carbon_launch\n"
        "from carbon import ops as _carbon_ops\n"
        "\n"
        "\n"
        f"def make({', '.join(make_args)}):\n"
        "    @wp.kernel(\n"
        "        name=_carbon_key,\n"
        '        module="unique",\n'
        '        entry_point_abi="external",\n'
        "        enable_backward=False,\n"
        "        module_options=_carbon_opts,\n"
        "    )\n"
        f"    def entry({', '.join(entry_args)}):\n"
        f"{_prologue(idx_name, dense)}"
        "        if not _carbon_active:\n"
        "            return\n"
        f"{alias_lines}"
        f"        # from {origin}\n"
        f"{body}\n"
        "\n"
        "    return entry\n"
    )


def _write_and_import(module_name: str, source: str):
    path = _gen_dir() / f"{module_name}.py"
    if not path.is_file() or path.read_text(encoding="utf-8") != source:
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(source, encoding="utf-8")
        os.replace(tmp, path)
        stats["files_written"] += 1
    module = sys.modules.get(module_name)
    if module is None:
        # module_name is derived from the sanitized kernel name and the source hash, never from user input.
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return path, module


def _fingerprint(value: Any):
    if value is None or isinstance(value, (bool, int, float, str)):
        return ("v", type(value).__name__, value)
    if isinstance(value, ctypes.Array):
        # Matrix elements are row vectors, so recurse.
        return ("vec", type(value), tuple(_fingerprint(v) for v in value))
    return ("id", id(value))


def generate(
    compute_fn: Callable,
    handles: Sequence[Handle],
    span_type: type,
    name: str,
    devices: Sequence[int],
) -> GeneratedKernel:
    """Generate, import and compile the kernel for ``compute_fn`` on the CUDA ordinals ``devices``."""
    from .warp_types import CarbonDenseLaunchSpan

    idx_name, body_src, origin = _parse_compute(compute_fn)
    params, consts, aliases = _classify(compute_fn, handles)
    dense = span_type is CarbonDenseLaunchSpan
    source = _emit(idx_name, body_src, origin, [p for p, _ in params], list(consts), aliases, dense)
    sha = hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
    key = f"carbon_{_sanitize(name)}_{sha}"

    types = (span_type,) + tuple(h.partition_type for _, h in params)
    memo_key = (sha, types, tuple((k, _fingerprint(v)) for k, v in consts.items()))
    gen = _memo.get(memo_key)
    if gen is None:
        path, module = _write_and_import(f"_carbon_gen_{_sanitize(name)}_{sha}", source)
        values = {
            "_carbon_opts": _module_options(),
            "_carbon_key": key,
            "_T_span": span_type,
            **{f"_T_{p}": h.partition_type for p, h in params},
            **consts,
        }
        kernel = module.make(**values)
        gen = GeneratedKernel(key=key, source_path=path, kernel=kernel, handles=[], symbol="", values=values)
        _memo[memo_key] = gen
        logger.debug("carbon: generated kernel %s at %s", key, path)
    else:
        stats["memo_hits"] += 1

    missing = [d for d in devices if d not in gen.path_by_device]
    if missing:
        paths = wp.compile_aot_module(gen.kernel.module, device=[f"cuda:{d}" for d in missing], strip_hash=False)
        stats["compiles"] += 1
        gen.path_by_device.update({d: str(p) for d, p in zip(missing, paths)})
        gen.symbol = gen.kernel.get_mangled_name()

    return GeneratedKernel(
        key=gen.key,
        source_path=gen.source_path,
        kernel=gen.kernel,
        handles=[h for _, h in params],
        symbol=gen.symbol,
        arg_names=[p for p, _ in params],
        path_by_device=dict(gen.path_by_device),
        values=gen.values,
    )
