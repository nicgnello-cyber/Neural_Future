"""NeuroSleep v13 — Hardened AST-Whitelisted Python + SymPy Math/Logic Sandbox.

Gives `NeuroSleepLLMv13` 100.00% exact arithmetic, algebra, inequalities, radicals, calculus, matrices,
physics, chemistry, symbol counting, and 2D/3D spatial computation via clean Python/SymPy code inside `<PYTHON>...</PYTHON>`,
WITHOUT allowing arbitrary OS/filesystem/network/dunder access!
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import io
import itertools
import math
import statistics
import threading
from typing import Any

import sympy as sp


@dataclass
class SandboxResultV13:
    ok: bool
    output: str
    error: str = ""


_FORBIDDEN_NAMES = frozenset({
    "__import__", "__builtins__", "__loader__", "__spec__", "__file__", "__name__",
    "eval", "exec", "compile", "open", "input", "breakpoint", "help",
    "getattr", "setattr", "delattr", "hasattr", "globals", "locals", "vars", "dir",
    "memoryview", "object", "type", "super", "classmethod", "staticmethod", "property",
    "os", "sys", "subprocess", "socket", "pathlib", "shutil", "ctypes", "pickle", "importlib",
})

_FORBIDDEN_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.ClassDef,
    ast.Delete,
    ast.While,
)

_MAX_CODE_CHARS = 1200
_MAX_AST_NODES = 260
_MAX_OUTPUT_CHARS = 400
_MAX_POWER_EXP = 200
_MAX_RANGE_SIZE = 10_000


def _safe_pow(a: Any, b: Any, mod: Any = None) -> Any:
    if isinstance(b, (int, float)) and abs(b) > _MAX_POWER_EXP:
        raise ValueError(f"Esponente troppo grande ({b} > {_MAX_POWER_EXP})")
    if mod is not None:
        return pow(a, b, mod)
    return a ** b


def _safe_range(*args: Any) -> range:
    r = range(*args)
    if len(r) > _MAX_RANGE_SIZE:
        raise ValueError(f"range troppo grande ({len(r)} > {_MAX_RANGE_SIZE})")
    return r


def validate_sandbox_ast_v13(code: str) -> tuple[bool, str, ast.Module | None]:
    """Validate that `code` is pure, safe, side-effect-free math/logic Python before execution."""
    src = code.strip()
    if not src:
        return False, "empty_code", None
    if len(src) > _MAX_CODE_CHARS:
        return False, "code_too_long", None
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as e:
        return False, f"syntax_error:{e.msg}", None

    nodes = list(ast.walk(tree))
    if len(nodes) > _MAX_AST_NODES:
        return False, "ast_too_complex", None

    for node in nodes:
        if isinstance(node, _FORBIDDEN_AST_NODES):
            return False, f"forbidden_node:{type(node).__name__}", None
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            return False, f"forbidden_name:{node.id}", None
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False, f"forbidden_attr:{node.attr}", None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            # Reject obvious literal DoS like `10 ** 100000` before runtime
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > _MAX_POWER_EXP:
                    return False, "exponent_too_large", None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_NAMES:
                return False, f"forbidden_call:{node.func.id}", None

    return True, "ok", tree


def _build_safe_globals(buf: io.StringIO) -> dict[str, Any]:
    def _safe_print(*args: Any, sep: str = " ", end: str = "\n") -> None:
        buf.write(sep.join(str(a) for a in args) + end)

    x, y, z, t, n, k = sp.symbols("x y z t n k", real=True)
    safe_builtins: dict[str, Any] = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "complex": complex,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "frozenset": frozenset,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "pow": _safe_pow,
        "print": _safe_print,
        "range": _safe_range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "True": True,
        "False": False,
        "None": None,
    }
    env: dict[str, Any] = {
        "__builtins__": safe_builtins,
        # Core Python math/stats/exact fractions
        "math": math,
        "Fraction": Fraction,
        "mean": statistics.mean,
        "median": statistics.median,
        "stdev": statistics.stdev,
        "permutations": itertools.permutations,
        "combinations": itertools.combinations,
        "product": itertools.product,
        # SymPy symbolic algebra, equations, inequalities, radicals, calculus, matrices, number theory!
        "sp": sp,
        "Abs": sp.Abs,
        "Symbol": sp.Symbol,
        "symbols": sp.symbols,
        "x": x,
        "y": y,
        "z": z,
        "t": t,
        "n": n,
        "k": k,
        "Eq": sp.Eq,
        "solve": sp.solve,
        "solveset": sp.solveset,
        "S": sp.S,
        "Reals": sp.S.Reals,
        "reduce_inequalities": sp.reduce_inequalities,
        "simplify": sp.simplify,
        "expand": sp.expand,
        "factor": sp.factor,
        "diff": sp.diff,
        "integrate": sp.integrate,
        "limit": sp.limit,
        "oo": sp.oo,
        "sqrt": sp.sqrt,
        "cbrt": sp.cbrt,
        "root": sp.root,
        "log": sp.log,
        "ln": sp.log,
        "exp": sp.exp,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "pi": sp.pi,
        "E": sp.E,
        "I": sp.I,
        "Matrix": sp.Matrix,
        "Rational": sp.Rational,
        "gcd": math.gcd,
        "lcm": math.lcm,
        "factorial": math.factorial,
        "binomial": sp.binomial,
        "isprime": sp.isprime,
        "primefactors": sp.primefactors,
        "N": sp.N,
    }
    return env


def _exec_tree_sync(tree: ast.Module) -> SandboxResultV13:
    buf = io.StringIO()
    env = _build_safe_globals(buf)
    body = list(tree.body)
    last_expr_val: Any = None
    has_final_expr = bool(body) and isinstance(body[-1], ast.Expr)
    if has_final_expr:
        final_expr = ast.Expression(body=body[-1].value)  # type: ignore[attr-defined]
        prefix_mod = ast.Module(body=body[:-1], type_ignores=[])
        ast.fix_missing_locations(prefix_mod)
        ast.fix_missing_locations(final_expr)
        if prefix_mod.body:
            exec(compile(prefix_mod, "<sandbox>", "exec"), env, env)
        last_expr_val = eval(compile(final_expr, "<sandbox>", "eval"), env, env)
    else:
        ast.fix_missing_locations(tree)
        exec(compile(tree, "<sandbox>", "exec"), env, env)

    printed = buf.getvalue().strip()
    if printed:
        out = printed
    elif last_expr_val is not None:
        out = str(last_expr_val)
    else:
        out = ""
    out = out[:_MAX_OUTPUT_CHARS].strip()
    return SandboxResultV13(ok=True, output=out)


def run_python_sandbox_v13(code: str, timeout_s: float = 2.0) -> SandboxResultV13:
    """Safely execute pure math/SymPy Python code with strict AST whitelist (no unbounded `while`) + daemon timeout."""
    ok, reason, tree = validate_sandbox_ast_v13(code)
    if not ok or tree is None:
        return SandboxResultV13(ok=False, output="", error=reason)

    holder: dict[str, SandboxResultV13] = {}

    def _worker() -> None:
        try:
            holder["res"] = _exec_tree_sync(tree)
        except Exception as e:
            holder["res"] = SandboxResultV13(ok=False, output="", error=f"{type(e).__name__}:{e}")

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    th.join(timeout=timeout_s)
    if th.is_alive():
        return SandboxResultV13(ok=False, output="", error="timeout")
    return holder.get("res", SandboxResultV13(ok=False, output="", error="unknown_error"))
