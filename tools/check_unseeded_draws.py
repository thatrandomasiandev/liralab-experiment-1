#!/usr/bin/env python3
"""Flag a test whose pass depends on an unseeded draw.

A draw is unseeded when a test reaches ``nn.Linear`` / ``nn.Conv*`` /
``nn.Embedding`` (default init), a global ``numpy.random`` / ``random`` /
``torch`` sampler, or ``default_rng()`` with no seed, without a fixed seed
earlier on that call path. A ``Linear`` whose weight and bias are both
overwritten before the module escapes does not count: the initial draw is dead.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_TORCH_DRAWS = {"rand", "randn", "randint", "randperm", "normal", "rand_like", "randn_like"}
_NUMPY_DRAWS = {
    "rand",
    "randn",
    "random",
    "uniform",
    "randint",
    "choice",
    "permutation",
    "shuffle",
    "normal",
    "standard_normal",
    "random_sample",
}
_PY_DRAWS = {"random", "randint", "randrange", "choice", "uniform", "gauss", "sample", "shuffle"}
_INIT_MODULES = {"Linear", "Conv1d", "Conv2d", "Conv3d", "Embedding", "LSTM", "GRU"}


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        if base is None:
            return None
        return f"{base}.{node.attr}"
    return None


def _call_name(node: ast.Call) -> str | None:
    return _dotted(node.func)


def _is_seed_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    name = _call_name(node)
    return name in {
        "torch.manual_seed",
        "torch.cuda.manual_seed",
        "torch.cuda.manual_seed_all",
        "random.seed",
        "np.random.seed",
        "numpy.random.seed",
    }


class _Index:
    def __init__(self, root: Path):
        self.root = root
        self.search = [root, root / "results", root / "nsd", root / "tools", root / "BPref"]
        self.trees: dict[Path, ast.Module] = {}

    def parse(self, path: Path) -> ast.Module:
        path = path.resolve()
        if path not in self.trees:
            self.trees[path] = ast.parse(path.read_text())
        return self.trees[path]

    def resolve(self, module: str) -> Path | None:
        rel = Path(*module.split("."))
        for base in self.search:
            for candidate in (base / f"{rel}.py", base / rel / "__init__.py"):
                if candidate.is_file():
                    return candidate
        return None


def _top_functions(tree: ast.AST) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {
        node.name: node
        for node in getattr(tree, "body", [])
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _imports(tree: ast.Module) -> dict[str, tuple[str, str]]:
    found: dict[str, tuple[str, str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name != "*":
                    found[alias.asname or alias.name] = (node.module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                found[alias.asname or alias.name.split(".")[0]] = (alias.name, "")
    return found


def _dead_init(fn: ast.AST) -> bool:
    """True when every init module in this function has weight and bias overwritten.

    Nested function bodies are not counted: their draws are checked on their own path.
    """
    created = 0
    weight_writes = 0
    bias_writes = 0
    state_dict_loads = 0

    def calls(node: ast.AST) -> None:
        nonlocal created, weight_writes, bias_writes, state_dict_loads
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(child, ast.Call):
                name = _call_name(child) or ""
                short = name.split(".")[-1]
                if short in _INIT_MODULES and (name.startswith("nn.") or name.startswith("torch.nn.")):
                    created += 1
                if name.endswith((".weight.copy_", ".weight.zero_", ".weight.fill_")):
                    weight_writes += 1
                if name.endswith((".bias.copy_", ".bias.zero_", ".bias.fill_")):
                    bias_writes += 1
                if name.endswith(".load_state_dict"):
                    # Replaces every parameter of the constructed module.
                    state_dict_loads += 1
            if isinstance(child, ast.Assign):
                for target in child.targets:
                    dotted = _dotted(target) or ""
                    if dotted.endswith(".weight"):
                        weight_writes += 1
                    if dotted.endswith(".bias"):
                        bias_writes += 1
            calls(child)

    calls(fn)
    if state_dict_loads:
        weight_writes += created
        bias_writes += created
    return created > 0 and weight_writes >= created and bias_writes >= created


def _stmt_sets_seed(stmt: ast.AST) -> bool:
    if isinstance(stmt, ast.Expr) and _is_seed_call(stmt.value):
        return True
    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
        name = _call_name(stmt.value) or ""
        if name in {
            "np.random.default_rng",
            "numpy.random.default_rng",
            "np.random.RandomState",
            "numpy.random.RandomState",
        }:
            return bool(stmt.value.args or stmt.value.keywords)
        if name in {"np.random.Generator", "numpy.random.Generator"}:
            return True
    return False


def _draw_reason(node: ast.Call, seeded: bool, dead: bool) -> str | None:
    name = _call_name(node) or ""
    short = name.split(".")[-1]
    if name in {"np.random.default_rng", "numpy.random.default_rng"} and not node.args and not node.keywords:
        return "default_rng() with no seed"
    if (name.startswith("np.random.") or name.startswith("numpy.random.")) and short in _NUMPY_DRAWS:
        return name
    if name.startswith("random.") and short in _PY_DRAWS:
        return name
    if name.startswith("torch.") and short in _TORCH_DRAWS:
        if not any(kw.arg == "generator" for kw in node.keywords):
            return name
    if short in _INIT_MODULES and (name.startswith("nn.") or "torch.nn." in name):
        if not seeded and not dead:
            return f"{name} default init"
    return None


def findings_in_source(source: str, filename: str = "<src>") -> list[str]:
    tree = ast.parse(source)
    return _scan_tree(tree, Path(filename), index=None)


def scan_repo(root: Path | None = None) -> list[str]:
    root = root or ROOT
    index = _Index(root)
    found: list[str] = []
    for path in sorted((root / "tests").glob("test_*.py")):
        found.extend(_scan_tree(index.parse(path), path, index))
    return found


def _scan_tree(tree: ast.Module, path: Path, index: _Index | None) -> list[str]:
    funcs = _top_functions(tree)
    imports = _imports(tree)
    findings: list[str] = []
    seen: set[tuple[str, bool]] = set()

    def resolve(name: str, local: dict) -> ast.AST | None:
        if name in local:
            return local[name]
        if name in funcs:
            return funcs[name]
        if index is None or name not in imports:
            return None
        module, attr = imports[name]
        if not attr:
            return None
        resolved = index.resolve(module)
        if resolved is None:
            return None
        return _top_functions(index.parse(resolved)).get(attr)

    def walk(fn: ast.AST, seeded: bool, local: dict, where: str) -> None:
        key = (where, seeded)
        if key in seen:
            return
        seen.add(key)
        scope = dict(local)
        for stmt in fn.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope[stmt.name] = stmt
        dead = _dead_init(fn)
        block(fn.body, seeded, scope, where, dead)

    def block(stmts, seeded: bool, scope: dict, where: str, dead: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            visit(stmt, seeded, scope, where, dead)
            if _stmt_sets_seed(stmt):
                seeded = True

    def visit(node: ast.AST, seeded: bool, scope: dict, where: str, dead: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(node, ast.Call):
            reason = _draw_reason(node, seeded, dead)
            if reason and not seeded:
                findings.append(f"{where}: unseeded draw {reason} (line {node.lineno})")
            name = _call_name(node) or ""
            if "." not in name:
                target = resolve(name, scope)
                if isinstance(target, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    walk(target, seeded, scope, f"{where} -> {target.name}")
        if isinstance(node, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
            bodies = []
            if isinstance(node, ast.If):
                bodies = [node.body, node.orelse]
            elif isinstance(node, (ast.For, ast.While, ast.With)):
                bodies = [node.body, getattr(node, "orelse", [])]
            else:
                bodies = [node.body, node.orelse, node.finalbody]
                bodies.extend(handler.body for handler in node.handlers)
            for item in ast.iter_child_nodes(node):
                if isinstance(item, list):
                    continue
                visit(item, seeded, scope, where, dead)
            for body in bodies:
                block(body, seeded, scope, where, dead)
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            visit(child, seeded, scope, where, dead)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            walk(node, False, {}, f"{path.name}:{node.name}")
    return findings


def main() -> int:
    found = scan_repo()
    if found:
        print("UNSEEDED DRAW GUARD FAIL:")
        for item in found:
            print(" ", item)
        return 1
    print("UNSEEDED DRAW GUARD OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
