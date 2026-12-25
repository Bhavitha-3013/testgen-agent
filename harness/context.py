"""Code context selection: find untested code and send only what's needed.

Instead of sending whole files, each target function is described by:
  - the module's import lines and its dotted import path
  - the enclosing class header, docstring and __init__ (so the model can build an instance)
  - the function itself, with uncovered lines marked
  - the functions / methods it calls in the same module (signatures + short bodies)
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass, field
from pathlib import Path

from harness.results import TestReport

MAX_CALLEE_LINES = 40
MAX_CONTEXT_CHARS = 12_000
FuncNode = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass
class Target:
    module: str              # repo-relative path, e.g. tinydb/utils.py
    qualname: str            # "LRUCache.get" or "slugify"
    start: int
    end: int
    missing: list[int]       # uncovered statement lines inside this function

    @property
    def label(self) -> str:
        return f"{self.module}:{self.qualname}"


@dataclass
class ModulePlan:
    module: str
    targets: list[Target] = field(default_factory=list)

    @property
    def missing_lines(self) -> int:
        return sum(len(t.missing) for t in self.targets)


# ---------------------------------------------------------------------------
# finding untested code
# ---------------------------------------------------------------------------
def _functions(tree: ast.Module) -> list[tuple[str, ast.AST, ast.ClassDef | None]]:
    out = []
    for node in tree.body:
        if isinstance(node, FuncNode):
            out.append((node.name, node, None))
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, FuncNode):
                    out.append((f"{node.name}.{item.name}", item, node))
    return out


def _start(node) -> int:
    return min([d.lineno for d in node.decorator_list] + [node.lineno])


def missing_dependencies(repo_root: Path, module_path: str) -> list[str]:
    """Third-party packages a module imports at top level that aren't part of the repo.

    The sandbox has no network and only pytest installed, so such modules can't be tested
    yet. Imports inside try/except or `if TYPE_CHECKING:` are optional and ignored.
    """
    try:
        tree = ast.parse((repo_root / module_path).read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, OSError):
        return []
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    missing = []
    for name in sorted(names):
        if name in sys.stdlib_module_names or name == "__future__":
            continue
        local = any((base / name).exists() or (base / f"{name}.py").exists()
                    for base in (repo_root, repo_root / "src"))
        if not local and name not in {"pytest", "_pytest"}:
            missing.append(name)
    return missing


def _all_statement_lines(tree: ast.Module) -> list[int]:
    return sorted({n.lineno for n in ast.walk(tree) if isinstance(n, ast.stmt)})


def find_untested(report: TestReport, repo_root: Path, skip: set[str] = frozenset(),
                  expected: list[str] | None = None) -> list[ModulePlan]:
    """Functions with uncovered lines, grouped by module, most uncovered first.

    `expected` lists source modules that should be tested; any the coverage report doesn't
    mention at all (never imported) are treated as fully untested.
    """
    missing_by_module = {fc.path: fc.missing_lines for fc in report.files}
    for module in expected or []:
        if module not in missing_by_module:
            try:
                tree = ast.parse((repo_root / module).read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError, OSError):
                continue
            missing_by_module[module] = _all_statement_lines(tree)

    plans = []
    for path, missing_lines in missing_by_module.items():
        if not missing_lines or path in skip:
            continue
        try:
            tree = ast.parse((repo_root / path).read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        missing = set(missing_lines)
        plan = ModulePlan(path)
        for qualname, node, _cls in _functions(tree):
            lines = sorted(l for l in missing if _start(node) <= l <= node.end_lineno)
            if lines:
                plan.targets.append(Target(path, qualname, _start(node), node.end_lineno, lines))
        plan.targets.sort(key=lambda t: -len(t.missing))
        if plan.targets:
            plans.append(plan)
    plans.sort(key=lambda p: -p.missing_lines)
    return plans


# ---------------------------------------------------------------------------
# building the context snippet
# ---------------------------------------------------------------------------
def import_path(module_path: str) -> str:
    parts = Path(module_path).with_suffix("").parts
    if parts and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _segment(lines: list[str], start: int, end: int, mark: set[int] = frozenset(),
             limit: int | None = None) -> str:
    out = []
    for n in range(start, end + 1):
        if limit is not None and n - start >= limit:
            out.append(f"       ... ({end - n + 1} more lines)")
            break
        flag = ">>" if n in mark else "  "
        out.append(f"{flag}{n:4d}| {lines[n - 1]}")
    return "\n".join(out)


def _called_names(node: ast.AST) -> tuple[set[str], set[str]]:
    """Plain calls `foo()` and self/cls method calls `self.bar()` inside a function."""
    plain, methods = set(), set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name):
                plain.add(f.id)
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) \
                    and f.value.id in ("self", "cls"):
                methods.add(f.attr)
    return plain, methods


def build_context(repo_root: Path, targets: list[Target], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """One context block for several functions of the same module.

    If it is longer than max_chars, helper code (__init__s and called functions) is dropped
    first, newest first, so the target functions themselves stay.
    """
    module = targets[0].module
    source = (repo_root / module).read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)

    top_funcs = {n.name: n for n in tree.body if isinstance(n, FuncNode)}
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]

    parts = [f"### Module `{module}` (import it as `{import_path(module)}`)"]
    if imports:
        parts.append("Imports:\n" + "\n".join(ast.get_source_segment(source, n) or "" for n in imports))

    shown: set[tuple[int, int]] = set()
    extras: list[int] = []  # indexes in parts of helper code that may be dropped

    def show(title: str, node, mark=frozenset(), limit=None) -> None:
        span = (_start(node), node.end_lineno)
        if span in shown:
            return
        shown.add(span)
        if limit is not None:
            extras.append(len(parts))
        parts.append(f"{title}:\n{_segment(lines, span[0], span[1], mark, limit)}")

    for t in targets:
        cls_name = t.qualname.split(".")[0] if "." in t.qualname else None
        cls = classes.get(cls_name) if cls_name else None
        if cls is not None:
            header_end = cls.body[0].lineno - 1 if cls.body else cls.lineno
            doc = ast.get_docstring(cls)
            if doc and isinstance(cls.body[0], ast.Expr):
                header_end = cls.body[0].end_lineno
            key = (_start(cls), -1)
            if key not in shown:
                shown.add(key)
                parts.append(f"Class `{cls.name}` header:\n{_segment(lines, _start(cls), header_end)}")
            init = next((n for n in cls.body if isinstance(n, FuncNode) and n.name == "__init__"), None)
            if init is not None and t.qualname != f"{cls.name}.__init__":
                show(f"`{cls.name}.__init__`", init, limit=MAX_CALLEE_LINES)

        node = next(n for q, n, _ in _functions(tree) if q == t.qualname)
        show(f"TARGET `{t.qualname}` (lines marked >> are not covered by any test yet)",
             node, set(t.missing))

        plain, methods = _called_names(node)
        for name in sorted(plain):
            if name in top_funcs and name != t.qualname:
                show(f"called function `{name}`", top_funcs[name], limit=MAX_CALLEE_LINES)
            elif name in classes and name != cls_name:
                c = classes[name]
                init = next((n for n in c.body if isinstance(n, FuncNode) and n.name == "__init__"), None)
                extras.append(len(parts))
                parts.append(f"called class `{name}`: {lines[c.lineno - 1].strip()}")
                if init is not None:
                    show(f"`{name}.__init__`", init, limit=MAX_CALLEE_LINES)
        if cls is not None:
            for name in sorted(methods):
                m = next((n for n in cls.body if isinstance(n, FuncNode) and n.name == name), None)
                if m is not None and f"{cls.name}.{name}" != t.qualname:
                    show(f"called method `{cls.name}.{name}`", m, limit=MAX_CALLEE_LINES)

    dropped = False
    while len("\n\n".join(p for p in parts if p)) > max_chars and extras:
        parts[extras.pop()] = ""
        dropped = True
    text = "\n\n".join(p for p in parts if p)
    if dropped:
        text += "\n\n(helper code left out to save tokens; read_file with start_line/end_line if needed)"
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... (context truncated; use read_file if you need more)"
    return text
