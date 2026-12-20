"""Static validation and deterministic repair for client-executed tool programs.

This module never executes generated source. The returned plan is advisory
validation output; the client remains responsible for sandboxed execution.
"""
from __future__ import annotations

import ast
import builtins
import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ToolCodeDiagnostic:
    code: str
    message: str
    line: int | None = None
    severity: str = "error"


@dataclass(slots=True)
class ToolCodeResult:
    valid: bool
    original_source: str
    source: str
    plan: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[ToolCodeDiagnostic] = field(default_factory=list)
    repairs: list[dict[str, str]] = field(default_factory=list)


# Deliberately small allowlist. Only imports proven necessary by unresolved
# Name nodes are added; arbitrary package imports are never synthesized.
_SAFE_IMPORTS: dict[str, tuple[str, str | None]] = {
    "json": ("json", None),
    "re": ("re", None),
    "math": ("math", None),
    "statistics": ("statistics", None),
    "datetime": ("datetime", None),
    "date": ("datetime", "date"),
    "timedelta": ("datetime", "timedelta"),
    "timezone": ("datetime", "timezone"),
}

_ALLOWED_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AnnAssign, ast.Name, ast.Load,
    ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Call, ast.keyword, ast.Attribute, ast.Subscript, ast.Slice,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.If, ast.For,
    ast.While, ast.Pass, ast.Break, ast.Continue, ast.JoinedStr,
    ast.FormattedValue, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
    ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In,
    ast.NotIn, ast.Is, ast.IsNot,
    ast.Import, ast.ImportFrom, ast.alias, ast.keyword,
)

_FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "__import__", "open", "input", "globals",
    "locals", "vars", "getattr", "setattr", "delattr", "breakpoint",
}
_FORBIDDEN_ROOTS = {
    "os", "sys", "subprocess", "socket", "requests", "urllib", "http",
    "pathlib", "shutil", "ctypes", "inspect", "importlib", "builtins",
}
_SAFE_MODULE_CALLS = {
    "json": {"dumps", "loads"},
    "re": {"search", "match", "fullmatch", "sub", "split", "findall", "escape"},
    "math": {
        "ceil", "floor", "sqrt", "log", "log10", "exp", "sin", "cos",
        "tan", "fabs", "factorial", "isfinite", "isnan", "isclose",
    },
    "statistics": {
        "mean", "median", "median_low", "median_high", "mode", "multimode",
        "stdev", "pstdev", "variance", "pvariance", "quantiles",
    },
    "datetime": {"date", "timedelta", "timezone"},
}
_SAFE_DIRECT_CALLS = {"date", "timedelta", "timezone"}
_TOOL_REF_RE = re.compile(r"^(?:tools|tool)\.([A-Za-z_][A-Za-z0-9_]*)$")


class _Validator(ast.NodeVisitor):
    def __init__(self, tool_schemas: dict[str, dict[str, Any]], max_iterations: int):
        self.tool_schemas = tool_schemas
        self.max_iterations = max_iterations
        self.diagnostics: list[ToolCodeDiagnostic] = []
        self.plan: list[dict[str, Any]] = []
        self._loop_depth = 0
        self._current_output: list[str] | None = None
        self._tool_outputs: set[str] = set()

    def error(self, code: str, message: str, node: ast.AST | None = None) -> None:
        self.diagnostics.append(ToolCodeDiagnostic(
            code, message, getattr(node, "lineno", None), "error"
        ))

    def generic_visit(self, node: ast.AST) -> None:
        if not isinstance(node, _ALLOWED_NODES):
            self.error("unsupported_syntax", f"{type(node).__name__} is not allowed", node)
            return
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                self.error("reflection_forbidden", "Dunder attribute access is forbidden", node)
                return
            root = node.value.id if isinstance(node.value, ast.Name) else None
            if (
                root not in {"tools", "tool"} | set(_SAFE_MODULE_CALLS)
                and node.attr not in {
                    "get", "keys", "values", "items", "lower", "upper", "strip",
                    "lstrip", "rstrip", "split", "rsplit", "join", "replace",
                    "startswith", "endswith", "count", "index", "append", "extend",
                    "isoformat", "strftime", "total_seconds", "today", "fromisoformat",
                }
            ):
                self.error("unsupported_attribute", f"Attribute access '{node.attr}' is not allowed", node)
                return
            if root in {"tools", "tool"} and node.attr not in self.tool_schemas:
                self.error("unknown_tool", f"Tool '{node.attr}' is not registered", node)
                return
            if root in _SAFE_MODULE_CALLS and node.attr not in _SAFE_MODULE_CALLS[root]:
                self.error("unsupported_attribute", f"Attribute '{root}.{node.attr}' is not allowed", node)
                return
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            self.error("reflection_forbidden", "Dunder names are forbidden", node)
            return
        super().generic_visit(node)

    @staticmethod
    def _target_names(targets: list[ast.expr]) -> list[str]:
        return [
            name.id for target in targets for name in ast.walk(target)
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
        ]

    @staticmethod
    def _is_tool_call(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in {"tools", "tool"}
        )

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self.visit(target)
        names = self._target_names(node.targets)
        previous = self._current_output
        self._current_output = names
        self.visit(node.value)
        self._current_output = previous
        if self._is_tool_call(node.value) and names:
            self._tool_outputs.update(names)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        self.visit(node.annotation)
        names = self._target_names([node.target])
        previous = self._current_output
        self._current_output = names
        if node.value is not None:
            self.visit(node.value)
        self._current_output = previous
        if node.value is not None and self._is_tool_call(node.value) and names:
            self._tool_outputs.update(names)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        before = set(self._tool_outputs)
        for child in node.body:
            self.visit(child)
        body_outputs = set(self._tool_outputs)
        self._tool_outputs = set(before)
        for child in node.orelse:
            self.visit(child)
        else_outputs = set(self._tool_outputs)
        self._tool_outputs = body_outputs & else_outputs

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name not in _SAFE_IMPORTS or _SAFE_IMPORTS[alias.name][1]:
                self.error("unsafe_import", f"Import '{alias.name}' is not allowed", node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        allowed = {
            member for module, member in _SAFE_IMPORTS.values()
            if module == node.module and member is not None
        }
        if node.level or not allowed or any(alias.name not in allowed for alias in node.names):
            self.error("unsafe_import", "Only explicitly allowlisted standard-library imports are allowed", node)

    def visit_While(self, node: ast.While) -> None:
        self.error("unbounded_loop", "while loops are not allowed; use bounded for loops", node)

    def visit_For(self, node: ast.For) -> None:
        iteration_count: int | None = None
        if isinstance(node.iter, ast.Call) and (
            isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range"
        ):
            args = node.iter.args
            if args and all(isinstance(arg, ast.Constant) and isinstance(arg.value, int) for arg in args):
                try:
                    iteration_count = len(range(*(arg.value for arg in args)))
                except (TypeError, ValueError, OverflowError):
                    iteration_count = self.max_iterations + 1
        elif isinstance(node.iter, (ast.List, ast.Tuple)):
            iteration_count = len(node.iter.elts)
        elif (
            isinstance(node.iter, ast.Subscript)
            and isinstance(node.iter.value, ast.Name)
            and node.iter.value.id in self._tool_outputs
            and isinstance(node.iter.slice, ast.Slice)
            and (
                node.iter.slice.lower is None
                or isinstance(node.iter.slice.lower, ast.Constant) and node.iter.slice.lower.value == 0
            )
            and isinstance(node.iter.slice.upper, ast.Constant)
            and isinstance(node.iter.slice.upper.value, int)
            and node.iter.slice.step is None
        ):
            iteration_count = node.iter.slice.upper.value
        if iteration_count is None:
            self.error(
                "unbounded_loop",
                "for loops must use literal range(), a literal list/tuple, or a tool-result slice with a literal bound",
                node,
            )
        elif iteration_count > self.max_iterations:
            self.error("iteration_limit", f"loop exceeds {self.max_iterations} iterations", node)
        self._loop_depth += 1
        self.visit(node.target)
        self.visit(node.iter)
        for child in (*node.body, *node.orelse):
            self.visit(child)
        self._loop_depth -= 1

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
            self.error("forbidden_call", f"Call to {node.func.id} is forbidden", node)
        elif isinstance(node.func, ast.Name) and node.func.id not in {
            "len", "range", "enumerate", "min", "max", "sum", "sorted",
            "reversed", "abs", "round", "str", "int", "float", "bool",
            "list", "tuple", "dict", "set", "zip", "all", "any", "isinstance",
            *_SAFE_DIRECT_CALLS,
        }:
            self.error("unsupported_call", f"Call to '{node.func.id}' is not an allowed tool or builtin", node)
        if isinstance(node.func, ast.Attribute):
            value = node.func.value
            root = value.id if isinstance(value, ast.Name) else None
            if root in _FORBIDDEN_ROOTS:
                self.error("forbidden_access", f"Access to {root} is forbidden", node)
            elif root in _SAFE_MODULE_CALLS:
                if node.func.attr not in _SAFE_MODULE_CALLS[root]:
                    self.error("unsupported_method", f"Call to {root}.{node.func.attr} is not allowed", node)
            elif not (root in {"tools", "tool"} and node.func.attr in self.tool_schemas) and node.func.attr not in {
                "get", "keys", "values", "items", "lower", "upper", "strip",
                "lstrip", "rstrip", "split", "rsplit", "join", "replace",
                "startswith", "endswith", "count", "index", "append", "extend",
                "isoformat", "strftime", "total_seconds",
            }:
                self.error("unsupported_method", f"Method '{node.func.attr}' is not allowed", node)
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            if node.func.value.id in {"tools", "tool"}:
                name = node.func.attr
                if name not in self.tool_schemas:
                    self.error("unknown_tool", f"Tool '{name}' is not registered", node)
                else:
                    if node.args:
                        self.error("positional_tool_arguments", "Tool arguments must be passed by keyword", node)
                    if any(kw.arg is None for kw in node.keywords):
                        self.error("dynamic_arguments", "**kwargs expansion is not supported", node)
                    kwargs = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                    schema = self.tool_schemas.get(name) or {}
                    properties = schema.get("properties", schema) if isinstance(schema, dict) else {}
                    required = schema.get("required", []) if isinstance(schema, dict) else []
                    for key in kwargs:
                        if key not in properties:
                            self.error("unknown_argument", f"Argument '{key}' is not declared for tool '{name}'", node)
                    for key, value in kwargs.items():
                        field_schema = properties.get(key)
                        if isinstance(field_schema, dict) and isinstance(value, ast.Constant):
                            expected = field_schema.get("type")
                            actual = value.value
                            type_map = {
                                "string": lambda v: isinstance(v, str),
                                "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
                                "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
                                "boolean": lambda v: isinstance(v, bool),
                                "null": lambda v: v is None,
                                "array": lambda v: isinstance(v, (list, tuple)),
                                "object": lambda v: isinstance(v, dict),
                            }
                            if isinstance(expected, str) and expected in type_map and not type_map[expected](actual):
                                self.error("argument_type", f"Argument '{key}' must be {expected}", value)
                    for key in required:
                        if key not in kwargs:
                            self.error("missing_argument", f"Required argument '{key}' is missing for tool '{name}'", node)
                    self.plan.append({
                        "tool": name,
                        "line": node.lineno,
                        "assign_to": self._current_output or [],
                        "arguments": {key: ast.unparse(value) for key, value in kwargs.items()},
                    })
        self.generic_visit(node)


def _missing_safe_imports(tree: ast.Module) -> list[ast.stmt]:
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.update(alias.asname or alias.name for alias in node.names)
    loaded = {
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    bound = set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            bound.update(argument.arg for argument in node.args.args)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                bound.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            bound.update(n.id for n in ast.walk(node.target) if isinstance(n, ast.Name))
    unresolved = loaded - imported - bound
    statements: list[ast.stmt] = []
    for name in sorted(unresolved):
        entry = _SAFE_IMPORTS.get(name)
        if entry is None:
            continue
        module, member = entry
        if member:
            statements.append(ast.ImportFrom(module=module, names=[ast.alias(name=member)], level=0))
        else:
            statements.append(ast.Import(names=[ast.alias(name=module)]))
    return statements


def validate_tool_code(
    source: str,
    *,
    tool_schemas: dict[str, dict[str, Any]],
    max_iterations: int = 20,
    repair_missing_imports: bool = True,
) -> ToolCodeResult:
    """Parse, optionally add safe missing imports, and statically validate."""
    if len(source.encode("utf-8")) > 256_000:
        return ToolCodeResult(False, source, source, diagnostics=[
            ToolCodeDiagnostic("source_too_large", "Tool program exceeds 256 KiB")
        ])
    if not isinstance(tool_schemas, dict) or len(tool_schemas) > 256:
        return ToolCodeResult(False, source, source, diagnostics=[
            ToolCodeDiagnostic("invalid_tool_registry", "Tool registry must contain at most 256 tool objects")
        ])
    for name, schema in tool_schemas.items():
        if (
            not isinstance(name, str) or not name.isidentifier() or name.startswith("__")
            or not isinstance(schema, dict)
        ):
            return ToolCodeResult(False, source, source, diagnostics=[
                ToolCodeDiagnostic("invalid_tool_registry", "Tool names must be safe identifiers and schemas must be objects")
            ])
        properties = schema.get("properties")
        if properties is None:
            properties = schema
        if not isinstance(properties, dict) or len(properties) > 128:
            return ToolCodeResult(False, source, source, diagnostics=[
                ToolCodeDiagnostic("invalid_tool_schema", f"Tool '{name}' must declare at most 128 argument properties")
            ])
        required = schema.get("required", [])
        if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
            return ToolCodeResult(False, source, source, diagnostics=[
                ToolCodeDiagnostic("invalid_tool_schema", f"Tool '{name}' has an invalid required argument list")
            ])
        if any(not isinstance(key, str) or not isinstance(value, dict) for key, value in properties.items()):
            return ToolCodeResult(False, source, source, diagnostics=[
                ToolCodeDiagnostic("invalid_tool_schema", f"Tool '{name}' argument properties must be objects")
            ])
    if not 1 <= max_iterations <= 100:
        raise ValueError("max_iterations must be between 1 and 100")

    repaired = source
    repairs: list[dict[str, str]] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return ToolCodeResult(False, source, source, diagnostics=[
            ToolCodeDiagnostic("syntax_error", exc.msg, exc.lineno)
        ])

    if repair_missing_imports:
        imports = _missing_safe_imports(tree)
        if imports:
            tree.body[0:0] = imports
            ast.fix_missing_locations(tree)
            repaired = ast.unparse(tree) + "\n"
            repairs = [{
                "kind": "add_import",
                "description": "Added deterministic allowlisted standard-library imports",
            }]
            tree = ast.parse(repaired)

    validator = _Validator(tool_schemas, max_iterations)
    validator.visit(tree)
    diagnostics = validator.diagnostics
    return ToolCodeResult(
        valid=not any(item.severity == "error" for item in diagnostics),
        original_source=source,
        source=repaired,
        plan=validator.plan,
        diagnostics=diagnostics,
        repairs=repairs,
    )
