from __future__ import annotations

import ast
import json
import tomllib
from pathlib import Path

from arc_v2_inference_runtime.version import get_runtime_version


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _declared_api_routes() -> dict[str, set[str]]:
    """Extract FastAPI route declarations without importing the model engine."""
    source = (REPOSITORY_ROOT / "src/arc_v2_inference_runtime/api.py").read_text(
        encoding="utf-8"
    )
    module = ast.parse(source)
    routes: dict[str, set[str]] = {}

    for node in ast.walk(module):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
                continue
            if not isinstance(decorator.func.value, ast.Name) or decorator.func.value.id != "app":
                continue
            method = decorator.func.attr
            if not decorator.args:
                continue
            path_arg = decorator.args[0]
            if isinstance(path_arg, ast.Constant) and isinstance(path_arg.value, str):
                path = path_arg.value
            elif (
                isinstance(path_arg, ast.Call)
                and isinstance(path_arg.func, ast.Name)
                and path_arg.func.id == "version_string"
                and path_arg.args
                and isinstance(path_arg.args[0], ast.Constant)
                and isinstance(path_arg.args[0].value, str)
            ):
                path = "/v1" + path_arg.args[0].value
            elif isinstance(path_arg, ast.Name) and path_arg.id == "VERSION":
                path = "/v1"
            else:
                continue
            routes.setdefault(path, set()).add(method)

    return routes


def test_runtime_version_matches_project_metadata() -> None:
    with (REPOSITORY_ROOT / "pyproject.toml").open("rb") as file:
        expected = tomllib.load(file)["project"]["version"]

    assert get_runtime_version() == expected


def test_checked_in_openapi_version_matches_package_version() -> None:
    with (REPOSITORY_ROOT / "pyproject.toml").open("rb") as file:
        expected = tomllib.load(file)["project"]["version"]
    schema = json.loads((REPOSITORY_ROOT / "openapi.json").read_text(encoding="utf-8"))

    assert schema["info"]["version"] == expected


def test_runtime_api_route_contract_is_declared_in_fastapi_source() -> None:
    routes = _declared_api_routes()
    expected_methods = {
        "/v1/chat/completions": {"post"},
        "/v1/completions": {"post"},
        "/v1/embeddings": {"post"},
        "/v1/context/inspect": {"post"},
        "/v1/runtime/capabilities": {"get"},
        "/v1/runtime/status": {"get"},
        "/v1/runtime/events": {"get"},
        "/v1/runtime/tool-code/validate": {"post"},
        "/v1/runtime/contexts": {"post"},
        "/v1/runtime/contexts/{context_id}": {"get", "delete"},
        "/v1/runtime/contexts/{context_id}/suspend": {"post"},
        "/v1/runtime/contexts/{context_id}/resume": {"post"},
        "/v1/audio/transcriptions": {"post"},
        "/v1/audio/speech": {"post"},
        "/v1/runtime/audio/providers": {"get"},
    }

    for path, methods in expected_methods.items():
        assert path in routes, f"Missing Runtime contract route: {path}"
        assert methods <= routes[path], f"Missing method for Runtime route: {path}"



def test_context_inspection_template_errors_are_reported_as_client_errors() -> None:
    source = (REPOSITORY_ROOT / "src/arc_v2_inference_runtime/api.py").read_text(
        encoding="utf-8"
    )
    endpoint = source.split("async def inspect_context", 1)[1].split(
        '@app.get(version_string("/runtime/content/processors"))', 1
    )[0]
    assert "except TemplateError as exc:" in endpoint
    assert "No user query found in messages" in endpoint
    assert "status_code=400" in endpoint
    assert "non-empty user message" in endpoint
