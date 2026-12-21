from __future__ import annotations

import json
import tomllib
from pathlib import Path

from arc_v2_inference_runtime.api import app


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_fastapi_openapi_version_matches_package_version() -> None:
    with (REPOSITORY_ROOT / "pyproject.toml").open("rb") as file:
        expected = tomllib.load(file)["project"]["version"]

    assert app.openapi()["info"]["version"] == expected


def test_checked_in_openapi_version_matches_package_version() -> None:
    with (REPOSITORY_ROOT / "pyproject.toml").open("rb") as file:
        expected = tomllib.load(file)["project"]["version"]
    schema = json.loads((REPOSITORY_ROOT / "openapi.json").read_text(encoding="utf-8"))

    assert schema["info"]["version"] == expected


def test_openapi_exposes_required_runtime_contract_routes() -> None:
    paths = app.openapi()["paths"]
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
        assert path in paths, f"Missing Runtime contract route: {path}"
        assert methods <= set(paths[path]), f"Missing method for Runtime route: {path}"
