from __future__ import annotations

import tomllib
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path


def get_runtime_version() -> str:
    """Return installed package version, or read pyproject metadata in a source checkout."""
    try:
        return package_version("arc-v2-inference-runtime")
    except PackageNotFoundError:
        project_file = Path(__file__).resolve().parents[2] / "pyproject.toml"
        try:
            with project_file.open("rb") as file:
                project = tomllib.load(file).get("project", {})
            version_value = project.get("version")
            if isinstance(version_value, str) and version_value:
                return version_value
        except (OSError, tomllib.TOMLDecodeError):
            pass
        return "0.0.0+unknown"
