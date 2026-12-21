from __future__ import annotations

import json
from pathlib import Path

from arc_v2_inference_runtime.api import app


def main() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    output = repository_root / "openapi.json"
    output.write_text(
        json.dumps(app.openapi(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Exported Runtime OpenAPI schema to {output}")


if __name__ == "__main__":
    main()
