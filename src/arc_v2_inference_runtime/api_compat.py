"""Small OpenAI API compatibility helpers without FastAPI dependencies."""

from __future__ import annotations

from typing import Any


def empty_completion_payload(
    completion_id: str, created: int, model: str
) -> dict[str, Any]:
    """Build a successful no-op response for an empty completion prompt."""
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
