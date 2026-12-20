"""Deterministic, model-agnostic content preparation primitives.

The runtime provides cheap, deterministic operations. Semantic document
compression, AST-aware code processing, and persistent source archival belong
to the inference client. Lossy output is always marked and carries the source
hash so a client can associate it with an archived original.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from arc_v2_inference_runtime.types import ContentProcessRequest, ContentProcessResponse

_WORD_RE = re.compile(r"[\w'-]+", re.UNICODE)


@dataclass(slots=True)
class _Block:
    text: str
    first_index: int
    occurrences: list[int]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_text(text: str, *, preserve_markdown_breaks: bool = False) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if preserve_markdown_breaks:
        # Two trailing spaces are a Markdown hard-break marker. Preserve them
        # while removing any additional trailing whitespace.
        lines = []
        for line in text.split("\n"):
            trailing = len(line) - len(line.rstrip(" "))
            lines.append(line.rstrip() + ("  " if trailing >= 2 else ""))
        return "\n".join(lines)
    return "\n".join(line.rstrip() for line in text.split("\n"))


def _split_blocks(text: str) -> list[str]:
    paragraphs = [part for part in re.split(r"\n\s*\n", text) if part.strip()]
    if len(paragraphs) == 1:
        lines = paragraphs[0].splitlines()
        # Multi-line log-like input is more useful when each line can be grouped.
        if len(lines) >= 4:
            return [line for line in lines if line.strip()]
    return paragraphs


def _jaccard(left: str, right: str, width: int = 3) -> float:
    def shingles(value: str) -> set[str]:
        words = [word.casefold() for word in _WORD_RE.findall(value)]
        if not words:
            return {value.casefold()} if value else set()
        if len(words) < width:
            return {" ".join(words)}
        return {" ".join(words[i : i + width]) for i in range(len(words) - width + 1)}

    a, b = shingles(left), shingles(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _rank(block: str, query_terms: set[str]) -> float:
    words = [word.casefold() for word in _WORD_RE.findall(block)]
    if not words:
        return 0.0
    unique_ratio = len(set(words)) / len(words)
    numeric_ratio = sum(any(char.isdigit() for char in word) for word in words) / len(
        words
    )
    query_ratio = (
        sum(1 for word in words if word in query_terms) / len(words)
        if query_terms
        else 0.0
    )
    # This is deliberately a transparent lexical heuristic, not semantic ranking.
    return (
        query_ratio * 4.0
        + unique_ratio * 0.6
        + numeric_ratio * 0.15
        + min(len(words), 120) / 1200
    )


def _deduplicate(blocks: list[str]) -> tuple[list[_Block], list[dict[str, Any]]]:
    grouped: dict[str, _Block] = {}
    ordered: list[_Block] = []
    for index, block in enumerate(blocks):
        key = _sha256(block.strip())
        existing = grouped.get(key)
        if existing is None:
            item = _Block(text=block, first_index=index, occurrences=[index])
            grouped[key] = item
            ordered.append(item)
        else:
            existing.occurrences.append(index)
    metadata = [
        {
            "kind": "exact_duplicate",
            "sha256": _sha256(item.text.strip()),
            "occurrences": len(item.occurrences),
            "duplicate_count": len(item.occurrences) - 1,
            "block_indices": list(item.occurrences),
        }
        for item in ordered
        if len(item.occurrences) > 1
    ]
    return ordered, metadata


def _near_deduplicate(
    blocks: list[_Block], *, threshold: float
) -> tuple[list[_Block], list[dict[str, Any]]]:
    kept: list[_Block] = []
    metadata: list[dict[str, Any]] = []
    # Greedy representative matching is O(n^2); cap the candidate count to keep
    # this low-cost runtime endpoint from becoming an unbounded corpus processor.
    max_candidates = 5000
    if len(blocks) > max_candidates:
        return blocks, [
            {
                "kind": "near_duplicate_skipped",
                "reason": "block_limit",
                "blocks": len(blocks),
            }
        ]
    for block in blocks:
        match = None
        match_score = 0.0
        for item in kept:
            score = _jaccard(item.text, block.text)
            if score >= threshold and score > match_score:
                match, match_score = item, score
        if match is None:
            kept.append(block)
            continue
        match.occurrences.extend(block.occurrences)
        metadata.append(
            {
                "kind": "near_duplicate",
                "representative_sha256": _sha256(match.text.strip()),
                "duplicate_sha256": _sha256(block.text.strip()),
                "similarity": round(match_score, 4),
                "occurrences": len(block.occurrences),
                "block_indices": list(block.occurrences),
            }
        )
    return kept, metadata


def _serialize_json(value: Any, *, sort_keys: bool = False) -> str:
    """Serialize JSON without converting high-precision decimals to floats."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("JSON numbers must be finite")
        return str(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return (
            "["
            + ",".join(_serialize_json(item, sort_keys=sort_keys) for item in value)
            + "]"
        )
    if isinstance(value, dict):
        keys = sorted(value) if sort_keys else value.keys()
        return (
            "{"
            + ",".join(
                json.dumps(str(key), ensure_ascii=False)
                + ":"
                + _serialize_json(value[key], sort_keys=sort_keys)
                for key in keys
            )
            + "}"
        )
    raise TypeError(f"Unsupported JSON value type: {type(value).__name__}")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid non-standard JSON number: {value}")


def _compact_json_objects(
    value: Any, repetitions: list[dict[str, Any]], path: str = "$"
) -> Any:
    """Deduplicate repeated object records in arrays, not repeated scalar values.

    Scalar repetitions often encode quantities, votes, counters, or time-series
    values. Removing them without a schema would change their meaning.
    """
    if isinstance(value, dict):
        return {
            key: _compact_json_objects(item, repetitions, f"{path}/{key}")
            for key, item in value.items()
        }
    if isinstance(value, list):
        normalized_items = [
            _compact_json_objects(item, repetitions, f"{path}/{index}")
            for index, item in enumerate(value)
        ]
        # Only object records are grouped. Primitive and nested array sequence
        # elements remain untouched because multiplicity/order may be meaningful.
        result: list[Any] = []
        seen: dict[str, dict[str, Any]] = {}
        for index, item in enumerate(normalized_items):
            if not isinstance(item, dict):
                result.append(item)
                continue
            key = _serialize_json(item, sort_keys=True)
            if key in seen:
                seen[key]["occurrences"] += 1
                seen[key]["indices"].append(index)
                continue
            record = {
                "kind": "duplicate_json_object",
                "path": path,
                "sha256": _sha256(key),
                "occurrences": 1,
                "duplicate_count": 0,
                "indices": [index],
            }
            seen[key] = record
            result.append(item)
        repetitions.extend(
            {**record, "duplicate_count": record["occurrences"] - 1}
            for record in seen.values()
            if record["occurrences"] > 1
        )
        return result
    return value


def _response(
    request: ContentProcessRequest,
    *,
    content: str,
    repetitions: list[dict[str, Any]] | None = None,
    original_blocks: int = 0,
    retained_blocks: int = 0,
    warnings: list[str] | None = None,
    source_required_for_recovery: bool = False,
) -> ContentProcessResponse:
    source_hash = _sha256(request.content)
    return ContentProcessResponse(
        content=content,
        content_type=request.content_type,
        profile=request.profile,
        compression_level=request.compression_level,
        original_characters=len(request.content),
        processed_characters=len(content),
        reduction_ratio=max(0.0, 1.0 - len(content) / max(1, len(request.content))),
        repetitions=repetitions or [],
        source_sha256=source_hash,
        source_required_for_recovery=source_required_for_recovery,
        retained_blocks=retained_blocks,
        original_blocks=original_blocks,
        warnings=warnings or [],
    )


def process_content(request: ContentProcessRequest) -> ContentProcessResponse:
    original = request.content
    level = request.compression_level

    # Level zero is intentionally exact: no parsing, normalization, or rewrite.
    if level == 0:
        return _response(
            request,
            content=original,
            original_blocks=len(_split_blocks(original)),
            retained_blocks=len(_split_blocks(original)),
        )

    if request.content_type == "code" or request.profile == "code":
        return _response(
            request,
            content=original,
            original_blocks=1 if original else 0,
            retained_blocks=1 if original else 0,
            warnings=[
                "Code is preserved verbatim. Use the client-side AST/Tree-sitter processor for structural code compression."
            ],
        )

    if request.content_type == "json" or request.profile == "structured":
        try:
            parsed = json.loads(
                original, parse_float=Decimal, parse_constant=_reject_json_constant
            )
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON content: {exc.msg} at character {exc.pos}"
            ) from exc
        original_blocks = len(parsed) if isinstance(parsed, list) else 1
        repetitions: list[dict[str, Any]] = []
        if level == 1:
            output_value = parsed
        else:
            output_value = _compact_json_objects(parsed, repetitions)
        output = _serialize_json(output_value)
        warnings = [
            "Structured data uses canonical JSON formatting and exact duplicate object grouping only; repeated scalar values and their order are preserved."
        ]
        return _response(
            request,
            content=output,
            repetitions=repetitions,
            original_blocks=original_blocks,
            retained_blocks=len(output_value) if isinstance(output_value, list) else 1,
            warnings=warnings,
            source_required_for_recovery=False,
        )

    normalized = _normalize_text(
        original, preserve_markdown_breaks=request.content_type == "markdown"
    )
    if level == 1:
        return _response(
            request,
            content=normalized,
            original_blocks=len(_split_blocks(normalized)),
            retained_blocks=len(_split_blocks(normalized)),
        )

    blocks = _split_blocks(normalized)
    deduped, repetitions = _deduplicate(blocks)
    if level >= 3 and deduped:
        threshold = 0.92 if level == 3 else 0.96
        deduped, near_meta = _near_deduplicate(deduped, threshold=threshold)
        repetitions.extend(near_meta)

    retained = deduped
    warnings: list[str] = []
    if level >= 4 and len(deduped) > 1:
        query_terms = {
            word.casefold() for word in _WORD_RE.findall(request.query or "")
        }
        fraction = 0.65 if level == 4 else 0.40
        keep_count = max(1, int(len(deduped) * fraction))
        ranked = sorted(
            deduped,
            key=lambda item: (_rank(item.text, query_terms), -item.first_index),
            reverse=True,
        )[:keep_count]
        retained_ids = {id(item) for item in ranked}
        retained = [item for item in deduped if id(item) in retained_ids]
        warnings.append(
            "Level 4/5 uses a deterministic lexical information-density heuristic, not semantic understanding. It may discard relevant details."
        )

    output_blocks: list[str] = []
    for item in retained:
        output_blocks.append(item.text)
        if len(item.occurrences) > 1:
            output_blocks.append(
                "[ARC repetition metadata: this passage occurred "
                f"{len(item.occurrences)} times; block indices={item.occurrences}.]"
            )
    separator = "\n\n" if "\n\n" in normalized else "\n"
    output = separator.join(output_blocks)
    if level == 5:
        warnings.append(
            "Level 5 is highly lossy. The client must retain the original source for exact recovery."
        )
    if request.profile == "agent":
        warnings.append(
            "Agent profile does not archive content: the client must store original tool observations and use source_sha256 for recovery."
        )

    return _response(
        request,
        content=output,
        repetitions=repetitions,
        original_blocks=len(blocks),
        retained_blocks=len(retained),
        warnings=warnings,
        source_required_for_recovery=level >= 3,
    )
