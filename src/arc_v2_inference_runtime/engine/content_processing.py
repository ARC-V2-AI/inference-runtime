"""Deterministic, model-agnostic content preparation primitives.

The runtime provides cheap, deterministic operations. Semantic document
compression, AST-aware code processing, and persistent source archival belong
to the inference client. Lossy output is always marked and carries the source
hash so a client can associate it with an archived original.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import json
import shutil
import time
import zipfile
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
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


def available_content_processors() -> dict[str, dict[str, Any]]:
    """Report actual local extraction adapters without implying absent support."""
    return {
        "text": {"available": True, "processor": "builtin"},
        "markdown": {"available": True, "processor": "builtin"},
        "json": {"available": True, "processor": "builtin"},
        "csv": {"available": True, "processor": "python-csv"},
        "tsv": {"available": True, "processor": "python-csv"},
        "code": {"available": True, "processor": "verbatim"},
        "pdf": {"available": importlib.util.find_spec("pypdf") is not None, "processor": "pypdf"},
        "docx": {"available": importlib.util.find_spec("docx") is not None, "processor": "python-docx"},
        "pptx": {"available": importlib.util.find_spec("pptx") is not None, "processor": "python-pptx"},
        "xlsx": {"available": importlib.util.find_spec("openpyxl") is not None, "processor": "openpyxl"},
        "image": {"available": False, "route": "/v1/chat/completions", "processor": "model-adapter"},
        "audio": {"available": False, "route": "/v1/chat/completions", "processor": "native-adapter-or-stt"},
        "video": {"available": False, "route": "/v1/chat/completions", "processor": "native-adapter-or-frame-sampling"},
        "ocr": {"available": False, "installed": shutil.which("tesseract") is not None, "integrated": False, "processor": "tesseract-cli"},
    }


_MAX_CONTENT_BYTES = 20 * 1024 * 1024
_MAX_EXTRACTED_CHARS = 1_000_000
_MAX_DOCUMENT_PAGES = 100
_MAX_ARCHIVE_MEMBERS = 2048
_MAX_ARCHIVE_UNCOMPRESSED = 80 * 1024 * 1024
_MAX_PROCESSING_SECONDS = 30.0


def _check_processing_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() > deadline:
        raise ValueError("Content processing exceeded the 30-second processing budget")


def _detect_file_type(raw: bytes, filename: str | None, mime_hint: str | None) -> str:
    """Detect common formats from signatures; filename/MIME are hints only."""
    suffix = Path(filename or "").suffix.casefold()
    if raw.startswith(b"%PDF-"):
        return "pdf"
    if suffix == ".pdf":
        return "unsupported"
    if raw.startswith(b"PK\\x03\\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                members = archive.infolist()
                if len(members) > _MAX_ARCHIVE_MEMBERS:
                    return "unsupported"
                if sum(member.file_size for member in members) > _MAX_ARCHIVE_UNCOMPRESSED:
                    return "unsupported"
                if any(
                    member.compress_size and member.file_size / member.compress_size > 100
                    for member in members
                ):
                    return "unsupported"
                names = {member.filename for member in members}
                if "word/document.xml" in names:
                    return "docx"
                if "ppt/presentation.xml" in names:
                    return "pptx"
                if "xl/workbook.xml" in names:
                    return "xlsx"
        except (zipfile.BadZipFile, OSError):
            return "unsupported"
        return "unsupported"

    # Image signatures
    if (
        raw.startswith(b"\\x89PNG\\r\\n\\x1a\\n")
        or raw.startswith(b"\\xff\\xd8\\xff")
        or raw.startswith((b"GIF87a", b"GIF89a"))
        or raw.startswith(b"BM")
        or raw.startswith((b"II*\\x00", b"MM\\x00*"))
        or (len(raw) >= 12 and raw.startswith(b"RIFF") and raw[8:12] == b"WEBP")
    ):
        return "image"

    # Common audio signatures (extensions and MIME hints are not sufficient).
    if (
        raw.startswith(b"ID3")
        or raw.startswith(b"fLaC")
        or raw.startswith(b"OggS")
        or (len(raw) >= 12 and raw.startswith(b"RIFF") and raw[8:12] == b"WAVE")
        or (len(raw) >= 12 and raw[4:8] == b"ftyp" and raw[8:12] == b"M4A ")
        or (
            len(raw) >= 2 and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0
        )
    ):
        return "audio"

    # MP4/MOV, Matroska/WebM and AVI containers.
    if (
        (len(raw) >= 12 and raw[4:8] == b"ftyp")
        or raw.startswith(b"\\x1a\\x45\\xdf\\xa3")
        or (len(raw) >= 12 and raw.startswith(b"RIFF") and raw[8:12] == b"AVI ")
    ):
        return "video"

    formats = {
        ".md": "markdown", ".markdown": "markdown",
        ".json": "json", ".csv": "csv", ".tsv": "tsv",
        ".py": "code", ".pyi": "code", ".rs": "code", ".go": "code",
        ".c": "code", ".h": "code", ".cpp": "code", ".hpp": "code",
        ".js": "code", ".ts": "code", ".tsx": "code", ".jsx": "code",
        ".java": "code", ".kt": "code", ".swift": "code", ".sh": "code",
        ".toml": "code", ".yaml": "code", ".yml": "code", ".sql": "code",
    }
    if suffix in formats:
        if b"\\x00" in raw:
            return "unsupported"
        try:
            raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            return "unsupported"
        return formats[suffix]

    if b"\\x00" not in raw:
        try:
            raw.decode("utf-8-sig")
            return "text"
        except UnicodeDecodeError:
            pass
    return "unsupported"


def _validate_archive(raw: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            if len(members) > _MAX_ARCHIVE_MEMBERS:
                raise ValueError("Office document contains too many archive members")
            total = sum(member.file_size for member in members)
            if total > _MAX_ARCHIVE_UNCOMPRESSED:
                raise ValueError("Office document exceeds the uncompressed size limit")
            for member in members:
                if member.file_size and member.compress_size == 0:
                    raise ValueError("Office document contains an invalid compressed member")
                if member.compress_size and member.file_size / member.compress_size > 100:
                    raise ValueError("Office document contains an excessive compression ratio")
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid Office document container") from exc


def _extract_file(
    raw: bytes, kind: str, *, deadline: float | None = None
) -> tuple[str, str, dict[str, Any], list[str]]:
    """Extract bounded text from one supported document format."""
    _check_processing_deadline(deadline)
    warnings: list[str] = []
    if kind in {"docx", "pptx", "xlsx"}:
        _validate_archive(raw)
    metadata: dict[str, Any] = {"modality": "document"}
    if kind in {"text", "markdown", "json", "code", "csv", "tsv"}:
        try:
            processor = {
                "code": "verbatim",
                "json": "builtin-json",
                "csv": "python-csv",
                "tsv": "python-csv",
            }.get(kind, "builtin-text")
            extracted = raw.decode("utf-8")
            if len(extracted) > _MAX_EXTRACTED_CHARS:
                raise ValueError("Extracted text exceeds the 1,000,000-character processing limit")
            return extracted, processor, metadata, warnings
        except UnicodeDecodeError as exc:
            raise ValueError("Text files must use UTF-8 encoding") from exc
    if kind == "pdf":
        if importlib.util.find_spec("pypdf") is None:
            return "", "unavailable", metadata, ["PDF extraction requires the optional 'documents' dependencies (pypdf)."]
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw), strict=False)
        page_count = len(reader.pages)
        metadata["pages_total"] = page_count
        selected = min(page_count, _MAX_DOCUMENT_PAGES)
        metadata["pages_processed"] = selected
        if page_count > selected:
            warnings.append(f"PDF page limit reached; processed {selected} of {page_count} pages.")
        parts: list[str] = []
        size = 0
        for index in range(selected):
            _check_processing_deadline(deadline)
            page_text = reader.pages[index].extract_text() or ""
            if size + len(page_text) > _MAX_EXTRACTED_CHARS:
                page_text = page_text[: max(0, _MAX_EXTRACTED_CHARS - size)]
                warnings.append("Extracted text limit reached; remaining PDF content was not processed.")
                parts.append(page_text)
                break
            parts.append(page_text)
            size += len(page_text)
        output = "\n\n".join(parts)
        if not output.strip():
            warnings.append("No PDF text was extracted. The file may be scanned; OCR is not performed by this processor.")
        return output, "pypdf", metadata, warnings
    if kind == "docx":
        if importlib.util.find_spec("docx") is None:
            return "", "unavailable", metadata, ["DOCX extraction requires the optional 'documents' dependencies (python-docx)."]
        from docx import Document
        document = Document(io.BytesIO(raw))
        parts: list[str] = []
        for paragraph in document.paragraphs:
            _check_processing_deadline(deadline)
            if paragraph.text:
                parts.append(paragraph.text)
        for table in document.tables:
            for row in table.rows:
                _check_processing_deadline(deadline)
                parts.append("\t".join(cell.text for cell in row.cells))
        output = "\n".join(parts)[:_MAX_EXTRACTED_CHARS]
        metadata["paragraphs"] = len(document.paragraphs)
        if sum(map(len, parts)) > _MAX_EXTRACTED_CHARS:
            warnings.append("Extracted text limit reached; document output was truncated.")
        return output, "python-docx", metadata, warnings
    if kind == "pptx":
        if importlib.util.find_spec("pptx") is None:
            return "", "unavailable", metadata, ["PPTX extraction requires the optional 'documents' dependencies (python-pptx)."]
        from pptx import Presentation
        presentation = Presentation(io.BytesIO(raw))
        total = len(presentation.slides)
        selected = min(total, _MAX_DOCUMENT_PAGES)
        metadata.update({"slides_total": total, "slides_processed": selected})
        if total > selected:
            warnings.append(f"Slide limit reached; processed {selected} of {total} slides.")
        parts: list[str] = []
        for index, slide in enumerate(presentation.slides):
            _check_processing_deadline(deadline)
            if index >= selected:
                break
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text.strip():
                    parts.append(shape.text)
                if getattr(shape, "has_table", False):
                    for row in shape.table.rows:
                        parts.append("\t".join(cell.text for cell in row.cells))
            if sum(map(len, parts)) >= _MAX_EXTRACTED_CHARS:
                warnings.append("Extracted text limit reached; presentation output was truncated.")
                break
        return "\n\n".join(parts)[:_MAX_EXTRACTED_CHARS], "python-pptx", metadata, warnings
    if kind == "xlsx":
        if importlib.util.find_spec("openpyxl") is None:
            return "", "unavailable", metadata, ["XLSX extraction requires the optional 'documents' dependencies (openpyxl)."]
        from openpyxl import load_workbook
        workbook = load_workbook(io.BytesIO(raw), read_only=True, data_only=True, keep_links=False)
        try:
            sheet_names = workbook.sheetnames
            selected = sheet_names[:20]
            metadata.update({"sheets_total": len(sheet_names), "sheets_processed": len(selected)})
            if len(sheet_names) > len(selected):
                warnings.append("Worksheet limit reached; only the first 20 sheets were processed.")
            parts: list[str] = []
            character_count = 0
            for name in selected:
                _check_processing_deadline(deadline)
                sheet = workbook[name]
                sheet_rows = sheet.max_row
                sheet_columns = sheet.max_column
                if sheet_rows and sheet_rows > 10000:
                    warnings.append(f"Row limit reached in worksheet '{name}'.")
                if sheet_columns and sheet_columns > 256:
                    warnings.append(f"Column limit reached in worksheet '{name}'.")
                heading = f"[Sheet: {name}]"
                parts.append(heading)
                character_count += len(heading) + 1
                for row in sheet.iter_rows(values_only=True, max_row=10000, max_col=256):
                    _check_processing_deadline(deadline)
                    row_text = "\t".join("" if value is None else str(value) for value in row)
                    parts.append(row_text)
                    character_count += len(row_text) + 1
                    if character_count >= _MAX_EXTRACTED_CHARS:
                        warnings.append("Extracted text limit reached; workbook output was truncated.")
                        return "\n".join(parts)[:_MAX_EXTRACTED_CHARS], "openpyxl", metadata, warnings
            return "\n".join(parts)[:_MAX_EXTRACTED_CHARS], "openpyxl", metadata, warnings
        finally:
            workbook.close()
    if kind in {"image", "audio", "video"}:
        return "", "requires-chat-route", {"modality": kind}, [
            f"{kind.capitalize()} content is not extracted by /v1/content/process. Route the asset through /v1/chat/completions with a compatible native adapter or documented fallback."
        ]
    return "", "unsupported", {"modality": "unknown"}, [
        "File type is unsupported or could not be detected. No content was extracted."
    ]


def _response(
    request: ContentProcessRequest,
    *,
    content: str,
    repetitions: list[dict[str, Any]] | None = None,
    original_blocks: int = 0,
    retained_blocks: int = 0,
    warnings: list[str] | None = None,
    source_required_for_recovery: bool = False,
    source_sha256: str | None = None,
    detected_type: str | None = None,
    processor: str = "builtin",
    modality_metadata: dict[str, Any] | None = None,
    source_size_bytes: int = 0,
    supported: bool = True,
    partial: bool = False,
) -> ContentProcessResponse:
    original = request.content or ""
    source_hash = _sha256(original)
    return ContentProcessResponse(
        content=content,
        content_type=request.content_type,
        profile=request.profile,
        compression_level=request.compression_level,
        original_characters=len(original),
        processed_characters=len(content),
        reduction_ratio=max(0.0, 1.0 - len(content) / max(1, len(original))),
        repetitions=repetitions or [],
        source_sha256=source_sha256 or source_hash,
        detected_type=detected_type or request.content_type,
        processor=processor,
        modality_metadata=modality_metadata or {},
        source_size_bytes=source_size_bytes or len(original.encode("utf-8")),
        supported=supported,
        partial=partial,
        source_required_for_recovery=source_required_for_recovery,
        retained_blocks=retained_blocks,
        original_blocks=original_blocks,
        warnings=warnings or [],
    )


def process_content(
    request: ContentProcessRequest, *, _deadline: float | None = None
) -> ContentProcessResponse:
    deadline = _deadline if _deadline is not None else time.monotonic() + _MAX_PROCESSING_SECONDS
    _check_processing_deadline(deadline)
    if request.file_base64 is not None:
        try:
            raw = base64.b64decode(request.file_base64, validate=True)
        except (ValueError, base64.binascii.Error) as exc:
            raise ValueError("file_base64 must contain valid standard base64 data") from exc
        if len(raw) > _MAX_CONTENT_BYTES:
            raise ValueError("Uploaded content exceeds the 20 MiB processing limit")
        detected = _detect_file_type(raw, request.filename, request.mime_type)
        try:
            extracted, processor, metadata, extraction_warnings = _extract_file(raw, detected, deadline=deadline)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(
                f"Unable to extract {detected} content ({type(exc).__name__})"
            ) from exc
        if detected in {"image", "audio", "video", "unsupported"} or processor == "unavailable":
            return _response(
                request.model_copy(update={"content": extracted}),
                content=extracted,
                warnings=extraction_warnings,
                source_required_for_recovery=True,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                detected_type=detected,
                processor=processor,
                modality_metadata=metadata,
                source_size_bytes=len(raw),
                supported=detected not in {"image", "audio", "video", "unsupported"} and processor != "unavailable",
                partial=bool(extraction_warnings),
                original_blocks=0,
                retained_blocks=0,
            )
        mapped_type = detected if detected in {"text", "markdown", "json", "code", "csv", "tsv"} else "text"
        parsed_request = request.model_copy(update={
            "content": extracted, "file_base64": None, "content_type": mapped_type,
            "profile": "code" if detected == "code" else request.profile,
        })
        result = process_content(parsed_request, _deadline=deadline)
        selected_processor = processor
        if request.compression_level == 0 and detected in {"json", "csv", "tsv"}:
            selected_processor = "builtin-text"
        return result.model_copy(update={
            "content_type": mapped_type,
            "detected_type": detected,
            "processor": selected_processor,
            "modality_metadata": metadata,
            "source_size_bytes": len(raw),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "source_required_for_recovery": True,
            "warnings": [*extraction_warnings, *result.warnings],
            "supported": True,
            "partial": bool(extraction_warnings),
        })

    original = request.content or ""
    level = request.compression_level

    # Level zero is intentionally exact: no parsing, normalization, or rewrite.
    if level == 0:
        return _response(
            request,
            content=original,
            detected_type=request.content_type,
            source_size_bytes=len(original.encode("utf-8")),
            original_blocks=len(_split_blocks(original)),
            retained_blocks=len(_split_blocks(original)),
        )

    if request.content_type == "code" or request.profile == "code":
        return _response(
            request,
            content=original,
            detected_type="code",
            processor="verbatim",
            source_size_bytes=len(original.encode("utf-8")),
            original_blocks=1 if original else 0,
            retained_blocks=1 if original else 0,
            warnings=[
                "Code is preserved verbatim. Use the client-side AST/Tree-sitter processor for structural code compression."
            ],
        )

    if request.content_type in {"csv", "tsv"}:
        delimiter = "\t" if request.content_type == "tsv" else ","
        rows: list[list[str]] = []
        try:
            for row in csv.reader(io.StringIO(original), delimiter=delimiter):
                _check_processing_deadline(deadline)
                if len(rows) >= 50000:
                    raise ValueError("CSV/TSV exceeds the 50,000-row processing limit")
                if len(row) > 256:
                    raise ValueError("CSV/TSV exceeds the 256-column processing limit")
                rows.append(row)
        except csv.Error as exc:
            raise ValueError(f"Invalid {request.content_type.upper()} content: {exc}") from exc
        output_buffer = io.StringIO(newline="")
        writer = csv.writer(output_buffer, delimiter=delimiter, lineterminator="\n")
        writer.writerows(rows)
        output = original if level == 0 else output_buffer.getvalue()
        return _response(
            request, content=output,
            original_blocks=len(rows), retained_blocks=len(rows),
            warnings=["CSV/TSV row order and duplicate rows are preserved; the runtime does not infer whether repeated rows are redundant."],
            source_required_for_recovery=False,
            detected_type=request.content_type, processor="python-csv",
            source_size_bytes=len(original.encode("utf-8")),
        )

    if request.content_type == "json" or request.profile == "structured":
        try:
            parsed = json.loads(
                original.removeprefix("\\ufeff"),
                parse_float=Decimal,
                parse_constant=_reject_json_constant,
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
