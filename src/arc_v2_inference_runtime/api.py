from __future__ import annotations

import asyncio
import base64
import json
import logging
import tomllib
import time
import uuid
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from arc_v2_inference_runtime.constants import ARC_RUNTIME_DEBUG
from arc_v2_inference_runtime.api_compat import empty_completion_payload
from arc_v2_inference_runtime.engine.context_manager import ContextLengthError
from arc_v2_inference_runtime.engine.engine import Engine, GenerationChunk
from arc_v2_inference_runtime.types import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionResponse,
    ChatMessage,
    ChatRequest,
    CompletionRequest,
    AudioSpeechRequest,
    AudioTranscriptionRequest,
    ContentProcessRequest,
    ContentProcessResponse,
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    ModelInfo,
    TokenizeRequest,
    ToolCall,
    ToolCallDelta,
    ToolCallFunction,
    ToolCallFunctionDelta,
    ToolCodeValidationRequest,
    ToolCodeValidationResponse,
    RuntimeContextCreateRequest,
)
from arc_v2_inference_runtime.engine.content_processing import available_content_processors, process_content
from arc_v2_inference_runtime.engine.events import RuntimeEventHub, parse_last_event_id
from arc_v2_inference_runtime.engine.context_store import (
    ContextCapacityError,
    ContextNotFoundError,
    ContextStoreError,
)
from arc_v2_inference_runtime.engine.multimodal import has_native_multimodal_parts
from arc_v2_inference_runtime.engine.tool_code import validate_tool_code

log = logging.getLogger(__name__)


def _runtime_package_version() -> str:
    """Return the installed package version, or read it from source metadata."""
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


app = FastAPI(debug=ARC_RUNTIME_DEBUG.value, version=_runtime_package_version())
app.state.event_hub = RuntimeEventHub()
VERSION = "/v1"


def _event_hub(request: Request) -> RuntimeEventHub:
    hub = getattr(request.app.state, "event_hub", None)
    if hub is None:
        hub = RuntimeEventHub()
        request.app.state.event_hub = hub
    return hub


def _request_id(request: Request) -> str:
    value = request.headers.get("X-ARC-Request-ID", "").strip()
    if not value:
        return _new_id("req")
    if len(value) > 128 or not value.isascii() or not all(c.isalnum() or c in "-_.:" for c in value):
        raise HTTPException(status_code=400, detail="Invalid X-ARC-Request-ID")
    _correlation(request)
    return value


def _required_client_id(request: Request) -> str:
    client_id = _correlation(request).get("client_id")
    if not client_id:
        raise HTTPException(
            status_code=400,
            detail="X-ARC-Client-ID is required for Runtime inference contexts",
        )
    return client_id


def _context_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ContextNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ContextCapacityError):
        return HTTPException(status_code=507, detail=str(exc))
    return HTTPException(status_code=409, detail=str(exc))


def _correlation(request: Request) -> dict[str, str]:
    cached = getattr(request.state, "arc_correlation", None)
    if cached is not None:
        return cached
    result: dict[str, str] = {}
    header_map = {
        "X-ARC-Client-ID": "client_id",
        "X-ARC-Session-ID": "session_id",
        "X-ARC-Context-ID": "context_id",
        "X-ARC-Parent-Request-ID": "parent_request_id",
    }
    for header, key in header_map.items():
        value = request.headers.get(header, "").strip()
        if not value:
            continue
        if len(value) > 128 or not value.isascii() or not all(c.isalnum() or c in "-_.:" for c in value):
            raise HTTPException(status_code=400, detail=f"Invalid {header}")
        result[key] = value
    request.state.arc_correlation = result
    return result


def _publish_request_event(
    hub: RuntimeEventHub,
    request: Request,
    request_id: str,
    event_type: str,
    *,
    stage: str,
    status: str,
    message: str,
    details: dict | None = None,
) -> None:
    hub.publish(
        request_id,
        event_type,
        stage=stage,
        status=status,
        message=message,
        details=details,
        correlation=_correlation(request),
    )


def _publish_tool_call_incomplete(
    hub: RuntimeEventHub,
    request: Request,
    request_id: str,
    warning: str | None,
    finish_reason: str | None,
    usage: dict[str, Any] | None = None,
) -> None:
    """Publish an explicit failure event for discarded, incomplete native tool calls."""
    if not warning or not warning.startswith("tool_call_incomplete:"):
        return
    _publish_request_event(
        hub,
        request,
        request_id,
        "tool_call_incomplete",
        stage="tool_call",
        status="failed",
        message=warning,
        details={
            "finish_reason": finish_reason,
            **(usage or {}),
        },
    )


def version_string(path: str) -> str:
    return f"{VERSION}{path}"


@app.exception_handler(StarletteHTTPException)
async def openai_http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Use the OpenAI-style error envelope for versioned API requests."""
    if not request.url.path.startswith(VERSION + "/") and request.url.path != VERSION:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    if exc.status_code == 404:
        error_type = "invalid_request_error"
        error_code = "not_found"
    elif exc.status_code == 429:
        error_type = "rate_limit_error"
        error_code = "rate_limit_exceeded"
    elif 400 <= exc.status_code < 500:
        error_type = "invalid_request_error"
        error_code = None
    else:
        error_type = "server_error"
        error_code = None
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": str(exc.detail),
                "type": error_type,
                "param": None,
                "code": error_code,
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def openai_validation_exception_handler(
    request: Request, exc: RequestValidationError
):
    """Normalize Pydantic validation failures to OpenAI's HTTP 400 envelope."""
    if not request.url.path.startswith(VERSION + "/") and request.url.path != VERSION:
        return JSONResponse(status_code=422, content={"detail": exc.errors()})
    errors = exc.errors()
    first = errors[0] if errors else {}
    location = first.get("loc") or ()
    parameter = (
        ".".join(
            str(item) for item in location if item not in {"body", "query", "path"}
        )
        or None
    )
    message = first.get("msg", "Invalid request")
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "message": str(message),
                "type": "invalid_request_error",
                "param": parameter,
                "code": "invalid_request",
            }
        },
    )


@app.get(VERSION)
async def api_root():
    return {
        "object": "api",
        "version": "openai-compatible",
        "endpoints": [
            "/v1/models",
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/embeddings",
        ],
    }


@app.get(version_string("/runtime/events"))
async def runtime_events(request: Request, request_id: str, after: int = 0):
    """Subscribe to request-correlated ARC lifecycle events."""
    hub = _event_hub(request)
    if after < 0:
        raise HTTPException(status_code=400, detail="'after' must be non-negative")
    last_header = parse_last_event_id(request.headers.get("Last-Event-ID"))
    start_sequence = last_header[1] if last_header[0] == request_id else after
    if (
        len(request_id) > 128 or not request_id.isascii()
        or not all(char.isalnum() or char in "-_.:" for char in request_id)
    ):
        raise HTTPException(status_code=400, detail="Invalid request_id")
    try:
        subscriber_id, queue = hub.subscribe(request_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    replay = hub.replay(request_id, start_sequence)
    last_sent = start_sequence

    async def stream():
        nonlocal last_sent
        try:
            for event in replay:
                last_sent = max(last_sent, event.sequence)
                payload = json.dumps(event.as_dict(), separators=(",", ":"))
                yield f"id: {event.request_id}:{event.sequence}\nevent: arc\ndata: {payload}\n\n"
            while not await request.is_disconnected():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
                    continue
                if event is None:
                    break
                if event.sequence <= last_sent:
                    continue
                last_sent = event.sequence
                payload = json.dumps(event.as_dict(), separators=(",", ":"))
                yield f"id: {event.request_id}:{event.sequence}\nevent: arc\ndata: {payload}\n\n"
        finally:
            hub.unsubscribe(subscriber_id)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get(version_string("/runtime/events/status"))
async def runtime_events_status(request: Request):
    return _event_hub(request).snapshot()


@app.post(
    version_string("/runtime/tool-code/validate"),
    response_model=ToolCodeValidationResponse,
)
async def validate_tool_program(
    payload: ToolCodeValidationRequest, request: Request, response: Response
):
    request_id = _request_id(request)
    response.headers["X-ARC-Request-ID"] = request_id
    hub = _event_hub(request)
    _publish_request_event(
        hub, request, request_id, "tool_code_validation_started",
        stage="tool_validation", status="running",
        message="Static tool program validation started",
    )
    try:
        result = validate_tool_code(
            payload.source,
            tool_schemas=payload.tools,
            max_iterations=payload.max_iterations,
            repair_missing_imports=payload.repair_missing_imports,
        )
    except (ValueError, TypeError) as exc:
        _publish_request_event(
            hub, request, request_id, "tool_code_validation_failed",
            stage="tool_validation", status="failed",
            message="Tool program validation could not be completed",
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    for repair in result.repairs:
        _publish_request_event(
            hub, request, request_id, "tool_code_repair_applied",
            stage="tool_validation", status="completed",
            message=repair.get("description", "A deterministic tool program repair was applied"),
            details={"kind": repair.get("kind", "unknown")},
        )
    terminal_type = (
        "tool_code_validation_completed" if result.valid
        else "tool_code_validation_failed"
    )
    _publish_request_event(
        hub, request, request_id, terminal_type,
        stage="tool_validation",
        status="completed" if result.valid else "failed",
        message="Tool program passed static validation" if result.valid else "Tool program has validation diagnostics",
        details={
            "valid": result.valid,
            "diagnostic_count": len(result.diagnostics),
            "repair_count": len(result.repairs),
            "tool_count": len(payload.tools),
        },
    )
    return {
        "valid": result.valid,
        "original_source": result.original_source,
        "source": result.source,
        "plan": result.plan,
        "repairs": result.repairs,
        "diagnostics": [
            {
                "code": item.code, "message": item.message,
                "line": item.line, "severity": item.severity,
            }
            for item in result.diagnostics
        ],
        "execution_boundary": "client_only",
    }


@app.post(version_string("/runtime/contexts"))
async def create_runtime_context(
    payload: RuntimeContextCreateRequest, request: Request, response: Response
):
    """Create an opaque, process-local inference context owned by one client."""
    engine = _get_engine(request)
    request_id = _request_id(request)
    response.headers["X-ARC-Request-ID"] = request_id
    client_id = _required_client_id(request)
    if has_native_multimodal_parts(payload.messages):
        raise HTTPException(
            status_code=409,
            detail="Retained Runtime contexts currently support text-only initial messages",
        )
    try:
        result = engine.create_context(client_id, payload.messages)
    except ContextStoreError as exc:
        raise _context_http_error(exc) from exc
    _publish_request_event(
        _event_hub(request), request, request_id, "context_created",
        stage="context", status="completed", message="Process-local inference context created",
        details={"context_id": result["context_id"], "message_count": result["message_count"]},
    )
    return result


@app.get(version_string("/runtime/contexts/{context_id}"))
async def runtime_context_status(
    context_id: str, request: Request, response: Response
):
    engine = _get_engine(request)
    request_id = _request_id(request)
    response.headers["X-ARC-Request-ID"] = request_id
    client_id = _required_client_id(request)
    lock = None
    acquired = False
    try:
        lock = engine.context_lock(context_id, client_id)
        await lock.acquire()
        acquired = True
        return engine.context_status(context_id, client_id)
    except ContextStoreError as exc:
        raise _context_http_error(exc) from exc
    finally:
        if acquired and lock is not None and lock.locked():
            lock.release()


@app.post(version_string("/runtime/contexts/{context_id}/suspend"))
async def suspend_runtime_context(
    context_id: str, request: Request, response: Response
):
    engine = _get_engine(request)
    request_id = _request_id(request)
    response.headers["X-ARC-Request-ID"] = request_id
    client_id = _required_client_id(request)
    lock = None
    acquired = False
    _publish_request_event(
        _event_hub(request), request, request_id, "context_snapshot_started",
        stage="context_lifecycle", status="running",
        message="Copying the live llama.cpp context to a host-RAM snapshot",
    )
    try:
        lock = engine.context_lock(context_id, client_id)
        await lock.acquire()
        acquired = True
        result = await engine.suspend_context(context_id, client_id)
    except ContextStoreError as exc:
        _publish_request_event(
            _event_hub(request), request, request_id, "context_snapshot_failed",
            stage="context_lifecycle", status="failed",
            message="Context snapshot could not be completed safely",
        )
        raise _context_http_error(exc) from exc
    except RuntimeError as exc:
        _publish_request_event(
            _event_hub(request), request, request_id, "context_snapshot_failed",
            stage="context_lifecycle", status="failed",
            message="Native context snapshot operation failed",
        )
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        if acquired and lock is not None and lock.locked():
            lock.release()
    _publish_request_event(
        _event_hub(request), request, request_id, "context_suspend_completed",
        stage="context_lifecycle", status="completed",
        message="Context suspended; model weights remain loaded",
        details={"context_id": context_id, "snapshot_available": result["snapshot_available"], "snapshot_bytes": result["snapshot_bytes"]},
    )
    return result


@app.post(version_string("/runtime/contexts/{context_id}/resume"))
async def resume_runtime_context(
    context_id: str, request: Request, response: Response
):
    engine = _get_engine(request)
    request_id = _request_id(request)
    response.headers["X-ARC-Request-ID"] = request_id
    client_id = _required_client_id(request)
    lock = None
    acquired = False
    _publish_request_event(
        _event_hub(request), request, request_id, "context_restore_started",
        stage="context_lifecycle", status="running", message="Restoring the requested inference context",
    )
    try:
        lock = engine.context_lock(context_id, client_id)
        await lock.acquire()
        acquired = True
        result = await engine.resume_context(context_id, client_id)
    except ContextStoreError as exc:
        _publish_request_event(
            _event_hub(request), request, request_id, "context_restore_failed",
            stage="context_lifecycle", status="failed",
            message="Context restore could not be completed safely",
        )
        raise _context_http_error(exc) from exc
    except RuntimeError as exc:
        _publish_request_event(
            _event_hub(request), request, request_id, "context_restore_failed",
            stage="context_lifecycle", status="failed",
            message="Native context restore operation failed",
        )
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        if acquired and lock is not None and lock.locked():
            lock.release()
    event_type = "context_restore_completed" if result["restored"] else "context_restore_fallback"
    _publish_request_event(
        _event_hub(request), request, request_id, event_type,
        stage="context_lifecycle", status="completed",
        message=("Compatible KV state restored from host RAM" if result["restored"] else "No compatible snapshot; the next request will rebuild from retained context messages"),
        details={"context_id": context_id, "restored": result["restored"], "reconstructed": result["reconstructed"]},
    )
    return result


@app.delete(version_string("/runtime/contexts/{context_id}"))
async def release_runtime_context(
    context_id: str, request: Request, response: Response
):
    engine = _get_engine(request)
    request_id = _request_id(request)
    response.headers["X-ARC-Request-ID"] = request_id
    client_id = _required_client_id(request)
    lock = None
    acquired = False
    try:
        lock = engine.context_lock(context_id, client_id)
        await lock.acquire()
        acquired = True
        result = await engine.release_context(context_id, client_id)
    except ContextStoreError as exc:
        raise _context_http_error(exc) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        if acquired and lock is not None and lock.locked():
            lock.release()
    _publish_request_event(
        _event_hub(request), request, request_id, "context_release_completed",
        stage="context_lifecycle", status="completed",
        message="Inference context and host-RAM snapshot released",
        details={"context_id": context_id},
    )
    return result


@app.get(version_string("/runtime/version"))
async def runtime_version(request: Request):
    """Expose the loaded source path and key routes for deployment diagnostics."""
    expected = {
        "/v1/models",
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
    }
    registered = {
        getattr(route, "path", "")
        for route in request.app.routes
        if getattr(route, "path", "") in expected
    }
    return {
        "service_version": "0.3.13",
        "api_module": __file__,
        "openai_routes_registered": sorted(registered),
        "openai_routes_missing": sorted(expected - registered),
        "chat_reasoning_default": "none",
        "stream_default": False,
    }


def _get_engine(request: Request) -> Engine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=503, detail="Inference runtime is not initialized"
        )
    return engine


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


class _Accumulator:
    def __init__(self) -> None:
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self._tool_calls: dict[int, dict] = {}
        self.usage: dict[str, int] = {}
        self.finish_reason: str | None = None
        self.warning: str | None = None
        self.audio_chunks: list[dict] = []
        self.audio_transcript: str | None = None

    def add(self, chunk: GenerationChunk) -> None:
        if chunk.event:
            if chunk.event.kind == "content" and chunk.event.text:
                self.content_parts.append(chunk.event.text)
            elif chunk.event.kind == "reasoning" and chunk.event.text:
                self.reasoning_parts.append(chunk.event.text)
        if chunk.tool_call:
            tc = chunk.tool_call
            entry = self._tool_calls.setdefault(
                tc.index, {"id": None, "name": None, "arguments": ""}
            )
            if tc.id:
                entry["id"] = tc.id
            if tc.name:
                entry["name"] = tc.name
            entry["arguments"] += tc.arguments_fragment or ""
        if chunk.audio is not None:
            # Keep chunk boundaries intact. Audio chunks may be independently
            # encoded packets; concatenating their base64 strings would corrupt
            # the payload. Streaming clients receive each chunk as it arrives.
            self.audio_chunks.append(chunk.audio)
        if chunk.audio_transcript is not None:
            self.audio_transcript = (
                self.audio_transcript or ""
            ) + chunk.audio_transcript
        if chunk.usage:
            self.usage = chunk.usage
        if chunk.finish_reason:
            self.finish_reason = chunk.finish_reason
        if chunk.warning:
            self.warning = chunk.warning

    def to_message(self) -> ChatMessage:
        tool_calls = None
        # Streaming clients may have received partial tool-call deltas before
        # generation hit its token limit. Never expose those as executable
        # non-streaming calls unless the engine confirmed protocol completion.
        if self._tool_calls and self.finish_reason == "tool_calls":
            tool_calls = [
                ToolCall(
                    id=entry["id"] or _new_id("call"),
                    function=ToolCallFunction(
                        name=entry["name"] or "", arguments=entry["arguments"] or "{}"
                    ),
                )
                for _, entry in sorted(self._tool_calls.items())
            ]
        return ChatMessage(
            role="assistant",
            content="".join(self.content_parts) or None,
            reasoning_content="".join(self.reasoning_parts) or None,
            audio=(
                self.audio_chunks[0]
                if len(self.audio_chunks) == 1
                else ({"chunks": self.audio_chunks} if self.audio_chunks else None)
            ),
            audio_transcript=self.audio_transcript,
            tool_calls=tool_calls,
        )


async def _chat_completions(req: ChatRequest, request: Request, response: Response):
    """OpenAI-compatible chat endpoint with optional ARC delta-context semantics."""
    engine = _get_engine(request)
    context_id = _correlation(request).get("context_id")
    if not context_id:
        return await _chat_completions_impl(req, request, response)

    owner_client_id = _required_client_id(request)
    lock = None
    acquired = False
    handed_off = False
    try:
        lock = engine.context_lock(context_id, owner_client_id)
        await lock.acquire()
        acquired = True
        prior_messages = engine.context_messages(context_id, owner_client_id)
        if not prior_messages and not req.messages:
            raise HTTPException(
                status_code=400,
                detail="A retained Runtime context needs at least one message before an empty continuation delta.",
            )
        combined = req.model_copy(update={"messages": [*prior_messages, *req.messages]})
        if has_native_multimodal_parts(combined.messages):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Retained Runtime contexts currently support text-only turns. "
                    "Use the stateless chat endpoint for multimodal requests."
                ),
            )
        if any(message.role in {"system", "assistant"} for message in req.messages):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Retained-context deltas may contain only new user/tool messages. "
                    "System instructions and assistant responses are already retained by "
                    "the Runtime; create a new context to change trusted instructions."
                ),
            )
        result = await _chat_completions_impl(
            combined, request, response,
            context_id=context_id, context_owner_id=owner_client_id,
        )
        if isinstance(result, StreamingResponse):
            original = result

            async def locked_stream():
                try:
                    async for chunk in original.body_iterator:
                        yield chunk
                finally:
                    if acquired and lock is not None and lock.locked():
                        lock.release()

            handed_off = True
            forwarded_headers = {
                key: value for key, value in original.headers.items()
                if key.lower() not in {"content-type", "content-length"}
            }
            return StreamingResponse(
                locked_stream(), status_code=original.status_code,
                media_type=original.media_type, headers=forwarded_headers,
                background=original.background,
            )
        return result
    except ContextStoreError as exc:
        raise _context_http_error(exc) from exc
    finally:
        if acquired and lock is not None and lock.locked() and not handed_off:
            lock.release()


async def _chat_completions_impl(
    req: ChatRequest,
    request: Request,
    response: Response,
    *,
    context_id: str | None = None,
    context_owner_id: str | None = None,
):
    engine = _get_engine(request)
    if not req.messages and context_id is None:
        raise HTTPException(
            status_code=400,
            detail="Stateless chat requests require at least one message.",
        )
    completion_id = _new_id("chatcmpl")
    created = int(time.time())
    request_id = _request_id(request)
    response.headers["X-ARC-Request-ID"] = request_id
    hub = _event_hub(request)
    _publish_request_event(hub, request, request_id, "request_accepted", stage="request", status="accepted", message="Chat request accepted")

    try:
        prepared = await engine.prepare_multimodal_request(req)
        fitted = engine.fit_chat_request(prepared)
        budget = engine.count_chat_context(fitted)
        if context_id is not None and context_owner_id is not None:
            # Reserve enough host-side message-state capacity for the bounded
            # assistant/tool-call response before starting expensive inference.
            engine.validate_context_messages(
                fitted.messages,
                reserve_bytes=int(budget["max_output_tokens"]) * 128,
            )
        _publish_request_event(hub, request, request_id, "context_budget_checked", stage="context", status="completed",
            message="Rendered prompt token budget checked",
            details={
                "prompt_tokens": budget["prompt_tokens"],
                "output_tokens": budget["max_output_tokens"],
                "context_window": budget["context_window"],
                "remaining_tokens": budget["remaining_tokens"],
                "fits": budget["fits"],
            },
        )
    except ContextLengthError as exc:
        _publish_request_event(hub, request, request_id, "context_overflow", stage="context", status="failed", message="Protected context and current turn exceed the available budget")
        _publish_request_event(hub, request, request_id, "request_failed", stage="request", status="failed", message="Chat request rejected by context limits")
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        _publish_request_event(hub, request, request_id, "request_failed", stage="request", status="failed", message="Chat request validation failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ContextStoreError as exc:
        _publish_request_event(hub, request, request_id, "request_failed", stage="context", status="failed", message="Retained context state capacity or ownership check failed")
        raise _context_http_error(exc) from exc
    except RuntimeError as exc:
        _publish_request_event(hub, request, request_id, "request_failed", stage="request", status="failed", message="Chat request could not be prepared")
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if fitted.stream:
        async def event_stream():
            sent_role = False
            acc = _Accumulator()
            context_committed = False
            _publish_request_event(hub, request, request_id, "request_started", stage="generation", status="running", message="Chat generation entered the serialized runtime queue")
            try:
                async for chunk in engine.generate_chat(
                    fitted, context_id=context_id, context_owner_id=context_owner_id
                ):
                    acc.add(chunk)
                    # Commit the assistant turn before sending the terminal chunk.
                    # If the stream is disconnected immediately after this chunk,
                    # retained messages and the completed KV state still agree.
                    if (
                        chunk.finish_reason is not None
                        and context_id is not None
                        and context_owner_id is not None
                        and not context_committed
                    ):
                        try:
                            engine.replace_context_messages(
                                context_id, context_owner_id,
                                [*fitted.messages, acc.to_message()],
                                prompt_tokens=int(budget["prompt_tokens"]),
                            )
                        except ContextStoreError as exc:
                            await engine.invalidate_context(context_id, context_owner_id)
                            _publish_request_event(
                                hub, request, request_id, "request_failed",
                                stage="context", status="failed",
                                message="Generated turn could not be committed to retained context state",
                            )
                            raise _context_http_error(exc) from exc
                        context_committed = True
                    delta = ChatCompletionChunkDelta()
                    if not sent_role:
                        delta.role = "assistant"
                        sent_role = True
                    if chunk.event:
                        if chunk.event.kind == "content" and chunk.event.text:
                            delta.content = chunk.event.text
                        elif chunk.event.kind == "reasoning" and chunk.event.text:
                            delta.reasoning_content = chunk.event.text
                    if chunk.audio is not None:
                        delta.audio = chunk.audio
                    if chunk.audio_transcript is not None:
                        delta.audio_transcript = chunk.audio_transcript
                    if chunk.tool_call:
                        tc = chunk.tool_call
                        delta.tool_calls = [
                            ToolCallDelta(
                                index=tc.index,
                                id=tc.id,
                                type="function" if tc.id or tc.name else None,
                                function=ToolCallFunctionDelta(
                                    name=tc.name, arguments=tc.arguments_fragment or None
                                ),
                            )
                        ]
                    out = ChatCompletionChunk(
                        id=completion_id,
                        created=created,
                        model=engine.model_name,
                        choices=[
                            ChatCompletionChunkChoice(
                                delta=delta,
                                finish_reason=chunk.finish_reason,
                                warning=chunk.warning,
                            )
                        ],
                        usage=chunk.usage,
                    )
                    yield f"data: {out.model_dump_json(exclude_none=True)}\n\n"
                if (
                    context_id is not None
                    and context_owner_id is not None
                    and not context_committed
                ):
                    raise RuntimeError(
                        "Retained-context generation ended without a terminal completion chunk"
                    )
                _publish_tool_call_incomplete(
                    hub, request, request_id, acc.warning, acc.finish_reason, acc.usage
                )
                _publish_request_event(hub, request, request_id, "request_completed", stage="generation", status="completed",
                    message="Chat generation completed", details=acc.usage,
                )
                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                _publish_request_event(hub, request, request_id, "request_cancelled", stage="generation", status="cancelled", message="Chat stream consumer disconnected or cancelled")
                raise
            except Exception:
                _publish_request_event(hub, request, request_id, "request_failed", stage="generation", status="failed", message="Chat generation failed")
                raise

        return StreamingResponse(
            event_stream(), media_type="text/event-stream",
            headers={"X-ARC-Request-ID": request_id},
        )

    acc = _Accumulator()
    _publish_request_event(hub, request, request_id, "request_started", stage="generation", status="running", message="Chat generation entered the serialized runtime queue")
    try:
        async for chunk in engine.generate_chat(
            fitted, context_id=context_id, context_owner_id=context_owner_id
        ):
            acc.add(chunk)
    except asyncio.CancelledError:
        _publish_request_event(hub, request, request_id, "request_cancelled", stage="generation", status="cancelled", message="Chat request cancelled")
        raise
    except Exception:
        _publish_request_event(hub, request, request_id, "request_failed", stage="generation", status="failed", message="Chat generation failed")
        raise

    message = acc.to_message()
    if context_id is not None and context_owner_id is not None:
        engine.replace_context_messages(
            context_id, context_owner_id, [*fitted.messages, message],
            prompt_tokens=int(budget["prompt_tokens"]),
        )
    _publish_tool_call_incomplete(
        hub, request, request_id, acc.warning, acc.finish_reason, acc.usage
    )
    _publish_request_event(hub, request, request_id, "request_completed", stage="generation", status="completed",
        message="Chat generation completed", details=acc.usage,
    )
    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=engine.model_name,
        choices=[
            ChatCompletionChoice(
                message=message,
                finish_reason=acc.finish_reason,
                warning=acc.warning,
            )
        ],
        usage=acc.usage,
    )


@app.post(version_string("/chat/completions"))
async def chat_completions(req: ChatRequest, request: Request, response: Response):
    return await _chat_completions(req, request, response)


@app.post(version_string("/completions"))
async def completions(req: CompletionRequest, request: Request, response: Response):
    engine = _get_engine(request)
    completion_id = _new_id("cmpl")
    created = int(time.time())
    request_id = _request_id(request)
    response.headers["X-ARC-Request-ID"] = request_id
    hub = _event_hub(request)
    _publish_request_event(hub, request, request_id, "request_accepted", stage="request", status="accepted", message="Completion request accepted")

    if not req.prompt.strip():
        payload = empty_completion_payload(completion_id, created, engine.model_name)
        _publish_request_event(hub, request, request_id, "request_completed", stage="generation", status="completed", message="Empty prompt returned an empty completion")
        if req.stream:
            async def empty_event_stream():
                yield f"data: {json.dumps(payload)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(
                empty_event_stream(), media_type="text/event-stream",
                headers={"X-ARC-Request-ID": request_id},
            )
        return payload

    try:
        req = engine.fit_completion_request(req)
        prompt_tokens = len(engine.tokenize(req.prompt, add_bos=True, special=True))
        output_tokens = int(req.max_output_tokens or engine.config.max_output_tokens)
        _publish_request_event(hub, request, request_id, "context_budget_checked", stage="context", status="completed",
            message="Completion prompt token budget checked",
            details={
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "context_window": int(engine.config.n_ctx),
            },
        )
    except ContextLengthError as exc:
        _publish_request_event(hub, request, request_id, "context_overflow", stage="context", status="failed", message="Completion prompt exceeds the available budget")
        _publish_request_event(hub, request, request_id, "request_failed", stage="request", status="failed", message="Completion request rejected by context limits")
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        _publish_request_event(hub, request, request_id, "request_failed", stage="request", status="failed", message="Completion request validation failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if req.stream:
        async def event_stream():
            _publish_request_event(hub, request, request_id, "request_started", stage="generation", status="running", message="Completion generation entered the serialized runtime queue")
            usage = {}
            try:
                async for chunk in engine.generate_completion(req):
                    if (
                        not chunk.event or chunk.event.kind != "content"
                    ) and not chunk.usage:
                        continue
                    if chunk.usage:
                        usage = chunk.usage
                    payload = {
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": engine.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "text": chunk.event.text if chunk.event else "",
                                "finish_reason": chunk.finish_reason,
                            }
                        ],
                    }
                    if chunk.usage:
                        payload["usage"] = chunk.usage
                    yield f"data: {json.dumps(payload)}\n\n"
                _publish_request_event(hub, request, request_id, "request_completed", stage="generation", status="completed", message="Completion generation completed", details=usage)
                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                _publish_request_event(hub, request, request_id, "request_cancelled", stage="generation", status="cancelled", message="Completion stream consumer disconnected or cancelled")
                raise
            except Exception:
                _publish_request_event(hub, request, request_id, "request_failed", stage="generation", status="failed", message="Completion generation failed")
                raise
        return StreamingResponse(
            event_stream(), media_type="text/event-stream",
            headers={"X-ARC-Request-ID": request_id},
        )

    text_parts: list[str] = []
    finish_reason = None
    usage: dict[str, int] = {}
    _publish_request_event(hub, request, request_id, "request_started", stage="generation", status="running", message="Completion generation entered the serialized runtime queue")
    try:
        async for chunk in engine.generate_completion(req):
            if chunk.event and chunk.event.kind == "content":
                text_parts.append(chunk.event.text)
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
            if chunk.usage:
                usage = chunk.usage
    except asyncio.CancelledError:
        _publish_request_event(hub, request, request_id, "request_cancelled", stage="generation", status="cancelled", message="Completion request cancelled")
        raise
    except Exception:
        _publish_request_event(hub, request, request_id, "request_failed", stage="generation", status="failed", message="Completion generation failed")
        raise
    _publish_request_event(hub, request, request_id, "request_completed", stage="generation", status="completed", message="Completion generation completed", details=usage)
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": engine.model_name,
        "choices": [
            {"index": 0, "text": "".join(text_parts), "finish_reason": finish_reason}
        ],
        "usage": usage,
    }


@app.post(version_string("/audio/transcriptions"))
async def audio_transcriptions(req: AudioTranscriptionRequest, request: Request):
    """Transcribe an audio file directly to editable text using local Moonshine STT."""
    engine = _get_engine(request)
    request_id = _request_id(request)
    event_hub = _event_hub(request)
    _publish_request_event(
        event_hub, request, request_id, "speech_transcription_started",
        stage="speech", status="running", message="Local audio transcription started",
        details={"language": req.language, "filename": req.filename},
    )
    try:
        try:
            audio_bytes = base64.b64decode(req.audio, validate=True)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail="Audio must be valid base64 data") from exc
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Audio payload is empty")
        if len(audio_bytes) > 20 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio payload exceeds the 20 MiB limit")

        from arc_v2_inference_runtime.engine.audio import decode_audio_bytes

        samples = await asyncio.to_thread(
            decode_audio_bytes,
            audio_bytes,
            ffmpeg_path=engine.audio_fallback.ffmpeg_path,
            sample_rate=16_000,
        )
        if req.architecture is None:
            transcript = await asyncio.to_thread(
                engine.audio_fallback.transcribe_pcm,
                samples,
                16_000,
                req.language,
            )
        else:
            transcript = await asyncio.to_thread(
                engine.audio_fallback.transcribe_pcm,
                samples,
                16_000,
                req.language,
                architecture=req.architecture,
            )
        language = req.language or engine.audio_fallback.default_language
    except HTTPException:
        raise
    except ValueError as exc:
        _publish_request_event(
            event_hub, request, request_id, "speech_transcription_failed",
            stage="speech", status="failed", message=str(exc)[:240],
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("Local audio transcription failed")
        _publish_request_event(
            event_hub, request, request_id, "speech_transcription_failed",
            stage="speech", status="failed", message=type(exc).__name__,
        )
        raise HTTPException(
            status_code=503, detail=f"Local audio transcription failed: {exc}"
        ) from exc

    _publish_request_event(
        event_hub, request, request_id, "speech_transcription_completed",
        stage="speech", status="completed", message="Audio transcription completed",
        details={
            "language": language,
            "characters": len(transcript),
            "duration_s": round(samples.size / 16_000, 2),
        },
    )
    return {
        "text": transcript,
        "language": language,
        "provider": "moonshine",
        "sample_rate": 16_000,
        "duration_s": round(samples.size / 16_000, 2),
    }


@app.post(version_string("/audio/speech"))
async def audio_speech(req: AudioSpeechRequest, request: Request):
    """Synthesize local speech to WAV, or stream JSONL audio chunks."""
    engine = _get_engine(request)
    request_id = _request_id(request)
    event_hub = _event_hub(request)
    _publish_request_event(
        event_hub, request, request_id, "speech_synthesis_started",
        stage="speech", status="running", message="Local TTS synthesis started",
        details={"stream": req.stream, "language": req.language, "voice": req.voice},
    )

    if req.stream:
        if req.response_format != "pcm":
            raise HTTPException(
                status_code=400,
                detail="Streaming TTS requires response_format='pcm'.",
            )
        speech_stream = engine.audio_tts.stream(
            req.input, language=req.language, voice=req.voice
        )

        def first_chunk_or_none():
            try:
                return next(speech_stream)
            except StopIteration:
                return None

        try:
            first = await asyncio.to_thread(first_chunk_or_none)
        except ValueError as exc:
            _publish_request_event(
                event_hub, request, request_id, "speech_synthesis_failed",
                stage="speech", status="failed", message=str(exc)[:240],
            )
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            log.exception("Local TTS stream initialization failed")
            _publish_request_event(
                event_hub, request, request_id, "speech_synthesis_failed",
                stage="speech", status="failed", message=type(exc).__name__,
            )
            raise HTTPException(status_code=503, detail=f"Local speech streaming failed: {exc}") from exc

        if first is None:
            raise HTTPException(status_code=503, detail="TTS provider returned no audio chunks")

        first_samples, sample_rate, provider, voice, first_text = first
        from arc_v2_inference_runtime.engine.audio_tts import encode_pcm16

        def encode_chunk(
            samples, chunk_rate: int, chunk_text: str, sequence: int,
            chunk_provider: str, chunk_voice: str,
        ) -> bytes:
            packet = {
                "type": "audio_chunk",
                "sequence": sequence,
                "sample_rate": chunk_rate,
                "provider": chunk_provider,
                "voice": chunk_voice,
                "text": chunk_text,
                "audio": base64.b64encode(encode_pcm16(samples)).decode("ascii"),
                "format": "pcm_s16le_mono",
            }
            return (json.dumps(packet, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

        def chunk_body():
            try:
                yield encode_chunk(first_samples, sample_rate, first_text, 0, provider, voice)
                sequence = 1
                for samples, chunk_rate, chunk_provider, chunk_voice, chunk_text in speech_stream:
                    if chunk_rate != sample_rate:
                        raise RuntimeError("TTS sample rate changed during one streamed response")
                    yield encode_chunk(samples, chunk_rate, chunk_text, sequence, chunk_provider, chunk_voice)
                    sequence += 1
                _publish_request_event(
                    event_hub, request, request_id, "speech_synthesis_completed",
                    stage="speech", status="completed", message="TTS audio stream completed",
                    details={"provider": provider, "voice": voice, "sample_rate": sample_rate,
                             "audio_chunks": sequence},
                )
            except Exception as exc:
                log.exception("Local TTS stream failed after response start")
                _publish_request_event(
                    event_hub, request, request_id, "speech_synthesis_failed",
                    stage="speech", status="failed", message=type(exc).__name__,
                )
                error_packet = {
                    "type": "error",
                    "error": type(exc).__name__,
                    "message": str(exc)[:500],
                }
                yield (json.dumps(error_packet, ensure_ascii=False) + "\n").encode("utf-8")
            finally:
                close_stream = getattr(speech_stream, "close", None)
                if callable(close_stream):
                    close_stream()

        return StreamingResponse(
            chunk_body(),
            media_type="application/x-ndjson",
            headers={
                "X-ARC-Request-ID": request_id,
                "X-ARC-Speech-Provider": provider,
                "X-ARC-Speech-Voice": voice,
                "X-ARC-Sample-Rate": str(sample_rate),
                "X-ARC-Audio-Format": "pcm_s16le_mono",
            },
        )

    if req.response_format != "wav":
        raise HTTPException(status_code=400, detail="Non-streaming TTS requires response_format='wav'.")
    try:
        samples, sample_rate, provider, voice = await asyncio.to_thread(
            engine.audio_tts.synthesize,
            req.input,
            language=req.language,
            voice=req.voice,
        )
        from arc_v2_inference_runtime.engine.audio_tts import encode_wav
        payload = encode_wav(samples, sample_rate)
    except ValueError as exc:
        _publish_request_event(
            event_hub, request, request_id, "speech_synthesis_failed",
            stage="speech", status="failed", message=str(exc)[:240],
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("Local TTS synthesis failed")
        _publish_request_event(
            event_hub, request, request_id, "speech_synthesis_failed",
            stage="speech", status="failed", message=type(exc).__name__,
        )
        raise HTTPException(status_code=503, detail=f"Local speech synthesis failed: {exc}") from exc

    _publish_request_event(
        event_hub, request, request_id, "speech_synthesis_completed",
        stage="speech", status="completed", message="Local TTS synthesis completed",
        details={"provider": provider, "voice": voice, "sample_rate": sample_rate,
                 "audio_bytes": len(payload)},
    )
    return Response(
        content=payload,
        media_type="audio/wav",
        headers={
            "X-ARC-Request-ID": request_id,
            "X-ARC-Speech-Provider": provider,
            "X-ARC-Speech-Voice": voice,
            "X-ARC-Sample-Rate": str(sample_rate),
        },
    )


@app.get(version_string("/runtime/audio/providers"))
async def runtime_audio_providers(request: Request):
    engine = _get_engine(request)
    return {
        "stt": engine.audio_fallback.status(),
        "tts": engine.audio_tts.status(),
    }


@app.post(version_string("/embeddings"))
async def embeddings(req: EmbeddingRequest, request: Request):
    engine = _get_engine(request)
    inputs = [req.input] if isinstance(req.input, str) else req.input
    try:
        vectors = await engine.embed(
            inputs, input_type=req.input_type, instruction=req.instruction
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return EmbeddingResponse(
        model=engine.embedding_model_name,
        data=[EmbeddingData(index=i, embedding=vec) for i, vec in enumerate(vectors)],
    )


@app.post(version_string("/tokenize"))
async def tokenize(req: TokenizeRequest, request: Request):
    engine = _get_engine(request)
    inputs = [req.input] if isinstance(req.input, str) else req.input
    data = []
    try:
        for index, value in enumerate(inputs):
            token_ids = engine.tokenize(value, add_bos=req.add_bos, special=req.special)
            item = {"index": index, "token_count": len(token_ids)}
            if req.include_tokens:
                item["tokens"] = token_ids
            data.append(item)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"object": "list", "model": engine.model_name, "data": data}


@app.post(version_string("/context/inspect"))
@app.post(version_string("/chat/context"), include_in_schema=False)
async def inspect_context(req: ChatRequest, request: Request):
    engine = _get_engine(request)
    try:
        prepared = await engine.prepare_multimodal_request(req)
        return {"model": engine.model_name, **engine.count_chat_context(prepared)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get(version_string("/runtime/content/processors"))
async def runtime_content_processors():
    return {
        "processors": available_content_processors(),
        "limits": {
            "max_file_bytes": 20 * 1024 * 1024,
            "max_extracted_characters": 1_000_000,
            "max_document_pages_or_slides": 100,
            "max_archive_members": 2048,
            "max_archive_uncompressed_bytes": 80 * 1024 * 1024,
            "max_csv_rows": 50000,
            "max_csv_columns": 256,
            "max_xlsx_sheets": 20,
            "max_xlsx_rows_per_sheet": 10000,
            "max_xlsx_columns_per_sheet": 256,
            "max_processing_seconds": 30,
        },
        "ocr": "Capability is reported when tesseract is installed; automatic OCR is not yet invoked by the content processor.",
    }


@app.post(
    version_string("/content/process"),
    response_model=ContentProcessResponse,
)
async def content_process(req: ContentProcessRequest, request: Request, response: Response):
    """Run deterministic normalization/deduplication/extractive processing.

    This endpoint does not perform semantic LLM compression or AST-based code
    rewriting; those remain client-side features.
    """
    request_id = _request_id(request)
    response.headers["X-ARC-Request-ID"] = request_id
    hub = _event_hub(request)
    started_at = time.perf_counter()
    _publish_request_event(hub, request, request_id, "request_accepted", stage="content", status="accepted", message="Content processing request accepted")
    _publish_request_event(hub, request, request_id, "file_processing_started", stage="extraction", status="running", message="Detecting and extracting supplied content")
    try:
        result = await asyncio.to_thread(process_content, req)
        result = result.model_copy(update={
            "processing_time_ms": (time.perf_counter() - started_at) * 1000.0
        })
        for warning in result.warnings:
            _publish_request_event(hub, request, request_id, "file_processing_warning", stage="extraction", status="warning", message=warning[:200])
        _publish_request_event(
            hub, request, request_id, "file_processing_completed", stage="content", status="completed",
            message="Content processing completed",
            details={
                "detected_type": result.detected_type,
                "processor": result.processor,
                "source_size_bytes": result.source_size_bytes,
                "processed_characters": result.processed_characters,
                "processing_time_ms": result.processing_time_ms,
                "partial": result.partial,
                "supported": result.supported,
            },
        )
        return result.model_dump()
    except ValueError as exc:
        _publish_request_event(hub, request, request_id, "request_failed", stage="content", status="failed", message="Content processing failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get(version_string("/runtime/capabilities"))
async def runtime_capabilities(request: Request):
    engine = _get_engine(request)
    return {
        "model": engine.model_name,
        "capabilities": engine.capabilities.model_dump(),
        "fallback_model": (
            str(engine.model.active_model_path)
            if engine.model.active_model_path != engine.config.model_path
            else None
        ),
        "moonshine_configured": engine.audio_fallback.configured,
        "audio_stt": engine.audio_fallback.status(),
        "audio_tts": engine.audio_tts.status(),
        "runtime_features": {
            "event_channel": True,
            "event_subscriber_limit": _event_hub(request).max_subscribers,
            "event_history_limit": _event_hub(request).history.maxlen,
            "event_subscriber_buffer": _event_hub(request).subscriber_buffer,
            "python_tool_code_validation": True,
            "context_snapshots": True,
            "context_delta_messages": True,
            "context_snapshot_storage": "bounded_process_ram",
            "content_asset_references": False,
        },
        "content_processors": available_content_processors(),
    }


@app.get(version_string("/runtime/status"))
async def runtime_status(request: Request):
    return _get_engine(request).runtime_status()


@app.get(version_string("/runtime/memory"))
async def runtime_memory(request: Request):
    return _get_engine(request).memory_status()


@app.post(version_string("/runtime/cache/clear"))
async def clear_runtime_cache(request: Request):
    engine = _get_engine(request)
    try:
        result = await engine.clear_kv_cache()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        **result,
        "scope": "global_all_contexts_and_snapshots",
        "allocated_vram_released": False,
        "contexts_preserved_for_reconstruction": result.get("contexts_preserved_for_reconstruction", 0),
    }


def _model_api_info(engine: Engine) -> ModelInfo:
    protocol = engine.protocol
    capabilities = engine.capabilities
    info = ModelInfo(
        id=engine.model_name,
        modalities={
            "input": capabilities.input_modalities,
            "output": capabilities.output_modalities,
        },
        native_modalities={
            "input": capabilities.native_input_modalities,
            "output": capabilities.output_modalities,
        },
        fallback_modalities={
            "input": capabilities.fallback_input_modalities,
            "output": [],
        },
        fallback_model=(
            str(engine.model.active_model_path)
            if engine.model.active_model_path != engine.config.model_path
            else None
        ),
    )
    if protocol:
        info.tool_protocol = str(protocol.tool_call_format)
        info.supports_tools = protocol.supports_tools
        info.supports_reasoning = protocol.supports_reasoning
    return info


@app.get(version_string("/models"))
async def models(request: Request):
    engine = _get_engine(request)
    return {"object": "list", "data": [_model_api_info(engine).model_dump()]}


@app.get(version_string("/model"))
async def model(request: Request):
    return _model_api_info(_get_engine(request))
