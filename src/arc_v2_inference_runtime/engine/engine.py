"""ARC inference engine.

The engine is intentionally thin:

    request -> model renderer -> llama.cpp -> protocol parser -> GenerationChunk

Model metadata, chat-template detection and native protocol selection belong to
``Model``.  The engine owns request orchestration, streaming, sampling,
cancellation and queueing.
"""

from __future__ import annotations

import asyncio
import gc
import inspect
import json
import logging
import math
import threading
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from llama_cpp import (
    LLAMA_POOLING_TYPE_CLS,
    LLAMA_POOLING_TYPE_LAST,
    LLAMA_POOLING_TYPE_MEAN,
    LLAMA_POOLING_TYPE_UNSPECIFIED,
    Llama,
)

try:
    from llama_cpp import LlamaGrammar
except ImportError:  # pragma: no cover
    LlamaGrammar = None  # type: ignore[assignment,misc]

from arc_v2_inference_runtime.engine.agentic_parsing import (
    AgenticStreamParser,
    ToolCallFragment,
)
from arc_v2_inference_runtime.engine.audio import MoonshineAudioFallback
from arc_v2_inference_runtime.engine.audio_tts import MoonshineTTSProvider
from arc_v2_inference_runtime.engine.chat_compat import (
    create_chat_completion_compatible,
)
from arc_v2_inference_runtime.engine.config import (
    EngineConfig,
    _auto_embedding_gpu_layers,
)
from arc_v2_inference_runtime.engine.context_manager import (
    ContextFit,
    fit_chat_context,
    validate_prompt_fits,
)
from arc_v2_inference_runtime.engine.context_store import (
    ContextStoreError,
    RuntimeContextStore,
)
from arc_v2_inference_runtime.engine.grammar import build_tool_call_grammar
from arc_v2_inference_runtime.engine.model import Model
from arc_v2_inference_runtime.engine.model_types import (
    ModelProtocol,
    ReasoningFormat,
    ToolCallFormat,
)
from arc_v2_inference_runtime.engine.multimodal import (
    count_audio_parts,
    count_image_parts,
    count_video_parts,
    has_native_multimodal_parts,
    messages_for_native_chat,
    prepare_messages,
)
from arc_v2_inference_runtime.engine.parsing import ParsedEvent, StreamParser
from arc_v2_inference_runtime.engine.queue import RequestQueue
from arc_v2_inference_runtime.types import (
    ChatRequest,
    CompletionRequest,
    NamedToolChoice,
)

logger = logging.getLogger(__name__)


class _EmbeddingLlama(Llama):
    """Llama wrapper that can parse special markers in embedding text inputs.

    llama-cpp-python's embedding helper calls `tokenize()` without a `special`
    argument. Qwen3 embedding inputs need the literal end-of-text marker parsed
    as a real token, so only the Qwen3-configured embedding instance enables it.
    """

    def __init__(
        self, *args: Any, parse_special_tokens: bool = False, **kwargs: Any
    ) -> None:
        self._arc_parse_special_tokens = parse_special_tokens
        super().__init__(*args, **kwargs)

    def tokenize(
        self, text: bytes, add_bos: bool = True, special: bool = False
    ) -> list[int]:
        return super().tokenize(
            text,
            add_bos=add_bos,
            special=special or self._arc_parse_special_tokens,
        )


_POOLING_TYPES = {
    "unspecified": LLAMA_POOLING_TYPE_UNSPECIFIED,
    "mean": LLAMA_POOLING_TYPE_MEAN,
    "cls": LLAMA_POOLING_TYPE_CLS,
    "last": LLAMA_POOLING_TYPE_LAST,
}


@dataclass(slots=True)
class GenerationChunk:
    """Normalized streaming unit exposed to the API layer."""

    event: ParsedEvent | None = None
    tool_call: ToolCallFragment | None = None
    finish_reason: str | None = None
    warning: str | None = None
    usage: dict[str, int] | None = None
    audio: dict[str, Any] | None = None
    audio_transcript: str | None = None


@dataclass(frozen=True, slots=True)
class _ChatGeneration:
    """All derived state needed for one chat generation."""

    prompt: str
    include_tools: bool
    force_tool_call: bool
    named_tool: str | None
    thinking_enabled: bool
    initial_mode: Literal["auto", "reasoning", "content"]
    stop: tuple[str, ...]
    sampling: dict[str, Any]
    max_output_tokens: int


class Engine:
    """Owns the loaded model and coordinates inference."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._model: Model | None = None
        self._queue = RequestQueue()
        self._contexts = RuntimeContextStore(
            snapshot_max_bytes=config.context_snapshot_max_bytes,
            idle_ttl_s=config.context_idle_ttl_s,
            messages_max_bytes=config.context_messages_max_bytes,
        )
        self._embedding_model: Llama | None = None
        self._embedding_model_name: str | None = None
        self._embedding_lock = asyncio.Lock()
        # Generation and cache-control operations use the same llama.cpp
        # context. The request queue serializes them; this lock protects native
        # context access while a generation iterator is active.
        self._model_access_lock = threading.RLock()
        self._audio_fallback = MoonshineAudioFallback(
            model_path=config.moonshine_model_path,
            model_arch=(
                config.moonshine_model_arch
                if config.moonshine_model_path is not None
                else config.audio_model_arch
            ),
            ffmpeg_path=config.ffmpeg_path,
            default_language=config.audio_language,
            allowed_languages=config.audio_languages,
            model_cache_path=config.audio_model_cache_path,
            auto_download=config.audio_auto_download,
        )
        self._audio_tts = MoonshineTTSProvider(default_language=config.audio_language)

        if config.debug_trace:
            logger.setLevel(logging.DEBUG)
            logging.getLogger("arc.services.runtime.engine.agentic_parsing").setLevel(
                logging.DEBUG
            )

        if config.grammar_constrained_tools and LlamaGrammar is None:
            logger.warning(
                "ARC_RUNTIME_GRAMMAR_CONSTRAINED_TOOLS is enabled, but this "
                "llama-cpp-python build does not export LlamaGrammar; "
                "continuing without grammar constraints."
            )

    # ------------------------------------------------------------------
    # Public model state
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        if self._model is None:
            return Path(self.config.model_path).name
        try:
            # GGUF metadata can be provided by wrapped string-like values.
            # Normalize to a built-in str for API responses.
            return str(self._model.info.name)
        except Exception:
            return str(Path(self.config.model_path).name)

    @property
    def protocol(self) -> ModelProtocol | None:
        if self._model is None or not self._model.loaded:
            return None
        return self._model.protocol

    @property
    def model(self) -> Model:
        if self._model is None or not self._model.loaded:
            raise RuntimeError("Model is not loaded")
        return self._model

    @property
    def capabilities(self):
        return self.model.capabilities

    @property
    def audio_fallback(self) -> MoonshineAudioFallback:
        return self._audio_fallback

    @property
    def audio_tts(self) -> MoonshineTTSProvider:
        return self._audio_tts

    @property
    def embedding_model_name(self) -> str:
        if self._embedding_model_name:
            return self._embedding_model_name
        if self.config.embedding_model_path is not None:
            return self.config.embedding_model_path.name
        if self.config.embedding_fallback_to_chat:
            active = (
                self._model.active_model_path
                if self._model is not None
                else self.config.model_path
            )
            return Path(active).name
        return "not-configured"

    def tokenize(
        self, text: str, *, add_bos: bool = False, special: bool = True
    ) -> list[int]:
        """Tokenize with the loaded generation model's own GGUF vocabulary."""
        # Tokenization reads the immutable model vocabulary and does not touch
        # the active KV sequence. Keep it outside the generation lock so an
        # HTTP utility request cannot block the event loop while a stream yields.
        return self.model.instance.tokenize(
            text.encode("utf-8"), add_bos=add_bos, special=special
        )

    def count_tokens(
        self, text: str, *, add_bos: bool = False, special: bool = True
    ) -> int:
        return len(self.tokenize(text, add_bos=add_bos, special=special))

    def _request_context_limit(self, requested: int | None) -> int:
        configured = int(self.config.n_ctx)
        if requested is None:
            return configured
        if requested > configured:
            raise ValueError(
                f"context_limit={requested} exceeds the server context capacity "
                f"of {configured} tokens."
            )
        if requested < 256:
            raise ValueError("context_limit must be at least 256 tokens")
        return requested

    def count_chat_context(self, req: ChatRequest) -> dict[str, Any]:
        """Count the full rendered native-template prompt without pruning it.

        Explicitly convert numeric settings to Python built-in ``int`` values.
        ARC configuration constants may implement integer-like behavior without
        being JSON-serializable by Starlette's standard JSON encoder.
        """
        context = self._prepare_chat(req)
        prompt_tokens = int(self._count_prompt_with_media(context.prompt, req.messages))
        output_tokens = int(context.max_output_tokens)
        safety_margin = int(self.config.context_safety_margin_tokens)
        context_window = self._request_context_limit(req.context_limit)
        fits = bool(prompt_tokens + output_tokens + safety_margin <= context_window)
        return {
            "prompt_tokens": prompt_tokens,
            "max_output_tokens": output_tokens,
            "output_budget_kind": "tool_call" if context.include_tools else "chat",
            "configured_tool_call_tokens": int(self.config.max_tool_call_tokens),
            "reasoning_effort": req.reasoning_effort,
            "reasoning_budget_tokens": self._reasoning_budget(req, context.initial_mode),
            "base_output_tokens": max(
                0,
                output_tokens - self._reasoning_budget(req, context.initial_mode),
            ),
            "safety_margin_tokens": safety_margin,
            "context_window": context_window,
            "remaining_tokens": max(
                0,
                context_window - prompt_tokens - output_tokens - safety_margin,
            ),
            "available_output_tokens": max(
                0,
                context_window - prompt_tokens - safety_margin,
            ),
            "fits": fits,
            "context_overflow": req.context_overflow,
            "dropped_turns": 0,
        }

    def fit_chat_request(self, req: ChatRequest) -> ChatRequest:
        """Return a request that fits, pruning only older complete turns."""
        output_tokens = self._prepare_chat(req).max_output_tokens
        media_reservations: dict[str, int] = {}

        def render_for_fit(messages: list) -> str:
            prompt = self._prepare_chat(
                req.model_copy(update={"messages": messages})
            ).prompt
            media_reservations[prompt] = self._media_token_reservation(messages)
            return prompt

        result: ContextFit = fit_chat_context(
            req.messages,
            render=render_for_fit,
            count_tokens=lambda prompt: (
                self.count_tokens(prompt, add_bos=True, special=True)
                + media_reservations.get(prompt, 0)
            ),
            context_window=self._request_context_limit(req.context_limit),
            output_tokens=output_tokens,
            safety_margin_tokens=self.config.context_safety_margin_tokens,
            overflow=req.context_overflow,
        )
        if result.dropped_turns:
            logger.info(
                "Context budget dropped %d oldest turn(s): prompt_tokens=%d output_tokens=%d context=%d",
                result.dropped_turns,
                result.prompt_tokens,
                result.output_tokens,
                result.context_window,
            )
        return req.model_copy(update={"messages": result.messages})

    def fit_completion_request(self, req: CompletionRequest):
        output_tokens = req.max_output_tokens or self.config.max_output_tokens

        prompt_token_ids = self.tokenize(
            req.prompt,
            add_bos=True,
            special=True,
        )
        prompt_tokens = len(prompt_token_ids)

        if prompt_tokens == 0:
            logger.warning(
                "completion_rejected: prompt produced zero tokens "
                "prompt_chars=%d model=%s",
                len(req.prompt),
                self.model_name,
            )
            raise ValueError(
                "Completion prompt produced zero tokens. "
                "A non-empty tokenized prompt is required."
            )

        validate_prompt_fits(
            prompt_tokens,
            context_window=self._request_context_limit(req.context_limit),
            output_tokens=output_tokens,
            safety_margin_tokens=self.config.context_safety_margin_tokens,
        )

        return req.model_copy(update={"max_output_tokens": output_tokens})

    @property
    def contexts(self) -> RuntimeContextStore:
        return self._contexts

    def context_lock(self, context_id: str, owner_client_id: str) -> asyncio.Lock:
        return self._contexts.context_lock(context_id, owner_client_id)

    def create_context(self, owner_client_id: str, messages: list | None = None) -> dict[str, Any]:
        return self._contexts.create(owner_client_id, messages)

    def context_messages(self, context_id: str, owner_client_id: str) -> list:
        return self._contexts.messages(context_id, owner_client_id)

    def validate_context_messages(
        self, messages: list, *, reserve_bytes: int = 0
    ) -> int:
        return self._contexts.validate_messages(messages, reserve_bytes=reserve_bytes)

    def replace_context_messages(
        self, context_id: str, owner_client_id: str, messages: list, *, prompt_tokens: int = 0
    ) -> dict[str, Any]:
        return self._contexts.replace_messages(
            context_id, owner_client_id, messages, prompt_tokens=prompt_tokens
        )

    def context_status(self, context_id: str, owner_client_id: str) -> dict[str, Any]:
        return self._contexts.status(context_id, owner_client_id)

    def _start_context_generation(
        self, context_id: str | None, owner_client_id: str | None
    ) -> None:
        with self._model_access_lock:
            if context_id is None:
                self._contexts.prepare_stateless(self.model)
                return
            if owner_client_id is None:
                raise ContextStoreError("X-ARC-Client-ID is required for retained contexts")
            self._contexts.activate(context_id, owner_client_id, self.model)

    def _finish_context_generation(
        self,
        context_id: str | None,
        owner_client_id: str | None,
        completed: bool,
    ) -> None:
        with self._model_access_lock:
            if context_id is None:
                self.model.clear_kv_cache()
                return
            if owner_client_id is None:
                self.model.clear_kv_cache()
                return
            if completed:
                self._contexts.finish_active(context_id, owner_client_id)
            else:
                self._contexts.abort_active(context_id, owner_client_id, self.model)

    async def _run_context_operation(self, operation):
        result: dict[str, Any] | None = None

        def _run(cancel_event: threading.Event) -> Iterator[dict[str, Any]]:
            if cancel_event.is_set():
                return
            with self._model_access_lock:
                yield operation()

        async for item in self._queue.submit(
            _run, timeout_s=self.config.generation_timeout_s
        ):
            result = item
        if result is None:
            raise RuntimeError("Context lifecycle operation did not execute")
        return result

    async def suspend_context(self, context_id: str, owner_client_id: str) -> dict[str, Any]:
        return await self._run_context_operation(
            lambda: self._contexts.suspend(context_id, owner_client_id, self.model)
        )

    async def resume_context(self, context_id: str, owner_client_id: str) -> dict[str, Any]:
        return await self._run_context_operation(
            lambda: self._contexts.resume(context_id, owner_client_id, self.model)
        )

    async def release_context(self, context_id: str, owner_client_id: str) -> dict[str, Any]:
        return await self._run_context_operation(
            lambda: self._contexts.release(context_id, owner_client_id, self.model)
        )

    async def invalidate_context(self, context_id: str, owner_client_id: str) -> None:
        """Discard an uncertain active/snapshotted state so the next turn rebuilds."""
        await self._run_context_operation(
            lambda: self._contexts.abort_active(context_id, owner_client_id, self.model)
            or {"invalidated": True}
        )

    async def clear_kv_cache(self) -> dict[str, Any]:
        """Globally clear live KV and all binary snapshots, retaining messages for rebuild."""

        def _clear(cancel_event: threading.Event) -> Iterator[dict[str, Any]]:
            if cancel_event.is_set():
                return
            with self._model_access_lock:
                yield self._contexts.clear_all(self.model)

        result: dict[str, Any] | None = None
        async for item in self._queue.submit(
            _clear, timeout_s=self.config.generation_timeout_s
        ):
            result = item
        if result is None:
            raise RuntimeError("KV-cache clear did not execute")
        return result

    def runtime_status(self) -> dict[str, Any]:
        loaded = self._model is not None and self._model.loaded
        return {
            "status": "ready" if loaded else "model_unloaded",
            "model": self.model_name,
            "model_loaded": loaded,
            "model_path": str(self._model.active_model_path)
            if loaded
            else str(self.config.model_path),
            "capabilities": self._model.capabilities.model_dump() if loaded else None,
            "context_window": int(self.config.n_ctx),
            "max_output_tokens": int(self.config.max_output_tokens),
            "max_tool_call_tokens": int(self.config.max_tool_call_tokens),
            "queue": self._queue.status(),
            "contexts": self._contexts.snapshot_status(),
            "audio_stt": self._audio_fallback.status(),
            "audio_tts": self._audio_tts.status(),
            "embedding_model": {
                "loaded": self._embedding_model is not None,
                "name": self.embedding_model_name,
            },
            "kv_cache": {
                "mode": "single_active_sequence_with_optional_retained_contexts",
                "active_sequence_tokens": int(self._model.instance.n_tokens)
                if loaded
                else 0,
                "type_k": str(self.config.kv_cache_type_k),
                "type_v": str(self.config.kv_cache_type_v),
                "allocated_buffer_released_on_clear": False,
            },
        }

    def memory_status(self) -> dict[str, Any]:
        import os
        import shutil
        import subprocess

        process_memory: dict[str, int] = {}
        status_path = Path("/proc/self/status")
        if status_path.exists():
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith(("VmRSS:", "VmSize:", "VmHWM:")):
                    key, value, *_ = line.split()
                    process_memory[key.rstrip(":")] = int(value) * 1024

        gpu_memory: list[dict[str, int]] = []
        if shutil.which("nvidia-smi"):
            try:
                output = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.total,memory.used,memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=3,
                    text=True,
                )
                for line in output.splitlines():
                    values = [int(part.strip()) for part in line.split(",")]
                    if len(values) == 3:
                        gpu_memory.append(
                            {
                                "total_mb": values[0],
                                "used_mb": values[1],
                                "free_mb": values[2],
                            }
                        )
            except (OSError, subprocess.SubprocessError, ValueError):
                logger.debug("Could not query NVIDIA memory", exc_info=True)

        loaded = self._model is not None and self._model.loaded
        model_file_bytes = 0
        active_model_path = (
            self._model.active_model_path if loaded else self.config.model_path
        )
        try:
            model_file_bytes = os.path.getsize(active_model_path)
        except OSError:
            pass
        return {
            "process": process_memory,
            "gpu": gpu_memory,
            "model_file_bytes": model_file_bytes,
            "model_loaded": loaded,
            "model_path": str(active_model_path),
            "embedding_model": {
                "loaded": self._embedding_model is not None,
                "name": self.embedding_model_name,
                "context_window_tokens": int(self.config.embedding_n_ctx),
            },
            "gpu_scope": "device-wide nvidia-smi totals; may include other processes",
            "context_window_tokens": int(self.config.n_ctx),
            "active_sequence_tokens": int(self._model.instance.n_tokens)
            if loaded
            else 0,
            "kv_cache_types": {
                "k": str(self.config.kv_cache_type_k),
                "v": str(self.config.kv_cache_type_v),
            },
            "note": "KV clear releases sequence contents for reuse; it does not deallocate the model context's KV buffer or return reserved VRAM to the operating system.",
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        if self._model is not None:
            raise RuntimeError("Engine is already started")

        model = Model(self.config)
        await model.load()

        self._model = model
        self._queue.start()

        logger.info(
            "Inference engine ready: model=%s protocol=%s",
            self.model_name,
            model.protocol.tool_call_format,
        )

    async def stop(self) -> None:
        await self._queue.stop()

        if self._model is not None:
            self._model.unload()
            self._model = None

        if self._embedding_model is not None:
            try:
                close = getattr(self._embedding_model, "close", None)
                if callable(close):
                    close()
                else:
                    stack = getattr(self._embedding_model, "_stack", None)
                    stack_close = getattr(stack, "close", None)
                    if callable(stack_close):
                        stack_close()
            except Exception:
                logger.debug("Embedding model close failed", exc_info=True)
        self._embedding_model = None
        self._embedding_model_name = None
        try:
            self._audio_fallback.close()
        except Exception:
            logger.debug("Moonshine transcriber close failed", exc_info=True)
        try:
            self._audio_tts.close()
        except Exception:
            logger.debug("Moonshine TTS close failed", exc_info=True)

    async def unload(self) -> None:
        """Compatibility alias for callers using the old engine lifecycle."""

        await self.stop()

    async def prepare_multimodal_request(self, req: ChatRequest) -> ChatRequest:
        """Resolve uploaded/inline media into the model's supported inputs.

        Native modalities are provided only by the active model/backend adapter.
        The pinned llama-cpp-python handler supplies native image processing;
        optional adapters may add native audio/video. Unsupported audio falls
        back to Moonshine CPU STT; unsupported video is sampled into timestamped
        image frames and its audio track is routed natively or transcribed.
        """
        has_parts = any(isinstance(message.content, list) for message in req.messages)
        if not has_parts:
            return req
        prepared = await asyncio.to_thread(
            prepare_messages,
            req.messages,
            config=self.config,
            supports_images=self.model.supports_images,
            supports_audio=self.model.supports_audio,
            supports_video=self.model.supports_video,
            audio_fallback=self._audio_fallback,
        )
        prepared = await asyncio.to_thread(self.model.prepare_native_messages, prepared)
        return req.model_copy(update={"messages": prepared})

    def _media_token_reservation(self, messages: list) -> int:
        return (
            count_image_parts(messages) * int(self.config.image_token_reservation)
            + count_audio_parts(messages) * int(self.config.audio_token_reservation)
            + count_video_parts(messages) * int(self.config.video_token_reservation)
        )

    def _count_prompt_with_media(self, prompt: str, messages: list) -> int:
        return self.count_tokens(
            prompt, add_bos=True, special=True
        ) + self._media_token_reservation(messages)

    # ------------------------------------------------------------------
    # Chat preparation
    # ------------------------------------------------------------------

    @staticmethod
    def _tool_choice_kind(req: ChatRequest) -> str | None:
        choice = req.tool_choice

        if choice is None:
            return "auto" if req.tools else None

        if isinstance(choice, NamedToolChoice):
            return "named"

        return choice

    @staticmethod
    def _named_tool(req: ChatRequest) -> str | None:
        if isinstance(req.tool_choice, NamedToolChoice):
            return req.tool_choice.function.name
        return None

    def _initial_parser_mode(
        self,
        prompt: str,
        protocol: ModelProtocol,
        reasoning_effort: str,
    ) -> Literal["auto", "reasoning", "content"]:
        """Determine only the parser's starting state.

        ``auto`` means the model/template's native behavior.  Explicit
        ``none`` always starts in content mode.  When a template has already
        opened a reasoning section in the rendered assistant prefix, the
        parser must enter that section because its opening token will not be
        present in the streamed completion.
        """

        if reasoning_effort == "none":
            return "content"

        if protocol.reasoning_format == ReasoningFormat.THINK_TAG:
            open_tag = protocol.think_open
            close_tag = protocol.think_close
            if open_tag and open_tag in prompt:
                if prompt.rfind(open_tag) > prompt.rfind(close_tag or ""):
                    return "reasoning"

        if protocol.reasoning_format == ReasoningFormat.HARMONY_CHANNEL:
            analysis_marker = "<|channel|>analysis<|message|>"
            if analysis_marker in prompt:
                if prompt.rfind(analysis_marker) > prompt.rfind("<|end|>"):
                    return "reasoning"

        return "auto"

    def _reasoning_budget(self, req: ChatRequest, initial_mode: str) -> int:
        """Resolve extra generation headroom for the requested reasoning effort.

        The allowance is added to the normal response/tool-call budget and is
        included in exact context inspection. It is a ceiling, not a promise
        that a model will spend every reserved token on reasoning.
        """
        if not self.model.protocol.supports_reasoning or req.reasoning_effort == "none":
            return 0
        if req.reasoning_effort == "low":
            return int(self.config.reasoning_budget_low)
        if req.reasoning_effort in {"medium", "on"}:
            return int(self.config.reasoning_budget_medium)
        if req.reasoning_effort == "high":
            return int(self.config.reasoning_budget_high)
        if req.reasoning_effort == "auto" and initial_mode == "reasoning":
            return int(self.config.reasoning_budget_medium)
        return 0

    def _thinking_enabled(
        self,
        req: ChatRequest,
        initial_mode: str,
    ) -> bool:
        """Resolve sampler mode without making template parsing the policy.

        Explicit request values are authoritative.  ``auto`` follows the
        model-native rendered state when the template opened reasoning.
        """

        if not self.model.protocol.supports_reasoning or req.reasoning_effort == "none":
            return False
        if req.reasoning_effort in {"low", "medium", "high", "on"}:
            return True
        return initial_mode == "reasoning"

    def _render_chat(
        self,
        req: ChatRequest,
        include_tools: bool,
    ) -> str:
        """Render through the model-owned native chat template.

        The renderer API is deliberately kept as the source of truth.  New
        renderers may accept template kwargs; older renderers need no special
        handling here.
        """

        renderer = self.model.renderer
        kwargs: dict[str, Any] = {
            "messages": req.messages,
            "tools": req.tools if include_tools else None,
            "add_generation_prompt": True,
        }

        # Some renderer revisions expose template_kwargs.  Use it when
        # available without making the Engine depend on a particular renderer
        # implementation.
        try:
            parameters = inspect.signature(renderer.render).parameters
        except (TypeError, ValueError):
            parameters = {}

        if "template_kwargs" in parameters:
            template_kwargs: dict[str, Any] = {}
            if req.reasoning_effort == "none":
                template_kwargs["enable_thinking"] = False
            elif req.reasoning_effort in {"low", "medium", "high", "on"}:
                template_kwargs["enable_thinking"] = True
            if req.reasoning_effort in {"low", "medium", "high"}:
                # Model templates may opt into a native effort variable. Older
                # templates simply ignore it and still receive enable_thinking.
                template_kwargs["reasoning_effort"] = req.reasoning_effort
            kwargs["template_kwargs"] = template_kwargs

        return renderer.render(**kwargs)

    def _chat_output_budget(
        self,
        req: ChatRequest,
        *,
        include_tools: bool,
        reasoning_budget: int = 0,
    ) -> int:
        """Choose the generation ceiling used by context fitting and sampling.

        Tool calls can carry large source-code or structured-data arguments.
        They therefore have an independent server default. A per-request
        ``max_tool_call_tokens`` value is authoritative; otherwise a larger
        prose budget may raise the server's tool-call default.
        """
        prose_budget = int(req.max_output_tokens or self.config.max_output_tokens)
        if not include_tools:
            return prose_budget + reasoning_budget
        if req.max_tool_call_tokens is not None:
            tool_budget = int(req.max_tool_call_tokens)
        else:
            tool_budget = max(prose_budget, int(self.config.max_tool_call_tokens))
        return tool_budget + reasoning_budget

    def _prepare_chat(self, req: ChatRequest) -> _ChatGeneration:
        protocol = self.model.protocol
        choice_kind = self._tool_choice_kind(req)
        named_tool = self._named_tool(req)

        include_tools = bool(req.tools) and choice_kind != "none"
        force_tool_call = include_tools and choice_kind in {"required", "named"}

        prompt = self._render_chat(req, include_tools)

        # Do not blindly append <tool_call>. Native templates may place the
        # assistant turn inside a reasoning channel or use a different prefix.
        # A natural-language forcing instruction is only a fallback for the
        # selection policy; the parser still receives the real force flag.
        if force_tool_call:
            if named_tool:
                prompt += f"\nUse the function {named_tool} now."
            else:
                prompt += "\nCall one of the available tools now."

        initial_mode = self._initial_parser_mode(
            prompt,
            protocol,
            req.reasoning_effort,
        )
        thinking_enabled = self._thinking_enabled(req, initial_mode)
        reasoning_budget = self._reasoning_budget(req, initial_mode)

        stops = list(
            dict.fromkeys(
                [
                    *self.config.stop_sequences,
                    *req.stop,
                ]
            )
        )

        sampling = self._sampling_kwargs(req, thinking_enabled)
        base_output_budget = self._chat_output_budget(req, include_tools=include_tools)
        output_budget = base_output_budget + reasoning_budget
        sampling["max_tokens"] = output_budget

        return _ChatGeneration(
            prompt=prompt,
            include_tools=include_tools,
            force_tool_call=force_tool_call,
            named_tool=named_tool,
            thinking_enabled=thinking_enabled,
            initial_mode=initial_mode,
            stop=tuple(stops),
            sampling=sampling,
            max_output_tokens=output_budget,
        )

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _sampling_kwargs(
        self,
        req: ChatRequest | CompletionRequest,
        thinking_enabled: bool,
    ) -> dict[str, Any]:
        if thinking_enabled:
            temperature = self.config.sampling_temperature_thinking
            top_p = self.config.sampling_top_p_thinking
            top_k = self.config.sampling_top_k_thinking
            min_p = self.config.sampling_min_p_thinking
        else:
            temperature = self.config.sampling_temperature
            top_p = self.config.sampling_top_p
            top_k = self.config.sampling_top_k
            min_p = self.config.sampling_min_p

        result: dict[str, Any] = {
            "stream": True,
            "temperature": (
                req.temperature if req.temperature is not None else temperature
            ),
            "top_p": req.top_p if req.top_p is not None else top_p,
            "top_k": req.top_k if req.top_k is not None else top_k,
            "min_p": req.min_p if req.min_p is not None else min_p,
            "repeat_penalty": self.config.sampling_repeat_penalty,
        }

        if req.max_output_tokens is not None:
            result["max_tokens"] = req.max_output_tokens

        return result

    # ------------------------------------------------------------------
    # Grammar
    # ------------------------------------------------------------------

    def _build_grammar(
        self,
        req: ChatRequest,
        context: _ChatGeneration,
    ) -> Any | None:
        if (
            not context.include_tools
            or not self.config.grammar_constrained_tools
            or LlamaGrammar is None
        ):
            return None

        protocol = self.model.protocol

        if protocol.tool_call_format not in {
            ToolCallFormat.QWEN_XML,
            ToolCallFormat.TAGGED_JSON,
        }:
            return None

        grammar_text = build_tool_call_grammar(
            protocol,
            req.tools,
            needs_reasoning_close=context.initial_mode == "reasoning",
            think_close=protocol.think_close or "</think>",
        )

        if not grammar_text:
            return None

        try:
            return LlamaGrammar.from_string(grammar_text, verbose=False)
        except Exception:
            logger.exception("Failed to compile tool-call grammar")
            return None

    # ------------------------------------------------------------------
    # Chat generation
    # ------------------------------------------------------------------

    async def generate_chat(
        self,
        req: ChatRequest,
        *,
        context_id: str | None = None,
        context_owner_id: str | None = None,
    ) -> AsyncIterator[GenerationChunk]:
        # The HTTP layer fits the rendered prompt before returning a response.
        # Context activation/snapshotting itself remains serialized in the
        # generation worker so it cannot race with another model operation.
        context = self._prepare_chat(req)
        if has_native_multimodal_parts(req.messages):
            async for chunk in self._generate_multimodal_chat(
                req, context, context_id=context_id, context_owner_id=context_owner_id
            ):
                yield chunk
            return

        prompt_token_ids = self.tokenize(context.prompt, add_bos=True, special=True)
        prompt_token_count = len(prompt_token_ids)

        protocol = self.model.protocol
        tool_schemas = {
            tool.function.name: (tool.function.parameters or {}).get("properties", {})
            for tool in req.tools
        }
        parser = AgenticStreamParser(
            protocol=protocol,
            tool_schemas=tool_schemas,
            force_tool_call=context.force_tool_call,
            initial_mode=context.initial_mode,
        )
        sampling = dict(context.sampling)
        grammar = self._build_grammar(req, context)
        if grammar is not None:
            sampling["grammar"] = grammar

        logger.debug(
            "Chat generation: tools=%s choice=%s named=%s reasoning=%s "
            "initial_mode=%s grammar=%s prompt_tokens=%d output_tokens=%d",
            context.include_tools,
            self._tool_choice_kind(req),
            context.named_tool,
            context.thinking_enabled,
            context.initial_mode,
            grammar is not None,
            prompt_token_count,
            context.max_output_tokens,
        )

        def _run(cancel_event: threading.Event) -> Iterator[GenerationChunk]:
            last_finish: str | None = None
            raw_parts: list[str] = []
            completed = False
            context_started = False
            try:
                self._start_context_generation(context_id, context_owner_id)
                context_started = True
                with self._model_access_lock:
                    for output in self.model.instance(
                        prompt_token_ids,  # llama.cpp accepts pre-tokenized prompts
                        stop=list(context.stop),
                        **sampling,
                    ):
                        if cancel_event.is_set():
                            return
                        choice = output["choices"][0]
                        text = choice.get("text", "")
                        finish = choice.get("finish_reason")
                        if text:
                            raw_parts.append(text)
                        if finish:
                            last_finish = finish
                        for event in parser.feed(text):
                            if isinstance(event, ToolCallFragment):
                                yield GenerationChunk(tool_call=event)
                            else:
                                yield GenerationChunk(event=event)
                        if parser.saw_tool_call:
                            break

                    for event in parser.finalize():
                        if isinstance(event, ToolCallFragment):
                            yield GenerationChunk(tool_call=event)
                        else:
                            yield GenerationChunk(event=event)

                    completion_tokens = len(
                        self.model.instance.tokenize(
                            "".join(raw_parts).encode("utf-8"),
                            add_bos=False,
                            special=True,
                        )
                    )

                    warning = None

                    if parser.incomplete_tool_call_mode:
                        warning = (
                            "tool_call_incomplete: parser stopped in "
                            f"{parser.incomplete_tool_call_mode!r}"
                        )

                        token_limit_hint = ""

                        if last_finish == "length":
                            token_limit_hint = (
                                f"; generation reached its output limit "
                                f"({completion_tokens}/{context.max_output_tokens} tokens). "
                                "Consider increasing ARC_RUNTIME_MAX_TOOL_CALL_TOKENS "
                                "or the request's max_tool_call_tokens for longer tool calls."
                            )

                        logger.warning(
                            "%s model=%s finish_reason=%s "
                            "completion_tokens=%d output_token_limit=%d "
                            "configured_max_tool_call_tokens=%d stop_sequences=%s%s",
                            warning,
                            self.model_name,
                            last_finish or "unknown",
                            completion_tokens,
                            context.max_output_tokens,
                            self.config.max_tool_call_tokens,
                            context.stop,
                            token_limit_hint,
                        )

                    usage = {
                        "prompt_tokens": int(prompt_token_count),
                        "completion_tokens": int(completion_tokens),
                        "total_tokens": int(prompt_token_count + completion_tokens),
                    }
                    final_finish = (
                        "length"
                        if parser.incomplete_tool_call_mode
                        else (
                            "tool_calls"
                            if parser.saw_tool_call
                            else (last_finish or "stop")
                        )
                    )
                    completed = True
                    yield GenerationChunk(
                        event=ParsedEvent(kind="content", text=""),
                        finish_reason=final_finish,
                        warning=warning,
                        usage=usage,
                    )
                    logger.debug("Raw generation: %s", "".join(raw_parts))
            except Exception:
                logger.exception("Chat generation failed")
                raise
            finally:
                if context_started:
                    try:
                        self._finish_context_generation(
                            context_id, context_owner_id, completed
                        )
                    except Exception:
                        logger.exception("Failed to finalize KV context after chat request")

        async for chunk in self._queue.submit(
            _run,
            timeout_s=self.config.generation_timeout_s,
        ):
            yield chunk

    async def _generate_multimodal_chat(
        self,
        req: ChatRequest,
        context: _ChatGeneration,
        *,
        context_id: str | None = None,
        context_owner_id: str | None = None,
    ) -> AsyncIterator[GenerationChunk]:
        """Generate chats containing media through the active native chat handler."""
        prompt_tokens = self._count_prompt_with_media(context.prompt, req.messages)
        chat_messages = messages_for_native_chat(req.messages)
        kwargs: dict[str, Any] = {
            "messages": chat_messages,
            "stream": True,
            "max_tokens": context.max_output_tokens,
            "temperature": context.sampling.get("temperature"),
            "top_p": context.sampling.get("top_p"),
            "top_k": context.sampling.get("top_k"),
            "min_p": context.sampling.get("min_p"),
            "repeat_penalty": context.sampling.get("repeat_penalty"),
            "stop": list(context.stop),
        }
        if context.include_tools:
            kwargs["tools"] = [tool.model_dump(exclude_none=True) for tool in req.tools]
            choice = req.tool_choice
            if isinstance(choice, NamedToolChoice):
                kwargs["tool_choice"] = choice.model_dump(exclude_none=True)
            elif choice is not None:
                kwargs["tool_choice"] = choice
        if req.response_format is not None:
            kwargs["response_format"] = req.response_format
        template_kwargs: dict[str, Any] = {}
        if req.reasoning_effort == "none":
            template_kwargs["enable_thinking"] = False
        elif req.reasoning_effort == "on":
            template_kwargs["enable_thinking"] = True

        logger.debug(
            "Multimodal chat generation: images=%d tools=%s prompt_estimate=%d",
            count_image_parts(req.messages),
            context.include_tools,
            prompt_tokens,
        )

        def _run(cancel_event: threading.Event) -> Iterator[GenerationChunk]:
            raw_for_count: list[str] = []
            structured_tool_calls = 0
            last_finish: str | None = None
            completed = False
            context_started = False
            protocol = self.model.protocol
            tool_schemas = {
                tool.function.name: (tool.function.parameters or {}).get(
                    "properties", {}
                )
                for tool in req.tools
            }
            parser = AgenticStreamParser(
                protocol=protocol,
                tool_schemas=tool_schemas,
                force_tool_call=context.force_tool_call,
                initial_mode=context.initial_mode,
            )
            try:
                self._start_context_generation(context_id, context_owner_id)
                context_started = True
                with self._model_access_lock:
                    stream = create_chat_completion_compatible(
                        self.model.instance, kwargs, template_kwargs
                    )
                    for output in stream:
                        if cancel_event.is_set():
                            return
                        choices = output.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        finish = choice.get("finish_reason")
                        if finish:
                            last_finish = str(finish)

                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            raw_for_count.append(content)
                            for event in parser.feed(content):
                                if isinstance(event, ToolCallFragment):
                                    yield GenerationChunk(tool_call=event)
                                else:
                                    yield GenerationChunk(event=event)

                        reasoning = delta.get("reasoning_content") or delta.get(
                            "reasoning"
                        )
                        if isinstance(reasoning, str) and reasoning:
                            raw_for_count.append(reasoning)
                            yield GenerationChunk(
                                event=ParsedEvent(kind="reasoning", text=reasoning)
                            )

                        audio_payload = delta.get("audio")
                        if isinstance(audio_payload, dict):
                            yield GenerationChunk(audio=audio_payload)
                        audio_transcript = delta.get("audio_transcript") or delta.get(
                            "transcript"
                        )
                        if isinstance(audio_transcript, str) and audio_transcript:
                            yield GenerationChunk(audio_transcript=audio_transcript)

                        for tool_call in delta.get("tool_calls") or []:
                            function = tool_call.get("function") or {}
                            arguments = function.get("arguments") or ""
                            if not isinstance(arguments, str):
                                arguments = json.dumps(arguments, ensure_ascii=False)
                            fragment = ToolCallFragment(
                                index=int(tool_call.get("index", 0)),
                                id=tool_call.get("id"),
                                name=function.get("name"),
                                arguments_fragment=arguments,
                            )
                            structured_tool_calls += 1
                            raw_for_count.append(arguments)
                            yield GenerationChunk(tool_call=fragment)

                    for event in parser.finalize():
                        if isinstance(event, ToolCallFragment):
                            yield GenerationChunk(tool_call=event)
                        else:
                            yield GenerationChunk(event=event)

                completion_text = "".join(raw_for_count)
                completion_tokens = (
                    len(
                        self.model.instance.tokenize(
                            completion_text.encode("utf-8"), add_bos=False, special=True
                        )
                    )
                    if completion_text
                    else 0
                )
                usage = {
                    "prompt_tokens": int(prompt_tokens),
                    "completion_tokens": int(completion_tokens),
                    "total_tokens": int(prompt_tokens + completion_tokens),
                }
                saw_tools = parser.saw_tool_call or structured_tool_calls > 0
                incomplete = parser.incomplete_tool_call_mode is not None
                final_reason = (
                    "length"
                    if incomplete
                    else "tool_calls"
                    if saw_tools and last_finish != "length"
                    else (last_finish or "stop")
                )
                warning = (
                    f"tool_call_incomplete: parser stopped in {parser.incomplete_tool_call_mode!r}"
                    if incomplete
                    else None
                )
                completed = True
                yield GenerationChunk(
                    event=ParsedEvent(kind="content", text=""),
                    finish_reason=final_reason,
                    warning=warning,
                    usage=usage,
                )
            except Exception:
                logger.exception("Native multimodal chat generation failed")
                raise
            finally:
                if context_started:
                    try:
                        self._finish_context_generation(
                            context_id, context_owner_id, completed
                        )
                    except Exception:
                        logger.exception(
                            "Failed to finalize KV context after multimodal request"
                        )

        async for chunk in self._queue.submit(
            _run, timeout_s=self.config.generation_timeout_s
        ):
            yield chunk

    # ------------------------------------------------------------------
    # Text completion
    # ------------------------------------------------------------------

    async def generate_completion(
        self,
        req: CompletionRequest,
    ) -> AsyncIterator[GenerationChunk]:
        prompt_token_ids = self.tokenize(req.prompt, add_bos=True, special=True)
        prompt_token_count = len(prompt_token_ids)
        sampling = self._sampling_kwargs(req, thinking_enabled=False)
        parser = StreamParser(think_open="<think>", think_close="</think>")

        def _run(cancel_event: threading.Event) -> Iterator[GenerationChunk]:
            last_finish: str | None = None
            raw_parts: list[str] = []
            context_started = False
            try:
                self._start_context_generation(None, None)
                context_started = True
                with self._model_access_lock:
                    for output in self.model.instance(
                        prompt_token_ids,
                        stop=list(
                            dict.fromkeys([*self.config.stop_sequences, *req.stop])
                        ),
                        **sampling,
                    ):
                        if cancel_event.is_set():
                            return
                        choice = output["choices"][0]
                        text = choice.get("text", "")
                        if text:
                            raw_parts.append(text)
                        finish = choice.get("finish_reason")
                        if finish:
                            last_finish = finish
                        for event in parser.feed(text):
                            yield GenerationChunk(event=event)

                    for event in parser.finalize():
                        yield GenerationChunk(event=event)

                    completion_tokens = len(
                        self.model.instance.tokenize(
                            "".join(raw_parts).encode("utf-8"),
                            add_bos=False,
                            special=True,
                        )
                    )
                    usage = {
                        "prompt_tokens": int(prompt_token_count),
                        "completion_tokens": int(completion_tokens),
                        "total_tokens": int(prompt_token_count + completion_tokens),
                    }
                    yield GenerationChunk(
                        finish_reason=last_finish or "stop", usage=usage
                    )
            finally:
                if context_started:
                    try:
                        self._finish_context_generation(None, None, False)
                    except Exception:
                        logger.exception(
                            "Failed to clear KV cache after completion request"
                        )

        async for chunk in self._queue.submit(
            _run,
            timeout_s=self.config.generation_timeout_s,
        ):
            yield chunk

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def embed(
        self,
        inputs: list[str],
        *,
        input_type: str = "raw",
        instruction: str | None = None,
    ) -> list[list[float]]:
        """Create one embedding per input, chunking long documents safely.

        Qwen3 embedding models use last-token pooling. Long documents are
        therefore embedded in independently bounded chunks and combined using
        a token-weighted mean. Queries and raw inputs remain strict so an
        accidentally oversized request is not silently reinterpreted.
        """
        if not inputs:
            return []
        model = await self._ensure_embedding_model()
        special = self.config.embedding_format == "qwen3"
        max_input_tokens = min(self.config.embedding_n_ctx, int(model.n_batch))
        if max_input_tokens < 2:
            raise RuntimeError("Embedding model n_batch must be at least 2 tokens")

        formatted_inputs = [
            self._format_embedding_input(
                text, input_type=input_type, instruction=instruction
            )
            for text in inputs
        ]
        per_input_chunks: list[list[tuple[str, int]]] = []
        for index, text in enumerate(formatted_inputs):
            chunks = self._split_embedding_text(
                model, text, max_tokens=max_input_tokens, special=special
            )
            if len(chunks) > 1 and input_type != "document":
                token_count = self._embedding_token_count(model, text, special=special)
                raise ValueError(
                    f"Embedding input {index} has {token_count} tokens, exceeding "
                    f"the safe embedding input limit of {max_input_tokens} tokens "
                    f"(n_ctx={self.config.embedding_n_ctx}, n_batch={model.n_batch}). "
                    "Use input_type='document' to enable automatic chunking."
                )
            per_input_chunks.append(chunks)

        def _run(cancel_event: threading.Event) -> Iterator[list[list[float]]]:
            if cancel_event.is_set():
                return
            try:
                vectors: list[list[float]] = []
                for input_index, chunks in enumerate(per_input_chunks):
                    if cancel_event.is_set():
                        return
                    weighted: list[float] | None = None
                    total_weight = 0
                    for chunk_text, token_weight in chunks:
                        if cancel_event.is_set():
                            return
                        result = model.create_embedding(chunk_text)
                        data = result.get("data") or []
                        if not data:
                            raise RuntimeError(
                                f"Embedding model returned no vector for input {input_index}"
                            )
                        chunk_vector = [float(value) for value in data[0]["embedding"]]
                        if weighted is None:
                            weighted = [0.0] * len(chunk_vector)
                        if len(chunk_vector) != len(weighted):
                            raise RuntimeError(
                                "Embedding model returned inconsistent vector dimensions"
                            )
                        weight = max(1, int(token_weight))
                        for dim, value in enumerate(chunk_vector):
                            weighted[dim] += value * weight
                        total_weight += weight
                    vector = [
                        value / max(1, total_weight) for value in (weighted or [])
                    ]
                    if self.config.embedding_normalize:
                        norm = math.sqrt(sum(value * value for value in vector))
                        if norm > 0.0:
                            vector = [value / norm for value in vector]
                    vectors.append(vector)
                yield vectors
            finally:
                # Embeddings use an independent llama.cpp context and follow
                # the same ephemeral sequence policy as chat/completion.
                try:
                    context = getattr(model, "_ctx", None)
                    clear_cache = getattr(context, "kv_cache_clear", None)
                    if callable(clear_cache):
                        clear_cache()
                    else:
                        remove_sequence = getattr(context, "kv_cache_seq_rm", None)
                        if callable(remove_sequence):
                            remove_sequence(-1, 0, -1)
                    model.reset()
                except Exception:
                    logger.exception("Failed to clear embedding KV cache")

        async for vectors in self._queue.submit(
            _run,
            timeout_s=self.config.generation_timeout_s,
        ):
            return vectors
        return []

    @staticmethod
    def _embedding_token_count(model: Llama, text: str, *, special: bool) -> int:
        return len(model.tokenize(text.encode("utf-8"), add_bos=True, special=special))

    @classmethod
    def _split_embedding_text(
        cls,
        model: Llama,
        text: str,
        *,
        max_tokens: int,
        special: bool,
    ) -> list[tuple[str, int]]:
        """Split text at whitespace boundaries without splitting UTF-8 tokens."""
        token_count = cls._embedding_token_count(model, text, special=special)
        if token_count <= max_tokens:
            return [(text, max(1, token_count))]

        import re

        pieces = re.split(r"(\s+)", text)
        chunks: list[tuple[str, int]] = []
        current = ""
        current_tokens = 1  # llama.cpp adds BOS when the input is evaluated.

        def count(value: str) -> int:
            return cls._embedding_token_count(model, value, special=special)

        def append_piece(piece: str) -> None:
            nonlocal current, current_tokens
            candidate = current + piece
            candidate_tokens = count(candidate)
            if candidate_tokens <= max_tokens:
                current = candidate
                current_tokens = candidate_tokens
                return
            if current:
                chunks.append((current, max(1, current_tokens)))
                current = ""
                current_tokens = 1
            # A single long unbroken token (e.g. minified code or a URL) can
            # itself exceed the batch limit. Split it on Unicode code-point
            # boundaries, using a binary search for the largest fitting slice.
            remainder = piece
            while remainder:
                low, high, best = 1, len(remainder), 0
                while low <= high:
                    middle = (low + high) // 2
                    if count(remainder[:middle]) <= max_tokens:
                        best = middle
                        low = middle + 1
                    else:
                        high = middle - 1
                if best == 0:
                    raise ValueError(
                        "A single character exceeds the embedding token limit"
                    )
                fragment = remainder[:best]
                fragment_tokens = count(fragment)
                if best == len(remainder):
                    current = fragment
                    current_tokens = fragment_tokens
                    remainder = ""
                else:
                    chunks.append((fragment, max(1, fragment_tokens)))
                    remainder = remainder[best:]

        for piece in pieces:
            if piece:
                append_piece(piece)
        if current:
            chunks.append((current, max(1, current_tokens)))
        if not chunks:
            # Keep empty inputs deterministic; the backend may still produce
            # a valid embedding from its BOS token.
            chunks.append((text, max(1, token_count)))
        return chunks

    def _format_embedding_input(
        self, text: str, *, input_type: str, instruction: str | None
    ) -> str:
        if input_type not in {"raw", "query", "document"}:
            raise ValueError("input_type must be 'raw', 'query', or 'document'")

        if self.config.embedding_format == "qwen3":
            if input_type == "query":
                task = (
                    instruction
                    or "Represent this sentence for searching relevant passages"
                ).strip()
                text = f"Instruct: {task}\nQuery: {text}"
            # Do not append the textual <|endoftext|> marker here. llama.cpp
            # already appends the model's EOS token; adding it manually causes
            # a duplicate-EOS warning and an unintended extra terminal token.
        elif input_type == "query" and instruction:
            text = f"{instruction.strip()}\n{text}"
        return text

    async def _ensure_embedding_model(self) -> Llama:
        async with self._embedding_lock:
            if self._embedding_model is not None:
                return self._embedding_model

            model_path = self.config.embedding_model_path
            if model_path is None:
                if not self.config.embedding_fallback_to_chat:
                    raise RuntimeError(
                        "No dedicated embedding model is configured. Set "
                        "ARC_RUNTIME_EMBEDDING_MODEL_PATH to an embedding GGUF "
                        "(recommended: Qwen3-Embedding-0.6B-Q8_0.gguf). To explicitly "
                        "allow loading a second copy of the chat model, set "
                        "ARC_RUNTIME_EMBEDDING_FALLBACK_TO_CHAT=true."
                    )
                model_path = self.model.active_model_path
                logger.warning(
                    "Explicit embedding fallback enabled: loading a second copy "
                    "of the chat model for embeddings (%s).",
                    model_path,
                )

            pooling = _POOLING_TYPES.get(
                self.config.embedding_pooling,
                LLAMA_POOLING_TYPE_UNSPECIFIED,
            )

            def _load(cancel_event: threading.Event) -> Iterator[Llama]:
                if cancel_event.is_set():
                    return
                yield self._construct_embedding_model(model_path, pooling)

            # Load via the same serialized worker as generation. This avoids
            # constructing a second GPU model while a chat decode is active.
            async for loaded_model in self._queue.submit(
                _load, timeout_s=self.config.generation_timeout_s
            ):
                self._embedding_model = loaded_model
                self._embedding_model_name = model_path.name
                logger.info(
                    "Embedding model loaded: model=%s pooling=%s n_ctx=%d n_batch=%d",
                    model_path.name,
                    self.config.embedding_pooling,
                    self.config.embedding_n_ctx,
                    self.config.embedding_n_batch,
                )
                return loaded_model
            raise RuntimeError("Embedding model load was cancelled before completion")

    def _construct_embedding_model(self, model_path: Path, pooling_type: int) -> Llama:
        if (
            self.config.embedding_format == "qwen3"
            and pooling_type != LLAMA_POOLING_TYPE_LAST
        ):
            raise RuntimeError(
                "Qwen3-Embedding requires ARC_RUNTIME_EMBEDDING_POOLING=last"
            )

        gpu_setting = self.config.embedding_n_gpu_layers.strip().lower()
        automatic_gpu_layers = gpu_setting == "auto"
        n_batch = min(self.config.embedding_n_batch, self.config.embedding_n_ctx)

        if automatic_gpu_layers:
            n_gpu_layers = _auto_embedding_gpu_layers(
                model_path,
                n_ctx=self.config.embedding_n_ctx,
                n_batch=n_batch,
                # Secondary models share VRAM with the already-loaded chat model.
                # Use a conservative share; constructor retries remain the final
                # authority because llama.cpp's actual buffers vary by backend.
                memory_budget_fraction=0.30,
            )
        else:
            try:
                n_gpu_layers = int(gpu_setting)
            except ValueError as exc:
                raise RuntimeError(
                    "ARC_RUNTIME_EMBEDDING_N_GPU_LAYERS must be 'auto' or an integer"
                ) from exc

        def construct(pooling: int, gpu_layers: int) -> Llama:
            llama_class = (
                _EmbeddingLlama if self.config.embedding_format == "qwen3" else Llama
            )
            extra: dict[str, Any] = (
                {"parse_special_tokens": True}
                if self.config.embedding_format == "qwen3"
                else {}
            )
            return llama_class(
                model_path=str(model_path),
                n_ctx=self.config.embedding_n_ctx,
                n_threads=self.config.n_threads,
                n_batch=n_batch,
                n_gpu_layers=gpu_layers,
                embedding=True,
                pooling_type=pooling,
                verbose=self.config.verbose,
                **extra,
            )

        def is_memory_allocation_error(exc: Exception) -> bool:
            message = f"{type(exc).__name__}: {exc}".lower()
            markers = (
                "cuda",
                "cublas",
                "out of memory",
                "not enough memory",
                "insufficient memory",
                "allocat",
                "buffer",
                # llama-cpp-python raises exactly this for the failure in the
                # reported logs: ValueError: Failed to create llama_context.
                "llama_context",
                "failed to create context",
            )
            return any(marker in message for marker in markers)

        def gpu_layer_attempts(initial: int) -> list[int]:
            if initial < 0:  # llama.cpp convention: offload all layers
                return [initial]
            # Step down in groups of four so a known-good value such as 12 is
            # actually tested (halving 28 would jump from 14 straight to 7).
            attempts: list[int] = []
            value = initial
            while value > 12:
                attempts.append(value)
                value -= 4
            if value > 0:
                attempts.append(value)
            if 8 not in attempts and initial > 8:
                attempts.append(8)
            if 4 not in attempts and initial > 4:
                attempts.append(4)
            attempts.append(0)
            # Preserve order while removing duplicates.
            return list(dict.fromkeys(attempts))

        attempts = (
            gpu_layer_attempts(n_gpu_layers) if automatic_gpu_layers else [n_gpu_layers]
        )
        last_error: Exception | None = None

        for index, gpu_layers in enumerate(attempts):
            try:
                logger.info(
                    "Initializing embedding model: path=%s pooling=%s "
                    "gpu_layers=%s attempt=%d/%d",
                    model_path.name,
                    pooling_type,
                    gpu_layers,
                    index + 1,
                    len(attempts),
                )
                return construct(pooling_type, gpu_layers)
            except Exception as exc:
                last_error = exc
                can_retry = (
                    automatic_gpu_layers
                    and gpu_layers != 0
                    and index + 1 < len(attempts)
                    and is_memory_allocation_error(exc)
                )
                if not can_retry:
                    logger.exception(
                        "Embedding model initialization failed: path=%s "
                        "pooling=%s gpu_layers=%s",
                        model_path,
                        pooling_type,
                        gpu_layers,
                    )
                    raise RuntimeError(
                        "Embedding model initialization failed with "
                        f"gpu_layers={gpu_layers}: {type(exc).__name__}: {exc}"
                    ) from exc

                next_layers = attempts[index + 1]
                logger.warning(
                    "Embedding model context/allocation failed at %d GPU layers; "
                    "retrying with %d layers. Error: %s: %s",
                    gpu_layers,
                    next_layers,
                    type(exc).__name__,
                    exc,
                )
                gc.collect()

        assert last_error is not None
        raise RuntimeError("Embedding model initialization failed") from last_error
