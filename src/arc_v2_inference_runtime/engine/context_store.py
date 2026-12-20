from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arc_v2_inference_runtime.types import ChatMessage

logger = logging.getLogger(__name__)


class ContextStoreError(RuntimeError):
    """Base error for Runtime inference-context lifecycle operations."""


class ContextNotFoundError(ContextStoreError):
    """The context does not exist or is not owned by the requesting client."""


class ContextCapacityError(ContextStoreError):
    """A safe context transition cannot be completed within configured limits."""


@dataclass(slots=True)
class _RuntimeContext:
    context_id: str
    owner_client_id: str
    messages: list[ChatMessage]
    status: str = "idle"
    snapshot: Any | None = None
    snapshot_bytes: int = 0
    fingerprint: str | None = None
    prompt_tokens: int = 0
    created_at: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)
    restore_note: str | None = None


class RuntimeContextStore:
    """Bounded, process-local inference context and KV snapshot registry.

    The registry keeps only the message representation required to render the
    current active prompt. It is not a conversation archive or durable memory.
    Durable history and source assets remain client-owned.
    """

    def __init__(
        self,
        *,
        snapshot_max_bytes: int = 2 * 1024**3,
        idle_ttl_s: int = 3600,
        messages_max_bytes: int = 16 * 1024**2,
        max_contexts: int = 64,
    ) -> None:
        if snapshot_max_bytes < 1:
            raise ValueError("snapshot_max_bytes must be positive")
        if idle_ttl_s < 60:
            raise ValueError("idle_ttl_s must be at least 60 seconds")
        if messages_max_bytes < 1024:
            raise ValueError("messages_max_bytes must be at least 1024 bytes")
        if max_contexts < 1:
            raise ValueError("max_contexts must be positive")

        self.snapshot_max_bytes = int(snapshot_max_bytes)
        self.idle_ttl_s = int(idle_ttl_s)
        self.messages_max_bytes = int(messages_max_bytes)
        self.max_contexts = int(max_contexts)
        self._contexts: dict[str, _RuntimeContext] = {}
        self._active_context_id: str | None = None
        self._snapshot_bytes = 0
        self._guard = threading.RLock()
        self._async_locks: dict[str, asyncio.Lock] = {}
        self._fingerprints: dict[tuple[str, int, int], str] = {}

    def context_lock(self, context_id: str, owner_client_id: str) -> asyncio.Lock:
        """Return the per-context async lock after checking ownership."""
        with self._guard:
            self._get_locked(context_id, owner_client_id)
            return self._async_locks.setdefault(context_id, asyncio.Lock())

    def _context_is_locked(self, context_id: str) -> bool:
        lock = self._async_locks.get(context_id)
        return lock.locked() if lock is not None else False

    @staticmethod
    def _validate_owner(owner_client_id: str) -> str:
        value = owner_client_id.strip()
        if (
            not value
            or len(value) > 128
            or not value.isascii()
            or not all(c.isalnum() or c in "-_.:" for c in value)
        ):
            raise ValueError("X-ARC-Client-ID is required and must be a valid opaque identifier")
        return value

    @staticmethod
    def _message_size(messages: list[ChatMessage]) -> int:
        payload = [message.model_dump(mode="json", exclude_none=True) for message in messages]
        return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    @staticmethod
    def _copy_messages(messages: list[ChatMessage]) -> list[ChatMessage]:
        return [message.model_copy(deep=True) for message in messages]

    def _get_locked(self, context_id: str, owner_client_id: str) -> _RuntimeContext:
        self._expire_locked()
        owner = self._validate_owner(owner_client_id)
        if (
            len(context_id) != 36
            or not context_id.startswith("ctx-")
            or any(char not in "0123456789abcdef" for char in context_id[4:])
        ):
            raise ContextNotFoundError("Inference context was not found")
        context = self._contexts.get(context_id)
        if context is None or context.owner_client_id != owner:
            # Do not reveal whether another client owns the supplied ID.
            raise ContextNotFoundError("Inference context was not found")
        context.last_access = time.time()
        return context

    def _discard_snapshot_locked(self, context: _RuntimeContext) -> None:
        if context.snapshot is not None:
            self._snapshot_bytes = max(0, self._snapshot_bytes - context.snapshot_bytes)
        context.snapshot = None
        context.snapshot_bytes = 0
        context.fingerprint = None

    def _remove_locked(self, context_id: str) -> None:
        context = self._contexts.pop(context_id, None)
        if context is not None:
            self._discard_snapshot_locked(context)
        self._async_locks.pop(context_id, None)
        if self._active_context_id == context_id:
            self._active_context_id = None

    def _expire_locked(self) -> None:
        now = time.time()
        expired = [
            context_id
            for context_id, context in self._contexts.items()
            if context_id != self._active_context_id
            and not self._context_is_locked(context_id)
            and now - context.last_access > self.idle_ttl_s
        ]
        for context_id in expired:
            self._remove_locked(context_id)

    def create(self, owner_client_id: str, messages: list[ChatMessage] | None = None) -> dict[str, Any]:
        owner = self._validate_owner(owner_client_id)
        normalized = self._copy_messages(messages or [])
        size = self._message_size(normalized)
        if size > self.messages_max_bytes:
            raise ContextCapacityError(
                f"Initial context messages exceed the {self.messages_max_bytes}-byte limit"
            )

        with self._guard:
            self._expire_locked()
            while len(self._contexts) >= self.max_contexts:
                candidates = [
                    item for item in self._contexts.values()
                    if item.context_id != self._active_context_id
                    and not self._context_is_locked(item.context_id)
                ]
                if not candidates:
                    raise ContextCapacityError("Runtime context registry is full")
                oldest = min(candidates, key=lambda item: item.last_access)
                self._remove_locked(oldest.context_id)

            context_id = f"ctx-{uuid.uuid4().hex}"
            context = _RuntimeContext(
                context_id=context_id,
                owner_client_id=owner,
                messages=normalized,
            )
            self._contexts[context_id] = context
            return self._status_locked(context)

    def messages(self, context_id: str, owner_client_id: str) -> list[ChatMessage]:
        with self._guard:
            context = self._get_locked(context_id, owner_client_id)
            return self._copy_messages(context.messages)

    def validate_messages(
        self, messages: list[ChatMessage], *, reserve_bytes: int = 0
    ) -> int:
        """Check prompt-state size before spending tokens on a new generation."""
        if reserve_bytes < 0:
            raise ValueError("reserve_bytes cannot be negative")
        size = self._message_size(messages)
        if size + reserve_bytes > self.messages_max_bytes:
            raise ContextCapacityError(
                "Retained context messages plus the reserved assistant output "
                f"exceed the {self.messages_max_bytes}-byte state limit"
            )
        return size

    def replace_messages(
        self,
        context_id: str,
        owner_client_id: str,
        messages: list[ChatMessage],
        *,
        prompt_tokens: int | None = None,
    ) -> dict[str, Any]:
        normalized = self._copy_messages(messages)
        size = self._message_size(normalized)
        if size > self.messages_max_bytes:
            raise ContextCapacityError(
                f"Active inference context exceeds the {self.messages_max_bytes}-byte message-state limit"
            )
        with self._guard:
            context = self._get_locked(context_id, owner_client_id)
            context.messages = normalized
            if prompt_tokens is not None:
                context.prompt_tokens = max(0, int(prompt_tokens))
            context.last_access = time.time()
            return self._status_locked(context)

    def status(self, context_id: str, owner_client_id: str) -> dict[str, Any]:
        with self._guard:
            context = self._get_locked(context_id, owner_client_id)
            return self._status_locked(context)

    def _status_locked(self, context: _RuntimeContext) -> dict[str, Any]:
        return {
            "context_id": context.context_id,
            "status": context.status,
            "active": self._active_context_id == context.context_id,
            "snapshot_available": context.snapshot is not None,
            "snapshot_bytes": context.snapshot_bytes,
            "snapshot_budget_bytes": self.snapshot_max_bytes,
            "snapshot_bytes_in_use": self._snapshot_bytes,
            "prompt_tokens": context.prompt_tokens,
            "message_count": len(context.messages),
            "message_state_bytes": self._message_size(context.messages),
            "created_at": context.created_at,
            "last_access": context.last_access,
            "restore_note": context.restore_note,
        }

    @staticmethod
    def _estimated_snapshot_size(model: Any) -> int | None:
        """Estimate native state plus compact Python metadata without allocating a snapshot."""
        try:
            import llama_cpp

            instance = model.instance
            native_context = instance._ctx.ctx
            size_function = getattr(llama_cpp, "llama_state_get_size", None)
            if size_function is None:
                return None
            native_bytes = int(size_function(native_context))
            scores = getattr(instance, "_scores", getattr(instance, "scores", None))
            input_ids = getattr(instance, "input_ids", None)
            score_bytes = 0
            if getattr(scores, "ndim", 0) == 2 and getattr(scores, "shape", (0,))[1:]:
                score_bytes = int(scores.shape[1]) * int(scores.dtype.itemsize)
            input_bytes = int(getattr(input_ids, "nbytes", 0) or 0)
            return native_bytes + score_bytes + input_bytes
        except (AttributeError, ImportError, TypeError, ValueError, OSError):
            # Keep fake/alternate Llama implementations usable; the actual
            # snapshot is still checked against the limit after save_state().
            return None

    @staticmethod
    def _snapshot_size(state: Any) -> int:
        total = int(getattr(state, "llama_state_size", 0) or 0)
        for attribute in ("scores", "input_ids"):
            value = getattr(state, attribute, None)
            nbytes = getattr(value, "nbytes", None)
            if isinstance(nbytes, int):
                total += nbytes
        return max(total, len(getattr(state, "llama_state", b"")))

    def _model_fingerprint(self, model: Any) -> str:
        path = Path(model.active_model_path)
        try:
            stat = path.stat()
            cache_key = (str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
        except OSError:
            cache_key = (str(path), 0, 0)
        cached = self._fingerprints.get(cache_key)
        if cached is not None:
            return cached

        header_hash = ""
        try:
            if cache_key[1] > 0:
                with path.open("rb") as handle:
                    first = handle.read(1024 * 1024)
                    handle.seek(max(0, cache_key[1] - 1024 * 1024))
                    last = handle.read(1024 * 1024)
                header_hash = hashlib.sha256(first + last).hexdigest()
        except OSError:
            pass

        info = model.info
        raw_metadata = info.raw_metadata or {}
        rope_metadata = {
            str(key): str(value)
            for key, value in raw_metadata.items()
            if "rope" in str(key).lower()
        }
        try:
            llama_version = importlib.metadata.version("llama-cpp-python")
        except importlib.metadata.PackageNotFoundError:
            llama_version = "unknown"

        config = model.config
        instance = model.instance
        tokenizer = getattr(instance, "tokenizer_", None)
        tokenizer_type = (
            f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
            if tokenizer is not None
            else "unknown"
        )
        vocab_digest = hashlib.sha256()
        vocab_tokens = raw_metadata.get("tokenizer.ggml.tokens")
        if isinstance(vocab_tokens, list):
            for token in vocab_tokens:
                encoded = str(token).encode("utf-8")
                vocab_digest.update(len(encoded).to_bytes(4, "big"))
                vocab_digest.update(encoded)
            tokenizer_vocab_sha256 = vocab_digest.hexdigest()
        else:
            tokenizer_vocab_sha256 = "unavailable"

        context_params = getattr(instance, "context_params", None)
        context_parameter_names = (
            "n_ctx",
            "n_batch",
            "n_ubatch",
            "rope_scaling_type",
            "rope_freq_base",
            "rope_freq_scale",
            "yarn_ext_factor",
            "yarn_attn_factor",
            "yarn_beta_fast",
            "yarn_beta_slow",
            "yarn_orig_ctx",
            "type_k",
            "type_v",
            "flash_attn_type",
            "offload_kqv",
            "swa_full",
        )
        effective_context = {
            name: str(getattr(context_params, name))
            for name in context_parameter_names
            if context_params is not None and hasattr(context_params, name)
        }
        adapters = [
            str(getattr(adapter, "name", type(adapter).__name__))
            for adapter in getattr(model, "_native_adapters", [])
        ]
        lora = {
            "path": str(getattr(instance, "lora_path", "") or ""),
            "base": str(getattr(instance, "lora_base", "") or ""),
            "scale": str(getattr(instance, "lora_scale", "") or ""),
        }
        fingerprint_data = {
            "model_path": cache_key[0],
            "model_size": cache_key[1],
            "model_mtime_ns": cache_key[2],
            "model_header_sha256": header_hash,
            "model_name": str(info.name),
            "architecture": str(info.architecture),
            "chat_template_sha256": hashlib.sha256(
                (info.chat_template or "").encode("utf-8")
            ).hexdigest(),
            "tokenizer_type": tokenizer_type,
            "tokenizer_vocab_sha256": tokenizer_vocab_sha256,
            "llama_cpp_python": llama_version,
            "n_ctx": int(config.n_ctx),
            "kv_cache_type_k": str(config.kv_cache_type_k),
            "kv_cache_type_v": str(config.kv_cache_type_v),
            "flash_attn": bool(config.flash_attn),
            "effective_context": effective_context,
            "rope_metadata": rope_metadata,
            "native_adapters": adapters,
            "lora": lora,
            "mmproj_path": str(config.mmproj_path or ""),
        }
        fingerprint = hashlib.sha256(
            json.dumps(fingerprint_data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self._fingerprints[cache_key] = fingerprint
        return fingerprint

    def _ensure_snapshot_capacity_locked(
        self,
        required_bytes: int,
        *,
        active_context_id: str,
        target_context_id: str | None,
    ) -> None:
        if required_bytes > self.snapshot_max_bytes:
            raise ContextCapacityError(
                f"Active context snapshot needs {required_bytes} bytes, exceeding "
                f"the configured {self.snapshot_max_bytes}-byte host-RAM budget; "
                "the live context was left unchanged"
            )
        candidates = sorted(
            (
                item for item in self._contexts.values()
                if item.snapshot is not None
                and item.context_id not in {active_context_id, target_context_id}
                and not self._context_is_locked(item.context_id)
            ),
            key=lambda item: item.last_access,
        )
        for candidate in candidates:
            if self._snapshot_bytes + required_bytes <= self.snapshot_max_bytes:
                break
            self._discard_snapshot_locked(candidate)
            candidate.status = "rebuild_required"
            candidate.restore_note = "Snapshot evicted by the bounded RAM snapshot LRU"

        if self._snapshot_bytes + required_bytes > self.snapshot_max_bytes and target_context_id:
            target = self._contexts.get(target_context_id)
            if target is not None and target.snapshot is not None:
                self._discard_snapshot_locked(target)
                target.status = "rebuild_required"
                target.restore_note = "Snapshot evicted to preserve the currently active context"

        if self._snapshot_bytes + required_bytes > self.snapshot_max_bytes:
            raise ContextCapacityError(
                "Not enough configured host-RAM snapshot budget to suspend the active context; "
                "the current context was left active and unchanged"
            )

    def _save_active_locked(
        self,
        model: Any,
        *,
        target_context_id: str | None,
    ) -> None:
        active_id = self._active_context_id
        if active_id is None:
            return
        active = self._contexts.get(active_id)
        if active is None:
            model.clear_kv_cache()
            self._active_context_id = None
            return

        # Check the native context's serialized size before llama-cpp-python
        # allocates a full state buffer. Evicting older snapshots is safe because
        # their retained messages allow deterministic prompt reconstruction.
        estimated_bytes = self._estimated_snapshot_size(model)
        if estimated_bytes is not None:
            self._ensure_snapshot_capacity_locked(
                estimated_bytes,
                active_context_id=active_id,
                target_context_id=target_context_id,
            )

        # Save first. Any failure must leave the live KV sequence untouched.
        try:
            state = model.instance.save_state()
        except Exception as exc:
            raise ContextCapacityError(
                "llama.cpp could not serialize the active context; its live sequence was retained"
            ) from exc
        # llama-cpp-python keeps a Python-side score matrix alongside the
        # native KV state. Restored contexts set _requires_eval=True, so the
        # next generation re-evaluates the final prompt token before sampling.
        # Preserve only the last score row; load_state() broadcasts this row
        # into its backing array and the mandatory re-evaluation refreshes it.
        # This avoids retaining an n_batch x vocabulary score copy per client.
        scores = getattr(state, "scores", None)
        if getattr(scores, "ndim", 0) == 2 and getattr(scores, "shape", (0,))[0] > 1:
            state.scores = scores[-1:, :].copy()
        state_bytes = self._snapshot_size(state)
        if state_bytes < 1:
            raise ContextCapacityError(
                "llama.cpp returned an empty context snapshot; active state was retained"
            )
        self._ensure_snapshot_capacity_locked(
            state_bytes,
            active_context_id=active_id,
            target_context_id=target_context_id,
        )
        fingerprint = self._model_fingerprint(model)
        # The live sequence is released only after save_state() and capacity
        # checks have succeeded. If clear fails, the original sequence remains
        # authoritative and no duplicate snapshot is registered.
        model.clear_kv_cache()
        active.snapshot = state
        active.snapshot_bytes = state_bytes
        active.fingerprint = fingerprint
        active.status = "suspended"
        active.restore_note = None
        self._snapshot_bytes += state_bytes
        self._active_context_id = None

    def activate(
        self,
        context_id: str,
        owner_client_id: str,
        model: Any,
    ) -> dict[str, Any]:
        with self._guard:
            self._expire_locked()
            target = self._get_locked(context_id, owner_client_id)
            if self._active_context_id == context_id:
                target.status = "active"
                return {
                    "restored": True,
                    "reused_live_sequence": True,
                    "reconstructed": False,
                    "context": self._status_locked(target),
                }

            self._save_active_locked(
                model,
                target_context_id=context_id,
            )

            restored = False
            restore_failed = False
            note = "No compatible RAM snapshot; the next full rendered prompt will rebuild the context"
            if target.snapshot is not None:
                expected_fingerprint = self._model_fingerprint(model)
                if target.fingerprint != expected_fingerprint:
                    self._discard_snapshot_locked(target)
                    target.status = "rebuild_required"
                    target.restore_note = "Snapshot compatibility fingerprint changed"
                    note = target.restore_note
                else:
                    try:
                        model.instance.load_state(target.snapshot)
                    except Exception:
                        logger.exception("Could not restore context snapshot %s", context_id)
                        self._discard_snapshot_locked(target)
                        target.status = "rebuild_required"
                        target.restore_note = "Snapshot restore failed; rebuilding from context messages"
                        note = target.restore_note
                        restore_failed = True
                    else:
                        self._discard_snapshot_locked(target)
                        restored = True
                        target.status = "active"
                        target.restore_note = None
                        note = "Restored compatible llama.cpp state from host RAM"

            if not restored:
                # Saving a previous active context already cleared the live
                # sequence. A failed load is the only branch that may have
                # partially modified the target sequence and needs another clear.
                if restore_failed:
                    model.clear_kv_cache()
                target.status = "rebuild_required"
                target.restore_note = note

            self._active_context_id = context_id
            target.last_access = time.time()
            return {
                "restored": restored,
                "reused_live_sequence": False,
                "reconstructed": not restored,
                "context": self._status_locked(target),
            }

    def prepare_stateless(self, model: Any) -> None:
        """Suspend the retained context before a legacy stateless request runs."""
        with self._guard:
            self._expire_locked()
            had_active = self._active_context_id is not None
            self._save_active_locked(model, target_context_id=None)
            # Stateless endpoints always start from a clean sequence. Saving
            # an active retained context already clears the sequence.
            if not had_active:
                model.clear_kv_cache()

    def finish_active(self, context_id: str, owner_client_id: str) -> None:
        with self._guard:
            context = self._get_locked(context_id, owner_client_id)
            if self._active_context_id != context_id:
                raise ContextStoreError("Inference context lost its active sequence during generation")
            context.status = "active"
            context.last_access = time.time()

    def abort_active(self, context_id: str, owner_client_id: str, model: Any) -> None:
        with self._guard:
            context = self._get_locked(context_id, owner_client_id)
            if self._active_context_id == context_id:
                model.clear_kv_cache()
                self._active_context_id = None
            self._discard_snapshot_locked(context)
            context.status = "rebuild_required"
            context.restore_note = "The last generation did not complete; the next request will rebuild from retained context messages"

    def suspend(
        self,
        context_id: str,
        owner_client_id: str,
        model: Any,
    ) -> dict[str, Any]:
        with self._guard:
            context = self._get_locked(context_id, owner_client_id)
            if self._active_context_id == context_id:
                self._save_active_locked(model, target_context_id=None)
            elif context.snapshot is None:
                context.status = "suspended"
                context.restore_note = "No live KV state existed; future use will rebuild from context messages"
            context.last_access = time.time()
            return self._status_locked(context)

    def resume(
        self,
        context_id: str,
        owner_client_id: str,
        model: Any,
    ) -> dict[str, Any]:
        return self.activate(context_id, owner_client_id, model)

    def release(self, context_id: str, owner_client_id: str, model: Any) -> dict[str, Any]:
        with self._guard:
            context = self._get_locked(context_id, owner_client_id)
            was_active = self._active_context_id == context_id
            if was_active:
                model.clear_kv_cache()
            self._remove_locked(context_id)
            return {
                "context_id": context_id,
                "released": True,
                "active_sequence_cleared": was_active,
                "snapshot_bytes_in_use": self._snapshot_bytes,
            }

    def clear_all(self, model: Any) -> dict[str, Any]:
        with self._guard:
            model.clear_kv_cache()
            self._active_context_id = None
            for context in self._contexts.values():
                self._discard_snapshot_locked(context)
                context.status = "rebuild_required"
                context.restore_note = "Global administrative KV clear invalidated all binary snapshots"
            return {
                "cleared": True,
                "contexts_preserved_for_reconstruction": len(self._contexts),
                "snapshot_bytes_in_use": self._snapshot_bytes,
            }

    def snapshot_status(self) -> dict[str, Any]:
        with self._guard:
            self._expire_locked()
            return {
                "context_count": len(self._contexts),
                "active_context_id": self._active_context_id,
                "snapshot_bytes_in_use": self._snapshot_bytes,
                "snapshot_max_bytes": self.snapshot_max_bytes,
                "idle_ttl_s": self.idle_ttl_s,
                "messages_max_bytes": self.messages_max_bytes,
                "max_contexts": self.max_contexts,
                "storage": "process_ram_only",
                "durable_conversation_archive": False,
            }
