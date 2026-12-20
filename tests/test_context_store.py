from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from arc_v2_inference_runtime.engine.context_store import (
    ContextCapacityError,
    ContextNotFoundError,
    RuntimeContextStore,
)
from arc_v2_inference_runtime.types import ChatMessage


class FakeLlama:
    def __init__(self) -> None:
        self.marker = "empty"
        self.fail_save = False
        self.fail_load = False
        self.save_calls = 0
        self.load_calls = 0

    def save_state(self):
        self.save_calls += 1
        if self.fail_save:
            raise RuntimeError("synthetic snapshot failure")
        return SimpleNamespace(
            # Mirrors llama-cpp-python's Python-side logits storage.
            scores=np.full((8, 4), 0.25, dtype=np.float32),
            input_ids=np.arange(8, dtype=np.int32),
            n_tokens=8,
            llama_state=self.marker.encode("utf-8") * 8,
            llama_state_size=64,
            seed=123,
        )

    def load_state(self, state) -> None:
        self.load_calls += 1
        if self.fail_load:
            raise RuntimeError("synthetic restore failure")
        self.marker = state.llama_state[:5].decode("utf-8")


class FakeModel:
    def __init__(self, path: Path) -> None:
        path.write_bytes(b"synthetic gguf model")
        self.active_model_path = path
        self.info = SimpleNamespace(
            name="fake-model",
            architecture="fake",
            raw_metadata={"fake.context_length": 4096},
            chat_template="{{ messages }}",
        )
        self.config = SimpleNamespace(
            n_ctx=4096,
            kv_cache_type_k="f16",
            kv_cache_type_v="f16",
            flash_attn=True,
            mmproj_path=None,
        )
        self._native_adapters = []
        self.instance = FakeLlama()
        self.clear_calls = 0

    def clear_kv_cache(self) -> None:
        self.clear_calls += 1
        self.instance.marker = "empty"


def _store(**kwargs) -> RuntimeContextStore:
    return RuntimeContextStore(
        snapshot_max_bytes=kwargs.get("snapshot_max_bytes", 1024 * 1024),
        idle_ttl_s=kwargs.get("idle_ttl_s", 3600),
        messages_max_bytes=kwargs.get("messages_max_bytes", 1024 * 1024),
        max_contexts=kwargs.get("max_contexts", 8),
    )


def test_switching_contexts_snapshots_and_restores_without_model_reload(tmp_path):
    store = _store()
    model = FakeModel(tmp_path / "model.gguf")
    context_a = store.create("desktop-a")["context_id"]
    context_b = store.create("desktop-b")["context_id"]

    store.activate(context_a, "desktop-a", model)
    model.instance.marker = "client-a"
    store.finish_active(context_a, "desktop-a")

    switched = store.activate(context_b, "desktop-b", model)
    assert switched["reconstructed"] is True
    assert model.instance.marker == "empty"
    assert model.clear_calls == 1
    assert store.status(context_a, "desktop-a")["snapshot_available"] is True

    model.instance.marker = "client-b"
    store.finish_active(context_b, "desktop-b")

    restored = store.activate(context_a, "desktop-a", model)
    assert restored["restored"] is True
    assert model.instance.marker == "clien"
    assert model.load_calls == 1
    assert model.clear_calls == 2


def test_snapshot_score_matrix_is_compacted_to_one_row(tmp_path):
    store = _store()
    model = FakeModel(tmp_path / "model.gguf")
    context_a = store.create("desktop")["context_id"]
    context_b = store.create("subagent")["context_id"]

    store.activate(context_a, "desktop", model)
    store.activate(context_b, "subagent", model)

    snapshot = store._contexts[context_a].snapshot
    assert snapshot.scores.shape == (1, 4)
    assert store.status(context_a, "desktop")["snapshot_bytes"] < 256


def test_failed_snapshot_does_not_clear_or_replace_active_context(tmp_path):
    store = _store()
    model = FakeModel(tmp_path / "model.gguf")
    context_a = store.create("desktop-a")["context_id"]
    context_b = store.create("desktop-b")["context_id"]

    store.activate(context_a, "desktop-a", model)
    model.instance.marker = "client-a"
    model.instance.fail_save = True

    with pytest.raises(ContextCapacityError, match="could not serialize"):
        store.activate(context_b, "desktop-b", model)

    assert model.clear_calls == 0
    assert model.instance.marker == "client-a"
    assert store.snapshot_status()["active_context_id"] == context_a
    assert store.status(context_a, "desktop-a")["status"] == "active"


def test_snapshot_budget_failure_keeps_live_context_intact(tmp_path):
    store = _store(snapshot_max_bytes=16)
    model = FakeModel(tmp_path / "model.gguf")
    context_a = store.create("desktop-a")["context_id"]
    context_b = store.create("desktop-b")["context_id"]

    store.activate(context_a, "desktop-a", model)
    model.instance.marker = "client-a"

    with pytest.raises(ContextCapacityError):
        store.activate(context_b, "desktop-b", model)

    assert model.clear_calls == 0
    assert model.instance.marker == "client-a"
    assert store.snapshot_status()["active_context_id"] == context_a


def test_releasing_inactive_client_does_not_clear_active_client(tmp_path):
    store = _store()
    model = FakeModel(tmp_path / "model.gguf")
    context_a = store.create("desktop-a")["context_id"]
    context_b = store.create("desktop-b")["context_id"]

    store.activate(context_a, "desktop-a", model)
    store.activate(context_b, "desktop-b", model)
    model.instance.marker = "client-b"

    before = model.clear_calls
    result = store.release(context_a, "desktop-a", model)

    assert result["released"] is True
    assert model.clear_calls == before
    assert model.instance.marker == "client-b"
    assert store.snapshot_status()["active_context_id"] == context_b


def test_incompatible_snapshot_falls_back_to_reconstruction(tmp_path):
    store = _store()
    model = FakeModel(tmp_path / "model.gguf")
    context_a = store.create("desktop-a")["context_id"]
    context_b = store.create("desktop-b")["context_id"]

    store.activate(context_a, "desktop-a", model)
    model.instance.marker = "client-a"
    store.activate(context_b, "desktop-b", model)

    # A different model path yields a different snapshot fingerprint.
    alternate_path = tmp_path / "alternate.gguf"
    alternate_path.write_bytes(b"different model")
    model.active_model_path = alternate_path

    restored = store.activate(context_a, "desktop-a", model)
    assert restored["restored"] is False
    assert restored["reconstructed"] is True
    assert restored["context"]["status"] == "rebuild_required"
    assert "fingerprint" in restored["context"]["restore_note"]


def test_context_ids_are_scoped_to_the_owner(tmp_path):
    store = _store()
    model = FakeModel(tmp_path / "model.gguf")
    context_id = store.create("desktop-a")["context_id"]

    with pytest.raises(ContextNotFoundError):
        store.status(context_id, "desktop-b")

    with pytest.raises(ContextNotFoundError):
        store.release(context_id, "desktop-b", model)


def test_message_state_is_bounded_and_copied(tmp_path):
    store = _store(messages_max_bytes=1024)
    context_id = store.create("desktop")["context_id"]
    message = ChatMessage(role="user", content="hello")
    store.replace_messages(context_id, "desktop", [message])

    returned = store.messages(context_id, "desktop")
    returned[0].content = "mutated outside the store"
    assert store.messages(context_id, "desktop")[0].content == "hello"

    with pytest.raises(ContextCapacityError):
        store.replace_messages(
            context_id,
            "desktop",
            [ChatMessage(role="user", content="x" * 2048)],
        )


def test_failed_restore_falls_back_to_retained_messages(tmp_path):
    store = _store()
    model = FakeModel(tmp_path / "model.gguf")
    context_a = store.create("desktop-a")["context_id"]
    context_b = store.create("desktop-b")["context_id"]

    store.activate(context_a, "desktop-a", model)
    model.instance.marker = "client-a"
    store.activate(context_b, "desktop-b", model)
    model.instance.marker = "client-b"
    model.instance.fail_load = True

    restored = store.activate(context_a, "desktop-a", model)

    assert restored["restored"] is False
    assert restored["reconstructed"] is True
    assert restored["context"]["snapshot_available"] is False
    assert "restore failed" in restored["context"]["restore_note"]
    assert store.snapshot_status()["active_context_id"] == context_a


def test_stateless_request_suspends_retained_context_without_losing_it(tmp_path):
    store = _store()
    model = FakeModel(tmp_path / "model.gguf")
    context_id = store.create("desktop")["context_id"]

    store.activate(context_id, "desktop", model)
    model.instance.marker = "client-a"
    store.prepare_stateless(model)

    assert store.snapshot_status()["active_context_id"] is None
    assert store.status(context_id, "desktop")["snapshot_available"] is True
    assert model.instance.marker == "empty"

    restored = store.activate(context_id, "desktop", model)
    assert restored["restored"] is True
    assert model.instance.marker == "clien"


def test_context_preflight_can_reserve_room_for_assistant_output():
    store = _store(messages_max_bytes=1024)
    messages = [ChatMessage(role="user", content="hello")]
    assert store.validate_messages(messages, reserve_bytes=512) > 0

    with pytest.raises(ContextCapacityError, match="reserved assistant output"):
        store.validate_messages(messages, reserve_bytes=1024)


def test_context_ttl_does_not_expire_a_locked_context():
    store = _store(idle_ttl_s=60)
    context_id = store.create("desktop")["context_id"]

    async def exercise_lock() -> None:
        lock = store.context_lock(context_id, "desktop")
        await lock.acquire()
        try:
            store._contexts[context_id].last_access = time.time() - 120
            store.snapshot_status()
            assert context_id in store._contexts
        finally:
            lock.release()

    asyncio.run(exercise_lock())

    store.snapshot_status()
    assert context_id not in store._contexts


def test_context_registry_does_not_evict_a_locked_context():
    store = _store(max_contexts=2)
    context_a = store.create("desktop-a")["context_id"]
    context_b = store.create("desktop-b")["context_id"]

    async def exercise_lock() -> None:
        lock = store.context_lock(context_a, "desktop-a")
        await lock.acquire()
        try:
            store._contexts[context_a].last_access = time.time() - 120
            store._contexts[context_b].last_access = time.time() - 1
            context_c = store.create("desktop-c")["context_id"]
            assert context_a in store._contexts
            assert context_b not in store._contexts
            assert context_c in store._contexts
        finally:
            lock.release()

    asyncio.run(exercise_lock())


def test_oversized_snapshot_does_not_evict_an_existing_target_snapshot(tmp_path):
    store = _store(snapshot_max_bytes=128)
    model = FakeModel(tmp_path / "model.gguf")
    context_a = store.create("desktop-a")["context_id"]
    context_b = store.create("desktop-b")["context_id"]

    target = store._contexts[context_b]
    target.snapshot = SimpleNamespace(
        scores=np.zeros((1, 4), dtype=np.float32),
        input_ids=np.arange(1, dtype=np.int32),
        llama_state=b"target",
        llama_state_size=6,
    )
    target.snapshot_bytes = 26
    target.status = "suspended"
    store._snapshot_bytes = 26

    with pytest.raises(ContextCapacityError, match="exceeding"):
        store._ensure_snapshot_capacity_locked(
            129,
            active_context_id=context_a,
            target_context_id=context_b,
        )

    assert target.snapshot is not None
    assert target.snapshot_bytes == 26
    assert store._snapshot_bytes == 26
