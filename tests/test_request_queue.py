from __future__ import annotations

import asyncio
import threading

import pytest

from arc_v2_inference_runtime.engine.queue import RequestQueue


@pytest.mark.asyncio
async def test_status_distinguishes_running_and_pending_jobs():
    queue = RequestQueue()
    queue.start()
    first_started = threading.Event()
    release_first = threading.Event()

    def first(cancel_event):
        first_started.set()
        yield "first-started"
        release_first.wait(timeout=3)
        yield "first-finished"

    def second(cancel_event):
        yield "second"

    async def drain(iterator):
        return [item async for item in iterator]

    first_task = asyncio.create_task(drain(queue.submit(first)))
    assert await asyncio.to_thread(first_started.wait, 1)
    await asyncio.sleep(0.01)
    assert queue.status()["active"] == 1
    assert queue.status()["pending"] == 0

    second_task = asyncio.create_task(drain(queue.submit(second)))
    await asyncio.sleep(0.02)
    status = queue.status()
    assert status["active"] == 1
    assert status["pending"] == 1
    assert len(status["pending_job_ids"]) == 1

    release_first.set()
    assert await first_task == ["first-started", "first-finished"]
    assert await second_task == ["second"]
    await queue.stop()
    assert queue.status()["active"] == 0
    assert queue.status()["pending"] == 0


@pytest.mark.asyncio
async def test_disconnected_consumer_keeps_active_job_tracked_until_worker_stops():
    queue = RequestQueue()
    queue.start()
    worker_started = threading.Event()
    release_worker = threading.Event()

    def worker(cancel_event):
        worker_started.set()
        yield "started"
        release_worker.wait(timeout=3)
        yield "finished"

    iterator = queue.submit(worker)
    first_item = await iterator.__anext__()
    assert first_item == "started"
    assert await asyncio.to_thread(worker_started.wait, 1)
    await iterator.aclose()

    # The HTTP consumer is gone, but the worker is still blocked until the
    # cooperative cancellation flag is observed after the current operation.
    assert queue.status()["active"] == 1
    release_worker.set()
    for _ in range(100):
        if queue.status()["active"] == 0:
            break
        await asyncio.sleep(0.01)
    assert queue.status()["active"] == 0
    await queue.stop()
