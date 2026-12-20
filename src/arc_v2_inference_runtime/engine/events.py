"""Bounded, request-correlated ARC runtime event channel.

Event consumers are isolated from inference: publishing uses bounded asyncio
queues with explicit drop accounting. Event data must contain summaries only.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class RuntimeEvent:
    event_id: str
    request_id: str
    sequence: int
    event_type: str
    timestamp: str
    stage: str
    status: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    client_id: str | None = None
    session_id: str | None = None
    context_id: str | None = None
    parent_request_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "event_id": self.event_id,
            "request_id": self.request_id,
            "sequence": self.sequence,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "stage": self.stage,
            "status": self.status,
            "message": self.message,
            "details": self.details,
        }
        for key in ("client_id", "session_id", "context_id", "parent_request_id"):
            value = getattr(self, key)
            if value is not None:
                payload[key] = value
        return payload


class RuntimeEventHub:
    """In-process bounded event broker. A hub instance belongs to one app."""

    def __init__(
        self, *, history_size: int = 512, subscriber_buffer: int = 64,
        max_subscribers: int = 64,
    ):
        if history_size < 1 or subscriber_buffer < 1 or max_subscribers < 1:
            raise ValueError("event buffer sizes and subscriber limit must be positive")
        self.history: deque[RuntimeEvent] = deque(maxlen=history_size)
        self.subscribers: dict[str, tuple[str, asyncio.Queue[RuntimeEvent | None]]] = {}
        self.subscriber_buffer = subscriber_buffer
        self.max_subscribers = max_subscribers
        self.sequences: OrderedDict[str, int] = OrderedDict()
        self.dropped: dict[str, int] = {}

    def publish(
        self, request_id: str, event_type: str, *, stage: str,
        status: str, message: str, details: dict[str, Any] | None = None,
        correlation: dict[str, str] | None = None,
    ) -> RuntimeEvent:
        sequence = self.sequences.get(request_id, 0) + 1
        self.sequences[request_id] = sequence
        self.sequences.move_to_end(request_id)
        while len(self.sequences) > self.history.maxlen * 4:
            self.sequences.popitem(last=False)
        event = RuntimeEvent(
            event_id=f"evt-{uuid.uuid4().hex}",
            request_id=request_id,
            sequence=sequence,
            event_type=event_type,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            stage=stage,
            status=status,
            message=message[:240],
            details=details or {},
            client_id=(correlation or {}).get("client_id"),
            session_id=(correlation or {}).get("session_id"),
            context_id=(correlation or {}).get("context_id"),
            parent_request_id=(correlation or {}).get("parent_request_id"),
        )
        self.history.append(event)
        for subscriber_id, (subscribed_request, queue) in list(self.subscribers.items()):
            if subscribed_request != request_id:
                continue
            if queue.full():
                critical_types = {
                    "request_accepted", "request_completed", "request_cancelled",
                    "request_failed", "context_overflow", "file_processing_completed",
                    "tool_code_validation_failed", "tool_code_validation_completed",
                    "tool_call_incomplete",
                    "context_suspend_completed",
                    "context_release_completed", "context_restore_completed",
                }
                buffered = queue._queue
                victim = next(
                    (index for index, item in enumerate(buffered) if item.event_type not in critical_types),
                    None,
                )
                if victim is None and event.event_type not in critical_types:
                    self.dropped[subscriber_id] = self.dropped.get(subscriber_id, 0) + 1
                    continue
                if victim is None:
                    victim = 0
                del buffered[victim]
                queue.task_done()
                self.dropped[subscriber_id] = self.dropped.get(subscriber_id, 0) + 1
            queue.put_nowait(event)
        return event

    def replay(self, request_id: str, after_sequence: int = 0) -> list[RuntimeEvent]:
        return [
            event for event in self.history
            if event.request_id == request_id and event.sequence > after_sequence
        ]

    def subscribe(self, request_id: str) -> tuple[str, asyncio.Queue[RuntimeEvent | None]]:
        if len(self.subscribers) >= self.max_subscribers:
            raise RuntimeError("Maximum ARC event subscriber count reached")
        subscriber_id = uuid.uuid4().hex
        queue: asyncio.Queue[RuntimeEvent | None] = asyncio.Queue(self.subscriber_buffer)
        self.subscribers[subscriber_id] = (request_id, queue)
        return subscriber_id, queue

    def unsubscribe(self, subscriber_id: str) -> None:
        self.subscribers.pop(subscriber_id, None)
        self.dropped.pop(subscriber_id, None)

    def snapshot(self) -> dict[str, int]:
        return {
            "history_events": len(self.history),
            "subscribers": len(self.subscribers),
            "subscriber_limit": self.max_subscribers,
            "dropped_events": sum(self.dropped.values()),
        }


def parse_last_event_id(value: str | None) -> tuple[str | None, int]:
    if not value:
        return None, 0
    request_id, separator, raw_sequence = value.rpartition(":")
    if not separator or not request_id:
        return None, 0
    try:
        sequence = int(raw_sequence)
    except ValueError:
        return None, 0
    return request_id, max(0, sequence)
