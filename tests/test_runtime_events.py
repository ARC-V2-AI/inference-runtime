from __future__ import annotations

import unittest

from arc_v2_inference_runtime.engine.events import RuntimeEventHub, parse_last_event_id


class RuntimeEventHubTests(unittest.TestCase):
    def test_per_request_sequence_and_replay(self):
        hub = RuntimeEventHub(history_size=10, subscriber_buffer=2)
        first = hub.publish("req-a", "request_accepted", stage="queue", status="started", message="Accepted")
        second = hub.publish("req-a", "request_started", stage="inference", status="running", message="Started")
        other = hub.publish("req-b", "request_accepted", stage="queue", status="started", message="Accepted")
        self.assertEqual((first.sequence, second.sequence, other.sequence), (1, 2, 1))
        self.assertEqual([e.sequence for e in hub.replay("req-a", 1)], [2])

    def test_slow_subscriber_is_bounded_and_counted(self):
        hub = RuntimeEventHub(history_size=10, subscriber_buffer=1)
        subscriber, queue = hub.subscribe("req")
        hub.publish("req", "one", stage="x", status="running", message="one")
        hub.publish("req", "two", stage="x", status="running", message="two")
        self.assertEqual(queue.qsize(), 1)
        self.assertEqual(hub.dropped[subscriber], 1)
        hub.unsubscribe(subscriber)

    def test_terminal_events_displace_progress_events(self):
        hub = RuntimeEventHub(history_size=10, subscriber_buffer=1)
        subscriber, queue = hub.subscribe("req")
        hub.publish(
            "req", "compaction_stage", stage="compaction",
            status="running", message="Working",
        )
        hub.publish(
            "req", "request_completed", stage="request",
            status="completed", message="Done",
            correlation={"client_id": "client-a", "session_id": "session-b"},
        )
        event = queue.get_nowait()
        self.assertEqual(event.event_type, "request_completed")
        self.assertEqual(event.client_id, "client-a")
        self.assertEqual(event.session_id, "session-b")
        self.assertEqual(hub.dropped[subscriber], 1)
        hub.unsubscribe(subscriber)

    def test_incomplete_tool_call_is_a_critical_event(self):
        hub = RuntimeEventHub(history_size=10, subscriber_buffer=1)
        subscriber, queue = hub.subscribe("req")
        hub.publish(
            "req", "progress", stage="generation",
            status="running", message="Generating",
        )
        hub.publish(
            "req", "tool_call_incomplete", stage="tool_call",
            status="failed", message="tool_call_incomplete: xml_param_value",
        )
        event = queue.get_nowait()
        self.assertEqual(event.event_type, "tool_call_incomplete")
        self.assertEqual(event.status, "failed")
        self.assertIn("xml_param_value", event.message)
        self.assertEqual(hub.dropped[subscriber], 1)
        hub.unsubscribe(subscriber)

    def test_last_event_id_parsing(self):
        self.assertEqual(parse_last_event_id("req-1:42"), ("req-1", 42))
        self.assertEqual(parse_last_event_id("invalid"), (None, 0))


if __name__ == "__main__":
    unittest.main()
