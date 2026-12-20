from __future__ import annotations

import unittest
from typing import Any

from arc_v2_inference_runtime.engine.chat_compat import (
    create_chat_completion_compatible,
)


class FakeLlama:
    def __init__(self) -> None:
        self.handler_calls: list[dict[str, Any]] = []
        self.public_calls: list[dict[str, Any]] = []
        self.chat_handler = self._handler

    def _handler(
        self, *, llama: Any, messages: list[dict], stream: bool, **kwargs: Any
    ):
        self.handler_calls.append({"messages": messages, "stream": stream, **kwargs})
        return iter([{"choices": [{"delta": {"content": "ok"}}]}])

    def create_chat_completion(self, *, messages: list[dict], stream: bool = False):
        self.public_calls.append({"messages": messages, "stream": stream})
        return iter([{"choices": [{"delta": {"content": "public"}}]}])


class ChatCompletionCompatibilityTests(unittest.TestCase):
    def test_template_kwargs_go_to_native_handler_not_public_method(self):
        llama = FakeLlama()
        messages = [{"role": "user", "content": "describe"}]

        result = create_chat_completion_compatible(
            llama,
            {"messages": messages, "stream": True},
            {"enable_thinking": False},
        )

        self.assertEqual(next(result)["choices"][0]["delta"]["content"], "ok")
        self.assertEqual(len(llama.handler_calls), 1)
        self.assertFalse(llama.handler_calls[0]["enable_thinking"])
        self.assertEqual(llama.public_calls, [])

    def test_handler_without_extra_kwargs_does_not_crash(self):
        class NarrowHandlerLlama:
            def __init__(self) -> None:
                self.chat_handler = self._handler

            def _handler(self, *, llama: Any, messages: list[dict], stream: bool):
                return iter([{"choices": [{"delta": {"content": "narrow"}}]}])

            def create_chat_completion(
                self, *, messages: list[dict], stream: bool = False
            ):
                raise AssertionError(
                    "public method should not be used when handler exists"
                )

        llama = NarrowHandlerLlama()
        result = create_chat_completion_compatible(
            llama, {"messages": [], "stream": True}, {"enable_thinking": False}
        )
        self.assertEqual(next(result)["choices"][0]["delta"]["content"], "narrow")

    def test_without_template_kwargs_uses_public_api(self):
        llama = FakeLlama()
        result = create_chat_completion_compatible(
            llama, {"messages": [], "stream": False}
        )
        self.assertEqual(next(result)["choices"][0]["delta"]["content"], "public")
        self.assertEqual(len(llama.public_calls), 1)
        self.assertEqual(llama.handler_calls, [])

    def test_template_kwargs_are_never_sent_to_public_method_when_no_handler(self):
        class NoHandlerLlama(FakeLlama):
            def __init__(self) -> None:
                super().__init__()
                self.chat_handler = None

        llama = NoHandlerLlama()
        result = create_chat_completion_compatible(
            llama, {"messages": [], "stream": False}, {"enable_thinking": False}
        )
        self.assertEqual(next(result)["choices"][0]["delta"]["content"], "public")


if __name__ == "__main__":
    unittest.main()


class EmptyCompletionPayloadTests(unittest.TestCase):
    def test_empty_completion_payload_is_successful_noop(self):
        from arc_v2_inference_runtime.api_compat import empty_completion_payload

        payload = empty_completion_payload("cmpl-test", 123, "test-model")
        self.assertEqual(payload["object"], "text_completion")
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(
            payload["choices"], [{"index": 0, "text": "", "finish_reason": "stop"}]
        )
        self.assertEqual(payload["usage"]["total_tokens"], 0)



class ReasoningEffortRequestTests(unittest.TestCase):
    def test_chat_request_accepts_reasoning_effort_levels(self):
        from arc_v2_inference_runtime.types import ChatRequest

        for effort in ("auto", "none", "low", "medium", "high", "on"):
            request = ChatRequest(
                messages=[{"role": "user", "content": "Think about this."}],
                reasoning_effort=effort,
            )
            self.assertEqual(request.reasoning_effort, effort)

    def test_chat_request_rejects_unknown_reasoning_effort(self):
        from pydantic import ValidationError
        from arc_v2_inference_runtime.types import ChatRequest

        with self.assertRaises(ValidationError):
            ChatRequest(
                messages=[{"role": "user", "content": "Think about this."}],
                reasoning_effort="extreme",
            )

    def test_reasoning_budget_levels_are_resolved_and_model_aware(self):
        from types import SimpleNamespace
        from arc_v2_inference_runtime.engine.engine import Engine
        from arc_v2_inference_runtime.types import ChatRequest

        engine = Engine.__new__(Engine)
        engine.config = SimpleNamespace(
            reasoning_budget_low=256,
            reasoning_budget_medium=768,
            reasoning_budget_high=1536,
        )
        engine.model = SimpleNamespace(
            protocol=SimpleNamespace(supports_reasoning=True)
        )
        for effort, expected in (
            ("none", 0), ("low", 256), ("medium", 768),
            ("on", 768), ("high", 1536), ("auto", 768),
        ):
            request = ChatRequest(
                messages=[{"role": "user", "content": "Think."}],
                reasoning_effort=effort,
            )
            initial_mode = "reasoning" if effort == "auto" else "auto"
            self.assertEqual(engine._reasoning_budget(request, initial_mode), expected)

        engine.model.protocol.supports_reasoning = False
        request = ChatRequest(
            messages=[{"role": "user", "content": "Think."}],
            reasoning_effort="high",
        )
        self.assertEqual(engine._reasoning_budget(request, "auto"), 0)

    def test_tool_call_budget_includes_reasoning_headroom(self):
        from types import SimpleNamespace
        from arc_v2_inference_runtime.engine.engine import Engine
        from arc_v2_inference_runtime.types import ChatRequest

        engine = Engine.__new__(Engine)
        engine.config = SimpleNamespace(max_output_tokens=1024, max_tool_call_tokens=4096)
        request = ChatRequest(
            messages=[{"role": "user", "content": "Call a tool."}],
            max_output_tokens=768,
            max_tool_call_tokens=1024,
        )
        self.assertEqual(
            engine._chat_output_budget(
                request, include_tools=True, reasoning_budget=768
            ),
            1792,
        )
