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
