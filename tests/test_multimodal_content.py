from __future__ import annotations

import base64
import json
import unittest

from arc_v2_inference_runtime.engine.content_processing import process_content
from arc_v2_inference_runtime.engine.multimodal import (
    decode_media_url,
    has_native_multimodal_parts,
    messages_for_native_chat,
    prepare_messages,
)
from arc_v2_inference_runtime.engine.audio import MoonshineAudioFallback
from arc_v2_inference_runtime.types import (
    ChatMessage,
    ChatRequest,
    ContentProcessRequest,
)


class MultimodalRequestModelTests(unittest.TestCase):
    def test_openai_image_url_string_is_normalized(self):
        message = ChatMessage.model_validate(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this."},
                    {"type": "image_url", "image_url": "data:image/png;base64,YQ=="},
                ],
            }
        )
        self.assertEqual(len(message.content or []), 2)
        self.assertTrue(has_native_multimodal_parts([message]))

    def test_openai_token_limit_aliases_are_accepted(self):
        request = ChatRequest.model_validate(
            {
                "model": "model-id",
                "max_tokens": 123,
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
        self.assertEqual(request.model, "model-id")
        self.assertEqual(request.max_output_tokens, 123)

        request = ChatRequest.model_validate(
            {
                "max_completion_tokens": 321,
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
        self.assertEqual(request.max_output_tokens, 321)

        request = ChatRequest.model_validate(
            {"stop": "<|im_end|>", "messages": [{"role": "user", "content": "Hi"}]}
        )
        self.assertEqual(request.stop, ["<|im_end|>"])

    def test_input_audio_language_is_accepted_as_arc_extension(self):
        audio = ChatMessage.model_validate(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": "YQ==",
                            "format": "wav",
                            "language": "de",
                        },
                    }
                ],
            }
        )
        self.assertEqual(audio.content[0].input_audio.language, "de")

    def test_input_audio_and_arc_video_content_parts_parse(self):
        audio = ChatMessage.model_validate(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "YQ==", "format": "wav"},
                    }
                ],
            }
        )
        video = ChatMessage.model_validate(
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {
                            "url": "data:video/mp4;base64,YQ==",
                            "fps": 1,
                            "max_frames": 4,
                        },
                    }
                ],
            }
        )
        self.assertTrue(has_native_multimodal_parts([audio]))
        self.assertTrue(has_native_multimodal_parts([video]))


class ContentCompressionTests(unittest.TestCase):
    def process(
        self,
        content: str,
        level: int,
        content_type: str = "text",
        profile: str = "general",
        query: str | None = None,
    ):
        return process_content(
            ContentProcessRequest(
                content=content,
                compression_level=level,
                content_type=content_type,
                profile=profile,
                query=query,
            )
        )

    def test_level_zero_is_exact_raw_content(self):
        raw = "  first line  \r\n\r\nsecond line\t\n"
        result = self.process(raw, 0)
        self.assertEqual(result.content, raw)
        self.assertEqual(result.reduction_ratio, 0.0)
        self.assertFalse(result.source_required_for_recovery)

    def test_level_one_only_normalizes_unicode_and_whitespace(self):
        result = self.process("line  \r\nnext\t\n", 1)
        self.assertEqual(result.content, "line\nnext\n")
        self.assertFalse(result.source_required_for_recovery)

    def test_level_two_exact_dedup_keeps_repetition_metadata(self):
        content = (
            "First unique paragraph.\n\nRepeated paragraph.\n\nRepeated paragraph."
        )
        result = self.process(content, 2)
        self.assertEqual(result.content.count("Repeated paragraph."), 1)
        self.assertIn("occurred 2 times", result.content)
        self.assertEqual(result.repetitions[0]["occurrences"], 2)
        self.assertEqual(result.repetitions[0]["duplicate_count"], 1)
        self.assertFalse(result.source_required_for_recovery)

    def test_level_three_is_marked_recoverable_from_source(self):
        result = self.process(
            "Alpha has a stable repeated explanation.\n\nAlpha has a stable repeated explanation with a suffix.",
            3,
        )
        self.assertTrue(result.source_required_for_recovery)
        self.assertEqual(len(result.source_sha256), 64)

    def test_code_is_never_lossily_rewritten_by_runtime(self):
        source = "def f(x):\n    return x + 1\n"
        result = self.process(source, 5, content_type="code", profile="code")
        self.assertEqual(result.content, source)
        self.assertTrue(result.warnings)
        self.assertFalse(result.source_required_for_recovery)

    def test_json_duplicate_records_are_grouped_but_repeated_scalars_are_preserved(
        self,
    ):
        source = '[{"id":1,"name":"A"},{"id":1,"name":"A"},1,1]'
        result = self.process(source, 2, content_type="json")
        value = json.loads(result.content)
        self.assertEqual(value, [{"id": 1, "name": "A"}, 1, 1])
        self.assertEqual(result.repetitions[0]["occurrences"], 2)
        self.assertEqual(result.repetitions[0]["indices"], [0, 1])

    def test_json_level_one_does_not_deduplicate(self):
        source = '[{"x":1},{"x":1}]'
        result = self.process(source, 1, content_type="json")
        self.assertEqual(json.loads(result.content), [{"x": 1}, {"x": 1}])
        self.assertEqual(result.repetitions, [])

    def test_invalid_json_is_rejected(self):
        with self.assertRaises(ValueError):
            self.process("{bad json", 2, content_type="json")


class MediaDecodeTests(unittest.TestCase):
    def test_data_url_decodes_and_enforces_size(self):
        payload = base64.b64encode(b"image-bytes").decode("ascii")
        raw, mime = decode_media_url(f"data:image/png;base64,{payload}", max_bytes=20)
        self.assertEqual(raw, b"image-bytes")
        self.assertEqual(mime, "image/png")
        with self.assertRaises(ValueError):
            decode_media_url(f"data:image/png;base64,{payload}", max_bytes=2)

    def test_remote_url_is_disabled_by_default(self):
        with self.assertRaises(ValueError):
            decode_media_url("https://example.com/image.png", max_bytes=100)

    def test_native_audio_passes_through_without_moonshine(self):
        data = base64.b64encode(b"fake-wav").decode("ascii")
        message = ChatMessage.model_validate(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": data, "format": "wav"},
                    }
                ],
            }
        )

        class Config:
            max_audio_bytes = 100

        prepared = prepare_messages(
            [message],
            config=Config(),
            supports_images=False,
            supports_audio=True,
            supports_video=False,
            audio_fallback=MoonshineAudioFallback(
                model_path=None, model_arch="tiny-streaming"
            ),
        )
        self.assertTrue(has_native_multimodal_parts(prepared))
        payload = messages_for_native_chat(prepared)
        self.assertEqual(payload[0]["content"][0]["type"], "input_audio")

    def test_native_chat_normalizes_tool_call_history_before_image_message(self):
        assistant = ChatMessage.model_validate(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_list_dir",
                        "type": "function",
                        "function": {
                            "name": "list_dir",
                            "arguments": '{"path":"src"}',
                        },
                    }
                ],
            }
        )
        tool_result = ChatMessage.model_validate(
            {
                "role": "tool",
                "tool_call_id": "call_list_dir",
                "content": "src/main.py",
            }
        )
        user_image = ChatMessage.model_validate(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Please inspect this screenshot."},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,YQ=="},
                    },
                ],
            }
        )

        payload = messages_for_native_chat([assistant, tool_result, user_image])

        arguments = payload[0]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(arguments, {"path": "src"})
        self.assertIsInstance(arguments, dict)
        self.assertEqual(payload[1]["tool_call_id"], "call_list_dir")
        self.assertEqual(payload[2]["content"][1]["type"], "image_url")

    def test_native_video_passes_through_without_ffmpeg(self):
        payload_data = base64.b64encode(b"fake-video").decode("ascii")
        message = ChatMessage.model_validate(
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": f"data:video/mp4;base64,{payload_data}",
                    }
                ],
            }
        )

        class Config:
            max_video_bytes = 100
            allow_remote_media = False
            video_fps = 1.0
            video_max_frames = 8

        prepared = prepare_messages(
            [message],
            config=Config(),
            supports_images=False,
            supports_audio=False,
            supports_video=True,
            audio_fallback=MoonshineAudioFallback(
                model_path=None, model_arch="tiny-streaming"
            ),
        )
        payload = messages_for_native_chat(prepared)
        self.assertEqual(payload[0]["content"][0]["type"], "video_url")


if __name__ == "__main__":
    unittest.main()


class RemoteMediaSecurityTests(unittest.TestCase):
    def test_remote_https_uses_resolved_public_ip_without_redirects(self):
        from unittest.mock import patch
        import arc_v2_inference_runtime.engine.multimodal as multimodal

        class Response:
            status = 200

            def getheader(self, name, default=None):
                values = {"Content-Type": "image/png", "Content-Length": "4"}
                return values.get(name, default)

            def read(self, size):
                self.assert_size = size
                return b"PNG!"

        class Connection:
            calls = []

            def __init__(self, host, pinned_ip, **kwargs):
                self.calls.append((host, pinned_ip, kwargs))

            def request(self, method, path, headers):
                self.request_args = (method, path, headers)

            def getresponse(self):
                return Response()

            def close(self):
                self.closed = True

        with (
            patch.object(
                multimodal, "_resolve_public_addresses", return_value=["93.184.216.34"]
            ),
            patch.object(multimodal, "_PinnedHTTPSConnection", Connection),
        ):
            raw, mime = decode_media_url(
                "https://example.com/image.png?size=small",
                max_bytes=16,
                allow_remote=True,
            )

        self.assertEqual(raw, b"PNG!")
        self.assertEqual(mime, "image/png")
        self.assertEqual(Connection.calls[0][0], "example.com")
        self.assertEqual(Connection.calls[0][1], "93.184.216.34")

    def test_remote_https_rejects_redirects(self):
        from unittest.mock import patch
        import arc_v2_inference_runtime.engine.multimodal as multimodal

        class Response:
            status = 302

            def getheader(self, name, default=None):
                return "https://127.0.0.1/private" if name == "Location" else default

            def read(self, size):
                return b""

        class Connection:
            def __init__(self, host, pinned_ip, **kwargs):
                pass

            def request(self, method, path, headers):
                pass

            def getresponse(self):
                return Response()

            def close(self):
                pass

        with (
            patch.object(
                multimodal, "_resolve_public_addresses", return_value=["93.184.216.34"]
            ),
            patch.object(multimodal, "_PinnedHTTPSConnection", Connection),
        ):
            with self.assertRaisesRegex(ValueError, "redirects are not followed"):
                decode_media_url(
                    "https://example.com/image.png",
                    max_bytes=16,
                    allow_remote=True,
                )

    def test_dns_resolution_rejects_non_public_addresses(self):
        from unittest.mock import patch
        import arc_v2_inference_runtime.engine.multimodal as multimodal

        records = [
            (None, None, None, None, ("127.0.0.1", 443)),
        ]
        with patch.object(multimodal.socket, "getaddrinfo", return_value=records):
            with self.assertRaisesRegex(ValueError, "private or reserved"):
                multimodal._resolve_public_addresses("example.com")

    def test_markdown_hard_breaks_survive_level_one_normalization(self):
        result = process_content(
            ContentProcessRequest(
                content="line one  \nline two   ",
                content_type="markdown",
                compression_level=1,
            )
        )
        self.assertEqual(result.content, "line one  \nline two  ")

    def test_json_compression_preserves_high_precision_numbers_and_key_order(self):
        source = '{"z":1.123456789012345678901234567890,"a":2}'
        result = process_content(
            ContentProcessRequest(
                content=source, content_type="json", compression_level=1
            )
        )
        self.assertEqual(
            result.content,
            '{"z":1.123456789012345678901234567890,"a":2}',
        )

    def test_ffmpeg_blocks_network_protocols(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import arc_v2_inference_runtime.engine.multimodal as multimodal

        captured = {}

        def fake_run(command, **kwargs):
            captured["command"] = command
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

        with patch.object(multimodal.subprocess, "run", side_effect=fake_run):
            multimodal._ffmpeg(
                SimpleNamespace(ffmpeg_path="ffmpeg"), ["-i", "pipe:0"], stdin=b""
            )
        whitelist_index = captured["command"].index("-protocol_whitelist")
        self.assertEqual(
            captured["command"][whitelist_index + 1], "file,pipe,crypto,data"
        )


class MoonshineFallbackTests(unittest.TestCase):
    def test_fallback_uses_cpu_and_preserves_transcript_lines(self):
        import enum
        import sys
        import types
        from pathlib import Path
        from unittest.mock import patch

        captured = {}

        class ModelArch(enum.IntEnum):
            TINY_STREAMING = 2

        class Line:
            def __init__(self, text):
                self.text = text

        class Transcript:
            lines = [Line("hello"), Line("world")]

        class Transcriber:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def transcribe_without_streaming(self, samples, sample_rate):
                captured["sample_rate"] = sample_rate
                captured["sample_count"] = len(samples)
                return Transcript()

            def close(self):
                captured["closed"] = True

        fake_module = types.ModuleType("moonshine_voice")
        fake_module.ModelArch = ModelArch
        fake_module.Transcriber = Transcriber

        fallback = MoonshineAudioFallback(
            model_path=Path("/models/moonshine"), model_arch="tiny-streaming"
        )
        with patch.dict(sys.modules, {"moonshine_voice": fake_module}):
            import numpy as np

            result = fallback.transcribe_pcm(
                np.zeros(160, dtype=np.float32), sample_rate=16000
            )
            self.assertEqual(result, "hello world")
            self.assertEqual(captured["options"], {"ort_providers": "CPU"})
            self.assertEqual(captured["model_arch"], ModelArch.TINY_STREAMING)
            fallback.close()
        self.assertTrue(captured["closed"])

    def test_language_selection_and_fast_architecture_fallbacks(self):
        from pathlib import Path

        fallback = MoonshineAudioFallback(
            model_path=None,
            model_arch="tiny-streaming",
            default_language="de",
            allowed_languages=("de", "en", "ko", "uk"),
            auto_download=True,
        )
        self.assertEqual(fallback._validate_language("de-DE"), "de")
        self.assertEqual(fallback._validate_language("English"), "en")
        self.assertEqual(fallback._effective_model_arch("de"), "tiny-streaming")
        self.assertEqual(fallback._effective_model_arch("ko"), "tiny")
        self.assertEqual(fallback._effective_model_arch("uk"), "base")
        with self.assertRaises(ValueError):
            fallback._validate_language("fr")

    def test_moonshine_model_resolution_uses_upstream_language_catalog(self):
        import enum
        import sys
        import tempfile
        import types
        from pathlib import Path
        from unittest.mock import patch

        class ModelArch(enum.IntEnum):
            TINY_STREAMING = 2

        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = (
                Path(temp_dir) / "download.moonshine.ai" / "model" / "tiny-streaming-de"
            )
            model_dir.mkdir(parents=True)
            fake_voice = types.ModuleType("moonshine_voice")
            fake_voice.__path__ = []
            fake_voice.ModelArch = ModelArch
            fake_download = types.ModuleType("moonshine_voice.download")
            captured = {}

            def get_model_for_language(
                language, wanted_model_arch=None, *, cache_root=None
            ):
                captured.update(
                    language=language,
                    wanted_model_arch=wanted_model_arch,
                    cache_root=cache_root,
                )
                return str(model_dir), wanted_model_arch

            fake_download.get_model_for_language = get_model_for_language
            fallback = MoonshineAudioFallback(
                model_path=None,
                model_arch="tiny-streaming",
                default_language="de",
                allowed_languages=("de", "en"),
                model_cache_path=Path(temp_dir),
                auto_download=True,
            )
            with patch.dict(
                sys.modules,
                {
                    "moonshine_voice": fake_voice,
                    "moonshine_voice.download": fake_download,
                },
            ):
                with patch.object(fallback, "package_available", return_value=True):
                    resolved_path, resolved_arch = fallback._download_model("de")

            self.assertEqual(resolved_path, model_dir.resolve())
            self.assertEqual(resolved_arch, ModelArch.TINY_STREAMING)
            self.assertEqual(captured["language"], "de")
            self.assertEqual(captured["wanted_model_arch"], ModelArch.TINY_STREAMING)
            self.assertEqual(captured["cache_root"], Path(temp_dir))



class EmptyContextDeltaTests(unittest.TestCase):
    def test_chat_request_accepts_empty_messages_for_context_deltas(self):
        request = ChatRequest.model_validate({"messages": []})
        self.assertEqual(request.messages, [])

    def test_chat_request_still_parses_normal_messages(self):
        request = ChatRequest.model_validate({
            "messages": [{"role": "user", "content": "continue"}]
        })
        self.assertEqual(request.messages[0].content, "continue")
