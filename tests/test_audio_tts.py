from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from arc_v2_inference_runtime.engine.audio_tts import (
    MoonshineTTSProvider,
    encode_wav,
    normalize_tts_language,
)


class _FakeSynthesizer:
    def __init__(self) -> None:
        self.selected_language: str | None = None
        self.selected_voice: str | None = None
        self.stopped = False

    def language(self, value: str):
        self.selected_language = value
        return self

    def voice(self, value: str):
        self.selected_voice = value
        return self

    def load(self) -> None:
        if self.selected_voice == "broken_voice":
            raise RuntimeError("voice download failed")

    def synthesize(self, text: str):
        assert text
        return np.asarray([0.0, 0.25, -0.25], dtype=np.float32), 22_050

    def stream(self, text: str):
        if self.selected_voice == "broken_stream_voice":
            raise RuntimeError("stream engine unavailable")
        from types import SimpleNamespace
        yield SimpleNamespace(
            samples=np.asarray([0.0, 0.1, -0.1], dtype=np.float32),
            sample_rate=22_050,
            text=text,
        )

    def stop(self) -> None:
        self.stopped = True


def _install_fake_moonshine(monkeypatch, *, voices=None):
    synthesizers = []

    def make_synthesizer():
        instance = _FakeSynthesizer()
        synthesizers.append(instance)
        return instance

    module = SimpleNamespace(
        TextToSpeech=make_synthesizer,
        list_tts_languages=lambda: ["de-de", "en-us"],
        list_tts_voices=lambda language: voices or {
            "present": [],
            "downloadable": ["piper_de_DE-thorsten-high"],
        },
    )
    monkeypatch.setitem(sys.modules, "moonshine_voice", module)
    return synthesizers


def test_normalize_tts_language_defaults_to_locales():
    assert normalize_tts_language("de") == "de-de"
    assert normalize_tts_language("en") == "en-us"
    assert normalize_tts_language("de_DE") == "de-de"


def test_normalize_tts_language_rejects_unknown_default():
    with pytest.raises(ValueError):
        normalize_tts_language("xx")


def test_synthesize_uses_moonshine_default_voice(monkeypatch):
    synthesizers = _install_fake_moonshine(monkeypatch)
    provider = MoonshineTTSProvider(default_language="de")

    samples, sample_rate, provider_name, voice = provider.synthesize(
        "Hallo ARC", language="de"
    )

    assert sample_rate == 22_050
    assert np.allclose(samples, [0.0, 0.25, -0.25])
    assert provider_name == "moonshine"
    assert voice == ""
    assert synthesizers[0].selected_language == "de-de"
    assert provider.status()["loaded"] is True


def test_load_failure_uses_piper_voice_fallback(monkeypatch):
    synthesizers = _install_fake_moonshine(monkeypatch)
    provider = MoonshineTTSProvider(default_language="de")

    _, _, provider_name, voice = provider.synthesize(
        "Hallo ARC", language="de", voice="broken_voice"
    )

    assert provider_name == "piper"
    assert voice == "piper_de_DE-thorsten-high"
    assert synthesizers[-1].selected_voice == voice


def test_encode_wav_creates_pcm_wav():
    import io
    import wave

    payload = encode_wav(np.asarray([0.0, 0.5, -0.5], dtype=np.float32), 16_000)
    with wave.open(io.BytesIO(payload), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16_000
        assert wav.getnframes() == 3


def test_encode_wav_rejects_empty_audio():
    with pytest.raises(ValueError):
        encode_wav(np.asarray([], dtype=np.float32), 16_000)


def test_stream_yields_pcm_chunks_with_provider_metadata(monkeypatch):
    _install_fake_moonshine(monkeypatch)
    provider = MoonshineTTSProvider(default_language="de")

    chunks = list(provider.stream("Hallo ARC", language="de"))

    assert len(chunks) == 1
    samples, sample_rate, provider_name, voice, text = chunks[0]
    assert np.allclose(samples, [0.0, 0.1, -0.1])
    assert sample_rate == 22_050
    assert provider_name == "moonshine"
    assert voice == ""
    assert text == "Hallo ARC"


def test_stream_falls_back_to_piper_before_first_chunk(monkeypatch):
    _install_fake_moonshine(monkeypatch)
    provider = MoonshineTTSProvider(default_language="de")

    chunks = list(provider.stream(
        "Hallo ARC", language="de", voice="broken_stream_voice"
    ))

    assert chunks
    assert chunks[0][2] == "piper"
    assert chunks[0][3] == "piper_de_DE-thorsten-high"
