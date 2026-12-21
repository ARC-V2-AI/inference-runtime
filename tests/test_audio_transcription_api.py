from __future__ import annotations

import base64
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("llama_cpp")

from arc_v2_inference_runtime import api
from arc_v2_inference_runtime.engine import audio


def test_audio_transcription_route_returns_plain_transcript(monkeypatch):
    observed = {}

    def transcribe(samples, sample_rate, language):
        observed["samples"] = samples
        observed["sample_rate"] = sample_rate
        observed["language"] = language
        return "Hallo, das ist ein Test."

    monkeypatch.setattr(
        audio,
        "decode_audio_bytes",
        lambda payload, **kwargs: np.asarray([0.0, 0.1, -0.1], dtype=np.float32),
    )
    api.app.state.engine = SimpleNamespace(
        audio_fallback=SimpleNamespace(
            ffmpeg_path="ffmpeg",
            default_language="de",
            transcribe_pcm=transcribe,
        )
    )
    api.app.state.event_hub = api.RuntimeEventHub()

    with TestClient(api.app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            json={
                "audio": base64.b64encode(b"wav-data").decode("ascii"),
                "language": "de",
                "filename": "voice.wav",
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "text": "Hallo, das ist ein Test.",
        "language": "de",
        "provider": "moonshine",
        "sample_rate": 16000,
        "duration_s": 0.0,
    }
    assert observed["sample_rate"] == 16000
    assert observed["language"] == "de"
    assert observed["samples"].shape == (3,)


def test_audio_transcription_route_rejects_invalid_base64():
    api.app.state.engine = SimpleNamespace(audio_fallback=SimpleNamespace())
    api.app.state.event_hub = api.RuntimeEventHub()

    with TestClient(api.app) as client:
        response = client.post("/v1/audio/transcriptions", json={"audio": "not-base64!"})

    assert response.status_code == 400
    assert "valid base64" in response.json()["detail"]



def test_audio_transcription_route_passes_optional_model_architecture(monkeypatch):
    observed = {}

    def transcribe(samples, sample_rate, language, architecture=None):
        observed["architecture"] = architecture
        return "Qwen, llama.cpp und Python."

    monkeypatch.setattr(
        audio,
        "decode_audio_bytes",
        lambda payload, **kwargs: np.asarray([0.0, 0.1], dtype=np.float32),
    )
    api.app.state.engine = SimpleNamespace(
        audio_fallback=SimpleNamespace(
            ffmpeg_path="ffmpeg", default_language="de", transcribe_pcm=transcribe,
        )
    )
    api.app.state.event_hub = api.RuntimeEventHub()

    with TestClient(api.app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            json={
                "audio": base64.b64encode(b"wav-data").decode("ascii"),
                "language": "de", "architecture": "small-streaming",
            },
        )
    assert response.status_code == 200
    assert observed["architecture"] == "small-streaming"
