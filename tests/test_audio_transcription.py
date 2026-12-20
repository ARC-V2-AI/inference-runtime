from __future__ import annotations

import base64
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from arc_v2_inference_runtime import api
from arc_v2_inference_runtime.engine import audio


def test_decode_audio_bytes_normalizes_to_mono_float32(monkeypatch):
    expected = np.asarray([0.0, 0.25, -0.25], dtype="<f4")

    def fake_run(command, **kwargs):
        assert "-ac" in command
        assert command[command.index("-ac") + 1] == "1"
        assert command[command.index("-ar") + 1] == "16000"
        assert kwargs["input"] == b"wav-data"
        return SimpleNamespace(
            returncode=0,
            stdout=expected.tobytes(),
            stderr=b"",
        )

    monkeypatch.setattr(audio.subprocess, "run", fake_run)
    result = audio.decode_audio_bytes(b"wav-data")

    assert result.dtype == np.float32
    assert result.ndim == 1
    assert np.allclose(result, expected)


def test_decode_audio_bytes_rejects_empty_or_invalid_payload(monkeypatch):
    import pytest

    with pytest.raises(ValueError, match="empty"):
        audio.decode_audio_bytes(b"")

    monkeypatch.setattr(
        audio.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stdout=b"", stderr=b"invalid header"
        ),
    )
    with pytest.raises(ValueError, match="invalid header"):
        audio.decode_audio_bytes(b"not-audio")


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
