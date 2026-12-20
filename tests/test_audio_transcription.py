from __future__ import annotations

import base64
from types import SimpleNamespace

import numpy as np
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





def test_decode_audio_bytes_rejects_duration_over_limit(monkeypatch):
    import pytest

    samples = np.zeros(16_001, dtype="<f4")

    monkeypatch.setattr(
        audio.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=samples.tobytes(), stderr=b""
        ),
    )
    with pytest.raises(ValueError, match="duration exceeds"):
        audio.decode_audio_bytes(b"audio", max_duration_s=1)
