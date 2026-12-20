"""Lazy local Moonshine Voice TTS with a Piper-voice fallback.

The provider intentionally runs outside the main model's CUDA path. Models are
loaded on demand, only one synthesizer is retained at a time, and audio is
returned as PCM samples so the API layer can choose the container format.
"""
from __future__ import annotations

import importlib.util
import io
import wave
import logging
import re
import sys
import threading
from typing import Any, Iterator

import numpy as np

logger = logging.getLogger(__name__)

_LANGUAGE_LOCALES = {
    "ar": "ar-msa",
    "de": "de-de",
    "en": "en-us",
    "es": "es-es",
    "fr": "fr-fr",
    "hi": "hi-in",
    "it": "it-it",
    "ja": "ja-jp",
    "ko": "ko-kr",
    "nl": "nl-nl",
    "pt": "pt-br",
    "ru": "ru-ru",
    "tr": "tr-tr",
    "uk": "uk-ua",
    "vi": "vi-vn",
    "zh": "zh-hans",
}


def normalize_tts_language(value: str | None, default: str = "en") -> str:
    raw = (value or default).strip().lower().replace("_", "-")
    if not raw:
        raw = default
    if not re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})?", raw):
        raise ValueError(f"Invalid TTS language {value!r}; use a code such as 'de' or 'en-us'.")
    if "-" not in raw:
        try:
            return _LANGUAGE_LOCALES[raw]
        except KeyError as exc:
            raise ValueError(f"No default Moonshine TTS locale is configured for {raw!r}.") from exc
    return raw


class MoonshineTTSProvider:
    """Lazy TTS provider using Moonshine voices and Piper fallback voices."""

    def __init__(
        self,
        *,
        default_language: str = "en",
        default_voice: str | None = None,
        piper_fallback: bool = True,
    ) -> None:
        self.default_language = normalize_tts_language(default_language)
        self.default_voice = default_voice.strip() if default_voice else None
        self.piper_fallback = bool(piper_fallback)
        self._tts: Any | None = None
        self._active_language: str | None = None
        self._active_voice: str | None = None
        self._active_provider: str | None = None
        self._lock = threading.Lock()

    @staticmethod
    def package_available() -> bool:
        if "moonshine_voice" in sys.modules:
            return True
        try:
            return importlib.util.find_spec("moonshine_voice") is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            return False

    def _module(self) -> Any:
        if not self.package_available():
            raise RuntimeError(
                "Moonshine Voice is not installed. Install the runtime's moonshine-voice dependency."
            )
        import moonshine_voice
        return moonshine_voice

    def status(self) -> dict[str, Any]:
        available = self.package_available()
        languages: list[str] = []
        if available:
            try:
                languages = list(self._module().list_tts_languages())
            except Exception:
                logger.debug("Could not query Moonshine TTS languages", exc_info=True)
        return {
            "available": available,
            "provider": "moonshine",
            "fallback": "piper" if self.piper_fallback else None,
            "languages": languages,
            "default_language": self.default_language,
            "default_voice": self.default_voice,
            "active_language": self._active_language,
            "active_voice": self._active_voice,
            "active_provider": self._active_provider,
            "loaded": self._tts is not None,
            "device_policy": "cpu",
        }

    def _new_synthesizer(self, language: str, voice: str | None) -> Any:
        module = self._module()
        tts = module.TextToSpeech().language(language)
        if voice:
            tts = tts.voice(voice)
        tts.load()
        return tts

    def _find_piper_voice(self, language: str) -> str | None:
        module = self._module()
        voices = module.list_tts_voices(language.split("-", 1)[0])
        candidates: list[str] = []
        for field in ("present", "downloadable"):
            values = voices.get(field, []) if isinstance(voices, dict) else []
            candidates.extend(str(value) for value in values if str(value).startswith("piper_"))
        return sorted(dict.fromkeys(candidates))[0] if candidates else None

    def _close_active(self) -> None:
        active, self._tts = self._tts, None
        self._active_language = None
        self._active_voice = None
        self._active_provider = None
        if active is not None:
            stop = getattr(active, "stop", None)
            if callable(stop):
                stop()

    def _get_synthesizer(self, language: str, voice: str | None) -> Any:
        selected_voice = voice or self.default_voice
        if (
            self._tts is not None
            and self._active_language == language
            and self._active_voice == selected_voice
        ):
            return self._tts

        self._close_active()
        try:
            synthesizer = self._new_synthesizer(language, selected_voice)
            provider = "piper" if selected_voice and selected_voice.startswith("piper_") else "moonshine"
        except Exception as primary_error:
            if not self.piper_fallback or (selected_voice and selected_voice.startswith("piper_")):
                raise RuntimeError(f"Moonshine TTS could not load voice {selected_voice or 'default'!r}: {primary_error}") from primary_error
            fallback_voice = self._find_piper_voice(language)
            if fallback_voice is None:
                raise RuntimeError(
                    f"Moonshine TTS could not load its default voice and no Piper voice is available for {language!r}: {primary_error}"
                ) from primary_error
            logger.warning(
                "Moonshine TTS voice failed; falling back to Piper voice %s: %s",
                fallback_voice,
                primary_error,
            )
            synthesizer = self._new_synthesizer(language, fallback_voice)
            selected_voice = fallback_voice
            provider = "piper"

        self._tts = synthesizer
        self._active_language = language
        self._active_voice = selected_voice
        self._active_provider = provider
        return synthesizer

    def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
    ) -> tuple[np.ndarray, int, str, str]:
        text = str(text)
        if not text.strip():
            raise ValueError("TTS input text must not be empty")
        selected_language = normalize_tts_language(language, self.default_language)
        with self._lock:
            synthesizer = self._get_synthesizer(selected_language, voice)
            try:
                samples, sample_rate = synthesizer.synthesize(text)
            except Exception as primary_error:
                if not self.piper_fallback or self._active_provider == "piper":
                    raise RuntimeError(f"Speech synthesis failed: {primary_error}") from primary_error
                fallback_voice = self._find_piper_voice(selected_language)
                if fallback_voice is None:
                    raise RuntimeError(f"Speech synthesis failed and no Piper fallback is available: {primary_error}") from primary_error
                self._close_active()
                synthesizer = self._new_synthesizer(selected_language, fallback_voice)
                self._tts = synthesizer
                self._active_language = selected_language
                self._active_voice = fallback_voice
                self._active_provider = "piper"
                samples, sample_rate = synthesizer.synthesize(text)

        output = np.asarray(samples, dtype=np.float32)
        if output.ndim == 2:
            output = output.mean(axis=1)
        if output.ndim != 1 or output.size == 0:
            raise RuntimeError("TTS provider returned empty or non-mono audio")
        if not np.isfinite(output).all():
            raise RuntimeError("TTS provider returned non-finite audio samples")
        return output, int(sample_rate), str(self._active_provider), str(self._active_voice or "")

    def stream(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
    ) -> Iterator[tuple[np.ndarray, int, str, str, str]]:
        """Yield mono float PCM chunks: samples, rate, provider, voice, text."""
        text = str(text)
        if not text.strip():
            raise ValueError("TTS input text must not be empty")
        selected_language = normalize_tts_language(language, self.default_language)
        with self._lock:
            synthesizer = self._get_synthesizer(selected_language, voice)
            iterator = iter(synthesizer.stream(text))
            try:
                first = next(iterator)
            except Exception as primary_error:
                if not self.piper_fallback or self._active_provider == "piper":
                    raise RuntimeError(f"Speech streaming failed: {primary_error}") from primary_error
                fallback_voice = self._find_piper_voice(selected_language)
                if fallback_voice is None:
                    raise RuntimeError(
                        f"Speech streaming failed and no Piper fallback is available: {primary_error}"
                    ) from primary_error
                close = getattr(iterator, "close", None)
                if callable(close):
                    close()
                self._close_active()
                synthesizer = self._new_synthesizer(selected_language, fallback_voice)
                self._tts = synthesizer
                self._active_language = selected_language
                self._active_voice = fallback_voice
                self._active_provider = "piper"
                iterator = iter(synthesizer.stream(text))
                try:
                    first = next(iterator)
                except Exception as fallback_error:
                    raise RuntimeError(f"Piper speech streaming failed: {fallback_error}") from fallback_error

            chunks = (first, *())  # keep the first item separate from the streaming iterator
            for chunk in chunks:
                yield self._normalize_stream_chunk(chunk)
            for chunk in iterator:
                yield self._normalize_stream_chunk(chunk)

    def _normalize_stream_chunk(
        self, chunk: Any
    ) -> tuple[np.ndarray, int, str, str, str]:
        output = np.asarray(chunk.samples, dtype=np.float32)
        if output.ndim == 2:
            output = output.mean(axis=1)
        if output.ndim != 1 or output.size == 0:
            raise RuntimeError("TTS provider returned an empty or non-mono audio chunk")
        if not np.isfinite(output).all():
            raise RuntimeError("TTS provider returned non-finite audio samples")
        sample_rate = int(chunk.sample_rate)
        if sample_rate <= 0:
            raise RuntimeError("TTS provider returned an invalid sample rate")
        return (
            output,
            sample_rate,
            str(self._active_provider or "moonshine"),
            str(self._active_voice or ""),
            str(getattr(chunk, "text", "") or ""),
        )

    def close(self) -> None:
        with self._lock:
            self._close_active()


def encode_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono float PCM as a standard 16-bit PCM WAV payload."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("WAV encoding requires non-empty mono audio")
    if sample_rate < 1:
        raise ValueError("WAV sample rate must be positive")
    if not np.isfinite(audio).all():
        raise ValueError("WAV samples contain non-finite values")
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(int(sample_rate))
        stream.writeframes(pcm.tobytes())
    return buffer.getvalue()


def encode_pcm16(samples: np.ndarray) -> bytes:
    """Encode mono float PCM as little-endian 16-bit PCM."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("PCM encoding requires finite, non-empty mono audio")
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
