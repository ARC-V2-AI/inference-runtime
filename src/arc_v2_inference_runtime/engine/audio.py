"""Language-aware Moonshine Voice CPU speech-to-text fallback.

Moonshine resolves model files and architecture through its own model catalog.
ARC downloads the model lazily on the first request for a language, using the
configured cache root. Only one language model stays loaded at a time; model
files for previously used languages remain cached on disk.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import shutil
import sys
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_LANGUAGE_ALIASES = {
    "english": "en",
    "german": "de",
    "deutsch": "de",
    "spanish": "es",
    "espanol": "es",
    "mandarin": "zh",
    "chinese": "zh",
    "japanese": "ja",
    "korean": "ko",
    "vietnamese": "vi",
    "tagalog": "tl",
    "ukrainian": "uk",
    "arabic": "ar",
}

# Languages and architectures currently published by Moonshine Voice. Keep this
# table conservative; the upstream catalog remains the final authority and can
# reject an architecture if it changes between package releases.
_LANGUAGE_ARCHITECTURES = {
    "en": {
        "tiny",
        "base",
        "tiny-streaming",
        "base-streaming",
        "small-streaming",
        "medium-streaming",
    },
    "de": {"tiny-streaming", "small-streaming"},
    "es": {"tiny-streaming", "small-streaming"},
    "ar": {"tiny-streaming"},
    "ja": {"tiny-streaming", "small-streaming"},
    "zh": {"tiny-streaming"},
    "tl": {"tiny-streaming"},
    "vi": {"tiny-streaming"},
    "ko": {"tiny"},
    "uk": {"base"},
}
_ARCHITECTURE_NAMES = {
    "tiny": "TINY",
    "base": "BASE",
    "tiny-streaming": "TINY_STREAMING",
    "base-streaming": "BASE_STREAMING",
    "small-streaming": "SMALL_STREAMING",
    "medium-streaming": "MEDIUM_STREAMING",
}
def decode_audio_bytes(
    payload: bytes,
    *,
    ffmpeg_path: str = "ffmpeg",
    sample_rate: int = 16_000,
    max_duration_s: int = 600,
) -> np.ndarray:
    """Decode an audio file to mono float32 PCM for the STT provider."""
    if not payload:
        raise ValueError("Audio payload is empty")
    if len(payload) > 20 * 1024 * 1024:
        raise ValueError("Audio payload exceeds the 20 MiB limit")
    if sample_rate <= 0 or max_duration_s <= 0:
        raise ValueError("Audio decoder limits must be positive")
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel", "error",
        "-i", "pipe:0",
        "-vn",
        "-t", str(max_duration_s + 1),
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "f32le",
        "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command,
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=45,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Audio decoding exceeded the 45 second limit") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not start FFmpeg for audio decoding: {exc}") from exc
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Unsupported or invalid audio file: {detail[:500]}")
    if len(completed.stdout) % 4:
        raise ValueError("Audio decoder returned an incomplete PCM sample")
    samples = np.frombuffer(completed.stdout, dtype="<f4").copy()
    if samples.size == 0:
        raise ValueError("Audio file contains no decodable samples")
    if samples.size > sample_rate * max_duration_s:
        raise ValueError(f"Audio duration exceeds the {max_duration_s} second limit")
    if not np.isfinite(samples).all():
        raise ValueError("Audio decoder returned non-finite samples")
    return np.clip(samples, -1.0, 1.0)


_NON_LATIN_LANGUAGES = {"ar", "ja", "ko", "uk", "zh"}


def normalize_language(value: str | None, default: str = "en") -> str:
    """Normalize common language names and BCP-47 tags to a short code."""
    raw = (value or default).strip().lower().replace("_", "-")
    if not raw:
        raw = default
    if raw in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[raw]
    raw = raw.split("-", 1)[0]
    if raw in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[raw]
    if not re.fullmatch(r"[a-z]{2,3}", raw):
        raise ValueError(
            f"Invalid audio language {value!r}; use a language code such as 'en' or 'de'."
        )
    return raw


class MoonshineAudioFallback:
    """Lazy, CPU-only Moonshine transcription for local audio input."""

    def __init__(
        self,
        *,
        model_path: Path | None,
        model_arch: str,
        ffmpeg_path: str = "ffmpeg",
        default_language: str = "en",
        allowed_languages: tuple[str, ...] = ("en",),
        model_cache_path: Path | None = None,
        auto_download: bool = True,
    ) -> None:
        self.model_path = model_path
        self.model_arch = model_arch.strip().lower().replace("_", "-")
        self.ffmpeg_path = ffmpeg_path
        self.default_language = normalize_language(default_language)
        self.allowed_languages = tuple(
            dict.fromkeys(
                normalize_language(item)
                for item in (allowed_languages or (self.default_language,))
            )
        )
        self.model_cache_path = model_cache_path or (
            Path.home() / ".cache/arc/moonshine"
        )
        self.auto_download = auto_download
        self._transcriber: Any | None = None
        self._active_language: str | None = None
        self._active_model_path: Path | None = None
        self._active_model_arch: str | None = None
        self._lock = threading.RLock()

    @staticmethod
    def package_available() -> bool:
        # Respect an already-imported/injected module as well (useful for
        # embedders and tests that provide the native binding explicitly).
        if "moonshine_voice" in sys.modules:
            return True
        try:
            return importlib.util.find_spec("moonshine_voice") is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            return False

    @property
    def configured(self) -> bool:
        return bool(
            self.package_available()
            and (self.model_path is not None or self.auto_download)
            and shutil.which(self.ffmpeg_path) is not None
        )

    def status(self) -> dict[str, Any]:
        return {
            "available": self.configured,
            "package_installed": self.package_available(),
            "auto_download": self.auto_download,
            "default_language": self.default_language,
            "languages": list(self.allowed_languages),
            "model_arch": self.model_arch,
            "effective_model_arch": self._effective_model_arch(self.default_language),
            "cache_path": str(self.model_cache_path),
            "active_language": self._active_language,
            "active_model_arch": self._active_model_arch,
            "active_model_path": str(self._active_model_path)
            if self._active_model_path
            else None,
        }

    def _validate_language(self, language: str | None) -> str:
        selected = normalize_language(language, self.default_language)
        if selected not in self.allowed_languages:
            allowed = ", ".join(self.allowed_languages)
            raise ValueError(
                f"Audio language {selected!r} is not configured. Allowed languages: {allowed}. "
                "Set ARC_RUNTIME_AUDIO_LANGUAGES=de,en and select the language on the audio content part."
            )
        if selected not in _LANGUAGE_ARCHITECTURES:
            raise ValueError(
                f"Moonshine STT does not currently list {selected!r}. Supported languages: "
                f"{', '.join(sorted(_LANGUAGE_ARCHITECTURES))}."
            )
        return selected

    def _effective_model_arch(self, language: str, requested: str | None = None) -> str:
        """Choose a low-latency architecture published for this language.

        The default tiny-streaming architecture is available for most current
        languages. Korean and Ukrainian currently have no streaming model; the
        fastest catalog entries are selected for those two languages. If a
        larger architecture is requested for a language that lacks it, fall
        back to that language's tiny streaming model instead of failing.
        """
        available = _LANGUAGE_ARCHITECTURES.get(language, set())
        preferred = (requested or self.model_arch).strip().lower().replace("_", "-")
        if requested is not None:
            if preferred not in _ARCHITECTURE_NAMES:
                raise ValueError(f"Unknown Moonshine architecture {preferred!r}.")
            if preferred not in available:
                allowed = ", ".join(sorted(available)) or "none"
                raise ValueError(
                    f"Moonshine architecture {preferred!r} is unavailable for {language!r}. "
                    f"Available architectures: {allowed}."
                )
            return preferred
        if preferred in available:
            return preferred
        if preferred.endswith("-streaming") and "tiny-streaming" in available:
            if preferred != "tiny-streaming":
                logger.warning(
                    "Moonshine architecture %s is unavailable for %s; using tiny-streaming",
                    preferred,
                    language,
                )
            return "tiny-streaming"
        if language == "ko":
            return "tiny"
        if language == "uk":
            return "base"
        if "tiny-streaming" in available:
            return "tiny-streaming"
        raise RuntimeError(
            f"Moonshine architecture {self.model_arch!r} is unavailable for language {language!r}."
        )

    @staticmethod
    def _enum_architecture(module: Any, architecture: str) -> Any:
        """Resolve a configured architecture to Moonshine's ModelArch enum."""
        arch_type = getattr(module, "ModelArch", None)
        if arch_type is None:
            # Some releases expose the enum only from the download module.
            from moonshine_voice.download import ModelArch as DownloadModelArch

            arch_type = DownloadModelArch
        name = _ARCHITECTURE_NAMES.get(architecture)
        if name is None:
            raise RuntimeError(
                f"Unsupported Moonshine model architecture: {architecture}"
            )
        candidate = getattr(arch_type, name, None)
        if candidate is None:
            raise RuntimeError(
                f"Installed moonshine-voice does not expose ModelArch.{name}; update moonshine-voice."
            )
        return candidate

    def _download_model(self, language: str, architecture: str | None = None) -> tuple[Path, Any]:
        if not self.auto_download:
            raise RuntimeError(
                f"Moonshine model for {language!r} is not cached and automatic downloads are disabled. "
                "Set ARC_RUNTIME_AUDIO_AUTO_DOWNLOAD=true or provide a manual model path."
            )
        if not self.package_available():
            raise RuntimeError(
                "Moonshine Voice is not installed. Update the ARC inference-runtime service "
                "with its required 'moonshine-voice' dependency."
            )

        self.model_cache_path.mkdir(parents=True, exist_ok=True)
        import moonshine_voice
        from moonshine_voice.download import get_model_for_language

        effective_arch = self._effective_model_arch(language, architecture)
        requested_arch = self._enum_architecture(moonshine_voice, effective_arch)
        logger.info(
            "Resolving Moonshine STT model: language=%s architecture=%s cache=%s",
            language,
            effective_arch,
            self.model_cache_path,
        )
        try:
            model_path, actual_arch = get_model_for_language(
                language,
                wanted_model_arch=requested_arch,
                cache_root=self.model_cache_path,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Moonshine could not download or resolve an STT model for language {language!r} "
                f"using architecture {effective_arch!r}: {exc}"
            ) from exc

        resolved_path = Path(model_path).expanduser().resolve()
        if not resolved_path.is_dir():
            raise RuntimeError(
                f"Moonshine returned a model path that does not exist: {resolved_path}"
            )
        logger.info(
            "Moonshine STT model ready: language=%s architecture=%s path=%s",
            language,
            effective_arch,
            resolved_path,
        )
        return resolved_path, actual_arch

    def _load(self, language: str, model_path: Path, model_arch: Any, architecture: str | None = None) -> Any:
        if not self.configured:
            raise RuntimeError(
                "Audio STT is unavailable. Ensure FFmpeg and the Moonshine Voice dependency are installed, "
                "and enable ARC_RUNTIME_AUDIO_AUTO_DOWNLOAD."
            )
        import moonshine_voice

        options: dict[str, Any] = {"ort_providers": "CPU"}
        if language in _NON_LATIN_LANGUAGES:
            options["max_tokens_per_second"] = 13.0

        transcriber_type = getattr(moonshine_voice, "Transcriber", None)
        if transcriber_type is None:
            raise RuntimeError(
                "Installed moonshine-voice package does not expose Transcriber"
            )
        logger.info(
            "Loading Moonshine CPU STT model: language=%s architecture=%s path=%s",
            language,
            architecture or self._effective_model_arch(language),
            model_path,
        )
        try:
            return transcriber_type(
                model_path=str(model_path),
                model_arch=model_arch,
                options=options,
            )
        except TypeError:
            # Compatibility with package releases whose constructor did not expose options.
            return transcriber_type(model_path=str(model_path), model_arch=model_arch)

    def _get_transcriber(self, language: str, architecture: str | None = None) -> Any:
        effective_arch = self._effective_model_arch(language, architecture)
        if (
            self._transcriber is not None
            and self._active_language == language
            and self._active_model_arch == effective_arch
        ):
            return self._transcriber

        if self._transcriber is not None:
            old, self._transcriber = self._transcriber, None
            close = getattr(old, "close", None)
            if callable(close):
                close()

        if (
            self.model_path is not None
            and language == self.default_language
            and effective_arch == self._effective_model_arch(language)
        ):
            model_path = self.model_path
            import moonshine_voice

            model_arch = self._enum_architecture(moonshine_voice, effective_arch)
        else:
            model_path, model_arch = self._download_model(language, effective_arch)

        self._transcriber = self._load(language, model_path, model_arch, effective_arch)
        self._active_language = language
        self._active_model_path = model_path
        self._active_model_arch = effective_arch
        return self._transcriber

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
        architecture: str | None = None,
    ) -> str:
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("Moonshine input must be mono PCM audio")
        if samples.size == 0:
            raise ValueError("Audio contains no decodable samples")
        if not np.isfinite(samples).all():
            raise ValueError("Audio contains non-finite PCM samples")
        if sample_rate <= 0:
            raise ValueError("Audio sample rate must be positive")

        selected_language = self._validate_language(language)
        selected_architecture = self._effective_model_arch(selected_language, architecture)
        with self._lock:
            transcriber = self._get_transcriber(selected_language, selected_architecture)
            transcript = transcriber.transcribe_without_streaming(
                samples, sample_rate=int(sample_rate)
            )

        lines = getattr(transcript, "lines", None) or []
        text = " ".join(
            str(getattr(line, "text", "")).strip()
            for line in lines
            if getattr(line, "text", None)
        ).strip()
        if not text:
            text = str(getattr(transcript, "text", "") or "").strip()
        return text

    def close(self) -> None:
        with self._lock:
            transcriber, self._transcriber = self._transcriber, None
            self._active_language = None
            self._active_model_path = None
            self._active_model_arch = None
            if transcriber is not None:
                close = getattr(transcriber, "close", None)
                if callable(close):
                    close()
