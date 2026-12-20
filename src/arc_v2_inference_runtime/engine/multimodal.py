"""Safe media decoding and multimodal request preparation."""

from __future__ import annotations

import base64
import hashlib
import http.client
import ipaddress
import logging
import mimetypes
import re
import socket
import ssl
import subprocess
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any

from arc_v2_inference_runtime.engine.audio import MoonshineAudioFallback
from arc_v2_inference_runtime.engine.templating import _safe_json_loads
from arc_v2_inference_runtime.types import (
    AudioURLContentPart,
    ChatMessage,
    ImageURLContentPart,
    InputAudioContentPart,
    TextContentPart,
    VideoURLContentPart,
)

logger = logging.getLogger(__name__)
_DATA_URI_RE = re.compile(r"^data:([^;,]+)?(;base64)?,(.*)$", re.DOTALL | re.IGNORECASE)


def _resolve_public_addresses(host: str) -> list[str]:
    """Resolve a host once and return public IPs for connection pinning.

    The HTTP connection below uses one of these IPs directly while preserving
    the original host for TLS SNI and certificate validation. This avoids a
    second DNS lookup between validation and connection (DNS-rebinding SSRF).
    """
    if not host:
        raise ValueError("Remote media URL has no hostname")
    try:
        records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve media host {host!r}") from exc
    addresses: list[str] = []
    for record in records:
        address = record[4][0].split("%", 1)[0]
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            raise ValueError(
                "Remote media URLs resolving to private or reserved IPs are blocked"
            )
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise ValueError("Remote media host did not resolve to a public address")
    return addresses


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection pinned to a previously validated public IP address."""

    def __init__(self, host: str, pinned_ip: str, **kwargs: Any) -> None:
        self._pinned_ip = pinned_ip
        super().__init__(host, **kwargs)

    def connect(self) -> None:
        raw_socket = socket.create_connection(
            (self._pinned_ip, self.port), self.timeout, self.source_address
        )
        if self._tunnel_host:
            self.sock = raw_socket
            self._tunnel()
        self.sock = self._context.wrap_socket(raw_socket, server_hostname=self.host)


def _fetch_remote_https(value: str, *, max_bytes: int) -> tuple[bytes, str]:
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme != "https" or parsed.username or parsed.password:
        raise ValueError("Only credential-free HTTPS media URLs are permitted")
    if parsed.port not in (None, 443):
        raise ValueError("Remote media URLs must use the standard HTTPS port 443")
    host = parsed.hostname or ""
    addresses = _resolve_public_addresses(host)
    path = urllib.parse.urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
    last_error: Exception | None = None
    for address in addresses:
        connection = _PinnedHTTPSConnection(
            host,
            address,
            port=443,
            timeout=15,
            context=ssl.create_default_context(),
        )
        try:
            connection.request(
                "GET",
                path,
                headers={
                    "User-Agent": "ARC-Inference-Runtime/0.4",
                    "Accept": "image/*,audio/*,video/*",
                    "Connection": "close",
                },
            )
            response = connection.getresponse()
            if 300 <= response.status < 400:
                raise ValueError(
                    "Media redirects are not followed; provide the final HTTPS URL"
                )
            if response.status != 200:
                raise ValueError(f"Could not fetch media: HTTP {response.status}")
            declared_length = response.getheader("Content-Length")
            if declared_length:
                try:
                    if int(declared_length) > max_bytes:
                        raise ValueError(
                            "Remote media exceeds the configured size limit"
                        )
                except ValueError as exc:
                    if "exceeds" in str(exc):
                        raise
            raw = response.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise ValueError("Remote media exceeds the configured size limit")
            mime = (
                response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
            )
            return raw, mime or mimetypes.guess_type(parsed.path)[
                0
            ] or "application/octet-stream"
        except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
            last_error = exc
        finally:
            connection.close()
    raise ValueError(f"Could not fetch remote media: {last_error}") from last_error


def decode_media_url(
    value: str,
    *,
    max_bytes: int,
    allow_remote: bool = False,
    allowed_schemes: tuple[str, ...] = ("https",),
) -> tuple[bytes, str]:
    """Decode data URLs or optionally fetch a public HTTPS URL with limits."""
    match = _DATA_URI_RE.match(value)
    if match:
        mime = match.group(1) or "application/octet-stream"
        payload = match.group(3)
        try:
            raw = (
                base64.b64decode(payload, validate=True)
                if match.group(2)
                else urllib.parse.unquote_to_bytes(payload)
            )
        except (ValueError, base64.binascii.Error) as exc:
            raise ValueError("Invalid media data URL") from exc
        if len(raw) > max_bytes:
            raise ValueError(f"Media exceeds the configured {max_bytes}-byte limit")
        return raw, mime.lower()

    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in allowed_schemes or parsed.scheme != "https":
        raise ValueError("Media must be an inline data URL or a permitted HTTPS URL")
    if not allow_remote:
        raise ValueError(
            "Remote media fetching is disabled; use a data URL or enable ARC_RUNTIME_ALLOW_REMOTE_MEDIA"
        )
    return _fetch_remote_https(value, max_bytes=max_bytes)


def to_data_url(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _ffmpeg(
    config: Any, args: list[str], *, stdin: bytes | None = None, timeout: int = 120
) -> bytes:
    command = [
        config.ffmpeg_path,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file,pipe,crypto,data",
        *args,
    ]
    try:
        result = subprocess.run(
            command,
            input=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"FFmpeg executable not found: {config.ffmpeg_path}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Media processing exceeded the configured time limit") from exc
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace")[-1200:]
        raise ValueError(f"FFmpeg could not process media: {detail}")
    return result.stdout


def _transcribe_audio(
    raw: bytes,
    *,
    config: Any,
    fallback: MoonshineAudioFallback,
    language: str | None = None,
) -> str:
    pcm = _ffmpeg(
        config,
        [
            "-i",
            "pipe:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ],
        stdin=raw,
    )
    if not pcm or len(pcm) % 4:
        raise ValueError("Audio could not be decoded into mono PCM samples")
    import numpy as np

    samples = np.frombuffer(pcm, dtype="<f4").astype(np.float32, copy=False)
    return fallback.transcribe_pcm(samples, sample_rate=16000, language=language)


def _extract_video_frames(
    raw: bytes,
    *,
    config: Any,
    fps: float,
    max_frames: int,
) -> tuple[list[tuple[float, bytes]], bytes | None]:
    with tempfile.TemporaryDirectory(prefix="arc-video-") as temp_dir:
        root = Path(temp_dir)
        source = root / "input_video"
        source.write_bytes(raw)
        frame_pattern = root / "frame_%03d.jpg"
        _ffmpeg(
            config,
            [
                "-i",
                str(source),
                "-vf",
                f"fps={fps},scale=w='min(1280,iw)':h=-2",
                "-t",
                "600",
                "-frames:v",
                str(max_frames),
                "-q:v",
                "3",
                str(frame_pattern),
            ],
            timeout=180,
        )
        frames: list[tuple[float, bytes]] = []
        for index, path in enumerate(sorted(root.glob("frame_*.jpg"))):
            frames.append((index / fps, path.read_bytes()))
        if not frames:
            raise ValueError("No video frames could be extracted")
        audio: bytes | None = None
        try:
            audio = _ffmpeg(
                config,
                [
                    "-i",
                    str(source),
                    "-t",
                    "600",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "wav",
                    "pipe:1",
                ],
                timeout=180,
            )
            if not audio:
                audio = None
        except ValueError:
            # Silent video or absent audio stream is valid.
            audio = None
        return frames, audio


def _count_parts(messages: list[ChatMessage], part_types: tuple[type, ...]) -> int:
    return sum(
        1
        for message in messages
        if isinstance(message.content, list)
        for part in message.content
        if isinstance(part, part_types)
    )


def count_image_parts(messages: list[ChatMessage]) -> int:
    return _count_parts(messages, (ImageURLContentPart,))


def count_audio_parts(messages: list[ChatMessage]) -> int:
    return _count_parts(messages, (InputAudioContentPart, AudioURLContentPart))


def count_video_parts(messages: list[ChatMessage]) -> int:
    return _count_parts(messages, (VideoURLContentPart,))


def has_image_parts(messages: list[ChatMessage]) -> bool:
    return count_image_parts(messages) > 0


def has_native_multimodal_parts(messages: list[ChatMessage]) -> bool:
    return bool(
        count_image_parts(messages)
        or count_audio_parts(messages)
        or count_video_parts(messages)
    )


def _format_from_mime(mime: str, fallback: str = "wav") -> str:
    subtype = (mime.split("/", 1)[-1] if "/" in mime else fallback).lower()
    aliases = {"x-wav": "wav", "wave": "wav", "mpeg": "mp3", "x-flac": "flac"}
    return aliases.get(subtype, subtype)


def prepare_messages(
    messages: list[ChatMessage],
    *,
    config: Any,
    supports_images: bool,
    supports_audio: bool,
    supports_video: bool,
    audio_fallback: MoonshineAudioFallback,
) -> list[ChatMessage]:
    prepared: list[ChatMessage] = []
    for message in messages:
        if not isinstance(message.content, list):
            prepared.append(message)
            continue
        parts: list[Any] = []
        for part in message.content:
            if isinstance(part, ImageURLContentPart):
                url = (
                    part.image_url.url
                    if not isinstance(part.image_url, str)
                    else part.image_url
                )
                raw, mime = decode_media_url(
                    url,
                    max_bytes=config.max_image_bytes,
                    allow_remote=config.allow_remote_media,
                )
                if not mime.startswith("image/"):
                    raise ValueError(f"Expected image media, received {mime!r}")
                if not supports_images:
                    raise ValueError(
                        "The loaded model has no native image handler. Configure a compatible ARC_RUNTIME_MMPROJ_PATH and reload the runtime."
                    )
                parts.append(
                    ImageURLContentPart(
                        type="image_url",
                        image_url={
                            "url": to_data_url(raw, mime),
                            "detail": getattr(part.image_url, "detail", None),
                        },
                    )
                )
            elif isinstance(part, InputAudioContentPart):
                raw, mime = decode_media_url(
                    part.input_audio.data
                    if part.input_audio.data.startswith("data:")
                    else f"data:audio/{part.input_audio.format};base64,{part.input_audio.data}",
                    max_bytes=config.max_audio_bytes,
                )
                if not mime.startswith("audio/"):
                    raise ValueError(f"Expected audio media, received {mime!r}")
                if supports_audio:
                    # The backend adapter receives a standard OpenAI input_audio
                    # part. It can translate this to a model-specific payload.
                    encoded = base64.b64encode(raw).decode("ascii")
                    parts.append(
                        InputAudioContentPart(
                            type="input_audio",
                            input_audio={
                                "data": encoded,
                                "format": _format_from_mime(
                                    mime, part.input_audio.format
                                ),
                            },
                        )
                    )
                else:
                    transcript = _transcribe_audio(
                        raw,
                        config=config,
                        fallback=audio_fallback,
                        language=part.input_audio.language,
                    )
                    source_hash = hashlib.sha256(raw).hexdigest()[:16]
                    parts.append(
                        TextContentPart(
                            type="text",
                            text=(
                                f"[Audio transcript; engine=Moonshine CPU STT; "
                                f"format={_format_from_mime(mime)}; bytes={len(raw)}; "
                                f"source_sha256={source_hash}]\n"
                                f"{transcript or '[No speech recognized]'}"
                            ),
                        )
                    )
            elif isinstance(part, AudioURLContentPart):
                url = (
                    part.audio_url.url
                    if not isinstance(part.audio_url, str)
                    else part.audio_url
                )
                raw, mime = decode_media_url(
                    url,
                    max_bytes=config.max_audio_bytes,
                    allow_remote=config.allow_remote_media,
                )
                if not mime.startswith("audio/"):
                    raise ValueError(f"Expected audio media, received {mime!r}")
                if supports_audio:
                    native_url = to_data_url(raw, mime)
                    parts.append(
                        AudioURLContentPart(
                            type="audio_url",
                            audio_url={
                                "url": native_url,
                                "format": _format_from_mime(mime),
                            },
                        )
                    )
                else:
                    transcript = _transcribe_audio(
                        raw,
                        config=config,
                        fallback=audio_fallback,
                        language=(
                            part.audio_url.language
                            if not isinstance(part.audio_url, str)
                            else None
                        ),
                    )
                    source_hash = hashlib.sha256(raw).hexdigest()[:16]
                    parts.append(
                        TextContentPart(
                            type="text",
                            text=(
                                f"[Audio transcript; engine=Moonshine CPU STT; "
                                f"format={_format_from_mime(mime)}; bytes={len(raw)}; "
                                f"source_sha256={source_hash}]\n"
                                f"{transcript or '[No speech recognized]'}"
                            ),
                        )
                    )
            elif isinstance(part, VideoURLContentPart):
                url = (
                    part.video_url.url
                    if not isinstance(part.video_url, str)
                    else part.video_url
                )
                raw, mime = decode_media_url(
                    url,
                    max_bytes=config.max_video_bytes,
                    allow_remote=config.allow_remote_media,
                )
                if not mime.startswith("video/") and mime != "application/octet-stream":
                    raise ValueError(f"Expected video media, received {mime!r}")
                if supports_video:
                    # Native video adapters receive an ARC video_url part with
                    # validated inline media; prepare_messages() may map it to
                    # the backend's required token/payload structure.
                    fps = min(
                        part.video_url.fps
                        if not isinstance(part.video_url, str)
                        else config.video_fps,
                        float(config.video_fps),
                    )
                    max_frames = min(
                        part.video_url.max_frames
                        if not isinstance(part.video_url, str)
                        else config.video_max_frames,
                        int(config.video_max_frames),
                    )
                    parts.append(
                        VideoURLContentPart(
                            type="video_url",
                            video_url={
                                "url": to_data_url(raw, mime),
                                "fps": fps,
                                "max_frames": max_frames,
                            },
                        )
                    )
                else:
                    if not supports_images:
                        raise ValueError(
                            "This model has no native video support and no image projector for frame-based video processing."
                        )
                    fps = min(
                        part.video_url.fps
                        if not isinstance(part.video_url, str)
                        else config.video_fps,
                        float(config.video_fps),
                    )
                    max_frames = min(
                        part.video_url.max_frames
                        if not isinstance(part.video_url, str)
                        else config.video_max_frames,
                        int(config.video_max_frames),
                    )
                    frames, audio = _extract_video_frames(
                        raw, config=config, fps=fps, max_frames=max_frames
                    )
                    source_hash = hashlib.sha256(raw).hexdigest()[:16]
                    parts.append(
                        TextContentPart(
                            type="text",
                            text=(
                                f"[Video processed into {len(frames)} timestamped frames; "
                                f"fps={fps}; source_sha256={source_hash}]"
                            ),
                        )
                    )
                    for timestamp, frame in frames:
                        parts.append(
                            TextContentPart(
                                type="text", text=f"[Video frame at {timestamp:.2f}s]"
                            )
                        )
                        parts.append(
                            ImageURLContentPart(
                                type="image_url",
                                image_url={
                                    "url": to_data_url(frame, "image/jpeg"),
                                    "detail": "low",
                                },
                            )
                        )
                    if audio:
                        if supports_audio:
                            parts.append(
                                InputAudioContentPart(
                                    type="input_audio",
                                    input_audio={
                                        "data": base64.b64encode(audio).decode("ascii"),
                                        "format": "wav",
                                    },
                                )
                            )
                        elif audio_fallback.configured:
                            transcript = _transcribe_audio(
                                audio,
                                config=config,
                                fallback=audio_fallback,
                                language=(
                                    part.video_url.language
                                    if not isinstance(part.video_url, str)
                                    else None
                                ),
                            )
                            if transcript:
                                parts.append(
                                    TextContentPart(
                                        type="text",
                                        text=f"[Video audio transcript; engine=Moonshine CPU STT]\n{transcript}",
                                    )
                                )
                        else:
                            parts.append(
                                TextContentPart(
                                    type="text",
                                    text="[Video contains an audio track; transcription was skipped because native audio and Moonshine are unavailable.]",
                                )
                            )
            else:
                parts.append(part)
        prepared.append(message.model_copy(update={"content": parts}))
    return prepared


def messages_for_native_chat(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    """Convert typed messages to the structure MTMDChatHandler expects.

    llama.cpp's model-native Jinja templates expect tool-call arguments to be
    mappings. The OpenAI-compatible API stores them as JSON strings, so parse
    them before passing the conversation history to the native handler.
    """
    native_messages = [
        message.model_dump(exclude_none=True, mode="json") for message in messages
    ]

    for message in native_messages:
        for tool_call in message.get("tool_calls") or []:
            function = tool_call.get("function")
            if isinstance(function, dict):
                function["arguments"] = _safe_json_loads(function.get("arguments"))

    return native_messages
