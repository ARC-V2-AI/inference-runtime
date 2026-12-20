import logging
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import gguf

from arc_v2_inference_runtime.constants import (
    ARC_RUNTIME_ALLOW_REMOTE_MEDIA,
    ARC_RUNTIME_AUDIO_AUTO_DOWNLOAD,
    ARC_RUNTIME_AUDIO_LANGUAGE,
    ARC_RUNTIME_AUDIO_LANGUAGES,
    ARC_RUNTIME_AUDIO_MODEL_ARCH,
    ARC_RUNTIME_AUDIO_MODEL_CACHE_PATH,
    ARC_RUNTIME_AUDIO_TOKEN_RESERVATION,
    ARC_RUNTIME_CONTEXT_SAFETY_MARGIN,
    ARC_RUNTIME_CONTEXT_IDLE_TTL_S,
    ARC_RUNTIME_CONTEXT_MESSAGES_MAX_BYTES,
    ARC_RUNTIME_CONTEXT_SNAPSHOT_MAX_BYTES,
    ARC_RUNTIME_DEBUG,
    ARC_RUNTIME_EMBEDDING_FALLBACK_TO_CHAT,
    ARC_RUNTIME_EMBEDDING_FORMAT,
    ARC_RUNTIME_EMBEDDING_MODEL_PATH,
    ARC_RUNTIME_EMBEDDING_N_BATCH,
    ARC_RUNTIME_EMBEDDING_N_CTX,
    ARC_RUNTIME_EMBEDDING_N_GPU_LAYERS,
    ARC_RUNTIME_EMBEDDING_NORMALIZE,
    ARC_RUNTIME_EMBEDDING_POOLING,
    ARC_RUNTIME_FALLBACK_MMPROJ_PATH,
    ARC_RUNTIME_FALLBACK_MODEL_PATH,
    ARC_RUNTIME_FFMPEG_PATH,
    ARC_RUNTIME_FLASH_ATTN,
    ARC_RUNTIME_GEN_TIMEOUT_S,
    ARC_RUNTIME_GRAMMAR_CONSTRAINED_TOOLS,
    ARC_RUNTIME_IMAGE_TOKEN_RESERVATION,
    ARC_RUNTIME_KV_CACHE_TYPE_K,
    ARC_RUNTIME_KV_CACHE_TYPE_V,
    ARC_RUNTIME_MAX_AUDIO_BYTES,
    ARC_RUNTIME_MAX_IMAGE_BYTES,
    ARC_RUNTIME_MAX_OUTPUT_TOKENS,
    ARC_RUNTIME_MAX_TOOL_CALL_TOKENS,
    ARC_RUNTIME_REASONING_BUDGET_HIGH,
    ARC_RUNTIME_REASONING_BUDGET_LOW,
    ARC_RUNTIME_REASONING_BUDGET_MEDIUM,
    ARC_RUNTIME_MAX_VIDEO_BYTES,
    ARC_RUNTIME_MMPROJ_PATH,
    ARC_RUNTIME_MMPROJ_USE_GPU,
    ARC_RUNTIME_MODEL_PATH,
    ARC_RUNTIME_MOONSHINE_MODEL_ARCH,
    ARC_RUNTIME_MOONSHINE_MODEL_PATH,
    ARC_RUNTIME_MULTIMODAL_MODE,
    ARC_RUNTIME_N_BATCH,
    ARC_RUNTIME_N_CTX,
    ARC_RUNTIME_N_GPU_LAYERS,
    ARC_RUNTIME_N_THREADS,
    ARC_RUNTIME_SAMPLING_MIN_P,
    ARC_RUNTIME_SAMPLING_MIN_P_THINKING,
    ARC_RUNTIME_SAMPLING_REPEAT_PENALTY,
    ARC_RUNTIME_SAMPLING_TEMPERATURE,
    ARC_RUNTIME_SAMPLING_TEMPERATURE_THINKING,
    ARC_RUNTIME_SAMPLING_TOP_K,
    ARC_RUNTIME_SAMPLING_TOP_K_THINKING,
    ARC_RUNTIME_SAMPLING_TOP_P,
    ARC_RUNTIME_SAMPLING_TOP_P_THINKING,
    ARC_RUNTIME_STOP_SEQUENCES,
    ARC_RUNTIME_TOOL_PROTOCOL,
    ARC_RUNTIME_VERBOSE,
    ARC_RUNTIME_VIDEO_FPS,
    ARC_RUNTIME_VIDEO_MAX_FRAMES,
    ARC_RUNTIME_VIDEO_TOKEN_RESERVATION,
)

logger = logging.getLogger(__name__)
_POOLING_VALUES = {"unspecified", "mean", "cls", "last"}


def _free_vram_mb() -> int | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=5,
        )
        values = [int(x.strip()) for x in out.decode().splitlines() if x.strip()]
        return max(values) if values else None
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


def _gguf_layer_estimate(model_path: Path) -> tuple[int | None, float | None]:
    try:
        reader = gguf.GGUFReader(model_path)
        n_layers = None
        for field_name, field_ in reader.fields.items():
            if field_name.endswith("block_count"):
                n_layers = int(field_.parts[field_.data[0]][0])
                break
        if not n_layers:
            return None, None
        file_size = os.path.getsize(model_path)
        return n_layers, (file_size * 0.90) / n_layers
    except Exception:
        return None, None


def _auto_gpu_layers(model_path: Path) -> int:
    """Estimate primary-model GPU layers from currently free VRAM.

    This is retained for the primary chat model. Secondary models should use
    ``_auto_embedding_gpu_layers`` because they are loaded after the primary
    model and need to budget their own KV cache and compute buffers.
    """
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return -1
    free_mb = _free_vram_mb()
    if free_mb is None:
        return 0
    n_layers, bytes_per_layer = _gguf_layer_estimate(model_path)
    if not n_layers or not bytes_per_layer:
        return 0
    usable_bytes = free_mb * 1024 * 1024 * 0.60
    return max(0, min(int(usable_bytes // bytes_per_layer), n_layers))


def _gguf_int(reader: gguf.GGUFReader, key: str) -> int | None:
    """Read a scalar integer metadata field from a GGUF file."""
    field = reader.fields.get(key)
    if field is None:
        return None
    try:
        value = field.parts[field.data[0]][0]
        if hasattr(value, "item"):
            value = value.item()
        return int(value)
    except (IndexError, TypeError, ValueError, AttributeError):
        return None


def _embedding_memory_profile(
    model_path: Path,
    *,
    n_ctx: int,
    n_batch: int,
) -> tuple[int, float, float, float, float] | None:
    """Return layer count and per-layer weight/KV/compute plus fixed bytes.

    KV cache uses F16 (2 bytes/value), which is llama.cpp's default for this
    independent embedding context. The compute-buffer coefficient is a
    conservative heuristic calibrated against llama.cpp's reported buffer
    sizes; it scales with both batch size and hidden width.
    """
    n_layers, bytes_per_layer = _gguf_layer_estimate(model_path)
    if not n_layers or not bytes_per_layer:
        return None

    try:
        reader = gguf.GGUFReader(model_path)
        block_key = next(key for key in reader.fields if key.endswith(".block_count"))
        architecture = block_key.rsplit(".", 1)[0]
        kv_heads = _gguf_int(reader, f"{architecture}.attention.head_count_kv")
        key_length = _gguf_int(reader, f"{architecture}.attention.key_length")
        value_length = _gguf_int(reader, f"{architecture}.attention.value_length")
        embedding_length = _gguf_int(reader, f"{architecture}.embedding_length")
        attention_heads = _gguf_int(reader, f"{architecture}.attention.head_count")

        if not embedding_length:
            embedding_length = 1024

        if not key_length or not value_length:
            # Some GGUF architectures omit explicit head dimensions. Derive
            # a fallback from hidden width and attention-head count.
            head_dim = (
                max(1, embedding_length // attention_heads) if attention_heads else 128
            )
            key_length = key_length or head_dim
            value_length = value_length or head_dim

        if not kv_heads:
            kv_heads = attention_heads or 8

        kv_bytes_per_layer = (
            max(1, n_ctx) * kv_heads * (key_length + value_length) * 2  # F16 KV cache
        )
    except Exception:
        # Conservative fallback for models whose GGUF metadata is incomplete.
        # This deliberately overestimates KV usage rather than overcommitting VRAM.
        context_scale = max(1.0, n_ctx / 8192.0)
        kv_bytes_per_layer = max(64 * 1024**2, bytes_per_layer * 2.5) * context_scale
        embedding_length = 1024

    # llama.cpp's measured CUDA compute buffer for Qwen3-Embedding-0.6B is
    # about 11.5 MiB/layer at n_batch=2048 and hidden width=1024. Use 6 bytes
    # per batch-token-hidden element as a conservative planning coefficient.
    compute_bytes_per_layer = max(1, n_batch) * embedding_length * 6

    file_size = model_path.stat().st_size
    # Reserve non-repeating tensors (token embeddings/output/projection) and a
    # small fixed graph/runtime overhead in addition to the per-layer costs.
    fixed_bytes = max(64 * 1024**2, file_size * 0.10) + 64 * 1024**2

    return (
        n_layers,
        float(bytes_per_layer),
        float(kv_bytes_per_layer),
        float(compute_bytes_per_layer),
        float(fixed_bytes),
    )


def _auto_embedding_gpu_layers(
    model_path: Path,
    *,
    n_ctx: int = 8192,
    n_batch: int = 2048,
    memory_budget_fraction: float = 0.30,
) -> int:
    """Estimate safe GPU layers for a secondary embedding model.

    Unlike the primary-model estimator, this accounts for model weights, the
    per-GPU-layer KV cache, batch-dependent compute buffers, non-layer tensors,
    and safety headroom. It is called immediately before the embedding model is
    loaded, so free VRAM already reflects the primary model and mmproj.
    """
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return -1

    free_mb = _free_vram_mb()
    if free_mb is None or free_mb <= 0:
        logger.warning("Cannot determine free VRAM; placing embedding model on CPU")
        return 0

    profile = _embedding_memory_profile(
        model_path,
        n_ctx=n_ctx,
        n_batch=n_batch,
    )
    if profile is None:
        logger.warning(
            "Cannot read GGUF memory metadata for %s; placing embedding model on CPU",
            model_path,
        )
        return 0

    n_layers, weight_per_layer, kv_per_layer, compute_per_layer, fixed_bytes = profile
    budget_bytes = free_mb * 1024**2 * memory_budget_fraction
    per_layer_bytes = weight_per_layer + kv_per_layer + compute_per_layer
    available_for_layers = budget_bytes - fixed_bytes
    if available_for_layers <= 0 or per_layer_bytes <= 0:
        return 0

    layers = min(n_layers, int(available_for_layers // per_layer_bytes))
    logger.info(
        "Embedding GPU estimate: free=%d MiB budget=%.0f MiB "
        "weights/layer=%.1f MiB kv/layer=%.1f MiB compute/layer=%.1f MiB "
        "fixed=%.1f MiB selected_layers=%d/%d",
        free_mb,
        budget_bytes / 1024**2,
        weight_per_layer / 1024**2,
        kv_per_layer / 1024**2,
        compute_per_layer / 1024**2,
        fixed_bytes / 1024**2,
        layers,
        n_layers,
    )
    return max(0, layers)


@dataclass
class EngineConfig:
    model_path: Path
    fallback_model_path: Path | None = None
    mmproj_path: Path | None = None
    fallback_mmproj_path: Path | None = None
    multimodal_mode: str = "auto"  # "auto" | "required" | "off"
    mmproj_use_gpu: bool = True
    image_token_reservation: int = 1024
    audio_token_reservation: int = 2048
    video_token_reservation: int = 4096
    allow_remote_media: bool = False
    max_image_bytes: int = 20 * 1024 * 1024
    max_audio_bytes: int = 100 * 1024 * 1024
    max_video_bytes: int = 500 * 1024 * 1024
    ffmpeg_path: str = "ffmpeg"
    video_fps: float = 1.0
    video_max_frames: int = 8
    moonshine_model_path: Path | None = None
    moonshine_model_arch: str = "tiny-streaming"
    audio_language: str = "en"
    audio_languages: tuple[str, ...] = ("en",)
    audio_model_arch: str = "tiny-streaming"
    audio_model_cache_path: Path = Path.home() / ".cache/arc/moonshine"
    audio_auto_download: bool = True
    n_ctx: int = 4096
    n_threads: int | None = None
    # NOTE: prefer a power-of-2 batch size (256/512/1024) for prompt-processing
    # throughput. A non-power-of-2 value (e.g. 225) works but is suboptimal.
    n_batch: int = 256
    n_gpu_layers: int = 0
    embedding_pooling: str = "last"
    generation_timeout_s: float = 120.0
    verbose: bool = False
    tool_protocol: str = "auto"
    stop_sequences: list[str] = field(default_factory=list)

    # --- Performance ---
    # Both require a llama-cpp-python build with the corresponding llama.cpp
    # features compiled in. The engine falls back gracefully (with a logged
    # warning) if the installed version doesn't support these constructor
    # kwargs, so it's safe to leave these on by default.
    flash_attn: bool = True
    kv_cache_type_k: str = "f16"  # "f16" | "q8_0" | "q4_0"
    kv_cache_type_v: str = "f16"

    # --- Dedicated embedding model ---
    # Dedicated embedding models are lazy-loaded. Do not duplicate the chat model
    # unless ARC_RUNTIME_EMBEDDING_FALLBACK_TO_CHAT=true is explicitly requested.
    embedding_model_path: Path | None = None
    embedding_n_ctx: int = 8192
    embedding_n_batch: int = 2048
    embedding_n_gpu_layers: str = "auto"
    embedding_format: str = "qwen3"  # "qwen3" | "plain"
    embedding_normalize: bool = True
    embedding_fallback_to_chat: bool = False

    # --- Context ---
    max_output_tokens: int = 3072
    # Tool calls often contain complete source files or other large values.
    # Their budget is independent from ordinary assistant prose.
    max_tool_call_tokens: int = 4096
    reasoning_budget_low: int = 256
    reasoning_budget_medium: int = 768
    reasoning_budget_high: int = 1536
    context_safety_margin_tokens: int = 16
    context_snapshot_max_bytes: int = 2 * 1024**3
    context_idle_ttl_s: int = 3600
    context_messages_max_bytes: int = 16 * 1024**2

    # --- Sampling defaults ---
    # Used whenever a request doesn't set its own value. Thinking vs
    # non-thinking defaults differ, matching Qwen3's own recommended sampler
    # settings per mode (thinking mode wants a tighter, more deterministic
    # sampler than freeform chat).
    sampling_temperature_thinking: float = 0.6
    sampling_top_p_thinking: float = 0.95
    sampling_top_k_thinking: int = 20
    sampling_min_p_thinking: float = 0.0
    sampling_temperature: float = 0.7
    sampling_top_p: float = 0.8
    sampling_top_k: int = 20
    sampling_min_p: float = 0.0
    # Applied unconditionally: llama.cpp's own default (1.0) is "off", which
    # is the single biggest reason quantized models loop/repeat in long
    # agentic tool sessions.
    sampling_repeat_penalty: float = 1.1

    # --- Reliability ---
    # Constrains native tool-call output (qwen_xml / tagged_json) to
    # well-formed structure via a GBNF grammar built from the request's own
    # tool list. This does not fight the model's native format -- it enforces
    # the same structure the prompt already asks for -- so it doesn't add
    # meaningful latency, it just prevents malformed/incomplete calls.
    grammar_constrained_tools: bool = False

    # --- Debugging ---
    # Flips the engine + parser loggers to DEBUG so you can trace protocol
    # detection, rendered prompts, and parser state transitions without
    # touching your global logging config.
    debug_trace: bool = False

    @classmethod
    def from_env(cls) -> "EngineConfig":
        model_path = ARC_RUNTIME_MODEL_PATH
        if not model_path:
            raise RuntimeError(
                "ARC_RUNTIME_MODEL_PATH is not set. Point it at a local .gguf file."
            )

        if not model_path.is_file():
            raise RuntimeError(f"ARC_RUNTIME_MODEL_PATH does not exist: {model_path}")

        def optional_path(raw: str, variable: str) -> Path | None:
            if not raw.strip():
                return None
            candidate = Path(os.path.expandvars(os.path.expanduser(raw.strip())))
            if not candidate.is_file() and not candidate.is_dir():
                raise RuntimeError(f"{variable} does not exist: {candidate}")
            return candidate

        fallback_model_path = optional_path(
            str(ARC_RUNTIME_FALLBACK_MODEL_PATH.value),
            "ARC_RUNTIME_FALLBACK_MODEL_PATH",
        )
        mmproj_path = optional_path(
            str(ARC_RUNTIME_MMPROJ_PATH.value), "ARC_RUNTIME_MMPROJ_PATH"
        )
        fallback_mmproj_path = optional_path(
            str(ARC_RUNTIME_FALLBACK_MMPROJ_PATH.value),
            "ARC_RUNTIME_FALLBACK_MMPROJ_PATH",
        )
        moonshine_model_path = optional_path(
            str(ARC_RUNTIME_MOONSHINE_MODEL_PATH.value),
            "ARC_RUNTIME_MOONSHINE_MODEL_PATH",
        )
        audio_language = (
            str(ARC_RUNTIME_AUDIO_LANGUAGE.value).strip().lower().replace("_", "-")
        )
        audio_language = audio_language.split("-", 1)[0]
        if not audio_language or audio_language == "auto":
            raise RuntimeError(
                "ARC_RUNTIME_AUDIO_LANGUAGE must be a specific language code such as 'en' or 'de'; "
                "Moonshine uses language-specific models and does not auto-detect language."
            )
        raw_audio_languages = str(ARC_RUNTIME_AUDIO_LANGUAGES.value).strip()
        audio_languages = tuple(
            dict.fromkeys(
                [
                    item.strip().lower().replace("_", "-").split("-", 1)[0]
                    for item in raw_audio_languages.split(",")
                    if item.strip()
                ]
                + [audio_language]
            )
        )
        supported_audio_languages = {
            "en",
            "de",
            "es",
            "ar",
            "ja",
            "zh",
            "tl",
            "vi",
            "ko",
            "uk",
        }
        invalid_audio_languages = [
            item for item in audio_languages if item not in supported_audio_languages
        ]
        if invalid_audio_languages:
            raise RuntimeError(
                "Unsupported Moonshine STT language code(s): "
                f"{', '.join(invalid_audio_languages)}. Supported codes: "
                f"{', '.join(sorted(supported_audio_languages))}."
            )
        audio_model_arch = (
            str(ARC_RUNTIME_AUDIO_MODEL_ARCH.value).strip().lower().replace("_", "-")
        )
        supported_audio_arches = {
            "tiny",
            "base",
            "tiny-streaming",
            "base-streaming",
            "small-streaming",
            "medium-streaming",
        }
        if audio_model_arch not in supported_audio_arches:
            raise RuntimeError(
                "ARC_RUNTIME_AUDIO_MODEL_ARCH must be tiny, base, tiny-streaming, "
                "base-streaming, small-streaming, or medium-streaming."
            )
        moonshine_model_arch = (
            str(ARC_RUNTIME_MOONSHINE_MODEL_ARCH.value)
            .strip()
            .lower()
            .replace("_", "-")
        )
        if moonshine_model_arch not in supported_audio_arches:
            raise RuntimeError(
                "ARC_RUNTIME_MOONSHINE_MODEL_ARCH must be tiny, base, tiny-streaming, "
                "base-streaming, small-streaming, or medium-streaming."
            )
        audio_model_cache_path = Path(
            os.path.expandvars(
                os.path.expanduser(
                    str(ARC_RUNTIME_AUDIO_MODEL_CACHE_PATH.value).strip()
                )
            )
        ).resolve()
        if fallback_model_path is not None and not fallback_model_path.is_file():
            raise RuntimeError(
                "ARC_RUNTIME_FALLBACK_MODEL_PATH must point to a GGUF file"
            )
        if mmproj_path is not None and not mmproj_path.is_file():
            raise RuntimeError("ARC_RUNTIME_MMPROJ_PATH must point to a projector file")
        if fallback_mmproj_path is not None and not fallback_mmproj_path.is_file():
            raise RuntimeError(
                "ARC_RUNTIME_FALLBACK_MMPROJ_PATH must point to a projector file"
            )
        if moonshine_model_path is not None and not moonshine_model_path.is_dir():
            raise RuntimeError(
                "ARC_RUNTIME_MOONSHINE_MODEL_PATH must point to a model directory"
            )

        multimodal_mode = str(ARC_RUNTIME_MULTIMODAL_MODE.value).strip().lower()
        if multimodal_mode not in {"auto", "required", "off"}:
            raise RuntimeError(
                "ARC_RUNTIME_MULTIMODAL_MODE must be 'auto', 'required', or 'off'"
            )
        if (
            min(
                int(ARC_RUNTIME_IMAGE_TOKEN_RESERVATION.value),
                int(ARC_RUNTIME_AUDIO_TOKEN_RESERVATION.value),
                int(ARC_RUNTIME_VIDEO_TOKEN_RESERVATION.value),
            )
            < 1
        ):
            raise RuntimeError(
                "All ARC_RUNTIME_*_TOKEN_RESERVATION settings must be positive"
            )
        if (
            min(
                int(ARC_RUNTIME_MAX_IMAGE_BYTES.value),
                int(ARC_RUNTIME_MAX_AUDIO_BYTES.value),
                int(ARC_RUNTIME_MAX_VIDEO_BYTES.value),
            )
            < 1
        ):
            raise RuntimeError("All ARC_RUNTIME_MAX_*_BYTES settings must be positive")
        if not 0.1 <= float(ARC_RUNTIME_VIDEO_FPS.value) <= 2.0:
            raise RuntimeError("ARC_RUNTIME_VIDEO_FPS must be between 0.1 and 2.0")
        if not 1 <= int(ARC_RUNTIME_VIDEO_MAX_FRAMES.value) <= 32:
            raise RuntimeError("ARC_RUNTIME_VIDEO_MAX_FRAMES must be between 1 and 32")

        gpu_env = ARC_RUNTIME_N_GPU_LAYERS.value
        gpu_layers = (
            _auto_gpu_layers(model_path)
            if gpu_env.strip().lower() == "auto"
            else int(gpu_env)
        )

        # NOTE: N_THREADS = 0 means let llama.cpp decide
        threads = (
            int(ARC_RUNTIME_N_THREADS.value)
            if ARC_RUNTIME_N_THREADS.value != 0
            else None
        )

        # NOTE: STOP_SEQUENCE is a list of comma separated values like <|im_end|>,<|endoftext|>
        stops = [s for s in ARC_RUNTIME_STOP_SEQUENCES.value.split(",") if s.strip()]

        embedding_model_path = (
            None
            if ARC_RUNTIME_EMBEDDING_MODEL_PATH.value == ""
            else Path(
                os.path.expandvars(
                    os.path.expanduser(ARC_RUNTIME_EMBEDDING_MODEL_PATH.value)
                )
            )
        )

        if embedding_model_path is not None and not embedding_model_path.is_file():
            raise RuntimeError(
                f"ARC_RUNTIME_EMBEDDING_MODEL_PATH does not exist: {embedding_model_path}"
            )

        if ARC_RUNTIME_N_CTX.value < 256:
            raise RuntimeError("ARC_RUNTIME_N_CTX must be at least 256")
        if ARC_RUNTIME_MAX_OUTPUT_TOKENS.value < 1:
            raise RuntimeError("ARC_RUNTIME_MAX_OUTPUT_TOKENS must be positive")
        if ARC_RUNTIME_MAX_TOOL_CALL_TOKENS.value < 1:
            raise RuntimeError("ARC_RUNTIME_MAX_TOOL_CALL_TOKENS must be positive")
        reasoning_budgets = {
            "ARC_RUNTIME_REASONING_BUDGET_LOW": ARC_RUNTIME_REASONING_BUDGET_LOW.value,
            "ARC_RUNTIME_REASONING_BUDGET_MEDIUM": ARC_RUNTIME_REASONING_BUDGET_MEDIUM.value,
            "ARC_RUNTIME_REASONING_BUDGET_HIGH": ARC_RUNTIME_REASONING_BUDGET_HIGH.value,
        }
        if any(value < 0 for value in reasoning_budgets.values()):
            raise RuntimeError("ARC_RUNTIME_REASONING_BUDGET_* values cannot be negative")
        if ARC_RUNTIME_CONTEXT_SAFETY_MARGIN.value < 0:
            raise RuntimeError("ARC_RUNTIME_CONTEXT_SAFETY_MARGIN cannot be negative")
        if ARC_RUNTIME_CONTEXT_SNAPSHOT_MAX_BYTES.value < 1:
            raise RuntimeError("ARC_RUNTIME_CONTEXT_SNAPSHOT_MAX_BYTES must be positive")
        if ARC_RUNTIME_CONTEXT_IDLE_TTL_S.value < 60:
            raise RuntimeError("ARC_RUNTIME_CONTEXT_IDLE_TTL_S must be at least 60 seconds")
        if ARC_RUNTIME_CONTEXT_MESSAGES_MAX_BYTES.value < 1024:
            raise RuntimeError("ARC_RUNTIME_CONTEXT_MESSAGES_MAX_BYTES must be at least 1024 bytes")
        if (
            ARC_RUNTIME_MAX_TOOL_CALL_TOKENS.value
            + ARC_RUNTIME_CONTEXT_SAFETY_MARGIN.value
            >= ARC_RUNTIME_N_CTX.value
        ):
            raise RuntimeError(
                "ARC_RUNTIME_MAX_TOOL_CALL_TOKENS plus the context safety margin "
                "must be smaller than ARC_RUNTIME_N_CTX"
            )
        if ARC_RUNTIME_EMBEDDING_N_CTX.value < 1:
            raise RuntimeError("ARC_RUNTIME_EMBEDDING_N_CTX must be positive")
        if ARC_RUNTIME_EMBEDDING_N_BATCH.value < 1:
            raise RuntimeError("ARC_RUNTIME_EMBEDDING_N_BATCH must be positive")
        if ARC_RUNTIME_EMBEDDING_FORMAT.value.strip().lower() not in {"qwen3", "plain"}:
            raise RuntimeError(
                "ARC_RUNTIME_EMBEDDING_FORMAT must be 'qwen3' or 'plain'"
            )
        if ARC_RUNTIME_EMBEDDING_POOLING.value.strip().lower() not in _POOLING_VALUES:
            raise RuntimeError(
                "ARC_RUNTIME_EMBEDDING_POOLING must be one of: unspecified, mean, cls, last"
            )
        if (
            ARC_RUNTIME_EMBEDDING_FORMAT.value.strip().lower() == "qwen3"
            and ARC_RUNTIME_EMBEDDING_POOLING.value.strip().lower() != "last"
        ):
            raise RuntimeError(
                "Qwen3-Embedding requires ARC_RUNTIME_EMBEDDING_POOLING=last"
            )

        # Convert ARC Constant wrappers into native Python values at the
        # configuration boundary. In particular, string-valued Constants are
        # not necessarily instances of builtins.str and cannot safely be
        # serialized by Starlette's JSONResponse.
        return cls(
            model_path=Path(model_path),
            fallback_model_path=fallback_model_path,
            mmproj_path=mmproj_path,
            fallback_mmproj_path=fallback_mmproj_path,
            multimodal_mode=multimodal_mode,
            mmproj_use_gpu=bool(ARC_RUNTIME_MMPROJ_USE_GPU.value),
            image_token_reservation=int(ARC_RUNTIME_IMAGE_TOKEN_RESERVATION.value),
            audio_token_reservation=int(ARC_RUNTIME_AUDIO_TOKEN_RESERVATION.value),
            video_token_reservation=int(ARC_RUNTIME_VIDEO_TOKEN_RESERVATION.value),
            allow_remote_media=bool(ARC_RUNTIME_ALLOW_REMOTE_MEDIA.value),
            max_image_bytes=int(ARC_RUNTIME_MAX_IMAGE_BYTES.value),
            max_audio_bytes=int(ARC_RUNTIME_MAX_AUDIO_BYTES.value),
            max_video_bytes=int(ARC_RUNTIME_MAX_VIDEO_BYTES.value),
            ffmpeg_path=str(ARC_RUNTIME_FFMPEG_PATH.value),
            video_fps=float(ARC_RUNTIME_VIDEO_FPS.value),
            video_max_frames=int(ARC_RUNTIME_VIDEO_MAX_FRAMES.value),
            moonshine_model_path=moonshine_model_path,
            moonshine_model_arch=moonshine_model_arch,
            audio_language=audio_language,
            audio_languages=audio_languages,
            audio_model_arch=audio_model_arch,
            audio_model_cache_path=audio_model_cache_path,
            audio_auto_download=bool(ARC_RUNTIME_AUDIO_AUTO_DOWNLOAD.value),
            n_ctx=int(ARC_RUNTIME_N_CTX.value),
            n_threads=threads,
            n_batch=int(ARC_RUNTIME_N_BATCH.value),
            n_gpu_layers=int(gpu_layers),
            embedding_pooling=str(ARC_RUNTIME_EMBEDDING_POOLING.value).strip().lower(),
            generation_timeout_s=float(ARC_RUNTIME_GEN_TIMEOUT_S.value),
            verbose=bool(ARC_RUNTIME_VERBOSE.value),
            tool_protocol=str(ARC_RUNTIME_TOOL_PROTOCOL.value).strip().lower(),
            stop_sequences=[str(item) for item in stops],
            flash_attn=bool(ARC_RUNTIME_FLASH_ATTN.value),
            kv_cache_type_k=str(ARC_RUNTIME_KV_CACHE_TYPE_K.value).strip().lower(),
            kv_cache_type_v=str(ARC_RUNTIME_KV_CACHE_TYPE_V.value).strip().lower(),
            embedding_model_path=embedding_model_path,
            embedding_n_ctx=int(ARC_RUNTIME_EMBEDDING_N_CTX.value),
            embedding_n_batch=int(ARC_RUNTIME_EMBEDDING_N_BATCH.value),
            embedding_n_gpu_layers=str(ARC_RUNTIME_EMBEDDING_N_GPU_LAYERS.value)
            .strip()
            .lower(),
            embedding_format=str(ARC_RUNTIME_EMBEDDING_FORMAT.value).strip().lower(),
            embedding_normalize=bool(ARC_RUNTIME_EMBEDDING_NORMALIZE.value),
            embedding_fallback_to_chat=bool(
                ARC_RUNTIME_EMBEDDING_FALLBACK_TO_CHAT.value
            ),
            max_output_tokens=int(ARC_RUNTIME_MAX_OUTPUT_TOKENS.value),
            max_tool_call_tokens=int(ARC_RUNTIME_MAX_TOOL_CALL_TOKENS.value),
            reasoning_budget_low=int(ARC_RUNTIME_REASONING_BUDGET_LOW.value),
            reasoning_budget_medium=int(ARC_RUNTIME_REASONING_BUDGET_MEDIUM.value),
            reasoning_budget_high=int(ARC_RUNTIME_REASONING_BUDGET_HIGH.value),
            context_safety_margin_tokens=int(ARC_RUNTIME_CONTEXT_SAFETY_MARGIN.value),
            context_snapshot_max_bytes=int(ARC_RUNTIME_CONTEXT_SNAPSHOT_MAX_BYTES.value),
            context_idle_ttl_s=int(ARC_RUNTIME_CONTEXT_IDLE_TTL_S.value),
            context_messages_max_bytes=int(ARC_RUNTIME_CONTEXT_MESSAGES_MAX_BYTES.value),
            sampling_temperature_thinking=float(
                ARC_RUNTIME_SAMPLING_TEMPERATURE_THINKING.value
            ),
            sampling_top_p_thinking=float(ARC_RUNTIME_SAMPLING_TOP_P_THINKING.value),
            sampling_top_k_thinking=int(ARC_RUNTIME_SAMPLING_TOP_K_THINKING.value),
            sampling_min_p_thinking=float(ARC_RUNTIME_SAMPLING_MIN_P_THINKING.value),
            sampling_temperature=float(ARC_RUNTIME_SAMPLING_TEMPERATURE.value),
            sampling_top_p=float(ARC_RUNTIME_SAMPLING_TOP_P.value),
            sampling_top_k=int(ARC_RUNTIME_SAMPLING_TOP_K.value),
            sampling_min_p=float(ARC_RUNTIME_SAMPLING_MIN_P.value),
            sampling_repeat_penalty=float(ARC_RUNTIME_SAMPLING_REPEAT_PENALTY.value),
            grammar_constrained_tools=bool(ARC_RUNTIME_GRAMMAR_CONSTRAINED_TOOLS.value),
            debug_trace=bool(ARC_RUNTIME_DEBUG.value),
        )
