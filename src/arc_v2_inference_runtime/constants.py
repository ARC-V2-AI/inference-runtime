from arc_v2_util.constants import Constant

ARC_RUNTIME_PORT = Constant(default=7842, type=int)
ARC_RUNTIME_DEBUG = Constant(default=True, type=bool)
ARC_RUNTIME_EMBEDDING_MODEL_PATH = Constant(default="", type=str)
ARC_RUNTIME_EMBEDDING_POOLING = Constant(default="last", type=str)
ARC_RUNTIME_FLASH_ATTN = Constant(default=True, type=bool)
ARC_RUNTIME_GEN_TIMEOUT_S = Constant(default=300.0, type=float)
ARC_RUNTIME_GRAMMAR_CONSTRAINED_TOOLS = Constant(default=False, type=bool)
ARC_RUNTIME_KV_CACHE_TYPE_K = Constant(default="f16", type=str)
ARC_RUNTIME_KV_CACHE_TYPE_V = Constant(default="f16", type=str)
ARC_RUNTIME_MODEL_PATH = Constant(
    default="~/arc/models/unsloth__Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf", type=str
).to_path()
ARC_RUNTIME_N_BATCH = Constant(default=256, type=int)
ARC_RUNTIME_N_CTX = Constant(default=8192, type=int)
ARC_RUNTIME_N_GPU_LAYERS = Constant(default="auto", type=str)
ARC_RUNTIME_N_THREADS = Constant(default=0, type=int)
ARC_RUNTIME_SAMPLING_MIN_P = Constant(default=0.0, type=float)
ARC_RUNTIME_SAMPLING_MIN_P_THINKING = Constant(default=0.0, type=float)
ARC_RUNTIME_SAMPLING_REPEAT_PENALTY = Constant(default=1.0, type=float)
ARC_RUNTIME_SAMPLING_TEMPERATURE = Constant(default=0.7, type=float)
ARC_RUNTIME_SAMPLING_TEMPERATURE_THINKING = Constant(default=0.6, type=float)
ARC_RUNTIME_SAMPLING_TOP_K = Constant(default=20, type=int)
ARC_RUNTIME_SAMPLING_TOP_K_THINKING = Constant(default=20, type=int)
ARC_RUNTIME_SAMPLING_TOP_P = Constant(default=0.8, type=float)
ARC_RUNTIME_SAMPLING_TOP_P_THINKING = Constant(default=0.95, type=float)
ARC_RUNTIME_STOP_SEQUENCES = Constant(default="", type=str)
ARC_RUNTIME_TOOL_PROTOCOL = Constant(default="auto", type=str)
ARC_RUNTIME_VERBOSE = Constant(default=False, type=bool)

# Token-aware context management.
ARC_RUNTIME_MAX_OUTPUT_TOKENS = Constant(default=3072, type=int)
ARC_RUNTIME_MAX_TOOL_CALL_TOKENS = Constant(default=4096, type=int)
ARC_RUNTIME_CONTEXT_SAFETY_MARGIN = Constant(default=16, type=int)

# Additional generation headroom reserved for model-native reasoning.
# These are per-request defaults; applications can select the effort through
# the SDK without restarting Runtime.
ARC_RUNTIME_REASONING_BUDGET_LOW = Constant(default=256, type=int)
ARC_RUNTIME_REASONING_BUDGET_MEDIUM = Constant(default=768, type=int)
ARC_RUNTIME_REASONING_BUDGET_HIGH = Constant(default=1536, type=int)


# Dedicated embedding model settings. Qwen3 Embedding requires last-token pooling.
ARC_RUNTIME_EMBEDDING_N_CTX = Constant(default=8192, type=int)
ARC_RUNTIME_EMBEDDING_N_BATCH = Constant(default=2048, type=int)
ARC_RUNTIME_EMBEDDING_N_GPU_LAYERS = Constant(default="auto", type=str)
ARC_RUNTIME_EMBEDDING_FORMAT = Constant(default="qwen3", type=str)
ARC_RUNTIME_EMBEDDING_FALLBACK_TO_CHAT = Constant(default=False, type=bool)
ARC_RUNTIME_EMBEDDING_NORMALIZE = Constant(default=True, type=bool)

# Optional multimodal model/projector configuration. The main model remains
# usable as a text model when no compatible projector is configured.
ARC_RUNTIME_FALLBACK_MODEL_PATH = Constant(default="", type=str)
ARC_RUNTIME_MMPROJ_PATH = Constant(default="", type=str)
ARC_RUNTIME_FALLBACK_MMPROJ_PATH = Constant(default="", type=str)
ARC_RUNTIME_MULTIMODAL_MODE = Constant(default="auto", type=str)
ARC_RUNTIME_MMPROJ_USE_GPU = Constant(default=True, type=bool)
ARC_RUNTIME_IMAGE_TOKEN_RESERVATION = Constant(default=1024, type=int)

# Media security and resource limits. Inline data URLs are supported by default;
# remote URLs are deliberately opt-in because handlers may fetch them.
ARC_RUNTIME_ALLOW_REMOTE_MEDIA = Constant(default=False, type=bool)
ARC_RUNTIME_MAX_IMAGE_BYTES = Constant(default=20 * 1024 * 1024, type=int)
ARC_RUNTIME_MAX_AUDIO_BYTES = Constant(default=100 * 1024 * 1024, type=int)
ARC_RUNTIME_MAX_VIDEO_BYTES = Constant(default=500 * 1024 * 1024, type=int)
ARC_RUNTIME_FFMPEG_PATH = Constant(default="ffmpeg", type=str)
ARC_RUNTIME_VIDEO_FPS = Constant(default=1.0, type=float)
ARC_RUNTIME_VIDEO_MAX_FRAMES = Constant(default=8, type=int)

# Optional manual Moonshine model override. Normally ARC downloads STT assets
# lazily, after the first audio request, into ARC_RUNTIME_AUDIO_MODEL_CACHE_PATH.
ARC_RUNTIME_MOONSHINE_MODEL_PATH = Constant(default="", type=str)
ARC_RUNTIME_MOONSHINE_MODEL_ARCH = Constant(default="tiny-streaming", type=str)
# Audio language and model lifecycle. The STT weights are downloaded on the
# first audio request and cached; this avoids delaying ARC service readiness.
ARC_RUNTIME_AUDIO_LANGUAGE = Constant(default="en", type=str)
ARC_RUNTIME_AUDIO_LANGUAGES = Constant(default="", type=str)
ARC_RUNTIME_AUDIO_MODEL_ARCH = Constant(default="tiny-streaming", type=str)
ARC_RUNTIME_AUDIO_MODEL_CACHE_PATH = Constant(
    default="~/.cache/arc/moonshine", type=str
)
ARC_RUNTIME_AUDIO_AUTO_DOWNLOAD = Constant(default=True, type=bool)

# Conservative context reservations for native non-text inputs (actual usage is backend-specific).
ARC_RUNTIME_AUDIO_TOKEN_RESERVATION = Constant(default=2048, type=int)
ARC_RUNTIME_VIDEO_TOKEN_RESERVATION = Constant(default=4096, type=int)

# Process-local inference-context and KV snapshot bounds.
ARC_RUNTIME_CONTEXT_SNAPSHOT_MAX_BYTES = Constant(default=2 * 1024**3, type=int)
ARC_RUNTIME_CONTEXT_IDLE_TTL_S = Constant(default=3600, type=int)
ARC_RUNTIME_CONTEXT_MESSAGES_MAX_BYTES = Constant(default=16 * 1024**2, type=int)
