from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class ToolFunction(BaseModel):
    name: str
    description: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class Tool(BaseModel):
    type: Literal["function"] = "function"
    function: ToolFunction


class ToolCallFunction(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ToolCallFunctionDelta(BaseModel):
    name: str | None = None
    arguments: str | None = None


class ToolCallDelta(BaseModel):
    index: int = 0
    id: str | None = None
    type: Literal["function"] | None = None
    function: ToolCallFunctionDelta | None = None


class TextContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["text"]
    text: str


class ImageURL(BaseModel):
    model_config = ConfigDict(extra="allow")
    url: str
    detail: Literal["auto", "low", "high"] | None = None


class ImageURLContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["image_url"]
    image_url: ImageURL | str

    @model_validator(mode="before")
    @classmethod
    def normalize_image_url(cls, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("image_url"), str):
            value = {**value, "image_url": {"url": value["image_url"]}}
        return value


class InputAudio(BaseModel):
    model_config = ConfigDict(extra="allow")
    data: str
    format: str = "wav"
    # ARC extension: tells language-specific STT which model to use.
    language: str | None = None


class AudioSpeechRequest(BaseModel):
    """Text-to-speech request; audio is synthesized locally by the Runtime."""

    model_config = ConfigDict(extra="forbid")
    input: str = Field(min_length=1, max_length=20_000)
    language: str | None = None
    voice: str | None = None
    response_format: Literal["wav", "pcm"] = "wav"
    stream: bool = False


class AudioTranscriptionRequest(BaseModel):
    """Audio-to-text request; payload is base64-encoded audio file bytes."""

    model_config = ConfigDict(extra="forbid")
    audio: str = Field(min_length=1, max_length=28_000_000)
    language: str | None = Field(default=None, max_length=16)
    architecture: Literal["tiny", "base", "tiny-streaming", "base-streaming", "small-streaming", "medium-streaming"] | None = None
    filename: str | None = Field(default=None, max_length=255)


class InputAudioContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["input_audio"]
    input_audio: InputAudio


class AudioURL(BaseModel):
    model_config = ConfigDict(extra="allow")
    url: str
    format: str | None = None
    # ARC extension: tells language-specific STT which model to use.
    language: str | None = None


class AudioURLContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["audio_url"]
    audio_url: AudioURL | str

    @model_validator(mode="before")
    @classmethod
    def normalize_audio_url(cls, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("audio_url"), str):
            value = {**value, "audio_url": {"url": value["audio_url"]}}
        return value


class VideoURL(BaseModel):
    model_config = ConfigDict(extra="allow")
    url: str
    fps: float = Field(default=1.0, gt=0.0, le=2.0)
    max_frames: int = Field(default=8, ge=1, le=32)
    # ARC extension used for speech tracks extracted from videos.
    language: str | None = None


class VideoURLContentPart(BaseModel):
    """ARC extension: a video URL/data URL sampled into timestamped frames."""

    model_config = ConfigDict(extra="allow")
    type: Literal["video_url"]
    video_url: VideoURL | str

    @model_validator(mode="before")
    @classmethod
    def normalize_video_url(cls, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("video_url"), str):
            value = {**value, "video_url": {"url": value["video_url"]}}
        return value


ContentPart = Annotated[
    TextContentPart
    | ImageURLContentPart
    | InputAudioContentPart
    | AudioURLContentPart
    | VideoURLContentPart,
    Field(discriminator="type"),
]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[ContentPart] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    reasoning_content: str | None = None
    audio: dict[str, Any] | None = None
    audio_transcript: str | None = None
    tool_calls: list[ToolCall] | None = None


def normalize_system_message_order(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Move system instructions to the front and merge them into one message.

    Several model-native chat templates only support a single system message,
    and require it to be the first message. Keep the relative order of every
    non-system message unchanged.
    """
    system_messages = [message for message in messages if message.role == "system"]
    if not system_messages:
        return messages

    if len(system_messages) == 1:
        system_message = system_messages[0]
    else:
        contents = [message.content for message in system_messages]
        if all(content is None or isinstance(content, str) for content in contents):
            text_parts = [content for content in contents if content]
            merged_content: str | list[ContentPart] | None = (
                "\n\n".join(text_parts) if text_parts else None
            )
        else:
            merged_parts: list[ContentPart] = []
            for content in contents:
                if content is None or content == "" or content == []:
                    continue
                if merged_parts:
                    merged_parts.append(TextContentPart(type="text", text="\n\n"))
                if isinstance(content, str):
                    merged_parts.append(TextContentPart(type="text", text=content))
                else:
                    merged_parts.extend(content)
            merged_content = merged_parts or None

        # Preserve the first system message's metadata while combining its
        # instruction content with the remaining system messages.
        system_message = system_messages[0].model_copy(
            update={"content": merged_content}
        )

    remaining_messages = [
        message for message in messages if message.role != "system"
    ]
    return [system_message, *remaining_messages]


ReasoningEffort = Literal["auto", "none", "low", "medium", "high", "on"]


class ToolChoiceFunction(BaseModel):
    name: str


class NamedToolChoice(BaseModel):
    type: Literal["function"] = "function"
    function: ToolChoiceFunction


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    # `max_tokens` and `max_completion_tokens` are accepted for OpenAI SDK
    # compatibility; the runtime keeps one internal field name.
    max_output_tokens: int | None = Field(
        default=None,
        ge=1,
        validation_alias=AliasChoices(
            "max_output_tokens", "max_tokens", "max_completion_tokens"
        ),
    )
    model: str | None = None
    # OpenAI-compatible default is non-streaming; clients opt into SSE explicitly.
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stop: list[str] = Field(default_factory=list)
    response_format: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    context_limit: int | None = Field(default=None, ge=256)
    context_overflow: Literal["reject", "truncate"] = "truncate"

    @field_validator("stop", mode="before")
    @classmethod
    def normalize_stop_sequences(cls, value: Any) -> Any:
        # OpenAI accepts either one stop string or a list of stop strings.
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return value


class ChatRequest(GenerationRequest):
    # Empty deltas are valid only when the caller supplies an existing retained
    # Runtime context; the API layer rejects them for stateless chat requests.
    messages: list[ChatMessage] = Field(default_factory=list)
    tools: list[Tool] = Field(default_factory=list)
    # Tool calls may transport complete source files; this budget is distinct
    # from ordinary prose output.
    max_tool_call_tokens: int | None = Field(default=None, ge=1)
    tool_choice: Literal["auto", "none", "required"] | NamedToolChoice | None = None
    # Keep generic OpenAI clients on ordinary answer text unless reasoning is requested.
    reasoning_effort: ReasoningEffort = "none"

    @field_validator("messages")
    @classmethod
    def normalize_system_messages(cls, messages: list[ChatMessage]) -> list[ChatMessage]:
        return normalize_system_message_order(messages)


class CompletionRequest(GenerationRequest):
    prompt: str


class RuntimeContextCreateRequest(BaseModel):
    """Create a process-local inference context with optional trusted messages."""

    messages: list[ChatMessage] = Field(default_factory=list)


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    input_type: Literal["raw", "query", "document"] = "raw"
    instruction: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TokenizeRequest(BaseModel):
    input: str | list[str]
    include_tokens: bool = False
    add_bos: bool = False
    special: bool = True


class ContentProcessRequest(BaseModel):
    """Deterministic runtime-side content preparation.

    Semantic document compression and AST-aware code processing remain
    client-side responsibilities; this endpoint provides safe, repeatable
    normalization, deduplication and extractive filtering primitives.
    """

    content: str | None = None
    file_base64: str | None = None
    filename: str | None = Field(default=None, max_length=255)
    mime_type: str | None = Field(default=None, max_length=128)
    content_type: Literal["text", "markdown", "json", "code", "csv", "tsv"] = "text"
    profile: Literal["general", "agent", "code", "structured"] = "general"
    compression_level: int = Field(default=0, ge=0, le=5)
    query: str | None = None

    @model_validator(mode="after")
    def require_content_or_file(self) -> "ContentProcessRequest":
        if self.content is None and self.file_base64 is None:
            raise ValueError("Provide either content or file_base64")
        if self.content is not None and self.file_base64 is not None:
            raise ValueError("Provide content or file_base64, not both")
        if self.file_base64 is not None and len(self.file_base64) > 28 * 1024 * 1024:
            raise ValueError("Encoded file exceeds the 20 MiB content processing limit")
        if self.content is not None and len(self.content.encode("utf-8")) > 20 * 1024 * 1024:
            raise ValueError("Content exceeds the 20 MiB content processing limit")
        return self


class ContentProcessResponse(BaseModel):
    content: str
    content_type: str
    profile: str
    detected_type: str = "text"
    processor: str = "text"
    modality_metadata: dict[str, Any] = Field(default_factory=dict)
    source_size_bytes: int = 0
    processing_time_ms: float = 0.0
    supported: bool = True
    partial: bool = False
    compression_level: int
    original_characters: int
    processed_characters: int
    reduction_ratio: float
    repetitions: list[dict[str, Any]] = Field(default_factory=list)
    source_sha256: str
    source_required_for_recovery: bool = False
    retained_blocks: int = 0
    original_blocks: int = 0
    warnings: list[str] = Field(default_factory=list)


class ToolCodeValidationRequest(BaseModel):
    source: str = Field(max_length=256_000)
    tools: dict[str, dict[str, Any]] = Field(default_factory=dict)
    max_iterations: int = Field(default=20, ge=1, le=100)
    repair_missing_imports: bool = True


class ToolCodeDiagnosticResponse(BaseModel):
    code: str
    message: str
    line: int | None = None
    severity: Literal["error", "warning"] = "error"


class ToolCodeValidationResponse(BaseModel):
    valid: bool
    original_source: str
    source: str
    plan: list[dict[str, Any]] = Field(default_factory=list)
    repairs: list[dict[str, str]] = Field(default_factory=list)
    diagnostics: list[ToolCodeDiagnosticResponse] = Field(default_factory=list)
    execution_boundary: Literal["client_only"] = "client_only"


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str | None = None
    warning: str | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: dict[str, int] = Field(default_factory=dict)


class ChatCompletionChunkDelta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None
    reasoning_content: str | None = None
    audio: dict[str, Any] | None = None
    audio_transcript: str | None = None
    tool_calls: list[ToolCallDelta] | None = None


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: ChatCompletionChunkDelta
    finish_reason: str | None = None
    warning: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: dict[str, int] | None = None


class EmbeddingData(BaseModel):
    index: int
    embedding: list[float]
    object: Literal["embedding"] = "embedding"


class EmbeddingResponse(BaseModel):
    object: Literal["list"] = "list"
    model: str
    data: list[EmbeddingData]


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    owned_by: str = "arc"
    tool_protocol: str = "unknown"
    supports_tools: bool = False
    supports_reasoning: bool = False
    reasoning_modes: list[str] = Field(default_factory=lambda: ["auto", "none", "on"])
    modalities: dict[str, list[str]] = Field(
        default_factory=lambda: {"input": ["text"], "output": ["text"]}
    )
    native_modalities: dict[str, list[str]] = Field(
        default_factory=lambda: {"input": ["text"], "output": ["text"]}
    )
    fallback_modalities: dict[str, list[str]] = Field(
        default_factory=lambda: {"input": [], "output": []}
    )
    fallback_model: str | None = None
