# ARC-V2 Inference Runtime

A local-first inference service for ARC. The runtime provides a model-backed HTTP API and manages model loading, prompt rendering, tokenization, context limits, inference execution, and model resources.

It is designed to run as an ARC-managed service. Applications and other ARC services communicate with it through the HTTP API, using the inference client SDK or any compatible HTTP client.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Starting the Runtime](#starting-the-runtime)
- [Accessing the API](#accessing-the-api)
- [Using the Inference Client](#using-the-inference-client)
- [API Reference](#api-reference)
- [Context and Token Management](#context-and-token-management)
- [Retained Contexts and KV Snapshots](#retained-contexts-and-kv-snapshots)
- [Streaming and Tool Calls](#streaming-and-tool-calls)
- [Multimodal Inputs](#multimodal-inputs)
- [Speech Output (TTS)](#speech-output-tts)
- [Runtime Content Processing](#runtime-content-processing)
- [Runtime Events and Tool-Code Validation](#runtime-events-and-tool-code-validation)
- [Configuration](#configuration)
  - [Environment File](#environment-file)
  - [Model Configuration](#model-configuration)
  - [Performance and Context](#performance-and-context)
  - [Generation and Sampling](#generation-and-sampling)
  - [Embedding Configuration](#embedding-configuration)
  - [Debugging](#debugging)
- [Runtime Resource Management](#runtime-resource-management)
- [Security](#security)

## Overview

The inference runtime provides a shared local inference backend for ARC and external applications.

Its responsibilities include:

- Loading and maintaining the active GGUF model.
- Rendering chat prompts using the model's native chat template.
- Tokenization and exact prompt-token accounting.
- Context-window validation and overflow handling.
- Serialized inference execution.
- Streaming text, reasoning, and native tool-call events.
- Native image input through llama.cpp multimodal chat handlers when a compatible projector is configured.
- Native audio/video input through explicitly registered backend adapters.
- Moonshine Voice local speech-to-text fallback when the active backend has no native audio input.
- Local Moonshine Voice text-to-speech with Piper voice fallback; speech synthesis is independent from the main chat-model GPU path.
- Timestamped FFmpeg frame extraction for video when native video input is unavailable.
- Deterministic content normalization, deduplication, and extractive compression primitives.
- Model and runtime resource monitoring.
- Optional dedicated embedding-model support.

The runtime exposes an OpenAI-compatible HTTP interface with additional endpoints for model metadata, tokenization, context inspection, and runtime monitoring.
OpenAI-style chat and completion requests default to non-streaming responses and `reasoning_effort="none"`; clients opt into SSE with `"stream": true`. Chat clients can request `"auto"`, `"none"`, `"low"`, `"medium"` or `"high"` reasoning effort (the legacy `"on"` value aliases `"medium"`). Dedicated document embeddings are split into bounded chunks when `input_type="document"`, then combined into one token-weighted vector per input. Raw/query inputs that exceed the safe embedding limit return a clear 400 error.

## Architecture

The runtime is designed around one active main model instance.

- A single main model remains loaded for the lifetime of the service.
- Legacy OpenAI-compatible requests remain stateless unless the caller opts into an ARC retained context.
- A serialized request queue protects the shared llama.cpp context; only one client sequence is resident in the main model context at a time.
- An active retained context can be snapshotted to bounded host RAM before another client uses the sequence. Model weights stay loaded.
- The Client owns the durable transcript, source archive, orchestration and persistent Memory. Runtime context messages are bounded, process-local prompt state only; they are not a conversation database.
- Embedding models use a separate, independently configured model context and are loaded lazily.

The runtime does not implement agent orchestration or long-term memory.

## Installation

Install the repository through the ARC CLI. This installs the runtime into the ARC environment and registers it as an ARC service.

```bash
arc install https://github.com/ARC-V2-AI/inference-runtime
```

Alternatively, invoke the ARC CLI through `uv`:

```bash
uv run arc install https://github.com/ARC-V2-AI/inference-runtime
```

The runtime declares its service metadata in `pyproject.toml`. ARC uses this metadata to register and manage the service.

You do not need to install the runtime separately into every application that uses it. Applications communicate with the running service through its HTTP API.

## Starting the Runtime

Start ARC normally:

```bash
arc
```

Or, when running ARC through `uv`:

```bash
uv run arc
```

During startup, ARC builds the service startup tree and starts the registered inference runtime.

The runtime then:

1. Reads its configuration from the ARC environment.
2. Validates the configured model path and runtime settings.
3. Initializes the inference engine.
4. Loads the configured model.
5. Starts the HTTP server.
6. Reports readiness to the ARC service manager.

The default API address is:

```text
http://127.0.0.1:7842
```

The runtime binds to localhost by default.

## Accessing the API

Once the service is running, open the interactive API documentation:

**[http://127.0.0.1:7842/docs](http://127.0.0.1:7842/docs)**

The FastAPI documentation provides an interactive interface for inspecting endpoints, schemas, request parameters, and responses.

The OpenAPI schema is available at:

```text
http://127.0.0.1:7842/openapi.json
```

The `/v1` HTTP API uses OpenAI-compatible request fields. The Python inference client exposes its own method arguments (for example, `max_output_tokens` in the client example below); use the API schema at `/openapi.json` as the source of truth for direct HTTP requests.

The versioned API root is:

```text
http://127.0.0.1:7842/v1
```

For deployment checks, request `GET /v1/runtime/version`. It reports the source module loaded by the running service and whether the four OpenAI routes (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`) are registered. Use this endpoint after updating the Core-managed service to check that the new package is actually running.

You can use the API directly through HTTP or connect through the ARC inference client.

## Using the Inference Client

The recommended way to consume the runtime from Python applications is the separate [ARC-V2 Inference Client](https://github.com/ARC-V2-AI/inference-client).

Install it in the environment of the application that will use inference:

```bash
uv add git+https://github.com/ARC-V2-AI/inference-client.git
```

Example:

```python
from arc_v2_inference_client import InferenceClient

with InferenceClient("http://127.0.0.1:7842") as client:
    response = client.chat.create(
        [
            {
                "role": "system",
                "content": "You are a concise assistant.",
            },
            {
                "role": "user",
                "content": "Explain how the ARC inference runtime works.",
            },
        ],
        max_output_tokens=512,
    )

    print(response.text)
```

The client can also access tokenization, context inspection, streaming, model metadata, embeddings, and tool-agent functionality.

For asynchronous applications, use `AsyncInferenceClient`.

The client and runtime are separate components: the runtime provides inference resources and the HTTP API, while the client provides application-facing Python interfaces and local tool execution.

## OpenAPI contract

The checked-in `openapi.json` describes the HTTP API. Its version is tied to the package version in `pyproject.toml`; Runtime contract tests check the version and key routes so API/version drift is caught in CI.

Regenerate the schema after changing FastAPI routes or request/response models:

```bash
uv run python scripts/export_openapi.py
uv run pytest -q tests/test_api_contract.py
```

Commit the regenerated schema with the implementation change. The Runtime's `/v1/runtime/version` endpoint and OpenAPI `info.version` should both describe the installed package version.

## API Reference

All inference endpoints are available under `/v1`.

| Method | Endpoint                | Purpose                                                          |
| ------ | ----------------------- | ---------------------------------------------------------------- |
| POST   | `/chat/completions`     | Chat inference, streaming, and tool calls                        |
| POST   | `/completions`          | Text completion                                                  |
| POST   | `/embeddings`           | Generate embeddings                                              |
| POST   | `/audio/speech`         | Synthesize text to WAV audio (Moonshine TTS / Piper voice fallback) |
| POST   | `/tokenize`             | Token counts and optional token IDs                              |
| POST   | `/context/inspect`      | Inspect the rendered prompt and context budget                   |
| POST   | `/content/process`      | Normalize and process inline text or bounded document uploads   |
| POST   | `/runtime/contexts`     | Create an opaque, client-owned inference context                 |
| GET    | `/runtime/contexts/{context_id}` | Inspect retained-context and snapshot status           |
| POST   | `/runtime/contexts/{context_id}/suspend` | Snapshot the active context and release its KV sequence |
| POST   | `/runtime/contexts/{context_id}/resume` | Restore a compatible context snapshot or request reconstruction |
| DELETE | `/runtime/contexts/{context_id}` | Release one client context and its snapshot                    |
| GET    | `/runtime/content/processors` | Available document processors and enforced input limits      |
| GET    | `/runtime/events`        | Separate request-correlated ARC lifecycle event stream          |
| GET    | `/runtime/events/status` | Event history, subscriber and dropped-event diagnostics          |
| POST   | `/runtime/tool-code/validate` | Static validation and deterministic repair of Python tool programs |
| GET    | `/runtime/capabilities` | Active model, native and fallback modalities                     |
| GET    | `/runtime/audio/providers` | STT and TTS provider availability and loaded-model status     |
| GET    | `/model`                | Active model metadata and capabilities                           |
| GET    | `/models`               | Model listing                                                    |
| GET    | `/runtime/status`       | Runtime, queue, KV, STT and TTS status                            |
| GET    | `/runtime/version`      | Loaded API source path and OpenAI route-registration diagnostics |
| GET    | `/runtime/memory`       | Process RAM and NVIDIA GPU memory                                |
| POST   | `/runtime/cache/clear`  | Clear the active KV sequence contents                            |

`POST /chat/context` is retained as a hidden-schema compatibility alias for `/context/inspect`.

### Direct HTTP request

```bash
curl http://127.0.0.1:7842/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "Explain local inference."
      }
    ],
    "max_tokens": 512,
    "stream": false
  }'
```

Responses include token usage:

```json
{
  "usage": {
    "prompt_tokens": 24,
    "completion_tokens": 52,
    "total_tokens": 76
  }
}
```

For streamed responses, usage is attached to the final chunk.

## Context and Token Management

The runtime performs token accounting using the loaded model's tokenizer and actual chat template.

It does not estimate prompt size from character length.

Chat and completion requests support context controls:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Explain KV caching."
    }
  ],
  "max_output_tokens": 512,
  "context_limit": 4096,
  "context_overflow": "truncate"
}
```

- `context_limit` can reduce the context budget for a request but cannot exceed the configured server context window.
- `context_overflow="truncate"` removes the oldest complete user turns while preserving system messages and the newest turn.
- `context_overflow="reject"` returns HTTP 413 rather than silently dropping conversation history.
- Plain completion prompts are rejected when they exceed the available context.

The runtime reserves space for generation and a configurable safety margin before accepting a request.

Tool-enabled requests have an independent generation budget configured through `ARC_RUNTIME_MAX_TOOL_CALL_TOKENS`. Applications can override it per request with `max_tool_call_tokens`; this is important for smaller subagent context windows because the tool-call budget is otherwise reserved at the server default.

Reasoning effort is request-scoped:

- `none` disables model-native reasoning when the model exposes a supported reasoning format.
- `low`, `medium` and `high` enable reasoning and reserve additional generation headroom.
- `auto` follows a model/template that already opens a native reasoning section.
- Legacy `on` maps to `medium`.

The extra headroom is a token ceiling for the full generated turn (reasoning plus final text/tool call), not a guarantee of how many tokens the model will spend reasoning. Runtime includes this allowance in prompt-fit inspection. Defaults are configurable with `ARC_RUNTIME_REASONING_BUDGET_LOW` (256), `ARC_RUNTIME_REASONING_BUDGET_MEDIUM` (768) and `ARC_RUNTIME_REASONING_BUDGET_HIGH` (1536). Set a budget to `0` to disable the extra allowance for that level. Existing `ARC_RUNTIME_SAMPLING_*_THINKING` values continue to control the sampler used while reasoning is enabled.

Use `/v1/context/inspect` to inspect the rendered prompt, token count, reasoning allowance, tool-call budget, available context, and whether a request fits before generating a response.

## Retained Contexts and KV Snapshots

Retained contexts are an ARC extension for applications that want to continue a conversation without retransmitting its complete message history on every request. Existing OpenAI-compatible callers remain stateless when they omit `X-ARC-Context-ID`.

A context is created with an opaque ID and scoped to the caller's `X-ARC-Client-ID`. The ID is not a credential: the Runtime checks both headers and returns the same not-found response for an unknown ID or an ID owned by a different client.

Create a context and seed its trusted system instructions once:

    curl -X POST http://127.0.0.1:7842/v1/runtime/contexts \
      -H 'Content-Type: application/json' \
      -H 'X-ARC-Client-ID: desktop-1' \
      -d '{"messages":[{"role":"system","content":"You are ARC, a concise local assistant."}]}'

Use the returned `ctx-...` ID. Send only the new user message:

    curl -X POST http://127.0.0.1:7842/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -H 'X-ARC-Client-ID: desktop-1' \
      -H 'X-ARC-Context-ID: ctx-RETURNED_ID' \
      -d '{"messages":[{"role":"user","content":"Explain KV caching."}],"max_tokens":512}'

When `X-ARC-Context-ID` is present, `messages` means **new messages since the previous successful turn**, not the full transcript. The Runtime prepends its bounded context messages, renders the complete prompt with the model's actual chat template, and relies on llama.cpp's token-prefix matching to reuse an unchanged prompt/KV prefix. The assistant response is added to the retained context by the Runtime. Do not send that assistant response again on the next request. In retained mode, every chat delta accepts only new `user` and `tool` messages; `system` and `assistant` messages are rejected with HTTP 409 even when the context is empty. Seed trusted instructions and any restored assistant history through the context-creation payload. Create a new context to change trusted instructions or rebuild the prompt.

Retained contexts are currently text-only. Context creation and chat requests containing image, audio or video parts return HTTP 409; use the stateless chat endpoint for multimodal turns until the snapshot/restore path has been validated with the native media handlers.

For tool cycles, the assistant tool-call message has already been retained by the Runtime. After executing a returned tool call on the Client, send only the new `role="tool"` result message(s). The Client must still append the assistant tool-call message and tool output to its own durable transcript in order.

The Runtime serializes context operations. Switching from context A to context B saves A's complete llama.cpp state to host RAM, clears the active KV sequence, and then restores B if a compatible snapshot exists. Only one sequence is active in the primary model context; this deliberately avoids allocating multiple full KV sequences on an approximately 8 GB VRAM machine. Model weights are not unloaded during a context switch.

### Lifecycle endpoints

- `POST /v1/runtime/contexts`: create a context. Requires `X-ARC-Client-ID`; optional initial `messages` can seed system instructions and a bounded starting prompt.
- `GET /v1/runtime/contexts/{context_id}`: inspect status, message count, prompt token count and snapshot storage.
- `POST /v1/runtime/contexts/{context_id}/suspend`: save the active context to host RAM and release its live sequence.
- `POST /v1/runtime/contexts/{context_id}/resume`: restore a compatible snapshot; otherwise report that the next chat request must rebuild from the retained prompt messages.
- `DELETE /v1/runtime/contexts/{context_id}`: release only that context. Releasing an inactive client does not clear another client's live sequence.

All lifecycle endpoints require the owning `X-ARC-Client-ID`. Chat requests use both `X-ARC-Client-ID` and `X-ARC-Context-ID`. The regular `X-ARC-Session-ID` remains a correlation identifier and is not a substitute for the context owner.

### Storage, limits and recovery

Context state is process-local and stored in host RAM, not in GPU VRAM or on disk. The default snapshot budget is 2 GiB for all contexts; the registry allows at most 64 contexts, retains each context's current message representation up to 16 MiB, and expires inactive contexts after one hour when the registry is next accessed. Snapshot eviction uses least-recently-used ordering. The model weights and preallocated KV buffers stay loaded; clearing a sequence makes its positions reusable but does not promise that `nvidia-smi` reports less allocated VRAM.

Before a snapshot is accepted, the Runtime records compatibility metadata for the model file identity, GGUF metadata and tokenizer-vocabulary signature, tokenizer implementation, chat-template hash, llama-cpp-python version, effective context/KV/RoPE parameters, LoRA configuration and registered adapters. Restores with a different fingerprint are rejected and fall back to prompt reconstruction. The Python-side llama.cpp score matrix is reduced to its final row in the host snapshot; the binding forces a fresh token evaluation after restore, avoiding a large duplicate score matrix per client. When the installed binding exposes the native state-size query, the Runtime checks the estimated snapshot size before allocating the serialized state buffer.

If a snapshot cannot be created or the RAM budget cannot accommodate it, the Runtime does not clear the currently active sequence. The request that would cause the switch fails with HTTP 507, leaving the active context usable. If a snapshot is incompatible or fails to load, its binary copy is discarded and the next request rebuilds from that context's bounded messages. If the Runtime process restarts, all context IDs and snapshots are lost: the Client must create a new context from its own archive, summary and recent messages.

The Runtime's retained message representation exists only to render and restore inference state. The Client remains the source of truth for full history, tool results, documents, assets, summary provenance and long-term Memory. The Runtime does not silently summarize older messages or archive large tool outputs. Existing `context_overflow="truncate"` behavior still removes oldest complete turns when the exact rendered prompt exceeds the budget; `reject` still returns HTTP 413. The Client should compact/archive and rehydrate deliberately before hitting that point.

A global `POST /v1/runtime/cache/clear` remains administrative: it clears the live sequence and invalidates all binary snapshots while leaving bounded context messages available for reconstruction. It is not the normal way to suspend one client.


## Streaming and Tool Calls

The runtime supports streaming text, reasoning fragments, and native tool-call events.

Qwen-family XML tool calls are parsed incrementally. Large string arguments are emitted as fragments rather than being held until the complete parameter value has arrived.

Function and parameter delimiters are defined through the model protocol, allowing compatible model-template variants to use their own markers.

Tool-call generation uses a separate token budget so large arguments, such as source files, are less likely to be truncated by the ordinary assistant output limit.

A streamed tool call is not executable until its complete outer tool-call closing marker has been received. Incomplete calls finish with `finish_reason="length"` and include a `tool_call_incomplete` warning.

Clients must only execute accumulated tool calls after the stream confirms `finish_reason="tool_calls"`. Partial tool-call deltas must not be executed.

## Multimodal Inputs

The runtime accepts OpenAI-shaped multimodal message parts in `/v1/chat/completions`. The active model/backend determines which modalities are native. The runtime does not infer native audio or video support from a model name or GGUF metadata alone. FFmpeg is invoked with a restricted protocol whitelist so uploaded playlists or containers cannot make it fetch arbitrary network resources.

### Images

Image input uses the standard `image_url` content part. For llama.cpp GGUF models that require a multimodal projector, configure `ARC_RUNTIME_MMPROJ_PATH` with the matching `mmproj` GGUF. When exactly one `*mmproj*.gguf` file is next to the model, `ARC_RUNTIME_MULTIMODAL_MODE=auto` can discover it automatically.

```json
{
  "model": "loaded-model-name",
  "messages": [
    {
      "role": "user",
      "content": [
        { "type": "text", "text": "Describe this picture." },
        {
          "type": "image_url",
          "image_url": { "url": "data:image/png;base64,BASE64_DATA" }
        }
      ]
    }
  ],
  "max_tokens": 512,
  "stream": false
}
```

The runtime validates MIME types and configured byte limits before handing image data to the native chat handler. Actual image token/embedding consumption is backend- and image-dependent; `ARC_RUNTIME_IMAGE_TOKEN_RESERVATION` is a conservative context-budget reservation, not an exact vision-token counter.

### Audio

If the loaded backend registers native audio input, audio parts are passed to that adapter. Otherwise, the runtime uses Moonshine Voice as a CPU speech-to-text fallback: FFmpeg decodes audio to mono float PCM, Moonshine transcribes it, and the transcript is inserted as text with source metadata. The `moonshine-voice` dependency is installed with the runtime. Model weights are downloaded lazily on the first audio request and cached on disk, so service startup does not wait for a model download. Only one language model stays loaded at a time; switching languages unloads the previous model but keeps its files cached.

Set `ARC_RUNTIME_AUDIO_LANGUAGE` to the default language and optionally list additional allowed languages in `ARC_RUNTIME_AUDIO_LANGUAGES`. The default lightweight architecture is `tiny-streaming`. OpenAI-shaped audio content can include the ARC extension `language` field to select a language for an individual part. This is language selection, not automatic language identification: select the known language explicitly for reliable results.

Supported request part shapes include OpenAI-style `input_audio` and the ARC `audio_url` extension. Add the ARC `language` field when the language is known; this selects the corresponding language model instead of relying on automatic language detection:

```json
{
  "role": "user",
  "content": [
    { "type": "text", "text": "Summarize this recording." },
    {
      "type": "input_audio",
      "input_audio": {
        "data": "BASE64_WAV_DATA",
        "format": "wav",
        "language": "de"
      }
    }
  ]
}
```

Configure automatic language-specific model downloads in the ARC service `.env` file:

```dotenv
ARC_RUNTIME_AUDIO_LANGUAGE=de
ARC_RUNTIME_AUDIO_LANGUAGES=de,en
ARC_RUNTIME_AUDIO_MODEL_ARCH=tiny-streaming
ARC_RUNTIME_AUDIO_MODEL_CACHE_PATH=~/.cache/arc/moonshine
ARC_RUNTIME_AUDIO_AUTO_DOWNLOAD=true
```

`tiny-streaming` is the lightweight default (34M parameters for English and German). German also has a more accurate 123M `small-streaming` option (published benchmark WER: 7.5% vs. 12.0% for tiny-streaming). Korean and Ukrainian currently have no streaming checkpoint; the runtime maps the lightweight default to their available tiny/base models. Those two legacy non-streaming model families have separate Community License terms, so check the current [license](https://moonshine-voice.readthedocs.io/en/stable/license/) before enabling them, especially for commercial use. The runtime downloads only the model for the requested language, on first use, then reuses the cached files. The currently published Moonshine STT language catalog includes English, German, Spanish, Arabic, Japanese, Mandarin, Tagalog, Vietnamese, Korean, and Ukrainian. See the [available models and benchmarks](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/available-models.md), [Transcriber API](https://moonshine-voice.readthedocs.io/en/stable/api/classes/), and [download instructions](https://moonshine-voice.readthedocs.io/en/stable/using/downloading-models/).

To use a pre-downloaded model for the default language, set `ARC_RUNTIME_MOONSHINE_MODEL_PATH`; the automatic cache remains available for other configured languages. The runtime uses CPU execution for this fallback.

### Video

Video input uses the ARC `video_url` content part. If a native video adapter is registered, the adapter receives the validated video payload. Otherwise, the runtime requires native image support and FFmpeg, samples a bounded number of frames, labels each frame with its timestamp, and routes the extracted audio track through native audio or Moonshine when available.

```json
{
  "role": "user",
  "content": [
    { "type": "text", "text": "Summarize this clip." },
    {
      "type": "video_url",
      "video_url": {
        "url": "data:video/mp4;base64,BASE64_VIDEO_DATA",
        "fps": 1,
        "max_frames": 8,
        "language": "de"
      }
    }
  ]
}
```

The fallback is sampled-frame analysis, not continuous native video understanding. Set `ARC_RUNTIME_VIDEO_FPS` and `ARC_RUNTIME_VIDEO_MAX_FRAMES` to control its resource usage.

### Native audio/video backend adapters

Native audio/video model support is extensible through Python entry points in the `arc_v2_inference_runtime.native_adapters` group. An adapter factory receives `config`, `model_path`, and `base_chat_handler`, and returns an object that explicitly provides:

- `chat_handler`: the final llama.cpp chat handler;
- `input_modalities`: the supported input modalities, such as `{"audio"}` or `{"audio", "video"}`;
- optionally `output_modalities` and `prepare_messages(messages)`.

The adapter must actually process the declared modality. A metadata declaration alone is not enough for the runtime to advertise native support. The generic runtime never guesses that an arbitrary GGUF supports native audio/video.

### Media URL security

Inline `data:` URLs are supported by default. Remote media URL fetching is disabled by default; enable `ARC_RUNTIME_ALLOW_REMOTE_MEDIA=true` only when the runtime is used in a trusted environment. The runtime accepts HTTPS only for remote media, rejects redirects, blocks private/reserved IP resolutions, and enforces byte limits. The safest integration for local ARC applications is to upload media through the client and submit bounded inline data or a trusted asset reference supported by a future client/runtime asset API.

## Speech Output (TTS)

The Runtime exposes local speech synthesis independently from chat generation. Moonshine Voice is loaded lazily on the first synthesis request and retains only the active language/voice synthesizer. The API returns WAV audio by default, or JSONL packets with PCM16 chunks when `stream: true`. The provider runs locally and can select a Piper voice from Moonshine's bundled voice catalogue when the primary voice cannot be loaded or synthesized.

```bash
curl http://127.0.0.1:7842/v1/audio/speech \\
  -H "Content-Type: application/json" \\
  -d '{
    "input": "Hallo! This is ARC speaking.",
    "language": "de",
    "response_format": "wav"
  }' \\
  --output arc-response.wav
```

The optional `voice` field selects a Moonshine voice identifier. Use `GET /v1/runtime/audio/providers` to inspect available languages, the active TTS voice, whether a synthesizer is loaded, and STT status. The TTS request accepts a specific language/locale; mixed-language text should be split into language segments by the SDK and synthesized sequentially.

For chunked output, send `"stream": true` and `"response_format": "pcm"`. The response is `application/x-ndjson`; each line contains an `audio_chunk` packet with base64-encoded mono PCM16 samples, sample rate, provider, voice, sequence number and the text associated with that chunk. Mid-stream failures are sent as an `error` packet.

The TTS provider is lazy and retains one synthesizer at a time; switching language or voice replaces the previous synthesizer. Runtime does not allocate a separate CUDA model for TTS; device selection remains with the local Moonshine provider. The Piper fallback is selected from the Piper voices exposed by Moonshine Voice, avoiding a second standalone TTS runtime.

## Runtime Content Processing

`POST /v1/content/process` accepts inline text or a base64-encoded file. The Runtime validates the bytes, selects a processor from the detected format, and returns detected type, processor name, source SHA-256, output/reduction statistics, modality metadata, warnings and processing duration. It does not archive the original input; the client/session store remains the source archive.

The endpoint supports built-in text, Markdown, JSON, CSV/TSV, and source-code handling. PDF and Office extraction are enabled only when their optional Python packages are installed. Check `GET /v1/runtime/content/processors` for the capabilities of the running installation.

### Inline text

```json
{
  "content_type": "text",
  "profile": "agent",
  "compression_level": 2,
  "content": "Repeated observation.\n\nRepeated observation.\n\nUnique result."
}
```

### File upload

The Runtime does not require the caller to choose a compression strategy or MIME type for common document formats. Filename/MIME values are hints; file signatures and content validation are used before selecting a parser.

```json
{
  "filename": "report.pdf",
  "mime_type": "application/pdf",
  "file_base64": "JVBERi0xLjQK...",
  "profile": "agent",
  "compression_level": 1
}
```

Example response fields:

```json
{
  "detected_type": "pdf",
  "processor": "pypdf",
  "source_sha256": "<sha256 of original file bytes>",
  "source_size_bytes": 382901,
  "processing_time_ms": 34.2,
  "supported": true,
  "partial": false,
  "source_required_for_recovery": true,
  "modality_metadata": {"modality": "document", "pages_total": 12, "pages_processed": 12},
  "warnings": []
}
```

The example values illustrate the response shape, not a performance guarantee. Unsupported or unavailable formats return `supported=false` and an explanatory warning; partial extraction sets `partial=true`. Scanned PDFs are not automatically OCR'd. The capability response reports whether Tesseract is installed, but this content processor does not invoke OCR.

### Formats and bounded processing

| Format | Runtime behavior |
| --- | --- |
| Text / Markdown / JSON | Built-in UTF-8 extraction and existing deterministic processing |
| CSV / TSV | Parsed and canonically serialized; row order and duplicate rows are preserved |
| Source code | Preserved verbatim at every compression level; no lossy code rewrite |
| PDF | Optional text extraction with `pypdf`; scanned pages require an external OCR workflow |
| DOCX | Optional text/table extraction with `python-docx` |
| PPTX | Optional slide text/table extraction with `python-pptx` |
| XLSX | Optional worksheet extraction with `openpyxl` |
| Image / audio / video | Submit through `/v1/chat/completions` so existing native adapters or configured fallbacks handle the modality; this endpoint does not decode media |

Optional document parsers can be installed into the Runtime environment with:

```bash
uv pip install "pypdf>=5" "python-docx>=1.1" "python-pptx>=1.0" "openpyxl>=3.1"
```

Processing limits are enforced by the Runtime and returned by `GET /v1/runtime/content/processors`:

| Limit | Value |
| --- | ---: |
| Inline text or decoded upload | 20 MiB |
| Extracted text | 1,000,000 characters |
| PDF pages / PPTX slides | 100 |
| Office archive members | 2,048 |
| Office uncompressed archive size | 80 MiB |
| Per-member compression ratio | 100:1 |
| CSV/TSV rows | 50,000 |
| CSV/TSV columns per row | 256 |\n| XLSX worksheets | 20 |\n| XLSX rows per worksheet | 10,000 |\n| XLSX columns per worksheet | 256 |
| Processing budget | 30 seconds, checked cooperatively during parser work |

The 30-second budget is cooperative, not an operating-system process kill; an underlying third-party parser call cannot always be interrupted while executing. File byte limits apply before parsing. Parser failures return an HTTP 400 response with a generic extraction error rather than echoing document contents.

### Compression levels

The levels remain compatible with the original text/JSON behavior. They are not a universal compression scale across file formats:

| Level | Text / Markdown | JSON | CSV / TSV | Source code | Extracted PDF / Office text |
| ----: | --- | --- | --- | --- | --- |
| 0 | Exact pass-through | Exact pass-through | Exact pass-through | Exact pass-through | Extract then pass through extracted text |
| 1 | Safe text normalization | Canonical compact JSON | Canonical CSV/TSV serialization | Verbatim | Text normalization |
| 2 | Exact block deduplication | Exact duplicate object grouping | Canonical serialization; no row deduplication | Verbatim | Exact block deduplication |
| 3 | Level 2 plus near-duplicate grouping | Existing JSON behavior | No near-deduplication | Verbatim | Level 2 plus near-duplicate grouping |
| 4 | Lexical information-density filtering | Existing JSON behavior | No lexical filtering | Verbatim | Lexical information-density filtering |
| 5 | Maximum lexical filtering; highly lossy | Existing JSON behavior | No lexical filtering | Verbatim | Maximum lexical filtering |

For text deduplication, one original passage remains and a repetition annotation is appended. JSON duplicates are represented in the `repetitions` sidecar rather than by inserting non-JSON comments into the data. Exact block positions and occurrence counts are retained in that metadata.

For lossy outputs, keep the original file in the client/session archive and associate it with `source_sha256`. The Runtime does not persist assets, tool outputs or conversation history. Level 4/5 output can discard relevant information and must not replace the source of truth.

## Runtime Events and Tool-Code Validation

ARC-specific progress is delivered separately from the OpenAI-compatible endpoints. The default `/v1/chat/completions` and `/v1/completions` JSON and SSE bodies remain unchanged; ARC events are never inserted into those streams.

### Correlation and subscription

Clients may send the following optional headers with a request:

| Header | Purpose |
| --- | --- |
| `X-ARC-Request-ID` | Client-generated request ID, echoed in the response and event payloads |
| `X-ARC-Client-ID` | Opaque client correlation ID |
| `X-ARC-Session-ID` | Opaque session correlation ID |
| `X-ARC-Context-ID` | Opaque context correlation ID |
| `X-ARC-Parent-Request-ID` | Parent request correlation ID |

Identifiers must be ASCII and contain at most 128 characters from letters, digits, hyphen, underscore, period or colon. If `X-ARC-Request-ID` is omitted, the Runtime creates one and returns it in the `X-ARC-Request-ID` response header.

Subscribe to `GET /v1/runtime/events?request_id=<id>` before submitting work, or reconnect using `Last-Event-ID: <request-id>:<sequence>`. The optional `after` query parameter can be used instead of the header. The stream uses standard SSE `event: arc` frames, a monotonically increasing per-request `sequence`, a stable `event_id`, and UTC timestamps. A comment heartbeat is sent every 15 seconds while idle. Disconnected subscribers are removed.

```bash
curl -N "http://127.0.0.1:7842/v1/runtime/events?request_id=demo-42" \
  -H "Accept: text/event-stream"
```

A representative event:

```json
{
  "event_id": "evt-...",
  "request_id": "demo-42",
  "sequence": 2,
  "event_type": "context_budget_checked",
  "timestamp": "2026-12-20T11:00:00Z",
  "stage": "context",
  "status": "completed",
  "message": "Rendered prompt token budget checked",
  "details": {
    "prompt_tokens": 3120,
    "output_tokens": 1024,
    "context_window": 8192,
    "remaining_tokens": 4048,
    "fits": true
  },
  "client_id": "desktop",
  "session_id": "session-7"
}
```

The in-process broker retains the latest 512 events globally and supports at most 64 subscribers, each with a 64-event buffer. If a subscriber is slow, low-priority progress events are dropped before lifecycle/failure/completion events. `GET /v1/runtime/events/status` reports history/subscriber counts and dropped-event totals. Replay is bounded by the in-memory history and is not durable across service restarts. Events are a progress channel, not an authoritative request archive.

Events currently emitted where the Runtime has a reliable boundary include request accepted/started/completed/cancelled/failed; exact rendered-context budget checks and overflow; content extraction start/warning/completion; and tool-code validation start/repair/completion/failure. Payloads contain counts and safe metadata only, not prompts, file contents, credentials or full tool outputs. The Runtime does not fabricate token-progress percentages. Queue wait, prompt-evaluation duration, model TTFT and inter-token latency are not exposed until the underlying engine provides reliable phase measurements. The `processing_time_ms` in content responses measures the Runtime processing call, not network latency.

### Python tool program validation

`POST /v1/runtime/tool-code/validate` accepts Python source and the tool names/argument schemas supplied by the Client. The Runtime parses the source with `ast`, statically checks the supported grammar and tool arguments, adds only unambiguous allowlisted standard-library imports, and returns the original/repaired source, a tool-call plan, repair log and structured diagnostics.

```json
{
  "source": "result = tools.search(query='weather')",
  "tools": {
    "search": {
      "properties": {"query": {"type": "string"}},
      "required": ["query"]
    }
  },
  "max_iterations": 20,
  "repair_missing_imports": true
}
```

The validator rejects unregistered tools, unknown/missing arguments, literal type mismatches, dynamic keyword expansion, unsupported method calls, dunder/reflection access, unsafe imports, filesystem/network/process access, unbounded loops and loops over an excessive number of literal iterations. Bounded loops are limited to literal `range()`, literal list/tuple values, or a tool-result slice such as `results[:10]`. The registry is limited to 256 tools, 128 arguments per tool and 512 KiB serialized size. Source is limited to 256 KiB and the default maximum loop count is 20 (configurable from 1 to 100 per request).

The Runtime never calls `eval` or `exec`, does not import arbitrary packages and does not execute generated programs. A valid response is static validation only, not a security guarantee. The Client must execute the validated program in its own restricted environment, validate actual runtime argument values, enforce runtime time/resource limits, and retain tool results securely. See `execution_boundary: "client_only"` in the response.

## Configuration

The runtime reads its environment variables from ARC's environment configuration.

The current ARC environment file is:

```text
~/arc/.env
```

Settings can also be provided through exported shell environment variables before starting ARC.

### Environment File

Create or edit:

```bash
nano ~/arc/.env
```

Example configuration:

```dotenv
# Model
ARC_RUNTIME_MODEL_PATH=/absolute/path/to/model.gguf

# Model execution
ARC_RUNTIME_N_CTX=8192
ARC_RUNTIME_N_GPU_LAYERS=auto
ARC_RUNTIME_N_BATCH=256
ARC_RUNTIME_N_THREADS=0

# Optional model fallback and multimodal projector
ARC_RUNTIME_FALLBACK_MODEL_PATH=
ARC_RUNTIME_MMPROJ_PATH=/absolute/path/to/mmproj-model.gguf
ARC_RUNTIME_FALLBACK_MMPROJ_PATH=
ARC_RUNTIME_MULTIMODAL_MODE=auto
ARC_RUNTIME_MMPROJ_USE_GPU=true

# Audio fallback (model weights auto-download on first use)
ARC_RUNTIME_AUDIO_LANGUAGE=de
ARC_RUNTIME_AUDIO_LANGUAGES=de,en
ARC_RUNTIME_AUDIO_MODEL_ARCH=tiny-streaming
ARC_RUNTIME_AUDIO_MODEL_CACHE_PATH=~/.cache/arc/moonshine
ARC_RUNTIME_AUDIO_AUTO_DOWNLOAD=true
# Optional pre-downloaded model for the default language only
ARC_RUNTIME_MOONSHINE_MODEL_PATH=
ARC_RUNTIME_MOONSHINE_MODEL_ARCH=tiny-streaming

# Media limits and video fallback
ARC_RUNTIME_ALLOW_REMOTE_MEDIA=false
ARC_RUNTIME_MAX_IMAGE_BYTES=20971520
ARC_RUNTIME_MAX_AUDIO_BYTES=104857600
ARC_RUNTIME_MAX_VIDEO_BYTES=524288000
ARC_RUNTIME_FFMPEG_PATH=ffmpeg
ARC_RUNTIME_VIDEO_FPS=1.0
ARC_RUNTIME_VIDEO_MAX_FRAMES=8

# Conservative context reservations for non-text inputs
ARC_RUNTIME_IMAGE_TOKEN_RESERVATION=1024
ARC_RUNTIME_AUDIO_TOKEN_RESERVATION=2048
ARC_RUNTIME_VIDEO_TOKEN_RESERVATION=4096

# KV cache and performance
ARC_RUNTIME_FLASH_ATTN=true
ARC_RUNTIME_KV_CACHE_TYPE_K=f16
ARC_RUNTIME_KV_CACHE_TYPE_V=f16

# Generation budgets
ARC_RUNTIME_MAX_OUTPUT_TOKENS=3072
ARC_RUNTIME_MAX_TOOL_CALL_TOKENS=4096
ARC_RUNTIME_CONTEXT_SAFETY_MARGIN=16

# Retained inference contexts (process-local host-RAM snapshots)
ARC_RUNTIME_CONTEXT_SNAPSHOT_MAX_BYTES=2147483648
ARC_RUNTIME_CONTEXT_IDLE_TTL_S=3600
ARC_RUNTIME_CONTEXT_MESSAGES_MAX_BYTES=16777216

# Runtime
ARC_RUNTIME_PORT=7842
ARC_RUNTIME_GEN_TIMEOUT_S=300
```

Alternatively, export settings in the shell:

```bash
export ARC_RUNTIME_MODEL_PATH="$HOME/models/model.gguf"
export ARC_RUNTIME_N_CTX=8192
export ARC_RUNTIME_N_GPU_LAYERS=auto

arc
```

Environment variables must be set before ARC starts the service. Restart ARC after changing its environment file or exported settings.

### Model Configuration

| Variable                           |            Default | Description                                                                                                                                               |
| ---------------------------------- | -----------------: | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ARC_RUNTIME_MODEL_PATH`           | `~/arc/models/...` | Path to the main GGUF model                                                                                                                               |
| `ARC_RUNTIME_N_GPU_LAYERS`         |             `auto` | Number of model layers offloaded to the GPU; `auto` estimates a suitable value                                                                            |
| `ARC_RUNTIME_N_CTX`                |             `8192` | Model context window                                                                                                                                      |
| `ARC_RUNTIME_N_BATCH`              |              `256` | Prompt-processing batch size                                                                                                                              |
| `ARC_RUNTIME_N_THREADS`            |                `0` | CPU threads; `0` lets llama.cpp decide                                                                                                                    |
| `ARC_RUNTIME_FALLBACK_MODEL_PATH`  |              empty | Optional GGUF loaded only if startup loading of the primary model fails                                                                                   |
| `ARC_RUNTIME_MMPROJ_PATH`          |              empty | Optional matching multimodal projector GGUF for the primary model                                                                                         |
| `ARC_RUNTIME_FALLBACK_MMPROJ_PATH` |              empty | Projector used with the startup fallback model                                                                                                            |
| `ARC_RUNTIME_MULTIMODAL_MODE`      |             `auto` | `auto` enables configured adapters and falls back to text when unavailable; `required` requires a native handler; `off` disables native modality handlers |
| `ARC_RUNTIME_MMPROJ_USE_GPU`       |             `true` | Allow the MTMD projector handler to use GPU processing                                                                                                    |

The configured model path must point to an existing GGUF file.

### Performance and Context

| Variable                            | Default | Description                                          |
| ----------------------------------- | ------: | ---------------------------------------------------- |
| `ARC_RUNTIME_FLASH_ATTN`            |  `true` | Enable Flash Attention when supported by the backend |
| `ARC_RUNTIME_KV_CACHE_TYPE_K`       |   `f16` | KV cache key format: `f16`, `q8_0`, or `q4_0`        |
| `ARC_RUNTIME_KV_CACHE_TYPE_V`       |   `f16` | KV cache value format: `f16`, `q8_0`, or `q4_0`      |
| `ARC_RUNTIME_GEN_TIMEOUT_S`         |   `300` | Maximum generation operation timeout in seconds      |
| `ARC_RUNTIME_CONTEXT_SAFETY_MARGIN` |    `16` | Reserved safety margin in context tokens             |
| `ARC_RUNTIME_CONTEXT_SNAPSHOT_MAX_BYTES` | `2147483648` | Maximum total host-RAM snapshot storage (2 GiB) |
| `ARC_RUNTIME_CONTEXT_IDLE_TTL_S` | `3600` | Expire inactive contexts after this many seconds when accessed (minimum 60) |
| `ARC_RUNTIME_CONTEXT_MESSAGES_MAX_BYTES` | `16777216` | Maximum serialized prompt-message state per context (16 MiB; minimum 1,024 bytes) |
| `ARC_RUNTIME_MAX_OUTPUT_TOKENS`     |  `3072` | Default generation budget for ordinary output        |
| `ARC_RUNTIME_MAX_TOOL_CALL_TOKENS`  |  `4096` | Default generation budget for tool-enabled requests  |

The `auto` GPU-layer setting estimates offloading based on available VRAM and model information. Set an integer to use a fixed number of layers.

Quantized KV cache formats can reduce memory consumption, but they may affect inference performance or numerical fidelity. Use formats supported by the installed llama.cpp backend.

### Multimodal and Audio Configuration

| Variable                              |                  Default | Description                                                                                       |
| ------------------------------------- | -----------------------: | ------------------------------------------------------------------------------------------------- |
| `ARC_RUNTIME_AUDIO_LANGUAGE`          |                     `en` | Default STT language (ISO code, e.g. `de`)                                                        |
| `ARC_RUNTIME_AUDIO_LANGUAGES`         |                    empty | Additional allowed languages, comma-separated (e.g. `de,en`); default language is always included |
| `ARC_RUNTIME_AUDIO_MODEL_ARCH`        |         `tiny-streaming` | STT model size; `tiny-streaming` is the lightweight default                                       |
| `ARC_RUNTIME_AUDIO_MODEL_CACHE_PATH`  | `~/.cache/arc/moonshine` | Cache root for automatically downloaded STT models                                                |
| `ARC_RUNTIME_AUDIO_AUTO_DOWNLOAD`     |                   `true` | Download the requested language model lazily on its first audio request                           |
| `ARC_RUNTIME_MOONSHINE_MODEL_PATH`    |                    empty | Optional pre-downloaded model directory for the default language                                  |
| `ARC_RUNTIME_MOONSHINE_MODEL_ARCH`    |         `tiny-streaming` | Architecture of the manually supplied legacy model path                                           |
| `ARC_RUNTIME_ALLOW_REMOTE_MEDIA`      |                  `false` | Allow fetching HTTPS media URLs; disabled by default                                              |
| `ARC_RUNTIME_MAX_IMAGE_BYTES`         |               `20971520` | Maximum image input size (20 MiB)                                                                 |
| `ARC_RUNTIME_MAX_AUDIO_BYTES`         |              `104857600` | Maximum audio input size (100 MiB)                                                                |
| `ARC_RUNTIME_MAX_VIDEO_BYTES`         |              `524288000` | Maximum video input size (500 MiB)                                                                |
| `ARC_RUNTIME_FFMPEG_PATH`             |                 `ffmpeg` | FFmpeg executable used for audio decoding and video frame extraction                              |
| `ARC_RUNTIME_VIDEO_FPS`               |                    `1.0` | Default frame sampling rate for video fallback (0.1–2.0)                                          |
| `ARC_RUNTIME_VIDEO_MAX_FRAMES`        |                      `8` | Maximum number of frames extracted from one video (1–32)                                          |
| `ARC_RUNTIME_IMAGE_TOKEN_RESERVATION` |                   `1024` | Conservative token budget reserved per image                                                      |
| `ARC_RUNTIME_AUDIO_TOKEN_RESERVATION` |                   `2048` | Conservative token budget reserved per native audio part                                          |
| `ARC_RUNTIME_VIDEO_TOKEN_RESERVATION` |                   `4096` | Conservative token budget reserved per native video part                                          |

Install FFmpeg separately. `moonshine-voice` is a runtime dependency; model assets are downloaded lazily based on the configured language and cached on disk. Set a short explicit language allowlist to keep storage use predictable. Korean and Ukrainian are available only through older non-streaming models at present; consult the upstream model table for current accuracy and licensing details. If neither a native audio adapter nor the STT fallback is available, audio input returns a clear error rather than being silently ignored.

### Generation and Sampling

| Variable                                    | Default | Description                                                |
| ------------------------------------------- | ------: | ---------------------------------------------------------- |
| `ARC_RUNTIME_TOOL_PROTOCOL`                 |  `auto` | Tool protocol detection or selection                       |
| `ARC_RUNTIME_GRAMMAR_CONSTRAINED_TOOLS`     | `false` | Constrain supported native tool-call output with a grammar |
| `ARC_RUNTIME_STOP_SEQUENCES`                |   empty | Comma-separated stop sequences                             |
| `ARC_RUNTIME_SAMPLING_TEMPERATURE`          |   `0.7` | Default sampling temperature                               |
| `ARC_RUNTIME_SAMPLING_TOP_P`                |   `0.8` | Default nucleus sampling value                             |
| `ARC_RUNTIME_SAMPLING_TOP_K`                |    `20` | Default top-k sampling value                               |
| `ARC_RUNTIME_SAMPLING_MIN_P`                |   `0.0` | Default minimum probability sampling value                 |
| `ARC_RUNTIME_SAMPLING_REPEAT_PENALTY`       |   `1.0` | Repetition penalty                                         |
| `ARC_RUNTIME_SAMPLING_TEMPERATURE_THINKING` |   `0.6` | Temperature used in thinking mode                          |
| `ARC_RUNTIME_SAMPLING_TOP_P_THINKING`       |  `0.95` | Top-p used in thinking mode                                |
| `ARC_RUNTIME_SAMPLING_TOP_K_THINKING`       |    `20` | Top-k used in thinking mode                                |
| `ARC_RUNTIME_SAMPLING_MIN_P_THINKING`       |   `0.0` | Min-p used in thinking mode                                |

Request-level sampling parameters can override the runtime defaults where supported by the API.

### Embedding Configuration

Embeddings use a dedicated model configuration. The embedding model is loaded lazily when the first embedding request is received.

| Variable                                 | Default | Description                                                                |
| ---------------------------------------- | ------: | -------------------------------------------------------------------------- |
| `ARC_RUNTIME_EMBEDDING_MODEL_PATH`       |   empty | Dedicated embedding GGUF path; disabled when empty                         |
| `ARC_RUNTIME_EMBEDDING_POOLING`          |  `last` | Pooling strategy: `unspecified`, `mean`, `cls`, or `last`                  |
| `ARC_RUNTIME_EMBEDDING_N_CTX`            |  `8192` | Embedding model context window                                             |
| `ARC_RUNTIME_EMBEDDING_N_BATCH`          |  `2048` | Embedding batch size                                                       |
| `ARC_RUNTIME_EMBEDDING_N_GPU_LAYERS`     |  `auto` | Embedding model GPU layers                                                 |
| `ARC_RUNTIME_EMBEDDING_FORMAT`           | `qwen3` | Input formatting: `qwen3` or `plain`                                       |
| `ARC_RUNTIME_EMBEDDING_NORMALIZE`        |  `true` | Normalize returned embedding vectors                                       |
| `ARC_RUNTIME_EMBEDDING_FALLBACK_TO_CHAT` | `false` | Explicitly allow a second copy of the chat model to be used for embeddings |

The recommended configuration is to use a dedicated embedding model instead of loading another copy of the chat model.

For Qwen3 embedding models, use `ARC_RUNTIME_EMBEDDING_POOLING=last`.

When no embedding model is configured, embedding requests return an error rather than silently using the chat model.

### Debugging

| Variable              | Default | Description                             |
| --------------------- | ------: | --------------------------------------- |
| `ARC_RUNTIME_DEBUG`   |  `true` | Enable runtime and parser debug tracing |
| `ARC_RUNTIME_VERBOSE` | `false` | Enable verbose llama.cpp logging        |

Debug tracing can expose detailed prompt and parser information. Disable it during normal operation unless troubleshooting requires it.

## Runtime Resource Management

The runtime maintains one shared main model context and serializes operations against it. Legacy requests remain stateless; requests that carry both ARC client and context headers opt into retained state.

### KV cache behavior

For a retained context, the active llama.cpp sequence remains live after a successful turn so the next appended prompt can reuse its cached prefix. When another client context is activated, the current sequence is saved to bounded host RAM before being cleared. A compatible inactive snapshot can later be restored without reloading model weights. A failed save never clears the active context.

Without a retained context, chat and completion requests still begin from a clean sequence and clear their KV state after generation. This preserves existing OpenAI-compatible isolation semantics.

Clearing KV sequence contents makes positions reusable but does not deallocate the preallocated KV buffer or return its reserved VRAM to the operating system. Consequently, `nvidia-smi` may continue to report high allocated VRAM.

`POST /v1/runtime/cache/clear` is an explicit global administrative operation. It clears the live sequence and invalidates every binary context snapshot, while retaining in-process message representations for reconstruction. Use the per-context suspend/release endpoints for ordinary client lifecycle operations.

### Model lifecycle

Model loading and unloading are managed by the ARC service lifecycle.

The runtime does not expose remote model load or unload endpoints. Model resources are released during service shutdown.

## Security

The runtime currently exposes no authentication or per-client authorization.

It binds to `127.0.0.1` by default and is intended for local use. Do not expose the API directly to an external network. Use an authenticated gateway and suitable access controls if remote access is required.

Remote media fetching is disabled by default. Only enable it for trusted clients; base64/inline data URLs or a controlled client-side upload flow are preferred. Always keep media byte limits configured, and treat FFmpeg and model handlers as parsers of untrusted input.
