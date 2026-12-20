# ARC Inference Client — Retained Context and Delta API Migration Spec

**Status:** Companion specification for a future ARC-V2-AI/inference-client implementation  
**Backend target:** inference-runtime PR #3 — feat/runtime-foundation-events-and-validation  
**Backend API version:** 0.3.12 proposed in the open PR; not yet merged  
**Scope:** Client SDK changes required to use Runtime-owned inference/KV context state.  
**Important:** This document specifies future Client work. No source code in the inference-client repository is changed by the Runtime implementation.

---

## 1. Purpose

The Inference Client should stop transmitting the complete conversation transcript to the Runtime on every chat request. It should keep the authoritative conversation locally, create a Runtime context once, and send only messages added since the previous successful turn.

The Runtime keeps the active llama.cpp sequence and can snapshot an inactive sequence to bounded host RAM. This allows Client A to continue with its previous inference context after Client B has used the same loaded model, without reloading model weights and without retransmitting Client A's full conversation.

The design target is one shared 8B–9B-or-smaller local model on a machine with approximately 8 GB VRAM. The primary optimization is to retain one active KV sequence and suspend/resume other clients, rather than allocate several simultaneous full KV sequences.

The Client remains responsible for:
- The complete conversation transcript and durable session archive.
- Tool execution and tool-result storage.
- Original files, media assets and full tool outputs.
- Memory service integration and retrieval.
- Producing bounded summaries when older history must be compacted.
- Agent orchestration, subagent planning and recovery after Runtime loss.

The Runtime remains responsible for:
- The loaded model and model-specific prompt rendering/tokenization.
- One active llama.cpp inference sequence.
- Context snapshots, compatibility checks, restore and release.
- Exact token-budget enforcement and existing overflow policies.
- Context lifecycle and progress events.

A Runtime context is not the Client's conversation database or long-term memory.

## 2. Backend contract available to the SDK

The Runtime branch adds the following context routes:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | /v1/runtime/contexts | Create an opaque context owned by one Client ID |
| GET | /v1/runtime/contexts/{context_id} | Read context and snapshot status |
| POST | /v1/runtime/contexts/{context_id}/suspend | Snapshot the live sequence and release its KV positions |
| POST | /v1/runtime/contexts/{context_id}/resume | Restore a compatible snapshot or mark the context for reconstruction |
| DELETE | /v1/runtime/contexts/{context_id} | Release one context and its snapshot |

The existing OpenAI-compatible endpoint remains POST /v1/chat/completions. Retained contexts currently support text-only turns; requests containing image, audio or video parts are rejected with HTTP 409 and must use the existing stateless multimodal path instead.

When the caller omits X-ARC-Context-ID, the endpoint keeps its legacy stateless behavior. When the caller supplies both X-ARC-Client-ID and X-ARC-Context-ID, the request enters retained-context mode and its messages array contains only new messages since the previous successful turn.

### Required headers

| Header | Required | Meaning |
| --- | --- | --- |
| X-ARC-Client-ID | Yes for context operations | Stable opaque identifier for the owning Client instance |
| X-ARC-Context-ID | Chat requests in retained mode | Opaque Runtime context identifier, returned by context creation |
| X-ARC-Request-ID | Optional | Request correlation ID echoed by Runtime and included in ARC events |
| X-ARC-Session-ID | Optional | Client/application session correlation ID |
| X-ARC-Parent-Request-ID | Optional | Correlates a child/subagent request with its parent request |

X-ARC-Client-ID is an ownership namespace, not an authentication credential. The Runtime is still local-first and has no built-in authentication. The SDK must not expose the Runtime directly to untrusted networks without an authenticated gateway.

The SDK should generate or configure a stable client ID for its Runtime client instance. It should not use a human user name, email address or other personal identifier. The same client ID must be used for context creation, chat, status, suspend, resume and delete operations.

## 3. Proposed public SDK shape

The exact class and method names should be adapted to the existing Inference Client style. The following is a conceptual target, not a frozen public API:

    client = InferenceClient(...)

    context = client.contexts.create(
        messages=[
            {"role": "system", "content": trusted_system_prompt},
        ],
    )

    response = context.chat(
        messages=[
            {"role": "user", "content": "Explain KV caching."},
        ],
    )

    response = context.chat(
        messages=[
            {"role": "user", "content": "Now explain prefix reuse."},
        ],
    )

The context handle should retain the context_id and the owning client_id. The Client should continue storing the full transcript and should not rely on Runtime context status as a transcript source.

Recommended context-handle operations:
- create(...): create the remote Runtime context and seed optional initial messages.
- chat(messages=...): send only the new message/tool-result delta.
- status(): inspect Runtime liveness and snapshot status.
- suspend(): explicitly snapshot the context when the application knows it will be idle.
- resume(): explicitly restore a context; normal chat requests also activate it automatically.
- release() or close(): delete the remote context and local handle.

Keep the existing stateless client.chat.completions.create(messages=full_history, ...) behavior backwards-compatible. Do not silently convert legacy callers to retained contexts. The SDK should make retained mode explicit through a context/session handle.

If the SDK has both synchronous and asynchronous clients, expose equivalent behavior in both rather than changing the project's established concurrency conventions.

## 4. Delta-message protocol — the critical rule

For a retained context, the Client sends only the messages that have not yet been accepted into that Runtime context.

Example sequence:
1. Client creates a context with its trusted system prompt.
2. Client sends one new user message.
3. Runtime renders the retained system prompt plus that new user message, evaluates the prompt and generates an assistant response.
4. Runtime stores the assistant response in its retained message representation.
5. The Client stores the same assistant response in its own durable transcript.
6. On the next user turn, the Client sends only the new user message.

Do not resend the system prompt, earlier user messages or prior assistant responses on every call. The Runtime enforces this contract for every retained-context chat request, including the first one: only new user/tool messages are accepted; system or assistant messages are rejected with HTTP 409. Seed system instructions and any assistant history during context creation/rehydration, not as a later delta.

### Tool-call cycles

The Runtime also retains the assistant message containing a completed tool call. Therefore the next request after tool execution must include only the new tool-result message(s), not the assistant tool-call message again.

The order in the Client's durable transcript remains:
1. User message.
2. Assistant message containing tool call(s).
3. Tool result message(s).
4. Subsequent assistant response.
5. Next user message.

The Runtime already contains steps 1 and 2 after the assistant tool-call response has completed. After local tool execution, send only step 3 as the next delta. The Client must still append steps 2 and 3 to its own archive.

If a tool call produces multiple tool-result messages, send those new messages in their original order. Do not duplicate or reorder them.

### System-message immutability

The backend rejects new system messages after a context already contains messages. Use a new Runtime context when the trusted system prompt, security policy or core personality changes. The Client may inject a bounded Memory/summary context during initial context creation or deliberate rehydration; it should not attempt to mutate trusted system instructions mid-session.

### Multi-message deltas

A single request may contain multiple new messages, for example several tool results from the same completed assistant tool-call round. Send them together in their original order. Do not split a logically complete tool-result batch into separate requests unless the current agent orchestration explicitly requires that behavior.

## 5. Context lifecycle and Client A / Client B switching

The Runtime serializes access to the primary model context and keeps one active sequence. Context switching is automatic when a retained chat request is submitted for a different context ID:

1. Client A is active.
2. Client B submits a request.
3. Runtime saves A's llama.cpp state to bounded host RAM.
4. Runtime clears A's live KV sequence, making the positions reusable.
5. Runtime restores B's snapshot if it has a compatible one; otherwise B is rebuilt from its retained prompt messages on the next inference.
6. Client B generates.
7. When Client A submits its next request, the same process saves B and restores or reconstructs A.

The Runtime keeps the model weights loaded throughout ordinary context switches. The nvidia-smi allocation may remain high because clearing KV sequence contents does not necessarily deallocate the preallocated CUDA buffer. The optimization is reuse of the active sequence capacity, not a promise that CUDA allocations disappear from system monitoring.

The Client normally does not need to call suspend() before using another context. A context-specific chat request triggers activation/snapshotting automatically. Explicit suspend is useful when the application knows a context will remain idle and wants to release its live sequence before another task runs.

### Runtime storage limits

The Runtime branch currently uses these defaults:

| Setting | Default | Behavior |
| --- | ---: | --- |
| ARC_RUNTIME_CONTEXT_SNAPSHOT_MAX_BYTES | 2 GiB | Total host-RAM budget for binary context snapshots |
| ARC_RUNTIME_CONTEXT_IDLE_TTL_S | 3,600 seconds | Expire inactive contexts when the context registry is next accessed |
| ARC_RUNTIME_CONTEXT_MESSAGES_MAX_BYTES | 16 MiB | Maximum serialized prompt-message state per context |
| Context registry size | 64 | Maximum number of registered contexts |

Snapshots use process RAM only in this implementation. They are not written to disk and do not survive a Runtime process restart. Snapshot storage uses LRU eviction. If a binary snapshot is evicted or rejected as incompatible, the retained messages remain available for reconstruction until that context itself expires or is released.

The snapshot fingerprint includes model file identity metadata, GGUF model metadata, tokenizer-vocabulary signature and implementation, chat-template hash, llama-cpp-python version, effective context/KV/RoPE configuration, LoRA metadata and adapter information. A mismatch prevents binary restore. The next request rebuilds from the retained messages.

If saving the currently active context fails, or the configured RAM snapshot budget cannot accommodate it, the Runtime must not clear that active sequence. A non-streaming lifecycle operation reports a capacity error (HTTP 507). For a streaming chat request, a failure that occurs after HTTP SSE headers have been sent can only terminate the stream and emit a correlated request_failed ARC event; the Client must treat this as an unsuccessful turn and reconcile from its own archive rather than blindly retrying the delta.

### Runtime restart or missing context

After a Runtime restart, context IDs are gone. A request using an old context ID returns not found. The SDK must recover from its own persistent transcript/summary:
1. Create a new context.
2. Seed it with the trusted system prompt/security core and current Memory context.
3. Add a bounded structured summary of older conversation state if one is available.
4. Add the most recent complete user/tool/assistant cycles that fit.
5. Continue by sending only new deltas to the new context.

Never attempt to reconstruct from the Runtime's status response; it does not contain the transcript.

## 6. Client-owned transcript, archive and memory

The SDK must retain the full authoritative conversation independently of the Runtime. At minimum, the Client-side session store should record:
- Full message ordering and role/content fields, including assistant tool-call structures.
- Tool results and tool execution metadata.
- Original file/media references and source hashes.
- Full large tool outputs or archive references to their original payloads.
- Summary versions, summary provenance and the source message ranges represented by each summary.
- The active Runtime context_id, owning client_id, last successful turn ID and last known context status.
- Model/runtime fingerprint information where returned or useful for rehydration diagnostics.

The Runtime's bounded message state is only the working prompt representation. It may be compacted/truncated and may disappear on process restart, idle expiry, snapshot eviction or explicit release. It must never be treated as an archive.

### Recommended compaction order

The SDK/Agent/Memory layer should compact before the Runtime reaches a hard overflow:

1. Archive large or old tool outputs first. Keep a concise result summary, relevant fields and an opaque archive reference in the active context.
2. Remove exact duplicate messages or redundant formatting only when semantics and provenance are preserved.
3. Produce a bounded structured summary of older conversation segments through the Memory/Agent layer. Do not make the deterministic Runtime utility silently invoke another LLM to summarize.
4. Preserve trusted system/security instructions, currently required Memory context, task state and the bounded current summary.
5. Keep recent messages and the newest complete user/tool cycle intact.
6. Remove old source messages only when the Client has confirmed that they are represented by the summary or archive.
7. If protected context plus the current turn cannot fit, return a clear overflow error; do not silently discard the system prompt or newest user message.

Suggested versioned summary structure:

    {
      "schema_version": "1",
      "goal": "...",
      "constraints": ["..."],
      "important_facts": ["..."],
      "decisions": ["..."],
      "completed_tasks": ["..."],
      "open_tasks": ["..."],
      "next_action": "...",
      "source_refs": ["archive://..."]
    }

Set a hard token budget for the summary and validate its exact size after rendering it with the target model's chat template. Summary generation and source retrieval belong to the Client/Agent/Memory layer. The current Runtime backend does not perform automatic semantic summarization or resolve archive references.

Use POST /v1/context/inspect (or its existing inspection alias) to check the actual rendered token count before generating. The Runtime has a safety margin and generation budget, and its current context_overflow="truncate" fallback removes oldest complete turns while preserving system messages and the newest turn. This fallback is a final guard, not a replacement for Client-side archival and summary-aware compaction.

## 7. Retry, streaming and consistency

X-ARC-Request-ID is a correlation identifier for events and logs. It is not an idempotency key in the current backend. The Runtime does not yet maintain a durable per-turn deduplication ledger or replay a previously completed response based on request ID.

Therefore:
- Do not automatically retry a delta after an ambiguous network timeout if the Runtime may already have completed it.
- Do not append partial assistant stream content to the authoritative transcript as if it were a completed turn.
- Treat a stream that ends without a successful terminal completion as uncertain/failed.
- Reconcile the context from the Client archive by creating a new context with the last known confirmed transcript/summary.
- Keep a local turn/request journal so the UI can distinguish submitted, completed, failed and uncertain turns.
- Prefer a future backend X-ARC-Turn-ID / idempotency contract before enabling transparent automatic retries for retained-context requests.

A future SDK and backend iteration should add a per-context turn ID with bounded deduplication and response replay. This is intentionally listed as a follow-up; it is not implemented by this Runtime change.

For a successful stream, append the assistant message to the local transcript only after the SDK receives the final OpenAI-compatible stream completion. For tool calls, only execute accumulated tool calls after the stream confirms finish_reason="tool_calls"; do not execute partial tool-call fragments.

## 8. ARC progress events

Subscribe to GET /v1/runtime/events?request_id=<id> before submitting work, or use replay with Last-Event-ID. The SDK should forward the same correlation identifiers on the inference request.

For retained contexts, send X-ARC-Client-ID, X-ARC-Context-ID and X-ARC-Session-ID consistently so Runtime events can be associated with the correct local conversation. The event channel is separate from the OpenAI-compatible JSON/SSE response and must not be mixed into it.

Relevant Runtime event types include:
- context_created
- context_snapshot_started
- context_snapshot_failed
- context_suspend_completed
- context_restore_started
- context_restore_completed
- context_restore_fallback
- context_restore_failed
- context_release_completed
- context_budget_checked
- context_overflow
- request_accepted, request_started, request_completed, request_cancelled, request_failed

Event history and subscriber buffers are bounded and process-local. Events are observability signals, not durable session state. The Client must be able to recover from a missing event by checking the context status or reconciling its own turn journal.

## 9. Error handling expectations

| HTTP status | Meaning for the SDK | Recommended action |
| --- | --- | --- |
| 400 | Missing/invalid X-ARC-Client-ID or malformed request | Correct the local configuration/request; do not retry unchanged |
| 404 | Unknown context ID or ID not owned by the supplied Client ID | Rehydrate from local archive into a new context |
| 409 | Attempt to mutate system instructions after context initialization or lifecycle conflict | Create a new context with the new trusted instructions |
| 413 | Exact rendered prompt exceeds the available context budget | Compact/archive/rehydrate deliberately; do not silently drop protected context |
| 507 | Snapshot/message registry capacity was exceeded | Keep current context intact; explicitly suspend/release another context or increase configured host-RAM budget |
| 503 | Runtime/model unavailable or generation service error | Retry only when turn completion is known; otherwise reconcile from local archive |

On a context status response, inspect:
- status: idle, active, suspended or rebuild_required.
- active: whether this is the one live sequence.
- snapshot_available, snapshot_bytes, snapshot_budget_bytes, snapshot_bytes_in_use.
- prompt_tokens, message_count, message_state_bytes.
- restore_note: why reconstruction may be required.

A successful resume response contains restored, reused_live_sequence, reconstructed and the current context status.

## 10. Acceptance tests for the future inference-client change

The Client migration should not be considered complete until these behaviors are covered with fake Runtime transports and integration tests:

1. Delta-only conversation: create a context with one system message; submit a user delta; verify the next request does not resend old user/system/assistant messages.
2. Assistant persistence: verify the Client archives the assistant response returned by the Runtime but does not send it again as a delta.
3. Tool cycle: verify the assistant tool-call message is not duplicated on the next request; only the new tool-result messages are sent.
4. A/B/A context switching: use Client A, then Client B, then Client A again; verify A continues its prior context while the shared model remains loaded.
5. Explicit lifecycle: suspend, status, resume and release affect only the targeted context.
6. Ownership: a context ID paired with the wrong client ID is treated as not found.
7. Restart recovery: simulate Runtime restart/404; recreate context from the Client-owned summary and latest complete turns.
8. Snapshot budget failure: ensure the Client does not discard its archive or retry a delta blindly when the Runtime cannot snapshot the active context.
9. Context pressure: archive oversized tool output, supply a bounded summary and recent turns, then verify the exact prompt fits through the Runtime context inspection endpoint.
10. Streaming cancellation: verify partial assistant output is not recorded as a completed turn and the Client reconciles uncertain state.
11. Legacy compatibility: existing stateless chat/completion APIs and callers remain unchanged.
12. No transcript leakage: the Client does not send old full history on retained-context requests and does not place raw full tool outputs in Runtime events.
13. Text-only boundary: the Client uses stateless requests for multimodal turns and handles the Runtime's HTTP 409 retained-context rejection without corrupting local history.

## 11. Implementation sequence in the inference-client repository

1. Inspect the existing transport, public API, message models and local session/archive abstractions before changing public methods.
2. Add a small context resource/handle around the Runtime context endpoints, reusing the existing transport and serializers.
3. Add context/client/request correlation headers without changing the existing OpenAI request body schema.
4. Implement delta-message tracking and the assistant/tool-result bookkeeping rules above.
5. Keep the durable transcript and all archive/Memory in the existing client/application layer.
6. Add lifecycle and rehydration behavior, then test it against a Runtime with a fake model backend.
7. Add explicit docs/examples and mark the new context API as opt-in until compatibility testing is complete.

Avoid adding a new large session framework or another persistence system merely to use retained contexts. Reuse the Inference Client's current SDK abstractions and the existing ARC Memory service.

## 12. Backend implementation status and known gaps

The Runtime PR is still a draft and has not been merged. The backend branch adds the context lifecycle and delta-message protocol described above, alongside the earlier content-processing, Python tool-code validation and ARC event work.

The current Runtime implementation provides:
- Process-local context IDs scoped by X-ARC-Client-ID.
- Delta-message merging at /v1/chat/completions.
- A single active llama.cpp context with host-RAM save/restore between clients.
- Snapshot compatibility checks and bounded RAM/LRU policy.
- Fallback to reconstruction from retained bounded prompt messages.
- Per-context suspend/resume/status/release routes.
- Runtime capability and status reporting.
- Documentation and OpenAPI entries for the context endpoints.

The current implementation does not provide:
- Persistent context snapshots across Runtime process restarts.
- Durable conversation history, archives or long-term Memory.
- Per-turn idempotency or response replay after ambiguous transport failures.
- Runtime-managed semantic summarization or archive-reference retrieval.
- Multiple simultaneously live KV sequences in the primary model context.
- A completed inference-client SDK integration; that is the purpose of this companion spec.
- Retained-context support for image/audio/video turns. The current backend rejects these requests rather than implying unverified snapshot support.
- A hardware benchmark proving the 20–30 second suspend/restore target. Measure real times with the model and machine used in deployment.

The score matrix in the llama-cpp-python state object is compacted to its last row before storing a RAM snapshot. This relies on the binding's restore path forcing an evaluation before subsequent sampling. The fake-backend tests cover lifecycle invariants, but this optimization and the full save/restore path still require an integration test against the actual installed CUDA build.
