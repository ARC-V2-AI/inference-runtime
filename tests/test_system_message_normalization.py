from __future__ import annotations

from arc_v2_inference_runtime.types import ChatRequest, TextContentPart


def _request(messages: list[dict]) -> ChatRequest:
    return ChatRequest.model_validate({"messages": messages})


def test_single_system_message_is_moved_to_the_beginning():
    request = _request(
        [
            {"role": "user", "content": "first user message"},
            {"role": "assistant", "content": "assistant response"},
            {"role": "system", "content": "agent instructions"},
            {"role": "user", "content": "latest user message"},
        ]
    )

    assert [message.role for message in request.messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert request.messages[0].content == "agent instructions"


def test_multiple_system_messages_are_merged_in_original_order():
    request = _request(
        [
            {"role": "system", "content": "base instructions"},
            {"role": "user", "content": "first user message"},
            {"role": "assistant", "content": "assistant response"},
            {"role": "system", "content": "memory instructions"},
            {"role": "user", "content": "latest user message"},
        ]
    )

    assert [message.role for message in request.messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert request.messages[0].content == (
        "base instructions\n\nmemory instructions"
    )


def test_mixed_text_and_structured_system_content_is_preserved():
    request = _request(
        [
            {
                "role": "system",
                "content": [{"type": "text", "text": "base instructions"}],
            },
            {"role": "user", "content": "question"},
            {"role": "system", "content": "additional instructions"},
        ]
    )

    content = request.messages[0].content
    assert isinstance(content, list)
    assert [part.text for part in content if isinstance(part, TextContentPart)] == [
        "base instructions",
        "\n\n",
        "additional instructions",
    ]
    assert [message.role for message in request.messages] == ["system", "user"]


def test_messages_without_system_role_keep_their_order():
    original = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second"},
    ]
    request = _request(original)

    assert [message.role for message in request.messages] == ["user", "assistant"]
    assert [message.content for message in request.messages] == ["first", "second"]



def test_empty_chat_messages_are_valid_for_context_deltas():
    request = ChatRequest.model_validate({"messages": []})
    assert request.messages == []



def test_empty_chat_messages_are_valid_for_context_deltas():
    request = ChatRequest.model_validate({"messages": []})
    assert request.messages == []
