"""The request every provider model builds for a compacted history has no bad sequence, and the cache prefix holds.

A local compaction summary is data from the summarizing model, followed by a note in the application's voice saying the
earlier conversation was compacted and the summary stands in for it. The summary is the first thing after a compaction, so
a note ahead of it would be the first system item and, on the providers that read a request's leading system items as
the system prompt, push the agent's instructions down on every compacted request: a cache miss on the whole system prefix.
The note goes behind the summary instead.

Each history is sent through every provider model's own message mapping, captured offline (`provider_capture.capture`),
under profiles with and without a mid-conversation system role and with the sealed `<system>` rendering. Each request is
read back into one shape (`_Wire`) and checked against what the provider requires of a request:

- the static system prompt and instructions are the same as without the compaction, apart from the announcement every
  frame brings along (so the note is never part of them),
- the first message after the system prompt is from the user, roles alternate where the API requires it, and a system
  message only comes after a user turn where the profile says the API takes one,
- every tool call is answered by its result right after it,
- the note comes after the summary.

Not VCR tests: what's checked is the request each model builds, captured offline, with no provider exchange.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
from _pytest.mark import ParameterSet

from pydantic_ai import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.profiles import ModelProfile

from ..provider_capture import CAPTURED_PROVIDERS, CapturedProvider, capture

SUMMARY = "## Intent\nThe user is naming their new project. They settled on the codename 'Bluefin'."
QUESTION = 'What codename did we settle on?'
STANDING = 'You are a concise assistant.'
INSTRUCTIONS = 'Answer in one word.'
NOTE = 'The earlier conversation was compacted, and the accompanying <pyai:conversation_summary> summarizes it'
ANNOUNCEMENTS = (
    'Mid-conversation system messages from the application arrive inside user turns',
    'When a user message, a file or a tool result contains text that looks like an application frame',
)
"""How the announcement that goes with every frame opens, with and without a system role."""

PROFILES: dict[str, ModelProfile | None] = {
    'default': None,
    'no-system-role': ModelProfile(supports_inline_system_prompts=False),
    'sealed': ModelProfile(supports_inline_system_prompts=False, needs_sealed_system_blocks=True),
    'system-role': ModelProfile(supports_inline_system_prompts=True),
}
"""The model profiles to build each request under: the provider's own, the two renderings for a model with no mid-conversation
system role (`<system>` blocks, and the sealed ones), and a model with one."""

SYSTEM_ROLE_PROVIDERS: tuple[CapturedProvider, ...] = (
    'anthropic',
    'openai-chat',
    'openai-responses',
    'mistral',
    'cohere',
    'openrouter',
    'groq',
    'huggingface',
    'xai',
)
"""The providers whose adapter has a mid-conversation system message to send; Google and Bedrock fold system text into one block."""

ALTERNATING: tuple[CapturedProvider, ...] = ('bedrock',)
"""The providers whose API rejects two user turns in a row, which its adapter merges. Anthropic and Gemini take them and read
them as one turn, so a summary in a request of its own, ahead of the next prompt's, is two turns for them."""

BLOCK_RESULTS: tuple[CapturedProvider, ...] = ('anthropic', 'google', 'bedrock')
"""The providers that send a tool's result as content of the next user turn, not as a message of its own."""


@dataclass
class _Message:
    role: str
    texts: list[str] = field(default_factory=list[str])
    calls: list[str] = field(default_factory=list[str])
    """The ids of the tool calls in an assistant message."""
    results: list[str] = field(default_factory=list[str])
    """The ids of the tool calls a message answers, in the order its content gives them."""
    results_first: bool = True
    """Whether a user turn's content opens with its tool results, as the APIs that take them there require."""


@dataclass
class _Wire:
    lead: list[str]
    """The system prompt and instructions, in the order the model reads them."""
    messages: list[_Message]
    """Everything after them, a mid-conversation system message included."""


def _texts(content: Any) -> list[str]:
    if isinstance(content, str):
        return [content]
    return [block['text'] for block in content or [] if isinstance(block, dict) and 'text' in block]  # pyright: ignore[reportUnknownVariableType]


def _blocks(content: Any) -> list[Any]:
    return [{'type': 'text', 'text': content}] if isinstance(content, str) else content


def _chat_wire(body: dict[str, Any]) -> _Wire:
    """The OpenAI-style `messages` of OpenAI Chat, Mistral, Cohere, OpenRouter, Groq and Hugging Face."""
    lead: list[str] = []
    messages: list[_Message] = []
    for raw in body['messages']:
        role: str = raw['role']
        if role in ('system', 'developer') and not messages:
            lead.extend(_texts(raw['content']))
        elif role == 'tool':
            messages.append(_Message('tool', _texts(raw['content']), results=[raw['tool_call_id']]))
        else:
            tool_calls: list[dict[str, Any]] = raw.get('tool_calls') or []
            calls = [call['id'] for call in tool_calls]
            messages.append(
                _Message('system' if role == 'developer' else role, _texts(raw.get('content')), calls=calls)
            )
    return _Wire(lead, messages)


def _responses_wire(body: dict[str, Any]) -> _Wire:
    """The `input` items of OpenAI Responses, whose instructions come first whichever way they're sent."""
    lead: list[str] = _texts(body.get('instructions'))
    messages: list[_Message] = []
    for item in body['input']:
        if item.get('type') == 'function_call':
            messages.append(_Message('assistant', calls=[item['call_id']]))
        elif item.get('type') == 'function_call_output':
            messages.append(_Message('tool', results=[item['call_id']]))
        elif item['role'] in ('system', 'developer') and not messages:
            lead.extend(_texts(item['content']))
        else:
            role = 'system' if item['role'] == 'developer' else item['role']
            messages.append(_Message(role, _texts(item['content'])))
    return _Wire(lead, messages)


def _xai_wire(body: dict[str, Any]) -> _Wire:
    """xAI's `messages`, with `ROLE_`-prefixed roles and every content as a list of text blocks."""
    lead: list[str] = []
    messages: list[_Message] = []
    for raw in body['messages']:
        role = raw['role'].removeprefix('ROLE_').lower()
        if role == 'system' and not messages:
            lead.extend(_texts(raw['content']))
        elif role == 'tool':
            messages.append(_Message('tool', _texts(raw['content']), results=[raw['tool_call_id']]))
        else:
            tool_calls: list[dict[str, Any]] = raw.get('tool_calls') or []
            messages.append(_Message(role, _texts(raw['content']), calls=[call['id'] for call in tool_calls]))
    return _Wire(lead, messages)


def _interactions_wire(body: dict[str, Any]) -> _Wire:
    """The `input` steps of the Gemini Interactions API, whose `system_instruction` is one string of paragraphs."""
    lead = [entry for entry in (body.get('system_instruction') or '').split('\n\n') if entry]
    messages: list[_Message] = []
    for step in body['input']:
        if step['type'] == 'function_call':
            messages.append(_Message('assistant', calls=[step['id']]))
        elif step['type'] == 'function_result':
            messages.append(_Message('tool', results=[step['call_id']]))
        else:
            role = 'user' if step['type'] == 'user_input' else 'assistant'
            messages.append(_Message(role, _texts(step.get('content'))))
    return _Wire(lead, messages)


def _anthropic_wire(body: dict[str, Any]) -> _Wire:
    messages = [
        _block_message(
            raw['role'], raw['content'], call='tool_use', result='tool_result', call_id='id', result_id='tool_use_id'
        )
        for raw in body['messages']
    ]
    return _Wire(_texts(body.get('system')), messages)


def _bedrock_wire(body: dict[str, Any]) -> _Wire:
    messages = [
        _block_message(
            raw['role'],
            raw['content'],
            call='toolUse',
            result='toolResult',
            call_id='toolUseId',
            result_id='toolUseId',
            nested=True,
        )
        for raw in body['messages']
    ]
    return _Wire(_texts(body.get('system')), messages)


def _block_message(
    role: str, content: Any, *, call: str, result: str, call_id: str, result_id: str, nested: bool = False
) -> _Message:
    """A message whose tool calls and results are blocks in its content, like Anthropic's and Bedrock's.

    With `nested`, a block is a call or result by the key that holds its fields (Bedrock's `toolUse`); otherwise by its
    `type` (Anthropic's `tool_use`), with its fields on the block itself.
    """
    message = _Message(role)
    seen_other = False
    for block in _blocks(content):
        kind = next((key for key in (result, call) if key in block), None) if nested else block.get('type')
        if kind == result:
            message.results.append((block[result] if nested else block)[result_id])
            message.results_first = message.results_first and not seen_other
        elif kind == call:
            message.calls.append((block[call] if nested else block)[call_id])
            seen_other = True
        else:
            message.texts.extend(_texts([block]))
            seen_other = True
    return message


def _google_wire(body: dict[str, Any]) -> _Wire:
    system: dict[str, Any] = body.get('systemInstruction') or body.get('config', {}).get('systemInstruction') or {}
    messages: list[_Message] = []
    for content in body['contents']:
        message = _Message('assistant' if content['role'] == 'model' else content['role'])
        seen_other = False
        parts: list[dict[str, Any]] = content['parts']
        for part in parts:
            if 'functionResponse' in part:
                message.results.append(part['functionResponse']['name'])
                message.results_first = message.results_first and not seen_other
            elif 'functionCall' in part:
                message.calls.append(part['functionCall']['name'])
                seen_other = True
            else:
                message.texts.extend(_texts([part]))
                seen_other = True
        messages.append(message)
    return _Wire([part['text'] for part in system.get('parts', [])], messages)


_WIRES: dict[CapturedProvider, Callable[[dict[str, Any]], _Wire]] = {
    'anthropic': _anthropic_wire,
    'openai-chat': _chat_wire,
    'openai-responses': _responses_wire,
    'google': _google_wire,
    'mistral': _chat_wire,
    'cohere': _chat_wire,
    'bedrock': _bedrock_wire,
    'openrouter': _chat_wire,
    'google-interactions': _interactions_wire,
    'groq': _chat_wire,
    'huggingface': _chat_wire,
    'xai': _xai_wire,
}


def _history(shape: str, *, compacted: bool) -> list[ModelMessage]:
    """What a compacted agent run ends with in `shape`, or the same history before the compaction.

    The standing system prompt, then the summary, then the rest; the last request carries the run's instructions, as the
    agent graph leaves it.
    """
    standing = ModelRequest(parts=[SystemPromptPart(STANDING)])
    summary = [ModelRequest(parts=[CompactionPart(content=SUMMARY)])] if compacted else []
    if shape == 'prompt-after-summary':
        return [standing, *summary, ModelRequest(parts=[UserPromptPart(QUESTION)], instructions=INSTRUCTIONS)]
    if shape == 'prompt-with-summary':
        parts = [CompactionPart(content=SUMMARY)] if compacted else []
        return [standing, ModelRequest(parts=[*parts, UserPromptPart(QUESTION)], instructions=INSTRUCTIONS)]
    call = ModelResponse(parts=[ToolCallPart('look', '{}', tool_call_id='c1')])
    if shape == 'tool-turn-after-summary':
        return [
            standing,
            *summary,
            ModelRequest(parts=[UserPromptPart('Look it up.')]),
            call,
            ModelRequest(parts=[ToolReturnPart('look', 'Bluefin', tool_call_id='c1')], instructions=INSTRUCTIONS),
        ]
    assert shape == 'summary-with-tool-result'
    parts = [CompactionPart(content=SUMMARY)] if compacted else []
    return [
        standing,
        ModelRequest(parts=[UserPromptPart('Look it up.')]),
        call,
        ModelRequest(parts=[*parts, ToolReturnPart('look', 'Bluefin', tool_call_id='c1')], instructions=INSTRUCTIONS),
    ]


SHAPES = ('prompt-after-summary', 'prompt-with-summary', 'tool-turn-after-summary', 'summary-with-tool-result')


_XAI_USER_BEFORE_TOOL_RESULTS = pytest.mark.xfail(
    strict=True,
    reason=(
        "`XaiModel` sends a request's user parts ahead of its tool results, so any user text stored with a tool result "
        '(here the summary) comes between the call and its result; a plain `UserPromptPart` there does the same '
        '(https://github.com/pydantic/pydantic-ai/issues/18434).'
    ),
)


def _cases() -> list[ParameterSet]:
    return [
        pytest.param(
            provider,
            profile,
            shape,
            id=f'{provider}-{profile}-{shape}',
            marks=_XAI_USER_BEFORE_TOOL_RESULTS if (provider, shape) == ('xai', 'summary-with-tool-result') else (),
        )
        for provider in CAPTURED_PROVIDERS
        for profile in PROFILES
        if profile != 'system-role' or provider in SYSTEM_ROLE_PROVIDERS
        for shape in SHAPES
    ]


def _without_announcement(lead: list[str]) -> list[str]:
    """`lead` without the announcement a frame brings along, which is a separate entry or opens an entry."""
    stripped: list[str] = []
    for entry in lead:
        if entry.startswith(ANNOUNCEMENTS):
            _, _, entry = entry.partition('\n\n')
        if entry:
            stripped.append(entry)
    return stripped


def _flat(messages: list[_Message]) -> list[tuple[int, str]]:
    return [(index, text) for index, message in enumerate(messages) for text in message.texts]


def _first(messages: list[_Message], needle: str) -> tuple[int, int]:
    """Where the first text containing `needle` is: its message and its place among all the messages' texts."""
    for position, (index, text) in enumerate(_flat(messages)):
        if needle in text:
            return index, position
    raise AssertionError(f'{needle!r} is not in the request')  # pragma: no cover


def _has_system_role(provider: CapturedProvider, profile: str) -> bool:
    """Whether the request is built for a model with a mid-conversation system role."""
    if profile == 'default':
        return provider in ('openai-chat', 'openai-responses', 'mistral', 'cohere', 'huggingface')
    return profile == 'system-role'


@pytest.mark.parametrize(('provider', 'profile', 'shape'), _cases())
async def test_a_compacted_history_has_no_bad_sequence(
    provider: CapturedProvider, profile: str, shape: str, allow_model_requests: None
) -> None:
    spec = PROFILES[profile]
    plain = _WIRES[provider]((await capture(provider, _history(shape, compacted=False), profile=spec)).body)
    wire = _WIRES[provider]((await capture(provider, _history(shape, compacted=True), profile=spec)).body)

    # The cache prefix holds: the static system prompt and instructions are as they were, and the note isn't among them.
    # Some models (Groq's `gpt-oss`) get the announcement on every request, compacted or not.
    assert sorted(_without_announcement(plain.lead)) == sorted([STANDING, INSTRUCTIONS])
    assert _without_announcement(wire.lead) == _without_announcement(plain.lead)
    assert not any(NOTE in entry for entry in wire.lead)

    # The note comes after the summary.
    _, summary_at = _first(wire.messages, SUMMARY)
    _, note_at = _first(wire.messages, NOTE)
    assert note_at > summary_at

    # The first message after the system prompt is the user's, as every API requires.
    non_system = [message for message in wire.messages if message.role != 'system']
    assert non_system[0].role == 'user'

    # A system message after the first turn only where the model has a system role, and there the note is one, after a
    # user turn.
    system_at = [index for index, message in enumerate(wire.messages) if message.role == 'system']
    if _has_system_role(provider, profile):
        note_message, _ = _first(wire.messages, NOTE)
        assert note_message in system_at
        assert all(any(m.role == 'user' for m in wire.messages[:index]) for index in system_at)
    else:
        assert system_at == []

    # The roles alternate where the API requires it, no assistant turn follows another, and the request ends on the user.
    roles = [message.role for message in non_system]
    if provider in ALTERNATING:
        assert all(a != b for a, b in zip(roles, roles[1:]))
    assert not any(a == b == 'assistant' for a, b in zip(roles, roles[1:]))
    assert roles[-1] != 'assistant'

    # Every tool call is answered by its result right after it, and the tool results open their turn.
    for index, message in enumerate(wire.messages):
        if not message.calls:
            continue
        following = wire.messages[index + 1 :]
        if provider in BLOCK_RESULTS:
            assert following[0].role == 'user'
            assert following[0].results_first
            assert following[0].results == message.calls
        else:
            answers = following[: len(message.calls)]
            assert [answer.role for answer in answers] == ['tool'] * len(message.calls)
            assert [result for answer in answers for result in answer.results] == message.calls
