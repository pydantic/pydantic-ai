"""Shared implementation helpers for realtime providers."""

from __future__ import annotations

import io
import random
import wave
from collections.abc import Awaitable, Callable, MutableMapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Literal, assert_never, overload

import anyio

from .. import _model_errors
from .._capability_parts import LookalikeNaming, neutralized_structured_body, render_capability_part
from .._framing import (
    SYSTEM_TAG,
    LookalikeSource,
    frame,
    lookalike_frame_note,
    lookalike_note_announcement,
    lookalike_tags,
)
from .._instrumentation import get_instructions
from .._state_parts import drop_rewritten_state
from .._utils import dataclasses_no_defaults_repr, now_utc
from ..exceptions import UserError
from ..messages import (
    AudioUrl,
    BinaryAudio,
    BinaryContent,
    CachePoint,
    CapabilityPart,
    DocumentUrl,
    FilePart,
    ImageUrl,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    RetryFeedbackPart,
    SpeechPart,
    SpeechPartDelta,
    SystemPromptPart,
    TextContent,
    TextPart,
    ToolReturnPart,
    UploadedFile,
    UserContent,
    UserPromptPart,
    VideoUrl,
    _ConversationSummaryPart,  # pyright: ignore[reportPrivateUsage]
    _is_tool_result_part,  # pyright: ignore[reportPrivateUsage]
    _retry_feedback_speaks_for_the_harness,  # pyright: ignore[reportPrivateUsage]
    _tagged_append_parts,  # pyright: ignore[reportPrivateUsage]
)
from ..models import (
    ModelRequestParameters,
    _download_item,  # pyright: ignore[reportPrivateUsage]
    _drop_superseded_request_scoped_prompts,  # pyright: ignore[reportPrivateUsage]
    _lookalike_sources,  # pyright: ignore[reportPrivateUsage]
    _project_instruction_state,  # pyright: ignore[reportPrivateUsage]
    _render_append_blocks,  # pyright: ignore[reportPrivateUsage]
    _render_system_prompt_contexts,  # pyright: ignore[reportPrivateUsage]
    _standing_system_prompt_count,  # pyright: ignore[reportPrivateUsage]
    _summaries_as_data,  # pyright: ignore[reportPrivateUsage]
    _wrap_non_leading_system_prompts,  # pyright: ignore[reportPrivateUsage]
    prepare_return_schemas,
    resolve_request_tools,
)
from ..models._tool_choice import ResolvedToolChoice, resolve_tool_choice
from ..settings import FramingAnnouncement, ToolChoice
from ..tools import ToolDefinition
from .codec import TextContext
from .profiles import RealtimeModelProfile
from .settings import RealtimeModelSettings, ReconnectPolicy

if TYPE_CHECKING:
    from websockets.exceptions import InvalidStatus

    from ..native_tools import AbstractNativeTool


def _standing_system_prompt(messages: Sequence[ModelMessage]) -> list[SystemPromptPart]:
    """The `SystemPromptPart`s the first request of `messages` opens with."""
    first_request = next((message for message in messages if isinstance(message, ModelRequest)), None)
    if first_request is None:
        return []
    standing = first_request.parts[: _standing_system_prompt_count(first_request)]
    return [part for part in standing if isinstance(part, SystemPromptPart)]


def session_instructions(messages: Sequence[ModelMessage], model_request_parameters: ModelRequestParameters) -> str:
    """The instructions a realtime session is configured with.

    The standing system prompt the first request opens with comes first, then the resolved
    instructions, the order a standard run's providers send them in. `ModelRequest.instructions`
    recorded in `messages` are never read: only `model_request_parameters.instruction_parts` count.

    Both are rendered as a standard model renders them: append-mode blocks and appending dynamic system
    prompts as tagged `<pyai:context>` elements, so the changes a session delivers later can name them.
    """
    standing = _standing_system_prompt(messages)
    if any(part.context_id is not None for part in standing):
        (opening,) = _render_system_prompt_contexts(
            [ModelRequest(parts=[*standing])],
            inline_system=True,
            prefix_states_rule=bool(_tagged_append_parts(model_request_parameters.instruction_parts or [])),
        )
        standing = [part for part in opening.parts if isinstance(part, SystemPromptPart)]
    blocks = [part.content for part in standing if part.content]
    if instructions := get_instructions(messages, _render_append_blocks(model_request_parameters)):
        blocks.append(instructions)
    return '\n\n'.join(blocks)


def with_long_running_tools_note(instructions: str, tools: Sequence[ToolDefinition]) -> str:
    """The session instructions, followed by a line asking the model to announce its calls to the `long_running` tools.

    Unchanged when no tool sets [`long_running=True`][pydantic_ai.tools.ToolAnnotations.long_running]. For a model that
    keeps talking while a tool runs and has no per-tool way to say a tool is slow: it says one short line before
    calling one of these, and calls the others without announcing them.
    """
    names = [tool.name for tool in tools if tool.annotations is not None and tool.annotations.long_running]
    if not names:
        return instructions
    listed = ', '.join(f'`{name}`' for name in names)
    note = (
        f'These tools take a while to finish: {listed}. Before calling one of them, tell the user in one short '
        "sentence what you're doing. Call the other tools without announcing them."
    )
    return f'{instructions}\n\n{note}' if instructions else note


def render_instruction_change(
    history: Sequence[ModelMessage],
    request: ModelRequest,
    *,
    prefix: Sequence[InstructionPart],
    inline_system: bool,
) -> str:
    """The text a realtime session delivers a recorded instruction change as, rendered as a standard model renders it.

    `request` records the change (instruction deltas, or statements of appending dynamic system prompts) after
    `history`, and `prefix` are the instruction parts the session was opened with. Rendered the same every time, so
    a reconnect replays exactly what was sent.
    """
    messages = _project_instruction_state([*history, request], inline_system=inline_system, prefix=None)
    messages = _render_system_prompt_contexts(
        messages,
        inline_system=inline_system,
        prefix_states_rule=bool(_tagged_append_parts(prefix)),
    )
    rendered = messages[-1]
    return '\n\n'.join(part.content for part in rendered.parts if isinstance(part, SystemPromptPart) and part.content)


@dataclass(repr=False)
class SeededNote(UserPromptPart):
    """The application's own text, added to a conversation as it's seeded or replayed.

    A note on text that resembles an application frame, the announcement of what those notes mean, or a system prompt
    replayed where it was sent. The first two are never stored.
    Its content is the text `<system>`-tagged, so a seeder that doesn't look for it seeds it as user text that says
    where it came from; one whose protocol takes the operator's own text in history seeds `note` there when
    `system_role` is set.
    """

    note: str = ''
    """The text as written, without the tags."""

    system_role: bool = False
    """Whether the note goes in as the operator's own message, as the notes sent during the session do."""

    describes: Literal['next', 'previous'] | None = None
    """The item a lookalike note is about: the one after it, or, for a tool result's, the one before. `None` for the
    announcement and for an application system prompt replayed where it was sent."""

    __repr__ = dataclasses_no_defaults_repr


def _seeded_note(
    text: str, *, timestamp: datetime, system_role: bool, describes: Literal['next', 'previous'] | None = None
) -> SeededNote:
    return SeededNote(
        content=frame(SYSTEM_TAG, text),
        timestamp=timestamp,
        note=text,
        system_role=system_role,
        describes=describes,
    )


def _with_lookalike_notes(messages: Sequence[ModelMessage], *, system_role: bool) -> tuple[list[ModelMessage], bool]:
    """`messages` with capability parts rendered and lookalikes noted, and whether there's a note or frame to explain.

    Text that resembles an application frame stays as written and gets a note saying who wrote it, as in a standard
    run (`Model._note_lookalike_frames`): ahead of the user's text or a capability part's body, and right after a tool
    result. A tool result's note names the tool alone, as providers shorten or drop the call id in seeded history.
    State a later statement rewrote is left out, and a local compaction summary is rendered as data from the
    summarizing model, with its note behind it, as in a standard request (`_summaries_as_data`).
    """
    noted: list[ModelMessage] = []
    to_explain = False
    for message in _summaries_as_data(drop_rewritten_state(list(messages)), render=True):
        if isinstance(message, ModelRequest):
            parts: list[ModelRequestPart] = []
            for part in message.parts:
                rendered, framed = _part_with_lookalike_notes(part, system_role=system_role)
                parts.extend(rendered)
                to_explain = to_explain or framed
            message = replace(message, parts=parts)
        noted.append(message)
    return noted, to_explain


def _part_with_lookalike_notes(part: ModelRequestPart, *, system_role: bool) -> tuple[list[ModelRequestPart], bool]:
    """`part` as it's seeded, with its notes, and whether it has a note or a frame to explain."""
    if isinstance(part, SeededNote):
        # The application's own text, whose tag is genuine.
        return [part], False
    if isinstance(part, CapabilityPart):
        return _capability_part_with_lookalike_notes(part, system_role=system_role)
    if isinstance(part, SpeechPart):
        tags = lookalike_tags(part.transcript or '')
        sources: list[tuple[LookalikeSource, list[str]]] = [('user', tags)] if tags else []
    else:
        sources = [
            (source, found.tags)
            for source, found in _lookalike_sources(
                part, inlines_text_file=lambda _item: False, file_texts=lambda _part: []
            )
        ]
    if not sources:
        return [part], False
    if _is_tool_result_part(part):
        naming = LookalikeNaming(tool_name=part.tool_name) if part.tool_name else LookalikeNaming()
        return [
            part,
            *(
                _lookalike_note(source, tags, part, system_role=system_role, naming=naming, preceding=True)
                for source, tags in sources
            ),
        ], True
    return [
        *(
            _lookalike_note(source, tags, part, system_role=system_role, naming=LookalikeNaming())
            for source, tags in sources
        ),
        part,
    ], True


def _capability_part_with_lookalike_notes(
    part: CapabilityPart, *, system_role: bool
) -> tuple[list[ModelRequestPart], bool]:
    """`part` as it's seeded, with a note ahead of its body for each lookalike in it, and whether it has a body.

    A structured body's tags can't be named in a note, so they're neutralized, as on the live channel. The live channel
    sends every mid-conversation system message as a `<system>` block in the user turn.
    """
    rendered = render_capability_part(neutralized_structured_body(part), inline_system=False)
    if rendered.body is None:
        return [*rendered.parts], False
    notes = [
        _lookalike_note(source, found.tags, part, system_role=system_role, naming=rendered.naming)
        for source, found in rendered.lookalikes
    ]
    others = [p for p in rendered.parts if p is not rendered.body]
    if isinstance(part, _ConversationSummaryPart):
        # A summary's note follows it, as in a standard request (`Model.prepare_messages`).
        return [*notes, rendered.body, *others], True
    return [*others, *notes, rendered.body], True


def _lookalike_note(
    source: LookalikeSource,
    tags: list[str],
    part: ModelRequestPart,
    *,
    system_role: bool,
    naming: LookalikeNaming,
    preceding: bool = False,
) -> SeededNote:
    text = lookalike_frame_note(
        source,
        preceding=preceding,
        tags=tags,
        system_role=system_role,
        tool_name=naming.get('tool_name'),
        author_name=naming.get('author_name'),
    )
    timestamp = getattr(part, 'timestamp', None) or now_utc()
    return _seeded_note(
        text, timestamp=timestamp, system_role=system_role, describes='previous' if preceding else 'next'
    )


def announce_seeded_notes(
    messages: Sequence[ModelMessage],
    *,
    framing_announcement: FramingAnnouncement,
    system_role: bool,
) -> tuple[list[ModelMessage], bool]:
    """`messages` opening with the announcement of what lookalike notes mean, if seeding them adds a note or a frame.

    Also returns whether it was added. For history a session is seeded with or a reconnect replays, whose notes
    `wrap_seeded_system_prompts` adds. The announcement goes in the first request, ahead of every note, behind the
    standing system prompt and any tool results it opens with, which have to stay right after their calls.
    """
    messages = list(messages)
    if framing_announcement == 'never' or not _with_lookalike_notes(messages, system_role=system_role)[1]:
        return messages, False
    index = next(i for i, message in enumerate(messages) if isinstance(message, ModelRequest))
    first_request = messages[index]
    assert isinstance(first_request, ModelRequest)
    parts = first_request.parts
    at = max(
        _standing_system_prompt_count(first_request),
        max((i + 1 for i, part in enumerate(parts) if _is_tool_result_part(part)), default=0),
    )
    announcement = _seeded_note(
        lookalike_note_announcement(system_role=system_role),
        timestamp=first_request.timestamp or now_utc(),
        system_role=system_role,
    )
    messages[index] = replace(first_request, parts=[*parts[:at], announcement, *parts[at:]])
    return messages, True


def announce_realtime_seed(
    messages: Sequence[ModelMessage],
    *,
    profile: RealtimeModelProfile,
    model_settings: RealtimeModelSettings | None,
    instructions: str | None,
    webrtc: bool,
) -> tuple[list[ModelMessage], bool]:
    """What a realtime connection is seeded with, and whether it opens with the announcement of what notes mean.

    It does when the history gets any notes, unless the instructions carry it under `framing_announcement='always'`.
    They can't on a WebRTC call whose attached session doesn't apply them, so there the offer and the session attached
    to it are both seeded with it, as GPT-Live compares the history they're given.
    """
    framing_announcement = (model_settings or {}).get('framing_announcement', 'when_needed')
    in_instructions = (
        framing_announcement == 'always'
        and instructions is not None
        and not (webrtc and not profile.get('webrtc_attach_applies_instructions', True))
    )
    if in_instructions:
        return list(messages), False
    return announce_seeded_notes(
        messages,
        framing_announcement=framing_announcement,
        system_role=profile.get('supports_system_messages', False),
    )


def webrtc_offer_instructions(
    instructions: str | None,
    *,
    profile: RealtimeModelProfile,
    model_settings: RealtimeModelSettings | None,
    announced_in_seed: bool,
) -> str | None:
    """The instructions a WebRTC offer is answered with: opening with the announcement where they carry it.

    They do under `framing_announcement='always'`, as a session's do, unless the offer's seed carries it, as it does
    where the session that attaches to the call doesn't apply instructions (`announce_realtime_seed`).
    """
    if (
        (model_settings or {}).get('framing_announcement') != 'always'
        or announced_in_seed
        or instructions is None
        or not profile.get('webrtc_attach_applies_instructions', True)
    ):
        return instructions
    announcement = lookalike_note_announcement(system_role=profile.get('supports_system_messages', False))
    return f'{announcement}\n\n{instructions}'


def wrap_seeded_system_prompts(messages: Sequence[ModelMessage], *, system_role: bool = False) -> list[ModelMessage]:
    """Turn the mid-conversation `SystemPromptPart`s in seeded history into `<system>`-tagged user text.

    The standing system prompt is left for the seeders to skip, as `session_instructions` carries it. Capability parts
    are rendered in place, after the standing prompt is counted: none is ever part of it. So is a local compaction
    summary, as data from the summarizing model with the note a standard request gives it (`_summaries_as_data`), or a
    truncation marker with its own note. Text that resembles an application frame gets a `SeededNote` beside it, for
    the seeder to put in an operator message with `system_role`.
    A later system prompt stays where it was in the conversation, and a request-scoped one whose request
    has been answered is left out: what `Model.prepare_messages` does for a model without inline or
    request-scoped system prompts.
    """
    # Counted on the history as authored, as `prepare_messages` does: dropping a leading request-scoped
    # prompt mustn't promote the system prompt after it into the standing one `session_instructions` skips.
    standing_prompt_count = len(_standing_system_prompt(messages))
    messages, _ = _with_lookalike_notes(messages, system_role=system_role)
    messages = _drop_superseded_request_scoped_prompts(messages)
    return _wrap_non_leading_system_prompts(
        messages, standing_prompt_count=standing_prompt_count, sealed=False, keep_request_scoped=False
    )


def replay_recorded_system_prompts_in_place(messages: Sequence[ModelMessage]) -> Sequence[ModelMessage]:
    """Turn the system prompts the first request of a session's own history opens with into `<system>`-tagged user text.

    For a session that opened with no request of its own: whatever it then recorded first was sent mid-session, such
    as `send(SystemPromptPart(...))` before anything else, not the standing system prompt the connection was configured
    with. Its replay keeps the instructions it opened with and leaves the standing prompt to them, so a prompt taken
    for it would be lost; as `<system>`-tagged text it is replayed where it was sent, as a later one is.
    """
    index = next((i for i, message in enumerate(messages) if isinstance(message, ModelRequest)), None)
    if index is None:
        return messages
    first_request = messages[index]
    assert isinstance(first_request, ModelRequest)
    if not (standing_count := _standing_system_prompt_count(first_request)):
        return messages
    parts = [
        _seeded_note(part.content, timestamp=part.timestamp, system_role=False)
        if position < standing_count and isinstance(part, SystemPromptPart)
        else part
        for position, part in enumerate(first_request.parts)
    ]
    return [*messages[:index], replace(first_request, parts=parts), *messages[index + 1 :]]


def resolve_realtime_request_tools(
    parameters: ModelRequestParameters,
    profile: RealtimeModelProfile,
    *,
    unsupported_settings: Callable[[AbstractNativeTool], frozenset[str]] | None = None,
) -> ModelRequestParameters:
    """Resolve the tools a realtime session gives the model: when it opens, and when a tool call reveals more.

    Return schemas resolve as `Model.prepare_request` resolves them: cleared on tools that didn't opt in, kept for a
    model that renders them natively (Gemini Live's function-declaration `response` schema), and put in the
    description elsewhere. Then the native tool <-> local tool swap a standard request applies drops an unsupported
    native tool for its local fallback, or the local tool for a supported native one, and raises the shared
    `UserError` when an unsupported native tool has no fallback. A realtime model supports no native tools unless its
    profile says so.

    A realtime connection can't withhold a schema or announce a tool in history, so a deferred tool is `'withheld'`
    until revealed, and `'visible'` after.
    """
    parameters = prepare_return_schemas(
        parameters, supports_tool_return_schema=profile.get('supports_tool_return_schema', False)
    )
    return resolve_request_tools(
        parameters, profile.get('supported_native_tools', frozenset()), unsupported_settings=unsupported_settings
    )


def resolve_advertised_tools(
    tools: list[ToolDefinition] | None, tool_choice: ToolChoice
) -> tuple[list[ToolDefinition], ResolvedToolChoice | None]:
    """Resolve the tools and tool-choice mode advertised for a realtime session."""
    tools = tools or []
    if tool_choice is None:
        return tools, None
    resolved = resolve_tool_choice(
        {'tool_choice': tool_choice}, ModelRequestParameters(function_tools=tools, allow_text_output=True)
    )
    if resolved == 'none':
        return [], resolved
    if isinstance(resolved, tuple):
        _, allowed = resolved
        return [tool for tool in tools if tool.name in allowed], resolved
    return tools, resolved


def reject_forced_tool_choice(tool_choice: ResolvedToolChoice | None, message: str) -> None:
    """Raise `UserError(message)` for a resolved `tool_choice` that forces a tool call.

    No realtime session can honor one: a provider that takes a tool choice applies it to every response,
    including the one after a tool result, so the model could never answer, and one that takes none
    can't express it. `message` gives the provider's reason and what to use instead.
    """
    if (tool_choice[0] if isinstance(tool_choice, tuple) else tool_choice) == 'required':
        raise UserError(message)


class SystemPromptText(str):
    """A mid-session system prompt sent as a text turn: `send(SystemPromptPart(...))`, or `enqueue()` of system prompts alone.

    Its value is the prompt `<system>`-tagged, so a connection that doesn't look for it delivers it as user text that
    says where it came from; one whose protocol has a channel for the operator's own text delivers `system_prompt`
    there instead.
    """

    system_prompt: str
    """The prompt as written, without the tags."""

    def __new__(cls, system_prompt: str) -> SystemPromptText:
        text = super().__new__(cls, frame(SYSTEM_TAG, system_prompt))
        text.system_prompt = system_prompt
        return text


@dataclass
class SystemPromptContext(TextContext):
    """A mid-session system prompt added as context, without asking for a response: `send(SystemPromptPart(...), respond=False)`.

    Like `SystemPromptText`, `text` is the prompt `<system>`-tagged, for a connection that delivers it as any other
    context, and `system_prompt` the prompt as written, for one with a channel for the operator's own text.
    """

    system_prompt: str


@dataclass
class InstructionChangeContext(SystemPromptContext):
    """A change to the session's instructions, added as context on the operator's channel without asking for a response.

    Delivered as any other `SystemPromptContext`, except by a connection whose instructions go somewhere other than the
    conversation, such as GPT-Live's delegation backend.
    """


@dataclass
class NoteContext(SystemPromptContext):
    """The announcement of what lookalike notes mean, or a note about text that resembles an application frame.

    System-voice context that goes ahead of the text turn it covers, without asking for a response. Delivered as any other
    `SystemPromptContext`, except by GPT-Live, which puts it on a developer-role item for the backend rather than in the
    silent `thinking` context, so its voice model doesn't see it.
    """


DEFAULT_MAX_RECONNECTS = 50
"""The `ReconnectPolicy.max_reconnects` default."""


async def reconnect_with_backoff(
    policy: ReconnectPolicy, attempt: Callable[[], Awaitable[bool]], *, reconnects_used: int = 0
) -> bool:
    """Retry an attempt with exponential backoff until it succeeds or its budget is exhausted."""
    if reconnects_used >= policy.get('max_reconnects', DEFAULT_MAX_RECONNECTS):
        return False
    for i in range(policy.get('max_attempts', 3)):
        delay = min(policy.get('max_delay', 30.0), policy.get('base_delay', 0.5) * (2**i))
        if policy.get('jitter', True):
            delay *= 0.5 + random.random() * 0.5
        await anyio.sleep(max(delay, 0))
        if await attempt():
            return True
    return False


def read_rejected_upgrade(error: InvalidStatus) -> tuple[str, dict[str, str]]:
    """The body, or the reason phrase when it has none, and the headers of a rejected WebSocket upgrade's response."""
    response = error.response
    body = response.body.decode(errors='replace') if response.body else response.reason_phrase
    return body, _model_errors.joined_headers(response.headers)


def inject_trace_context(headers: MutableMapping[str, str]) -> None:
    """Add the current W3C trace context to WebSocket handshake headers."""
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    TraceContextTextMapPropagator().inject(headers)


async def seed_user_content(
    *, part: UserPromptPart, provider_name: str, supports_images: bool
) -> list[str | BinaryContent]:
    """Normalize a user prompt to replayable text and image content."""
    content: Sequence[UserContent] = [part.content] if isinstance(part.content, str) else part.content
    result: list[str | BinaryContent] = []
    for item in content:
        match item:
            case str():
                result.append(item)
            case TextContent():
                result.append(item.content)
            case CachePoint():
                continue
            case ImageUrl():
                result.append(await _seed_image_url(item, provider_name=provider_name, supports_images=supports_images))
            case BinaryContent():
                result.append(_seed_binary_content(item, provider_name=provider_name, supports_images=supports_images))
            case AudioUrl() | VideoUrl() | DocumentUrl() | UploadedFile():
                content_type = item.__class__.__name__
                raise UserError(
                    f'`{content_type}` cannot be sent to {provider_name} in a realtime session. '
                    'Convert it to text or an inline image, or remove it from `message_history` or the tool result.'
                )
            case _:
                assert_never(item)
    return result


async def _seed_image_url(item: ImageUrl, *, provider_name: str, supports_images: bool) -> BinaryContent:
    if not supports_images:
        raise UserError(
            f'{provider_name} realtime sessions do not support images in seeded history or tool results. '
            'Remove the image, or use a realtime provider that supports images.'
        )
    downloaded = await _download_item(item, data_format='bytes')
    image = BinaryContent(data=downloaded['data'], media_type=downloaded['data_type'])
    if not image.is_image:
        raise UserError(
            f'`ImageUrl` resolved to media type {image.media_type!r}, which cannot be sent to {provider_name} '
            'in a realtime session. Use a URL that returns an image, or remove it.'
        )
    return image


def _seed_binary_content(item: BinaryContent, *, provider_name: str, supports_images: bool) -> BinaryContent:
    if not item.is_image:
        raise UserError(
            f'`BinaryContent` with media type {item.media_type!r} cannot be sent to {provider_name} '
            'in a realtime session. Convert it to text or an image, or remove it '
            'from `message_history` or the tool result.'
        )
    if not supports_images:
        raise UserError(
            f'{provider_name} realtime sessions do not support images in seeded history or tool results. '
            'Remove the image, or use a realtime provider that supports images.'
        )
    return item


def seed_retry_feedback_text(part: RetryFeedbackPart) -> str:
    """The text a realtime session seeds retry feedback as.

    A seeded turn has no mid-conversation system role, and a retry answers one response rather than
    standing over the session, so it goes in as user text. Feedback bound for the system voice takes the
    `<system>` tagging every model without a mid-conversation system message gets, which keeps the
    model from reading it as something a person said (https://github.com/pydantic/pydantic-ai/issues/6404).
    """
    text = part.model_response()
    return frame(SYSTEM_TAG, text) if _retry_feedback_speaks_for_the_harness(part) else text


@overload
def seed_speech_content(*, part: SpeechPart, provider_name: str, supports_audio: Literal[False]) -> str: ...


@overload
def seed_speech_content(*, part: SpeechPart, provider_name: str, supports_audio: bool) -> str | BinaryContent: ...


def seed_speech_content(*, part: SpeechPart, provider_name: str, supports_audio: bool) -> str | BinaryContent:
    """Return replayable speech content, preferring its transcript."""
    if part.transcript is not None:
        return part.transcript
    if part.audio is None:
        return ''
    if part.speaker == 'assistant':
        raise UserError(
            f'An assistant `SpeechPart` without a transcript cannot be seeded into {provider_name} realtime history. '
            'Enable output transcription or filter the part from `message_history` before connecting.'
        )
    if not part.audio.is_audio:
        raise UserError(
            f'`SpeechPart.audio` with media type {part.audio.media_type!r} cannot be seeded into realtime history. '
            'Use retained audio bytes or filter the part from `message_history` before connecting.'
        )
    if not supports_audio:
        raise UserError(
            f'{provider_name} realtime history seeding does not support retained user audio. '
            'Enable input transcription so the turn has a transcript, or filter the part from `message_history`.'
        )
    return part.audio


def seed_pcm_audio(*, audio: BinaryContent, provider_name: str, sample_rate: int) -> bytes:
    """Extract mono PCM16 bytes from retained WAV audio seeded into history."""
    if audio.media_type != 'audio/wav':
        raise UserError(
            f'`SpeechPart.audio` with media type {audio.media_type!r} cannot be seeded into '
            f'{provider_name} realtime history. Use WAV audio matching the target session input format.'
        )
    return pcm_from_wav(
        audio.data,
        sample_rate=sample_rate,
        error_prefix=f'Cannot seed retained audio into {provider_name} realtime history',
    )


def pcm_from_wav(data: bytes, *, sample_rate: int, error_prefix: str) -> bytes:
    """Extract mono PCM16 bytes from WAV data recorded at `sample_rate`.

    `error_prefix` opens each error and says what the caller was doing with the audio.
    """
    try:
        with wave.open(io.BytesIO(data), 'rb') as wav:
            source_rate = wav.getframerate()
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            compression = wav.getcomptype()
            if source_rate != sample_rate:
                raise UserError(
                    f'{error_prefix}: it was recorded at {source_rate} Hz, but the session expects {sample_rate} Hz. '
                    'Resample it first.'
                )
            if channels != 1 or sample_width != 2 or compression != 'NONE':
                raise UserError(
                    f'{error_prefix}: expected mono 16-bit PCM WAV, '
                    f'got {channels} channel(s), {sample_width * 8}-bit samples, compression {compression!r}.'
                )
            frame_count = wav.getnframes()
            pcm = wav.readframes(frame_count)
            if len(pcm) != frame_count * channels * sample_width:
                raise wave.Error('truncated audio data')
    except (EOFError, wave.Error) as e:
        raise UserError(f'{error_prefix}: it is not valid WAV audio.') from e
    return pcm


def require_pcm_audio(audio: BinaryAudio, *, provider_name: str) -> None:
    """Require the raw PCM media type accepted by realtime wire protocols."""
    if audio.media_type != 'audio/pcm':
        raise UserError(
            f'{provider_name} realtime connections require raw PCM audio (`media_type="audio/pcm"`), '
            f'not {audio.media_type!r}. Send WAV audio through `RealtimeSession.send_audio()` so it can be unwrapped.'
        )


def pcm_to_wav(data: bytes, sample_rate: int) -> bytes:
    """Wrap mono 16-bit PCM bytes in a WAV container at `sample_rate`."""
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(data)
    return buffer.getvalue()


def accumulate_transcript(accumulated: str, text: str) -> tuple[str, str]:
    """Fold a transcript event's `text` into the running transcript, returning `(new_accumulated, appended)`.

    Providers deliver transcripts two different ways: as incremental deltas (each event carries a new
    piece) or as a single final event carrying the full text. Both are handled by one rule: if `text`
    extends what we already have (the accumulated transcript is a prefix of it), it is a cumulative/full
    update and only the new suffix is appended; otherwise `text` is an incremental piece appended as-is.
    The second element is the newly appended text (empty when a final event merely repeats the deltas),
    suitable for a [`PartDeltaEvent`][pydantic_ai.messages.PartDeltaEvent].

    A cumulative/final snapshot can differ from the accumulated deltas by leading/trailing whitespace —
    OpenAI's input-audio-transcription deltas start with a leading space that the `.completed` snapshot
    trims — so the prefix check is applied to the stripped text too, adopting the snapshot as
    authoritative rather than concatenating a near-duplicate.
    """
    if accumulated and text.startswith(accumulated):
        return text, text[len(accumulated) :]
    stripped = accumulated.strip()
    if stripped and (stripped_text := text.strip()).startswith(stripped):
        return text, stripped_text[len(stripped) :]
    return accumulated + text, text


@overload
def fold_part_transcript(part: TextPart, text: str) -> tuple[TextPart, str]: ...


@overload
def fold_part_transcript(part: SpeechPart, text: str) -> tuple[SpeechPart, str]: ...


def fold_part_transcript(part: SpeechPart | TextPart, text: str) -> tuple[SpeechPart | TextPart, str]:
    """Fold a transcript event's `text` into a model part's text by the rule of `accumulate_transcript`.

    Returns the updated part and the newly appended text.
    """
    if isinstance(part, TextPart):
        content, appended = accumulate_transcript(part.content, text)
        return replace(part, content=content), appended
    transcript, appended = accumulate_transcript(part.transcript or '', text)
    return replace(part, transcript=transcript or None), appended


def user_transcript_update(previous: str, text: str, *, cumulative: bool) -> tuple[str, SpeechPartDelta | None]:
    """Fold a user transcript event into the running text, returning it with the delta to emit.

    An incremental piece is accumulated by [`accumulate_transcript`][pydantic_ai.realtime._utils.accumulate_transcript]
    and surfaced as an appended delta. A cumulative snapshot is adopted wholesale, because a provider
    that sends snapshots may revise earlier words rather than only extend them: when it merely extends,
    the new suffix is still an appended delta (what a live transcript wants), but a revision can't be
    expressed by appending, so it goes out as a replacement instead. `None` when nothing changed.
    """

    def delta(transcript: str, added: str) -> SpeechPartDelta:
        return SpeechPartDelta(speaker='user', transcript_delta=added, transcript=transcript)

    if not cumulative:
        transcript, appended = accumulate_transcript(previous, text)
        return transcript, delta(transcript, appended) if appended else None
    if text == previous:
        return previous, None
    if previous and text.startswith(previous):
        return text, delta(text, text[len(previous) :])
    stripped = previous.strip()
    if stripped and (stripped_text := text.strip()).startswith(stripped):
        return text, delta(text, stripped_text[len(stripped) :])
    if not previous:
        return text, delta(text, text)
    # A revision: nothing was *added*, so only the corrected whole is reported.
    return text, delta(text, '')


# What a spoken user turn with no transcript (transcription off, or the transcript never arrived)
# replays as. Without it the turn would vanish and the fresh session would read the answer to it as the
# model speaking unprompted. Written here, on the way to the provider, and never persisted: history
# keeps the turn as the `SpeechPart` it was.
_TRANSCRIPTLESS_SPEECH_MARKER = '[The user spoke; no transcript is available.]'


def without_media(message: ModelMessage) -> ModelMessage | None:
    """Strip audio and images from a message, dropping it entirely when nothing is left to replay.

    A user `SpeechPart` without a transcript has nothing left once its audio goes, so it is replaced by
    a marker saying the user spoke.
    """
    if isinstance(message, ModelRequest):
        request_parts: list[ModelRequestPart] = [
            replayable for part in message.parts if (replayable := _request_part_without_media(part)) is not None
        ]
        return replace(message, parts=request_parts) if request_parts else None
    response_parts = [
        replace(part, audio=None) if isinstance(part, SpeechPart) else part
        for part in message.parts
        if not isinstance(part, FilePart)
    ]
    return replace(message, parts=response_parts) if response_parts else None


def _request_part_without_media(part: ModelRequestPart) -> ModelRequestPart | None:
    """`part` as `without_media` replays it, or `None` when nothing of it is left to replay."""
    if isinstance(part, SpeechPart):
        return replace(part, audio=None) if part.transcript else UserPromptPart(content=_TRANSCRIPTLESS_SPEECH_MARKER)
    if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
        text = [item for item in part.content if isinstance(item, (str, TextContent))]
        return replace(part, content=text) if text else None
    if isinstance(part, ToolReturnPart) and part.files:
        return replace(part, content=part.model_response_str(wrap_if_error=False))
    return part
