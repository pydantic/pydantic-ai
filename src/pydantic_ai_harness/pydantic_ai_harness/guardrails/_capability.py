"""Input and output guardrail capabilities.

`InputGuardrail` intercepts the first model request and lets a user-supplied
callable decide what to do with the user prompt. `OutputGuardrail` runs as the
model output is processed and decides what to do with the agent output.

A guard returns a bare `bool` (`True` = allow) or a
[`GuardrailResult`][pydantic_ai_harness.guardrails.GuardrailResult] -- one of five
outcomes:

- `allow`: let the value through unchanged.
- `block`: refuse. `InputGuardrail` short-circuits the model call with a refusal
  message via [`SkipModelRequest`][pydantic_ai.exceptions.SkipModelRequest];
  `OutputGuardrail` raises [`OutputBlocked`][pydantic_ai_harness.guardrails.OutputBlocked].
- `replace`: substitute a sanitized value (redaction) and continue.
- `retry`: send the output back to the model to try again (not valid for input).
- `approve`: defer a tool call for human approval
  ([`ToolGuardrail`][pydantic_ai_harness.ToolGuardrail] arguments only).

A guard that raises propagates the exception so the caller sees a hard
failure. Guards may be sync or async and may optionally take a
[`RunContext`][pydantic_ai.tools.RunContext] as their first argument.

`replace`, `block`, `approve` and an output `retry` are recorded as spans on
the run's tracer, naming the guard that decided, so a redaction or refusal is
visible in Logfire traces. Content attributes (the replacement value and the
guard's message) are attached only when `RunContext.trace_include_content` is
set. Guardrail spans never record the original value.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias, TypeGuard, assert_never

import anyio
from pydantic import TypeAdapter, ValidationError
from pydantic_core import to_json

from pydantic_ai._capability_parts import effective_authority
from pydantic_ai._enqueue import deliver_before_screening
from pydantic_ai._utils import is_str_dict
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    CapabilityState,
    DurableTraits,
    Instrumentation,
    WrapModelRequestHandler,
    WrapperCapability,
    durable_operation,
)
from pydantic_ai.durable_exec import BaseDurabilityCapability
from pydantic_ai.exceptions import ModelRetry, SkipModelRequest, UserError
from pydantic_ai.messages import (
    InstructionCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    OperatorText,
    SpeechPart,
    StructuredContent,
    TextContent,
    TextPart,
    UnknownCapabilityPart,
    UserContent,
    UserPromptPart,
    _is_lowered_system_prompt,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._background_completion import get_background_completion
from pydantic_ai_harness._message_text import capability_part_text
from pydantic_ai_harness._peer_message import is_peer_message
from pydantic_ai_harness._task_report import is_task_report
from pydantic_ai_harness.compaction._shared import harness_data_origin
from pydantic_ai_harness.guardrails._exceptions import OutputBlocked
from pydantic_ai_harness.guardrails._shared import (
    GuardOutcome,
    GuardrailResult,
    RecordedVerdict,
    as_guards,
    evaluate_all,
    guard_at,
    record_verdict,
    replay_verdict,
    trace_block,
    trace_redaction,
    trace_retry,
)

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.output import OutputContext
    from pydantic_ai_harness.sub_agents._parent_message import ParentMessagePart


class GuardedInputRefusal(SkipModelRequest):
    """The `SkipModelRequest` an `InputGuardrail` raises to end a run with its refusal of a blocked prompt.

    It is the refusal's own type, so a capability around the guard can tell it from any other skip, and record that it
    ended the run (as `DelegatedTask` does) without changing what an `InputGuardrail` user's refusal looks like.
    """


_PromptPart: TypeAlias = 'UserPromptPart | ParentMessagePart'
"""What an input guard screens as the prompt: the user's, or a sub-agent's task from the delegating agent."""

_DEFAULT_INPUT_BLOCK_MESSAGE = 'Request blocked by input guardrail.'
_WITHHELD_INPUT = '[Withheld by input guardrail.]'
"""What a blocked part's text becomes in the request and the history, so the rejected text isn't replayed."""
_DEFAULT_OUTPUT_BLOCK_MESSAGE = 'Output blocked by output guardrail.'
_DEFAULT_OUTPUT_RETRY_MESSAGE = 'Output rejected by output guardrail.'


InputGuardrailFunc = (
    Callable[[str], GuardOutcome | Awaitable[GuardOutcome]]
    | Callable[[RunContext[AgentDepsT], str], GuardOutcome | Awaitable[GuardOutcome]]
)
"""Signature of the callable passed to `InputGuardrail`.

The callable receives the user prompt and returns `True` / `GuardrailResult`. It
may optionally take a [`RunContext`][pydantic_ai.tools.RunContext] as a first
argument -- for `deps`, message history, or other run state -- and may be sync
or async. Raising an exception is treated as a hard failure and propagates up
to the caller.
"""

OutputGuardrailFunc = (
    Callable[[object], GuardOutcome | Awaitable[GuardOutcome]]
    | Callable[[RunContext[AgentDepsT], object], GuardOutcome | Awaitable[GuardOutcome]]
)
"""Signature of the callable passed to `OutputGuardrail`.

The callable receives the agent output unchanged -- for typed outputs this is
the Pydantic model -- and returns `True` / `GuardrailResult`. It may optionally take
a [`RunContext`][pydantic_ai.tools.RunContext] first, and may be sync or async.
"""


def _require_prompt_text(replacement: object, position: int) -> str:
    """A prompt replacement has to be text, since it is written back into the message."""
    if not isinstance(replacement, str):
        raise UserError(
            f'GuardrailResult.replace() for an input guardrail must provide replacement prompt text (str); '
            f'guard at position {position} returned {type(replacement).__name__}.'
        )
    return replacement


def _find_prompt_part(
    ctx: RunContext[AgentDepsT], messages: Sequence[ModelMessage]
) -> tuple[list[_PromptPart], _PromptPart | None]:
    """The user's prompt for this run as it appears in this request, and its history original if separate.

    The parts are usually one. The original is set only when it is a different object from the
    parts sent to the model.

    The prompt is the most recent `UserPromptPart` in the run's history, `ctx.messages`. `messages`
    is this request's copy of the history, where an outer capability can add a `UserPromptPart` for
    this request only, and capabilities enqueue records around the prompt (`Memory` and `Planning` put
    their run-start records before it, `SystemReminders` appends its reminders after it), so the prompt
    is not necessarily the request's last part. An added part is not the user's prompt, so the prompt
    is found by identity: the guard neither
    screens nor overwrites the added part. A prompt an outer capability rewrote in place is still
    the same object, so the guard reads the rewritten text, and there is no separate original.

    When a capability replaced the prompt with a copy, the copies are found by `_find_copies` in
    the most recent message holding a part with the prompt's timestamp, wherever other parts or
    messages were put around it, so neither a message appended for this request nor history
    trimmed from the start moves them; several copies with the prompt's text are all returned, so
    a redaction reaches each of them. The copies are returned with the history part they were made
    from, so a redaction can reach it too. Only when no part can be told to be the copy, because
    the request was rebuilt or several parts carry the prompt's timestamp and none has its text, is
    the most recent part in `messages` used, with no original: nothing ties that part to the
    history.
    """
    skip_harness_data = ctx.prompt is None
    latest = _latest_prompt_parts(ctx.messages, skip_harness_data=skip_harness_data)
    if not latest:
        return _latest_prompt_parts(messages, skip_harness_data=skip_harness_data), None
    if _screened_separately(latest):
        return [copy for copy, _ in _sent_copies(messages, latest)] or latest, None
    prompt = latest[0]
    copies = _request_copies(prompt, messages)
    if copies:
        return copies, None if copies[0] is prompt else prompt
    return _latest_prompt_parts(messages, skip_harness_data=skip_harness_data), None


def _request_copies(prompt: _PromptPart, messages: Sequence[ModelMessage]) -> list[_PromptPart]:
    """`prompt` itself if `messages` carries it, else its copies in the most recent message holding its timestamp.

    Returns none when no part can be told to be a copy (see `_find_copies`).
    """
    if any(part is prompt for request in messages for part in request.parts):
        return [prompt]
    holder = next(
        (
            message
            for message in reversed(messages)
            if any(isinstance(part, type(prompt)) and part.timestamp == prompt.timestamp for part in message.parts)
        ),
        None,
    )
    return [] if holder is None else _find_copies(prompt, holder.parts)


def _find_copies(prompt: _PromptPart, parts: Sequence[object]) -> list[_PromptPart]:
    """The copies of `prompt` among `parts`, told apart by their timestamp, or none.

    A copy made with `dataclasses.replace` keeps the prompt's timestamp, even when its text was
    changed, while a part an outer capability creates for this request gets its own, so neither
    the copy's position nor its text decides. When several parts carry the timestamp, those with
    the prompt's text are taken, all of them, since the guard's verdict on that text applies to
    each; a changed copy beside them is not, as the guard did not screen its text. When none of
    them has the prompt's text, the copy cannot be told apart.
    """
    candidates = [part for part in parts if isinstance(part, type(prompt)) and part.timestamp == prompt.timestamp]
    same_text = [part for part in candidates if part.content == prompt.content]
    if same_text:
        return same_text
    return candidates if len(candidates) == 1 else []


def _latest_request_prompt_parts(messages: Sequence[ModelMessage]) -> list[UserPromptPart]:
    """The `UserPromptPart`s of the latest request in `messages` holding one."""
    holding = [m for m in reversed(messages) if any(isinstance(part, UserPromptPart) for part in m.parts)]
    return [part for part in holding[0].parts if isinstance(part, UserPromptPart)] if holding else []


def _history_prompt_parts(ctx: RunContext[AgentDepsT]) -> int:
    """How many `UserPromptPart`s the latest request in the run's history holding one carries.

    A run resuming from a request reports all of them combined as `ctx.prompt`. A part an outer
    capability adds for this request only is not in the history, so it is not counted.
    """
    return next(
        (
            count
            for message in reversed(ctx.messages)
            if (count := sum(isinstance(part, UserPromptPart) for part in message.parts))
        ),
        0,
    )


def _parent_message_type() -> type[ParentMessagePart]:
    # Imported here: `sub_agents` imports this module's package while it loads.
    from pydantic_ai_harness.sub_agents._parent_message import ParentMessagePart

    return ParentMessagePart


_PARENT_MESSAGE_KIND = 'subagents.parent_message'
"""The kind `ParentMessagePart` is stored under, which a history loaded before `sub_agents` is imported keeps."""


def _revive_parent_messages(ctx: RunContext[Any], messages: list[ModelMessage]) -> None:
    """Make each delegating agent's message that loaded as an unknown part a `ParentMessagePart` again.

    A history saved with one and loaded before `pydantic_ai_harness.sub_agents` was imported holds it as an
    `UnknownCapabilityPart` of its kind, which the guard's checks for a delegated message don't match, while the model
    is still sent its text. Rebuilt from its stored fields, it's the part it was saved as, in the run's history, its
    record of it, and `messages`, the request being prepared. A request holding one is replaced rather than changed,
    since the caller's `message_history` may hold it.
    """
    revived: dict[int, ModelMessage] = {}
    history = ctx.messages
    for index, message in enumerate(history):
        if (new := _with_parent_messages_revived(message)) is not message:
            revived[id(message)] = new
            history[index] = new
            ctx._appended_messages.replace(message, new)  # pyright: ignore[reportPrivateUsage]
    for index, message in enumerate(messages):
        if (new := revived.get(id(message)) or _with_parent_messages_revived(message)) is not message:
            messages[index] = new


def _with_parent_messages_revived(message: ModelMessage) -> ModelMessage:
    """`message` with its unknown parts of the `ParentMessagePart` kind revived, or itself if it holds none."""
    if not isinstance(message, ModelRequest) or not any(_is_unloaded_parent_message(p) for p in message.parts):
        return message
    return replace(
        message,
        parts=[_revived_parent_message(part) if _is_unloaded_parent_message(part) else part for part in message.parts],
    )


def _is_unloaded_parent_message(part: ModelRequestPart) -> TypeGuard[UnknownCapabilityPart]:
    return isinstance(part, UnknownCapabilityPart) and part.kind == _PARENT_MESSAGE_KIND


def _revived_parent_message(part: UnknownCapabilityPart) -> ParentMessagePart:
    """`part` as the `ParentMessagePart` it was stored from, or a `UserError` if it can't be one.

    A delegating agent's message is text and has no typed fields of its own, so a part of the kind with anything else
    wasn't stored from one: refused, as the guard couldn't say what of it reaches the model.
    """
    if not isinstance(part.content, str) or part.data:
        raise UserError(
            f"An InputGuardrail can't screen the {_PARENT_MESSAGE_KIND!r} part in this history: it isn't a delegating "
            "agent's message as `pydantic_ai_harness.sub_agents` stores one, so its text can't be read to screen it."
        )
    return _parent_message_type()(
        content=part.content,
        source=part.source,
        scope=part.scope,
        capability_id=part.capability_id,
        metadata=part.metadata,
        timestamp=part.timestamp,
        record_id=part.record_id,
        rendering=part.rendering,
        compaction_survival=part.compaction_survival,
    )


def _latest_prompt_parts(messages: Sequence[ModelMessage], *, skip_harness_data: bool) -> list[_PromptPart]:
    """The most recent `UserPromptPart` in `messages`, as a list of at most one.

    `skip_harness_data` is set only for a run without a prompt of its own. `ctx.prompt` is always
    guarded, whatever metadata it carries, including a prompt taken from a request that ends
    `message_history`. Earlier history is trusted as the caller's own (untrusted client history
    goes through a UI adapter first), so a part there that carries a `SubAgents` task report's
    metadata is taken for one: a child agent's output, not the prompt. Peer messages with host-supplied
    provenance are skipped for the same reason; their text is not the user's prompt.
    """
    for message in reversed(messages):
        if (found := _prompt_parts_in(message, messages, skip_harness_data=skip_harness_data)) is not None:
            return found
    return []


def _prompt_parts_in(
    message: ModelMessage, messages: Sequence[ModelMessage], *, skip_harness_data: bool
) -> list[_PromptPart] | None:
    """`_latest_prompt_parts` for one message of `messages`, or `None` if it holds no prompt."""
    for part in reversed(message.parts):
        if isinstance(part, UserPromptPart) and not (
            skip_harness_data and (is_task_report(part) or is_peer_message(part))
        ):
            return [part]
        # A sub-agent's task and the messages sent to it are stored as the delegating agent's messages, not as user
        # text, so a run resuming from its history without a prompt screens each of them, as it screened the task
        # as a prompt before. They're all the user's authority on entering a request, so none is left out for
        # another being the latest.
        if not isinstance(part, _parent_message_type()):
            continue
        if skip_harness_data:
            return _delegated_and_user_messages(messages)
        # A sub-agent run's task is recorded this way from its first request on, so with a prompt and no user
        # prompt beside it in that request, it is the task the run started from.
        if not any(isinstance(other, UserPromptPart) for other in message.parts):
            return [part]
    return None


def _delegated_and_user_messages(messages: Sequence[ModelMessage]) -> list[_PromptPart]:
    """Every message a delegating agent sent, and the latest user prompt, in history order.

    A deferred-tool resume has no prompt of its own, so the user's message that is still in the history enters the
    request beside the delegating agent's: each is the user's authority on entering a request, and none is left out.
    """
    delegated = _parent_message_type()
    user = next(
        (
            part
            for message in reversed(messages)
            for part in reversed(message.parts)
            if isinstance(part, UserPromptPart) and not (is_task_report(part) or is_peer_message(part))
        ),
        None,
    )
    held: list[_PromptPart] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, delegated) or (isinstance(part, UserPromptPart) and part is user):
                held.append(part)
    return held


def _delegated_in_latest_request(messages: Sequence[ModelMessage]) -> list[_PromptPart]:
    """The messages a delegating agent sent that are in the history's last request, in order."""
    delegated = _parent_message_type()
    return [part for part in messages[-1].parts if isinstance(part, delegated)] if messages else []


def _sent_copies(
    messages: Sequence[ModelMessage], held: Sequence[_PromptPart]
) -> list[tuple[_PromptPart, _PromptPart]]:
    """What this request sends for each part of `held`, paired with that part: its copies in `messages`, else itself.

    A delegating agent's message is matched by `record_id`: a copy keeps the record id of the part it was made from,
    also across a save and load of the history, which an object's identity doesn't survive. A user prompt has no record
    id, so its copies are found by `_request_copies`, as the prompt's are. A held part no request carries is still
    screened.
    """
    delegated = _parent_message_type()
    sent: dict[str, list[_PromptPart]] = {}
    for request in messages:
        for part in request.parts:
            if isinstance(part, delegated):
                sent.setdefault(part.record_id, []).append(part)
    return [(copy, part) for part in held for copy in _copies_of(part, messages, sent) or [part]]


def _copies_of(
    part: _PromptPart, messages: Sequence[ModelMessage], by_record_id: dict[str, list[_PromptPart]]
) -> list[_PromptPart]:
    """The copies of the held `part` that `messages` sends, or none."""
    if isinstance(part, UserPromptPart):
        return _request_copies(part, messages)
    return by_record_id.get(part.record_id, [])


def _screened_separately(parts: Sequence[object]) -> bool:
    """Whether `parts` are several messages, some a delegating agent's, which are each screened on their own."""
    return len(parts) > 1 and any(isinstance(part, _parent_message_type()) for part in parts)


def _prompt_text(content: str | Sequence[UserContent]) -> str:
    """The text a guard sees for a prompt: the prompt rendered as text.

    A background result an earlier version delivered as user text is its own text.
    """
    completion = get_background_completion(content)
    if completion is not None:
        return completion.content
    if isinstance(content, str):
        return content
    if not any(isinstance(item, str | TextContent) for item in content):
        return str(content)
    # A text item is the text the model is sent, not its Python repr (which would escape line breaks and carry
    # application-only `TextContent.metadata`). Any other item, such as an image or a document, keeps its repr.
    return ' '.join(_item_text(item) for item in content)


def _item_text(item: UserContent) -> str:
    """The text a guard sees for one item of a prompt.

    A structured item is its text followed by its value as JSON: a model that takes structured input is sent the
    value rather than the text, so the guard reads both. Its application-only `metadata` is left out, as for text.
    """
    if isinstance(item, StructuredContent):
        return f'{item.content} {to_json(item.value, fallback=str).decode()}'
    if isinstance(item, TextContent):
        return item.content
    return item if isinstance(item, str) else str(item)


def _replace_prompt(part: _PromptPart, new_content: str) -> None:
    """Rewrite the user prompt `part` to `new_content`.

    A multimodal prompt is refused rather than rewritten. Its `content` is a
    sequence of parts, and a `str` written over it would send the model the
    replacement text alone -- the images, documents and audio the user attached
    would be gone, with nothing in the run to say so.
    A background result an earlier version delivered as user text is rewritten in
    place, preserving its metadata.
    """
    if isinstance(part.content, str):
        part.content = new_content
        return
    completion = get_background_completion(part.content)
    if completion is not None:
        completion.content = new_content
        return
    raise UserError(
        'An InputGuardrail returned GuardrailResult.replace() for a multimodal prompt. The prompt '
        f'holds {type(part.content).__name__} rather than text, so writing the replacement over it '
        'would drop the attached parts. Return GuardrailResult.allow() or GuardrailResult.block() '
        'for prompts that are not plain text, or guard the output instead.'
    )


_ScreeningKey = tuple[str, str, str, str]
"""What identifies a part the guard has screened: its type, its record id, its timestamp and a digest of the text
screened. Two parts that differ in any of these are screened on their own, and a replacement reaches only the copies of
the part that was screened."""

_Screened: TypeAlias = UserPromptPart | InstructionCapabilityPart | SpeechPart
"""The kinds of part a guard screens: what the user typed, said or had attached on their behalf."""

_SeenHistory: TypeAlias = dict[int, ModelRequestPart | ModelResponsePart]
"""The parts of a run's history the guard has seen, by identity."""


@dataclass
class _Screening:
    """What a run's `InputGuardrail` has screened, and the verdict of a parallel guard still deciding."""

    parallel_verdict: asyncio.Task[None] | None = None
    """The parallel guard racing the first model request, which work running tools during it waits for."""

    screened: set[_ScreeningKey] = field(default_factory=set[_ScreeningKey])
    """The parts screened so far, by key, so each is screened once."""

    prompt_timestamps: set[datetime] = field(default_factory=set[datetime])
    """The timestamps of the screened prompt's parts, which a copy an outer capability made of it keeps."""

    seen_history: _SeenHistory | None = None
    """The run's history as of the last request screened, or `None` before the first."""

    replacements: dict[_ScreeningKey, str] = field(default_factory=dict[_ScreeningKey, str])
    """The redaction of each part a guard replaced, for a fresh copy of it entering a later request."""


def _screening_key(part: _Screened | _PromptPart) -> _ScreeningKey:
    timestamp = getattr(part, 'timestamp', None)
    digest = hashlib.sha256(_screened_text(part).encode()).hexdigest()[:24]
    return (
        type(part).__name__,
        getattr(part, 'record_id', None) or '',
        '' if timestamp is None else timestamp.isoformat(),
        digest,
    )


def _entering_parts(messages: Sequence[ModelMessage], held: set[int], known: set[int]) -> list[_Screened]:
    """The parts at `'user'` authority that go to the model in the request being sent, and any the client sent earlier.

    The request being sent is every request after the history's last response. Its user prompts, the user's speech
    (which becomes a user prompt when the request is built) and the capability parts that reach the model at `'user'`
    authority, such as a message a person queued for the run, are the user's words. A system prompt a client sent that
    `sanitize_messages` lowered to `'user'` is too, wherever it sits in the history it came with. Operator and system
    text, and data below `'user'` such as tool results, a sub-agent's report or other harness data, are not.

    A part the run's history holds (`held` has the identities of those it does) that the guard has not seen before
    (`known`) is new wherever it sits: a synthetic reply queued between two messages puts a message queued for the run
    before the last response. A copy an outer capability made is not in the history, so is not made new by this.
    """
    last_response = max((i for i, message in enumerate(messages) if isinstance(message, ModelResponse)), default=-1)
    found: list[_Screened] = []
    for index, message in enumerate(messages):
        if isinstance(message, ModelRequest):
            in_request = index > last_response
            if in_request:
                _refuse_unscreenable(message.parts)
            found.extend(
                part
                for part in message.parts
                if _enters_as_user(part, pending=in_request or (id(part) in held and id(part) not in known))
            )
    return found


def _refuse_unscreenable(parts: Sequence[ModelRequestPart]) -> None:
    """Raise for a user's speech in the request being sent that has audio and no transcript, which a guard can't read."""
    if any(
        isinstance(part, SpeechPart) and part.speaker == 'user' and not part.transcript and part.audio for part in parts
    ):
        raise UserError(
            "An InputGuardrail can't screen a user's speech that has no transcript: the guard reads text, and the "
            'audio would reach the model unchecked. Send the speech with its transcript, or leave `InputGuardrail` off '
            'the agent that handles this request.'
        )


def _enters_as_user(part: ModelRequestPart, *, pending: bool) -> TypeGuard[_Screened]:
    """Whether `part` is the user's, and goes to the model in the request being sent (`pending`) or was sent by the client."""
    if isinstance(part, UserPromptPart):
        return pending and not _is_data_below_user(part)
    if isinstance(part, SpeechPart):
        return pending and part.speaker == 'user' and bool(part.transcript)
    if isinstance(part, InstructionCapabilityPart) and effective_authority(part) == 'user':
        return pending or _is_lowered_system_prompt(part)
    return False


def _is_data_below_user(part: UserPromptPart) -> bool:
    """Whether `part` is a sub-agent's report, a peer's message or other content a harness capability added."""
    return is_task_report(part) or is_peer_message(part) or harness_data_origin(part) is not None


def _screened_text(part: _Screened | _PromptPart) -> str:
    if isinstance(part, UserPromptPart):
        return _prompt_text(part.content)
    return (part.transcript or '') if isinstance(part, SpeechPart) else capability_part_text(part)


def _rewrite_part(part: _Screened, replacement: str) -> None:
    """Write a guard's `replacement` over the text of `part`."""
    if isinstance(part, UserPromptPart):
        _replace_prompt(part, replacement)
    elif isinstance(part, SpeechPart):
        part.transcript = replacement
        _keep_only_transcript(part)
    else:
        part.content = OperatorText(replacement)


def _withhold_part(part: _Screened) -> None:
    """Replace the text of a blocked `part` with the placeholder.

    Unlike a redaction, withholding drops what a multimodal prompt attached: that is the point of blocking it. A
    background result keeps its metadata, as for a redaction.
    """
    if isinstance(part, UserPromptPart) and get_background_completion(part.content) is None:
        part.content = _WITHHELD_INPUT
    else:
        _rewrite_part(part, _WITHHELD_INPUT)


def _keep_only_transcript(part: _Screened) -> None:
    """Drop the recording and word timings of speech the guard screened, so the model is sent the transcript it read.

    A model that takes audio is sent the recording in place of the transcript, and the guard only reads text: a benign
    transcript could come with a recording that says something else.
    """
    if isinstance(part, SpeechPart):
        part.audio = None
        part.timestamps = None


def _copies_by_key(*histories: Sequence[ModelMessage]) -> dict[_ScreeningKey, list[_Screened]]:
    """The parts the guard screens in `histories`, by key, so a replacement reaches exactly the copies of a part."""
    copies: dict[_ScreeningKey, list[_Screened]] = {}
    requests = (message for messages in histories for message in messages if isinstance(message, ModelRequest))
    for part in (part for request in requests for part in request.parts):
        if _enters_as_user(part, pending=True) or _is_lowered_part(part):
            copies.setdefault(_screening_key(part), []).append(part)
    return copies


def _by_text(parts: dict[_ScreeningKey, _Screened]) -> dict[str, dict[_ScreeningKey, _Screened]]:
    """`parts` grouped by the text the guard screens, to get one verdict for each text.

    The guard reads only the text, so asking once per part would let repeated text cost a guard call each.
    """
    grouped: dict[str, dict[_ScreeningKey, _Screened]] = {}
    for key, part in parts.items():
        grouped.setdefault(_screened_text(part), {})[key] = part
    return grouped


def _forget_seen(history: _SeenHistory, groups: Sequence[dict[_ScreeningKey, _Screened]]) -> None:
    """Drop the parts of `groups` from the history the guard has seen, so the next request screens them."""
    for parts in groups:
        for part in parts.values():
            history.pop(id(part), None)


def _is_lowered_part(part: ModelRequestPart) -> TypeGuard[_Screened]:
    return isinstance(part, InstructionCapabilityPart) and _is_lowered_system_prompt(part)


_FRAMEWORK_METADATA_KEY = '__pydantic_ai__'
"""The namespace in a request's `metadata` reserved for framework state, which `sanitize_messages` drops."""

_NAMESPACE_KEY = 'input_guardrail'

_RECORDED_KEYS = TypeAdapter(list[tuple[str, str, str, str]])


def _recorded_keys(message: ModelRequest, owner: str) -> list[_ScreeningKey]:
    """The keys `owner` recorded on `message`, or none when what is there isn't such a record."""
    try:
        return _RECORDED_KEYS.validate_python(_own_record(message).get(owner, []))
    except ValidationError:
        return []


def _recorded_screened(messages: Sequence[ModelMessage], owner: str) -> set[_ScreeningKey]:
    """The lowered system prompts `owner` screened in an earlier run, as recorded on the requests that hold them.

    Only a history the application kept holds the record: `sanitize_messages` drops the reserved namespace from a
    client's messages, so a client can't mark the prompts it sends as screened.
    """
    recorded: set[_ScreeningKey] = set()
    unrecorded: set[_ScreeningKey] = set()
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        keys = set(_recorded_keys(message, owner))
        recorded |= keys
        unrecorded |= {
            key for part in message.parts if _is_lowered_part(part) and (key := _screening_key(part)) not in keys
        }
    # A record covers only the request it's on: another occurrence of the same prompt, such as one a client sent
    # again with the same text and timestamp, has none, so it's screened.
    return recorded - unrecorded


def _record_screened(ctx: RunContext[Any], owner: str | None, screened: set[_ScreeningKey]) -> None:
    """Record on each request of the run's history the lowered system prompts in it that `owner` has screened.

    A later run that continues the history then doesn't screen them again: they're in every request it sends.
    Every guard's record of a prompt that has since been rewritten, such as by another guard's `replace`, is dropped,
    with or without an `owner` of its own: it no longer stands for the prompt, and its digest is of the text the
    rewrite removed.
    """
    history = ctx.messages
    for index, message in enumerate(history):
        if not isinstance(message, ModelRequest):
            continue
        kept = _kept_records(message, owner, screened)
        if kept == _own_record(message):
            continue
        # A new message rather than a changed one, since the caller's `message_history` may hold this object.
        recorded = replace(message, metadata=_metadata_with_records(message, kept))
        history[index] = recorded
        # And in the run's record of its history, which `result.conversation` is built from, so a conversation saved
        # and continued doesn't screen the prompt again.
        ctx._appended_messages.replace(message, recorded)  # pyright: ignore[reportPrivateUsage]


def _kept_records(message: ModelRequest, owner: str | None, screened: set[_ScreeningKey]) -> dict[str, Any]:
    """The guards' records `message` should hold: each guard's keys for its lowered prompts as they stand now.

    `owner`'s adds the keys of those prompts it has screened since.
    """
    current = [_screening_key(part) for part in message.parts if _is_lowered_part(part)]
    records = {
        guard: [key for key in _recorded_keys(message, guard) if key in current] for guard in _own_record(message)
    }
    if owner is not None:
        recorded = records.get(owner, [])
        records[owner] = [*recorded, *(key for key in current if key in screened and key not in recorded)]
    # Stored as lists, the form a key takes in JSON, so a history read back compares equal.
    return {guard: [list(key) for key in keys] for guard, keys in records.items() if keys}


def _metadata_with_records(message: ModelRequest, records: dict[str, Any]) -> dict[str, Any] | None:
    """`message`'s metadata with `records` as the guards' records, and without the namespace when there are none.

    Written in place: the other keys keep their order, and a namespace that wasn't there goes last. Conversation
    search takes the record out of a request's dedup key and relies on getting the metadata back as it was.
    """
    metadata = dict(message.metadata or {})
    framework = metadata.get(_FRAMEWORK_METADATA_KEY)
    framework = dict(framework) if is_str_dict(framework) else {}
    if records:
        framework[_NAMESPACE_KEY] = records
    else:
        framework.pop(_NAMESPACE_KEY, None)
    if framework:
        metadata[_FRAMEWORK_METADATA_KEY] = framework
    else:
        metadata.pop(_FRAMEWORK_METADATA_KEY, None)
    return metadata or None


def _own_record(message: ModelRequest) -> dict[str, Any]:
    """The guards' record of what they screened in `message`, by guard."""
    framework = (message.metadata or {}).get(_FRAMEWORK_METADATA_KEY)
    own = framework.get(_NAMESPACE_KEY) if is_str_dict(framework) else None
    return own if is_str_dict(own) else {}


@dataclass
class InputGuardrail(AbstractCapability[AgentDepsT]):
    """Validate the user prompt before it reaches the model.

    The `guard` callable receives the prompt text and returns one of the
    outcomes (see the module docstring). `replace` rewrites the prompt sent to
    the model and the original in the run's message history, so a redacted
    secret is not retained or replayed on a later step. When an outer
    capability sent the model a copy of the prompt part with changed text, the
    guard is called again on the original's own text, so it runs twice for that
    request (see "Capability ordering" in the docs). A later guard in a chain
    that blocks ends the chain before any rewrite happens.

    `retry` is not valid for an input guardrail, and neither is `replace` on a
    multimodal prompt, including the history's original of a text copy: the
    guard sees the whole prompt rendered as text, and writing one string back
    over a prompt built from several parts would drop the attached ones, so it
    raises
    [`UserError`][pydantic_ai.exceptions.UserError] instead. The same holds for
    a run resuming from a request with several prompt parts, which the guard
    screens together, as `ctx.prompt` reports them.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness import GuardrailResult, InputGuardrail


    def no_secrets(prompt: str) -> GuardrailResult:
        if 'api_key' in prompt.lower():
            return GuardrailResult.block('Your message looks like it contains an API key.')
        return GuardrailResult.allow()


    agent = Agent('openai:gpt-5.4', capabilities=[InputGuardrail(guard=no_secrets)])
    ```

    The guard may take a [`RunContext`][pydantic_ai.tools.RunContext] as a
    first parameter when it needs run state -- `deps` for tenant/role-aware
    policy, `messages` for conversation-aware checks. The parameter is detected
    from the signature, so prompt-only guards stay as-is.

    Set `parallel=True` to run the guard concurrently with the model call, so
    a slow guard (an LLM classifier, a network call) adds no latency when it
    allows. The model call is cancelled when the guard blocks, but tokens it
    already spent are not recovered. Tool calls still wait for the verdict,
    including the nested ones `CodeMode` starts while the model streams.
    `replace` (redaction) is incompatible with `parallel=True`, since the
    model call has already started with the original prompt.

    Scope: the guard runs on the first model request (twice when it redacts a
    changed copy of the prompt an outer capability sent the model, see above),
    and evaluates the most recent user prompt in the run's history. It also
    screens, once each when it first enters a model request, every other part
    at the user's authority: a message queued for the run, and a client's
    system prompt that `sanitize_messages(max_authority='user')` lowered to
    it. A blocked part's text is replaced by a placeholder in the request and
    in the history, unlike the run's own blocked prompt. Parts entering one
    request with the same text share one verdict. Operator and system text and
    data below the user's authority, such as tool results, are not screened.
    Model-backed compaction, such as `SummarizingCompaction`, runs before this
    guard and can read those parts unscreened. Other requests in the same run
    (e.g. after tool calls) re-check nothing, since the user input has not
    changed. A run resumed without a new prompt (to answer deferred tool
    calls, say) has no new user input either, so its first request screens the
    most recent prompt in the history again.

    Declares `position='innermost'` so any capability that rewrites the user
    prompt runs first and the guard sees the rewritten text. A `UserPromptPart`
    an outer capability adds to this request only, such as a `SystemReminders`
    reminder, is neither screened nor rewritten.
    """

    telemetry_namespace = 'guardrail'

    guard: InputGuardrailFunc[AgentDepsT] | Sequence[InputGuardrailFunc[AgentDepsT]]
    """One callable, or several run in order, deciding what happens to the prompt.

    In a chain the first `block` ends it, and a `replace` substitutes the text
    the remaining guards see -- so a redactor placed first cleans the prompt the
    ones after it inspect.
    """

    _: KW_ONLY
    parallel: bool = False
    """Run the guard concurrently with the model request and cancel the model call on failure."""

    # Hooks read and change it in the run's own code, which a durable engine replays, and so does
    # `input_guardrails_allow`, which a nested `CodeMode` call awaits there before its own durable unit. So the
    # default `tool_access='refuse'` keeps it out of every durable unit's payload; the pending verdict is a live task,
    # which `'copy'` couldn't serialize anyway.
    _screening: ClassVar[CapabilityState[_Screening]] = CapabilityState(_Screening)

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Exclude a callable policy from YAML and JSON agent specifications."""
        return None

    def durable_traits(self) -> DurableTraits:
        # A parallel guard runs alongside the model request.
        return DurableTraits(runs_concurrent_work=self.parallel)

    def get_ordering(self) -> CapabilityOrdering:
        """Sit innermost so message-morphing capabilities run first and the guard sees the final prompt."""
        return CapabilityOrdering(position='innermost')

    @property
    def _screens_request_input(self) -> bool:
        # A message queued from outside while `before_model_request` awaits a verdict would otherwise enter the
        # request unscreened, so the run holds it for the next request, which screens it.
        return True

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> InputGuardrail[AgentDepsT]:
        """Return a fresh instance, so each registration of one instance screens on its own.

        What a guardrail has screened is per-run capability state, which is kept per instance: without a copy for
        each registration, two registrations of one instance would share it, and the inner one would skip every part
        the outer one already screened.
        """
        return replace(self)

    async def _run_guard(
        self,
        ctx: RunContext[AgentDepsT],
        parts: Sequence[_PromptPart],
        original: _PromptPart | None,
        prompt: str,
        *,
        prompt_parts: int,
        evaluate: Callable[[], Awaitable[RecordedVerdict]] | None = None,
    ) -> None:
        """Evaluate the guard and act on its verdict.

        `allow` returns; `block` raises `SkipModelRequest`; `replace` rewrites
        the prompt `parts` sent to the model and their `original` in the run's
        history when there is a separate one (see `_history_replacement`);
        `retry`, `replace` under `parallel=True`, and `replace` on a prompt of
        more than one part (`prompt_parts`) raise `UserError`. Every
        evaluation happens before anything is rewritten, and the redaction spans
        are recorded once every rewrite has succeeded.
        """
        verdict, position = await self._screen(ctx, prompt, evaluate)
        if verdict.action == 'allow':
            return
        if self.parallel:
            raise UserError(
                'InputGuardrail(parallel=True) is incompatible with GuardrailResult.replace(): the model call has '
                'already started with the original prompt. Use sequential mode for prompt redaction.'
            )
        replacement = _require_prompt_text(verdict.replacement, position)
        if prompt_parts > 1:
            raise UserError(
                f'An InputGuardrail returned GuardrailResult.replace() for a prompt made of {prompt_parts} '
                'parts. The guard saw them as one text, so one replacement cannot be written back over '
                'them without dropping or merging parts. Return GuardrailResult.allow() or '
                'GuardrailResult.block() for such prompts, or guard the output instead.'
            )
        if not parts:
            raise UserError('InputGuardrail could not find a user prompt to redact in the request.')
        # A copy with the original's text gets the same replacement, under the same span.
        same_text = original is not None and original.content == parts[0].content
        own_replacement = None
        if original is not None and not same_text:
            own_replacement = await self._history_replacement(ctx, original)
        for part in parts:
            _replace_prompt(part, replacement)
        if original is not None and (same_text or own_replacement is not None):
            _replace_prompt(original, replacement if own_replacement is None else own_replacement)
        trace_redaction(ctx, direction='input', replacement=replacement)
        if own_replacement is not None:
            trace_redaction(ctx, direction='input', replacement=own_replacement)

    async def _screen(
        self,
        ctx: RunContext[AgentDepsT],
        prompt: str,
        evaluate: Callable[[], Awaitable[RecordedVerdict]] | None = None,
    ) -> tuple[GuardrailResult, int]:
        """Run the guard chain on `prompt`, returning an `allow` or `replace` verdict and raising for the others.

        `block` raises `SkipModelRequest`; `retry` and `approve` raise `UserError`. `evaluate` runs the chain in place
        of `_evaluate`.
        """
        recorded = await (evaluate() if evaluate is not None else self._evaluate(ctx, prompt))
        verdict, position = replay_verdict(recorded, prompt)
        match verdict.action:
            case 'allow' | 'replace':
                return verdict, position
            case 'retry':
                raise UserError(
                    f'An InputGuardrail guard cannot return GuardrailResult.retry(); guard at position {position} '
                    'did. Retry applies to model output only.'
                )
            case 'approve':
                raise UserError(
                    'An InputGuardrail guard cannot return GuardrailResult.approve() -- approval applies to tool '
                    'calls only.'
                )
            case 'block':
                message = verdict.message or _DEFAULT_INPUT_BLOCK_MESSAGE
                trace_block(
                    ctx, direction='input', guard=guard_at(self.guard, position), position=position, message=message
                )
                raise GuardedInputRefusal(ModelResponse(parts=[TextPart(content=message)]))
            case _:  # pragma: no cover - assert_never exhaustiveness guard
                assert_never(verdict.action)

    @durable_operation('guard')
    async def _evaluate(self, ctx: RunContext[AgentDepsT], prompt: str) -> RecordedVerdict:
        """Run the guard chain, as the durable operation `(id, 'guard')` inside a workflow or flow."""
        guards = as_guards(self.guard, capability='InputGuardrail')
        return await record_verdict(evaluate_all(guards, ctx, prompt, check_replacement=_require_prompt_text))

    async def _history_replacement(self, ctx: RunContext[AgentDepsT], original: _PromptPart) -> str | None:
        """The redaction of the history's `original` of a prompt the model was sent a changed copy of.

        The history is what later requests in the run, and any stored conversation, replay, so a
        secret left there reaches the model on the next step. A copy whose text a capability
        changed for this request says nothing about what the original should become, so the guard
        screens the original on its own text, as it screened the copy: a redaction it returns is
        written there, so the copy's request-only text never reaches the history, `allow` leaves
        the original as it is, and `block` blocks the run before anything is rewritten.

        Returns `None` when the original is left as it is.
        """
        verdict, position = await self._screen(ctx, _prompt_text(original.content))
        if verdict.action == 'allow':
            return None
        return _require_prompt_text(verdict.replacement, position)

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Screen what enters this request at `'user'` authority, once the messages queued for the run are in it.

        What this request's own hooks queued joins it first, so it's screened before the model reads it. A delegating
        agent's message in a history loaded before `sub_agents` was imported is screened as one too.
        """
        _revive_parent_messages(ctx, request_context.messages)
        request_context = deliver_before_screening(ctx, request_context)
        await self._screen_entering_parts(ctx, request_context)
        return request_context

    def _mark_prompt_screened(
        self, ctx: RunContext[AgentDepsT], parts: Sequence[_PromptPart], original: _PromptPart | None
    ) -> None:
        """Record the prompt as screened, as it is now, so the screening of what else enters leaves it alone."""
        prompt_parts: list[_PromptPart] = [*parts, *([original] if original else [])]
        if ctx.prompt is not None and _history_prompt_parts(ctx) > 1:
            prompt_parts.extend(_latest_request_prompt_parts(ctx.messages))
        screening = self._screening(ctx)
        screening.screened.update(_screening_key(part) for part in prompt_parts)
        # A copy an outer capability made of the prompt for this request keeps its timestamp, and is not a new input.
        screening.prompt_timestamps.update(part.timestamp for part in prompt_parts)

    def _is_prompt_copy(self, ctx: RunContext[AgentDepsT], part: _Screened, held: set[int]) -> bool:
        """Whether `part` is a copy of the prompt an outer capability made for this request only.

        Such a copy keeps the prompt's timestamp but isn't in the run's history (`held` holds the identities of
        its parts), which is where a message queued for the run is: one that merely shares the timestamp, with other
        text, is a new input.
        """
        return (
            isinstance(part, UserPromptPart)
            and id(part) not in held
            and part.timestamp in self._screening(ctx).prompt_timestamps
        )

    async def _screen_entering_parts(self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext) -> None:
        """Screen each part at `'user'` authority in this request that the guard has not screened yet.

        What is screened is the request's messages: a message queued for the run reaches them before the history
        holds it. A `block` ends the request as for the prompt, and a `replace` is written over the part and the copies
        of it that the request or the history holds, found once for the request.
        """
        owner = self._record_owner()
        screened = self._screening(ctx).screened
        # A lowered system prompt an earlier run of this guard screened is in every request the history sends.
        if owner is not None:
            screened.update(_recorded_screened(ctx.messages, owner))
        try:
            await self._screen_new_parts(ctx, request_context)
        finally:
            _record_screened(ctx, owner, screened)

    def _record_owner(self) -> str | None:
        """Whose record of screened lowered prompts this guard reads and writes, or `None` to keep none.

        Its `id`, or else the module-level functions it runs, which name its policy in any process. A guard built in
        a function, such as a lambda or a configured detector, keeps no record without an `id`: another guard could
        share its name with a different policy.
        """
        if self.id is not None:
            return self.id
        names: list[str] = []
        for guard in as_guards(self.guard, capability='InputGuardrail'):
            qualname = getattr(guard, '__qualname__', None)
            # A method's instance can configure it, so its name doesn't fix its policy either.
            if inspect.ismethod(guard) or not isinstance(qualname, str) or '<' in qualname:
                return None
            names.append(f'{getattr(guard, "__module__", "")}.{qualname}')
        return ','.join(names)

    async def _screen_new_parts(self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext) -> None:
        """Screen the parts of this request the guard hasn't screened, for `_screen_entering_parts`."""
        screening = self._screening(ctx)
        history: _SeenHistory = {id(part): part for message in ctx.messages for part in message.parts}
        held = set(history)
        # What the run held before this request is not new, except what was added since the guard last looked: the
        # history the run started with is the client's, and screened only as far as it enters at `'user'` authority.
        known = held if screening.seen_history is None else set(screening.seen_history)
        screening.seen_history = history
        entering = [
            (part, _screening_key(part))
            for part in _entering_parts(request_context.messages, held, known)
            if not self._is_prompt_copy(ctx, part, held)
        ]
        for part, key in entering:
            if key in screening.replacements:
                # A fresh copy of text the guard already redacted gets the same redaction, without asking again.
                _rewrite_part(part, screening.replacements[key])
            elif key in screening.screened:
                _keep_only_transcript(part)
        unscreened = {key: part for part, key in entering if key not in screening.screened}
        if not unscreened:
            return
        copies = _copies_by_key(request_context.messages, ctx.messages)
        await self._screen_each_text(ctx, _by_text(unscreened), copies, history)

    async def _screen_each_text(
        self,
        ctx: RunContext[AgentDepsT],
        by_text: dict[str, dict[_ScreeningKey, _Screened]],
        copies: dict[_ScreeningKey, list[_Screened]],
        history: _SeenHistory,
    ) -> None:
        """Screen each text once, and mark it screened; a block leaves the texts after it for a later request."""
        groups = list(by_text.items())
        for index, (text, parts) in enumerate(groups):
            try:
                await self._screen_parts(ctx, text, parts, copies)
            except SkipModelRequest:
                # A block ends the request before the texts after this one get a verdict. They are in the history now
                # but not seen as screened, so a request that continues the run screens them as it would a new part.
                _forget_seen(history, [later for _, later in groups[index + 1 :]])
                raise
            screened = self._screening(ctx).screened
            screened.update(parts)
            screened.update(_screening_key(part) for part in parts.values())

    async def _screen_parts(
        self,
        ctx: RunContext[AgentDepsT],
        text: str,
        parts: dict[_ScreeningKey, _Screened],
        copies: dict[_ScreeningKey, list[_Screened]],
    ) -> None:
        """Screen `text`, which each of `parts` holds, once, and act on the verdict for them and their `copies`.

        A blocked part is withheld: its text is replaced in the request and the history, so the rejected text is not
        replayed to the model by a later request in the run, or by a run that continues the history.
        """
        targets = {id(screened): screened for key, part in parts.items() for screened in (part, *copies.get(key, ()))}
        screening = self._screening(ctx)
        try:
            verdict, position = await self._screen(ctx, text)
        except SkipModelRequest:
            for screened in targets.values():
                _withhold_part(screened)
                screening.screened.add(_screening_key(screened))
            raise
        if verdict.action != 'replace':
            for screened in targets.values():
                _keep_only_transcript(screened)
                screening.screened.add(_screening_key(screened))
            return
        replacement = _require_prompt_text(verdict.replacement, position)
        screening.replacements.update(dict.fromkeys(parts, replacement))
        for screened in targets.values():
            _rewrite_part(screened, replacement)
            screening.screened.add(_screening_key(screened))
        trace_redaction(ctx, direction='input', replacement=replacement)

    async def _screen_delegated(
        self, ctx: RunContext[Any], messages: Sequence[ModelMessage], held: Sequence[_PromptPart]
    ) -> None:
        """Screen each of `held`, as `messages` sends it, on its own, and redact the history part it was made from too."""
        for part, original in _sent_copies(messages, held):
            # A copy sent to the model is screened as sent, and the part in the history it was made from is redacted too.
            await self._run_guard(
                ctx, [part], None if original is part else original, _prompt_text(part.content), prompt_parts=1
            )

    async def _screen_delegated_parts(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
        parts: list[_PromptPart],
        original: _PromptPart | None,
    ) -> bool:
        """Screen the delegating agent's messages in this request; `True` when they are the whole prompt."""
        if _screened_separately(parts):
            # Messages a delegating agent sent: each is screened, and redacted, on its own.
            await self._screen_delegated(
                ctx, request_context.messages, _latest_prompt_parts(ctx.messages, skip_harness_data=ctx.prompt is None)
            )
            return True
        if ctx.prompt is not None:
            # A user prompt doesn't leave out the delegating agent's messages that enter the same request. A sub-agent
            # run's task is one of them and is the prompt screened below, so it isn't screened twice.
            prompt_parts_held = {id(part) for part in (*parts, original) if part is not None}
            await self._screen_delegated(
                ctx,
                request_context.messages,
                [part for part in _delegated_in_latest_request(ctx.messages) if id(part) not in prompt_parts_held],
            )
        return False

    async def _runs_guard_first(
        self, ctx: RunContext[AgentDepsT], durability: BaseDurabilityCapability[Any] | None
    ) -> bool:
        """Whether the guard runs before the model rather than racing it.

        An engine that can't scope the guard's recorded steps apart from the model's runs the guard first.
        """
        return not self.parallel or (durability is not None and not await durability.can_scope_concurrent_units(ctx))

    async def wrap_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        """Check the prompt before the first model call.

        Sequential mode runs the guard then the model. `parallel=True` races
        the guard against the model call and cancels it on a violation. In a durable run, the guard runs in a
        unit of its own (see `BaseDurabilityCapability.dispatch_concurrent_unit`), or first on an engine without them.
        """
        # This hook sees the request before `before_model_request` does, so it revives delegated messages too.
        _revive_parent_messages(ctx, request_context.messages)
        if ctx.run_step > 1:
            return await handler(request_context)
        parts, original = _find_prompt_part(ctx, request_context.messages)
        # The prompt is screened below, with its own handling of copies and redaction; the rest of what enters is
        # screened in `before_model_request`, each part once.
        self._mark_prompt_screened(ctx, parts, original)
        content = parts[0].content if parts else ctx.prompt
        prompt_parts = _history_prompt_parts(ctx) if ctx.prompt is not None else 0
        if prompt_parts > 1:
            # A run resuming from a request with several prompt parts reports them combined as
            # `ctx.prompt`; the guard screens all of them, not just the last.
            content = ctx.prompt
        if content is None:
            return await handler(request_context)
        if await self._screen_delegated_parts(ctx, request_context, parts, original):
            return await handler(request_context)
        prompt = _prompt_text(content)
        durability = BaseDurabilityCapability.from_run_context(ctx)
        durability = durability if durability is not None and durability.in_durable_context else None
        if await self._runs_guard_first(ctx, durability):
            await self._run_guard(ctx, parts, original, prompt, prompt_parts=prompt_parts)
            self._mark_prompt_screened(ctx, parts, original)
            return await handler(request_context)

        async def run_handler() -> ModelResponse:
            return await handler(request_context)

        # Named before the model request starts, so recovery keeps the guard's recorded steps apart from it. The unit
        # records the verdict, as data, and the run acts on it.
        run_unit = (
            await durability.dispatch_concurrent_unit(ctx, durability.next_concurrent_unit_key(ctx, 'input-guard'))
            if durability is not None
            else None
        )
        evaluate = partial(run_unit, partial(self._evaluate, ctx, prompt)) if run_unit is not None else None
        guard_task: asyncio.Task[None] = asyncio.create_task(
            self._run_guard(ctx, parts, original, prompt, prompt_parts=prompt_parts, evaluate=evaluate)
        )
        self._screening(ctx).parallel_verdict = guard_task
        handler_task: asyncio.Task[ModelResponse] = asyncio.create_task(run_handler())
        try:
            # The verdict comes first, even when the handler finished or raised before it: a
            # `ModelRetry`, a `SkipModelRequest` or an error an outer capability recovers from would
            # otherwise continue the run without one. `asyncio.wait` rather than `await`, so a
            # cancellation of this call reaches the guard only through the drain below.
            await asyncio.wait({guard_task})
            await guard_task
            return await handler_task
        finally:
            for task in (guard_task, handler_task):
                if not task.done():
                    task.cancel()

            # Run cancellation (`cancel_run()`, `anyio.fail_after`) can land here with an
            # enclosing anyio scope already cancelled, and that scope re-cancels its tasks on
            # every event-loop cycle -- each delivery either aborts the drain below outright
            # (abandoning the guard and handler tasks mid-unwind) or is forwarded through the
            # `gather` into both tasks, breaking any await their cleanup performs. Shield the
            # drain so both tasks fully unwind before the cancellation propagates. The shield
            # holds for anyio-scope cancellation; a raw second `Task.cancel()` can still
            # pierce it.
            #
            # Not an anyio task group, deliberately. The children being raw asyncio tasks is
            # what confines the re-delivery to this host task: anyio only re-cancels tasks its
            # scopes track, so each child sees exactly one `.cancel()` and unwinds cleanly. As
            # task-group children they would be re-cancelled inside their own cleanup on every
            # cycle -- the failure above, one level down. A task group also cannot shield only
            # its drain (`tg.cancel_scope.shield = True` covers the whole race, blocking
            # `cancel_run()` outright), and anyio >= 4 wraps child exceptions in
            # `BaseExceptionGroup`, which would keep the guard's `SkipModelRequest` from
            # reaching pydantic-ai unwrapped.
            with anyio.CancelScope(shield=True):
                await asyncio.gather(guard_task, handler_task, return_exceptions=True)


async def input_guardrails_allow(ctx: RunContext[object]) -> bool:
    """Wait for this run's pending parallel `InputGuardrail` verdicts and report whether they allowed the prompt.

    Tool calls normally run only after `wrap_model_request` has awaited a parallel guard's verdict.
    Work that runs tools while the model is still streaming awaits the same verdict here first.
    """
    for capability in ctx.capabilities.values():
        # A guard returned from a `CapabilityFunc` or given `prefix_tools()` is registered as its wrapper.
        while isinstance(capability, WrapperCapability):
            capability = capability.wrapped
        verdict = capability._screening(ctx).parallel_verdict if isinstance(capability, InputGuardrail) else None  # pyright: ignore[reportPrivateUsage]
        if verdict is None:
            continue
        if not verdict.done():
            # `asyncio.wait` rather than `await`: cancelling this waiter must not cancel the guard.
            await asyncio.wait({verdict})
        # A guard cancelled before it decided, as when the stream fails while a call waits, never
        # allowed the prompt.
        if verdict.cancelled() or verdict.exception() is not None:
            return False
    return True


@dataclass
class OutputGuardrail(AbstractCapability[AgentDepsT]):
    """Validate the agent output as it is produced.

    The `guard` callable receives the output -- no automatic stringification, so
    a typed output arrives as the Pydantic model instance -- and returns one of
    the outcomes (see the module docstring): `allow` exposes the output,
    `block` raises [`OutputBlocked`][pydantic_ai_harness.guardrails.OutputBlocked],
    `replace` substitutes a sanitized output (redaction), and `retry` sends the
    output back to the model to try again.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness import GuardrailResult, OutputGuardrail


    def no_pii(output: object) -> GuardrailResult:
        if 'SSN' in str(output):
            return GuardrailResult.retry('Do not include personal identifiers.')
        return GuardrailResult.allow()


    agent = Agent('openai:gpt-5.4', capabilities=[OutputGuardrail(guard=no_pii)])
    ```

    The guard runs as the output is processed, so `retry` reuses pydantic-ai's
    normal retry machinery and counts against the run's output-retry budget.
    Like `InputGuardrail`, the guard may take a
    [`RunContext`][pydantic_ai.tools.RunContext] as a first parameter; it is
    detected from the signature.

    Ordering: declares `position='outermost'` so the guard sees the final
    output after every inner capability has processed it, and `wrapped_by=
    [Instrumentation]` so an enclosing `Instrumentation` span always captures
    the guard's block/redact spans regardless of user list order.

    Streaming caveats. `retry` is supported with
    [`run()`][pydantic_ai.Agent.run] / `run_sync()` only -- pydantic-ai does not
    support output retries during [`run_stream()`][pydantic_ai.Agent.run_stream],
    where a `retry` verdict surfaces as
    [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior].
    The guard inspects only the final output, not partial chunks, so during a
    streamed run the caller may already have received partial output before a
    `block` or `replace` verdict is reached -- use `run()` when the output must
    be screened before any of it is exposed.
    """

    telemetry_namespace = 'guardrail'

    guard: OutputGuardrailFunc[AgentDepsT] | Sequence[OutputGuardrailFunc[AgentDepsT]]
    """One callable, or several run in order, deciding what happens to the output.

    In a chain the first `block` or `retry` ends it, and a `replace` substitutes
    the output the remaining guards see.
    """

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Exclude a callable policy from YAML and JSON agent specifications."""
        return None

    def get_ordering(self) -> CapabilityOrdering:
        """Sit outermost (inside `Instrumentation`) so the guard sees the final processed output."""
        return CapabilityOrdering(position='outermost', wrapped_by=[Instrumentation])

    async def after_output_process(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        """Evaluate the guard against the processed output and act on its verdict."""
        if ctx.partial_output:
            return output
        verdict, position = replay_verdict(await self._evaluate(ctx, output), output)
        guard = guard_at(self.guard, position)
        match verdict.action:
            case 'allow':
                return output
            case 'block':
                message = verdict.message or _DEFAULT_OUTPUT_BLOCK_MESSAGE
                trace_block(ctx, direction='output', guard=guard, position=position, message=message)
                raise OutputBlocked(message)
            case 'retry':
                message = verdict.message or _DEFAULT_OUTPUT_RETRY_MESSAGE
                trace_retry(ctx, direction='output', guard=guard, position=position, message=message)
                raise ModelRetry(message)
            case 'approve':
                raise UserError(
                    'An OutputGuardrail guard cannot return GuardrailResult.approve() -- approval applies to tool '
                    'calls only.'
                )
            case 'replace':
                trace_redaction(ctx, direction='output', replacement=verdict.replacement)
                return verdict.replacement
            case _:  # pragma: no cover - assert_never exhaustiveness guard
                assert_never(verdict.action)

    @durable_operation('guard')
    async def _evaluate(self, ctx: RunContext[AgentDepsT], output: object) -> RecordedVerdict:
        """Run the guard chain, as the durable operation `(id, 'guard')` inside a workflow or flow."""
        return await record_verdict(evaluate_all(as_guards(self.guard, capability='OutputGuardrail'), ctx, output))
