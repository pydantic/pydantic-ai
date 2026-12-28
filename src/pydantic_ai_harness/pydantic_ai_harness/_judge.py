"""Shared plumbing for capabilities that ask a second model to judge an agent's tool calls or run.

`ToolCallJudge` and `ApprovalReviewer` build the same prompt, read the same provider confidence, and
claim their request on the run's usage the same way. They differ only in what an answer does.
`TrajectoryJudge` shares the claim-offset limits and the `conversation_entry` tag of the conversation it is shown.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import replace
from typing import Any, Literal, TypeAlias

import anyio
from opentelemetry.trace import Span
from pydantic import TypeAdapter, ValidationError

from pydantic_ai import AgentRunResult
from pydantic_ai._history_data import render_relabeled_history_as_data
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.framing import neutralize_tags, register_tag, wrap
from pydantic_ai.messages import CapabilityPart, CompactionPart, ModelMessage, ToolCallPart
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness._message_text import CHARS_PER_TOKEN, is_parent_message
from pydantic_ai_harness._run_capability import recording_context
from pydantic_ai_harness._usage import claimed_request
from pydantic_ai_harness.compaction._shared import describe_harness_data

JudgeAnswer: TypeAlias = Literal['yes', 'no', 'unsure']
"""The answer to a yes/no risk question about one tool call."""

SerializableToolSelector: TypeAlias = Literal['all'] | Sequence[str] | dict[str, Any]
"""The `ToolSelector` forms an agent spec can express. A predicate is code-only."""

# The `<` of every opening or closing `judged_tool_call` or `conversation_entry` tag, with backslashes before the slash: the arguments
# are JSON, where `\/` is a standard escape for `/`, which `wrap` doesn't see. For the same reason a tag name
# followed by `"` or `\` counts as cut off: in JSON that is the end of the string or the start of an
# escape such as `\n`, either of which a reader may take as the tag's end.
_BLOCK_TAG_OPENER = re.compile(
    r'<(?=\s*(?:\\*/\s*)?(?:judged_tool_call|conversation_entry)(?=[\s/>"\\]|$))', re.IGNORECASE
)

JUDGED_TOOL_CALL = register_tag('judged_tool_call')
"""The tag of the tool call under review. Registered, so a conversation entry can't close it or forge another."""

CONVERSATION_ENTRY = register_tag('conversation_entry')
"""The tag of each part of the conversation shown with a tool call, as `render_history_as_data` renders it."""

_CONFIDENCE_ADAPTER = TypeAdapter(dict[str, float])


def reported_confidence(provider_details: Mapping[str, object] | None) -> float | None:
    """Read single-answer confidence from model provider details, when available."""
    if provider_details is None:
        return None
    confidence = provider_details.get('confidence')
    try:
        parsed = _CONFIDENCE_ADAPTER.validate_python(confidence, strict=True)
    except ValidationError:
        return None
    value = parsed.get('response')
    return value if value is not None and 0 <= value <= 1 else None


def tool_call_prompt(
    messages: Sequence[ModelMessage],
    tool_name: str,
    args: dict[str, Any],
    *,
    include_conversation: bool,
    conversation_window: int,
) -> str:
    """Build the prompt: the call, and the conversation clamped to `conversation_window` tokens when asked for.

    The clamp keeps the request that opened the run whole, so a long tool result can't push what was asked out of
    view, and fills the rest of the window with the most recent elements.

    The arguments go in as JSON and the transcript as rendered, with nothing HTML-escaped, so `>`
    and `&` in a command reach the second model as they would reach a person. Only the `<` of an
    opening or closing framework tag is escaped: `judged_tool_call`, `conversation_entry`, and Pydantic AI's own
    framing tags such as `system`. So the call's arguments or a tool result can neither end their
    block early nor forge another block or the framework's voice.
    """
    payload = json.dumps({'tool_name': tool_name, 'arguments': args}, default=str, ensure_ascii=False)
    tool_call = wrap(JUDGED_TOOL_CALL, f'\n{_neutralize_tags(payload)}\n')
    if not include_conversation:
        return tool_call
    conversation = render_relabeled_history_as_data(
        messages,
        tag=CONVERSATION_ENTRY,
        max_chars=conversation_window * CHARS_PER_TOKEN,
        keep='opening_and_tail',
        # What a capability added, such as a memory snapshot, and a compaction summary never went to the judge's
        # provider and still don't.
        include=lambda part: is_parent_message(part) or not isinstance(part, CapabilityPart | CompactionPart),
        describe=describe_harness_data,
    )
    return f'{conversation}\n\n{tool_call}'


def _neutralize_tags(text: str) -> str:
    r"""Escape the `<` of every opening or closing framework tag as `&lt;`, and leave everything else.

    That covers `judged_tool_call` and `conversation_entry`, including a closer with backslashes before its slash
    (`<\/tool_call>`), and every Pydantic AI framing tag.
    """
    return _BLOCK_TAG_OPENER.sub('&lt;', neutralize_tags(text))


def claim_request(ctx: RunContext[Any]) -> None:
    """Claim one request on the shared usage before awaiting the second model, or refuse it.

    A nested run records its spend only once the response is in, so without a claim every judgement
    in a parallel batch of tool calls passes preflight against the same `usage.requests` and the
    batch bills past the run's `request_limit`. The hook chain reaches this point without yielding
    the event loop, so the check and the claim are atomic against siblings. A claim the budget
    cannot fit raises the same `UsageLimitExceeded` the nested run's own preflight would have
    raised. The caller releases the claim once the nested run returns.
    """
    if ctx.usage_limits is not None:
        ctx.usage_limits.check_before_request(ctx.usage)
    ctx.usage.requests += 1


def claim_offset_limits(limits: UsageLimits | None) -> UsageLimits | None:
    """The run's limits with `request_limit` raised by the one request `claim_request` took.

    The claim already occupies a slot in the shared `usage.requests`, so against the unadjusted
    limit the nested run's own preflight would count its in-flight request twice and refuse a call
    the budget affords.
    """
    if limits is None or limits.request_limit is None:
        return limits
    return replace(limits, request_limit=limits.request_limit + 1)


def claimed_request_limits(limits: UsageLimits | None) -> UsageLimits:
    """The run's limits for a one-request nested run whose request `claim_request` already admitted.

    The claim is the request check, so `request_limit` is lifted and only the token limits apply. Use this
    instead of `claim_offset_limits` where judgments start while others are finishing, as through a
    concurrency gate. There the shared `usage.requests` counts other judgments' claims and their nested
    runs' own requests at once, so a preflight against the offset limit refuses requests the claims
    admitted, and the `UsageLimitExceeded` fails the host run. Only for a judge that makes exactly one
    request, with no retries, since nothing else bounds its requests. With no limits it lifts the request
    limit too, as the nested run would otherwise apply the default one to the shared usage.
    """
    return replace(limits or UsageLimits(), request_limit=None)


def judge_span(
    ctx: RunContext[Any], capability: AbstractCapability[Any], name: str, call: ToolCallPart, args: dict[str, Any]
) -> AbstractContextManager[Span]:
    """Open `capability`'s span for judging one call; its arguments are recorded only when the run traces content."""
    content = (
        {f'pydantic_ai.{capability.telemetry_namespace}.arguments': json.dumps(args, default=str)}
        if ctx.trace_include_content
        else None
    )
    return recording_context(ctx, capability).instrumentation.open_span(
        name,
        attributes={'gen_ai.tool.name': call.tool_name, 'gen_ai.tool.call.id': call.tool_call_id},
        content=content,
    )


async def run_within(
    timeout: float | None, run: Callable[[], Awaitable[AgentRunResult[JudgeAnswer]]]
) -> tuple[JudgeAnswer | None, float | None]:
    """Run a judge request under `timeout` seconds and return its answer and confidence.

    An expired deadline is returned as `(None, None)`, not raised: inside a durable operation an exception is a
    failed attempt that the engine may retry, each retry with a fresh deadline, where a returned value is
    recorded once and reused on replay. Only this deadline is absorbed, so any other `TimeoutError`, such as
    the model request's own, still raises.
    """
    result: AgentRunResult[JudgeAnswer] | None = None
    with anyio.move_on_after(timeout):
        result = await run()
    if result is None:
        return None, None
    return result.output, reported_confidence(result.response.provider_details)


async def ask_claimed(
    ctx: RunContext[Any],
    span: Span,
    prefix: str,
    ask: Callable[[], Awaitable[tuple[JudgeAnswer | None, float | None]]],
) -> tuple[JudgeAnswer | None, float | None]:
    """Await `ask` under a `claim_request` claim and record its outcome on `span`.

    Returns the answer and confidence, or `(None, None)` when the claim or the model failed or the judgement's
    deadline passed. `ask` reports a passed deadline as an answer of `None`.
    """
    try:
        claim_request(ctx)
        try:
            with claimed_request(ctx.usage):
                answer, confidence = await ask()
        finally:
            ctx.usage.requests -= 1
    except Exception as error:
        if span.is_recording():
            span.set_attribute(f'{prefix}.model_result', 'error')
            span.set_attribute(f'{prefix}.error.type', type(error).__name__)
        return None, None
    if span.is_recording():
        if answer is None:
            span.set_attribute(f'{prefix}.model_result', 'error')
            span.set_attribute(f'{prefix}.error.type', TimeoutError.__name__)
        else:
            span.set_attribute(f'{prefix}.model_result', answer)
    return answer, confidence
