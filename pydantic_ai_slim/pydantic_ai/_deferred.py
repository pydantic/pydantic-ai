"""Deferred tool types.

The types here were originally in `tools.py`, but `tools.py` transitively
imports `_function_schema → _run_context → messages`, which means
`messages.py` cannot import from `tools.py` at module-load time.  This
module only depends on `messages`, `exceptions`, and `_utils`, so
`messages.py` can safely late-import from here (same pattern as
`_tool_search.py`).

`tools.py` re-exports every public name so that the external API
(`pydantic_ai.tools.DeferredToolRequests`, etc.) is unchanged.
"""

from __future__ import annotations as _annotations

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import Annotated, Any, Literal, TypeAlias, cast

from pydantic import Discriminator, Field, ModelWrapValidatorHandler, StrictBool, Tag, model_validator
from pydantic_core import to_jsonable_python

from . import _utils
from .exceptions import ModelRetry, ToolFailed, UserError

# TODO(v3): remove `RetryPromptPart`
from .messages import (
    _LEGACY_ANSWER_FILES_WARNING,  # pyright: ignore[reportPrivateUsage]
    RetryPromptPart,  # pyright: ignore[reportDeprecated]
    ToolCallPart,
    ToolReturn,
    _sanitize_answered_tool_return,  # pyright: ignore[reportPrivateUsage]
    _warning_on_legacy_files,  # pyright: ignore[reportPrivateUsage]
)

DeferredToolKind: TypeAlias = Literal['approval', 'question', 'external']
"""What a deferred tool call waits for.

- `'approval'`: consent to run a call the model made, from [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired]
  or `requires_approval=True`. Answered in `DeferredToolResults.approvals`.
- `'question'`: content the model asked for, from `CallDeferred(kind='question')`, such as Pydantic AI
  Harness's `AskUser` question. Answered in `DeferredToolResults.calls`.
- `'external'`: the result of a call run outside the agent, from [`CallDeferred`][pydantic_ai.exceptions.CallDeferred]
  or an external tool. Answered in `DeferredToolResults.calls`.
"""


@dataclass(kw_only=True)
class DeferredToolRequests:
    """Tool calls that require approval or external execution.

    This can be used as an agent's `output_type` and will be used as the output of the agent run if the model called any deferred tools.

    Results can be passed to the next agent run using a [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults] object with the same tool call IDs.

    See [deferred tools docs](../deferred-tools.md#deferred-tools) for more information.
    """

    calls: list[ToolCallPart] = field(default_factory=list[ToolCallPart])
    """Tool calls that require external execution."""
    approvals: list[ToolCallPart] = field(default_factory=list[ToolCallPart])
    """Tool calls that require human-in-the-loop approval."""
    metadata: dict[str, dict[str, Any]] = field(default_factory=dict[str, dict[str, Any]])
    """Metadata for deferred tool calls, keyed by `tool_call_id`."""
    validated_args: dict[str, dict[str, Any]] = field(default_factory=dict[str, dict[str, Any]])
    """The arguments each deferred tool call's tool will receive, keyed by `tool_call_id`.

    The [`ToolCallPart`s][pydantic_ai.messages.ToolCallPart] in `calls` and `approvals` hold the arguments
    as the model sent them. These are the same arguments once validated against the tool's schema and
    passed through any [tool validation hooks](../hooks.md#tool-validation-hooks): values coerced, keys the
    schema doesn't accept dropped, and any rewrite by a hook such as `after_tool_validate` applied. They are
    keyed by the tool's Python parameter names and stored in their JSON-compatible form, a nested model's
    fields under their aliases and `bytes` as base64, so they survive serialization unchanged. Each model
    is dumped by its own serializer, so a field it excludes from serialization, such as one declared with
    `Field(exclude=True)`, isn't shown even though the tool receives it. They include each parameter's
    default and travel wherever the requests do, so a validation hook shouldn't add a value the approver
    may not see.

    When an approved call resumes, its recorded arguments are validated again, so a validation hook whose
    output isn't determined by its input can give the tool different arguments than these.

    A call that [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] or
    [`run_stream_sync()`][pydantic_ai.agent.AbstractAgent.run_stream_sync] ends on because its tool requires
    approval or is external has none: that path doesn't validate the call
    ([#13690](https://github.com/pydantic/pydantic-ai/issues/13690)).
    """
    # Internal, not part of the public API: read a call's kind with `kind()`. The calls in `calls` that are
    # questions, keyed by `tool_call_id`. Serialized as `_kinds` only when there are any, so a
    # `DeferredToolRequests` stored, journaled or recorded in telemetry keeps its questions, and one
    # without questions serializes as it did before; left out of the repr.
    _kinds: Annotated[dict[str, DeferredToolKind], Field(exclude_if=lambda kinds: not kinds)] = field(
        default_factory=dict[str, DeferredToolKind], repr=False
    )

    __setstate__ = _utils.dataclass_setstate

    def kind(self, tool_call_id: str) -> DeferredToolKind:
        """What the pending call with this ID waits for: an approval, an answer to a question, or an external result.

        A call in `approvals` is an `'approval'`, and one in `calls` is a `'question'` when the tool deferred
        it with `CallDeferred(kind='question')`, and otherwise `'external'`.

        Raises:
            ValueError: No pending call has this ID.
        """
        if any(call.tool_call_id == tool_call_id for call in self.approvals):
            return 'approval'
        if not any(call.tool_call_id == tool_call_id for call in self.calls):
            raise ValueError(f'No pending deferred tool call has ID {tool_call_id!r}')
        return self._kinds.get(tool_call_id, 'external')

    def build_results(
        self,
        *,
        approvals: Mapping[str, bool | DeferredToolApprovalResult] | None = None,
        calls: dict[str, DeferredToolCallResult | Any] | None = None,
        metadata: dict[str, dict[str, Any]] | None = None,
        answered_by: dict[str, str] | None = None,
        approve_all: bool = False,
    ) -> DeferredToolResults:
        """Create a [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults] for these requests.

        Args:
            approvals: Results for tool calls that required approval. Keys must match
                `tool_call_id`s in `self.approvals`.
            calls: Results for tool calls that required external execution. Keys must
                match `tool_call_id`s in `self.calls`.
            metadata: Per-call metadata, keyed by `tool_call_id`.
            answered_by: Who answered each call, keyed by `tool_call_id`.
            approve_all: If `True`, every approval-requesting call not already listed in
                `approvals` is approved (with default `ToolApproved()`).

        Raises:
            ValueError: If a key in `approvals`/`calls` doesn't match a pending request of
                the appropriate kind.
        """
        approvals = dict(approvals) if approvals else {}
        calls = dict(calls) if calls else {}

        approval_ids = {c.tool_call_id for c in self.approvals}
        call_ids = {c.tool_call_id for c in self.calls}

        if extra_approvals := set(approvals) - approval_ids:
            raise ValueError(
                f'`approvals` contains tool call IDs not in this `DeferredToolRequests.approvals`: {sorted(extra_approvals)}'
            )
        if extra_calls := set(calls) - call_ids:
            raise ValueError(
                f'`calls` contains tool call IDs not in this `DeferredToolRequests.calls`: {sorted(extra_calls)}'
            )

        if approve_all:
            for tool_call_id in approval_ids - set(approvals):
                approvals[tool_call_id] = ToolApproved()

        return DeferredToolResults(
            approvals=approvals, calls=calls, metadata=metadata or {}, answered_by=answered_by or {}
        )

    def remaining(self, results: DeferredToolResults) -> DeferredToolRequests | None:
        """Return unresolved requests after applying results, or `None` if all resolved."""
        results = filter_deferred_results(self, results)
        call_result_ids = set(results.calls)
        approval_result_ids = set(results.approvals)
        resolved_ids = call_result_ids | approval_result_ids
        remaining = DeferredToolRequests(
            calls=[c for c in self.calls if c.tool_call_id not in call_result_ids],
            approvals=[c for c in self.approvals if c.tool_call_id not in approval_result_ids],
            metadata={k: v for k, v in self.metadata.items() if k not in resolved_ids},
            validated_args={k: v for k, v in self.validated_args.items() if k not in resolved_ids},
            _kinds={k: v for k, v in self._kinds.items() if k not in resolved_ids},
        )
        return remaining if remaining.calls or remaining.approvals else None


def jsonable_validated_args(validated_args: dict[str, Any] | None) -> dict[str, Any]:
    """A deferred call's validated arguments in the form [`DeferredToolRequests.validated_args`][pydantic_ai.tools.DeferredToolRequests.validated_args] holds them.

    A value Pydantic can't serialize is stored as its `str()`, and `bytes` as base64, as they needn't be UTF-8,
    so one tool parameter can't make the whole `DeferredToolRequests` unserializable.
    """
    # Only a call whose arguments validated can be deferred, and a function tool's validated arguments are a dict.
    assert validated_args is not None
    return to_jsonable_python(validated_args, serialize_unknown=True, bytes_mode='base64')


@dataclass(kw_only=True)
class ToolApproved:
    """Indicates that a tool call has been approved and that the tool function should be executed."""

    override_args: dict[str, Any] | None = None
    """Optional tool call arguments to use instead of the original arguments."""

    kind: Literal['tool-approved'] = 'tool-approved'


@dataclass
class ToolDenied:
    """Indicates that a tool call has been denied and that a denial message should be returned to the model."""

    message: str = 'The tool call was denied.'
    """The message to return to the model."""

    _: KW_ONLY

    kind: Literal['tool-denied'] = 'tool-denied'


def _deferred_tool_call_result_discriminator(x: Any) -> str | None:
    if isinstance(x, ToolFailed):
        return 'tool-failed'
    elif isinstance(x, ModelRetry):
        return 'model-retry'
    elif isinstance(x, dict):
        x_dict = cast(dict[str, Any], x)
        if 'kind' in x_dict:
            return cast(str, x_dict['kind'])
        elif 'part_kind' in x_dict:
            return cast(str, x_dict['part_kind'])
    else:
        if hasattr(x, 'kind'):
            return cast(str, x.kind)
        elif hasattr(x, 'part_kind'):
            return cast(str, x.part_kind)
    return None


DeferredToolApprovalResult: TypeAlias = Annotated[ToolApproved | ToolDenied, Discriminator('kind')]
"""Result for a tool call that required human-in-the-loop approval."""
DeferredToolCallResult: TypeAlias = Annotated[
    Annotated[ToolReturn, Tag('tool-return')]
    | Annotated[ToolFailed, Tag('tool-failed')]
    | Annotated[ModelRetry, Tag('model-retry')]
    # TODO(v3): remove `RetryPromptPart`. A handler still answering with one gets the same result as
    # `ModelRetry`: the retry is bound to the call being resolved and travels as its own return.
    | Annotated[RetryPromptPart, Tag('retry-prompt')],  # pyright: ignore[reportDeprecated]
    Discriminator(_deferred_tool_call_result_discriminator),
]
"""Result for a tool call that required external execution."""
DeferredToolResult = DeferredToolApprovalResult | DeferredToolCallResult
"""Result for a tool call that required approval or external execution."""


@dataclass(kw_only=True)
class DeferredToolResults:
    """Results for deferred tool calls from a previous run that required approval or external execution.

    The tool call IDs need to match those from the [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output object from the previous run.

    See [deferred tools docs](../deferred-tools.md#deferred-tools) for more information.
    """

    calls: dict[str, DeferredToolCallResult | Any] = field(default_factory=dict[str, DeferredToolCallResult | Any])
    """Map of tool call IDs to results for tool calls that required external execution."""
    approvals: dict[str, StrictBool | DeferredToolApprovalResult] = field(
        default_factory=dict[str, StrictBool | DeferredToolApprovalResult]
    )
    """Map of tool call IDs to results for tool calls that required human-in-the-loop approval."""
    metadata: dict[str, dict[str, Any]] = field(default_factory=dict[str, dict[str, Any]])
    """Metadata for deferred tool calls, keyed by `tool_call_id`. Each value will be available in the tool's RunContext as `tool_call_metadata`."""
    answered_by: dict[str, str] = field(default_factory=dict[str, str])
    """Who answered each call, keyed by `tool_call_id`: a person's ID, a bot or a policy name.

    Reported as given in the [`DeferredToolResultsEvent`][pydantic_ai.messages.DeferredToolResultsEvent]
    and recorded on the [`ToolReturnPart.answered_by`][pydantic_ai.messages.ToolReturnPart.answered_by] of each
    answered call's return in the message history, whether a handler answered it during the run or the results
    were passed to a new run with `deferred_tool_results`. An approved call's `execute_tool` span also records it
    as the `pydantic_ai.approval.answered_by` attribute. Pydantic AI doesn't check it, so authorize whoever
    answers before you record who they are.
    """

    __setstate__ = _utils.dataclass_setstate

    @model_validator(mode='wrap')
    @classmethod
    def _validate_calls_as_data(
        cls, value: Any, handler: ModelWrapValidatorHandler[DeferredToolResults]
    ) -> DeferredToolResults:
        """Load a `ToolReturn` in `calls` with its values as data, and files only where it lists them.

        A `ToolReturn` without `file_positions`, as versions before it wrote one and a journal of an in-flight durable
        run may still hold, rebuilds its files by those versions' rules and warns once per load; in v3 its output
        loads as data. Either way, whoever answers the calls writes them, so the files get the file rules
        `sanitize_messages` applies to what a client sends. An instance passed in Python is kept as it is.
        """
        if not isinstance(value, Mapping):
            return handler(value)
        # TODO(v3): Load a `ToolReturn` without `file_positions` here as data too, and drop this warning.
        with _warning_on_legacy_files(_LEGACY_ANSWER_FILES_WARNING):
            results = handler(value)
        raw_calls = cast(Mapping[str, Any], value).get('calls')
        if not isinstance(raw_calls, Mapping):
            return results
        answered = cast(Mapping[str, Any], raw_calls)
        for tool_call_id, result in results.calls.items():
            # Whoever answers the call lists its files, so they get `sanitize_messages`' defaults, as a UI
            # adapter's client-side tool output does, in its return value, `content` and `attachments`.
            if isinstance(result, ToolReturn) and isinstance(answered.get(tool_call_id), Mapping):
                results.calls[tool_call_id] = _sanitize_answered_tool_return(cast(ToolReturn[Any], result))
        return results

    def update(self, other: DeferredToolResults) -> None:
        """Update this `DeferredToolResults` with entries from another, in-place."""
        self.approvals.update(other.approvals)
        self.calls.update(other.calls)
        self.metadata.update(other.metadata)
        self.answered_by.update(other.answered_by)

    def to_tool_call_results(self) -> dict[str, DeferredToolResult]:
        """Convert results into the internal per-call format used by the tool-execution pipeline.

        Normalizes `True`/`False` approvals to `ToolApproved`/`ToolDenied`, and wraps
        plain external-call values in `ToolReturn`.
        """
        tool_call_results: dict[str, DeferredToolResult] = {}
        for tool_call_id, approval in self.approvals.items():
            if approval is True:
                approval = ToolApproved()
            elif approval is False:
                approval = ToolDenied()
            elif not isinstance(approval, (ToolApproved, ToolDenied)):
                raise UserError(
                    f'Invalid approval result for tool call {tool_call_id!r}: '
                    'expected `bool`, `ToolApproved`, or `ToolDenied`'
                )
            tool_call_results[tool_call_id] = approval

        call_result_types = _utils.get_union_args(DeferredToolCallResult)
        for tool_call_id, call_result in self.calls.items():
            if not isinstance(call_result, call_result_types):
                call_result = ToolReturn(call_result)
            tool_call_results[tool_call_id] = call_result
        return tool_call_results


def filter_deferred_results(requests: DeferredToolRequests, results: DeferredToolResults) -> DeferredToolResults:
    """Keep results whose IDs belong to the matching request category."""
    approval_ids = {call.tool_call_id for call in requests.approvals}
    call_ids = {call.tool_call_id for call in requests.calls}
    return DeferredToolResults(
        approvals={
            tool_call_id: result for tool_call_id, result in results.approvals.items() if tool_call_id in approval_ids
        },
        calls={tool_call_id: result for tool_call_id, result in results.calls.items() if tool_call_id in call_ids},
        metadata=results.metadata,
        answered_by={
            tool_call_id: answerer
            for tool_call_id, answerer in results.answered_by.items()
            if tool_call_id in approval_ids | call_ids
        },
    )


_CALL_RESULT_TAGS = frozenset({'tool-return', 'tool-failed', 'model-retry', 'retry-prompt'})
"""The tags by which `DeferredToolCallResult` reads a value as one of its members."""


def wrap_plain_call_values(results: DeferredToolResults, *, by_alias: bool) -> DeferredToolResults:
    """`results`, with each plain `calls` value replaced by its JSON form, wrapped in a `ToolReturn` if it needs one.

    A plain value stands for `ToolReturn(value)` (see `to_tool_call_results`). Serialized, though, a value whose
    dump is a mapping with a `kind` of, say, `'tool-return'` is indistinguishable from the result it spells, and
    would read back as that result. Serialize this instead of `results` wherever the serialized form is read back,
    passing the `by_alias` the serialization uses, so each value reads back as what it was. Each value is dumped
    once, and the dump that was checked is the one serialized; any other plain value reads back as that data.

    It keeps a value from reading back as a different kind of result, not as files: a `ToolReturn` in `calls` loads
    files only at the positions it lists, so its data reads back as data either way.
    """
    call_result_types = _utils.get_union_args(DeferredToolCallResult)
    calls: dict[str, Any] = {}
    for tool_call_id, value in results.calls.items():
        if isinstance(value, call_result_types):
            calls[tool_call_id] = value
        else:
            dumped = to_jsonable_python(value, by_alias=by_alias)
            calls[tool_call_id] = ToolReturn(dumped) if _is_call_result_dump(dumped) else dumped
    return replace(results, calls=calls)


def _is_call_result_dump(dumped: Any) -> bool:
    """Whether a JSON dump is a mapping `DeferredToolCallResult` would read back as one of its members.

    A `kind` that isn't a string can't be told from a tag without failing, so that counts too.
    """
    if not _utils.is_str_dict(dumped):
        return False
    if 'kind' not in dumped and 'part_kind' not in dumped:
        return False
    kind = dumped['kind'] if 'kind' in dumped else dumped['part_kind']
    return not isinstance(kind, str) or kind in _CALL_RESULT_TAGS
