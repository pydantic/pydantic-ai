"""A run's pending compaction request, as [`RunContext.request_compaction`][pydantic_ai.tools.RunContext.request_compaction] makes it."""

from __future__ import annotations as _annotations

import dataclasses
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, NotRequired

from pydantic import GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema
from typing_extensions import TypedDict

from . import messages as _messages
from .exceptions import UserError

if TYPE_CHECKING:
    from .capabilities.abstract import AbstractCapability

__all__ = ('CompactionRequests', 'RequestedCompaction', 'claim_compaction_only_run', 'compaction_only_run')


@dataclasses.dataclass
class RequestedCompaction:
    """A compaction asked for with [`RunContext.request_compaction`][pydantic_ai.tools.RunContext.request_compaction]."""

    reason: _messages.CompactionReason
    focus: str | None = None
    capabilities: tuple[AbstractCapability[Any], ...] | None = None
    """The capabilities that may serve it, in the order they were requested, or `None` for any of them."""
    fallback: bool = False
    """Whether the other capabilities may serve it once `capabilities` declined."""

    @classmethod
    def scoped(
        cls,
        *,
        reason: _messages.CompactionReason,
        focus: str | None,
        capability: AbstractCapability[Any] | None,
        fallback: bool,
    ) -> RequestedCompaction:
        """The request a `request_compaction(capability=..., fallback=...)` call makes, checking the two go together."""
        if capability is None:
            if fallback:
                raise UserError(
                    '`fallback=True` only applies to a compaction request scoped to a `capability`: '
                    'without one, every capability can serve it already.'
                )
            return cls(reason=reason, focus=focus)
        return cls(reason=reason, focus=focus, capabilities=(capability,), fallback=fallback)


class _StoredRequest(TypedDict):
    reason: _messages.CompactionReason
    focus: NotRequired[str | None]


class _StoredRequests(TypedDict, total=False):
    """How `CompactionRequests` is stored with the run's state."""

    requested: _StoredRequest | None
    warned_unserved: bool
    warned_unserved_capabilities: bool


_COMPACTION_REASON_PRIORITY: tuple[str, ...] = (
    'manual',
    'model_requested',
    'context_overflow',
    'model_switch',
    'threshold',
    'cache_expiry',
)
"""The built-in reasons, most important first. A reason of your own ranks after all of them."""


def _reason_rank(reason: _messages.CompactionReason) -> int:
    try:
        return _COMPACTION_REASON_PRIORITY.index(reason)
    except ValueError:
        return len(_COMPACTION_REASON_PRIORITY)


def _merge(pending: RequestedCompaction | None, requested: RequestedCompaction) -> RequestedCompaction:
    """The request left pending when `requested` is made while `pending` is, as `CompactionRequests.request` says."""
    if pending is None:
        return requested
    reason = requested.reason if _reason_rank(requested.reason) < _reason_rank(pending.reason) else pending.reason
    focuses = [focus for focus in (pending.focus, requested.focus) if focus]
    focus = '\n\n'.join(dict.fromkeys(focuses)) or None
    if pending.capabilities is None or requested.capabilities is None:
        return RequestedCompaction(reason=reason, focus=focus)
    capabilities = (
        *pending.capabilities,
        *(new for new in requested.capabilities if not any(new is old for old in pending.capabilities)),
    )
    fallback = pending.fallback or requested.fallback
    return RequestedCompaction(reason=reason, focus=focus, capabilities=capabilities, fallback=fallback)


@dataclasses.dataclass
class CompactionRequests:
    """A run's pending compaction request, shared by reference by every `RunContext` of the run."""

    warned_unserved: bool = False
    """Whether the run already warned that a request was dropped because no capability compacts."""
    warned_unserved_capabilities: bool = False
    """Whether the run already warned that a request for capabilities was dropped because none of them is the run's.

    A flag of its own, so that warning doesn't silence the one above, about a run where nothing can compact.
    """
    _pending: RequestedCompaction | None = dataclasses.field(default=None, init=False)
    """The pending request, without what `_unmerged` says is still to be merged into it. Read `requested`."""
    _in_call_order: list[tuple[tuple[int, int], RequestedCompaction]] = dataclasses.field(
        default_factory=list[tuple[tuple[int, int], RequestedCompaction]], init=False, repr=False, compare=False
    )
    """The requests `request_in_call_order` was given, with each tool call's run step and position."""
    _before_call_order: RequestedCompaction | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )
    """The request that was pending when the first of `_in_call_order` was made."""
    _merged_in_call_order: RequestedCompaction | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )
    """What `_in_call_order` last merged into, to tell whether anything has changed the pending request since."""
    _unmerged: bool = dataclasses.field(default=False, init=False, repr=False, compare=False)
    """Whether `_in_call_order` has requests that `_pending` doesn't yet hold."""

    deferred: dict[str, str | None] = dataclasses.field(
        default_factory=dict[str, str | None], init=False, repr=False, compare=False
    )
    """The focus of each tool call whose accepted request a durable unit left to the run, by the call's ID."""

    def defer(self, tool_call_id: str, focus: str | None) -> None:
        """Leave the compaction request of the call to the run's code."""
        self.deferred[tool_call_id] = focus

    def reject_nested(self) -> None:
        """Do nothing here. Inside a durable unit, raise for a request from a call nested under the ID of the unit's call."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: type[Any], handler: GetCoreSchemaHandler) -> CoreSchema:
        # Stored with the run's state in the shape it always had: the reason and focus of a request for any capability.
        stored = handler.generate_schema(_StoredRequests)
        return core_schema.union_schema(
            [
                core_schema.is_instance_schema(cls),
                core_schema.no_info_after_validator_function(cls._from_stored, stored),
            ],
            serialization=core_schema.plain_serializer_function_ser_schema(cls._to_stored, return_schema=stored),
        )

    @classmethod
    def _from_stored(cls, stored: _StoredRequests) -> CompactionRequests:
        requested = stored.get('requested')
        requests = cls(
            warned_unserved=stored.get('warned_unserved', False),
            warned_unserved_capabilities=stored.get('warned_unserved_capabilities', False),
        )
        if requested is not None:
            requests.request(RequestedCompaction(reason=requested['reason'], focus=requested.get('focus')))
        return requests

    def _to_stored(self) -> _StoredRequests:
        """The state to store, without a pending request scoped to capabilities.

        A scoped request is left out: its capabilities are live objects, and stored for any capability, a
        capability it was kept from could serve it. The trigger that made it, like a threshold, asks again before
        the restored run's next model request.
        """
        requested = self.requested
        stored_request = (
            None
            if requested is None or requested.capabilities is not None
            else _StoredRequest(reason=requested.reason, focus=requested.focus)
        )
        return _StoredRequests(
            requested=stored_request,
            warned_unserved=self.warned_unserved,
            warned_unserved_capabilities=self.warned_unserved_capabilities,
        )

    @property
    def requested(self) -> RequestedCompaction | None:
        """The pending request, if any."""
        if self._unmerged:
            merged = self._before_call_order
            for _, ordered in sorted(self._in_call_order, key=lambda item: item[0]):
                merged = _merge(merged, ordered)
            self._pending = self._merged_in_call_order = merged
            self._unmerged = False
        return self._pending

    def request(self, requested: RequestedCompaction) -> None:
        """Make `requested` pending, merged into the request already pending, if any.

        The merged request has the more important reason, by `_COMPACTION_REASON_PRIORITY`, and the earlier one's on
        a tie. It keeps every focus: both, the earlier one first and separated by a blank line, when they differ.
        Any capability may serve it when either may be served by any; otherwise the capabilities of both may, and the
        other capabilities after them when either allowed a fallback.
        """
        self._pending = _merge(self.requested, requested)

    def request_in_call_order(self, requested: RequestedCompaction, call_order: tuple[int, int]) -> None:
        """Make `requested` pending, merged in the order of the tool calls that made the requests.

        For requests from durable units, which parallel tool calls can finish in any order, and in a different one
        when the run is replayed. They're merged when the pending request is next read, so that a response with
        many calls merges them once rather than after each one.
        """
        if not self._unmerged and (self._pending is None or self._pending is not self._merged_in_call_order):
            self._before_call_order = self._pending
            self._in_call_order = []
        self._in_call_order.append((call_order, requested))
        self._unmerged = True

    def settle(self, requested: RequestedCompaction) -> None:
        """Drop `requested` once it's been acted on, unless a later request was merged into it in the meantime."""
        if self.requested is requested:
            self._pending = None

    def drop_unserved(self, requested: RequestedCompaction) -> None:
        """Drop `requested`, which no capability of the run can serve, warning the first time in the run."""
        self.settle(requested)
        if requested.capabilities is not None:
            if self.warned_unserved_capabilities:
                return
            self.warned_unserved_capabilities = True
            names = ', '.join(dict.fromkeys(type(capability).__name__ for capability in requested.capabilities))
            warnings.warn(
                f'Compaction was requested (reason {requested.reason!r}) for {names} only, but no capability of '
                "this run is or holds it right now: it isn't one of the run's capabilities, or isn't loaded yet. "
                'The request was dropped and the history is unchanged. Pass the capability object the agent was '
                'given as `capability`, or `fallback=True` to let the other capabilities compact.',
                UserWarning,
            )
            return
        if self.warned_unserved:
            return
        self.warned_unserved = True
        warnings.warn(
            f'Compaction was requested (reason {requested.reason!r}), but no capability of this run can compact '
            "right now: none has a `compact_history` hook, or the one that does isn't loaded yet. The request was "
            'dropped and the history is unchanged. Add `NativeCompaction` or a summarizing compaction capability to '
            'compact.',
            UserWarning,
        )


@dataclasses.dataclass
class CompactionOnlyRun:
    """A pending `compaction_only_run`, which records whether an agent run took it on."""

    claimed: bool = False
    """Whether an agent run started in the context claimed it, and so ended after its compaction step."""


_compaction_only: ContextVar[CompactionOnlyRun | None] = ContextVar('pydantic_ai.compaction_only_run', default=None)
"""The pending `compaction_only_run` for the next agent run started in this context, if any."""


@contextmanager
def compaction_only_run() -> Generator[CompactionOnlyRun]:
    """Make the next agent run started in this context end after its compaction step.

    A context variable rather than a run method argument, so it reaches the run through every agent wrapper's run
    methods, like a durable agent's, unchanged. The yielded holder says whether a run claimed it: one whose `run()`
    never reached an `Agent` run didn't, and ran however it runs.
    """
    pending = CompactionOnlyRun()
    token = _compaction_only.set(pending)
    try:
        yield pending
    finally:
        _compaction_only.reset(token)


@contextmanager
def claim_compaction_only_run() -> Generator[bool]:
    """Claim the pending `compaction_only_run` for the run started in this context, until that run ends.

    A run started inside that run isn't one too. The flag is restored when the run ends, rather than consumed, so
    an engine that retries the code that started the run in the same context, like a Prefect flow retry, starts a
    compaction-only run again.
    """
    if (pending := _compaction_only.get()) is None:
        yield False
        return
    pending.claimed = True
    token = _compaction_only.set(None)
    try:
        yield True
    finally:
        _compaction_only.reset(token)
