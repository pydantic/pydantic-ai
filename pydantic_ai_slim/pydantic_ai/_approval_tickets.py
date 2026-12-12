"""Approval tickets: signed proof that the server asked for an approval, which a client holding the history sends back with its answer.

A UI adapter with a `history_signer` mints a ticket for each call in a run's `DeferredToolRequests.approvals`,
and checks the ticket that comes back with each approval or denial before any tool runs. See `UIAdapter.history_signer`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, ValidationError

from . import _utils
from ._deferred import DeferredToolResults, ToolApproved, ToolDenied
from .exceptions import UserError
from .history_signing import HistorySigner
from .messages import ToolCallPart

EXPIRED_APPROVAL_MESSAGE = 'This approval expired; ask again.'
"""The denial an approval whose ticket expired is answered with."""

EXPIRY_ANSWERER = 'system:expiry'
"""Who answered an approval whose ticket expired, as recorded in `DeferredToolResults.answered_by`."""


def canonical_json(value: Any) -> bytes:
    """`value` as JSON with sorted keys, no whitespace and UTF-8 text, so equal values give equal bytes.

    A float with an integral value is written as an integer, as a JavaScript client sends it back.
    """
    return json.dumps(_canonical(value), sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def _canonical(value: Any) -> Any:
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if _utils.is_str_dict(value):
        return {key: _canonical(item) for key, item in value.items()}
    if _utils.is_list(value):
        return [_canonical(item) for item in value]
    return value


def args_digest(call: ToolCallPart) -> str:
    """The SHA-256 of a tool call's arguments, as canonical JSON, in hex.

    Arguments that aren't valid JSON digest as the `{'INVALID_JSON': ...}` that
    [`args_as_dict`][pydantic_ai.messages.ToolCallPart.args_as_dict] maps them to.
    """
    return hashlib.sha256(b'pai-args\x01' + canonical_json(call.args_as_dict())).hexdigest()


def conversation_digest(conversation_id: str | None) -> str | None:
    """The SHA-256 of a conversation ID, in hex, or `None` for none.

    A ticket carries this rather than the ID, which the client picks: each approval a run asks for has its own ticket,
    so a long ID would be sent back once per approval.
    """
    if conversation_id is None:
        return None
    return hashlib.sha256(b'pai-conversation\x01' + conversation_id.encode()).hexdigest()


class ApprovalTicket(BaseModel):
    """The payload of an approval ticket: what the server asked to have approved, in which conversation, and until when."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    v: Literal[1] = 1
    typ: Literal['ticket'] = 'ticket'
    tool_call_id: str
    tool_name: str
    args_digest: str
    run_id: str
    conversation_digest: str | None
    iat: int
    """When the ticket was issued, in seconds since the epoch."""
    exp: int | None
    """When the ticket expires, in seconds since the epoch, or `None` if it doesn't."""


def _bound(value: str | None) -> bytes:
    """`value` as a length-prefixed field of a signature context, or a marker for none."""
    if value is None:
        return b'\x00'
    encoded = value.encode()
    return b'\x01' + len(encoded).to_bytes(4, 'big') + encoded


class IssuedTicket(NamedTuple):
    """A minted approval ticket, ready to send to the client."""

    token: str
    expires_at: datetime | None


@dataclass(frozen=True)
class ApprovalTickets:
    """Mints and checks the approval tickets of one UI adapter run."""

    signer: HistorySigner
    scope: str | None
    """The authenticated user or tenant the tickets are for: `UIAdapter.conversation_scope`."""
    ttl: timedelta | None
    audience: str | None = None
    """The agent the tickets are for, by the `name` its developer gave it: a ticket from another agent sharing the signer's key isn't valid here."""

    @property
    def _context(self) -> bytes:
        """What the signature covers besides the payload: the ticket domain, the scope and the audience, which the token doesn't carry.

        Binding them through the signature keys them to the signer's own key, as `HMAC(key, scope)` would,
        so the client neither learns them nor can test a guess against the token.
        """
        return b'pai-ticket\x00' + _bound(self.scope) + _bound(self.audience)

    def mint(self, call: ToolCallPart, *, run_id: str, conversation_id: str | None) -> IssuedTicket:
        """Mint the ticket for a call in a run's `DeferredToolRequests.approvals`."""
        issued_at = _utils.now_utc().replace(microsecond=0)
        expires_at = issued_at + self.ttl if self.ttl is not None else None
        ticket = ApprovalTicket(
            tool_call_id=call.tool_call_id,
            tool_name=call.tool_name,
            args_digest=args_digest(call),
            run_id=run_id,
            conversation_digest=conversation_digest(conversation_id),
            iat=int(issued_at.timestamp()),
            exp=int(expires_at.timestamp()) if expires_at is not None else None,
        )
        return IssuedTicket(self.signer.sign(canonical_json(ticket.model_dump()), context=self._context), expires_at)

    def read(self, token: str) -> ApprovalTicket | None:
        """The ticket `token` holds, or `None` if it isn't one this signer issued for this scope."""
        if (payload := self.signer.verify(token, context=self._context)) is None:
            return None
        try:
            return ApprovalTicket.model_validate_json(payload)
        except ValidationError:
            return None

    def redeem(
        self,
        results: DeferredToolResults,
        tokens: Mapping[str, str],
        *,
        calls: Mapping[str, ToolCallPart],
        conversation_id: str | None,
    ) -> DeferredToolResults:
        """Check the ticket of each approval or denial in `results`, and record who answered it.

        Raises a `UserError`, which rejects the request, for an answer without a ticket, with one this
        signer didn't issue for this scope, or with one issued for another call, another conversation or
        other arguments, or for another audience (agent). `ToolApproved.override_args` that differ from the arguments
        the ticket covers are not supported and raise too: the ticket covers what the model asked for, so the call is
        approved or denied as proposed.

        An answer whose ticket expired is replaced by a denial, so the model can ask again. The others record
        the scope in `DeferredToolResults.answered_by`.

        Args:
            results: The deferred tool results the client sent.
            tokens: The ticket the client sent with each answer, by tool call ID.
            calls: The tool calls in the history the client sent, by tool call ID.
            conversation_id: The conversation the request is for.
        """
        approvals = dict(results.approvals)
        answered_by = dict(results.answered_by)
        now = _utils.now_utc().timestamp()
        for tool_call_id, approval in results.approvals.items():
            ticket = self._checked_ticket(tool_call_id, tokens.get(tool_call_id), calls, conversation_id)
            _reject_edited_args(tool_call_id, approval, calls[tool_call_id])
            answerer = self.scope
            if ticket.exp is not None and now >= ticket.exp:
                approvals[tool_call_id] = ToolDenied(EXPIRED_APPROVAL_MESSAGE)
                answerer = EXPIRY_ANSWERER
            if answerer is not None:
                answered_by[tool_call_id] = answerer
        return replace(results, approvals=approvals, answered_by=answered_by)

    def _checked_ticket(
        self,
        tool_call_id: str,
        token: str | None,
        calls: Mapping[str, ToolCallPart],
        conversation_id: str | None,
    ) -> ApprovalTicket:
        """The ticket an answer to `tool_call_id` carries, checked against the call it answers.

        Expiry is left to the caller, as an expired ticket denies rather than rejects.
        """
        if token is None:
            raise UserError(
                f'The answer to tool call {tool_call_id!r} carries no approval ticket. An approval or denial is only '
                f'accepted with the ticket the server sent when it asked for it.'
            )
        ticket = self.read(token)
        if ticket is None or ticket.tool_call_id != tool_call_id:
            raise UserError(
                f'The approval ticket for tool call {tool_call_id!r} is not valid: this server did not issue it for '
                f'this call and user.'
            )
        if ticket.conversation_digest != conversation_digest(conversation_id):
            raise UserError(f'The approval ticket for tool call {tool_call_id!r} was issued for another conversation.')
        call = calls.get(tool_call_id)
        if call is None or call.tool_name != ticket.tool_name or args_digest(call) != ticket.args_digest:
            raise UserError(
                f'Tool call {tool_call_id!r} in the history is not the call its approval ticket was issued for.'
            )
        return ticket


def _reject_edited_args(tool_call_id: str, approval: Any, call: ToolCallPart) -> None:
    """Raise for an approval that replaces the arguments the ticket covers."""
    if isinstance(approval, ToolApproved) and approval.override_args is not None:
        if canonical_json(approval.override_args) != canonical_json(call.args_as_dict()):
            raise UserError(
                f'Editing the arguments of tool call {tool_call_id!r} is not supported with approval tickets: the '
                f'ticket covers the arguments the model proposed, so approve or deny the call as proposed.'
            )
