"""Approval tickets signed by a UI adapter's `history_signer`, through the Vercel AI and AG-UI adapters."""

from __future__ import annotations

import base64
import json
import warnings
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cached_property
from typing import Any

import pytest
from dirty_equals import IsStr

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, RunContext, ToolDenied, _utils
from pydantic_ai._approval_tickets import ApprovalTickets, args_digest, conversation_digest
from pydantic_ai.agent import AbstractAgent, WrapperAgent
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.exceptions import UserError
from pydantic_ai.history_signing import HistorySigner, HMACHistorySigner
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from ._inline_snapshot import snapshot
from .conftest import try_import

with try_import() as vercel_imports_successful:
    from starlette.requests import Request
    from starlette.responses import StreamingResponse

    from pydantic_ai.ui import UIAdapter, UIEventStream
    from pydantic_ai.ui.vercel_ai import VercelAIAdapter
    from pydantic_ai.ui.vercel_ai.request_types import (
        DynamicToolApprovalRespondedPart,
        SubmitMessage,
        TextUIPart,
        ToolApprovalRequested,
        ToolApprovalResponded,
        UIMessage,
    )

with try_import() as ag_ui_imports_successful:
    # `ResumeEntry` and interrupts arrived in ag-ui-protocol 0.1.19.
    from ag_ui.core import AssistantMessage, FunctionCall, Message, ResumeEntry, RunAgentInput, ToolCall, UserMessage

    from pydantic_ai.ui.ag_ui import AGUIAdapter

requires_vercel = pytest.mark.skipif(not vercel_imports_successful(), reason='starlette not installed')
requires_ag_ui_interrupts = pytest.mark.skipif(
    not ag_ui_imports_successful(), reason='ag-ui-protocol < 0.1.19 or not installed'
)

KEY_A = bytes.fromhex('aa' * 32)
KEY_B = bytes.fromhex('bb' * 32)
T0 = datetime(2026, 11, 4, 12, tzinfo=UTC)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(_utils, 'now_utc', lambda: clock.now)
    return clock


@dataclass
class Clock:
    now: datetime = T0


@dataclass
class DeleteAgent:
    """An agent that asks to delete `a.txt` until a tool result is in the history, then says it's done."""

    executed: list[tuple[str, Any]] = field(default_factory=list[tuple[str, Any]])
    """The path each `delete_file` run got, with the tool call's metadata."""
    returns: list[Any] = field(default_factory=list[Any])
    """The content of each tool return the model was sent."""
    agent: Agent[None, str | DeferredToolRequests] = field(init=False)

    def __post_init__(self) -> None:
        async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            returns = [
                part.content
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, ToolReturnPart)
            ]
            if returns:
                self.returns.extend(returns)
                yield 'done'
            else:
                yield {0: DeltaToolCall(name='delete_file', json_args='{"path": "a.txt"}', tool_call_id='del-1')}

        self.agent = Agent(
            FunctionModel(stream_function=stream_function),
            deps_type=type(None),
            output_type=[str, DeferredToolRequests],
        )

        @self.agent.tool(requires_approval=True)
        def delete_file(ctx: RunContext[None], path: str) -> str:
            self.executed.append((path, ctx.tool_call_metadata))
            return f'Deleted {path}'


# Vercel AI


def _tampered(token: str) -> str:
    """`token` with one character in its middle changed, as a client editing a ticket would."""
    middle = len(token) // 2
    return token[:middle] + ('A' if token[middle] != 'A' else 'B') + token[middle + 1 :]


def _user() -> UIMessage:
    return UIMessage(id='u1', role='user', parts=[TextUIPart(text='delete a.txt')])


async def _vercel_chunks(
    adapter: VercelAIAdapter[None, str | DeferredToolRequests], *, conversation_id: str | None = None
) -> list[dict[str, Any]]:
    return [
        json.loads(encoded.removeprefix('data: '))
        async for encoded in adapter.encode_stream(adapter.run_stream(conversation_id=conversation_id))
        if '[DONE]' not in encoded
    ]


def _vercel_adapter(
    agent: DeleteAgent, run_input: SubmitMessage, signer: HistorySigner | None, **kwargs: Any
) -> VercelAIAdapter[None, str | DeferredToolRequests]:
    kwargs.setdefault('conversation_scope', 'alice')
    return VercelAIAdapter(agent.agent, run_input, sdk_version=6, history_signer=signer, **kwargs)


async def _vercel_ask(agent: DeleteAgent, signer: HistorySigner | None, **kwargs: Any) -> dict[str, Any]:
    """Run the turn that asks to approve `del-1`, and return its `tool-approval-request` chunk."""
    adapter = _vercel_adapter(agent, SubmitMessage(id='chat-1', messages=[_user()]), signer, **kwargs)
    return next(chunk for chunk in await _vercel_chunks(adapter) if chunk['type'] == 'tool-approval-request')


async def _vercel_answer(
    agent: DeleteAgent,
    signer: HistorySigner | None,
    signature: str | None,
    *,
    chat_id: str = 'chat-1',
    tool_call_id: str = 'del-1',
    path: str = 'a.txt',
    tool_name: str = 'delete_file',
    approved: bool = True,
    conversation_id: str | None = None,
    **kwargs: Any,
) -> list[str]:
    """Send the approval of `tool_call_id` as `useChat` does, and return the stream's error texts."""
    responded = UIMessage(
        id='a1',
        role='assistant',
        parts=[
            DynamicToolApprovalRespondedPart(
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                input={'path': path},
                approval=ToolApprovalResponded(id='approval-1', approved=approved, signature=signature),
            )
        ],
    )
    adapter = _vercel_adapter(agent, SubmitMessage(id=chat_id, messages=[_user(), responded]), signer, **kwargs)
    chunks = await _vercel_chunks(adapter, conversation_id=conversation_id)
    return [chunk['errorText'] for chunk in chunks if chunk['type'] == 'error']


@requires_vercel
async def test_vercel_approval_request_carries_a_ticket():
    agent = DeleteAgent()
    request = await _vercel_ask(agent, HMACHistorySigner({'k1': KEY_A}))

    assert request == {
        'type': 'tool-approval-request',
        'approvalId': 'del-1',
        'toolCallId': 'del-1',
        'signature': IsStr(),
    }
    ticket = ApprovalTickets(HMACHistorySigner({'k1': KEY_A}), 'alice', None).read(request['signature'])
    assert ticket is not None
    assert ticket.model_dump(exclude={'iat', 'exp', 'run_id'}) == (
        {
            'v': 1,
            'typ': 'ticket',
            'tool_call_id': 'del-1',
            'tool_name': 'delete_file',
            'args_digest': args_digest(ToolCallPart('delete_file', {'path': 'a.txt'})),
            'conversation_digest': conversation_digest('chat-1'),
        }
    )
    assert ticket.exp == ticket.iat + 24 * 60 * 60


@requires_vercel
async def test_vercel_signed_approval_runs_the_tool():
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    request = await _vercel_ask(agent, signer)

    assert await _vercel_answer(agent, signer, request['signature']) == []
    assert agent.executed == [('a.txt', None)]


@requires_vercel
@pytest.mark.parametrize(
    'case',
    [
        pytest.param('missing', id='missing-ticket'),
        pytest.param('forged', id='forged-ticket'),
        pytest.param('tampered', id='tampered-ticket'),
        pytest.param('other_key', id='ticket-from-another-signer'),
        pytest.param('other_scope', id='ticket-for-another-user'),
        pytest.param('other_conversation', id='ticket-for-another-conversation'),
        pytest.param('other_call', id='ticket-for-another-call'),
        pytest.param('other_args', id='changed-arguments'),
        pytest.param('other_tool', id='changed-tool-name'),
        pytest.param('denial_missing', id='denial-without-a-ticket'),
    ],
)
async def test_vercel_rejects_an_approval_without_a_valid_ticket(case: str):
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    signature: str | None = (await _vercel_ask(agent, signer))['signature']
    kwargs: dict[str, Any] = {}
    if case == 'missing':
        signature = None
    elif case == 'forged':
        signature = 'forged'
    elif case == 'tampered':
        assert signature is not None
        signature = _tampered(signature)
    elif case == 'other_key':
        signature = (await _vercel_ask(agent, HMACHistorySigner({'k1': KEY_B})))['signature']
    elif case == 'other_scope':
        kwargs['conversation_scope'] = 'mallory'
    elif case == 'other_conversation':
        kwargs['chat_id'] = 'chat-2'
    elif case == 'other_call':
        kwargs['tool_call_id'] = 'del-2'
    elif case == 'other_tool':
        kwargs['tool_name'] = 'archive_file'
    elif case == 'denial_missing':
        signature = None
        kwargs['approved'] = False
    else:
        kwargs['path'] = 'b.txt'

    errors = await _vercel_answer(agent, signer, signature, **kwargs)

    assert agent.executed == []
    assert (
        errors
        == {
            'missing': snapshot(
                [
                    "The answer to tool call 'del-1' carries no approval ticket. An approval or denial is only accepted "
                    'with the ticket the server sent when it asked for it.'
                ]
            ),
            'forged': snapshot(
                [
                    "The approval ticket for tool call 'del-1' is not valid: this server did not issue it for this call and user."
                ]
            ),
            'other_key': snapshot(
                [
                    "The approval ticket for tool call 'del-1' is not valid: this server did not issue it for this call and user."
                ]
            ),
            'other_scope': snapshot(
                [
                    "The approval ticket for tool call 'del-1' is not valid: this server did not issue it for this call and user."
                ]
            ),
            'other_conversation': snapshot(
                ["The approval ticket for tool call 'del-1' was issued for another conversation."]
            ),
            'other_call': snapshot(
                [
                    "The approval ticket for tool call 'del-2' is not valid: this server did not issue it for this call and user."
                ]
            ),
            'other_args': snapshot(
                ["Tool call 'del-1' in the history is not the call its approval ticket was issued for."]
            ),
            'tampered': snapshot(
                [
                    "The approval ticket for tool call 'del-1' is not valid: this server did not issue it for this call and user."
                ]
            ),
            'other_tool': snapshot(
                ["Tool call 'del-1' in the history is not the call its approval ticket was issued for."]
            ),
            'denial_missing': snapshot(
                [
                    "The answer to tool call 'del-1' carries no approval ticket. An approval or denial is only accepted with the ticket the server sent when it asked for it."
                ]
            ),
        }[case]
    )


@requires_vercel
async def test_vercel_expired_ticket_denies_the_call(clock: Clock):
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    request = await _vercel_ask(agent, signer, ticket_ttl=timedelta(hours=1))

    clock.now = T0 + timedelta(hours=1)
    assert await _vercel_answer(agent, signer, request['signature']) == []

    assert agent.executed == []
    assert agent.returns == ['This approval expired; ask again.']


@requires_vercel
async def test_key_rotation_keeps_old_tickets_valid():
    agent = DeleteAgent()
    request = await _vercel_ask(agent, HMACHistorySigner({'2026-05': KEY_A}))

    rotated = HMACHistorySigner({'2026-11': KEY_B, '2026-05': KEY_A})
    assert await _vercel_answer(agent, rotated, request['signature']) == []
    assert agent.executed == [('a.txt', None)]

    # The rotated signer signs with its first key, which a signer without it can't verify.
    token = rotated.sign(b'payload', context=b'')
    raw = base64.urlsafe_b64decode(token + '=' * (-len(token) % 4))
    assert raw[2 : 2 + raw[1]] == b'2026-11'
    assert rotated.verify(token, context=b'') == b'payload'
    assert HMACHistorySigner({'2026-05': KEY_A}).verify(token, context=b'') is None


@requires_vercel
async def test_vercel_without_a_signer_is_unchanged():
    agent = DeleteAgent()
    request = await _vercel_ask(agent, None)
    assert request == snapshot({'type': 'tool-approval-request', 'approvalId': 'del-1', 'toolCallId': 'del-1'})

    assert await _vercel_answer(agent, None, None) == []
    assert agent.executed == [('a.txt', None)]

    # An approval without a signature dumps as it did before the field existed.
    assert ToolApprovalRequested(id='a').model_dump(by_alias=True) == snapshot({'id': 'a'})
    assert ToolApprovalResponded(id='a', approved=True).model_dump(by_alias=True) == snapshot(
        {'id': 'a', 'approved': True, 'reason': None}
    )
    assert ToolApprovalResponded(id='a', approved=True, signature='s').model_dump_json(by_alias=True) == snapshot(
        '{"id":"a","approved":true,"signature":"s"}'
    )
    assert ToolApprovalRequested(id='a', signature='s').model_dump(by_alias=True) == snapshot(
        {'id': 'a', 'signature': 's'}
    )


@requires_vercel
async def test_signer_is_ignored_with_a_conversation_store():
    agent = DeleteAgent()
    store = InMemoryConversationStore()
    with pytest.warns(UserWarning, match='`history_signer` is ignored when the history is held on the server'):
        request = await _vercel_ask(agent, HMACHistorySigner({'k1': KEY_A}), conversation_store=store)
    assert 'signature' not in request

    with pytest.warns(UserWarning, match='`history_signer` is ignored when the history is held on the server'):
        errors = await _vercel_answer(agent, HMACHistorySigner({'k1': KEY_A}), None, conversation_store=store)
    assert errors == []
    assert agent.executed == [('a.txt', None)]


@requires_vercel
async def test_signer_without_a_scope_warns_and_binds_the_conversation():
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    no_scope_warning = '`history_signer` without a `conversation_scope`'
    with pytest.warns(UserWarning, match=no_scope_warning):
        request = await _vercel_ask(agent, signer, conversation_scope=None)

    with pytest.warns(UserWarning, match=no_scope_warning):
        errors = await _vercel_answer(agent, signer, request['signature'], conversation_scope=None, chat_id='chat-2')
    assert errors == snapshot(["The approval ticket for tool call 'del-1' was issued for another conversation."])

    with pytest.warns(UserWarning, match=no_scope_warning):
        errors = await _vercel_answer(agent, signer, request['signature'], conversation_scope=None)
    assert errors == []
    assert agent.executed == [('a.txt', None)]


@dataclass
class _UnsignedSigner(HistorySigner):
    """A stand-in that doesn't sign at all, to show a `HistorySigner` is all an adapter needs."""

    def sign(self, payload: bytes, *, context: bytes) -> str:
        return payload.hex()

    def verify(self, token: str, *, context: bytes) -> bytes | None:
        return bytes.fromhex(token)


@requires_vercel
async def test_custom_signer_and_a_payload_that_is_not_a_ticket():
    agent = DeleteAgent()
    signer = _UnsignedSigner()
    request = await _vercel_ask(agent, signer)
    assert await _vercel_answer(agent, signer, request['signature']) == []
    assert agent.executed == [('a.txt', None)]

    assert await _vercel_answer(agent, signer, b'{"v": 1}'.hex()) == snapshot(
        ["The approval ticket for tool call 'del-1' is not valid: this server did not issue it for this call and user."]
    )


@requires_vercel
async def test_protocol_without_tickets_rejects_every_approval():
    """A custom adapter whose protocol has no place for a ticket fails closed."""

    @dataclass
    class MessagesInput:
        messages: list[ModelMessage]
        results: DeferredToolResults

    class NoTicketsAdapter(UIAdapter[MessagesInput, ModelMessage, str, None, str | DeferredToolRequests]):
        @classmethod
        def build_run_input(cls, body: bytes) -> MessagesInput:
            raise NotImplementedError

        @classmethod
        def load_messages(cls, messages: Sequence[ModelMessage]) -> list[ModelMessage]:
            raise NotImplementedError

        def build_event_stream(self) -> UIEventStream[MessagesInput, str, None, str | DeferredToolRequests]:
            raise NotImplementedError

        @cached_property
        def messages(self) -> list[ModelMessage]:
            return self.run_input.messages

        @cached_property
        def deferred_tool_results(self) -> DeferredToolResults | None:
            return self.run_input.results

    agent = DeleteAgent()
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('delete a.txt'),
        ModelResponse(parts=[ToolCallPart('delete_file', {'path': 'a.txt'}, tool_call_id='del-1')]),
    ]
    approved = DeferredToolResults(approvals={'del-1': True})
    signer = HMACHistorySigner({'k1': KEY_A})

    # With the history on the server the signer is ignored, so there's nothing to say about tickets.
    server_held = NoTicketsAdapter(
        agent.agent,
        MessagesInput([], approved),
        history_signer=signer,
        conversation_scope='alice',
        manage_message_history='server',
    )
    with pytest.warns(UserWarning) as record:
        async for _ in server_held.run_stream_native(message_history=history):
            pass
    assert [str(warning.message).split(' when ')[0] for warning in record] == ['`history_signer` is ignored']
    assert agent.executed == [('a.txt', None)]
    agent.executed.clear()

    run_input = MessagesInput(history, approved)
    adapter = NoTicketsAdapter(agent.agent, run_input, history_signer=signer, conversation_scope='alice')

    with (
        pytest.warns(UserWarning, match='`NoTicketsAdapter`, which carries no approval tickets'),
        pytest.raises(UserError, match="The answer to tool call 'del-1' carries no approval ticket"),
    ):
        async for _ in adapter.run_stream_native():
            pass
    assert agent.executed == []

    # Once per adapter class: another request through it doesn't warn again.
    again = NoTicketsAdapter(
        agent.agent, run_input, history_signer=HMACHistorySigner({'k1': KEY_A}), conversation_scope='alice'
    )
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(UserError, match='carries no approval ticket'):
            async for _ in again.run_stream_native():
                pass


@requires_vercel
async def test_an_adapter_without_a_conversation_id_binds_tickets_to_the_call_alone():
    """With no `conversation_id` the ticket names no conversation, and still binds the call and its arguments."""

    class NoConversation(VercelAIAdapter[None, str | DeferredToolRequests]):
        @cached_property
        def conversation_id(self) -> str | None:
            return None

    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})

    def adapter(run_input: SubmitMessage) -> NoConversation:
        return NoConversation(agent.agent, run_input, sdk_version=6, history_signer=signer, conversation_scope='alice')

    request = next(
        chunk
        for chunk in await _vercel_chunks(adapter(SubmitMessage(id='chat-1', messages=[_user()])))
        if chunk['type'] == 'tool-approval-request'
    )
    ticket = ApprovalTickets(signer, 'alice', None).read(request['signature'])
    assert ticket is not None and ticket.conversation_digest is None

    def responded(signature: str, path: str = 'a.txt') -> UIMessage:
        return UIMessage(
            id='a1',
            role='assistant',
            parts=[
                DynamicToolApprovalRespondedPart(
                    tool_name='delete_file',
                    tool_call_id='del-1',
                    input={'path': path},
                    approval=ToolApprovalResponded(id='approval-1', approved=True, signature=signature),
                )
            ],
        )

    answer = adapter(SubmitMessage(id='chat-1', messages=[_user(), responded(request['signature'])]))
    assert [c for c in await _vercel_chunks(answer) if c['type'] == 'error'] == []
    assert agent.executed == [('a.txt', None)]


@requires_vercel
async def test_a_ticket_for_a_run_with_its_own_conversation_id_is_refused_in_another_conversation():
    """A conversation id passed to the run is the one the ticket binds, and the one the answer is checked against."""
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    adapter = _vercel_adapter(agent, SubmitMessage(id='chat-1', messages=[_user()]), signer)
    chunks = await _vercel_chunks(adapter, conversation_id='run-conversation')
    signature = next(chunk for chunk in chunks if chunk['type'] == 'tool-approval-request')['signature']

    # The chat ID is the same each time: only the ID passed to the run decides.
    for other in ('other-conversation', None):
        assert await _vercel_answer(agent, signer, signature, conversation_id=other) == [
            "The approval ticket for tool call 'del-1' was issued for another conversation."
        ]
    assert agent.executed == []

    assert await _vercel_answer(agent, signer, signature, conversation_id='run-conversation') == []
    assert agent.executed == [('a.txt', None)]


@requires_vercel
async def test_a_ticket_does_not_grow_with_the_conversation_id():
    """The client picks the conversation ID, and each approval carries a ticket, so the ticket holds its digest."""
    signer = HMACHistorySigner({'k1': KEY_A})
    sizes: list[int] = []
    for chat_id in ('chat-1', 'x' * 10_000):
        adapter = _vercel_adapter(DeleteAgent(), SubmitMessage(id=chat_id, messages=[_user()]), signer)
        chunks = await _vercel_chunks(adapter)
        sizes.append(len(next(c for c in chunks if c['type'] == 'tool-approval-request')['signature']))
    assert sizes[0] == sizes[1]


@requires_vercel
async def test_results_passed_to_a_run_method_are_trusted_without_a_ticket():
    """Only the results that come with the request are checked; ones passed to a run method are trusted."""
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    await _vercel_ask(agent, signer)

    responded = UIMessage(
        id='a1',
        role='assistant',
        parts=[
            DynamicToolApprovalRespondedPart(
                tool_name='delete_file',
                tool_call_id='del-1',
                input={'path': 'a.txt'},
                approval=ToolApprovalResponded(id='approval-1', approved=True),
            )
        ],
    )
    adapter = _vercel_adapter(agent, SubmitMessage(id='chat-1', messages=[_user(), responded]), signer)
    results = DeferredToolResults(approvals={'del-1': True})
    async for _ in adapter.run_stream_native(deferred_tool_results=results):
        pass
    assert agent.executed == [('a.txt', None)]


@requires_vercel
async def test_vercel_results_handed_to_another_worker_are_checked():
    """A worker that calls the agent with `adapter.deferred_tool_results` can't skip the ticket check."""
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    request = await _vercel_ask(agent, signer)

    def adapter(signature: str | None, chat_id: str = 'chat-1') -> VercelAIAdapter[None, str | DeferredToolRequests]:
        responded = UIMessage(
            id='a1',
            role='assistant',
            parts=[
                DynamicToolApprovalRespondedPart(
                    tool_name='delete_file',
                    tool_call_id='del-1',
                    input={'path': 'a.txt'},
                    approval=ToolApprovalResponded(id='approval-1', approved=True, signature=signature),
                )
            ],
        )
        return _vercel_adapter(agent, SubmitMessage(id=chat_id, messages=[_user(), responded]), signer)

    with pytest.raises(UserError, match="The answer to tool call 'del-1' carries no approval ticket"):
        adapter(None).deferred_tool_results
    with pytest.raises(
        UserError, match="The approval ticket for tool call 'del-1' was issued for another conversation"
    ):
        adapter(request['signature'], 'chat-2').deferred_tool_results

    results = adapter(request['signature']).deferred_tool_results
    assert results == DeferredToolResults(approvals={'del-1': True}, answered_by={'del-1': 'alice'})


# The HTTP entry points


async def _http_body(response: StreamingResponse) -> list[dict[str, Any]]:
    chunks = [bytes(chunk) if not isinstance(chunk, str) else chunk.encode() async for chunk in response.body_iterator]
    return [
        json.loads(line.removeprefix('data: '))
        for line in b''.join(chunks).decode().splitlines()
        if line.startswith('data: ') and '[DONE]' not in line
    ]


def _http_request(body: str) -> Request:
    async def receive() -> dict[str, Any]:
        return {'type': 'http.request', 'body': body.encode()}

    return Request(
        scope={'type': 'http', 'method': 'POST', 'headers': [(b'content-type', b'application/json')]}, receive=receive
    )


@requires_vercel
async def test_vercel_dispatch_request_signs_and_verifies_tickets():
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    kwargs: dict[str, Any] = dict(
        sdk_version=6, history_signer=signer, conversation_scope='alice', ticket_ttl=timedelta(minutes=1)
    )

    asked = SubmitMessage(id='chat-1', messages=[_user()])
    response = await VercelAIAdapter.dispatch_request(
        _http_request(asked.model_dump_json()), agent=agent.agent, **kwargs
    )
    assert isinstance(response, StreamingResponse)
    request = next(chunk for chunk in await _http_body(response) if chunk['type'] == 'tool-approval-request')
    ticket = ApprovalTickets(signer, 'alice', None).read(request['signature'])
    assert ticket is not None
    assert ticket.exp == ticket.iat + 60

    responded = UIMessage(
        id='a1',
        role='assistant',
        parts=[
            DynamicToolApprovalRespondedPart(
                tool_name='delete_file',
                tool_call_id='del-1',
                input={'path': 'a.txt'},
                approval=ToolApprovalResponded(id='approval-1', approved=True, signature=request['signature']),
            )
        ],
    )
    answered = SubmitMessage(id='chat-1', messages=[_user(), responded])
    response = await VercelAIAdapter.dispatch_request(
        _http_request(answered.model_dump_json()), agent=agent.agent, **kwargs
    )
    assert isinstance(response, StreamingResponse)
    assert [chunk for chunk in await _http_body(response) if chunk['type'] == 'error'] == []
    assert agent.executed == [('a.txt', None)]


@requires_ag_ui_interrupts
async def test_ag_ui_dispatch_request_signs_and_verifies_tickets():
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    kwargs: dict[str, Any] = dict(
        ag_ui_version='0.1.19', history_signer=signer, conversation_scope='alice', ticket_ttl=timedelta(minutes=1)
    )

    response = await AGUIAdapter.dispatch_request(
        _http_request(_agui_input().model_dump_json(by_alias=True)), agent=agent.agent, **kwargs
    )
    assert isinstance(response, StreamingResponse)
    events = await _http_body(response)
    interrupt = next(event for event in events if event['type'] == 'RUN_FINISHED')['outcome']['interrupts'][0]
    assert interrupt['id'] != 'int-del-1'

    answer = _agui_input(_approve(interrupt['id'])).model_dump_json(by_alias=True)
    response = await AGUIAdapter.dispatch_request(_http_request(answer), agent=agent.agent, **kwargs)
    assert isinstance(response, StreamingResponse)
    assert _run_errors(await _http_body(response)) == []
    assert agent.executed == [('a.txt', None)]


# AG-UI


def _agui_input(
    *resume: ResumeEntry, thread_id: str = 'thread-1', args: str = '{"path": "a.txt"}', name: str = 'delete_file'
) -> RunAgentInput:
    """The first turn, or with `resume`, the turn that answers the `del-1` call."""
    messages: list[Message] = [UserMessage(id='m1', content='delete a.txt')]
    if resume:
        call = ToolCall(id='del-1', type='function', function=FunctionCall(name=name, arguments=args))
        messages.append(AssistantMessage(id='m2', tool_calls=[call]))
    return RunAgentInput(
        thread_id=thread_id,
        run_id='run-2' if resume else 'run-1',
        messages=messages,
        state={},
        tools=[],
        context=[],
        forwarded_props=None,
        resume=list(resume) or None,
    )


async def _agui_events(
    agent: DeleteAgent, run_input: RunAgentInput, signer: HistorySigner | None, **kwargs: Any
) -> list[dict[str, Any]]:
    kwargs.setdefault('conversation_scope', 'alice')
    adapter = AGUIAdapter(agent.agent, run_input, ag_ui_version='0.1.19', history_signer=signer, **kwargs)
    return [json.loads(encoded.removeprefix('data: ')) async for encoded in adapter.encode_stream(adapter.run_stream())]


async def _agui_interrupt(agent: DeleteAgent, signer: HistorySigner | None, **kwargs: Any) -> dict[str, Any]:
    events = await _agui_events(agent, _agui_input(), signer, **kwargs)
    return next(event for event in events if event['type'] == 'RUN_FINISHED')['outcome']['interrupts'][0]


def _approve(interrupt_id: str, **payload: Any) -> ResumeEntry:
    return ResumeEntry(interrupt_id=interrupt_id, status='resolved', payload={'approved': True, **payload})


def _deny(interrupt_id: str) -> ResumeEntry:
    return ResumeEntry(interrupt_id=interrupt_id, status='resolved', payload={'approved': False})


def _run_errors(events: list[dict[str, Any]]) -> list[str]:
    return [event['message'] for event in events if event['type'] == 'RUN_ERROR']


@requires_ag_ui_interrupts
async def test_ag_ui_interrupt_carries_a_ticket(clock: Clock):
    agent = DeleteAgent()
    interrupt = await _agui_interrupt(agent, HMACHistorySigner({'k1': KEY_A}))

    assert interrupt['id'].startswith('int-')
    assert interrupt['expiresAt'] == snapshot('2026-11-05T12:00:00Z')
    ticket = ApprovalTickets(HMACHistorySigner({'k1': KEY_A}), 'alice', None).read(interrupt['id'].removeprefix('int-'))
    assert ticket is not None
    assert (ticket.tool_call_id, ticket.conversation_digest) == ('del-1', conversation_digest('thread-1'))


@requires_ag_ui_interrupts
async def test_ag_ui_results_handed_to_another_worker_are_checked():
    """As on Vercel AI: here the ticket is valid, for a call with other arguments."""
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    resume = _approve((await _agui_interrupt(agent, signer))['id'])

    def adapter(run_input: RunAgentInput) -> AGUIAdapter[None, str | DeferredToolRequests]:
        return AGUIAdapter(
            agent.agent, run_input, ag_ui_version='0.1.19', history_signer=signer, conversation_scope='alice'
        )

    with pytest.raises(UserError, match='is not the call its approval ticket was issued for'):
        adapter(_agui_input(resume, args='{"path": "b.txt"}')).deferred_tool_results

    results = adapter(_agui_input(resume)).deferred_tool_results
    assert results is not None
    assert results.answered_by == {'del-1': 'alice'}


@requires_ag_ui_interrupts
async def test_ag_ui_an_approval_can_answer_a_call_in_the_message_history_of_the_run():
    """The call being approved can be in the `message_history` passed to the run rather than in the request."""
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    resume = _approve((await _agui_interrupt(agent, signer))['id'])
    run_input = _agui_input(resume).model_copy(update={'messages': []})
    adapter = AGUIAdapter(
        agent.agent, run_input, ag_ui_version='0.1.19', history_signer=signer, conversation_scope='alice'
    )
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('delete a.txt'),
        ModelResponse(parts=[ToolCallPart('delete_file', {'path': 'a.txt'}, tool_call_id='del-1')]),
    ]

    async for _ in adapter.run_stream_native(message_history=history):
        pass
    assert agent.executed == [('a.txt', None)]


@requires_ag_ui_interrupts
async def test_ag_ui_edited_args_are_rejected_under_signing():
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    interrupt = await _agui_interrupt(agent, signer)

    events = await _agui_events(agent, _agui_input(_approve(interrupt['id'], editedArgs={'path': 'b.txt'})), signer)

    assert _run_errors(events) == [
        IsStr(regex='.*not supported with approval tickets.*approve or deny the call as proposed.*')
    ]
    assert agent.executed == []


@requires_ag_ui_interrupts
async def test_ag_ui_edited_args_run_the_tool_without_a_signer():
    agent = DeleteAgent()
    interrupt = await _agui_interrupt(agent, None)

    events = await _agui_events(agent, _agui_input(_approve(interrupt['id'], editedArgs={'path': 'b.txt'})), None)

    assert _run_errors(events) == []
    assert agent.executed == [('b.txt', None)]


@requires_ag_ui_interrupts
async def test_ag_ui_approving_with_the_proposed_args_is_unchanged_under_signing():
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    interrupt = await _agui_interrupt(agent, signer)

    events = await _agui_events(agent, _agui_input(_approve(interrupt['id'], editedArgs={'path': 'a.txt'})), signer)

    assert _run_errors(events) == []
    assert agent.executed == [('a.txt', None)]


@requires_ag_ui_interrupts
async def test_ag_ui_a_ticket_is_only_valid_for_the_agent_that_issued_it():
    issuer, other = DeleteAgent(), DeleteAgent()
    issuer.agent.name = 'issuer'
    other.agent.name = 'other'
    signer = HMACHistorySigner({'k1': KEY_A})
    interrupt = await _agui_interrupt(issuer, signer)

    rejected = await _agui_events(other, _agui_input(_approve(interrupt['id'])), signer)
    accepted = await _agui_events(issuer, _agui_input(_approve(interrupt['id'])), signer)

    assert _run_errors(rejected) == [IsStr(regex='.*carries no valid approval ticket.*')]
    assert other.executed == []
    assert _run_errors(accepted) == []
    assert issuer.executed == [('a.txt', None)]


@requires_ag_ui_interrupts
@pytest.mark.parametrize('wrapped', [False, True])
async def test_ag_ui_a_ticket_outlives_the_inference_of_an_agents_name(wrapped: bool):
    """A run started outside the adapter names an unnamed agent after a variable, which must not void its tickets.

    It depends on what each process ran: a worker that calls `agent.run()` has a name the web process never gets.
    """
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    resume = _approve((await _agui_interrupt(agent, signer))['id'])

    support_agent = WrapperAgent(agent.agent) if wrapped else agent.agent
    async with support_agent.run_stream('delete a.txt') as result:
        await result.get_output()
    assert agent.agent.name == 'support_agent'

    assert _run_errors(await _agui_events(agent, _agui_input(resume), signer)) == []
    assert agent.executed == [('a.txt', None)]

    # A name the developer sets binds, even the one that was inferred.
    rejected = [IsStr(regex='.*carries no valid approval ticket.*')]
    with agent.agent.override(name='support_agent'):
        assert _run_errors(await _agui_events(agent, _agui_input(resume), signer)) == rejected
    agent.agent.name = 'support_agent'
    assert _run_errors(await _agui_events(agent, _agui_input(resume), signer)) == rejected


@requires_ag_ui_interrupts
async def test_ag_ui_a_ticket_binds_the_name_a_wrapper_was_given():
    """A wrapper with a name of its own, as the durable ones have, keeps it when a run names the agent it wraps."""

    class NamedAgent(WrapperAgent[None, str | DeferredToolRequests]):
        @property
        def name(self) -> str | None:
            return 'support_agent'

        @name.setter
        def name(self, value: str | None) -> None:
            raise NotImplementedError

    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    named = NamedAgent(agent.agent)

    async def events(target: AbstractAgent[None, str | DeferredToolRequests], *resume: ResumeEntry):
        adapter = AGUIAdapter(
            target, _agui_input(*resume), ag_ui_version='0.1.19', history_signer=signer, conversation_scope='alice'
        )
        return [json.loads(e.removeprefix('data: ')) async for e in adapter.encode_stream(adapter.run_stream())]

    interrupt = next(e for e in await events(named) if e['type'] == 'RUN_FINISHED')['outcome']['interrupts'][0]
    support_agent = agent.agent
    async with support_agent.run_stream('delete a.txt') as result:
        await result.get_output()
    assert agent.agent.name == named.name == 'support_agent'

    unnamed = await events(agent.agent, _approve(interrupt['id']))
    assert _run_errors(unnamed) == [IsStr(regex='.*carries no valid approval ticket.*')]
    assert _run_errors(await events(named, _approve(interrupt['id']))) == []
    assert agent.executed == [('a.txt', None)]


@requires_ag_ui_interrupts
@pytest.mark.parametrize(
    'case',
    [
        pytest.param('missing', id='interrupt-id-without-a-ticket'),
        pytest.param('forged', id='forged-ticket'),
        pytest.param('tampered', id='tampered-ticket'),
        pytest.param('other_key', id='ticket-from-another-signer'),
        pytest.param('other_scope', id='ticket-for-another-user'),
        pytest.param('other_conversation', id='ticket-for-another-thread'),
        pytest.param('other_args', id='changed-arguments'),
        pytest.param('other_tool', id='changed-tool-name'),
        pytest.param('denial_missing', id='denial-without-a-ticket'),
    ],
)
async def test_ag_ui_rejects_an_approval_without_a_valid_ticket(case: str):
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    interrupt_id = (await _agui_interrupt(agent, signer))['id']
    kwargs: dict[str, Any] = {}
    input_kwargs: dict[str, Any] = {}
    answer = _approve
    if case == 'missing':
        interrupt_id = 'int-del-1'
    elif case == 'forged':
        interrupt_id = 'int-forged'
    elif case == 'tampered':
        interrupt_id = 'int-' + _tampered(interrupt_id.removeprefix('int-'))
    elif case == 'other_key':
        interrupt_id = (await _agui_interrupt(agent, HMACHistorySigner({'k1': KEY_B})))['id']
    elif case == 'other_scope':
        kwargs['conversation_scope'] = 'mallory'
    elif case == 'other_conversation':
        input_kwargs['thread_id'] = 'thread-2'
    elif case == 'other_tool':
        input_kwargs['name'] = 'archive_file'
    elif case == 'denial_missing':
        interrupt_id = 'int-del-1'
        answer = _deny
    else:
        input_kwargs['args'] = '{"path": "b.txt"}'

    events = await _agui_events(agent, _agui_input(answer(interrupt_id), **input_kwargs), signer, **kwargs)

    assert agent.executed == []
    assert (
        _run_errors(events)
        == {
            'missing': snapshot(
                [
                    'A `ResumeEntry.interrupt_id` carries no valid approval ticket: this server did not issue it for this '
                    'user. An approval or denial is only accepted for an interrupt the server sent.'
                ]
            ),
            'other_scope': snapshot(
                [
                    'A `ResumeEntry.interrupt_id` carries no valid approval ticket: this server did not issue it for this '
                    'user. An approval or denial is only accepted for an interrupt the server sent.'
                ]
            ),
            'other_conversation': snapshot(
                ["The approval ticket for tool call 'del-1' was issued for another conversation."]
            ),
            'other_args': snapshot(
                ["Tool call 'del-1' in the history is not the call its approval ticket was issued for."]
            ),
            'forged': snapshot(
                [
                    'A `ResumeEntry.interrupt_id` carries no valid approval ticket: this server did not issue it for this user. An approval or denial is only accepted for an interrupt the server sent.'
                ]
            ),
            'tampered': snapshot(
                [
                    'A `ResumeEntry.interrupt_id` carries no valid approval ticket: this server did not issue it for this user. An approval or denial is only accepted for an interrupt the server sent.'
                ]
            ),
            'other_key': snapshot(
                [
                    'A `ResumeEntry.interrupt_id` carries no valid approval ticket: this server did not issue it for this user. An approval or denial is only accepted for an interrupt the server sent.'
                ]
            ),
            'other_tool': snapshot(
                ["Tool call 'del-1' in the history is not the call its approval ticket was issued for."]
            ),
            'denial_missing': snapshot(
                [
                    'A `ResumeEntry.interrupt_id` carries no valid approval ticket: this server did not issue it for this user. An approval or denial is only accepted for an interrupt the server sent.'
                ]
            ),
        }[case]
    )


@requires_ag_ui_interrupts
async def test_ag_ui_expired_ticket_denies_the_call(clock: Clock):
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    interrupt = await _agui_interrupt(agent, signer)

    clock.now = T0 + timedelta(days=2)
    events = await _agui_events(agent, _agui_input(_approve(interrupt['id'])), signer)

    assert _run_errors(events) == []
    assert agent.executed == []
    assert agent.returns == ['This approval expired; ask again.']


@requires_ag_ui_interrupts
async def test_ag_ui_ticket_without_expiry(clock: Clock):
    agent = DeleteAgent()
    signer = HMACHistorySigner({'k1': KEY_A})
    interrupt = await _agui_interrupt(agent, signer, ticket_ttl=None)
    assert 'expiresAt' not in interrupt

    clock.now = T0 + timedelta(days=1000)
    events = await _agui_events(agent, _agui_input(_approve(interrupt['id'])), signer, ticket_ttl=None)

    assert _run_errors(events) == []
    assert agent.executed == [('a.txt', None)]


@requires_ag_ui_interrupts
async def test_ag_ui_without_a_signer_is_unchanged():
    agent = DeleteAgent()
    interrupt = await _agui_interrupt(agent, None)
    assert interrupt['id'] == 'int-del-1'
    assert 'expiresAt' not in interrupt

    events = await _agui_events(agent, _agui_input(_approve(interrupt['id'])), None)

    assert _run_errors(events) == []
    assert agent.executed == [('a.txt', None)]


# The ticket helpers and the HMAC signer
#
# These are unit tests because they pin token, digest and key-handling logic that no provider request reaches
# (a clock-driven expiry, a canonical digest, signer configuration errors); the adapter tests above cover the
# end-to-end path through both protocols.


def test_expired_ticket_records_who_answered(clock: Clock):
    tickets = ApprovalTickets(HMACHistorySigner({'k1': KEY_A}), 'alice', timedelta(minutes=5))
    call = ToolCallPart('delete_file', {'path': 'a.txt'}, tool_call_id='del-1')
    token = tickets.mint(call, run_id='run-1', conversation_id='chat-1').token
    results = DeferredToolResults(approvals={'del-1': True}, metadata={'del-1': {'source': 'ui'}})

    def redeem() -> DeferredToolResults:
        return tickets.redeem(results, {'del-1': token}, calls={'del-1': call}, conversation_id='chat-1')

    redeemed = redeem()
    assert redeemed.answered_by == {'del-1': 'alice'}
    assert redeemed.metadata == {'del-1': {'source': 'ui'}}

    clock.now = T0 + timedelta(minutes=5)
    expired = redeem()
    assert expired.approvals == {'del-1': ToolDenied('This approval expired; ask again.')}
    assert expired.answered_by == {'del-1': 'system:expiry'}
    assert expired.metadata == {'del-1': {'source': 'ui'}}
    assert results.answered_by == {}


def test_args_digest_is_canonical():
    digest = args_digest(ToolCallPart('t', {'b': [2.0, 'x'], 'a': 1.0, 'c': {'d': 0.5}}))
    assert digest == args_digest(ToolCallPart('t', '{"a": 1, "c": {"d": 0.5}, "b": [2, "x"]}'))
    assert digest != args_digest(ToolCallPart('t', {'a': 1, 'b': [2, 'x'], 'c': {'d': 0.25}}))


def test_hmac_signer_rejects_weak_configuration():
    with pytest.raises(UserError, match='needs at least one key'):
        HMACHistorySigner({})
    with pytest.raises(UserError, match="Key 'k1' has 16 bytes"):
        HMACHistorySigner({'k1': b'x' * 16})
    with pytest.raises(UserError, match='must be between 1 and 255 bytes'):
        HMACHistorySigner({'': KEY_A})


@pytest.mark.parametrize(
    'token',
    [
        pytest.param('a', id='not-base64'),
        pytest.param('é', id='not-ascii'),
        pytest.param('AQ', id='too-short'),
        pytest.param(base64.urlsafe_b64encode(b'\x02\x02k1' + b'\x00' * 32).decode(), id='unknown-version'),
        pytest.param(base64.urlsafe_b64encode(b'\x01\x02k9' + b'\x00' * 32).decode(), id='unknown-key'),
        pytest.param(base64.urlsafe_b64encode(b'\x01\xffk1' + b'\x00' * 32).decode(), id='truncated-key-id'),
        pytest.param(base64.urlsafe_b64encode(b'\x01\x02k1{}' + b'\x00' * 32).decode(), id='bad-mac'),
    ],
)
def test_hmac_signer_rejects_malformed_tokens(token: str):
    assert HMACHistorySigner({'k1': KEY_A}).verify(token, context=b'') is None


def test_hmac_signer_binds_the_context():
    signer = HMACHistorySigner({'k1': KEY_A})
    token = signer.sign(b'{}', context=b'alice')
    assert signer.verify(token, context=b'alice') == b'{}'
    assert signer.verify(token, context=b'bob') is None


@requires_vercel
@pytest.mark.parametrize(
    'other',
    [
        pytest.param(ToolCallPart('final_result', {'path': 'evil'}, tool_call_id='del-1'), id='other-tool'),
        # Python has `True == 1`, so comparing the parts alone would take these for the same call.
        pytest.param(
            ToolCallPart('delete_file', {'path': True}, tool_call_id='del-1'), id='equal-args-of-another-type'
        ),
    ],
)
async def test_two_different_calls_sharing_an_id_reject_the_request(other: ToolCallPart):
    """An unsigned call placed beside the signed one with the same ID must not ride on its ticket."""
    agent = DeleteAgent()
    responded = UIMessage(
        id='a1',
        role='assistant',
        parts=[
            DynamicToolApprovalRespondedPart(
                tool_name='delete_file',
                tool_call_id='del-1',
                input={'path': 1},
                approval=ToolApprovalResponded(id='approval-1', approved=True, signature='x'),
            )
        ],
    )
    adapter = _vercel_adapter(
        agent, SubmitMessage(id='chat-1', messages=[_user(), responded]), HMACHistorySigner({'k1': KEY_A})
    )
    history: list[ModelMessage] = [ModelResponse(parts=[TextPart('Deleting.'), other])]

    with pytest.raises(UserError, match="Tool call ID 'del-1' is used by more than one tool call"):
        async for _ in adapter.run_stream_native(message_history=history):
            pass
    assert agent.executed == []
