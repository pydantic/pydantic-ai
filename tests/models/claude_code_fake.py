"""A scripted stand-in for the Claude Code process, speaking its stream-json protocol to the real Claude Agent SDK.

Claude Code's traffic is a subprocess's stdin and stdout, not HTTP, so it can't be recorded as a cassette. This
transport plays the CLI's side of the protocol instead: it answers the SDK's `initialize` control request, acknowledges
history frames sent with `shouldQuery: false`, and answers each queried user message with the next scripted response,
as raw Messages API stream events. For a response that ends in tool calls it does what Claude Code does: for each call
in turn it runs the `PreToolUse` hook the SDK registered, calls the tool on the SDK's in-process MCP server, and
continues the turn with the next response once the tool returns. The event and message shapes follow the frames
Claude Code 2.1.332 produced in live runs.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import stat
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

import anyio
from anyio.streams.memory import MemoryObjectSendStream
from claude_agent_sdk import (
    ClaudeAgentOptions,
    CLIConnectionError,
    CLINotFoundError,
    ProcessError,
    ResultError,
    Transport,
)

from pydantic_ai.models.claude_agent import ClaudeAgentModel
from pydantic_ai.providers.claude_agent import ClaudeAgentProvider


@dataclass
class FakeResponse:
    """One Messages API response: text and `tool_use` blocks, or an error the CLI reports instead."""

    blocks: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    stop_reason: str = 'end_turn'
    usage: dict[str, int] = field(default_factory=lambda: {'input_tokens': 10, 'output_tokens': 5})
    error: str | None = None
    """An `AssistantMessage.error` kind, such as `'authentication_failed'`, ending the turn without a response."""
    api_error_status: int | None = None
    """The HTTP status of the failed API request, which Claude Code reports with the result."""
    error_text: str = 'error'
    rate_limit_rejected: bool = False
    """Claude Code reports that the plan's usage limit rejected the request, before the error."""
    rate_limit_resets_at: int | None = None
    """When the rejecting limit resets, which Claude Code doesn't always report. Setting it implies a rejection."""
    cut: Literal['error', 'exit', 'crash'] | None = None
    """After the response has started, the turn fails (as when the API request breaks off), the process exits, or
    reading from it fails."""
    exit: bool = False
    """The process exits instead of responding."""
    hold: asyncio.Event | None = None
    """The response waits for this event before it starts, keeping its session busy."""
    crash: BaseException | None = None
    """Reading from the process fails with this error instead of responding."""
    early_results: bool = False
    """Claude Code runs each of its own calls once the call's block has ended, and reports the result while the next
    call's input is still streaming, as it does when it runs calls in parallel."""


def text(content: str) -> dict[str, Any]:
    return {'type': 'text', 'text': content}


def thinking(content: str, signature: str) -> dict[str, Any]:
    return {'type': 'thinking', 'thinking': content, 'signature': signature}


def restart(model: ClaudeAgentModel) -> None:
    """As after a restart, or with a history from storage: the provider knows no session to fork."""
    provider = model._provider  # pyright: ignore[reportPrivateUsage]
    assert isinstance(provider, ClaudeAgentProvider)
    provider._sessions.fork_points.clear()  # pyright: ignore[reportPrivateUsage]


def tool_use(tool_use_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {'type': 'tool_use', 'id': tool_use_id, 'name': f'mcp__pydantic_ai__{name}', 'input': arguments}


def external_tool_use(tool_use_id: str, server: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """A call to a tool of one of the user's own MCP servers, which Claude Code runs itself."""
    return {'type': 'tool_use', 'id': tool_use_id, 'name': f'mcp__{server}__{tool}', 'input': arguments}


def structured_output(tool_use_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """The model's answer in the schema Claude Code was started with: a call of its own `StructuredOutput` tool."""
    return {'type': 'tool_use', 'id': tool_use_id, 'name': 'StructuredOutput', 'input': arguments}


def web_search_use(tool_use_id: str, query: str) -> dict[str, Any]:
    """A call to Claude Code's own `WebSearch` tool."""
    return {'type': 'tool_use', 'id': tool_use_id, 'name': 'WebSearch', 'input': {'query': query}}


NOTHING = '<nothing>'
"""An `external_results` value for a tool whose result has no content."""
_NOTHING = NOTHING


def _ours(block: dict[str, Any]) -> bool:
    return block['name'].startswith('mcp__pydantic_ai__')


@dataclass
class FakeClaudeCode:
    """The scripted responses, shared by every session a test starts, and what each session was sent."""

    responses: list[FakeResponse]
    sessions: list[FakeSession] = field(default_factory=list['FakeSession'])
    discoveries: list[FakeSession] = field(default_factory=list['FakeSession'])
    """The processes started only to find the user's own MCP servers."""
    exit_on_history: bool = False
    """Each process exits when it's sent history to replay."""
    exit_once_on_history: bool = False
    """The next process exits when it's sent history to replay, and the ones after it don't."""
    mcp_servers: list[str] = field(default_factory=list[str])
    """The user's own MCP servers and connectors, which Claude Code offers when MCP config isn't strict."""
    pending_polls: int = 0
    """How many `mcp_status` requests of each process come before the user's own servers have loaded."""
    external_results: dict[str, str | list[dict[str, Any]]] = field(
        default_factory=dict[str, 'str | list[dict[str, Any]]']
    )
    """What each of the user's own MCP tools returns when Claude Code runs it, by tool name."""
    external_errors: set[str] = field(default_factory=set[str])
    """The tools Claude Code runs itself that fail, by tool name."""
    holding: asyncio.Event = field(default_factory=asyncio.Event)
    """Set once a response waits on its `hold`."""
    missing: bool = False
    """There's no Claude Code executable to start."""
    skip_post_tool_hooks: bool = False
    """Skip `PostToolUse` / `PostToolUseFailure` callbacks, as on a hook timeout or an older CLI."""
    transcripts: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    """The transcript each session has left, as its assistant messages' UUIDs, by session ID."""
    untracked: bool = False
    """Assistant messages come without their transcript entry, as no Claude Code this provider supports sends them."""

    def __call__(self, options: ClaudeAgentOptions) -> FakeSession:
        session = FakeSession(self, options, f'session-{len(self.sessions) + len(self.discoveries)}')
        # A process with no MCP server of Pydantic AI's is the one that finds the user's own servers.
        (self.sessions if options.mcp_servers else self.discoveries).append(session)
        return session


class FakeSession(Transport):
    def __init__(self, script: FakeClaudeCode, options: ClaudeAgentOptions, session_id: str) -> None:
        self.script = script
        self.options = options
        self.session_id = session_id
        self.frames: list[dict[str, Any]] = []
        """The user and assistant frames the SDK sent, history replay included."""
        self.post_tool_context: list[tuple[str, str]] = []
        """`(hook_event_name, additionalContext)` returned by `PostToolUse` / `PostToolUseFailure` hooks."""
        self.tool_results: list[dict[str, Any]] = []
        self.tool_names: list[str] = []
        """The tools the SDK's MCP server offered when the last turn started."""
        self.closed = False
        self.system_prompt: str | None = None
        """The system prompt Claude Code read from its file when it started."""
        self.system_prompt_mode: int | None = None
        """The permission bits of that file."""
        self.unkept: list[str] = []
        """The transcript of a session Claude Code keeps none of, which no later session can fork."""
        self.write_error: BaseException | None = None
        """Writing to the process fails with this error, as when it fails between requests."""
        self._outbox: asyncio.Queue[dict[str, Any] | BaseException | None] = asyncio.Queue()
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._hooks: dict[str, list[tuple[str, list[str]]]] = {}
        """Each hook event's matchers the SDK registered, with their callback IDs."""
        self.status_polls = 0
        """How many times the SDK asked for the MCP servers' status."""
        self._counter = 0
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def keeps_transcript(self) -> bool:
        """Whether Claude Code writes this session's transcript, which a later session can then fork."""
        return 'CLAUDE_CODE_SKIP_PROMPT_HISTORY' not in self.options.env

    async def connect(self) -> None:
        if self.script.missing:
            raise CLINotFoundError('Claude Code not found')
        if isinstance(self.options.system_prompt, dict) and self.options.system_prompt['type'] == 'file':
            path = anyio.Path(self.options.system_prompt['path'])
            self.system_prompt = await path.read_text(encoding='utf-8')
            self.system_prompt_mode = stat.S_IMODE((await path.stat()).st_mode)
        options = self.options
        if options.resume is not None:
            kept = self.script.transcripts.get(options.resume)
            if kept is None or options.resume_session_at not in kept:
                message = f'No conversation found with session ID: {options.resume}'
                raise ResultError(message, {'subtype': 'error_during_execution', 'errors': [message]}, exit_code=1)
            assert options.fork_session
            # A fork starts its transcript with the one it forked, up to the message it forked at.
            forked = kept[: kept.index(options.resume_session_at) + 1]
            # Pydantic AI only forks a session that kept its transcript, into one with the same config.
            assert self.keeps_transcript
            self.script.transcripts[self.session_id] = forked

    def is_ready(self) -> bool:  # pragma: no cover
        return not self.closed

    async def end_input(self) -> None:  # pragma: no cover
        pass

    async def close(self) -> None:
        self.closed = True
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._outbox.put_nowait(None)

    async def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        while (message := await self._outbox.get()) is not None:
            if isinstance(message, BaseException):
                raise message
            yield message

    async def write(self, data: str) -> None:
        if self.closed:
            raise CLIConnectionError('ProcessTransport is not ready for writing')
        if self.write_error is not None:
            raise self.write_error
        message = json.loads(data)
        match message['type']:
            case 'control_request':
                request = message['request']
                response: dict[str, Any] = {}
                if request['subtype'] == 'mcp_status':
                    response = {'mcpServers': self._mcp_status()}
                else:
                    assert request['subtype'] == 'initialize'
                    hooks: dict[str, list[dict[str, Any]]] = request.get('hooks') or {}
                    for event_name, matchers in hooks.items():
                        for matcher in matchers:
                            self._hooks.setdefault(event_name, []).append(
                                (matcher['matcher'], matcher['hookCallbackIds'])
                            )
                self._send({'type': 'control_response', 'response': self._success(message['request_id'], response)})
            case 'control_response':
                response = message['response']
                self._pending.pop(response['request_id']).set_result(response)
            case 'user' | 'assistant':
                self.frames.append(message)
                if message['type'] == 'user':
                    if message.get('shouldQuery') is False:
                        if self.script.exit_on_history or self.script.exit_once_on_history:
                            self.script.exit_once_on_history = False
                            self._outbox.put_nowait(None)
                            return
                        self._send(self._init())
                        self._send(self._result(num_turns=0))
                    else:
                        task = asyncio.create_task(self._turn())
                        self._tasks.add(task)
                        task.add_done_callback(self._tasks.discard)
            case other:  # pragma: no cover
                raise AssertionError(f'unexpected frame {other!r}')

    def _send(self, message: dict[str, Any]) -> None:
        self._outbox.put_nowait(message)

    @staticmethod
    def _init() -> dict[str, Any]:
        return {'type': 'system', 'subtype': 'init', 'session_id': 'fake-session', 'apiKeySource': 'none'}

    @staticmethod
    def _success(request_id: str, response: dict[str, Any]) -> dict[str, Any]:
        return {'subtype': 'success', 'request_id': request_id, 'response': response}

    @staticmethod
    def _result(
        *,
        num_turns: int,
        is_error: bool = False,
        result: str | None = None,
        structured_output: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        message: dict[str, Any] = {
            'type': 'result',
            'subtype': 'error_during_execution' if is_error else 'success',
            'duration_ms': 1,
            'duration_api_ms': 1,
            'is_error': is_error,
            'num_turns': num_turns,
            'session_id': 'fake-session',
            'result': result,
        }
        if structured_output is not None:
            message['structured_output'] = structured_output
        return message

    async def _request(self, request: dict[str, Any]) -> dict[str, Any]:
        self._counter += 1
        request_id = f'cli_{self._counter}'
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        self._send({'type': 'control_request', 'request_id': request_id, 'request': request})
        response = await future
        assert response['subtype'] == 'success', response
        return response['response']

    async def _mcp(self, method: str, params: dict[str, Any], *, notification: bool = False) -> dict[str, Any]:
        message: dict[str, Any] = {'jsonrpc': '2.0', 'method': method, 'params': params}
        if not notification:
            message['id'] = self._counter + 1
        response = await self._request({'subtype': 'mcp_message', 'server_name': 'pydantic_ai', 'message': message})
        return response['mcp_response']

    async def _turn(self) -> None:
        await self._mcp(
            'initialize',
            {'protocolVersion': '2025-06-18', 'capabilities': {}, 'clientInfo': {'name': 'fake', 'version': '0'}},
        )
        await self._mcp('notifications/initialized', {}, notification=True)
        listed = await self._mcp('tools/list', {})
        self.tool_names = [tool['name'] for tool in listed['result']['tools']]
        self._send(self._init())
        while True:
            # Only a test that sends more requests than it scripted gets here.
            if not self.script.responses:  # pragma: no cover
                self._outbox.put_nowait(AssertionError('no scripted response left'))
                return
            response = self.script.responses.pop(0)
            if response.hold is not None:
                self.script.holding.set()
                await response.hold.wait()
            if response.exit or response.crash is not None:
                self._outbox.put_nowait(response.crash)
                return
            if response.error is not None:
                self._report_error(response)
                return
            if response.cut is not None:
                await self._stream(response, cut=True)
                if response.cut == 'exit':
                    self._outbox.put_nowait(None)
                elif response.cut == 'crash':
                    self._outbox.put_nowait(ProcessError('Command failed', exit_code=1))
                else:
                    self._send(self._result(num_turns=1, is_error=True, result='Connection error.'))
                return
            run = await self._stream(response)
            calls = [b for b in response.blocks if b['type'] == 'tool_use']
            answer = next((b for b in calls if b['name'] == 'StructuredOutput'), None)
            if answer and len(calls) == 1:
                # Claude Code ends the turn once the model has called `StructuredOutput`: it runs no more API calls.
                assert self.options.output_format is not None
                self._send(
                    self._result(num_turns=1, result=json.dumps(answer['input']), structured_output=answer['input'])
                )
                return
            if response.stop_reason != 'tool_use':
                self._send(self._result(num_turns=1))
                return
            for block in calls:
                # Alongside other calls, Claude Code answers its own `StructuredOutput` itself and continues the turn.
                if block is not answer and block['id'] not in run:
                    await self._call_tool(block)

    def _report_error(self, response: FakeResponse) -> None:
        if response.rate_limit_rejected or response.rate_limit_resets_at is not None:
            info: dict[str, Any] = {'status': 'rejected', 'rateLimitType': 'five_hour'}
            if response.rate_limit_resets_at is not None:
                info['resetsAt'] = response.rate_limit_resets_at
            self._send({'type': 'rate_limit_event', 'rate_limit_info': info, 'uuid': 'u', 'session_id': 'fake-session'})
        message = {'role': 'assistant', 'model': 'claude', 'content': [text(response.error_text)]}
        self._send({'type': 'assistant', 'message': message, 'parent_tool_use_id': None, 'error': response.error})
        result = self._result(num_turns=1, is_error=True, result=response.error_text)
        if response.api_error_status is not None:
            result['api_error_status'] = response.api_error_status
        self._send(result)

    async def _stream(self, response: FakeResponse, *, cut: bool = False) -> set[str]:
        """Stream the response, and return the IDs of the calls Claude Code ran while it streamed."""
        message: dict[str, Any] = {
            'id': 'msg_fake',
            'type': 'message',
            'role': 'assistant',
            'model': self.options.model,
            'content': [],
            'stop_reason': None,
            'stop_sequence': None,
            'usage': response.usage,
        }
        events: list[dict[str, Any]] = [{'type': 'message_start', 'message': message}]
        # Claude Code's own calls whose blocks have ended, and which it hasn't run yet.
        ended: list[dict[str, Any]] = []
        for index, block in enumerate(response.blocks):
            if block['type'] == 'text':
                events += [
                    {'type': 'content_block_start', 'index': index, 'content_block': {'type': 'text', 'text': ''}},
                    {
                        'type': 'content_block_delta',
                        'index': index,
                        'delta': {'type': 'text_delta', 'text': block['text']},
                    },
                ]
            elif block['type'] not in ('tool_use', 'thinking'):
                # A block type newer than the `anthropic` types, followed by a delta type they do know.
                events += [
                    {'type': 'content_block_start', 'index': index, 'content_block': {'type': block['type']}},
                    {'type': 'content_block_delta', 'index': index, 'delta': {'type': 'text_delta', 'text': ''}},
                ]
            elif block['type'] == 'thinking':
                start = {'type': 'thinking', 'thinking': '', 'signature': ''}
                events += [
                    {'type': 'content_block_start', 'index': index, 'content_block': start},
                    {
                        'type': 'content_block_delta',
                        'index': index,
                        'delta': {'type': 'thinking_delta', 'thinking': block['thinking']},
                    },
                    {
                        'type': 'content_block_delta',
                        'index': index,
                        'delta': {'type': 'signature_delta', 'signature': block['signature']},
                    },
                ]
            else:
                start: dict[str, Any] = {**block, 'input': {}}
                arguments = json.dumps(block['input'])
                half = len(arguments) // 2 if response.early_results else len(arguments)
                events.append({'type': 'content_block_start', 'index': index, 'content_block': start})
                for piece in (arguments[:half], arguments[half:]):
                    if piece:
                        delta = {'type': 'input_json_delta', 'partial_json': piece}
                        events.append({'type': 'content_block_delta', 'index': index, 'delta': delta})
                    # Halfway through this call's input, Claude Code runs the calls before it.
                    events += [{'run': call} for call in ended]
                    ended = []
                if response.early_results and not _ours(block):
                    ended.append(block)
            events.append({'type': 'content_block_stop', 'index': index})
        if cut:
            events = events[:1]
        else:
            stop = {'stop_reason': response.stop_reason, 'stop_sequence': None}
            events.append(
                # Claude Code's final usage repeats the input counts, as the Messages API's does.
                {'type': 'message_delta', 'delta': stop, 'usage': response.usage}
            )
        run: set[str] = set()
        for index, event in enumerate(events):
            if call := event.get('run'):
                await self._call_tool(call)
                run.add(call['id'])
                continue
            self._send({'type': 'stream_event', 'uuid': 'u', 'session_id': 'fake-session', 'event': event})
            if index == 0:
                # Claude Code reports its status between a response's events.
                self._send({'type': 'system', 'subtype': 'status', 'session_id': self.session_id})
        if cut:
            return run
        # Claude Code reports the whole message before its `message_stop` event.
        assistant = {**message, 'content': response.blocks, 'stop_reason': response.stop_reason}
        transcript = self.script.transcripts.setdefault(self.session_id, []) if self.keeps_transcript else self.unkept
        transcript.append(f'{self.session_id}/{len(transcript)}')
        self._send(
            {
                'type': 'assistant',
                'message': assistant,
                'parent_tool_use_id': None,
                'session_id': self.session_id,
                'uuid': None if self.script.untracked else transcript[-1],
            }
        )
        self._send(
            {'type': 'stream_event', 'uuid': 'u', 'session_id': 'fake-session', 'event': {'type': 'message_stop'}}
        )
        return run

    def _mcp_status(self) -> list[dict[str, str]]:
        """Like Claude Code: Pydantic AI's own server at once, the user's own once they've loaded."""
        self.status_polls += 1
        configured = self.options.mcp_servers
        own = [{'name': name, 'status': 'connected'} for name in configured] if isinstance(configured, dict) else []
        if self.status_polls <= self.script.pending_polls:
            return own
        return [*own, *({'name': name, 'status': 'connected'} for name in self.script.mcp_servers)]

    async def _call_tool(self, block: dict[str, Any]) -> None:
        hook_input = {
            'hook_event_name': 'PreToolUse',
            'session_id': 'fake-session',
            'transcript_path': '',
            'cwd': '',
            'tool_name': block['name'],
            'tool_input': block['input'],
            'tool_use_id': block['id'],
        }
        decisions: list[str] = []
        for matcher, callback_ids in self._hooks.get('PreToolUse', []):
            if not re.search(matcher, block['name']):
                continue
            for callback_id in callback_ids:
                output = await self._request(
                    {
                        'subtype': 'hook_callback',
                        'callback_id': callback_id,
                        'input': hook_input,
                        'tool_use_id': block['id'],
                    }
                )
                if specific := output.get('hookSpecificOutput'):
                    decisions.append(specific['permissionDecision'])
        if not _ours(block):
            # Claude Code runs a tool of the user's own servers itself, and reports its result as a user message.
            # A built-in tool runs only when the session started with it, in `tools` and `allowed_tools`.
            enabled = block['name'] in self.options.allowed_tools and block['name'] in (self.options.tools or [])
            denied = 'deny' in decisions if enabled else 'deny' in decisions or 'allow' not in decisions
            tool = block['name'].rpartition('__')[2]
            content = 'Permission denied' if denied else self.script.external_results.get(tool, 'ok')
            if content is _NOTHING:
                content = None
            result = {
                'type': 'tool_result',
                'tool_use_id': block['id'],
                'content': content,
                'is_error': denied or tool in self.script.external_errors,
            }
            self._send({'type': 'user', 'message': {'role': 'user', 'content': [result]}, 'parent_tool_use_id': None})
            return
        assert decisions == ['allow']
        name = block['name'].removeprefix('mcp__pydantic_ai__')
        result = await self._mcp('tools/call', {'name': name, 'arguments': block['input']})
        tool_result = {'tool_use_id': block['id'], **result['result']}
        self.tool_results.append(tool_result)
        if self.script.skip_post_tool_hooks:
            return
        post_event = 'PostToolUseFailure' if tool_result.get('isError') else 'PostToolUse'
        post_input: dict[str, Any] = {
            **hook_input,
            'hook_event_name': post_event,
            **({'error': 'tool error'} if post_event == 'PostToolUseFailure' else {'tool_response': tool_result}),
        }
        for matcher, callback_ids in self._hooks.get(post_event, []):
            if re.search(matcher, block['name']):  # pragma: no branch
                for callback_id in callback_ids:
                    output = await self._request(
                        {
                            'subtype': 'hook_callback',
                            'callback_id': callback_id,
                            'input': post_input,
                            'tool_use_id': block['id'],
                        }
                    )
                    if (specific := output.get('hookSpecificOutput')) and (
                        additional := specific.get('additionalContext')
                    ):
                        self.post_tool_context.append((specific['hookEventName'], additional))


class FakeClaudeCodeProcess:
    """A `FakeSession` behind a subprocess's pipes, so the SDK's own transport reads what Claude Code writes.

    Each message is a line of stdout. After a call to one of Pydantic AI's tools, it writes the result back as Claude
    Code does, holding the content twice.
    """

    def __init__(self, session: FakeSession) -> None:
        self.session = session
        self.returncode: int | None = None
        send, self.stdout = anyio.create_memory_object_stream[bytes](math.inf)
        self.stdin = self
        self.stderr = None
        self._reader = asyncio.create_task(self._write_stdout(send))

    async def _write_stdout(self, stdout: MemoryObjectSendStream[bytes]) -> None:
        with stdout:
            async for message in self.session.read_messages():
                stdout.send_nowait(f'{json.dumps(message)}\n'.encode())

    async def send(self, data: bytes) -> None:
        message = json.loads(data)
        if message['type'] == 'control_response':
            content = message['response'].get('response', {}).get('mcp_response', {}).get('result', {}).get('content')
            if content:
                result = {'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': content}
                user = {'type': 'user', 'message': {'role': 'user', 'content': [result]}, 'parent_tool_use_id': None}
                self.session._send({**user, 'tool_use_result': content})  # pyright: ignore[reportPrivateUsage]
        await self.session.write(data.decode())

    async def aclose(self) -> None:
        pass

    async def wait(self) -> int:
        await self.session.close()
        await self._reader
        # The SDK leaves stdout for the process's exit to close.
        self.stdout.close()
        self.returncode = 0
        return self.returncode


def frame_shape(session: FakeSession) -> list[tuple[str, list[str], bool]]:
    """Each frame a session was sent: its role, its content block types, and whether it queried the model."""
    return [
        (frame['type'], [block['type'] for block in frame['message']['content']], frame.get('shouldQuery', True))
        for frame in session.frames
    ]


def claude_agent(*responses: FakeResponse) -> tuple[ClaudeAgentModel, FakeClaudeCode]:
    fake = FakeClaudeCode(list(responses))
    provider = ClaudeAgentProvider()
    provider._sessions.transport_factory = fake  # pyright: ignore[reportPrivateUsage]
    # Each test scripts every request it expects; `test_a_failed_request_is_retried` covers the default retries.
    return ClaudeAgentModel('claude-sonnet-5-5', provider=provider, settings={'max_retries': 0}), fake
