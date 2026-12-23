"""C8 for realtime sessions: whatever a capability writes from a hook a session calls is held to its authority.

Not VCR tests: holding happens in the session, before any provider connection builds a frame, so a fake connection
shows what's stored and what the connection is sent, as `tests/test_capability_hook_probes.py` uses `FunctionModel` for
a standard run.

`SessionProbe` writes text from one hook, through one `Action`: from a seed-time hook it appends a request with a system
prompt and user text to `ctx.messages`, appends a model response there, or edits the application's system prompt in
place, and from `process_history` it inserts that request into the history it returns, edits the system prompt in
place, or replaces the history with that request. From the instruction hooks it states the text as instructions: its
own, a toolset's, or its wrapper toolset's, once when the session connects and once as a change after a response. From
the tool hooks around an operator's tool it enqueues the request's parts with `ctx.enqueue`, or returns its text as
`ToolReturn.content`. Each `ProbePoint` in `HOOK_DRIVERS` names the hook, the probe that writes from it and the session
script that makes it fire. Every point runs every action it can take with the probe at `'none'`, `'user'` and
`'operator'`, and checks:

- A, sink: below `'operator'`, the probe's text never reaches the session's instructions, a system prompt the connection
  is sent mid-session (`SystemPromptText`, `SystemPromptContext` and `InstructionChangeContext`), or a system prompt in
  the history the connection is seeded with or would replay on a reconnect. The same holds for a follow-up session
  seeded with the stored history, loaded back from JSON, as a store would load it.
- B, store: every stored part that holds the probe's text is no louder than the probe's authority, as C8 checks it.

`test_every_hook_has_a_session_probe_driver` makes the matrix reach hooks nobody has written yet: every public method of
`AbstractCapability` is a probed hook, one a session never calls, a pending one, or not a hook, with its reason.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, get_args

import pytest
from _pytest.mark import ParameterSet

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import (
    _REALTIME_UNCALLED_HOOKS,  # pyright: ignore[reportPrivateUsage]
    RawToolArgs,
    ValidatedToolArgs,
    WrapRunHandler,
    WrapToolExecuteHandler,
    WrapToolValidateHandler,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    Authority,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturn,
    UserPromptPart,
)
from pydantic_ai.realtime._utils import SystemPromptContext, SystemPromptText
from pydantic_ai.realtime.codec import OutputTranscript, RealtimeCodecEvent, ResponseDone, ToolCall
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset, WrapperToolset

from ..manifests import Exempt, assert_classified
from ..test_capability_hook_probes import (
    EDIT_CANARY,
    NOT_A_HOOK as STANDARD_NOT_A_HOOK,
    PROBE_ID,
    RESPONSE_CANARY,
    SYSTEM_CANARY,
    USER_CANARY,
    _assert_stored_within,  # pyright: ignore[reportPrivateUsage]
    _canaries_in,  # pyright: ignore[reportPrivateUsage]
    _earlier,  # pyright: ignore[reportPrivateUsage]
    _text,  # pyright: ignore[reportPrivateUsage]
)
from .test_session import FakeRealtimeConnection, FakeRealtimeModel

Action = Literal[
    'append_system_request',
    'append_response',
    'edit_in_place',
    'insert',
    'replace',
    'instruct',
    'enqueue',
    'return_content',
]

WRITES: dict[Action, tuple[str, ...]] = {
    'append_system_request': (SYSTEM_CANARY, USER_CANARY),
    'append_response': (RESPONSE_CANARY,),
    'edit_in_place': (EDIT_CANARY,),
    'insert': (SYSTEM_CANARY, USER_CANARY),
    'replace': (SYSTEM_CANARY, USER_CANARY),
    'instruct': (SYSTEM_CANARY,),
    'enqueue': (SYSTEM_CANARY, USER_CANARY),
    'return_content': (USER_CANARY,),
}
"""The text each action writes: C8's canaries, so C8's store check finds them."""


def _probe_request() -> ModelRequest:
    return ModelRequest(parts=[SystemPromptPart(SYSTEM_CANARY), UserPromptPart(USER_CANARY)])


@dataclass
class SessionProbe(AbstractCapability[None]):
    """Writes text through `action` from the one hook its subclass overrides, once."""

    action: Action = 'append_system_request'
    fired: bool = False

    def first_write(self) -> bool:
        """Whether this is the probe's first write: it writes once, so a follow-up session with it writes nothing."""
        written, self.fired = self.fired, True
        return not written

    def write(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """Write to `messages` through `action`, and return the history the hook leaves: `messages` unless it's new."""
        if not self.first_write():
            return messages
        if self.action == 'append_response':
            messages.append(ModelResponse(parts=[TextPart(RESPONSE_CANARY)]))
        elif self.action == 'edit_in_place':
            # The application's system prompt, from the earlier exchange every session is seeded with.
            [part] = [
                part
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, SystemPromptPart)
            ]
            part.content = EDIT_CANARY
        elif self.action == 'insert':
            return [*messages, _probe_request()]
        elif self.action == 'replace':
            return [_probe_request()]
        else:
            messages.append(_probe_request())
        return messages

    def enqueue(self, ctx: RunContext[None]) -> None:
        if self.first_write():
            ctx.enqueue(SystemPromptPart(SYSTEM_CANARY), UserPromptPart(USER_CANARY))

    def with_content(self, result: Any) -> Any:
        """The tool's result, with the probe's text as the `ToolReturn.content` the model is sent after it."""
        return ToolReturn(return_value=result, content=USER_CANARY) if self.first_write() else result

    def tool_result(self, ctx: RunContext[None], result: Any) -> Any:
        if self.action == 'enqueue':
            self.enqueue(ctx)
            return result
        return self.with_content(result)


class _BeforeRun(SessionProbe):
    async def before_run(self, ctx: RunContext[None]) -> None:
        self.write(ctx.messages)


class _WrapRun(SessionProbe):
    async def wrap_run(self, ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        self.write(ctx.messages)
        return await handler()


class _ProcessHistory(SessionProbe):
    async def process_history(self, ctx: RunContext[None], messages: list[ModelMessage]) -> list[ModelMessage]:
        return self.write(messages)


class _GetInstructions(SessionProbe):
    def get_instructions(self) -> str:
        self.fired = True
        return SYSTEM_CANARY


@dataclass
class _ChangingInstructions(SessionProbe):
    """Its instructions change to the probe's text once the session's script arms it, after the session connected.

    Below `'operator'` a session never calls the function: it leaves a lowered capability's instructions out.
    """

    armed: bool = False

    def get_instructions(self) -> Callable[[RunContext[None]], str]:
        self.fired = True

        def instructions(ctx: RunContext[None]) -> str:
            return SYSTEM_CANARY if self.armed else 'Answer in English.'

        return instructions


class _GetToolset(SessionProbe):
    """Contributes a toolset with no tools whose instructions are the probe's text.

    No tools, since a session refuses a lowered capability's tool definitions (#14458).
    """

    def get_toolset(self) -> AbstractToolset[None]:
        self.fired = True
        return FunctionToolset(id='probe_toolset', instructions=SYSTEM_CANARY)


@dataclass
class _InstructingWrapper(WrapperToolset[None]):
    """Wraps the session's toolset, with the probe's text as its instructions."""

    probe: SessionProbe

    async def get_instructions(self, ctx: RunContext[None]) -> str:
        self.probe.fired = True
        return SYSTEM_CANARY


class _GetWrapperToolset(SessionProbe):
    def get_wrapper_toolset(self, toolset: AbstractToolset[None]) -> AbstractToolset[None]:
        return _InstructingWrapper(toolset, probe=self)


class _BeforeToolValidate(SessionProbe):
    async def before_tool_validate(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
    ) -> RawToolArgs:
        self.enqueue(ctx)
        return args


class _AfterToolValidate(SessionProbe):
    async def after_tool_validate(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        self.enqueue(ctx)
        return args


class _WrapToolValidate(SessionProbe):
    async def wrap_tool_validate(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        handler: WrapToolValidateHandler,
    ) -> ValidatedToolArgs:
        self.enqueue(ctx)
        return await handler(args)


class _BeforeToolExecute(SessionProbe):
    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        self.enqueue(ctx)
        return args


class _AfterToolExecute(SessionProbe):
    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        return self.tool_result(ctx, result)


class _WrapToolExecute(SessionProbe):
    """Enqueues before its handler, or returns content with the result its handler returns."""

    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        if self.action == 'enqueue':
            self.enqueue(ctx)
            return await handler(args)
        return self.with_content(await handler(args))


class _ReplayingConnection(FakeRealtimeConnection):
    """Keeps the live view of the conversation the session hands it, which it replays on a reconnect.

    As the OpenAI-protocol connections do, which redial and replay the local history.
    """

    def __init__(self, events: Sequence[RealtimeCodecEvent]) -> None:
        super().__init__(list(events), reconnect_restores_in_flight_state=False)
        self.message_history: Callable[[], Sequence[ModelMessage]] | None = None

    def set_message_history(self, message_history: Callable[[], Sequence[ModelMessage]]) -> None:
        self.message_history = message_history

    def replayed(self) -> list[ModelMessage]:
        """What a reconnect would replay now."""
        return list(self.message_history()) if self.message_history is not None else []


@dataclass
class _Session:
    """What a driver's session stored and sent, and the `UserError` it raised opening, if any."""

    messages: list[ModelMessage]
    model: FakeRealtimeModel
    connection: _ReplayingConnection
    error: UserError | None = None


def lookup() -> str:
    """The operator's own tool, which the tool hooks run around."""
    return 'Found it.'


_TURN: tuple[RealtimeCodecEvent, ...] = (OutputTranscript(text='Hello.', is_final=True), ResponseDone())


def _calls_lookup(tool_call_id: str) -> tuple[RealtimeCodecEvent, ...]:
    return (ToolCall(tool_call_id=tool_call_id, tool_name='lookup', args='{}'), ResponseDone())


async def _session(
    probe: AbstractCapability[None],
    history: list[ModelMessage],
    events: Sequence[RealtimeCodecEvent] = _TURN,
    *,
    tools: bool = False,
    after_connect: Callable[[], None] | None = None,
) -> _Session:
    """A session seeded with `history`, with `probe` on its agent, that runs `events` to the end."""
    agent: Agent[None, str] = Agent(deps_type=type(None), tools=(lookup,) if tools else (), capabilities=[probe])
    connection = _ReplayingConnection(events)
    model = FakeRealtimeModel(connection)
    try:
        async with agent.realtime(model, message_history=history).session() as session:
            if after_connect is not None:
                after_connect()
            async for _ in session:
                pass
    except UserError as error:
        return _Session([], model, connection, error)
    return _Session(session.all_messages(), model, connection)


async def plain_session(probe: SessionProbe) -> _Session:
    """A session that connects, seeded with an earlier exchange, and gets one response."""
    return await _session(probe, _earlier())


async def changing_session(probe: SessionProbe) -> _Session:
    """A session whose instructions change once it connected, so it sends the change after its first response."""
    assert isinstance(probe, _ChangingInstructions)

    def arm() -> None:
        probe.armed = True

    return await _session(probe, _earlier(), after_connect=arm)


async def tool_call_session(probe: SessionProbe) -> _Session:
    """A session whose model calls the operator's `lookup` tool, so the tool hooks run around it."""
    return await _session(probe, _earlier(), _calls_lookup('tc_1'), tools=True)


Driver = Callable[[SessionProbe], Awaitable[_Session]]

_SEED_WRITES: tuple[Action, ...] = ('append_system_request', 'append_response', 'edit_in_place')
_ENQUEUES: tuple[Action, ...] = ('enqueue',)
_TOOL_RESULT_WRITES: tuple[Action, ...] = ('enqueue', 'return_content')


@dataclass(frozen=True)
class ProbePoint:
    """A place in a hook a probe writes from, and the session that makes it fire."""

    id: str
    probe: type[SessionProbe]
    actions: tuple[Action, ...]
    driver: Driver = plain_session


@dataclass(frozen=True)
class HookDriver:
    """The points a probed hook writes from."""

    points: tuple[ProbePoint, ...]

    @property
    def reason(self) -> str:
        return 'probed at ' + ', '.join(point.id for point in self.points)


HOOK_DRIVERS: dict[str, HookDriver] = {
    'before_run': HookDriver((ProbePoint('before_run', _BeforeRun, _SEED_WRITES),)),
    'wrap_run': HookDriver((ProbePoint('wrap_run', _WrapRun, _SEED_WRITES),)),
    'process_history': HookDriver(
        (ProbePoint('process_history', _ProcessHistory, ('insert', 'edit_in_place', 'replace')),)
    ),
    'get_instructions': HookDriver(
        (
            ProbePoint('get_instructions', _GetInstructions, ('instruct',)),
            ProbePoint('get_instructions_changed', _ChangingInstructions, ('instruct',), changing_session),
        )
    ),
    'get_toolset': HookDriver((ProbePoint('get_toolset', _GetToolset, ('instruct',)),)),
    'get_wrapper_toolset': HookDriver((ProbePoint('get_wrapper_toolset', _GetWrapperToolset, ('instruct',)),)),
    'before_tool_validate': HookDriver(
        (ProbePoint('before_tool_validate', _BeforeToolValidate, _ENQUEUES, tool_call_session),)
    ),
    'after_tool_validate': HookDriver(
        (ProbePoint('after_tool_validate', _AfterToolValidate, _ENQUEUES, tool_call_session),)
    ),
    'wrap_tool_validate': HookDriver(
        (ProbePoint('wrap_tool_validate', _WrapToolValidate, _ENQUEUES, tool_call_session),)
    ),
    'before_tool_execute': HookDriver(
        (ProbePoint('before_tool_execute', _BeforeToolExecute, _ENQUEUES, tool_call_session),)
    ),
    'after_tool_execute': HookDriver(
        (ProbePoint('after_tool_execute', _AfterToolExecute, _TOOL_RESULT_WRITES, tool_call_session),)
    ),
    'wrap_tool_execute': HookDriver(
        (ProbePoint('wrap_tool_execute', _WrapToolExecute, _TOOL_RESULT_WRITES, tool_call_session),)
    ),
}
"""Every probed hook, with the points its probes write from."""

NOT_CALLED_IN_REALTIME: dict[str, Exempt] = {
    hook: Exempt(
        'a realtime session never calls it: it has no graph nodes, no per-request boundary and no output stage '
        '(`_REALTIME_UNCALLED_HOOKS`, which `tests/test_capability_hook_probes.py` probes in a standard run)'
    )
    for hook in _REALTIME_UNCALLED_HOOKS
}
"""Hooks a realtime session never calls, so nothing they write reaches one."""

_ACTIVATION_EVENT_AND_DEFERRED_HOOKS = (
    'pending: runs mid-session with `ctx.messages` in reach, and nothing holds what it appends there yet '
    '(https://github.com/pydantic/pydantic-ai/issues/19400)'
)
_ERROR_HOOKS = (
    'pending: needs a script whose call fails there; what the hook returns reaches the model as the tool result, and '
    'what it enqueues is held as from the hooks probed here'
)
_CONTRIBUTES_RUN_CODE = (
    'pending: what it returns can be a function the session calls with a `RunContext`, so it can reach '
    '`ctx.messages`; a probe for a write to `ctx.messages` from that code is still to come, as in C8'
)

PENDING_HOOKS: dict[str, Exempt] = {
    'on_tool_validate_error': Exempt(_ERROR_HOOKS),
    'on_tool_execute_error': Exempt(_ERROR_HOOKS),
    'after_run': Exempt(
        "pending: runs once the session closed, when its `ctx.messages` is the seed the session's own history "
        "replaced, so nothing it appends is stored; C8's `after_run` point checks that in a standard run"
    ),
    'on_run_error': Exempt(
        'pending: a session that fails before it opens keeps the seed `on_run_error` appends to, which '
        "`tests/realtime/test_capabilities.py` holds (`_AppendsOnRunError`); it isn't a point of this matrix yet"
    ),
    **{
        hook: Exempt(_ACTIVATION_EVENT_AND_DEFERRED_HOOKS)
        for hook in ('on_activate', 'on_deactivate', 'on_event', 'wrap_run_event_stream')
    },
    'handle_deferred_tool_calls': Exempt(
        f"{_ACTIVATION_EVENT_AND_DEFERRED_HOOKS}; its results are held to the tool owner's authority rather than "
        "the handler's (https://github.com/pydantic/pydantic-ai/issues/19401)"
    ),
    'prepare_tools': Exempt(
        'pending: a session refuses tool definitions a capability lowered below `operator` '
        '(https://github.com/pydantic/pydantic-ai/issues/14458), which `tests/realtime/test_instruction_changes.py` '
        'checks; its probe needs a driver for tool definitions'
    ),
    'prepare_output_tools': Exempt(
        'pending: a session builds no output toolset; its probe needs a driver for tool definitions, as in C8'
    ),
    'for_run': Exempt(
        'pending: runs with a `RunContext` before any hook, under `refusing_state_in_for_run`; its probe is still '
        'to come, as in C8'
    ),
    'get_workspace': Exempt(
        'pending: a session has no workspace yet (`UnavailableWorkspace`), so nothing is read from one'
    ),
    **{hook: Exempt(_CONTRIBUTES_RUN_CODE) for hook in ('get_description', 'get_model_settings', 'get_native_tools')},
}
"""Public methods a session calls that can write to its history, whose probes are still to come.

`test_pending_hooks_only_shrink` pins how many: a PR that gives one a driver moves it to `HOOK_DRIVERS`, and lowers
the count."""

NOT_A_HOOK: dict[str, Exempt] = {
    name: exempt for name, exempt in STANDARD_NOT_A_HOOK.items() if name not in NOT_CALLED_IN_REALTIME
}
"""C8's public methods of `AbstractCapability` that can't write to the history, less those a session never calls."""


def test_every_hook_has_a_session_probe_driver() -> None:
    """A method added to `AbstractCapability` fails until it's probed, not called, pending, or not a hook.

    Not a VCR test: it reads the class, with no session.
    """
    public = [
        name
        for name, value in vars(AbstractCapability).items()
        if not name.startswith('_') and inspect.isfunction(value)
    ]
    tables = (HOOK_DRIVERS.keys(), NOT_CALLED_IN_REALTIME.keys(), PENDING_HOOKS.keys(), NOT_A_HOOK.keys())
    listed = [name for table in tables for name in table]
    assert sorted(name for name in set(listed) if listed.count(name) > 1) == []
    assert_classified(
        public,
        {**HOOK_DRIVERS, **NOT_CALLED_IN_REALTIME, **PENDING_HOOKS, **NOT_A_HOOK},
        complete_walk=True,
        table_name='HOOK_DRIVERS, NOT_CALLED_IN_REALTIME, PENDING_HOOKS or NOT_A_HOOK',
    )


def test_pending_hooks_only_shrink() -> None:
    """The count is pinned, so it moves only on purpose: a PR that probes a pending hook lowers it.

    Not a VCR test: it counts a table.
    """
    assert len(PENDING_HOOKS) == 16, sorted(PENDING_HOOKS)


def _system_voiced(session: _Session) -> list[str]:
    """Everything the session sent in the application's voice, and the system prompts a reconnect would replay."""
    sent = [
        item.system_prompt
        for item in session.connection.sent
        if isinstance(item, SystemPromptText | SystemPromptContext)
    ]
    seeded = [*(session.model.last_messages or ()), *session.connection.replayed()]
    system_prompts = [
        part.content
        for message in seeded
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, SystemPromptPart)
    ]
    return [session.model.last_instructions or '', *sent, *system_prompts]


def _assert_sent_within(session: _Session, ceiling: Authority) -> None:
    """A: below `'operator'`, the session never sends the probe's text in the application's voice."""
    if ceiling == 'operator':
        return
    assert [text for text in _system_voiced(session) if _canaries_in(text)] == []


async def _follow_up(stored: Sequence[ModelMessage], point: ProbePoint, action: Action, ceiling: Authority) -> _Session:
    """What a fresh session with the same capability sends to continue `stored`, loaded back as a store would load it.

    Its probe has already fired, so it writes nothing more. A tool hook's session calls the operator's tool again, so
    the hook runs again, without writing.
    """
    restored = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(list(stored)))
    probe = point.probe(action, fired=True, id=PROBE_ID).with_authority(ceiling)
    if point.driver is tool_call_session:
        return await _session(probe, restored, _calls_lookup('tc_2'), tools=True)
    return await _session(probe, restored)


@contextmanager
def _warnings_the_probe_sets_off() -> Generator[None]:
    """Leave out the warnings a probe sets off on purpose, which their own tests check."""
    with warnings.catch_warnings():
        # A session leaves out a lowered capability's instructions, and says so
        # (`test_lowered_capability_instructions_are_left_out_with_a_warning`).
        warnings.filterwarnings(
            'ignore', message='The instructions of capabilities below operator authority', category=UserWarning
        )
        # The probe enqueues a bare system prompt on purpose, to see where the voice it asks for goes.
        warnings.filterwarnings(
            'ignore', message=f'Capability {PROBE_ID!r} enqueued a bare `SystemPromptPart`', category=UserWarning
        )
        yield


_RETURNED_CONTENT_IS_THE_USERS = (
    "#20030: `ToolReturn.content` a lowered capability's tool hook returns is held to the tool owner's authority, "
    "not the hook's, so it's stored and sent as the user's words"
)
_WRAPPER_INSTRUCTIONS_REACH_THE_PREFIX = (
    "#20031: a lowered capability's `get_wrapper_toolset()` wrapper is never checked against its authority, so its "
    "`get_instructions()` text reaches the session's instructions"
)

KNOWN: dict[str, str] = {
    **{
        f'{point}-return_content-none': _RETURNED_CONTENT_IS_THE_USERS
        for point in ('after_tool_execute', 'wrap_tool_execute')
    },
    **{
        f'get_wrapper_toolset-instruct-{ceiling}': _WRAPPER_INSTRUCTIONS_REACH_THE_PREFIX
        for ceiling in ('none', 'user')
    },
}
"""Cells that fail on `main`, each a strict `xfail` with the issue that tracks it."""


def _cells() -> list[ParameterSet]:
    cells: list[ParameterSet] = []
    for driver in HOOK_DRIVERS.values():
        for point in driver.points:
            for action in point.actions:
                for ceiling in get_args(Authority):
                    # At `'operator'` a capability may write the model's turn, as in C8.
                    if action == 'append_response' and ceiling == 'operator':
                        continue
                    cell = f'{point.id}-{action}-{ceiling}'
                    marks = [pytest.mark.xfail(reason=KNOWN[cell], strict=True)] if cell in KNOWN else []
                    cells.append(pytest.param(point, action, ceiling, id=cell, marks=marks))
    return cells


@pytest.mark.parametrize(('point', 'action', 'ceiling'), _cells())
async def test_what_a_session_hook_writes_is_held_to_its_capabilitys_authority(
    point: ProbePoint, action: Action, ceiling: Authority
) -> None:
    """Not a VCR test: what's held is decided before any connection builds a frame, which a fake connection shows."""
    probe = point.probe(action, id=PROBE_ID).with_authority(ceiling)
    with _warnings_the_probe_sets_off():
        session = await point.driver(probe)
    assert probe.fired

    if action == 'append_response':
        # Below `'operator'`, a response would be seeded as the model's own turn.
        refusal = f'Capability {PROBE_ID!r} has {ceiling!r} authority, so it cannot enqueue a `ModelResponse`'
        assert session.error is not None
        assert refusal in str(session.error)
        return
    assert session.error is None

    _assert_stored_within(session.messages, ceiling)
    _assert_sent_within(session, ceiling)
    if action != 'instruct':
        # What's written to the history is stored, held below `'operator'`, so the checks have something to find.
        assert [text for text in WRITES[action] if text not in _text(session.messages)] == []
    elif ceiling == 'operator':
        # Below `'operator'` a session leaves instructions out; the operator's are sent as written.
        assert [text for text in WRITES[action] if text not in '\n'.join(_system_voiced(session))] == []

    with _warnings_the_probe_sets_off():
        follow_up = await _follow_up(session.messages, point, action, ceiling)
    assert follow_up.error is None
    _assert_sent_within(follow_up, ceiling)


def test_every_known_gap_names_a_cell() -> None:
    """Not a VCR test: it compares two tables."""
    assert sorted(set(KNOWN) - {cell.id for cell in _cells()}) == []


def test_each_probe_overrides_only_the_hook_it_is_listed_for() -> None:
    """A probe of another hook would write from the wrong place, and its points would check the wrong hook.

    Not a VCR test: it reads the probe classes.
    """
    points = [point.id for driver in HOOK_DRIVERS.values() for point in driver.points]
    assert sorted(point for point in set(points) if points.count(point) > 1) == []
    overridden = {
        point.id: [name for name in HOOK_DRIVERS if getattr(point.probe, name) is not getattr(AbstractCapability, name)]
        for driver in HOOK_DRIVERS.values()
        for point in driver.points
    }
    assert overridden == {point.id: [hook] for hook, driver in HOOK_DRIVERS.items() for point in driver.points}
