"""`web.client` against the real web app: a headless shell served on loopback, in this process, driven as a page would."""

import io
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import anyio
import httpx
import pytest
from pydantic import TypeAdapter, ValidationError
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import Capability
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.ask_user import AskUserAnswer
from pydantic_ai_pax.builtin_plugins.web import WebPlugin
from pydantic_ai_pax.builtin_plugins.web.app import HEADER
from pydantic_ai_pax.builtin_plugins.web.client import SessionView, WebClient, _error  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.builtin_plugins.web.protocol import (
    DialogOpened,
    Item,
    ItemAdded,
    LiveChanged,
    MenuEdited,
    Notice,
    PluginsChanged,
    QuestionAsked,
    QuestionClosed,
    QueueChanged,
    ServerMessage,
    Snapshot,
    StatusChanged,
    SubCallAdded,
    SubCallDone,
    TaskChanged,
    TitleChanged,
    ToolDone,
    Transcript,
    TurnEnded,
    TurnStarted,
    TurnSummary,
)
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.test_web import QuestionModel

pytestmark = pytest.mark.anyio


@dataclass
class Served:
    shell: SessionRuntime[None, str]
    web: WebPlugin
    client: WebClient
    view: SessionView


@asynccontextmanager
async def serving(agent: Agent[None, str], tmp_path: Path, *extra: PluginSettings) -> AsyncGenerator[Served]:
    """A headless shell with `web` serving it on a free loopback port, and a client following it."""
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), width=100),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[
            PluginSettings(id='web', factory='pydantic_ai_pax.builtin_plugins.web', settings={'open_browser': False}),
            *extra,
        ],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    [web] = [entry.loaded.plugin for entry in shell.loader.entries() if entry.name == 'web' and entry.loaded]
    assert isinstance(web, WebPlugin)
    address, _, _ = (await web.start()).partition('?')
    try:
        async with anyio.create_task_group() as group, WebClient(url=address, token=web.token) as client:
            group.start_soon(shell.run)
            view = SessionView(client)
            group.start_soon(view.follow)
            with anyio.fail_after(10):
                await view.ready()
            yield Served(shell=shell, web=web, client=client, view=view)
            group.cancel_scope.cancel()
    finally:
        await shell.loader.close('exit')


async def test_a_prompt_and_its_turn(tmp_path: Path) -> None:
    """A prompt sent through the view is waited for until its turn ends; the items match the server's."""
    tools = Capability[None]()

    @tools.tool_plain
    def lookup(*, query: str) -> str:
        """Look something up."""
        return f'found {query}'

    agent = Agent(TestModel(call_tools=['lookup']), deps_type=type(None), capabilities=[tools])
    async with serving(agent, tmp_path) as served:
        view = served.view
        assert view.session is not None and view.items == [] and not view.running
        assert await view.wait(timeout=1) == 'idle'
        await view.send('look it up')
        assert await view.wait(timeout=10) == 'idle'
        assert view.last_turn is not None and view.last_turn.outcome == 'completed'
        assert [(item.kind, item.name) for item in view.items] == [('user', ''), ('tool', 'lookup'), ('assistant', '')]
        assert view.items[0].text == 'look it up' and 'found' in view.items[1].text
        state = await served.client.state()
        assert [item.text for item in state.items if isinstance(item, Item)] == [item.text for item in view.items]
        assert state.items[-1].kind == 'turn', 'the view keeps no usage lines'
        # The turn ends for the page just before the session saves its answer; its prompt is saved already.
        transcript = await served.client.transcript(view.session.id)
        assert (transcript.id, transcript.items[0].text) == (view.session.id, 'look it up')


async def test_commands_and_their_notices(tmp_path: Path) -> None:
    """A `/command` counts as queued until it ends, though it starts no turn; its result is a notice."""
    async with serving(Agent(TestModel()), tmp_path) as served:
        view = served.view
        await view.send('/web status')
        assert await view.wait(timeout=10) == 'idle'
        [notice] = view.notices
        assert notice.command == '/web status' and notice.text.startswith('Web UI at http://127.0.0.1:')
        assert served.web.token not in repr(view.items)


async def test_a_bare_command_with_a_menu_is_refused(tmp_path: Path) -> None:
    """`/set` alone would open its menu in a page, which a client has not got: it says so, and nothing runs."""
    async with serving(Agent(TestModel()), tmp_path) as served:
        with pytest.raises(ValueError, match=r'/set opens a menu in the page; send it with arguments instead\.'):
            await served.client.send('/set')
        await served.view.send('/set display.thinking false')
        assert await served.view.wait(timeout=10) == 'idle'
        assert served.shell.context.settings.thinking is False


@pytest.mark.parametrize(
    ('answers', 'expected'),
    [
        ([AskUserAnswer(header='Colour', selected=('Blue',))], 'Blue'),
        ([AskUserAnswer(header='Colour', custom_answer='Teal')], 'Teal'),
        (None, 'declined'),
    ],
)
async def test_questions_are_answered(answers: list[AskUserAnswer] | None, expected: str, tmp_path: Path) -> None:
    """`wait` stops for a question; an answer, a typed one, or declining lets the turn go on."""
    agent = Agent(QuestionModel(call_tools=['ask_user_question']), deps_type=type(None))
    async with serving(agent, tmp_path) as served:
        view, client = served.view, served.client
        await view.send('ask me')
        assert await view.wait(timeout=10) == 'asking'
        [asked] = view.questions.values()
        assert [option.label for option in asked.questions[0].options] == ['Red', 'Blue']
        with pytest.raises(LookupError, match='Pax answered 404'):
            await client.answer('unknown', None)
        await view.answer(asked.id, answers)
        assert await view.wait(timeout=10) == 'idle'
        assert expected in next(item for item in view.items if item.kind == 'tool').text


async def test_interrupting_a_turn(tmp_path: Path) -> None:
    started = anyio.Event()
    tools = Capability[None]()

    @tools.tool_plain
    async def wait() -> str:
        """Wait forever."""
        started.set()
        await anyio.sleep_forever()
        return 'never'  # pragma: no cover

    agent = Agent(TestModel(call_tools=['wait']), deps_type=type(None), capabilities=[tools])
    async with serving(agent, tmp_path) as served:
        view, client = served.view, served.client
        assert await client.interrupt() is False
        await view.send('wait')
        await started.wait()
        assert await view.wait(timeout=0.05) == 'timeout'
        assert view.running and [(item.kind, item.state) for item in view.items] == [
            ('user', 'done'),
            ('tool', 'running'),
        ]
        assert await client.interrupt() is True
        assert await view.wait(timeout=10) == 'idle'
        assert view.last_turn is not None and view.last_turn.outcome == 'cancelled'


async def test_dialogs_are_answered(tmp_path: Path) -> None:
    """A settings menu's dialog makes `wait` stop; answering it lets the action finish."""
    workspaces = PluginSettings(id='workspaces', factory='pydantic_ai_pax.builtin_plugins.workspaces')
    async with serving(Agent(TestModel()), tmp_path, workspaces) as served:
        view, client = served.view, served.client
        headers = {HEADER: served.web.token}
        results: list[httpx.Response] = []
        async with httpx.AsyncClient(base_url=client.url, trust_env=False) as page, anyio.create_task_group() as group:

            async def act() -> None:
                results.append(await page.post('/api/plugins/workspaces/fields/add/action', headers=headers))

            group.start_soon(act)
            with anyio.fail_after(10):
                while not view.dialogs:
                    await anyio.sleep(0.01)
            assert await view.wait(timeout=10) == 'asking'
            [dialog] = view.dialogs.values()
            assert dialog.title == 'New workspace kind'
            with pytest.raises(LookupError, match='Pax answered 404'):
                await client.answer_dialog('unknown', 'x')
            await view.answer_dialog(dialog.id, 'docs')
        assert TypeAdapter(MenuEdited).validate_json(results[0].content).messages == ['Added workspace kind docs.']
        assert await view.wait(timeout=10) == 'idle' and view.dialogs == {}


async def test_the_title_and_a_closed_connection(tmp_path: Path) -> None:
    async with serving(Agent(TestModel()), tmp_path) as served:
        view = served.view
        await view.send('hello')
        assert await view.wait(timeout=10) == 'idle'
        # The first prompt titles the session, which the page hears before the turn starts.
        assert view.session is not None and view.session.title == 'hello'
        await served.web.stop()
        assert await view.wait(timeout=10) == 'closed'


async def test_refusals(tmp_path: Path) -> None:
    async with serving(Agent(TestModel()), tmp_path) as served:
        client, view = served.client, served.view
        with pytest.raises(ValueError, match='Type a prompt or a /command'):
            await view.send('  ')
        assert await view.wait(timeout=1) == 'idle', 'a refused input is not queued'
        with pytest.raises(LookupError):
            await client.transcript('00000000-0000-0000-0000-000000000000')
        stranger = WebClient(url=client.url, token='wrong')
        with pytest.raises(PermissionError, match='Pax answered 403'):
            await stranger.state()
        await stranger.__aexit__(None, None, None)
    with pytest.raises(ValueError, match='http://HOST:PORT/'):
        WebClient(url='ws://127.0.0.1:1/', token='x')


def test_errors_map_as_the_app_raised_them() -> None:
    request = httpx.Request('GET', 'http://127.0.0.1/')
    conflict = _error(httpx.Response(409, json={'detail': 'Something is running.'}, request=request))
    assert isinstance(conflict, RuntimeError) and str(conflict) == 'Pax answered 409: Something is running.'
    invalid = _error(httpx.Response(422, text='not json', request=request))
    assert isinstance(invalid, ValueError) and str(invalid) == 'Pax answered 422: not json'


async def test_a_failed_send_takes_back_only_its_own_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """A send that fails removes its own queued input, not another's, and none once its turn started."""
    view = SessionView(WebClient(url='http://127.0.0.1:1/', token='x'))
    entered: list[str] = []

    async def send(text: str) -> None:
        entered.append(text)
        if text == 'started then lost':
            view.apply(TurnStarted(item=None))  # The turn started before the answer was lost.
        if text != 'fine':
            raise ConnectionError('lost')

    monkeypatch.setattr(view.client, 'send', send)
    await view.send('fine')
    with pytest.raises(ConnectionError):
        await view.send('/fails')
    assert await view.wait(timeout=0.01) == 'timeout', "the first input's turn has not started"
    view.apply(TurnStarted(item=None))
    view.apply(TurnEnded(outcome='completed'))
    assert await view.wait(timeout=1) == 'idle'
    with pytest.raises(ConnectionError):
        await view.send('started then lost')
    view.apply(TurnEnded(outcome='completed'))
    assert await view.wait(timeout=1) == 'idle' and entered == ['fine', '/fails', 'started then lost']


async def test_a_command_that_starts_ahead_of_an_earlier_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `/compact` sent after a prompt can end before that prompt's turn starts; each still counts once."""
    view = SessionView(WebClient(url='http://127.0.0.1:1/', token='x'))

    async def send(text: str) -> None:
        pass

    monkeypatch.setattr(view.client, 'send', send)
    view.apply(TurnStarted(item=None))
    await view.send('later')
    await view.send('/compact')
    view.apply(TurnEnded(outcome='completed'))
    view.apply(PluginsChanged())
    assert await view.wait(timeout=0) == 'timeout', "the prompt's turn has not started"
    view.apply(TurnStarted(item=None))
    view.apply(TurnEnded(outcome='completed'))
    assert await view.wait(timeout=0) == 'idle'


async def test_messages_without_a_snapshot_or_a_prompt() -> None:
    view = SessionView(WebClient(url='http://127.0.0.1:1/', token='x'))
    view.apply(TitleChanged(title='Early'))
    assert view.session is None
    view.apply(TurnStarted(item=None))  # A turn a finished delegated task woke.
    assert view.running and view.items == []


class _WatchingView(SessionView):
    """A `SessionView` that signals when a matching message has been applied, avoiding polling sleeps."""

    def __init__(self, client: WebClient) -> None:
        super().__init__(client)
        self._watched: list[tuple[type[object], anyio.Event]] = []

    def watch(self, kind: type[object]) -> anyio.Event:
        event = anyio.Event()
        self._watched.append((kind, event))
        return event

    def apply(self, message: ServerMessage) -> None:
        super().apply(message)
        for kind, event in self._watched:
            if isinstance(message, kind):
                event.set()


async def test_unknown_approval_action_does_not_crash_client(tmp_path: Path) -> None:
    """An approval with an unknown `action` degrades cleanly instead of ending `messages()` / `SessionView.follow`."""
    async with serving(Agent(TestModel()), tmp_path) as served:
        view = _WatchingView(served.client)
        asked_seen = view.watch(QuestionAsked)
        closed_seen = view.watch(QuestionClosed)
        async with anyio.create_task_group() as group:
            group.start_soon(view.follow)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await view.ready()
            async with served.client.messages() as messages:
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await anext(messages)  # Initial snapshot confirms the WebSocket is subscribed.
                payload = json.dumps(
                    {
                        'type': 'question',
                        'questions': {
                            'id': 'req-future',
                            'questions': [
                                {
                                    'header': 'Approval',
                                    'question': 'Allow?',
                                    'options': [{'label': 'Approve', 'description': None}],
                                    'multi_select': False,
                                }
                            ],
                            'asker': None,
                            'approval': {
                                'tool': 'future_tool',
                                'action': 'future_action',
                                'subject': 'something',
                                'reason': 'new permission check',
                                'diff': None,
                            },
                            'needs_user_approval': True,
                        },
                    }
                )
                hub = served.web.service.hub
                hub.send(hub.connected(), payload)
                received: QuestionAsked | None = None
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    async for message in messages:
                        if isinstance(message, QuestionAsked):
                            received = message
                            break
                    await asked_seen.wait()
            assert received is not None
            approval = received.questions.approval
            assert approval is not None and approval.action == 'future_action'
            assert await view.wait(timeout=READINESS_WAIT_TIMEOUT) == 'asking'
            view_approval = view.questions['req-future'].approval
            assert view_approval is not None and view_approval.action == 'future_action'
            # The stream stays alive after the unknown value: closing the question returns the view to idle.
            hub.send(hub.connected(), json.dumps({'type': 'question_closed', 'id': 'req-future'}))
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await closed_seen.wait()
            assert await view.wait(timeout=READINESS_WAIT_TIMEOUT) == 'idle'
            assert not view.closed
            group.cancel_scope.cancel()


async def test_unknown_wire_enum_values_do_not_crash_stream(tmp_path: Path) -> None:
    """Unknown string values in sibling open wire enums survive `WebClient.messages()` and `SessionView.follow()`."""
    frames: list[dict[str, object]] = [
        {'type': 'item', 'item': {'id': 'i-future', 'kind': 'future_kind', 'state': 'future_state'}},
        {
            'type': 'sub_call',
            'id': 'i-future',
            'call': {'id': 'c-1', 'name': 'sub', 'args': '{}', 'state': 'future_sub_state'},
        },
        {'type': 'sub_call_done', 'id': 'i-future', 'call_id': 'c-1', 'text': 'ok', 'state': 'future_sub_done'},
        {'type': 'tool_done', 'id': 'i-future', 'text': 'done', 'state': 'future_done'},
        {'type': 'dialog', 'dialog': {'id': 'd-future', 'kind': 'future_dialog', 'title': 'Future'}},
        {'type': 'dialog_closed', 'id': 'd-future'},
        {
            'type': 'live',
            'sessions': [{'id': 's-1', 'state': 'future_live', 'title': None, 'workspace': '/w'}],
        },
        {'type': 'status', 'status': {'model': 'test', 'activity': '', 'permissions': 'future_mode'}},
        {
            'type': 'task',
            'task': {
                'id': 't-1',
                'parent_id': None,
                'agent': 'helper',
                'model': None,
                'prompt': 'do work',
                'status': 'future_task_status',
                'outcome': 'future_task_outcome',
                'started_at': '2026-01-01T00:00:00Z',
                'finished_at': None,
                'background': False,
                'resumable': False,
                'activity': '',
                'usage': {},
            },
        },
        {
            'type': 'notice',
            'text': 'fork note',
            'level': 'future_level',
            'fork': {
                'id': 1,
                'model': 'test',
                'prompt': 'p',
                'status': 'future_fork_status',
                'elapsed': 1.0,
                'session_id': None,
            },
        },
        {'type': 'queue', 'queue': [{'id': 'q-1', 'text': 'hi', 'kind': 'future_input'}]},
        {'type': 'turn_ended', 'outcome': 'future_outcome'},
    ]
    async with serving(Agent(TestModel()), tmp_path) as served:
        view = _WatchingView(served.client)
        ended_seen = view.watch(TurnEnded)
        async with anyio.create_task_group() as group:
            group.start_soon(view.follow)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await view.ready()
            async with served.client.messages() as messages:
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await anext(messages)
                hub = served.web.service.hub
                for frame in frames:
                    hub.send(hub.connected(), json.dumps(frame))
                seen: dict[type[object], object] = {}
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    async for message in messages:
                        seen[type(message)] = message
                        if isinstance(message, TurnEnded):
                            break
                    await ended_seen.wait()

            item_added = seen[ItemAdded]
            assert isinstance(item_added, ItemAdded)
            assert (item_added.item.kind, item_added.item.state) == ('future_kind', 'future_state')
            sub_added = seen[SubCallAdded]
            assert isinstance(sub_added, SubCallAdded)
            assert sub_added.call.state == 'future_sub_state'
            sub_done = seen[SubCallDone]
            assert isinstance(sub_done, SubCallDone)
            assert sub_done.state == 'future_sub_done'
            tool_done = seen[ToolDone]
            assert isinstance(tool_done, ToolDone)
            assert tool_done.state == 'future_done'
            dialog_opened = seen[DialogOpened]
            assert isinstance(dialog_opened, DialogOpened)
            assert dialog_opened.dialog.kind == 'future_dialog'
            live_changed = seen[LiveChanged]
            assert isinstance(live_changed, LiveChanged)
            assert live_changed.sessions[0].state == 'future_live'
            status_changed = seen[StatusChanged]
            assert isinstance(status_changed, StatusChanged)
            assert status_changed.status.permissions == 'future_mode'
            task_changed = seen[TaskChanged]
            assert isinstance(task_changed, TaskChanged)
            assert (task_changed.task.status, task_changed.task.outcome) == (
                'future_task_status',
                'future_task_outcome',
            )
            notice = seen[Notice]
            assert isinstance(notice, Notice)
            assert notice.level == 'future_level'
            assert notice.fork is not None
            assert notice.fork.status == 'future_fork_status'
            queue_changed = seen[QueueChanged]
            assert isinstance(queue_changed, QueueChanged)
            assert queue_changed.queue[0].kind == 'future_input'
            turn_ended = seen[TurnEnded]
            assert isinstance(turn_ended, TurnEnded)
            assert turn_ended.outcome == 'future_outcome'

            assert await view.wait(timeout=READINESS_WAIT_TIMEOUT) == 'idle'
            assert not view.closed
            assert view.last_turn is not None
            assert view.last_turn.outcome == 'future_outcome'
            assert view.items[-1].kind == 'future_kind'
            assert view.items[-1].state == 'future_done'
            assert view.items[-1].calls[0].state == 'future_sub_done'
            group.cancel_scope.cancel()


def test_snapshot_and_transcript_tolerate_unknown_wire_enums() -> None:
    """`Snapshot` and `Transcript` accept unknown open-enum strings while preserving `Item | TurnSummary` discrimination."""
    snapshot_payload: dict[str, object] = {
        'type': 'snapshot',
        'session': {'id': 's-1', 'title': 'Test', 'workspace': '/w'},
        'items': [
            {
                'id': 'i-1',
                'kind': 'future_kind',
                'state': 'future_state',
                'calls': [{'id': 'c-1', 'name': 'sub', 'args': '{}', 'state': 'future_sub'}],
            },
            {
                'id': 't-1',
                'kind': 'turn',
                'outcome': 'future_turn_outcome',
                'error': None,
                'usage': {'input_tokens': 3, 'output_tokens': 2, 'requests': 1},
                'seconds': None,
            },
        ],
        'running': False,
        'status': {'model': 'test', 'activity': '', 'permissions': 'future_mode'},
        'questions': [
            {
                'id': 'q-1',
                'questions': [],
                'approval': {
                    'tool': 'future_tool',
                    'action': 'future_action',
                    'subject': 'x',
                    'reason': 'r',
                },
                'needs_user_approval': True,
            }
        ],
        'dialogs': [{'id': 'd-1', 'kind': 'future_dialog', 'title': 'D'}],
        'theme': {'name': 'default', 'names': ['default']},
        'tasks': [
            {
                'id': 'task-1',
                'parent_id': None,
                'agent': 'a',
                'model': None,
                'prompt': 'p',
                'status': 'future_status',
                'outcome': 'future_outcome',
                'started_at': '2026-01-01T00:00:00Z',
                'finished_at': None,
                'background': False,
                'resumable': False,
                'activity': '',
                'usage': {},
            }
        ],
        'task_items': {},
        'queue': [{'id': 'qu-1', 'text': 'hi', 'kind': 'future_input'}],
    }
    snap = TypeAdapter(Snapshot).validate_json(json.dumps(snapshot_payload))
    assert isinstance(snap.items[0], Item)
    assert (snap.items[0].kind, snap.items[0].state, snap.items[0].calls[0].state) == (
        'future_kind',
        'future_state',
        'future_sub',
    )
    assert isinstance(snap.items[1], TurnSummary) and snap.items[1].outcome == 'future_turn_outcome'
    assert snap.status.permissions == 'future_mode'
    assert snap.questions[0].approval is not None and snap.questions[0].approval.action == 'future_action'
    assert snap.dialogs[0].kind == 'future_dialog'
    assert (snap.tasks[0].status, snap.tasks[0].outcome) == ('future_status', 'future_outcome')
    assert snap.queue[0].kind == 'future_input'

    transcript = TypeAdapter(Transcript).validate_json(
        json.dumps(
            {
                'id': 's-1',
                'title': 'Saved',
                'workspace': '/w',
                'openable': True,
                'items': [{'id': 'i-1', 'kind': 'future_kind', 'state': 'future_state'}],
            }
        )
    )
    assert (transcript.items[0].kind, transcript.items[0].state) == ('future_kind', 'future_state')

    # Non-string values for open wire enums are still rejected.
    bad_payload = json.loads(json.dumps(snapshot_payload))
    bad_payload['questions'][0]['approval']['action'] = 123
    with pytest.raises(ValidationError):
        TypeAdapter(Snapshot).validate_json(json.dumps(bad_payload))

    # A `kind: 'turn'` entry that fails `TurnSummary` validation must not fall back to `Item`.
    bad_turn_payload = json.loads(json.dumps(snapshot_payload))
    bad_turn_payload['items'] = [{'id': 't-bad', 'kind': 'turn', 'outcome': 'completed'}]
    with pytest.raises(ValidationError):
        TypeAdapter(Snapshot).validate_json(json.dumps(bad_turn_payload))
