"""`web.client` against the real web app: a headless shell served on loopback, in this process, driven as a page would."""

import io
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import anyio
import httpx
import pytest
from pydantic import TypeAdapter
from rich.console import Console
from websockets.asyncio.client import ClientConnection, connect
from websockets.protocol import State

from pydantic_ai import Agent
from pydantic_ai.capabilities import Capability
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.ask_user import AskUserAnswer
from pydantic_ai_pax.builtin_plugins.web import WebPlugin, client as web_client
from pydantic_ai_pax.builtin_plugins.web.app import FORMER_HEADER, HEADER
from pydantic_ai_pax.builtin_plugins.web.client import NOTICES, SessionView, WebClient, _error  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.builtin_plugins.web.protocol import (
    ApprovalInfo,
    Dialog,
    DialogOpened,
    DialogShown,
    Item,
    ItemAdded,
    MenuEdited,
    Notice,
    Option,
    PluginsChanged,
    QuestionAsked,
    QuestionClosed,
    QuestionInfo,
    Questions,
    QueueChanged,
    QueuedItem,
    ServerMessage,
    Snapshot,
    TitleChanged,
    TurnEnded,
    TurnStarted,
    dump,
    dump_session,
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


async def test_a_cancelled_stream_closes_its_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#18611: a caller cancelled while reading still closes the WebSocket before `messages` returns.

    Otherwise the cancellation also cut `close` short, and the open socket was garbage-collected in a later test.
    """
    opened: list[ClientConnection] = []

    class Recording(connect):
        async def __aenter__(self) -> ClientConnection:
            connection = await super().__aenter__()
            opened.append(connection)
            return connection

    monkeypatch.setattr(web_client, 'connect', Recording)
    async with serving(Agent(TestModel()), tmp_path) as served:
        with anyio.CancelScope() as scope:
            async with served.client.messages() as stream:
                assert isinstance(await anext(stream), Snapshot)
                scope.cancel()
                await anyio.sleep(0)
        # Checked before anything else runs: the closing handshake finished despite the cancellation.
        assert opened[-1].state is State.CLOSED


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
    workspaces = PluginSettings(id='worktrees', factory='pydantic_ai_pax.builtin_plugins.workspaces')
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


async def test_requests_carry_the_token_under_both_header_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """So a Pax from before the `pax` name, which reads only the former header, still lets the client in.

    Only the headers `WebClient` builds are checked: no model or provider request is involved.
    """
    sent: list[httpx.Request] = []

    async def send(self: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> httpx.Response:
        sent.append(request)
        return httpx.Response(409, json={'detail': 'Busy.'}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, 'send', send)
    with pytest.raises(RuntimeError, match='Pax answered 409'):
        await WebClient(url='http://127.0.0.1:1/', token='x').state()
    [request] = sent
    assert (request.headers[HEADER], request.headers[FORMER_HEADER]) == ('x', 'x')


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


async def test_queued_input_that_leaves_the_queue_without_a_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt removed from the queue, steered into the running turn, or dropped by a switch no longer counts.

    Input another page queued counts as the server lists it. The server's messages are applied by hand, as no
    model request or recording can make it drop queued input at a chosen moment.
    """
    async with serving(Agent(TestModel()), tmp_path) as served:
        view = served.view
        snapshot = await served.client.state()
        queued = QueuedItem(id='q', text='later', kind='prompt')

        async def send(text: str) -> None:
            pass

        monkeypatch.setattr(view.client, 'send', send)
        for gone in [QueueChanged(queue=[]), replace(snapshot, running=True, queue=[])]:
            view.apply(TurnStarted(item=None))
            await view.send('later')
            view.apply(QueueChanged(queue=[queued]))
            view.apply(gone)  # Removed, steered, or a conversation switch.
            view.apply(TurnEnded(outcome='completed'))
            assert await view.wait(timeout=0) == 'idle'

        # Behind a running command, which ends with `PluginsChanged`, not a turn.
        for item in [queued, QueuedItem(id='c', text='/compact', kind='command')]:
            await view.send(item.text)
            view.apply(QueueChanged(queue=[item]))
            view.apply(QueueChanged(queue=[]))
            assert await view.wait(timeout=0) == 'timeout', 'its command still runs'
            view.apply(PluginsChanged())
            assert await view.wait(timeout=0) == 'idle'

        view.apply(replace(snapshot, queue=[]))
        other = replace(queued, id='other')
        view.apply(QueueChanged(queue=[other]))
        assert await view.wait(timeout=0) == 'timeout', 'queued by another page'
        view.apply(QueueChanged(queue=[other, queued]))
        view.apply(QueueChanged(queue=[queued]))
        assert await view.wait(timeout=0) == 'timeout', 'still one queued'
        view.apply(QueueChanged(queue=[]))
        assert await view.wait(timeout=0) == 'idle'


@pytest.mark.parametrize(
    ('text', 'ended'),
    [
        ('/tmp/project/file', [TurnStarted(item=None), TurnEnded(outcome='completed')]),
        (' clear ', [PluginsChanged()]),
    ],
)
async def test_inputs_count_as_what_the_session_runs(
    text: str, ended: list[ServerMessage], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path prompt ends with its turn and bare `clear` as `/clear`: message-state handling alone, so no VCR test."""
    view = SessionView(WebClient(url='http://127.0.0.1:1/', token='x'))

    async def send(text: str) -> None:
        pass

    monkeypatch.setattr(view.client, 'send', send)
    await view.send(text)
    assert await view.wait(timeout=0) == 'timeout'
    for message in ended:
        view.apply(message)
    assert await view.wait(timeout=0) == 'idle'


def test_a_wait_dialog_shows_its_latest_text() -> None:
    """The client's message-state handling alone, with no model or provider request, so no VCR test."""
    view = SessionView(WebClient(url='http://127.0.0.1:1/', token='x'))
    view.apply(DialogOpened(dialog=Dialog(id='d', kind='wait', title='Sign in')))
    view.apply(DialogShown(id='d', text='Code: 1234'))
    view.apply(DialogShown(id='gone', text='ignored'))
    assert view.dialogs == {'d': Dialog(id='d', kind='wait', title='Sign in', shown='Code: 1234')}


async def test_messages_without_a_snapshot_or_a_prompt() -> None:
    view = SessionView(WebClient(url='http://127.0.0.1:1/', token='x'))
    view.apply(TitleChanged(title='Early'))
    assert view.session is None
    answered = [Item(id='u', kind='user', text='Go'), Item(id='a', kind='assistant', text='Done')]
    for item in answered:
        view.apply(ItemAdded(item=item))
    assert view.turn_items == answered
    view.apply(TurnStarted(item=None))  # A turn a finished delegated task woke.
    assert view.running and view.items == answered and view.turn_items == []


async def test_a_snapshot_after_a_turn_keeps_that_turns_items(tmp_path: Path) -> None:
    """A turn a peer message started has no prompt item: a snapshot after it ends keeps its items for `turn_items`.

    The view's message-state handling alone, with no model or provider request, so no VCR test.
    """
    async with serving(Agent(TestModel()), tmp_path) as served:
        snapshot = await served.client.state()
    earlier = [Item(id='u', kind='user', text='Go'), Item(id='a', kind='assistant', text='Earlier answer')]
    view = SessionView(WebClient(url='http://127.0.0.1:1/', token='x'))
    view.apply(replace(snapshot, items=earlier, running=False))
    view.apply(TurnStarted(item=None))
    view.apply(ItemAdded(item=Item(id='t', kind='tool', name='run')))
    view.apply(TurnEnded(outcome='failed'))
    ran = Item(id='h2', kind='tool', name='run')
    view.apply(replace(snapshot, items=[*earlier, ran], running=False))
    assert [item.name for item in view.turn_items] == ['run'], "not the earlier turn's answer"
    view.apply(replace(snapshot, items=[*earlier, ran], running=False))
    assert [item.name for item in view.turn_items] == ['run'], 'kept across another snapshot'
    other = replace(snapshot.session, id='other')
    view.apply(replace(snapshot, session=other, items=earlier, running=False))
    assert view.ended_turn is None and view.turn_items == earlier, 'another conversation has its own turns'


async def test_messages_that_wake_a_session_count_as_its_one_turn() -> None:
    """Two messages delivered before the turn they woke starts are read by that turn, so it alone is waited for.

    The view's message-state handling alone, with no model or provider request, so no VCR test.
    """
    view = SessionView(WebClient(url='http://127.0.0.1:1/', token='x'))
    view.sent_message('started')
    view.sent_message('started')
    view.sent_message('queued')
    assert await view.wait(timeout=0) == 'timeout'
    view.apply(TurnStarted(item=None))
    view.apply(TurnEnded(outcome='completed'))
    assert await view.wait(timeout=0) == 'idle'


async def test_unknown_approval_action_does_not_crash_client(tmp_path: Path) -> None:
    """An approval with an unknown `action` degrades cleanly instead of ending `messages()` / `SessionView.follow`."""
    questions = Questions(
        id='req-future',
        questions=[
            QuestionInfo(
                header='Approval',
                question='Allow?',
                options=[Option(label='Approve')],
            )
        ],
        approval=ApprovalInfo(
            tool='future_tool',
            action='future_action',
            subject='something',
            reason='new permission check',
        ),
        needs_user_approval=True,
    )
    async with serving(Agent(TestModel()), tmp_path) as served:
        view, hub = served.view, served.web.service.hub
        assert view.session is not None
        session_id = view.session.id
        # Mark a turn running so `view.wait()` blocks until `QuestionAsked` arrives instead of returning `'idle'`.
        view.apply(TurnStarted(item=None))
        hub.send(hub.connected(), dump_session(QuestionAsked(questions=questions), session=session_id))
        assert await view.wait(timeout=READINESS_WAIT_TIMEOUT) == 'asking'
        approval = view.questions['req-future'].approval
        assert approval is not None and approval.action == 'future_action'
        # The stream stays alive after the unknown value: closing the question and ending the turn returns to idle.
        hub.send(hub.connected(), dump_session(QuestionClosed(id='req-future'), session=session_id))
        hub.send(hub.connected(), dump_session(TurnEnded(outcome='completed'), session=session_id))
        assert await view.wait(timeout=READINESS_WAIT_TIMEOUT, ignoring=('req-future',)) == 'idle'
        assert not view.closed
        # `Snapshot` deserialization preserves unknown approval actions too.
        snapshot = replace(await served.client.state(), questions=[questions])
        decoded = TypeAdapter(Snapshot).validate_json(dump(snapshot))
        assert decoded.questions[0].approval == approval


def test_a_view_keeps_its_latest_notices() -> None:
    """Not a VCR test: the limit is local client bookkeeping, applied to messages with no provider request."""
    view = SessionView(WebClient(url='http://127.0.0.1:1/', token='token'))
    for number in range(NOTICES + 5):
        view.apply(Notice(text=str(number)))
    assert [notice.text for notice in view.notices] == [str(number) for number in range(5, NOTICES + 5)]
