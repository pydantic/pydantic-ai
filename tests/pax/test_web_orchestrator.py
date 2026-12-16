"""The web UI's orchestrator chat over HTTP and the WebSocket: its own agent, conversation, questions, and file."""

import json
import os
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from pathlib import Path
from typing import TypeVar

import anyio
import pytest
from starlette.testclient import WebSocketTestSession

from pydantic_ai import Agent, PartDeltaEvent, PartStartEvent
from pydantic_ai.exceptions import PydanticAIDeprecationWarning
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    TextPartDelta,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_pax.builtin_plugins.compaction import CompactionSettings
from pydantic_ai_pax.builtin_plugins.web.orchestrator import (
    HISTORY,
    ChatChanged,
    Orchestrator,
    read_saved,
    write_saved,
)
from pydantic_ai_pax.builtin_plugins.web.protocol import (
    PROTOCOL,
    EventTranslator,
    ItemAdded,
    OrchestratorEvent,
    OrchestratorMessage,
    OrchestratorState,
    QuestionAsked,
    Snapshot,
    ToolDone,
    TurnEnded,
    TurnStarted,
)
from pydantic_ai_pax.config import PluginSettings
from tests.harness.step_persistence._histories import (
    assert_record_less_tool_files_loaded,
    record_less_json,
    tool_files_history,
)
from tests.pax.function_models import EnteredModel
from tests.pax.test_web import TOKEN, WIRE, MakeWeb, Web, make_web, receive_until

__all__ = ('make_web',)

WORKSPACES = PluginSettings(id='worktrees', factory='pydantic_ai_pax.builtin_plugins.workspaces')
QUESTION = {'questions': [{'question': 'Make one?', 'header': 'Make', 'options': [{'label': 'Yes'}, {'label': 'No'}]}]}
EventT = TypeVar('EventT')


def prompt_of(messages: list[ModelMessage]) -> str:
    return next(
        str(part.content)
        for message in reversed(messages)
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    )


async def orchestrating(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    """The orchestrator's model: lists the workspaces and asks, works until stopped, or fails, as the prompt says."""
    prompt = prompt_of(messages)
    if 'stop' in prompt:
        yield 'Working on it'
        await anyio.sleep_forever()
    if 'fail' in prompt:
        raise RuntimeError('the model broke')
    if 'reject' in prompt:
        raise RuntimeError("Illegal header value b'Bearer malformedVALUE9f3a2b'")
    if 'hello' in prompt:
        yield 'Hello.'
        return
    step = sum(isinstance(message, ModelResponse) for message in messages)
    if step == 0:
        yield {0: DeltaToolCall(name='workspace_list', json_args='{}')}
    elif step == 1:
        yield {0: DeltaToolCall(name='ask_user_question', json_args=json.dumps(QUESTION))}
    else:
        yield 'All set.'


def orchestrated(make: MakeWeb, *, workspaces: bool = True) -> Web:
    """A web UI whose agent model, which the orchestrator uses while no default is saved, is `orchestrating`."""
    agent = Agent(FunctionModel(stream_function=orchestrating), deps_type=type(None))
    return make(agent, extra=[WORKSPACES if workspaces else WORKSPACES.model_copy(update={'enabled': False})])


def opened(socket: WebSocketTestSession) -> OrchestratorState:
    """The orchestrator chat's state, sent after the session's snapshot when the WebSocket connects."""
    receive_until(socket, Snapshot)
    return orchestrator_until(socket, OrchestratorState)[1]


def orchestrator_until(socket: WebSocketTestSession, kind: type[EventT]) -> tuple[list[OrchestratorEvent], EventT]:
    """The orchestrator chat's messages up to and including the first `kind`; the session's are skipped."""
    seen: list[OrchestratorEvent] = []
    while True:
        message = WIRE.validate_json(socket.receive_text())
        event = message.message if isinstance(message, OrchestratorMessage) else None
        seen += [] if event is None else [event]
        if isinstance(event, kind):
            return seen, event


def test_the_orchestrator_chat_streams_asks_and_is_saved(make_web: MakeWeb, tmp_path: Path) -> None:
    """A message runs the orchestrator's own agent; its tool cards stream tagged for its chat, and it asks there."""
    web_ = orchestrated(make_web)
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        assert opened(socket) == OrchestratorState(
            enabled=True, running=False, model='function::orchestrating', items=[], questions=[]
        )
        assert web_.post('/api/orchestrator/input', {'text': '  '}).status_code == 400
        assert web_.post('/api/orchestrator/input', {'text': 'What is there?'}).status_code == 204
        seen, asked = orchestrator_until(socket, QuestionAsked)
        [started] = [event for event in seen if isinstance(event, TurnStarted)]
        assert started.item is not None and started.item.text == 'What is there?'
        # With it, the history the turn starts from, as another Pax may have changed it since the page loaded.
        [starting] = [event for event in seen if isinstance(event, OrchestratorState)]
        assert starting.running and starting.items == [started.item]
        tools = [event.item for event in seen if isinstance(event, ItemAdded) and event.item.kind == 'tool']
        assert [tool.name for tool in tools] == ['workspace_list', 'ask_user_question']
        [listed] = [event for event in seen if isinstance(event, ToolDone)]
        assert listed.text == 'No workspaces yet.\nKinds: local-worktree.'
        request = asked.questions.id
        assert web_.get('/api/orchestrator/state').json()['questions'][0]['id'] == request
        # Only the orchestrator chat answers its questions: the session's route does not know them.
        assert web_.post(f'/api/questions/{request}', {'answers': None}).status_code == 404
        assert web_.post('/api/orchestrator/answer', {'id': 'nope', 'answers': None}).status_code == 404
        wrong = {'id': request, 'answers': [{'header': 'Make', 'selected': ['Maybe']}]}
        assert web_.post('/api/orchestrator/answer', wrong).status_code == 400
        right = {'id': request, 'answers': [{'header': 'Make', 'selected': ['Yes']}]}
        assert web_.post('/api/orchestrator/answer', right).status_code == 204
        _, end = orchestrator_until(socket, TurnEnded)
        assert end.outcome == 'completed' and end.usage is not None and end.usage.requests == 3
    state = web_.get('/api/orchestrator/state').json()
    assert (state['running'], [item['kind'] for item in state['items']]) == (
        False,
        ['user', 'tool', 'tool', 'assistant'],
    )
    assert state['items'][-1]['text'] == 'All set.'
    saved = tmp_path / 'state' / 'pydantic-ai-pax' / 'orchestrator.json'
    assert saved.is_file() and saved.stat().st_mode & 0o777 == 0o600
    # A restarted Pax reads the same conversation; the session's own stays empty.
    again = Orchestrator(service=web_.plugin.service)
    assert [item.kind for item in web_.portal.call(again.state).items] == ['user', 'tool', 'tool', 'assistant']
    assert web_.get('/api/state').json()['items'] == []
    # Another Pax starting a new chat starts one here too: the file is read again between turns.
    web_.portal.call(again.clear)
    assert web_.get('/api/orchestrator/state').json()['items'] == []


def test_a_conversation_it_cannot_save(make_web: MakeWeb) -> None:
    """The turn reports the failed save and leaves no temporary file; the chat keeps it until a save succeeds."""
    web_ = orchestrated(make_web)
    path = web_.plugin.service.orchestrator.path
    path.mkdir(parents=True)  # A folder where the file goes: it reads as no conversation, and cannot be replaced.
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        opened(socket)
        web_.post('/api/orchestrator/input', {'text': 'Say hello'})
        ended = orchestrator_until(socket, TurnEnded)[1]
        assert ended.outcome == 'failed' and ended.error is not None
        assert ended.error.startswith('The orchestrator chat could not be saved: ')
        assert sorted(path.parent.iterdir()) == [path.with_name(f'.{HISTORY}.lock'), path]
        kept = web_.get('/api/orchestrator/state').json()['items']
        assert [item['kind'] for item in kept] == ['user', 'assistant']
        path.rmdir()
        web_.post('/api/orchestrator/input', {'text': 'Say hello again'})
        assert orchestrator_until(socket, TurnEnded)[1].outcome == 'completed'
    assert len(web_.portal.call(Orchestrator(service=web_.plugin.service).state).items) == 4


def test_each_turn_enters_and_closes_its_model(make_web: MakeWeb) -> None:
    """The default model a turn resolves is entered for the turn and closed after it.

    Not a VCR test: a cassette records the requests sent, not whether the model was entered and closed.
    """
    model = EnteredModel(stream_function=orchestrating)
    web_ = make_web(Agent(model, deps_type=type(None)), extra=[WORKSPACES])
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        opened(socket)
        before = model.entered, model.open
        web_.post('/api/orchestrator/input', {'text': 'Say hello'})
        assert orchestrator_until(socket, TurnEnded)[1].outcome == 'completed'
    assert (model.entered - before[0], model.open) == (1, before[1])


def test_a_turn_on_a_model_name_leaves_it_to_core(make_web: MakeWeb) -> None:
    """A default model name reaches core unentered, which builds the model, so its error is the turn's."""
    web_ = make_web(Agent('nowhere:model', deps_type=type(None), defer_model_check=True), extra=[WORKSPACES])
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        opened(socket)
        web_.post('/api/orchestrator/input', {'text': 'Say hello'})
        ended = orchestrator_until(socket, TurnEnded)[1]
    assert (ended.outcome, ended.error) == ('failed', 'Unknown model: nowhere:model')


def test_stopping_failing_and_starting_over(make_web: MakeWeb, tmp_path: Path) -> None:
    web_ = orchestrated(make_web)
    orchestrator = web_.plugin.service.orchestrator
    assert web_.post('/api/orchestrator/interrupt').json() == {'interrupted': False}
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        opened(socket)
        assert web_.post('/api/orchestrator/input', {'text': 'Work until I stop you'}).status_code == 204
        orchestrator_until(socket, ItemAdded)
        busy = web_.post('/api/orchestrator/input', {'text': 'And this?'})
        assert (busy.status_code, busy.json()['detail']) == (
            409,
            'The orchestrator is still working. Wait for it, or stop it.',
        )
        assert web_.post('/api/orchestrator/clear').status_code == 409
        running = web_.get('/api/orchestrator/state').json()
        assert running['running'] and [item['kind'] for item in running['items']] == ['user', 'assistant']

        async def stop_twice() -> list[bool]:
            # Both on one tick of the loop, before the turn could end: the second stop does not cut its ending short.
            return [orchestrator.interrupt(), orchestrator.interrupt()]

        assert web_.portal.call(stop_twice) == [True, True]
        assert orchestrator_until(socket, TurnEnded)[1] == TurnEnded(outcome='cancelled')
        stopped = web_.get('/api/orchestrator/state').json()['items']
        assert stopped[0]['text'] == 'Work until I stop you', 'what ran before the stop is kept'

        assert web_.post('/api/orchestrator/input', {'text': 'Now fail'}).status_code == 204
        assert orchestrator_until(socket, TurnEnded)[1] == TurnEnded(outcome='failed', error='the model broke')

        assert web_.post('/api/orchestrator/clear').status_code == 204
        assert orchestrator_until(socket, OrchestratorState)[1].items == []
    assert not (tmp_path / 'state' / 'pydantic-ai-pax' / 'orchestrator.json').exists()

    # `/web stop` stops a running turn: no page is left to watch or answer it.
    web_.post('/api/orchestrator/input', {'text': 'Work until I stop you'})
    web_.portal.call(web_.plugin.stop)
    assert not orchestrator.running


def test_it_forgets_a_turns_parts_after_the_turn_and_on_clear(
    make_web: MakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a VCR test: no provider sends a delta at an ended turn's index, so this probes the chat's translator."""
    web_ = orchestrated(make_web)
    translators: list[EventTranslator] = []
    reset = EventTranslator.reset

    def recording(self: EventTranslator) -> None:
        translators.append(self)
        reset(self)

    monkeypatch.setattr(EventTranslator, 'reset', recording)
    stale = PartDeltaEvent(index=0, delta=TextPartDelta('stale'))
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        opened(socket)
        web_.post('/api/orchestrator/input', {'text': 'Say hello'})
        assert orchestrator_until(socket, TurnEnded)[1].outcome == 'completed'
        [translator] = translators
        assert translator.translate(stale) == [], 'the turn streamed its text at index 0'
        translator.translate(PartStartEvent(index=0, part=TextPart('')))
        assert web_.post('/api/orchestrator/clear').status_code == 204
        assert translator.translate(stale) == []


def test_a_failed_turn_hides_a_rejected_header_value(make_web: MakeWeb) -> None:
    """A header value the transport rejected and echoed does not reach the page.

    Not a VCR test: the model's failure is injected locally and no provider request is made.
    """
    web_ = orchestrated(make_web)
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        opened(socket)
        assert web_.post('/api/orchestrator/input', {'text': 'Now reject'}).status_code == 204
        assert orchestrator_until(socket, TurnEnded)[1] == TurnEnded(
            outcome='failed', error="Illegal header value '[redacted]'"
        )


def test_the_orchestrator_needs_workspaces(make_web: MakeWeb) -> None:
    """While `worktrees` is off the chat says so, and turning it on from the page lets it run.

    The committed web bundle still sends the old `workspaces` id, which the web API resolves.
    """
    web_ = orchestrated(make_web, workspaces=False)
    assert web_.get('/api/orchestrator/state').json()['enabled'] is False
    refused = web_.post('/api/orchestrator/input', {'text': 'Hi'})
    assert (refused.status_code, refused.json()['detail']) == (409, 'Turn the `worktrees` plugin on first.')
    assert web_.post('/api/plugins/workspaces/enable').status_code == 204
    assert web_.get('/api/orchestrator/state').json()['enabled'] is True


def test_the_session_agent_gets_no_workspace_tools(make_web: MakeWeb) -> None:
    """With `web` and `workspaces` on, the session's own agent has none of the orchestrator's tools."""
    offered: list[str] = []

    async def session_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        offered.extend(tool.name for tool in info.function_tools)
        yield 'Hello.'

    web_ = make_web(Agent(FunctionModel(stream_function=session_model), deps_type=type(None)), extra=[WORKSPACES])
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        running = web_.run()
        web_.post('/api/input', {'text': 'hi'})
        receive_until(socket, TurnEnded)
        web_.post('/api/input', {'text': '/exit'})
        running.result(timeout=10)
    assert 'ask_user_question' in offered
    assert not [name for name in offered if name.startswith(('workspace_', 'session_', 'sessions_'))]


def test_its_state_names_the_saved_default_model_not_the_sessions(make_web: MakeWeb) -> None:
    """The pane shows the model the orchestrator runs on: the saved default, not the session's own."""
    web_ = orchestrated(make_web)
    web_.shell.process.store.set('model', 'test')
    assert web_.get('/api/state').json()['status']['model'] == 'agent default'
    assert web_.get('/api/orchestrator/state').json()['model'] == 'test'
    # Named, not built: a saved chain since deleted still shows, and the page still connects.
    web_.shell.process.store.set('model', 'chain:gone')
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        assert opened(socket).model == 'chain:gone'


def test_a_conversation_it_cannot_read_or_without_a_model(make_web: MakeWeb) -> None:
    web_ = make_web(Agent(deps_type=type(None)), extra=[WORKSPACES])
    orchestrator = web_.plugin.service.orchestrator
    orchestrator.path.parent.mkdir(parents=True)
    orchestrator.path.write_text('not json')
    assert web_.portal.call(orchestrator.load).messages == []
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        assert opened(socket).model is None
        assert web_.post('/api/orchestrator/input', {'text': 'Hi'}).status_code == 204
        ended = orchestrator_until(socket, TurnEnded)[1]
    assert ended == TurnEnded(outcome='failed', error='Choose a model with /model first.')


def test_a_chat_saved_without_tool_file_records_loads_by_the_default_rules(tmp_path: Path) -> None:
    """A chat saved before tool results recorded their files loads them as any record-less history does."""
    path = tmp_path / HISTORY
    path.write_text(record_less_json(tool_files_history()))
    with pytest.warns(PydanticAIDeprecationWarning, match='saved before `file_positions`'):
        saved = read_saved(path)
    assert_record_less_tool_files_loaded(saved.messages)


def test_a_turn_another_clai_overtook_is_not_kept(make_web: MakeWeb) -> None:
    """A turn whose file another Pax changed meanwhile fails rather than writing over that Pax's chat."""
    web_ = orchestrated(make_web)
    other = Orchestrator(service=web_.plugin.service)
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        opened(socket)
        web_.post('/api/orchestrator/input', {'text': 'Say hello'})
        assert orchestrator_until(socket, TurnEnded)[1].outcome == 'completed'
        web_.post('/api/orchestrator/input', {'text': 'Work until I stop you'})
        orchestrator_until(socket, ItemAdded)
        web_.portal.call(other.clear)
        web_.post('/api/orchestrator/interrupt')
        ended = orchestrator_until(socket, TurnEnded)[1]
    assert ended == TurnEnded(
        outcome='failed',
        error='Another Pax process changed the orchestrator chat during this turn, so it was not kept.',
    )
    assert web_.get('/api/orchestrator/state').json()['items'] == [], "the other Pax's new chat stands"


def test_a_turn_another_process_overtook_shows_that_chat(make_web: MakeWeb) -> None:
    """The page gets the other Pax's chat in place of the dropped turn, though no message of that Pax reached it.

    Not a VCR test: `FunctionModel` drives the turn, and what it pins is the file race, not a provider's response.
    """
    web_ = orchestrated(make_web)
    path = web_.plugin.service.orchestrator.path
    other: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='From the other Pax')])]
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        opened(socket)
        web_.post('/api/orchestrator/input', {'text': 'Work until I stop you'})
        orchestrator_until(socket, ItemAdded)
        write_saved(path, other, revision=read_saved(path).revision)
        web_.post('/api/orchestrator/interrupt')
        seen, ended = orchestrator_until(socket, TurnEnded)
    assert ended.outcome == 'failed'
    *_, fresh = [event for event in seen if isinstance(event, OrchestratorState)]
    assert [item.text for item in fresh.items] == ['From the other Pax']


def test_a_save_checks_and_replaces_under_the_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A save holds the lock every Pax takes while it replaces the file, so another can't save in between.

    Not a VCR test: it pins local file locking and replacing, with no model request to record.
    """
    path = tmp_path / HISTORY
    replace = os.replace
    replaced: list[str] = []

    def replace_while_locked(source: str, target: Path) -> None:
        with closing(sqlite3.connect(tmp_path / f'.{HISTORY}.lock', timeout=0)) as other:
            with pytest.raises(sqlite3.OperationalError, match='locked'):
                other.execute('BEGIN IMMEDIATE')
        replace(source, target)
        replaced.append(source)

    monkeypatch.setattr(os, 'replace', replace_while_locked)
    write_saved(path, [ModelRequest(parts=[UserPromptPart(content='first')])], revision=None)
    assert len(replaced) == 1
    # The save that waited for the lock then finds the file changed, rather than writing over it.
    with pytest.raises(ChatChanged):
        write_saved(path, [ModelRequest(parts=[UserPromptPart(content='second')])], revision=None)
    assert prompt_of(read_saved(path).messages) == 'first'


def test_a_save_retries_a_file_another_process_holds_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows refuses to replace a file another process is reading; the save tries again rather than failing.

    Not a VCR test: it pins local file locking and replacing, with no model request to record.
    """
    path = tmp_path / HISTORY
    replace = os.replace
    refusals = iter([PermissionError('in use')])

    def sharing_violation(source: str, target: Path) -> None:
        if (refusal := next(refusals, None)) is not None:
            raise refusal
        replace(source, target)

    monkeypatch.setattr(os, 'replace', sharing_violation)
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.orchestrator._REPLACE_RETRIES', (0, 0))
    write_saved(path, [ModelRequest(parts=[UserPromptPart(content='kept')])], revision=None)
    saved = read_saved(path)
    assert prompt_of(saved.messages) == 'kept'
    # One that stays open fails the save, leaving the file as it was and no staging file.
    refusals = iter([PermissionError('in use')] * 3)
    with pytest.raises(PermissionError):
        write_saved(path, [], revision=saved.revision)
    assert read_saved(path) == saved
    assert sorted(file.name for file in tmp_path.iterdir()) == [f'.{HISTORY}.lock', HISTORY]


def test_a_save_it_cannot_lock(tmp_path: Path) -> None:
    """A lock that can't be taken fails the save as an `OSError`, which the turn reports and keeps the chat for.

    Not a VCR test: it pins local file locking and replacing, with no model request to record.
    """
    (tmp_path / f'.{HISTORY}.lock').mkdir()
    with pytest.raises(OSError, match=r'^could not lock it: '):
        write_saved(tmp_path / HISTORY, [], revision=None)


def chat_of(turns: int, chars: int) -> list[ModelMessage]:
    """A saved chat of `turns` exchanges of `chars` characters each, whose last response reports its context size."""
    chat: list[ModelMessage] = []
    for turn in range(turns):
        chat += [
            ModelRequest(parts=[UserPromptPart(content=f'hello {turn} ' + 'x' * chars)]),
            ModelResponse(
                parts=[TextPart(content='y' * chars)], usage=RequestUsage(input_tokens=(turn + 1) * chars // 2)
            ),
        ]
    return chat


def saved_after_a_turn(web_: Web, chat: list[ModelMessage]) -> list[ModelMessage]:
    path = web_.plugin.service.orchestrator.path
    write_saved(path, chat, revision=read_saved(path).revision)
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        opened(socket)
        web_.post('/api/orchestrator/input', {'text': 'Say hello'})
        assert orchestrator_until(socket, TurnEnded)[1].outcome == 'completed'
    return read_saved(path).messages


def assert_compacted(saved: list[ModelMessage], chat: list[ModelMessage]) -> None:
    """The oldest messages gave way to a truncation note; the first prompt and the new turn stayed."""
    assert len(saved) < len(chat)
    notes = [part for message in saved for part in message.parts if isinstance(part, CompactionPart)]
    assert [note.kind for note in notes] == ['truncation']
    assert prompt_of(saved[:2]).startswith('hello 0 ')
    assert prompt_of(saved) == 'Say hello'


def test_a_long_chat_is_compacted_before_it_is_saved(make_web: MakeWeb) -> None:
    """While the `compaction` plugin is off, its default threshold still bounds the orchestrator's file and context.

    Not a VCR test: a recorded chat over the default threshold would be a cassette of hundreds of thousands of
    tokens, and sliding-window compaction makes no model request of its own.
    """
    chat = chat_of(40, 20_000)
    assert_compacted(saved_after_a_turn(orchestrated(make_web), chat), chat)


def test_the_orchestrator_compacts_at_the_saved_compaction_settings(make_web: MakeWeb) -> None:
    """The `compaction` plugin's saved threshold bounds the orchestrator too, read again for each turn.

    Not a VCR test: `FunctionModel` drives the turn, and sliding-window compaction makes no model request.
    """
    compaction = PluginSettings(
        id='compaction',
        factory='pydantic_ai_pax.builtin_plugins.compaction',
        settings={'strategy': 'sliding_window', 'threshold_tokens': 50_000},
    )
    web_ = make_web(
        Agent(FunctionModel(stream_function=orchestrating), deps_type=type(None)), extra=[WORKSPACES, compaction]
    )
    chat = chat_of(10, 2_000)
    assert len(saved_after_a_turn(web_, chat)) == len(chat) + 2
    plugins = web_.plugin.service.orchestrator.host.plugins
    assert plugins is not None
    lower = CompactionSettings(strategy='sliding_window', threshold_tokens=2_000, protected_tokens=500)
    web_.portal.call(plugins.save_settings, 'compaction', lower)
    assert_compacted(saved_after_a_turn(web_, chat), chat)


def test_the_orchestrator_compacts_at_the_window_saved_for_its_model(make_web: MakeWeb) -> None:
    """A context window `/model settings` saved for the model bounds the orchestrator as it does a session.

    Not a VCR test: `FunctionModel` drives the turn, and sliding-window compaction makes no model request.
    """
    web_ = orchestrated(make_web)
    web_.shell.process.store.save_model_settings('function::orchestrating', {'context_window': 100_000})
    chat = chat_of(24, 10_000)  # Over 85% of that window, under 85% of the 200k fallback.
    assert_compacted(saved_after_a_turn(web_, chat), chat)
