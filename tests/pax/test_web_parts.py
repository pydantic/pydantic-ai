"""The `web` plugin's parts on their own: event translation, history, the answerer race, the server, and `--web`."""

import asyncio
import hashlib
import io
import json
import os
import re
import socket
import sys
import weakref
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import ParamSpec

import anyio
import httpx
import pytest
import uvicorn
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import (
    Agent,
    AgentRunResult,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    RunContext,
)
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolResultSource,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import DeferredToolRequests, Tool
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai_harness.ask_user import AskUserAnswer, AskUserRequest, AskUserResponse, Question, QuestionOption
from pydantic_ai_harness.file_system import (
    MAX_EVENT_DIFF_CHARS,
    EditFileCallPart,
    FileChangeRequestedEvent,
    FileEditedEvent,
    FileSystem,
    FileWrittenEvent,
)
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent, CommandStartedEvent
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary, SqliteSessionStore
from pydantic_ai_pax.builtin_plugins.web import (
    WebPlugin,
    channel as channel_module,
    live as live_module,
    server as server_module,
)
from pydantic_ai_pax.builtin_plugins.web.app import HEADER, ASGIApp, Receive, Scope, Send
from pydantic_ai_pax.builtin_plugins.web.dialogs import BrowserDialogs
from pydantic_ai_pax.builtin_plugins.web.live import BrowserAnswerer, Hub
from pydantic_ai_pax.builtin_plugins.web.protocol import (
    RESULT_CHARS,
    ArgsDelta,
    Diff,
    DiffAdded,
    EventTranslator,
    ForkEntry,
    ImageIds,
    Item,
    ItemAdded,
    ItemLog,
    LiveChanged,
    LiveEntry,
    Notice,
    OrchestratorMessage,
    Questions,
    ServerMessage,
    ShellDone,
    Snapshot,
    StatusChanged,
    SubCall,
    SubCallAdded,
    SubCallDone,
    SubCallOutput,
    TaskItems,
    TextDelta,
    ToolArgs,
    ToolDone,
    ToolOutput,
    TurnEnded,
    TurnStarted,
    TurnSummary,
    Usage,
    dump,
    dump_session,
    history_entries,
    history_items,
    legacy_tags,
    usage_info,
)
from pydantic_ai_pax.builtin_plugins.web.server import WebServer
from pydantic_ai_pax.builtin_plugins.web.service import Observer
from pydantic_ai_pax.cli import cli, web as web_module
from pydantic_ai_pax.cli.web import run_web
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import CommandEnd, ForkEnd, ForkInfo, PluginHost, Transcript
from pydantic_ai_pax.plugins.menus import Option
from pydantic_ai_pax.runtime.monty_cells import MontyCell
from pydantic_ai_pax.runtime.permissions import call_approval_question
from pydantic_ai_pax.runtime.sandbox_calls import SandboxCallFinishedEvent, SandboxCallStartedEvent
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime
from pydantic_ai_pax.runtime.shell_parts import ShellOutputPart
from pydantic_ai_pax.runtime.worktrees import Worktree
from pydantic_ai_pax.runtime.write_diffs import SqliteWriteDiffs, WriteDiffs
from pydantic_ai_pax.ui.rendering.status import Status
from pydantic_ai_pax.ui.rendering.usage_report import session_usage
from tests._ports import reserve_loopback_port
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.test_web import TOKEN, WIRE, MakeWeb, make_web as make_web, receive_until

REQUEST = AskUserRequest(
    questions=(
        Question(
            header='Colour', question='Which?', options=(QuestionOption(label='Red'), QuestionOption(label='Blue'))
        ),
    )
)
RED = AskUserResponse(answers=(AskUserAnswer(header='Colour', selected=('Red',)),))
BLUE = AskUserResponse(answers=(AskUserAnswer(header='Colour', selected=('Blue',)),))


def test_streamed_parts_become_items() -> None:
    translate = EventTranslator().translate
    assert translate(PartStartEvent(index=0, part=TextPart('Hel'))) == [
        ItemAdded(item=Item(id='live1', kind='assistant', text='Hel'))
    ]
    assert translate(PartDeltaEvent(index=0, delta=TextPartDelta('lo'))) == [TextDelta(id='live1', text='lo')]
    assert translate(PartStartEvent(index=1, part=ThinkingPart('Hmm'))) == [
        ItemAdded(item=Item(id='live2', kind='thinking', text='Hmm'))
    ]
    assert translate(PartDeltaEvent(index=1, delta=ThinkingPartDelta(content_delta='.'))) == [
        TextDelta(id='live2', text='.')
    ]
    # The next response restarts its indexes; its part is a new item.
    assert translate(PartStartEvent(index=0, part=TextPart(''))) == [
        ItemAdded(item=Item(id='live3', kind='assistant', text=''))
    ]
    assert translate(PartDeltaEvent(index=0, delta=TextPartDelta('x'))) == [TextDelta(id='live3', text='x')]
    assert translate(PartDeltaEvent(index=0, delta=ThinkingPartDelta(signature_delta='sig'))) == []
    assert translate(PartDeltaEvent(index=5, delta=TextPartDelta('lost'))) == []
    assert translate(PartStartEvent(index=2, part=ToolCallPart('shell', '{}'))) == []
    assert translate(PartStartEvent(index=3, part=NativeToolCallPart('web_search', {}))) == []
    assert translate(PartDeltaEvent(index=2, delta=ToolCallPartDelta(args_delta='{'))) == []


def test_tool_calls_results_shell_output_and_diffs() -> None:
    translate = EventTranslator().translate
    call = ToolCallPart('shell', {'command': 'ls'}, tool_call_id='c1')
    assert translate(FunctionToolCallEvent(part=call)) == [
        ItemAdded(item=Item(id='c1', kind='tool', name='shell', args='{"command":"ls"}', state='running'))
    ]
    assert translate(CommandStartedEvent(tool_call_id='c1', command='ls', pid=1)) == []
    assert translate(CommandOutputEvent(tool_call_id='c1', text='a.py\n')) == [ToolOutput(id='c1', text='a.py\n')]
    assert translate(CommandOutputEvent(tool_call_id=None, text='lost')) == []
    finished = CommandFinishedEvent(
        tool_call_id='c1', pid=1, output_path='o', status_path='s', exit_code=0, truncated=False, line_count=1
    )
    assert translate(finished) == [ShellDone(id='c1', exit_code=0)]
    assert translate(FunctionToolResultEvent(part=ToolReturnPart('shell', 'a.py', tool_call_id='c1'))) == [
        ToolDone(id='c1', text='a.py', state='done')
    ]
    retry = ToolReturnPart('shell', 'bad arguments', tool_call_id='c2', outcome='retried')
    [failed] = translate(FunctionToolResultEvent(part=retry))
    assert isinstance(failed, ToolDone) and failed.state == 'error' and 'bad arguments' in failed.text

    edited = FileEditedEvent(
        tool_call_id='e1', path='a.py', root_dir='/w', content_hash='h', diff='-a\n+b', truncated=False
    )
    assert translate(edited) == [DiffAdded(id='e1', diff=Diff(path='a.py', diff='-a\n+b'))]
    assert (
        translate(
            FileEditedEvent(tool_call_id=None, path='a.py', root_dir='/w', content_hash='h', diff='', truncated=False)
        )
        == []
    )

    def write(call_id: str, *, cancelled: bool = False) -> FileChangeRequestedEvent:
        return FileChangeRequestedEvent(
            tool_call_id=call_id,
            path='n.py',
            root_dir='/w',
            operation='write',
            diff='+new',
            truncated=False,
            cancelled=cancelled,
        )

    assert translate(write('w1')) == []
    assert translate(FileWrittenEvent(tool_call_id='w1', path='n.py', root_dir='/w', content_hash='h')) == [
        DiffAdded(id='w1', diff=Diff(path='n.py', diff='+new'))
    ]
    translate(write('w2', cancelled=True))
    assert translate(FileWrittenEvent(tool_call_id='w2', path='n.py', root_dir='/w', content_hash='h')) == []
    assert translate(FileWrittenEvent(tool_call_id='w3', path='n.py', root_dir='/w', content_hash='h')) == []
    assert translate(FileWrittenEvent(tool_call_id=None, path='n.py', root_dir='/w', content_hash='h')) == []
    edit_request = FileChangeRequestedEvent(
        tool_call_id='e2', path='a.py', root_dir='/w', operation='edit', diff='', truncated=False
    )
    assert translate(edit_request) == []


def test_a_write_diff_follows_its_root_dir() -> None:
    """One call writing the same relative path under two roots shows each root's diff.

    Not a VCR test: event translation is in-process with no model request.
    """
    translate = EventTranslator().translate
    for root in ('/a', '/b'):
        request = FileChangeRequestedEvent(
            tool_call_id='w', path='n.py', root_dir=root, operation='write', diff=f'+{root}', truncated=False
        )
        assert translate(request) == []
    for root in ('/a', '/b'):
        assert translate(FileWrittenEvent(tool_call_id='w', path='n.py', root_dir=root, content_hash='h')) == [
            DiffAdded(id='w', diff=Diff(path='n.py', diff=f'+{root}'))
        ]
    assert translate(FileWrittenEvent(tool_call_id='w', path='n.py', root_dir='/c', content_hash='h')) == []


def test_a_run_code_cell_streams_with_its_sandbox_calls() -> None:
    """Code mode runs a cell's calls while the model still writes it, so the cell shows from its first token."""
    translate = EventTranslator().translate
    start = PartStartEvent(index=0, part=ToolCallPart('run_code', '', tool_call_id='cell'))
    assert translate(start) == [ItemAdded(item=Item(id='cell', kind='tool', name='run_code', args='', state='running'))]
    assert translate(PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta='{"code": "ls'))) == [
        ArgsDelta(id='cell', text='{"code": "ls')
    ]
    assert translate(PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'code': 'x'}))) == []
    nested = ToolCallPart('shell', {'command': 'ls'}, tool_call_id='cell__1')
    assert translate(SandboxCallStartedEvent(call=nested)) == [
        SubCallAdded(id='cell', call=SubCall(id='cell__1', name='shell', args='{"command":"ls"}'))
    ]
    assert translate(CommandOutputEvent(tool_call_id='cell__1', text='a.py\n')) == [
        SubCallOutput(id='cell', call_id='cell__1', text='a.py\n')
    ]
    finished = SandboxCallFinishedEvent(result=ToolReturnPart('shell', 'a.py', tool_call_id='cell__1'))
    assert translate(finished) == [SubCallDone(id='cell', call_id='cell__1', text='a.py', state='done')]
    failed = SandboxCallFinishedEvent(
        result=ToolReturnPart('grep', 'no', tool_call_id='cell__spec_2', outcome='retried')
    )
    [done] = translate(failed)
    assert isinstance(done, SubCallDone) and (done.call_id, done.state) == ('cell__spec_2', 'error')
    call = ToolCallPart('run_code', {'code': 'ls'}, tool_call_id='cell')
    assert translate(FunctionToolCallEvent(part=call)) == [ToolArgs(id='cell', args='{"code":"ls"}')]
    # Events for top-level calls are not sandbox calls.
    assert translate(SandboxCallStartedEvent(call=ToolCallPart('shell', {}, tool_call_id='plain'))) == []
    top = SandboxCallFinishedEvent(result=ToolReturnPart('shell', '', tool_call_id='plain'))
    assert translate(top) == []


@pytest.mark.parametrize(('args', 'shown'), [(None, ''), ({'code': 'x'}, '{"code":"x"}'), ('{"co', '{"co')])
def test_a_streamed_cell_starts_with_its_arguments_so_far(args: str | dict[str, str] | None, shown: str) -> None:
    [added] = EventTranslator().translate(
        PartStartEvent(index=0, part=ToolCallPart('run_code', args, tool_call_id='c'))
    )
    assert isinstance(added, ItemAdded) and added.item.args == shown


def test_a_part_the_browser_does_not_show_takes_its_index_over() -> None:
    """A later response's part at an earlier cell's or text's index does not stream into that item.

    Not a VCR test: translation is in-process, and no recording reliably reuses an index this way.
    """
    translate = EventTranslator().translate
    translate(PartStartEvent(index=0, part=ToolCallPart('run_code', '', tool_call_id='cell')))
    assert translate(PartStartEvent(index=0, part=ToolCallPart('shell', '', tool_call_id='c2'))) == []
    assert translate(PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta='{"command"'))) == []
    translate(PartStartEvent(index=1, part=TextPart('hi')))
    assert translate(PartStartEvent(index=1, part=NativeToolCallPart('web_search', {}))) == []
    assert translate(PartDeltaEvent(index=1, delta=TextPartDelta('lost'))) == []


def test_reset_forgets_the_turns_parts_writes_and_cells_but_keeps_item_ids_unique() -> None:
    """Not a VCR test: translation is in-process, and what a turn leaves behind is not in any recording."""
    translator = EventTranslator()
    translate = translator.translate
    cell = ToolCallPart('run_code', '', tool_call_id='cell')
    called = FunctionToolCallEvent(part=replace(cell, args={'code': 'x'}))
    added = [ItemAdded(item=Item(id='cell', kind='tool', name='run_code', args='{"code":"x"}', state='running'))]
    translate(PartStartEvent(index=1, part=cell))
    assert translate(called) == [ToolArgs(id='cell', args='{"code":"x"}')]
    assert translate(called) == added, 'a completed cell is no longer streamed'
    assert translate(PartStartEvent(index=0, part=TextPart(''))) == [
        ItemAdded(item=Item(id='live1', kind='assistant', text=''))
    ]
    translate(PartStartEvent(index=1, part=cell))
    request = FileChangeRequestedEvent(
        tool_call_id='w1', path='n.py', root_dir='/w', operation='write', diff='+new', truncated=False
    )
    translate(request)
    translator.reset()
    assert translate(PartDeltaEvent(index=0, delta=TextPartDelta('lost'))) == []
    assert translate(FileWrittenEvent(tool_call_id='w1', path='n.py', root_dir='/w', content_hash='h')) == []
    assert translate(called) == added
    assert translate(PartStartEvent(index=0, part=TextPart(''))) == [
        ItemAdded(item=Item(id='live2', kind='assistant', text=''))
    ]


def test_the_item_log_follows_a_cell() -> None:
    log = ItemLog()
    log.apply(ItemAdded(item=Item(id='cell', kind='tool', name='run_code', state='running')))
    for message in (
        ArgsDelta(id='cell', text='{"code": '),
        ArgsDelta(id='cell', text='"ls"}'),
        SubCallAdded(id='cell', call=SubCall(id='cell__1', name='shell', args='{}')),
        SubCallOutput(id='cell', call_id='cell__1', text='out'),
        SubCallDone(id='cell', call_id='cell__1', text='done', state='done'),
        SubCallDone(id='cell', call_id='cell__9', text='unknown call', state='error'),
    ):
        log.apply(message)
    [cell] = log.items.values()
    assert cell.args == '{"code": "ls"}'
    assert cell.calls == [SubCall(id='cell__1', name='shell', args='{}', state='done', text='done', output='out')]
    log.apply(ToolArgs(id='cell', args='{"code":"ls"}'))
    assert cell.args == '{"code":"ls"}'


def test_history_items() -> None:
    long = 'x' * (RESULT_CHARS + 5)
    messages = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    [
                        'Look',
                        BinaryContent(b'png', media_type='image/png'),
                        BinaryContent(b'pdf', media_type='application/pdf'),
                    ]
                )
            ]
        ),
        ModelResponse(
            parts=[
                ThinkingPart('plan'),
                ThinkingPart(''),
                TextPart(''),
                TextPart('Reading'),
                ToolCallPart('read_file', {'path': 'a'}, tool_call_id='r1'),
                ToolCallPart('shell', {'command': 'x'}, tool_call_id='s1'),
                ToolCallPart('grep', {'pattern': 'p'}, tool_call_id='g1'),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('read_file', long, tool_call_id='r1'),
                ToolReturnPart('shell', 'no such command', tool_call_id='s1', outcome='retried'),
                ToolReturnPart('missing', 'orphan', tool_call_id='zz'),
            ]
        ),
    ]
    items = history_items(messages)
    assert [(item.kind, item.name, item.state) for item in items] == [
        ('user', '', 'done'),
        ('thinking', '', 'done'),
        ('assistant', '', 'done'),
        ('tool', 'read_file', 'done'),
        ('tool', 'shell', 'error'),
        ('tool', 'grep', 'interrupted'),
    ]
    assert (items[0].text, items[0].images) == ('Look\n[image]\n[BinaryContent]', []), 'a preview serves no images'
    image = BinaryContent(b'png', media_type='image/png')
    image_only = ModelRequest(parts=[UserPromptPart(['', image])])
    assert history_items([image_only])[0].text == '[image]', 'a prompt of images alone'
    # A live session lists its images by ID, which it serves, rather than naming them.
    ids = ImageIds()
    [listed] = history_items([image_only], image_ids=ids)
    assert (listed.text, listed.images) == ('', [hashlib.sha256(b'png').hexdigest()])
    assert history_items([image_only], image_ids=ids)[0].images == listed.images, 'from the IDs already hashed'
    assert history_items([ModelRequest(parts=[UserPromptPart('plain')])], image_ids=ids)[0].images == []
    freed = weakref.ref(image)
    del image, image_only, listed
    assert freed() is None, 'not kept alive by its ID'
    cell = MontyCell(code='x = 1', returned='{}').part()
    assert [item.text for item in history_items([ModelRequest(parts=[cell, UserPromptPart('what is x?')])])] == [
        'what is x?'
    ], 'the Monty panel shows the cell'
    typed = 'Between turns, the user ran this cell in Monty, the sandbox your `run_code` runs in: x'
    assert (
        history_items([ModelRequest(parts=[UserPromptPart([typed, BinaryContent(b'png', media_type='image/png')])])])[
            0
        ].text
        == f'{typed}\n[image]'
    )
    assert items[3].text.endswith('\n… 5 more characters') and len(items[3].text) < len(long) + 40


def test_shell_output_is_a_history_item() -> None:
    content = 'Exit code 1\n\nstdout:\nchanged\n\nstderr:\n' + 'x' * RESULT_CHARS
    items = history_items(
        [
            ModelRequest(
                parts=[
                    ShellOutputPart(
                        command='git status',
                        exit_code=1,
                        content=content,
                        source=ToolResultSource(tool_name='user_shell'),
                    ),
                ]
            )
        ]
    )
    assert [(item.kind, item.name, item.text) for item in items] == [
        ('tool', 'shell', content[:RESULT_CHARS] + f'\n… {len(content) - RESULT_CHARS} more characters'),
    ]
    assert json.loads(items[0].args) == {'command': 'git status'}
    assert items[0].exit_code == 1


def test_a_reloaded_edit_without_a_diff() -> None:
    """Edits that failed, or that a line diff cannot show, leave the browser to show their arguments."""
    huge = 'x\n' * 300
    calls = {
        'failed': {'path': 'a', 'old_text': 'a', 'new_text': 'b'},
        'malformed': {'path': 1, 'old_text': 'a', 'new_text': 'b'},
        'incomplete': {'path': 'a', 'new_text': 'b'},
        'huge': {'path': 'a', 'old_text': huge, 'new_text': huge + 'y'},
        'line feed': {'path': 'a', 'old_text': 'a\n', 'new_text': 'a'},
    }
    messages = [
        ModelResponse(parts=[EditFileCallPart('edit_file', args, tool_call_id=id) for id, args in calls.items()]),
        ModelRequest(
            parts=[
                ToolReturnPart('edit_file', 'no', tool_call_id=id, outcome='failed' if id == 'failed' else 'success')
                for id in calls
            ]
        ),
    ]
    assert [item.diffs for item in history_items(messages)] == [[], [], [], [], []]


def test_a_reloaded_write_overwrite_shows_the_live_diff(make_web: MakeWeb) -> None:
    """A reloaded `write_file` overwrite shows the live diff, rebuilt from the side store when the saved history carries none.

    Not a VCR test: `FunctionModel` drives the turn, with no provider request to record.
    """
    Path('a.py').write_text('b\n', encoding='utf-8')

    async def turns(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield 'Done.'
        else:
            yield {
                0: DeltaToolCall(
                    name='write_file',
                    json_args=json.dumps({'path': 'a.py', 'content': 'z\n'}),
                    tool_call_id='w1',
                )
            }

    async def plain_turns(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'Done.'

    web_ = make_web(Agent(FunctionModel(stream_function=turns), capabilities=[FileSystem()]))
    url = f'/ws?token={TOKEN}&protocol=2'
    with web_.client.websocket_connect(url, headers={'origin': 'http://testserver'}) as socket:
        socket.receive_text()
        running = web_.run()
        web_.post('/api/input', {'text': 'overwrite a.py'})
        messages, _ = receive_until(socket, TurnEnded)
        with web_.client.websocket_connect(url, headers={'origin': 'http://testserver'}) as reloaded:
            reloaded_snapshot = WIRE.validate_json(reloaded.receive_text())
        web_.post('/api/input', {'text': '/exit'})
        assert running.result(timeout=READINESS_WAIT_TIMEOUT) == 'exit'

    [live_diff] = [message.diff for message in messages if isinstance(message, DiffAdded) and message.id == 'w1']
    assert '-b\n+z' in live_diff.diff and not live_diff.truncated

    assert isinstance(reloaded_snapshot, Snapshot)
    [reloaded_item] = [item for item in reloaded_snapshot.items if isinstance(item, Item) and item.id == 'w1']
    assert reloaded_item.diffs == [live_diff]

    # The saved-transcript path rebuilds the same diff from the side store (populated branch).
    transcript = web_.portal.call(web_.plugin.service.transcript, web_.shell.session.summary.id)
    [transcript_item] = [item for item in transcript.items if isinstance(item, Item) and item.id == 'w1']
    assert transcript_item.diffs == [live_diff]

    round_tripped = ModelMessagesTypeAdapter.validate_json(
        ModelMessagesTypeAdapter.dump_json(web_.shell.session.messages)
    )
    [from_json] = [item for item in history_entries(round_tripped) if isinstance(item, Item) and item.id == 'w1']
    # Retained/fetched history carries no write diff; transcripts rebuild it from the side-store cache.
    assert from_json.diffs == []
    assert web_.shell.session.write_diffs is not None
    entries = history_entries(round_tripped, write_diffs=web_.shell.session.write_diffs.committed_entries())
    [rebuilt] = [item for item in entries if isinstance(item, Item) and item.id == 'w1']
    assert rebuilt.diffs == [live_diff]

    # Resume in a fresh runtime: the side store reloads the diff, and the next turn's
    # whole-conversation rewrite does not wipe the earlier row. A second `make_web` cannot
    # share this test's tmp_path (its static dir is built once per fixture), so a fresh
    # `Session` over the same store stands in for the new runtime.
    assert web_.shell.session.conversations is not None
    conversation_id = web_.shell.session.summary.id
    database = web_.shell.session.conversations.database
    committed = web_.shell.session.write_diffs.committed_entries()
    assert SqliteWriteDiffs(database=database, conversation_id=conversation_id).load() == committed

    async def resume_and_turn() -> dict[str, tuple[str, str, bool]]:
        session = Session[None, str](
            Agent(FunctionModel(stream_function=plain_turns), capabilities=[FileSystem()]),
            deps=None,
            conversations=SqliteSessionStore(database=database),
            workspace=Path.cwd(),
        )
        session.write_diffs = WriteDiffs()
        await session.resume(conversation_id)
        assert session.write_diffs.committed_entries() == committed, 'resume loads the saved write diffs'
        await session.prompt('again')
        assert session.write_diffs.committed_entries() == committed, 'the next turn keeps the earlier diff'
        return session.write_diffs.committed_entries()

    resumed_committed = web_.portal.call(resume_and_turn)
    assert resumed_committed == committed
    assert SqliteWriteDiffs(database=database, conversation_id=conversation_id).load() == committed
    transcript = web_.portal.call(web_.plugin.service.transcript, conversation_id)
    [resumed_item] = [item for item in transcript.items if isinstance(item, Item) and item.id == 'w1']
    assert resumed_item.diffs == [live_diff], 'the earlier overwrite diff survives the resumed turn'


def test_a_reloaded_huge_write_overwrite_bounds_and_truncates_its_diff(make_web: MakeWeb) -> None:
    """A huge `write_file` overwrite persists the bounded, truncated live diff rather than an unbounded one.

    Not a VCR test: `FunctionModel` drives the turn, with no provider request to record.
    """
    # Over `_MAX_DIFF_LINE_PAIRS` (65_536) line pairs so `unified_diff` returns headers only with `truncated=True`.
    Path('big.py').write_text('old\n' * 300, encoding='utf-8')
    replacement = 'new\n' * 300

    async def turns(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield 'Done.'
        else:
            yield {
                0: DeltaToolCall(
                    name='write_file',
                    json_args=json.dumps({'path': 'big.py', 'content': replacement}),
                    tool_call_id='wbig',
                )
            }

    web_ = make_web(Agent(FunctionModel(stream_function=turns), capabilities=[FileSystem()]))
    url = f'/ws?token={TOKEN}&protocol=2'
    with web_.client.websocket_connect(url, headers={'origin': 'http://testserver'}) as socket:
        socket.receive_text()
        running = web_.run()
        web_.post('/api/input', {'text': 'overwrite big.py'})
        messages, _ = receive_until(socket, TurnEnded)
        with web_.client.websocket_connect(url, headers={'origin': 'http://testserver'}) as reloaded:
            reloaded_snapshot = WIRE.validate_json(reloaded.receive_text())
        web_.post('/api/input', {'text': '/exit'})
        assert running.result(timeout=READINESS_WAIT_TIMEOUT) == 'exit'

    [live_diff] = [message.diff for message in messages if isinstance(message, DiffAdded) and message.id == 'wbig']
    assert live_diff.truncated and len(live_diff.diff) <= MAX_EVENT_DIFF_CHARS

    assert isinstance(reloaded_snapshot, Snapshot)
    [reloaded_item] = [item for item in reloaded_snapshot.items if isinstance(item, Item) and item.id == 'wbig']
    assert reloaded_item.diffs == [live_diff]
    # The saved transcript reads the bounded diff back from the side table.
    transcript = web_.portal.call(web_.plugin.service.transcript, web_.shell.session.summary.id)
    [saved_item] = [item for item in transcript.items if isinstance(item, Item) and item.id == 'wbig']
    assert saved_item.diffs == [live_diff]


def test_a_reloaded_write_shows_its_saved_diff_only_when_it_succeeded() -> None:
    """A saved diff shows on a successful write's card, not on a failed one or a write with none saved.

    Not a VCR test: `history_items` reads hand-built messages and sends no provider request.
    """
    saved = ('a.py', '--- a/a.py\n+++ b/a.py', True)
    ids = ('ok', 'failed', 'unsaved')
    messages = [
        ModelResponse(
            parts=[ToolCallPart('write_file', {'path': 'a.py', 'content': 'b\n'}, tool_call_id=id) for id in ids]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('write_file', 'ok', tool_call_id='ok'),
                ToolReturnPart('write_file', 'no', tool_call_id='failed', outcome='failed'),
                ToolReturnPart('write_file', 'ok', tool_call_id='unsaved'),
            ]
        ),
    ]
    items = history_items(messages, write_diffs={'ok': saved, 'failed': saved})
    assert [item.diffs for item in items] == [
        [Diff(path='a.py', diff='--- a/a.py\n+++ b/a.py', truncated=True)],
        [],
        [],
    ]


def test_reloaded_shell_exit_code_reads_metadata_only() -> None:
    """`history_items` reads integer `exit_code` from `ToolReturnPart.metadata` and ignores text or malformed values."""
    cases: dict[str, tuple[str, object, int | None]] = {
        'failed': ('out\n{"pid": 1, "exit_code": 3}', {'exit_code': 3}, 3),
        'ok': ('out\n{"pid": 1, "exit_code": 0}', {'exit_code': 0}, 0),
        'running': ('out\n{"pid": 1, "exit_code": null}', {'exit_code': None}, None),
        'user-shell': ('Status: completed\n{"exit_code": 2}', None, None),
        'bool-true': ('out', {'exit_code': True}, None),
        'bool-false': ('out', {'exit_code': False}, None),
        'str-code': ('out', {'exit_code': '3'}, None),
        'float-code': ('out', {'exit_code': 3.5}, None),
        'empty-meta': ('out', {}, None),
        'non-mapping': ('out', 'exit_code=3', None),
        'list-meta': ('out', ['exit_code', 3], None),
    }
    messages = [
        ModelResponse(parts=[ToolCallPart('shell', {'command': key}, tool_call_id=key) for key in cases]),
        ModelRequest(
            parts=[
                ToolReturnPart('shell', content, tool_call_id=key, metadata=metadata)
                for key, (content, metadata, _) in cases.items()
            ]
        ),
    ]
    assert [(item.id, item.exit_code) for item in history_items(messages)] == [
        (key, expected) for key, (_, _, expected) in cases.items()
    ]


def test_live_and_reloaded_non_shell_tool_exit_code_metadata_match() -> None:
    """Any tool returning integer `exit_code` metadata gets the same `Item.exit_code` live and on reload."""
    call = ToolCallPart('run_tests', {}, tool_call_id='t1')
    result = ToolReturnPart('run_tests', '1 failed', tool_call_id='t1', metadata={'exit_code': 2})
    translator = EventTranslator()
    log = ItemLog()
    for event in (FunctionToolCallEvent(part=call), FunctionToolResultEvent(part=result)):
        for message in translator.translate(event):
            log.apply(message)
    [live_item] = log.items.values()
    [reloaded_item] = history_items([ModelResponse(parts=[call]), ModelRequest(parts=[result])])
    assert live_item.exit_code == reloaded_item.exit_code == 2


def test_history_entries_follow_each_turn_with_its_usage_as_usage_reports_it() -> None:
    """A reloaded transcript shows each saved turn's usage line, as the turn's end showed it live."""
    messages = [
        ModelRequest(parts=[UserPromptPart('one')]),
        ModelResponse(
            parts=[ToolCallPart('grep', {}, tool_call_id='g1')], usage=RequestUsage(input_tokens=10, output_tokens=2)
        ),
        ModelRequest(parts=[ToolReturnPart('grep', 'found', tool_call_id='g1')]),
        ModelResponse(parts=[TextPart('first')], usage=RequestUsage(input_tokens=20, output_tokens=3)),
        ModelRequest(parts=[UserPromptPart('two')]),
        ModelResponse(parts=[TextPart('second')], usage=RequestUsage(input_tokens=30, output_tokens=4)),
        ModelRequest(parts=[UserPromptPart('cancelled before any answer')]),
        ModelRequest(parts=[UserPromptPart('three')]),
        ModelResponse(parts=[TextPart('third')], usage=RequestUsage(input_tokens=40, output_tokens=5)),
    ]
    entries = history_entries(messages)
    assert [entry.kind for entry in entries] == [
        'user',
        'tool',
        'assistant',
        'turn',
        'user',
        'assistant',
        'turn',
        'user',
        'user',
        'assistant',
        'turn',
    ]
    summaries = [entry for entry in entries if isinstance(entry, TurnSummary)]
    assert [summary.usage for summary in summaries] == [usage_info(turn) for turn in session_usage(messages).turns]
    assert summaries[0].usage == Usage(input_tokens=30, output_tokens=5, requests=2)
    assert len({entry.id for entry in entries}) == len(entries)
    assert history_items(messages) == [entry for entry in entries if isinstance(entry, Item)]


def test_item_log_follows_what_browsers_were_sent() -> None:
    log = ItemLog()
    log.apply(ItemAdded(item=Item(id='t', kind='tool', name='shell')))
    for message in (
        ToolOutput(id='t', text='out'),
        ShellDone(id='t', exit_code=2),
        DiffAdded(id='t', diff=Diff(path='p', diff='+')),
        ToolDone(id='t', text='done', state='error'),
        TextDelta(id='missing', text='ignored'),
    ):
        log.apply(message)
    log.apply(ItemAdded(item=Item(id='a', kind='assistant', text='Hi')))
    log.apply(TextDelta(id='a', text=' there'))
    assert list(log.items.values()) == [
        Item(
            id='t',
            kind='tool',
            name='shell',
            text='done',
            state='error',
            output='out',
            exit_code=2,
            diffs=[Diff(path='p', diff='+')],
        ),
        Item(id='a', kind='assistant', text='Hi there'),
    ]
    log.clear()
    assert log.items == {}


async def test_hub_fans_out_only_while_subscribed() -> None:
    hub = Hub()
    hub.publish(Notice(text='nobody listens'))
    with hub.subscribe() as first, hub.subscribe() as second:
        assert hub.clients == 2
        hub.publish(Notice(text='hello'))
        assert (
            first.queue.get_nowait()
            == second.queue.get_nowait()
            == '{"type":"notice","text":"hello","level":"info","command":null,"usage":null,"forks":null,"fork":null}'
        )
    assert hub.clients == 0


async def test_the_browser_answers_first() -> None:
    published: list[ServerMessage] = []
    stopped = anyio.Event()

    async def terminal(request: AskUserRequest) -> AskUserResponse:
        try:
            await anyio.sleep_forever()
        finally:
            stopped.set()
        return RED  # pragma: no cover

    answerer = BrowserAnswerer(publish=lambda message, _: published.append(message), terminal=terminal)
    answers: list[AskUserResponse] = []
    asked = ''
    async with anyio.create_task_group() as group:

        async def ask() -> None:
            answers.append(await answerer(REQUEST))

        group.start_soon(ask)
        await anyio.wait_all_tasks_blocked()
        [asked] = [questions.id for questions in answerer.questions]
        assert answerer.request(asked) is REQUEST
        answerer.answer(asked, BLUE)
        with pytest.raises(LookupError, match='no longer open'):
            answerer.answer(asked, RED)
    assert answers == [BLUE] and stopped.is_set()
    assert [type(message).__name__ for message in published] == ['QuestionAsked', 'QuestionClosed']
    with pytest.raises(LookupError):
        answerer.request(asked)
    with pytest.raises(LookupError):
        answerer.answer(asked, RED)


async def test_questions_asked_at_once_are_answered_on_their_own() -> None:
    answerer = BrowserAnswerer(publish=lambda message, _: None, terminal=None)
    answers: dict[str, AskUserResponse] = {}

    async def ask(asker: str) -> None:
        answers[asker] = await answerer(replace(REQUEST, id='asked'))

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as group:
            group.start_soon(ask, 'first')
            await anyio.wait_all_tasks_blocked()
            group.start_soon(ask, 'second')
            await anyio.wait_all_tasks_blocked()
            first, second = answerer.questions
            answerer.answer(first.id, RED)
            answerer.answer(second.id, BLUE)

    assert answers == {'first': RED, 'second': BLUE}


async def test_the_terminal_answers_first() -> None:
    async def terminal(request: AskUserRequest) -> AskUserResponse:
        return RED

    answerer = BrowserAnswerer(publish=lambda message, _: None, terminal=terminal)
    assert await answerer(REQUEST) == RED
    assert answerer.questions == []


def context(conversation_id: str) -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage(), conversation_id=conversation_id)


async def test_only_the_held_conversation_reaches_the_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """A background `/fork` or delegated task runs with the plugin's capability too; the browser shows only the shell's own."""
    host = PluginHost[None](name='web', console=Console(file=io.StringIO()), settings={}, conversation=Transcript())
    plugin = WebPlugin.from_host(host)
    observer = Observer(plugin.service)
    with plugin.service.hub.subscribe() as client:
        queue = client.queue
        await observer.on_event(context('another'), event=PartStartEvent(index=0, part=TextPart('fork')))
        assert queue.empty()
        monkeypatch.setattr(channel_module, 'STATUS_INTERVAL', 0)
        await observer.on_event(
            context(host.conversation.conversation_id), event=PartStartEvent(index=0, part=TextPart('mine'))
        )
        assert '"text":"mine"' in queue.get_nowait()
        assert '"type":"status"' in queue.get_nowait()
    assert isinstance(StatusChanged(status=plugin.service.default().status()), StatusChanged)


async def test_forks_that_failed_or_were_cancelled() -> None:
    """A failed fork's notice says why, as the terminal's line does; a cancelled one has no text; a lone host has no forks."""
    host = PluginHost[None](name='web', console=Console(file=io.StringIO()), settings={}, conversation=Transcript())
    plugin = WebPlugin.from_host(host)
    fork = ForkInfo(id=2, model='test', prompt='go', status='failed', elapsed=1.5, session_id=None)
    entry = ForkEntry(id=2, model='test', prompt='go', status='failed', elapsed=1.5, session_id=None)
    with plugin.service.hub.subscribe() as client:
        await plugin.on_fork_end(ForkEnd(fork=fork, error=RuntimeError('provider down\nsecond line')))
        await plugin.on_fork_end(ForkEnd(fork=replace(fork, status='cancelled')))
        await plugin.on_command_end(CommandEnd(text='/forks', output='No forks yet.'))
        messages = [WIRE.validate_json(client.queue.get_nowait()) for _ in range(client.queue.qsize())]
    notices = [message for message in messages if isinstance(message, Notice)]
    assert notices == [
        Notice(text='RuntimeError: provider down', level='error', fork=entry),
        Notice(text='', fork=replace(entry, status='cancelled')),
        Notice(text='No forks yet.', command='/forks'),
    ]


async def test_a_failed_command_shows_a_rejected_header_value_redacted() -> None:
    """The browser's notice for a failed command hides a rejected header value, as the terminal's line does.

    Not a VCR test: it fires `on_command_end` on a local web plugin and makes no model request.
    """
    host = PluginHost[None](name='web', console=Console(file=io.StringIO()), settings={}, conversation=Transcript())
    plugin = WebPlugin.from_host(host)
    error = RuntimeError("Client failed to connect: Illegal header value b'Bearer malformedVALUE9f3a2b'")
    with plugin.service.hub.subscribe() as client:
        await plugin.on_command_end(CommandEnd(text='/mcp tools web', error=error))
        messages = [WIRE.validate_json(client.queue.get_nowait()) for _ in range(client.queue.qsize())]
    assert [message for message in messages if isinstance(message, Notice)] == [
        Notice(
            text="Client failed to connect: Illegal header value '[redacted]'", level='error', command='/mcp tools web'
        )
    ]


def test_the_browser_status_shows_the_known_window_before_a_request_measures_one() -> None:
    status = Status(context_tokens=0, model_window=200_000)
    host = PluginHost[None](
        name='web', console=Console(file=io.StringIO()), settings={}, conversation=Transcript(), status=status
    )
    channel = WebPlugin.from_host(host).service.default()
    assert (channel.status().context_tokens, channel.status().context_window) == (0, 200_000)
    status.context_window = 100_000
    assert channel.status().context_window == 100_000


def test_the_browser_activity_names_the_subagent_it_belongs_to() -> None:
    child = Status(agent='Explore [abcd1234]', activity='running: run_code')
    shown: list[Status] = [child]
    status = Status(activity='running: delegate_task', sub_agent=lambda: shown[0] if shown else None)
    host = PluginHost[None](
        name='web', console=Console(file=io.StringIO()), settings={}, conversation=Transcript(), status=status
    )
    channel = WebPlugin.from_host(host).service.default()
    channel.running = True
    assert channel.status().activity == 'running: run_code (Explore [abcd1234])'
    shown.clear()
    assert channel.status().activity == 'running: delegate_task'


async def test_runs_of_the_held_conversation_are_turns() -> None:
    """A run woken by a finished task has no prompt; a failure without a message is named by its type."""
    host = PluginHost[None](name='web', console=Console(file=io.StringIO()), settings={}, conversation=Transcript())
    plugin = WebPlugin.from_host(host)
    observer = Observer(plugin.service)

    async def fail() -> AgentRunResult[object]:
        raise RuntimeError()

    with plugin.service.hub.subscribe() as client:
        queue = client.queue
        with pytest.raises(RuntimeError):
            await observer.wrap_run(context('another'), handler=fail)
        assert queue.empty(), 'a background run is not a turn'
        with pytest.raises(RuntimeError):
            await observer.wrap_run(context(host.conversation.conversation_id), handler=fail)
        messages = [WIRE.validate_json(queue.get_nowait()) for _ in range(queue.qsize())]
    assert [message for message in messages if isinstance(message, TurnStarted | TurnEnded)] == [
        TurnStarted(item=None),
        TurnEnded(outcome='failed', error='RuntimeError'),
    ]
    assert not plugin.service.default().running


async def test_a_taken_port_is_reported() -> None:
    taken = socket.socket()
    taken.bind(('127.0.0.1', 0))
    taken.listen()
    try:
        with pytest.raises(OSError):
            WebServer.serve(lambda port: _unused, host='127.0.0.1', port=taken.getsockname()[1])
    finally:
        taken.close()


async def _unused(scope: Scope, receive: Receive, send: Send) -> None:  # pragma: no cover
    pass


async def test_a_served_port_accepts_connections_before_its_task_starts() -> None:
    """`serve` returns before uvicorn's task runs, so the socket must already listen: a connection is not refused."""
    served = WebServer.serve(lambda port: _unused, host='127.0.0.1', port=0)
    try:
        socket.create_connection(('127.0.0.1', served.port), timeout=5).close()
    finally:
        await served.stop()


async def test_an_address_taken_while_serving_is_reported() -> None:
    """Another socket on `SO_REUSEADDR` that listens first leaves `serve` without the port: it raises, not its task."""
    other = socket.socket()
    other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    other.bind(('127.0.0.1', 0))

    def app(port: int) -> ASGIApp:
        other.listen()
        return _unused

    try:
        with pytest.raises(OSError):
            WebServer.serve(app, host='127.0.0.1', port=other.getsockname()[1])
    finally:
        other.close()


async def test_stopping_a_server_whose_task_died_frees_its_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """`stop` re-raises the task's error and still closes the socket, which listens from `serve` on."""

    async def died(self: uvicorn.Server, sockets: list[socket.socket] | None = None) -> None:
        raise RuntimeError('died')

    monkeypatch.setattr(uvicorn.Server, 'serve', died)
    served = WebServer.serve(lambda port: _unused, host='127.0.0.1', port=0)
    with pytest.raises(RuntimeError, match='died'):
        await served.stop()
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(('127.0.0.1', served.port), timeout=5)


async def test_windows_keeps_its_port_exclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows' `SO_REUSEADDR` would let another program bind the same port, so it is left off there."""
    monkeypatch.setattr(server_module.sys, 'platform', 'win32')
    served = WebServer.serve(lambda port: _unused, host='127.0.0.1', port=0)
    assert served.port > 0
    await served.stop()


class _Output(io.StringIO):
    """Console output that tells when `pax --web` is ready for its user, and when it has logged a line."""

    def __init__(self) -> None:
        super().__init__()
        self.ready = anyio.Event()
        self._awaited: dict[str, anyio.Event] = {}

    def write(self, s: str) -> int:
        if 'Press Ctrl+C to quit.' in s:
            self.ready.set()
        written = super().write(s)
        for text, event in self._awaited.items():
            if text in self.getvalue():
                event.set()
        return written

    def logged(self, text: str) -> anyio.Event:
        """Set once the output holds `text`."""
        event = self._awaited.setdefault(text, anyio.Event())
        if text in self.getvalue():
            event.set()
        return event


@pytest.mark.parametrize('resume', [False, True])
async def test_run_web_serves_until_cancelled(resume: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pax --web` loads `web` for this launch unless it is enabled already, starts it, and quits on Ctrl+C."""
    opened: list[str] = []
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.open_browser', opened.append)

    store = SettingsStore(tmp_path / 'config.db')
    saved = None
    if resume:
        store.save_plugin(PluginSettings(id='web', factory='pydantic_ai_pax.builtin_plugins.web', enabled=True))
        sessions = SqliteSessionStore(database=store.path.with_name('sessions.db'))
        saved = await sessions.save(
            summary=ConversationSummary(workspace=str(Path.cwd().resolve()), title='Saved'), messages=[]
        )
    output = _Output()
    console = Console(file=output, force_terminal=False, width=200)
    with anyio.move_on_after(30):
        async with anyio.create_task_group() as group:
            group.start_soon(
                lambda: run_web(
                    settings_for=lambda project: Settings(model='test'),
                    store=store,
                    project=ProjectSettings(),
                    console=console,
                    resume=saved.id if saved else None,
                )
            )
            await output.ready.wait()
            group.cancel_scope.cancel()
    text = output.getvalue()
    assert len(opened) == 1
    assert 'Web UI running at http://127.0.0.1:' in text and 'Press Ctrl+C to quit.' in text
    assert ('Resumed Saved' in text) is resume
    assert [plugin.enabled for plugin in store.plugins() if plugin.id == 'web'] == ([True] if resume else []), (
        'nothing saved'
    )


async def test_run_web_works_in_each_sessions_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pax --web` works where a session runs: `--resume` starts in its directory, `/cd` starts one elsewhere.

    The process's working directory never changes.
    """
    opened: list[str] = []
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.open_browser', opened.append)
    launch, other = tmp_path / 'launch', tmp_path / 'other'
    launch.mkdir()
    other.mkdir()
    monkeypatch.chdir(launch)
    store = SettingsStore(tmp_path / 'config.db')
    saved = await SqliteSessionStore(database=store.path.with_name('sessions.db')).save(
        summary=ConversationSummary(workspace=str(other.resolve()), title='Elsewhere'), messages=[]
    )
    output = _Output()
    with anyio.fail_after(30):
        async with anyio.create_task_group() as group:
            group.start_soon(
                lambda: run_web(
                    settings_for=lambda project: Settings(model='test'),
                    store=store,
                    project=ProjectSettings(),
                    console=Console(file=output, force_terminal=False, width=500),
                    resume=saved.id,
                )
            )
            await output.ready.wait()
            assert Path.cwd() == launch
            found = re.search(r'(http://\S+)/\?token=(\S+)', output.getvalue())
            assert found is not None
            async with httpx.AsyncClient(base_url=found[1], headers={HEADER: found[2]}) as client:
                sent = await client.post('/api/input', json={'text': f'/cd {launch}'})
                assert sent.json() == {'menu': None}
                while 'New session in' not in output.getvalue():
                    await anyio.sleep(0.01)
            group.cancel_scope.cancel()
    assert 'Resumed Elsewhere' in output.getvalue()
    assert f'New session in {launch.resolve()}.' in output.getvalue()
    assert Path.cwd() == launch


async def test_run_web_refuses_a_session_whose_directory_is_gone(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    saved = await SqliteSessionStore(database=store.path.with_name('sessions.db')).save(
        summary=ConversationSummary(workspace=str(tmp_path / 'gone'), title='Gone'), messages=[]
    )
    with pytest.raises(ValueError, match=re.escape(f'does not exist. Session {saved.id} was saved there;')):
        await run_web(
            settings_for=lambda project: Settings(model='test'),
            store=store,
            project=ProjectSettings(),
            console=Console(file=io.StringIO()),
            resume=saved.id,
        )


async def test_run_web_reports_an_unknown_session(tmp_path: Path) -> None:
    output = io.StringIO()
    with pytest.raises(BaseExceptionGroup) as raised:
        await run_web(
            settings_for=lambda project: Settings(model='test'),
            store=SettingsStore(tmp_path / 'c.db'),
            project=ProjectSettings(
                path=tmp_path / '.clai' / 'settings.json',
                pending={'run.permissions': 'full'},
                locked=('run.request_limit',),
            ),
            console=Console(file=output, width=200),
            resume='00000000-0000-0000-0000-000000000000',
        )
    assert raised.group_contains(LookupError, match='No saved session')
    assert 'not applied until you approve them with /project approve in a Pax session: permissions' in (
        output.getvalue()
    ), 'the launch names the project settings it leaves out'
    assert "locked by your organization's managed settings: request_limit" in output.getvalue()


async def test_run_web_needs_a_session_id_to_resume(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='explicit --resume'):
        await run_web(
            settings_for=lambda project: Settings(),
            store=SettingsStore(tmp_path / 'c.db'),
            project=ProjectSettings(),
            console=Console(),
            resume='',
        )


@pytest.mark.parametrize(
    ('argv', 'error'),
    [
        (['--web', '-p', 'hi'], '--web cannot be combined'),
        (['--web', '--resume'], '--web requires an explicit --resume SESSION-ID'),
        (['--port', '8000'], '--port and --token-file need --web'),
        (['--token-file', 'token'], '--port and --token-file need --web'),
        (['--web', '--port', '70000'], '--port must be between 0 and 65535'),
    ],
)
def test_web_flag_rejects(
    argv: list[str], error: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, 'argv', ['pax', *argv])
    with pytest.raises(SystemExit):
        cli.run()
    assert error in capsys.readouterr().err


def test_web_flag_runs_the_web_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    async def fake_run_web(**kwargs: object) -> None:
        calls.append(kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr('pydantic_ai_pax.cli.web.run_web', fake_run_web)
    monkeypatch.setattr(
        sys, 'argv', ['pax', '--web', '--database', str(tmp_path / 'c.db'), '-m', 'test', '--request-limit', '7']
    )
    with pytest.raises(SystemExit) as exited:
        cli.run()
    assert exited.value.code == 130
    [call] = calls
    assert (call['resume'], call['session_id'], call['fork_session']) == (None, None, False)
    settings_for = call['settings_for']
    assert callable(settings_for)
    settings = settings_for(ProjectSettings(overrides={'model': 'openai:gpt-5', 'run.instructions': 'Be brief.'}))
    assert isinstance(settings, Settings)
    assert (settings.model, settings.instructions, settings.request_limit) == ('test', 'Be brief.', 7), (
        'launch flags still win over a project file'
    )


def test_web_flag_reads_a_private_token_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--token-file` hands `run_web` the token in a file only you can read, and `--port` the port."""
    calls: list[dict[str, object]] = []

    async def fake_run_web(**kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr('pydantic_ai_pax.cli.web.run_web', fake_run_web)
    token = tmp_path / 'token'
    token.write_text('a' * 40 + '\n')
    token.chmod(0o600)
    # Relative to where Pax was started, though `--worktree` changes directory before the file is read.
    monkeypatch.chdir(tmp_path)
    elsewhere = tmp_path / 'checkout'
    elsewhere.mkdir()

    def enter_worktree(*, name: str, headless: bool, store: object) -> Worktree:
        os.chdir(elsewhere)
        return Worktree(path=elsewhere, branch='pax-x', head='0', created=False)

    monkeypatch.setattr(cli, '_enter_worktree', enter_worktree)
    argv = ['pax', '--web', '--database', 'c.db', '--port', '4567', '--token-file', 'token', '--worktree', 'x']
    monkeypatch.setattr(sys, 'argv', argv)
    cli.run()
    [call] = calls
    assert (call['token'], call['port']) == ('a' * 40, 4567)
    argv = ['pax', '--web', '--database', str(tmp_path / 'c.db'), '--token-file', str(token)]
    monkeypatch.setattr(sys, 'argv', argv)
    for mode, text, error in (
        (0o644, 'a' * 40, 'must belong to you and be readable by you alone'),
        (0o600, 'short', 'must hold one URL-safe token of at least 32 characters'),
    ):
        token.write_text(text)
        token.chmod(mode)
        with pytest.raises(SystemExit):
            cli.run()
        assert error in capsys.readouterr().err
    token.unlink()
    with pytest.raises(SystemExit):
        cli.run()
    assert 'No such file' in capsys.readouterr().err


@pytest.mark.parametrize('launcher_token', [False, True])
async def test_run_web_on_a_launchers_port_and_token(
    launcher_token: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launcher's port replaces the saved one; with its token, Pax listens on loopback whatever the saved address,
    prints the address without the token, and opens no browser."""
    store = SettingsStore(tmp_path / 'config.db')
    saved: dict[str, JsonValue] = {'host': 'localhost', 'port': 1}
    store.save_plugin(PluginSettings(id='web', factory='pydantic_ai_pax.builtin_plugins.web', settings=saved))
    opened: list[str] = []
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.open_browser', opened.append)
    # A port bound and closed again stays free until `run_web` binds it, so another worker's port-0 server can be
    # handed it and listen first, and the request below would reach that server.
    port = reserve_loopback_port()
    token = 'b' * 43 if launcher_token else None
    output = io.StringIO()
    with anyio.fail_after(30):
        async with anyio.create_task_group() as group:
            group.start_soon(
                lambda: run_web(
                    settings_for=lambda project: Settings(model='test'),
                    store=store,
                    project=ProjectSettings(),
                    console=Console(file=output, force_terminal=False, width=500),
                    port=port,
                    token=token,
                )
            )
            while 'Press Ctrl+C' not in output.getvalue():
                await anyio.sleep(0.01)
            async with httpx.AsyncClient(trust_env=False) as client:
                headers = {HEADER: token or 'wrong'}
                state = await client.get(f'http://127.0.0.1:{port}/api/state', headers=headers)
            assert state.status_code == (200 if token else 403)
            group.cancel_scope.cancel()
    found = re.search(r'Web UI running at (http://\S+)', output.getvalue())
    assert found is not None
    if token is None:
        assert found[1].startswith(f'http://localhost:{port}/?token=') and len(opened) == 1
    else:
        assert found[1] == f'http://127.0.0.1:{port}/' and opened == []
        assert token not in output.getvalue()


_P = ParamSpec('_P')

CLI_AGENT = Agent(TestModel())
"""What `pax --web --agent tests.pax.test_web_parts:CLI_AGENT` imports."""


def test_web_flag_serves_an_agent_of_your_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pax --web --agent MODULE:ATTR` hands `run_web` that agent, keeping its own model over the saved one."""
    calls: list[dict[str, object]] = []

    async def fake_run_web(**kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr('pydantic_ai_pax.cli.web.run_web', fake_run_web)
    store = SettingsStore(tmp_path / 'c.db')
    store.set('model', 'openai:gpt-5')
    argv = ['pax', '--web', '--database', str(store.path), '--agent', 'tests.pax.test_web_parts:CLI_AGENT']
    monkeypatch.setattr(sys, 'argv', argv)
    cli.run()
    [call] = calls
    assert call['agent'] is CLI_AGENT
    settings_for = call['settings_for']
    assert callable(settings_for)
    settings = settings_for(ProjectSettings())
    assert isinstance(settings, Settings)
    assert (settings.model, settings.code_mode) == (None, False)


async def test_run_web_serves_an_agent_of_your_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pax --web --agent` runs that agent, with its tools, model and deps, loading no plugin but `web`: in the session
    Pax starts with, and in a session opened from the browser.

    Their conversations are saved, so the sidebar can resume them, as for the stock agent.
    """
    opened: list[str] = []
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.open_browser', opened.append)
    offered: list[list[str]] = []
    instructions: list[str] = []
    answered = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        offered.append(sorted(tool.name for tool in info.function_tools))
        instructions.append(info.instructions or '')
        if not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            yield {0: DeltaToolCall(name='shout', json_args='{"text": "hello"}')}
        else:
            if len(offered) == 4:
                answered.set()
            yield 'Shouted.'

    agent = Agent(FunctionModel(stream_function=respond, model_name='custom'), deps_type=object)

    shouted: list[tuple[str, object]] = []

    @agent.tool
    def shout(ctx: RunContext[object], text: str) -> str:
        """Shout `text`."""
        shouted.append((text, ctx.deps))
        return text.upper()

    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', 'openai:gpt-5')
    shells: list[SessionRuntime[object, object]] = []

    def recording(build: Callable[_P, SessionRuntime[object, object]]) -> Callable[_P, SessionRuntime[object, object]]:
        def web_session(*args: _P.args, **kwargs: _P.kwargs) -> SessionRuntime[object, object]:
            shells.append(build(*args, **kwargs))
            return shells[-1]

        return web_session

    monkeypatch.setattr(web_module, '_web_session', recording(web_module._web_session))  # pyright: ignore[reportPrivateUsage]
    output = _Output()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as group:
            group.start_soon(
                lambda: run_web(
                    settings_for=cli._settings_for(  # pyright: ignore[reportPrivateUsage]
                        store, model=None, request_limit=None, agent=True, agent_model=True
                    ),
                    store=store,
                    project=ProjectSettings(),
                    console=Console(file=output, force_terminal=False, width=500),
                    agent=agent,
                    deps='launch deps',
                )
            )
            await output.ready.wait()
            found = re.search(r'(http://\S+)/\?token=(\S+)', output.getvalue())
            assert found is not None
            async with httpx.AsyncClient(base_url=found[1], headers={HEADER: found[2]}, trust_env=False) as client:

                async def snapshot() -> Snapshot:
                    message = WIRE.validate_json((await client.get('/api/state')).content)
                    assert isinstance(message, Snapshot)
                    return message

                await client.post('/api/input', json={'text': 'Shout hello'})
                await output.logged('Done in').wait()
                state = await snapshot()
                assert [(item.kind, item.text) for item in state.items if isinstance(item, Item)] == [
                    ('user', 'Shout hello'),
                    ('tool', 'HELLO'),
                    ('assistant', 'Shouted.'),
                ]
                assert state.status.model == 'custom', "the agent's own model, not the saved one"
                # The model picker replaces the agent's model, as `/model` does in the terminal.
                await client.post('/api/model', json={'name': 'test'})
                await output.logged('Saved model. Applied.').wait()
                assert (await snapshot()).status.model == 'test'
            # A session opened from the browser is built by `live.build`, here driven in-process.
            [main] = shells
            opened_session = await main.process.live.new(directory=tmp_path)
            assert len(shells) == 2 and shells[1].agent is agent
            opened_session.send_input('Shout hello')
            await answered.wait()
            group.cancel_scope.cancel()
    # Only its own tool: the web UI adds no question tool to an agent of your own, nor any stock plugin's tools.
    assert offered == [['shout']] * 4
    # Both sessions ran the agent's own tool, once each, with the launch's deps.
    assert shouted == [('hello', 'launch deps')] * 2
    # Nor the guidance that tells the model to call it.
    assert not any('ask_user_question' in text for text in instructions)
    assert len(await SqliteSessionStore(database=store.path.with_name('sessions.db')).listing(limit=10)) == 2


async def test_run_web_asks_in_the_browser_about_your_own_agents_approvals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pax --web --agent` puts each call of the agent's `requires_approval` tools to the browser, one at a time:
    an approved call runs, and a typed answer denies it with that reason."""
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.open_browser', list[str]().append)
    returned: list[tuple[str, str]] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        returns = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if not returns:
            yield {
                0: DeltaToolCall(name='delete', json_args='{"path": "a.txt"}', tool_call_id='first'),
                1: DeltaToolCall(name='delete', json_args='{"path": "b.txt"}', tool_call_id='second'),
            }
        else:
            returned.extend((part.outcome, part.model_response_str()) for part in returns)
            yield 'Done.'

    agent = Agent(FunctionModel(stream_function=respond, model_name='custom'))
    deleted: list[str] = []

    @agent.tool_plain(requires_approval=True)
    def delete(path: str) -> str:
        """Delete `path`."""
        deleted.append(path)
        return f'Deleted {path}'

    # Each question is open in the browser once the next one is built.
    building, built = anyio.create_memory_object_stream[None](2)

    def observed(call: ToolCallPart) -> AskUserRequest:
        building.send_nowait(None)
        return call_approval_question(call)

    monkeypatch.setattr(live_module, 'call_approval_question', observed)
    store = SettingsStore(tmp_path / 'config.db')
    output = _Output()
    with building, built, anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as group:
            group.start_soon(
                lambda: run_web(
                    settings_for=cli._settings_for(  # pyright: ignore[reportPrivateUsage]
                        store, model=None, request_limit=None, agent=True, agent_model=True
                    ),
                    store=store,
                    project=ProjectSettings(),
                    console=Console(file=output, force_terminal=False, width=500),
                    agent=agent,
                )
            )
            await output.ready.wait()
            found = re.search(r'(http://\S+)/\?token=(\S+)', output.getvalue())
            assert found is not None
            async with httpx.AsyncClient(base_url=found[1], headers={HEADER: found[2]}, trust_env=False) as client:

                async def asked() -> Questions:
                    await built.receive()
                    message = WIRE.validate_json((await client.get('/api/state')).content)
                    assert isinstance(message, Snapshot)
                    [question] = message.questions
                    return question

                await client.post('/api/input', json={'text': 'Delete both'})
                first = await asked()
                assert first.approval is None
                [question] = first.questions
                assert (question.header, [option.label for option in question.options]) == (
                    'Approve?',
                    ['Approve', 'Deny'],
                )
                assert question.question == 'Run delete({"path":"a.txt"})?'
                approve = {'answers': [{'header': 'Approve?', 'selected': ['Approve']}]}
                assert (await client.post(f'/api/questions/{first.id}', json=approve)).status_code == 204
                second = await asked()
                deny = {'answers': [{'header': 'Approve?', 'custom': 'Keep b.txt'}]}
                assert (await client.post(f'/api/questions/{second.id}', json=deny)).status_code == 204
                await output.logged('Done in').wait()
            group.cancel_scope.cancel()
    assert deleted == ['a.txt']
    assert returned == [
        ('success', 'Deleted a.txt'),
        ('denied', 'The user denied this tool call, so it did not run. Their reason: Keep b.txt'),
    ]


async def test_web_leaves_approvals_alone_for_the_stock_agent() -> None:
    """With the stock agent, `web` leaves approvals as they were, for a later handler or the run's output, as before
    `pax --web --agent`. The agent of your own is covered by `test_run_web_asks_in_the_browser_about_your_own_agents_approvals`."""
    plugin = WebPlugin.from_host(PluginHost[None](name='web', console=Console(file=io.StringIO()), settings={}))
    ran: list[str] = []
    delete = Tool(lambda: ran.append('delete') or 'deleted', name='delete', requires_approval=True)
    agent = Agent(
        TestModel(call_tools=['delete']),
        deps_type=type(None),
        tools=[delete],
        output_type=[str, DeferredToolRequests],
        capabilities=plugin.get_capabilities(),
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        result = await agent.run('Delete a.txt')
    assert isinstance(result.output, DeferredToolRequests)
    assert [call.tool_name for call in result.output.approvals] == ['delete']
    assert ran == []


def test_web_flag_returns_after_the_web_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_run_web(**kwargs: object) -> None:
        await asyncio.sleep(0)

    monkeypatch.setattr('pydantic_ai_pax.cli.web.run_web', fake_run_web)
    monkeypatch.setattr(sys, 'argv', ['pax', '--web', '--database', str(tmp_path / 'c.db')])
    cli.run()


async def test_cancelling_a_browser_wait_still_closes_its_dialog() -> None:
    dialogs = BrowserDialogs(publish=lambda message: None)

    async def forever(show: Callable[[str], None]) -> None:
        await anyio.sleep_forever()

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as group:
            group.start_soon(partial(dialogs.wait, title='Signing in', description='Finish it.', task=forever))
            await anyio.wait_all_tasks_blocked()
            assert dialogs.dialogs
            group.cancel_scope.cancel()
    assert dialogs.dialogs == [], 'a cancelled wait left browsers behind its modal'


async def test_browser_dialogs_back_out_and_cancel_a_wait() -> None:
    published: list[ServerMessage] = []
    dialogs = BrowserDialogs(publish=published.append)

    async def forever(show: Callable[[str], None]) -> None:
        show('code 1')
        await asyncio.Event().wait()

    async def fails(show: Callable[[str], None]) -> None:
        raise ValueError('denied')

    waiting: list[bool] = []
    async with anyio.create_task_group() as group:

        async def wait() -> None:
            waiting.append(await dialogs.wait(title='Signing in', description='Finish it.', task=forever))

        group.start_soon(wait)
        await anyio.wait_all_tasks_blocked()
        [dialog] = dialogs.dialogs
        assert dialog.shown == 'code 1', 'a browser connecting now sees the latest text'
        # Any answer cancels a wait, and it reports that it did not finish.
        dialogs.answer(dialog.id, None)
    assert waiting == [False]
    with pytest.raises(ValueError, match='denied'):
        await dialogs.wait(title='Signing in', description='Finish it.', task=fails)

    answers: list[bool | str | None] = []
    async with anyio.create_task_group() as group:

        async def confirm() -> None:
            answers.append(await dialogs.confirm(title='Sure?', yes='Yes', no='No'))

        async def choose() -> None:
            answers.append(await dialogs.choose(title='Pick', options=[Option(value='a', label='A')]))

        group.start_soon(confirm)
        group.start_soon(choose)
        await anyio.wait_all_tasks_blocked()
        first, second = dialogs.dialogs
        dialogs.answer(first.id, 'no')
        # One already answered is left as it is; the rest back out.
        dialogs.cancel_all()
        with pytest.raises(LookupError):
            dialogs.answer(second.id, 'a')
    assert sorted(answers, key=str) == [False, None]
    assert [type(message).__name__ for message in published].count('DialogClosed') == 4


def test_wire_tags_follow_their_class_names_in_python_and_typescript() -> None:
    """Each tag is its class in snake case, as `ArgsDelta` is `args_delta`, and `protocol.ts` sends the same."""
    tags = {
        TextDelta: 'text_delta',
        SubCallAdded: 'sub_call',
        SubCallOutput: 'sub_call_output',
        SubCallDone: 'sub_call_done',
        TurnStarted: 'turn_started',
        TurnEnded: 'turn_ended',
        TaskItems: 'task_items',
    }
    assert {message: message.type for message in tags} == tags
    protocol_ts = (Path(__file__).parents[2] / 'src' / 'pydantic_ai_pax' / 'web-ui' / 'src' / 'protocol.ts').read_text()
    assert [tag for tag in tags.values() if f"{{ type: '{tag}';" not in protocol_ts] == []
    assert 'export type DelegationOutcome =' in protocol_ts
    assert 'TaskOutcome' not in protocol_ts


def test_legacy_tags_give_a_page_from_before_the_renames_the_tags_it_knows() -> None:
    delta = TextDelta(id='i1', text='hi')
    assert json.loads(legacy_tags(dump_session(delta, session='c1'))) == {
        'session': 'c1',
        'type': 'delta',
        'id': 'i1',
        'text': 'hi',
    }
    items = TaskItems(id='t1', messages=[delta, ToolOutput(id='i2', text='out')])
    assert json.loads(legacy_tags(dump(items))) == {
        'type': 'task_event',
        'id': 't1',
        'messages': [{'type': 'delta', 'id': 'i1', 'text': 'hi'}, {'type': 'tool_output', 'id': 'i2', 'text': 'out'}],
    }
    started = OrchestratorMessage(message=TurnStarted())
    assert json.loads(legacy_tags(dump(started))) == {
        'type': 'orchestrator',
        'message': {'type': 'turn_start', 'item': None},
    }
    assert json.loads(legacy_tags('{"type":"task_items","id":"t1","messages":[1]}')) == {
        'type': 'task_event',
        'id': 't1',
        'messages': [1],
    }
    output = ToolOutput(id='i2', text='"type":"text_delta"')
    for unchanged in (dump(output), dump(OrchestratorMessage(message=output))):
        assert legacy_tags(unchanged) == unchanged


def test_dump_names_the_session_of_a_per_session_message() -> None:
    """A per-session message carries its conversation ID first; a global one carries none."""
    assert json.loads(dump_session(TextDelta(id='live1', text='hi'), session='conv "1"')) == {
        'session': 'conv "1"',
        'type': 'text_delta',
        'id': 'live1',
        'text': 'hi',
    }
    live = LiveChanged(sessions=[LiveEntry(id='c1', state='queued', busy=True, title=None, workspace='/w')])
    assert json.loads(dump(live)) == {
        'type': 'live',
        'sessions': [{'id': 'c1', 'state': 'queued', 'busy': True, 'title': None, 'workspace': '/w', 'kept': False}],
    }
