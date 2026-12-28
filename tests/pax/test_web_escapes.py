"""What the web UI shows of a held call and of a project's MCP files, beside what runs or is trusted."""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent, FunctionToolCallEvent, FunctionToolResultEvent, PartDeltaEvent, PartStartEvent
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.permissions import PermissionDecision, PermissionRequest
from pydantic_ai_pax.builtin_plugins.web.live import BrowserAnswerer
from pydantic_ai_pax.builtin_plugins.web.protocol import (
    PROTOCOL,
    ApprovalInfo,
    ArgsDelta,
    Diff,
    EventTranslator,
    Item,
    ItemAdded,
    ItemLog,
    TurnEnded,
    dump,
    history_items,
)
from pydantic_ai_pax.builtin_plugins.web.workers import task_entry
from pydantic_ai_pax.mcp import PROJECT_MCP_FILE, MCPCommand, MCPServers, MCPStore, servers_menu
from pydantic_ai_pax.plugins import TaskInfo
from pydantic_ai_pax.runtime.sandbox_calls import SandboxCallStartedEvent
from pydantic_ai_pax.ui.rendering.tool_output import escape_unprintable
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.dialog_script import Back, ScriptedDialogs
from tests.pax.test_web import TOKEN, MakeWeb, make_web, receive_until

__all__ = ['make_web']

FLAG, END = '\N{WAVING BLACK FLAG}', '\N{CANCEL TAG}'


def tags(letters: str) -> str:
    return ''.join(chr(0xE0000 + ord(letter)) for letter in letters)


@pytest.mark.parametrize(
    ('written', 'shown'),
    [
        ('a\x00\x07\x0c\x1b\x7f\x85\x9bb', r'a\x00\x07\x0c\x1b\x7f\x85\x9bb'),
        ('a\rb', r'a\x0db'),
        ('a\N{ZERO WIDTH SPACE}\N{ZERO WIDTH NO-BREAK SPACE}b', r'a\u200b\ufeffb'),
        ('a\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}b', r'a\u2028\u2029b'),
        ('a\N{WORD JOINER}b', r'a\u2060b'),
        ('co\N{SOFT HYPHEN}op', r'co\xadop'),
        (FLAG + tags('usca') + END, FLAG + r'\U000e0075\U000e0073\U000e0063\U000e0061\U000e007f'),
        (FLAG + tags('gbeng'), FLAG + r'\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067'),
        (tags('gbeng') + END, r'\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f'),
        ('a' + tags('b'), r'a\U000e0062'),
    ],
)
def test_escaped_characters(written: str, shown: str) -> None:
    """Not a VCR test: a pure text function."""
    assert escape_unprintable(written) == shown


@pytest.mark.parametrize(
    'text',
    [
        'one\ntwo\r\n\tthree',
        '\N{MAN}\N{ZERO WIDTH JOINER}\N{WOMAN}\N{ZERO WIDTH JOINER}\N{GIRL}',
        'مرحبا\u061c \N{ZERO WIDTH NON-JOINER}\u200e\u200f',
        '漢字\N{IDEOGRAPHIC SPACE}かな',
        'a\N{NO-BREAK SPACE}b\N{NARROW NO-BREAK SPACE}c',
        '\N{ARABIC NUMBER SIGN}١٢ \N{ARABIC END OF AYAH}٣ \N{SYRIAC ABBREVIATION MARK}ܐ \N{KAITHI NUMBER SIGN}',
        *(FLAG + tags(region) + END for region in ('gbeng', 'gbsct', 'gbwls')),
    ],
)
def test_ordinary_text_is_unchanged(text: str) -> None:
    """Not a VCR test: a pure text function."""
    assert escape_unprintable(text) == text


UNPRINTABLE = '\N{ZERO WIDTH SPACE}\N{SOFT HYPHEN}'
SHOWN = r'\u200b\xad'


async def card_of(ask: Callable[[BrowserAnswerer], Awaitable[PermissionDecision]]) -> ApprovalInfo:
    answerer = BrowserAnswerer(publish=lambda message, session: None, terminal=None)

    async def asking() -> PermissionDecision:
        return await ask(answerer)

    task = asyncio.create_task(asking())
    await asyncio.sleep(0)
    (questions,) = answerer.questions
    answerer.reply(questions.id, None)
    await task
    assert questions.approval is not None
    return questions.approval


async def test_command_card_escapes_the_shown_copy_only() -> None:
    """Not a VCR test: the card is built from a permission request, with no model request."""
    command = f'echo {UNPRINTABLE}'
    call = ToolCallPart(f'run{UNPRINTABLE}', {'command': command}, tool_call_id='c')
    args = call.args_as_json_str().encode()
    request = PermissionRequest(call=call, action='command', subject=command, reason=f'Asks {UNPRINTABLE}')
    card = await card_of(lambda answerer: answerer.approve(request))
    assert (card.tool, card.subject, card.reason) == (f'run{SHOWN}', f'echo {SHOWN}', f'Asks {SHOWN}')
    assert call.args_as_json_str().encode() == args
    assert request.subject == command


async def test_write_card_escapes_the_diff() -> None:
    """Not a VCR test: the card is built from a permission request, with no model request."""
    path, content = f'a{UNPRINTABLE}.py', f'x = "{UNPRINTABLE}"\n'
    call = ToolCallPart('write_file', {'path': path, 'content': content}, tool_call_id='c')
    args = call.args_as_json_str().encode()
    request = PermissionRequest(call=call, action='write', subject=path, reason='Asks.')
    card = await card_of(lambda answerer: answerer.approve(request))
    assert card.diff == Diff(
        path=f'a{SHOWN}.py',
        diff=f'--- a/a{SHOWN}.py\n+++ b/a{SHOWN}.py\n@@ -0,0 +1 @@\n+x = "{SHOWN}"\n',
    )
    assert call.args_as_json_str().encode() == args


def test_call_item_carries_a_shown_copy() -> None:
    """Not a VCR test: the transcript messages are translated from events, with no model request."""
    command = f'echo {UNPRINTABLE}\n"quoted" \\ \r\n'
    call = ToolCallPart(f'run{UNPRINTABLE}', {'command': command, 'count': 1}, tool_call_id='c')
    args = call.args_as_json_str()

    (added,) = EventTranslator().translate(FunctionToolCallEvent(call))
    assert isinstance(added, ItemAdded)
    assert (added.item.name, added.item.args) == (call.tool_name, args)
    assert added.item.shown_name == f'run{SHOWN}'
    assert added.item.shown_args is not None
    assert json.loads(added.item.shown_args) == {'command': f'echo {SHOWN}\n"quoted" \\ \r\n', 'count': 1}


def test_call_item_without_unprintable_characters_has_no_shown_copy() -> None:
    """Not a VCR test: the transcript messages are translated from events, with no model request."""
    call = ToolCallPart('shell', {'command': '\N{MAN}\N{ZERO WIDTH JOINER}\N{WOMAN}'}, tool_call_id='c')
    (added,) = EventTranslator().translate(FunctionToolCallEvent(call))
    assert isinstance(added, ItemAdded)
    assert (added.item.shown_name, added.item.shown_args) == (None, None)
    assert 'shown' not in dump(added)


def test_cell_and_nested_call_carry_shown_copies() -> None:
    """Not a VCR test: the transcript messages are translated from events, with no model request."""
    code = f'await shell(command="{UNPRINTABLE}")'
    cell = ToolCallPart('run_code', {'code': code}, tool_call_id='c')
    nested = ToolCallPart('shell', {'command': UNPRINTABLE}, tool_call_id='c__1')
    translator, log = EventTranslator(), ItemLog()
    for event in (
        PartStartEvent(index=0, part=ToolCallPart('run_code', '', tool_call_id='c')),
        FunctionToolCallEvent(cell),
        SandboxCallStartedEvent(call=nested),
    ):
        for message in translator.translate(event):
            log.apply(message)

    item = log.items['c']
    (sub,) = item.calls
    assert item.args == cell.args_as_json_str()
    assert item.shown_args is not None
    assert json.loads(item.shown_args) == {'code': f'await shell(command="{SHOWN}")'}
    assert (sub.args, sub.shown_name) == (nested.args_as_json_str(), None)
    assert sub.shown_args == f'{{"command":"{json.dumps(SHOWN)[1:-1]}"}}'

    result = ToolReturnPart('run_code', 'ok', tool_call_id='c')
    for message in translator.translate(FunctionToolResultEvent(result)):
        log.apply(message)
    assert (item.state, item.args) == ('done', cell.args_as_json_str())


@pytest.mark.parametrize('size', [1, 2, 3, 5, 7, 1000])
def test_streamed_cell_never_shows_an_unprintable_character(size: int) -> None:
    """Not a VCR test: the fragments are cut at chosen points, which a recording cannot do."""
    code = f'x = "{UNPRINTABLE}\U000e0062"\nprint("\\ é \N{GRINNING FACE}")'
    for ensure_ascii in (True, False):
        args = json.dumps({'code': code}, ensure_ascii=ensure_ascii)
        translator, log = EventTranslator(), ItemLog()
        for message in translator.translate(PartStartEvent(index=0, part=ToolCallPart('run_code', '', 'c'))):
            log.apply(message)
        for start in range(0, len(args), size):
            delta = PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta=args[start : start + size]))
            for message in translator.translate(delta):
                log.apply(message)
                item = log.items['c']
                shown = item.args if item.shown_args is None else item.shown_args
                assert not re.search('\u200b|\xad|\U000e0062|\\\\u200b|(?<!\\\\)\\\\u00ad', shown.replace('\\\\', '..'))

        item = log.items['c']
        assert item.args == args
        assert item.shown_args is not None
        assert json.loads(item.shown_args) == {'code': escape_unprintable(code)}


@pytest.mark.parametrize('args', ['{"code": "a\nb', r'{"code": "\ud800 \d \u12', '{"code": "plain\\n'])
def test_streamed_cell_accepts_unfinished_or_invalid_json(args: str) -> None:
    """Not a VCR test: a model's malformed arguments cannot be recorded on demand."""
    translator = EventTranslator()
    translator.translate(PartStartEvent(index=0, part=ToolCallPart('run_code', '', 'c')))
    (message,) = translator.translate(PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta=args)))
    assert isinstance(message, ArgsDelta)
    assert message.text == args


@pytest.mark.parametrize(
    'args',
    [r'{"code":"\ud800\u200b"}', r'{"code":"\udc00\u200b"}', r'{"code":"\ud83d\ude00\u200b"}'],
    ids=['lone-high', 'lone-low', 'pair'],
)
def test_surrogate_escapes_beside_an_unprintable_character_serialize(args: str) -> None:
    """Not a VCR test: a model's surrogate escapes cannot be recorded on demand."""
    call = ToolCallPart('run_code', args, tool_call_id='c')
    (live,) = EventTranslator().translate(FunctionToolCallEvent(call))
    (reloaded,) = history_items([ModelResponse(parts=[call])])
    streamed: list[Item] = []
    # One character at a time, then all at once, which puts both escapes in one run of the string.
    for fragments in (list(args), [args]):
        translator, log = EventTranslator(), ItemLog()
        start = PartStartEvent(index=0, part=ToolCallPart('run_code', '', 'c'))
        deltas = [PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta=fragment)) for fragment in fragments]
        for event in (start, *deltas):
            for message in translator.translate(event):
                dump(message)
                log.apply(message)
        streamed.append(log.items['c'])

    assert isinstance(live, ItemAdded)
    for item in (live.item, reloaded):
        dump(ItemAdded(item=item))
        assert item.args == call.args_as_json_str()
    for item in streamed:
        dump(ItemAdded(item=item))
        assert item.args == call.args == args
        assert item.shown_args is not None
        assert r'\\u200b' in item.shown_args


def test_task_row_escapes_the_tool_name() -> None:
    """Not a VCR test: the row is built from a written task, with no model request."""
    task = TaskInfo(
        id='t',
        parent_id=None,
        agent='Explore',
        model=None,
        prompt='look',
        status='running',
        outcome=None,
        started_at=datetime.now(UTC),
        finished_at=None,
        background=False,
        backgroundable=False,
        resumable=False,
        activity=f'running: peek{UNPRINTABLE}',
        usage=RunUsage(),
    )
    assert task_entry(task).activity == f'running: peek{SHOWN}'
    assert task.activity == f'running: peek{UNPRINTABLE}'


def test_status_line_escapes_the_tool_name(make_web: MakeWeb) -> None:
    """Not a VCR test: no provider lets a test choose a tool name with these characters."""
    started, release = anyio.Event(), anyio.Event()
    name = f'peek{UNPRINTABLE}'
    tools = Capability[None]()

    @tools.tool_plain(name=name)
    async def peek() -> str:
        started.set()
        await release.wait()
        return 'seen'

    web_ = make_web(Agent(TestModel(call_tools=[name]), deps_type=type(None), capabilities=[tools]))
    with web_.client.websocket_connect(
        f'/ws?token={TOKEN}&protocol={PROTOCOL}', headers={'origin': 'http://testserver'}
    ) as socket:
        socket.receive_text()
        running = web_.run()
        web_.post('/api/input', {'text': 'peek'})
        web_.portal.call(started.wait)
        assert web_.get('/api/state').json()['status']['activity'] == f'running: peek{SHOWN}'
        assert web_.plugin.service.default().session.status.activity == f'running: {name}'
        web_.portal.call(release.set)
        receive_until(socket, TurnEnded)
        web_.post('/api/input', {'text': '/exit'})
        running.result(timeout=READINESS_WAIT_TIMEOUT)


def test_history_carries_shown_copies() -> None:
    """Not a VCR test: the items are built from a written history, with no model request."""
    finished = ToolCallPart('shell', {'command': UNPRINTABLE}, tool_call_id='a')
    unfinished = ToolCallPart('shell', {'command': UNPRINTABLE}, tool_call_id='b')
    messages = [
        ModelResponse(parts=[finished, unfinished]),
        ModelRequest(parts=[ToolReturnPart('shell', 'ok', tool_call_id='a')]),
    ]
    done, waiting = history_items(messages)
    assert (done.state, waiting.state) == ('done', 'interrupted')
    for item, call in ((done, finished), (waiting, unfinished)):
        assert item.args == call.args_as_json_str()
        assert item.shown_args == f'{{"command":"{json.dumps(SHOWN)[1:-1]}"}}'


async def test_mcp_review_escapes_the_files(tmp_path: Path) -> None:
    """Not a VCR test: the review is read from the dialog, with no model request."""
    store = MCPStore(tmp_path / 'config', workspace=tmp_path / 'repo')
    (tmp_path / 'repo' / '.git').mkdir(parents=True)
    project = tmp_path / 'repo' / PROJECT_MCP_FILE
    project.parent.mkdir(exist_ok=True)
    servers = {'team': {'type': 'stdio', 'command': 'team-server', 'args': [UNPRINTABLE]}}
    written = json.dumps({'servers': servers}, ensure_ascii=False).encode()
    written += b'\r'
    project.write_bytes(written)
    (tmp_path / 'repo' / '.mcp.json').write_text('{"mcpServers": {}}')
    dialogs = ScriptedDialogs([Back()])
    await servers_menu(MCPCommand(servers=MCPServers(store, None))).actions['trust'](dialogs)
    description = dialogs.asked[0].description
    assert f'"args": ["{SHOWN}"]' in description
    assert r'}\x0d' + '\n\n' in description
    assert '\r' not in description
    assert project.read_bytes() == written
