"""A web transcript shows the same entries whether the browser watched the turns or loaded them afterwards.

A watching browser builds its transcript from the stream: each turn's prompt from `TurnStarted`, its items from the
item messages `EventTranslator` makes, and its usage line from `TurnEnded`. A browser that connects later is sent
`history_entries` of the saved conversation instead. These two producers drifted apart one item kind at a time, so
one session here runs every kind of item message, and a new kind fails until the session emits it.
"""

import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import get_args, get_type_hints

import pytest
from pydantic import JsonValue

from pydantic_ai import Agent, ModelRequestContext, ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    NativeToolCallPart,
    NativeToolReturnPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import (
    AgentInfo,
    BuiltinToolCallsReturns,
    DeltaThinkingCalls,
    DeltaThinkingPart,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.shell import Shell
from pydantic_ai_harness.sub_agents import DelegationTask
from pydantic_ai_pax.builtin_plugins.web.protocol import (
    PROTOCOL,
    ArgsDelta,
    CompactionDone,
    CompactionSkipped,
    Diff,
    DiffAdded,
    Item,
    ItemAdded,
    ItemKind,
    ItemLog,
    ItemMessage,
    Notice,
    ServerMessage,
    SessionsChanged,
    ShellDone,
    Snapshot,
    SubCallAdded,
    SubCallDone,
    SubCallOutput,
    TextDelta,
    ToolArgs,
    ToolDone,
    ToolOutput,
    TurnEnded,
    TurnStarted,
    TurnSummary,
    history_entries,
)
from pydantic_ai_pax.config import PERMISSIONS_SETTING
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.manifests import assert_classified, union_members
from tests.pax.test_web import TOKEN, WIRE, MakeWeb, make_web as make_web, receive_until


@dataclass(frozen=True)
class Compared:
    """An `Item` field the two transcripts must agree on."""

    reason: str


@dataclass(frozen=True)
class LiveOnly:
    """An `Item` field only the watching browser fills, because the saved history does not hold it."""

    reason: str


COMPARED: dict[str, Compared] = {
    'id': Compared('a tool keeps its call ID; other items are matched by position, as each producer numbers its own'),
    'kind': Compared('what the browser renders the entry as'),
    'text': Compared('the prompt, answer, thinking or tool result the entry shows'),
    'name': Compared('the tool the card names'),
    'args': Compared('the arguments the card shows'),
    'shown_args': Compared('the arguments the card shows before the call has a result'),
    'shown_name': Compared('the tool name the card shows before the call has a result'),
    'state': Compared("the card's outcome"),
    'exit_code': Compared("a `shell` command's exit code, saved in its return metadata"),
    'diffs': Compared(
        "by each file's changed lines: a saved edit does not say where in the file it was, so a reload gives each"
        ' replacement an unnumbered hunk of its own'
    ),
    'by_user': Compared("whether a `run_code` cell is shown as the user's own"),
    'images': Compared("the prompt's images"),
    'run_id': Compared('the run Edit and Retry rewind to'),
}
KNOWN_LIVE_ONLY: dict[str, LiveOnly] = {
    'output': LiveOnly("a shell command's printout as it ran; the saved result holds what the model got back"),
    'calls': LiveOnly("the tools a `run_code` cell called from its sandbox; the saved history holds the cell's result"),
}


@dataclass(frozen=True)
class Scripted:
    """An item message the session below makes."""

    reason: str


SCRIPTED: dict[type, Scripted] = {
    ItemAdded: Scripted('every prompt, answer, thinking block and tool call'),
    TextDelta: Scripted('the answer and the thinking stream in more than one chunk'),
    ArgsDelta: Scripted("the `run_code` cell's code streams in chunks"),
    ToolArgs: Scripted("the streamed cell's complete arguments arrive with its call"),
    ToolOutput: Scripted('the `shell` command prints'),
    ShellDone: Scripted('the `shell` commands exit, one of them with a failure'),
    DiffAdded: Scripted('the edits and the write'),
    CompactionDone: Scripted('the scripted compaction finishes and replaces its running marker'),
    CompactionSkipped: Scripted('the first scripted compaction declines and clears its running marker'),
    ToolDone: Scripted('every tool returns or fails'),
    SubCallAdded: Scripted('the cell calls `lookup` and `shell` from its sandbox'),
    SubCallOutput: Scripted("the cell's `shell` call prints"),
    SubCallDone: Scripted("the cell's calls return"),
}

CALC = 'def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n'
EDITS: dict[str, dict[str, JsonValue]] = {
    'prefix.py': {
        'old_text': '    return a * b\n',
        'new_text': '    return a * b\n\n\ndef sub(a, b):\n    return a - b\n',
    },
    'deletion.py': {'old_text': '\n\ndef mul(a, b):\n    return a * b\n', 'new_text': ''},
    'replacements.py': {
        'replacements': [
            {'old_text': '    return a + b\n', 'new_text': '    return b + a\n'},
            {'old_text': 'def mul(a, b):\n', 'new_text': 'def times(a, b):\n'},
        ]
    },
}
"""Each file the first turn edits, with the edit's arguments: a line added after others, lines dropped, and two
replacements."""
TOOLS = 'use the tools'
CODE = 'write a cell'
CELL = "await lookup(query='y')\nawait shell(command='echo sub')\n"


async def turns(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls | DeltaThinkingCalls | BuiltinToolCallsReturns]:
    # Instruction baselines can follow the prompt in its request, so look the prompt up rather than take the last part.
    prompt = next((part.content for part in messages[-1].parts if isinstance(part, UserPromptPart)), None)
    if prompt == TOOLS:
        yield {0: DeltaThinkingPart(content='Planning')}
        yield {0: DeltaThinkingPart(content=' the edits.')}
        yield {
            10: NativeToolCallPart('web_search', {'query': 'x'}, 'search', provider_name='test'),
            11: NativeToolReturnPart('web_search', [{'url': 'https://example.com/'}], 'search', provider_name='test'),
        }
        yield 'Looking '
        yield 'around.'
        calls: list[tuple[str, JsonValue]] = [
            ('lookup', {'query': 'x'}),
            ('broken', {}),
            ('run_tests', {}),
            *[('edit_file', {'path': path, **args}) for path, args in EDITS.items()],
            ('write_file', {'path': 'new.py', 'content': 'new\n'}),
            ('shell', {'command': 'echo hi'}),
            ('shell', {'command': 'exit 3'}),
        ]
        yield {
            index: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id=f'call{index}')
            for index, (name, args) in enumerate(calls, start=1)
        }
    elif prompt == CODE:
        yield {0: DeltaToolCall(name='run_code', json_args='{"code": "', tool_call_id='cell')}
        for line in CELL.splitlines(keepends=True):
            yield {0: DeltaToolCall(json_args=json.dumps(line)[1:-1])}
        yield {0: DeltaToolCall(json_args='"}')}
    else:
        yield 'Done.'


def live_transcript(messages: Sequence[ServerMessage]) -> list[Item | TurnSummary]:
    """The transcript of a browser that watched `messages`.

    Item messages are applied with `ItemLog`, the server's copy of the browser's item fold. The turn messages follow
    `web-ui/src/state.ts`: a turn's prompt arrives with `TurnStarted`, and its usage line with `TurnEnded`, which also
    shows a tool still running as interrupted. The browser does the same to a sandbox call, which `compared` leaves
    out, as `calls` is live-only.
    """
    entries: list[Item | TurnSummary] = []
    log = ItemLog()
    for message in messages:
        if isinstance(message, TurnStarted):
            if message.item is not None:
                log.apply(ItemAdded(item=message.item))
        elif isinstance(message, TurnEnded):
            assert message.outcome == 'completed' and message.usage is not None
            entries += [
                replace(item, state='interrupted') if item.state == 'running' else item for item in log.items.values()
            ]
            entries.append(TurnSummary(id='', usage=message.usage))
            log.clear()
        elif isinstance(message, ItemMessage):
            log.apply(message)
    return entries


def compared(entry: Item | TurnSummary) -> Item | TurnSummary:
    """`entry` as the two transcripts are compared: by its `COMPARED` fields, its diffs by each file's changed lines."""
    if isinstance(entry, TurnSummary):
        return replace(entry, id='')
    changed: dict[str, list[str]] = {}
    for diff in entry.diffs:
        lines = [line for line in diff.diff.split('\n') if line[:1] in '+-' and line[:4] not in ('--- ', '+++ ')]
        changed.setdefault(diff.path, []).extend(lines)
    shown: dict[str, object] = {
        'id': entry.id if entry.kind == 'tool' else '',
        # A live `CompactionEndEvent` carries counts, handler, and reason not stored on a saved `CompactionPart`.
        'name': '' if entry.kind == 'compaction' else entry.name,
        'diffs': [Diff(path=path, diff='\n'.join(lines)) for path, lines in changed.items()],
    }
    unset = Item(id='', kind='tool')
    for name in KNOWN_LIVE_ONLY:
        shown[name] = getattr(unset, name)
    return replace(entry, **shown)


@pytest.mark.moves_cache_prefix(reason='`/set run.code_mode true` between the turns replaces the offered tools')
def test_a_reload_shows_what_the_turns_showed_live(make_web: MakeWeb) -> None:
    pytest.importorskip('pydantic_monty')
    assert COMPARED.keys() & KNOWN_LIVE_ONLY.keys() == set(), (
        'a field live-only for every tool is not compared: remove it from COMPARED'
    )
    assert_classified(
        (field.name for field in fields(Item)),
        {**COMPARED, **KNOWN_LIVE_ONLY},
        complete_walk=True,
        table_name='COMPARED | KNOWN_LIVE_ONLY',
    )
    assert_classified(union_members(ItemMessage), SCRIPTED, complete_walk=True, table_name='SCRIPTED')
    # The pax conftest runs each test in a fresh working directory, which is the session's workspace.
    for path in EDITS:
        Path(path).write_text(CALC, encoding='utf-8')

    class _ScriptedCompaction(AbstractCapability[object]):
        """Decline compaction on turn 1 (`CompactionSkipped`), then record a summary after `run_code` (`CompactionDone`)."""

        def __init__(self) -> None:
            self._declined = False
            self._compacted = False

        async def before_model_request(
            self, ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            if not self._declined:
                self._declined = True
                ctx.request_compaction(reason='threshold')
            elif not self._compacted and any(
                isinstance(message, ModelRequest)
                and any(isinstance(part, UserPromptPart) and part.content == CODE for part in message.parts)
                for message in ctx.messages
            ):
                if any(
                    isinstance(part, ToolReturnPart)
                    for message in ctx.messages[-1:]
                    if isinstance(message, ModelRequest)
                    for part in message.parts
                ):
                    self._compacted = True
                    ctx.request_compaction(reason='threshold')
            return request_context

        async def compact_history(self, ctx: RunContext[object], request: CompactionRequest) -> CompactionResult | None:
            if not self._compacted:
                return None
            part = CompactionPart(content='Summary of earlier work.')
            last = request.messages[-1]
            assert isinstance(last, ModelRequest)
            merged = ModelRequest(parts=[*last.parts, part], run_id=last.run_id)
            compacted = [*request.messages[:-1], merged]
            return CompactionResult(messages=compacted, part=part, handler='summarizing', kept_from=len(compacted))

    agent = Agent(
        FunctionModel(stream_function=turns),
        capabilities=[FileSystem(), Shell(tools=['shell']), _ScriptedCompaction()],
    )

    @agent.tool_plain
    def lookup(query: str) -> str:
        """Look something up."""
        return f'found {query}'

    @agent.tool_plain
    def broken() -> str:
        """A tool that asks the model to try again."""
        raise ModelRetry('try again')

    @agent.tool_plain
    def run_tests() -> ToolReturn[str]:
        """A non-shell tool that reports an exit code in metadata."""
        return ToolReturn('1 failed', metadata={'exit_code': 2})

    web_ = make_web(agent)
    # The scripted model can't review commands for `auto`, and no one answers the approvals that leaves.
    web_.shell.context.set_setting([PERMISSIONS_SETTING, 'full'])
    url = f'/ws?token={TOKEN}&protocol={PROTOCOL}'
    with web_.client.websocket_connect(url, headers={'origin': 'http://testserver'}) as socket:
        socket.receive_text()
        running = web_.run()
        web_.post('/api/input', {'text': TOOLS})
        messages, _ = receive_until(socket, TurnEnded)
        web_.post('/api/input', {'text': '/set run.code_mode true'})
        messages += receive_until(socket, Notice)[0]
        web_.post('/api/input', {'text': CODE})
        messages += receive_until(socket, TurnEnded)[0]
        receive_until(socket, SessionsChanged)
        # Deliver a settled background task report as an automated turn so `task_report` is tested live and on reload.
        web_.shell.session.delegations = web_.shell.tasks.owner
        report_record = DelegationTask(
            id='abcd1234' + '0' * 24,
            agent_name='Explore',
            prompt='check status',
            conversation_id=web_.shell.session.summary.id,
            status='finished',
            outcome='ok',
            output='Background check complete.',
            background=True,
        )
        web_.shell.tasks.owner.records[report_record.id] = report_record
        web_.shell.tasks.wake_if_waiting()
        messages += receive_until(socket, TurnEnded)[0]
        receive_until(socket, SessionsChanged)
        with web_.client.websocket_connect(url, headers={'origin': 'http://testserver'}) as reloaded:
            snapshot = WIRE.validate_json(reloaded.receive_text())
        web_.post('/api/input', {'text': '/exit'})
        assert running.result(timeout=READINESS_WAIT_TIMEOUT) == 'exit'
    assert isinstance(snapshot, Snapshot) and not snapshot.running

    unscripted = SCRIPTED.keys() - {type(message) for message in messages}
    assert not unscripted, (
        f'the session sends no {sorted(kind.__name__ for kind in unscripted)}: make `turns` send each, as its '
        '`SCRIPTED` entry says'
    )
    live = live_transcript(messages)
    reload = snapshot.items
    live_compactions = [entry for entry in live if isinstance(entry, Item) and entry.kind == 'compaction']
    reload_compactions = [entry for entry in reload if isinstance(entry, Item) and entry.kind == 'compaction']
    assert len(live_compactions) == 1
    assert live_compactions[0].name.startswith('Compacted ')
    assert live_compactions[0].name.endswith('(summary, threshold)')
    assert [entry.name for entry in reload_compactions] == ['Compacted history (summary)']
    assert any(isinstance(entry, Item) and entry.name == 'web_search (test)' for entry in reload)
    missing_kinds = set(get_args(ItemKind)) - {entry.kind for entry in reload if isinstance(entry, Item)}
    assert not missing_kinds, f'the reload shows no {sorted(missing_kinds)} item: make `turns` produce one'
    [entry_types] = get_args(get_type_hints(history_entries)['return'])
    missing_types = union_members(entry_types) - {type(entry) for entry in reload}
    assert not missing_types, (
        f'the reload has no {sorted(kind.__name__ for kind in missing_types)} entry: make `turns` produce one'
    )
    assert [compared(entry) for entry in live] == [compared(entry) for entry in reload], (
        'the reload differs from what the turns showed live: fix whichever of `EventTranslator` and '
        '`history_entries` drifted, or add the field to `KNOWN_LIVE_ONLY` with why a reload cannot show it'
    )
    # Equal transcripts prove nothing if both lost the diffs: each edit must show its changed lines live.
    edited = {
        diff.path
        for entry in live
        if isinstance(entry, Item)
        and entry.name in ('edit_file', 'write_file')
        and isinstance(shown := compared(entry), Item)
        for diff in shown.diffs
        if diff.diff
    }
    assert edited == EDITS.keys() | {'new.py'}, (
        f'live edit_file/write_file cards show changed lines for {sorted(edited)}; want exactly the edited '
        'files plus new.py'
    )

    # Each known difference still is one: a fix that lets the reload show it must drop its entry.
    pairs = [
        (seen, loaded) for seen, loaded in zip(live, reload) if isinstance(seen, Item) and isinstance(loaded, Item)
    ]
    for name in KNOWN_LIVE_ONLY:
        differs = [seen.name for seen, loaded in pairs if getattr(seen, name) != getattr(loaded, name)]
        assert differs, (
            f'`KNOWN_LIVE_ONLY[{name!r}]` no longer differs: remove it, and give the field a `COMPARED` entry with '
            'what the browser shows from it if it has none'
        )
