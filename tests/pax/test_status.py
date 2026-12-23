"""Footer accounting and terminal restoration without provider calls."""

import asyncio
import io
import re
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import cast

import anyio
import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import (
    Agent,
    CompactionEndEvent,
    CompactionRecord,
    CompactionStartEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelRequestContext,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RunContext,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    BinaryContent,
    CompactionPart,
    FilePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    NativeToolSearchCallPart,
    TextPart,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
)
from pydantic_ai.models import infer_model_profile
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.status import LinkText, Status, StatusLine, StatusLink
from pydantic_ai_pax.ui.rendering.theme import LITHIUM, MUTED, THINKING, WARNING, sgr
from tests.pax.test_app_edges import inputs


def test_estimate_includes_tool_argument_deltas() -> None:
    status = Status(model='test')
    status.observe(PartStartEvent(index=0, part=TextPart(content='abcd')))
    status.observe(PartDeltaEvent(index=1, delta=ToolCallPartDelta(args_delta='12345678')))
    assert '~3 streamed tokens' in status.text()
    assert 'context: ?' in status.text()
    status.context_tokens = 1000
    status.output_tokens = 20
    assert 'context: 1k/? tokens' in status.text()
    assert '20 output tokens' in status.text()


@pytest.mark.parametrize(
    ('used', 'window', 'expected'),
    [
        (None, None, '?/?'),
        (None, 1_000_000, '?/1m'),
        (127_846, None, '128k/?'),
        (0, 1_000_000, '0/1m'),
        (999, 1_000, '999/1k'),
        (1_000, 200_000, '1k/200k'),
        (127_846, 1_000_000, '128k/1m'),
        (128_000, 1_048_576, '128k/1m'),
        (999_499, 1_000_000, '999k/1m'),
        (999_500, 1_000_000, '1m/1m'),
        (1_500_000, 2_000_000, '1.5m/2m'),
        (250_000, 200_000, '250k/200k'),
    ],
)
def test_compact_context_usage(used: int | None, window: int | None, expected: str) -> None:
    status = Status(context_tokens=used, context_window=window)
    assert f'context: {expected} tokens' in status.text()
    assert ''.join(text for _, text in status.toolbar()) == status.text()


def test_status_marks_lower_bound_cost_and_keeps_default_unchanged() -> None:
    status = Status(model='m', cost=Decimal('0.0100'))
    assert '$0.0100' in status.text()
    assert any(role == MUTED and '$0.0100' in text for role, text in status.toolbar())
    status.cost_is_lower_bound = True
    assert '>=$0.0100' in status.text()
    assert any(role == MUTED and '>=$0.0100' in text for role, text in status.toolbar())
    status.cost = None
    assert '$' not in status.text()


async def test_retained_cost_lower_bound_survives_measured_turn_and_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class OmitFirstUsage(AbstractCapability[None]):
        responses: int = 0

        async def after_model_request(
            self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
        ) -> ModelResponse:
            self.responses += 1
            response.usage.cost = Decimal('0.01')
            if self.responses == 1:
                response.usage.unmeasured_requests = 1
            return response

    inputs(monkeypatch, ['one', '/capture', 'two', '/capture', '/new', '/capture', 'three', '/capture', '/exit'])
    shell = create_shell(
        Agent(TestModel(custom_output_text='answer'), deps_type=type(None), capabilities=[OmitFirstUsage()]),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
    )
    readings: list[tuple[Decimal | None, bool]] = []

    def capture(args: list[str]) -> str:
        readings.append((shell.status.cost, shell.status.cost_is_lower_bound))
        return ''

    shell.commands.register(Command(name='capture', description='Read cost status', handler=capture))
    await shell.run()
    assert readings == [
        (Decimal('0.01'), True),
        (Decimal('0.02'), True),
        (None, False),
        (Decimal('0.01'), False),
    ]


async def test_cost_updates_after_each_model_response_within_a_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class PriceResponses(AbstractCapability[None]):
        async def after_model_request(
            self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
        ) -> ModelResponse:
            response.usage.cost = Decimal('0.01')
            return response

    inputs(monkeypatch, ['one', '/exit'])
    agent = Agent(TestModel(custom_output_text='answer'), deps_type=type(None), capabilities=[PriceResponses()])
    readings: list[tuple[Decimal | None, bool]] = []

    @agent.tool_plain
    def probe() -> str:
        readings.append((shell.status.cost, shell.status.cost_is_lower_bound))
        return 'ok'

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
    )
    await shell.run()
    # The tool runs between the turn's two model responses; the first one's cost is already shown.
    assert readings == [(Decimal('0.01'), False)]
    assert shell.status.cost == Decimal('0.02')


def test_an_estimated_context_figure_is_marked() -> None:
    status = Status(model='m', context_tokens=13_416, context_window=1_000_000, context_estimated=True)
    assert 'context: ~13k/1m tokens' in status.text()
    assert (MUTED, '~13k/1m') in status.toolbar()
    assert ''.join(text for _, text in status.toolbar()) == status.text()


def test_workspace_follows_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, 'home', lambda: Path('/home/me'))
    status = Status(model='m', workspace='/home/me/code/app')
    assert status.text().startswith('m | ~/code/app | context: ')
    status.workspace = '/home/me/' + 'deep/' * 10 + 'app'
    shown = status.text().split(' | ')[1]
    assert shown.startswith('\u2026') and shown.endswith('/deep/app') and len(shown) == 40
    status.workspace = '/home/meow/app'
    assert ' | /home/meow/app | ' in status.text()


def test_workspace_control_characters_are_inert() -> None:
    status = Status(model='m', workspace='/tmp/a\nb\x1b[31m\u00e9')
    assert ' | /tmp/a\\x0ab\\x1b[31m\u00e9 | ' in status.text()
    assert ' | /tmp/a\\x0ab\\x1b[31m\u00e9 | ' in ''.join(text for _, text in status.toolbar())


def test_workspace_without_a_home_directory_is_shown_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_home() -> Path:
        raise RuntimeError('Could not determine home directory.')

    monkeypatch.setattr(Path, 'home', no_home)
    assert ' | /srv/app | ' in Status(model='m', workspace='/srv/app').text()


def test_toolbar_paints_the_context_figure_on_alert() -> None:
    status = Status(model='m', context_tokens=90, context_window=100, context_alert=True)
    fragments = status.toolbar()
    assert (WARNING, '90/100') in fragments
    assert (LITHIUM, '~0') in fragments
    assert (MUTED, 'ready') in fragments
    assert ''.join(text for role, text in fragments if role == WARNING) == '90/100'
    assert ''.join(text for _, text in fragments) == 'm | context: 90/100 tokens | ~0 streamed tokens | ready'
    status.context_alert = False
    assert (MUTED, '90/100') in status.toolbar()
    assert ''.join(text for _, text in status.toolbar()) == status.text()
    status.cost = Decimal('0.0123')
    status.context_alert = True
    assert (WARNING, '90/100') in status.toolbar()
    assert any(role == MUTED and '$0.0123' in text for role, text in status.toolbar())
    assert ''.join(text for _, text in status.toolbar()) == status.text()


async def test_footer_paints_the_context_figure_on_alert(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('COLORTERM', 'truecolor')
    output = io.StringIO()
    status = Status(model='m', context_tokens=90, context_alert=True)
    async with StatusLine(Console(file=output, force_terminal=True, width=80, height=24), status):
        pass
    painted = output.getvalue()
    assert f'{sgr(WARNING)}90/?' in painted and f'{sgr(WARNING)}m' not in painted


def test_clearing_the_conversation_resets_its_figures() -> None:
    status = Status(
        context_tokens=90,
        context_estimated=True,
        context_window=100,
        context_alert=True,
        output_tokens=5,
        cost=Decimal('0.01'),
        cost_is_lower_bound=True,
        streamed_chars=8,
    )
    status.clear_conversation()
    assert status == Status()


async def test_model_change_clears_the_previous_context_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs(monkeypatch, ['/inspect', '/set model test', '/inspect', '/exit'])
    shell = create_shell(
        Agent(TestModel(model_name='original')),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
    )
    shell.status.model = 'original'
    shell.status.context_window = 1_000_000
    shell.status.context_alert = True
    readings: list[tuple[int | None, bool]] = []

    def inspect(args: list[str]) -> str:
        readings.append((shell.status.context_window, shell.status.context_alert))
        return ''

    shell.commands.register(Command(name='inspect', description='Read status', handler=inspect))
    await shell.run()
    assert readings == [(1_000_000, True), (None, False)]


async def _context_readings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    script: list[str],
    capabilities: Sequence[AbstractCapability[None]] = (),
    message_history: Sequence[ModelMessage] = (),
) -> list[str]:
    """The status row's `context` figure at each `/inspect` of `script`, on a model with a 1m window.

    Loads a `claude-test:` plugin provider whose `settings_from` is `anthropic`, so plugin-prefixed
    models show their `settings_from` provider's window. `/unresolve` acts as a gauge that could not
    resolve the window; `/default` goes back to the agent's model.
    """
    inputs(monkeypatch, [*script, '/exit'])
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True, exist_ok=True)
    (store.plugins_dir / 'claude.py').write_text(
        'from pydantic_ai.models.test import TestModel\n\n'
        'from pydantic_ai_pax.plugins import ModelProvider, Plugin\n\n\n'
        'class Claude(Plugin):\n'
        '    def get_model_providers(self):\n'
        "        return [ModelProvider(prefix='claude-test', resolve=lambda name: TestModel(), settings_from='anthropic')]\n"
    )
    shell = create_shell(
        Agent(
            TestModel(model_name='original', profile={'context_window': 1_000_000}),
            deps_type=type(None),
            capabilities=capabilities,
        ),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        message_history=message_history,
    )
    readings: list[str] = []

    def unresolve(args: list[str]) -> str:
        shell.status.context_window = None
        return ''

    def default(args: list[str]) -> str:
        shell.session.model = None
        return ''

    def inspect(args: list[str]) -> str:
        readings.append(re.sub(r'.*context: (\S+) tokens.*', r'\1', shell.status.text()))
        return ''

    shell.commands.register(Command(name='unresolve', description='Act as an unresolved gauge', handler=unresolve))
    shell.commands.register(Command(name='default', description='Use the agent model', handler=default))
    shell.commands.register(Command(name='inspect', description='Read status', handler=inspect))
    await shell.loader.load_all()
    await shell.run()
    return readings


async def test_the_shell_shows_the_known_window_before_the_first_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new conversation reads `0/WINDOW` at once, and a model change shows the new model's window."""
    script = ['/inspect', '/set model anthropic:claude-sonnet-4-5', '/inspect', '/set model test', '/inspect']
    assert await _context_readings(tmp_path, monkeypatch, script) == ['0/1m', '0/200k', '0/?']


async def test_a_plugin_model_shows_the_window_of_its_settings_from_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plugin prefix such as `claude-code:` runs the `settings_from` provider's model, so it knows that window."""
    script = ['/set model claude-test:claude-sonnet-4-5', '/inspect', '/set model claude-test@work:claude-sonnet-4-5']
    assert await _context_readings(tmp_path, monkeypatch, [*script, '/inspect']) == ['0/200k', '0/200k']


async def test_a_resumed_conversation_shows_its_last_responses_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A saved conversation opened cold reads its last response's context before any new turn measures one."""
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('Reply with just the word OK'),
        ModelResponse(parts=[TextPart('OK')], usage=RequestUsage(input_tokens=84_000, output_tokens=2)),
        ModelRequest.user_text_prompt('Thanks'),
    ]
    readings = await _context_readings(tmp_path, monkeypatch, ['/inspect', '/new', '/inspect'], message_history=history)
    assert readings == ['84k/1m', '0/1m']
    # Without a response, nothing measured the conversation yet.
    unanswered = await _context_readings(
        tmp_path / 'unanswered', monkeypatch, ['/inspect'], message_history=history[:1]
    )
    assert unanswered == ['?/1m']


async def test_a_window_a_turn_left_unresolved_stays_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Once a turn ran, only its requests' window shows; a new conversation or model shows the model's again."""
    script = ['hello', '/unresolve', '/inspect', '/new', '/inspect', 'hello', '/set model test', '/default', '/inspect']
    readings = await _context_readings(tmp_path, monkeypatch, script)
    assert [reading.partition('/')[2] for reading in readings] == ['?', '1m', '1m']
    assert readings[1] == '0/1m'


async def test_a_turn_failing_before_its_request_keeps_the_known_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Unavailable(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            raise RuntimeError('provider down')

    readings = await _context_readings(tmp_path, monkeypatch, ['hello', '/inspect'], capabilities=[Unavailable()])
    assert readings == ['0/1m']


@pytest.mark.parametrize(
    ('model_window', 'measured', 'expected'),
    [(1_000_000, None, 1_000_000), (None, None, None), (1_000_000, 200_000, 200_000)],
)
async def test_the_shell_shows_the_model_window_without_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_window: int | None,
    measured: int | None,
    expected: int | None,
) -> None:
    """`coder` keeps `compaction` and its gauge off, so the shell reads the request model's window itself.

    A window the gauge already measured, such as its `context_window` override, is kept.
    """
    inputs(monkeypatch, ['/measure', 'hello', '/inspect', '/exit'])
    shell = create_shell(
        Agent(TestModel(profile={'context_window': model_window})),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
    )
    readings: list[str] = []

    def measure(args: list[str]) -> str:
        shell.status.context_window = measured
        return ''

    def inspect(args: list[str]) -> str:
        readings.append(shell.status.text())
        return ''

    shell.commands.register(Command(name='measure', description='Act as the gauge', handler=measure))
    shell.commands.register(Command(name='inspect', description='Read status', handler=inspect))
    await shell.run()
    assert shell.status.context_window == expected
    assert re.search(r'context: \d+/', readings[0])
    assert shell.session.on_context_window is None


def test_tool_status_transitions() -> None:
    status = Status()
    status.observe(PartStartEvent(index=0, part=FilePart(content=BinaryContent(data=b'x', media_type='text/plain'))))
    assert status.activity == 'ready'
    call = ToolCallPart('shell', {})
    status.observe(PartStartEvent(index=0, part=call))
    assert status.activity == 'tool: shell'
    status.observe(PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={})))
    status.observe(FunctionToolCallEvent(part=call))
    assert status.activity == 'running: shell'
    status.observe(FunctionToolResultEvent(part=ToolReturnPart('shell', 'done')))
    assert status.activity == 'working'


def test_native_tool_status_transitions() -> None:
    status = Status()
    search = NativeToolCallPart('web_search', {'query': 'pydantic ai'}, 'ws1', provider_name='anthropic')
    status.observe(PartStartEvent(index=0, part=search))
    assert status.activity == 'tool: web_search (anthropic)'
    assert status.streamed_chars == len(search.args_as_json_str())

    status.observe(PartEndEvent(index=0, part=search))
    assert status.activity == 'running: web_search (anthropic)'

    status.observe(
        PartStartEvent(index=1, part=NativeToolReturnPart('web_search', [], 'ws1', provider_name='anthropic'))
    )
    assert status.activity == 'working'

    mcp = NativeToolCallPart(
        'mcp_server:linear',
        {'action': 'call_tool', 'tool_name': 'list_issues', 'tool_args': {'team': 'AI'}},
        'mcp1',
        provider_name='claude-agent',
    )
    status.observe(PartStartEvent(index=2, part=mcp))
    assert status.activity == 'tool: linear/list_issues (claude-agent)'
    status.observe(PartEndEvent(index=2, part=mcp))
    assert status.activity == 'running: linear/list_issues (claude-agent)'

    streaming_status = Status()
    streaming_mcp = NativeToolCallPart('mcp_server:linear', None, 'mcp2', provider_name='claude-agent')
    streaming_status.observe(PartStartEvent(index=0, part=streaming_mcp))
    assert streaming_status.activity == 'tool: linear (claude-agent)'
    assert streaming_status.streamed_chars == 0
    streaming_mcp_args = '{"action":"call_tool","tool_name":"list_issues","tool_args":{"team":"AI"}}'
    streaming_status.observe(PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta=streaming_mcp_args)))
    streaming_status.observe(
        PartEndEvent(
            index=0,
            part=NativeToolCallPart('mcp_server:linear', streaming_mcp_args, 'mcp2', provider_name='claude-agent'),
        )
    )
    assert streaming_status.activity == 'running: linear/list_issues (claude-agent)'
    assert streaming_status.streamed_chars == len(streaming_mcp_args)

    partial_status = Status()
    partial_args = '{"query":"pyd'
    partial_status.observe(
        PartStartEvent(index=0, part=NativeToolCallPart('web_search', partial_args, 'ws2', provider_name='anthropic'))
    )
    assert partial_status.activity == 'tool: web_search (anthropic)'
    assert partial_status.streamed_chars == len(partial_args)

    replaced_status = Status()
    replaced_start = NativeToolSearchCallPart(args=None, tool_call_id='ts1', provider_name='anthropic')
    replaced_status.observe(PartStartEvent(index=0, part=replaced_start))
    assert replaced_status.activity == 'tool: tool_search (anthropic)'
    assert replaced_status.streamed_chars == 0

    replaced_delta = '{"query":"weather"}'
    replaced_status.observe(PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta=replaced_delta)))
    assert replaced_status.streamed_chars == len(replaced_delta)

    replaced_final = NativeToolSearchCallPart(
        args={'queries': ['weather']}, tool_call_id='ts1', provider_name='anthropic'
    )
    replaced_status.observe(PartEndEvent(index=0, part=replaced_final))
    assert replaced_status.activity == 'running: tool_search (anthropic)'
    assert replaced_status.streamed_chars == len(replaced_delta)

    replaced_status.observe(PartStartEvent(index=0, part=replaced_final))
    assert replaced_status.activity == 'tool: tool_search (anthropic)'
    assert replaced_status.streamed_chars == len(replaced_delta)

    replaced_status.observe(PartEndEvent(index=0, part=replaced_final))
    assert replaced_status.activity == 'running: tool_search (anthropic)'
    assert replaced_status.streamed_chars == len(replaced_delta)

    replaced_status.observe(
        PartStartEvent(index=1, part=NativeToolReturnPart('tool_search', [], 'ts1', provider_name='anthropic'))
    )
    assert replaced_status.activity == 'working'

    reused = NativeToolSearchCallPart(args={'queries': ['time']}, tool_call_id='ts1', provider_name='anthropic')
    replaced_status.observe(PartStartEvent(index=0, part=reused))
    assert replaced_status.activity == 'tool: tool_search (anthropic)'
    assert replaced_status.streamed_chars == len(replaced_delta) + len(reused.args_as_json_str())

    code = NativeToolCallPart('code_execution', {'code': 'print(1)'}, 'c1')
    status.observe(PartStartEvent(index=4, part=code))
    assert status.activity == 'tool: code_execution (provider)'
    status.observe(PartEndEvent(index=4, part=code))
    assert status.activity == 'running: code_execution (provider)'
    status.observe(PartStartEvent(index=5, part=NativeToolReturnPart('code_execution', {'stdout': '1'}, 'c1')))
    assert status.activity == 'working'


@pytest.mark.parametrize('truecolor', [False, True])
async def test_stable_status_colors_without_spinner(monkeypatch: pytest.MonkeyPatch, truecolor: bool) -> None:
    monkeypatch.setenv('COLORTERM', 'truecolor' if truecolor else '')
    output = io.StringIO()
    frames: list[str] = []
    original_sleep = anyio.sleep
    now = [0.0]

    async def tick(delay: float) -> None:
        frames.append(output.getvalue().split('\x1b[2K')[-1])
        now[0] += delay
        if len(frames) == 11:
            raise asyncio.CancelledError
        await original_sleep(0)

    monkeypatch.setattr('pydantic_ai_pax.ui.rendering.status.anyio.sleep', tick)
    async with StatusLine(
        Console(file=output, force_terminal=True, width=80, height=24),
        Status(model='test\x1b\n'),
        clock=lambda: now[0],
    ):
        while len(frames) < 11:
            await original_sleep(0)
    plain = [re.sub(r'\x1b\[[0-9;]*m|\x1b8', '', frame) for frame in frames]
    assert plain[0] == 'test?? | context: ?/? tokens | ~0 streamed tokens | ready'
    assert all(frame == plain[0] for frame in plain)
    assert frames[0] == frames[10]
    assert ('38;2;' in frames[0]) == truecolor
    assert sgr(LITHIUM) in frames[0]
    assert sgr(MUTED) in frames[0]
    assert ('\x1b[38;2;0;255;235m' if truecolor else '\x1b[96m') not in output.getvalue()
    assert '\n' not in output.getvalue()


@pytest.mark.parametrize('palette', ['default', 'tokyo_night'])
@pytest.mark.parametrize('truecolor', [False, True])
@pytest.mark.parametrize('activity', ['tool: shell | special', 'running: shell', 'thinking', 'ready'])
async def test_status_accents_follow_the_theme(
    monkeypatch: pytest.MonkeyPatch, palette: str, truecolor: bool, activity: str
) -> None:
    monkeypatch.setenv('COLORTERM', 'truecolor' if truecolor else '')
    status = Status(
        model='m', output_tokens=1234, activity=activity, context_alert=True, status_segments=(lambda: 'plugin',)
    )
    output = io.StringIO()
    with theme.use(lambda: palette):
        fragments = status.toolbar()
        assert (LITHIUM, '1,234') in fragments
        if activity.startswith(('tool: ', 'running: ')):
            assert (THINKING, activity.partition(': ')[2]) in fragments
        else:
            assert (MUTED, activity) in fragments
        assert ''.join(text for _, text in fragments) == status.text()
        async with StatusLine(Console(file=output, force_terminal=True, width=160, height=24), status):
            pass
        painted = output.getvalue().partition('\x1b[24;1H\x1b[2K')[2].partition('\x1b8')[0]
        expected = ''.join(sgr(role) + text for role, text in fragments)
        assert painted == expected + '\x1b[0m'


async def test_row_reserved_before_margins_and_again_on_resize() -> None:
    painted = asyncio.Event()

    class Output(io.StringIO):
        def flush(self) -> None:
            painted.set()

    output = Output()
    console = Console(file=output, force_terminal=True, width=40, height=24)
    async with StatusLine(console, Status(), clock=lambda: 0.0):
        painted.clear()
        await asyncio.wait_for(painted.wait(), timeout=5)
        first = output.getvalue()
        assert first.count('\x1bD' * 4 + '\x1b[4A\x1b7\x1b[1;20r') == 1
        assert '│> Working ⠋ Ctrl+C to interrupt' in first
        assert first.count('\x1b[24;1H') >= 2
        console.height = 30
        painted.clear()
        await asyncio.wait_for(painted.wait(), timeout=5)
        resized = output.getvalue()[len(first) :]
        assert resized.count('\x1bD' * 4 + '\x1b[4A\x1b7\x1b[1;26r') == 1
        assert resized.count('\x1b[30;1H') >= 1
        console.height = 2
        painted.clear()
        before = len(output.getvalue())
        await asyncio.wait_for(painted.wait(), timeout=5)
        assert '\x1b[r' in output.getvalue()[before:]
        console.height = 24
        painted.clear()
        await asyncio.wait_for(painted.wait(), timeout=5)
        assert 'Ctrl+C to interrupt' in output.getvalue()[before:]


async def test_tiny_terminal() -> None:
    output = io.StringIO()
    async with StatusLine(Console(file=output, force_terminal=True, height=2), Status()):
        pass
    assert '\x1b[1;' not in output.getvalue()
    assert 'Working' not in output.getvalue()


@pytest.mark.parametrize(('width', 'height'), [(80, 5), (3, 24), (1, 3)])
async def test_small_terminal_keeps_only_the_status_row(width: int, height: int) -> None:
    output = io.StringIO()
    async with StatusLine(Console(file=output, force_terminal=True, width=width, height=height), Status()):
        assert f'\x1b[1;{height - 1}r' in output.getvalue()
        assert '┌' not in output.getvalue()
    assert output.getvalue().endswith('\x1b8\x1b[?25h')


async def test_redirected_output_has_no_footer() -> None:
    output = io.StringIO()
    async with StatusLine(Console(file=output, force_terminal=False), Status()):
        pass
    assert output.getvalue() == ''


@pytest.mark.parametrize('fail', [False, True])
async def test_cursor_restored_after_run(fail: bool) -> None:
    output = io.StringIO()
    try:
        async with StatusLine(Console(file=output, force_terminal=True, width=80, height=24), Status()):
            assert '\x1b[?25l' in output.getvalue()
            assert '\x1b[?25h' not in output.getvalue()
            if fail:
                raise ValueError('run failed')
    except ValueError:
        assert fail
    assert output.getvalue().endswith('\x1b[?25h')


async def test_cancellation_restores_scroll_region() -> None:
    output = io.StringIO()
    entered = asyncio.Event()

    async def run() -> None:
        async with StatusLine(Console(file=output, force_terminal=True, width=80, height=24), Status()):
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(run())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert output.getvalue().startswith('\x1b[?25l' + '\x1bD' * 4 + '\x1b[4A\x1b7\x1b[1;20r')
    cleared = ''.join(f'\x1b[{row};1H\x1b[2K' for row in range(21, 25))
    assert f'\x1b[r{cleared}\x1b8' in output.getvalue()
    assert '\n' not in output.getvalue()
    assert '\x1b[r' in output.getvalue()
    assert output.getvalue().endswith('\x1b8\x1b[?25h')


def test_plugin_segments_are_appended_and_empties_are_skipped() -> None:
    status = Status(model='m', status_segments=(lambda: '', lambda: '/tmp/work'))
    assert status.text().endswith('ready | /tmp/work')
    assert (MUTED, '/tmp/work') in status.toolbar()
    assert ''.join(text for _, text in status.toolbar()) == status.text()
    status.context_alert = True
    assert ''.join(text for _, text in status.toolbar()) == status.text()


def test_a_link_segment_shows_its_text_and_keeps_its_url_apart() -> None:
    status = Status(
        model='m',
        fields=lambda: ('plugins',),
        status_segments=(
            lambda: 'docker sandbox',
            lambda: StatusLink(text='watch live', url='https://dеsktop.example/?token=t\x1b'),
            lambda: 'last',
        ),
    )
    assert status.text() == 'docker sandbox | watch live ↗ | last'
    assert status.toolbar() == [(MUTED, 'docker sandbox | '), (MUTED, 'watch live ↗'), (MUTED, ' | last')]
    [link] = [text for _, text in status.toolbar() if isinstance(text, LinkText)]
    assert link.url == 'https://d?sktop.example/?token=t?', 'a URL carries neither terminal controls nor non-ASCII'


def test_a_failing_segment_reports_itself_instead_of_breaking_the_row() -> None:
    def broken() -> str:
        raise RuntimeError('no directory')

    status = Status(model='m', status_segments=(broken, lambda: 'last'))
    assert status.text().endswith('ready | !RuntimeError | last')


def test_a_segment_returning_a_non_string_is_reported_not_joined() -> None:
    status = Status(model='m', status_segments=(lambda: cast(str, 42), lambda: cast(str, None), lambda: 'ok'))
    assert status.text().endswith('ready | !int | ok')


def test_a_fragment_cannot_break_the_prompt_row() -> None:
    status = Status(model='m', status_segments=(lambda: 'a\nb\x1b[31mc',))
    assert '\n' not in status.text()
    assert '\x1b' not in status.text()
    assert ''.join(text for _, text in status.toolbar()) == status.text()


async def test_plugin_segments_are_painted_muted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('COLORTERM', 'truecolor')
    output = io.StringIO()
    status = Status(model='m', status_segments=(lambda: 'cwd: /tmp',))
    async with StatusLine(Console(file=output, force_terminal=True, width=80, height=24), status):
        pass
    muted = sgr(MUTED)
    painted = output.getvalue()
    assert f'{muted}cwd: /tmp' in painted
    assert f'{muted}m{muted} | ' in painted
    assert sgr(WARNING) not in painted


@pytest.mark.parametrize(
    ('status', 'width', 'shown'),
    [
        (
            Status(model='m', workspace='/' + 'a' * 50, status_segments=(lambda: 'café ✓\x1b',)),
            121,
            'm | …' + 'a' * 39 + ' | context: ?/? tokens | ~0 streamed tokens | ready | café ✓?',
        ),
        (Status(model='m', activity='漢' * 80), 62, '?/? | ' + '漢' * 27 + ' '),
    ],
)
async def test_the_row_paints_unicode_once_per_fragment_and_cuts_by_cells(
    monkeypatch: pytest.MonkeyPatch, status: Status, width: int, shown: str
) -> None:
    monkeypatch.setenv('COLORTERM', 'truecolor')
    output = io.StringIO()
    async with StatusLine(Console(file=output, force_terminal=True, width=width, height=24), status):
        pass
    painted = output.getvalue().partition('\x1b[24;1H\x1b[2K')[2].partition('\x1b8')[0]
    assert Text.from_ansi(painted).plain == shown
    assert painted.count('38;2;') == len(status.toolbar(width=width - 1))


async def test_a_fragment_wider_than_the_terminal_gives_way_to_the_built_in_fields() -> None:
    output = io.StringIO()
    status = Status(model='m', status_segments=(lambda: 'x' * 200,))
    async with StatusLine(Console(file=output, force_terminal=True, width=60, height=24), status):
        pass
    assert Text.from_ansi(output.getvalue()).plain.endswith('m | context: ?/? tokens | ready')


CLAUDE = 'anthropic:claude-sonnet-4-5'


@pytest.mark.parametrize(
    ('selected', 'saved_as', 'saved'),
    [
        (CLAUDE, CLAUDE, None),
        (CLAUDE, CLAUDE, 32_000),
        ('chain:pair', CLAUDE, 32_000),
        ('anthropic@work:claude-sonnet-4-5', 'anthropic@work:claude-sonnet-4-5', 32_000),
        ('anthropic@work:claude-sonnet-4-5', 'anthropic@*:claude-sonnet-4-5', 32_000),
        ('anthropic@work:claude-sonnet-4-5', CLAUDE, 32_000),
    ],
)
async def test_the_status_row_shows_the_saved_context_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selected: str, saved_as: str, saved: int | None
) -> None:
    """Before a request, the window saved for the selected model, its accounts or plain name, or a chain's first model."""
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test-key')
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='pair', models=[CLAUDE, 'openai:gpt-5'])
    if saved is not None:
        store.save_model_settings(saved_as, {'context_window': saved})
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=[],
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=selected),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        load_plugins=False,
    )
    try:
        shell.show_model()
        assert shell.status.model_window == (saved or infer_model_profile(CLAUDE).get('context_window'))
    finally:
        await shell.close('exit')


async def test_the_shell_shows_the_saved_window_without_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `compaction` off, the shell reads the request's window itself, the saved one over the model's."""
    inputs(monkeypatch, ['hello', '/exit'])
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('test', {'context_window': 32_000})
    shell = create_shell(
        Agent(TestModel(profile={'context_window': 1_000_000})),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
    )
    await shell.run()
    assert shell.status.context_window == 32_000


def test_status_observes_compaction_events() -> None:
    """`Status.observe` shows `compacting` on active start events and clears on end.

    Not a VCR test: feeds synthetic compaction lifecycle events to `Status` without model requests.
    """
    status = Status()
    status.observe(
        CompactionStartEvent(
            reason='threshold', model_name='test-model', provider_name='test', messages_before=12, cancelled=True
        )
    )
    assert status.activity == 'ready'
    status.observe(
        CompactionStartEvent(reason='threshold', model_name='test-model', provider_name='test', messages_before=12)
    )
    assert status.activity == 'compacting'
    status.observe(
        CompactionEndEvent(
            record=CompactionRecord(
                part=CompactionPart(content='Kept key decisions.'),
                handler='summarizing',
                reason='threshold',
                model_name='test-model',
                provider_name='test',
                messages_before=12,
                messages_after=4,
                kept_from=1,
                part_message_index=0,
                part_index=0,
            )
        )
    )
    assert status.activity == 'working'
