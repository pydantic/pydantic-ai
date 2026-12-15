"""Declarative plugins: settings, host events, capabilities, commands, and renderers."""

import ast
import importlib
import inspect
import io
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Generic, TypeVar, get_args

import pytest
from pydantic import BaseModel, ConfigDict, Field, JsonValue, RootModel, ValidationError
from rich.console import Console, RenderableType
from rich.text import Text

import pydantic_ai_pax
from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    CapabilityEvent,
    FunctionToolCallEvent,
    ModelRequest,
    RunContext,
    ToolCallPart,
    ToolDefinition,
)
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, Capability, Hooks, ValidatedToolArgs, on_event
from pydantic_ai.exceptions import PydanticAIDeprecationWarning
from pydantic_ai.models import Model
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_pax import Session, StreamRenderer, plugins as plugins_module
from pydantic_ai_pax.commands import Command, CommandOptions
from pydantic_ai_pax.config import api_keys
from pydantic_ai_pax.plugins import (
    HostEvent,
    InstallProgress,
    ModelProvider,
    NoSettings,
    PanelView,
    Plugin,
    PluginHost,
    PluginLogin,
    SessionEnd,
    SessionStart,
    SidePanel,
    TaskInfo,
    TaskProgress,
    Transcript,
    TurnEnd,
    TurnStart,
    keys as plugin_keys,
    load_plugin,
    loader,
    menus as plugin_menus,
    prepare_plugin,
    sign_in,
)
from pydantic_ai_pax.plugins.keys import KeySlot
from pydantic_ai_pax.plugins.loader import plugin_handles, plugin_summary
from pydantic_ai_pax.plugins.process_plugins import JoinedSessions, LiveRuntime
from pydantic_ai_pax.runtime.live_runtimes import LiveRuntimes
from pydantic_ai_pax.runtime.session import WorkspacelessCapability
from pydantic_ai_pax.ui.rendering.spinners import Spinner
from pydantic_ai_pax.ui.rendering.status import StatusSegment


@dataclass(kw_only=True)
class Ping(CapabilityEvent, namespace='clai_test'):
    value: str


class Options(BaseModel):
    greeting: str
    loud: bool = False


def host(**settings: JsonValue) -> PluginHost[None]:
    return PluginHost(name='test', console=Console(file=io.StringIO()), settings=dict(settings))


class Greeter(Plugin[Options]):
    pass


class Bare(Plugin):
    pass


def test_settings_model_comes_from_the_plugin_parameter() -> None:
    assert Greeter.settings_type is Options
    assert Greeter.from_host(host(greeting='hi')).settings == Options(greeting='hi')
    with pytest.raises(ValidationError):
        Greeter.from_host(host())
    assert Bare.settings_type is NoSettings
    with pytest.raises(ValidationError):
        Bare.from_host(host(unexpected=True))


def test_settings_model_is_inherited_by_subclasses() -> None:
    class LoudGreeter(Greeter):
        pass

    assert LoudGreeter.settings_type is Options


class ServiceSettings(BaseModel):
    endpoint: str


class RequestDeps(BaseModel):
    user_id: int


ServiceDepsT = TypeVar('ServiceDepsT')


class ServicePlugin(Plugin[ServiceSettings, ServiceDepsT]):
    pass


class RequestServicePlugin(ServicePlugin[RequestDeps]):
    pass


def test_specializing_only_the_deps_keeps_the_settings_model() -> None:
    assert RequestServicePlugin.settings_type is ServiceSettings
    loaded = load_plugin(
        RequestServicePlugin,
        PluginHost[RequestDeps](
            name='test', console=Console(file=io.StringIO()), settings={'endpoint': 'https://example.com'}
        ),
    )
    assert loaded.plugin.settings == ServiceSettings(endpoint='https://example.com')


ValueT = TypeVar('ValueT')
ChosenT = TypeVar('ChosenT', bound=BaseModel)


class Value(BaseModel, Generic[ValueT]):
    value: ValueT


class ValuePlugin(Plugin[Value[ValueT]], Generic[ValueT]):
    pass


class NumberPlugin(ValuePlugin[int]):
    pass


class ChosenPlugin(Plugin[ChosenT], Generic[ChosenT]):
    pass


class ChosenNumberPlugin(ChosenPlugin[Value[int]]):
    pass


@pytest.mark.parametrize('plugin', [NumberPlugin, ChosenNumberPlugin])
def test_a_generic_settings_model_is_specialized_by_the_plugin(plugin: type[Plugin[Value[int]]]) -> None:
    assert plugin.settings_type is Value[int]
    assert plugin.from_host(host(value='123')).settings == Value[int](value=123)
    with pytest.raises(ValidationError):
        load_plugin(plugin, host(value='not-an-int'))


@pytest.mark.parametrize('scope', ['Process', 'global'])
def test_an_unknown_scope_is_refused(scope: str) -> None:
    with pytest.raises(ValueError, match=rf"^Bad.scope must be 'session' or 'process', not '{scope}'.$"):
        type('Bad', (Plugin,), {'scope': scope})


@pytest.mark.parametrize(
    'credentials', [KeySlot(account='bad', default_name='BAD', service='Bad', setup='Run /bad.'), ['token'], 'x']
)
def test_credentials_that_are_not_key_slots_or_sign_ins_are_refused(credentials: object) -> None:
    with pytest.raises(TypeError, match=r'^Bad.credentials must be a tuple of `KeySlot`s and sign-ins'):
        type('Bad', (Plugin,), {'credentials': credentials})


def test_settings_that_are_not_a_model_are_refused() -> None:
    with pytest.raises(TypeError, match=r'^Bad settings must be a pydantic `BaseModel`, not int.$'):

        class Bad(Plugin[int]):  # pyright: ignore[reportInvalidTypeArguments, reportUnusedClass]
            pass


def test_settings_validate_against_plugin_model() -> None:
    assert host(greeting='hi').settings(Options) == Options(greeting='hi')
    with pytest.raises(ValidationError):
        host().settings(Options)


def test_current_settings_reads_fresh_saved_settings() -> None:
    plugin = Greeter.from_host(host(greeting='hi'))
    assert plugin.settings == Options(greeting='hi', loud=False)
    assert plugin.current_settings() == Options(greeting='hi', loud=False)
    plugin.host.save_settings(Options(greeting='hey', loud=True))
    assert plugin.settings == Options(greeting='hi', loud=False)
    assert plugin.current_settings() == Options(greeting='hey', loud=True)
    assert Bare.from_host(host()).current_settings() == NoSettings()


def test_a_plugin_that_overrides_nothing_contributes_nothing() -> None:
    loaded = load_plugin(Bare, host())
    assert loaded.capabilities == ()
    assert plugin_summary(loaded) == 'nothing yet'
    assert loaded.plugin.settings_menu() is None
    assert loaded.plugin.render(FunctionToolCallEvent(part=ToolCallPart(tool_name='shout', args={}))) is None


class Contributes(Plugin):
    def get_spinners(self) -> Sequence[Spinner]:
        return (Spinner(name='dots', frames=('.',), interval=0.1),)

    def get_model_providers(self) -> Sequence[ModelProvider]:
        return (ModelProvider(prefix='acme', resolve=self.model),)

    def get_logins(self) -> Sequence[PluginLogin]:
        return (PluginLogin(name='acme', handler=self.sign_in), PluginLogin(name='other', handler=self.sign_in))

    def get_side_panels(self) -> Sequence[SidePanel]:
        return (SidePanel(id='live', title='Live', view=self.view),)

    def model(self, name: str) -> Model:
        return TestModel()  # pragma: no cover

    async def sign_in(self) -> str:
        return ''  # pragma: no cover

    async def view(self) -> PanelView:
        return PanelView()  # pragma: no cover


def test_the_summary_counts_every_contribution() -> None:
    assert plugin_summary(load_plugin(Contributes, host())) == '1 spinner, 1 model provider, 2 logins, 1 side panel'


def test_only_turn_start_is_mutable() -> None:
    assert [event for event in get_args(HostEvent) if event.__setattr__ is object.__setattr__] == [TurnStart]


def test_command_options_include_ahead() -> None:
    assert 'ahead' in CommandOptions.__optional_keys__


async def test_a_plugin_without_a_settings_menu_says_so() -> None:
    with pytest.raises(NotImplementedError, match='Bare has no settings menu'):
        await Bare.from_host(host()).configure()


async def test_host_hooks_dispatch_by_event_type() -> None:
    seen: list[str] = []

    class Moments(Plugin):
        async def on_session_start(self, event: SessionStart) -> None:
            seen.append(f'start:{event.conversation_chosen}')

        async def on_session_end(self, event: SessionEnd) -> None:
            seen.append(f'end:{event.reason}')

        async def on_turn_start(self, event: TurnStart) -> None:
            seen.append(f'turn:{event.text}')

        async def on_turn_end(self, event: TurnEnd) -> None:
            seen.append(f'done:{event.outcome}')

    loaded = load_plugin(Moments, host())
    for event in (
        SessionStart(agent=Agent(TestModel()), conversation_chosen=True),
        TurnStart(text='hi'),
        TurnEnd(text='hi', outcome='completed'),
        SessionEnd(reason='eof'),
    ):
        await loaded.dispatch(event)
    assert seen == ['start:True', 'turn:hi', 'done:completed', 'end:eof']
    assert loaded.capabilities == ()
    assert plugin_summary(loaded) == '4 hooks'


def progress_events() -> tuple[TaskProgress, InstallProgress]:
    now = datetime.now(UTC)
    task = TaskInfo(
        id='t1',
        parent_id=None,
        agent='Explore',
        model=None,
        prompt='look',
        status='running',
        outcome=None,
        started_at=now,
        finished_at=None,
        background=False,
        resumable=False,
        activity='starting',
        usage=RunUsage(),
    )
    return TaskProgress(task=task), InstallProgress(stage='installing', target='1.2.3')


MENU_INTERNAL = r'` is a `/plugins` menu internal and will be removed in 1\.0'


def test_host_workspace_is_a_deprecated_alias_of_directory(tmp_path: Path) -> None:
    """A local `PluginHost` property check; no model request, so no VCR."""
    plugin_host = PluginHost(name='test', console=Console(file=io.StringIO()), settings={}, directory=lambda: tmp_path)
    assert plugin_host.directory == tmp_path
    with pytest.warns(
        PydanticAIDeprecationWarning, match=r'`PluginHost\.workspace` is deprecated, use `PluginHost\.directory`'
    ):
        assert plugin_host.workspace == tmp_path  # pyright: ignore[reportDeprecated]


async def test_task_and_install_progress_dispatch_to_their_on_hooks() -> None:
    seen: list[str] = []

    class Progress(Plugin):
        async def on_task_progress(self, event: TaskProgress) -> None:
            seen.append(f'task:{event.task.id}')

        async def on_install_progress(self, event: InstallProgress) -> None:
            seen.append(f'install:{event.stage}:{event.target}')

    loaded = load_plugin(Progress, host())
    assert plugin_handles(loaded, TaskProgress)
    assert plugin_handles(loaded, InstallProgress)
    with pytest.warns(PydanticAIDeprecationWarning, match=rf'LoadedPlugin\.handles\(\){MENU_INTERNAL}'):
        assert loaded.handles(TaskProgress)  # pyright: ignore[reportDeprecated]
    with pytest.warns(PydanticAIDeprecationWarning, match=rf'LoadedPlugin\.summary\(\){MENU_INTERNAL}'):
        assert loaded.summary() == '2 hooks'  # pyright: ignore[reportDeprecated]
    with pytest.warns(PydanticAIDeprecationWarning, match=rf'LoadedPlugin\.tool_names\(\){MENU_INTERNAL}'):
        assert loaded.tool_names() == []  # pyright: ignore[reportDeprecated]
    for event in progress_events():
        await loaded.dispatch(event)
    assert seen == ['task:t1', 'install:installing:1.2.3']
    assert plugin_summary(loaded) == '2 hooks'


def test_plugins_all_exports_curated_public_surface() -> None:
    for name in plugins_module.__all__:
        assert getattr(plugins_module, name) is not None
    with pytest.raises(AttributeError, match="has no attribute 'Missing'"):
        plugins_module.Missing
    for removed in ('TaskEvent', 'UpdateProgress'):
        assert not hasattr(plugins_module, removed)
    assert plugins_module.WorkspacelessCapability is WorkspacelessCapability
    assert {'WorkspacelessCapability', 'prepare_plugin'} <= set(plugins_module.__all__)
    documented = {
        'NOT_SET': plugin_menus.NOT_SET,
        'PluginError': loader.PluginError,
        'PluginSettingsError': loader.PluginSettingsError,
        'SIGNING_IN': sign_in.SIGNING_IN,
        'SUBCOMMANDS': sign_in.SUBCOMMANDS,
        'prompt_api_key': api_keys.prompt_api_key,
        'save_key': api_keys.save_key,
    }
    assert documented.keys() <= set(plugins_module.__all__)
    assert {name: getattr(plugins_module, name) for name in documented} == documented
    assert 'NOT_SET' in plugin_menus.__all__


@pytest.mark.parametrize(
    'api',
    [
        PluginHost,
        plugins_module.Conversation,
        plugins_module.SessionCatalog,
        plugins_module.PluginCatalog,
        plugins_module.LiveSession,
        plugins_module.LiveSessions,
        plugins_module.TaskCatalog,
        JoinedSessions,
        LiveRuntime,
        LiveRuntimes,
    ],
)
def test_the_plugin_api_takes_every_argument_by_name(api: type) -> None:
    """Checks the plugin API's parameter kinds by introspection; no provider request, so no cassette."""
    positional_only = [
        f'{name}({parameter.name})'
        for name, member in inspect.getmembers(api, inspect.isfunction)
        if not name.startswith('_')
        for parameter in inspect.signature(member).parameters.values()
        if parameter.kind is parameter.POSITIONAL_ONLY and parameter.name != 'self'
    ]
    assert positional_only == []


class Prepared(Plugin):
    prepared = False

    async def prepare(self) -> None:
        self.prepared = True

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        assert self.prepared, 'collected before prepare'
        return ()


async def test_prepare_plugin_awaits_prepare() -> None:
    with pytest.raises(TypeError, match='use `await prepare_plugin'):
        load_plugin(Prepared, host())
    loaded = await prepare_plugin(Prepared, host())
    assert isinstance(loaded.plugin, Prepared)
    assert loaded.plugin.prepared


def test_what_a_plugin_declares_lists_every_contribution() -> None:
    guide = (Path(__file__).parents[2] / 'src' / 'pydantic_ai_pax' / 'docs' / 'writing-plugins.md').read_text()
    table = guide.split('\n## What a plugin declares\n')[1].split('\n### ')[0]
    contributions = [name for name in vars(Plugin) if name.startswith('get_')]
    contributions += ['prepare', 'render', 'render_task', 'settings_menu', 'configure']
    assert [name for name in contributions if f'`{name}(' not in table] == []


@pytest.mark.parametrize('guide', ['PLUGINS.md', 'docs/writing-plugins.md'])
def test_documented_imports_resolve(guide: str) -> None:
    text = (Path(__file__).parents[2] / 'src' / 'pydantic_ai_pax' / guide).read_text()
    for module, names in re.findall(r'^from (pydantic_ai_pax[\w.]*) import ([\w, ]+)$', text, re.MULTILINE):
        imported = importlib.import_module(module)
        for name in names.split(','):
            getattr(imported, name.strip())


def test_authoring_submodules_export_only_what_plugins_re_exports() -> None:
    for module in (plugin_menus, plugin_keys):
        assert set(module.__all__) <= set(plugins_module.__all__)
        for name in module.__all__:
            assert getattr(plugins_module, name) is getattr(module, name)


def test_public_all_exports_are_covered_by_api_compatibility_gate() -> None:
    repo_root = Path(__file__).parents[2]
    script_path = repo_root / '.github' / 'scripts' / 'check_api_compatibility.py'
    tree = ast.parse(script_path.read_text(encoding='utf-8'))
    included_paths: dict[str, tuple[str, ...]] = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == 'INCLUDED_PATHS'
        and node.value is not None
    )
    pax_root = (repo_root / 'src' / 'pydantic_ai_pax').resolve()
    included = tuple((pax_root / entry).resolve() for entry in included_paths['pydantic_ai_pax'])

    for public_module in (pydantic_ai_pax, plugins_module):
        for name in public_module.__all__:
            obj = inspect.unwrap(getattr(public_module, name))
            if not (inspect.isclass(obj) or inspect.isfunction(obj)):
                continue
            source = inspect.getsourcefile(obj)
            assert source is not None, f'{public_module.__name__}.{name} has no source file'
            source_path = Path(source).resolve()
            assert any(source_path.is_relative_to(entry) for entry in included), (
                f'{public_module.__name__}.{name} is defined in {source_path.relative_to(pax_root)}, '
                'which is missing from INCLUDED_PATHS in .github/scripts/check_api_compatibility.py'
            )


@dataclass
class PingListener(AbstractCapability[None]):
    calls: list[str]

    @on_event(Ping)
    async def _ping(self, ctx: RunContext[None], event: Ping) -> None:
        self.calls.append(f'ping:{event.value}')


class Everything(Plugin):
    def __init__(self, host: PluginHost[None], settings: NoSettings) -> None:
        super().__init__(host, settings)
        self.calls: list[str] = []

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        tools = Capability[None](instructions='Be brief.')

        @tools.tool_plain
        def shout(text: str) -> str:
            return text.upper()

        hooks = Hooks[None]()

        @hooks.on.before_tool_execute
        async def guard(
            ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
        ) -> ValidatedToolArgs:
            self.calls.append(f'before:{call.tool_name}')
            await ctx.emit(Ping(value='pong'))
            return args

        return (tools, hooks, PingListener(self.calls))

    def get_commands(self) -> Sequence[Command]:
        return (Command(name='noop', description='Nothing', handler=lambda _: ''),)

    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (lambda: 'here',)

    def render(self, event: AgentStreamEvent) -> RenderableType | None:
        if isinstance(event, FunctionToolCallEvent):
            return f'drew {event.part.tool_name}'
        return None


async def test_contributions_are_collected_once_and_reach_the_run() -> None:
    loaded = load_plugin(Everything, host())
    plugin = loaded.plugin
    assert isinstance(plugin, Everything)
    assert plugin_summary(loaded) == '1 command, 3 capabilities, 1 renderer, 1 status segment'
    assert loaded.status_segments[0]() == 'here'
    assert [command.name for command in loaded.commands] == ['noop']
    session = Session(Agent(TestModel(call_tools=['shout'])), deps=None, plugins=list(loaded.capabilities))
    await session.prompt('hello')
    assert plugin.calls == ['before:shout', 'ping:pong']
    assert plugin.render(FunctionToolCallEvent(part=ToolCallPart(tool_name='shout', args={}))) == 'drew shout'
    assert plugin.render(Ping(value='x')) is None


def test_duplicate_command_names_fail_the_collection() -> None:
    class Twice(Plugin):
        def get_commands(self) -> Sequence[Command]:
            command = Command(name='same', description='Nothing', handler=lambda _: '')
            return (command, command)

    with pytest.raises(ValueError, match='duplicate command: same'):
        load_plugin(Twice, host())


async def test_plugin_renderers_run_before_the_default_display() -> None:
    class Draws(Plugin):
        def render(self, event: AgentStreamEvent) -> RenderableType | None:
            if isinstance(event, FunctionToolCallEvent) and event.part.tool_name == 'mine':
                return f'custom {event.part.tool_name}'
            return None

    output = io.StringIO()
    plugin = Draws.from_host(host())
    stream = StreamRenderer(Console(file=output), stop_loading=lambda: None, renderers=[plugin.render])
    await stream.on_stream_event(FunctionToolCallEvent(part=ToolCallPart(tool_name='mine', args={})))
    await stream.on_stream_event(FunctionToolCallEvent(part=ToolCallPart(tool_name='theirs', args={})))
    await stream.finish()
    assert 'custom mine' in output.getvalue()
    assert 'custom theirs' not in output.getvalue()
    assert '● theirs' in output.getvalue()


def test_transcript_hands_out_snapshots_like_session() -> None:
    first = ModelRequest.user_text_prompt('one')
    transcript = Transcript(messages=[first], model='test')
    transcript.messages.append(ModelRequest.user_text_prompt('sneaky'))
    assert transcript.messages == [first]
    second = ModelRequest.user_text_prompt('two')
    transcript.replace_messages([second])
    assert transcript.messages == [second]
    assert host().conversation.messages == []


class AliasedSettings(BaseModel):
    model_config = ConfigDict(extra='forbid')
    api_key_name: str = Field(alias='api-key-name')


def test_saved_settings_round_trip_through_aliases() -> None:
    saved: list[dict[str, JsonValue]] = []
    plugin = PluginHost[None](
        name='test', console=Console(file=io.StringIO()), settings={'api-key-name': 'OLD'}, save_settings=saved.append
    )
    plugin.save_settings(AliasedSettings.model_validate({'api-key-name': 'NEW'}))
    assert saved == [{'api-key-name': 'NEW'}]
    assert plugin.settings(AliasedSettings).api_key_name == 'NEW'


def test_settings_that_fail_to_persist_are_not_kept() -> None:
    def refuse(settings: dict[str, JsonValue]) -> None:
        raise OSError('read-only database')

    plugin = PluginHost[None](
        name='test', console=Console(file=io.StringIO()), settings={'api-key-name': 'OLD'}, save_settings=refuse
    )
    with pytest.raises(OSError, match='read-only database'):
        plugin.save_settings(AliasedSettings.model_validate({'api-key-name': 'NEW'}))
    assert plugin.settings(AliasedSettings).api_key_name == 'OLD'


def test_host_outside_the_loader_keeps_saved_settings_for_this_load() -> None:
    plugin = host(**{'api-key-name': 'OLD'})
    plugin.save_settings(AliasedSettings.model_validate({'api-key-name': 'NEW'}))
    assert plugin.settings(AliasedSettings).api_key_name == 'NEW'


class SerializationOnlyAlias(BaseModel):
    api_key_name: str = Field(serialization_alias='api-key-name')


@pytest.mark.parametrize('settings', [RootModel[list[str]](['a']), SerializationOnlyAlias(api_key_name='NEW')])
def test_settings_that_do_not_read_back_are_not_saved(settings: BaseModel) -> None:
    saved: list[dict[str, JsonValue]] = []
    plugin = PluginHost[None](name='test', console=Console(file=io.StringIO()), settings={}, save_settings=saved.append)
    with pytest.raises(ValueError, match='cannot be saved as plugin settings'):
        plugin.save_settings(settings)
    assert saved == []


def test_host_warn_and_info_print_themed_text_with_markup_disabled() -> None:
    output = io.StringIO()
    console = Console(file=output, width=200, force_terminal=True, color_system='truecolor')
    plugin = PluginHost[None](name='test', console=console, settings={})
    plugin.warn('Problem with [red]untrusted[/red] input')
    plugin.info('Notice about [bold]defaults[/bold]')
    rendered = output.getvalue()
    plain = Text.from_ansi(rendered).plain
    assert 'Problem with [red]untrusted[/red] input' in plain
    assert 'Notice about [bold]defaults[/bold]' in plain
    assert '\x1b[' in rendered
