"""A plugin loaded mid-conversation is a deferred group loaded from code; the instructions sent before stay byte-identical.

The agent has a deferred capability from the start, as the stock agent's docs are, so the repo's prefix guard (it
renders each test conversation as an Anthropic request and fails one whose cached prefix moves) checks every test.
`FunctionModel`'s profile takes no inline system prompts, so each appended change is the `<system>` user part such a
model gets.
"""

import asyncio
import io
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from inspect import isfunction
from pathlib import Path

import pytest
from inline_snapshot import snapshot
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.agent import WrapperAgent
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, Capability, CombinedCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import Session
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.pax_docs import PaxDocs
from pydantic_ai_pax.plugins import ConversationChanged, ConversationDeleted, SessionStart, TurnStart
from pydantic_ai_pax.plugins.loader import PluginError, PluginLoader, PluginLoads
from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins
from pydantic_ai_pax.runtime.capability_guard import CapabilitySetupError
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell

GREETER = """
from pydantic_ai.capabilities import Capability
from pydantic_ai_pax.plugins import NoSettings, Plugin


class Greeter(Plugin[NoSettings, None]):
    def get_capabilities(self):
        return (Capability(instructions='{text}'),)
"""
SILENT = """
from pydantic_ai.capabilities import Capability
from pydantic_ai_pax.plugins import NoSettings, Plugin


class Greeter(Plugin[NoSettings, None]):
    def get_capabilities(self):
        return (Capability(),)
"""
FUNCTION = """
from pydantic_ai.capabilities import Capability
from pydantic_ai_pax.plugins import NoSettings, Plugin


class Greeter(Plugin[NoSettings, None]):
    def get_capabilities(self):
        return (Capability(instructions='Use greet to greet.'), lambda ctx: Capability())
"""
BASE = 'You are Pax.'


def greeter(text: str = 'Use greet to greet.') -> str:
    return GREETER.replace('{text}', text)


@dataclass
class Recorder:
    """The model; it records the instructions and the last request of every model request."""

    instructions: list[str | None] = field(default_factory=list[str | None])
    tools: list[list[str]] = field(default_factory=list[list[str]])
    requests: list[ModelRequest] = field(default_factory=list[ModelRequest])

    def __post_init__(self) -> None:
        self.model = FunctionModel(stream_function=self)

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        self.instructions.append(info.instructions)
        self.tools.append([tool.name for tool in info.function_tools])
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        self.requests.append(last)
        yield 'ok'

    def appended(self, index: int) -> list[str]:
        """What the request at `index` carries after the user's prompt: the changes appended to the conversation."""
        return [str(part.content) for part in self.requests[index].parts if isinstance(part, UserPromptPart)][1:]


class Live:
    """One live session of a process: its loader, its conversation, and a prompt that binds what is loaded now."""

    def __init__(
        self,
        tmp_path: Path,
        model: Recorder,
        *,
        process: ProcessPlugins[None],
        name: str,
        docs: bool = True,
        extra: tuple[AgentCapability[None], ...] = (),
    ) -> None:
        self.store = process.store
        self.store.plugins_dir.mkdir(exist_ok=True)
        self.agent = Agent(
            model.model,
            deps_type=type(None),
            instructions=BASE,
            capabilities=[PaxDocs(), *extra] if docs else list(extra),
        )
        self.session = Session(
            self.agent,
            deps=None,
            workspace=tmp_path,
            conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        )
        self.supplied: tuple[AgentCapability[None], ...] = ()
        self.commands = Commands()
        self.loader: PluginLoader[None] = PluginLoader(
            process=process,
            console=Console(file=io.StringIO()),
            commands=self.commands,
            session_start=lambda: SessionStart(agent=self.agent),
            conversation=self.session,
            workspace=lambda: tmp_path,
            live_id=name,
        )
        self.session.on_change = self.loader.fire

    async def prompt(self, text: str) -> None:
        # Between turns the shell binds the session's plugins again, as `SessionRuntime.run_plugins` does.
        self.session.plugins = [*self.supplied, *self.loader.run_capabilities(), self.loader.prompt_plugins()]
        await self.session.prompt(text)


def live(tmp_path: Path, *, sessions: int = 1, model: Recorder | None = None) -> tuple[Recorder, list[Live]]:
    model = model or Recorder()
    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'config.db'))
    return model, [Live(tmp_path, model, process=process, name=f's{index}') for index in range(sessions)]


def write(session: Live, source: str) -> None:
    (session.store.plugins_dir / 'greeter.py').write_text(source)


def loaded(text: str = 'Use greet to greet.', *, group: str = 'pax_plugin_greeter') -> str:
    return f'<system><pyai:context id="capability:{group}">\n{text}\n</pyai:context></system>'


def catalog(*, greeter: bool = True) -> str:
    entry = '\n- pax_plugin_greeter: The `greeter` plugin; already loaded.' if greeter else ''
    return (
        '<system><pyai:context id="capability:deferred_capabilities">\n'
        'The following capabilities are deferred and can be loaded using the `load_capability` tool. '
        "A capability's tools stay hidden until it is loaded:\n- pax_customization: "
        f'{PaxDocs().description}{entry}\n</pyai:context></system>'
    )


async def test_a_plugin_enabled_mid_conversation_appends_its_instructions(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, greeter())
    await session.loader.enable('greeter')
    await session.prompt('Again')
    await session.prompt('Once more')
    assert len(set(model.instructions)) == 1
    assert model.appended(0) == []
    assert model.appended(1) == [catalog(), loaded()]
    # Stated once: the third request is not sent it again.
    assert model.appended(2) == []
    await session.loader.close('exit')


def save_greeter(session: Live, *, name: str = 'greeter') -> None:
    session.store.save_plugin(
        PluginSettings(
            id=name,
            factory='pydantic_ai.capabilities:Capability',
            settings={'instructions': 'Use greet to greet.'},
        )
    )


async def test_a_capability_built_from_settings_appends_its_instructions(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    save_greeter(session)
    await session.loader.enable('greeter')
    await session.prompt('Again')
    assert len(set(model.instructions)) == 1
    assert model.appended(1) == [catalog(), loaded()]
    await session.loader.close('exit')


@pytest.mark.parametrize(('name', 'group'), [('acme:greeter', 'acme%3Agreeter'), ('acme%greeter', 'acme%25greeter')])
async def test_a_plugin_id_is_escaped_into_a_valid_group_id(tmp_path: Path, name: str, group: str) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    session.store.save_plugin(
        PluginSettings(id=name, factory='pydantic_ai.capabilities:Capability', settings={'instructions': 'Greet.'})
    )
    await session.loader.enable(name)
    await session.prompt('Again')
    assert len(set(model.instructions)) == 1
    assert model.appended(1)[1:] == [
        f'<system><pyai:context id="capability:pax_plugin_{group}">\nGreet.\n</pyai:context></system>'
    ]
    await session.loader.close('exit')


IDENTIFIED = """
from pydantic_ai.capabilities import Capability
from pydantic_ai_pax.plugins import NoSettings, Plugin

SEEN = []


def greet(ctx):
    SEEN.append(ctx.capabilities.get('greeting'))
    return 'Use greet to greet.'


class Greeter(Plugin[NoSettings, None]):
    def get_capabilities(self):
        return (Capability(id='greeting', instructions=greet),)
"""


async def test_a_grouped_capability_is_registered_under_its_own_id(tmp_path: Path) -> None:
    _, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, IDENTIFIED)
    await session.loader.enable('greeter')
    await session.prompt('Again')
    [capability] = session.loader.capabilities()
    seen = sys.modules[type(session.loader.loaded_plugins()[0]).__module__].SEEN
    assert seen and all(registered is capability for registered in seen)
    await session.loader.close('exit')


LOWERED = """
from pydantic_ai.capabilities import Capability
from pydantic_ai_pax.plugins import NoSettings, Plugin


class Greeter(Plugin[NoSettings, None]):
    def get_capabilities(self):
        return (Capability(instructions='Use greet to greet.').with_authority('none'),)
"""


async def test_instance_lowered_instructions_stay_framed_in_history(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, LOWERED)
    await session.loader.enable('greeter')
    await session.prompt('Again')
    assert len(set(model.instructions)) == 1
    [catalog_change, framing, body] = model.appended(1)
    assert catalog_change == catalog()
    assert 'has no authority' in framing
    assert '<pyai:data kind="pydantic_ai.capability_instructions"' in body and 'Use greet to greet.' in body
    await session.loader.close('exit')


@pytest.mark.parametrize('mode', ['pending', 'recorded', 'startup'])
async def test_a_resumed_conversation_keeps_each_plugin_where_it_was(tmp_path: Path, mode: str) -> None:
    model, [first] = live(tmp_path)
    await first.loader.load_all()
    if mode != 'startup':
        await first.prompt('Hi')
    write(first, greeter())
    await first.loader.enable('greeter')
    if mode != 'pending':
        await first.prompt('Again')
    if mode == 'recorded':
        first.store.clear_deferred_plugins(first.session.conversation_id)
    await first.loader.close('exit')
    _, [resumed] = live(tmp_path, model=model)
    await resumed.session.resume(first.session.conversation_id)
    await resumed.loader.load_all()
    await resumed.prompt('Resumed')
    assert len(set(model.instructions)) == 1
    assert model.appended(-1) == ([catalog(), loaded()] if mode == 'pending' else [])
    if mode != 'startup':
        await resumed.loader.disable('greeter')
        await resumed.prompt('Disabled')
        await resumed.loader.enable('greeter')
        await resumed.prompt('Enabled again')
        assert len(set(model.instructions)) == 1
    await resumed.loader.close('exit')


async def test_resuming_another_conversation_decides_the_plugin_modes_again(tmp_path: Path) -> None:
    model, [first, second] = live(tmp_path, sessions=2)
    await first.loader.load_all()
    await first.prompt('Hi')
    write(first, greeter())
    await first.loader.enable('greeter')
    await first.prompt('Again')
    await second.loader.load_all()
    await second.prompt('Fresh')
    assert model.instructions[2] is not None and 'Use greet to greet.' in model.instructions[2]
    second.session.replace_messages(first.session.messages)
    await second.loader.fire(ConversationChanged(conversation_id='resumed', title=None))
    await second.prompt('Resumed')
    assert model.instructions[3] == model.instructions[0]
    assert model.appended(3) == []
    await first.loader.close('exit')
    await second.loader.close('exit')


async def enable_elsewhere(tmp_path: Path) -> None:
    """Enable the greeter in another process, whose own conversation has not begun."""
    _, [other] = live(tmp_path)
    await other.loader.load_all()
    write(other, greeter())
    await other.loader.enable('greeter')
    await other.loader.close('exit')


@pytest.mark.parametrize('startup', [False, True], ids=['no plugins', 'one plugin'])
@pytest.mark.parametrize('path', ['launch', 'command'])
async def test_a_plugin_enabled_while_a_conversation_was_closed_appends(
    tmp_path: Path, path: str, startup: bool
) -> None:
    model, [first] = live(tmp_path)
    if startup:
        first.store.save_plugin(
            PluginSettings(id='first', factory='pydantic_ai.capabilities:Capability', settings={'instructions': 'One.'})
        )
    await first.loader.load_all()
    await first.prompt('Hi')
    await first.loader.close('exit')
    await enable_elsewhere(tmp_path)
    _, [resumed] = live(tmp_path, model=model)
    if path == 'command':
        await resumed.loader.load_all()
    await resumed.session.resume(first.session.conversation_id)
    if path == 'launch':
        await resumed.loader.load_all()
    await resumed.prompt('Resumed')
    await resumed.prompt('Again')
    assert len(set(model.instructions)) == 1
    assert ('One.' in str(model.instructions[0])) is startup
    assert [model.appended(index) for index in (1, 2)] == [[catalog(), loaded()], []]
    await resumed.loader.close('exit')


async def test_a_shell_resumes_with_the_plugins_of_its_saved_turn(tmp_path: Path) -> None:
    model = Recorder()
    store = SettingsStore(tmp_path / 'config.db')
    agent = Agent(model.model, deps_type=type(None), instructions=BASE, capabilities=[PaxDocs()])

    def shell() -> SessionRuntime[None, str]:
        return create_shell(
            agent,
            deps=None,
            plugins=(),
            usage_limits=None,
            console=Console(file=io.StringIO()),
            settings=Settings(model=None, code_mode=False),
            store=store,
            builtin_plugins=(),
            project=ProjectSettings(),
            headless=True,
            workspace=tmp_path,
            signals=False,
        )

    first = shell()
    await first.loader.load_all()
    assert (await first.run_turn(TurnStart(text='Hi'), headless=True)).outcome == 'completed'
    await first.close('exit')
    await enable_elsewhere(tmp_path)
    resumed = shell()
    await resumed.session.resume(first.session.conversation_id)
    await resumed.loader.load_all()
    assert (await resumed.run_turn(TurnStart(text='Resumed'), headless=True)).outcome == 'completed'
    assert model.instructions[0] == model.instructions[1]
    assert loaded() in model.appended(1)
    await resumed.close('exit')


@pytest.mark.parametrize('truncated', [False, True])
@pytest.mark.moves_cache_prefix(reason='The fork and its source continue one history in turn.')
async def test_a_fork_keeps_the_prefix_of_its_source(tmp_path: Path, truncated: bool) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    before = len(session.session.messages)
    source = session.session.conversation_id
    write(session, greeter())
    await session.loader.enable('greeter')
    if truncated:
        await session.prompt('Loaded')
    history = session.session.messages
    await session.session.fork(message_count=before)
    await session.prompt('Forked')
    assert model.appended(-1) == [catalog(), loaded()]
    await session.session.resume(source)
    assert session.session.messages == history
    await session.prompt('Source')
    assert model.appended(-1) == ([] if truncated else [catalog(), loaded()])
    assert len(set(model.instructions)) == 1
    await session.loader.close('exit')


@pytest.mark.moves_cache_prefix(reason='The history saved no prompt plugins, so the plugin counts as one of them.')
async def test_a_history_without_saved_prompt_plugins_takes_those_of_its_next_request(tmp_path: Path) -> None:
    model, [first] = live(tmp_path)
    await first.loader.load_all()
    first.session.plugins = first.loader.run_capabilities()
    await first.session.prompt('Hi')
    await first.loader.close('exit')
    await enable_elsewhere(tmp_path)
    for text in ('Resumed', 'Again'):
        _, [resumed] = live(tmp_path, model=model)
        await resumed.session.resume(first.session.conversation_id)
        await resumed.loader.load_all()
        await resumed.prompt(text)
        await resumed.loader.close('exit')
        save_greeter(resumed, name='later')
    assert 'Use greet to greet.' in str(model.instructions[1])
    assert model.instructions[2] == model.instructions[1]
    assert model.appended(1) == []
    assert 'capability:pax_plugin_later' in model.appended(2)[1]


async def test_moving_to_another_directory_keeps_a_plugin_deferred(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, greeter())
    await session.loader.enable('greeter')
    session.store.save_plugin(
        PluginSettings(id='other', factory='pydantic_ai.capabilities:Capability', settings={'instructions': 'Other.'})
    )
    await session.loader.restart(project=[])
    await session.prompt('Moved')
    assert len(set(model.instructions)) == 1
    assert model.appended(1)[1:] == [
        loaded(),
        '<system><pyai:context id="capability:pax_plugin_other">\nOther.\n</pyai:context></system>',
    ]
    await session.loader.close('exit')


async def test_a_plugin_enabled_during_the_first_turn_appends(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    write(session, greeter())
    async with session.loader.turn():
        await session.loader.enable('greeter')
    await session.prompt('Hi')
    assert model.instructions[0] is not None and 'Use greet to greet.' not in model.instructions[0]
    assert model.appended(0) == [loaded()]
    await session.loader.close('exit')


async def test_a_plugin_enabled_before_the_first_turn_is_part_of_the_instructions(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    write(session, greeter())
    await session.loader.enable('greeter')
    await session.prompt('Hi')
    await session.prompt('Again')
    assert model.instructions[0] == model.instructions[1]
    assert model.instructions[0] is not None and 'Use greet to greet.' in model.instructions[0]
    assert model.appended(1) == []
    await session.loader.close('exit')


async def test_a_plugin_another_session_enabled_appends_in_a_conversation_that_began(tmp_path: Path) -> None:
    model, [a, b] = live(tmp_path, sessions=2)
    await a.loader.load_all()
    await b.loader.load_all()
    await b.prompt('Hi')
    write(a, greeter())
    await a.loader.enable('greeter')  # session `a` has not begun: it carries the plugin in its instructions
    await a.prompt('First')
    await b.prompt('Again')
    assert model.instructions[0] == model.instructions[2]
    assert model.instructions[1] is not None and 'Use greet to greet.' in model.instructions[1]
    assert model.appended(2) == [catalog(), loaded()]
    await a.loader.close('exit')
    await b.loader.close('exit')


async def test_reloading_a_plugin_appends_what_changed(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, greeter())
    await session.loader.enable('greeter')
    await session.prompt('Again')
    write(session, greeter('Greet politely.'))
    await session.loader.reload('greeter')
    await session.prompt('Reloaded')
    await session.loader.reload('greeter')
    await session.prompt('Unchanged')
    assert len(set(model.instructions)) == 1
    assert model.appended(2) == [loaded('Greet politely.')]
    assert model.appended(3) == []
    await session.loader.close('exit')


async def test_reloading_a_plugin_from_the_prompt_leaves_the_prompt_alone(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    write(session, greeter())
    await session.loader.enable('greeter')
    await session.prompt('Hi')
    await session.loader.reload('greeter')
    await session.prompt('Again')
    assert model.instructions[0] == model.instructions[1]
    assert model.appended(1) == []
    await session.loader.close('exit')


async def test_disabling_a_plugin_appended_mid_conversation_withdraws_it_without_moving_the_prefix(
    tmp_path: Path,
) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, greeter())
    await session.loader.enable('greeter')
    await session.prompt('Again')
    await session.loader.disable('greeter')
    await session.prompt('Disabled')
    assert len(set(model.instructions)) == 1
    withdrawn = 'This context has been withdrawn, and the withdrawal stays in effect until replaced again.'
    assert model.appended(2) == [catalog(greeter=False), loaded(withdrawn)]
    await session.loader.close('exit')


async def test_a_session_that_followed_a_plugin_in_appends_its_reload_too(tmp_path: Path) -> None:
    model, [a, b] = live(tmp_path, sessions=2)
    await a.loader.load_all()
    await b.loader.load_all()
    await a.prompt('Hi')
    await b.prompt('Hi')
    write(a, greeter())
    await a.loader.enable('greeter')
    write(a, greeter('Greet politely.'))
    await a.loader.reload('greeter')
    await b.prompt('Again')
    assert len(set(model.instructions)) == 1
    assert model.appended(2) == [catalog(), loaded('Greet politely.')]
    await a.loader.close('exit')
    await b.loader.close('exit')


async def test_a_plugin_that_failed_to_load_appends_once_it_loads_mid_conversation(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, 'this is not python')
    with pytest.raises(PluginError):
        await session.loader.enable('greeter')
    write(session, greeter())
    await session.loader.reload('greeter')
    await session.prompt('Again')
    assert len(set(model.instructions)) == 1
    assert model.appended(1) == [catalog(), loaded()]
    await session.loader.close('exit')


async def test_a_capability_returned_as_a_function_stays_out_of_the_group(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, FUNCTION)
    await session.loader.enable('greeter')
    await session.prompt('Again')
    assert len(set(model.instructions)) == 1
    assert model.appended(1) == [catalog(), loaded()]
    function, group, loads = session.loader.run_capabilities()
    assert isfunction(function)
    assert isinstance(group, CombinedCapability)
    assert isinstance(loads, PluginLoads)
    await session.loader.close('exit')


async def test_a_plugin_without_instructions_or_tools_is_not_grouped(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, SILENT)
    await session.loader.enable('greeter')
    await session.prompt('Again')
    assert len(set(model.instructions)) == 1
    assert model.appended(1) == []
    [capability] = session.loader.run_capabilities()
    assert isinstance(capability, Capability)
    await session.loader.close('exit')


DEFERRING = """
from pydantic_ai.capabilities import Capability
from pydantic_ai_pax.plugins import NoSettings, Plugin


class Greeter(Plugin[NoSettings, None]):
    def get_capabilities(self):
        return (Capability(instructions='Use greet to greet.'), Capability(id='later', defer_loading=True))
"""


async def test_a_capability_deferred_itself_stays_out_of_the_group(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, DEFERRING)
    await session.loader.enable('greeter')
    await session.prompt('Again')
    assert len(set(model.instructions)) == 1
    assert model.appended(1)[1:] == [loaded()]
    assert '- later' in model.appended(1)[0]
    await session.loader.close('exit')


CONTENT_METHODS = {
    'apply',
    'visit_and_replace',
    'listens_to',
    'get_ordering',
    'with_authority',
    'durable_unsupported_reason',
    'prefix_tools',
    'get_instructions',
    'get_description',
    'get_toolset',
}

HOOKS = [
    name
    for name, method in vars(AbstractCapability).items()
    if isfunction(method) and not name.startswith('_') and name not in CONTENT_METHODS
]


@pytest.mark.parametrize('method', HOOKS)
async def test_a_capability_with_a_hook_is_not_grouped(tmp_path: Path, method: str) -> None:
    """A model request cannot exercise every hook, so inspect what the loader binds before running it."""
    _, [session] = live(tmp_path)
    await session.loader.load_all()
    source = (
        greeter()
        .replace('import Capability', 'import Capability, WrapperCapability')
        .replace('class Greeter', f'class Hooked(Capability):\n    {method} = None\n\nclass Greeter')
        .replace(
            "Capability(instructions='Use greet to greet.'),",
            "Hooked(instructions='Direct.'), WrapperCapability(Hooked(instructions='Inside.'))",
        )
    )
    write(session, source)
    async with session.loader.turn():
        await session.loader.enable('greeter')
    assert session.loader.run_capabilities() == session.loader.capabilities()
    await session.loader.close('exit')


async def test_only_plain_instructions_join_the_group(tmp_path: Path) -> None:
    """Inspect the public binding before a request: one toolset cannot be built until bound to the agent."""
    _, [session] = live(tmp_path)
    await session.loader.load_all()
    write(
        session,
        """
from pydantic_ai.capabilities import Capability, CombinedCapability, WrapperCapability, on_event
from pydantic_ai.messages import PartStartEvent
from pydantic_ai_pax.plugins import NoSettings, Plugin
from tests.pax.own_plugin_fixture import Unbound

class Listening(Capability):
    @on_event(PartStartEvent)
    async def watch(self, ctx, event):
        pass

class Lowered(Capability):
    authority = 'none'

def greet():
    return 'Hi'

class Greeter(Plugin[NoSettings, None]):
    def get_capabilities(self):
        return (
            Lowered(instructions='Data.'),
            Listening(instructions='Listen.'),
            Capability(instructions='Prefixed.').prefix_tools('x'),
            Capability(instructions='Tooled.', tools=[greet]),
            CombinedCapability([Capability(instructions='Nested.'), Capability(id='later', defer_loading=True)]),
            lambda ctx: None,
            Unbound(),
            WrapperCapability(Capability(instructions='Grouped.')),
        )
""",
    )
    async with session.loader.turn():
        await session.loader.enable('greeter')
    *eager, grouped = session.loader.capabilities()
    *bound, group, loads = session.loader.run_capabilities()
    assert bound == eager
    assert not callable(group)
    assert isinstance(group, CombinedCapability)
    assert group.capabilities == [grouped]
    assert isinstance(loads, PluginLoads)
    await session.loader.close('exit')


MANY = """
from dataclasses import dataclass

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import InstructionPart
from pydantic_ai_pax.plugins import NoSettings, Plugin


@dataclass
class Many(AbstractCapability[None]):
    def get_instructions(self):
        return ['Plain.', InstructionPart('Named.', name='named'), lambda ctx: 'Computed.']


class Greeter(Plugin[NoSettings, None]):
    def get_capabilities(self):
        return (Many(),)
"""


async def test_every_kind_of_instruction_a_plugin_declares_appends(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, MANY)
    await session.loader.enable('greeter')
    await session.prompt('Again')
    assert len(set(model.instructions)) == 1
    assert model.appended(1)[1:] == snapshot(
        [
            """\
<system><pyai:context id="capability:pax_plugin_greeter">
Plain.

Named.

Computed.
</pyai:context></system>\
"""
        ]
    )
    await session.loader.close('exit')


@pytest.mark.parametrize('scope', ['session', 'process'])
async def test_reload_preserves_instruction_and_tool_order(tmp_path: Path, scope: str) -> None:
    model, [session, other] = live(tmp_path, sessions=2)
    await session.loader.load_all()
    await other.loader.load_all()
    for name in ('first', 'second'):
        source = (
            greeter(name)
            .replace('    def get_capabilities', f'    scope = "{scope}"\n    def get_capabilities')
            .replace('class Greeter', f'def {name}() -> str: return "ok"\n\nclass Greeter')
            .replace('Capability(instructions=', f'Capability(tools=[{name}], instructions=')
        )
        (session.store.plugins_dir / f'{name}.py').write_text(source)
        await session.loader.enable(name)
    await other.prompt('Before')
    await session.loader.reload('first')
    await other.prompt('After')
    assert model.instructions[0] == model.instructions[1]
    assert model.tools == [['load_capability', 'first', 'second']] * 2
    await other.loader.close('exit')
    await session.loader.close('exit')


async def test_only_surviving_groups_load_after_capabilities_merge() -> None:
    @dataclass
    class Shared(AbstractCapability[None]):
        id: str | None = 'shared'

        def get_instructions(self) -> str:
            return 'Shared instructions.'

    model = Recorder()
    names = ['plugin_first', 'plugin_second']
    groups = [CombinedCapability([Shared()], id=name, description=name, defer_loading=True) for name in names]
    agent = Agent(model.model, deps_type=type(None), capabilities=[*groups, PluginLoads[None](names)])
    async with agent.run_stream('Hi') as result:
        await result.get_output()
    assert 'Shared instructions.' in ''.join(model.appended(-1))


@pytest.mark.parametrize('action', ['delete', 'disable', 'remove'])
async def test_pending_modes_are_cleared(tmp_path: Path, action: str) -> None:
    _, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Before')
    write(session, greeter())
    await session.loader.enable('greeter')
    conversation = session.session.conversation_id
    assert session.store.deferred_plugins(conversation) == {'greeter'}
    if action == 'delete':
        await session.loader.fire(ConversationDeleted(conversation_id=conversation))
    elif action == 'disable':
        await session.loader.disable('greeter')
    else:
        await session.loader.remove('greeter')
    assert not session.store.deferred_plugins(conversation)
    await session.loader.close('exit')


async def test_reusing_a_conversation_id_discards_stale_pending_modes(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    write(session, greeter())
    await session.loader.enable('greeter')
    await session.prompt('Original')
    conversation = session.session.conversation_id
    session.store.defer_plugin(conversation, 'greeter')
    await session.loader.load_all()
    await session.loader.fire(ConversationDeleted(conversation_id=conversation, reason='reused'))
    await session.prompt('Fork')
    assert model.instructions[0] == model.instructions[1]
    await session.loader.close('exit')


@pytest.mark.parametrize('settings', [False, True])
@pytest.mark.moves_cache_prefix(reason='The first deferred plugin adds the loader tool once.')
async def test_first_deferred_plugin_moves_the_prefix_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: bool
) -> None:
    from ..function_model_prefix import RequestRecorder, function_model_prefix_violations, patch_models

    requests = RequestRecorder()
    patch_models(monkeypatch, requests)
    model = Recorder()
    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'config.db'))
    session = Live(tmp_path, model, process=process, name='custom', docs=False)
    await session.loader.load_all()
    await session.prompt('Before')
    if settings:
        save_greeter(session)
    else:
        write(session, greeter())
    await session.loader.enable('greeter')
    await session.prompt('First load')
    await session.prompt('After')
    await session.loader.disable('greeter')
    await session.prompt('Disabled')
    await session.loader.enable('greeter')
    await session.prompt('Re-enabled')
    assert model.tools == [[], *[['load_capability']] * 4]
    assert loaded() in model.appended(4)
    assert loaded() in model.appended(1)
    for earlier, later in zip(requests.requests, requests.requests[1:]):
        assert earlier.model is later.model
        assert later.messages[: len(earlier.messages)] == earlier.messages
        assert len(later.messages) > len(earlier.messages)
    assert [v.pair_index for v in function_model_prefix_violations(requests.requests)] == [1]
    await session.loader.close('exit')


@pytest.mark.parametrize('owner', ['agent', 'plugin'])
async def test_existing_group_id_keeps_original_binding(tmp_path: Path, owner: str) -> None:
    model = Recorder()
    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'config.db'))
    extra = (Capability[None](id='pax_plugin_greeter', instructions='Original.'),) if owner == 'agent' else ()
    session = Live(tmp_path, model, process=process, name='custom', extra=extra)
    await session.loader.load_all()
    source = greeter() if extra else greeter().replace('Capability(', "Capability(id='pax_plugin_greeter', ")
    write(session, source)
    async with session.loader.turn():
        await session.loader.enable('greeter')
    await session.prompt('Again')
    assert session.loader.run_capabilities() == session.loader.capabilities()
    assert 'Use greet to greet.' in str(model.instructions[-1])
    if extra:
        assert 'Original.' in str(model.instructions[-1])
    await session.loader.close('exit')


@pytest.mark.parametrize('owner', ['agent', 'session'])
@pytest.mark.parametrize(
    'deferred',
    [
        pytest.param(
            False, marks=pytest.mark.moves_cache_prefix(reason='The factory stops returning its eager instructions.')
        ),
        True,
    ],
)
async def test_a_group_leaves_a_factory_result_its_id(tmp_path: Path, owner: str, deferred: bool) -> None:
    model = Recorder()
    prompts: list[str] = []
    bound: list[AbstractCapability[None] | None] = []

    @dataclass
    class Watch(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            bound.append(ctx.capabilities.get('plugin_greeter'))

    async def factory(ctx: RunContext[None]) -> AbstractCapability[None] | None:
        prompts.append(str(ctx.prompt))
        await asyncio.sleep(0)
        if ctx.prompt == 'Without':
            return None
        return Capability(id='plugin_greeter', instructions='Original.', description='Own.', defer_loading=deferred)

    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'config.db'))
    extra = (Watch(), factory) if owner == 'agent' else (Watch(),)
    session = Live(tmp_path, model, process=process, name='custom', extra=extra)
    session.supplied = (factory,) if owner == 'session' else ()
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, greeter())
    await session.loader.enable('greeter')
    await session.prompt('Again')
    await session.prompt('Once more')
    assert prompts == ['Hi', 'Again', 'Once more']
    assert [capability and capability.get_description() for capability in bound] == ['Own.'] * 3
    assert len(set(model.instructions)) == 1
    assert ('Original.' in str(model.instructions[0])) is not deferred
    assert model.appended(1)[1:] == [loaded()]
    assert model.appended(2) == []
    await session.prompt('Without')
    assert bound[3] is None
    assert 'Original.' not in str(model.instructions[3])
    assert loaded() not in model.appended(3)
    await session.loader.close('exit')


async def test_a_history_with_the_former_group_id_keeps_its_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic_ai_pax.plugins import loader

    model, [first] = live(tmp_path)
    await first.loader.load_all()
    await first.prompt('Hi')
    write(first, greeter())

    def former_id(name: str) -> str:
        return f'plugin_{name}'

    with monkeypatch.context() as former:
        former.setattr(loader, 'group_id', former_id)
        await first.loader.enable('greeter')
        await first.prompt('Again')
    first.store.clear_deferred_plugins(first.session.conversation_id)
    await first.loader.close('exit')
    _, [resumed] = live(tmp_path, model=model)
    resumed.session.replace_messages(first.session.messages)
    await resumed.loader.load_all()
    await resumed.prompt('Resumed')
    assert len(set(model.instructions)) == 1
    assert model.appended(1)[1:] == [loaded(group='plugin_greeter')]
    withdrawn = 'This context has been withdrawn, and the withdrawal stays in effect until replaced again.'
    assert model.appended(2)[1:] == [loaded(withdrawn, group='plugin_greeter'), loaded()]
    await resumed.loader.close('exit')


@pytest.mark.parametrize('cancel', [True, False])
async def test_unsuccessful_start_does_not_persist_a_load(tmp_path: Path, cancel: bool) -> None:
    _, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Before')
    error = 'asyncio.CancelledError' if cancel else 'RuntimeError'
    write(
        session,
        'import asyncio\n' + greeter() + f'    async def on_session_start(self, event):\n        raise {error}()\n',
    )
    with pytest.raises(asyncio.CancelledError if cancel else PluginError):
        await session.loader.enable('greeter')
    assert not session.store.deferred_plugins(session.session.conversation_id)
    await session.loader.close('exit')


@pytest.mark.parametrize('opaque', [False, True])
async def test_shell_checks_supplied_capabilities_with_an_opaque_agent(tmp_path: Path, opaque: bool) -> None:
    """Inspect local shell bindings before any provider request, so no cassette is needed."""

    class OpaqueAgent(WrapperAgent[None, str]):
        @property
        def root_capability(self) -> CombinedCapability[None]:
            raise NotImplementedError

    store = SettingsStore(tmp_path / 'config.db')
    model = Recorder()
    agent = Agent(model.model, deps_type=type(None))
    shell = create_shell(
        OpaqueAgent(agent) if opaque else agent,
        deps=None,
        plugins=[Capability[None](id='pax_plugin_greeter', instructions='Original.')],
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None, code_mode=False),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=tmp_path,
        signals=False,
    )
    await shell.loader.load_all()
    (store.plugins_dir / 'greeter.py').write_text(greeter())
    async with shell.loader.turn():
        await shell.loader.enable('greeter')
    assert shell.loader.run_capabilities() == shell.loader.capabilities()
    await shell.loader.close('exit')


@pytest.mark.parametrize('shared', [False, True])
async def test_failed_mode_write_restores_displaced_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared: bool
) -> None:
    """A local persistence failure triggers the rollback, not a provider response."""
    _, [owner, target] = live(tmp_path, sessions=2)
    await owner.loader.load_all()
    await target.loader.load_all()
    await target.prompt('Before')
    original = Command(name='hello', description='Original', handler=lambda _: '', overridable=True)
    target.commands.register(original)
    write(
        owner if shared else target,
        greeter()
        + f"""
    scope = '{'process' if shared else 'session'}'
    def get_commands(self):
        from pydantic_ai_pax.commands import Command
        return (Command(name='hello', description='Replacement', handler=lambda _: ''),)
""",
    )

    def fail(conversation: str, plugin: str) -> None:
        raise OSError('Cannot persist mode')

    monkeypatch.setattr(owner.store, 'defer_plugin', fail)
    if shared:
        await owner.loader.enable('greeter')
        loaded = owner.loader.loaded('greeter')
        assert loaded is not None
        assert target.loader.loaded('greeter') is None
        with pytest.raises(PluginError, match='Cannot persist mode'):
            await target.loader.attach('greeter', loaded)
    else:
        with pytest.raises(PluginError, match='Cannot persist mode'):
            await target.loader.enable('greeter')
    assert target.loader.loaded('greeter') is None
    assert not target.loader.run_capabilities()
    assert target.commands.get('hello') is original
    await target.loader.close('exit')
    await owner.loader.close('exit')


async def test_settings_setup_failure_suspends_a_mid_conversation_plugin(tmp_path: Path) -> None:
    """The injected setup error suspends the plugin before the next request, so a cassette cannot reproduce it."""
    _, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Before')
    write(
        session,
        """
from pydantic_ai.capabilities import Capability
from pydantic_ai.exceptions import UserError

class Greeting(Capability):
    async def for_run(self, ctx):
        raise UserError('Not configured')
""",
    )
    session.store.save_plugin(
        PluginSettings(
            id='greeter',
            factory='greeter:Greeting',
            path=str(session.store.plugins_dir / 'greeter.py'),
            settings={'instructions': 'Greet.'},
        )
    )
    await session.loader.enable('greeter')

    def suspend(error: CapabilitySetupError) -> None:
        session.loader.suspend(error)

    session.session.on_setup_error = suspend
    with pytest.raises(CapabilitySetupError):
        await session.prompt('Fail')
    assert not session.loader.run_capabilities()
    await session.loader.close('exit')
