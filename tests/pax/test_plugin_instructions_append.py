"""A plugin loaded mid-conversation appends its instructions; the instructions sent before stay byte-identical.

The plugins here contribute instructions only, so the repo's prefix guard (it renders each test conversation as an
Anthropic request and fails one whose cached prefix moves) checks every test below.
"""

import io
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from inline_snapshot import snapshot
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_pax import Session
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import SessionStart
from pydantic_ai_pax.plugins.appended_instructions import AppendedInstructions
from pydantic_ai_pax.plugins.loader import PluginError, PluginLoader
from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins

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
        return (Capability(), lambda ctx: Capability())
"""
BASE = 'You are Pax.'


def greeter(text: str = 'Use greet to greet.') -> str:
    return GREETER.replace('{text}', text)


@dataclass
class Recorder:
    """The model; it records the instructions and the last request of every model request."""

    instructions: list[str | None] = field(default_factory=list[str | None])
    requests: list[ModelRequest] = field(default_factory=list[ModelRequest])

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        self.instructions.append(info.instructions)
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        self.requests.append(last)
        yield 'ok'

    def appended(self, index: int) -> list[str]:
        """What the request at `index` carries after the user's prompt: the changes appended to the conversation."""
        return [str(part.content) for part in self.requests[index].parts if isinstance(part, UserPromptPart)][1:]


class Live:
    """One live session of a process: its loader, its conversation, and a prompt that binds what is loaded now."""

    def __init__(self, tmp_path: Path, model: Recorder, *, process: ProcessPlugins[None], name: str) -> None:
        self.store = process.store
        self.store.plugins_dir.mkdir(exist_ok=True)
        self.agent = Agent(FunctionModel(stream_function=model), instructions=BASE)
        self.session = Session(self.agent, deps=None, workspace=tmp_path)
        self.loader: PluginLoader[None] = PluginLoader(
            process=process,
            console=Console(file=io.StringIO()),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=self.agent, settings=self.store.load()),
            conversation=self.session,
            workspace=lambda: tmp_path,
            live_id=name,
        )

    async def prompt(self, text: str) -> None:
        # Between turns the shell binds the session's plugins again, as `SessionRuntime.run_plugins` does.
        self.session.plugins = self.loader.run_capabilities()
        await self.session.prompt(text)


def live(tmp_path: Path, *, sessions: int = 1) -> tuple[Recorder, list[Live]]:
    model = Recorder()
    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'config.db'))
    return model, [Live(tmp_path, model, process=process, name=f's{index}') for index in range(sessions)]


def write(session: Live, source: str) -> None:
    (session.store.plugins_dir / 'greeter.py').write_text(source)


async def test_a_plugin_enabled_mid_conversation_appends_its_instructions(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, greeter())
    await session.loader.enable('greeter')
    await session.prompt('Again')
    await session.prompt('Once more')
    assert model.instructions == [BASE] * 3
    assert model.appended(0) == []
    assert model.appended(1) == [
        '<system><pyai:context id="capability:plugin_greeter:0">\nUse greet to greet.\n</pyai:context></system>'
    ]
    # Stated once: the third request is not sent it again.
    assert model.appended(2) == []
    await session.loader.close('exit')


async def test_a_plugin_enabled_before_the_first_turn_is_part_of_the_instructions(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    write(session, greeter())
    await session.loader.enable('greeter')
    await session.prompt('Hi')
    await session.prompt('Again')
    assert model.instructions == [f'{BASE}\n\nUse greet to greet.'] * 2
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
    assert model.instructions == [BASE, f'{BASE}\n\nUse greet to greet.', BASE]
    assert model.appended(2) == [
        '<system><pyai:context id="capability:plugin_greeter:0">\nUse greet to greet.\n</pyai:context></system>'
    ]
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
    assert model.instructions == [BASE] * 4
    assert model.appended(2) == [
        '<system><pyai:context id="capability:plugin_greeter:0">\nGreet politely.\n</pyai:context></system>'
    ]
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
    assert model.instructions == [f'{BASE}\n\nUse greet to greet.'] * 2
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
    assert model.instructions == [BASE] * 3
    assert model.appended(2) == [
        '<system><pyai:context id="capability:plugin_greeter:0">\nThis context has been withdrawn, '
        'and the withdrawal stays in effect until replaced again.\n</pyai:context></system>'
    ]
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
    assert model.instructions == [BASE] * 3
    assert model.appended(2) == [
        '<system><pyai:context id="capability:plugin_greeter:0">\nGreet politely.\n</pyai:context></system>'
    ]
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
    assert model.instructions == [BASE] * 2
    assert model.appended(1) == [
        '<system><pyai:context id="capability:plugin_greeter:0">\nUse greet to greet.\n</pyai:context></system>'
    ]
    await session.loader.close('exit')


async def test_capabilities_without_instructions_are_bound_as_they_are(tmp_path: Path) -> None:
    model, [session] = live(tmp_path)
    await session.loader.load_all()
    await session.prompt('Hi')
    write(session, SILENT)
    await session.loader.enable('greeter')
    await session.prompt('Again')
    assert model.instructions == [BASE] * 2
    assert model.appended(1) == []
    bound = session.loader.run_capabilities()
    assert not any(isinstance(capability, AppendedInstructions) for capability in bound)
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
    assert model.instructions == [BASE] * 2
    assert model.appended(1) == snapshot(
        [
            """\
<system><pyai:context id="capability:plugin_greeter:0">
Plain.
</pyai:context></system>\
""",
            """\
<system><pyai:context id="capability:plugin_greeter:named">
Named.
</pyai:context></system>\
""",
            """\
<system><pyai:context id="capability:plugin_greeter:2">
Computed.
</pyai:context></system>\
""",
        ]
    )
    await session.loader.close('exit')
