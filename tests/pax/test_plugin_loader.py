"""Loading, unloading, reloading, and dispatching between turns."""

import asyncio
import gc
import importlib
import io
import json
import re
import sys
import weakref
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import anyio
import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel, JsonValue
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    CAPABILITY_EVENT_TYPES,
    CAPABILITY_PART_TYPES,
    CUSTOM_EVENT_TYPES,
    Authority,
    InstructionDeltaPart,
    ModelRequest,
    ToolReturnPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.workspaces import AuthorityWorkspace, LocalWorkspaceBackend, Workspace
from pydantic_ai_harness.repo_context import AgentContextInventory
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary, SavedConversation
from pydantic_ai_pax import DEFAULT_PLUGINS, logfire_oauth
from pydantic_ai_pax.builtin_plugins.repo_context import RepoContextPlugin
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import SETTING_FIELDS, PluginSettings
from pydantic_ai_pax.config.credential_store import load_credentials, save_credentials
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.logfire_oauth import LogfireSignIn
from pydantic_ai_pax.mcp.tokens import OAuthSignIn
from pydantic_ai_pax.pkce import PKCESignIn, PublicClient
from pydantic_ai_pax.plugins import (
    LiveSession,
    NoSettings,
    Plugin,
    PluginError,
    PluginHost,
    PluginSettingsError,
    SessionCatalog,
    SessionEnd,
    SessionStart,
    Transcript,
    TurnEnd,
    TurnStart,
    load_plugin,
    loader as loader_module,
)
from pydantic_ai_pax.plugins.factories import ChangedKindError, forget_file, import_file
from pydantic_ai_pax.plugins.keys import KeySlot
from pydantic_ai_pax.plugins.loader import TURN_NOTICE, PluginLoader
from pydantic_ai_pax.plugins.menus import SettingsMenu
from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins, handling
from tests.lazy_hint_utils import lazy_hint_source
from tests.pax.home import fake_home

RECORDER = """
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.plugins import Plugin, SessionEnd, SessionStart, TurnEnd, TurnStart

LOADS = globals().get('LOADS', 0) + 1


class Recorder(Plugin):
    def get_commands(self):
        return [Command(name='{command}', description='From plugin', handler=lambda _: 'ok')]

    async def on_session_start(self, event: SessionStart) -> None:
        self.host.console.print('{name} started')

    async def on_session_end(self, event: SessionEnd) -> None:
        host = self.host
        host.console.print('{name} stopped ' + event.reason)
        {end_body}

    async def on_turn_start(self, event: TurnStart) -> None:
        {start_body}

    async def on_turn_end(self, event: TurnEnd) -> None:
        {turn_end_body}
"""


class Catalog(SessionCatalog):
    """A session's own catalog, told apart by identity; these tests never read it."""

    @property
    def follows_workspace(self) -> bool:
        raise NotImplementedError  # pragma: no cover

    async def listing(self, **_: object) -> list[ConversationSummary]:
        raise NotImplementedError  # pragma: no cover

    async def saved(self, conversation_id: str) -> SavedConversation:
        raise NotImplementedError  # pragma: no cover

    async def rename(self, conversation_id: str, title: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def delete(self, conversation_id: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def fork(self, conversation_id: str) -> ConversationSummary:
        raise NotImplementedError  # pragma: no cover

    archive = unarchive = fork


class Harness:
    def __init__(
        self,
        tmp_path: Path,
        *,
        builtin: tuple[PluginSettings, ...] = (),
        project: tuple[PluginSettings, ...] = (),
        process: ProcessPlugins[None] | None = None,
        name: str = 'one',
        settings_overrides: dict[str, dict[str, JsonValue]] | None = None,
    ) -> None:
        """One session; with `process`, one of several live sessions joined to it, told apart by `name`."""
        self.store = process.store if process is not None else SettingsStore(tmp_path / 'config.db')
        self.store.plugins_dir.mkdir(exist_ok=True)
        self.output = io.StringIO()
        self.commands = Commands()
        self.commands.register(Command(name='help', description='Built in', handler=lambda _: ''))
        self.conversation = Transcript()
        self.name = name
        self.sessions = Catalog()
        self.loader: PluginLoader[None] = PluginLoader(
            store=None if process is not None else self.store,
            process=process,
            console=Console(file=self.output, width=200),
            conversation=self.conversation,
            commands=self.commands,
            sessions=self.sessions,
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
            builtin=builtin,
            project=project,
            session_id=lambda: f'conversation-{name}',
            default_model=lambda: self.model(),
            default_model_name=lambda: self.model(),
            live_id=name,
            settings_overrides=settings_overrides,
        )

    async def model(self) -> str:
        return f'model-{self.name}'

    def write(
        self,
        name: str,
        *,
        command: str | None = None,
        end_body: str = 'pass',
        start_body: str = 'pass',
        turn_end_body: str = 'pass',
    ) -> Path:
        path = self.store.plugins_dir / f'{name}.py'
        path.write_text(
            RECORDER.format(
                name=name,
                command=command or name,
                end_body=end_body,
                start_body=start_body,
                turn_end_body=turn_end_body,
            )
        )
        return path

    @property
    def text(self) -> str:
        return self.output.getvalue()


SEGMENT = """
from pydantic_ai_pax.plugins import Plugin


class Segment(Plugin):
    def get_status_segments(self):
        return [lambda: 'in {name}']
"""


async def test_status_segments_follow_load_and_unload(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    (harness.store.plugins_dir / 'segment.py').write_text(SEGMENT.format(name='segment'))
    assert harness.loader.status_segments() == []
    await harness.loader.load_all()
    assert [segment() for segment in harness.loader.status_segments()] == ['in segment']
    await harness.loader.disable('segment')
    assert harness.loader.status_segments() == []


async def test_startup_reads_the_declarations_once_per_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Startup reads the declarations to order them, then once per plugin it loads, not for every lookup."""
    harness = Harness(tmp_path)
    for name in ('alpha', 'beta', 'gamma'):
        harness.write(name)
    reads = 0
    declared = ProcessPlugins.declared

    def counted(
        self: ProcessPlugins[None], project: Mapping[str, PluginSettings], *, console: Console
    ) -> dict[str, PluginSettings]:
        nonlocal reads
        reads += 1
        return declared(self, project, console=console)

    monkeypatch.setattr(ProcessPlugins, 'declared', counted)
    await harness.loader.load_all()
    assert reads == 4
    await harness.loader.close('eof')


@pytest.mark.parametrize(('first', 'shown'), [('zulu', 'zulu'), ('logfire', 'observability')])
async def test_registration_order_follows_the_shipped_declarations(tmp_path: Path, first: str, shown: str) -> None:
    """Names order the menu and the list; the built-in declarations order what a turn sees first."""

    def shipped(name: str) -> PluginSettings:
        path = tmp_path / f'shipped_{name}.py'
        path.write_text(
            RECORDER.format(name=name, command=name, end_body='pass', start_body='pass', turn_end_body='pass')
        )
        return PluginSettings(id=name, factory=name, path=str(path))

    harness = Harness(tmp_path, builtin=(shipped(first), shipped('alpha')))
    harness.write('mike')
    await harness.loader.load_all()
    assert [entry.name for entry in harness.loader.entries()] == ['alpha', 'mike', shown]
    assert harness.text.index(f'{first} started') < harness.text.index('alpha started')
    assert harness.text.index('alpha started') < harness.text.index('mike started')


async def test_startup_creates_the_plugins_folder(tmp_path: Path) -> None:
    """So installing a drop-in is one copy, without first finding and creating the folder."""
    harness = Harness(tmp_path)
    harness.store.plugins_dir.rmdir()
    await harness.loader.load_all()
    assert harness.store.plugins_dir.is_dir()
    await harness.loader.load_all()  # already there: nothing to do
    assert harness.text == ''


async def test_startup_leaves_the_plugins_folder_alone_when_plugins_are_off(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.store.plugins_dir.rmdir()
    harness.loader.enabled = False
    await harness.loader.load_all()
    assert not harness.store.plugins_dir.exists()


async def test_startup_reports_a_plugins_folder_it_cannot_create_and_carries_on(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.store.plugins_dir.rmdir()
    harness.store.plugins_dir.write_text('a file where the folder belongs')
    await harness.loader.load_all()
    assert 'Cannot create the plugins folder:' in harness.text
    assert harness.loader.entries() == []


async def test_folder_discovery_and_load_order(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.write('beta')
    harness.write('alpha')
    (harness.store.plugins_dir / '_private.py').write_text('raise AssertionError')
    (harness.store.plugins_dir / 'not-a-name.py').write_text('raise AssertionError')
    (harness.store.plugins_dir / 'pkg').mkdir()
    (harness.store.plugins_dir / 'pkg' / '__init__.py').write_text(
        'from pydantic_ai_pax.plugins import Plugin\nclass Empty(Plugin):\n    pass\n'
    )
    (harness.store.plugins_dir / 'empty').mkdir()
    await harness.loader.load_all()
    assert [entry.name for entry in harness.loader.entries()] == ['alpha', 'beta', 'pkg']
    assert all(entry.loaded is not None for entry in harness.loader.entries())
    assert harness.text.index('alpha started') < harness.text.index('beta started')
    assert {command.name for command in harness.commands} == {'help', 'alpha', 'beta'}
    await harness.loader.close('eof')
    assert harness.text.index('beta stopped eof') < harness.text.index('alpha stopped eof')
    assert {command.name for command in harness.commands} == {'help'}
    assert harness.loader.capabilities() == []


async def test_add_saves_settings_only_once_activation_accepts_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / 'site' / 'clai_strict'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text(
        'from pydantic import BaseModel, JsonValue, ConfigDict\n'
        'from pydantic_ai_pax.plugins import Plugin, SessionStart\n'
        'class Settings(BaseModel):\n'
        "    model_config = ConfigDict(extra='forbid')\n"
        '    fail_on_start: bool = False\n'
        'class Strict(Plugin[Settings]):\n'
        '    async def on_session_start(self, event: SessionStart) -> None:\n'
        '        if self.settings.fail_on_start:\n'
        "            Settings.model_validate({'unexpected': 1})\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / 'site'))  # pyright: ignore[reportUnknownMemberType]
    harness = Harness(tmp_path)
    with pytest.raises(PluginSettingsError):
        await harness.loader.command(['add', 'strict', 'clai_strict', '{"secret": "s3cr3t"}'])
    assert harness.store.plugins() == []
    assert b's3cr3t' not in (tmp_path / 'config.db').read_bytes()
    with pytest.raises(PluginError) as raised:
        await harness.loader.command(['add', 'strict', 'clai_strict', '{"fail_on_start": true}'])
    assert not isinstance(raised.value, PluginSettingsError), 'a ValidationError after activation is not about settings'
    assert [plugin.settings for plugin in harness.store.plugins()] == [{'fail_on_start': True}]


async def test_add_keeps_settings_the_plugin_saves_while_activating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / 'site' / 'clai_migrating'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text(
        'from pydantic import BaseModel, JsonValue\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class Settings(BaseModel):\n'
        '    version: int = 1\n'
        'class Migrating(Plugin[Settings]):\n'
        '    def __init__(self, host, settings):\n'
        '        super().__init__(host, settings)\n'
        '        host.save_settings(settings.model_copy(update={"version": 2}))\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path / 'site'))  # pyright: ignore[reportUnknownMemberType]
    harness = Harness(tmp_path)
    assert await harness.loader.command(['add', 'migrating', 'clai_migrating', '{"version": 1}']) == (
        'Added and loaded migrating.'
    )
    assert [plugin.settings for plugin in harness.store.plugins()] == [{'version': 2}]


@pytest.mark.parametrize(
    'name, body',
    [
        (
            'clai_lazy_init',
            'class Lazy(AbstractCapability[None]):\n'
            '    def __init__(self, *, limit: Decimal | int = 1) -> None:\n'
            '        self.limit = limit\n',
        ),
        ('clai_lazy_dataclass', '@dataclass\nclass Lazy(AbstractCapability[None]):\n    limit: Decimal | int = 1\n'),
    ],
)
async def test_capability_class_with_type_checking_only_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, body: str
) -> None:
    """Not a VCR test: loading a capability class makes no model request."""
    header = (
        'from dataclasses import dataclass\n'
        'from typing import TYPE_CHECKING\n'
        'from pydantic_ai.capabilities import AbstractCapability\n'
        'if TYPE_CHECKING:\n'
        '    from decimal import Decimal\n'
    )
    site_modules(tmp_path, monkeypatch, **{name: lazy_hint_source(header + body)})
    harness = Harness(tmp_path)

    assert await harness.loader.command(['add', 'lazy', f'{name}:Lazy', '{"limit": 2}']) == 'Added and loaded lazy.'


async def test_declared_plugin_and_capability_classes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / 'site' / 'clai_extras'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    (package / 'caps.py').write_text(
        'from pydantic_ai.capabilities import AbstractCapability, Capability\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class Unsigned(dict, AbstractCapability[None]):\n'
        '    pass\n'
        'class Greeter(Capability[None]):\n'
        "    def __init__(self, *, greeting: str = 'hi') -> None:\n"
        '        super().__init__(instructions=greeting)\n'
        'class Installer(Plugin):\n'
        '    def get_capabilities(self):\n'
        "        return [Greeter(greeting='yo')]\n"
        'class Other(Plugin):\n'
        '    pass\n'
        'NOT_A_PLUGIN = 3\n'
    )
    (package / 'single.py').write_text(
        'from clai_extras.caps import Installer\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class _Base(Plugin):\n'
        '    pass\n'
        'class Single(_Base):\n'
        '    def get_capabilities(self):\n'
        '        return Installer.get_capabilities(self)\n'
    )
    (package / 'legacy.py').write_text('def activate(host):\n    pass\n')
    monkeypatch.syspath_prepend(str(tmp_path / 'site'))  # pyright: ignore[reportUnknownMemberType]
    harness = Harness(tmp_path)
    assert (
        await harness.loader.command(['add', 'greeter', 'clai_extras.caps:Greeter', '{"greeting": "hello"}'])
        == 'Added and loaded greeter.'
    )
    assert (
        await harness.loader.command(['add', 'installer', 'clai_extras.caps:Installer'])
        == 'Added and loaded installer.'
    )
    assert await harness.loader.command(['add', 'single', 'clai_extras.single']) == 'Added and loaded single.'
    assert len(harness.loader.capabilities()) == 3
    with pytest.raises(PluginSettingsError, match=r'clai_extras.caps:Greeter does not take these settings'):
        await harness.loader.command(['add', 'typo', 'clai_extras.caps:Greeter', '{"greting": "hello"}'])
    assert 'typo' not in {plugin.id for plugin in harness.store.plugins()}
    assert (
        await harness.loader.command(['add', 'unsigned', 'clai_extras.caps:Unsigned']) == 'Added and loaded unsigned.'
    )
    assert await harness.loader.command(['remove', 'unsigned']) == 'Removed unsigned.'
    with pytest.raises(PluginError, match='neither a `Plugin` nor a capability class'):
        await harness.loader.command(['add', 'number', 'clai_extras.caps:NOT_A_PLUGIN'])
    with pytest.raises(PluginError, match='neither a `Plugin` nor a capability class'):
        await harness.loader.command(['add', 'wrong', 'pathlib:Path'])
    with pytest.raises(PluginError, match='neither a `Plugin` nor a capability class'):
        await harness.loader.command(['add', 'empty', 'clai_extras'])
    with pytest.raises(PluginError, match=r'defines several plugins \(Installer, Other\); name one as'):
        await harness.loader.command(['add', 'several', 'clai_extras.caps'])
    for name, factory in [('legacy', 'clai_extras.legacy'), ('legacy_attr', 'clai_extras.legacy:activate')]:
        with pytest.raises(PluginError) as legacy:
            await harness.loader.command(['add', name, factory])
        assert str(legacy.value) == (
            f'Plugin {name!r}: TypeError: {factory} is an `activate(host)` function; plugins are now `Plugin`'
            ' subclasses. See "What a plugin declares" in docs/writing-plugins.md.'
        )
    guide = Path(__file__).parents[2] / 'src' / 'pydantic_ai_pax' / 'docs' / 'writing-plugins.md'
    assert '\n## What a plugin declares\n' in guide.read_text()
    with pytest.raises(PluginError, match='ModuleNotFoundError'):
        await harness.loader.command(['add', 'missing', 'clai_extras.nope'])
    listing = await harness.loader.command(['list'])
    assert 'greeter: clai_extras.caps:Greeter (enabled, loaded)' in listing
    assert 'missing: clai_extras.nope (enabled, failed: ModuleNotFoundError' in listing
    await harness.loader.command(['reload', 'greeter'])
    assert len(harness.loader.capabilities()) == 3
    assert await harness.loader.command(['remove', 'greeter']) == 'Removed greeter.'
    assert len(harness.loader.capabilities()) == 2


async def test_load_all_skips_missing_plugin_modules_quietly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / 'site' / 'clai_broken'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    (package / 'plugin.py').write_text('import clai_missing_dependency\n')
    monkeypatch.syspath_prepend(str(tmp_path / 'site'))  # pyright: ignore[reportUnknownMemberType]
    harness = Harness(tmp_path)
    # Saved by a Pax version that shipped a `retired` built-in; this one does not.
    harness.store.save_plugin(PluginSettings(id='retired', factory='pydantic_clai2.retired'))
    harness.store.save_plugin(PluginSettings(id='gone', factory='clai_gone.plugin:activate'))
    harness.store.save_plugin(PluginSettings(id='broken', factory='clai_broken.plugin'))
    await harness.loader.load_all()
    states = {entry.name: entry.state for entry in harness.loader.entries()}
    assert states['retired'] == "enabled, failed: ModuleNotFoundError: No module named 'pydantic_ai_pax.retired'"
    assert states['gone'] == "enabled, failed: ModuleNotFoundError: No module named 'clai_gone'"
    assert harness.text == ("Plugin 'broken': ModuleNotFoundError: No module named 'clai_missing_dependency'\n")
    with pytest.raises(PluginError, match=r"No module named 'pydantic_ai_pax\.retired'"):
        await harness.loader.command(['enable', 'retired'])


async def test_failed_load_leaves_nothing_registered(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.write('clash', command='help')
    harness.write('explode', end_body='pass', start_body='pass')
    (harness.store.plugins_dir / 'explode.py').write_text(
        'from pydantic_ai_pax.commands import Command\n'
        'from pydantic_ai_pax.plugins import Plugin, SessionStart\n'
        'class Explode(Plugin):\n'
        '    def get_commands(self):\n'
        "        return [Command(name='boom', description='x', handler=lambda _: '')]\n"
        '    async def on_session_start(self, event: SessionStart) -> None:\n'
        "        raise RuntimeError('start failed')\n"
    )
    (harness.store.plugins_dir / 'syntax.py').write_text('def activate(host):\n    return (\n')
    await harness.loader.load_all()
    assert {command.name for command in harness.commands} == {'help'}
    states = {entry.name: entry.state for entry in harness.loader.entries()}
    assert states['clash'].startswith('enabled, failed: ValueError')
    assert states['explode'] == 'enabled, failed: RuntimeError: start failed'
    assert states['syntax'].startswith('enabled, failed: SyntaxError')
    assert "Plugin 'clash'" in harness.text and "Plugin 'syntax'" in harness.text
    assert harness.loader.capabilities() == []
    with pytest.raises(PluginError, match='duplicate command: help'):
        await harness.loader.load('clash', reason='enabled')


async def test_saved_settings_persist_and_a_failed_start_after_saving_can_load_again(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    (harness.store.plugins_dir / 'tuned.py').write_text(
        'from pydantic import BaseModel, JsonValue\n'
        'from pydantic_ai_pax.plugins import Plugin, SessionStart\n'
        'class Tuned(BaseModel):\n'
        '    level: int = 1\n'
        'class TunedPlugin(Plugin[Tuned]):\n'
        '    async def on_session_start(self, event: SessionStart) -> None:\n'
        '        level = self.settings.level\n'
        '        self.host.save_settings(Tuned(level=level + 1))\n'
        '        if level == 1:\n'
        "            raise RuntimeError('first start fails')\n"
    )
    await harness.loader.load_all()
    [entry] = harness.loader.entries()
    assert entry.state == 'enabled, failed: RuntimeError: first start fails'
    assert harness.store.plugins()[0].settings == {'level': 2}
    await harness.loader.load('tuned', reason='enabled')
    assert harness.loader.entries()[0].state == 'enabled, loaded'
    assert harness.store.plugins()[0].settings == {'level': 3}


async def test_enable_disable_reload_persist_and_refresh_module(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.write('counter', end_body='pass')
    await harness.loader.load_all()
    await harness.loader.load('counter', reason='enabled')
    assert await harness.loader.command(['disable', 'counter']) == 'Disabled counter.'
    assert 'counter stopped exit' in harness.text
    assert harness.loader.capabilities() == []
    assert [plugin.enabled for plugin in harness.store.plugins()] == [False]
    assert 'counter' not in {command.name for command in harness.commands}
    fresh = PluginLoader[None](
        store=harness.store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )
    await fresh.load_all()
    assert fresh.entries()[0].state == 'disabled'
    assert await harness.loader.command(['enable', 'counter']) == 'Enabled counter.'
    assert harness.store.plugins()[0].enabled
    assert await harness.loader.command(['reload', 'counter']) == 'Reloaded counter.'
    assert harness.text.count('counter started') == 3
    message = await harness.loader.command(['remove', 'counter'])
    assert message.startswith('Disabled counter. Delete ')
    assert not harness.store.plugins()[0].enabled
    assert harness.loader.entries()[0].state == 'disabled'


async def test_session_start_says_why_the_plugin_loaded(tmp_path: Path) -> None:
    """Not a VCR test: loading plugins and dispatching `SessionStart` make no model request."""
    harness = Harness(tmp_path)
    (harness.store.plugins_dir / 'why.py').write_text(
        'from pydantic_ai_pax.plugins import Plugin, SessionStart\n'
        'class Why(Plugin):\n'
        '    async def on_session_start(self, event: SessionStart) -> None:\n'
        "        self.host.console.print('why ' + event.reason)\n"
    )
    await harness.loader.load_all()
    await harness.loader.disable('why')
    await harness.loader.enable('why')
    await harness.loader.reload('why')
    await harness.loader.reload_here('why')
    # Catching up with another session's change: a reload there, or a load there.
    await harness.loader.follow('why', again=True)
    await harness.loader.unload('why')
    await harness.loader.follow('why', again=False)
    await harness.loader.unload('why')
    await harness.loader.follow('why', again=True)
    assert re.findall(r'why (\w+)', harness.text) == [
        'startup',
        'enabled',
        'reloaded',
        'requested',
        'reloaded',
        'enabled',
        'enabled',
    ]


async def test_session_start_reason_after_settings_remove_add_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`reloaded` only when it was loaded here just before, else `enabled`.

    Not a VCR test: loading plugins and dispatching `SessionStart` make no model request.
    """
    (tmp_path / 'why_plugin.py').write_text(
        'from pydantic import BaseModel\n'
        'from pydantic_ai_pax.plugins import Plugin, SessionStart\n'
        'class WhySettings(BaseModel):\n'
        '    level: int = 0\n'
        'class Why(Plugin[WhySettings]):\n'
        '    async def on_session_start(self, event: SessionStart) -> None:\n'
        "        self.host.console.print('why ' + event.reason)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))  # pyright: ignore[reportUnknownMemberType]
    harness = Harness(tmp_path, builtin=(PluginSettings(id='why', factory='why_plugin'),))
    loader = harness.loader
    await loader.load_all()
    loaded = loader.loaded('why')
    assert loaded is not None
    await loader.save_settings('why', loaded.plugin.settings.model_copy(update={'level': 1}))
    await loader.command(['remove', 'why'])
    await loader.disable('why')
    await loader.command(['remove', 'why'])
    await loader.command(['add', 'why', 'why_plugin', '{"level": 2}'])
    await loader.command(['remove', 'why'])
    with pytest.raises(PluginSettingsError):
        await loader.command(['add', 'why', 'why_plugin', '{"level": "x"}'])
    await loader.restart(project=())
    assert re.findall(r'why (\w+)', harness.text) == [
        'startup',
        'reloaded',  # settings saved
        'reloaded',  # defaults restored while loaded
        'enabled',  # defaults restored while disabled
        'reloaded',  # added over the loaded built-in
        'reloaded',  # removed again
        'reloaded',  # the rejected add puts it back
        'reloaded',  # restart, as for another folder
    ]
    (harness.store.plugins_dir / 'late.py').write_text(
        'from pydantic_ai_pax.plugins import Plugin, SessionStart\n'
        'class Late(Plugin):\n'
        '    async def on_session_start(self, event: SessionStart) -> None:\n'
        "        self.host.console.print('late ' + event.reason)\n"
    )
    await loader.restart(project=())
    assert re.findall(r'why (\w+)', harness.text)[-1] == 'reloaded'
    assert re.findall(r'late (\w+)', harness.text) == ['enabled'], 'not loaded here before the restart'


async def test_plugins_unloaded_during_a_turn_end_after_it(tmp_path: Path) -> None:
    """The running agent still holds what they declared, so `session_end` waits for the turn."""
    harness = Harness(tmp_path)
    harness.write('alpha', end_body="host.console.print('alpha cleaned')")
    harness.write('beta', end_body="raise RuntimeError('beta cleanup')")
    (harness.store.plugins_dir / 'gamma.py').write_text(
        'from pydantic_ai.capabilities import Hooks\nfrom pydantic_ai_pax.plugins import Plugin\n\n\n'
        'class Gamma(Plugin):\n    def get_capabilities(self):\n        return (Hooks(),)\n'
    )
    await harness.loader.load_all()
    async with harness.loader.turn():
        assert await harness.loader.command(['disable', 'alpha']) == 'Disabled alpha.'
        assert await harness.loader.command(['disable', 'gamma']) == f'Disabled gamma.\n{TURN_NOTICE}'
        assert await harness.loader.command(['reload', 'beta']) == 'Reloaded beta.'
        assert 'alpha' not in harness.commands
        assert [plugin.enabled for plugin in harness.store.plugins()] == [False, False]
        assert harness.loader.capabilities() == []
        assert harness.text.count('beta started') == 2
        assert 'stopped' not in harness.text
    assert harness.text.index('alpha stopped exit') < harness.text.index('alpha cleaned')
    assert harness.text.index('alpha cleaned') < harness.text.index('beta stopped exit')
    assert "Plugin 'beta': RuntimeError: beta cleanup" in harness.text
    await harness.loader.disable('beta')
    assert harness.text.count('beta stopped exit') == 2


async def test_a_cancelled_turn_still_ends_the_plugins_it_unloaded(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.write(
        'alpha', end_body="await __import__('anyio').lowlevel.checkpoint()\n        host.console.print('cleaned')"
    )
    await harness.loader.load_all()
    with anyio.CancelScope() as scope:
        async with harness.loader.turn():
            await harness.loader.disable('alpha')
            scope.cancel()
            await anyio.lowlevel.checkpoint()
    assert scope.cancelled_caught
    assert 'alpha stopped exit\ncleaned' in harness.text


async def test_save_settings_keeps_a_declaration_saved_after_load(tmp_path: Path) -> None:
    """Another Pax process may replace the declaration while this one has the plugin loaded."""

    class Chosen(BaseModel):
        level: int

    harness = Harness(tmp_path)
    path = harness.write('counter')
    await harness.loader.load('counter', reason='enabled')
    newer = PluginSettings(id='counter', factory='counter:Recorder', path=str(path), settings={'level': 1})
    harness.store.save_plugin(newer)
    loaded = harness.loader.entries()[0].loaded
    assert loaded is not None
    loaded.host.save_settings(Chosen(level=2))
    assert harness.store.plugins() == [newer.model_copy(update={'settings': {'level': 2}})]


TUNED = """
\"\"\"Takes a level.\"\"\"

from pydantic import BaseModel, JsonValue

from pydantic_ai_pax.plugins import Plugin


class TunedSettings(BaseModel):
    level: int = 1


class Tuned(Plugin[TunedSettings]):
    pass
"""


async def test_plugins_catalog_saves_only_a_loaded_plugins_own_settings(tmp_path: Path) -> None:
    """`host.plugins` is the loader; `save_settings` takes the loaded plugin's own model, as its menu would save."""

    class Other(BaseModel):
        level: int = 2

    harness = Harness(tmp_path)
    harness.write('plain')
    (harness.store.plugins_dir / 'tuned.py').write_text(TUNED)
    await harness.loader.load('plain', reason='enabled')
    await harness.loader.load('tuned', reason='enabled')
    loaded = harness.loader.entries()[0].loaded
    assert loaded is not None and loaded.host.plugins is harness.loader
    [plain, tuned] = harness.loader.listing()
    assert (plain.name, plain.settings_model, plain.settings, plain.provides) == (
        'plain',
        None,
        None,
        '1 command, 4 hooks',
    )
    assert tuned.settings_model is not None and tuned.settings is not None
    assert (tuned.description, tuned.origin, tuned.status) == ('Takes a level.', 'drop-in', 'on')

    with pytest.raises(TypeError, match='tuned takes TunedSettings, not Other'):
        await harness.loader.save_settings('tuned', Other())
    with pytest.raises(ValueError, match='plain takes no settings'):
        await harness.loader.save_settings('plain', NoSettings())
    await harness.loader.save_settings('tuned', tuned.settings_model.model_validate({'level': 4}))
    assert [saved.settings for saved in harness.store.plugins() if saved.id == 'tuned'] == [{'level': 4}]
    await harness.loader.disable('tuned')
    with pytest.raises(ValueError, match='tuned is not loaded'):
        await harness.loader.save_settings('tuned', tuned.settings)


DECLARED = """
\"\"\"Declares its settings menu.\"\"\"

from pydantic import BaseModel, JsonValue

from pydantic_ai_pax.plugins import Plugin
from pydantic_ai_pax.plugins.menus import FieldRow, SettingsMenu


class LevelSettings(BaseModel):
    level: int = 1


class Levels:
    title = 'Levels'

    def __init__(self, host):
        self.host = host

    def rows(self):
        return [FieldRow(key='level', label='level', description='How much.', default='1')]

    def current(self, row):
        return str(self.host.settings(LevelSettings).level)

    def problem(self, row, text):
        return None

    def apply(self, row, raw):
        self.host.save_settings(LevelSettings(level=int(raw)))
        return f'Saved {row.label}.'

    def reset(self, row):
        return 'Reset.'


class Declared(Plugin[LevelSettings]):
    def settings_menu(self):
        return SettingsMenu(source=Levels(self.host))
"""


MAYBE_DECLARED = """
from pydantic_ai_pax.plugins import Plugin


class MaybeDeclared(Plugin):
    def settings_menu(self):
        return None
"""


async def test_a_settings_menu_that_returns_none_is_no_menu(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    (harness.store.plugins_dir / 'maybe.py').write_text(MAYBE_DECLARED)
    await harness.loader.load('maybe', reason='enabled')
    [info] = harness.loader.listing()
    assert (info.settings_menu, harness.loader.configurable('maybe')) == (False, False)
    with pytest.raises(ValueError, match='Plugin maybe has no settings menu'):
        await harness.loader.configure('maybe')


async def test_plugins_catalog_edits_only_a_declared_menu_one_edit_at_a_time(tmp_path: Path) -> None:
    """`edit_settings` runs one edit on a declared menu and reloads after a change; other edits wait their turn."""
    harness = Harness(tmp_path)
    harness.write('plain')
    (harness.store.plugins_dir / 'tuned.py').write_text(TUNED)
    (harness.store.plugins_dir / 'declared.py').write_text(DECLARED)
    for name in ('declared', 'plain', 'tuned'):
        await harness.loader.load(name, reason='enabled')
    assert [(info.name, info.settings_menu) for info in harness.loader.listing()] == [
        ('declared', True),
        ('plain', False),
        ('tuned', False),
    ]
    # Neither of the others declares a menu: nothing to edit through, nor to configure.
    assert harness.loader.settings_menu('tuned') is None
    with pytest.raises(ValueError, match='tuned declares no settings menu'):
        await harness.loader.edit_settings('tuned', lambda menu: anyio.sleep(0))
    with pytest.raises(ValueError, match='Plugin plain has no settings menu'):
        await harness.loader.configure('plain')

    before = harness.loader.entries()[0].loaded

    async def edit(menu: SettingsMenu) -> str:
        # While one edit runs, the menu is open: another, or the terminal's, is refused.
        with pytest.raises(ValueError, match='settings menu of declared is already open'):
            await harness.loader.configure('declared')
        [row] = menu.source.rows()
        assert menu.source.current(row) == '1'
        return menu.source.apply(row, '7')

    assert await harness.loader.edit_settings('declared', edit) == 'Saved level.'
    # It saved new settings, so it loaded again with them.
    after = harness.loader.entries()[0].loaded
    assert after is not None and after is not before
    menu = harness.loader.settings_menu('declared')
    assert menu is not None and menu.source.current(menu.source.rows()[0]) == '7'
    await harness.loader.disable('declared')
    assert harness.loader.settings_menu('declared') is None


async def test_an_unknown_plugin_is_a_lookup_error(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    assert harness.loader.settings_menu('missing') is None
    for change in (harness.loader.enable, harness.loader.disable, harness.loader.reload):
        with pytest.raises(LookupError, match=r'^Unknown plugin: missing$') as raised:
            await change('missing')
        # Still a `ValueError`, as it was, so `/plugins` shows it as a usage error.
        assert isinstance(raised.value, ValueError)


async def test_concurrent_unloads_end_a_plugin_once(tmp_path: Path) -> None:
    """Two browser tabs, or the panel and the terminal, may unload the same plugin at once."""
    harness = Harness(tmp_path)
    harness.write('slow', end_body="await __import__('anyio').lowlevel.checkpoint()")
    await harness.loader.load_all()
    await asyncio.gather(harness.loader.unload('slow'), harness.loader.unload('slow'))
    assert harness.text.count('slow stopped exit') == 1


async def test_plugin_changes_run_one_at_a_time(tmp_path: Path) -> None:
    """A disable that arrives while a reload is running waits for it, so it ends off, as saved."""
    harness = Harness(tmp_path)
    harness.write('slow', end_body="await __import__('anyio').lowlevel.checkpoint()")
    await harness.loader.load_all()
    await asyncio.gather(harness.loader.reload('slow'), harness.loader.disable('slow'))
    [slow] = harness.loader.listing()
    assert slow.status == 'off'
    assert harness.text.count('slow stopped exit') == 2
    with pytest.raises(ValueError, match='slow is disabled; enable it before reloading'):
        await harness.loader.reload('slow')


async def test_fire_reports_observers_and_fails_closed_on_turn_start(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.write('rude', turn_end_body="raise RuntimeError('late')")
    harness.write('polite', start_body="event.text += '!'")
    await harness.loader.load_all()
    start = TurnStart(text='hi')
    await harness.loader.fire(start)
    assert start.text == 'hi!'
    await harness.loader.fire(TurnEnd(text='hi', outcome='completed'))
    assert "Plugin 'rude': RuntimeError: late" in harness.text
    harness.write('rude', start_body="raise RuntimeError('no')", end_body="raise RuntimeError('bye')")
    await harness.loader.reload('rude')
    with pytest.raises(PluginError, match="Plugin 'rude': RuntimeError: no"):
        await harness.loader.fire(TurnStart(text='again'))
    await harness.loader.unload('rude')
    assert "Plugin 'rude': RuntimeError: bye" in harness.text
    await harness.loader.unload('rude')


async def test_command_usage_and_unknown_names(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    assert await harness.loader.command([]) == 'No plugins.'
    with pytest.raises(ValueError, match='Usage'):
        await harness.loader.command(['enable'])
    with pytest.raises(ValueError, match='Unknown plugins action'):
        await harness.loader.command(['frobnicate', 'x'])
    with pytest.raises(ValueError, match='Unknown plugin: ghost'):
        await harness.loader.command(['enable', 'ghost'])
    with pytest.raises(ValueError, match='Usage'):
        await harness.loader.command(['add', 'only-name'])


async def test_loaded_entry_survives_file_removal_until_unloaded(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    path = harness.write('ephemeral')
    await harness.loader.load_all()
    path.unlink()
    entry = harness.loader.entries()[0]
    assert entry.name == 'ephemeral' and entry.loaded is not None
    await harness.loader.unload('ephemeral')
    assert harness.loader.entries() == []
    harness.store.save_plugin(PluginSettings(id='ephemeral', factory='ephemeral'))
    assert harness.loader.entries()[0].source == 'ephemeral'
    assert harness.loader.plugins_dir == harness.store.plugins_dir


BUILTIN = (
    PluginSettings(id='hello', factory='pydantic_ai.capabilities:Capability', settings={'instructions': 'Say hello.'}),
)


async def test_builtin_plugins_are_on_by_default_and_overridable(tmp_path: Path) -> None:
    harness = Harness(tmp_path, builtin=BUILTIN)
    await harness.loader.load_all()
    entry = harness.loader.entries()[0]
    assert entry.name == 'hello' and entry.builtin
    assert entry.source == 'pydantic_ai.capabilities:Capability (built-in)'
    assert entry.state == 'enabled, loaded'
    assert len(harness.loader.capabilities()) == 1
    assert harness.store.plugins() == []

    assert await harness.loader.command(['disable', 'hello']) == 'Disabled hello.'
    assert harness.loader.capabilities() == []
    fresh = Harness(tmp_path, builtin=BUILTIN)
    await fresh.loader.load_all()
    assert fresh.loader.entries()[0].state == 'disabled'
    assert fresh.loader.entries()[0].builtin

    message = await fresh.loader.command(['remove', 'hello'])
    assert message == 'hello is built in; restored its defaults. Use /plugins disable hello to turn it off.'
    assert fresh.store.plugins() == []
    assert fresh.loader.entries()[0].state == 'enabled, loaded'


async def test_store_declaration_replaces_a_builtin(tmp_path: Path) -> None:
    harness = Harness(tmp_path, builtin=BUILTIN)
    harness.write('hello')
    harness.store.save_plugin(
        PluginSettings(id='hello', factory='hello', path=str(harness.store.plugins_dir / 'hello.py'))
    )
    await harness.loader.load_all()
    entry = harness.loader.entries()[0]
    assert not entry.builtin and entry.path is not None
    assert 'hello' in {command.name for command in harness.commands}
    assert (await harness.loader.command(['remove', 'hello'])).startswith('Disabled hello.')


async def test_add_replaces_a_builtin_and_remove_restores_it(tmp_path: Path) -> None:
    harness = Harness(tmp_path, builtin=BUILTIN)
    await harness.loader.load_all()
    message = await harness.loader.command(
        ['add', 'hello', 'pydantic_ai.capabilities:Capability', '{"instructions": "Say goodbye."}']
    )
    assert message == 'Replaced built-in hello.'
    entry = harness.loader.entries()[0]
    assert not entry.builtin and entry.state == 'enabled, loaded'
    assert harness.store.plugins()[0].settings == {'instructions': 'Say goodbye.'}
    assert len(harness.loader.capabilities()) == 1

    message = await harness.loader.command(['remove', 'hello'])
    assert message == 'hello is built in; restored its defaults. Use /plugins disable hello to turn it off.'
    entry = harness.loader.entries()[0]
    assert entry.builtin and entry.state == 'enabled, loaded'
    assert harness.store.plugins() == []
    replace = ['add', 'hello', 'pydantic_ai.capabilities:Capability']
    assert await harness.loader.command(replace) == 'Replaced built-in hello.'
    with pytest.raises(ValueError, match='already exists'):
        await harness.loader.command(replace)


PROJECT = (
    PluginSettings(
        id='hello', factory='pydantic_ai.capabilities:Capability', enabled=False, settings={'instructions': 'Project.'}
    ),
)
"""As `load_project_settings` hands them over: declared by the repository, off until the user approves."""


async def test_project_declarations_sit_above_builtins_and_below_the_store(tmp_path: Path) -> None:
    harness = Harness(tmp_path, builtin=BUILTIN, project=PROJECT)
    await harness.loader.load_all()
    hello = harness.loader.entries()[0]
    assert hello.project and not hello.builtin and hello.declaration.settings == {'instructions': 'Project.'}
    assert hello.source == 'pydantic_ai.capabilities:Capability (project)'
    assert hello.state == 'disabled', 'repository code does not run until the user approves it'
    assert harness.loader.capabilities() == [] and harness.store.plugins() == []

    assert await harness.loader.command(['enable', 'hello']) == 'Enabled hello.'
    assert len(harness.loader.capabilities()) == 1
    fresh = Harness(tmp_path, builtin=BUILTIN, project=PROJECT)
    await fresh.loader.load_all()
    entry = fresh.loader.entries()[0]
    assert entry.project and entry.state == 'enabled, loaded', 'approval is remembered in the user store'

    message = await fresh.loader.command(['remove', 'hello'])
    assert (
        message == 'hello is declared by the project; restored its defaults. Use /plugins disable hello to turn it off.'
    )
    assert fresh.loader.entries()[0].state == 'disabled' and fresh.store.plugins() == []

    replace = ['add', 'hello', 'pydantic_ai.capabilities:Capability', '{"instructions": "Mine."}']
    assert await fresh.loader.command(replace) == 'Replaced project hello.'
    assert not fresh.loader.entries()[0].project and fresh.store.plugins()[0].settings == {'instructions': 'Mine.'}
    with pytest.raises(ValueError, match='already exists'):
        await fresh.loader.command(replace)


async def test_remove_restores_a_project_plugin_that_names_a_file(tmp_path: Path) -> None:
    path = tmp_path / 'repo' / 'filed.py'
    path.parent.mkdir()
    path.write_text('from pydantic_ai_pax.plugins import Plugin\nclass Filed(Plugin):\n    pass\n')
    project = (PluginSettings(id='filed', factory='filed', path=str(path), enabled=False),)
    harness = Harness(tmp_path, project=project)
    await harness.loader.load_all()
    assert harness.loader.entries()[0].project and harness.loader.entries()[0].path == path
    assert await harness.loader.command(['enable', 'filed']) == 'Enabled filed.'

    message = await harness.loader.command(['remove', 'filed'])
    assert message.startswith('filed is declared by the project; restored its defaults.')
    assert harness.store.plugins() == [] and harness.loader.entries()[0].state == 'disabled'


@pytest.mark.parametrize(
    'plugin_id',
    [
        'ask_user',
        'repo_context',
        'compaction',
        'persistence',
        'observability',
        'notifications',
        'github',
        'slack',
        'posthog',
        'grain',
        'linear',
    ],
)
def test_saved_builtin_factory_paths_upgrade_without_losing_toggles(tmp_path: Path, plugin_id: str) -> None:
    """Previously saved built-ins follow their new import paths; user replacements do not."""
    builtin = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == plugin_id)
    old_factory = {
        'persistence': 'pydantic_clai2.sessions',
        'ask_user': 'pydantic_clai2.ask_user_menu:activate',
    }.get(plugin_id, builtin.factory.replace('pydantic_ai_pax.builtin_plugins.', 'pydantic_clai2.'))
    harness = Harness(tmp_path, builtin=(builtin,))
    harness.store.save_plugin(builtin.model_copy(update={'factory': old_factory, 'enabled': False}))
    entry = harness.loader.entries()[0]
    assert entry.builtin and entry.declaration.factory == builtin.factory and not entry.declaration.enabled

    harness.store.save_plugin(builtin.model_copy(update={'factory': old_factory, 'settings': {'custom': True}}))
    entry = harness.loader.entries()[0]
    assert not entry.builtin and entry.declaration.factory == builtin.factory
    assert entry.declaration.settings == {'custom': True}

    # An independently named plugin can also have used the old import string.
    harness.store.save_plugin(PluginSettings(id='plain', factory=old_factory))
    assert (
        next(item for item in harness.loader.entries() if item.name == 'plain').declaration.factory == builtin.factory
    )


def test_saved_pydantic_clai2_factories_follow_the_rename(tmp_path: Path) -> None:
    """Databases from before the rename to `pydantic-ai-pax` name its modules under `pydantic_clai2`."""
    web = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'web')
    harness = Harness(tmp_path, builtin=(web,))
    harness.store.save_plugin(web.model_copy(update={'factory': 'pydantic_clai2.builtin_plugins.web', 'enabled': True}))
    harness.store.save_plugin(
        PluginSettings(id='client', factory='pydantic_clai2.builtin_plugins.web.client:WebClient')
    )
    harness.store.save_plugin(PluginSettings(id='drop_in', factory='pydantic_clai2_plugins.mine'))
    harness.store.save_plugin(
        PluginSettings(id='legacy_folder', factory='pydantic_clai2_plugins_0123456789abcdef.my_plugin:MyPlugin')
    )
    assert {entry.name: entry.declaration.factory for entry in harness.loader.entries()} == {
        'web': 'pydantic_ai_pax.builtin_plugins.web',
        'client': 'pydantic_ai_pax.builtin_plugins.web.client:WebClient',
        'drop_in': 'pydantic_clai2_plugins.mine',
        'legacy_folder': 'pax_plugins_0123456789abcdef.my_plugin:MyPlugin',
    }


async def test_drop_in_plugin_uses_pax_plugins_namespace_and_loads_legacy_factory(tmp_path: Path) -> None:
    """Drop-in files import under `pax_plugins_<hash>`, and saved `pydantic_clai2_plugins_*` factories still load."""
    harness = Harness(tmp_path)
    harness.store.plugins_dir.mkdir(parents=True, exist_ok=True)
    plugin_file = harness.store.plugins_dir / 'hello.py'
    plugin_file.write_text(
        'from pydantic_ai_pax.plugins import NoSettings, Plugin\nclass HelloPlugin(Plugin[NoSettings]):\n    pass\n',
        encoding='utf-8',
    )
    await harness.loader.load_all()
    loaded = next(entry.loaded for entry in harness.loader.entries() if entry.name == 'hello')
    assert loaded is not None
    assert loaded.plugin.__class__.__module__.startswith('pax_plugins_')
    assert loaded.plugin.__class__.__module__.endswith('.hello')

    # A declaration saved by an older build under `pydantic_clai2_plugins_*` still loads.
    legacy_namespace = loaded.plugin.__class__.__module__.replace('pax_plugins_', 'pydantic_clai2_plugins_', 1)
    harness.store.save_plugin(
        PluginSettings(id='hello_legacy', factory=f'{legacy_namespace}:HelloPlugin', path=str(plugin_file))
    )
    reloaded = Harness(tmp_path)
    await reloaded.loader.load_all()
    legacy_loaded = next(entry.loaded for entry in reloaded.loader.entries() if entry.name == 'hello_legacy')
    assert legacy_loaded is not None
    assert legacy_loaded.plugin.__class__.__name__ == 'HelloPlugin'
    assert legacy_loaded.plugin.__class__.__module__.startswith('pax_plugins_')


def test_saved_activate_factory_upgrades_to_the_plugin_module(tmp_path: Path) -> None:
    """`ask_user` was declared as `module:activate` before plugins were `Plugin` classes."""
    builtin = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'ask_user')
    harness = Harness(tmp_path, builtin=(builtin,))
    old_factory = f'{builtin.factory}:activate'
    harness.store.save_plugin(builtin.model_copy(update={'factory': old_factory, 'enabled': False}))
    entry = harness.loader.entries()[0]
    assert entry.builtin and entry.declaration.factory == builtin.factory and not entry.declaration.enabled


async def test_repo_context_builtin_loads_the_workspace_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'AGENTS.md').write_text('Answer in haiku.\n')
    monkeypatch.chdir(workspace)
    repo_context = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'repo_context')
    harness = Harness(tmp_path, builtin=(repo_context,))
    await harness.loader.load_all()
    entry = harness.loader.entries()[0]
    assert entry.builtin and entry.state == 'enabled, loaded'
    model = TestModel(call_tools=[])
    await Agent(model, deps_type=type(None), capabilities=harness.loader.capabilities()).run(
        'hi', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model.last_model_request_parameters is not None
    parts = model.last_model_request_parameters.instruction_parts or []
    assert sum('Answer in haiku.' in part.content for part in parts) == 1
    assert model.last_model_request_parameters.function_tools == []

    assert await harness.loader.command(['disable', 'repo_context']) == 'Disabled repo_context.'
    assert harness.loader.capabilities() == []

    knobs = [
        'add',
        'repo_context',
        'pydantic_ai_pax.builtin_plugins.repo_context',
        '{"inventory_tool": true, "walk_up": true}',
    ]
    assert await harness.loader.command(knobs) == 'Replaced built-in repo_context.'
    model = TestModel(call_tools=[])
    await Agent(model, deps_type=type(None), capabilities=harness.loader.capabilities()).run(
        'hi', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model.last_model_request_parameters is not None
    assert [tool.name for tool in model.last_model_request_parameters.function_tools] == ['inventory_agent_context']
    assert (await harness.loader.command(['remove', 'repo_context'])).startswith('repo_context is built in')
    with pytest.raises(PluginError, match='extra_forbidden'):
        await harness.loader.command(
            ['add', 'repo_context', 'pydantic_ai_pax.builtin_plugins.repo_context', '{"filenames": []}']
        )


@pytest.mark.parametrize('under_home', [True, False])
async def test_repo_context_builtin_walks_up_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, under_home: bool
) -> None:
    # Under home the walk stops at home; elsewhere it stops at the repository root.
    base = fake_home() if under_home else tmp_path / 'srv'
    repo = base / 'repo'
    workspace = repo / 'pkg'
    workspace.mkdir(parents=True)
    (repo / '.git').mkdir()
    (workspace / 'AGENTS.md').write_text('project\n')
    (repo / 'AGENTS.md').write_text('repo root\n')
    (base / 'AGENTS.md').write_text('above the repo\n')
    monkeypatch.chdir(workspace)
    repo_context = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'repo_context')
    harness = Harness(tmp_path, builtin=(repo_context,))
    await harness.loader.load_all()

    async def instructions() -> str:
        model = TestModel(call_tools=[])
        await Agent(model, deps_type=type(None), capabilities=harness.loader.capabilities()).run(
            'hi', workspace=LocalWorkspaceBackend(working_dir=workspace)
        )
        assert model.last_model_request_parameters is not None
        return '\n'.join(part.content for part in model.last_model_request_parameters.instruction_parts or [])

    text = await instructions()
    assert text.index('repo root') < text.index('project\n')
    assert ('above the repo' in text) is under_home

    off = '{"walk_up": false}'
    assert await harness.loader.command(['add', 'repo_context', repo_context.factory, off]) == (
        'Replaced built-in repo_context.'
    )
    text = await instructions()
    assert 'project\n' in text and 'repo root' not in text


@pytest.mark.parametrize('authority', ['operator', 'none'])
async def test_repo_context_says_instruction_files_are_loaded_only_when_it_loads_them(
    tmp_path: Path, authority: Authority
) -> None:
    """Below `'operator'` authority `RepoContext` withholds the working directory's file, so the sentences go too."""
    (tmp_path / 'AGENTS.md').write_text('Project rules.')
    repo_context = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'repo_context')
    harness = Harness(tmp_path, builtin=(repo_context,))
    await harness.loader.load_all()
    model = TestModel(call_tools=[])
    await Agent(model, deps_type=type(None), capabilities=harness.loader.capabilities()).run(
        'hi', workspace=AuthorityWorkspace(Workspace(LocalWorkspaceBackend(working_dir=tmp_path)), authority=authority)
    )
    assert model.last_model_request_parameters is not None
    text = '\n'.join(part.content for part in model.last_model_request_parameters.instruction_parts or [])
    assert ('already in your context' in text) is (authority == 'operator')
    assert ('the first time you read' in text) is (authority == 'operator')


@pytest.mark.parametrize('error', ['RuntimeError', 'CancelledError'])
async def test_failed_start_reports_cleanup_error_without_masking_start_failure(tmp_path: Path, error: str) -> None:
    harness = Harness(tmp_path)
    (harness.store.plugins_dir / 'broken_start.py').write_text(
        'from asyncio import CancelledError\n'
        'from pydantic_ai_pax.commands import Command\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class BrokenStart(Plugin):\n'
        '    def get_commands(self):\n'
        '        return [Command(name="temporary", description="temporary", handler=lambda _: "ok")]\n'
        '    async def on_session_start(self, event):\n'
        '        raise RuntimeError("start failed")\n'
        '    async def on_session_end(self, event):\n'
        '        self.host.console.print("cleanup reason " + event.reason)\n'
        f'        raise {error}("cleanup failed")\n'
    )
    with pytest.raises(PluginError, match='start failed'):
        await harness.loader.load('broken_start', reason='enabled')
    assert 'cleanup reason error' in harness.text
    assert 'cleanup failed' in harness.text
    assert 'temporary' not in {command.name for command in harness.commands}
    assert harness.loader.entries()[0].loaded is None
    assert harness.loader.entries()[0].error == 'RuntimeError: start failed'


async def test_external_cancellation_during_failed_start_cleanup_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = anyio.Event()
    cancelled = anyio.Event()
    cleaned = anyio.Event()
    task: asyncio.Task[None] | None = None
    module = ModuleType('cancel_during_cleanup')

    class CancelDuringCleanup(Plugin):
        async def on_session_start(self, event: SessionStart) -> None:
            raise RuntimeError('startup failed')

        async def on_session_end(self, event: SessionEnd) -> None:
            try:
                entered.set()
                await anyio.sleep_forever()
            finally:
                cleaned.set()

    CancelDuringCleanup.__module__ = module.__name__
    module.__dict__['CancelDuringCleanup'] = CancelDuringCleanup
    monkeypatch.setitem(sys.modules, module.__name__, module)
    harness = Harness(tmp_path, builtin=(PluginSettings(id='cancel', factory=module.__name__),))

    async def load() -> None:
        nonlocal task
        task = asyncio.current_task()
        try:
            await harness.loader.load('cancel', reason='enabled')
        except asyncio.CancelledError:
            cancelled.set()
            raise

    with anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(load)
            await entered.wait()
            assert task is not None
            task.cancel()
            await cancelled.wait()
    assert cleaned.is_set()
    assert harness.loader.entries()[0].loaded is None
    assert not harness.loader.capabilities()


@pytest.mark.parametrize('cancel_scope', [False, True])
async def test_failed_load_cleanup_is_bounded_and_continues_after_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_scope: bool
) -> None:
    entered = anyio.Event()
    stopped = anyio.Event()
    failed = anyio.Event()
    cancelled = anyio.Event()
    module = ModuleType('stalled_cleanup')

    class StalledCleanup(Plugin):
        async def on_session_start(self, event: SessionStart) -> None:
            raise RuntimeError('startup failed')

        async def on_session_end(self, event: SessionEnd) -> None:
            try:
                entered.set()
                await anyio.sleep_forever()
            finally:
                stopped.set()

    StalledCleanup.__module__ = module.__name__
    module.__dict__['StalledCleanup'] = StalledCleanup
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr('pydantic_ai_pax.plugins.loader.FAILED_SESSION_END_TIMEOUT', 0.05)
    harness = Harness(tmp_path, builtin=(PluginSettings(id='stalled', factory=module.__name__),))

    async def load() -> None:
        try:
            await harness.loader.load('stalled', reason='enabled')
        except PluginError as exc:
            assert not cancel_scope
            assert 'startup failed' in str(exc)
            failed.set()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    with anyio.fail_after(15):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(load)
            await entered.wait()
            if cancel_scope:
                tasks.cancel_scope.cancel()
            else:
                await failed.wait()
    assert cancelled.is_set() == cancel_scope
    assert stopped.is_set()
    assert 'TimeoutError' in harness.text
    assert harness.loader.entries()[0].loaded is None


SHARED = """
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.plugins import Plugin


class Shared(Plugin):
    scope = 'process'

    def get_commands(self):
        return [Command(name='shared', description='From a process plugin', handler=lambda _: 'ok')]

    async def on_session_start(self, event):
        self.host.console.print(f'shared started in {self.host.live.current().id}')

    async def on_session_end(self, event):
        self.host.console.print(f'shared stopped {event.reason}')

    async def on_turn_end(self, event):
        current = self.host.live.current()
        self.host.console.print(f'turn in {current.id} for {self.host.session_id}')
"""


def two_sessions(tmp_path: Path, *, builtin: tuple[PluginSettings, ...] = ()) -> tuple[Harness, Harness]:
    """Two live sessions of one process, as a Pax serving several sessions will hold them."""
    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'config.db'), builtin=builtin)
    return Harness(tmp_path, process=process, name='a'), Harness(tmp_path, process=process, name='b')


async def test_a_change_in_one_session_reaches_every_live_one(tmp_path: Path) -> None:
    a, b = two_sessions(tmp_path)
    a.write('alpha')
    await a.loader.load_all()
    await b.loader.load_all()
    assert (a.text.count('alpha started'), b.text.count('alpha started')) == (1, 1)
    await a.loader.disable('alpha')
    assert ('alpha stopped exit' in a.text, 'alpha stopped exit' in b.text) == (True, True)
    assert 'alpha' not in a.commands and 'alpha' not in b.commands
    await b.loader.enable('alpha')
    assert (a.text.count('alpha started'), b.text.count('alpha started')) == (2, 2)
    await a.loader.reload('alpha')
    assert (a.text.count('alpha started'), b.text.count('alpha started')) == (3, 3)
    assert 'alpha' in a.commands and 'alpha' in b.commands
    assert await b.loader.remove('alpha') == 'Disabled alpha. Delete {} to remove the plugin itself.'.format(
        a.store.plugins_dir / 'alpha.py'
    )
    assert [entry.status for entry in a.loader.entries()] == ['off']


SHARED_PACKAGE = """
from pydantic_ai_pax.plugins import Plugin, SessionEnd

from . import helper


class Shared(Plugin):
    async def on_session_end(self, event: SessionEnd) -> None:
        from .helper import Marker

        self.host.console.print('same helper' if Marker is helper.Marker else 'other helper')
"""


_PRIVATE_DROP_IN = re.compile(r'pax_plugins_[0-9a-f]{16}_\d+(\.|$)')


def drop_in_modules(before: set[str]) -> set[str]:
    """The drop-in modules added since `before`: each import's private `_<n>` graph, and a single file's stable name."""
    return {name for name in set(sys.modules) - before if name.startswith('pax_plugins_')}


async def test_sessions_loading_one_drop_in_keep_their_own_modules(tmp_path: Path) -> None:
    """A second session importing a drop-in leaves the first's module graph in `sys.modules`, until both unload.

    Not a VCR test: loading and unloading drop-in plugins makes no model request.
    """
    before = set(sys.modules)
    a, b = two_sessions(tmp_path)
    package = a.store.plugins_dir / 'shared'
    package.mkdir()
    (package / '__init__.py').write_text(SHARED_PACKAGE)
    (package / 'helper.py').write_text('class Marker:\n    pass\n')
    await a.loader.load_all()
    first = sys.modules[type(next(entry.loaded for entry in a.loader.entries() if entry.loaded).plugin).__module__]
    await b.loader.load_all()
    assert sys.modules[first.__name__] is first
    assert sys.modules[f'{first.__name__}.helper'] is first.helper
    await a.loader.unload('shared')
    assert 'same helper' in a.text
    assert drop_in_modules(before)
    await b.loader.unload('shared')
    assert 'same helper' in b.text
    assert not drop_in_modules(before)


async def test_a_process_scoped_drop_in_keeps_its_modules_until_its_last_session_closes(tmp_path: Path) -> None:
    """Not a VCR test: loading drop-in plugins and closing sessions makes no model request."""
    before = set(sys.modules)
    a, b = two_sessions(tmp_path)
    package = a.store.plugins_dir / 'shared'
    package.mkdir()
    (package / '__init__.py').write_text(
        SHARED_PACKAGE.replace('class Shared(Plugin):', "class Shared(Plugin):\n    scope = 'process'\n")
    )
    (package / 'helper.py').write_text('class Marker:\n    pass\n')
    await a.loader.load_all()
    await b.loader.load_all()
    modules = drop_in_modules(before)
    assert len({name.partition('.')[0] for name in modules}) == 1, 'built once, so imported once'
    await a.loader.close('exit')
    assert drop_in_modules(before) == modules
    await b.loader.close('eof')
    assert 'same helper' in b.text
    assert not drop_in_modules(before)


async def test_a_drop_in_failing_to_load_leaves_no_modules(tmp_path: Path) -> None:
    """Neither a package failing mid-import nor a drop-in failing to start leaves modules behind.

    Not a VCR test: loading drop-in plugins makes no model request.
    """
    before = set(sys.modules)
    harness = Harness(tmp_path)
    package = harness.store.plugins_dir / 'broken'
    package.mkdir()
    (package / '__init__.py').write_text('from . import helper\nraise RuntimeError("boom")\n')
    (package / 'helper.py').write_text('')
    (harness.store.plugins_dir / 'late.py').write_text(
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class Late(Plugin):\n'
        '    async def on_session_start(self, event):\n'
        '        raise RuntimeError("no start")\n'
    )
    await harness.loader.load_all()
    assert 'boom' in harness.text and 'no start' in harness.text
    assert not drop_in_modules(before)


async def test_reloading_and_removing_a_drop_in_prunes_its_modules(tmp_path: Path) -> None:
    """Not a VCR test: reloading and removing a drop-in plugin makes no model request."""
    before = set(sys.modules)
    harness = Harness(tmp_path)
    harness.write('alpha')
    await harness.loader.load_all()
    await harness.loader.reload('alpha')
    # One private graph, the reload's, and one stable name, shared by every import of the file.
    roots = {name.partition('.')[0] for name in drop_in_modules(before)}
    private = {root for root in roots if _PRIVATE_DROP_IN.match(root)}
    assert len(private) == 1
    assert len(roots - private) == 1
    await harness.loader.remove('alpha')
    assert not drop_in_modules(before)


REPORT_DROP_IN = """
from dataclasses import dataclass

from pydantic_ai.messages import DataCapabilityPart
from pydantic_ai_pax.plugins import NoSettings, Plugin


@dataclass(kw_only=True)
class ReportPart(DataCapabilityPart[str], namespace='dropin_reload', name='report', tag='report'):
    pass


class Reporter(Plugin[NoSettings, None]):
    pass
"""


async def test_a_drop_in_capability_part_kind_survives_reload_and_a_second_session(tmp_path: Path) -> None:
    """A drop-in that declares a capability part kind can be reloaded, and loaded by a second session (#19094).

    A per-import `__module__` made core see each load as a distinct class and reject the duplicate kind; the
    stable name makes every load the same class, so the latest registration wins and the earlier imports stay.

    Not a VCR test: loading and reloading drop-in plugins makes no model request.
    """
    try:
        a, b = two_sessions(tmp_path)
        (a.store.plugins_dir / 'report.py').write_text(REPORT_DROP_IN)

        await a.loader.load_all()
        assert 'Duplicate capability part kind' not in a.text
        first = type(next(entry.loaded for entry in a.loader.entries() if entry.loaded).plugin)
        assert sys.modules[first.__module__].ReportPart is CAPABILITY_PART_TYPES['dropin_reload.report']

        # A reload re-imports the file: core must take the new class as the same kind, not a duplicate.
        await a.loader.reload('report')
        assert 'Duplicate capability part kind' not in a.text
        reloaded = type(next(entry.loaded for entry in a.loader.entries() if entry.loaded).plugin)
        assert reloaded is not first
        assert sys.modules[reloaded.__module__].ReportPart is CAPABILITY_PART_TYPES['dropin_reload.report']

        # A second session loading the same file while the first still holds it must also succeed.
        await b.loader.load_all()
        assert 'Duplicate capability part kind' not in b.text
        second = type(next(entry.loaded for entry in b.loader.entries() if entry.loaded).plugin)
        assert second is not reloaded
        assert sys.modules[second.__module__].ReportPart is CAPABILITY_PART_TYPES['dropin_reload.report']

        # Forgetting the first session's import leaves the second's stable alias, and its registration, in place.
        await a.loader.unload('report')
        assert sys.modules[second.__module__].Reporter is second
        assert CAPABILITY_PART_TYPES['dropin_reload.report'].__module__ == second.__module__
        await b.loader.unload('report')
    finally:
        CAPABILITY_PART_TYPES.pop('dropin_reload.report', None)


def test_a_drop_in_stable_name_goes_to_the_newest_live_import(tmp_path: Path) -> None:
    """Forgetting an import, failed or unloaded, hands a drop-in's stable name to the newest import still live.

    So an older session's classes keep resolving. The file also runs under its stable name already registered:
    code run at import resolves `sys.modules[__name__]`, as `dataclasses` does for a postponed `ClassVar` annotation.

    Not a VCR test: importing a drop-in file makes no model request.
    """
    path = tmp_path / 'hold.py'
    path.write_text('import sys\n\nSEEN = sys.modules[__name__]\n')
    held = import_file('hold', path)
    try:
        assert held.SEEN is held
        with pytest.raises(RuntimeError, match='boom'):
            import_file('hold', path, b'raise RuntimeError("boom")\n')
        assert sys.modules[held.__name__] is held
        newer = import_file('hold', path)
        assert sys.modules[held.__name__] is newer
        forget_file(newer)
        assert sys.modules[held.__name__] is held, 'a newer session unloading leaves the older one its name'
    finally:
        forget_file(held)
    assert held.__name__ not in sys.modules


CHANGING_KIND = """
from dataclasses import dataclass
from typing import ClassVar

from pydantic_ai.messages import DataCapabilityPart


@dataclass(kw_only=True)
class Labelled:
    label: str = ''


@dataclass(kw_only=True)
class ChangingPart(Labelled, DataCapabilityPart[str], namespace='dropin_fields', name='changing', tag='changing'):
    pass
"""

NEW_KIND = """

@dataclass(kw_only=True)
class NewPart(DataCapabilityPart[str], namespace='dropin_fields', name='new', tag='new'):
    pass
"""


def test_a_reload_that_changes_a_kind_s_fields_waits_for_a_restart(tmp_path: Path) -> None:
    """Running a drop-in again with different fields on a part kind it registered is refused, with what to do.

    Core would rebuild a part the earlier class made as the new class when a history holding it is saved, and an
    added field fails there, far from the reload (#19736). The fields compared are the class's effective ones, so a
    field a mixin adds counts. The refused import is undone: the earlier class is registered again, a kind only it
    added is dropped, and the stable name goes back. So is an import that raises after redefining the kind. A reload that leaves the fields alone still runs, and so does one
    that only adds a `ClassVar`.

    Not a VCR test: importing a drop-in file makes no model request.
    """
    path = tmp_path / 'changing.py'
    first = import_file('changing', path, CHANGING_KIND.encode())
    try:
        # The added field is the mixin's, and the import also adds a kind of its own.
        mixin_changed = CHANGING_KIND.replace("label: str = ''\n", "label: str = ''\n    extra: int = 0\n") + NEW_KIND
        with pytest.raises(ChangedKindError, match=r'^Restart Pax to load the changed fields of ChangingPart\.$'):
            import_file('changing', path, mixin_changed.encode())
        assert sys.modules[first.__name__] is first
        assert CAPABILITY_PART_TYPES['dropin_fields.changing'] is first.ChangingPart
        assert 'dropin_fields.new' not in CAPABILITY_PART_TYPES
        # A file that raises after redefining the kind gives its registration back too.
        with pytest.raises(RuntimeError, match='late'):
            import_file('changing', path, (mixin_changed + '\nraise RuntimeError("late")\n').encode())
        assert CAPABILITY_PART_TYPES['dropin_fields.changing'] is first.ChangingPart
        assert 'dropin_fields.new' not in CAPABILITY_PART_TYPES
        forget_file(import_file('changing', path, (CHANGING_KIND + '    note: ClassVar[str] = ""\n').encode()))
    finally:
        forget_file(first)
        CAPABILITY_PART_TYPES.pop('dropin_fields.changing', None)
        CAPABILITY_PART_TYPES.pop('dropin_fields.new', None)


PACKAGE_KIND = """
from dataclasses import dataclass

from pydantic_ai.messages import DataCapabilityPart


@dataclass(kw_only=True)
class ReportPart(DataCapabilityPart[str], namespace='dropin_package', name='report', tag='report'):
    pass
"""


def test_reloading_a_package_drop_in_or_sibling_module_kind_succeeds(tmp_path: Path) -> None:
    """Reloading a package drop-in or sibling-imported module replaces its part registration instead of failing (#19737).

    Even when the earlier import has already been removed from `sys.modules`, core matches the class by its
    recorded source file and `__qualname__`. Two different files claiming one kind, or two classes in one file,
    still raise core's `UserError`.

    Not a VCR test: importing a drop-in file makes no model request.
    """
    package = tmp_path / 'packages' / 'reporting'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text(PACKAGE_KIND)
    conflict = tmp_path / 'packages' / 'conflict'
    conflict.mkdir(parents=True)
    (conflict / '__init__.py').write_text(PACKAGE_KIND)
    files = tmp_path / 'files'
    files.mkdir()
    (files / 'kinds.py').write_text(PACKAGE_KIND.replace("'dropin_package'", "'dropin_sibling'"))
    (files / 'main.py').write_text('from .kinds import ReportPart\n')
    # Beside the package, so it shares the folder's private packages.
    twice = tmp_path / 'packages' / 'twice.py'
    twice.write_text(
        PACKAGE_KIND.replace("'dropin_package'", "'dropin_twice'")
        + '\n\n@dataclass(kw_only=True)\n'
        + "class OtherPart(DataCapabilityPart[str], namespace='dropin_twice', name='report', tag='report'):\n"
        + '    pass\n'
    )
    first = import_file('reporting', package / '__init__.py')
    first_part = first.ReportPart
    forget_file(first)
    reloaded = import_file('reporting', package / '__init__.py')
    second_session = import_file('reporting', package / '__init__.py')
    sibling = import_file('main', files / 'main.py')
    sibling_again = import_file('main', files / 'main.py')
    try:
        assert reloaded.ReportPart is not first_part
        assert second_session.ReportPart is not reloaded.ReportPart
        assert CAPABILITY_PART_TYPES['dropin_package.report'] is second_session.ReportPart
        assert sibling_again.ReportPart is not sibling.ReportPart
        assert CAPABILITY_PART_TYPES['dropin_sibling.report'] is sibling_again.ReportPart
        with pytest.raises(UserError, match=r"^Duplicate capability part kind 'dropin_package\.report'"):
            import_file('conflict', conflict / '__init__.py')
        assert CAPABILITY_PART_TYPES['dropin_package.report'] is second_session.ReportPart
        with pytest.raises(UserError, match=r"^Duplicate capability part kind 'dropin_twice\.report'"):
            import_file('twice', twice)
        assert 'dropin_twice.report' not in CAPABILITY_PART_TYPES
    finally:
        forget_file(reloaded)
        forget_file(second_session)
        forget_file(sibling)
        forget_file(sibling_again)
        for kind in ('dropin_package.report', 'dropin_sibling.report', 'dropin_twice.report'):
            CAPABILITY_PART_TYPES.pop(kind, None)


KIND_SOURCES = [
    pytest.param(
        'from pydantic_ai.messages import DataCapabilityPart\n\n\n@dataclass(kw_only=True)\n'
        "class {cls}(DataCapabilityPart[str], namespace='{ns}', name='kind', tag='kind'):\n    pass\n",
        CAPABILITY_PART_TYPES,
        'Duplicate capability part kind',
        id='part',
    ),
    pytest.param(
        'from pydantic_ai.messages import CustomEvent\n\n\n@dataclass(kw_only=True)\n'
        "class {cls}(CustomEvent, name='{ns}.kind'):\n    pass\n",
        CUSTOM_EVENT_TYPES,
        'Duplicate custom event name',
        id='custom-event',
    ),
    pytest.param(
        'from pydantic_ai.messages import CapabilityEvent\n\n\n@dataclass(kw_only=True)\n'
        "class {cls}(CapabilityEvent, namespace='{ns}', name='kind'):\n    pass\n",
        CAPABILITY_EVENT_TYPES,
        'Duplicate capability event kind',
        id='capability-event',
    ),
]


@pytest.mark.parametrize(('source', 'registry', 'duplicate'), KIND_SOURCES)
def test_each_kind_a_package_loaded_again_defines_replaces_registration(
    tmp_path: Path, source: str, registry: dict[str, type[Any]], duplicate: str
) -> None:
    """A part kind, a custom event, and a capability event in a package each replace their registration on reload (#19737).

    Two classes claiming one kind within a single import of a package still get core's duplicate error.

    Not a VCR test: importing a drop-in file makes no model request.
    """
    header = 'from dataclasses import dataclass\n\n'
    reloaded = tmp_path / 'reloaded'
    reloaded.mkdir()
    (reloaded / '__init__.py').write_text(header + source.format(cls='Kind', ns='dropin_reloaded'))
    twice = tmp_path / 'twice'
    twice.mkdir()
    (twice / '__init__.py').write_text(
        header + source.format(cls='Kind', ns='dropin_twice') + source.format(cls='Other', ns='dropin_twice')
    )
    first = import_file('reloaded', reloaded / '__init__.py')
    second: ModuleType | None = None
    third: ModuleType | None = None
    try:
        second = import_file('reloaded', reloaded / '__init__.py')
        assert second.Kind is not first.Kind
        assert registry['dropin_reloaded.kind'] is second.Kind
        forget_file(first)
        forget_file(second)
        third = import_file('reloaded', reloaded / '__init__.py')
        assert third.Kind is not second.Kind
        assert registry['dropin_reloaded.kind'] is third.Kind
        with pytest.raises(UserError, match=f"^{duplicate} 'dropin_twice.kind'"):
            import_file('twice', twice / '__init__.py')
    finally:
        forget_file(first)
        forget_file(second)
        forget_file(third)
        registry.pop('dropin_reloaded.kind', None)
        registry.pop('dropin_twice.kind', None)


async def test_a_change_that_fails_in_its_session_still_reaches_the_others(tmp_path: Path) -> None:
    a, b = two_sessions(tmp_path)
    (a.store.plugins_dir / 'picky.py').write_text(
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class Picky(Plugin):\n'
        '    async def on_session_start(self, event):\n'
        "        assert self.host.session_id != 'conversation-a', 'not here'\n"
        "        self.host.console.print('picky started')\n"
    )
    await a.loader.load_all()
    await b.loader.load_all()
    await b.loader.disable('picky')
    with pytest.raises(PluginError, match='not here'):
        await a.loader.enable('picky')
    assert b.text.count('picky started') == 2, 'saved as enabled, so the session it loads in loads it'


async def test_another_session_keeps_its_plugins_until_its_turn_ends(tmp_path: Path) -> None:
    a, b = two_sessions(tmp_path)
    a.write('alpha')
    await a.loader.load_all()
    await b.loader.load_all()
    async with b.loader.turn():
        await a.loader.disable('alpha')
        assert 'alpha stopped exit' in a.text
        assert 'alpha stopped' not in b.text, 'the running turn may still use it'
        assert [entry.loaded for entry in b.loader.entries()] == [None]
    assert 'alpha stopped exit' in b.text


async def test_a_session_reports_its_own_failure_to_follow(tmp_path: Path) -> None:
    """Another session's failure to load is shown there, as at startup; plugins off there are left alone."""
    a, b = two_sessions(tmp_path)
    c = Harness(tmp_path, process=a.loader.process, name='c')
    c.loader.enabled = False
    (a.store.plugins_dir / 'flaky.py').write_text(
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class Flaky(Plugin):\n'
        '    async def on_session_start(self, event):\n'
        "        assert self.host.session_id != 'conversation-b', 'not here'\n"
        "        self.host.console.print('flaky started')\n"
    )
    await a.loader.load_all()
    await b.loader.load_all()
    assert 'not here' in b.text
    await a.loader.reload('flaky')
    assert b.text.count('not here') == 2
    assert a.text.count('flaky started') == 2 and c.text == ''
    [entry] = b.loader.entries()
    assert (entry.status, entry.error) == ('failed', 'AssertionError: not here')


async def test_a_process_plugin_is_built_once_and_hears_every_session(tmp_path: Path) -> None:
    a, b = two_sessions(tmp_path)
    (a.store.plugins_dir / 'shared.py').write_text(SHARED)
    await a.loader.load_all()
    await b.loader.load_all()
    assert a.text == 'shared started in a\n' and b.text == '', (
        'one instance, on the console of the session that built it'
    )
    [in_a], [in_b] = a.loader.entries(), b.loader.entries()
    assert in_a.loaded is not None and in_a.loaded is in_b.loaded
    assert 'shared' in a.commands and 'shared' in b.commands
    await b.loader.fire(TurnEnd(text='hi', outcome='completed'))
    await a.loader.fire(TurnEnd(text='hi', outcome='completed'))
    assert 'turn in b for conversation-b\nturn in a for conversation-a' in a.text
    live = in_a.loaded.plugin.host.live
    assert live is not None and live.current() is None
    assert [session.id for session in live.listing()] == ['a', 'b']
    assert live.get('b').session_id == 'conversation-b'
    with pytest.raises(LookupError, match='No live session c'):
        live.get('c')
    await a.loader.close('exit')
    assert 'shared stopped' not in a.text and 'shared' not in a.commands
    assert [entry.loaded for entry in b.loader.entries()] == [in_b.loaded] and 'shared' in b.commands
    await b.loader.close('eof')
    assert 'shared stopped' not in a.text, 'b took over from closed a'
    assert b.text.count('shared stopped') == 1 and b.text.endswith('shared stopped eof\n')


async def test_a_process_plugin_lets_go_of_the_session_that_loaded_it_once_that_closes(tmp_path: Path) -> None:
    a, b = two_sessions(tmp_path)
    (a.store.plugins_dir / 'shared.py').write_text(SHARED)
    await a.loader.load_all()
    await b.loader.load_all()
    [in_b] = b.loader.entries()
    assert in_b.loaded is not None
    host = in_b.loaded.plugin.host
    closed = weakref.ref(a.loader)
    await a.loader.close('exit')
    del a
    gc.collect()
    assert closed() is None, 'a closed session is not kept by a process plugin it loaded'
    await b.loader.fire(TurnEnd(text='hi', outcome='completed'))
    assert host.session_id == 'conversation-b' and b.text == 'turn in b for conversation-b\n'
    await b.loader.close('eof')
    assert b.text.count('shared stopped') == 1 and b.text.endswith('shared stopped eof\n')


async def test_a_retiring_process_plugin_hands_its_host_on_when_its_session_closes(tmp_path: Path) -> None:
    """Unloaded while another session's turn runs, it still leaves the session that closes before it ends."""
    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'config.db'))
    a, b, c = (Harness(tmp_path, process=process, name=name) for name in 'abc')
    (a.store.plugins_dir / 'shared.py').write_text(SHARED)
    for session in (a, b, c):
        await session.loader.load_all()
    [in_a] = a.loader.entries()
    assert in_a.loaded is not None
    host = in_a.loaded.plugin.host
    async with b.loader.turn():
        await a.loader.unload('shared')
        await c.loader.close('exit')
        assert host.conversation is a.conversation, 'c never had its host'
        await a.loader.close('exit')
        assert host.conversation is not a.conversation and host.sessions is None
    assert 'shared stopped' not in a.text + b.text + c.text, 'no session holds it: none lends it a console'
    await b.loader.close('eof')


async def test_a_process_plugin_host_goes_to_the_oldest_session_holding_it(tmp_path: Path) -> None:
    """The oldest live session holding the plugin takes its host, else the oldest live one."""
    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'config.db'))
    a, off, c, d, off2 = (Harness(tmp_path, process=process, name=name) for name in ('a', 'off', 'c', 'd', 'off2'))
    off.loader.enabled = off2.loader.enabled = False
    (a.store.plugins_dir / 'shared.py').write_text(SHARED)
    for session in (a, off, c, d, off2):
        await session.loader.load_all()
    [in_a] = a.loader.entries()
    assert in_a.loaded is not None
    host = in_a.loaded.plugin.host
    await a.loader.close('exit')
    await d.loader.fire(TurnEnd(text='hi', outcome='completed'))
    assert (c.text, d.text, off.text) == ('turn in d for conversation-d\n', '', ''), 'older holder c, not d or off'
    assert host.status is c.loader.live_session.host.status, 'the status row follows the adopting session'
    assert host.conversation is c.conversation and host.sessions is c.sessions
    assert (await host.default_model(), await host.default_model_name()) == ('model-c', 'model-c')
    await c.loader.close('exit')
    await d.loader.close('exit')
    host.console.print('fallback')
    assert (off.text, off2.text) == ('', ''), 'no holder left: a session not holding the plugin lends nothing'
    assert host.conversation is not off.conversation and host.status is not off.loader.live_session.host.status
    assert (await host.complete('/'), host.command_menu('help'), host.sessions) == ([], None, None), (
        'nor commands or catalog'
    )
    assert await host.default_model() == 'model-off', 'routed attributes fall back to the oldest live session'
    e = Harness(tmp_path, process=process, name='e')
    await e.loader.load_all()
    host.console.print('back')
    assert (e.text, off.text) == ('back\n', ''), 'a session that loads it takes the host back'
    assert host.conversation is e.conversation
    assert [completion.text for completion in await host.complete('/he')] == ['help']
    assert host.sessions is e.sessions and await host.default_model() == 'model-e'
    closed = tuple(weakref.ref(s.loader) for s in (c, d, off2, off, e))
    for s in (off2, off, e):
        await s.loader.close('eof')
    del a, off, c, d, off2, e, s, session, in_a, host
    gc.collect()
    assert [ref() for ref in closed] == [None] * 5, 'process keeps no closed session'


async def test_live_sessions_tell_listeners_when_one_joins_or_leaves(tmp_path: Path) -> None:
    a, b = two_sessions(tmp_path)
    live = a.loader.process.live
    heard: list[list[str]] = []
    live.subscribe(lambda: heard.append([session.id for session in live.listing()]))
    await a.loader.load_all()
    await b.loader.load_all()
    await a.loader.close('exit')
    await a.loader.close('exit')
    assert heard == [['a'], ['a', 'b'], ['b']]


async def test_a_process_plugin_ends_once_every_running_turn_is_over(tmp_path: Path) -> None:
    a, b = two_sessions(tmp_path)
    (a.store.plugins_dir / 'shared.py').write_text(SHARED)
    await a.loader.load_all()
    await b.loader.load_all()
    await b.loader.reload('shared')
    assert (a.text.count('shared started'), a.text.count('shared stopped exit')) == (1, 1)
    assert 'shared started in b' in b.text, 'the new instance is built by the session that reloaded it'
    async with a.loader.turn():
        async with b.loader.turn():
            await a.loader.disable('shared')
            assert 'shared' not in a.commands and 'shared' not in b.commands
            assert 'shared stopped' not in b.text
        assert 'shared stopped' not in b.text, 'the first session still runs a turn with it'
    assert b.text.count('shared stopped exit') == 1
    await b.loader.enable('shared')
    assert [entry.status for entry in a.loader.entries()] == ['on']


async def test_a_turn_without_the_process_plugin_does_not_hold_back_its_end(tmp_path: Path) -> None:
    a, b = two_sessions(tmp_path)
    b.loader.enabled = False
    (a.store.plugins_dir / 'shared.py').write_text(SHARED)
    await a.loader.load_all()
    await b.loader.load_all()
    async with b.loader.turn():
        await a.loader.disable('shared')
        assert 'shared stopped exit' in a.text


async def test_a_process_plugin_that_fails_to_start_is_not_kept(tmp_path: Path) -> None:
    a, b = two_sessions(tmp_path)
    (a.store.plugins_dir / 'shared.py').write_text(
        SHARED.replace("self.host.console.print(f'shared started", "raise RuntimeError('no start')  # ")
    )
    await a.loader.load_all()
    await b.loader.load_all()
    assert 'no start' in a.text and 'no start' in b.text, 'each session tries it, as nothing is shared'
    assert 'shared' not in a.commands and 'shared' not in b.commands


async def test_a_session_waits_for_a_process_plugin_that_fails_to_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    starting, fail = anyio.Event(), anyio.Event()
    ended: list[LiveSession | None] = []
    module = ModuleType('fails_late')

    class FailsLate(Plugin):
        scope = 'process'

        def get_commands(self) -> list[Command]:
            return [Command(name='late', description='From a process plugin', handler=lambda _: 'ok')]

        async def on_session_start(self, event: SessionStart) -> None:
            starting.set()
            await fail.wait()
            raise RuntimeError('no start')

        async def on_session_end(self, event: SessionEnd) -> None:
            assert self.host.live is not None
            ended.append(self.host.live.current())

    FailsLate.__module__ = module.__name__
    module.__dict__['FailsLate'] = FailsLate
    monkeypatch.setitem(sys.modules, module.__name__, module)
    a, b = two_sessions(tmp_path, builtin=(PluginSettings(id='late', factory=module.__name__),))
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(a.loader.load_all)
        await starting.wait()
        tasks.start_soon(b.loader.load_all)
        await anyio.wait_all_tasks_blocked()
        assert 'late' not in b.commands, 'the second session waits for the instance the first is starting'
        fail.set()
    assert 'no start' in a.text and 'no start' in b.text, 'nothing was shared, so each tried its own'
    assert ended == [a.loader.live_session, b.loader.live_session], 'each ends as the session that built it'
    assert 'late' not in a.commands and 'late' not in b.commands
    assert [entry.loaded for entry in b.loader.entries()] == [None]

    # Loaded for one launch while off, as `--web` loads `web`: a session starting meanwhile waits too.
    starting, fail = anyio.Event(), anyio.Event()
    a.store.save_plugin(PluginSettings(id='late', factory=module.__name__, enabled=False))

    async def load_late() -> None:
        with pytest.raises(PluginError, match='no start'):
            await a.loader.load('late', reason='enabled')

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(load_late)
        await starting.wait()
        tasks.start_soon(b.loader.load_all)
        await anyio.wait_all_tasks_blocked()
        fail.set()
    assert [entry.loaded for entry in b.loader.entries()] == [None] and 'late' not in b.commands


async def test_a_process_plugin_manages_the_plugins_of_the_session_being_handled(tmp_path: Path) -> None:
    a, b = two_sessions(tmp_path)
    a.write('alpha')
    (a.store.plugins_dir / 'shared.py').write_text(SHARED)
    await a.loader.load_all()
    await b.loader.load_all()
    shared = next(entry.loaded for entry in a.loader.entries() if entry.name == 'shared')
    assert shared is not None and shared.plugin.host.plugins is not None
    plugins = shared.plugin.host.plugins
    await a.loader.close('exit')
    await plugins.disable('alpha')
    assert [info.name for info in plugins.listing()] == ['alpha', 'shared']
    assert [entry.status for entry in b.loader.entries()] == ['off', 'on']
    assert a.loader.process.sessions == (b.loader,), 'the closed session does not join again'
    with handling(b.loader.live_session):
        await plugins.enable('alpha')
        await plugins.reload('alpha')
        assert plugins.settings_menu('alpha') is None and plugins.side_panels() == {}
        with pytest.raises(ValueError, match='takes no settings'):
            await plugins.save_settings('alpha', NoSettings())
        with pytest.raises(ValueError, match='declares no settings menu'):
            await plugins.edit_settings('alpha', lambda menu: anyio.sleep(0))
    assert b.text.count('alpha started') == 3
    await b.loader.close('exit')


async def test_one_session_ends_its_own_plugins_before_the_process_ones(tmp_path: Path) -> None:
    """Process-scoped plugins, such as `observability`, outlast every session plugin's `on_session_end`."""
    harness = Harness(tmp_path)
    harness.write('alpha')
    (harness.store.plugins_dir / 'shared.py').write_text(SHARED)
    await harness.loader.load_all()
    assert harness.loader.live_session.idle, 'without an idle check, a session is idle when not busy'
    await harness.loader.close('exit')
    assert harness.text.index('alpha stopped exit') < harness.text.index('shared stopped exit')


async def test_the_last_session_closing_mid_turn_ends_process_plugins_after_it(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    (harness.store.plugins_dir / 'shared.py').write_text(SHARED)
    await harness.loader.load_all()
    async with harness.loader.turn():
        await harness.loader.close('exit')
        assert 'shared stopped' not in harness.text, 'the running turn may still use it'
    assert harness.text.count('shared stopped exit') == 1


async def test_a_process_plugin_follows_the_session_being_handled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its host acts on the session whose moment it handles, and `host.live` reaches every live one."""
    calls: list[str] = []
    module = ModuleType('follows_sessions')

    class Follows(Plugin):
        scope = 'process'

        async def on_turn_end(self, event: TurnEnd) -> None:
            host = self.host
            host.send_input('typed')
            host.submit_prompt('submitted')
            host.interrupt()
            calls.append(f'{host.directory.name} {host.setting("theme")} {host.tasks} {host.idle}')
            assert await host.resolve_model('chosen') == f'{host.directory.name}:chosen'
            assert await host.expand_model('chosen') == [f'{host.directory.name}:chosen']
            assert host.model_settings('chosen') == {'temperature': 0.1 if host.directory.name == 'a' else 0.2}

    Follows.__module__ = module.__name__
    module.__dict__['Follows'] = Follows
    monkeypatch.setitem(sys.modules, module.__name__, module)
    store = SettingsStore(tmp_path / 'config.db')
    process = ProcessPlugins[None](store=store, builtin=(PluginSettings(id='follows', factory=module.__name__),))

    def session(name: str) -> PluginLoader[None]:
        async def resolve_model(model: str) -> str:
            return f'{name}:{model}'

        async def expand_model(model: str) -> list[str]:
            return [f'{name}:{model}']

        commands = Commands()
        commands.register(Command(name='help', description='Built in', handler=lambda _: ''))
        return PluginLoader(
            process=process,
            console=Console(file=io.StringIO()),
            commands=commands,
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
            submit_prompt=lambda text: calls.append(f'{name} submit {text}'),
            send_input=lambda text, images: calls.append(f'{name} send {text}'),
            interrupt=lambda: calls.append(f'{name} interrupt') is None,
            interrupt_without_hold=lambda: calls.append(f'{name} interrupt without hold') is None,
            setting=lambda key: f'{name}-{key}',
            workspace=lambda: tmp_path / name,
            running=lambda: name == 'b',
            idle=lambda: name == 'a',
            live_id=name,
            resolve_model=resolve_model,
            expand_model=expand_model,
            model_settings=lambda model: ModelSettings(temperature=0.1 if name == 'a' else 0.2),
        )

    a, b = session('a'), session('b')
    await a.load_all()
    await b.load_all()
    await b.fire(TurnEnd(text='hi', outcome='completed'))
    assert calls == ['b send typed', 'b submit submitted', 'b interrupt', 'b b-theme None False']
    calls.clear()
    with handling(a.live_session):
        live = a.entries()[0].loaded
        assert live is not None and live.plugin.host.live is not None
        assert live.plugin.host.live.current() is a.live_session
        assert await live.plugin.host.resolve_model('chosen') == 'a:chosen'
        assert await live.plugin.host.expand_model('chosen') == ['a:chosen']
        assert live.plugin.host.model_settings('chosen') == {'temperature': 0.1}
    other = process.live.get('b')
    assert (other.running, other.directory, other.tasks, other.sessions) == (True, tmp_path / 'b', None, None)
    assert a.live_session.idle and not other.idle
    assert live.plugin.host.idle and not live.plugin.host.process_idle, 'a is idle, b is not'
    assert other.conversation is not a.live_session.conversation and other.status is not a.live_session.status
    other.send_input('hi')
    assert other.interrupt() and calls == ['b send hi', 'b interrupt']
    assert other.interrupt(hold=False) and calls[-1] == 'b interrupt without hold', 'passed on to the session'
    held = PluginHost[None](
        name='held', console=Console(file=io.StringIO()), settings={}, interrupt=lambda: calls.append('held') is None
    )
    assert held.interrupt(hold=False) and calls[-1] == 'held', 'without `interrupt_without_hold`, it cancels and holds'
    assert [completion.text for completion in await other.complete('/he')] == ['help']
    await a.close('exit')
    await b.close('exit')


def _routing_session(
    process: ProcessPlugins[None],
    tmp_path: Path,
    name: str,
    *,
    interactive: bool,
    wake: bool = False,
    calls: list[str] | None = None,
) -> PluginLoader[None]:
    """A session of `process`; `interactive` gives it every optional callback, recording input in `calls`, `wake` only `wake`."""
    calls = [] if calls is None else calls
    return PluginLoader(
        process=process,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        submit_prompt=calls.append if interactive else None,
        send_input=(lambda text, images: calls.append(text)) if interactive else None,
        wake=(lambda: True) if interactive or wake else None,
        can_wake=(lambda: True) if interactive else None,
        idle=(lambda: False) if interactive else None,
        setting=(lambda key: f'{name}-{key}') if interactive else None,
        workspace=lambda: tmp_path / name,
        live_id=name,
    )


def _routing_plugin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seen: list[str]) -> ProcessPlugins[None]:
    """A process with a process-scoped plugin that records the workspace it sees as it is built, prepared and collected."""
    module = ModuleType('routes_sessions')

    class Routes(Plugin):
        scope = 'process'

        @classmethod
        def from_host(cls, host: PluginHost[None]) -> 'Routes':
            seen.append(f'build {host.directory.name}')
            return super().from_host(host)

        async def prepare(self) -> None:
            seen.append(f'prepare {self.host.directory.name}')

        def get_commands(self) -> list[Command]:
            seen.append(f'collect {self.host.directory.name}')
            return []

    Routes.__module__ = module.__name__
    module.__dict__['Routes'] = Routes
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return ProcessPlugins[None](
        store=SettingsStore(tmp_path / 'config.db'),
        builtin=(PluginSettings(id='routes', factory=module.__name__),),
    )


async def test_a_process_plugin_host_routes_every_optional_callback_to_the_session_being_handled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A headless session loading it first does not freeze `wake` and friends off for an interactive one.

    Not a VCR test: it pins in-process plugin-host routing; no model request is made.
    """
    process = _routing_plugin(monkeypatch, tmp_path, [])
    headless = _routing_session(process, tmp_path, 'a', interactive=False)
    calls: list[str] = []
    interactive = _routing_session(process, tmp_path, 'b', interactive=True, calls=calls)
    await headless.load_all()
    await interactive.load_all()
    loaded = interactive.entries()[0].loaded
    assert loaded is not None
    host = loaded.plugin.host
    with handling(interactive.live_session):
        assert (host.can_wake, host.wake(), host.idle, host.setting('theme')) == (True, True, False, 'b-theme')
        host.submit_prompt('submitted')
        host.send_input('typed')
    assert calls == ['submitted', 'typed']
    with handling(headless.live_session):
        assert (host.can_wake, host.wake(), host.idle) == (False, False, True)
        with pytest.raises(RuntimeError, match="Plugin 'routes' has no shell"):
            host.submit_prompt('submitted')
        with pytest.raises(RuntimeError, match="Plugin 'routes' has no prompt"):
            host.send_input('typed')
        with pytest.raises(KeyError):
            host.setting('theme')
    await headless.close('exit')
    await interactive.close('exit')


async def test_a_process_plugin_loads_with_the_loading_session_handled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading it while another session is handled builds, prepares and collects it against the loading one.

    Not a VCR test: it pins which session the loader handles; no model request is made.
    """
    seen: list[str] = []
    process = _routing_plugin(monkeypatch, tmp_path, seen)
    other = _routing_session(process, tmp_path, 'a', interactive=False)
    loading = _routing_session(process, tmp_path, 'b', interactive=False, wake=True)
    process.join(other)
    with handling(other.live_session):
        await loading.load_all()
    assert seen == ['build b', 'prepare b', 'collect b']
    loaded = loading.entries()[0].loaded
    assert loaded is not None
    with handling(other.live_session):
        assert loaded.plugin.host.can_wake is False, 'the handled session has no `wake`'
    await other.close('exit')
    await loading.close('exit')


async def test_a_process_plugin_keeps_what_it_includes_off_in_every_session(tmp_path: Path) -> None:
    """`web` includes `ask_user`: while it runs, no live session loads `ask_user`."""
    builtin = (
        PluginSettings(id='ask_user', factory='pydantic_ai_pax.builtin_plugins.ask_user_menu'),
        PluginSettings(id='web', factory='pydantic_ai_pax.builtin_plugins.web', enabled=False),
    )
    a, b = two_sessions(tmp_path, builtin=builtin)
    await a.loader.load_all()
    await b.loader.load_all()

    def statuses(harness: Harness) -> list[str]:
        return [entry.status for entry in harness.loader.entries()]

    assert statuses(a) == statuses(b) == ['on', 'off']
    await a.loader.enable('web')
    assert statuses(a) == statuses(b) == ['included', 'on']
    assert a.loader.entries()[1].loaded is b.loader.entries()[1].loaded
    await b.loader.disable('web')
    assert statuses(a) == statuses(b) == ['on', 'off']
    await a.loader.close('exit')
    await b.loader.close('exit')


def test_a_session_joins_a_process_or_makes_its_own(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')

    def start() -> SessionStart:
        raise AssertionError  # pragma: no cover -- neither session is built, so nothing starts

    console = Console(file=io.StringIO())
    with pytest.raises(TypeError, match='needs the process it joins'):
        PluginLoader[None](console=console, commands=Commands(), session_start=start)
    with pytest.raises(TypeError, match='pass them to it'):
        PluginLoader[None](
            process=ProcessPlugins[None](store=store),
            store=store,
            console=console,
            commands=Commands(),
            session_start=start,
        )


async def test_a_session_opened_later_joins_the_running_process_plugins(tmp_path: Path) -> None:
    a, b = two_sessions(tmp_path)
    process = a.loader.process
    (a.store.plugins_dir / 'shared.py').write_text(SHARED)
    await a.loader.load_all()
    later, off = Harness(tmp_path, process=process, name='later'), Harness(tmp_path, process=process, name='off')
    off.loader.enabled = False
    await later.loader.load_all()
    await off.loader.load_all()
    [shared] = a.loader.entries()
    assert [entry.loaded for entry in later.loader.entries()] == [shared.loaded] and later.text == ''
    assert off.loader.entries() == [] and 'shared' not in off.commands
    await process.close('exit', origin=a.loader)
    assert a.text.count('shared stopped exit') == 1
    assert [entry.loaded for harness in (a, b, later) for entry in harness.loader.entries()] == [None] * 3
    assert 'shared' not in later.commands


@pytest.mark.parametrize(
    ('location', 'walk_up', 'root', 'allow_target', 'parent_loaded'),
    [
        ('outside', True, 'default', False, False),
        ('outside', True, 'ancestor', False, True),
        ('home', True, 'default', False, True),
        ('home', False, 'ancestor', False, False),
        ('outside', True, 'nonancestor', False, False),
        ('symlink', True, 'ancestor', False, False),
        ('symlink', True, 'ancestor', True, True),
        ('symlink', False, 'ancestor', True, False),
    ],
)
async def test_repo_context_user_boundaries_reach_the_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    location: str,
    walk_up: bool,
    root: str,
    allow_target: bool,
    parent_loaded: bool,
) -> None:
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    parent = home if location == 'home' else tmp_path / 'outside'
    parent.mkdir(exist_ok=True)
    workspace = parent / 'workspace'
    workspace.mkdir()
    tooling = tmp_path / 'shared tooling'
    tooling.mkdir()
    (tooling / 'shared.md').write_text('Parent policy sentinel.')
    if location == 'symlink':
        (parent / 'AGENTS.md').symlink_to(tooling / 'shared.md')
    else:
        (parent / 'AGENTS.md').write_text('Parent policy sentinel.')
    (workspace / 'AGENTS.md').write_text('Workspace policy sentinel.')
    monkeypatch.chdir(workspace)
    values: dict[str, JsonValue] = {
        'repo_context.walk_up_roots': [{'default': '~', 'ancestor': str(parent), 'nonancestor': str(home)}[root]],
        'repo_context.autoload_symlink_roots': [str(tooling)] if allow_target else [],
    }
    host = PluginHost[None](
        name='repo_context',
        console=Console(file=io.StringIO()),
        settings={'walk_up': walk_up},
        setting=values.__getitem__,
    )
    loaded = load_plugin(RepoContextPlugin, host)
    model = TestModel(call_tools=[])
    await Agent(model, deps_type=type(None), capabilities=loaded.capabilities).run(
        'boundary probe', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model.last_model_request_parameters is not None
    text = '\n'.join(part.content for part in model.last_model_request_parameters.instruction_parts or [])
    assert 'Workspace policy sentinel.' in text
    assert ('Parent policy sentinel.' in text) is parent_loaded
    if location == 'symlink' and parent_loaded:
        assert '../AGENTS.md' in text
        assert 'shared.md' not in text, 'external instructions retain the scanned entry label'


@pytest.mark.parametrize(
    ('roots', 'workspace_dir', 'loaded'),
    [
        pytest.param(['~/projects'], 'home/projects/team/ws', ['projects', 'team', 'ws'], id='one-root'),
        pytest.param(
            ['{tmp}/home/projects', '{tmp}/home/projects/team'], 'home/projects/team/ws', ['team', 'ws'], id='deepest'
        ),
        pytest.param(['{tmp}/home/projects/team', '~'], 'home/projects/team/ws', ['team', 'ws'], id='deepest-first'),
        pytest.param(
            ['~', '{tmp}/volume'], 'home/projects/team/ws', ['home', 'projects', 'team', 'ws'], id='home-tree'
        ),
        pytest.param(['~', '{tmp}/volume'], 'volume/repo/ws', ['volume', 'repo', 'ws'], id='volume-tree'),
        pytest.param(['~', '{tmp}/link'], 'home/projects/team/ws', ['projects', 'team', 'ws'], id='symlinked-root'),
        pytest.param(
            ['~', '{tmp}/loop'], 'home/projects/team/ws', ['home', 'projects', 'team', 'ws'], id='symlink-loop'
        ),
        pytest.param(['{tmp}/volume'], 'home/projects/team/ws', ['ws'], id='no-containing-root'),
        pytest.param([], 'home/projects/team/ws', ['ws'], id='no-roots'),
    ],
)
async def test_repo_context_walks_up_to_the_nearest_listed_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, roots: list[str], workspace_dir: str, loaded: list[str]
) -> None:
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    workspace = tmp_path / workspace_dir
    workspace.mkdir(parents=True)
    (tmp_path / 'link').symlink_to(tmp_path / 'home' / 'projects', target_is_directory=True)
    (tmp_path / 'loop').symlink_to(tmp_path / 'loop')
    for directory in [Path(workspace_dir), *Path(workspace_dir).parents[:-1]]:
        (tmp_path / directory / 'AGENTS.md').write_text(f'{directory.name} sentinel.')
    values: dict[str, JsonValue] = {
        'repo_context.walk_up_roots': [root.format(tmp=tmp_path) for root in roots],
        'repo_context.autoload_symlink_roots': [],
    }
    host = PluginHost[None](
        name='repo_context',
        console=Console(file=io.StringIO()),
        settings={'walk_up': True},
        setting=values.__getitem__,
        directory=lambda: workspace,
    )
    model = TestModel(call_tools=[])
    await Agent(model, deps_type=type(None), capabilities=load_plugin(RepoContextPlugin, host).capabilities).run(
        'nearest root probe', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model.last_model_request_parameters is not None
    text = '\n'.join(part.content for part in model.last_model_request_parameters.instruction_parts or [])
    assert re.findall(r'(\w+) sentinel\.', text) == loaded


@pytest.mark.moves_cache_prefix(reason='User instruction boundaries deliberately change between independent runs.')
async def test_repo_context_uses_live_user_settings_on_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    parent = tmp_path / 'outside'
    workspace = parent / 'workspace'
    workspace.mkdir(parents=True)
    tooling = tmp_path / 'tooling'
    tooling.mkdir()
    (tooling / 'policy.md').write_text('Live parent sentinel.')
    (parent / 'AGENTS.md').symlink_to(tooling / 'policy.md')
    monkeypatch.chdir(workspace)
    store = SettingsStore(tmp_path / 'config.db')
    host = PluginHost[None](
        name='repo_context',
        console=Console(file=io.StringIO()),
        settings={'walk_up': True},
        setting=lambda key: store.load().model_dump()[SETTING_FIELDS[key]],
    )
    loaded = load_plugin(RepoContextPlugin, host)
    model = TestModel(call_tools=[])
    agent = Agent(model, deps_type=type(None), capabilities=loaded.capabilities)
    for step, expected in enumerate([False, False, True, False, True, False]):
        if step == 1:
            store.set('repo_context.walk_up_roots', [str(parent)])
        elif step == 2:
            store.set('repo_context.autoload_symlink_roots', [str(tooling)])
        elif step == 3:
            store.reset('repo_context.autoload_symlink_roots')
        elif step == 4:
            store.set('repo_context.autoload_symlink_roots', [str(tooling)])
        elif step == 5:
            store.reset('repo_context.walk_up_roots')
        await agent.run(f'live boundary probe {step}', workspace=LocalWorkspaceBackend(working_dir=workspace))
        assert model.last_model_request_parameters is not None
        text = '\n'.join(part.content for part in model.last_model_request_parameters.instruction_parts or [])
        assert ('Live parent sentinel.' in text) is expected


async def test_trusting_the_folder_mid_conversation_appends_the_instruction_file_sentences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/trust yes` after the first turn appends what `RepoContext` loads rather than rewriting the instructions."""
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'AGENTS.md').write_text('Trusted policy sentinel.')
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.chdir(workspace)
    host = PluginHost[None](name='repo_context', console=Console(file=io.StringIO()), settings={})
    capabilities = load_plugin(RepoContextPlugin, host).capabilities
    model = TestModel(call_tools=[])

    def run_at(authority: Authority) -> Agent[None, str]:
        return Agent(
            model,
            deps_type=type(None),
            capabilities=[*capabilities, LocalWorkspace[None](workspace, authority=authority)],
        )

    first = await run_at('user').run('untrusted')
    second = await run_at('operator').run('trusted', message_history=first.all_messages())
    third = await run_at('user').run('untrusted again', message_history=second.all_messages())

    requests = [
        m for m in (*first.new_messages(), *second.new_messages(), *third.new_messages()) if isinstance(m, ModelRequest)
    ]
    assert requests[0].instructions == requests[1].instructions == requests[2].instructions
    sentences = [
        [
            part.content
            for part in request.parts
            if isinstance(part, InstructionDeltaPart)
            and str(part.id) == 'capability:instruction_file_sentences:sentences'
        ]
        for request in requests[1:]
    ]
    assert len(sentences[0]) == 1 and sentences[0][0]
    assert sentences[1] == [None]


@pytest.mark.parametrize('walk_up', [False, True])
async def test_repo_context_without_clai_settings_keeps_home_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, walk_up: bool
) -> None:
    home = tmp_path / 'home'
    workspace = home / 'workspace'
    workspace.mkdir(parents=True)
    (home / 'AGENTS.md').write_text('Home fallback sentinel.')
    tooling = tmp_path / 'tooling'
    tooling.mkdir()
    (tooling / 'policy.md').write_text('Unauthorized fallback sentinel.')
    (workspace / 'AGENTS.md').symlink_to(tooling / 'policy.md')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.chdir(workspace)
    loaded = load_plugin(
        RepoContextPlugin,
        PluginHost[None](
            name='repo_context',
            console=Console(file=io.StringIO()),
            settings={'walk_up': walk_up},
        ),
    )
    model = TestModel(call_tools=[])
    await Agent(model, deps_type=type(None), capabilities=loaded.capabilities).run(
        'no settings probe', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model.last_model_request_parameters is not None
    text = '\n'.join(part.content for part in model.last_model_request_parameters.instruction_parts or [])
    assert ('Home fallback sentinel.' in text) is walk_up
    assert 'Unauthorized fallback sentinel.' not in text


@pytest.mark.parametrize('field', ['walk_up_roots', 'autoload_symlink_roots'])
async def test_repo_context_plugin_cannot_supply_user_boundaries(tmp_path: Path, field: str) -> None:
    harness = Harness(tmp_path)
    with pytest.raises(PluginError, match='extra_forbidden'):
        await harness.loader.command(
            [
                'add',
                'repo_context',
                'pydantic_ai_pax.builtin_plugins.repo_context',
                json.dumps({field: ['/']}),
            ]
        )


@pytest.mark.parametrize('walk_up', [False, True])
async def test_repo_context_authorizes_workspace_links_independently_of_walk_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, walk_up: bool
) -> None:
    home = tmp_path / 'home'
    tooling = home / 'shared tooling'
    tooling.mkdir(parents=True)
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (tooling / 'policy.md').write_text('Authorized workspace link sentinel.')
    (workspace / 'AGENTS.md').symlink_to(tooling / 'policy.md')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.chdir(workspace)
    values: dict[str, JsonValue] = {
        'repo_context.walk_up_roots': ['~'],
        'repo_context.autoload_symlink_roots': ['~/shared tooling'],
    }
    loaded = load_plugin(
        RepoContextPlugin,
        PluginHost[None](
            name='repo_context',
            console=Console(file=io.StringIO()),
            settings={'walk_up': walk_up},
            setting=values.__getitem__,
        ),
    )
    model = TestModel(call_tools=[])
    await Agent(model, deps_type=type(None), capabilities=loaded.capabilities).run(
        f'workspace link probe {walk_up}', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model.last_model_request_parameters is not None
    text = '\n'.join(part.content for part in model.last_model_request_parameters.instruction_parts or [])
    assert 'Authorized workspace link sentinel.' in text
    assert 'AGENTS.md' in text


async def test_load_all_exclude_skips_shared_process_plugins(tmp_path: Path) -> None:
    """`load_all(exclude=...)` does not attach an already-running process-scoped plugin."""
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(exist_ok=True)
    (store.plugins_dir / 'shared.py').write_text(
        'from pydantic_ai_pax.commands import Command\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class Shared(Plugin):\n'
        '    scope = "process"\n'
        '    def get_commands(self):\n'
        '        return [Command(name="shared_cmd", description="shared", handler=lambda _: "ok")]\n'
    )
    process: ProcessPlugins[None] = ProcessPlugins(store=store)
    first = Harness(tmp_path, process=process, name='first')
    await first.loader.load_all()
    assert 'shared_cmd' in {c.name for c in first.commands}

    second = Harness(tmp_path, process=process, name='second')
    await second.loader.load_all(exclude=('shared',))
    assert 'shared_cmd' not in {c.name for c in second.commands}
    assert second.loader.entries()[0].loaded is None

    await second.loader.close('exit')
    await first.loader.close('exit')


async def test_save_settings_preserves_saved_values_under_settings_overrides(tmp_path: Path) -> None:
    """`host.save_settings()` does not persist host-level `settings_overrides` into the shared store."""
    saver_source = (
        'from pydantic import BaseModel\n'
        'from pydantic_ai_pax.commands import Command\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class SaverSettings(BaseModel):\n'
        '    sub_agents: bool = True\n'
        '    label: str = "default"\n'
        'class Saver(Plugin[SaverSettings]):\n'
        '    def get_commands(self):\n'
        '        def _save(args: list[str]) -> str:\n'
        '            self.host.save_settings(self.settings.model_copy(update={"label": args[0]}))\n'
        '            return f"sub={self.settings.sub_agents}"\n'
        '        return [Command(name="save_label", description="save", handler=_save)]\n'
    )

    # Case 1: no stored declaration yet. The overridden key is omitted rather than persisted as False.
    dir_a = tmp_path / 'a'
    dir_a.mkdir()
    first = Harness(dir_a, settings_overrides={'saver': {'sub_agents': False}})
    (first.store.plugins_dir / 'saver.py').write_text(saver_source)
    await first.loader.load_all()
    cmd_a = first.commands.get('save_label')
    assert cmd_a is not None and cmd_a.handler(['fresh']) == 'sub=False'
    assert first.store.plugins()[0].settings == {'label': 'fresh'}
    await first.loader.close('exit')

    # Case 2: existing stored declaration with sub_agents=True. The overridden key stays True on save.
    dir_b = tmp_path / 'b'
    dir_b.mkdir()
    second = Harness(dir_b, settings_overrides={'saver': {'sub_agents': False}})
    (second.store.plugins_dir / 'saver.py').write_text(saver_source)
    second.store.save_plugin(
        PluginSettings(
            id='saver',
            factory='saver',
            path=str(second.store.plugins_dir / 'saver.py'),
            settings={'sub_agents': True, 'label': 'old'},
        )
    )
    await second.loader.load_all()
    cmd_b = second.commands.get('save_label')
    assert cmd_b is not None and cmd_b.handler(['updated']) == 'sub=False'
    assert second.store.plugins()[0].settings == {'sub_agents': True, 'label': 'updated'}
    await second.loader.close('exit')

    # Case 3: saving during a staged `/plugins add` preserves the staged value instead of persisting the host override.
    dir_c = tmp_path / 'c'
    dir_c.mkdir()
    staged_source = (
        'from pydantic import BaseModel\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class StagedSettings(BaseModel):\n'
        '    sub_agents: bool = True\n'
        '    label: str = "default"\n'
        'class StagedSaver(Plugin[StagedSettings]):\n'
        '    async def on_session_start(self, event):\n'
        '        self.host.save_settings(self.settings.model_copy(update={"label": "during-add"}))\n'
    )
    third = Harness(dir_c, settings_overrides={'staged_saver': {'sub_agents': False}})
    module_path = dir_c / 'staged_saver_mod.py'
    module_path.write_text(staged_source)
    sys.path.insert(0, str(dir_c))
    try:
        await third.loader.command(['add', 'staged_saver', 'staged_saver_mod:StagedSaver', '{"sub_agents": true}'])
    finally:
        sys.path.remove(str(dir_c))
        sys.modules.pop('staged_saver_mod', None)
    assert third.store.plugins()[0].settings == {'sub_agents': True, 'label': 'during-add'}
    await third.loader.close('exit')


async def test_repo_context_loads_user_global_files_before_repo_and_supports_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / 'home'
    (home / '.claude').mkdir(parents=True)
    (home / '.agents').mkdir(parents=True)
    (home / '.codex').mkdir(parents=True)
    claude_file = home / '.claude' / 'CLAUDE.md'
    agents_file = home / '.agents' / 'AGENTS.md'
    codex_file = home / '.codex' / 'AGENTS.md'
    claude_file.write_text('Global claude rule.\n')
    agents_file.write_text('Global agents rule.\n')
    codex_file.symlink_to(claude_file)  # deduped against ~/.claude/CLAUDE.md

    workspace = tmp_path / 'repo'
    workspace.mkdir()
    (workspace / 'AGENTS.md').write_text('Repo rule.\n')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.chdir(workspace)

    store = SettingsStore(tmp_path / 'config.db')
    host = PluginHost[None](
        name='repo_context',
        console=Console(file=io.StringIO()),
        settings={'inventory_tool': True},
        setting=lambda key: store.load().model_dump()[SETTING_FIELDS[key]],
        directory=lambda: workspace,
    )
    loaded = load_plugin(RepoContextPlugin, host)

    model = TestModel(call_tools=['inventory_agent_context'])
    result = await Agent(model, deps_type=type(None), capabilities=loaded.capabilities).run(
        'probe', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model.last_model_request_parameters is not None
    text = '\n'.join(part.content for part in model.last_model_request_parameters.instruction_parts or [])
    assert text.count('Global claude rule.') == 1
    assert text.index('Global claude rule.') < text.index('Global agents rule.')
    assert text.index('Global agents rule.') < text.index('Repo rule.')

    tool_return = next(
        part
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    )
    assert isinstance(tool_return.content, AgentContextInventory)
    assert tool_return.content.loaded_files == ['~/.claude/CLAUDE.md', '~/.agents/AGENTS.md', 'AGENTS.md']
    assert str(home) not in text

    # An outside-home absolute path uses `<parent>/<name>` without leaking its full host path.
    outside = tmp_path / 'shared' / 'AGENTS.md'
    outside.parent.mkdir(parents=True)
    outside.write_text('Outside shared rule.\n')
    store.set('repo_context.global_file_paths', [str(outside)])
    model_outside = TestModel(call_tools=['inventory_agent_context'])
    outside_result = await Agent(model_outside, deps_type=type(None), capabilities=loaded.capabilities).run(
        'probe outside', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model_outside.last_model_request_parameters is not None
    text_outside = '\n'.join(
        part.content for part in model_outside.last_model_request_parameters.instruction_parts or []
    )
    assert 'Outside shared rule.' in text_outside
    assert str(tmp_path) not in text_outside
    outside_return = next(
        part
        for msg in outside_result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    )
    assert isinstance(outside_return.content, AgentContextInventory)
    assert outside_return.content.loaded_files == ['extra:shared/AGENTS.md', 'AGENTS.md']

    # Setting `repo_context.global_file_paths = ['~']` loads `~/CLAUDE.md` with `~` label prefix.
    (home / 'CLAUDE.md').write_text('Home root rule.\n')
    store.set('repo_context.global_file_paths', ['~'])
    model_home = TestModel(call_tools=['inventory_agent_context'])
    home_result = await Agent(model_home, deps_type=type(None), capabilities=loaded.capabilities).run(
        'probe home', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model_home.last_model_request_parameters is not None
    text_home = '\n'.join(part.content for part in model_home.last_model_request_parameters.instruction_parts or [])
    assert 'path="~/CLAUDE.md"' in text_home
    assert 'Home root rule.' in text_home
    home_return = next(
        part
        for msg in home_result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    )
    assert isinstance(home_return.content, AgentContextInventory)
    assert home_return.content.loaded_files == ['~/CLAUDE.md', 'AGENTS.md']

    # Clearing `repo_context.global_file_paths` turns them off on the next run.
    store.set('repo_context.global_file_paths', [])
    model_off = TestModel(call_tools=[])
    await Agent(model_off, deps_type=type(None), capabilities=loaded.capabilities).run(
        'probe off', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model_off.last_model_request_parameters is not None
    text_off = '\n'.join(part.content for part in model_off.last_model_request_parameters.instruction_parts or [])
    assert 'Global claude rule.' not in text_off
    assert 'Repo rule.' in text_off

    # Turning `global_files` off in plugin settings also skips them even when `repo_context.global_file_paths` is set.
    store.reset('repo_context.global_file_paths')
    host_off = PluginHost[None](
        name='repo_context',
        console=Console(file=io.StringIO()),
        settings={'global_files': False},
        setting=lambda key: store.load().model_dump()[SETTING_FIELDS[key]],
        directory=lambda: workspace,
    )
    loaded_off = load_plugin(RepoContextPlugin, host_off)
    model_plugin_off = TestModel(call_tools=[])
    await Agent(model_plugin_off, deps_type=type(None), capabilities=loaded_off.capabilities).run(
        'probe plugin off', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model_plugin_off.last_model_request_parameters is not None
    text_plugin_off = '\n'.join(
        part.content for part in model_plugin_off.last_model_request_parameters.instruction_parts or []
    )
    assert 'Global claude rule.' not in text_plugin_off
    assert 'Repo rule.' in text_plugin_off

    # A host without `repo_context.global_file_paths` falls back to `DEFAULT_GLOBAL_INSTRUCTION_FILES`.
    empty_settings: dict[str, str] = {}
    host_default = PluginHost[None](
        name='repo_context',
        console=Console(file=io.StringIO()),
        settings={},
        setting=empty_settings.__getitem__,
        directory=lambda: workspace,
    )
    loaded_default = load_plugin(RepoContextPlugin, host_default)
    model_default = TestModel(call_tools=[])
    await Agent(model_default, deps_type=type(None), capabilities=loaded_default.capabilities).run(
        'probe default', workspace=LocalWorkspaceBackend(working_dir=workspace)
    )
    assert model_default.last_model_request_parameters is not None
    text_default = '\n'.join(
        part.content for part in model_default.last_model_request_parameters.instruction_parts or []
    )
    assert text_default.count('Global claude rule.') == 1
    assert text_default.index('Global claude rule.') < text_default.index('Global agents rule.')
    assert text_default.index('Global agents rule.') < text_default.index('Repo rule.')


LEVELS = DECLARED.replace(
    'class Declared(Plugin[LevelSettings]):\n',
    'WAITS = []\n\n\nclass Declared(Plugin[LevelSettings]):\n'
    '    async def on_session_start(self, event):\n'
    '        for wait in WAITS:\n'
    '            await wait(self)\n\n',
)
INCLUDER = """
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai_pax.plugins import Plugin


class Marker(AbstractCapability):
    pass


class Includer(Plugin):
    def get_capabilities(self):
        return [Marker()]
"""
PICKY = """
from pydantic import BaseModel, ConfigDict
from pydantic_ai_pax.plugins import Plugin


class PickySettings(BaseModel):
    model_config = ConfigDict(extra='forbid')
    strict: bool = False


class Picky(Plugin[PickySettings]):
    async def on_session_start(self, event):
        assert not self.settings.strict or self.host.session_id != 'conversation-a', 'not here'
        self.host.console.print('picky started')
"""


def site_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **modules: str) -> None:
    """Make `modules`, by name and source, importable as installed plugin modules."""
    (tmp_path / 'site').mkdir(exist_ok=True)
    for name, source in modules.items():
        (tmp_path / 'site' / f'{name}.py').write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path / 'site'))  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize('action', ['disable', 'remove', 'include'])
async def test_a_plugin_another_session_turns_off_while_its_menu_saves_stays_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    """A plugin disabled, removed, or included elsewhere while its menu saves is not loaded again when the menu closes.

    Not a VCR test: loading plugins makes no model request.
    """
    site_modules(tmp_path, monkeypatch, clai_levels=LEVELS, clai_includer=INCLUDER)
    marker = importlib.import_module('clai_includer').Marker
    monkeypatch.setattr(loader_module, 'INCLUDED', {'clai_includer': {'clai_levels': marker}})
    a, b = two_sessions(tmp_path)
    a.store.save_plugin(PluginSettings(id='levels', factory='clai_levels'))
    a.store.save_plugin(PluginSettings(id='includer', factory='clai_includer', enabled=False))
    await a.loader.load_all()
    await b.loader.load_all()
    turn_off: dict[str, Callable[[str], Awaitable[object]]] = {
        'disable': b.loader.disable,
        'remove': b.loader.remove,
        'include': lambda _name: b.loader.enable('includer'),
    }

    async def edit(menu: SettingsMenu) -> str:
        [row] = menu.source.rows()
        saved = menu.source.apply(row, '7')
        await turn_off[action]('levels')
        return saved

    assert await a.loader.edit_settings('levels', edit) == 'Saved level.'
    expected = ['includer'] if action == 'include' else []
    for session in (a, b):
        assert [entry.name for entry in session.loader.entries() if entry.loaded is not None] == expected


async def test_a_cancelled_menu_still_loads_its_saved_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancelling the menu while its reload starts the plugin still finishes that reload.

    Not a VCR test: loading plugins makes no model request.
    """
    site_modules(tmp_path, monkeypatch, clai_levels=LEVELS)
    harness = Harness(tmp_path)
    harness.store.save_plugin(PluginSettings(id='levels', factory='clai_levels'))
    await harness.loader.load_all()
    started, release, scope = anyio.Event(), anyio.Event(), anyio.CancelScope()

    async def wait(plugin: object) -> None:
        started.set()
        await release.wait()

    monkeypatch.setattr(importlib.import_module('clai_levels'), 'WAITS', [wait])

    async def edit(menu: SettingsMenu) -> str:
        [row] = menu.source.rows()
        return menu.source.apply(row, '7')

    async def cancelled_edit() -> None:
        with scope:
            await harness.loader.edit_settings('levels', edit)

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(cancelled_edit)
        await started.wait()
        scope.cancel()
        await anyio.wait_all_tasks_blocked()
        release.set()
    [entry] = harness.loader.entries()
    assert entry.loaded is not None and entry.loaded.plugin.settings == entry.loaded.plugin.settings_type(level=7)


@pytest.mark.parametrize('case', ['saved', 'unchanged', 'disabled meanwhile'])
async def test_a_menu_reload_waits_for_another_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Only a menu that saved waits for a change another session is making, then reloads unless turned off meanwhile.

    Not a VCR test: loading plugins makes no model request.
    """
    site_modules(tmp_path, monkeypatch, clai_levels=LEVELS)
    harness = Harness(tmp_path)
    harness.store.save_plugin(PluginSettings(id='levels', factory='clai_levels'))
    await harness.loader.load_all()
    [entry] = harness.loader.entries()
    before, changing, closed = entry.loaded, harness.loader.process.changing, anyio.Event()

    async def edit(menu: SettingsMenu) -> str:
        [row] = menu.source.rows()
        return 'Kept.' if case == 'unchanged' else menu.source.apply(row, '7')

    async def close_menu() -> None:
        await harness.loader.edit_settings('levels', edit)
        closed.set()

    async with anyio.create_task_group() as tasks:
        await changing.acquire()
        tasks.start_soon(close_menu)
        await anyio.wait_all_tasks_blocked()
        assert closed.is_set() == (case == 'unchanged')
        assert harness.loader.entries()[0].loaded is before
        if case == 'disabled meanwhile':
            [saved] = harness.store.plugins()
            harness.store.save_plugin(saved.model_copy(update={'enabled': False}))
        changing.release()
    assert (harness.loader.entries()[0].loaded is before) == (case != 'saved')


async def test_a_failed_menu_reload_still_reaches_the_other_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other sessions load the saved settings even when the reload fails where the menu was.

    Not a VCR test: loading plugins makes no model request.
    """
    site_modules(tmp_path, monkeypatch, clai_levels=LEVELS)
    a, b = two_sessions(tmp_path)
    a.store.save_plugin(PluginSettings(id='levels', factory='clai_levels'))
    await a.loader.load_all()
    await b.loader.load_all()

    async def refuse_a(plugin: Plugin[BaseModel, None]) -> None:
        assert plugin.host.session_id != 'conversation-a', 'not here'

    monkeypatch.setattr(importlib.import_module('clai_levels'), 'WAITS', [refuse_a])

    async def edit(menu: SettingsMenu) -> str:
        [row] = menu.source.rows()
        return menu.source.apply(row, '7')

    with pytest.raises(PluginError, match='not here'):
        await a.loader.edit_settings('levels', edit)
    [in_b] = b.loader.entries()
    assert in_b.loaded is not None and in_b.loaded.plugin.settings == in_b.loaded.plugin.settings_type(level=7)


async def test_plugins_add_waits_for_another_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`/plugins add` waits for a change another session is making.

    Not a VCR test: loading plugins makes no model request.
    """
    site_modules(tmp_path, monkeypatch, clai_includer=INCLUDER)
    harness = Harness(tmp_path)
    changing = harness.loader.process.changing
    async with anyio.create_task_group() as tasks:
        await changing.acquire()
        tasks.start_soon(harness.loader.command, ['add', 'includer', 'clai_includer'])
        await anyio.wait_all_tasks_blocked()
        assert harness.store.plugins() == [] and harness.loader.process.staged == {}
        changing.release()
    assert [entry.status for entry in harness.loader.entries()] == ['on']


async def test_an_add_reaches_the_other_sessions_once_it_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rejected settings save nothing, so the others keep theirs; a load failing after the save still reaches them.

    Not a VCR test: loading plugins makes no model request.
    """
    site_modules(tmp_path, monkeypatch, clai_picky=PICKY)
    a, b = two_sessions(tmp_path, builtin=(PluginSettings(id='picky', factory='clai_picky'),))
    await a.loader.load_all()
    await b.loader.load_all()
    with pytest.raises(PluginSettingsError):
        await a.loader.command(['add', 'picky', 'clai_picky', '{"bogus": true}'])
    assert b.text.count('picky started') == 1
    with pytest.raises(PluginError, match='not here'):
        await a.loader.command(['add', 'picky', 'clai_picky', '{"strict": true}'])
    assert b.text.count('picky started') == 2
    [in_b] = b.loader.entries()
    assert in_b.loaded is not None and in_b.declaration.settings == {'strict': True}


async def test_a_process_plugin_that_stops_including_a_plugin_releases_it_in_every_session(tmp_path: Path) -> None:
    """`web.ask_user=False` loads `ask_user` again in every session, not only the one that saved it.

    Not a VCR test: loading plugins makes no model request.
    """
    builtin = (
        PluginSettings(id='ask_user', factory='pydantic_ai_pax.builtin_plugins.ask_user_menu'),
        PluginSettings(id='web', factory='pydantic_ai_pax.builtin_plugins.web', enabled=False),
    )
    a, b = two_sessions(tmp_path, builtin=builtin)
    await a.loader.load_all()
    await b.loader.load_all()
    await a.loader.enable('web')
    web = a.loader.entries()[1].loaded
    assert web is not None
    await a.loader.save_settings('web', web.plugin.settings.model_copy(update={'ask_user': False}))
    assert (
        [entry.status for entry in a.loader.entries()]
        == [entry.status for entry in b.loader.entries()]
        == [
            'on',
            'on',
        ]
    )
    await a.loader.close('exit')
    await b.loader.close('exit')


async def test_a_process_plugin_whose_command_a_session_has_fails_only_there(tmp_path: Path) -> None:
    """A process-scoped plugin whose command a session already has fails there alone, reported once.

    Not a VCR test: loading plugins makes no model request.
    """
    a, b = two_sessions(tmp_path)
    await a.loader.load_all()
    await b.loader.load_all()
    b.commands.register(Command(name='shared', description='Taken', handler=lambda _: 'taken'))
    (a.store.plugins_dir / 'shared.py').write_text(SHARED)
    await a.loader.enable('shared')
    [in_a], [in_b] = a.loader.entries(), b.loader.entries()
    assert in_a.status == 'on' and 'shared' in a.commands
    assert (in_b.status, in_b.error) == ('failed', 'ValueError: Invalid or duplicate command: shared')
    assert b.text.count('Invalid or duplicate command: shared') == 1
    later = Harness(tmp_path, process=a.loader.process, name='later')
    later.commands.register(Command(name='shared', description='Taken', handler=lambda _: 'taken'))
    await later.loader.load_all()
    assert [entry.status for entry in later.loader.entries()] == ['failed']
    assert later.text.count('Invalid or duplicate command: shared') == 1
    await a.loader.close('exit')
    await b.loader.close('exit')
    await later.loader.close('exit')


async def test_an_add_whose_unload_fails_stages_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An add that fails before loading leaves nothing staged or saved, and the other sessions keep theirs.

    Not a VCR test: loading plugins makes no model request.
    """
    harness, other = two_sessions(
        tmp_path, builtin=(PluginSettings(id='ask_user', factory='pydantic_ai_pax.builtin_plugins.ask_user_menu'),)
    )
    await harness.loader.load_all()
    await other.loader.load_all()
    [before] = other.loader.entries()

    async def unload(name: str, *, reason: str = 'exit') -> None:
        raise RuntimeError('unload failed')

    monkeypatch.setattr(harness.loader, 'unload', unload)
    with pytest.raises(RuntimeError, match='unload failed'):
        await harness.loader.command(['add', 'ask_user', 'pydantic_ai_pax.builtin_plugins.ask_user_menu'])
    assert harness.loader.process.staged == {}
    assert harness.store.plugins() == []
    [after] = other.loader.entries()
    assert after.loaded is not None and after.loaded is before.loaded


async def test_load_locks_are_dropped_once_free(tmp_path: Path) -> None:
    """Load locks of unknown and finished loads are dropped; local plugin state with no provider request, so not a VCR test."""
    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'config.db'))
    harness = Harness(tmp_path, process=process)
    harness.write('kept')
    await harness.loader.load('kept', reason='enabled')
    with pytest.raises(ValueError, match='Unknown plugin: ghost'):
        await harness.loader.load('ghost', reason='enabled')
    waited: list[str] = []

    async def wait_for_kept() -> None:
        async with process.loading('kept'):
            waited.append('kept')

    async with anyio.create_task_group() as tg, process.loading('kept'):
        tg.start_soon(wait_for_kept)
        await anyio.wait_all_tasks_blocked()
    assert waited == ['kept']
    assert process._loading == {}  # pyright: ignore[reportPrivateUsage]


async def test_a_cancelled_load_wait_leaves_no_lock(tmp_path: Path) -> None:
    """Cancelling a session waiting to load a plugin; local plugin state with no provider request, so not a VCR test."""
    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'config.db'))

    async def wait_for_kept() -> None:
        async with process.loading('kept'):
            pass  # pragma: no cover

    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as tg, process.loading('kept'):
            tg.start_soon(wait_for_kept)
            await anyio.wait_all_tasks_blocked()
            scope.cancel()
    assert process._loading == {}  # pyright: ignore[reportPrivateUsage]


OWN_SLOT = KeySlot('removed-own', default_name='OWN_KEY', service='Own', setup='Run /own.')
SHARED_SLOT = KeySlot('removed-shared', default_name='SHARED_KEY', service='Shared', setup='Run /shared.')


SIGN_IN = OAuthSignIn(name='removed', service='Removed', setup='/removed login', url='https://example.com/mcp')


PKCE = PKCESignIn(
    client=PublicClient(
        authorize_url='https://example.com/authorize',
        token_url='https://example.com/token',
        client_id='removed',
        redirect_uri='http://localhost:53119/callback',
    ),
    account='removed-oauth',
    service='Removed',
    setup='/removed login',
)


class OwnSignIn:
    """A third-party sign-in that compares by value, so it cannot be hashed."""

    service = 'Own'
    setup = '/own login'
    signed_out = False

    def __eq__(self, other: object) -> bool:
        return isinstance(other, OwnSignIn)

    async def sign_in(self, *, show: Callable[[str], object]) -> None:  # pragma: no cover
        raise NotImplementedError

    def signed_in(self) -> bool:
        return not OwnSignIn.signed_out

    def sign_out(self) -> None:
        OwnSignIn.signed_out = True


class Owner(Plugin):
    credentials = (OWN_SLOT, SHARED_SLOT, SIGN_IN, PKCE, OwnSignIn())


class Sharer(Plugin):
    credentials = (KeySlot(SHARED_SLOT.account, default_name='OTHER_KEY', service='Other', setup='Run /other.'),)


class FailingSharer(Sharer):
    async def prepare(self) -> None:
        raise RuntimeError('cannot load')


ACCOUNTS = (OWN_SLOT.storage_account, SHARED_SLOT.storage_account, 'mcp-removed', 'removed-oauth')


def save() -> None:
    OwnSignIn.signed_out = False
    for account in ACCOUNTS:
        save_credentials(value='{}', account=account)


def saved(account: str) -> bool:
    return load_credentials(account=account) is not None


async def test_remove_forgets_the_credentials_no_other_loaded_plugin_lists(tmp_path: Path) -> None:
    """Not a VCR test: local plugin and credential-store state, with no model request."""
    builtin = PluginSettings(id='shipped', factory=f'{__name__}:Owner', enabled=False)
    harness = Harness(tmp_path, builtin=(builtin,))
    await harness.loader.load_all()
    save()
    await harness.loader.command(['remove', 'shipped'])
    assert not any(map(saved, ACCOUNTS)), 'a built-in that is off is imported to read them'
    harness.store.save_plugin(builtin.model_copy(update={'settings': {'configured': True}}))
    save()
    await harness.loader.command(['remove', 'shipped'])
    assert not any(map(saved, ACCOUNTS)), 'so is one whose settings were changed'
    assert not OwnSignIn().signed_in()

    save()
    for name, factory in (('owner', 'Owner'), ('sharer', 'Sharer')):
        await harness.loader.command(['add', name, f'{__name__}:{factory}'])
    await harness.loader.command(['disable', 'owner'])
    assert all(map(saved, ACCOUNTS)), 'disabling keeps them'
    await harness.loader.command(['enable', 'owner'])
    assert await harness.loader.command(['remove', 'owner']) == 'Removed owner.'
    assert [saved(account) for account in ACCOUNTS] == [False, True, False, False], 'another loaded plugin lists one'
    await harness.loader.command(['disable', 'sharer'])
    assert await harness.loader.command(['remove', 'sharer']) == 'Removed sharer.'
    assert not saved(SHARED_SLOT.storage_account), 'a module declaration that is off is imported to read them'


async def test_remove_across_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: local plugin and credential-store state, with no model request."""
    a, b = two_sessions(tmp_path)
    for session in (a, b):
        await session.loader.load_all()
    for name, factory in (('owner', 'Owner'), ('sharer', 'Sharer')):
        await a.loader.command(['add', name, f'{__name__}:{factory}'])
    assert b.loader.loaded('owner') is not None
    await a.loader.unload('sharer')
    save()

    def locked(self: KeySlot) -> NoReturn:
        raise UserError('The keyring is locked.')

    with monkeypatch.context() as patched:
        patched.setattr(KeySlot, 'clear', locked)
        with pytest.raises(UserError, match='locked'):
            await a.loader.command(['remove', 'owner'])
    assert 'owner' in [plugin.id for plugin in a.store.plugins()], 'a failed removal can be retried'

    await a.loader.command(['remove', 'owner'])
    assert not saved(OWN_SLOT.storage_account), "another session's instance of the plugin keeps nothing"
    assert saved(SHARED_SLOT.storage_account), 'another plugin loaded only in another session keeps it'


DROP_IN = """
from pydantic_ai_pax.plugins import Plugin
from {module} import OWN_SLOT


class Dropped(Plugin):
    credentials = (OWN_SLOT,)
"""


async def test_removing_a_drop_in_keeps_its_credentials(tmp_path: Path) -> None:
    """Not a VCR test: a drop-in file and credential-store state, with no model request."""
    harness = Harness(tmp_path)
    (harness.store.plugins_dir / 'dropped.py').write_text(DROP_IN.format(module=__name__))
    await harness.loader.load_all()
    assert harness.loader.loaded('dropped') is not None
    save()
    assert (await harness.loader.command(['remove', 'dropped'])).startswith('Disabled dropped. Delete ')
    assert saved(OWN_SLOT.storage_account), 'removing a drop-in only disables it'
    assert [plugin.enabled for plugin in harness.store.plugins() if plugin.id == 'dropped'] == [False]


async def test_remove_keeps_credentials_an_enabled_builtin_that_is_not_loaded_lists(tmp_path: Path) -> None:
    """Not a VCR test: local plugin and credential-store state, with no model request."""
    builtin = PluginSettings(id='sharer', factory=f'{__name__}:FailingSharer')
    harness = Harness(tmp_path, builtin=(builtin,))
    await harness.loader.load_all()
    assert harness.loader.loaded('sharer') is None
    await harness.loader.command(['add', 'owner', f'{__name__}:Owner'])
    save()
    await harness.loader.command(['remove', 'owner'])
    assert not saved(OWN_SLOT.storage_account)
    assert saved(SHARED_SLOT.storage_account), 'an enabled plugin that failed to load still lists it'


async def test_removing_each_builtin_forgets_its_credentials(tmp_path: Path) -> None:
    """Not a VCR test: built-in declarations and credential-store state, with no model request."""
    with_credentials: list[str] = []
    for declaration in DEFAULT_PLUGINS:
        module = importlib.import_module(declaration.factory.partition(':')[0])
        listed = loader_module.credentials(module, declaration)
        if not listed:
            continue
        with_credentials.append(declaration.id)
        account = loader_module._account  # pyright: ignore[reportPrivateUsage]
        accounts = [logfire_oauth.ACCOUNT if isinstance(c, LogfireSignIn) else str(account(c)) for c in listed]
        harness = Harness(tmp_path / declaration.id, builtin=(declaration.model_copy(update={'enabled': False}),))
        await harness.loader.load_all()
        for account in accounts:
            save_credentials(value='{}', account=account)
        message = await harness.loader.command(['remove', declaration.id])
        assert 'and forgot its sign-ins and key choices' in message
        assert not any(map(saved, accounts)), declaration.id
    assert sorted(with_credentials) == snapshot(
        [
            'day_ai',
            'google_workspace',
            'grain',
            'linear',
            'logfire_mcp',
            'notion',
            'ordinal',
            'posthog',
            'pylon',
            'slack',
        ]
    )


async def test_removing_a_declaration_that_no_longer_imports_says_so(tmp_path: Path) -> None:
    """Not a VCR test: a saved declaration and the loader's notice, with no model request."""
    harness = Harness(tmp_path)
    harness.store.save_plugin(PluginSettings(id='gone', factory='no_such_module_for_pax:Plugin'))
    await harness.loader.load_all()
    await harness.loader.command(['add', 'owner', f'{__name__}:Owner'])
    save()
    assert await harness.loader.command(['remove', 'owner']) == 'Removed owner.'
    assert not saved(OWN_SLOT.storage_account)
    assert 'Could not read' not in harness.output.getvalue(), 'another declaration that does not import is quiet'
    assert await harness.loader.command(['remove', 'gone']) == 'Removed gone.'
    assert 'Could not read the sign-ins gone keeps' in harness.output.getvalue()


@pytest.mark.parametrize('origin', ['git', 'project'])
async def test_removing_an_unloaded_checkout_or_project_declaration_keeps_its_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    """Neither is imported to read its `credentials`.

    Not a VCR test: plugin files and credential-store state, with no model request.
    """
    source = (
        f'from pathlib import Path\n\nPath(__file__).with_name("imported").touch()\n{DROP_IN.format(module=__name__)}'
    )
    declaration = PluginSettings(id='unloaded', factory='clai_unloaded', enabled=False)
    if origin == 'git':
        harness = Harness(tmp_path)
        directory = harness.store.plugins_dir.resolve() / '_git' / 'unloaded'
        directory.mkdir(parents=True)
        (directory / '__init__.py').write_text(source)
        harness.store.save_plugin(declaration.model_copy(update={'path': str(directory / '__init__.py')}))
        message = f'Removed unloaded. Checkout kept at {directory}.'
    else:
        site_modules(tmp_path, monkeypatch, clai_unloaded=source)
        directory = tmp_path / 'site'
        harness = Harness(tmp_path, project=(declaration,))
        message = 'unloaded is declared by the project; restored its defaults.'
    await harness.loader.load_all()
    save()
    assert (await harness.loader.command(['remove', 'unloaded'])).startswith(message)
    assert not (directory / 'imported').exists()
    assert saved(OWN_SLOT.storage_account)
