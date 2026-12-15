"""Git installations use real local repositories, without network access or package installers."""

import os
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Generator
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Literal

import anyio
import pytest
from anyio.abc import SocketListener, SocketStream
from anyio.streams.buffered import BufferedByteReceiveStream

from pydantic_ai_pax.commands import plugins_command
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.plugin_requirements import Requirements
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import SessionStartReason, git as plugin_git
from pydantic_ai_pax.plugins.git import clone_repository, parse_repository
from pydantic_ai_pax.plugins.loader import PluginError
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .test_plugin_loader import SEGMENT, Harness

pytestmark = pytest.mark.filterwarnings(r'ignore:`\w+` overrides `Plugin\.configure\(\)`')

SSH_HELPER = Path(__file__).with_name('plugin_git_ssh.py')

PLUGIN = """\
from collections.abc import Sequence

from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.plugins import NoSettings, Plugin

from .greeting import MESSAGE


class Greeting(Plugin[NoSettings, None]):
    def get_commands(self) -> Sequence[Command]:
        return [Command(name='git_hello', description='From Git', handler=lambda _: MESSAGE)]

    async def configure(self) -> str:
        return 'Configured greeting.'
"""


def git(repository: Path, *args: str) -> None:
    subprocess.run(
        [
            'git',
            '-C',
            str(repository),
            '-c',
            'user.name=Plugin Test',
            '-c',
            'user.email=plugin@example.com',
            '-c',
            'commit.gpgsign=false',
            '-c',
            'core.hooksPath=/dev/null',
            *args,
        ],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    repository = tmp_path / 'demo-plugin.git'
    repository.mkdir()
    git(repository, 'init')
    (repository / '__init__.py').write_text(PLUGIN)
    (repository / 'greeting.py').write_text("MESSAGE = 'Hello from Git'\n")
    git(repository, 'add', '.')
    git(repository, 'commit', '-m', 'Create plugin')
    return repository


async def test_git_add_records_one_request_and_keeps_requirement_tags(
    tmp_path: Path, repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (repository / '__init__.py').write_text("""
from pydantic import BaseModel
from pydantic_ai_pax.plugins import Plugin, PluginHost

class Options(BaseModel):
    mode: str = 'plain'

class Tagged(Plugin[Options, None]):
    @classmethod
    def from_host(cls, host: PluginHost[None]) -> 'Tagged':
        return cls(host, host.settings(Options, requires={'mode': ['git-plugin-mode']}))
""")
    git(repository, 'add', '.')
    git(repository, 'commit', '-m', 'Declare setting requirements')
    requests: list[tuple[str, str]] = []

    def record_request(action: str, name: str) -> None:
        requests.append((action, name))

    monkeypatch.setattr('pydantic_ai_pax.plugins.loader._requested', record_request)
    harness = Harness(tmp_path)
    save = harness.store.save_plugin

    def save_configured(
        plugin: PluginSettings, *, requires: Requirements | None = None, overwrite: bool = True
    ) -> None:
        assert not overwrite
        save(plugin, requires=requires, overwrite=overwrite)
        # Another session may configure the declaration before activation learns its requirements.
        save(plugin.model_copy(update={'settings': {'mode': 'custom'}}))

    monkeypatch.setattr(harness.store, 'save_plugin', save_configured)
    await harness.loader.command(['add', repository.as_uri()])
    assert requests == [('add', 'demo_plugin')]
    assert harness.store.plugin_requirements('demo_plugin') == {'mode': ['git-plugin-mode']}
    assert harness.store.plugins()[0].settings == {'mode': 'custom'}
    await harness.loader.close('exit')


@pytest.mark.parametrize('change', ['remove', 'replace'])
@pytest.mark.parametrize('activation', ['enable', 'git-add'])
async def test_activation_keeps_a_plugin_changed_by_another_store(
    tmp_path: Path, repository: Path, activation: Literal['enable', 'git-add'], change: Literal['remove', 'replace']
) -> None:
    harness = Harness(tmp_path)
    replacement = PluginSettings(
        id='demo_plugin', factory='other_plugin', path=str(repository / '__init__.py'), settings={'mode': 'custom'}
    )
    changed = (
        'store.delete_plugin(self.host.name)'
        if change == 'remove'
        else f'store.save_plugin(PluginSettings.model_validate_json({replacement.model_dump_json()!r}))'
    )
    source = f"""
from pathlib import Path
from pydantic import BaseModel
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin

class Options(BaseModel):
    mode: str = 'plain'

class Tagged(Plugin[Options, None]):
    @classmethod
    def from_host(cls, host):
        return cls(host, host.settings(Options, requires={{'mode': ['git-plugin-mode']}}))

    async def on_session_start(self, event):
        store = SettingsStore(Path({str(harness.store.path)!r}))
        {changed}
"""
    (repository / '__init__.py').write_text(source)
    git(repository, 'add', '.')
    git(repository, 'commit', '-m', 'Change declaration through a second store during activation')
    if activation == 'enable':
        harness.store.save_plugin(
            PluginSettings(id='demo_plugin', factory='demo_plugin', path=str(repository / '__init__.py'), enabled=False)
        )
        await harness.loader.enable('demo_plugin')
    else:
        await harness.loader.command(['add', repository.as_uri()])

    assert harness.store.plugins() == ([] if change == 'remove' else [replacement])
    assert harness.store.plugin_requirements('demo_plugin') is None
    await harness.loader.close('exit')


@pytest.mark.skipif(os.name == 'nt', reason='the shadow repository path contains colons')
@pytest.mark.parametrize('source_kind', ['https', 'ssh', 'file'])
async def test_workspace_repository_cannot_shadow_a_trusted_url(
    tmp_path: Path, repository: Path, monkeypatch: pytest.MonkeyPatch, source_kind: str
) -> None:
    source = {
        'https': 'https://example.invalid/demo-plugin.git',
        'ssh': 'git@example.invalid:team/demo-plugin.git',
        'file': repository.as_uri(),
    }[source_kind]
    workspace = tmp_path / 'workspace'
    shadow = workspace / source
    shadow.mkdir(parents=True)
    git(shadow, 'init', '--bare')
    monkeypatch.chdir(workspace)
    # No network request is needed: a local shadow would bypass this protocol restriction.
    monkeypatch.setenv('GIT_ALLOW_PROTOCOL', 'file')
    monkeypatch.setenv('LC_ALL', 'C')
    harness = Harness(tmp_path)
    if source_kind == 'file':
        await harness.loader.command(['add', source])
        assert await harness.commands.execute_async('/git_hello') == 'Hello from Git'
        await harness.loader.close('exit')
    else:
        with pytest.raises(ValueError, match=r"transport '(https|ssh)' not allowed"):
            await harness.loader.command(['add', source])
        assert harness.store.plugins() == []
        assert not (harness.store.plugins_dir / '_git' / 'demo_plugin').exists()


@pytest.mark.parametrize('entrypoint', ['__init__.py', 'plugin.py'])
async def test_add_git_plugin_lifecycle(tmp_path: Path, repository: Path, entrypoint: str) -> None:
    if entrypoint != '__init__.py':
        (repository / '__init__.py').rename(repository / entrypoint)
        git(repository, 'add', '.')
        git(repository, 'commit', '-m', 'Use a module entry point')
    harness = Harness(tmp_path)
    assert await harness.loader.command(['add', repository.as_uri()]) == (
        'Added and loaded demo_plugin.\nConfigured greeting.'
    )
    assert await harness.commands.execute_async('/git_hello') == 'Hello from Git'
    checkout = harness.store.plugins_dir / '_git' / 'demo_plugin'
    saved = harness.store.plugins()[0]
    assert saved == PluginSettings(id='demo_plugin', factory='demo_plugin', path=str(checkout / entrypoint))
    assert (checkout / '.git').is_dir()
    assert len(harness.loader.entries()) == 1
    await harness.loader.close('exit')

    fresh = Harness(tmp_path)
    await fresh.loader.load_all()
    assert await fresh.commands.execute_async('/git_hello') == 'Hello from Git'
    assert await fresh.loader.command(['disable', 'demo_plugin']) == 'Disabled demo_plugin.'
    assert 'git_hello' not in fresh.commands
    assert await fresh.loader.command(['enable', 'demo_plugin']) == 'Enabled demo_plugin.\nConfigured greeting.'
    (checkout / entrypoint).write_text(PLUGIN.replace('MESSAGE)]', "'Reloaded')]"))
    assert await fresh.loader.command(['reload', 'demo_plugin']) == 'Reloaded demo_plugin.'
    assert await fresh.commands.execute_async('/git_hello') == 'Reloaded'
    assert await fresh.loader.command(['remove', 'demo_plugin']) == (
        f'Removed demo_plugin. Checkout kept at {checkout}. Delete that directory before reinstalling from Git.'
    )
    assert fresh.store.plugins() == []
    assert fresh.loader.entries() == []
    assert (checkout / entrypoint).exists()
    assert 'git_hello' not in fresh.commands
    await fresh.loader.close('exit')
    restarted = Harness(tmp_path)
    await restarted.loader.load_all()
    assert 'git_hello' not in restarted.commands
    with pytest.raises(ValueError, match='checkout already exists'):
        await restarted.loader.command(['add', repository.as_uri()])
    assert 'Reloaded' in (checkout / entrypoint).read_text()
    # The user removes the retained checkout after reviewing their local changes.
    shutil.rmtree(checkout)
    await restarted.loader.command(['add', repository.as_uri()])
    assert await restarted.commands.execute_async('/git_hello') == 'Hello from Git'
    await restarted.loader.close('exit')


async def test_add_git_plugin_clones_without_holding_up_other_changes(
    tmp_path: Path, repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The clone runs without the change lock; saving and loading take it.

    Not a VCR test: loading plugins makes no model request.
    """
    harness = Harness(tmp_path)
    cloning, release = anyio.Event(), anyio.Event()

    async def clone(url: str, destination: Path) -> tuple[int, bytes]:
        cloning.set()
        await release.wait()
        return await clone_repository(url, destination)

    locked: list[bool] = []
    save_plugin, load = harness.store.save_plugin, harness.loader.load

    def save(declaration: PluginSettings, *, requires: Requirements | None = None, overwrite: bool = True) -> None:
        locked.append(harness.loader.process.changing.locked())
        save_plugin(declaration, requires=requires, overwrite=overwrite)

    async def locked_load(name: str, *, reason: SessionStartReason, fresh: bool = False) -> None:
        locked.append(harness.loader.process.changing.locked())
        await load(name, reason=reason, fresh=fresh)

    monkeypatch.setattr(plugin_git, 'clone_repository', clone)
    monkeypatch.setattr(harness.store, 'save_plugin', save)
    monkeypatch.setattr(harness.loader, 'load', locked_load)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(harness.loader.command, ['add', repository.as_uri()])
        await cloning.wait()
        assert not harness.loader.process.changing.locked()
        release.set()
    assert 'git_hello' in harness.commands and locked == [True, True]
    await harness.loader.close('exit')


@pytest.mark.skipif(sys.platform == 'win32', reason='requires creating a directory symlink without special privileges')
async def test_add_git_plugin_under_a_symlinked_plugins_folder(tmp_path: Path, repository: Path) -> None:
    """The checkout path is saved resolved, and still counts as inside a plugins folder reached through a symlink."""
    (tmp_path / 'real-plugins').mkdir()
    (tmp_path / 'plugins').symlink_to(tmp_path / 'real-plugins')
    harness = Harness(tmp_path)
    assert (await harness.loader.command(['add', repository.as_uri()])).startswith('Added and loaded demo_plugin.')
    await harness.loader.close('exit')

    fresh = Harness(tmp_path)
    await fresh.loader.load_all()
    assert await fresh.commands.execute_async('/git_hello') == 'Hello from Git'
    await fresh.loader.close('exit')


async def test_remove_git_plugin_with_a_missing_entrypoint(tmp_path: Path, repository: Path) -> None:
    harness = Harness(tmp_path)
    await harness.loader.command(['add', repository.as_uri()])
    checkout = harness.store.plugins_dir / '_git' / 'demo_plugin'
    (checkout / '__init__.py').unlink()
    message = await harness.loader.command(['remove', 'demo_plugin'])
    assert message.startswith('Removed demo_plugin.')
    assert str(checkout) in message
    assert harness.store.plugins() == []
    assert harness.loader.entries() == []
    assert checkout.exists()


async def test_remove_git_plugin_restores_a_shipped_declaration(tmp_path: Path, repository: Path) -> None:
    harness = Harness(tmp_path)
    await harness.loader.command(['add', repository.as_uri()])
    await harness.loader.close('exit')
    shipped = tmp_path / 'shipped.py'
    shipped.write_text(SEGMENT.format(name='restored'))
    upgraded = Harness(tmp_path, builtin=(PluginSettings(id='demo_plugin', factory='shipped', path=str(shipped)),))
    await upgraded.loader.load_all()
    message = await upgraded.loader.command(['remove', 'demo_plugin'])
    assert message.startswith('demo_plugin is built in; restored its defaults.')
    assert f'Checkout kept at {harness.store.plugins_dir / "_git" / "demo_plugin"}' in message
    assert upgraded.store.plugins() == []
    assert [segment() for segment in upgraded.loader.status_segments()] == ['in restored']
    await upgraded.loader.close('exit')


@pytest.mark.skipif(sys.platform == 'win32', reason='requires creating a directory symlink without special privileges')
async def test_remove_other_file_plugin_with_unresolvable_plugins_directory(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    path = tmp_path / 'external.py'
    path.write_text(SEGMENT.format(name='external'))
    declaration = PluginSettings(id='external', factory='external', path=str(path))
    harness.store.save_plugin(declaration)
    await harness.loader.load_all()
    harness.store.plugins_dir.rmdir()
    harness.store.plugins_dir.symlink_to(harness.store.plugins_dir.name, target_is_directory=True)
    # Unrelated file plugins must not resolve this symlink loop.
    assert (await harness.loader.command(['remove', 'external'])).startswith('Disabled external.')
    assert harness.store.plugins() == [declaration.model_copy(update={'enabled': False})]
    assert path.is_file()


async def test_remove_does_not_claim_a_foreign_git_directory(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    declaration = PluginSettings(
        id='demo_plugin',
        factory='foreign',
        path=str(tmp_path / 'foreign' / '_git' / 'demo_plugin' / 'plugin.py'),
        enabled=False,
    )
    harness.store.save_plugin(declaration)
    assert (await harness.loader.command(['remove', 'demo_plugin'])).startswith('Disabled demo_plugin.')
    assert harness.store.plugins() == [declaration]


@pytest.mark.parametrize('source', ['pkg.mod:Class', 'pydantic_ai_harness.coder:Coder'])
async def test_module_without_id_does_not_start_a_git_install(tmp_path: Path, source: str) -> None:
    harness = Harness(tmp_path)
    with pytest.raises(ValueError, match='Usage:'):
        await harness.loader.command(['add', source])
    assert harness.store.plugins() == []
    assert not (harness.store.plugins_dir / '_git').exists()


def test_shell_git_install_directs_user_to_a_clai_session(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    with pytest.raises(ValueError, match=r'Run `/plugins add https://example.com/plugin.git` in a Pax session'):
        plugins_command(harness.store, ['add', 'https://example.com/plugin.git'])
    assert harness.store.plugins() == []
    assert not (harness.store.plugins_dir / '_git').exists()


@pytest.mark.parametrize(
    ('source', 'url', 'name'),
    [
        ('https://example.com/team/my-plugin.git', 'https://example.com/team/my-plugin.git', 'my_plugin'),
        ('https://example.com/my.plugin/', 'https://example.com/my.plugin/', 'my_plugin'),
        ('ssh://git@example.com:2222/team/plugin.git', 'ssh://git@example.com:2222/team/plugin.git', 'plugin'),
        ('git@example.com:team/plugin.git', 'git@example.com:team/plugin.git', 'plugin'),
        ('ssh://example.com/team/plugin', 'ssh://example.com/team/plugin', 'plugin'),
        ('git+https://example.com/plugin.git', 'https://example.com/plugin.git', 'plugin'),
        ('git+ssh://git@example.com/plugin.git', 'ssh://git@example.com/plugin.git', 'plugin'),
        ('file:///tmp/plugin.git', 'file:///tmp/plugin.git', 'plugin'),
        ('https://example.com/logfire.git', 'https://example.com/logfire.git', 'observability'),
    ],
)
def test_repository_url(source: str, url: str, name: str) -> None:
    assert parse_repository(source) == (url, name)


@pytest.mark.parametrize(
    'source',
    [
        'only-name',
        '-x',
        'ext::command',
        'ftp://example.com/plugin.git',
        'example.com:team/plugin',
        'pkg.mod:Class',
        'pydantic_ai_harness.coder:Coder',
        'http://example.com/plugin.git',
        'git://example.com/plugin.git',
        'https:///plugin.git',
        'https://example.com/plugin.git?query=1',
        'https://example.com/plugin.git#main',
        'https://example.com/',
        'https://example.com/..',
        'https://example.com/_private.git',
        'https://example.com/123.git',
        'https://example.com/bad%20name.git',
    ],
)
async def test_rejected_url_has_no_side_effects(tmp_path: Path, source: str) -> None:
    harness = Harness(tmp_path)
    with pytest.raises(ValueError):
        await harness.loader.command(['add', source])
    assert harness.store.plugins() == []
    assert list(harness.store.plugins_dir.iterdir()) == []


async def test_add_usage_mentions_git_urls(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    with pytest.raises(ValueError, match='Usage: /plugins add GIT_URL'):
        await harness.loader.command(['add'])
    with pytest.raises(ValueError, match=r'^Usage: /plugins \[list\|add GIT_URL\|add ID MODULE\[:ATTR\] \[JSON\]\|'):
        await harness.loader.command(['add', 'one', 'module:Factory', '{}', 'extra'])
    assert harness.store.plugins() == []


@pytest.mark.parametrize('origin', ['builtin', 'project', 'saved', 'dropin'])
async def test_existing_plugin_is_not_replaced(tmp_path: Path, repository: Path, origin: str) -> None:
    declaration = PluginSettings(id='demo_plugin', factory='existing_plugin')
    harness = Harness(
        tmp_path,
        builtin=(declaration,) if origin == 'builtin' else (),
        project=(declaration,) if origin == 'project' else (),
    )
    if origin == 'saved':
        harness.store.save_plugin(declaration)
    if origin == 'dropin':
        harness.write('demo_plugin')
    before = harness.store.plugins()
    with pytest.raises(ValueError, match='already exists'):
        await harness.loader.command(['add', repository.as_uri()])
    assert harness.store.plugins() == before
    assert not (harness.store.plugins_dir / '_git').exists()


@pytest.mark.parametrize('kind', ['directory', 'file', 'symlink'])
async def test_existing_checkout_is_not_changed(tmp_path: Path, repository: Path, kind: str) -> None:
    harness = Harness(tmp_path)
    destination = harness.store.plugins_dir / '_git' / 'demo_plugin'
    destination.parent.mkdir()
    if kind == 'directory':
        destination.mkdir()
    elif kind == 'file':
        destination.write_text('preserve me')
    else:
        destination.symlink_to(tmp_path / 'missing')
    with pytest.raises(ValueError, match='checkout already exists'):
        await harness.loader.command(['add', repository.as_uri()])
    assert destination.exists() or destination.is_symlink()
    if kind == 'file':
        assert destination.read_text() == 'preserve me'
    assert harness.store.plugins() == []


@pytest.mark.parametrize('entrypoint', ['missing', 'symlink'])
async def test_invalid_repository_is_cleaned_up(tmp_path: Path, repository: Path, entrypoint: str) -> None:
    (repository / '__init__.py').unlink()
    if entrypoint == 'symlink':
        (repository / '__init__.py').symlink_to('greeting.py')
    git(repository, 'add', '.')
    git(repository, 'commit', '-m', 'Invalid plugin entry point')
    harness = Harness(tmp_path)
    with pytest.raises(ValueError, match='must contain a regular'):
        await harness.loader.command(['add', repository.as_uri()])
    assert harness.loader.entries() == []
    assert harness.store.plugins() == []
    assert list((harness.store.plugins_dir / '_git').iterdir()) == []


async def test_failed_clone_can_be_retried(tmp_path: Path, repository: Path) -> None:
    harness = Harness(tmp_path)
    missing = tmp_path / 'missing' / 'demo-plugin.git'
    with pytest.raises(ValueError, match='Could not clone'):
        await harness.loader.command(['add', missing.as_uri()])
    assert harness.store.plugins() == []
    assert list((harness.store.plugins_dir / '_git').iterdir()) == []
    await harness.loader.command(['add', repository.as_uri()])
    assert 'git_hello' in harness.commands
    await harness.loader.close('exit')


async def test_missing_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = Harness(tmp_path)
    monkeypatch.setenv('PATH', str(tmp_path))
    with pytest.raises(ValueError, match='Git is required'):
        await harness.loader.command(['add', 'https://example.com/plugin.git'])
    assert harness.store.plugins() == []
    assert list((harness.store.plugins_dir / '_git').iterdir()) == []


@pytest.mark.parametrize('cancel', [False, True])
async def test_interrupted_clone_is_cleaned_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool) -> None:
    harness = Harness(tmp_path)
    cloning = anyio.Event()

    async def interrupted_clone(url: str, destination: Path) -> tuple[int, bytes]:
        assert url == 'https://example.com/plugin.git'
        entry = destination / '__init__.py'
        await anyio.to_thread.run_sync(entry.write_text, 'raise AssertionError("Not installed yet")')
        assert harness.loader.entries() == []
        cloning.set()
        if cancel:
            await anyio.sleep_forever()
        raise TimeoutError

    monkeypatch.setattr('pydantic_ai_pax.plugins.git.clone_repository', interrupted_clone)
    if cancel:
        async with anyio.create_task_group() as group:
            group.start_soon(harness.loader.command, ['add', 'https://example.com/plugin.git'])
            await cloning.wait()
            group.cancel_scope.cancel()
    else:
        with pytest.raises(ValueError, match='timed out'):
            await harness.loader.command(['add', 'https://example.com/plugin.git'])
    assert harness.store.plugins() == []
    assert list((harness.store.plugins_dir / '_git').iterdir()) == []


@pytest.mark.parametrize('origin', ['saved', 'dropin'])
async def test_plugin_created_while_cloning_is_preserved(
    tmp_path: Path, repository: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    harness = Harness(tmp_path)
    other = SettingsStore(harness.store.path)
    existing = PluginSettings(id='demo_plugin', factory='another_plugin', settings={'keep': True})

    async def concurrent_clone(url: str, destination: Path) -> tuple[int, bytes]:
        result = await clone_repository(url, destination)
        if origin == 'saved':
            other.save_plugin(existing)
        else:
            await anyio.to_thread.run_sync(harness.write, 'demo_plugin')
        return result

    monkeypatch.setattr('pydantic_ai_pax.plugins.git.clone_repository', concurrent_clone)
    with pytest.raises(ValueError, match='already exists'):
        await harness.loader.command(['add', repository.as_uri()])
    assert not (harness.store.plugins_dir / '_git' / 'demo_plugin').exists()
    if origin == 'saved':
        assert harness.store.plugins() == [existing]
    else:
        assert (harness.store.plugins_dir / 'demo_plugin.py').is_file()
        assert harness.store.plugins() == []


async def test_declaration_created_between_recheck_and_save_is_preserved(
    tmp_path: Path, repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = Harness(tmp_path)
    other = SettingsStore(harness.store.path)
    existing = PluginSettings(id='demo_plugin', factory='another_plugin', settings={'keep': True})
    save = harness.store.save_plugin

    def concurrent_save(
        plugin: PluginSettings, *, requires: Requirements | None = None, overwrite: bool = True
    ) -> None:
        assert overwrite is False
        other.save_plugin(existing, requires={'keep': frozenset({'future-feature'})})
        save(plugin, requires=requires, overwrite=overwrite)

    monkeypatch.setattr(harness.store, 'save_plugin', concurrent_save)
    with pytest.raises(ValueError, match='already exists'):
        await harness.loader.command(['add', repository.as_uri()])
    assert harness.store.plugins() == [existing]
    assert harness.store.plugin_requirements('demo_plugin') == {'keep': ['future-feature']}
    assert not (harness.store.plugins_dir / '_git' / 'demo_plugin').exists()


@pytest.mark.parametrize('saved_id', ['logfire', 'observability'])
@pytest.mark.parametrize('new_id', ['logfire', 'observability'])
def test_exclusive_save_preserves_legacy_aliases(tmp_path: Path, saved_id: str, new_id: str) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    existing = PluginSettings(id=saved_id, factory='original', settings={'keep': True})
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO plugins VALUES (?, ?)', (saved_id, existing.model_dump_json()))
    with pytest.raises(ValueError, match='already exists'):
        store.save_plugin(PluginSettings(id=new_id, factory='replacement'), overwrite=False)
    assert store.plugins() == [existing.model_copy(update={'id': 'observability'})]


async def accept_ssh_helper(listener: SocketListener) -> tuple[SocketStream, int, int]:
    """Accept the fake SSH helper, which runs until the returned stream closes."""
    stream = await listener.accept()
    git_pid, ssh_pid = map(int, (await BufferedByteReceiveStream(stream).receive_until(b'\n', 64)).split())
    return stream, git_pid, ssh_pid


@pytest.mark.skipif(sys.platform == 'win32', reason='uses a Unix socket')
@pytest.mark.subprocess(reason='the helper must exit on its own once the test hangs up')
async def test_ssh_helper_exits_when_the_test_hangs_up() -> None:
    with TemporaryDirectory(prefix='clai-git-') as directory, anyio.fail_after(READINESS_WAIT_TIMEOUT):
        socket_path = str(Path(directory) / 'ready')
        async with (
            await anyio.create_unix_listener(socket_path) as listener,
            await anyio.open_process(
                [sys.executable, str(SSH_HELPER), socket_path], env={'GIT_TERMINAL_PROMPT': '0'}
            ) as process,
        ):
            stream, _, ssh_pid = await accept_ssh_helper(listener)
            assert ssh_pid == process.pid
            await stream.aclose()
            assert await process.wait() == 0


@pytest.mark.skipif(sys.platform == 'win32', reason='uses an SSH helper with POSIX process groups and a Unix socket')
@pytest.mark.parametrize('interrupt', ['cancel', 'timeout'])
async def test_clone_terminates_git_and_ssh_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: str
) -> None:
    harness = Harness(tmp_path)
    scopes: list[anyio.CancelScope] = []

    @contextmanager
    def controlled_timeout(delay: float) -> Generator[anyio.CancelScope, None, None]:
        assert delay == 120
        with anyio.fail_after(None) as scope:
            scopes.append(scope)
            yield scope

    async def install() -> None:
        if interrupt == 'timeout':
            with pytest.raises(ValueError, match='timed out'):
                await harness.loader.command(['add', 'ssh://example.invalid/demo-plugin.git'])
        else:
            await harness.loader.command(['add', 'ssh://example.invalid/demo-plugin.git'])

    monkeypatch.setattr('pydantic_ai_pax.plugins.git.fail_after', controlled_timeout)
    git_pid: int | None = None
    ssh_pid: int | None = None
    helper: SocketStream | None = None
    try:
        # The shorter path fits macOS's Unix socket path limit, unlike pytest's per-test directory.
        with TemporaryDirectory(prefix='clai-git-') as directory:
            socket_path = str(Path(directory) / 'ready')
            monkeypatch.setenv('GIT_SSH_COMMAND', shlex.join([sys.executable, str(SSH_HELPER), socket_path]))
            monkeypatch.setenv('GIT_SSH_VARIANT', 'ssh')
            listener = await anyio.create_unix_listener(socket_path)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                async with listener, anyio.create_task_group() as group:
                    group.start_soon(install)
                    helper, git_pid, ssh_pid = await accept_ssh_helper(listener)
                    if interrupt == 'cancel':
                        group.cancel_scope.cancel()
                    else:
                        scopes[0].deadline = anyio.current_time()
            assert git_pid is not None and ssh_pid is not None
            states = subprocess.run(
                ['ps', '-o', 'stat=', '-p', str(git_pid), '-p', str(ssh_pid)], capture_output=True, text=True
            )
            assert states.returncode in (0, 1)
            # A helper reparented to init may briefly be a zombie, but it must no longer be running.
            assert all(state.strip().startswith('Z') for state in states.stdout.splitlines())
    finally:
        if helper is not None:
            await helper.aclose()
    assert harness.store.plugins() == []
    assert not (harness.store.plugins_dir / '_git' / 'demo_plugin').exists()


@pytest.mark.skipif(sys.platform == 'win32', reason='uses an SSH helper with POSIX process groups and a Unix socket')
@pytest.mark.parametrize('taskkill', ['launch_failure', 'nonzero_exit'])
async def test_cancelled_clone_is_not_held_by_a_descendant_when_taskkill_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taskkill: str
) -> None:
    """Windows falls back to killing only Git; a descendant still holding stderr must not block cleanup."""
    harness = Harness(tmp_path)
    false = shutil.which('false')
    assert false is not None
    monkeypatch.setattr('pydantic_ai_pax.runtime.processes.sys', SimpleNamespace(platform='win32'))
    monkeypatch.setattr(
        'pydantic_ai_pax.runtime.processes.taskkill_path',
        lambda: str(tmp_path / 'missing-taskkill.exe') if taskkill == 'launch_failure' else false,
    )
    helper: SocketStream | None = None
    watchdog: threading.Timer | None = None
    try:
        with TemporaryDirectory(prefix='clai-git-') as directory:
            socket_path = str(Path(directory) / 'ready')
            monkeypatch.setenv('GIT_SSH_COMMAND', shlex.join([sys.executable, str(SSH_HELPER), socket_path]))
            monkeypatch.setenv('GIT_SSH_VARIANT', 'ssh')
            listener = await anyio.create_unix_listener(socket_path)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                async with listener, anyio.create_task_group() as group:
                    group.start_soon(harness.loader.command, ['add', 'ssh://example.invalid/demo-plugin.git'])
                    helper, _, ssh_pid = await accept_ssh_helper(listener)
                    # Shielded cleanup ignores the deadline above, so end a hang by releasing stderr instead.
                    watchdog = threading.Timer(READINESS_WAIT_TIMEOUT / 3, os.kill, (ssh_pid, signal.SIGKILL))
                    watchdog.start()
                    group.cancel_scope.cancel()
            assert watchdog is not None and watchdog.is_alive(), 'cleanup waited for the descendant holding stderr'
    finally:
        if watchdog is not None:
            watchdog.cancel()
        if helper is not None:
            await helper.aclose()
    assert harness.store.plugins() == []
    assert not (harness.store.plugins_dir / '_git' / 'demo_plugin').exists()


async def test_import_failure_keeps_checkout_for_repair(tmp_path: Path, repository: Path) -> None:
    (repository / '__init__.py').write_text('raise RuntimeError("broken plugin")')
    git(repository, 'add', '.')
    git(repository, 'commit', '-m', 'Broken plugin')
    harness = Harness(tmp_path)
    with pytest.raises(PluginError, match='broken plugin'):
        await harness.loader.command(['add', repository.as_uri()])
    assert harness.loader.entries()[0].state == 'enabled, failed: RuntimeError: broken plugin'
    assert harness.store.plugins()[0].id == 'demo_plugin'
    entry = harness.store.plugins_dir / '_git' / 'demo_plugin' / '__init__.py'
    entry.write_text(PLUGIN)
    await harness.loader.command(['enable', 'demo_plugin'])
    assert await harness.commands.execute_async('/git_hello') == 'Hello from Git'
    await harness.loader.close('exit')
