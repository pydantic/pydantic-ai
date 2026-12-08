"""`workspace.untrusted_paths`: code the folder's owner did not write has no authority, even in a trusted folder."""

import io
import sys
from pathlib import Path

import pytest
from rich.console import Console

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import Authority
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.session import untrusted_paths_authority
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.workspace_trust import trust_scope

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='Pax binds a `LocalWorkspace`, not on Windows')

PATHS = (
    'AGENTS.md',
    'src/AGENTS.md',
    'vendor/x/AGENTS.md',
    'node_modules/pkg/SKILL.md',
    'libs/sub/AGENTS.md',
    'extra/AGENTS.md',
    'missing/AGENTS.md',
)


class AuthorityProbe(AbstractCapability[None]):
    """Records the authority each run's workspace gives some files."""

    def __init__(self) -> None:
        self.seen: dict[str, Authority] = {}

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.seen = {path: await ctx.workspace.authority_of(path) for path in PATHS}


def _shell(tmp_path: Path, probe: AuthorityProbe, *, trusted: bool) -> SessionRuntime[None, str]:
    folder = tmp_path / 'repo'
    folder.mkdir()
    (folder / '.gitmodules').write_text('[submodule "sub"]\n\tpath = libs/sub\n\turl = https://example.com/sub.git\n')
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(trust_scope(folder).key, trusted=trusted)
    return create_shell(
        Agent(TestModel(call_tools=[]), deps_type=type(None), output_type=str),
        deps=None,
        plugins=(probe,),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=folder,
    )


async def test_a_trusted_folder_lowers_vendored_code_submodules_and_your_entries(tmp_path: Path) -> None:
    probe = AuthorityProbe()
    shell = _shell(tmp_path, probe, trusted=True)
    try:
        await shell.session.prompt('one')
        assert probe.seen == {
            'AGENTS.md': 'operator',
            'src/AGENTS.md': 'operator',
            'vendor/x/AGENTS.md': 'none',
            'node_modules/pkg/SKILL.md': 'none',
            'libs/sub/AGENTS.md': 'none',
            'extra/AGENTS.md': 'operator',
            'missing/AGENTS.md': 'operator',
        }
        await shell.commands.execute_async('/set workspace.untrusted_paths \'["extra", "missing"]\'')
        await shell.session.prompt('two')
        assert probe.seen['extra/AGENTS.md'] == probe.seen['missing/AGENTS.md'] == 'none'
        assert probe.seen['vendor/x/AGENTS.md'] == 'none', 'your entries add to the defaults'
        assert probe.seen['AGENTS.md'] == 'operator'
    finally:
        await shell.close('exit')


async def test_an_untrusted_folder_has_no_authority_anywhere(tmp_path: Path) -> None:
    probe = AuthorityProbe()
    shell = _shell(tmp_path, probe, trusted=False)
    try:
        await shell.session.prompt('one')
        assert set(probe.seen.values()) == {'none'}
    finally:
        await shell.close('exit')


def test_untrusted_paths_authority(tmp_path: Path) -> None:
    outside = tmp_path / 'outside'
    outside.mkdir()
    folder = tmp_path / 'repo'
    folder.mkdir()
    # A link out of the folder, whether a submodule or a default, is not brought into the workspace.
    (folder / 'vendor').symlink_to(outside)
    (folder / 'linked').symlink_to(outside)
    (folder / '.gitmodules').write_text(
        '[submodule "a"]\n\tpath = "linked"\n[submodule "b"]\n\tpath = real\n[submodule "c"]\n\turl = x\n'
    )

    paths = untrusted_paths_authority(['/abs/shared', '~/code'], working_dir=folder)
    assert paths is not None
    assert set(paths.values()) == {'none'}
    assert {'real', 'node_modules', '/abs/shared', str(Path('~/code').expanduser())} <= paths.keys()
    assert not {'vendor', 'linked'} & paths.keys()
    assert untrusted_paths_authority([], working_dir=folder, authority='none') is None

    # An unreadable or malformed `.gitmodules`, or other sections in it, add no submodules.
    (folder / '.gitmodules').write_text('[core]\n\tpath = other\n')
    assert 'other' not in (untrusted_paths_authority([], working_dir=folder) or {})
    (folder / '.gitmodules').write_text('not a config')
    assert 'real' not in (untrusted_paths_authority([], working_dir=folder) or {})
    (folder / '.gitmodules').unlink()
    assert 'real' not in (untrusted_paths_authority([], working_dir=folder) or {})
