"""`/update`: release lookup, install commands, the footer notice, and the shell exit after an install."""

import argparse
import atexit
import json
import os
import re
import shlex
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import partial
from importlib import metadata
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from io import StringIO
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock, Mock

import anyio
import httpx
import pytest
from packaging.requirements import Requirement
from rich.console import Console
from termflow.tui import MenuItem
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent, _display as display, _version_check as version_check
from pydantic_ai._version_check import VERSION_CHECK_URL
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import app, chat, cli, paths
from pydantic_ai_pax.cli import cli as cli_module, self_update
from pydantic_ai_pax.cli.cli import relaunch_argv
from pydantic_ai_pax.cli.self_update import (
    BLEEDING_URL,
    CHECK_MAX_AGE,
    PACKAGES,
    PYPI_URL,
    Installed,
    Output,
    Relaunch,
    Update,
    UpdateCheck,
    Updates,
    WebHandoff,
    _in_thread,  # pyright: ignore[reportPrivateUsage]
    _run_uv,  # pyright: ignore[reportPrivateUsage]
    after_exit_script,
    bleeding_url,
    checked_latest,
    find_update,
    find_uv,
    install_after_exit,
    installed,
    latest,
    powershell,
    required_extras,
    running,
    tool_build,
    tool_executable,
)
from pydantic_ai_pax.commands import set_completions
from pydantic_ai_pax.config import Settings, UpdateChannel
from pydantic_ai_pax.config.builtins import MINIMAL_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import InstallProgress
from pydantic_ai_pax.plugins.menus import CloseMenu
from pydantic_ai_pax.runtime import session_runtime
from pydantic_ai_pax.ui.menus import dialogs, update_menu as update_menu_module
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu
from pydantic_ai_pax.ui.menus.set_menu import SettingsSource
from pydantic_ai_pax.ui.menus.update_menu import ABOUT_MAX_AGE, VERSION, AboutSource, update_menu
from pydantic_ai_pax.ui.rendering.welcome import print_welcome
from tests.pax.dialog_script import Back, Confirm, ScriptedDialogs
from tests.pax.menu_script import Script, make_context, pick
from tests.pax.test_app_edges import inputs
from tests.pax.test_plugin_flag import PROBE

SHA = '4bd401a5539aa96b9b67753092fd7f8b90e4dc8a'
NEWER = '9e08a34ee0000000000000000000000000000000'
TOOL = Installed(version='0.52.1.dev54+4bd401a55', commit=SHA, tool=True)


def test_channel_setting(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    assert context.settings.update_channel == 'stable'
    assert set_completions(['updates.channel', '']) == ('stable', 'main')
    row = next(row for row in FieldMenu(SettingsSource(context)).rows if row.key == 'updates.channel')
    assert row.choices == ('stable', 'main')
    assert context.set_setting(['updates.channel', 'main']) == 'Saved updates.channel. Applied.'
    assert SettingsStore(context.store.path).load().update_channel == 'main'
    # Saved under its former name, which older builds still read.
    assert context.store.overrides()['updates.channel'] == 'bleeding'
    context.set_setting(['updates.channel', 'stable'])
    assert context.set_setting(['updates.channel', 'bleeding']) == 'Saved updates.channel. Applied.'
    assert context.settings.update_channel == 'main'
    assert SettingsStore(context.store.path).load().update_channel == 'main'
    with pytest.raises(ValueError, match='stable'):
        context.set_setting(['updates.channel', 'nightly'])
    assert SettingsStore(context.store.path).load().update_channel == 'main'


class _Distribution:
    def __init__(self, direct_url: str | None) -> None:
        self.version = '0.52.0'
        self._direct_url = direct_url

    def read_text(self, filename: str) -> str | None:
        assert filename == 'direct_url.json'
        return self._direct_url


@pytest.mark.parametrize(
    ('direct_url', 'commit'),
    [
        (None, None),
        ('{"url":"file:///src","dir_info":{"editable":true}}', None),
        (
            json.dumps(
                {'url': 'https://github.com/pydantic/pydantic-ai', 'vcs_info': {'vcs': 'git', 'commit_id': SHA}}
            ),
            SHA,
        ),
        (
            json.dumps(
                {
                    'url': f'https://github.com/pydantic/pydantic-ai/archive/{SHA}.tar.gz',
                    'archive_info': {},
                    'subdirectory': 'src/pydantic_ai_pax',
                }
            ),
            SHA,
        ),
        (json.dumps({'url': f'{BLEEDING_URL}/pydantic_ai_pax-{SHA}.tar.gz', 'archive_info': {}}), SHA),
        ('{"url":"https://example.com/archive/x.tar.gz","archive_info":{}}', None),
    ],
)
def test_installed_reads_metadata_and_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, direct_url: str | None, commit: str | None
) -> None:
    def distribution(name: str) -> _Distribution:
        assert name == 'pydantic-ai-pax'
        return _Distribution(direct_url)

    monkeypatch.setattr(self_update.metadata, 'distribution', distribution)
    monkeypatch.setattr(sys, 'prefix', str(tmp_path))
    assert installed() == Installed(version='0.52.0', commit=commit, tool=False)
    (tmp_path / 'uv-receipt.toml').write_text('[tool]\n')
    assert installed().tool


@pytest.fixture(autouse=True)
def version_check_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The version check's shared cache file, in a fresh cache directory where no banner has announced the check yet.

    The background check honors the version check's opt-outs; tests opt out explicitly, not via the shell.
    """
    monkeypatch.delenv('PYDANTIC_AI_NO_VERSION_CHECK', raising=False)
    monkeypatch.delenv('DO_NOT_TRACK', raising=False)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'cache'))
    # A fresh process, which hasn't shown the announcement.
    monkeypatch.setattr(version_check, '_announced_here', threading.Event())
    return tmp_path / 'cache' / 'pydantic-ai' / 'version-check.json'


@pytest.fixture
def announced(version_check_cache: Path) -> Path:
    """A banner has announced the version check, so the next lookup may make it."""
    version_check_cache.parent.mkdir(parents=True)
    version_check_cache.write_text(json.dumps({'checked_at': None, 'latest': {}}), encoding='utf-8')
    return version_check_cache


@pytest.mark.parametrize(
    ('environment', 'receipt', 'extras'),
    [
        pytest.param(
            'pydantic-ai-pax',
            '[tool]\nrequirements = [{ name = "pydantic-ai-pax", extras = ["groq", "e2b"] }, '
            '{ name = "pydantic-ai-harness", extras = ["exa"] }]\n',
            ('e2b', 'groq'),
            id='extras',
        ),
        pytest.param(
            'pydantic-clai2',
            '[tool]\nrequirements = [{ name = "pydantic-clai2", extras = ["modal"] }]\n',
            ('modal',),
            id='legacy',
        ),
        pytest.param('pydantic-ai-pax', '[tool]\nrequirements = [{ name = "pydantic-ai-pax" }]\n', (), id='none'),
        pytest.param('pydantic-ai-pax', '[tool\n', (), id='unreadable'),
        pytest.param('pydantic-ai-pax', '[tool]\nrequirements = "pydantic-ai-pax"\n', (), id='unexpected'),
        pytest.param('pydantic-ai-pax', None, (), id='no-receipt'),
    ],
)
def test_installed_reads_extras_from_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, environment: str, receipt: str | None, extras: tuple[str, ...]
) -> None:
    """The receipt records the requirement `uv tool install` was given, with its extras, which `/update` keeps."""
    prefix = tmp_path / environment
    prefix.mkdir()
    if receipt is not None:
        (prefix / 'uv-receipt.toml').write_text(receipt, encoding='utf-8')
    monkeypatch.setattr(sys, 'prefix', str(prefix))
    assert installed().extras == extras
    assert find_update('stable', installed(), '99.0.0') == Update(channel='stable', target='99.0.0', extras=extras)


def test_install_commands_keep_extras(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An install with extras is reinstalled with them, and on `main` the overrides keep what they require."""
    assert Update(channel='stable', target='0.53.0', extras=('e2b', 'groq')).command(uv='uv', overrides=None) == [
        'uv',
        'tool',
        'install',
        '--force',
        '--compile-bytecode',
        'pydantic-ai-pax[e2b,groq]==0.53.0',
    ]
    monkeypatch.delenv('CLAI_BLEEDING_URL', raising=False)
    release = 'https://github.com/pydantic/pydantic-ai/releases/download/clai2-bleeding'
    update = Update(channel='main', target=NEWER, extras=('e2b', 'groq', 'local'))
    overrides = tmp_path / 'overrides.txt'
    assert update.command(uv='uv', overrides=overrides)[-1] == 'pydantic-ai-pax[e2b,groq,local]'
    # An override replaces every requirement on its package, extras included, so each names what the extras need.
    assert update.overrides() == (
        f'pydantic-ai-pax[e2b,groq,local] @ {release}/pydantic_ai_pax-{NEWER}.tar.gz\n'
        f'pydantic-clai2 @ {release}/pydantic_clai2-{NEWER}.tar.gz\n'
        f'pydantic-ai-harness[boxlite,coder,e2b,skills,smol] @ {release}/pydantic_ai_harness-{NEWER}.tar.gz\n'
        f'pydantic-ai-slim[anthropic,google,groq,mcp,openai] @ {release}/pydantic_ai_slim-{NEWER}.tar.gz\n'
        f'pydantic-graph @ {release}/pydantic_graph-{NEWER}.tar.gz\n'
    )


def test_overrides_skip_packages_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Outside its own environment the `pydantic-clai2` shim is not installed, so its requirements add nothing."""
    requires = metadata.requires

    def installed_only(name: str) -> list[str] | None:
        if name == 'pydantic-clai2':
            raise metadata.PackageNotFoundError(name)
        return requires(name)

    monkeypatch.setattr(self_update.metadata, 'requires', installed_only)
    assert required_extras({'pydantic-ai-pax': {'groq'}})['pydantic-ai-slim'] == {
        'anthropic',
        'google',
        'groq',
        'mcp',
        'openai',
    }


def test_labels() -> None:
    assert TOOL.label == '4bd401a55'
    assert Installed(version='0.52.0').label == '0.52.0'
    assert Update(channel='main', target=SHA).label == '4bd401a55'
    assert Update(channel='stable', target='0.53.0').label == '0.53.0'


def test_latest_reads_pypi_and_the_bleeding_release(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if str(request.url) == PYPI_URL:
            return httpx.Response(200, json={'info': {'version': '0.53.0', 'summary': 'ignored'}})
        return httpx.Response(200, json={'commit': NEWER})

    transport = httpx.MockTransport(respond)
    monkeypatch.delenv('CLAI_BLEEDING_URL', raising=False)
    assert latest('stable', transport=transport) == '0.53.0'
    assert latest('main', transport=transport) == NEWER
    monkeypatch.setenv('CLAI_BLEEDING_URL', 'http://localhost:8000/')
    assert latest('main', transport=transport) == NEWER
    # A release download, not a GitHub API request.
    assert seen == [
        PYPI_URL,
        'https://github.com/pydantic/pydantic-ai/releases/download/clai2-bleeding/clai2-bleeding.json',
        'http://localhost:8000/clai2-bleeding.json',
    ]


def _registry(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            'pypi': {
                'pydantic-ai-pax': {'latest': '1.0.0'},
                'pydantic-ai-slim': {'latest': '99.0.0'},
                'pydantic-ai-harness': {'latest': '98.0.0'},
                'other': {'x': 1},
            }
        },
    )


def test_checked_latest_asks_the_version_check_once_a_day(announced: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: the endpoint's answer is pinned to show what Pax reads and what it keeps for the banner."""
    monkeypatch.setattr(display, 'known_coding_agent', lambda: 'codex')
    # The installer depends on how the test environment was installed, and would sit between Pax and the agent.
    monkeypatch.setattr(version_check, '_installer', lambda: None)
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _registry(request)

    transport = httpx.MockTransport(respond)
    assert checked_latest(transport=transport) == '1.0.0'
    [request] = seen
    assert str(request.url) == VERSION_CHECK_URL
    pax = f'pydantic-ai-pax/{running().version}'
    assert request.headers['user-agent'].startswith('pydantic-ai/')
    # Pax itself makes this request, even when launched from Codex.
    assert request.headers['user-agent'].split()[-2:] == [pax, 'agent/pax']
    assert 'agent/codex' not in request.headers['user-agent']
    # The banner reads what Pax found, and counts Pax's request as the day's check.
    cache = json.loads(announced.read_text(encoding='utf-8'))
    assert cache['latest'] == {'pydantic-ai': '99.0.0', 'pydantic-ai-harness': '98.0.0'}
    assert version_check.start_version_check(version_check.read_cache()) is None

    # Every other lookup that day asks PyPI.
    assert checked_latest(transport=transport) is None
    assert len(seen) == 1


def test_checked_latest_never_asks_before_the_check_is_announced(version_check_cache: Path) -> None:
    """Not a VCR test: what's pinned is that no request is made, before and after a banner checked today."""
    transport = httpx.MockTransport(lambda request: pytest.fail(f'asked {request.url}'))
    assert checked_latest(transport=transport) is None
    assert not version_check_cache.exists()
    # Nor after a banner made the day's check.
    version_check_cache.parent.mkdir(parents=True)
    version_check_cache.write_text(json.dumps({'checked_at': time.time(), 'latest': {}}), encoding='utf-8')
    assert checked_latest(transport=transport) is None


@pytest.mark.parametrize(
    'endpoint',
    [
        pytest.param(httpx.Response(503), id='unavailable'),
        pytest.param(httpx.Response(200, json={'pypi': {'pydantic-ai-slim': {'latest': '2.70.0'}}}), id='no-pax'),
        pytest.param(httpx.Response(200, json={'pypi': {'pydantic-ai-pax': {'latest': '1.0\x1b[31m'}}}), id='unsafe'),
        pytest.param(httpx.Response(200, json={'pypi': {'pydantic-ai-pax': {'latest': '1.0.0b2'}}}), id='pre-release'),
        pytest.param(httpx.Response(200, text='not json'), id='not-json'),
    ],
)
@pytest.mark.usefixtures('announced')
def test_checked_latest_falls_back_to_pypi(endpoint: httpx.Response) -> None:
    """Not a VCR test: the live endpoint can't be made to fail, omit Pax, or send terminal escapes on demand."""
    assert checked_latest(transport=httpx.MockTransport(lambda request: endpoint)) is None


@pytest.mark.parametrize(
    ('checked', 'hint'),
    [('0.60.0', '0.60.0'), ('0.50.0', '0.53.0'), (None, '0.53.0')],
    ids=['newer', 'lagging', 'unchecked'],
)
async def test_only_the_status_row_uses_the_version_check(checked: str | None, hint: str) -> None:
    """The endpoint can lag PyPI just after a release, so `/update` always installs PyPI's newest.

    Not a VCR test: `checked` and `fetch` are injected to assert which lookup the status row and `/update` each
    use; no request is made.
    """
    current = Installed(version='0.50.0', tool=True)
    updates, _ = _updates(['stable'], current=current, fetch=lambda _: '0.53.0', uv=None)
    updates.checked = lambda: checked
    assert updates.segment() == f'update {hint}: /update'
    # A source checkout's About Pax lookup never asks the version check.
    source, _ = _updates(['stable'], current=Installed(version='0.50.0'), fetch=lambda _: '0.53.0')
    source.checked = lambda: pytest.fail('a source checkout asked the version check')
    assert source.check() is not None
    updates.checked = lambda: pytest.fail('`/update` asked the version check')
    assert 'pydantic-ai-pax==0.53.0' in await updates.command([])


def test_bleeding_url() -> None:
    assert bleeding_url(environ={}) == BLEEDING_URL
    assert bleeding_url(environ={'PAX_BLEEDING_URL': '', 'CLAI_BLEEDING_URL': ''}) == BLEEDING_URL
    fork = 'https://github.com/me/pydantic-ai/releases/download/clai2-bleeding'
    pax_fork = 'https://github.com/me/pydantic-ai/releases/download/pax-bleeding'
    assert bleeding_url(environ={'CLAI_BLEEDING_URL': f'{fork}/'}) == fork
    assert bleeding_url(environ={'PAX_BLEEDING_URL': '', 'CLAI_BLEEDING_URL': f'{fork}/'}) == fork
    assert bleeding_url(environ={'PAX_BLEEDING_URL': f'{pax_fork}/', 'CLAI_BLEEDING_URL': f'{fork}/'}) == pax_fork


def test_latest_reports_failures() -> None:
    with pytest.raises(ValueError, match='commit'):
        latest('main', transport=httpx.MockTransport(lambda request: httpx.Response(200, json={'commit': 'main'})))
    with pytest.raises(httpx.HTTPStatusError):
        latest('main', transport=httpx.MockTransport(lambda request: httpx.Response(404)))
    with pytest.raises(httpx.HTTPStatusError):
        latest('stable', transport=httpx.MockTransport(lambda request: httpx.Response(403)))


def test_find_update() -> None:
    release = Installed(version='0.52.0')
    assert find_update('stable', release, '0.52.0') is None
    assert find_update('stable', release, '0.53.0') == Update(channel='stable', target='0.53.0')
    # A `main` install switching back to stable is offered the release, even at the same base version.
    assert find_update('stable', Installed(version='0.52.0', commit=SHA), '0.52.0') is not None
    assert find_update('main', TOOL, SHA) is None
    assert find_update('main', release, SHA) == Update(channel='main', target=SHA)


def test_install_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stable = Update(channel='stable', target='0.53.0')
    # Compiling bytecode at install time spares the restart after `/update` from compiling it on import.
    assert stable.command(uv='uv', overrides=None) == [
        'uv',
        'tool',
        'install',
        '--force',
        '--compile-bytecode',
        'pydantic-ai-pax==0.53.0',
    ]
    monkeypatch.delenv('CLAI_BLEEDING_URL', raising=False)
    release = 'https://github.com/pydantic/pydantic-ai/releases/download/clai2-bleeding'
    update = Update(channel='main', target=NEWER)
    overrides = tmp_path / 'overrides.txt'
    assert update.command(uv='/bin/uv', overrides=overrides) == [
        '/bin/uv',
        'tool',
        'install',
        '--force',
        '--compile-bytecode',
        '--overrides',
        str(overrides),
        'pydantic-ai-pax',
    ]
    assert update.overrides() == (
        f'pydantic-ai-pax @ {release}/pydantic_ai_pax-{NEWER}.tar.gz\n'
        f'pydantic-clai2 @ {release}/pydantic_clai2-{NEWER}.tar.gz\n'
        f'pydantic-ai-harness[coder,skills] @ {release}/pydantic_ai_harness-{NEWER}.tar.gz\n'
        f'pydantic-ai-slim[anthropic,google,mcp,openai] @ {release}/pydantic_ai_slim-{NEWER}.tar.gz\n'
        f'pydantic-graph @ {release}/pydantic_graph-{NEWER}.tar.gz\n'
    )
    monkeypatch.setenv('CLAI_BLEEDING_URL', 'http://localhost:8000')
    assert (
        update.requirement('pydantic-graph') == f'pydantic-graph @ http://localhost:8000/pydantic_graph-{NEWER}.tar.gz'
    )


def test_build_script_builds_every_package() -> None:
    script = Path(__file__).parents[2] / 'src' / 'pydantic_ai_pax' / 'scripts' / 'build_bleeding.sh'
    [line] = [line for line in script.read_text(encoding='utf-8').splitlines() if line.startswith('for package in ')]
    assert line.removeprefix('for package in ').removesuffix('; do').split() == [
        requirement.partition('[')[0] for requirement in PACKAGES
    ]


def test_archive_overrides_preserve_declared_extras() -> None:
    overrides = {
        requirement.name: requirement.extras
        for requirement in map(Requirement, Update(channel='main', target=NEWER).overrides().splitlines())
    }
    # Graph is a transitive dependency, so read each overridden package's requirements.
    # The `pydantic-clai2` shim, which only pins `pydantic-ai-pax`, is not installed in every test cell.
    del overrides['pydantic-clai2']
    declared_extras: dict[str, set[str]] = {}
    for name in overrides:
        for requirement in map(Requirement, metadata.requires(name) or []):
            if requirement.name in overrides and (requirement.marker is None or requirement.marker.evaluate()):
                declared_extras.setdefault(requirement.name, set()).update(requirement.extras)
    assert declared_extras == {name: extras for name, extras in overrides.items() if name != 'pydantic-ai-pax'}


def test_skills_dependency_survives_overrides_from_older_builds() -> None:
    """An older build's `/update` overrides the harness without its `skills` extra, so Pax requires PyYAML itself."""

    def pyyaml(name: str) -> list[Requirement]:
        return [
            requirement
            for requirement in map(Requirement, metadata.requires(name) or [])
            if requirement.name == 'pyyaml'
        ]

    [direct] = pyyaml('pydantic-ai-pax')
    assert direct.marker is None
    skills = [
        requirement.specifier
        for requirement in pyyaml('pydantic-ai-harness')
        if requirement.marker and requirement.marker.evaluate({'extra': 'skills'})
    ]
    assert skills == [direct.specifier]


def _updates(
    channel: list[UpdateChannel],
    *,
    current: Installed = TOOL,
    fetch: Callable[[UpdateChannel], str] = lambda channel: NEWER if channel == 'main' else '0.53.0',
    codes: list[int] | None = None,
    uv: str | None = '/bin/uv',
    executable: str | None = '/tools/pax',
    lines: Sequence[str] = (),
) -> tuple[Updates, list[Sequence[str]]]:
    ran: list[Sequence[str]] = []

    async def run(command: Sequence[str], output: Output | None) -> int:
        ran.append(command)
        for line in lines:
            assert output is not None, 'uv prints to the terminal while nobody listens'
            await output(line)
        if '--overrides' in command:
            # The overrides file exists while uv runs and preserves the packages' required extras.
            overrides = Path(command[command.index('--overrides') + 1])
            text = await anyio.to_thread.run_sync(partial(overrides.read_text, encoding='utf-8'))
            assert 'pydantic-ai-harness[coder,skills] @ ' in text
            assert 'pydantic-ai-slim[anthropic,google,mcp,openai] @ ' in text
        return (codes or [0]).pop(0)

    async def locate(uv: str) -> str | None:
        assert uv == '/bin/uv'
        return executable

    updates = Updates(
        channel=lambda: channel[0],
        current=current,
        fetch=fetch,
        spawn=lambda work: work(),
        run=run,
        find_uv=lambda: uv,
        windows=False,
        hand_off=lambda script: pytest.fail('only Windows hands the install off'),
        locate=locate,
        others=AsyncMock(return_value=[]),
        on_disk=lambda: current,
        tool=AsyncMock(return_value=None),
    )
    return updates, ran


def test_segment_checks_once_per_channel() -> None:
    fetched: list[UpdateChannel] = []

    def fetch(channel: UpdateChannel) -> str:
        fetched.append(channel)
        return NEWER if channel == 'main' else '0.52.1.dev54+4bd401a55'

    channel: list[UpdateChannel] = ['main']
    updates, _ = _updates(channel, current=TOOL, fetch=fetch)
    assert updates.segment() == 'update 9e08a34ee: /update'
    assert updates.segment() == 'update 9e08a34ee: /update'
    channel[0] = 'stable'
    assert updates.segment() == 'update 0.52.1.dev54+4bd401a55: /update'
    assert fetched == ['main', 'stable']


def test_segment_is_quiet_offline_and_outside_uv_tool() -> None:
    def offline(channel: UpdateChannel) -> str:
        raise httpx.ConnectError('offline')

    updates, _ = _updates(['main'], fetch=offline)
    assert updates.segment() == ''
    source, _ = _updates(['main'], current=Installed(version='0.52.0'), fetch=offline)
    assert source.segment() == ''


@pytest.mark.parametrize('variable', ['PYDANTIC_AI_NO_VERSION_CHECK', 'DO_NOT_TRACK'])
def test_segment_never_checks_when_the_version_check_is_off(monkeypatch: pytest.MonkeyPatch, variable: str) -> None:
    """Not a VCR test: the opt-out is set in the environment, and the point is that no lookup is made at all."""
    fetched: list[UpdateChannel] = []

    def fetch(channel: UpdateChannel) -> str:
        fetched.append(channel)
        return NEWER

    monkeypatch.setenv(variable, '1')
    updates, _ = _updates(['stable'], current=TOOL, fetch=fetch)
    assert updates.segment() == ''
    assert fetched == []
    # Asking for it, as the About Pax menu does, still looks.
    assert updates.check() is not None
    assert fetched == ['stable']


def test_segment_ignores_a_result_for_another_channel() -> None:
    pending: list[Callable[[], None]] = []
    channel: list[UpdateChannel] = ['main']
    updates = Updates(channel=lambda: channel[0], current=TOOL, fetch=lambda channel: NEWER, spawn=pending.append)
    assert updates.segment() == ''
    channel[0] = 'stable'
    assert updates.segment() == ''
    pending[0]()  # The `main` check lands after the switch to stable.
    assert updates.segment() == ''


async def test_command_installs_and_restarts() -> None:
    updates, ran = _updates(['main'])
    assert await updates.command([]) == 'Updated Pax to 9e08a34ee (main). Restarting...'
    assert updates.restart_required
    assert updates.relaunch == '/tools/pax'
    [command] = ran
    overrides = Path(command[command.index('--overrides') + 1])
    assert command == Update(channel='main', target=NEWER).command(uv='/bin/uv', overrides=overrides)
    assert not overrides.exists()


async def test_command_reports_current_failure_and_manual_installs() -> None:
    current, ran = _updates(['main'], fetch=lambda channel: SHA)
    assert await current.command([]) == 'Pax 4bd401a55 is the newest on the main channel.'
    failed, _ = _updates(['stable'], codes=[2])
    assert await failed.command([]) == 'uv exited with status 2; see its output above.'
    assert not failed.restart_required
    no_uv, _ = _updates(['stable'], uv=None)
    assert (await no_uv.command([])).endswith(
        'To update by hand, run:\nuv tool install --force --compile-bytecode pydantic-ai-pax==0.53.0'
    )
    # A source checkout installs too, as a `uv tool` Pax.
    source, installs = _updates(['main'], current=Installed(version='0.52.0'))
    assert await source.command([]) == 'Updated Pax to 9e08a34ee (main). Restarting...'
    assert len(installs) == 1
    lost, _ = _updates(['stable'], executable=None)
    assert await lost.command([]) == 'Updated Pax to 0.53.0 (stable). Exiting; start pax again to use it.'
    assert lost.restart_required
    assert lost.relaunch is None
    manual, _ = _updates(['main'], uv=None)
    printed = (await manual.command([])).splitlines()[-1]
    assert printed.startswith('uv tool install --force --compile-bytecode --overrides ')
    assert printed.endswith(' pydantic-ai-pax')
    # The printed command still needs its overrides file.
    argv = shlex.split(printed)
    overrides = Path(argv[argv.index('--overrides') + 1])
    assert 'pydantic-graph @ ' in overrides.read_text(encoding='utf-8')
    overrides.unlink()
    assert ran == []
    assert (current.failed, failed.failed, no_uv.failed, manual.failed, lost.failed) == (False, True, True, True, False)
    assert await current.command(['now']) == 'Pax 4bd401a55 is the newest on the main channel.'
    with pytest.raises(ValueError, match='Usage: /update opens the update menu; /update now installs'):
        await current.command(['later'])


@pytest.mark.subprocess(
    reason='runs Python one-liners in place of `uv` to check its exit status and lines are returned'
)
async def test_run_uv_returns_the_exit_status(
    capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert await _run_uv([sys.executable, '-c', 'raise SystemExit(3)']) == 3
    lines: list[str] = []

    async def output(line: str) -> None:
        lines.append(line)

    script = "import sys; print('Resolved'); sys.stderr.write('Prepared\\r\\nfailed'); raise SystemExit(2)"
    assert await _run_uv([sys.executable, '-u', '-c', script], output) == 2
    assert lines == ['Resolved', 'Prepared', 'failed']
    assert capfd.readouterr().err == 'Resolved\nPrepared\nfailed\n', 'the terminal still shows them'
    # While the shell relays standard error, the lines go straight to the terminal, before the editor is back.
    source, terminal = os.pipe()
    monkeypatch.setattr(self_update, 'terminal_stderr', lambda: terminal)
    assert await _run_uv([sys.executable, '-c', "print('Installed')"], output) == 0
    os.close(terminal)
    with os.fdopen(source) as relayed:
        assert relayed.read() == 'Installed\n'
    assert lines[-1] == 'Installed'


async def test_command_reports_its_progress() -> None:
    """While a plugin listens, it hears the install start, each line uv prints, and how the install ended."""
    heard: list[InstallProgress] = []

    async def report(event: InstallProgress) -> None:
        heard.append(event)

    restarted, _ = _updates(['stable'], lines=['Resolved 3 packages', 'Installed 3 packages'])
    restarted.report = lambda: report
    restarted.capture = lambda: True
    served = WebHandoff(port=4321, token=WEB_TOKEN)
    restarted.serving = lambda: served
    assert await restarted.command([]) == 'Updated Pax to 0.53.0 (stable). Restarting...'
    assert restarted.web == served, 'the new build serves the page again'
    assert heard == [
        InstallProgress(stage='installing', target='0.53.0'),
        InstallProgress(stage='output', target='0.53.0', text='Resolved 3 packages'),
        InstallProgress(stage='output', target='0.53.0', text='Installed 3 packages'),
        InstallProgress(stage='restarting', target='0.53.0'),
    ]
    heard.clear()
    # Without a page to show them, uv's lines stay on the terminal, where uv draws its progress itself.
    quiet, _ = _updates(['stable'])
    quiet.report = lambda: report
    await quiet.command([])
    assert [event.stage for event in heard] == ['installing', 'restarting']
    heard.clear()
    lost, _ = _updates(['stable'], executable=None)
    failed, _ = _updates(['stable'], codes=[1])
    vanished, _ = _updates(['main'])

    async def missing(command: Sequence[str], output: Output | None) -> int:
        raise OSError('uv vanished')

    vanished.run = missing
    for updates in (lost, failed, vanished):
        updates.report = lambda: report
        updates.serving = lambda: served
    await lost.command([])
    await failed.command([])
    with pytest.raises(OSError):
        await vanished.command([])
    assert (lost.web, failed.web) == (None, None), 'nothing restarts to serve it'
    assert [event.stage for event in heard] == [
        'installing',
        'installed',
        'installing',
        'failed',
        'installing',
        'failed',
    ]


async def test_failed_install_removes_the_overrides_file() -> None:
    seen: list[Path] = []

    async def run(command: Sequence[str], output: Output | None) -> int:
        seen.append(Path(command[command.index('--overrides') + 1]))
        raise OSError('uv vanished')

    updates, _ = _updates(['main'])
    updates.run = run
    with pytest.raises(OSError):
        await updates.command([])
    assert not seen[0].exists()


async def test_command_refuses_while_other_processes_run_from_the_install(tmp_path: Path) -> None:
    """Replacing the `uv tool` environment breaks other `pax` processes running from it (#13398)."""
    import fcntl

    uv = tmp_path / 'uv'
    uv.write_text(f'#!/bin/sh\n[ "$*" = "tool dir" ] && echo {tmp_path}\n')
    uv.chmod(0o755)
    environment = tmp_path / 'pydantic-ai-pax'
    environment.mkdir()
    (environment / 'uv-receipt.toml').write_text('')
    held = await anyio.to_thread.run_sync(self_update.hold_environment, environment)
    assert held is not None, 'this process holds its own file, which never refuses its own update'
    running = environment / self_update.RUNNING
    (running / '1.lock').mkdir()  # Unreadable as a file, like one another check removed meanwhile.
    (running / '4242-0a1b2c3d.lock').write_text('')  # Left by a process that crashed: nobody holds it.

    def updates() -> tuple[Updates, list[Sequence[str]]]:
        updates, ran = _updates(['main'], uv=str(uv))
        updates.others = self_update.sibling_processes
        updates.locate = AsyncMock(return_value=None)
        return updates, ran

    # The last is a process in another PID namespace, such as a container, with this process's PID.
    names = ['4343-0-a.lock', '4545-0-b.lock', f'{os.getpid()}-1-c.lock']
    with (
        (running / names[0]).open('wb') as one,
        (running / names[1]).open('wb') as two,
        (running / names[2]).open('wb') as three,
    ):
        for sibling in (one, two, three):
            fcntl.flock(sibling, fcntl.LOCK_EX)
        refused, ran = updates()
        pids = ', '.join(sorted(['4343', '4545', str(os.getpid())]))
        assert await refused.command([]) == (
            'Not updating to 9e08a34ee: other pax processes run from the install it would replace, '
            f'and would break (PID {pids}). Quit them, then update again.'
        )
        assert ran == [], 'nothing is installed under a running sibling'
        assert (refused.failed, refused.restart_required) == (True, False)
        assert not (running / '4242-0a1b2c3d.lock').exists(), 'the check removes files nobody holds'
    # Once the siblings have exited, the kernel has released their locks and the install goes ahead.
    updated, ran = updates()
    assert await updated.command([]) == 'Updated Pax to 9e08a34ee (main). Exiting; start pax again to use it.'
    assert len(ran) == 1
    assert sorted(path.name for path in running.iterdir()) == ['1.lock', Path(held.name).with_suffix('.lock').name]
    held.close()
    # uv cannot say where its tools live: nothing to check.
    uv.write_text('#!/bin/sh\nexit 2\n')
    assert await self_update.sibling_processes(str(uv)) == []


async def test_command_refuses_once_another_process_replaced_the_install() -> None:
    """A Pax another process updated under it runs code the files no longer match: an update would import the new
    files' modules into the old build, so it says to restart instead of failing on an import halfway.
    """
    newer = Installed(version='0.53.0', tool=True)
    replaced, ran = _updates(['main'], fetch=lambda channel: pytest.fail('a replaced install checks nothing'))
    replaced.on_disk = lambda: newer
    refusal = (
        'Not updating: another process installed Pax 0.53.0 in place of the 4bd401a55 this one runs, '
        'so this one cannot update or restart itself. Quit, then run {} to use it.'
    )
    assert await replaced.command(['now']) == refusal.format('pax')
    replaced.resume = lambda: 'abc123'
    assert await replaced.command([]) == refusal.format('pax --resume abc123')
    assert ran == []
    assert (replaced.failed, replaced.restart_required) == (True, False)
    # A source checkout is not a `uv tool` install that another process's update replaces.
    source, installs = _updates(['main'], current=Installed(version='0.52.0'))
    source.on_disk = lambda: newer
    assert await source.command([]) == 'Updated Pax to 9e08a34ee (main). Restarting...'
    assert len(installs) == 1


async def test_a_later_shell_compares_against_the_build_this_process_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The web UI builds a shell per session: one built after another process replaced the install still gets the
    build in memory as `current`, so its `/update` refuses instead of importing the new files' modules.
    """
    old, new = Installed(version='0.52.0', tool=True), Installed(version='0.53.0', tool=True)
    on_disk = old
    monkeypatch.setattr(self_update, 'installed', lambda: on_disk)
    built: list[Installed] = []

    def build(*, channel: Callable[[], UpdateChannel], current: Installed) -> Updates:
        built.append(current)
        return _updates(['stable'])[0]

    monkeypatch.setattr(session_runtime, 'Updates', build)

    async def shell() -> None:
        inputs(monkeypatch, ['/exit'])
        await chat(
            Agent(TestModel()),
            deps=None,
            settings=Settings(model='test'),
            console=Console(file=StringIO()),
            store=SettingsStore(tmp_path / 'config.db'),
        )

    self_update.running.cache_clear()
    try:
        await shell()
        on_disk = new
        await shell()
    finally:
        self_update.running.cache_clear()
    assert built == [old, old]


def test_hold_environment_only_in_a_writable_uv_tool_environment(tmp_path: Path) -> None:
    assert self_update.hold_environment(tmp_path) is None, 'not a `uv tool` environment'
    (tmp_path / 'uv-receipt.toml').write_text('')
    (tmp_path / self_update.RUNNING).write_text('')
    assert self_update.hold_environment(tmp_path) is None, 'its folder cannot be made'


def test_hold_environment_without_a_lock_leaves_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Where the file system cannot lock, such as some network mounts, Pax still starts."""
    import fcntl

    def no_lock(file: object, operation: int) -> None:
        raise OSError('no locks available')

    monkeypatch.setattr(fcntl, 'flock', no_lock)
    (tmp_path / 'uv-receipt.toml').write_text('')
    assert self_update.hold_environment(tmp_path) is None
    assert list((tmp_path / self_update.RUNNING).iterdir()) == []


def test_find_uv_skips_relative_path_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    planted = tmp_path / 'repo'
    trusted = tmp_path / 'bin'
    for directory in (planted, trusted):
        directory.mkdir()
        for name in ('uv', 'uv.EXE'):
            (directory / name).write_text('')
            (directory / name).chmod(0o755)
    (tmp_path / 'empty').mkdir()
    (tmp_path / 'empty' / 'uv').write_text('')  # Not executable.
    (tmp_path / 'empty' / 'uv').chmod(0o644)
    monkeypatch.chdir(planted)
    path = os.pathsep.join(['', '.', 'repo', str(tmp_path / 'empty'), str(trusted)])
    assert find_uv(environ={'PATH': path}, windows=False) == str(trusted / 'uv')
    windows = {'PATH': path, 'PATHEXT': os.pathsep.join(['.COM', '.EXE'])}
    assert find_uv(environ=windows, windows=True) == str(trusted / 'uv.EXE')
    assert find_uv(environ={'PATH': 'repo'}, windows=False) is None
    assert find_uv(environ={}, windows=False) is None


def test_powershell_quotes_every_part() -> None:
    line = powershell([r'C:\uv\uv.exe', 'tool', "it's"])
    assert line == "& 'C:\\uv\\uv.exe' 'tool' 'it''s'"
    assert powershell(['uv']) == "& 'uv'"


def test_after_exit_script(tmp_path: Path) -> None:
    overrides = tmp_path / "o'verrides.txt"
    script = after_exit_script(['uv', 'tool'], pid=42, overrides=overrides)
    lines = script.splitlines()
    assert lines[0] == 'Wait-Process -Id 42 -ErrorAction SilentlyContinue'
    assert lines[2] == "& 'uv' 'tool'"
    assert f"Remove-Item -LiteralPath '{str(overrides).replace(chr(39), chr(39) * 2)}'" in lines
    assert lines[-1] == "Read-Host 'Press Enter to close'"
    assert 'Remove-Item' not in after_exit_script(['uv'], pid=42, overrides=None)


def test_install_after_exit_starts_windows_powershell() -> None:
    """The script goes in an environment variable, not on the command line, where antivirus flags `-EncodedCommand`."""
    started: list[tuple[Sequence[str], Mapping[str, str]]] = []

    def start(argv: Sequence[str], env: Mapping[str, str]) -> None:
        started.append((argv, env))

    install_after_exit('Write-Host é', environ={'SystemRoot': r'D:\Win'}, start=start)
    [(argv, env)] = started
    assert argv == [
        r'D:\Win\System32\WindowsPowerShell\v1.0\powershell.exe',
        '-NoProfile',
        '-ExecutionPolicy',
        'Bypass',
        '-Command',
        '$s = $env:PAX_UPDATE_SCRIPT; Remove-Item Env:PAX_UPDATE_SCRIPT; & ([ScriptBlock]::Create($s))',
    ]
    assert env == {'SystemRoot': r'D:\Win', 'PAX_UPDATE_SCRIPT': 'Write-Host é'}
    install_after_exit('', environ={}, start=start)
    assert started[1][0][0] == r'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe'


async def test_windows_hands_the_install_off_and_exits() -> None:
    updates, ran = _updates(['main'])
    scripts: list[str] = []
    updates.windows = True
    updates.hand_off = scripts.append
    message = await updates.command([])
    assert message == (
        'Installing Pax 9e08a34ee (main) in a new window once Pax exits. Exiting; start pax again when it finishes.'
    )
    assert updates.restart_required
    assert ran == []
    [script] = scripts
    assert f'Wait-Process -Id {os.getpid()} ' in script
    assert "& '/bin/uv' 'tool' 'install' '--force' '--compile-bytecode' '--overrides' " in script
    # The overrides file outlives Pax; the script removes it after uv reads it.
    overrides = Path(script.split("Remove-Item -LiteralPath '")[1].split("'")[0])
    assert overrides.read_text(encoding='utf-8') == await anyio.to_thread.run_sync(
        Update(channel='main', target=NEWER).overrides
    )
    assert script.splitlines()[2].endswith(" 'pydantic-ai-pax'")
    overrides.unlink()


@pytest.mark.parametrize('channel', ['stable', 'main'])
async def test_windows_manual_command_is_powershell(channel: UpdateChannel) -> None:
    updates, _ = _updates([channel], uv=None)
    updates.windows = True
    printed = (await updates.command([])).splitlines()[-1]
    if channel == 'stable':
        assert printed == "& 'uv' 'tool' 'install' '--force' '--compile-bytecode' 'pydantic-ai-pax==0.53.0'"
    else:
        assert printed.startswith("& 'uv' 'tool' 'install' '--force' '--compile-bytecode' '--overrides' ")
        assert printed.endswith(" 'pydantic-ai-pax'")
        overrides = Path(printed.split("'--overrides' '")[1].split("'")[0])
        assert overrides.read_text(encoding='utf-8') == await anyio.to_thread.run_sync(
            Update(channel='main', target=NEWER).overrides
        )
        overrides.unlink()


def test_in_thread_runs_the_work() -> None:
    done = threading.Event()
    _in_thread(done.set)
    assert done.wait(5)


async def test_tool_executable_asks_uv_for_its_bin_directory(tmp_path: Path) -> None:
    uv = tmp_path / 'uv'
    uv.write_text(f'#!/bin/sh\n[ "$*" = "tool dir --bin" ] && echo {tmp_path}\n')
    uv.chmod(0o755)
    assert await tool_executable(str(uv)) is None
    (tmp_path / 'pax').write_text('')
    assert await tool_executable(str(uv)) == str(tmp_path / 'pax')
    uv.write_text('#!/bin/sh\nexit 2\n')
    assert await tool_executable(str(uv)) is None


MOVED = (
    'clai2 is now pax, installed as its own uv tool: start it with pax from now on{}'
    ' clai2 keeps working until you remove it: once no session uses it, run uv tool uninstall pydantic-clai2.'
)
"""What `/update` from a `pydantic-clai2` environment tells the person, with how to resume the conversation."""


def _in_environment(monkeypatch: pytest.MonkeyPatch, tools: Path, name: str) -> None:
    """Run as if from the `uv tool` environment `name` in `tools`, as `sys.prefix` says."""
    monkeypatch.setattr(sys, 'prefix', str(tools / name))


async def test_a_pydantic_clai2_environment_installs_pax_as_its_own_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `uv tool install pydantic-clai2` from before the rename gets `pydantic-ai-pax` as a tool of its own.

    That is the install a `pydantic-ai-pax` environment runs, byte for byte. It replaces nothing the `clai2`
    processes running from the old environment use, so only processes running from the Pax environment hold it up.
    """
    stable, main = (
        Update(channel='stable', target='0.53.0', extras=('groq',)),
        Update(channel='main', target=NEWER, extras=('groq',)),
    )
    commands = [stable.command(uv='uv', overrides=None), main.command(uv='uv', overrides=tmp_path)]
    overrides = await anyio.to_thread.run_sync(main.overrides)
    assert self_update.moved_notice('abc') is None, 'only a `pydantic-clai2` environment has moved'
    tools, bin_dir = tmp_path / 'tools', tmp_path / 'bin'
    bin_dir.mkdir()
    _in_environment(monkeypatch, tools, 'pydantic-clai2')
    assert [stable.command(uv='uv', overrides=None), main.command(uv='uv', overrides=tmp_path)] == commands
    assert await anyio.to_thread.run_sync(main.overrides) == overrides
    assert commands[0][-1] == 'pydantic-ai-pax[groq]==0.53.0'
    assert 'Start pax again.' in after_exit_script(['uv'], pid=42, overrides=None)
    uv = tmp_path / 'uv'
    uv.write_text(f'#!/bin/sh\ncase "$*" in "tool dir") echo {tools};; "tool dir --bin") echo {bin_dir};; esac\n')
    uv.chmod(0o755)
    (bin_dir / 'clai2').write_text('')
    assert await tool_executable(str(uv)) is None, 'the restart needs the `pax` the install wrote'
    (bin_dir / 'pax').write_text('')
    assert await tool_executable(str(uv)) == str(bin_dir / 'pax')
    import fcntl

    legacy, pax = tools / 'pydantic-clai2' / self_update.RUNNING, tools / 'pydantic-ai-pax' / self_update.RUNNING
    legacy.mkdir(parents=True)
    with (legacy / '4343-0-a.lock').open('wb') as clai2:
        fcntl.flock(clai2, fcntl.LOCK_EX)
        assert await self_update.sibling_processes(str(uv)) == [], 'a running `clai2` keeps its environment'
        pax.mkdir(parents=True)
        with (pax / '4545-0-b.lock').open('wb') as sibling:
            fcntl.flock(sibling, fcntl.LOCK_EX)
            assert await self_update.sibling_processes(str(uv)) == ['4545']


async def test_update_in_a_pydantic_clai2_environment_restarts_as_pax_with_the_same_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The restart resumes the conversation in `pax`, which finds it in the config folder both installs share."""
    tools = tmp_path / 'tools'
    _in_environment(monkeypatch, tools, 'pydantic-clai2')
    # The folder an older `clai2` kept its files in, which the first Pax to look moves to the new name.
    legacy = Path(os.environ['XDG_CONFIG_HOME']) / 'pydantic-clai2'
    legacy.mkdir(parents=True)
    updates, ran = _updates(['main'])

    def build(*, channel: Callable[[], UpdateChannel], current: Installed) -> Updates:
        return updates

    monkeypatch.setattr(session_runtime, 'Updates', build)
    inputs(monkeypatch, ['hello', '/update now', '/exit'])
    resumable: list[tuple[str, Path]] = []
    with pytest.raises(Relaunch) as raised:
        await chat(
            Agent(TestModel()),
            deps=None,
            settings=Settings(model='test', update_channel='main'),
            console=Console(file=StringIO(), width=200),
            store=SettingsStore(),
            on_resumable_exit=lambda session_id, folder: resumable.append((session_id, folder)),
        )
    assert resumable == [], 'the restarted Pax continues the session'
    [command] = ran
    assert command[-1] == 'pydantic-ai-pax'
    relaunch = raised.value
    assert (relaunch.executable, relaunch.new_session_id) == ('/tools/pax', None)
    session_id = relaunch.session_id
    assert session_id is not None

    async def relaunching(*args: object, **kwargs: object) -> None:
        raise relaunch

    execs: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(app, 'chat', relaunching)

    def execv(path: str, argv: list[str]) -> None:
        execs.append((path, argv))

    monkeypatch.setattr(os, 'execv', execv)
    monkeypatch.setattr('sys.argv', ['clai2'])
    capsys.readouterr()
    await anyio.to_thread.run_sync(cli_module.run)
    assert execs == [('/tools/pax', ['/tools/pax', '--resume', session_id])]
    notice = MOVED.format(f'. This conversation continues in it; to reopen it later, run pax --resume {session_id}.')
    assert capsys.readouterr().out == f'{notice}\n'
    # The new `pax`, a process of its own, opens the same settings and finds the conversation there.
    _in_environment(monkeypatch, tools, 'pydantic-ai-pax')
    paths.pax_dir.cache_clear()
    store = SettingsStore()
    assert store.path.parent.name == 'pydantic-ai-pax'
    assert legacy.resolve() == store.path.parent.resolve(), 'an older `clai2` still finds the same files'
    saved = await SqliteSessionStore(database=store.path.with_name('sessions.db')).get(conversation_id=session_id)
    assert saved.messages


async def test_an_install_from_a_pydantic_clai2_environment_that_does_not_restart_says_pax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`clai2 --update`, a `pax` uv did not write, and Windows name the new command without restarting into it."""
    _in_environment(monkeypatch, tmp_path, 'pydantic-clai2')
    notice = MOVED.format(', and resume a conversation with pax --resume <ID>.')
    updates, ran = _updates(['stable'], executable=None)
    assert await updates.command([]) == f'Updated Pax to 0.53.0 (stable). Exiting; start pax again to use it.\n{notice}'
    assert [command[-1] for command in ran] == ['pydantic-ai-pax==0.53.0']
    # What holds an install up is a `pax` running from the Pax environment it would replace.
    refused, _ = _updates(['stable'])
    refused.others = AsyncMock(return_value=['4545'])
    assert await refused.command([]) == (
        'Not updating to 0.53.0: other pax processes run from the install it would replace, '
        'and would break (PID 4545). Quit them, then update again.'
    )
    windows, _ = _updates(['stable'])
    windows.windows, windows.hand_off = True, Mock()
    assert await windows.command([]) == (
        'Installing Pax 0.53.0 (stable) in a new window once Pax exits. '
        f'Exiting; start pax again when it finishes.\n{notice}'
    )


async def test_a_pydantic_clai2_environment_on_the_newest_version_moves_to_pax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing newer, `/update` still installs what runs, as `pax`: otherwise the last `pydantic-clai2`
    release would stay on `clai2` for good. Outside a `pydantic-clai2` environment, what runs stays the newest.
    """
    context, _ = make_context(tmp_path)
    stable = Installed(version='0.53.0', tool=True)

    def newest(channel: UpdateChannel) -> tuple[Updates, list[Sequence[str]]]:
        return _updates(
            [channel],
            current=stable if channel == 'stable' else TOOL,
            fetch=lambda _: '0.53.0' if channel == 'stable' else SHA,
        )

    for channel in ('stable', 'main'):
        assert (
            find_update(channel, stable if channel == 'stable' else TOOL, '0.53.0' if channel == 'stable' else SHA)
            is None
        )
    current, ran = newest('stable')
    assert current.segment() == ''
    assert AboutSource(context, current).rows()[0].note == (
        'pax is already on the latest version 0.53.0 on the stable channel (checked just now).'
    )
    assert await current.command([]) == 'Pax 0.53.0 is the newest on the stable channel.'
    assert ran == []
    _in_environment(monkeypatch, tmp_path, 'pydantic-clai2')
    assert find_update('stable', stable, '0.53.0') == Update(channel='stable', target='0.53.0', move=True)
    assert find_update('main', TOOL, SHA) == Update(channel='main', target=SHA, move=True)
    assert find_update('stable', Installed(version='0.52.0'), '0.53.0') == Update(channel='stable', target='0.53.0')
    moving, ran = newest('stable')
    assert moving.segment() == 'move to pax: /update'
    assert AboutSource(context, moving).rows()[0].note == (
        'clai2 is now pax: Update installs 0.53.0, the latest on the stable channel, as pax (checked just now).'
    )
    assert await moving.command([]) == 'Moved clai2 to pax 0.53.0 (stable). Restarting...'
    assert [command[-1] for command in ran] == ['pydantic-ai-pax==0.53.0']
    # `main` installs the running commit's sdists, through the same overrides.
    main, ran = newest('main')
    assert await main.command([]) == 'Moved clai2 to pax 4bd401a55 (main). Restarting...'
    [command] = ran
    assert command[-1] == 'pydantic-ai-pax'
    refused, ran = newest('stable')
    refused.others = AsyncMock(return_value=['4545'])
    assert await refused.command([]) == (
        'Not moving to pax: other pax processes run from the install it would replace, '
        'and would break (PID 4545). Quit them, then update again.'
    )
    by_hand, _ = _updates(['stable'], current=stable, fetch=lambda _: '0.53.0', uv=None)
    assert await by_hand.command([]) == (
        'clai2 moves itself to pax only when uv is on PATH. To move it by hand, run:\n'
        'uv tool install --force --compile-bytecode pydantic-ai-pax==0.53.0'
    )


async def test_a_pydantic_clai2_session_restarts_into_the_pax_another_one_moved_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once one `clai2` session has moved, `/update` in another restarts into that `pax` rather than install it again,
    which the moved `pax` running from it would refuse. Any other build there is installed over as before.
    """
    _in_environment(monkeypatch, tmp_path, 'pydantic-clai2')
    stable = Installed(version='0.53.0', tool=True)
    cases: list[tuple[UpdateChannel, Installed, str, str, Installed]] = [
        ('stable', stable, '0.53.0', '0.53.0', stable),
        ('main', TOOL, SHA, SHA[:9], TOOL),
        # An older `clai2`, to which the `pax` another session moved to is an update too.
        ('stable', Installed(version='0.52.0', tool=True), '0.53.0', '0.53.0', stable),
        # Extras already present on `pax` (or a superset of them) still restart without reinstalling.
        (
            'stable',
            Installed(version='0.53.0', tool=True, extras=('groq',)),
            '0.53.0',
            '0.53.0',
            Installed(version='0.53.0', tool=True, extras=('e2b', 'groq')),
        ),
    ]
    for channel, current, target, label, there in cases:
        moved, ran = _updates([channel], current=current, fetch=lambda _, target=target: target)
        moved.tool = AsyncMock(return_value=there)
        moved.others = AsyncMock(return_value=['4545'])
        assert await moved.command([]) == f'pax {label} ({channel}) is installed already. Restarting...'
        assert (ran, moved.restart_required, moved.relaunch) == ([], True, '/tools/pax')
    notice = MOVED.format(', and resume a conversation with pax --resume <ID>.')
    not_restarting, ran = _updates(['stable'], current=stable, fetch=lambda _: '0.53.0', executable=None)
    not_restarting.tool = AsyncMock(return_value=stable)
    heard: list[InstallProgress] = []

    async def hear(progress: InstallProgress) -> None:
        heard.append(progress)

    not_restarting.report = lambda: hear
    assert await not_restarting.command([]) == (
        f'pax 0.53.0 (stable) is installed already. Exiting; start pax to use it.\n{notice}'
    )
    assert (ran, heard) == ([], [InstallProgress(stage='installed', target='0.53.0')])
    # On Windows the install is handed off to run after exit, as every update there is, rather than restarting.
    windows, ran = _updates(['stable'], current=stable, fetch=lambda _: '0.53.0')
    windows.tool = AsyncMock(return_value=stable)
    windows.windows = True
    windows.hand_off = lambda _: None
    assert (await windows.command([])).startswith('Installing Pax 0.53.0 (stable) in a new window once Pax exits.')
    assert (ran, windows.relaunch) == ([], None)
    # A `pax` from another build, from Git on `stable`, or missing an extra is not the one this session would move to.
    for other in (Installed(version='0.52.0', tool=True), Installed(version='0.53.0', commit=SHA, tool=True)):
        replaced, ran = _updates(['stable'], current=stable, fetch=lambda _: '0.53.0')
        replaced.tool = AsyncMock(return_value=other)
        assert await replaced.command([]) == 'Moved clai2 to pax 0.53.0 (stable). Restarting...'
        assert [command[-1] for command in ran] == ['pydantic-ai-pax==0.53.0']
    missing_extra, ran = _updates(
        ['stable'], current=Installed(version='0.53.0', tool=True, extras=('groq',)), fetch=lambda _: '0.53.0'
    )
    missing_extra.tool = AsyncMock(return_value=stable)
    assert await missing_extra.command([]) == 'Moved clai2 to pax 0.53.0 (stable). Restarting...'
    assert [command[-1] for command in ran] == ['pydantic-ai-pax[groq]==0.53.0']


async def test_tool_build_reads_the_pax_environment_without_running_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = tmp_path / 'tools'
    legacy = tools / 'pydantic-clai2'
    legacy.mkdir(parents=True)
    (legacy / 'uv-receipt.toml').write_text(
        '[tool]\nrequirements = [{ name = "pydantic-clai2", extras = ["modal"] }]\n'
    )
    _in_environment(monkeypatch, tools, 'pydantic-clai2')
    uv = tmp_path / 'uv'
    uv.write_text(f'#!/bin/sh\n[ "$*" = "tool dir" ] && echo {tools}\n')
    uv.chmod(0o755)
    assert await tool_build(str(uv)) is None, 'no `pydantic-ai-pax` environment'
    environment = tools / 'pydantic-ai-pax'
    info = environment / 'lib' / 'python3.13' / 'site-packages' / 'pydantic_ai_pax-0.53.0.dev1.dist-info'
    info.mkdir(parents=True)
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: pydantic-ai-pax\nVersion: 0.53.0.dev1\n')
    (info / 'direct_url.json').write_text(json.dumps({'url': f'{BLEEDING_URL}/pydantic_ai_pax-{SHA}.tar.gz'}))
    (environment / 'uv-receipt.toml').write_text(
        '[tool]\nrequirements = [{ name = "pydantic-ai-pax", extras = ["groq"] }]\n'
    )
    assert await tool_build(str(uv)) == Installed(version='0.53.0.dev1', commit=SHA, tool=True, extras=('groq',))
    uv.write_text('#!/bin/sh\nexit 2\n')
    assert await tool_build(str(uv)) is None


async def _relaunch_after(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    prompts: list[str],
    *,
    session_id: str | None = None,
    updates: Updates | None = None,
) -> Relaunch:
    if updates is None:
        updates, _ = _updates(['main'])

    def build(*, channel: Callable[[], UpdateChannel], current: Installed) -> Updates:
        return updates

    monkeypatch.setattr(session_runtime, 'Updates', build)
    inputs(monkeypatch, [*prompts, '/update now', '/exit'])
    with pytest.raises(Relaunch) as raised:
        await chat(
            Agent(TestModel()),
            deps=None,
            settings=Settings(model='test', update_channel='main'),
            console=Console(file=StringIO(), width=200),
            store=SettingsStore(tmp_path / 'config.db'),
            session_id=session_id,
        )
    assert raised.value.code == 0
    assert raised.value.executable == '/tools/pax'
    return raised.value


async def test_shell_relaunches_after_an_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fresh = await _relaunch_after(monkeypatch, tmp_path, [])
    assert (fresh.session_id, fresh.new_session_id) == (None, None)
    named = await _relaunch_after(monkeypatch, tmp_path, [], session_id='0b4f5d8e-3c1a-4e6b-9f2d-7a8c9b0d1e2f')
    assert (named.session_id, named.new_session_id) == (None, '0b4f5d8e-3c1a-4e6b-9f2d-7a8c9b0d1e2f')

    def rebuild(factory: Callable[[], object]) -> object:
        return factory()

    # `/reload` rebuilds the shell, which keeps the conversation the launch options chose.
    monkeypatch.setattr(app, 'reload_pax', rebuild)
    reloaded = await _relaunch_after(
        monkeypatch, tmp_path, ['/reload'], session_id='0b4f5d8e-3c1a-4e6b-9f2d-7a8c9b0d1e2f'
    )
    assert (reloaded.session_id, reloaded.new_session_id) == (None, '0b4f5d8e-3c1a-4e6b-9f2d-7a8c9b0d1e2f')
    resumed = await _relaunch_after(monkeypatch, tmp_path, ['hello'])
    assert resumed.session_id is not None
    saved = await SqliteSessionStore(database=tmp_path / 'sessions.db').get(conversation_id=resumed.session_id)
    assert saved.messages


class _NewBuild(MetaPathFinder):
    """The code uv installed: once it has run, a Pax module imported for the first time is the new build's."""

    def __init__(self) -> None:
        self.installed = False

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        if self.installed and fullname.partition('.')[0] in {'pydantic_ai', 'pydantic_ai_harness', 'pydantic_ai_pax'}:
            raise ImportError(f'{fullname} would come from the new build')  # pragma: no cover -- the defect
        return None


async def test_restart_imports_nothing_after_the_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The new build's modules may need names the old build's, already in memory, lack: restarting imports none."""
    new_build = _NewBuild()
    monkeypatch.setattr(sys, 'meta_path', [new_build, *sys.meta_path])
    # A session that never served the web UI has not imported its module.
    monkeypatch.delitem(sys.modules, 'pydantic_ai_pax.cli.web', raising=False)
    monkeypatch.delattr(cli, 'web', raising=False)
    updates, _ = _updates(['main'])
    install = updates.run

    async def run(command: Sequence[str], output: Output | None) -> int:
        code = await install(command, output)
        new_build.installed = True
        return code

    updates.run = run
    relaunched = await _relaunch_after(monkeypatch, tmp_path, [], updates=updates)
    assert new_build.installed
    assert relaunched.web is None


@pytest.mark.parametrize('saved', [True, False])
async def test_update_after_another_process_replaced_the_install_imports_nothing(
    saved: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process updated the install under this Pax: `/update` says to restart, with the resume command
    once the conversation is saved, rather than import the web UI's module from the new files and fail on it.
    """
    new_build = _NewBuild()
    new_build.installed = True
    monkeypatch.setattr(sys, 'meta_path', [new_build, *sys.meta_path])
    monkeypatch.delitem(sys.modules, 'pydantic_ai_pax.cli.web', raising=False)
    monkeypatch.delattr(cli, 'web', raising=False)
    updates, ran = _updates(['main'])
    updates.on_disk = lambda: Installed(version='0.53.0', tool=True)

    def build(*, channel: Callable[[], UpdateChannel], current: Installed) -> Updates:
        return updates

    monkeypatch.setattr(session_runtime, 'Updates', build)
    inputs(monkeypatch, [*(['hello'] if saved else []), '/update now', '/exit'])
    output = StringIO()
    await chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model='test', update_channel='main'),
        console=Console(file=output, width=400),
        store=SettingsStore(tmp_path / 'config.db'),
    )
    refusal = re.search(
        r'Not updating: another process installed Pax 0\.53\.0 in place of the 4bd401a55 this one runs, so this one '
        r'cannot update or restart itself\. Quit, then run pax( --resume (\S+))? to use it\.',
        output.getvalue(),
    )
    assert refusal is not None
    assert ran == []
    if not saved:
        assert refusal[1] is None, 'nothing saved to resume'
        return
    conversation = await SqliteSessionStore(database=tmp_path / 'sessions.db').get(conversation_id=refusal[2])
    assert conversation.messages, 'the command resumes the conversation this Pax saved'


def _args(**options: object) -> argparse.Namespace:
    defaults: dict[str, object] = dict(
        agent=None,
        model=None,
        request_limit=None,
        database=None,
        web=False,
        port=None,
        token_file=None,
        minimal=False,
        plugin=[],
    )
    return argparse.Namespace(**(defaults | options))


def test_relaunch_argv(tmp_path: Path) -> None:
    bare = _args()
    assert relaunch_argv(bare, executable='/b/pax', session_id=None) == ['/b/pax']
    assert relaunch_argv(bare, executable='/b/pax', session_id=None, new_session_id='u') == [
        '/b/pax',
        '--session-id',
        'u',
    ]
    assert relaunch_argv(bare, executable='/b/pax', session_id='s', new_session_id='u') == [
        '/b/pax',
        '--resume',
        's',
    ]
    # `--web` stays a web launch; the token stays in its file, off the command line.
    web = _args(web=True)
    assert relaunch_argv(web, executable='/b/pax', session_id='s') == ['/b/pax', '--web', '--resume', 's']
    launcher = _args(web=True, port=0, token_file=tmp_path / 'token')
    assert relaunch_argv(launcher, executable='/b/pax', session_id=None) == [
        '/b/pax',
        '--web',
        '--port',
        '0',
        '--token-file',
        str(tmp_path / 'token'),
    ]
    full = _args(agent='m:a', model='test', request_limit=5, database=tmp_path / 'c.db')
    assert relaunch_argv(full, executable='/b/pax', session_id='abc') == [
        '/b/pax',
        '--agent',
        'm:a',
        '--model',
        'test',
        '--request-limit',
        '5',
        '--database',
        str(tmp_path / 'c.db'),
        '--resume',
        'abc',
    ]
    # Passing `model=` replaces a launch `--model` with the switched model, and omits `--model` when launch had none.
    assert relaunch_argv(full, executable='/b/pax', session_id='abc', model='anthropic:claude-opus-5-5') == [
        '/b/pax',
        '--agent',
        'm:a',
        '--model',
        'anthropic:claude-opus-5-5',
        '--request-limit',
        '5',
        '--database',
        str(tmp_path / 'c.db'),
        '--resume',
        'abc',
    ]
    assert relaunch_argv(bare, executable='/b/pax', session_id='abc', model='anthropic:claude-opus-5-5') == [
        '/b/pax',
        '--resume',
        'abc',
    ]
    # `--database` stays the resolved path: the as-typed one travels in the environment and only keeps it protected.
    linked = _args(database=tmp_path / 'real' / 'c.db', database_as_typed=(tmp_path / 'link' / 'c.db',))
    assert relaunch_argv(linked, executable='/b/pax', session_id=None) == [
        '/b/pax',
        '--database',
        str(tmp_path / 'real' / 'c.db'),
    ]
    # A `--minimal` launch keeps its plugin restriction, in the terminal and with `--web`.
    assert relaunch_argv(_args(minimal=True), executable='/b/pax', session_id='s') == [
        '/b/pax',
        '--minimal',
        '--resume',
        's',
    ]
    assert relaunch_argv(_args(minimal=True, web=True), executable='/b/pax', session_id=None) == [
        '/b/pax',
        '--web',
        '--minimal',
    ]
    # With `-x`, `--minimal` comes first and the launch's plugins after it, as the new build parses them.
    assert relaunch_argv(
        _args(minimal=True, plugin=['scanner']), executable='/b/pax', session_id='s', launch_plugins=['scanner']
    ) == ['/b/pax', '--minimal', '--plugin', 'scanner', '--resume', 's']
    # The launch's `-x` plugins still loaded restart too; one dropped since launch (`gone`) stays off.
    plugins = _args(plugin=['sandbox', 'gone', 'mcp'])
    assert relaunch_argv(plugins, executable='/b/pax', session_id='s', launch_plugins=['sandbox', 'mcp']) == [
        '/b/pax',
        '--plugin',
        'sandbox',
        '--plugin',
        'mcp',
        '--resume',
        's',
    ]


def test_cli_execs_the_new_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax', '--database', 'config.db', '--resume', 'old', '-m', 'test'])

    async def chat(*args: object, **kwargs: object) -> None:
        raise Relaunch(executable='/b/pax', session_id='new')

    execs: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(app, 'chat', chat)

    def execv(path: str, argv: list[str]) -> None:
        execs.append((path, argv))

    monkeypatch.setattr(os, 'execv', execv)
    cli_module.run()
    assert execs == [
        ('/b/pax', ['/b/pax', '--model', 'test', '--database', str(tmp_path / 'config.db'), '--resume', 'new'])
    ]
    assert 'PAX_RELAUNCH_WEB' not in os.environ, 'no web UI to hand over'
    assert 'CLAI_RELAUNCH_WEB' not in os.environ, 'no web UI to hand over'


def test_cli_execs_the_new_build_with_resolved_agent_spec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative `--agent` spec path is resolved at launch so `/update` finds it from another folder."""
    spec = tmp_path / 'agent.yml'
    spec.write_text('model: test\n', encoding='utf-8')
    other = tmp_path / 'worktree'
    other.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax', '--database', 'config.db', '--agent', 'agent.yml'])

    async def chat(*args: object, **kwargs: object) -> None:
        monkeypatch.chdir(other)
        raise Relaunch(executable='/b/pax', session_id='new')

    execs: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(app, 'chat', chat)

    def execv(path: str, argv: list[str]) -> None:
        execs.append((path, argv))

    monkeypatch.setattr(os, 'execv', execv)
    cli_module.run()
    assert execs == [
        (
            '/b/pax',
            [
                '/b/pax',
                '--agent',
                str(spec.resolve()),
                '--database',
                str((tmp_path / 'config.db').resolve()),
                '--resume',
                'new',
            ],
        )
    ]


WEB_TOKEN = 'k' * 43


def test_cli_hands_the_web_ui_to_the_new_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pax --web` restarts as `pax --web`, with its port and token in the environment, never in `ps`."""
    token = tmp_path / 'token'
    token.write_text(WEB_TOKEN)
    token.chmod(0o600)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax', '--web', '--port', '0', '--token-file', 'token', '--database', 'c.db'])
    calls: list[dict[str, object]] = []

    async def run_web(**kwargs: object) -> None:
        calls.append(kwargs)
        raise Relaunch(executable='/b/pax', session_id='s', web=WebHandoff(port=4321, token=WEB_TOKEN))

    execs: list[list[str]] = []

    def execv(path: str, argv: list[str]) -> None:
        execs.append(argv)

    monkeypatch.setattr('pydantic_ai_pax.cli.web.run_web', run_web)
    monkeypatch.setattr(os, 'execv', execv)
    monkeypatch.setenv('PAX_RELAUNCH_WEB', f'4321 {WEB_TOKEN}')
    cli_module.run()
    [call] = calls
    assert (call['port'], call['token'], call['restart']) == (0, WEB_TOKEN, WebHandoff(port=4321, token=WEB_TOKEN))
    [argv] = execs
    database = str(tmp_path / 'c.db')
    assert argv == [
        '/b/pax',
        '--web',
        '--port',
        '0',
        '--token-file',
        str(token),
        '--database',
        database,
        '--resume',
        's',
    ]
    assert WEB_TOKEN not in ' '.join(argv)
    assert 'PAX_RELAUNCH_WEB' not in os.environ
    assert os.environ['CLAI_RELAUNCH_WEB'] == f'4321 {WEB_TOKEN}'


def test_update_restarts_with_the_plugins_still_launched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A plugin disabled during the launch stays off after `/update`, as after `/reload`."""
    updates, _ = _updates(['main'])

    def build(*, channel: Callable[[], UpdateChannel], current: Installed) -> Updates:
        return updates

    monkeypatch.setattr(session_runtime, 'Updates', build)
    inputs(monkeypatch, ['/plugins disable first', '/update now', '/exit'])
    real_chat = app.chat

    async def chat(*args: object, store: SettingsStore, launch_plugins: Sequence[str], **kwargs: object) -> None:
        # The CLI's own session, over plugins that load without a model or network.
        await real_chat(
            Agent(TestModel()),
            deps=None,
            settings=Settings(model='test', update_channel='main'),
            console=Console(file=StringIO(), width=200),
            store=store,
            builtin_plugins=[PROBE.model_copy(update={'id': name}) for name in ('first', 'second')],
            launch_plugins=launch_plugins,
        )

    execs: list[list[str]] = []

    def execv(path: str, argv: list[str]) -> None:
        execs.append(argv)

    monkeypatch.setattr(app, 'chat', chat)
    monkeypatch.setattr(os, 'execv', execv)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax', '--database', 'config.db', '-x', 'first', '-x', 'second'])
    cli_module.run()
    assert execs == [['/tools/pax', '--plugin', 'second', '--database', str(tmp_path / 'config.db')]]


def test_update_keeps_what_a_minimal_launch_let_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A plugin enabled during a `--minimal` launch stays loaded after `/update`, as after `/reload`."""
    updates, _ = _updates(['main'])

    def build(*, channel: Callable[[], UpdateChannel], current: Installed) -> Updates:
        return updates

    monkeypatch.setattr(session_runtime, 'Updates', build)
    inputs(monkeypatch, ['/plugins enable first', '/update now', '/exit'])
    real_chat = app.chat
    seen: list[object] = []

    async def chat(*args: object, store: SettingsStore, only_plugins: frozenset[str] | None, **kwargs: object) -> None:
        seen.append(only_plugins)
        if len(seen) > 1:
            return
        await real_chat(
            Agent(TestModel()),
            deps=None,
            settings=Settings(model='test', update_channel='main'),
            console=Console(file=StringIO(), width=200),
            store=store,
            # `--minimal` names plugins every launch declares; stubs stand in for them.
            builtin_plugins=[PROBE.model_copy(update={'id': name}) for name in ('first', 'second', *MINIMAL_PLUGINS)],
            only_plugins=only_plugins,
        )

    execs: list[list[str]] = []

    def execv(path: str, argv: list[str]) -> None:
        execs.append(argv)

    monkeypatch.setattr(app, 'chat', chat)
    monkeypatch.setattr(os, 'execv', execv)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CLAI_RELAUNCH_ONLY', '')  # So the variable the CLI sets is unset again after the test.
    monkeypatch.setattr('sys.argv', ['pax', '--database', 'config.db', '--minimal'])
    cli_module.run()
    assert execs == [['/tools/pax', '--minimal', '--database', str(tmp_path / 'config.db')]]
    assert os.environ['CLAI_RELAUNCH_ONLY'] == '\n'.join(sorted({*MINIMAL_PLUGINS, 'first'}))
    # The new build's `--minimal` launch lets `first` in again, and leaves the variable out of the environment.
    cli_module.run()
    assert seen == [MINIMAL_PLUGINS, {*MINIMAL_PLUGINS, 'first'}]
    assert 'CLAI_RELAUNCH_ONLY' not in os.environ


@pytest.mark.parametrize(
    ('value', 'handoff'),
    [
        (f'4321 {WEB_TOKEN}', WebHandoff(port=4321, token=WEB_TOKEN)),
        (f'99999 {WEB_TOKEN}', None),
        (f'port {WEB_TOKEN}', None),
        ('4321 short', None),
        ('', None),
    ],
)
def test_a_terminal_session_serves_the_handed_over_web_ui(
    value: str, handoff: WebHandoff | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The handed-over port and token reach the shell, and leave the environment before any tool could read them."""
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(tmp_path / 'c.db'), '-m', 'test'])
    monkeypatch.setenv('CLAI_RELAUNCH_WEB', value)
    calls: list[dict[str, object]] = []

    async def chat(*args: object, **kwargs: object) -> None:
        calls.append(kwargs)
        assert 'CLAI_RELAUNCH_WEB' not in os.environ

    monkeypatch.setattr(app, 'chat', chat)
    cli_module.run()
    assert calls[0]['web'] == handoff


def test_relaunch_web_prefers_pax_over_legacy_clai_and_pops_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(tmp_path / 'c.db'), '-m', 'test'])
    monkeypatch.setenv('PAX_RELAUNCH_WEB', f'5555 {WEB_TOKEN}')
    monkeypatch.setenv('CLAI_RELAUNCH_WEB', f'4321 {WEB_TOKEN}')
    calls: list[dict[str, object]] = []

    async def chat(*args: object, **kwargs: object) -> None:
        calls.append(kwargs)
        assert 'PAX_RELAUNCH_WEB' not in os.environ
        assert 'CLAI_RELAUNCH_WEB' not in os.environ

    monkeypatch.setattr(app, 'chat', chat)
    cli_module.run()
    assert calls[0]['web'] == WebHandoff(port=5555, token=WEB_TOKEN)


async def test_shell_exits_after_an_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    updates, ran = _updates(['stable'], executable=None)
    channels: list[UpdateChannel] = []

    def build(*, channel: Callable[[], UpdateChannel], current: Installed) -> Updates:
        channels.append(channel())
        return updates

    monkeypatch.setattr(session_runtime, 'Updates', build)
    inputs(monkeypatch, ['/update now', '/exit'])
    output = StringIO()
    await chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model='test', update_channel='main'),
        console=Console(file=output, width=200),
        store=SettingsStore(tmp_path / 'config.db'),
    )
    text = output.getvalue()
    assert channels == ['main']
    assert 'Updated Pax to 0.53.0 (stable). Exiting; start pax again to use it.' in text
    assert 'Goodbye.' not in text
    assert len(ran) == 1


async def test_the_about_menu_keeps_the_version_read_only_and_updates_only_when_confirmed(tmp_path: Path) -> None:
    """`/update`'s menu, which bare `/update` opens, in the terminal and in the web UI as Settings > About."""
    context, _ = make_context(tmp_path)
    entered: list[str] = []
    updates, _ = _updates(['stable'], current=Installed(version='1.2.3', commit='a' * 40))
    menu = update_menu(context, updates, run=entered.append)
    source = menu.source
    version, channel = source.rows()
    assert (version.key, source.current(version), version.default) == (
        VERSION,
        f'1.2.3 ({"a" * 9})',
        source.current(version),
    )
    assert source.problem(version, '2.0') == 'The version is read-only; Update installs a newer one.'
    with pytest.raises(ValueError, match='read-only'):
        source.apply(version, '2.0')
    assert source.reset(version) == 'The version has nothing to reset.'
    assert source.problem(channel, 'nightly') is not None
    assert source.apply(channel, 'main').startswith('Saved updates.channel')
    assert source.current(channel) == 'main'
    assert source.reset(channel).startswith('Reset updates.channel')
    plain, _ = _updates(['stable'], current=Installed(version='1.2.3'))
    plain_menu = update_menu(context, plain, run=entered.append)
    assert plain_menu.source.current(plain_menu.source.rows()[0]) == '1.2.3'

    update = menu.actions[VERSION]
    assert await update(ScriptedDialogs([Back()])) == [] and entered == []
    asked = ScriptedDialogs([Confirm(yes=True)])
    closing = await update(asked)
    assert isinstance(closing, CloseMenu) and closing == ('Running /update now on the stable channel.',)
    assert entered == ['/update now'], 'entered as typing it would, so it queues behind a running turn'
    assert 'stable channel' in asked.asked[0].description
    refusals = iter([None, 'A session started a turn.'])
    racing = update_menu(context, updates, run=entered.append, refusal=lambda: next(refusals))
    assert await racing.actions[VERSION](ScriptedDialogs([Confirm(yes=True)])) == ['A session started a turn.']
    assert entered == ['/update now'], 'refused after the dialog: nothing entered'


def test_the_about_menu_says_whether_a_newer_clai_is_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The version row's note answers the update check, which the menu starts even for a source checkout."""
    context, _ = make_context(tmp_path)

    def note(updates: Updates) -> str:
        return AboutSource(context, updates).rows()[0].note

    def offline(channel: UpdateChannel) -> str:
        raise httpx.ConnectError('offline')

    newest, _ = _updates(['stable'], current=Installed(version='0.53.0', tool=True))
    assert note(newest) == 'pax is already on the latest version 0.53.0 on the stable channel (checked just now).'
    newer, _ = _updates(['main'])
    assert note(newer) == 'a new version 9e08a34ee of pax is available on the main channel (checked just now).'
    source, _ = _updates(['stable'], current=Installed(version='0.52.0'))
    assert note(source) == 'a new version 0.53.0 of pax is available on the stable channel (checked just now).'
    assert source.segment() == '', 'the footer still checks only `uv tool` installs'
    failing, _ = _updates(['stable'], fetch=offline)
    assert note(failing) == 'Could not check for a newer Pax: offline'
    assert failing.segment() == ''
    # The menu cannot redraw when the answer comes, so it waits a moment for it before it shows.
    monkeypatch.setattr(update_menu_module, 'CHECK_WAIT', 0.0)
    checks: list[Callable[[], None]] = []
    pending = Updates(channel=lambda: 'stable', current=TOOL, fetch=lambda channel: '0.53.0', spawn=checks.append)
    assert note(pending) == 'Checking for a newer Pax…'
    assert note(pending) == 'Checking for a newer Pax…' and len(checks) == 1, 'one check per channel'
    checks[0]()
    assert note(pending) == 'a new version 0.53.0 of pax is available on the stable channel (checked just now).'


def test_a_stale_check_runs_again_and_the_about_note_says_when_it_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(update_menu_module, 'CHECK_WAIT', 0.0)
    context, _ = make_context(tmp_path)
    now = [0.0]
    builds = ['0.53.0']
    checks: list[Callable[[], None]] = []
    updates = Updates(
        channel=lambda: 'stable',
        current=Installed(version='0.53.0', tool=True),
        fetch=lambda channel: builds[-1],
        spawn=checks.append,
        clock=lambda: now[0],
    )

    def note() -> str:
        return AboutSource(context, updates).status()

    updates.check()
    checks.pop()()
    now[0] = 170.0
    assert note() == 'pax is already on the latest version 0.53.0 on the stable channel (checked 2 min ago).'
    assert not checks, 'a recent answer is not checked again'
    builds.append('0.54.0')
    now[0] = ABOUT_MAX_AGE + 1
    assert note() == 'pax is already on the latest version 0.53.0 on the stable channel (checked 5 min ago).'
    assert updates.segment() == '' and len(checks) == 1, 'About checks again; the footer keeps the old answer meanwhile'
    checks.pop()()
    assert note() == 'a new version 0.54.0 of pax is available on the stable channel (checked just now).'
    now[0] += 2 * ABOUT_MAX_AGE
    assert updates.segment() == 'update 0.54.0: /update' and not checks, 'the footer checks again only after an hour'
    now[0] += CHECK_MAX_AGE
    assert updates.segment() == 'update 0.54.0: /update' and len(checks) == 1, 'the old answer stays while it re-checks'
    assert note() == 'a new version 0.54.0 of pax is available on the stable channel (checked 1 h ago).'
    assert len(checks) == 1, 'one check at a time'


def test_check_waits_for_the_answer_until_its_deadline() -> None:
    answer = threading.Event()

    def fetch(channel: UpdateChannel) -> str:
        answer.wait(10)
        return '0.53.0'

    updates = Updates(channel=lambda: 'stable', current=TOOL, fetch=fetch)
    assert updates.check(wait=0.01) is None, 'the deadline passed while the check runs'
    answer.set()
    assert updates.check(wait=10) == UpdateCheck(channel='stable', update=Update(channel='stable', target='0.53.0'))


async def test_bare_update_without_a_terminal_points_to_the_web_menu(tmp_path: Path) -> None:
    """A session with no terminal cannot open a terminal menu; its web UI handles bare `/update` separately."""
    shell = session_runtime.create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    with pytest.raises(ValueError, match='update menu needs a terminal; open About in the web UI'):
        await shell.commands.execute_async('/update')
    await shell.close('exit')


@pytest.mark.parametrize('confirm', [True, False])
async def test_bare_update_opens_the_menu_and_installs_once_it_closes(
    confirm: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the terminal, bare `/update` shows the menu; its Update action closes it and installs at once."""
    updates, ran = _updates(['stable'], executable=None)

    def build(*, channel: Callable[[], UpdateChannel], current: Installed) -> Updates:
        return updates

    monkeypatch.setattr(session_runtime, 'Updates', build)
    shown = Script(lists=[pick(VERSION), MenuResult(cancelled=True)], choices=[pick(confirm)], texts=[])
    monkeypatch.setattr(dialogs, 'RUNNERS', shown.runners)
    inputs(monkeypatch, ['/update', '/exit'])
    output = StringIO()
    await chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model='test', update_channel='stable'),
        console=Console(file=output, width=200),
        store=SettingsStore(tmp_path / 'config.db'),
    )
    text = output.getvalue()
    if confirm:
        # No second list: the action closed the menu, and the install followed without `/update now` typed.
        assert shown.opened == ['list', 'choice']
        assert text.index('Running /update now on the stable channel.') < text.index('Updated Pax to 0.53.0')
        assert len(ran) == 1
    else:
        assert shown.opened == ['list', 'choice', 'list'], 'Cancel returns to the menu'
        assert 'Updated Pax' not in text
        assert ran == []


@pytest.mark.parametrize('update', ['--update', 'update'])
@pytest.mark.parametrize(
    ('code', 'exit_code', 'printed'),
    [
        (0, 0, 'Updated Pax to 9e08a34ee (main). Exiting; start pax again to use it.'),
        (2, 1, 'uv exited with status 2; see its output above.'),
    ],
)
def test_update_flag_installs_and_exits_without_restarting(
    update: str,
    code: int,
    exit_code: int,
    printed: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`pax --update` installs from the saved channel, prints how it went, and exits: no shell, no relaunch.

    `pax update` is the same command, and takes `--database` after it.
    """
    context, _ = make_context(tmp_path)
    context.set_setting(['updates.channel', 'main'])
    ran: list[list[Sequence[str]]] = []

    def build(*, channel: Callable[[], UpdateChannel], locate: Callable[[str], Awaitable[str | None]]) -> Updates:
        updates, installs = _updates([channel()], codes=[code])
        updates.locate = locate
        ran.append(installs)
        return updates

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(self_update, 'Updates', build)
    held = Mock(return_value=None)
    monkeypatch.setattr(self_update, 'hold_environment', held)
    monkeypatch.setattr(app, 'chat', Mock(side_effect=AssertionError('--update starts no shell')))
    monkeypatch.setattr('sys.argv', ['pax', update, '--database', str(context.store.path)])
    with pytest.raises(SystemExit) as exited:
        cli_module.run()
    assert exited.value.code == exit_code
    assert capsys.readouterr().out == f'{printed}\n'
    [installs] = ran
    assert len(installs) == 1
    held.assert_called_once_with()  # So a `/update` elsewhere waits for this process too.


def test_update_flag_refuses_windows_before_scheduling_an_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A detached PowerShell install has no result when the CLI exits; never report success before uv runs."""
    fetch = Mock(side_effect=AssertionError('the Windows flag must not check for updates'))

    def build(*, channel: Callable[[], UpdateChannel], locate: Callable[[str], Awaitable[str | None]]) -> Updates:
        updates, installs = _updates([channel()], fetch=fetch)
        updates.windows = True
        updates.locate = locate
        updates.hand_off = lambda script: pytest.fail('the install must not be scheduled')
        assert installs == []
        return updates

    monkeypatch.setattr(self_update, 'Updates', build)
    monkeypatch.setattr('sys.argv', ['pax', '--update', '--database', str(tmp_path / 'c.db')])
    with pytest.raises(SystemExit) as exited:
        cli_module.run()
    assert exited.value.code == 1
    output = capsys.readouterr()
    assert output.out == ''
    assert output.err == '`pax --update` cannot install on Windows. Use `/update now` in an interactive session.\n'
    fetch.assert_not_called()


def test_update_flag_reports_a_failed_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def offline(channel: UpdateChannel) -> str:
        raise httpx.ConnectError('offline')

    def build(*, channel: Callable[[], UpdateChannel], locate: Callable[[str], Awaitable[str | None]]) -> Updates:
        return _updates([channel()], fetch=offline)[0]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(self_update, 'Updates', build)
    monkeypatch.setattr('sys.argv', ['pax', '--update', '--database', str(tmp_path / 'c.db')])
    with pytest.raises(SystemExit) as exited:
        cli_module.run()
    assert exited.value.code == 1
    assert capsys.readouterr().err == 'Could not check for a newer Pax: offline\n'


def test_update_flag_ignores_the_project_file_here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`updates.channel` is user-only, so a broken `.pax/settings.json` where `pax --update` runs does not stop it.

    Not a VCR test: what's pinned is which settings pick the channel; the install itself is stubbed.
    """
    context, _ = make_context(tmp_path)
    context.set_setting(['updates.channel', 'main'])
    (tmp_path / '.pax').mkdir()
    (tmp_path / '.pax' / 'settings.json').write_text('{"updates": ')
    channels: list[UpdateChannel] = []

    def build(*, channel: Callable[[], UpdateChannel], locate: Callable[[str], Awaitable[str | None]]) -> Updates:
        channels.append(channel())
        return _updates([channel()], codes=[0])[0]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(self_update, 'Updates', build)
    monkeypatch.setattr(self_update, 'hold_environment', Mock(return_value=None))
    monkeypatch.setattr('sys.argv', ['pax', '--update', '--database', str(context.store.path)])
    with pytest.raises(SystemExit) as exited:
        cli_module.run()
    assert (exited.value.code, channels) == (0, ['main'])


@pytest.mark.parametrize(
    ('argv', 'error'),
    [
        (['--model', 'test'], '--update cannot be combined'),
        (['-m', 'test'], '--update cannot be combined'),
        (['--request-limit', '7'], '--update cannot be combined'),
        (['--fork-session'], '`fork_session` (`--fork-session`) requires `resume` (`--resume`)'),
    ],
)
@pytest.mark.parametrize('update', ['--update', 'update'])
def test_update_flag_rejects_session_options_before_installing(
    update: str,
    argv: list[str],
    error: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    install = AsyncMock(return_value=0)
    monkeypatch.setattr(cli_module, '_update', install)
    monkeypatch.setattr('sys.argv', ['pax', update, '--database', str(tmp_path / 'c.db'), *argv])
    with pytest.raises(SystemExit) as exited:
        cli_module.run()
    assert exited.value.code == 2
    assert error in capsys.readouterr().err
    install.assert_not_called()


@pytest.mark.parametrize(
    'argv',
    [
        ['-p', 'hi'],
        ['--web'],
        ['--resume', 'abc'],
        ['--resume-codex'],
        ['--continue'],
        ['--session-id', '0b4f5d8e-3c1a-4e6b-9f2d-7a8c9b0d1e2f'],
        ['--agent', 'a:b'],
        ['--worktree'],
        ['config'],
        ['plugins'],
        ['sessions'],
    ],
)
@pytest.mark.parametrize('update', ['--update', 'update'])
def test_update_flag_rejects_other_modes(
    update: str, argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr('sys.argv', ['pax', update, *argv])
    with pytest.raises(SystemExit) as exited:
        cli_module.run()
    assert exited.value.code == 2
    assert (
        '--update cannot be combined with config, plugins, sessions, --prompt, --web, --resume'
        in capsys.readouterr().err
    )


@pytest.mark.parametrize('argv', [['-m', 'test', 'update'], ['update', 'update', '-m', 'test']])
def test_update_command_rejects_options_given_before_it(
    argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Options before `update`, and after a repeated `update`, are checked as they are with `--update`."""
    monkeypatch.setattr('sys.argv', ['pax', *argv])
    with pytest.raises(SystemExit) as exited:
        cli_module.run()
    assert exited.value.code == 2
    assert '--update cannot be combined' in capsys.readouterr().err


def test_help_lists_update(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr('sys.argv', ['pax', '--help'])
    with pytest.raises(SystemExit) as exited:
        cli_module.run()
    assert exited.value.code == 0
    text = ' '.join(capsys.readouterr().out.split())
    assert 'acp, config, plugins, sessions, and update are subcommands' in text
    assert '--update' in text


def _welcome() -> str:
    output = StringIO()
    print_welcome(ProjectSettings(), Console(file=output, width=300))
    return output.getvalue()


def test_first_launch_announces_the_version_check(monkeypatch: pytest.MonkeyPatch, version_check_cache: Path) -> None:
    """Not a VCR test: what's pinned is the launch banner and when the update status asks the endpoint, across launches."""
    seen: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return _registry(request)

    transport = httpx.MockTransport(respond)
    # Before any banner announced it, the check is never made.
    assert checked_latest(transport=transport) is None

    assert _welcome().count(version_check.ANNOUNCEMENT) == 1
    assert json.loads(version_check_cache.read_text(encoding='utf-8')) == {'checked_at': None, 'latest': {}}
    # `/clear` shows the welcome again, without the announcement, and the launch that announced never checks.
    assert version_check.ANNOUNCEMENT not in _welcome()
    assert checked_latest(transport=transport) is None
    assert seen == []

    # The next launch makes the check, and doesn't announce it again.
    monkeypatch.setattr(version_check, '_announced_here', threading.Event())
    assert version_check.ANNOUNCEMENT not in _welcome()
    assert checked_latest(transport=transport) == '1.0.0'
    assert seen == [VERSION_CHECK_URL]


@pytest.mark.parametrize('variable', ['PYDANTIC_AI_NO_VERSION_CHECK', 'DO_NOT_TRACK'])
def test_version_check_opt_outs_suppress_the_announcement(
    monkeypatch: pytest.MonkeyPatch, version_check_cache: Path, variable: str
) -> None:
    """Not a VCR test: what's pinned is that nothing is announced, written or requested from Pydantic."""
    monkeypatch.setenv(variable, '1')
    transport = httpx.MockTransport(lambda request: pytest.fail(f'asked {request.url}'))

    assert version_check.ANNOUNCEMENT not in _welcome()
    assert not version_check_cache.exists()
    assert checked_latest(transport=transport) is None


def test_announcement_shows_even_when_it_cannot_be_remembered(
    monkeypatch: pytest.MonkeyPatch, version_check_cache: Path
) -> None:
    """Not a VCR test: an unwritable cache can't be recorded, so the check it announces is never made."""
    monkeypatch.setattr(version_check, '_write_cache', Mock(side_effect=OSError('read-only')))
    assert version_check.ANNOUNCEMENT in _welcome()
    assert not version_check_cache.exists()
    # Shown once per process, not again on `/clear`.
    assert version_check.ANNOUNCEMENT not in _welcome()

    transport = httpx.MockTransport(lambda request: pytest.fail(f'asked {request.url}'))
    assert checked_latest(transport=transport) is None
    # Nor does a later launch: with nothing remembered, no banner has announced the check.
    monkeypatch.setattr(version_check, '_announced_here', threading.Event())
    assert checked_latest(transport=transport) is None


def test_hold_environment_removes_its_lock_at_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A clean exit leaves no `.lock` behind for `/update` to sweep."""
    hooks: list[tuple[Callable[..., None], tuple[object, ...]]] = []

    def register(hook: Callable[..., None], *args: object) -> None:
        hooks.append((hook, args))

    monkeypatch.setattr(atexit, 'register', register)
    (tmp_path / 'uv-receipt.toml').write_text('')
    held = self_update.hold_environment(tmp_path)
    assert held is not None
    [lock] = (tmp_path / self_update.RUNNING).iterdir()
    assert lock.suffix == '.lock'
    for hook, args in hooks:
        hook(*args)
    assert held.closed and not lock.exists()


def test_running_elsewhere_sweeps_pending_files_a_crash_left(tmp_path: Path) -> None:
    running = tmp_path / self_update.RUNNING
    running.mkdir()
    crashed, starting = running / '4242-0-a.pending', running / '4343-0-b.pending'
    crashed.write_text('')
    starting.write_text('')
    crashed_at = time.time() - 3600
    os.utime(crashed, (crashed_at, crashed_at))
    assert self_update.running_elsewhere(tmp_path) == []
    assert not crashed.exists() and starting.exists(), 'a process still starting keeps its file'


async def test_a_failed_windows_hand_off_removes_the_overrides_file(monkeypatch: pytest.MonkeyPatch) -> None:
    write = self_update._write_overrides  # pyright: ignore[reportPrivateUsage]
    written: list[Path] = []

    def recording(text: str) -> Path:
        written.append(write(text))
        return written[-1]

    monkeypatch.setattr(self_update, '_write_overrides', recording)
    updates, _ = _updates(['main'])
    updates.windows = True
    updates.hand_off = Mock(side_effect=OSError('no PowerShell'))
    with pytest.raises(OSError, match='no PowerShell'):
        await updates.command([])
    [overrides] = written
    assert not overrides.exists()


def test_the_about_menu_waits_for_the_check_only_when_it_opens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cycling the channel starts a new check; the menu must not stall on it again."""
    context, _ = make_context(tmp_path)
    updates = Updates(channel=lambda: context.settings.update_channel, current=TOOL, spawn=lambda check: None)
    waits: list[float] = []
    check = updates.check

    def recorded(*, wait: float = 0.0, max_age: float = ABOUT_MAX_AGE) -> UpdateCheck | None:
        waits.append(wait)
        return check(wait=0.0, max_age=max_age)

    monkeypatch.setattr(updates, 'check', recorded)
    menu = FieldMenu(AboutSource(context, updates))
    built = menu.build()
    for _ in range(2):
        menu.cycle(built, MenuItem('Update channel', value=menu.rows[1].key))
    assert context.settings.update_channel == 'stable'
    assert waits == [update_menu_module.CHECK_WAIT, 0.0, 0.0, 0.0]
