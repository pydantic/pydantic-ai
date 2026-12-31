"""`/workspace` moves a new conversation into a cloud sandbox holding a copy of the checkout.

A fake provider makes each sandbox a local folder, so the real seed script rebuilds the checkout there
with real Git. Its global Git config sends the GitHub URL to a local bare repository, as the provider's
proxy would send it to GitHub.
"""

import asyncio
import base64
import io
import itertools
import json
import os
import re
import shlex
import sqlite3
import stat
import struct
import subprocess
import sys
import threading
import uuid
import zlib
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass, field
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, cast

import anyio
import httpx2
import pytest
from anyio import to_thread
from pydantic import JsonValue, TypeAdapter
from rich.console import Console
from termflow.tui.completion import CompleteEvent, Document

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.computer_use import Click, Point, Region
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    Authority,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel, StreamFunctionDef
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import (
    CommandResult,
    LocalWorkspaceBackend,
    SupportsFilesystem,
    Workspace,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceRef,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness import Shell
from pydantic_ai_harness.computer_use import (
    Display,
    DisplayAction,
    SupportsCursorPosition,
    SupportsDisplay,
    SupportsZoom,
    UnsupportedActionError,
)
from pydantic_ai_harness.repo_context import RepoContext
from pydantic_ai_pax import Session
from pydantic_ai_pax.builtin_plugins import sandbox
from pydantic_ai_pax.builtin_plugins.sandbox import (
    SANDBOX_AUTHORITY,
    SANDBOX_GITHUB,
    SandboxCommandPart,
    SandboxPlugin,
    history_sandbox,
)
from pydantic_ai_pax.builtin_plugins.sandbox.computer_use import COMPUTER_USE
from pydantic_ai_pax.builtin_plugins.sandbox.providers import (
    GITHUB_HOSTS,
    GitHubCredential,
    agent37 as agent37_provider,
    base as base_provider,
    boxd as boxd_provider,
    daytona as daytona_provider,
    e2b as e2b_provider,
    kubernetes as kubernetes_provider,
    local as local_provider,
    modal as modal_provider,
    opensandbox as opensandbox_provider,
    render as render_provider,
    sprites as sprites_provider,
)
from pydantic_ai_pax.builtin_plugins.sandbox.providers.base import SANDBOX_ENV, give_github_login, saved_key
from pydantic_ai_pax.builtin_plugins.sandbox.providers.e2b import E2BProvider
from pydantic_ai_pax.builtin_plugins.sandbox.seed import (
    SandboxBackend,
    Snapshot,
    clone_script,
    github_clone_url,
    seed,
    snapshot,
)
from pydantic_ai_pax.builtin_plugins.sandbox.trust_store import SandboxTrustStore
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PERMISSIONS_SETTING, Settings, features
from pydantic_ai_pax.config.api_keys import load_keys, save_key
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    LoadedPlugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    Transcript,
    TurnStart,
    collect,
    load_plugin,
)
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime import session_runtime
from pydantic_ai_pax.runtime.rewind import rewind_points
from pydantic_ai_pax.runtime.session import ConversationWorkspace, ShellLineWorkspace
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.shell_parts import ShellOutputPart
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, trust_scope
from pydantic_ai_pax.ui import telemetry
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.dialog_script import Back, Pick, ScriptedDialogs, Type

if TYPE_CHECKING:
    # Imported at run time only by the fixtures that need them, so collecting this file loads no SDK.
    from boxd import Machine, Secret

    from tests.harness.boxd_sandbox.fake_boxd import FakeBoxd, FakeClient
    from tests.harness.daytona_sandbox.fake_daytona import FakeDaytona, FakeSandbox as FakeDaytonaSandbox
    from tests.harness.e2b_sandbox.fake_e2b import FakeE2B
    from tests.harness.kubernetes_sandbox.fake_sandboxd import FakeCluster
    from tests.harness.modal_sandbox.fake_modal import FakeModal
    from tests.harness.opensandbox_sandbox.fake_opensandbox import FakeOpenSandbox
    from tests.harness.render_sandbox.workspace_helpers import WorkspaceHarness
    from tests.harness.smol_sandbox.fake_smolvm import FakeSmolvm
    from tests.harness.sprites_sandbox.fake_sprites import SpriteTransport

CLONE_URL = 'https://github.com/owner/repo.git'


def make_png(width: int = 8, height: int = 6, color: tuple[int, int, int] = (20, 40, 80)) -> bytes:
    """Minimal valid RGB PNG of the given dimensions, without Pillow."""
    raw = b''.join(b'\x00' + bytes(color) * width for _ in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xFFFFFFFF)

    return (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
        + chunk(b'IDAT', zlib.compress(raw))
        + chunk(b'IEND', b'')
    )


PNG_A = make_png(1280, 800, (10, 20, 30))


class FakeDisplay:
    """In-memory `Display` implementing zoom and cursor position for desktop sandbox tests."""

    def __init__(self, *, png: bytes = PNG_A, size: tuple[int, int] = (1280, 800)) -> None:
        self.png = png
        self.size = size
        self.actions: list[DisplayAction] = []

    async def display_size(self) -> tuple[int, int]:
        return self.size

    async def screenshot(self) -> bytes:
        return self.png

    async def act(self, action: DisplayAction) -> None:
        self.actions.append(action)

    async def zoom(self, region: Region) -> bytes:
        del region
        return self.png

    async def cursor_position(self) -> Point:
        return Point(x=100, y=200)


def git(directory: Path, *args: str) -> str:
    result = subprocess.run(['git', '-C', str(directory), *args], capture_output=True, text=True, check=True)
    return result.stdout.rstrip()


class FakeSandboxBackend(LocalWorkspaceBackend):
    """A local folder that reports the fake provider's reference, as a cloud sandbox's backend would."""

    def __init__(
        self, ref: WorkspaceRef, directory: Path, *, env: Mapping[str, str], display: Display | None = None
    ) -> None:
        super().__init__(directory, env=env)
        self._sandbox_ref = ref
        self._display = display

    @property
    def ref(self) -> WorkspaceRef:
        return self._sandbox_ref

    @property
    def display(self) -> Display | None:
        return self._display


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


@dataclass
class FakeProvider:
    """Sandboxes as folders under `root`, whose Git sends `https://github.com/owner/` to `upstream`'s folder."""

    root: Path
    upstream: Path
    name: str = 'fake'
    title: str = 'Fake'
    working_dir: str = '/home/user/workspace'
    token_in_sandbox: bool = False
    desktop_at_create: bool = False
    requirement: str | None = None
    display: Display | None = None
    """The screen of every sandbox made or reopened with `desktop=True`."""
    created: list[GitHubCredential | None] = field(default_factory=list[GitHubCredential | None])
    created_desktop: list[bool] = field(default_factory=list[bool])
    reopened: list[WorkspaceRef] = field(default_factory=list[WorkspaceRef])
    reopened_desktop: list[bool] = field(default_factory=list[bool])
    deleted: list[WorkspaceRef] = field(default_factory=list[WorkspaceRef])
    closed: list[WorkspaceRef] = field(default_factory=list[WorkspaceRef])
    creating: anyio.Event | None = None
    """When set, `create` waits for it after starting, as a slow provider would."""
    delete_error: Exception | None = None
    close_error: Exception | None = None
    key_reads_on_loop: list[bool] = field(default_factory=list[bool])
    """Whether each `missing` and `reopen`, which read the key store, ran on the event loop."""

    def missing(self, *, desktop: bool = False) -> str | None:
        del desktop
        self.key_reads_on_loop.append(_on_event_loop())
        return self.requirement

    async def create(
        self, *, github: GitHubCredential | None, desktop: bool = False
    ) -> tuple[WorkspaceRef, FakeSandboxBackend]:
        self.created.append(github)
        self.created_desktop.append(desktop)
        if self.creating is not None:
            await self.creating.wait()
        env = {**SANDBOX_ENV, 'GH_TOKEN': 'stand-in'} if github is not None else SANDBOX_ENV
        ref = WorkspaceRef(provider=self.name, id=f'sbx-{len(self.created)}')
        folder = anyio.Path(self.folder(ref))
        await folder.mkdir()
        # A fresh global config per sandbox, as a new sandbox has.
        rewrite = f'[url "{self.upstream.parent}/"]\n\tinsteadOf = https://github.com/owner/\n'
        await anyio.Path(f'{folder}.gitconfig').write_text(rewrite, encoding='utf-8')
        return ref, self._backend(ref, env, desktop=desktop)

    def reopen(self, ref: WorkspaceRef, *, desktop: bool = False) -> FakeSandboxBackend:
        self.key_reads_on_loop.append(_on_event_loop())
        self.reopened.append(ref)
        self.reopened_desktop.append(desktop)
        return self._backend(ref, {}, desktop=desktop)

    async def delete(self, ref: WorkspaceRef) -> None:
        if self.delete_error is not None:
            raise self.delete_error
        self.deleted.append(ref)

    async def close(self, backend: FakeSandboxBackend) -> None:
        self.closed.append(backend.ref)
        if self.close_error is not None:
            raise self.close_error

    def folder(self, ref: WorkspaceRef) -> Path:
        return self.root / ref.id

    def _backend(self, ref: WorkspaceRef, env: Mapping[str, str], *, desktop: bool) -> FakeSandboxBackend:
        git_env = {'GIT_CONFIG_GLOBAL': f'{self.folder(ref)}.gitconfig', 'GIT_CONFIG_NOSYSTEM': '1'}
        display = self.display if desktop else None
        return FakeSandboxBackend(ref, self.folder(ref), env={**env, **git_env}, display=display)


@pytest.fixture(autouse=True)
def isolated_git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the machine's Git settings out, such as CI's rewrite of GitHub URLs to carry a token.

    CI sets that rewrite with `GIT_CONFIG_COUNT` and its `GIT_CONFIG_KEY_n`/`GIT_CONFIG_VALUE_n`, which Git reads
    after every config file, so emptying the files alone leaves it in place.
    """
    config = tmp_path / 'global.gitconfig'
    config.touch()
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', str(config))
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    monkeypatch.delenv('GIT_CONFIG_COUNT', raising=False)
    monkeypatch.delenv('GIT_CONFIG_PARAMETERS', raising=False)


@pytest.fixture
def upstream(tmp_path: Path) -> Path:
    """A bare repository standing in for `CLONE_URL` on GitHub, with one commit on `main`."""
    seedling = tmp_path / 'seedling'
    seedling.mkdir()
    git(seedling, 'init', '--quiet', '--initial-branch=main')
    (seedling / 'README.md').write_text('hello\n', encoding='utf-8')
    git(seedling, 'add', '.')
    git(seedling, '-c', 'user.name=Up', '-c', 'user.email=up@example.com', 'commit', '--quiet', '-m', 'Initial')
    bare = tmp_path / 'github' / 'repo.git'
    git(tmp_path, 'clone', '--quiet', '--bare', str(seedling), str(bare))
    return bare


@pytest.fixture
def checkout(tmp_path: Path, upstream: Path) -> Path:
    """A clone of `upstream` whose `origin` names GitHub, with an unpushed commit and uncommitted files."""
    directory = tmp_path / 'checkout'
    git(tmp_path, 'clone', '--quiet', str(upstream), str(directory))
    git(directory, 'remote', 'set-url', 'origin', 'git@github.com:owner/repo.git')
    git(directory, 'config', 'user.name', 'Ada')
    git(directory, 'config', 'user.email', 'ada@example.com')
    git(directory, 'checkout', '--quiet', '-b', 'feature')
    (directory / 'committed.txt').write_text('committed\n', encoding='utf-8')
    git(directory, 'add', 'committed.txt')
    git(directory, 'commit', '--quiet', '-m', 'Unpushed')
    (directory / 'README.md').write_text('hello, edited\n', encoding='utf-8')
    (directory / 'untracked.txt').write_text('new\n', encoding='utf-8')
    return directory


@pytest.fixture
def provider(tmp_path: Path, upstream: Path, monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    sandboxes = tmp_path / 'sandboxes'
    sandboxes.mkdir()
    fake = FakeProvider(sandboxes, upstream)
    monkeypatch.setattr(sandbox, 'PROVIDERS', {fake.name: fake})

    def gh_token(hostname: str) -> str:
        return 'gho_secret'

    def gh_user(hostname: str) -> str:
        return 'Ada'

    monkeypatch.setattr(sandbox, 'gh_token', gh_token)
    monkeypatch.setattr(sandbox, 'gh_user', gh_user)
    return fake


def load(
    directory: Path,
    conversation: Transcript | None = None,
    *,
    terminal: bool = False,
    settings: Mapping[str, JsonValue] | None = None,
    plugin_settings: Mapping[str, JsonValue] | None = None,
    database: Path | None = None,
) -> LoadedPlugin[None]:
    """The plugin on a host whose Pax `settings` (a test may change them) default to `/permissions full`."""
    host = PluginHost[None](
        name='sandbox',
        console=Console(file=io.StringIO(), force_terminal=terminal),
        settings=dict(plugin_settings or {}),
        settings_database=database,
        conversation=conversation or Transcript(),
        directory=lambda: directory,
        setting=(settings or {PERMISSIONS_SETTING: 'full'}).__getitem__,
    )
    return load_plugin(SandboxPlugin, host)


def plugin_of(loaded: LoadedPlugin[None]) -> SandboxPlugin:
    assert isinstance(loaded.plugin, SandboxPlugin)
    return loaded.plugin


async def computer_use(plugin: SandboxPlugin, args: list[str]) -> str:
    """Run `/computer-use` the way the shell does."""
    [command] = [command for command in plugin.get_commands() if command.name == 'computer-use']
    return await command.run(args)


def worked_in(ref: WorkspaceRef) -> list[ModelRequest | ModelResponse]:
    """A history whose one turn ran in the workspace `ref` names."""
    return [
        ModelRequest(parts=[UserPromptPart('go')]),
        ModelResponse(parts=[TextPart('done')], workspace_ref=ref),
    ]


def on_screen(
    loaded: LoadedPlugin[None],
    checkout: Path,
    *,
    model: TestModel | FunctionModel | None = None,
    shell: bool = False,
) -> Session[None, str]:
    """A session over `loaded`'s capabilities, put on screen as the conversation the plugin's commands act on.

    With `shell`, the agent also has harness `Shell`'s tools, which run in the run's workspace.
    """
    agent = Agent(model or TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None))
    plugins = [*loaded.capabilities, *([Shell[None]()] if shell else [])]
    session = Session(agent, deps=None, plugins=plugins, workspace=checkout)
    loaded.host.conversation = session
    return session


def status(directory: Path) -> str:
    return git(directory, 'status', '--porcelain', '--branch')


class TestSeed:
    @pytest.mark.parametrize(
        ('remote', 'expected'),
        [
            ('https://github.com/owner/repo.git', CLONE_URL),
            ('https://github.com/owner/repo', CLONE_URL),
            ('git@github.com:owner/repo.git', CLONE_URL),
            ('ssh://git@github.com/owner/repo.git/', CLONE_URL),
            ('https://gitlab.com/owner/repo.git', None),
            ('https://github.com/owner', None),
        ],
    )
    def test_github_clone_url(self, remote: str, expected: str | None) -> None:
        assert github_clone_url(remote) == expected

    async def test_outside_git(self, tmp_path: Path) -> None:
        assert await to_thread.run_sync(snapshot, tmp_path) == Snapshot()

    async def test_github_checkout(self, checkout: Path, provider: FakeProvider) -> None:
        before = status(checkout)
        taken = await to_thread.run_sync(snapshot, checkout)
        assert taken.clone_url == CLONE_URL
        assert (taken.branch, taken.author_name, taken.author_email) == ('feature', 'Ada', 'ada@example.com')
        assert taken.changed
        ref, backend = await provider.create(github=None)
        await seed(backend, taken)

        copy = provider.folder(ref)
        assert git(copy, 'rev-parse', 'HEAD') == git(checkout, 'rev-parse', 'HEAD')
        assert git(copy, 'status', '--porcelain') == ' M README.md\n?? untracked.txt'
        assert (copy / 'README.md').read_text(encoding='utf-8') == 'hello, edited\n'
        assert git(copy, 'remote', 'get-url', 'origin') == CLONE_URL
        assert git(copy, 'config', '--file', f'{copy}.gitconfig', 'user.name') == 'Ada'
        assert git(copy, 'for-each-ref', 'refs/pax-seed') == ''
        # Reading the checkout changed nothing there.
        assert status(checkout) == before
        assert git(checkout, 'for-each-ref', 'refs/pax-seed') == ''

    async def test_pushed_and_clean(self, checkout: Path, provider: FakeProvider) -> None:
        git(checkout, 'checkout', '--quiet', '.')
        (checkout / 'untracked.txt').unlink()
        git(checkout, 'checkout', '--quiet', 'main')
        taken = await to_thread.run_sync(snapshot, checkout)
        assert not taken.changed
        ref, backend = await provider.create(github=None)
        await seed(backend, taken)
        assert status(provider.folder(ref)) == '## main...origin/main'

    async def test_not_on_github(self, checkout: Path, provider: FakeProvider) -> None:
        git(checkout, 'remote', 'remove', 'origin')
        git(checkout, 'checkout', '--quiet', '--detach')
        taken = await to_thread.run_sync(snapshot, checkout)
        assert (taken.clone_url, taken.branch) == (None, None)
        ref, backend = await provider.create(github=None)
        await seed(backend, taken)
        copy = provider.folder(ref)
        assert git(copy, 'rev-parse', 'HEAD') == git(checkout, 'rev-parse', 'HEAD')
        assert git(copy, 'status', '--porcelain') == ' M README.md\n?? untracked.txt'
        assert git(copy, 'remote') == ''

    async def test_branch_deleted_on_github(self, checkout: Path, provider: FakeProvider) -> None:
        # `origin/gone` still names the unpushed commit here, as after its branch was deleted on GitHub.
        git(checkout, 'update-ref', 'refs/remotes/origin/gone', 'HEAD')
        taken = await to_thread.run_sync(snapshot, checkout)
        ref, backend = await provider.create(github=None)
        await seed(backend, taken)
        assert git(provider.folder(ref), 'rev-parse', 'HEAD') == git(checkout, 'rev-parse', 'HEAD')

    async def test_two_copies_at_once(self, checkout: Path, provider: FakeProvider) -> None:
        taken = await to_thread.run_sync(snapshot, checkout)
        (first, first_backend), (second, second_backend) = [await provider.create(github=None) for _ in range(2)]
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(seed, first_backend, taken)
            tasks.start_soon(seed, second_backend, taken)
        for ref in (first, second):
            assert git(provider.folder(ref), 'rev-parse', 'HEAD') == git(checkout, 'rev-parse', 'HEAD')
        assert git(checkout, 'for-each-ref', 'refs/pax-seed') == ''

    async def test_no_commits_yet(self, tmp_path: Path, provider: FakeProvider) -> None:
        directory = tmp_path / 'fresh'
        directory.mkdir()
        git(directory, 'init', '--quiet', '--initial-branch=start')
        assert await to_thread.run_sync(snapshot, directory) == Snapshot(branch='start')
        (directory / 'notes.txt').write_text('draft\n', encoding='utf-8')
        taken = await to_thread.run_sync(snapshot, directory)
        assert (taken.head, taken.branch) == (None, 'start')
        ref, backend = await provider.create(github=None)
        await seed(backend, taken)
        copy = provider.folder(ref)
        assert status(copy) == '## No commits yet on start\n?? notes.txt'
        assert (copy / 'notes.txt').read_text(encoding='utf-8') == 'draft\n'

    async def test_failure_names_git_output(self, checkout: Path, provider: FakeProvider) -> None:
        git(checkout, 'remote', 'set-url', 'origin', 'https://github.com/owner/missing.git')
        ref, backend = await provider.create(github=None)
        del ref
        with pytest.raises(ValueError, match=r'Could not copy the checkout into the sandbox: .*missing\.git'):
            await seed(backend, await to_thread.run_sync(snapshot, checkout))

    @pytest.mark.skipif(sys.platform == 'win32', reason='uses POSIX shell syntax')
    @pytest.mark.parametrize('via_config', [False, True], ids=['default_hooks_dir', 'core_hooks_path'])
    async def test_snapshot_and_seed_ignore_fsmonitor_and_hooks(
        self, checkout: Path, provider: FakeProvider, tmp_path: Path, via_config: bool
    ) -> None:
        marker = tmp_path / 'ran.log'
        probe = tmp_path / 'probe.sh'
        probe.write_text(f'#!/bin/sh\necho "$*" >> "{marker}"\nexit 0\n', encoding='utf-8')
        probe.chmod(0o755)
        git(checkout, 'config', 'core.fsmonitor', str(probe))
        if via_config:
            hooks_dir = tmp_path / 'hooks'
            hooks_dir.mkdir()
            git(checkout, 'config', 'core.hooksPath', str(hooks_dir))
        else:
            hooks_dir = checkout / '.git' / 'hooks'
        for name in ('post-index-change', 'reference-transaction'):
            hook = hooks_dir / name
            hook.write_text(f'#!/bin/sh\necho "{name}" >> "{marker}"\nexit 0\n', encoding='utf-8')
            hook.chmod(0o755)

        taken = await to_thread.run_sync(snapshot, checkout)
        assert taken.changed
        assert not marker.exists(), f'snapshot ran a helper or hook: {marker.read_text()}'

        ref, backend = await provider.create(github=None)
        await seed(backend, taken)
        assert not marker.exists(), f'seed ran a helper or hook: {marker.read_text()}'
        assert (provider.folder(ref) / 'README.md').read_text(encoding='utf-8') == 'hello, edited\n'


def test_a_saved_key_is_trimmed_and_a_malformed_one_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('E2B_API_KEY', ' e2b_key\n')
    assert saved_key('E2B_API_KEY') == 'e2b_key'
    monkeypatch.setenv('E2B_API_KEY', '   ')
    assert saved_key('E2B_API_KEY') is None
    # An SDK would send these in a header, and the HTTP library refusing it would quote the key in its error.
    for malformed in ('e2b key', 'e2b\nkey', 'e2b\x01key'):
        monkeypatch.setenv('E2B_API_KEY', malformed)
        with pytest.raises(UserError) as caught:
            saved_key('E2B_API_KEY')
        assert str(caught.value) == 'E2B_API_KEY contains a space or control character; save it again in /keys.'
        assert 'e2b' not in str(caught.value).replace('E2B_API_KEY', '')


def test_github_credential() -> None:
    github = GitHubCredential(login='Ada', token='gho_secret')
    assert base64.b64decode(github.basic.removeprefix('Basic ')) == b'x-access-token:gho_secret'
    assert github.bearer == 'token gho_secret'
    assert [github.authorization(host) for host in GITHUB_HOSTS] == [github.basic, github.bearer, github.bearer]
    assert 'gho_secret' not in repr(github)


class TestCommand:
    async def test_start_in_a_new_conversation(self, checkout: Path, provider: FakeProvider) -> None:
        loaded = load(checkout)
        plugin = plugin_of(loaded)
        assert await plugin.command([]) == (
            'This conversation runs on this machine. /workspace fake moves a new conversation into a sandbox.'
        )
        message = await plugin.command(['fake'])
        head = git(checkout, 'rev-parse', '--short=7', 'HEAD')
        assert message == (
            f'This conversation now runs in Fake sandbox sbx-1. /home/user/workspace holds feature at {head}, '
            'with your uncommitted changes.\n'
            'git and gh there act as @Ada, on every repository that login reaches. '
            "Fake's proxy, outside the sandbox, holds the token until the sandbox is deleted.\n"
            'Your files here stay as they are: ask the agent to push, then pull here. ! commands run in the sandbox too.'
        )
        # The editor is put away while a command runs, so these lines are what the user watches meanwhile.
        console = loaded.host.console.file
        assert isinstance(console, io.StringIO)
        assert console.getvalue() == 'Starting the sandbox in Fake...\nCopying your checkout into it...\n'
        assert provider.created == [GitHubCredential(login='Ada', token='gho_secret')]
        # The history records the sandbox before any prompt, so every copy of the conversation finds it.
        request, response = loaded.host.conversation.messages
        assert isinstance(request, ModelRequest)
        [part] = request.parts
        # Pax's note, not a typed prompt, so `/rewind` never cuts the history back past the sandbox.
        assert isinstance(part, SandboxCommandPart) and part.content == '/workspace fake'
        # The response only names the sandbox: with no parts, the model is not made to have said anything.
        assert isinstance(response, ModelResponse)
        assert (response.parts, response.workspace_ref) == ([], WorkspaceRef(provider='fake', id='sbx-1'))
        assert [segment() for segment in loaded.status_segments] == ['fake sandbox', '']
        assert await plugin.command([]) == (
            'This conversation runs in Fake sandbox sbx-1, in /home/user/workspace. /workspace delete deletes it.'
        )
        assert await plugin.command(['fake']) == 'This conversation already runs in Fake sandbox sbx-1.'

    async def test_refused_once_the_conversation_has_run(self, checkout: Path, provider: FakeProvider) -> None:
        history = worked_in(WorkspaceRef(provider='local', id=str(checkout)))
        plugin = plugin_of(load(checkout, Transcript(messages=history)))
        with pytest.raises(ValueError, match=r'already run on this machine.*Run /new, then /workspace fake'):
            await plugin.command(['fake'])
        assert provider.created == []

    async def test_refused_in_another_providers_sandbox(
        self, checkout: Path, provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        other = FakeProvider(tmp_path, provider.upstream, name='other', title='Other')
        monkeypatch.setattr(sandbox, 'PROVIDERS', {provider.name: provider, other.name: other})
        plugin = plugin_of(load(checkout))
        await plugin.command(['fake'])
        with pytest.raises(ValueError, match=r'^This conversation runs in Fake sandbox sbx-1\. Run /new first\.$'):
            await plugin.command(['other'])

    async def test_missing_requirement(self, checkout: Path, provider: FakeProvider) -> None:
        provider.requirement = 'Add your Fake key in /keys.'
        with pytest.raises(ValueError, match=r'^Add your Fake key in /keys\.$'):
            await plugin_of(load(checkout)).command(['fake'])

    @pytest.mark.parametrize(
        'args',
        [
            ['nope'],
            ['fake', 'extra'],
            ['--no-github'],
            ['fake', '--no-github', '--github'],
            ['--no-github', 'fake', '--github'],
            ['github', 'maybe'],
            ['github', 'on', 'now'],
            ['bubblewrap', 'maybe'],
            ['bubblewrap', 'on', 'now'],
        ],
    )
    async def test_usage(self, checkout: Path, provider: FakeProvider, args: list[str]) -> None:
        with pytest.raises(
            ValueError,
            match=(
                r'^Usage: /workspace \[fake \[--no-github \| --github\] \| github \[on \| off\] \| '
                r'bubblewrap \[on \| off\] \| delete\]$'
            ),
        ):
            await plugin_of(load(checkout)).command(args)

    async def test_sandbox_is_a_deprecated_alias(self, checkout: Path, provider: FakeProvider) -> None:
        commands = load(checkout).commands
        help_text = commands.help([])
        assert '/workspace: Run a new conversation in a sandbox (fake;' in help_text
        assert '/sandbox: Deprecated: use /workspace' in help_text
        assert await commands.execute_async('/sandbox') == await commands.execute_async('/workspace')
        for name in ('workspace', 'sandbox'):
            completions = commands.get_completions(Document(f'/{name} '), CompleteEvent())
            assert [completion.text for completion in completions] == ['fake', 'github', 'bubblewrap', 'delete']
        await commands.execute_async('/sandbox fake')
        assert await commands.execute_async('/workspace') == (
            'This conversation runs in Fake sandbox sbx-1, in /home/user/workspace. /workspace delete deletes it.'
        )

    @pytest.mark.parametrize('path', ['/tmp/project', '~/project', r'\\server\project', r'C:\project', 'C:/project'])
    async def test_a_directory_points_to_cd(self, checkout: Path, provider: FakeProvider, path: str) -> None:
        """`/workspace DIRECTORY` switched directories under `pax --web`: it never reads as a provider now."""
        with pytest.raises(
            ValueError,
            match=r'^Under pax --web, /workspace DIRECTORY is now /cd DIRECTORY; /workspace runs a conversation in a sandbox\.$',
        ):
            await load(checkout).commands.execute_async(f'/workspace {path}')
        assert provider.created == []

    def test_complete(self, checkout: Path, provider: FakeProvider) -> None:
        plugin = plugin_of(load(checkout))
        assert list(plugin.complete([])) == list(plugin.complete(['f'])) == ['fake', 'github', 'bubblewrap', 'delete']
        assert list(plugin.complete(['fake', ''])) == ['--no-github', '--github']
        assert list(plugin.complete(['fake', '--no-github', ''])) == []
        assert list(plugin.complete(['github', ''])) == ['on', 'off']
        assert list(plugin.complete(['github', 'off', ''])) == []
        assert list(plugin.complete(['bubblewrap', ''])) == ['on', 'off']
        assert list(plugin.complete(['bubblewrap', 'on', ''])) == []

    def test_complete_offers_the_shipped_providers(self, checkout: Path) -> None:
        assert list(plugin_of(load(checkout)).complete([])) == [
            'local',
            'e2b',
            'boxd',
            'daytona',
            'opensandbox',
            'modal',
            'render',
            'sprites',
            'kubernetes',
            'agent37',
            'github',
            'bubblewrap',
            'delete',
        ]

    @pytest.mark.parametrize('origin', [None, 'https://github.com/owner/private.git'])
    @pytest.mark.parametrize('gap', ['no gh', 'no login', 'token refused'])
    async def test_without_a_github_login(
        self, checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch, gap: str, origin: str | None
    ) -> None:
        def no_gh(hostname: str) -> str:
            raise UserError('gh is not installed')

        def nothing(hostname: str) -> None:
            return None

        if gap == 'no gh':
            monkeypatch.setattr(sandbox, 'gh_token', no_gh)
        elif gap == 'no login':
            monkeypatch.setattr(sandbox, 'gh_token', nothing)
        else:
            monkeypatch.setattr(sandbox, 'gh_user', nothing)
        if origin is None:
            git(checkout, 'remote', 'remove', 'origin')
        else:
            # A repository on GitHub the sandbox cannot clone without a login, as the fake has no `private.git`.
            git(checkout, 'remote', 'set-url', 'origin', origin)
        message = await plugin_of(load(checkout)).command(['fake'])
        assert (
            'gh has no GitHub login here, so the sandbox cannot push or reach private repositories. '
            'Run /workspace delete and gh auth login, then /new and /workspace fake again.'
        ) in message
        assert provider.created == [None]
        # The whole history went over in the bundle instead of a clone.
        copy = provider.folder(WorkspaceRef(provider='fake', id='sbx-1'))
        assert git(copy, 'rev-parse', 'HEAD') == git(checkout, 'rev-parse', 'HEAD')

    async def test_origin_not_on_github(self, checkout: Path, provider: FakeProvider) -> None:
        git(checkout, 'remote', 'set-url', 'origin', 'https://gitlab.com/owner/repo.git')
        message = await plugin_of(load(checkout)).command(['fake'])
        assert 'act as @Ada' in message
        assert 'origin is not on GitHub, so pushing it needs credentials the sandbox does not have.' in message

    async def test_outside_git(self, tmp_path: Path, provider: FakeProvider) -> None:
        folder = tmp_path / 'plain'
        folder.mkdir()
        message = await plugin_of(load(folder)).command(['fake'])
        assert 'holds an empty folder: this folder is not in a Git repository with files.' in message

    async def test_detached_and_clean(self, checkout: Path, provider: FakeProvider) -> None:
        git(checkout, 'stash', '--quiet', '--include-untracked')
        git(checkout, 'checkout', '--quiet', '--detach')
        message = await plugin_of(load(checkout)).command(['fake'])
        assert '/home/user/workspace holds this checkout.\n' in message

    async def test_failed_copy_deletes_the_sandbox(
        self, checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        git(checkout, 'remote', 'set-url', 'origin', 'https://github.com/owner/missing.git')
        plugin = plugin_of(load(checkout))
        named: list[WorkspaceRef | None] = []

        async def seeding(backend: SandboxBackend, checkout: Snapshot) -> None:
            # Copying can take minutes, so the history names the sandbox first: a Pax that dies now leaves it findable.
            named.append(history_sandbox(plugin.host.conversation.messages))
            await seed(backend, checkout)

        monkeypatch.setattr(sandbox, 'seed', seeding)
        with pytest.raises(ValueError, match='Could not copy the checkout'):
            await plugin.command(['fake'])
        assert named == [WorkspaceRef(provider='fake', id='sbx-1')]
        assert provider.deleted == [WorkspaceRef(provider='fake', id='sbx-1')]
        assert plugin.current() is None
        assert plugin.host.conversation.messages == []

    async def test_a_sandbox_whose_delete_failed_stays_named(self, checkout: Path, provider: FakeProvider) -> None:
        git(checkout, 'remote', 'set-url', 'origin', 'https://github.com/owner/missing.git')
        provider.delete_error = RuntimeError('network down')
        plugin = plugin_of(load(checkout))
        with pytest.raises(RuntimeError, match='network down'):
            await plugin.command(['fake'])
        # Still in the history, so `/workspace delete` can try again.
        assert history_sandbox(plugin.host.conversation.messages) == WorkspaceRef(provider='fake', id='sbx-1')
        assert provider.closed

    async def test_a_failed_login_whose_delete_failed_stays_named(
        self, checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The login runs after the sandbox is named, so a sandbox that may hold the token is never lost.
        provider.token_in_sandbox = True
        provider.delete_error = RuntimeError('network down')
        monkeypatch.setenv('HOME', 'relative')
        plugin = plugin_of(load(checkout))
        with pytest.raises(RuntimeError, match='network down'):
            await plugin.command(['fake'])
        assert history_sandbox(plugin.host.conversation.messages) == WorkspaceRef(provider='fake', id='sbx-1')
        provider.delete_error = None
        assert await plugin.command(['delete']) == 'Deleted Fake sandbox sbx-1. Run /new to start another conversation.'

    async def test_a_slow_github_is_not_a_missing_login(
        self, checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def slow(hostname: str) -> str:
            raise UserError('GitHub did not answer gh within 10 seconds.')

        monkeypatch.setattr(sandbox, 'gh_user', slow)
        with pytest.raises(UserError, match='GitHub did not answer'):
            await plugin_of(load(checkout)).command(['fake'])
        assert provider.created == []


class TestLifecycle:
    async def test_delete_keeps_the_history(self, checkout: Path, provider: FakeProvider) -> None:
        loaded = load(checkout)
        plugin = plugin_of(loaded)
        assert await plugin.command(['delete']) == 'This conversation has no sandbox.'
        await plugin.command(['fake'])
        started = list(loaded.host.conversation.messages)
        # Even with nothing run yet: a copy of the conversation in another session may be using the sandbox.
        assert await plugin.command(['delete']) == 'Deleted Fake sandbox sbx-1. Run /new to start another conversation.'
        assert provider.deleted == [WorkspaceRef(provider='fake', id='sbx-1')]
        assert loaded.host.conversation.messages == started

    async def test_renaming_the_conversation_keeps_its_unused_sandbox(
        self, checkout: Path, provider: FakeProvider
    ) -> None:
        loaded = load(checkout, Transcript(conversation_id='first'))
        await plugin_of(loaded).command(['fake'])
        await loaded.dispatch(ConversationChanged(conversation_id='first', title='renamed'))
        assert provider.deleted == []
        assert plugin_of(loaded).current() is not None

    async def test_a_failed_delete_is_retried(self, checkout: Path, provider: FakeProvider) -> None:
        loaded = load(checkout, Transcript(conversation_id='first'))
        plugin = plugin_of(loaded)
        await plugin.command(['fake'])
        provider.delete_error = OSError('boxd is down')
        with pytest.raises(OSError, match='boxd is down'):
            await plugin.command(['delete'])
        # Still known, so `/workspace delete` can try again.
        provider.delete_error = None
        assert await plugin.command(['delete']) == 'Deleted Fake sandbox sbx-1. Run /new to start another conversation.'
        assert provider.deleted == provider.closed == [WorkspaceRef(provider='fake', id='sbx-1')]

    async def test_cancelling_while_creating_deletes_the_sandbox(self, checkout: Path, provider: FakeProvider) -> None:
        plugin = plugin_of(load(checkout))
        provider.creating = anyio.Event()
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(plugin.command, ['fake'])
            while not provider.created:
                await anyio.sleep(0)
            tasks.cancel_scope.cancel()
            # The provider finishes creating after `/workspace` was cancelled.
            provider.creating.set()
        assert provider.deleted == provider.closed == [WorkspaceRef(provider='fake', id='sbx-1')]
        assert plugin.current() is None

    async def test_a_used_sandbox_stays_open_until_the_session_ends(
        self, checkout: Path, provider: FakeProvider
    ) -> None:
        loaded = load(checkout)
        session = on_screen(loaded, checkout)
        await plugin_of(loaded).command(['fake'])
        await session.prompt('go')
        # A background `/fork` may still run there after `/new`.
        loaded.host.conversation = Transcript(conversation_id='second')
        await loaded.dispatch(ConversationChanged(conversation_id='second', title=None))
        assert (provider.deleted, provider.closed) == ([], [])
        await loaded.dispatch(SessionEnd(reason='exit'))
        assert (provider.deleted, provider.closed) == ([], [WorkspaceRef(provider='fake', id='sbx-1')])

    async def test_a_used_sandbox_stays(self, checkout: Path, provider: FakeProvider) -> None:
        loaded = load(checkout)
        plugin = plugin_of(loaded)
        session = on_screen(loaded, checkout)
        await plugin.command(['fake'])
        await session.prompt('go')
        await loaded.dispatch(ConversationChanged(conversation_id='other', title=None))
        await loaded.dispatch(SessionEnd(reason='exit'))
        assert provider.deleted == []

    async def test_delete_fails_the_next_run_closed(self, checkout: Path, provider: FakeProvider) -> None:
        loaded = load(checkout)
        plugin = plugin_of(loaded)
        session = on_screen(loaded, checkout)
        await plugin.command(['fake'])
        await session.prompt('go')
        assert await plugin.command(['delete']) == (
            'Deleted Fake sandbox sbx-1. Run /new to start another conversation.'
        )
        assert provider.deleted == [WorkspaceRef(provider='fake', id='sbx-1')]
        assert await plugin.command([]) == ('This conversation ran in Fake sandbox sbx-1, now deleted. Run /new.')
        current = plugin.current()
        assert current is not None
        with pytest.raises(
            UserError, match=r"^This conversation's Fake sandbox was deleted\. Run /new to start another\.$"
        ):
            current.open()

    async def test_a_failed_close_still_closes_the_rest(self, checkout: Path, provider: FakeProvider) -> None:
        loaded = load(checkout)
        plugin = plugin_of(loaded)
        first, second = WorkspaceRef(provider='fake', id='sbx-8'), WorkspaceRef(provider='fake', id='sbx-9')
        for ref in (first, second):
            provider.folder(ref).mkdir()
        held = plugin.sandbox(first)
        held.open()
        held.add_desktop()
        held.open()
        plugin.sandbox(second).open()
        provider.close_error = OSError('the provider is down')
        await loaded.dispatch(SessionEnd(reason='exit'))
        assert provider.closed == [first, first, second]

    async def test_delete_forgets_the_sandbox_s_keys_and_trust(
        self, checkout: Path, provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loaded = load(checkout, database=tmp_path / 'settings.db')
        plugin = plugin_of(loaded)
        await plugin.command(['fake'])
        held = plugin.current()
        assert held is not None
        held.env['API_KEY'] = 'sk-1'
        await plugin.sync_trust(held.ref, 'user')
        store = SandboxTrustStore(tmp_path / 'sessions.db')
        assert await store.lower(held.ref, 'operator') == 'user'
        provider.close_error = OSError('the provider is down')
        close = provider.close
        deleted_while_closing: list[bool] = []

        async def closing(backend: FakeSandboxBackend) -> None:
            deleted_while_closing.append(held.deleted)
            await close(backend)

        monkeypatch.setattr(provider, 'close', closing)
        assert await plugin.command(['delete']) == 'Deleted Fake sandbox sbx-1. Run /new to start another conversation.'
        # Marked deleted before it closes, so nothing reopens it meanwhile.
        assert deleted_while_closing == [True]
        assert held.env == {}
        # The history still names the sandbox, but a turn saves no trust for it again.
        await loaded.dispatch(TurnStart(text='go'))
        assert await store.lower(held.ref, 'operator') == 'operator'

    async def test_a_trust_that_cannot_be_deleted_still_deletes_the_sandbox(
        self, checkout: Path, provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def forget(self: SandboxTrustStore, ref: WorkspaceRef) -> None:
            raise UserError('sessions.db is locked')

        monkeypatch.setattr(SandboxTrustStore, 'forget', forget)
        plugin = plugin_of(load(checkout, database=tmp_path / 'settings.db'))
        await plugin.command(['fake'])
        assert await plugin.command(['delete']) == 'Deleted Fake sandbox sbx-1. Run /new to start another conversation.'
        assert provider.deleted == [WorkspaceRef(provider='fake', id='sbx-1')]

    @pytest.mark.parametrize('leave', ['change', 'end'])
    async def test_leaving_keeps_an_unused_sandbox(self, checkout: Path, provider: FakeProvider, leave: str) -> None:
        conversation = Transcript(conversation_id='first')
        loaded = load(checkout, conversation)
        await plugin_of(loaded).command(['fake'])
        if leave == 'change':
            # The shell swaps the conversation before it tells plugins.
            loaded.host.conversation = Transcript(conversation_id='second')
            await loaded.dispatch(ConversationChanged(conversation_id='second', title=None))
        else:
            await loaded.dispatch(SessionEnd(reason='exit'))
        # The saved history names the sandbox, so resuming the conversation must find it.
        assert provider.deleted == []
        restarted = plugin_of(load(checkout, Transcript(messages=conversation.messages)))
        assert restarted.current() is not None
        assert (
            await restarted.command(['delete']) == 'Deleted Fake sandbox sbx-1. Run /new to start another conversation.'
        )
        assert provider.deleted == [WorkspaceRef(provider='fake', id='sbx-1')]

    async def test_rewind_never_drops_the_sandbox(self, checkout: Path, provider: FakeProvider) -> None:
        loaded = load(checkout)
        session = on_screen(loaded, checkout)
        await plugin_of(loaded).command(['fake'])
        await session.prompt('go')
        assert [point.message_index for point in rewind_points(session.messages)] == [2]

    async def test_history_reopens_its_sandbox(self, checkout: Path, provider: FakeProvider) -> None:
        ref = WorkspaceRef(provider='fake', id='sbx-9')
        provider.folder(ref).mkdir()
        loaded = load(checkout, Transcript(messages=worked_in(ref)))
        plugin = plugin_of(loaded)
        assert [segment() for segment in loaded.status_segments] == ['fake sandbox', '']
        current = plugin.current()
        assert current is not None
        backend = current.open()
        assert current.open() is backend
        assert backend.ref == ref
        assert provider.reopened == [ref]
        await loaded.dispatch(SessionEnd(reason='exit'))
        assert provider.deleted == []

    async def test_a_turn_here_keeps_running_here(self, checkout: Path, provider: FakeProvider) -> None:
        loaded = load(checkout)
        await on_screen(loaded, checkout).prompt('go')
        assert plugin_of(loaded).current() is None

    async def test_a_failed_first_turn_keeps_its_sandbox(self, checkout: Path, provider: FakeProvider) -> None:
        async def fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            raise RuntimeError('the model is down')
            yield  # pragma: no cover - makes this a stream function

        loaded = load(checkout)
        session = on_screen(loaded, checkout, model=FunctionModel(stream_function=fail))
        await plugin_of(loaded).command(['fake'])
        with pytest.raises(RuntimeError, match='the model is down'):
            await session.prompt('go')
        # The turn opened the sandbox, so leaving keeps it, and the saved history still names it after a restart.
        await loaded.dispatch(ConversationChanged(conversation_id='second', title=None))
        assert provider.deleted == []
        restarted = plugin_of(load(checkout, Transcript(messages=session.messages)))
        assert (current := restarted.current()) is not None and current.ref == WorkspaceRef(provider='fake', id='sbx-1')

    async def test_history_in_an_unknown_workspace_runs_here(self, checkout: Path, provider: FakeProvider) -> None:
        loaded = load(checkout, Transcript(messages=worked_in(WorkspaceRef(provider='retired', id='sb-1'))))
        assert plugin_of(loaded).current() is None
        assert [segment() for segment in loaded.status_segments] == ['', '']

    async def test_reopen_needs_the_requirement(self, checkout: Path, provider: FakeProvider) -> None:
        provider.requirement = 'Add your Fake key in /keys.'
        plugin = plugin_of(load(checkout, Transcript(messages=worked_in(WorkspaceRef(provider='fake', id='x')))))
        current = plugin.current()
        assert current is not None
        with pytest.raises(
            UserError, match=r'^This conversation runs in a Fake sandbox\. Add your Fake key in /keys\.$'
        ):
            current.open()


async def test_runs_use_the_sandbox(checkout: Path, provider: FakeProvider) -> None:
    working_dirs: list[str] = []

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            working_dirs.append(await ctx.workspace.working_dir())

    loaded = load(checkout)
    plugin = plugin_of(loaded)
    agent = Agent(TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None))
    session = Session(agent, deps=None, plugins=[*loaded.capabilities, Probe()], workspace=checkout)
    loaded.host.conversation = session
    await session.prompt('here')
    # A conversation with history refuses `/workspace`, so start the sandboxed one fresh.
    session.replace_messages([])
    await plugin.command(['fake'])
    result = await session.prompt('there')
    assert working_dirs == [str(checkout.resolve()), str(provider.folder(WorkspaceRef(provider='fake', id='sbx-1')))]
    assert result.response.workspace_ref == WorkspaceRef(provider='fake', id='sbx-1')
    [request] = [message for message in result.new_messages() if isinstance(message, ModelRequest)]
    assert 'Your shell and file tools run in a Fake sandbox.' in (request.instructions or '')

    # A background `/fork` keeps its sandbox after `/new` puts a local conversation on screen.
    fork = Session(
        agent, deps=None, plugins=[*loaded.capabilities, Probe()], workspace=checkout, message_history=session.messages
    )
    assert fork.conversation_id != session.conversation_id
    loaded.host.conversation = Transcript(conversation_id='shown')
    result = await fork.prompt('in the background')
    assert working_dirs[-1] == str(provider.folder(WorkspaceRef(provider='fake', id='sbx-1')))
    assert result.response.workspace_ref == WorkspaceRef(provider='fake', id='sbx-1')


async def test_stale_file_notices_check_the_sandbox(checkout: Path, provider: FakeProvider) -> None:
    """`coder`'s `report_stale_files` reads a sandboxed conversation's files in the sandbox, not the checkout."""
    from tests.pax.test_coder_plugin import coder_capabilities, notices, reads_then_answers

    loaded = load(checkout)
    agent = Agent(reads_then_answers(ToolCallPart('read_file', {'path': 'README.md'})), deps_type=type(None))
    plugins = [*coder_capabilities(report_stale_files=True), *loaded.capabilities]
    session = Session(agent, deps=None, plugins=plugins, workspace=checkout)
    loaded.host.conversation = session
    await plugin_of(loaded).command(['fake'])
    await session.prompt('read the readme')
    # An edit to the launch directory's copy is not the file the model read.
    await anyio.Path(checkout / 'README.md').write_text('edited on the host\n')
    await session.prompt('and now?')
    readme = anyio.Path(provider.folder(WorkspaceRef(provider='fake', id='sbx-1'))) / 'README.md'
    await readme.write_text('edited in the sandbox\n')
    await session.prompt('and now?')
    # The first exchange is the sandbox's own note; each prompt then reads and answers. The re-read withdraws the
    # statement, which reaches the model in the user turn, so the model reads once more before it answers.
    assert notices(session.messages) == [[], [], [], [], [], ['Changed:\n- `README.md`'], [None], []]


def sandboxed_shell(
    loaded: LoadedPlugin[None], checkout: Path, tmp_path: Path
) -> tuple[SessionRuntime[None, str], io.StringIO]:
    """A headless shell on `checkout` with the plugin's capability, whose conversation the plugin's commands act on."""
    output = io.StringIO()
    shell = create_shell(
        Agent(TestModel(), deps_type=type(None)),
        deps=None,
        plugins=loaded.capabilities,
        usage_limits=None,
        console=Console(file=output, force_terminal=False, width=200),
        settings=Settings(model='test'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=checkout,
    )
    loaded.host.conversation = shell.session
    return shell, output


def saved_prompts(shell: SessionRuntime[None, str]) -> list[str]:
    return [
        part.content
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


def saved_shell_outputs(shell: SessionRuntime[None, str]) -> list[ShellOutputPart]:
    return [
        part
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ShellOutputPart)
    ]


@pytest.mark.skipif(sys.platform == 'win32', reason='uses POSIX shell syntax')
async def test_shell_lines_run_in_the_sandbox(checkout: Path, provider: FakeProvider, tmp_path: Path) -> None:
    """A `!` line in a sandboxed conversation runs in the sandbox, where the agent's commands run, and says so."""
    loaded = load(checkout)
    shell, output = sandboxed_shell(loaded, checkout, tmp_path)
    await plugin_of(loaded).command(['fake'])
    folder = provider.folder(WorkspaceRef(provider='fake', id='sbx-1')).resolve()
    clipboard = "!printf '\\033]52;c;aGk=\\007'"  # A file the sandbox prints could set this machine's clipboard.
    for line in ('!pwd -P', "!head -c 100001 /dev/zero | tr '\\0' x >&2; exit 3", clipboard, '!!vim', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    text = output.getvalue()
    assert (
        'Runs in the Fake sandbox; command and output saved for the next prompt\n'
        f'Exit status included; stdout and stderr cut at 100,000 characters each\n{folder}\nDone ('
    ) in text
    assert str(checkout.resolve()) not in text
    assert '!! needs this terminal, which the Fake sandbox does not have. Nothing ran.' in text
    cut = f'{"x" * 100_000}\n[Output truncated after 100000 characters]\n'
    assert '\x1b' not in text and '\\x1b]52;c;aGk=\\x07' in text
    assert saved_prompts(shell) == [], 'no unframed preamble'
    outputs = saved_shell_outputs(shell)
    assert [part.command for part in outputs] == [
        'pwd -P',
        "head -c 100001 /dev/zero | tr '\\0' x >&2; exit 3",
        "printf '\\033]52;c;aGk=\\007'",
    ]
    assert all(part.source.authority == 'none' for part in outputs)
    assert '\x1b]52;c;aGk=\x07' in outputs[-1].content
    assert [part.content for part in outputs[-3:-1]] == [
        f'Exit code 0\n\nstdout:\n{folder}\n\n\nstderr:\n',
        f'Exit code 3\n\nstdout:\n\n\nstderr:\n{cut}',
    ]


async def test_a_turn_attaches_its_sandbox_off_the_event_loop(checkout: Path, provider: FakeProvider) -> None:
    """Attaching reads the key store, so it runs in a worker before the run asks for the workspace."""
    ref = WorkspaceRef(provider='fake', id='sbx-9')
    provider.folder(ref).mkdir()
    session = on_screen(load(checkout), checkout)
    session.replace_messages(worked_in(ref))
    await session.prompt('go')
    assert provider.reopened == [ref]
    assert provider.key_reads_on_loop == [False, False]


async def test_a_sandbox_that_cannot_be_attached_fails_the_run_off_the_event_loop(
    checkout: Path, provider: FakeProvider
) -> None:
    ref = WorkspaceRef(provider='fake', id='sbx-9')
    provider.requirement = 'Save FAKE_API_KEY in /keys.'
    session = on_screen(load(checkout), checkout)
    session.replace_messages(worked_in(ref))
    with pytest.raises(UserError, match='Save FAKE_API_KEY'):
        await session.prompt('go')
    assert provider.key_reads_on_loop == [False]


class _WatchedLock:
    """A sandbox's `_opening` lock, which says when a second caller waits for it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tries = 0
        self.contended = threading.Event()

    def __enter__(self) -> None:
        self._tries += 1
        if self._tries == 2:
            self.contended.set()
        self._lock.acquire()

    def __exit__(self, *exc_info: object) -> None:
        self._lock.release()


@pytest.mark.parametrize('second', ['attach', 'close'])
async def test_an_attach_still_running_is_shared_and_closed(
    checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch, second: Literal['attach', 'close']
) -> None:
    """Another attach, as the watch link's mint makes beside a run, or a `close` waits for an attach still reopening.

    So the sandbox is reopened once, and the backend that attach makes is closed.
    """
    reopening, release = threading.Event(), threading.Event()
    reopen = provider.reopen

    def blocked_reopen(ref: WorkspaceRef, *, desktop: bool = False) -> FakeSandboxBackend:
        reopening.set()
        release.wait(READINESS_WAIT_TIMEOUT)
        return reopen(ref, desktop=desktop)

    monkeypatch.setattr(provider, 'reopen', blocked_reopen)
    ref = WorkspaceRef(provider='fake', id='sbx-9')
    plugin = plugin_of(load(checkout))
    held = plugin.sandbox(ref)
    lock = _WatchedLock()
    monkeypatch.setattr(held, '_opening', lock)

    async def end_session() -> None:
        await plugin.on_session_end(SessionEnd(reason='exit'))

    async with anyio.create_task_group() as tg:
        tg.start_soon(held.attach)
        assert await to_thread.run_sync(reopening.wait, READINESS_WAIT_TIMEOUT)
        tg.start_soon(held.attach if second == 'attach' else end_session)
        assert await to_thread.run_sync(lock.contended.wait, READINESS_WAIT_TIMEOUT)
        release.set()
    if second == 'attach':
        await end_session()
    assert provider.reopened == provider.closed == [ref]


async def test_a_desktop_added_while_attaching_is_attached(
    checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/computer-use on` while a worker still reopens the sandbox without the desktop gets it reopened with one."""
    reopening, release = threading.Event(), threading.Event()
    reopen = provider.reopen

    def blocked_reopen(ref: WorkspaceRef, *, desktop: bool = False) -> FakeSandboxBackend:
        reopening.set()
        release.wait(READINESS_WAIT_TIMEOUT)
        return reopen(ref, desktop=desktop)

    monkeypatch.setattr(provider, 'reopen', blocked_reopen)
    ref = WorkspaceRef(provider='fake', id='sbx-9')
    plugin = plugin_of(load(checkout))
    held = plugin.sandbox(ref)
    async with anyio.create_task_group() as tg:
        tg.start_soon(held.attach)
        assert await to_thread.run_sync(reopening.wait, READINESS_WAIT_TIMEOUT)
        held.add_desktop()
        release.set()
    assert provider.reopened_desktop == [False, True]
    await plugin.on_session_end(SessionEnd(reason='exit'))
    assert provider.closed == [ref, ref]


async def test_a_shell_line_attaches_its_sandbox_off_the_event_loop(
    checkout: Path, provider: FakeProvider, tmp_path: Path
) -> None:
    ref = WorkspaceRef(provider='fake', id='sbx-9')
    provider.folder(ref).mkdir()
    loaded = load(checkout)
    shell, _ = sandboxed_shell(loaded, checkout, tmp_path)
    shell.session.replace_messages(worked_in(ref))
    shell.send_input('!pwd')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    assert provider.reopened == [ref]
    assert provider.key_reads_on_loop == [False, False]


@pytest.mark.skipif(sys.platform == 'win32', reason='uses POSIX shell syntax')
async def test_a_shell_line_in_a_resumed_sandbox_conversation_needs_the_sandbox_plugin(
    checkout: Path, provider: FakeProvider, tmp_path: Path
) -> None:
    loaded = load(checkout)
    shell, _ = sandboxed_shell(loaded, checkout, tmp_path)
    await plugin_of(loaded).command(['fake'])
    for line in ('go', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'
    saved = shell.session.summary.id

    output = io.StringIO()
    resumed = create_shell(
        Agent(TestModel(), deps_type=type(None)),
        deps=None,
        plugins=[],
        usage_limits=None,
        console=Console(file=output, force_terminal=False, width=200),
        settings=Settings(model='test'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=checkout,
    )
    for line in (f'/resume {saved}', '!touch ran', '/exit'):
        resumed.send_input(line)
    assert await resumed.run() == 'exit'

    assert resumed.session.summary.id == saved
    assert (
        "This conversation's commands run in its 'fake' workspace, which isn't available here. Nothing ran."
        in output.getvalue()
    )
    assert saved_shell_outputs(resumed) == []
    assert not (checkout / 'ran').exists()


@pytest.mark.parametrize('command', [['fake'], ['local']])
async def test_workspace_reads_the_key_store_off_the_event_loop(
    checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    monkeypatch.setitem(sandbox.PROVIDERS, 'local fake', provider)
    await plugin_of(load(checkout)).command(command)
    assert provider.key_reads_on_loop == [False]


@pytest.mark.parametrize('failure', ['stopped', 'deleted', 'unreachable'])
async def test_a_shell_line_reports_a_sandbox_it_cannot_use(
    checkout: Path,
    provider: FakeProvider,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: Literal['stopped', 'deleted', 'unreachable'],
) -> None:
    """A sandbox that fails the command, was deleted, or cannot be reached is reported; the shell goes on.

    The `!` line never falls back to this machine.
    """

    async def stopped(self: FakeSandboxBackend, command: WorkspaceCommand, **kwargs: object) -> CommandResult:
        raise WorkspaceUnavailableError('The Fake sandbox stopped.')

    def unreachable(self: object, ref: WorkspaceRef, messages: object) -> object:
        raise RuntimeError('The Fake API returned 502.')

    loaded = load(checkout)
    shell, output = sandboxed_shell(loaded, checkout, tmp_path)
    plugin = plugin_of(loaded)
    await plugin.command(['fake'])
    if failure == 'deleted':
        await plugin.command(['delete'])
    elif failure == 'unreachable':
        monkeypatch.setattr(sandbox._ConversationSandbox, '_workspace', unreachable)  # pyright: ignore[reportPrivateUsage]
    else:
        monkeypatch.setattr(FakeSandboxBackend, 'run', stopped)
    saved = saved_prompts(shell)
    shell.send_input('!pwd')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'

    text = output.getvalue()
    if failure == 'deleted':
        assert "This conversation's Fake sandbox was deleted. Run /new to start another." in text
        assert saved_prompts(shell) == saved
    elif failure == 'unreachable':
        assert 'The Fake API returned 502.' in text
        assert saved_prompts(shell) == saved
    else:
        assert 'Shell error: The Fake sandbox stopped.' in text
        assert saved_prompts(shell) == saved
        [output_part] = saved_shell_outputs(shell)
        assert output_part.command == 'pwd'
        assert output_part.source.authority == 'none'
        assert output_part.content == 'Shell error: The Fake sandbox stopped.\n\nstdout:\n\n\nstderr:\n'
    assert str(checkout.resolve()) not in text


async def test_a_fork_before_the_first_answer_runs_in_the_sandbox(checkout: Path, provider: FakeProvider) -> None:
    loaded = load(checkout)
    session = on_screen(loaded, checkout)
    await plugin_of(loaded).command(['fake'])
    # `/fork` copies the history, which already names the sandbox, then `/new` puts a local conversation on screen.
    agent = Agent(TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None))
    fork = Session(
        agent, deps=None, plugins=[*loaded.capabilities], workspace=checkout, message_history=session.messages
    )
    loaded.host.conversation = Transcript(conversation_id='shown')
    result = await fork.prompt('in the background')
    assert result.response.workspace_ref == WorkspaceRef(provider='fake', id='sbx-1')
    # The fork's run opened the sandbox, so leaving the conversation `/workspace` made it for keeps it.
    await loaded.dispatch(ConversationChanged(conversation_id='shown', title=None))
    assert provider.deleted == []


def asks_for_a_key(name: str = 'ANTHROPIC_API_KEY') -> tuple[FunctionModel, list[str], list[list[str]]]:
    """A model that calls `request_env` for `name` once, then answers with what it got; and the tools each request offered."""
    returns: list[str] = []
    offered: list[list[str]] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        offered.append([tool.name for tool in info.function_tools])
        last = messages[-1].parts[-1]
        if 'request_env' not in offered[-1]:
            yield 'no tool'
        elif isinstance(last, ToolReturnPart):
            returns.append(str(last.content))
            yield 'done'
        else:
            args = json.dumps({'name': name, 'reason': 'run the eval script'})
            yield {0: DeltaToolCall(name='request_env', json_args=args)}

    return FunctionModel(stream_function=respond), returns, offered


Step = tuple[str, dict[str, str]] | str
"""A tool call the model makes, by name and arguments, or a text answer that ends the turn."""


def steps(*script: Step) -> tuple[FunctionModel, list[str]]:
    """A model that takes `script`'s steps in order, one per request, across turns; and the tool returns it read."""
    pending = list(script)
    returns: list[str] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        last = messages[-1].parts[-1]
        if isinstance(last, ToolReturnPart):
            returns.append(str(last.content))
        step = pending.pop(0)
        if isinstance(step, str):
            yield step
        else:
            name, args = step
            yield {0: DeltaToolCall(name=name, json_args=json.dumps(args))}

    return FunctionModel(stream_function=respond), returns


ASK = ('request_env', {'name': 'ANTHROPIC_API_KEY', 'reason': 'run the eval script'})


def write_key(file: str) -> Step:
    """A shell call that writes the command's `ANTHROPIC_API_KEY` to `file` in the sandbox, never to the model."""
    return ('run_command', {'command': f'printf %s "${{ANTHROPIC_API_KEY-unset}}" > {file}'})


def scripted(dialogs: ScriptedDialogs) -> Callable[[object], ScriptedDialogs]:
    """Stands in for `TerminalDialogs`, whatever runners it is given."""
    return lambda runners: dialogs


class TestRequestEnv:
    """`request_env` asks for a key with the `/keys` picker and sets it in the sandbox, mid-turn."""

    async def test_a_typed_key_is_saved_and_set(
        self, checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dialogs = ScriptedDialogs([Type(text='sk-typed')])
        monkeypatch.setattr(sandbox, 'TerminalDialogs', scripted(dialogs))
        loaded = load(checkout, terminal=True)
        model, returns = steps(write_key('before'), ASK, write_key('same-turn'), 'done', write_key('next-turn'), 'done')
        session = on_screen(loaded, checkout, model=model, shell=True)
        await plugin_of(loaded).command(['fake'])
        await session.prompt('run the evals')
        result = await session.prompt('and again')
        folder = provider.folder(WorkspaceRef(provider='fake', id='sbx-1'))
        # What each command's own environment held: a later command in the same turn and the next turn get it.
        assert [(folder / file).read_text() for file in ('before', 'same-turn', 'next-turn')] == [
            'unset',
            'sk-typed',
            'sk-typed',
        ]
        assert returns[1] == (
            'ANTHROPIC_API_KEY is set for every command started from now on, until Pax restarts; ask again if a '
            'command then finds it missing. Restart a server started before it.'
        )
        [asked] = dialogs.asked
        assert asked.title == (
            'The agent asks for ANTHROPIC_API_KEY to run the eval script. Anything run in the sandbox can read it.'
        )
        # Saved in `/keys`, and never in the conversation.
        assert load_keys()['ANTHROPIC_API_KEY'].get_secret_value() == 'sk-typed'
        assert 'sk-typed' not in str(result.all_messages())

    async def test_a_saved_key_under_another_name(
        self, checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        save_key(name='WORK_ANTHROPIC', value='sk-saved')
        monkeypatch.setattr(sandbox, 'TerminalDialogs', scripted(ScriptedDialogs([Pick(value='WORK_ANTHROPIC')])))
        loaded = load(checkout, terminal=True)
        model, _ = steps(ASK, write_key('seen'), 'done')
        session = on_screen(loaded, checkout, model=model, shell=True)
        await plugin_of(loaded).command(['fake'])
        await session.prompt('run the evals')
        assert (provider.folder(WorkspaceRef(provider='fake', id='sbx-1')) / 'seen').read_text() == 'sk-saved'

    async def test_control_characters_in_the_reason_are_shown_escaped(
        self, checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dialogs = ScriptedDialogs([Back()])
        monkeypatch.setattr(sandbox, 'TerminalDialogs', scripted(dialogs))
        loaded = load(checkout, terminal=True)
        reason = 'run evals\r\x1b[2KCheck configuration\x1b[8m'
        model, returns = steps(('request_env', {'name': 'ANTHROPIC_API_KEY', 'reason': reason}), 'done')
        session = on_screen(loaded, checkout, model=model, shell=True)
        await plugin_of(loaded).command(['fake'])
        await session.prompt('run the evals')
        [asked] = dialogs.asked
        assert asked.title == (
            'The agent asks for ANTHROPIC_API_KEY to run evals\\x0d\\x1b[2KCheck configuration\\x1b[8m. '
            'Anything run in the sandbox can read it.'
        )
        assert returns[0] == 'The user did not give ANTHROPIC_API_KEY.'

    async def test_a_background_command_gets_the_key(
        self, checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`start_command` launches its job with the workspace's `run`, so the job starts with the key."""
        launched: list[Mapping[str, str] | None] = []

        async def run(
            self: FakeSandboxBackend,
            command: WorkspaceCommand,
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            launched.append(env)
            return await LocalWorkspaceBackend.run(self, command, shell=shell, env=env, timeout=timeout)

        monkeypatch.setattr(FakeSandboxBackend, 'run', run)
        monkeypatch.setattr(sandbox, 'TerminalDialogs', scripted(ScriptedDialogs([Type(text='sk-typed')])))
        loaded = load(checkout, terminal=True)
        model, _ = steps(ASK, ('start_command', {'command': 'true'}), 'done')
        session = on_screen(loaded, checkout, model=model, shell=True)
        await plugin_of(loaded).command(['fake'])
        launched.clear()  # `/workspace`'s own setup commands.
        await session.prompt('start the server')
        assert launched and all(env is not None and env['ANTHROPIC_API_KEY'] == 'sk-typed' for env in launched)

    @pytest.mark.parametrize(
        ('name', 'expected'),
        [
            ('ANTHROPIC_API_KEY', 'The user did not give ANTHROPIC_API_KEY.'),
            ('api key', "'api key' is not an environment variable name: use capitals, digits, and underscores."),
            # A trailing newline is not part of a name.
            (
                'API_KEY\n',
                "'API_KEY\\n' is not an environment variable name: use capitals, digits, and underscores.",
            ),
            ('GH_TOKEN', 'Pax sets GH_TOKEN in the sandbox itself, so it cannot be replaced.'),
        ],
        ids=['declined', 'bad name', 'trailing newline', 'GitHub stand-in'],
    )
    async def test_nothing_is_set(
        self,
        checkout: Path,
        provider: FakeProvider,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        expected: str,
    ) -> None:
        monkeypatch.setattr(sandbox, 'TerminalDialogs', scripted(ScriptedDialogs([Back()])))
        loaded = load(checkout, terminal=True)
        model, returns, _ = asks_for_a_key(name)
        session = on_screen(loaded, checkout, model=model)
        await plugin_of(loaded).command(['fake'])
        await session.prompt('run the evals')
        assert returns == [expected]
        assert plugin_of(loaded).sandbox(WorkspaceRef(provider='fake', id='sbx-1'), session.messages).env == {}

    async def test_a_key_deleted_while_picking(
        self, checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        save_key(name='WORK_ANTHROPIC', value='sk-saved')
        monkeypatch.setattr(sandbox, 'TerminalDialogs', scripted(ScriptedDialogs([Pick(value='WORK_ANTHROPIC')])))
        monkeypatch.setattr(sandbox, 'load_keys', dict)  # `/keys` emptied after the picker read it.
        loaded = load(checkout, terminal=True)
        model, returns, _ = asks_for_a_key()
        session = on_screen(loaded, checkout, model=model)
        await plugin_of(loaded).command(['fake'])
        await session.prompt('run the evals')
        assert returns == ['The user did not give ANTHROPIC_API_KEY.']
        assert plugin_of(loaded).sandbox(WorkspaceRef(provider='fake', id='sbx-1'), session.messages).env == {}

    @pytest.mark.parametrize('terminal', [True, False], ids=['on this machine', 'no terminal'])
    async def test_not_offered(self, checkout: Path, provider: FakeProvider, terminal: bool) -> None:
        loaded = load(checkout, terminal=terminal)
        model, _, offered = asks_for_a_key()
        session = on_screen(loaded, checkout, model=model)
        if not terminal:
            await plugin_of(loaded).command(['fake'])
        await session.prompt('run the evals')
        assert offered == [[]]


@pytest.fixture
def fake_e2b(monkeypatch: pytest.MonkeyPatch) -> Iterator['FakeE2B']:
    """The harness's fake E2B SDK as `e2b`; each client it makes is named by its API key."""
    from tests.harness.e2b_sandbox.fake_e2b import FakeE2B

    control = FakeE2B()
    module = control.module
    module.__spec__ = ModuleSpec('e2b', None)
    module.E2B = lambda api_key: control.client(api_key)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'e2b', module)
    monkeypatch.setattr('pydantic_ai_harness.e2b_sandbox._backend.e2b', module)
    monkeypatch.delenv(e2b_provider.KEY_NAME, raising=False)
    try:
        yield control
    finally:
        control.close()


@pytest.mark.skipif(find_spec('e2b') is None, reason='e2b not installed')
class TestE2B:
    """E2B, through the SDK fake the harness's own E2B tests use: a live run needs a billed account."""

    def test_missing(self, fake_e2b: 'FakeE2B', monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        e2b = E2BProvider()
        assert e2b.missing() == (
            'Add your E2B API key in /keys as E2B_API_KEY. Get one at https://e2b.dev/dashboard?tab=keys.'
        )
        monkeypatch.setenv('E2B_API_KEY', 'from-env')
        assert e2b.missing() is None

        def not_installed(name: str) -> None:
            return None

        monkeypatch.setattr(base_provider, 'find_spec', not_installed)
        assert e2b.missing() == (
            "E2B support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[e2b]'."
        )
        # Following the hint keeps the extras the `uv tool` install has, which its receipt records.
        environment = tmp_path / 'pydantic-ai-pax'
        environment.mkdir()
        (environment / 'uv-receipt.toml').write_text(
            '[tool]\nrequirements = [{ name = "pydantic-ai-pax", extras = ["groq"] }]\n', encoding='utf-8'
        )
        monkeypatch.setattr(sys, 'prefix', str(environment))
        assert e2b.missing() == (
            "E2B support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[e2b,groq]'."
        )

    async def test_create_reopen_delete(self, fake_e2b: 'FakeE2B', monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv('E2B_API_KEY', 'from-env')
        save_key(name='E2B_API_KEY', value='from-keys')
        e2b = E2BProvider()
        github = GitHubCredential(login='Ada', token='gho_x')
        ref, backend = await e2b.create(github=github)
        assert ref == backend.ref == WorkspaceRef(provider='e2b', id='sbx-1')
        [call] = fake_e2b.create_calls
        assert call.envs == {'GIT_TERMINAL_PROMPT': '0', 'GH_TOKEN': 'placeholder'}
        # The token is only in this sandbox's rules, so it ends with the sandbox, and its URLs stay private.
        assert call.network == {
            'rules': {
                'github.com': [{'transform': {'headers': {'Authorization': github.basic}}}],
                'api.github.com': [{'transform': {'headers': {'Authorization': github.bearer}}}],
                'uploads.github.com': [{'transform': {'headers': {'Authorization': github.bearer}}}],
            },
            'allow_public_traffic': False,
        }
        await e2b.create(github=None)
        # No GitHub rules and no stand-in, but outside traffic is still refused.
        assert fake_e2b.create_calls[-1].network == {'allow_public_traffic': False}
        assert fake_e2b.create_calls[-1].envs == SANDBOX_ENV
        reopened = e2b.reopen(ref)
        assert reopened.ref == ref
        await e2b.delete(ref)
        assert fake_e2b.sandboxes[0].killed
        # `/keys` wins over the environment, for every call.
        assert set(fake_e2b.clients) == {'from-keys'}

    async def test_a_sandbox_whose_setup_failed_is_deleted(
        self, fake_e2b: 'FakeE2B', monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.harness.e2b_sandbox.fake_e2b import FakeFilesystem

        async def refuse(*args: object, **kwargs: object) -> bool:
            raise OSError('envd is down')

        monkeypatch.setenv('E2B_API_KEY', 'from-env')
        monkeypatch.setattr(FakeFilesystem, 'make_dir', refuse)
        with pytest.raises(OSError, match='envd is down'):
            await E2BProvider().create(github=GitHubCredential(login='Ada', token='gho_x'))
        # The sandbox was made before its working folder failed, and its rules held the token.
        [made] = fake_e2b.sandboxes
        assert made.killed

    async def test_a_refused_create_has_nothing_to_delete(
        self, fake_e2b: 'FakeE2B', monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('E2B_API_KEY', 'from-env')
        fake_e2b.create_error = OSError('E2B is down')
        with pytest.raises(OSError, match='E2B is down'):
            await E2BProvider().create(github=None)
        assert fake_e2b.sandboxes == []


@dataclass
class FakeBoxdAccount:
    """boxd's secrets and machine specs, which the harness's boxd fake leaves out."""

    secrets: dict[str, tuple[str, str, list[str], list[str]]] = field(
        default_factory=dict[str, tuple[str, str, list[str], list[str]]]
    )
    specs: dict[str, dict[str, object]] = field(default_factory=dict[str, dict[str, object]])
    clients: list['FakeClient'] = field(default_factory=list['FakeClient'])
    delete_error: Exception | None = None
    fake: 'FakeBoxd' = field(default=None)  # pyright: ignore[reportAssignmentType]

    async def set(self, name: str, value: str, *, scope: str, domains: list[str], replace_in: list[str]) -> None:
        self.secrets[name] = (value, scope, domains, replace_in)

    async def delete(self, name: str, *, scope: str) -> None:
        if self.delete_error is not None:
            raise self.delete_error
        assert self.secrets.pop(name)[1] == scope

    async def update_spec(self, machine_id: str, patch: dict[str, object]) -> None:
        # boxd merges a patch into the spec, maps included.
        env = {
            **cast(dict[str, str], self.specs.get(machine_id, {}).get('env', {})),
            **cast(dict[str, str], patch['env']),
        }
        self.specs[machine_id] = {**patch, 'env': env}

    async def list(self) -> 'list[Secret]':
        from boxd import Secret

        def bound(name: str) -> int:
            return sum(
                name in machine.create_kwargs['spec'].get('secrets', [])
                for machine in self.fake.machines.values()
                if machine.status != 'destroyed'
            )

        return [
            Secret(name=name, scope=scope, domains=domains, bound_machines=bound(name))
            for name, (_, scope, domains, _) in self.secrets.items()
        ]


@pytest.fixture
async def fake_boxd(monkeypatch: pytest.MonkeyPatch) -> 'AsyncIterator[tuple[FakeBoxd, FakeBoxdAccount]]':
    """The harness's boxd fake, whose commands run here, with `FakeBoxdAccount` on every client."""
    import boxd

    from tests.harness.boxd_sandbox.fake_boxd import FakeBoxd

    fake = FakeBoxd()
    account = FakeBoxdAccount(fake=fake)

    def client(api_key: str | None = None) -> 'FakeClient':
        made = fake.client()
        account.clients.append(made)
        made.secrets = account  # type: ignore[attr-defined]
        made.machines.update_spec = account.update_spec  # type: ignore[attr-defined]
        get = made.machines.get

        async def get_with_spec(machine_id: str) -> 'Machine':
            # The fake's records leave out the spec a machine was created with.
            return (await get(machine_id)).model_copy(update={'spec': fake.find(machine_id).create_kwargs['spec']})

        made.machines.get = get_with_spec
        return made

    monkeypatch.setattr('pydantic_ai_harness.boxd_sandbox._backend.boxd', boxd)
    monkeypatch.setattr(boxd, 'AsyncBoxd', client)
    monkeypatch.setattr('pydantic_ai_harness.boxd_sandbox._backend._POLL_INTERVAL', 0)
    yield fake, account
    await fake.reap()


@pytest.mark.skipif(find_spec('boxd') is None, reason='boxd not installed')
class TestBoxd:
    """boxd, through the SDK fake the harness's own boxd tests use; the swap itself was proven live."""

    def test_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(boxd_provider.KEY_NAME, raising=False)
        provider = boxd_provider.BoxdProvider()
        assert (
            provider.missing() == 'Add your boxd API key in /keys as BOXD_API_KEY. Make one with boxd api-keys create.'
        )
        monkeypatch.setenv('BOXD_API_KEY', 'bk-1')
        assert provider.missing() is None

        def not_installed(name: str) -> None:
            return None

        monkeypatch.setattr(base_provider, 'find_spec', not_installed)
        assert provider.missing() == (
            "boxd support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[boxd]'."
        )

    async def test_create_reopen_delete(
        self, fake_boxd: 'tuple[FakeBoxd, FakeBoxdAccount]', monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake, account = fake_boxd
        fake.host_root = tmp_path.resolve()
        secret = 'PAX_GITHUB_' + '0' * 32
        numbers = itertools.count()
        monkeypatch.setattr(uuid, 'uuid4', lambda: uuid.UUID(int=next(numbers)))  # the secret's name is the first
        # boxd sets the secret's variable to its stand-in; the fake's commands run here, so this stands in for that.
        monkeypatch.setenv(secret, 'bxds_stand-in')
        provider = boxd_provider.BoxdProvider(working_dir=str(tmp_path / 'workspace'))
        ref, backend = await provider.create(github=GitHubCredential(login='Ada', token='gho_x'))
        assert account.secrets == {secret: ('gho_x', 'private-unattached', list(GITHUB_HOSTS), ['headers'])}
        [machine] = fake.machines.values()
        assert machine.isolated
        assert machine.create_kwargs['spec']['secrets'] == [secret]
        # The spec keeps the stand-in as `GH_TOKEN` for every later command, after a reopen too.
        assert account.specs == {ref.id: {'env': {'GH_TOKEN': 'bxds_stand-in'}}}
        assert backend.ref == provider.reopen(ref).ref == ref
        assert (await provider.reopen(ref).run(['printenv', 'GIT_TERMINAL_PROMPT'])).stdout == '0\n'
        # Deleting the machine deletes its secret, so the token ends with it.
        await provider.delete(ref)
        assert machine.status == 'destroyed'
        assert account.secrets == {}
        # Without a GitHub login: no secret, and nothing for the spec to keep.
        ref, backend = await provider.create(github=None)
        assert account.secrets == {}
        assert ref.id not in account.specs
        reopened = provider.reopen(ref)
        # `watch live` links to the machine's Desktop view in boxd's console; the fake's records leave out
        # `access`, which the SDK builds from the console's address and the machine's name.
        from boxd.models import MachineAccess

        from tests.harness.boxd_sandbox.fake_boxd import FakeMachine

        record = FakeMachine.record

        def with_access(machine: FakeMachine, status: str | None = None) -> 'Machine':
            access = MachineAccess(
                ssh_port=None,
                domain='boxd.sh',
                url='',
                desktop_url=f'https://app.boxd.sh/desktop/{machine.name}',
                custom_domains=[],
            )
            return record(machine, status).model_copy(update={'access': access})

        monkeypatch.setattr(FakeMachine, 'record', with_access)
        assert await provider.desktop_url(reopened) == f'https://app.boxd.sh/desktop/{fake.find(ref.id).name}'
        await provider.delete(ref)
        # The clients made for workspaces stay open until clai is done with them.
        await provider.close(backend)
        await provider.close(backend)  # Closing again has nothing left to close.
        await provider.close(reopened)
        assert all(client.closed for client in account.clients[-3:])

    async def test_a_failed_secret_delete_is_retried(
        self, fake_boxd: 'tuple[FakeBoxd, FakeBoxdAccount]', monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake, account = fake_boxd
        fake.host_root = tmp_path.resolve()
        monkeypatch.setattr(uuid, 'uuid4', lambda: uuid.UUID(int=0))
        monkeypatch.setenv('PAX_GITHUB_' + '0' * 32, 'bxds_stand-in')
        provider = boxd_provider.BoxdProvider(working_dir=str(tmp_path / 'workspace'))
        ref, backend = await provider.create(github=GitHubCredential(login='Ada', token='gho_x'))
        await provider.close(backend)
        account.delete_error = OSError('boxd is down')
        with pytest.raises(OSError, match='boxd is down'):
            await provider.delete(ref)
        # The machine is gone, and nothing names the secret now, so trying again finds it.
        [machine] = fake.machines.values()
        assert machine.status == 'destroyed' and account.secrets
        account.delete_error = None
        await provider.delete(ref)
        assert account.secrets == {}

    async def test_a_secret_whose_machine_boxd_deleted_goes_too(
        self, fake_boxd: 'tuple[FakeBoxd, FakeBoxdAccount]', monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake, account = fake_boxd
        fake.host_root = tmp_path.resolve()
        numbers = itertools.count()
        monkeypatch.setattr(uuid, 'uuid4', lambda: uuid.UUID(int=next(numbers)))
        for number in range(20):
            monkeypatch.setenv(f'PAX_GITHUB_{uuid.UUID(int=number).hex.upper()}', 'bxds_stand-in')
        provider = boxd_provider.BoxdProvider(working_dir=str(tmp_path / 'workspace'))
        github = GitHubCredential(login='Ada', token='gho_x')
        gone, backend = await provider.create(github=github)
        await provider.close(backend)
        kept, backend = await provider.create(github=github)
        await provider.close(backend)
        account.secrets['USER_OWN'] = ('x', 'private-unattached', [], [])
        # One made before the `pax` name, whose machine is gone too.
        account.secrets['CLAI_GITHUB_' + 'F' * 32] = ('x', 'private-unattached', [], [])
        # boxd deleted the first machine itself, so only its secret is left.
        from pydantic_ai_harness.boxd_sandbox import BoxdSandbox

        await BoxdSandbox[None](client=fake.client()).destroy(gone)  # pyright: ignore[reportArgumentType]
        await provider.delete(gone)
        [kept_secret] = fake.find(kept.id).create_kwargs['spec']['secrets']
        assert set(account.secrets) == {kept_secret, 'USER_OWN'}
        await provider.delete(kept)
        assert set(account.secrets) == {'USER_OWN'}

    @pytest.mark.parametrize('failure', ['machine refused', 'stand-in is the token'])
    async def test_a_failed_create_leaves_nothing_behind(
        self,
        fake_boxd: 'tuple[FakeBoxd, FakeBoxdAccount]',
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        failure: str,
    ) -> None:
        import boxd

        fake, account = fake_boxd
        fake.host_root = tmp_path.resolve()
        monkeypatch.setattr(uuid, 'uuid4', lambda: uuid.UUID(int=0))
        if failure == 'machine refused':
            fake.create_errors.append(boxd.APIStatusError('quota exceeded', code='resource_exhausted', grpc_code=8))
            raised, match = boxd.APIStatusError, None
        else:
            # boxd put the token itself in the machine instead of a stand-in.
            monkeypatch.setenv('PAX_GITHUB_' + '0' * 32, 'gho_x')
            raised, match = RuntimeError, 'did not give the machine a stand-in'
        provider = boxd_provider.BoxdProvider(working_dir=str(tmp_path / 'workspace'))
        with pytest.raises(raised, match=match):
            await provider.create(github=GitHubCredential(login='Ada', token='gho_x'))
        assert account.secrets == {}
        assert all(machine.status == 'destroyed' for machine in fake.machines.values())
        assert all(client.closed for client in account.clients)

    async def test_a_failed_create_whose_machine_delete_fails_still_deletes_the_secret(
        self, fake_boxd: 'tuple[FakeBoxd, FakeBoxdAccount]', monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from pydantic_ai_harness.boxd_sandbox import BoxdSandbox

        fake, account = fake_boxd
        fake.host_root = tmp_path.resolve()
        monkeypatch.setattr(uuid, 'uuid4', lambda: uuid.UUID(int=0))
        # boxd put the token itself in the machine, so `create` fails after making the machine and secret.
        monkeypatch.setenv('PAX_GITHUB_' + '0' * 32, 'gho_x')

        async def destroy(self: object, ref: WorkspaceRef) -> None:
            raise OSError('boxd is down')

        monkeypatch.setattr(BoxdSandbox, 'destroy', destroy)
        provider = boxd_provider.BoxdProvider(working_dir=str(tmp_path / 'workspace'))
        with pytest.raises(OSError, match='boxd is down'):
            await provider.create(github=GitHubCredential(login='Ada', token='gho_x'))
        # The token does not outlive the failed create, even though the machine does.
        assert account.secrets == {}
        assert all(client.closed for client in account.clients)

    async def test_a_refused_machine_without_github_closes_its_client(
        self, fake_boxd: 'tuple[FakeBoxd, FakeBoxdAccount]', tmp_path: Path
    ) -> None:
        import boxd

        fake, account = fake_boxd
        fake.host_root = tmp_path.resolve()
        fake.create_errors.append(boxd.APIStatusError('quota exceeded', code='resource_exhausted', grpc_code=8))
        with pytest.raises(boxd.APIStatusError):
            await boxd_provider.BoxdProvider(working_dir=str(tmp_path / 'workspace')).create(github=None)
        assert all(client.closed for client in account.clients)


def test_a_github_copy_is_cloned_without_file_contents() -> None:
    """The fake GitHub is a local repository, which ignores `--filter`, so only the script shows the clone is blobless."""
    [line] = [
        line
        for line in clone_script(Snapshot(clone_url='https://github.com/o/r.git')).splitlines()
        if ' clone ' in line
    ]
    assert '--filter=blob:none' in shlex.split(line)


@pytest.mark.parametrize('gh_token', [None, 'stand-in'])
def test_the_credential_helper(tmp_path: Path, gh_token: str | None) -> None:
    """A proxy provider's stand-in in `GH_TOKEN` wins; without one, git reads the token saved in the sandbox."""
    [line] = [line for line in clone_script(Snapshot()).splitlines() if '.helper ' in line]
    helper = shlex.split(line)[-1].removeprefix('!')
    home = tmp_path / 'sandbox-home'
    (home / '.config/pax').mkdir(parents=True)
    (home / '.config/pax/github-token').write_text('gho_saved', encoding='utf-8')
    env = {'HOME': str(home), 'PATH': os.environ['PATH'], **({} if gh_token is None else {'GH_TOKEN': gh_token})}
    result = subprocess.run(['sh', '-c', f'{helper} get'], env=env, capture_output=True, text=True, check=True)
    assert result.stdout == f'username=x-access-token\npassword={gh_token or "gho_saved"}\n'


@pytest.mark.parametrize(('trusted', 'authority'), [(False, 'none'), (True, 'operator')])
async def test_the_sandbox_takes_the_launch_folder_s_trust(
    checkout: Path, provider: FakeProvider, trusted: bool, authority: Authority
) -> None:
    """The sandbox holds a copy of the folder, so its files reach the model framed as the folder's trust says."""
    seen: list[Authority] = []
    requests: list[list[ModelMessage]] = []

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            seen.append(await ctx.workspace.authority_of('AGENTS.md'))

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        requests.append(messages)
        yield 'done'

    loaded = load(checkout)
    agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))
    repo = RepoContext[None](walk_up='repo_root')
    session = Session(agent, deps=None, plugins=[*loaded.capabilities, Probe(), repo], workspace=checkout)
    session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=trusted)
    loaded.host.conversation = session
    await plugin_of(loaded).command(['fake'])
    (provider.folder(WorkspaceRef(provider='fake', id='sbx-1')) / 'AGENTS.md').write_text('Use tabs.', encoding='utf-8')
    await session.prompt('go')

    assert seen == [authority]
    sent = ' '.join(m.instructions or '' for m in requests[0] if isinstance(m, ModelRequest))
    # Untrusted, the file is named but not loaded; trusted, its text is in the instructions.
    assert ('Use tabs.' in sent) is trusted
    assert ("because it isn't from the operator: `AGENTS.md`" in sent) is not trusted


async def test_the_sandbox_does_not_keep_your_home_files_yours(checkout: Path, provider: FakeProvider) -> None:
    """Your own files keep `'operator'` in an untrusted folder's `LocalWorkspace`, never in its `/workspace` copy."""
    seen: list[Authority] = []
    yours = f'{provider.working_dir}/AGENTS.md'

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            seen.append(await ctx.workspace.authority_of(yours))

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    def session_in(checkout: Path, *plugins: AgentCapability[None]) -> Session[None, str]:
        agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))
        session = Session(agent, deps=None, plugins=[*plugins, Probe()], workspace=checkout)
        session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=False)
        # A path of yours that is also where the sandbox's copy of the folder sits.
        session.operator_paths = lambda: [yours]
        return session

    await session_in(checkout).prompt('local')
    loaded = load(checkout)
    sandboxed = session_in(checkout, *loaded.capabilities)
    loaded.host.conversation = sandboxed
    await plugin_of(loaded).command(['fake'])
    await sandboxed.prompt('sandboxed')

    assert seen == ['operator', 'none']


async def test_a_provider_that_puts_the_token_in_the_sandbox_says_so(checkout: Path, provider: FakeProvider) -> None:
    provider.token_in_sandbox = True
    loaded = load(checkout)
    message = await plugin_of(loaded).command(['fake'])
    # `/workspace` wrote the login into the sandbox's home, which the fake shares with the test.
    assert (Path(os.environ['HOME']) / '.config/pax/github-token').read_text(encoding='utf-8') == 'gho_secret'
    assert (
        'The token is saved in the sandbox, where anything run there can read it, until the sandbox is deleted.'
        in message
    )
    agent = Agent(TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None))
    session = Session(agent, deps=None, plugins=list(loaded.capabilities), workspace=checkout)
    session.replace_messages(loaded.host.conversation.messages)
    result = await session.prompt('there')
    [request] = [message for message in result.new_messages() if isinstance(message, ModelRequest)]
    assert (
        'signed in to GitHub as the user, with a token saved in the sandbox, which anything run there can read; '
        'leave GH_TOKEN unset. Otherwise the copy has no GitHub access and no origin remote. Never run `gh auth login`.'
    ) in (request.instructions or '')


GITHUB = GitHubCredential(login='Ada', token='gho_x')

SIGNED_IN = {
    '.config/pax/github-token': ('gho_x', 0o600),
    '.config/gh/hosts.yml': ('github.com:\n    oauth_token: gho_x\n    user: Ada\n    git_protocol: https\n', 0o600),
}


def signed_in(home: Path) -> dict[str, tuple[str, int]]:
    """The GitHub login `give_github_login` wrote under `home`, with each file's mode."""
    assert stat.S_IMODE((home / '.config/pax').stat().st_mode) == 0o700
    return {
        name: ((home / name).read_text(encoding='utf-8'), stat.S_IMODE((home / name).stat().st_mode))
        for name in SIGNED_IN
        if (home / name).exists()
    }


def not_installed(name: str) -> None:
    return None


def installed(name: str) -> str:
    return f'/usr/bin/{name}'


@dataclass
class CommandOnlyBackend:
    """A sandbox that only runs commands, with no file API, as some providers offer."""

    commands: FakeSandboxBackend

    # Required by the backend protocol; seeding and the login never read them.
    @property
    def ref(self) -> WorkspaceRef:  # pragma: no cover
        return self.commands.ref

    async def working_dir(self) -> str:  # pragma: no cover
        return await self.commands.working_dir()

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        return await self.commands.run(command, shell=shell, env=env, timeout=timeout)


async def test_a_sandbox_that_only_runs_commands(checkout: Path, provider: FakeProvider, tmp_path: Path) -> None:
    """Seeding and the in-sandbox GitHub login write their files with shell commands when there is no file API."""
    home = tmp_path / 'sandbox-home'
    home.mkdir()
    ref, _ = await provider.create(github=None)
    copy = provider.folder(ref)
    env = {**SANDBOX_ENV, 'GIT_CONFIG_GLOBAL': f'{copy}.gitconfig', 'GIT_CONFIG_NOSYSTEM': '1', 'HOME': str(home)}
    backend = CommandOnlyBackend(FakeSandboxBackend(ref, copy, env=env))
    assert not isinstance(backend, SupportsFilesystem)

    await seed(backend, await to_thread.run_sync(snapshot, checkout))
    assert git(copy, 'rev-parse', 'HEAD') == git(checkout, 'rev-parse', 'HEAD')
    assert git(copy, 'status', '--porcelain') == ' M README.md\n?? untracked.txt'

    # An existing `~/.config/gh` is made private too.
    (home / '.config/gh').mkdir(parents=True, mode=0o755)
    await give_github_login(backend, GITHUB)
    assert signed_in(home) == SIGNED_IN
    assert stat.S_IMODE((home / '.config/gh').stat().st_mode) == 0o700


@pytest.mark.parametrize('home', ['none', 'a file'])
async def test_a_login_with_no_home_folder_fails(
    provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, home: str
) -> None:
    # No home folder to sign in under, or one where the login's folders cannot be made.
    if home == 'none':
        monkeypatch.setenv('HOME', '')
        raised = 'no home folder'
    else:
        (tmp_path / 'file').touch()
        monkeypatch.setenv('HOME', str(tmp_path / 'file'))
        raised = r'^Could not sign the sandbox in to GitHub: mkdir: .*'
    _, backend = await provider.create(github=None)
    with pytest.raises(RuntimeError, match=raised):
        await give_github_login(backend, GITHUB)


@dataclass
class FakeDaytonaSecrets:
    """Daytona's organization secrets, which the harness's Daytona fake leaves out."""

    secrets: dict[str, tuple[str, str, list[str]]] = field(default_factory=dict[str, tuple[str, str, list[str]]])
    """Each secret's name, value, and hosts, by id."""
    numbers: Iterator[int] = field(default_factory=lambda: itertools.count(1))
    descriptions: dict[str, str] = field(default_factory=dict[str, str])

    async def create(self, params: object) -> object:

        number = next(self.numbers)
        name, value, hosts = getattr(params, 'name'), getattr(params, 'value'), getattr(params, 'hosts')
        self.secrets[f'sec-{number}'] = (name, value, hosts)
        return SimpleNamespace(id=f'sec-{number}', name=name, placeholder=f'dtn_secret_{number}', hosts=hosts)

    delete_error: Exception | None = None

    async def delete(self, secret_id: str) -> None:
        from daytona_api_client_async.exceptions import NotFoundException

        if self.delete_error is not None:
            raise self.delete_error
        if self.secrets.pop(secret_id, None) is None:
            raise NotFoundException(status=404, reason='Not Found')

    async def update(self, secret_id: str, params: object) -> None:
        self.descriptions[secret_id] = getattr(params, 'description')

    async def list(self, cursor: str | None = None, name: str | None = None) -> object:
        # One secret a page, so `_secret_of` must follow the cursor.
        items = [
            SimpleNamespace(id=id, name=n, description=self.descriptions.get(id))
            for id, (n, _, _) in self.secrets.items()
            if name is None or name in n
        ]
        start = int(cursor or 0)
        return SimpleNamespace(
            items=items[start : start + 1], next_cursor=str(start + 1) if start + 1 < len(items) else None
        )


@pytest.fixture
def fake_daytona(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> 'Iterator[tuple[FakeDaytona, FakeDaytonaSecrets]]':
    """The harness's Daytona fake, whose commands run here, with secrets and labels added."""
    import daytona

    from tests.harness.daytona_sandbox.fake_daytona import FakeClient, FakeDaytona

    fake = FakeDaytona()
    fake.host_root = tmp_path.resolve()
    account = FakeDaytonaSecrets()
    clients: list[FakeClient] = []

    def client(config: object = None) -> FakeClient:
        made = fake.client(config)
        clients.append(made)
        made.secret = account  # type: ignore[attr-defined]
        create = made.create

        async def create_with_labels(
            params: 'daytona.CreateSandboxFromSnapshotParams', *, timeout: float = 60
        ) -> 'FakeDaytonaSandbox':
            sandbox = await create(params, timeout=timeout)
            sandbox.labels = dict(params.labels or {})  # type: ignore[attr-defined]

            async def set_labels(labels: dict[str, str]) -> dict[str, str]:
                sandbox.labels = dict(labels)  # type: ignore[attr-defined]
                return labels

            sandbox.set_labels = set_labels  # type: ignore[attr-defined]
            return sandbox

        made.create = create_with_labels  # type: ignore[method-assign]
        return made

    monkeypatch.setattr('pydantic_ai_harness.daytona_sandbox._backend.daytona', daytona)
    monkeypatch.setattr(daytona, 'AsyncDaytona', client)
    monkeypatch.delenv(daytona_provider.KEY_NAME, raising=False)
    yield fake, account
    assert all(made.closed for made in clients)


@pytest.mark.skipif(find_spec('daytona') is None, reason='daytona not installed')
class TestDaytona:
    """Daytona, through the SDK fake the harness's own Daytona tests use; the swap itself was proven live."""

    def test_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(daytona_provider.KEY_NAME, raising=False)
        provider = daytona_provider.DaytonaProvider()
        assert provider.missing() == (
            'Add your Daytona API key in /keys as DAYTONA_API_KEY. Make one at https://app.daytona.io/dashboard/keys.'
        )
        save_key(name='DAYTONA_API_KEY', value='dtn_key')
        assert provider.missing() is None
        monkeypatch.setattr(base_provider, 'find_spec', not_installed)
        assert provider.missing() == (
            "Daytona support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[daytona]'."
        )

    async def test_create_reopen_delete(
        self,
        fake_daytona: 'tuple[FakeDaytona, FakeDaytonaSecrets]',
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        fake, account = fake_daytona
        monkeypatch.setattr(uuid, 'uuid4', lambda: uuid.UUID(int=0))
        # Daytona sets `GH_TOKEN` to the secret's stand-in; the fake's commands run here, so this stands in for that.
        monkeypatch.setenv('GH_TOKEN', 'dtn_secret_1')
        provider = daytona_provider.DaytonaProvider(working_dir=str(tmp_path / 'workspace'))
        ref, backend = await provider.create(github=GITHUB)
        secret = 'PAX_GITHUB_' + '0' * 32
        assert account.secrets == {'sec-1': (secret, 'gho_x', list(GITHUB_HOSTS))}
        [params] = fake.create_params
        # Only the secret's name reaches the sandbox; Daytona's proxy holds the token.
        assert params.env_vars == SANDBOX_ENV
        assert params.secrets == {'GH_TOKEN': secret}
        [made] = fake.sandboxes
        assert made.labels == {'created-by': 'pydantic-ai', 'pax-github-secret': 'sec-1'}  # type: ignore[attr-defined]
        assert ref == backend.ref == WorkspaceRef(provider='daytona', id='sb-1')
        reopened = provider.reopen(ref)
        assert reopened.ref == ref
        # Daytona adds a desktop to a sandbox already running, so a reopen asked for one has a display.
        with_desktop = provider.reopen(ref, desktop=True)
        assert isinstance(with_desktop, SupportsDisplay) and with_desktop.display is not None

        # `watch live` gets a new signed link to the desktop's noVNC page, after starting the desktop.
        signed: list[tuple[int, int | None]] = []

        async def sign(port: int, expires_in_seconds: int | None = None) -> SimpleNamespace:
            signed.append((port, expires_in_seconds))
            return SimpleNamespace(url=f'https://{port}-token.proxy.daytona.works/')

        made.create_signed_preview_url = sign  # type: ignore[attr-defined]
        assert (
            await provider.desktop_url(with_desktop) == 'https://6080-token.proxy.daytona.works/vnc.html?autoconnect=1'
        )
        assert signed == [(6080, 3600)] and made.computer_use.started
        await provider.close(with_desktop)
        # `request_env`'s keys reach a command as its own `env`.
        assert (await reopened.run(['printenv', 'API_KEY'], env={'API_KEY': 'sk-1'})).stdout == 'sk-1\n'
        await provider.close(reopened)
        await provider.close(backend)
        await provider.close(backend)  # Closing again has nothing left to close.
        # Deleting the sandbox deletes its secret, so the token ends with it, also under the label from before `pax`.
        made.labels = {'created-by': 'pydantic-ai', 'clai-github-secret': 'sec-1'}  # type: ignore[attr-defined]
        await provider.delete(ref)
        assert account.secrets == {}
        # Deleting again finds neither.
        fake.purge(made)
        await provider.delete(ref)
        # Without a GitHub login there is no secret to make.
        ref, backend = await provider.create(github=None)
        assert account.secrets == {}
        assert fake.create_params[-1].secrets is None
        await provider.close(backend)
        await provider.delete(ref)

    async def test_a_secret_deleted_already_is_fine(
        self,
        fake_daytona: 'tuple[FakeDaytona, FakeDaytonaSecrets]',
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        _, account = fake_daytona
        monkeypatch.setenv('GH_TOKEN', 'dtn_secret_1')
        provider = daytona_provider.DaytonaProvider(working_dir=str(tmp_path / 'workspace'))
        ref, backend = await provider.create(github=GITHUB)
        await provider.close(backend)
        account.secrets.clear()
        await provider.delete(ref)

    async def test_a_secret_whose_sandbox_daytona_deleted_goes_too(
        self,
        fake_daytona: 'tuple[FakeDaytona, FakeDaytonaSecrets]',
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        fake, account = fake_daytona
        monkeypatch.setenv('GH_TOKEN', 'dtn_secret_1')
        provider = daytona_provider.DaytonaProvider(working_dir=str(tmp_path / 'workspace'))
        kept, backend = await provider.create(github=GITHUB)
        await provider.close(backend)
        gone, backend = await provider.create(github=GITHUB)
        await provider.close(backend)
        # Each secret names its sandbox, so another's, a teammate's or a `create` still running, is never taken for it.
        assert account.descriptions == {'sec-1': kept.id, 'sec-2': gone.id}
        account.secrets['sec-other'] = ('CLAI_GITHUB_OTHER', 'gho_y', [])
        # The second was made before the `pax` name, so its name has the former prefix, and it lists after another's.
        account.secrets['sec-2'] = ('CLAI_GITHUB_' + '0' * 32, *account.secrets.pop('sec-2')[1:])
        # Daytona deleted the second sandbox itself, as on an auto-delete timer, so only its secret is left,
        # on a later page than the first's.
        fake.purge(fake.sandboxes[1])
        await provider.delete(gone)
        assert set(account.secrets) == {'sec-1', 'sec-other'}
        await provider.delete(kept)
        assert set(account.secrets) == {'sec-other'}

    async def test_a_failed_secret_delete_keeps_the_sandbox_for_a_retry(
        self,
        fake_daytona: 'tuple[FakeDaytona, FakeDaytonaSecrets]',
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        from daytona_api_client_async.exceptions import ApiException

        fake, account = fake_daytona
        monkeypatch.setenv('GH_TOKEN', 'dtn_secret_1')
        provider = daytona_provider.DaytonaProvider(working_dir=str(tmp_path / 'workspace'))
        ref, backend = await provider.create(github=GITHUB)
        await provider.close(backend)
        # What the secrets API raises, unwrapped by the SDK.
        account.delete_error = ApiException(status=503)
        with pytest.raises(ApiException):
            await provider.delete(ref)
        # The sandbox, and the label naming the secret, are still there, so a retry deletes both.
        assert any(sandbox.state == 'started' for sandbox in fake.sandboxes)
        account.delete_error = None
        await provider.delete(ref)
        assert account.secrets == {}

    async def test_a_failed_create_whose_sandbox_delete_fails_still_deletes_the_secret(
        self,
        fake_daytona: 'tuple[FakeDaytona, FakeDaytonaSecrets]',
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        _, account = fake_daytona
        # Daytona put the token itself in the sandbox, so `create` fails after making the sandbox and secret.
        monkeypatch.setenv('GH_TOKEN', 'gho_x')

        async def destroy(self: object, client: object, ref: WorkspaceRef) -> None:
            raise OSError('Daytona is down')

        monkeypatch.setattr(daytona_provider.DaytonaProvider, '_destroy', destroy)
        provider = daytona_provider.DaytonaProvider(working_dir=str(tmp_path / 'workspace'))
        with pytest.raises(OSError, match='Daytona is down'):
            await provider.create(github=GITHUB)
        # The token does not outlive the failed create, even though the sandbox does.
        assert account.secrets == {}

    @pytest.mark.parametrize(
        'failure', ['sandbox refused', 'sandbox refused without a login', 'stand-in is the token', 'no stand-in']
    )
    async def test_a_failed_create_leaves_nothing_behind(
        self,
        fake_daytona: 'tuple[FakeDaytona, FakeDaytonaSecrets]',
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        failure: str,
    ) -> None:
        import daytona

        fake, account = fake_daytona
        if failure.startswith('sandbox refused'):
            fake.create_error = daytona.DaytonaError('quota exceeded')
            raised: type[Exception] = daytona.DaytonaError
        else:
            # Daytona put the token itself in the sandbox, or nothing, instead of a stand-in.
            if failure == 'stand-in is the token':
                monkeypatch.setenv('GH_TOKEN', 'gho_x')
            else:
                monkeypatch.delenv('GH_TOKEN', raising=False)
            raised = RuntimeError
        provider = daytona_provider.DaytonaProvider(working_dir=str(tmp_path / 'workspace'))
        with pytest.raises(raised):
            await provider.create(github=None if failure.endswith('without a login') else GITHUB)
        assert account.secrets == {}
        assert all(sandbox.state != 'started' for sandbox in fake.sandboxes)


@pytest.fixture
async def fake_modal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> 'AsyncIterator[FakeModal]':
    """The harness's Modal fake as `modal`, whose commands run here."""
    from tests.harness.modal_sandbox.fake_modal import FakeModal

    control = FakeModal()
    control.host_root = tmp_path.resolve()
    control.module.__spec__ = ModuleSpec('modal', None)
    monkeypatch.setitem(sys.modules, 'modal', control.module)
    yield control
    for made in control.sandboxes:
        await made.terminate.aio()


@pytest.mark.skipif(find_spec('modal') is None, reason='modal not installed')
class TestModal:
    """Modal, through the SDK fake the harness's own Modal tests use."""

    def test_missing(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        config = tmp_path / 'modal.toml'
        monkeypatch.setenv('MODAL_CONFIG_PATH', str(config))
        monkeypatch.delenv('MODAL_TOKEN_ID', raising=False)
        monkeypatch.delenv('MODAL_TOKEN_SECRET', raising=False)
        provider = modal_provider.ModalProvider()
        assert provider.missing() == 'Sign in to Modal first: run uvx modal token new, then try again.'
        monkeypatch.setenv('MODAL_TOKEN_ID', 'ak-1')
        assert provider.missing() is not None
        monkeypatch.setenv('MODAL_TOKEN_SECRET', 'as-1')
        assert provider.missing() is None
        monkeypatch.delenv('MODAL_TOKEN_ID')
        config.write_text('[default]\n', encoding='utf-8')
        assert provider.missing() is None
        monkeypatch.setattr(base_provider, 'find_spec', not_installed)
        assert provider.missing() == (
            "Modal support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[modal]'."
        )

    async def test_create_reopen_delete(self, fake_modal: 'FakeModal', tmp_path: Path) -> None:
        workspace = tmp_path / 'workspace'
        workspace.mkdir()  # Modal makes the sandbox's working folder itself.
        provider = modal_provider.ModalProvider(working_dir=str(workspace))
        ref, backend = await provider.create(github=GITHUB)
        assert ref == backend.ref == WorkspaceRef(provider='modal', id='sb-owned')
        [kwargs] = fake_modal.create_kwargs
        # Modal's longest lifetime, and no idle timeout, which would end the sandbox rather than pause it.
        assert (kwargs['timeout'], kwargs['idle_timeout']) == (86_400, None)
        assert kwargs['env'] == SANDBOX_ENV
        await give_github_login(backend, GITHUB)
        assert signed_in(Path(os.environ['HOME'])) == SIGNED_IN
        [made] = fake_modal.sandboxes
        # The token went by the file API, never in a command.
        assert not any('gho_x' in ' '.join(call.argv) for call in made.exec_calls)
        reopened = provider.reopen(ref)
        # `request_env`'s keys reach a command as its own `env`.
        assert (await reopened.run(['printenv', 'API_KEY'], env={'API_KEY': 'sk-1'})).stdout == 'sk-1\n'
        await provider.close(reopened)
        await provider.delete(ref)
        assert made.shutting_down
        ref, _ = await provider.create(github=None)
        assert ref.id == 'sb-owned-2'

    async def test_a_failed_create_leaves_nothing_behind(self, fake_modal: 'FakeModal', tmp_path: Path) -> None:
        workspace = tmp_path / 'workspace'
        workspace.mkdir()
        fake_modal.create_error = OSError('Modal is down')
        with pytest.raises(OSError, match='Modal is down'):
            await modal_provider.ModalProvider(working_dir=str(workspace)).create(github=GITHUB)


@pytest.fixture
def fake_render(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> 'Iterator[WorkspaceHarness]':
    """The harness's Render fake, whose commands run here; every client Pax makes is wired to it."""
    import render

    from tests.harness.render_sandbox.workspace_helpers import client_is_closed, make_workspace_harness

    harness = make_workspace_harness(monkeypatch, tmp_path)
    made: list[render.RenderAsync] = []
    real = render.RenderAsync

    def client(*, token: str | None, owner_id: str | None) -> render.RenderAsync:
        assert (token, owner_id) == ('rnd_key', 'tea-1')
        opened = real(token=token, owner_id=owner_id)
        harness.install(opened)
        made.append(opened)
        return opened

    monkeypatch.setattr(render, 'RenderAsync', client)
    monkeypatch.delenv(render_provider.KEY_NAME, raising=False)
    monkeypatch.delenv(render_provider.WORKSPACE_KEY_NAME, raising=False)
    yield harness
    assert all(client_is_closed(opened) for opened in made)


@pytest.mark.skipif(find_spec('render') is None, reason='render not installed')
class TestRender:
    """Render, through the SDK fake the harness's own Render tests use."""

    def test_missing(self, fake_render: 'WorkspaceHarness', monkeypatch: pytest.MonkeyPatch) -> None:
        provider = render_provider.RenderProvider()
        message = (
            'Add your Render API key in /keys as RENDER_API_KEY, and the tea-... ID of a workspace with sandboxes '
            'as RENDER_WORKSPACE_ID. Make a key as https://render.com/docs/api#1-create-an-api-key says.'
        )
        assert provider.missing() == message
        save_key(name='RENDER_API_KEY', value='rnd_key')
        assert provider.missing() == message
        monkeypatch.setenv('RENDER_WORKSPACE_ID', 'tea-1')
        assert provider.missing() is None
        monkeypatch.setattr(base_provider, 'find_spec', not_installed)
        assert provider.missing() == (
            "Render support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[render]'."
        )

    async def test_create_reopen_delete(self, fake_render: 'WorkspaceHarness', tmp_path: Path) -> None:
        save_key(name='RENDER_API_KEY', value='rnd_key')
        save_key(name='RENDER_WORKSPACE_ID', value='tea-1')
        provider = render_provider.RenderProvider(working_dir=str(tmp_path / 'workspace'))
        ref, backend = await provider.create(github=GITHUB)
        assert ref == backend.ref == WorkspaceRef(provider='render', id='sb-1')
        # Render's longest lifetime, and the backend made the working folder.
        assert fake_render.create_calls['sb-1'].timeout_seconds == 86_400
        assert (tmp_path / 'workspace').is_dir()
        assert (await backend.run(['printenv', 'GIT_TERMINAL_PROMPT'])).stdout == '0\n'
        await give_github_login(backend, GITHUB)
        assert signed_in(Path(os.environ['HOME'])) == SIGNED_IN
        # The token went by file transfer, never in a command.
        assert not any('gho_x' in str(command) for command in fake_render.commands)
        reopened = provider.reopen(ref)
        # `request_env`'s keys reach a command as its own `env`.
        assert (await reopened.run(['printenv', 'API_KEY'], env={'API_KEY': 'sk-1'})).stdout == 'sk-1\n'
        await provider.close(reopened)
        await provider.close(backend)
        await provider.close(backend)  # Closing again has nothing left to close.
        await provider.delete(ref)
        assert fake_render.terminated == ['sb-1']

    async def test_a_failed_create_leaves_nothing_behind(self, fake_render: 'WorkspaceHarness', tmp_path: Path) -> None:
        save_key(name='RENDER_API_KEY', value='rnd_key')
        save_key(name='RENDER_WORKSPACE_ID', value='tea-1')
        # Render made the sandbox, but the working folder cannot be made there.
        (tmp_path / 'file').touch()
        provider = render_provider.RenderProvider(working_dir=str(tmp_path / 'file/workspace'))
        with pytest.raises(WorkspaceUnavailableError, match='is unavailable in the sandbox'):
            await provider.create(github=GITHUB)
        assert fake_render.terminated == ['sb-1']
        fake_render.create_error = OSError('Render is down')
        with pytest.raises(OSError, match='Render is down'):
            await provider.create(github=GITHUB)
        assert fake_render.created == ['sb-1']


@pytest.fixture
async def fake_sprites(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> 'AsyncIterator[SpriteTransport]':
    """The harness's Sprites fake, as the harness's Sprites tests set it up, whose commands run here."""
    import sprites
    from sprites import AsyncSprite, AsyncSpritesClient
    from sprites.async_filesystem import AsyncSpritePath
    from sprites.types import FileStat

    from pydantic_ai_harness.sprites_sandbox._backend import _LookupCache  # pyright: ignore[reportPrivateUsage]
    from tests.harness.sprites_sandbox.fake_sprites import SpriteTransport

    transport = SpriteTransport(tmp_path)
    monkeypatch.delenv(sprites_provider.KEY_NAME, raising=False)
    monkeypatch.setattr('pydantic_ai_harness.sprites_sandbox._backend._HANDSHAKE_RETRY_DELAYS', (0.0, 0.0))
    monkeypatch.setattr('pydantic_ai_harness.sprites_sandbox._backend._lookups', _LookupCache())
    monkeypatch.setattr('sprites.websocket.connect', transport.connect)
    monkeypatch.setattr(sprites, 'AsyncSpritesClient', transport.client)

    async def get(client: AsyncSpritesClient, name: str) -> AsyncSprite:
        return await transport.get(client, name)

    async def create(client: AsyncSpritesClient, name: str, *, runtime: str | None) -> AsyncSprite:
        return await transport.create(client, name, runtime=runtime)

    async def close(client: AsyncSpritesClient) -> None:
        await transport.close(client)

    async def destroy(client: AsyncSpritesClient, name: str) -> None:
        await transport.destroy(client, name)

    async def fs_stat(path: AsyncSpritePath) -> FileStat:
        return await to_thread.run_sync(transport.fs_stat, path)

    async def fs_write(path: AsyncSpritePath, data: bytes, mode: int = 0o644, mkdir_parents: bool = True) -> None:
        await to_thread.run_sync(transport.fs_write, path, data, mode)

    monkeypatch.setattr(AsyncSpritesClient, 'get_sprite', get)
    monkeypatch.setattr(AsyncSpritesClient, 'create_sprite', create)
    monkeypatch.setattr(AsyncSpritesClient, 'aclose', close)
    monkeypatch.setattr(AsyncSpritesClient, 'destroy_sprite', destroy)
    monkeypatch.setattr(AsyncSpritePath, 'stat', fs_stat)
    monkeypatch.setattr(AsyncSpritePath, 'write_bytes', fs_write)
    yield transport
    # Each exec's thread posts its last frame to this loop, so it must finish while the loop runs.
    for socket in transport.execs:
        await to_thread.run_sync(socket.thread.join, 10)
    assert transport.close_calls == len(transport.clients)


@pytest.mark.skipif(find_spec('sprites') is None, reason='sprites-py not installed')
class TestSprites:
    """Sprites, through the SDK fake the harness's own Sprites tests use."""

    def test_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(sprites_provider.KEY_NAME, raising=False)
        provider = sprites_provider.SpritesProvider()
        assert provider.missing() == (
            'Add your Sprites token in /keys as SPRITE_TOKEN. Make one at https://sprites.dev/account.'
        )
        monkeypatch.setenv('SPRITE_TOKEN', 'spr-1')
        assert provider.missing() is None
        monkeypatch.setattr(base_provider, 'find_spec', not_installed)
        assert provider.missing() == (
            "Sprites support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[sprites]'."
        )

    async def test_create_reopen_delete(self, fake_sprites: 'SpriteTransport', tmp_path: Path) -> None:
        save_key(name='SPRITE_TOKEN', value='spr-1')
        provider = sprites_provider.SpritesProvider(working_dir=str(tmp_path / 'workspace'))
        ref, backend = await provider.create(github=GITHUB)
        [name] = fake_sprites.created
        assert ref == backend.ref == WorkspaceRef(provider='sprites', id=name)
        assert {client.token for client in fake_sprites.clients} == {'spr-1'}
        await give_github_login(backend, GITHUB)
        assert signed_in(Path(os.environ['HOME'])) == SIGNED_IN
        # The token went by the filesystem API, never in an exec URL.
        assert not any('gho_x' in socket.query_url for socket in fake_sprites.execs)
        reopened = provider.reopen(ref)
        # `request_env`'s keys reach a command as its own `env`.
        assert (await reopened.run(['printenv', 'API_KEY'], env={'API_KEY': 'sk-1'})).stdout == 'sk-1\n'
        await provider.close(reopened)
        await provider.close(backend)
        await provider.close(backend)  # Closing again has nothing left to close.
        await provider.delete(ref)
        assert fake_sprites.names == set()
        ref, backend = await provider.create(github=None)
        await provider.close(backend)
        await provider.delete(ref)

    async def test_a_failed_create_leaves_nothing_behind(self, fake_sprites: 'SpriteTransport', tmp_path: Path) -> None:
        save_key(name='SPRITE_TOKEN', value='spr-1')
        provider = sprites_provider.SpritesProvider(working_dir=str(tmp_path / 'workspace'))
        fake_sprites.create_error = OSError('Sprites is down')
        with pytest.raises(OSError, match='Sprites is down'):
            await provider.create(github=GITHUB)

    async def test_a_sprite_whose_setup_failed_is_destroyed(
        self, fake_sprites: 'SpriteTransport', tmp_path: Path
    ) -> None:
        save_key(name='SPRITE_TOKEN', value='spr-1')
        provider = sprites_provider.SpritesProvider(working_dir=str(tmp_path / 'workspace'))
        fake_sprites.connect_error = OSError('exec refused')
        with pytest.raises(OSError, match='exec refused'):
            await provider.create(github=None)
        assert fake_sprites.names == set()


_AGENT37_BODY = TypeAdapter(dict[str, object])
_AGENT37_LAUNCH = TypeAdapter(tuple[str, dict[str, str], list[str]])

AGENT37_REF = WorkspaceRef(provider='agent37', id='ab12cd34ef')
# No UUID or hex id can contain it, and Logfire's default patterns don't match it, so a leak still shows.
AGENT37_KEY = 'zq-fake-key'


def _agent37_exec_result(stdout: str = '', *, exit_code: int = 0) -> httpx2.Response:
    return httpx2.Response(200, json={'stdout': stdout, 'stderr': '', 'exit_code': exit_code, 'truncated': False})


class FakeAgent37Wire:
    """Agent37's control and exec planes, recorded; exec is answered, never run.

    The harness's own Agent37 tests assert the same wire this way; running the exec commands here
    would launch the harness's Python supervisor as a subprocess.
    """

    def __init__(self, *, home: str, working_dir: str) -> None:
        self._real_client = httpx2.AsyncClient
        self.home = home
        self.working_dir = working_dir
        self.instance: str | None = None
        self.clients: list[httpx2.AsyncClient] = []
        self.create_bodies: list[dict[str, object]] = []
        self.exec_commands: list[str] = []
        self.launches: list[tuple[str, dict[str, str], list[str]]] = []
        self.resolved: list[str] = []
        self.create_error = False
        self.setup_error = False

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.host == 'api.agent37.com':
            assert request.headers['Authorization'] == f'Bearer {AGENT37_KEY}'
            assert 'X-Agent37-Key' not in request.headers
            if request.method == 'POST':
                assert request.url.path == '/v1/instances'
                if self.create_error:
                    raise httpx2.ConnectError('Agent37 is down', request=request)
                self.create_bodies.append(_AGENT37_BODY.validate_json(request.content))
                self.instance = AGENT37_REF.id
                return httpx2.Response(201, json={'id': AGENT37_REF.id, 'status': 'running'})
            assert request.url.path == f'/v1/instances/{AGENT37_REF.id}'
            if self.instance is None:
                return httpx2.Response(404, json={'error': {'code': 'not_found'}})
            if request.method == 'DELETE':
                self.instance = None
                return httpx2.Response(200, json={'id': AGENT37_REF.id, 'deleted': True})
            assert request.method == 'GET'
            return httpx2.Response(200, json={'id': AGENT37_REF.id, 'status': 'running'})
        assert request.url == f'https://sandbox.agent37.app/v1/instances/{AGENT37_REF.id}/exec'
        assert request.headers['X-Agent37-Key'] == AGENT37_KEY
        assert 'Authorization' not in request.headers
        command = _AGENT37_BODY.validate_json(request.content)['command']
        assert isinstance(command, str)
        self.exec_commands.append(command)
        if command.endswith('&& pwd -P'):
            return (
                _agent37_exec_result('', exit_code=1)
                if self.setup_error
                else _agent37_exec_result(f'{self.working_dir}\n')
            )
        cwd, overlay, argv = _AGENT37_LAUNCH.validate_json(shlex.split(command)[-1])
        self.launches.append((cwd, overlay, argv))
        if argv[:1] == ['printenv'] and len(argv) == 2:
            return (
                _agent37_exec_result(f'{overlay[argv[1]]}\n')
                if argv[1] in overlay
                else _agent37_exec_result('', exit_code=1)
            )
        if argv == ['sh', '-c', 'printf %s "$HOME"']:
            return _agent37_exec_result(self.home)
        script = argv[2] if argv[:2] == ['/bin/sh', '-c'] and len(argv) == 3 else ''
        if script.startswith('rest=') and '| base64' in script:
            # The shell filesystem's `realpath`: `<bytes>\n<base64>`, no symlinks to follow here.
            rest = shlex.split(script.split(';', 1)[0])[0].partition('=')[2]
            value = f'/{rest}'
            self.resolved.append(value)
            return _agent37_exec_result(f'{len(value.encode())}\n{base64.b64encode(value.encode()).decode()}')
        return _agent37_exec_result('')

    def client(self, *args: object, **kwargs: object) -> httpx2.AsyncClient:
        del args, kwargs
        made = self._real_client(transport=httpx2.MockTransport(self.handle))
        self.clients.append(made)
        return made


@pytest.fixture
def fake_agent37(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeAgent37Wire]:
    """Agent37's wire as `httpx2.AsyncClient`, which every client Pax makes is wired to."""
    wire = FakeAgent37Wire(home=str(tmp_path / 'home'), working_dir=str(tmp_path / 'workspace'))
    monkeypatch.setattr(httpx2, 'AsyncClient', wire.client)
    monkeypatch.delenv(agent37_provider.KEY_NAME, raising=False)
    yield wire
    assert all(client.is_closed for client in wire.clients)


class TestAgent37:
    """Agent37, through a fake of its control and exec planes."""

    def test_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(agent37_provider.KEY_NAME, raising=False)
        provider = agent37_provider.Agent37Provider()
        assert provider.missing(desktop=True) == (
            'Agent37 has no desktop for /computer-use. Use another provider, such as e2b or daytona.'
        )
        assert provider.missing() == (
            'Add your Agent37 API key in /keys as AGENT37_API_KEY. '
            'Make one at https://www.agent37.com/docs/agents-api/concepts#two-planes-one-key.'
        )
        monkeypatch.setenv(agent37_provider.KEY_NAME, AGENT37_KEY)
        assert provider.missing() is None
        monkeypatch.setattr(base_provider, 'find_spec', not_installed)
        assert provider.missing() == (
            "Agent37 support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[agent37]'."
        )

    async def test_create_reopen_delete(self, fake_agent37: FakeAgent37Wire) -> None:
        save_key(name='AGENT37_API_KEY', value=AGENT37_KEY)
        provider = agent37_provider.Agent37Provider(working_dir=fake_agent37.working_dir)
        ref, backend = await provider.create(github=GITHUB)
        assert ref == backend.ref == AGENT37_REF
        assert fake_agent37.create_bodies == [{'template': 'agent37-base', 'auto_sleep': False}]
        await give_github_login(backend, GITHUB)
        # The token went into the sandbox home by the file writes, base64-encoded in their commands:
        # never plain in a command, and the exec plane is a POST body, never a URL.
        assert {path.rsplit('/', 1)[-1] for path in fake_agent37.resolved} >= {'github-token', 'hosts.yml'}
        assert not any('gho_x' in command for command in fake_agent37.exec_commands)
        assert any(
            base64.b64encode(GITHUB.token.encode()).decode() in command for command in fake_agent37.exec_commands
        )
        reopened = provider.reopen(ref)
        # Pax's own environment reaches a command that brought none; the caller's env wins over it.
        assert (await reopened.run(['printenv', 'GIT_TERMINAL_PROMPT'])).stdout == '0\n'
        assert (await reopened.run(['printenv', 'API_KEY'], env={'API_KEY': 'sk-1'})).stdout == 'sk-1\n'
        assert (
            await reopened.run(['printenv', 'GIT_TERMINAL_PROMPT'], env={'GIT_TERMINAL_PROMPT': '1'})
        ).stdout == '1\n'
        # Every launch ran in the provider's working directory, so its `working_dir` reached the backend.
        assert {cwd for cwd, _, _ in fake_agent37.launches} == {fake_agent37.working_dir}
        await provider.close(reopened)
        await provider.close(backend)
        await provider.close(backend)  # Closing again has nothing left to close.
        await provider.delete(ref)
        assert fake_agent37.instance is None
        await provider.delete(ref)  # Deleting an instance that is already gone is fine.
        ref, backend = await provider.create(github=None)
        await provider.close(backend)
        await provider.delete(ref)

    async def test_github_token_absent_from_telemetry(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """With Pax's observability plugin on and content included, the GitHub token reaches no exported span."""
        from tests.pax.test_logfire import Recorder, close as close_plugin, load_logfire, make_host

        save_key(name='AGENT37_API_KEY', value=AGENT37_KEY)
        recorder = Recorder()
        monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.logfire.logfire.configure', recorder.configure)
        # The transport delegates to the wire before instrumentation wraps it, as in test_logfire's httpx tests:
        # a MockTransport would bypass the instrumentor's class-level wrap and trace nothing.
        wire = FakeAgent37Wire(home=str(tmp_path / 'home'), working_dir=str(tmp_path / 'workspace'))

        async def handle_async_request(
            transport: httpx2.AsyncHTTPTransport, request: httpx2.Request
        ) -> httpx2.Response:
            del transport
            return await wire.handle(request)

        monkeypatch.setattr(httpx2.AsyncHTTPTransport, 'handle_async_request', handle_async_request)

        real_client = httpx2.AsyncClient

        def client(*args: object, **kwargs: object) -> httpx2.AsyncClient:
            del args, kwargs
            made = real_client(transport=httpx2.AsyncHTTPTransport())
            wire.clients.append(made)
            return made

        plugin = load_logfire(make_host(httpx=True, include_content=True, ui_events=False))
        await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
        monkeypatch.setattr(httpx2, 'AsyncClient', client)
        provider = agent37_provider.Agent37Provider(working_dir=wire.working_dir)
        try:
            ref, backend = await provider.create(github=GITHUB)
            await give_github_login(backend, GITHUB)
        finally:
            await close_plugin(plugin)
        serialized = json.dumps(
            [
                {
                    'name': span.name,
                    'attributes': dict(span.attributes or {}),
                    'events': [
                        {'name': event.name, 'attributes': dict(event.attributes or {})} for event in span.events
                    ],
                }
                for span in recorder.spans()
            ],
            default=str,
        )
        # The exec requests really were traced...
        assert 'sandbox.agent37.app' in serialized
        # ...but the token is in none of it, plain or base64-encoded.
        assert GITHUB.token not in serialized
        assert base64.b64encode(GITHUB.token.encode()).decode() not in serialized
        await provider.close(backend)
        await provider.delete(ref)
        assert all(client.is_closed for client in wire.clients)

    async def test_key_header_is_scrubbed_from_telemetry(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """With HTTP requests traced and content included, the exported key header is redacted.

        OTel's header capture variable adds a second attribute for the header, its name spelled with underscores.
        """
        from tests.pax.test_logfire import Recorder, close as close_plugin, load_logfire, make_host

        save_key(name='AGENT37_API_KEY', value=AGENT37_KEY)
        monkeypatch.setenv('OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_REQUEST', 'X-Agent37-Key')
        recorder = Recorder()
        monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.logfire.logfire.configure', recorder.configure)
        wire = FakeAgent37Wire(home=str(tmp_path / 'home'), working_dir=str(tmp_path / 'workspace'))

        async def handle_async_request(
            transport: httpx2.AsyncHTTPTransport, request: httpx2.Request
        ) -> httpx2.Response:
            del transport
            return await wire.handle(request)

        monkeypatch.setattr(httpx2.AsyncHTTPTransport, 'handle_async_request', handle_async_request)

        plugin = load_logfire(make_host(httpx=True, include_content=True))
        await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
        provider = agent37_provider.Agent37Provider(working_dir=wire.working_dir)
        try:
            ref, backend = await provider.create(github=None)
            telemetry.record('setting {setting} changed', setting='sessions.naming')
            telemetry.record('key saved', key_name='AGENT37_API_KEY')
        finally:
            await close_plugin(plugin)
        await provider.close(backend)
        await provider.delete(ref)

        attributes = [dict(span.attributes or {}) for span in recorder.spans()]
        for name in ('http.request.header.x-agent37-key', 'http.request.header.x_agent37_key'):
            headers = [a[name] for a in attributes if name in a]
            assert headers
            assert all(header == (f"[Scrubbed due to '{name}']",) for header in headers)
        serialized = json.dumps(
            [
                {
                    'name': span.name,
                    'attributes': dict(span.attributes or {}),
                    'events': [
                        {'name': event.name, 'attributes': dict(event.attributes or {})} for event in span.events
                    ],
                }
                for span in recorder.spans()
            ],
            default=str,
        )
        assert AGENT37_KEY not in serialized
        # The names `keep_names` exempts from scrubbing are still exported.
        assert [a['setting'] for a in attributes if 'setting' in a] == ['sessions.naming']
        assert [a['key_name'] for a in attributes if 'key_name' in a] == ['AGENT37_API_KEY']

    async def test_a_create_that_never_reaches_agent37_leaves_nothing_behind(
        self, fake_agent37: FakeAgent37Wire
    ) -> None:
        # A connect error: nothing was sent, so no instance can exist. A response lost after Agent37
        # received the create is not covered here because `Agent37SandboxBackend` does not recover it yet:
        # https://github.com/pydantic/pydantic-ai/issues/20325
        save_key(name='AGENT37_API_KEY', value=AGENT37_KEY)
        fake_agent37.create_error = True
        with pytest.raises(WorkspaceError, match='The Agent37 control request failed\\.'):
            await agent37_provider.Agent37Provider(working_dir=fake_agent37.working_dir).create(github=GITHUB)
        assert fake_agent37.instance is None

    async def test_an_instance_whose_setup_failed_is_destroyed(self, fake_agent37: FakeAgent37Wire) -> None:
        save_key(name='AGENT37_API_KEY', value=AGENT37_KEY)
        fake_agent37.setup_error = True
        with pytest.raises(WorkspaceError, match='Could not open the configured working directory'):
            await agent37_provider.Agent37Provider(working_dir=fake_agent37.working_dir).create(github=None)
        assert fake_agent37.instance is None


@pytest.fixture
async def fake_opensandbox(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> 'AsyncIterator[FakeOpenSandbox]':
    """The harness's OpenSandbox fake server, behind every transport the SDK opens, at the address in `/keys`."""
    import httpx

    from tests.harness.opensandbox_sandbox.fake_opensandbox import (
        API_KEY,
        DOMAIN,
        FakeOpenSandbox,
        OwnedTransport,
        reap,
    )

    server = FakeOpenSandbox(pid_dir=str(tmp_path / 'pids'))

    def transport(**_: object) -> OwnedTransport:
        return OwnedTransport(server)

    monkeypatch.setattr(httpx, 'AsyncHTTPTransport', transport)
    # The fake's commands get only the environment they are sent; a real sandbox has a home of its own.
    monkeypatch.setattr(opensandbox_provider, 'SANDBOX_ENV', {**SANDBOX_ENV, 'HOME': os.environ['HOME']})
    monkeypatch.setenv('OPENSANDBOX_DISABLE_METRICS', '1')
    save_key(name='OPEN_SANDBOX_DOMAIN', value=DOMAIN)
    save_key(name='OPEN_SANDBOX_API_KEY', value=API_KEY)
    yield server
    await reap(server)


@pytest.mark.skipif(find_spec('opensandbox') is None, reason='opensandbox not installed')
class TestOpenSandbox:
    """OpenSandbox, through the fake server the harness's own OpenSandbox tests use."""

    def test_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv('OPEN_SANDBOX_DOMAIN', raising=False)
        provider = opensandbox_provider.OpenSandboxProvider()
        assert provider.missing() == (
            "Add your OpenSandbox server's address in /keys as OPEN_SANDBOX_DOMAIN, such as localhost:8080 or "
            'https://sandbox.example.com (an address without a scheme uses HTTPS unless it is this machine), '
            'and its API key as OPEN_SANDBOX_API_KEY if it needs one.'
        )
        monkeypatch.setenv('OPEN_SANDBOX_DOMAIN', 'https://sandbox.example.com')
        assert provider.missing() is None
        monkeypatch.setattr(base_provider, 'find_spec', not_installed)
        assert provider.missing() == (
            "OpenSandbox support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[opensandbox]'."
        )

    @pytest.mark.parametrize(
        ('domain', 'scheme'),
        [
            pytest.param('https://opensandbox.invalid', 'https', id='https'),
            pytest.param('http://opensandbox.invalid', 'http', id='http'),
            pytest.param('opensandbox.invalid:8080', 'https', id='no-scheme-remote'),
            pytest.param('localhost:8080', 'http', id='no-scheme-localhost'),
            pytest.param('[::1]:8080', 'http', id='no-scheme-ipv6-loopback'),
        ],
    )
    async def test_the_server_scheme(
        self,
        fake_opensandbox: 'FakeOpenSandbox',
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        domain: str,
        scheme: str,
    ) -> None:
        """Plain HTTP would carry the API key and the GitHub token readable, so only this machine gets it unasked."""
        import httpx

        from tests.harness.opensandbox_sandbox.fake_opensandbox import OwnedTransport

        urls: list[httpx.URL] = []

        class Recording(OwnedTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                urls.append(request.url)
                return await super().handle_async_request(request)

        def transport(**_: object) -> Recording:
            return Recording(fake_opensandbox)

        monkeypatch.setattr(httpx, 'AsyncHTTPTransport', transport)
        save_key(name='OPEN_SANDBOX_DOMAIN', value=domain)
        provider = opensandbox_provider.OpenSandboxProvider(working_dir=str(tmp_path.resolve()))
        ref, backend = await provider.create(github=GITHUB)
        assert (await backend.run(['echo', 'ok'])).stdout == 'ok\n'
        await provider.close(backend)
        await provider.delete(ref)
        # The API, the credential vault and the commands alike.
        assert {url.path.rsplit('/', 1)[-1] for url in urls} >= {'sandboxes', 'credential-vault', 'command'}
        assert {url.scheme for url in urls} == {scheme}

    async def test_create_reopen_delete(self, fake_opensandbox: 'FakeOpenSandbox', tmp_path: Path) -> None:
        provider = opensandbox_provider.OpenSandboxProvider(working_dir=str(tmp_path.resolve()))
        ref, backend = await provider.create(github=GITHUB)
        made = fake_opensandbox.sandboxes[ref.id]
        assert ref == backend.ref == WorkspaceRef(provider='opensandbox', id=made.id)
        # The proxy needs a sandbox that reaches only the hosts it allows.
        assert made.network_policy == {
            'defaultAction': 'deny',
            'egress': [{'action': 'allow', 'target': host} for host in GITHUB_HOSTS],
        }
        assert made.credential_proxy == {'enabled': True}
        assert made.credential_vault == {
            'credentials': [
                {'name': 'github-0', 'source': {'value': GITHUB.basic, 'type': 'inline'}},
                {'name': 'github-1', 'source': {'value': GITHUB.bearer, 'type': 'inline'}},
            ],
            'bindings': [
                {
                    'name': host.replace('.', '-'),
                    'match': {'schemes': ['https'], 'hosts': [host]},
                    'auth': {
                        'type': 'customHeaders',
                        'headers': [{'name': 'Authorization', 'credential': credential}],
                    },
                }
                for host, credential in zip(GITHUB_HOSTS, ['github-0', 'github-1', 'github-1'])
            ],
        }
        # The sandbox's `git` and `gh` hold only the stand-in the proxy replaces.
        stand_in = GitHubCredential(login='Ada', token='placeholder')
        assert signed_in(Path(os.environ['HOME'])) == {
            '.config/pax/github-token': ('placeholder', 0o600),
            '.config/gh/hosts.yml': (
                f'github.com:\n    oauth_token: {stand_in.token}\n    user: Ada\n    git_protocol: https\n',
                0o600,
            ),
        }
        reopened = provider.reopen(ref)
        # `request_env`'s keys reach a command as its own `env`.
        assert (await reopened.run(['printenv', 'API_KEY'], env={'API_KEY': 'sk-1'})).stdout == 'sk-1\n'
        await provider.close(reopened)
        await provider.close(backend)
        await provider.delete(ref)
        assert fake_opensandbox.sandboxes == {}
        assert fake_opensandbox.opened_transports == fake_opensandbox.closed_transports

        ref, backend = await provider.create(github=None)
        made = fake_opensandbox.sandboxes[ref.id]
        # Without a login, the server's own network policy applies.
        assert (made.network_policy, made.credential_proxy, made.credential_vault) == (None, None, None)
        await provider.close(backend)
        await provider.delete(ref)

    async def test_a_failed_create_leaves_nothing_behind(
        self, fake_opensandbox: 'FakeOpenSandbox', monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(opensandbox_provider, 'SANDBOX_ENV', {**SANDBOX_ENV, 'HOME': 'relative'})
        provider = opensandbox_provider.OpenSandboxProvider(working_dir=str(tmp_path.resolve()))
        with pytest.raises(RuntimeError, match='no home folder'):
            await provider.create(github=GITHUB)
        assert fake_opensandbox.sandboxes == {}
        assert fake_opensandbox.opened_transports == fake_opensandbox.closed_transports
        fake_opensandbox.refuse = (500, 'DOCKER::DOWN')
        with pytest.raises(Exception, match='DOWN'):
            await provider.create(github=GITHUB)


@pytest.fixture
async def fake_cluster(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> 'AsyncIterator[FakeCluster]':
    """The harness's fake agent-sandbox cluster, whose claims run commands here, with its warm pool in `/keys`."""
    from tests.harness.kubernetes_sandbox.fake_sandboxd import FakeCluster

    cluster = FakeCluster(tmp_path / 'cluster')
    monkeypatch.setattr('pydantic_ai_harness.kubernetes_sandbox._backend.AsyncSandboxClient', cluster.client)
    save_key(name='CLAI_KUBERNETES_WARM_POOL', value='pool')
    try:
        yield cluster
    finally:
        await cluster.close()


@pytest.mark.skipif(
    find_spec('k8s_agent_sandbox') is None or find_spec('grpc') is None, reason='k8s-agent-sandbox not installed'
)
class TestKubernetes:
    """Kubernetes, through the fake cluster the harness's own Kubernetes tests use."""

    def test_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv('PAX_KUBERNETES_WARM_POOL', raising=False)
        monkeypatch.delenv('CLAI_KUBERNETES_WARM_POOL', raising=False)
        monkeypatch.setattr(kubernetes_provider, 'absolute_program', installed)
        monkeypatch.setattr(kubernetes_provider, 'shadowing_program', not_installed)
        provider = kubernetes_provider.KubernetesProvider()
        assert provider.missing() == (
            'Add the agent-sandbox warm pool to claim sandboxes from in /keys as PAX_KUBERNETES_WARM_POOL, '
            "and its namespace as PAX_KUBERNETES_NAMESPACE if it is not 'default'. "
            "kubectl's current context names the cluster."
        )
        monkeypatch.setenv('CLAI_KUBERNETES_WARM_POOL', 'legacy-pool')
        assert provider.missing() is None
        monkeypatch.delenv('CLAI_KUBERNETES_WARM_POOL', raising=False)
        monkeypatch.setenv('PAX_KUBERNETES_WARM_POOL', 'pool')
        assert provider.missing() is None
        monkeypatch.setattr(kubernetes_provider, 'absolute_program', not_installed)
        assert provider.missing() == 'Install kubectl: Pax reaches the sandbox pods through kubectl port-forward.'
        monkeypatch.setattr(base_provider, 'find_spec', not_installed)
        assert provider.missing() == (
            "Kubernetes support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[kubernetes]'."
        )

    @pytest.mark.parametrize(
        ('platform', 'filename', 'refused'),
        [
            ('win32', 'kubectl.exe', True),
            # Windows appends only `.exe` to a bare `kubectl`.
            ('win32', 'kubectl.cmd', False),
            ('win32', 'kubectl', False),
            ('linux', 'kubectl.exe', False),
        ],
    )
    async def test_a_kubectl_in_the_working_directory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str, filename: str, refused: bool
    ) -> None:
        """Windows would start it instead of the `kubectl` on `PATH`, and the SDK takes no path to `kubectl`."""
        monkeypatch.setattr(kubernetes_provider, 'absolute_program', installed)
        monkeypatch.setattr(kubernetes_provider, 'shadowing_program', not_installed)
        monkeypatch.setattr(kubernetes_provider, 'sys', SimpleNamespace(platform=platform))
        monkeypatch.setenv('PAX_KUBERNETES_WARM_POOL', 'pool')
        monkeypatch.chdir(tmp_path)
        (tmp_path / filename).write_text('')
        message = (
            'The folder Pax runs in holds kubectl.exe, which Windows would run instead of the kubectl on PATH. '
            'Move it out, or start Pax from another folder.'
        )
        # On the event loop, where `/workspace` asks.
        assert kubernetes_provider.KubernetesProvider().missing() == (message if refused else None)

    def _plant_kubectl(self, directory: Path) -> Path:
        directory.mkdir(parents=True)
        kubectl = directory / 'kubectl'
        kubectl.write_text('#!/bin/sh\n')
        kubectl.chmod(0o755)
        return kubectl

    @pytest.mark.skipif(os.name == 'nt', reason='Windows is handled by the working-directory check above')
    def test_a_kubectl_shadowed_by_an_earlier_relative_path_entry_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """`k8s_agent_sandbox` runs `kubectl` by bare name, so an entry the working directory controls would win.

        Not a VCR test: checking for `kubectl` reads local `PATH` and files, with no provider request.
        """
        work = tmp_path / 'work'
        self._plant_kubectl(work / 'rel')
        inside = self._plant_kubectl(work / 'bin')
        absolute = self._plant_kubectl(tmp_path / 'bin')
        monkeypatch.setattr(kubernetes_provider, 'sys', SimpleNamespace(platform='linux'))
        monkeypatch.setenv('PAX_KUBERNETES_WARM_POOL', 'pool')
        monkeypatch.chdir(work)
        for entry, shadow in (('rel', os.path.join('rel', 'kubectl')), (str(inside.parent), str(inside))):
            monkeypatch.setenv('PATH', os.pathsep.join([entry, str(absolute.parent)]))
            assert kubernetes_provider.KubernetesProvider().missing() == (
                f'A PATH entry inside the folder Pax runs in, or a relative one, would run {shadow} instead of an '
                'installed kubectl. Remove that entry from PATH, or start Pax from another folder.'
            )

    @pytest.mark.skipif(os.name == 'nt', reason='Windows is handled by the working-directory check above')
    @pytest.mark.parametrize('order', ['relative-after', 'relative-without-kubectl'])
    def test_a_kubectl_not_shadowed_is_allowed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, order: str
    ) -> None:
        """A relative entry after the absolute one, or one without `kubectl`, doesn't shadow the real `kubectl`.

        Not a VCR test: checking for `kubectl` reads local `PATH` and files, with no provider request.
        """
        work = tmp_path / 'work'
        absolute = self._plant_kubectl(tmp_path / 'bin')
        if order == 'relative-after':
            self._plant_kubectl(work / 'rel')
            path = [str(absolute.parent), 'rel']
        else:
            (work / 'rel').mkdir(parents=True)
            path = ['rel', str(absolute.parent)]
        monkeypatch.setattr(kubernetes_provider, 'sys', SimpleNamespace(platform='linux'))
        monkeypatch.setenv('PAX_KUBERNETES_WARM_POOL', 'pool')
        monkeypatch.chdir(work)
        monkeypatch.setenv('PATH', os.pathsep.join(path))
        assert kubernetes_provider.KubernetesProvider().missing() is None

    async def test_create_reopen_delete(self, fake_cluster: 'FakeCluster', monkeypatch: pytest.MonkeyPatch) -> None:
        fake_cluster.pools.add('pax-pool')
        monkeypatch.setenv('PAX_KUBERNETES_WARM_POOL', 'pax-pool')
        monkeypatch.setenv('PAX_KUBERNETES_NAMESPACE', 'pax-sandboxes')
        monkeypatch.setenv('CLAI_KUBERNETES_NAMESPACE', 'legacy-sandboxes')
        provider = kubernetes_provider.KubernetesProvider(working_dir=str(fake_cluster.base / 'checkout'))
        ref, backend = await provider.create(github=GITHUB)
        [(namespace, claim)] = fake_cluster.claims
        assert ref == backend.ref == WorkspaceRef(provider='kubernetes', id=f'{namespace}/{claim}')
        # No time limit: the claim lives until `/workspace delete`.
        assert fake_cluster.created == [
            ('pax-pool', 'pax-sandboxes', {'shutdown_after_seconds': None, 'sandbox_ready_timeout': 180})
        ]
        await give_github_login(backend, GITHUB)
        assert signed_in(Path(os.environ['HOME'])) == SIGNED_IN
        reopened = provider.reopen(ref)
        # `request_env`'s keys reach a command as its own `env`.
        assert (await reopened.run(['printenv', 'API_KEY'], env={'API_KEY': 'sk-1'})).stdout == 'sk-1\n'
        await provider.close(reopened)
        await provider.close(backend)
        await provider.delete(ref)
        assert fake_cluster.claims == {}
        ref, backend = await provider.create(github=None)
        await provider.close(backend)
        await provider.delete(ref)
        # Legacy `CLAI_KUBERNETES_*` fallback still reaches the cluster when `PAX_KUBERNETES_*` is unset.
        monkeypatch.delenv('PAX_KUBERNETES_WARM_POOL', raising=False)
        monkeypatch.delenv('PAX_KUBERNETES_NAMESPACE', raising=False)
        ref, backend = await provider.create(github=None)
        assert fake_cluster.created[-1] == (
            'pool',
            'legacy-sandboxes',
            {'shutdown_after_seconds': None, 'sandbox_ready_timeout': 180},
        )
        await provider.close(backend)
        await provider.delete(ref)

    async def test_a_failed_create_leaves_nothing_behind(self, fake_cluster: 'FakeCluster') -> None:
        provider = kubernetes_provider.KubernetesProvider(working_dir=str(fake_cluster.base / 'checkout'))
        fake_cluster.create_error = OSError('the cluster is down')
        with pytest.raises(OSError, match='the cluster is down'):
            await provider.create(github=GITHUB)
        assert fake_cluster.claims == {}
        assert all(client.closed for client in fake_cluster.clients)


LocalEngine = Literal['smolmachines', 'smolvm CLI', 'boxlite']


@dataclass
class LocalHost:
    """A host `/workspace local` runs on, the engine it runs the VM with, and its VMs' states, by name."""

    engine: LocalEngine
    provider: type[local_provider.SmolProvider] | type[local_provider.BoxLiteProvider]
    harness: str
    """The provider name the harness gives its own VMs' refs, which `/workspace` must not take for its own."""
    states: Callable[[], dict[str, str]]
    stop: Callable[[str], None]
    """Stop a VM, as it is after this machine restarts."""

    @property
    def words(self) -> list[str]:
        """What the user types after `/workspace`."""
        return self.provider().name.split()


@pytest.fixture
def fake_smolvm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> 'FakeSmolvm':
    """The harness's fake `smolvm` CLI, in an absolute `PATH` directory, as its own tests set it up."""
    from tests.harness.smol_sandbox.fake_smolvm import install_fake_smolvm

    return install_fake_smolvm(monkeypatch, tmp_path)


@pytest.fixture(
    params=[
        pytest.param(('linux', 'smolmachines'), id='smol-linux'),
        pytest.param(('darwin', 'smolmachines'), id='smol-macos'),
        pytest.param(('win32', 'smolvm CLI'), id='smol-windows'),
        pytest.param(('linux', 'smolvm CLI'), id='smol-linux-cli'),
        pytest.param(('linux', 'boxlite'), id='boxlite-linux'),
        pytest.param(('darwin', 'boxlite'), id='boxlite-macos'),
    ]
)
def local_host(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_smolvm: 'FakeSmolvm'
) -> Iterator[LocalHost]:
    """A host of each OS each `/workspace local` engine runs on: smolmachines has no Windows wheel, BoxLite no Windows build.

    smolmachines' and BoxLite's VMs are the harness's fakes, whose commands run here; the `smolvm` CLI is `fake_smolvm`.
    """
    platform, engine = cast('tuple[str, LocalEngine]', request.param)
    monkeypatch.setattr(local_provider.sys, 'platform', platform)
    # The fakes' commands get only the environment they are sent; a real VM has a home of its own.
    monkeypatch.setattr(local_provider, 'SANDBOX_ENV', {**SANDBOX_ENV, 'HOME': os.environ['HOME']})
    if engine == 'boxlite':
        # BoxLite has wheels for macOS and Linux only, up to Python 3.14, so some test jobs lack it.
        if find_spec('boxlite') is None:  # pragma: lax no cover
            pytest.skip('boxlite not installed')
        from tests.harness.boxlite_sandbox.fake_boxlite import FakeBoxLite

        boxes = FakeBoxLite(tmp_path.resolve())
        monkeypatch.setattr('pydantic_ai_harness.boxlite_sandbox._backend.boxlite', boxes.module)
        yield LocalHost(
            engine,
            local_provider.BoxLiteProvider,
            'boxlite',
            lambda: {name: box.status for name, box in boxes.boxes.items()},
            boxes.stop,
        )
        boxes.close()
        return
    if engine == 'smolmachines':
        # smolmachines has wheels for macOS and Linux only, so some test jobs lack it.
        if find_spec('smol') is None:  # pragma: lax no cover
            pytest.skip('smolmachines not installed')
        from tests.harness.smol_sandbox.fake_smol import FakeSmol

        control = FakeSmol(tmp_path.resolve())
        for module in ('_backend', '_capability'):
            monkeypatch.setattr(f'pydantic_ai_harness.smol_sandbox.{module}.smol', control.module)

        def stop(name: str) -> None:
            control.vms[name].state = 'stopped'

        yield LocalHost(
            engine,
            local_provider.SmolProvider,
            'smol',
            lambda: {name: vm.state for name, vm in control.vms.items()},
            stop,
        )
        return
    monkeypatch.setattr(local_provider, 'find_spec', not_installed)
    yield LocalHost(
        engine,
        local_provider.SmolProvider,
        'smol',
        lambda: dict(fake_smolvm.machines),
        lambda name: fake_smolvm.machines.update({name: 'stopped'}),
    )


VM_NAME = r'pydantic-ai-[0-9a-f]{32}'

LOCAL_CHOICE = (
    '/workspace local runs a new conversation in a VM on this machine. Pick its engine: '
    '/workspace local smol (SmolVM) or /workspace local boxlite (BoxLite).'
)


class TestLocal:
    """`/workspace local smol` and `/workspace local boxlite`: a VM on this machine, on Linux, macOS, and Windows."""

    async def test_offered_with_a_choice_of_engine(self, checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        smol, boxlite = sandbox.PROVIDERS['local smol'], sandbox.PROVIDERS['local boxlite']
        assert (smol.name, smol.title, smol.token_in_sandbox) == ('local smol', 'SmolVM', True)
        assert (boxlite.name, boxlite.title, boxlite.token_in_sandbox) == ('local boxlite', 'BoxLite', True)
        assert 'local' not in sandbox.PROVIDERS
        plugin = plugin_of(load(checkout))
        [command, alias, computer_use_command] = plugin.get_commands()
        assert (command.name, alias.name, computer_use_command.name) == ('workspace', 'sandbox', 'computer-use')
        assert command.description == (
            'Run a new conversation in a sandbox (local smol, local boxlite, e2b, boxd, daytona, opensandbox, modal, '
            "render, sprites, kubernetes, agent37; local ones run a VM on this machine), wrap this folder's commands in "
            'bubblewrap on Linux, or show where it runs'
        )
        assert await plugin.command([]) == (
            'This conversation runs on this machine. /workspace local smol or /workspace local boxlite or '
            '/workspace e2b or /workspace boxd or /workspace daytona or /workspace opensandbox or /workspace modal '
            'or /workspace render or /workspace sprites or /workspace kubernetes or /workspace agent37 moves a new '
            'conversation into a '
            'sandbox.'
        )
        assert list(plugin.complete(['local', ''])) == ['smol', 'boxlite']
        assert list(plugin.complete(['e2b', ''])) == ['--no-github', '--github']
        assert list(plugin.complete(['local', 'smol', ''])) == ['--no-github', '--github']
        assert list(plugin.complete(['local', 'smol', '--no-github', ''])) == []
        # `/workspace local` alone asks which engine, saying what each still needs here, and moves nothing.
        monkeypatch.setattr(local_provider, 'find_spec', installed)
        assert await plugin.command(['local']) == LOCAL_CHOICE
        monkeypatch.setattr(local_provider, 'find_spec', not_installed)
        monkeypatch.setattr(local_provider.sys, 'platform', 'win32')
        monkeypatch.setenv('PATH', '')
        assert await plugin.command(['local']) == '\n'.join(
            [LOCAL_CHOICE, f'SmolVM: {local_provider.SmolProvider().missing()}', 'BoxLite: ' + BOXLITE_ON_WINDOWS]
        )
        assert plugin.host.conversation.messages == []
        with pytest.raises(
            ValueError, match=r'^Usage: /workspace \[local smol \| local boxlite \| e2b \| .* \| delete\]$'
        ):
            await plugin.command(['local', 'smolvm'])
        with pytest.raises(ValueError, match=r'^Usage: '):
            await plugin.command(['smol'])

    @pytest.mark.parametrize(
        ('platform', 'machine'), [('linux', 'x86_64'), ('darwin', 'arm64'), ('darwin', 'x86_64'), ('win32', 'AMD64')]
    )
    def test_missing(self, platform: str, machine: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(local_provider.sys, 'platform', platform)
        monkeypatch.setattr(local_provider.platform, 'machine', lambda: machine)
        smol, boxlite = local_provider.SmolProvider(), local_provider.BoxLiteProvider()
        empty = tmp_path / 'empty'
        empty.mkdir()
        monkeypatch.setenv('PATH', str(empty))
        # Neither needs a key.
        monkeypatch.setattr(local_provider, 'find_spec', installed)
        assert smol.missing() is None
        assert boxlite.missing() is None
        monkeypatch.setattr(local_provider, 'find_spec', not_installed)
        cli = tmp_path / 'bin'
        cli.mkdir()
        for name in ('smolvm', 'smolvm.exe'):
            (cli / name).touch(mode=0o755)
        monkeypatch.setenv('PATH', f'{empty}{os.pathsep}{cli}')
        assert smol.missing() is None
        # Never one in the current directory, such as a checkout's, nor on a relative `PATH` entry.
        monkeypatch.chdir(tmp_path / 'bin')
        monkeypatch.setenv('PATH', f'.{os.pathsep}{empty}')
        on_intel_mac = machine == 'x86_64' and platform == 'darwin'
        assert smol.missing() == (
            'Install SmolVM: unzip the windows-x86_64 release from https://github.com/smol-machines/smolvm/releases '
            'into a folder on PATH. It needs the Windows Hypervisor Platform. '
            '/workspace local smol on Windows has not been tested on a Windows host yet.'
            if platform == 'win32'
            else 'SmolVM runs only on Macs with Apple silicon.'
            if on_intel_mac
            else "SmolVM support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[local]'."
        )
        assert boxlite.missing() == (
            BOXLITE_ON_WINDOWS
            if platform == 'win32'
            else 'BoxLite runs only on Macs with Apple silicon.'
            if on_intel_mac
            else "BoxLite support is not installed. Install Pax with it: uv tool install 'pydantic-ai-pax[local]'. "
            'It needs Python 3.14 or older.'
        )

    async def test_boxlite_deletes_nothing_without_boxlite(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(local_provider.sys, 'platform', 'win32')
        monkeypatch.setattr(local_provider, 'find_spec', not_installed)
        with pytest.raises(WorkspaceUnavailableError, match='BoxLite does not run on Windows'):
            await local_provider.BoxLiteProvider().delete(WorkspaceRef(provider='local-boxlite', id='x'))

    async def test_create_reopen_delete(self, local_host: LocalHost, fake_smolvm: 'FakeSmolvm', tmp_path: Path) -> None:
        provider = local_host.provider(working_dir=str(tmp_path.resolve() / 'workspace'))
        assert provider.missing() is None
        ref, backend = await provider.create(github=GITHUB)
        # Not `local`, which names this machine's own folder, nor the harness's, which its capabilities make too.
        assert ref.provider == f'local-{local_host.words[1]}'
        assert re.fullmatch(VM_NAME, ref.id)
        assert (tmp_path / 'workspace').is_dir()
        if local_host.engine == 'smolvm CLI':
            # The VM pulls an image with bash and git, which the copy of the checkout needs, and reaches GitHub.
            assert fake_smolvm.created == [['--name', ref.id, '--net', '--image', local_provider.IMAGE]]
        else:
            assert fake_smolvm.created == []
        assert (await backend.run(['printenv', 'GIT_TERMINAL_PROMPT'])).stdout == '0\n'
        await give_github_login(backend, GITHUB)
        assert signed_in(Path(os.environ['HOME'])) == SIGNED_IN
        reopened = provider.reopen(ref)
        # `request_env`'s keys reach a command as its own `env`.
        assert (await reopened.run(['printenv', 'API_KEY'], env={'API_KEY': 'sk-1'})).stdout == 'sk-1\n'
        await provider.close(reopened)
        await provider.close(backend)
        await provider.delete(ref)
        await provider.delete(ref)  # One already gone is fine.
        assert local_host.states() == {}
        with pytest.raises(WorkspaceUnavailableError, match='no longer exists'):
            await provider.reopen(ref).run(['true'])
        # Closing a deleted VM's workspace, as `/workspace delete` does, has nothing left to write back.
        await provider.close(reopened)

    async def test_closing_boots_no_vm(self, local_host: LocalHost, tmp_path: Path) -> None:
        provider = local_host.provider(working_dir=str(tmp_path.resolve() / 'workspace'))
        ref, backend = await provider.create(github=None)
        await provider.close(backend)
        # As after Pax restarts: a conversation reopened and closed without a command leaves its VM stopped.
        local_host.stop(ref.id)
        await provider.close(provider.reopen(ref))
        assert local_host.states() == {ref.id: 'stopped'}
        await provider.delete(ref)
        # Nor one whose operations could not reach the VM, deleted since.
        gone = provider.reopen(ref)
        with pytest.raises(WorkspaceUnavailableError, match='no longer exists'):
            await gone.working_dir()
        with pytest.raises(WorkspaceUnavailableError, match='no longer exists'):
            await gone.run(['true'])
        await provider.close(gone)
        assert local_host.states() == {}

    async def test_a_conversation_runs_in_the_vm(
        self, local_host: LocalHost, checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        git(checkout, 'remote', 'remove', 'origin')
        Path(os.environ['HOME']).mkdir()
        provider = local_host.provider(working_dir=str(tmp_path.resolve() / 'workspace'))
        monkeypatch.setattr(sandbox, 'PROVIDERS', {provider.name: provider})
        monkeypatch.setattr(sandbox, 'gh_token', not_installed)
        loaded = load(checkout)
        session = on_screen(loaded, checkout, shell=True)
        message = await plugin_of(loaded).command(local_host.words)
        ref = history_sandbox(session.messages)
        assert ref is not None and ref.provider == f'local-{local_host.words[1]}'
        assert message.startswith(f'This conversation now runs in {provider.title} sandbox {ref.id}. ')
        copy = tmp_path / 'workspace'
        assert git(copy, 'rev-parse', 'HEAD') == git(checkout, 'rev-parse', 'HEAD')
        result = await session.prompt('where?')
        assert result.response.workspace_ref == ref
        assert plugin_of(loaded).get_status_segments()[0]() == f'{provider.name} sandbox'
        # A VM of the user's own `SmolSandbox` or `BoxLiteSandbox` is not a `/workspace` sandbox.
        assert history_sandbox(worked_in(WorkspaceRef(provider=local_host.harness, id=ref.id))) is None
        assert await plugin_of(loaded).command(['delete']) == (
            f'Deleted {provider.title} sandbox {ref.id}. Run /new to start another conversation.'
        )


BOXLITE_ON_WINDOWS = 'BoxLite does not run on Windows: use /workspace local smol.'


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch, fake_smolvm: 'FakeSmolvm') -> 'FakeSmolvm':
    """A Windows host, where `/workspace local smol` drives the `smolvm` CLI."""
    monkeypatch.setattr(local_provider.sys, 'platform', 'win32')
    monkeypatch.setattr(local_provider, 'find_spec', not_installed)
    monkeypatch.setattr(local_provider, 'SANDBOX_ENV', {**SANDBOX_ENV, 'HOME': os.environ['HOME']})
    return fake_smolvm


class TestLocalCli:
    """What `/workspace local smol` adds to the harness's `SmolvmCliBackend`, where smolmachines has no wheel, as on Windows."""

    async def test_close_stops_the_vm(self, windows: 'FakeSmolvm', tmp_path: Path) -> None:
        provider = local_provider.SmolProvider(working_dir=str(tmp_path.resolve() / 'workspace'))
        ref, backend = await provider.create(github=GITHUB)
        await give_github_login(backend, GITHUB)
        # The token reached the VM on a command's stdin, never on a command line of this machine.
        token = base64.b64encode(b'gho_x').decode()
        assert any(token in script for script in windows.scripts)
        assert not any(token in argument for command in windows.commands for argument in command)
        # A workspace that never reached the VM stops nothing.
        await provider.close(provider.reopen(ref))
        [name] = windows.machines
        assert windows.machines[name] == 'running'
        # The VM would otherwise outlive Pax; its next command starts it again.
        await provider.close(backend)
        assert windows.machines[name] == 'stopped'
        assert (await provider.reopen(ref).run(['true'])).exit_code == 0
        await provider.delete(ref)
        assert windows.machines == {}

    async def test_a_failed_stop_does_not_stop_closing(
        self, windows: 'FakeSmolvm', tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        provider = local_provider.SmolProvider(working_dir=str(tmp_path.resolve() / 'workspace'))
        (first, first_backend), (second, second_backend) = [await provider.create(github=None) for _ in range(2)]
        windows.failures['stop'] = ('SMOLVM_ERROR', 'stuck')
        # As when a session ends: one VM that will not stop leaves the next to close, and says so.
        await provider.close(first_backend)
        assert 'Could not stop or sync SmolVM sandbox' in caplog.text
        del windows.failures['stop']
        await provider.close(second_backend)
        assert windows.machines == {first.id: 'running', second.id: 'stopped'}
        await provider.delete(first)
        await provider.delete(second)

    async def test_without_smolvm(self, windows: 'FakeSmolvm', tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # Never one in the current directory, such as a checkout's, nor on a relative `PATH` entry: Windows would run it.
        monkeypatch.chdir(tmp_path)
        (tmp_path / 'smolvm.exe').touch(mode=0o755)
        monkeypatch.setenv('PATH', f'.{os.pathsep}{tmp_path / "nowhere"}')
        provider = local_provider.SmolProvider(working_dir=str(tmp_path.resolve() / 'workspace'))
        assert provider.missing() == (
            'Install SmolVM: unzip the windows-x86_64 release from https://github.com/smol-machines/smolvm/releases '
            'into a folder on PATH. It needs the Windows Hypervisor Platform. '
            '/workspace local smol on Windows has not been tested on a Windows host yet.'
        )
        with pytest.raises(WorkspaceUnavailableError, match='smolvm was not found on PATH'):
            await provider.create(github=None)
        assert windows.commands == []

    async def test_a_failed_create_leaves_nothing_behind(self, windows: 'FakeSmolvm', tmp_path: Path) -> None:
        provider = local_provider.SmolProvider(working_dir=str(tmp_path.resolve() / 'workspace'))
        windows.failures['start'] = ('HYPERVISOR_UNAVAILABLE', 'the Windows Hypervisor Platform is not enabled')
        with pytest.raises(WorkspaceUnavailableError, match=r'cannot run a local smol VM \(HYPERVISOR_UNAVAILABLE\)'):
            await provider.create(github=GITHUB)
        # smolvm made the machine before it failed to start it.
        assert len(windows.created) == 1
        assert windows.machines == {}

    def test_only_its_own_vms(self, windows: 'FakeSmolvm') -> None:
        # A conversation's history could otherwise open any VM of this user, such as one with this machine's folders.
        with pytest.raises(ValueError, match='only uses VMs it created'):
            local_provider.SmolProvider().reopen(WorkspaceRef(provider='local-smol', id='dev'))


class TestCompaction:
    """Compacting a sandboxed conversation must not move it back to this machine."""

    @pytest.mark.parametrize('strategy', ['summarization', 'sliding_window'])
    @pytest.mark.parametrize('trailing', ['! command', 'cancelled turn', 'none'])
    async def test_compact_keeps_the_sandbox(
        self, checkout: Path, provider: FakeProvider, strategy: str, trailing: str
    ) -> None:
        from pydantic_ai_pax.builtin_plugins.compaction import CompactionPlugin

        working_dirs: list[str] = []

        class Probe(AbstractCapability[None]):
            async def before_run(self, ctx: RunContext[None]) -> None:
                working_dirs.append(await ctx.workspace.working_dir())

        answers = iter(['earlier answer ' * 200, 'first answer ' * 200, 'hang', 'after compaction'])
        waiting = anyio.Event()

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            answer = next(answers)
            if answer == 'hang':
                waiting.set()
                await anyio.sleep_forever()
            yield answer

        loaded = load(checkout)
        agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))
        session = Session(agent, deps=None, plugins=[*loaded.capabilities, Probe()], workspace=checkout)
        loaded.host.conversation = session
        await plugin_of(loaded).command(['fake'])
        # Truncation keeps the protected tail and the latest turn whole, and notes what it left out. With two turns and
        # no protected tokens, it leaves out the earlier turn, not only the `/sandbox` notice the note would outweigh.
        await session.prompt('an earlier question ' * 200)
        await session.prompt('a long question ' * 200)
        if trailing == '! command':
            # What `!cat log` saves: a request with no response after it.
            await session.commit_messages(
                [*session.messages, ModelRequest(parts=[UserPromptPart('ran cat log: ' + 'a log line\n' * 2000)])]
            )
            next(answers)
        elif trailing == 'cancelled turn':
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(session.prompt, 'please read this log: ' + 'a log line\n' * 2000)
                await waiting.wait()
                tasks.cancel_scope.cancel()
        else:
            next(answers)
        compaction = collect(
            CompactionPlugin.from_host(
                PluginHost[None](
                    name='compaction',
                    console=Console(file=io.StringIO()),
                    settings={'strategy': strategy, 'summarization_model': 'test', 'protected_tokens': 0},
                    conversation=session,
                )
            )
        )
        notice = await compaction.commands.execute_async('/compact')
        assert notice is not None and notice.startswith('Compacted'), notice
        ref = WorkspaceRef(provider='fake', id='sbx-1')
        # A Pax restarted on the saved history finds the sandbox the same way.
        restarted = plugin_of(load(checkout, Transcript(messages=session.messages))).current()

        result = await session.prompt('and now?')
        assert (history_sandbox(session.messages), restarted is not None, working_dirs[-1]) == (
            ref,
            True,
            str(provider.folder(ref)),
        )
        assert result.response.workspace_ref == ref

    @pytest.mark.parametrize('ending', ['failed', 'cancelled'])
    async def test_a_turn_ending_unanswered_after_compacting_keeps_the_sandbox(
        self, checkout: Path, provider: FakeProvider, ending: str
    ) -> None:
        from pydantic_ai.capabilities import CompactionThreshold
        from pydantic_ai_harness.compaction import SlidingWindowCompaction
        from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore

        working_dirs: list[str] = []

        class Probe(AbstractCapability[None]):
            async def before_run(self, ctx: RunContext[None]) -> None:
                working_dirs.append(await ctx.workspace.working_dir())

        waiting = anyio.Event()
        answers = iter(['first answer', 'second answer', 'unanswered', 'fourth answer'])
        sent: list[list[ModelMessage]] = []

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            sent.append(list(messages))
            answer = next(answers)
            if answer == 'unanswered':
                if ending == 'failed':
                    raise RuntimeError('the provider is down')
                waiting.set()
                await anyio.sleep_forever()
            yield answer

        loaded = load(checkout)
        agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))
        # Compacts the third turn's history before the model is called, down to the first prompt, the second
        # answer (the latest naming the sandbox) and the third prompt.
        compaction = SlidingWindowCompaction[None](keep_messages=1)
        session = Session(
            agent,
            deps=None,
            plugins=[*loaded.capabilities, CompactionThreshold(tokens=1), compaction, Probe()],
            workspace=checkout,
            conversations=SqliteSessionStore(database=checkout.parent / 'sessions.db'),
        )
        loaded.host.conversation = session
        await plugin_of(loaded).command(['fake'])
        await session.prompt('first question')
        await session.prompt('second question')
        if ending == 'failed':
            with pytest.raises(RuntimeError):
                await session.prompt('third question')
        else:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(session.prompt, 'third question')
                await waiting.wait()
                tasks.cancel_scope.cancel()

        await session.prompt('fourth question')
        ref = WorkspaceRef(provider='fake', id='sbx-1')
        _, kept, _ = sent[2]
        assert isinstance(kept, ModelResponse)
        assert (kept.text, kept.workspace_ref) == ('second answer', ref)
        assert working_dirs[-1] == str(provider.folder(ref))


def test_opensandbox_has_no_desktop() -> None:
    assert 'no desktop' in (opensandbox_provider.OpenSandboxProvider().missing(desktop=True) or '')


async def test_smol_missing_and_reached_display(monkeypatch: pytest.MonkeyPatch) -> None:
    smol_p = local_provider.SmolProvider()
    monkeypatch.setattr(local_provider, 'find_spec', not_installed)
    monkeypatch.setattr(local_provider.sys, 'platform', 'win32')
    assert 'no Windows build' in (smol_p.missing(desktop=True) or '')
    monkeypatch.setattr(local_provider.sys, 'platform', 'linux')
    assert 'needs smolmachines' in (smol_p.missing(desktop=True) or '')

    class _RestartingDisplay(FakeDisplay):
        def __init__(self) -> None:
            super().__init__()
            self.restarted = False

        def take_restart(self) -> bool:
            restarted, self.restarted = self.restarted, False
            return restarted

    fake_display = _RestartingDisplay()
    inner_backend = FakeSandboxBackend(
        WorkspaceRef(provider='smol', id='vm-1'), Path('.'), env={}, display=fake_display
    )
    reached = local_provider._Reached(inner_backend)  # pyright: ignore[reportPrivateUsage]
    display = reached.display
    assert isinstance(display, local_provider._ReachedDisplay) and display is reached.display  # pyright: ignore[reportPrivateUsage]
    assert isinstance(display, SupportsZoom) and isinstance(display, SupportsCursorPosition)
    assert reached.reached is False
    assert await display.display_size() == (1280, 800)
    assert reached.reached is True
    assert display.take_restart() is False
    fake_display.restarted = True
    assert await display.screenshot() == PNG_A
    assert display.take_restart() is True
    assert display.take_restart() is False
    await display.act(Click(x=1, y=2))
    assert await display.zoom(Region(left=0, top=0, right=10, bottom=10)) == PNG_A
    assert await display.cursor_position() == Point(x=100, y=200)

    class _MinimalDisplay:
        async def display_size(self) -> tuple[int, int]:
            raise WorkspaceUnavailableError('gone')

        async def screenshot(self) -> bytes:
            return PNG_A

        async def act(self, action: DisplayAction) -> None:
            del action

    min_backend = FakeSandboxBackend(
        WorkspaceRef(provider='smol', id='vm-2'), Path('.'), env={}, display=_MinimalDisplay()
    )
    min_reached = local_provider._Reached(min_backend)  # pyright: ignore[reportPrivateUsage]
    min_display = min_reached.display
    assert isinstance(min_display, local_provider._ReachedDisplay)  # pyright: ignore[reportPrivateUsage]
    assert isinstance(min_display, SupportsZoom) and isinstance(min_display, SupportsCursorPosition)
    assert min_display.take_restart() is False
    with pytest.raises(WorkspaceUnavailableError):
        await min_display.display_size()
    assert min_reached.reached is False
    assert await min_display.screenshot() == PNG_A
    await min_display.act(Click(x=1, y=2))
    with pytest.raises(UnsupportedActionError):
        await min_display.zoom(Region(left=0, top=0, right=10, bottom=10))
    with pytest.raises(UnsupportedActionError):
        await min_display.cursor_position()


@pytest.mark.parametrize(
    ('prov', 'ref_prov', 'ref_id'),
    [
        pytest.param(
            boxd_provider.BoxdProvider(),
            'boxd',
            'm1',
            id='boxd',
            marks=pytest.mark.skipif(find_spec('boxd') is None, reason='boxd not installed'),
        ),
        pytest.param(
            e2b_provider.E2BProvider(),
            'e2b',
            'e1',
            id='e2b',
            marks=pytest.mark.skipif(find_spec('e2b') is None, reason='e2b not installed'),
        ),
        pytest.param(
            modal_provider.ModalProvider(),
            'modal',
            'mod1',
            id='modal',
            marks=pytest.mark.skipif(find_spec('modal') is None, reason='modal not installed'),
        ),
        pytest.param(
            render_provider.RenderProvider(),
            'render',
            'r1',
            id='render',
            marks=pytest.mark.skipif(find_spec('render') is None, reason='render not installed'),
        ),
        pytest.param(
            sprites_provider.SpritesProvider(),
            'sprites',
            'sp1',
            id='sprites',
            marks=pytest.mark.skipif(find_spec('sprites') is None, reason='sprites not installed'),
        ),
        pytest.param(
            kubernetes_provider.KubernetesProvider(),
            'kubernetes',
            'default/k1',
            id='kubernetes',
            marks=pytest.mark.skipif(
                find_spec('k8s_agent_sandbox') is None or find_spec('grpc') is None,
                reason='k8s_agent_sandbox not installed',
            ),
        ),
        pytest.param(
            local_provider.SmolProvider(),
            'local-smol',
            f'pydantic-ai-{"0" * 32}',
            id='local-smol',
            marks=pytest.mark.skipif(find_spec('smol') is None, reason='smol not installed'),
        ),
        pytest.param(
            local_provider.BoxLiteProvider(),
            'local-boxlite',
            f'pydantic-ai-{"0" * 32}',
            id='local-boxlite',
            marks=pytest.mark.skipif(find_spec('boxlite') is None, reason='boxlite not installed'),
        ),
    ],
)
async def test_provider_reopen_desktop_wiring(
    prov: sandbox.SandboxProvider, ref_prov: str, ref_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(boxd_provider.KEY_NAME, 'boxd-key')
    monkeypatch.setenv(e2b_provider.KEY_NAME, 'e2b-key')
    monkeypatch.setenv(opensandbox_provider.DOMAIN_NAME, 'localhost:8080')
    monkeypatch.setenv(render_provider.KEY_NAME, 'r-key')
    monkeypatch.setenv(render_provider.WORKSPACE_KEY_NAME, 'tea-1')
    monkeypatch.setenv(sprites_provider.KEY_NAME, 's-key')
    backend = await anyio.to_thread.run_sync(
        lambda: prov.reopen(WorkspaceRef(provider=ref_prov, id=ref_id), desktop=True)
    )
    assert isinstance(backend, SupportsDisplay) and backend.display is not None, prov.name
    # Only these can't add a desktop to a running sandbox, so `/computer-use on` asks for a new one.
    assert prov.desktop_at_create is (prov.name in {'e2b', 'modal', 'local boxlite'}), prov.name
    await prov.close(backend)


@pytest.mark.parametrize(('trusted', 'authority'), [(False, 'none'), (True, 'operator')])
async def test_a_shell_line_s_sandbox_takes_the_launch_folder_s_trust(
    checkout: Path,
    provider: FakeProvider,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trusted: bool,
    authority: Authority,
) -> None:
    """A `!` line runs in the same sandbox workspace as the agent's commands, with the same trust."""
    loaded = load(checkout)
    shell, _ = sandboxed_shell(loaded, checkout, tmp_path)
    shell.session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=trusted)
    await plugin_of(loaded).command(['fake'])
    seen: list[Authority] = []

    async def run(command: str, *, place: ShellLineWorkspace, **kwargs: object) -> None:
        seen.append(await Workspace(place.workspace).authority_of('AGENTS.md'))

    monkeypatch.setattr(session_runtime, 'run_workspace_command', run)
    for line in ('!pwd', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert seen == [authority]


@pytest.mark.parametrize(
    ('started', 'resumed', 'authority'),
    [(False, True, 'none'), (True, False, 'none'), (True, True, 'operator'), (False, False, 'none')],
)
async def test_resuming_a_sandbox_never_raises_the_trust_it_ran_with(
    checkout: Path, provider: FakeProvider, started: bool, resumed: bool, authority: Authority
) -> None:
    """A sandbox conversation run from an untrusted clone stays untrusted when resumed from a trusted repo."""
    seen: list[Authority] = []

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            seen.append(await ctx.workspace.authority_of('AGENTS.md'))

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    loaded = load(checkout)
    agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))
    session = Session(agent, deps=None, plugins=[*loaded.capabilities, Probe()], workspace=checkout)
    session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=started)
    loaded.host.conversation = session
    await plugin_of(loaded).command(['fake'])
    await session.prompt('go')
    session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=resumed)
    await session.prompt('again')

    assert seen == [('operator' if started else 'none'), authority]


async def test_a_computer_use_record_carries_the_trust_the_sandbox_is_held_to(
    checkout: Path, provider: FakeProvider
) -> None:
    """`/compact` can keep this response and drop every one that recorded the trust, so it records it too."""

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    loaded = load(checkout)
    agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))
    session = Session(agent, deps=None, plugins=loaded.capabilities, workspace=checkout)
    session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=False)
    loaded.host.conversation = session
    await computer_use(plugin_of(loaded), ['on'])
    await plugin_of(loaded).command(['fake'])
    await session.prompt('go')

    await computer_use(plugin_of(loaded), ['off'])

    last = session.messages[-1]
    assert isinstance(last, ModelResponse) and last.metadata == {COMPUTER_USE: False, SANDBOX_AUTHORITY: 'none'}


async def test_a_fresh_process_resuming_the_history_reads_the_trust_the_sandbox_ran_with(
    checkout: Path, provider: FakeProvider
) -> None:
    """A plugin that holds nothing in memory still reads the recorded trust from the history it resumes."""
    seen: list[Authority] = []

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            seen.append(await ctx.workspace.authority_of('AGENTS.md'))

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    first = load(checkout)
    first_session = Session(
        Agent(FunctionModel(stream_function=respond), deps_type=type(None)),
        deps=None,
        plugins=first.capabilities,
        workspace=checkout,
    )
    first_session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=False)
    first.host.conversation = first_session
    await plugin_of(first).command(['fake'])
    await first_session.prompt('go')

    resumed = load(checkout)
    session = Session(
        Agent(FunctionModel(stream_function=respond), deps_type=type(None)),
        deps=None,
        plugins=[*resumed.capabilities, Probe()],
        workspace=checkout,
    )
    session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=True)
    session.replace_messages(first_session.messages)
    resumed.host.conversation = session
    await session.prompt('again')

    assert seen == ['none']


@pytest.mark.moves_cache_prefix(reason='the test rewinds a conversation past a run')
async def test_rewinding_past_a_run_never_raises_the_trust_the_sandbox_ran_with(
    checkout: Path, provider: FakeProvider
) -> None:
    """The trust a sandbox ran with is kept beside the history, so rewinding past that run can't undo it."""
    seen: list[Authority] = []

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            seen.append(await ctx.workspace.authority_of('AGENTS.md'))

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    loaded = load(checkout)
    agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))
    session = Session(agent, deps=None, plugins=[*loaded.capabilities, Probe()], workspace=checkout)
    session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=False)
    loaded.host.conversation = session
    await plugin_of(loaded).command(['fake'])
    started = len(session.messages)
    await session.prompt('go')
    # Rewind to before the run, which drops the response that recorded the trust, then trust the folder.
    session.replace_messages(session.messages[:started])
    session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=True)
    await session.prompt('again')

    assert seen == ['none', 'none']


@pytest.mark.moves_cache_prefix(reason='the test rewinds a conversation past a run')
@pytest.mark.parametrize('ending', ['responded', 'failed', 'failed after a shell line'])
async def test_a_restart_after_rewinding_past_a_run_never_raises_the_trust_the_sandbox_ran_with(
    checkout: Path, provider: FakeProvider, tmp_path: Path, ending: str
) -> None:
    """The lowest trust is saved beside the history when a run starts, so a rewind and a restart can't raise it.

    A run that fails before the model responds records nothing in the history, but its trust is saved all the same,
    as is the trust a `!` line held the sandbox to before the folder was trusted.
    """
    database = tmp_path / 'settings.db'
    session, plugin, _ = trust_session(
        checkout, database, trusted=False, stream=_respond if ending == 'responded' else _fail
    )
    await plugin.command(['fake'])
    started = len(session.messages)
    if ending == 'failed after a shell line':
        # A `!` line held the sandbox to the untrusted folder's trust, then the user trusted the folder.
        ref = history_sandbox(session.messages)
        assert ref is not None
        plugin.sandbox(ref).hold('none')
        session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=True)
    if ending == 'responded':
        await session.prompt('go')
    else:
        with pytest.raises(RuntimeError, match='failed'):
            await session.prompt('go')
        assert not any(isinstance(m, ModelResponse) for m in session.messages[started:])

    assert await _trusted_run(checkout, session.messages[:started], database) == ['none']


async def test_cancelling_the_first_turn_after_lowering_trust_keeps_it_on_restart(
    checkout: Path, provider: FakeProvider, tmp_path: Path
) -> None:
    """The first turn after the folder loses trust saves that level before the model finishes its reply."""
    streaming = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'partial reply'
        streaming.set()
        await anyio.sleep_forever()

    database = tmp_path / 'settings.db'
    session, plugin, seen = trust_session(checkout, database, trusted=True, stream=respond)
    await plugin.command(['fake'])
    ref = history_sandbox(session.messages)
    assert ref is not None
    session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=False)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(session.prompt, 'go')
        await streaming.wait()
        tasks.cancel_scope.cancel()

    assert seen == ['none']
    partial = next(
        message for message in reversed(session.messages) if isinstance(message, ModelResponse)
    )  # Pax's interrupt note follows it.
    assert (partial.text, partial.workspace_ref) == ('partial reply', ref)
    # The partial reply records no trust, so only the level saved before the run keeps it at none.
    assert SANDBOX_AUTHORITY not in (partial.metadata or {})
    assert await _trusted_run(checkout, session.messages, database) == ['none']


async def test_a_sandbox_started_untrusted_keeps_the_folder_s_trust(
    checkout: Path, provider: FakeProvider, tmp_path: Path
) -> None:
    """`/workspace` records and saves the launch folder's trust, so resuming before any turn can't raise it."""
    database = tmp_path / 'settings.db'
    loaded = load(checkout, database=database)
    shell, _ = sandboxed_shell(loaded, checkout, tmp_path)
    shell.commands.register_many(plugin_of(loaded).get_commands())
    shell.session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=False)
    for line in ('/workspace fake', '/computer-use on', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    recorded = [m.metadata for m in shell.session.messages if isinstance(m, ModelResponse)]
    assert [metadata and metadata[SANDBOX_AUTHORITY] for metadata in recorded] == ['none', 'none']
    ref = history_sandbox(shell.session.messages)
    assert ref is not None
    assert await SandboxTrustStore(tmp_path / 'sessions.db').lower(ref, 'operator') == 'none'
    assert await _trusted_run(checkout, shell.session.messages[:2], database) == ['none']


async def test_computer_use_records_the_folder_s_trust(checkout: Path, provider: FakeProvider, tmp_path: Path) -> None:
    """`/computer-use` in a folder that lost its trust since `/workspace` records the folder's trust, not the history's."""
    loaded = load(checkout)
    shell, _ = sandboxed_shell(loaded, checkout, tmp_path)
    shell.session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=True)
    await plugin_of(loaded).command(['fake'])
    shell.commands.register_many(plugin_of(loaded).get_commands())
    shell.session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=False)
    for line in ('/computer-use on', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    last = shell.session.messages[-1]
    assert isinstance(last, ModelResponse) and last.metadata == {COMPUTER_USE: True, SANDBOX_AUTHORITY: 'none'}


async def test_a_shell_line_saves_the_trust_it_holds_the_sandbox_to(
    checkout: Path, provider: FakeProvider, tmp_path: Path
) -> None:
    """A `!` line run after the folder lost its trust saves that trust before it runs, as a run does."""
    database = tmp_path / 'settings.db'
    loaded = load(checkout, database=database)
    shell, _ = sandboxed_shell(loaded, checkout, tmp_path)
    shell.session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=True)
    await plugin_of(loaded).command(['fake'])
    started = shell.session.messages[:]
    shell.session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=False)
    for line in ('!pwd', '/exit'):
        shell.send_input(line)
    assert await shell.run() == 'exit'

    assert await _trusted_run(checkout, started, database) == ['none']


async def _respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'done'


async def _fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    raise RuntimeError('failed')
    yield  # pragma: no cover


def trust_session(
    checkout: Path,
    database: Path | None,
    *,
    trusted: bool,
    messages: list[ModelMessage] | None = None,
    stream: StreamFunctionDef = _respond,
) -> tuple[Session[None, str], SandboxPlugin, list[Authority]]:
    """A session in `checkout` with the sandbox plugin loaded on `database`, and the trust each run's workspace had."""
    seen: list[Authority] = []

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            seen.append(await ctx.workspace.authority_of('AGENTS.md'))

    loaded = load(checkout, database=database)
    agent = Agent(FunctionModel(stream_function=stream), deps_type=type(None))
    session = Session(agent, deps=None, plugins=[*loaded.capabilities, Probe()], workspace=checkout)
    session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=trusted)
    session.replace_messages(messages or [])
    loaded.host.conversation = session
    return session, plugin_of(loaded), seen


async def _trusted_run(checkout: Path, messages: list[ModelMessage], database: Path | None) -> list[Authority]:
    """The trust a run sees from a trusted `checkout`, after a fresh Pax loads with `messages` and `database`."""
    session, plugin, seen = trust_session(checkout, database, trusted=True, messages=messages)
    await plugin.on_session_start(SessionStart(agent=session.agent))
    await session.prompt('again')
    return seen


@pytest.mark.moves_cache_prefix(reason='the test rewinds a conversation past a run')
async def test_resuming_saves_the_trust_the_history_recorded_before_a_rewind_can_remove_it(
    checkout: Path, provider: FakeProvider, tmp_path: Path
) -> None:
    """A history from a build that saved no trust has it saved when it is resumed, before it can be rewound."""
    older_session, older, _ = trust_session(checkout, None, trusted=False)
    await older.command(['fake'])
    started = len(older_session.messages)
    await older_session.prompt('go')

    database = tmp_path / 'settings.db'
    resumed = load(checkout, database=database)
    resumed.host.conversation = Transcript(messages=older_session.messages)
    await plugin_of(resumed).on_session_start(SessionStart(agent=older_session.agent))

    assert await _trusted_run(checkout, older_session.messages[:started], database) == ['none']


@pytest.mark.moves_cache_prefix(reason='the test rewinds a conversation past a run')
async def test_a_recorded_trust_that_could_not_be_saved_on_resume_survives_a_rewind(
    checkout: Path, provider: FakeProvider, tmp_path: Path
) -> None:
    """A failed save on resume keeps the history's trust for the next save, so rewinding past it can't raise it."""
    older_session, older, _ = trust_session(checkout, None, trusted=False)
    agent = older_session.agent
    await older.command(['fake'])
    started = len(older_session.messages)
    await older_session.prompt('go')

    database = tmp_path / 'settings.db'
    (tmp_path / 'sessions.db').mkdir()
    resumed = load(checkout, database=database)
    resumed.host.conversation = Transcript(messages=older_session.messages)
    await plugin_of(resumed).on_session_start(SessionStart(agent=agent))
    (tmp_path / 'sessions.db').rmdir()
    rewound = Session(agent, deps=None, plugins=resumed.capabilities, workspace=checkout)
    rewound.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=True)
    rewound.replace_messages(older_session.messages[:started])
    resumed.host.conversation = rewound
    await rewound.prompt('again')

    assert await _trusted_run(checkout, older_session.messages[:started], database) == ['none']


@pytest.mark.parametrize('trusted', [False, True])
async def test_a_sandbox_run_stops_when_its_trust_cannot_be_read_or_saved(
    checkout: Path, provider: FakeProvider, tmp_path: Path, trusted: bool
) -> None:
    """A failing `sessions.db` stops the run before the model, but not the plugin load or the session start.

    The unknown trust is never saved or recorded as if a run had it: once the database answers, runs get what it says.
    """
    (tmp_path / 'sessions.db').mkdir()
    session, plugin, seen = trust_session(checkout, tmp_path / 'settings.db', trusted=trusted)
    await plugin.command(['fake'])
    started = len(session.messages)
    await plugin.on_session_start(SessionStart(agent=session.agent))
    with pytest.raises(UserError, match="Could not read or save this sandbox's trust"):
        await session.prompt('go')

    (tmp_path / 'sessions.db').rmdir()
    # Trusting the folder now can't raise the trust the failed save was for.
    session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=True)
    await session.prompt('again')
    await session.prompt('once more')
    # Rewound past every run, so only `sessions.db` can say what trust they had.
    restarted, plugin, restarted_seen = trust_session(
        checkout, tmp_path / 'settings.db', trusted=True, messages=session.messages[:started]
    )
    await plugin.on_session_start(SessionStart(agent=restarted.agent))
    await restarted.prompt('after a restart')
    seen += restarted_seen

    expected: Authority = 'operator' if trusted else 'none'
    # The run that finds the database again had its workspace attached while its trust was still unknown.
    assert seen == ['none', expected, expected]


@pytest.mark.parametrize('existing', [False, True])
async def test_trusted_sandbox_runs_save_nothing(
    checkout: Path, provider: FakeProvider, tmp_path: Path, existing: bool
) -> None:
    """Only a lowered trust is saved: a session that never ran a sandbox untrusted makes no `sessions.db` or table."""
    if existing:
        (tmp_path / 'sessions.db').touch()
    loaded = load(checkout)
    loaded.host.conversation = transcript = Transcript()
    await plugin_of(loaded).command(['fake'])

    assert await _trusted_run(checkout, transcript.messages, tmp_path / 'settings.db') == ['operator']
    assert (tmp_path / 'sessions.db').exists() == existing
    assert not existing or (tmp_path / 'sessions.db').stat().st_size == 0


@pytest.mark.moves_cache_prefix(reason='the test hand-edits a saved session by appending a response to its history')
@pytest.mark.parametrize('recorded', [[], {}, 1, 'root'])
async def test_a_recorded_trust_that_is_not_a_level_is_skipped(
    checkout: Path, provider: FakeProvider, recorded: object
) -> None:
    """A hand-edited saved session can't crash the run or raise the trust with an unhashable or unknown value."""
    seen: list[Authority] = []

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            seen.append(await ctx.workspace.authority_of('AGENTS.md'))

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    loaded = load(checkout)
    agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))
    session = Session(agent, deps=None, plugins=[*loaded.capabilities, Probe()], workspace=checkout)
    session.trust = WorkspaceTrust(scope=trust_scope(checkout), trusted=True)
    loaded.host.conversation = session
    await plugin_of(loaded).command(['fake'])
    await session.prompt('go')
    ref = history_sandbox(session.messages)
    edited = ModelResponse(parts=[TextPart('ok')], workspace_ref=ref, metadata={SANDBOX_AUTHORITY: recorded})
    session.replace_messages([*session.messages, edited])
    await session.prompt('again')

    assert seen == ['operator', 'operator']


@pytest.mark.parametrize('stored', [-1, 3, 'operator'])
async def test_a_saved_trust_that_is_not_a_level_stops_the_run(
    checkout: Path, provider: FakeProvider, tmp_path: Path, stored: object
) -> None:
    """A hand-edited `sessions.db` can't grant trust: a value that isn't a level stops the run."""
    session, plugin, _ = trust_session(checkout, tmp_path / 'settings.db', trusted=True)
    await plugin.command(['fake'])
    await session.prompt('go')
    ref = history_sandbox(session.messages)
    assert ref is not None
    await SandboxTrustStore(tmp_path / 'sessions.db').lower(ref, 'none')
    with closing(sqlite3.connect(tmp_path / 'sessions.db')) as connection, connection:
        connection.execute('UPDATE pax_sandbox_trust SET level = ?', (stored,))
    with pytest.raises(UserError, match='is not a trust level'):
        await session.prompt('again')


async def test_a_run_stops_when_another_session_lowers_its_sandbox_as_it_starts(
    checkout: Path, provider: FakeProvider, tmp_path: Path
) -> None:
    """A workspace attached before another session saved a lower trust isn't run with: the next run gets the lower one."""
    session, plugin, seen = trust_session(checkout, tmp_path / 'settings.db', trusted=True)
    await plugin.command(['fake'])
    await session.prompt('go')
    ref = history_sandbox(session.messages)
    assert ref is not None
    await SandboxTrustStore(tmp_path / 'sessions.db').lower(ref, 'none')
    with pytest.raises(UserError, match='Another session lowered'):
        await session.prompt('again')
    assert plugin.sandbox(ref).hold() == 'none'
    await session.prompt('once more')
    assert seen[0] == 'operator' and seen[-1] == 'none'


async def test_a_sandbox_never_lowered_keeps_operator_trust_beside_one_that_was(tmp_path: Path) -> None:
    store = SandboxTrustStore(tmp_path / 'sessions.db')
    await store.lower(WorkspaceRef(provider='fake', id='lowered'), 'none')
    assert await store.lower(WorkspaceRef(provider='fake', id='other'), 'operator') == 'operator'


def test_a_shell_line_runs_locally_while_the_history_names_no_sandbox(tmp_path: Path, provider: FakeProvider) -> None:
    plugin = plugin_of(load(tmp_path))
    [workspace] = [c for c in plugin.get_capabilities() if isinstance(c, ConversationWorkspace)]
    assert workspace.shell_line_workspace([]) is None
    assert workspace.shell_line_workspace_name([]) is None
    assert workspace.local_wrapper_name() is None
    assert plugin._sandboxes == {}  # pyright: ignore[reportPrivateUsage]


def test_the_shell_hint_names_the_wrapper_and_the_history_s_sandbox(tmp_path: Path, provider: FakeProvider) -> None:
    plugin = plugin_of(load(tmp_path))
    [workspace] = [c for c in plugin.get_capabilities() if isinstance(c, ConversationWorkspace)]
    plugin._bubblewrap_on = True  # pyright: ignore[reportPrivateUsage]
    assert workspace.local_wrapper_name() == 'the bubblewrap wrapper'
    ref = WorkspaceRef(provider=provider.name, id='sbx-1')
    history = [ModelResponse(parts=[TextPart('ok')], workspace_ref=ref)]
    assert workspace.shell_line_workspace_name(history) == f'the {provider.title} sandbox'
    # Naming opens nothing.
    assert plugin._sandboxes == {}  # pyright: ignore[reportPrivateUsage]


async def test_forgetting_a_trust_never_saved_makes_no_database(tmp_path: Path) -> None:
    ref = WorkspaceRef(provider='fake', id='sbx-1')
    database = tmp_path / 'sessions.db'
    await SandboxTrustStore(database).forget(ref)
    assert not database.exists()
    with closing(sqlite3.connect(database)):
        pass
    await SandboxTrustStore(database).forget(ref)
    folder = tmp_path / 'folder.db'
    folder.mkdir()
    with pytest.raises(UserError, match=r"^Could not delete this sandbox's trust in "):
        await SandboxTrustStore(folder).forget(ref)


async def test_a_restart_saves_a_deleted_sandbox_s_recorded_trust_again(
    checkout: Path, provider: FakeProvider, tmp_path: Path
) -> None:
    database = tmp_path / 'settings.db'
    session, plugin, _ = trust_session(checkout, database, trusted=False)
    await plugin.command(['fake'])
    await session.prompt('go')
    ref = history_sandbox(session.messages)
    assert ref is not None
    store = SandboxTrustStore(tmp_path / 'sessions.db')
    saved = await store.lower(ref, 'operator')
    assert saved != 'operator'
    await plugin.command(['delete'])
    assert await store.lower(ref, 'operator') == 'operator'
    # Another process can't know the sandbox is gone, so resuming saves the trust the history recorded, never higher.
    resumed, restarted, _ = trust_session(checkout, database, trusted=False, messages=session.messages)
    await restarted.on_session_start(SessionStart(agent=resumed.agent))
    assert await store.lower(ref, 'operator') == saved


def _key_reads(monkeypatch: pytest.MonkeyPatch, module: object) -> list[bool]:
    """Whether each `saved_key` read in provider `module` ran on the event loop."""
    reads: list[bool] = []
    real = saved_key

    def recording(name: str) -> str | None:
        reads.append(_on_event_loop())
        return real(name)

    monkeypatch.setattr(module, 'saved_key', recording)
    return reads


@pytest.mark.skipif(find_spec('e2b') is None, reason='e2b not installed')
async def test_e2b_create_and_delete_read_keys_off_the_event_loop(
    fake_e2b: 'FakeE2B', monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2B, through the harness's SDK fake."""
    save_key(name='E2B_API_KEY', value='from-keys')
    reads = _key_reads(monkeypatch, e2b_provider)
    e2b = E2BProvider()
    ref, _ = await e2b.create(github=None)
    assert reads == [False]
    await e2b.delete(ref)
    assert reads == [False, False]


async def test_agent37_create_and_delete_read_keys_off_the_event_loop(
    fake_agent37: FakeAgent37Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agent37, through its fake control and exec planes."""
    save_key(name='AGENT37_API_KEY', value=AGENT37_KEY)
    reads = _key_reads(monkeypatch, agent37_provider)
    provider = agent37_provider.Agent37Provider(working_dir=fake_agent37.working_dir)
    ref, backend = await provider.create(github=None)
    assert reads == [False]
    await provider.close(backend)
    await provider.delete(ref)
    assert reads == [False, False]


@pytest.mark.skipif(find_spec('opensandbox') is None, reason='opensandbox not installed')
async def test_opensandbox_create_and_delete_read_keys_off_the_event_loop(
    fake_opensandbox: 'FakeOpenSandbox', monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """OpenSandbox, through the harness's fake server."""
    reads = _key_reads(monkeypatch, opensandbox_provider)
    provider = opensandbox_provider.OpenSandboxProvider(working_dir=str(tmp_path.resolve()))
    ref, backend = await provider.create(github=None)
    await provider.close(backend)
    assert reads == [False, False]
    await provider.delete(ref)
    assert reads == [False] * 4


@pytest.mark.skipif(
    find_spec('k8s_agent_sandbox') is None or find_spec('grpc') is None, reason='k8s-agent-sandbox not installed'
)
async def test_kubernetes_create_reads_keys_off_the_event_loop(
    fake_cluster: 'FakeCluster', monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kubernetes, through the harness's fake cluster."""
    fake_cluster.pools.add('pax-pool')
    save_key(name='PAX_KUBERNETES_WARM_POOL', value='pax-pool')
    save_key(name='PAX_KUBERNETES_NAMESPACE', value='pax-sandboxes')
    reads = _key_reads(monkeypatch, kubernetes_provider)
    provider = kubernetes_provider.KubernetesProvider(working_dir=str(fake_cluster.base / 'checkout'))
    ref, backend = await provider.create(github=None)
    assert reads == [False, False]
    await provider.close(backend)
    await provider.delete(ref)


class TestGitHubOption:
    """`/workspace PROVIDER --no-github`, `/workspace github on|off`, and `SandboxSettings.github`."""

    @staticmethod
    def _loader(store: SettingsStore, commands: Commands, directory: Path) -> PluginLoader[None]:
        declaration = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'workspace')
        return PluginLoader[None](
            store=store,
            console=Console(file=io.StringIO()),
            commands=commands,
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
            builtin=(declaration,),
            workspace=lambda: directory,
            setting={PERMISSIONS_SETTING: 'full'}.__getitem__,
        )

    @staticmethod
    def _loaded_plugin(plugins: PluginLoader[None]) -> SandboxPlugin:
        loaded = plugins.entries()[0].loaded
        assert loaded is not None
        return plugin_of(loaded)

    @pytest.mark.parametrize('args', [['fake', '--no-github'], ['--no-github', 'fake']])
    @pytest.mark.parametrize('token_in_sandbox', [False, True], ids=['proxy', 'in_sandbox'])
    async def test_no_github_flag_skips_token_and_origin(
        self,
        checkout: Path,
        provider: FakeProvider,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        args: list[str],
        token_in_sandbox: bool,
    ) -> None:
        provider.token_in_sandbox = token_in_sandbox
        home = tmp_path / 'sandbox-home'
        home.mkdir()
        monkeypatch.setenv('HOME', str(home))

        def fail_if_called(hostname: str) -> str:
            raise AssertionError(f'gh_token({hostname!r}) must not be called when GitHub access is off')

        monkeypatch.setattr(sandbox, 'gh_token', fail_if_called)
        monkeypatch.setattr(sandbox, 'gh_user', fail_if_called)

        loaded = load(checkout)
        plugin = plugin_of(loaded)
        message = await plugin.command(args)
        head = git(checkout, 'rev-parse', '--short=7', 'HEAD')
        assert message == (
            f'This conversation now runs in Fake sandbox sbx-1. /home/user/workspace holds feature at {head}, '
            'with your uncommitted changes.\n'
            'GitHub access is off for this sandbox: no token was sent, and the copy has no origin remote. '
            'To start one with GitHub access, run /workspace delete, /new, and /workspace fake --github.\n'
            'Your files here stay as they are. ! commands run in the sandbox too.'
        )
        assert 'gh auth login' not in message
        assert provider.created == [None]
        assert not (home / '.config/pax/github-token').exists()
        assert not (home / '.config/gh/hosts.yml').exists()

        copy = provider.folder(WorkspaceRef(provider='fake', id='sbx-1'))
        assert git(copy, 'rev-parse', 'HEAD') == git(checkout, 'rev-parse', 'HEAD')
        assert git(copy, 'remote') == ''

        request, response = loaded.host.conversation.messages
        assert isinstance(request, ModelRequest)
        [part] = request.parts
        assert isinstance(part, SandboxCommandPart) and part.content == '/workspace fake --no-github'
        assert isinstance(response, ModelResponse)
        assert response.metadata is not None and response.metadata.get(SANDBOX_GITHUB) is False

        assert await plugin.command([]) == (
            'This conversation runs in Fake sandbox sbx-1, without GitHub access, '
            'in /home/user/workspace. /workspace delete deletes it.'
        )

    async def test_no_github_with_two_word_provider(
        self, checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider.name = 'local smol'
        provider.title = 'SmolVM'
        monkeypatch.setattr(sandbox, 'PROVIDERS', {'local smol': provider})
        plugin = plugin_of(load(checkout))
        message = await plugin.command(['local', 'smol', '--no-github'])
        assert 'GitHub access is off for this sandbox' in message
        assert '/workspace local smol --github' in message
        assert provider.created == [None]

    @pytest.mark.moves_cache_prefix(reason='turning computer-use on mid-conversation adds the computer tool')
    async def test_no_github_instructions_and_metadata_survive_turns_and_computer_use(
        self, checkout: Path, provider: FakeProvider
    ) -> None:
        provider.display = FakeDisplay()
        loaded = load(checkout)
        session = on_screen(loaded, checkout)
        plugin = plugin_of(loaded)
        await plugin.command(['fake', '--no-github'])

        first = await session.prompt('first')
        [request] = [m for m in first.new_messages() if isinstance(m, ModelRequest)]
        assert (
            'GitHub access is off for this sandbox: it has no GitHub token and no origin remote. '
            'Never run `gh auth login`.'
        ) in (request.instructions or '')
        assert first.response.metadata is not None and first.response.metadata.get(SANDBOX_GITHUB) is False

        await computer_use(plugin, ['on'])
        latest = session.messages[-1]
        assert isinstance(latest, ModelResponse)
        assert latest.metadata is not None and latest.metadata.get(SANDBOX_GITHUB) is False

        second = await session.prompt('second')
        [second_request] = [m for m in second.new_messages() if isinstance(m, ModelRequest)]
        assert 'GitHub access is off for this sandbox' in (second_request.instructions or '')
        assert 'desktop' in (second_request.instructions or '')

    async def test_setting_disables_github_and_flag_overrides_it(
        self, checkout: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loaded = load(checkout, plugin_settings={'github': False})
        plugin = plugin_of(loaded)
        assert plugin.github() is False
        assert 'New sandboxes start without GitHub access; /workspace github on turns it on.' in await plugin.command(
            []
        )
        assert await plugin.command(['github']) == (
            'GitHub access in new sandboxes is off: new sandboxes get no token and no origin remote. '
            '/workspace github on turns it on.'
        )
        message = await plugin.command(['fake'])
        assert 'GitHub access is off for this sandbox' in message
        assert provider.created == [None]
        request = loaded.host.conversation.messages[0]
        assert isinstance(request, ModelRequest)
        assert isinstance(request.parts[0], SandboxCommandPart) and request.parts[0].content == '/workspace fake'

        # `--github` overrides the off setting for one launch (leading or trailing).
        loaded_override = load(checkout, plugin_settings={'github': False})
        override_msg = await plugin_of(loaded_override).command(['--github', 'fake'])
        assert 'act as @Ada' in override_msg
        assert provider.created[-1] == GitHubCredential(login='Ada', token='gho_secret')
        override_req, override_res = loaded_override.host.conversation.messages
        assert isinstance(override_req, ModelRequest)
        assert (
            isinstance(override_req.parts[0], SandboxCommandPart)
            and override_req.parts[0].content == '/workspace fake --github'
        )
        assert isinstance(override_res, ModelResponse)
        assert override_res.metadata is not None and SANDBOX_GITHUB not in override_res.metadata

        # `--github` with no `gh` login still tells the user to re-run with `--github` since the setting is off.
        def no_token(hostname: str) -> None:
            return None

        monkeypatch.setattr(sandbox, 'gh_token', no_token)
        loaded_no_login = load(checkout, plugin_settings={'github': False})
        no_login_msg = await plugin_of(loaded_no_login).command(['fake', '--github'])
        assert (
            'gh has no GitHub login here, so the sandbox cannot push or reach private repositories. '
            'Run /workspace delete and gh auth login, then /new and /workspace fake --github again.'
        ) in no_login_msg

    async def test_github_command_saves_without_reloading_and_syncs_sessions(
        self, checkout: Path, provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sandbox, 'bubblewrap_missing', lambda: None)
        store = SettingsStore(tmp_path / 'settings.db')
        here, other = Commands(), Commands()
        plugins, others = self._loader(store, here, checkout), self._loader(store, other, checkout)
        try:
            await plugins.load_all()
            await others.load_all()
            plugin = self._loaded_plugin(plugins)
            other_plugin = self._loaded_plugin(others)
            assert plugin.github() is True
            assert await here.execute_async('/workspace github') == (
                'GitHub access in new sandboxes is on: new sandboxes get your gh login. '
                '/workspace github off turns it off.'
            )
            assert await here.execute_async('/workspace github on') == 'GitHub access in new sandboxes is already on.'

            open_sandbox = plugin.sandbox(WorkspaceRef(provider='fake', id='sbx-9'))
            assert await here.execute_async('/workspace github off') == (
                'GitHub access in new sandboxes is off: new sandboxes get no token and no origin remote. '
                'Pass --github to enable it for one sandbox, or /workspace github on to turn it on.'
            )
            assert self._loaded_plugin(plugins) is plugin
            assert plugin.sandbox(open_sandbox.ref) is open_sandbox
            assert plugin.github() is False
            assert store.plugins()[0].settings == {'bubblewrap': False, 'github': False}
            assert store.plugin_requirements('workspace') == {
                'bubblewrap': ['sandbox-bubblewrap'],
                'github': ['sandbox-github'],
            }
            assert await here.execute_async('/workspace github off') == (
                'GitHub access in new sandboxes is already off.'
            )

            # Turning bubblewrap on from the other session preserves `github=False`.
            await other.execute_async('/workspace bubblewrap on')
            assert other_plugin.github() is False
            assert store.plugins()[0].settings == {'bubblewrap': True, 'github': False}

            # Launching a sandbox in the other session respects `github=False`.
            message = await other_plugin.command(['fake'])
            assert 'GitHub access is off for this sandbox' in message
            assert provider.created == [None]

            # Turning GitHub back on reaches the first session on its next turn.
            assert await other.execute_async('/workspace github on') == (
                'GitHub access in new sandboxes is on: new sandboxes get your gh login. '
                'Pass --no-github to skip it for one sandbox, or /workspace github off to turn it off.'
            )
            assert plugin.github() is False
            loaded_here = plugins.entries()[0].loaded
            assert loaded_here is not None
            await loaded_here.dispatch(TurnStart(text='go'))
            assert plugin.github() is True
            assert plugin.bubblewrap() is True
        finally:
            await plugins.close('exit')
            await others.close('exit')

    async def test_github_command_needs_a_session(self, checkout: Path) -> None:
        with pytest.raises(ValueError, match=r'^/workspace github needs a Pax session\.$'):
            await plugin_of(load(checkout)).command(['github', 'off'])

    async def test_a_build_without_sandbox_github_feature_uses_default(self, checkout: Path, tmp_path: Path) -> None:
        store = SettingsStore(tmp_path / 'settings.db')
        declaration = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'workspace')
        store.save_plugin(
            declaration.model_copy(update={'settings': {'github': False}}),
            requires={'github': frozenset({'sandbox-github'})},
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'sandbox-github'})
            plugins = self._loader(store, Commands(), checkout)
            try:
                await plugins.load_all()
                plugin = self._loaded_plugin(plugins)
                assert plugin.github() is True
                loaded_entry = plugins.entries()[0].loaded
                assert loaded_entry is not None
                await loaded_entry.dispatch(TurnStart(text='go'))
                assert plugin.github() is True
            finally:
                await plugins.close('exit')
        assert store.plugins()[0].settings == {'github': False}

    def test_settings_menu(self, checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        loaded = load(checkout)
        menu = plugin_of(loaded).settings_menu()
        rows = {row.key: row for row in menu.source.rows()}
        assert list(rows) == ['github', 'bubblewrap']
        assert menu.source.current(rows['github']) == 'true'
        assert menu.source.current(rows['bubblewrap']) == 'false'
        assert menu.source.problem(rows['github'], 'maybe') is not None
        assert menu.source.problem(rows['github'], 'false') is None
        menu.source.apply(rows['github'], 'false')
        assert menu.source.current(rows['github']) == 'false'

        monkeypatch.setattr(sandbox, 'bubblewrap_missing', lambda: 'Bubblewrap needs bwrap.')
        assert menu.source.problem(rows['bubblewrap'], 'true') == 'Bubblewrap needs bwrap.'
        assert menu.source.problem(rows['bubblewrap'], 'false') is None
        monkeypatch.setattr(sandbox, 'bubblewrap_missing', lambda: None)
        assert menu.source.problem(rows['bubblewrap'], 'true') is None

    async def test_settings_menu_reads_and_preserves_other_sessions_saves(
        self, checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sandbox, 'bubblewrap_missing', lambda: None)
        store = SettingsStore(tmp_path / 'settings.db')
        here, other = Commands(), Commands()
        plugins, others = self._loader(store, here, checkout), self._loader(store, other, checkout)
        try:
            await plugins.load_all()
            await others.load_all()
            await here.execute_async('/workspace github off')

            menu = self._loaded_plugin(others).settings_menu()
            rows = {row.key: row for row in menu.source.rows()}
            assert menu.source.current(rows['github']) == 'false'
            assert menu.source.current(rows['bubblewrap']) == 'false'
            menu.source.apply(rows['bubblewrap'], 'true')
            assert store.plugins()[0].settings == {'bubblewrap': True, 'github': False}
        finally:
            await plugins.close('exit')
            await others.close('exit')
