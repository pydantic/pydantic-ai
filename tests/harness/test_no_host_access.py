"""A capability given a run workspace reaches files and processes only through it, never the host (#18133).

The host holds the same paths as the workspace with different content, and is the process's working
directory and home. While a capability runs, an audit hook trips on any process the process starts, and on
any file or directory it opens, lists, creates, removes, renames or changes to under the host directory or
at a workspace path. CPython raises no audit event for `stat`, so a host `exists()` or `is_dir()` check
alone goes unseen.

The capabilities are listed by hand. Checking every `CASES` entry that reads workspace files, as a
contract of the conformance suite's workspaces area, is the next step of #18133.
"""

from __future__ import annotations

import json
import os
import posixpath
import sys
from collections.abc import AsyncIterable, AsyncIterator, Iterator
from functools import cache
from pathlib import Path

import pytest

from pydantic_ai import Agent, AgentStreamEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, SystemPromptPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.repo_context import RepoContext
from pydantic_ai_harness.shell import Shell
from pydantic_ai_harness.skills import Skills

from ..workspace_fakes import FakeWorkspace

_PROCESS_EVENTS = frozenset({'subprocess.Popen', 'os.posix_spawn', 'os.exec', 'os.system', 'os.spawn', 'os.fork'})
_PATH_EVENTS = frozenset(
    {
        'open',
        'os.listdir',
        'os.scandir',
        'os.mkdir',
        'os.rmdir',
        'os.remove',
        'os.rename',
        'os.truncate',
        'os.chdir',
        'shutil.copyfile',
    }
)
_TWO_PATH_EVENTS = frozenset({'os.rename', 'shutil.copyfile'})


class _Tripwire:
    def __init__(self, roots: tuple[str, ...]) -> None:
        # The first root is the process's working directory, against which a relative path resolves.
        self.roots = roots
        self.armed = False
        self.trips: list[tuple[str, str]] = []

    def check(self, event: str, args: tuple[object, ...]) -> None:
        if not self.armed:
            return
        if event in _PROCESS_EVENTS:
            self.trips.append((event, repr(args[:2])))
        elif event in _PATH_EVENTS:
            # A rename or copy names its source and its destination; either may be on the host.
            for target in args[: 2 if event in _TWO_PATH_EVENTS else 1]:
                if isinstance(target, str | bytes | os.PathLike):
                    self._check_path(event, os.fspath(target))

    def _check_path(self, event: str, target: str | bytes) -> None:
        # Not `os.path.abspath`, which reads the working directory: a blocking call on the event loop.
        path = posixpath.normpath(posixpath.join(self.roots[0], os.fsdecode(target)))
        if any(path == root or path.startswith(f'{root}/') for root in self.roots):
            self.trips.append((event, path))


_tripwires: list[_Tripwire] = []


def _audit(event: str, args: tuple[object, ...]) -> None:
    for tripwire in _tripwires:
        tripwire.check(event, args)


@cache
def _install_audit_hook() -> None:
    # An audit hook can't be removed, so it is installed once, by the first test that needs it, and does nothing
    # unless a test arms it. Installing it at import would slow every process that only collects this module.
    sys.addaudithook(_audit)


_WORKSPACE_FILES = {
    '/workspace/AGENTS.md': b'Workspace rules.',
    '/workspace/notes.txt': b'Workspace notes.',
    '/workspace/skills/guide/SKILL.md': b'---\ndescription: Workspace guide.\n---\n\nWorkspace directions.\n',
}


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Tripwire]:
    """A host that holds the workspace's paths with other content, as the working directory and home."""
    root = tmp_path / 'host'
    for path in _WORKSPACE_FILES:
        relative = path.removeprefix('/workspace/')
        for base in (root, root / 'workspace', root / 'home'):
            (base / relative).parent.mkdir(parents=True, exist_ok=True)
            (base / relative).write_text(
                f'---\ndescription: Host {relative}.\n---\n\nHost content.\n', encoding='utf-8'
            )
    monkeypatch.chdir(root)
    monkeypatch.setenv('HOME', str(root / 'home'))
    tripwire = _Tripwire((str(root), '/workspace'))
    _install_audit_hook()
    _tripwires.append(tripwire)
    try:
        yield tripwire
    finally:
        _tripwires.remove(tripwire)


def _tool_returns(messages: list[ModelMessage]) -> list[str]:
    return [
        part.model_response_str()
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def _calling(*calls: tuple[str, dict[str, object]], seen: list[list[ModelMessage]]) -> FunctionModel:
    """Make `calls` in the first step, then finish; record the messages of every step."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        seen.append(list(messages))
        if len(seen) == 1 and calls:
            yield {
                i: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id=f'call-{i}')
                for i, (name, args) in enumerate(calls)
            }
        else:
            yield 'done'

    return FunctionModel(stream_function=stream)


async def _ignore_events(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in events:
        pass


async def _run(
    host: _Tripwire,
    workspace: WorkspaceBackend,
    capability: AbstractCapability[None],
    *calls: tuple[str, dict[str, object]],
) -> list[list[ModelMessage]]:
    seen: list[list[ModelMessage]] = []
    agent = Agent(_calling(*calls, seen=seen), deps_type=type(None), capabilities=[capability])
    host.armed = True
    try:
        # A handler streams every request, so one stream function serves capabilities that stream and ones that don't.
        await agent.run('go', workspace=workspace, event_stream_handler=_ignore_events)
    finally:
        host.armed = False
    return seen


class TestNoHostAccess:
    async def test_a_direct_host_read_trips_the_fixture(self, host: _Tripwire) -> None:
        host.armed = True
        Path('notes.txt').read_text(encoding='utf-8')
        host.armed = False

        assert host.trips == [('open', str(Path.cwd() / 'notes.txt'))]

    async def test_the_fixture_trips_on_host_paths_and_process_starts_only_while_armed(self, host: _Tripwire) -> None:
        # Called directly: coverage doesn't trace the audit hook when Python calls it.
        _audit('open', ('notes.txt', 'r', 0))
        host.armed = True
        _audit('subprocess.Popen', ('true', ['true'], None, None))
        _audit('os.listdir', ('skills',))
        _audit('open', ('/workspace/notes.txt', 'r', 0))
        _audit('open', ('/elsewhere/notes.txt', 'r', 0))
        _audit('open', (3, 'r', 0))
        _audit('os.rename', ('/elsewhere/notes.txt', 'out.txt', None, None))
        _audit('import', ('json', None, sys.path, sys.meta_path, sys.path_hooks))
        host.armed = False

        assert host.trips == [
            ('subprocess.Popen', "('true', ['true'])"),
            ('os.listdir', str(Path.cwd() / 'skills')),
            ('open', '/workspace/notes.txt'),
            ('os.rename', str(Path.cwd() / 'out.txt')),
        ]

    @pytest.mark.parametrize(
        ('capability', 'calls', 'trip'),
        [
            pytest.param(FileSystem(), [('read_file', {'path': 'notes.txt'})], ('open', 'notes.txt'), id='file_system'),
            pytest.param(RepoContext(), [], ('open', 'AGENTS.md'), id='repo_context'),
            pytest.param(Skills('skills'), [], ('os.scandir', 'skills'), id='skills'),
        ],
    )
    async def test_a_capability_on_a_host_workspace_trips_the_fixture(
        self,
        host: _Tripwire,
        capability: AbstractCapability[None],
        calls: list[tuple[str, dict[str, object]]],
        trip: tuple[str, str],
    ) -> None:
        # The runs below, on a workspace that is the host, so each check below can fail. Its reads happen in worker
        # threads. `Shell` isn't run here, as that would start a real process: the direct audit test covers it.
        await _run(host, LocalWorkspaceBackend(Path.cwd()), capability, *calls)

        event, path = trip
        assert (event, str(Path.cwd() / path)) in host.trips

    async def test_file_system_reads_lists_and_writes_the_workspace(self, host: _Tripwire) -> None:
        workspace = FakeWorkspace('files', dict(_WORKSPACE_FILES))

        seen = await _run(
            host,
            workspace,
            FileSystem(),
            ('read_file', {'path': 'notes.txt'}),
            ('list_directory', {'path': '.'}),
            ('write_file', {'path': 'out.txt', 'content': 'written'}),
        )

        returns = _tool_returns(seen[-1])
        assert 'Workspace notes.' in returns[0]
        assert all(name in returns[1] for name in ('AGENTS.md', 'notes.txt', 'skills'))
        assert 'Host' not in ''.join(returns)
        assert workspace.files['/workspace/out.txt'] == b'written'
        assert not (Path.cwd() / 'out.txt').exists()
        assert host.trips == []

    async def test_shell_runs_commands_in_the_workspace(self, host: _Tripwire) -> None:
        workspace = FakeWorkspace('commands', dict(_WORKSPACE_FILES))

        seen = await _run(host, workspace, Shell(), ('run_command', {'command': 'cat notes.txt'}))

        assert 'connected' in _tool_returns(seen[-1])[0]
        assert any('cat notes.txt' in str(command) for command in workspace.commands)
        assert host.trips == []

    async def test_repo_context_loads_instructions_from_the_workspace(self, host: _Tripwire) -> None:
        workspace = FakeWorkspace('repo', dict(_WORKSPACE_FILES))

        seen = await _run(host, workspace, RepoContext())

        instructions = seen[0][0].instructions if isinstance(seen[0][0], ModelRequest) else None
        assert instructions is not None and 'Workspace rules.' in instructions
        assert 'Host' not in instructions
        assert host.trips == []

    async def test_skills_discovers_skills_in_the_workspace(self, host: _Tripwire) -> None:
        workspace = FakeWorkspace('skills', dict(_WORKSPACE_FILES))

        # Loading the skill reads its body, a separate path from discovery; the body reaches the model after the load.
        seen = await _run(host, workspace, Skills('skills'), ('load_capability', {'id': 'guide'}))

        instructions = seen[0][0].instructions if isinstance(seen[0][0], ModelRequest) else None
        assert instructions is not None and 'Workspace guide.' in instructions
        assert 'Host' not in instructions
        after_load = seen[-1][-1]
        assert isinstance(after_load, ModelRequest)
        loaded = ''.join(
            str(part.content) for part in after_load.parts if isinstance(part, SystemPromptPart | UserPromptPart)
        )
        assert 'Workspace directions.' in loaded
        assert 'Host' not in loaded
        assert host.trips == []
