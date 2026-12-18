"""Spans for calls on a run's workspace.

These are unit tests, not VCR tests: what they check is span attributes and the cases that record nothing, which no
provider response can show, so the runs use `TestModel`.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import ParamSpec, Protocol, TypeVar

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import (
    CommandResult,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    SupportsCommands,
    UnavailableWorkspace,
    Workspace,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceReadOnlyError,
    WorkspaceUnavailableError,
    WrapperWorkspace,
    workspace_span,
)

from .conftest import Instrumented, try_import
from .workspace_fakes import FakeWorkspace, RunOnlyWorkspaceBackend

with try_import() as otel_sdk_installed:
    # `opentelemetry-sdk` arrives with the `logfire` extra, so it is not importable in the slim install.
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_P = ParamSpec('_P')
_R = TypeVar('_R')

pytestmark = [
    pytest.mark.skipif(not otel_sdk_installed(), reason='opentelemetry-sdk not installed'),
    # `LocalWorkspaceBackend` only supports POSIX hosts.
    pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host'),
]


def workspace_spans(exporter: InMemorySpanExporter, root: Path) -> list[dict[str, object]]:
    """The workspace spans in start order, with `root` as `<root>`.

    The workspace's identity is left out: `test_operations_are_traced` checks it once.
    """
    spans = sorted(exporter.get_finished_spans(), key=lambda span: span.start_time or 0)
    return [
        {
            'name': span.name,
            'status': span.status.status_code.name,
            **{
                key: str(value).replace(str(root.resolve()), '<root>').replace(str(root), '<root>')
                if isinstance(value, str)
                else value
                for key, value in (span.attributes or {}).items()
                if key not in ('pydantic_ai.workspace.provider', 'pydantic_ai.workspace.id')
            },
        }
        for span in spans
        if span.name.startswith('workspace ')
    ]


def file_agent(capabilities: Sequence[AbstractCapability[object]] = ()) -> Agent[object, str]:
    agent = Agent(TestModel(call_tools=['use_files']), capabilities=capabilities)

    @agent.tool
    async def use_files(ctx: RunContext[object]) -> str:
        await ctx.workspace.make_dir('docs')
        # A buffer that isn't `bytes` is sized too, as callers pass one and backends accept it.
        await ctx.workspace.write_bytes('docs/notes.txt', bytearray(b'hello'))  # pyright: ignore[reportArgumentType]
        text = await ctx.workspace.read_text('docs/notes.txt')
        await ctx.workspace.stat('docs/notes.txt')
        await ctx.workspace.copy('docs/notes.txt', 'docs/copy.txt')
        await ctx.workspace.move('docs/copy.txt', 'docs/moved.txt')
        await ctx.workspace.list_dir('docs')
        with pytest.raises(IsADirectoryError):  # A failed call's span names its path too.
            await ctx.workspace.read_bytes('docs')
        await ctx.workspace.realpath('docs/..')
        assert not await ctx.workspace.exists('missing.txt')
        await ctx.workspace.remove('docs')
        result = await ctx.workspace.run(['sh', '-c', 'exit 3'])
        await ctx.workspace.run('exit 4', shell=True)
        return f'{text} {result.exit_code}'

    return agent


async def test_operations_are_traced(tmp_path: Path, instrumented: Instrumented) -> None:
    """`include_content=False` drops the paths: `test_no_content_reaches_telemetry_from_workspace_calls` checks it."""
    instrumentation, exporter = instrumented(True)
    await file_agent(capabilities=[LocalWorkspace(tmp_path), instrumentation]).run('go')

    assert workspace_spans(exporter, tmp_path) == snapshot(
        [
            {'name': 'workspace make_dir', 'status': 'UNSET', 'file.path': '<root>/docs'},
            {'name': 'workspace write_bytes', 'status': 'UNSET', 'file.path': '<root>/docs/notes.txt', 'file.size': 5},
            {'name': 'workspace read_bytes', 'status': 'UNSET', 'file.path': '<root>/docs/notes.txt', 'file.size': 5},
            {'name': 'workspace stat', 'status': 'UNSET', 'file.path': '<root>/docs/notes.txt'},
            {'name': 'workspace copy', 'status': 'UNSET', 'file.path': '<root>/docs/notes.txt'},
            {'name': 'workspace move', 'status': 'UNSET', 'file.path': '<root>/docs/copy.txt'},
            {'name': 'workspace list_dir', 'status': 'UNSET', 'file.path': '<root>/docs'},
            {
                'name': 'workspace read_bytes',
                'status': 'ERROR',
                'file.path': '<root>/docs',
                'error.type': 'IsADirectoryError',
            },
            {'name': 'workspace realpath', 'status': 'UNSET', 'file.path': '<root>/docs/..'},
            {'name': 'workspace exists', 'status': 'UNSET', 'file.path': '<root>/missing.txt'},
            {'name': 'workspace remove', 'status': 'UNSET', 'file.path': '<root>/docs'},
            {
                'name': 'workspace run',
                'status': 'UNSET',
                'process.command_args': ('sh', '-c', 'exit 3'),
                'process.exit.code': 3,
            },
            {'name': 'workspace run', 'status': 'UNSET', 'process.command_line': 'exit 4', 'process.exit.code': 4},
        ]
    )
    # Every operation names the workspace's provider and id.
    assert {
        (
            (span.attributes or {}).get('pydantic_ai.workspace.provider'),
            (span.attributes or {}).get('pydantic_ai.workspace.id'),
        )
        for span in exporter.get_finished_spans()
        if span.name.startswith('workspace ')
    } == {('local', str(tmp_path))}


async def test_a_ref_made_by_the_call_is_recorded(instrumented: Instrumented) -> None:
    """A backend that creates its environment, and gets its ref, on its first call names it on that call's span."""
    instrumentation, exporter = instrumented(False)
    backend = FakeWorkspace('lazy')
    agent = Agent(TestModel(call_tools=['look']), capabilities=[instrumentation])

    @agent.tool
    async def look(ctx: RunContext[object]) -> bool:
        return await ctx.workspace.exists('/workspace/notes.txt')

    await agent.run('go', workspace=backend)

    assert backend.create_calls == 1
    assert [
        (span.name, dict(span.attributes or {}))
        for span in exporter.get_finished_spans()
        if span.name.startswith('workspace ')
    ] == snapshot(
        [('workspace exists', {'pydantic_ai.workspace.provider': 'fake', 'pydantic_ai.workspace.id': 'fake-lazy'})]
    )


class _NoRefBackend(WorkspaceBackend, SupportsCommands):
    """A backend with no ref, as one with no environment of its own to name."""

    @property
    def ref(self) -> None:
        return None

    async def working_dir(self) -> str:
        raise NotImplementedError

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        return CommandResult(exit_code=0, stdout='', stderr='')


async def test_a_workspace_with_no_ref_names_none(instrumented: Instrumented) -> None:
    instrumentation, exporter = instrumented(False)
    agent = Agent(TestModel(call_tools=['go']), capabilities=[instrumentation])

    @agent.tool
    async def go(ctx: RunContext[object]) -> int:
        return (await ctx.workspace.run(['true'])).exit_code

    await agent.run('go', workspace=_NoRefBackend())

    assert [
        (span.name, dict(span.attributes or {}))
        for span in exporter.get_finished_spans()
        if span.name.startswith('workspace ')
    ] == snapshot([('workspace run', {'process.exit.code': 0})])


async def test_an_unavailable_workspace_records_nothing(instrumented: Instrumented) -> None:
    instrumentation, exporter = instrumented(False)
    agent = Agent(TestModel(call_tools=['look']), capabilities=[instrumentation])

    @agent.tool
    async def look(ctx: RunContext[object]) -> str:
        with pytest.raises(WorkspaceUnavailableError):
            await ctx.workspace.run(['true'])
        return 'done'

    await agent.run('go', workspace=UnavailableWorkspace('no workspace here'))

    assert [span.name for span in exporter.get_finished_spans() if span.name.startswith('workspace ')] == []


async def test_wrappers_and_shell_commands_add_no_spans(tmp_path: Path, instrumented: Instrumented) -> None:
    """One span per call: a wrapper around the workspace, and the shell commands a command-only backend runs for a
    file operation, add none, so no command text, which can carry the file's contents, is recorded."""
    instrumentation, exporter = instrumented(True)
    agent = Agent(TestModel(call_tools=['read_large_file']), capabilities=[instrumentation])
    data = 'x' * 70_000
    (tmp_path / 'large.txt').write_text(data)

    @agent.tool
    async def read_large_file(ctx: RunContext[object]) -> int:
        return len(await ctx.workspace.read_text('large.txt'))

    await agent.run(
        'go', workspace=ReadOnlyWorkspace(Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path))))
    )

    assert workspace_spans(exporter, tmp_path) == snapshot(
        [{'name': 'workspace read_bytes', 'status': 'UNSET', 'file.path': '<root>/large.txt', 'file.size': 70000}]
    )
    assert all(data[:100] not in str(span.attributes) for span in exporter.get_finished_spans())


async def test_a_failed_call_is_an_error_without_its_message(tmp_path: Path, instrumented: Instrumented) -> None:
    """A missing file is an answer and leaves the status unset; another exception is an error."""
    instrumentation, exporter = instrumented(False)
    agent = Agent(TestModel(call_tools=['fail']), capabilities=[LocalWorkspace(tmp_path), instrumentation])
    (tmp_path / 'folder').mkdir()

    @agent.tool
    async def fail(ctx: RunContext[object]) -> str:
        with pytest.raises(FileNotFoundError):
            await ctx.workspace.run(['true'], cwd='missing')
        with pytest.raises(IsADirectoryError):
            await ctx.workspace.read_bytes('folder')
        return 'failed'

    await agent.run('go')

    # The `stat` that finds the missing `cwd` adds no span of its own.
    assert workspace_spans(exporter, tmp_path) == snapshot(
        [
            {'name': 'workspace run', 'status': 'UNSET', 'error.type': 'FileNotFoundError'},
            {'name': 'workspace read_bytes', 'status': 'ERROR', 'error.type': 'IsADirectoryError'},
        ]
    )
    for span in exporter.get_finished_spans():
        assert span.status.description is None
        for event in span.events:
            assert 'exception.message' not in (event.attributes or {})


class _Wrapping(Protocol):
    @property
    def wrapped(self) -> Workspace: ...


class _NiceRun:
    """A mixin that brings in a `run` override: it runs the command under `nice`."""

    async def run(
        self: _Wrapping,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cwd: str | None = None,
    ) -> CommandResult:
        assert not isinstance(command, str)
        return await self.wrapped.run(['nice', *command], shell=shell, env=env, timeout=timeout, cwd=cwd)


class _MixedInWorkspace(_NiceRun, WrapperWorkspace):
    audit: Workspace

    async def exists(self, path: str) -> bool:
        # The same name looked up in another workspace first: the call sends two paths, so its span records neither.
        await self.audit.exists(path)
        return await self.wrapped.exists(path)

    async def read_bytes(self, path: str = 'status') -> bytes:
        return await self.wrapped.read_bytes(path)


async def test_any_override_is_one_span_with_the_call_the_tool_made(tmp_path: Path, instrumented: Instrumented) -> None:
    """An `async def` override a mixin brings in is traced too.

    A command the span can't read without using it up, an iterator, records none. A path is the one the backend got,
    so a default argument's is recorded.
    """
    (tmp_path / 'status').write_text('ok')
    (tmp_path / 'audit').mkdir()
    workspace = _MixedInWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)))
    workspace.audit = Workspace(LocalWorkspaceBackend(tmp_path / 'audit'))
    instrumentation, exporter = instrumented(True)
    agent = Agent(TestModel(call_tools=['use']), capabilities=[instrumentation])

    @agent.tool
    async def use(ctx: RunContext[object]) -> str:
        assert ctx.workspace is workspace
        await workspace.run(['true'])
        # `false`, so a command the span used up, which runs bare `nice` and exits 0, fails the test.
        await workspace.run(iter(['false']))  # pyright: ignore[reportArgumentType]
        await workspace.exists('status')
        return (await workspace.read_bytes()).decode()

    await agent.run('go', workspace=workspace)

    assert workspace_spans(exporter, tmp_path) == snapshot(
        [
            {'name': 'workspace run', 'status': 'UNSET', 'process.command_args': ('true',), 'process.exit.code': 0},
            {'name': 'workspace run', 'status': 'UNSET', 'process.exit.code': 1},
            {'name': 'workspace exists', 'status': 'UNSET'},
            {'name': 'workspace read_bytes', 'status': 'UNSET', 'file.size': 2, 'file.path': '<root>/status'},
        ]
    )


class _MappedWorkspace(WrapperWorkspace):
    """Maps `a/` to `b/` in `resolve`, the policy hook a wrapper can override."""

    async def resolve(self, path: str, *, base: str | None = None) -> str:
        return (await super().resolve(path, base=base)).replace('/a/', '/b/')

    async def read_bytes(self, path: str) -> bytes:
        # A `realpath` on the way is its own operation: its path is not the read's.
        await self.realpath(f'a/../{path}')
        return await super().read_bytes(path)


async def test_file_path_is_the_path_the_backend_got(tmp_path: Path, instrumented: Instrumented) -> None:
    """`file.path` is the path the backend was asked for, after a `resolve` override, relative or absolute.

    Also under another wrapper, whose own `resolve` finds a path that never reaches the backend.
    """
    for name in ('a', 'b'):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'f.txt').write_text(name)
    instrumentation, exporter = instrumented(True)
    agent = Agent(TestModel(call_tools=['read']), capabilities=[instrumentation])
    contents: list[bytes] = []

    @agent.tool
    async def read(ctx: RunContext[object]) -> str:
        contents.extend(
            [await ctx.workspace.read_bytes('a/f.txt'), await ctx.workspace.read_bytes(f'{tmp_path}/a/f.txt')]
        )
        await ctx.workspace.move('a/f.txt', 'moved.txt')
        return 'read'

    await agent.run('go', workspace=WrapperWorkspace(_MappedWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)))))

    assert contents == [b'b', b'b']
    assert (tmp_path / 'moved.txt').read_text() == 'b'
    assert workspace_spans(exporter, tmp_path) == snapshot(
        [
            {'name': 'workspace read_bytes', 'status': 'UNSET', 'file.size': 1, 'file.path': '<root>/b/f.txt'},
            {'name': 'workspace read_bytes', 'status': 'UNSET', 'file.size': 1, 'file.path': '<root>/b/f.txt'},
            {'name': 'workspace move', 'status': 'UNSET', 'file.path': '<root>/b/f.txt'},
        ]
    )


async def _is_yes(path: str) -> bool:
    return path == 'yes'


def _passed_through(method: Callable[_P, _R]) -> Callable[_P, _R]:
    """A decorator that wraps an async override in a plain function, as a logging or retry decorator can."""

    def call(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        return method(*args, **kwargs)

    return call


class _IsYes:
    """A callable object, set as an override."""

    async def __call__(self, path: str) -> bool:
        return path == 'yes'


class _PlainAsync(WrapperWorkspace):
    async def exists(self, path: str) -> bool:
        return path == 'yes'


class _ExistsMixin:
    async def exists(self, path: str) -> bool:
        return path == 'yes'


class _FromMixin(_ExistsMixin, WrapperWorkspace):
    pass


class _Static(WrapperWorkspace):
    exists = staticmethod(_is_yes)  # pyright: ignore[reportAssignmentType]


class _ClassMethod(WrapperWorkspace):
    @classmethod
    async def exists(cls, path: str) -> bool:  # pyright: ignore[reportIncompatibleMethodOverride]
        return path == 'yes'


class _CallableObject(WrapperWorkspace):
    exists = _IsYes()  # pyright: ignore[reportAssignmentType]


class _Decorated(WrapperWorkspace):
    @_passed_through
    async def exists(self, path: str) -> bool:
        return path == 'yes'


class _SyncReturningAwaitable(WrapperWorkspace):
    def exists(self, path: str) -> Awaitable[bool]:  # pyright: ignore[reportIncompatibleMethodOverride]
        return _is_yes(path)


@pytest.mark.parametrize(
    ('workspace_class', 'wrapped'),
    [
        (_PlainAsync, True),
        (_FromMixin, True),
        (_Static, False),
        (_ClassMethod, False),
        (_CallableObject, False),
        (_Decorated, False),
        (_SyncReturningAwaitable, False),
    ],
)
async def test_every_override_form_works_uninstrumented(
    workspace_class: type[WrapperWorkspace], wrapped: bool, tmp_path: Path
) -> None:
    """Only a plain `async def` override is wrapped; uninstrumented, every form answers as its own code does."""
    override = inspect.getattr_static(workspace_class, 'exists')
    assert (inspect.isfunction(override) and hasattr(override, '__wrapped__')) == wrapped
    workspace = workspace_class(Workspace(LocalWorkspaceBackend(tmp_path)))
    answers: list[bool] = []
    agent = Agent(TestModel(call_tools=['check']))

    @agent.tool
    async def check(ctx: RunContext[object]) -> str:
        answers.extend([await ctx.workspace.exists('yes'), await ctx.workspace.exists('no')])
        return 'checked'

    await agent.run('go', workspace=workspace)

    assert answers == [True, False]
    assert await workspace.exists('yes')


class _EnvInArgvAsync(WrapperWorkspace):
    async def run(self, command: WorkspaceCommand, *, env: Mapping[str, str] | None = None) -> CommandResult:  # pyright: ignore[reportIncompatibleMethodOverride]
        return await self.wrapped.run(['env', *(f'{k}={v}' for k, v in (env or {}).items()), *command])


class _EnvInArgvDecorated(WrapperWorkspace):
    @_passed_through
    async def run(self, command: WorkspaceCommand, *, env: Mapping[str, str] | None = None) -> CommandResult:  # pyright: ignore[reportIncompatibleMethodOverride]
        return await self.wrapped.run(['env', *(f'{k}={v}' for k, v in (env or {}).items()), *command])


class _EnvInArgvSync(WrapperWorkspace):
    def run(self, command: WorkspaceCommand, *, env: Mapping[str, str] | None = None) -> Awaitable[CommandResult]:  # pyright: ignore[reportIncompatibleMethodOverride]
        return self.wrapped.run(['env', *(f'{k}={v}' for k, v in (env or {}).items()), *command])


@pytest.mark.parametrize(
    ('workspace_class', 'recorded'),
    [(_EnvInArgvAsync, ('true',)), (_EnvInArgvDecorated, None), (_EnvInArgvSync, None)],
)
async def test_a_command_a_wrapper_rewrote_is_never_recorded(
    workspace_class: type[WrapperWorkspace],
    recorded: tuple[str, ...] | None,
    tmp_path: Path,
    instrumented: Instrumented,
) -> None:
    """A wrapper that moves `env` into the argv: the span records the tool's command, or none if it can't tell which."""
    instrumentation, exporter = instrumented(True)
    agent = Agent(TestModel(call_tools=['check']), capabilities=[instrumentation])

    @agent.tool
    async def check(ctx: RunContext[object]) -> int:
        return (await ctx.workspace.run(['true'], env={'TOKEN': 'secret-token'})).exit_code

    await agent.run('go', workspace=workspace_class(Workspace(LocalWorkspaceBackend(tmp_path))))

    [span] = [span for span in exporter.get_finished_spans() if span.name == 'workspace run']
    assert (span.attributes or {}).get('process.command_args') == recorded
    assert all('secret-token' not in str(span.attributes) for span in exporter.get_finished_spans())


class _LeavesTracingToWhatItWraps(WrapperWorkspace):
    """Opts out, as `DurableWorkspace` does: the workspace it wraps traces the call."""

    _traces_own_calls = False

    async def run(self, command: WorkspaceCommand) -> CommandResult:  # pyright: ignore[reportIncompatibleMethodOverride]
        return await self.wrapped.run(command)


async def test_the_command_is_recorded_from_the_runs_own_workspace(tmp_path: Path, instrumented: Instrumented) -> None:
    """Under a layer that leaves tracing to it, too; a workspace the run wasn't given records no command."""
    instrumentation, exporter = instrumented(True)
    agent = Agent(TestModel(call_tools=['check']), capabilities=[instrumentation])
    other = Workspace(LocalWorkspaceBackend(tmp_path))

    @agent.tool
    async def check(ctx: RunContext[object]) -> int:
        await ctx.workspace.run(['true'])
        return (await other.run(['false'])).exit_code

    await agent.run('go', workspace=_LeavesTracingToWhatItWraps(Workspace(LocalWorkspaceBackend(tmp_path))))

    assert workspace_spans(exporter, tmp_path) == snapshot(
        [
            {'name': 'workspace run', 'status': 'UNSET', 'process.command_args': ('true',), 'process.exit.code': 0},
            {'name': 'workspace run', 'status': 'UNSET', 'process.exit.code': 1},
        ]
    )


class _UnreachableWorkingDir(LocalWorkspaceBackend):
    """A backend that can't find its working directory, as a sandbox that fails to start."""

    asked = 0

    async def working_dir(self) -> str:
        self.asked += 1
        raise ConnectionError('sandbox did not start')


async def test_a_call_that_fails_before_the_backend_is_one_span(tmp_path: Path, instrumented: Instrumented) -> None:
    """A call a wrapper refuses, and one whose path can't be resolved, are each one span with the error.

    Recording a relative path never reaches the backend for a call that didn't: a refusal asks it nothing.
    """
    instrumentation, exporter = instrumented(True)
    agent = Agent(TestModel(call_tools=['fail']), capabilities=[instrumentation])

    @agent.tool
    async def fail(ctx: RunContext[object]) -> str:
        with pytest.raises(WorkspaceReadOnlyError):
            await ctx.workspace.write_text(str(tmp_path / 'notes.txt'), 'data')
        with pytest.raises(WorkspaceReadOnlyError):
            await ctx.workspace.remove('notes.txt')
        assert backend.asked == 0
        with pytest.raises(ConnectionError):
            await ctx.workspace.read_bytes('notes.txt')
        return 'failed'

    backend = _UnreachableWorkingDir(tmp_path)
    await agent.run('go', workspace=ReadOnlyWorkspace(Workspace(backend)))

    # The path is left out when it can't be resolved: the call itself fails the same way.
    assert workspace_spans(exporter, tmp_path) == snapshot(
        [
            {
                'name': 'workspace write_bytes',
                'status': 'ERROR',
                'error.type': 'pydantic_ai.workspaces.protocol.WorkspaceReadOnlyError',
            },
            {
                'name': 'workspace remove',
                'status': 'ERROR',
                'error.type': 'pydantic_ai.workspaces.protocol.WorkspaceReadOnlyError',
            },
            {'name': 'workspace read_bytes', 'status': 'ERROR', 'error.type': 'ConnectionError'},
        ]
    )


async def test_nothing_is_traced_without_instrumentation_or_outside_the_run(
    tmp_path: Path, instrumented: Instrumented
) -> None:
    """A sub-agent without instrumentation records nothing, even inside an instrumented run, and neither does the
    workspace after the run."""
    instrumentation, exporter = instrumented(False)
    sub_agent = file_agent()
    agent = Agent(TestModel(call_tools=['delegate']), capabilities=[instrumentation])

    @agent.tool
    async def delegate(ctx: RunContext[object]) -> str:
        await sub_agent.run('go', workspace=ctx.workspace)
        assert not await ctx.workspace.exists('docs')
        return 'done'

    result = await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
    assert not await result.workspace.exists('docs')

    assert [span['name'] for span in workspace_spans(exporter, tmp_path)] == ['workspace exists']


class _SetsUpOnce(WrapperWorkspace):
    """Runs a host command before its first command, as its own step, and fails that step when told to."""

    ready = False
    setup_error: Exception | None = None

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cwd: str | None = None,
    ) -> CommandResult:
        if not self.ready:
            with workspace_span('example setup'):
                await self.wrapped.run(['true'])
                if self.setup_error is not None:
                    raise self.setup_error
                self.ready = True
        return await self.wrapped.run(command, shell=shell, env=env, timeout=timeout, cwd=cwd)


def span_tree(exporter: InMemorySpanExporter) -> list[tuple[str, str | None, dict[str, object]]]:
    """Each span below the run's tool call, as its name, its parent's name and its attributes, in start order.

    The workspace's identity is left out: `test_operations_are_traced` checks it once.
    """
    spans = sorted(exporter.get_finished_spans(), key=lambda span: span.start_time or 0)
    names = {span.context.span_id: span.name for span in spans if span.context}
    return [
        (
            span.name,
            names.get(span.parent.span_id) if span.parent else None,
            {
                key: value
                for key, value in (span.attributes or {}).items()
                if key not in ('pydantic_ai.workspace.provider', 'pydantic_ai.workspace.id')
            },
        )
        for span in spans
        if span.name.startswith('workspace ') or span.name == 'example setup'
    ]


async def test_a_wrapper_step_is_a_span_under_the_call(tmp_path: Path, instrumented: Instrumented) -> None:
    """The step is a child of the call that ran it, records only its name, and the call it makes adds no span.

    Outside a run it records nothing and the step runs the same.
    """
    workspace = _SetsUpOnce(Workspace(LocalWorkspaceBackend(tmp_path)))
    instrumentation, exporter = instrumented(True)
    agent = Agent(TestModel(call_tools=['use']), capabilities=[instrumentation])

    @agent.tool
    async def use(ctx: RunContext[object]) -> int:
        await ctx.workspace.run(['true'])
        return (await ctx.workspace.run(['true'])).exit_code

    await agent.run('go', workspace=workspace)

    assert span_tree(exporter) == snapshot(
        [
            ('workspace run', 'execute_tool use', {'process.command_args': ('true',), 'process.exit.code': 0}),
            ('example setup', 'workspace run', {}),
            ('workspace run', 'execute_tool use', {'process.command_args': ('true',), 'process.exit.code': 0}),
        ]
    )

    exporter.clear()
    outside = _SetsUpOnce(Workspace(LocalWorkspaceBackend(tmp_path)))
    assert (await outside.run(['true'])).exit_code == 0
    assert outside.ready
    assert exporter.get_finished_spans() == ()


@pytest.mark.parametrize('include_content', [False, True])
async def test_a_failed_step_is_an_error_with_its_message_only_with_content(
    tmp_path: Path, instrumented: Instrumented, include_content: bool
) -> None:
    """The step's error is recorded on the step and on the call it fails, with its message only with content on."""
    workspace = _SetsUpOnce(Workspace(LocalWorkspaceBackend(tmp_path)))
    workspace.setup_error = WorkspaceUnavailableError('setup failed reading /home/secret')
    instrumentation, exporter = instrumented(include_content)
    agent = Agent(TestModel(call_tools=['use']), capabilities=[instrumentation])

    @agent.tool
    async def use(ctx: RunContext[object]) -> str:
        with pytest.raises(WorkspaceUnavailableError):
            await ctx.workspace.run(['true'])
        return 'failed'

    await agent.run('go', workspace=workspace)

    error_type = {'error.type': 'pydantic_ai.workspaces.protocol.WorkspaceUnavailableError'}
    assert [
        (name, parent, {k: v for k, v in attrs.items() if k == 'error.type'})
        for name, parent, attrs in span_tree(exporter)
    ] == [
        ('workspace run', 'execute_tool use', error_type),
        ('example setup', 'workspace run', error_type),
    ]
    for name in ('workspace run', 'example setup'):
        span = next(span for span in exporter.get_finished_spans() if span.name == name)
        assert span.status.status_code.name == 'ERROR'
        exported = str([span.status.description, *(event.attributes for event in span.events)])
        assert ('/home/secret' in exported) is include_content


async def test_a_step_outside_a_call_leaves_the_calls_in_it_traced(tmp_path: Path, instrumented: Instrumented) -> None:
    """Used in a tool, the step is a plain span on the run, and the calls in it keep their own spans."""
    instrumentation, exporter = instrumented(True)
    agent = Agent(TestModel(call_tools=['use']), capabilities=[instrumentation])

    @agent.tool
    async def use(ctx: RunContext[object]) -> int:
        with workspace_span('example setup'):
            return (await ctx.workspace.run(['true'])).exit_code

    await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))

    assert span_tree(exporter) == snapshot(
        [
            ('example setup', 'execute_tool use', {}),
            ('workspace run', 'example setup', {'process.command_args': ('true',), 'process.exit.code': 0}),
        ]
    )
