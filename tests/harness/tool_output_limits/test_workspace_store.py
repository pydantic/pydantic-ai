"""Spilled tool results live in the run's workspace by default."""

from __future__ import annotations

import dataclasses
import errno
import ntpath
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import anyio.to_thread
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.exceptions import ToolFailed, UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.workspaces import (
    FileEntry,
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceError,
    WorkspaceRef,
)
from pydantic_ai_harness.bubblewrap_sandbox import BubblewrapWorkspace
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.tool_output_limits import (
    READ_TOOL_NAME,
    Band,
    LocalFileOverflowStore,
    Spill,
    ToolOutputLimits,
    Truncate,
    WorkspaceOverflowStore,
)

from .._fake_remote_tools import require_bwrap


def _returns(messages: Sequence[ModelMessage], tool_name: str) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == tool_name
    ]


class _FilesystemOnly:
    """A workspace backend with file operations but no command execution, like a mounted bucket."""

    def __init__(self, working_dir: Path) -> None:
        self._local = LocalWorkspaceBackend(working_dir)

    @property
    def ref(self) -> WorkspaceRef | None:
        return self._local.ref  # pragma: no cover - not used by the store

    async def working_dir(self) -> str:
        return await self._local.working_dir()

    async def read_bytes(self, path: str) -> bytes:
        return await self._local.read_bytes(path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        await self._local.write_bytes(path, data)

    async def stat(self, path: str) -> FileEntry:
        return await self._local.stat(path)  # pragma: no cover - not used by the store

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        return await self._local.list_dir(path)  # pragma: no cover - not used by the store

    async def make_dir(self, path: str) -> None:
        await self._local.make_dir(path)

    async def remove(self, path: str) -> None:
        await self._local.remove(path)  # pragma: no cover - not used by the store

    async def exists(self, path: str) -> bool:
        return await self._local.exists(path)


class _FailingRead(LocalWorkspaceBackend):
    async def read_bytes(self, path: str) -> bytes:
        raise WorkspaceError('sandbox refused the read')


def _call_big_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call `big_tool` once, then finish."""
    return ModelResponse(parts=[TextPart('done') if _returns(messages, 'big_tool') else ToolCallPart('big_tool', {})])


@dataclasses.dataclass
class _Ctx:
    workspace: Workspace

    def tool_name_for_kind(self, kind: object) -> str | None:
        return None


class TestDefaultStore:
    async def test_spill_and_read_back_through_the_workspace(self, tmp_path: Path):
        work = tmp_path / 'work'
        work.mkdir()
        payload = '\n'.join(f'line {i}' for i in range(500))

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if read := _returns(messages, READ_TOOL_NAME):
                return ModelResponse(parts=[TextPart(str(read[0].content))])
            if spilled := _returns(messages, 'big_tool'):
                assert spilled[0].metadata is not None
                handle = spilled[0].metadata['overflow_handle']
                return ModelResponse(parts=[ToolCallPart(READ_TOOL_NAME, {'handle': handle, 'limit': 2})])
            return ModelResponse(parts=[ToolCallPart('big_tool', {})])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[ToolOutputLimits(bands=[Band(over=100, action=Spill())]), LocalWorkspace(work)],
        )

        @agent.tool_plain
        def big_tool() -> str:
            return payload

        result = await agent.run('go')

        [spilled] = _returns(result.all_messages(), 'big_tool')
        assert spilled.metadata is not None
        handle = spilled.metadata['overflow_handle']
        assert handle.startswith(f'{work}/.pydantic-ai-harness/tool-output/')
        assert Path(handle).read_text(encoding='utf-8') == payload
        assert (work / '.pydantic-ai-harness' / '.gitignore').read_text() == '*\n'
        assert result.output == f'[handle {handle!r}: 500 matching line(s); showing 2]\nline 0\nline 1'

    async def test_host_store_spills_without_a_workspace(self, tmp_path: Path):
        payload = '\n'.join(f'line {i}' for i in range(500))

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if read := _returns(messages, READ_TOOL_NAME):
                return ModelResponse(parts=[TextPart(str(read[0].content))])
            if spilled := _returns(messages, 'big_tool'):
                assert spilled[0].metadata is not None
                handle = spilled[0].metadata['overflow_handle']
                return ModelResponse(parts=[ToolCallPart(READ_TOOL_NAME, {'handle': handle, 'limit': 2})])
            return ModelResponse(parts=[ToolCallPart('big_tool', {})])

        limits = ToolOutputLimits(
            bands=[Band(over=100, action=Spill())], store=LocalFileOverflowStore(base_dir=tmp_path)
        )
        agent = Agent(FunctionModel(respond), capabilities=[limits])

        @agent.tool_plain
        def big_tool() -> str:
            return payload

        result = await agent.run('go')

        [spilled] = _returns(result.all_messages(), 'big_tool')
        assert spilled.metadata is not None
        handle = spilled.metadata['overflow_handle']
        assert (tmp_path / handle).read_text() == payload
        assert result.output == f'[handle {handle!r}: 500 matching line(s); showing 2]\nline 0\nline 1'

    @pytest.mark.parametrize('store', [None, WorkspaceOverflowStore()], ids=['default', 'explicit'])
    async def test_spilling_without_a_workspace_fails_the_run(self, store: WorkspaceOverflowStore | None):
        agent = Agent(FunctionModel(_call_big_tool), capabilities=[ToolOutputLimits(store=store)])
        with pytest.raises(UserError, match=r'none is attached to this run.*store=LocalFileOverflowStore\(\)'):
            await agent.run('go')

    async def test_store_with_its_own_workspace_needs_none_from_the_run(self, tmp_path: Path):
        store = WorkspaceOverflowStore(workspace=LocalWorkspaceBackend(tmp_path))
        agent = Agent(FunctionModel(_call_big_tool), capabilities=[ToolOutputLimits(store=store)])

        @agent.tool_plain
        def big_tool() -> str:
            return 'x' * 20_000

        result = await agent.run('go')

        [spilled] = _returns(result.all_messages(), 'big_tool')
        assert spilled.metadata is not None
        assert spilled.metadata['overflow_handle'].startswith(f'{tmp_path}/.pydantic-ai-harness/tool-output/')

    def test_store_workspace_must_be_a_backend(self, tmp_path: Path):
        with pytest.raises(TypeError, match=r'takes a workspace backend.*LocalWorkspaceBackend\('):
            WorkspaceOverflowStore(workspace=LocalWorkspace(tmp_path))  # pyright: ignore[reportArgumentType]

    async def test_read_only_workspace_warns_and_falls_back(self, tmp_path: Path):
        limits = ToolOutputLimits(bands=[Band(over=100, action=Spill(then=Truncate(max_chars=150)))])
        agent = Agent(FunctionModel(_call_big_tool), capabilities=[limits, LocalWorkspace(tmp_path, read_only=True)])

        @agent.tool_plain
        def big_tool() -> str:
            return 'x' * 1_000

        with pytest.warns(UserWarning, match="could not spill a 'big_tool' result"):
            result = await agent.run('go')

        [part] = _returns(result.all_messages(), 'big_tool')
        assert isinstance(part.content, str) and 'truncated' in part.content

    async def test_spill_without_a_workspace_warns_and_falls_back(self):
        # A deferred-loaded capability skips `before_run`, so the spill itself meets the missing workspace.
        class Deferred(ToolOutputLimits):
            async def before_run(self, ctx: RunContext[Any]) -> None:
                pass

        limits = Deferred(bands=[Band(over=100, action=Spill(then=Truncate(max_chars=150)))])
        agent = Agent(FunctionModel(_call_big_tool), capabilities=[limits])

        @agent.tool_plain
        def big_tool() -> str:
            return 'x' * 1_000

        with pytest.warns(UserWarning, match=r"could not spill a 'big_tool' result: No workspace is attached"):
            result = await agent.run('go')

        [part] = _returns(result.all_messages(), 'big_tool')
        assert isinstance(part.content, str) and 'truncated' in part.content

    async def test_read_without_workspace_guides_the_model(self):
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if read := _returns(messages, READ_TOOL_NAME):
                return ModelResponse(parts=[TextPart(str(read[0].content))])
            return ModelResponse(parts=[ToolCallPart(READ_TOOL_NAME, {'handle': 'call-1'})])

        limits = ToolOutputLimits(bands=[Band(over=100, action=Truncate())])
        result = await Agent(FunctionModel(respond), capabilities=[limits]).run('go')
        assert result.output.startswith("[No stored tool result for handle 'call-1'.")

    async def test_workspace_failure_on_read_is_a_failed_tool_call(self, tmp_path: Path):
        toolset = ToolOutputLimits(store=WorkspaceOverflowStore()).get_toolset()
        assert toolset is not None
        tool = toolset.tools[READ_TOOL_NAME]  # type: ignore[union-attr]
        ctx = _Ctx(workspace=Workspace(_FailingRead(tmp_path)))
        with pytest.raises(ToolFailed, match='sandbox refused the read'):
            await tool.function(ctx, 'run/call.0')  # type: ignore[attr-defined]


class TestWorkspaceOverflowStore:
    async def test_keys_become_paths_in_the_store_directory(self, tmp_path: Path):
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        store = WorkspaceOverflowStore()
        directory = f'{tmp_path.resolve()}/.pydantic-ai-harness/tool-output'
        handle = await store.write(workspace, 'run-1/../call 1.0', b'payload')
        assert handle == f'{directory}/run-1/_/call%201.0'
        assert await store.read(workspace, handle) == b'payload'
        assert await store.read(workspace, 'run-1/_/call%201.0') == b'payload'
        assert await store.write(workspace, '', b'empty') == f'{directory}/_'

    async def test_distinct_keys_do_not_overwrite_each_other(self, tmp_path: Path):
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        store = WorkspaceOverflowStore()
        keys = [
            'run/call:one.0',
            'run/call?one.0',
            'run/call_one.0',
            'run/call%3Aone.0',
            'run/call一one.0',
            f'run/{"?" * 86}.0',
            f'run/{"!" * 86}.0',
            'run/call\udcff.0',
            'run/' + '\udcff' * 30 + '.0',
            f'run/{"~" * 256}.0',
            '%hd0b5bb29766f52583f0c34b87952fcd73ccac686669cc4fe0da622695f710379',
            '/'.join(['?' * 80] * 18),
            '/'.join(['!' * 80] * 18),
        ]
        payloads = [f'payload {i}'.encode() for i in range(len(keys))]
        handles = [await store.write(workspace, key, payload) for key, payload in zip(keys, payloads)]
        assert len(set(handles)) == len(keys)
        assert [await store.read(workspace, handle) for handle in handles] == payloads
        assert await store.write(workspace, keys[0], b'replaced') == handles[0]
        assert await store.read(workspace, handles[0]) == b'replaced'
        assert [await store.read(workspace, handle) for handle in handles[1:]] == payloads[1:]

    async def test_legacy_handle_still_reads_the_old_file(self, tmp_path: Path):
        directory = tmp_path / '.pydantic-ai-harness' / 'tool-output' / 'run'
        directory.mkdir(parents=True)
        legacy = directory / 'call_one.0'
        legacy.write_bytes(b'legacy')
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        store = WorkspaceOverflowStore()
        assert await store.read(workspace, str(legacy)) == b'legacy'
        handle = await store.write(workspace, 'run/call:one.0', b'new')
        assert await store.read(workspace, handle) == b'new'
        assert await store.read(workspace, str(legacy)) == b'legacy'

    async def test_long_ordinary_path_is_not_renamed(self, tmp_path: Path):
        key = '/'.join(['ordinary-0123456789'] * 18)
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        store = WorkspaceOverflowStore()
        handle = await store.write(workspace, key, b'ordinary')
        assert handle.endswith(f'/tool-output/{key}')
        assert await store.read(workspace, handle) == b'ordinary'

    @pytest.mark.parametrize('handle', ['../secret.txt', '/etc/passwd', '.'])
    async def test_read_outside_directory_is_refused(self, tmp_path: Path, handle: str):
        (tmp_path / 'secret.txt').write_text('secret')
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        with pytest.raises(PermissionError, match='outside the store directory'):
            await WorkspaceOverflowStore().read(workspace, handle)

    async def test_symlink_in_the_store_directory_is_refused(self, tmp_path: Path):
        (tmp_path / 'secret.txt').write_text('secret')
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        store = WorkspaceOverflowStore()
        await store.write(workspace, 'run/call.0', b'payload')
        (tmp_path / '.pydantic-ai-harness' / 'tool-output' / 'leak').symlink_to(tmp_path / 'secret.txt')
        with pytest.raises(PermissionError, match='outside the store directory'):
            await store.read(workspace, 'leak')

    @pytest.mark.parametrize('link', ['.pydantic-ai-harness', '.pydantic-ai-harness/tool-output'])
    async def test_symlinked_store_directory_is_refused_before_anything_is_created(self, tmp_path: Path, link: str):
        outside = tmp_path / 'outside'
        (outside / 'run').mkdir(parents=True)
        (outside / 'run' / 'call.0').write_bytes(b'secret')
        (tmp_path / 'work' / link).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / 'work' / link).symlink_to(outside)
        workspace = Workspace(LocalWorkspaceBackend(tmp_path / 'work'))
        store = WorkspaceOverflowStore()
        with pytest.raises(WorkspaceError, match='is a symlink'):
            await store.read(workspace, 'run/call.0')
        with pytest.raises(WorkspaceError, match='is a symlink'):
            await store.write(workspace, 'run/new.0', b'payload')
        assert sorted(path.name for path in outside.rglob('*')) == ['call.0', 'run']

    async def test_dangling_gitignore_symlink_is_not_written_through(self, tmp_path: Path):
        outside = tmp_path / 'outside.txt'
        (tmp_path / 'work' / '.pydantic-ai-harness').mkdir(parents=True)
        (tmp_path / 'work' / '.pydantic-ai-harness' / '.gitignore').symlink_to(outside)
        workspace = Workspace(LocalWorkspaceBackend(tmp_path / 'work'))
        with pytest.raises(WorkspaceError, match='is a symlink'):
            await WorkspaceOverflowStore().write(workspace, 'run/new.0', b'payload')
        assert not outside.exists()

    async def test_missing_handle_raises_file_not_found(self, tmp_path: Path):
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        with pytest.raises(FileNotFoundError):
            await WorkspaceOverflowStore().read(workspace, 'run/missing.0')

    async def test_filesystem_only_workspace_uses_working_dir(self, tmp_path: Path):
        workspace = Workspace(_FilesystemOnly(tmp_path))
        store = WorkspaceOverflowStore()
        handle = await store.write(workspace, 'run/call.0', b'data')
        assert handle == f'{tmp_path.resolve()}/.pydantic-ai-harness/tool-output/run/call.0'
        assert await store.read(workspace, handle) == b'data'


@pytest.mark.skipif(not hasattr(os, 'geteuid'), reason='POSIX permissions')
class TestOwnerOnlySpills:
    @pytest.fixture(autouse=True)
    def umask(self):
        previous = os.umask(0o022)
        yield
        os.umask(previous)

    async def test_local_workspace_spill_is_owner_only(self, tmp_path: Path):
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        handle = await WorkspaceOverflowStore().write(workspace, 'run/call.0', b'secret')
        assert oct((tmp_path / '.pydantic-ai-harness').stat().st_mode & 0o777) == '0o700'
        assert oct(Path(handle).stat().st_mode & 0o777) == '0o600'

    async def test_existing_open_directory_is_tightened(self, tmp_path: Path):
        directory = tmp_path / '.pydantic-ai-harness'
        directory.mkdir()
        await WorkspaceOverflowStore().write(Workspace(LocalWorkspaceBackend(tmp_path)), 'run/call.0', b'secret')
        assert oct(directory.stat().st_mode & 0o777) == '0o700'

    async def test_directory_owned_by_another_user_is_refused(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        other_uid = tmp_path.stat().st_uid + 1
        monkeypatch.setattr(os, 'geteuid', lambda: other_uid)
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        with pytest.raises(PermissionError, match='not owned by the current user'):
            await WorkspaceOverflowStore().write(workspace, 'run/call.0', b'secret')
        assert list((tmp_path / '.pydantic-ai-harness' / 'tool-output').iterdir()) == []

    async def test_the_file_exists_owner_only_before_its_bytes_are_written(self, tmp_path: Path):
        seen: list[int] = []

        class _Recording(LocalWorkspaceBackend):
            async def write_bytes(self, path: str, data: bytes) -> None:
                if not path.endswith('.gitignore'):
                    seen.append((await anyio.to_thread.run_sync(Path(path).stat)).st_mode & 0o777)
                await super().write_bytes(path, data)

        await WorkspaceOverflowStore().write(Workspace(_Recording(tmp_path)), 'run/call.0', b'secret')
        assert seen == [0o600]

    @pytest.mark.parametrize('mask', [0o000, 0o022, 0o027, 0o077])
    async def test_modes_do_not_depend_on_the_umask(self, tmp_path: Path, mask: int):
        os.umask(mask)
        handle = await WorkspaceOverflowStore().write(Workspace(LocalWorkspaceBackend(tmp_path)), 'run/call.0', b'x')
        assert oct((tmp_path / '.pydantic-ai-harness').stat().st_mode & 0o777) == '0o700'
        assert oct(Path(handle).stat().st_mode & 0o777) == '0o600'

    async def test_a_failing_mode_step_stores_nothing_and_takes_the_fallback(self, tmp_path: Path):
        limits = ToolOutputLimits(bands=[Band(over=100, action=Spill(then=Truncate(max_chars=150)))])
        agent = Agent(FunctionModel(_call_big_tool), capabilities=[limits, LocalWorkspace(tmp_path)])

        @agent.tool_plain
        def big_tool() -> str:
            return 'x' * 1_000

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, 'open', _refuse_files(os.open))
            result = await agent.run('go')

        [part] = _returns(result.all_messages(), 'big_tool')
        assert isinstance(part.content, str) and 'truncated' in part.content
        assert [p for p in (tmp_path / '.pydantic-ai-harness' / 'tool-output').rglob('*') if p.is_file()] == []

    async def test_reading_from_a_directory_another_user_owns_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        store = WorkspaceOverflowStore()
        handle = await store.write(workspace, 'run/call.0', b'secret')
        other_uid = tmp_path.stat().st_uid + 1
        monkeypatch.setattr(os, 'geteuid', lambda: other_uid)
        with pytest.raises(PermissionError, match='not owned by the current user'):
            await store.read(workspace, handle)

    async def test_a_file_swapped_for_a_symlink_after_the_write_is_never_changed(self, tmp_path: Path):
        outside = tmp_path / 'outside'
        outside.write_bytes(b'unrelated')
        (tmp_path / 'work').mkdir()

        def _replace_with_link(path: Path) -> None:
            path.unlink()
            path.symlink_to(outside)

        class _Swapping(LocalWorkspaceBackend):
            async def write_bytes(self, path: str, data: bytes) -> None:
                await super().write_bytes(path, data)
                if not path.endswith('.gitignore'):
                    await anyio.to_thread.run_sync(_replace_with_link, Path(path))

        await WorkspaceOverflowStore().write(Workspace(_Swapping(tmp_path / 'work')), 'run/call.0', b'data')
        assert oct(outside.stat().st_mode & 0o777) == '0o644'

    async def test_an_existing_file_keeps_its_mode_and_the_directory_is_tightened(self, tmp_path: Path):
        directory = tmp_path / '.pydantic-ai-harness' / 'tool-output' / 'run'
        directory.mkdir(parents=True)
        (tmp_path / '.pydantic-ai-harness').chmod(0o755)
        old = directory / 'call.0'
        old.write_bytes(b'old')
        old.chmod(0o644)
        store = WorkspaceOverflowStore()
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        await store.write(workspace, 'run/call.0', b'rewritten')
        new = Path(await store.write(workspace, 'run/call.1', b'new'))
        assert old.read_bytes() == b'rewritten'
        assert oct(old.stat().st_mode & 0o777) == '0o644'
        assert oct(new.stat().st_mode & 0o777) == '0o600'
        assert oct((tmp_path / '.pydantic-ai-harness').stat().st_mode & 0o777) == '0o700'

    async def test_a_sandboxed_workspace_over_local_keeps_modes_and_an_existing_files_mode(self, tmp_path: Path):
        require_bwrap()
        workspace = BubblewrapWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)))
        store = WorkspaceOverflowStore()
        handle = await store.write(workspace, 'run/call.0', b'one')
        assert oct((tmp_path / '.pydantic-ai-harness').stat().st_mode & 0o777) == '0o700'
        assert oct(Path(handle).stat().st_mode & 0o777) == '0o600'
        Path(handle).chmod(0o644)
        await store.write(workspace, 'run/call.0', b'two')
        assert Path(handle).read_bytes() == b'two'
        assert oct(Path(handle).stat().st_mode & 0o777) == '0o644'

    async def test_a_symlink_at_the_target_is_refused_and_nothing_is_created(self, tmp_path: Path):
        outside = tmp_path / 'outside'
        outside.write_bytes(b'unrelated')
        (tmp_path / 'work').mkdir()
        workspace = Workspace(LocalWorkspaceBackend(tmp_path / 'work'))
        store = WorkspaceOverflowStore()
        await store.write(workspace, 'run/first', b'x')
        link = tmp_path / 'work' / '.pydantic-ai-harness' / 'tool-output' / 'run' / 'call.0'
        link.symlink_to(outside)
        with pytest.raises(PermissionError):
            await store.write(workspace, 'run/call.0', b'data')
        assert outside.read_bytes() == b'unrelated'
        assert oct(outside.stat().st_mode & 0o777) == '0o644'

    async def test_a_symlinked_subdirectory_fails_before_the_write(self, tmp_path: Path):
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        store = WorkspaceOverflowStore()
        await store.write(workspace, 'other/first', b'x')
        directory = tmp_path / '.pydantic-ai-harness' / 'tool-output'
        (directory / 'run').symlink_to(directory / 'other')
        with pytest.raises(OSError) as error:
            await store.write(workspace, 'run/call.0', b'data')
        assert error.value.errno in (errno.ENOTDIR, errno.ELOOP)
        assert sorted(path.name for path in (directory / 'other').iterdir()) == ['first']

    async def test_a_symlinked_metadata_directory_is_refused(self, tmp_path: Path):
        (tmp_path / 'work').mkdir()
        target = tmp_path / 'target'
        target.mkdir()
        (tmp_path / 'work' / '.pydantic-ai-harness').symlink_to(target)
        with pytest.raises(WorkspaceError):
            await WorkspaceOverflowStore().write(Workspace(LocalWorkspaceBackend(tmp_path / 'work')), 'run/c', b'x')
        assert oct(target.stat().st_mode & 0o777) == '0o755'
        assert list(target.iterdir()) == []

    async def test_refused_directory_takes_the_spill_fallback(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        other_uid = tmp_path.stat().st_uid + 1
        monkeypatch.setattr(os, 'geteuid', lambda: other_uid)
        limits = ToolOutputLimits(bands=[Band(over=100, action=Spill(then=Truncate(max_chars=150)))])
        agent = Agent(FunctionModel(_call_big_tool), capabilities=[limits, LocalWorkspace(tmp_path)])

        @agent.tool_plain
        def big_tool() -> str:
            return 'x' * 1_000

        result = await agent.run('go')

        [part] = _returns(result.all_messages(), 'big_tool')
        assert isinstance(part.content, str) and 'truncated' in part.content
        assert list((tmp_path / '.pydantic-ai-harness' / 'tool-output').iterdir()) == []

    async def test_other_backends_keep_their_modes(self, tmp_path: Path):
        handle = await WorkspaceOverflowStore().write(Workspace(_FilesystemOnly(tmp_path)), 'run/call.0', b'data')
        assert oct((tmp_path / '.pydantic-ai-harness').stat().st_mode & 0o777) == '0o755'
        assert oct(Path(handle).stat().st_mode & 0o777) == '0o644'


def _refuse_files(real_open: Callable[..., int]) -> Callable[..., int]:
    def _open(path: str | os.PathLike[str], flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        if flags & os.O_CREAT and flags & os.O_EXCL:
            raise OSError(errno.EROFS, 'Read-only file system')
        return real_open(path, flags, mode, dir_fd=dir_fd)

    return _open


class _InMemoryWindowsBackend:
    """Minimal `'windows'` workspace backend so Windows path logic runs on every CI platform."""

    workspace_platform: Literal['posix', 'windows'] = 'windows'

    def __init__(self, root: str = 'C:\\Work\\repo') -> None:
        self._root = root
        self.files: dict[str, bytes] = {}
        self.symlinks: dict[str, str] = {}

    @property
    def ref(self) -> WorkspaceRef:
        return WorkspaceRef(provider='windows', id=self._root)

    def _key(self, path: str) -> str:
        return ntpath.normcase(ntpath.normpath(path))

    async def working_dir(self) -> str:
        return self._root

    async def realpath(self, path: str) -> str:
        key = self._key(path)
        if key in self.symlinks:
            return self.symlinks[key]
        return ntpath.normpath(path)

    async def make_dir(self, path: str) -> None:
        return None

    async def exists(self, path: str) -> bool:
        return self._key(path) in self.files

    async def read_bytes(self, path: str) -> bytes:
        key = self._key(path)
        if key not in self.files:
            raise FileNotFoundError(path)
        return self.files[key]

    async def write_bytes(self, path: str, data: bytes) -> None:
        self.files[self._key(path)] = data

    async def stat(self, path: str) -> FileEntry:
        key = self._key(path)
        if key in self.files:
            return FileEntry(
                name=ntpath.basename(path), path=ntpath.normpath(path), is_dir=False, size=len(self.files[key])
            )
        raise FileNotFoundError(path)  # pragma: no cover

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        raise NotImplementedError  # pragma: no cover

    async def remove(self, path: str) -> None:
        raise NotImplementedError  # pragma: no cover


class TestWindowsWorkspaceOverflowStore:
    async def test_windows_paths_write_read_and_case_insensitivity(self) -> None:
        backend = _InMemoryWindowsBackend('C:\\Users\\Dev\\Project')
        workspace = Workspace(backend)
        store = WorkspaceOverflowStore()

        handle = await store.write(workspace, '0b3dd8a9/call_1.0', b'payload')
        expected = 'C:\\Users\\Dev\\Project\\.pydantic-ai-harness\\tool-output\\0b3dd8a9\\call_1.0'
        assert handle == expected
        assert await store.read(workspace, handle) == b'payload'
        assert await store.read(workspace, '0b3dd8a9/call_1.0') == b'payload'
        assert await store.read(workspace, '0b3dd8a9\\call_1.0') == b'payload'
        assert (
            await store.read(workspace, 'c:/users/dev/project/.pydantic-ai-harness/tool-output/0b3dd8a9/call_1.0')
            == b'payload'
        )
        with pytest.raises(FileNotFoundError):
            await store.read(workspace, '0b3dd8a9/missing.0')

    @pytest.mark.parametrize(
        'handle',
        [
            '../secret.txt',
            '..\\secret.txt',
            'C:\\Users\\Dev\\secret.txt',
            'D:\\other\\file.txt',
            '/etc/passwd',
            '\\\\server\\share\\file.txt',
            '.',
        ],
    )
    async def test_windows_paths_outside_store_directory_are_refused(self, handle: str) -> None:
        workspace = Workspace(_InMemoryWindowsBackend('C:\\Users\\Dev\\Project'))
        with pytest.raises(PermissionError, match='outside the store directory'):
            await WorkspaceOverflowStore().read(workspace, handle)

    async def test_windows_reparse_point_escaping_store_directory_is_refused(self) -> None:
        backend = _InMemoryWindowsBackend('C:\\Users\\Dev\\Project')
        leak = 'C:\\Users\\Dev\\Project\\.pydantic-ai-harness\\tool-output\\leak'
        backend.symlinks[ntpath.normcase(leak)] = 'C:\\Users\\Dev\\secret.txt'
        workspace = Workspace(backend)
        with pytest.raises(PermissionError, match='outside the store directory'):
            await WorkspaceOverflowStore().read(workspace, 'leak')

    async def test_windows_workspace_read_file_reads_spill_without_respilling(self) -> None:
        backend = _InMemoryWindowsBackend('C:\\Users\\Dev\\Project')
        payload = '\n'.join(f'line {i}' for i in range(500))

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if read := _returns(messages, 'read_file'):
                return ModelResponse(parts=[TextPart(str(read[0].content))])
            if spilled := _returns(messages, 'big_tool'):
                assert spilled[0].metadata is not None
                handle = spilled[0].metadata['overflow_handle']
                return ModelResponse(parts=[ToolCallPart('read_file', {'path': handle})])
            return ModelResponse(parts=[ToolCallPart('big_tool', {})])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[ToolOutputLimits(bands=[Band(over=100, action=Spill())]), FileSystem()],
        )

        @agent.tool_plain
        def big_tool() -> str:
            return payload

        result = await agent.run('go', workspace=Workspace(backend))

        [spilled] = _returns(result.all_messages(), 'big_tool')
        assert spilled.metadata is not None
        handle = spilled.metadata['overflow_handle']
        assert handle.startswith('C:\\Users\\Dev\\Project\\.pydantic-ai-harness\\tool-output\\')
        assert 'line 100' in result.output
        assert 'Tool output too large' not in result.output
