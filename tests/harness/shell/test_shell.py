"""Tests for the Shell capability and ShellToolset."""

from __future__ import annotations

import errno
import json
import os
import posixpath
import re
import shlex
import shutil
import signal
import subprocess
import sys
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal, NoReturn
from unittest.mock import patch

import anyio
import anyio.to_thread
import pytest
import sniffio
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, DynamicCapability, LocalWorkspace
from pydantic_ai.exceptions import ModelRetry, ToolFailed, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunDurability
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness import BackgroundTools
from pydantic_ai_harness._workspace import READ_ONLY_FAILURE
from pydantic_ai_harness.background_tools import BackgroundToolResultPart
from pydantic_ai_harness.code_mode import CodeMode
from pydantic_ai_harness.shell import LLM_API_KEY_ENV_PATTERNS, Shell
from pydantic_ai_harness.shell._jobs import Job, JobClaimedError
from pydantic_ai_harness.shell._policy import is_interactive_command
from pydantic_ai_harness.shell._toolset import ShellToolset
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN

from .._tool_calls import call_tool, scripted_model
from ._context import bounded_until, parse_command_id as _parse_command_id


def _env_toolset(
    shell_dir: Path,
    *,
    env: Mapping[str, str] | None = None,
    denied_env_patterns: Sequence[str] = (),
) -> ShellToolset[None]:
    """Build a ShellToolset wired for env-control tests, with safe defaults."""
    return ShellToolset(
        allowed_commands=[],
        denied_commands=[],
        denied_operators=[],
        default_timeout=10.0,
        max_output_chars=50_000,
        persist_cwd=False,
        allow_interactive=False,
        env=env,
        denied_env_patterns=denied_env_patterns,
    )


def _shell_toolset(
    shell_dir: Path,
    *,
    max_output_chars: int = 50_000,
    default_timeout: float = 10.0,
) -> ShellToolset[None]:
    return ShellToolset(
        allowed_commands=[],
        denied_commands=[],
        denied_operators=[],
        default_timeout=default_timeout,
        max_output_chars=max_output_chars,
        persist_cwd=False,
        allow_interactive=False,
    )


async def test_start_command_declares_that_it_starts_a_background_command(tmp_path: Path) -> None:
    """`RequireVerification` reads this key, and `BackgroundTools` reads `background`, which must stay unset."""
    toolset = ShellToolset(
        allowed_commands=[],
        denied_commands=[],
        denied_operators=[],
        default_timeout=10,
        max_output_chars=50_000,
        persist_cwd=False,
        allow_interactive=False,
        tools=['start_command'],
    )
    tools = await toolset.get_tools(_ctx(tmp_path))
    metadata = tools['start_command'].tool_def.metadata
    assert metadata is not None
    assert metadata['starts_background_command'] is True and 'background' not in metadata


async def test_command_tools_declare_temporal_budget(tmp_path: Path) -> None:
    toolset = _shell_toolset(tmp_path)
    persistent = ShellToolset(
        allowed_commands=[],
        denied_commands=[],
        denied_operators=[],
        default_timeout=10,
        max_output_chars=50_000,
        persist_cwd=False,
        allow_interactive=False,
        tools=['shell'],
    )
    for name, owner in (('run_command', toolset), ('shell', persistent)):
        tools = await owner.get_tools(_ctx(tmp_path))
        metadata = tools[name].tool_def.metadata
        assert metadata is not None
        assert metadata['temporal'] == {'start_to_close_timeout': timedelta(seconds=300)}


def _raise_oserror(code: int, message: str) -> Callable[..., Awaitable[NoReturn]]:
    """Build a stand-in for `anyio.open_process` that fails with a given errno."""

    async def fail(*args: object, **kwargs: object) -> NoReturn:
        raise OSError(code, message)

    return fail


def _read_env_var(name: str) -> str:
    """Shell command that prints an env var's value, or ABSENT if unset."""
    return f'{sys.executable} -c "import os; print(os.environ.get({name!r}, \'ABSENT\'))"'


def _run_context(workspace: Workspace) -> RunContext[None]:
    """Minimal `RunContext` for invoking toolset methods directly in tests."""
    return RunContext[None](
        deps=None, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=0, workspace=workspace
    )


def _ctx(working_dir: Path) -> RunContext[None]:
    """A run context whose workspace is this machine, with commands starting in `working_dir`."""
    return _run_context(Workspace(LocalWorkspaceBackend(working_dir)))


async def _call_shell_tool(toolset: ShellToolset[None], working_dir: Path, name: str, **tool_args: Any) -> str:
    ctx = _ctx(working_dir)
    tools = await toolset.get_tools(ctx)
    result = await toolset.call_tool(name, tool_args, ctx, tools[name])
    if isinstance(result, ToolReturn):
        # A cap below the truncation marker's length leaves a bare tail, which comes back marked `truncated`.
        assert result.metadata == {'truncated': True}
        result = result.return_value
    assert isinstance(result, str)
    return result


async def _check_until(ts: ShellToolset[None], working_dir: Path, command_id: str, expected: str) -> str:
    """Poll `check_command` until its result contains `expected`, rather than sleeping a fixed time."""
    with anyio.fail_after(10):
        while expected not in (result := await ts.check_command(_ctx(working_dir), command_id)):
            await anyio.sleep(0.01)
    return result


async def _job(ts: ShellToolset[None], ctx: RunContext[None], command_id: str) -> Job:
    job = await ts._job(ctx, command_id)  # pyright: ignore[reportPrivateUsage]
    assert job is not None
    return job


class TestIsInteractiveCommand:
    def test_vi(self) -> None:
        assert is_interactive_command('vi file.txt') is True

    def test_vim(self) -> None:
        assert is_interactive_command('vim file.txt') is True

    def test_nano(self) -> None:
        assert is_interactive_command('nano file.txt') is True

    def test_less(self) -> None:
        assert is_interactive_command('less file.txt') is True

    def test_top(self) -> None:
        assert is_interactive_command('top') is True

    def test_sudo(self) -> None:
        assert is_interactive_command('sudo rm -rf /') is True

    def test_ssh(self) -> None:
        assert is_interactive_command('ssh host') is True

    def test_regular_command(self) -> None:
        assert is_interactive_command('ls -la') is False

    def test_echo(self) -> None:
        assert is_interactive_command('echo hello') is False

    def test_grep(self) -> None:
        assert is_interactive_command('grep pattern file') is False

    def test_emacs(self) -> None:
        assert is_interactive_command('emacs file.txt') is True

    def test_man(self) -> None:
        assert is_interactive_command('man ls') is True

    def test_htop(self) -> None:
        assert is_interactive_command('htop') is True

    def test_telnet(self) -> None:
        assert is_interactive_command('telnet localhost 80') is True

    def test_ftp(self) -> None:
        assert is_interactive_command('ftp host') is True

    def test_passwd(self) -> None:
        assert is_interactive_command('passwd') is True

    def test_more(self) -> None:
        assert is_interactive_command('more file.txt') is True

    def test_not_prefix_match(self) -> None:
        assert is_interactive_command('view file.txt') is False
        assert is_interactive_command('vishnu') is False

    def test_leading_spaces(self) -> None:
        assert is_interactive_command('  vi file.txt') is True
        assert is_interactive_command('  sudo rm') is True


@pytest.fixture
def shell_dir(tmp_path: Path) -> Path:
    (tmp_path / 'test.txt').write_text('hello\n')
    (tmp_path / 'subdir').mkdir()
    (tmp_path / 'subdir' / 'nested.txt').write_text('nested\n')
    return tmp_path


@pytest.fixture
def toolset(shell_dir: Path) -> ShellToolset[None]:
    return ShellToolset(
        allowed_commands=[],
        denied_commands=['rm', 'rmdir'],
        denied_operators=[],
        default_timeout=10.0,
        max_output_chars=50_000,
        persist_cwd=False,
        allow_interactive=False,
    )


@pytest.fixture
def persist_toolset(shell_dir: Path) -> ShellToolset[None]:
    return ShellToolset(
        allowed_commands=[],
        denied_commands=[],
        denied_operators=[],
        default_timeout=10.0,
        max_output_chars=50_000,
        persist_cwd=True,
        allow_interactive=False,
    )


class TestCommandValidation:
    async def test_denied_command_blocked(self, toolset: ShellToolset[None]) -> None:
        with pytest.raises(PermissionError, match="'rm' is denied"):
            toolset._check_command('rm -rf /')  # pyright: ignore[reportPrivateUsage]

    async def test_allowed_command_permitted(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=['echo', 'cat'],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        ts._check_command('echo hello')  # pyright: ignore[reportPrivateUsage]
        ts._check_command('cat file.txt')  # pyright: ignore[reportPrivateUsage]

    async def test_allowed_blocks_non_matching(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=['echo'],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        with pytest.raises(PermissionError, match='not in the allowed list'):
            ts._check_command('cat file.txt')  # pyright: ignore[reportPrivateUsage]

    async def test_both_allow_and_deny_raises(self, shell_dir: Path) -> None:
        with pytest.raises(ValueError, match='Specify allowed_commands or denied_commands'):
            ShellToolset(
                allowed_commands=['echo'],
                denied_commands=['rm'],
                denied_operators=[],
                default_timeout=10.0,
                max_output_chars=50_000,
                persist_cwd=False,
                allow_interactive=False,
            )

    async def test_interactive_blocked_by_default(self, toolset: ShellToolset[None]) -> None:
        with pytest.raises(PermissionError, match='Interactive commands'):
            toolset._check_command('vim file.txt')  # pyright: ignore[reportPrivateUsage]

    async def test_interactive_allowed_when_enabled(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=True,
        )
        ts._check_command('vim file.txt')  # pyright: ignore[reportPrivateUsage]

    async def test_denied_operator_blocked(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=['>', '>>'],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        with pytest.raises(PermissionError, match="'>' is not allowed"):
            ts._check_command('echo hello > file.txt')  # pyright: ignore[reportPrivateUsage]

    async def test_denied_operator_passes_when_not_present(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=['>', '>>'],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        ts._check_command('echo hello')  # pyright: ignore[reportPrivateUsage]

    async def test_unparseable_command_allowed(self, toolset: ShellToolset[None]) -> None:
        toolset._check_command("echo 'unterminated")  # pyright: ignore[reportPrivateUsage]

    async def test_empty_command_allowed(self, toolset: ShellToolset[None]) -> None:
        toolset._check_command('')  # pyright: ignore[reportPrivateUsage]

    async def test_denied_operator_substring_match(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=['>>'],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        with pytest.raises(PermissionError, match="'>>' is not allowed"):
            ts._check_command('echo hello >> file.txt')  # pyright: ignore[reportPrivateUsage]

    async def test_shlex_error_returns_early(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=['rm'],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        ts._check_command("echo 'unterminated")  # pyright: ignore[reportPrivateUsage]

    async def test_empty_tokens(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=['echo'],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        ts._check_command('')  # pyright: ignore[reportPrivateUsage]

    def test_first_denied_operator_match(self, toolset: ShellToolset[None]) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=['|', '>'],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        assert ts._first_denied_operator('echo hi | cat') == '|'  # pyright: ignore[reportPrivateUsage]

    def test_first_denied_operator_no_match(self, toolset: ShellToolset[None]) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=['|', '>'],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        assert ts._first_denied_operator('echo hello') is None  # pyright: ignore[reportPrivateUsage]

    def test_empty_denied_operator_does_not_mask_others(self) -> None:
        ts = Shell[None](denied_operators=['', ';']).get_toolset()
        with pytest.raises(PermissionError, match="';' is not allowed"):
            ts._check_command('echo a; echo b')  # pyright: ignore[reportPrivateUsage]
        ts._check_command('echo a')  # pyright: ignore[reportPrivateUsage]

    def test_only_empty_denied_operators_deny_nothing(self) -> None:
        ts = Shell[None](denied_operators=['', '']).get_toolset()
        assert ts._first_denied_operator('echo a; echo b > out') is None  # pyright: ignore[reportPrivateUsage]
        ts._check_command('echo a; echo b > out')  # pyright: ignore[reportPrivateUsage]

    def test_first_denied_operator_empty_list(self, toolset: ShellToolset[None]) -> None:
        assert toolset._first_denied_operator('echo hi | cat') is None  # pyright: ignore[reportPrivateUsage]


class TestCwdCapture:
    """The persistent-cwd mechanism saves the final directory out-of-band to a private file inside the
    workspace, so command output can never spoof the tracked directory."""

    async def test_command_removing_its_own_directory_keeps_cwd(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        # The command ends in a directory it removed, so the wrapper drops it and keeps the saved one.
        ctx = _ctx(shell_dir)
        await persist_toolset.run_command(ctx, 'cd subdir')
        result = await persist_toolset.run_command(ctx, 'mkdir gone && cd gone && rmdir "$PWD"')
        assert '[exit code' not in result
        assert await persist_toolset.run_command(ctx, 'echo "$PWD"') == f'[stdout]\n{shell_dir / "subdir"}\n'

    async def test_start_command_starts_in_the_saved_directory(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        # `run_command` saves the directory in the shell and `start_command` reads it back in Python.
        ctx = _ctx(shell_dir)
        await persist_toolset.run_command(ctx, 'cd subdir')
        command_id = _parse_command_id(await persist_toolset.start_command(ctx, 'pwd'))
        saved = str(shell_dir / 'subdir')
        assert saved in await _check_until(persist_toolset, shell_dir, command_id, saved)

    async def test_start_command_without_a_saved_directory(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        # Before any `cd` there's nothing saved; once this run saved one, a missing file means it was lost.
        ctx = _ctx(shell_dir)
        ctx.run_id = 'start-without-state-run'
        command_id = _parse_command_id(await persist_toolset.start_command(ctx, 'pwd'))
        assert str(shell_dir) in await _check_until(persist_toolset, shell_dir, command_id, str(shell_dir))
        await persist_toolset.run_command(ctx, 'cd subdir')
        for state_file in (shell_dir / '.pydantic-ai-harness/shell/run-state').iterdir():
            state_file.unlink()
        with pytest.raises(ModelRetry, match='saved working directory was lost'):
            await persist_toolset.start_command(ctx, 'pwd')

    @pytest.mark.skipif(os.geteuid() == 0, reason='root ignores directory permissions')
    async def test_a_cd_that_could_not_be_saved_is_not_reported_lost(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        # If the wrapper can't write the state file, the run still succeeds, and the next background command
        # starts in the workspace directory, as before any `cd`, instead of raising that a saved directory was lost.
        ctx = _ctx(shell_dir)
        ctx.run_id = 'unwritable-state-run'
        state_dir = shell_dir / '.pydantic-ai-harness/shell/run-state'
        state_dir.mkdir(parents=True)
        state_dir.chmod(0o500)
        try:
            await persist_toolset.run_command(ctx, 'cd subdir')
            command_id = _parse_command_id(await persist_toolset.start_command(ctx, 'pwd'))
        finally:
            state_dir.chmod(0o700)
        assert str(shell_dir) in await _check_until(persist_toolset, shell_dir, command_id, str(shell_dir))

    async def test_output_cannot_spoof_cwd(self, persist_toolset: ShellToolset[None], shell_dir: Path) -> None:
        # The wrapper's own reports carry a random per-call marker, so output shaped like one is just output.
        ctx = _ctx(shell_dir)
        await persist_toolset.run_command(ctx, 'cd subdir')
        spoof = f'printf %s __harness_cwd_{"0" * 32}_removed; exit 1'
        assert await persist_toolset.run_command(ctx, spoof) == snapshot(
            '[stdout]\n__harness_cwd_00000000000000000000000000000000_removed\n[exit code: 1]'
        )
        assert await persist_toolset.run_command(ctx, 'echo /; pwd') == f'[stdout]\n/\n{shell_dir / "subdir"}\n'
        assert await persist_toolset.run_command(ctx, 'pwd') == f'[stdout]\n{shell_dir / "subdir"}\n'

    async def test_command_that_exits_early_keeps_cwd(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        # `exit` skips the save; the next command starts where this one did.
        ctx = _ctx(shell_dir)
        result = await persist_toolset.run_command(ctx, 'cd subdir && exit 0')
        assert result == '(no output)'
        assert await persist_toolset.run_command(ctx, 'pwd') == f'[stdout]\n{shell_dir}\n'

    async def test_only_the_saved_directory_is_left(self, persist_toolset: ShellToolset[None], shell_dir: Path) -> None:
        # The wrapper writes a temporary file and renames it over the saved one, leaving nothing else behind.
        ctx = _ctx(shell_dir)
        await persist_toolset.run_command(ctx, 'cd subdir')
        await persist_toolset.run_command(ctx, 'true')
        state_dir = shell_dir / '.pydantic-ai-harness/shell/run-state'
        assert [path.read_text() for path in state_dir.iterdir()] == [str(shell_dir / 'subdir')]

    async def test_command_removing_the_state_folder_keeps_its_directory(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        # `git clean -fdx` removes the gitignored `.pydantic-ai-harness`; the directory is still saved.
        ctx = _ctx(shell_dir)
        assert await persist_toolset.run_command(ctx, 'rm -rf .pydantic-ai-harness && cd subdir') == '(no output)'
        assert await persist_toolset.run_command(ctx, 'echo "$PWD"') == f'[stdout]\n{shell_dir / "subdir"}\n'

    async def test_command_staying_put_and_removing_the_state_folder_keeps_its_directory(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        # The same `git clean -fdx`, run from the saved directory without a `cd`: that directory is saved again.
        ctx = _ctx(shell_dir)
        await persist_toolset.run_command(ctx, 'cd subdir')
        assert await persist_toolset.run_command(ctx, 'rm -rf ../.pydantic-ai-harness') == '(no output)'
        assert await persist_toolset.run_command(ctx, 'echo "$PWD"') == f'[stdout]\n{shell_dir / "subdir"}\n'
        state_dir = shell_dir / '.pydantic-ai-harness/shell/run-state'
        assert [path.read_text() for path in state_dir.iterdir()] == [str(shell_dir / 'subdir')]


class TestForRunIsolation:
    """B3: `get_toolset` builds one shared instance at agent construction, so
    `for_run` must hand each run a fresh copy -- otherwise concurrent runs share
    which run last saved a directory and mistake each other's saves."""

    async def test_for_run_returns_fresh_instance(self, persist_toolset: ShellToolset[None], tmp_path: Path) -> None:
        run1 = await persist_toolset.for_run(_ctx(tmp_path))
        run2 = await persist_toolset.for_run(_ctx(tmp_path))
        assert run1 is not persist_toolset
        assert run2 is not run1

    async def test_without_persist_cwd_every_run_shares_the_toolset(self, shell_dir: Path) -> None:
        # No per-run state, so durable execution keeps the toolset it registered.
        shell = Shell[None](id='build_shell')
        toolset = shell.get_toolset()
        assert toolset is shell.get_toolset()
        assert toolset.id == 'build_shell'
        assert await toolset.for_run(_ctx(shell_dir)) is toolset

    async def test_removed_tracked_cwd_resets_before_next_command(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        await persist_toolset.run_command(_ctx(shell_dir), 'cd subdir')
        (shell_dir / 'subdir').rename(shell_dir / 'moved-subdir')
        with pytest.raises(ModelRetry, match='previous directory was removed'):
            await persist_toolset.run_command(_ctx(shell_dir), 'pwd')
        result = await persist_toolset.run_command(_ctx(shell_dir), 'pwd')
        assert str(shell_dir) in result

    async def test_persist_cwd_isolated_across_runs(self, persist_toolset: ShellToolset[None], shell_dir: Path) -> None:
        run1 = await persist_toolset.for_run(_ctx(shell_dir))
        assert isinstance(run1, ShellToolset)
        ctx = _ctx(shell_dir)
        await run1.run_command(ctx, 'cd subdir')
        assert await run1.run_command(ctx, 'pwd') == f'[stdout]\n{shell_dir / "subdir"}\n'
        # A second run must start back at the configured root, not inherit run1's cd.
        run2 = await persist_toolset.for_run(ctx)
        assert isinstance(run2, ShellToolset)
        assert await run2.run_command(ctx, 'pwd') == f'[stdout]\n{shell_dir}\n'


class TestDurableJob:
    async def test_retry_of_same_tool_call_reuses_background_job(self, shell_dir: Path) -> None:
        toolset = _shell_toolset(shell_dir)
        ctx = _ctx(shell_dir)
        ctx.run_id = 'durable-run'
        ctx.tool_call_id = 'launch-1'
        command = 'echo one >> side-effects.txt'
        first = await toolset.start_command(ctx, command)
        second = await toolset.start_command(ctx, command)
        assert first == second
        command_id = first.split('ID: ')[-1]
        with anyio.fail_after(5):
            while 'finished' not in await toolset.check_command(ctx, command_id):
                await anyio.sleep(0.05)  # pragma: lax no cover
        assert (shell_dir / 'side-effects.txt').read_text().splitlines() == ['one']

    async def test_retry_of_a_launch_without_a_handle_is_not_launched_again(
        self, shell_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr('pydantic_ai_harness.shell._jobs._CLAIM_READS', 1)
        toolset = _shell_toolset(shell_dir)
        ctx = _ctx(shell_dir)
        ctx.run_id = 'durable-run'
        ctx.tool_call_id = 'launch-1'
        command = 'echo one >> side-effects.txt'
        job = await _job(toolset, ctx, _parse_command_id(await toolset.start_command(ctx, command)))
        with anyio.fail_after(10):
            while (await job.status())[0]:
                await anyio.sleep(0.01)  # pragma: lax no cover
        # A claimed job directory without a handle is a launch still in flight, or one that ended before recording it.
        (Path(job.directory) / 'handle').unlink()
        # Not a `ModelRetry`: the model can't make the same call again, and a new call would launch it again.
        with pytest.raises(JobClaimedError, match='is claimed by an earlier launch of this tool call that recorded no'):
            await toolset.start_command(ctx, command)
        assert (shell_dir / 'side-effects.txt').read_text().splitlines() == ['one']

    @pytest.mark.parametrize('recorded', [True, False], ids=['recorded', 'never-recorded'])
    async def test_a_claim_is_read_until_its_handle_is_recorded(
        self, shell_dir: Path, monkeypatch: pytest.MonkeyPatch, recorded: bool
    ) -> None:
        # A launch still in flight records its handle within moments, so the retry reads the claim a few times
        # before failing, and attaches once the handle is there.
        monkeypatch.setattr('pydantic_ai_harness.shell._jobs._CLAIM_READS', 3)
        toolset = _shell_toolset(shell_dir)
        ctx = _ctx(shell_dir)
        ctx.run_id = 'durable-run'
        ctx.tool_call_id = 'launch-1'
        command = 'echo one >> side-effects.txt'
        first = await toolset.start_command(ctx, command)
        job = await _job(toolset, ctx, _parse_command_id(first))
        handle = Path(job.directory) / 'handle'
        recorded_handle = handle.read_text()
        handle.unlink()

        backend = _HandleRecordedLate(shell_dir, recorded_handle if recorded else None)
        retry = _run_context(Workspace(backend))
        retry.run_id = 'durable-run'
        retry.tool_call_id = 'launch-1'
        if recorded:
            # The same job ID and PID: the retry attached rather than launching again.
            assert await toolset.start_command(retry, command) == first
        else:
            with pytest.raises(
                JobClaimedError, match='is claimed by an earlier launch of this tool call that recorded no'
            ):
                await toolset.start_command(retry, command)
            assert backend.handle_reads == 3

    async def test_launcher_the_shell_cannot_start_is_not_a_pending_launch(self, shell_dir: Path) -> None:
        """A shell exits 126 when it cannot start the launcher, as an SSH host's does for an argument over 128 KiB."""
        toolset = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(_LauncherNotStarted(shell_dir)))
        ctx.run_id = 'durable-run'
        ctx.tool_call_id = 'launch-1'
        with pytest.raises(
            ModelRetry, match=r'^Shell supervisor exited with 126: sh: 1: exec: sh: Argument list too long$'
        ):
            await toolset.start_command(ctx, 'echo one')


class _HandleRecordedLate(LocalWorkspaceBackend):
    """Counts reads of a job's `handle`, and records `handle` before the second, as a launch in flight does later."""

    def __init__(self, working_dir: Path, handle: str | None) -> None:
        super().__init__(working_dir)
        self.handle = handle
        self.handle_reads = 0

    async def read_bytes(self, path: str) -> bytes:
        # A retry that attaches reads the job's `handle` and nothing else.
        assert Path(path).name == 'handle', path
        self.handle_reads += 1
        if self.handle_reads == 2 and self.handle is not None:
            await super().write_bytes(path, self.handle.encode())
        return await super().read_bytes(path)


class _LauncherNotStarted(LocalWorkspaceBackend):
    """A backend whose shell cannot start the launcher, the one command the test runs."""

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        return CommandResult(exit_code=126, stdout='', stderr='sh: 1: exec: sh: Argument list too long\n')


class TestDurableCwd:
    async def test_run_cwd_rehydrates_from_workspace_without_leaking(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        first = _ctx(shell_dir)
        first.run_id = 'first'
        await persist_toolset.run_command(first, 'cd subdir')

        # A different toolset instance stands in for an activity on a new worker.
        other = await persist_toolset.for_run(_ctx(shell_dir))
        assert isinstance(other, ShellToolset)
        assert str(shell_dir / 'subdir') in await other.run_command(first, 'pwd')
        second = _ctx(shell_dir)
        second.run_id = 'second'
        assert str(shell_dir / 'subdir') not in await other.run_command(second, 'pwd')

    async def test_missing_state_after_cd_reports_reset(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        ctx = _ctx(shell_dir)
        ctx.run_id = 'lost-state-run'
        await persist_toolset.run_command(ctx, 'cd subdir')
        state_dir = shell_dir / '.pydantic-ai-harness/shell/run-state'
        for state_file in state_dir.iterdir():
            state_file.unlink()
        with pytest.raises(ModelRetry, match='saved working directory was lost'):
            await persist_toolset.run_command(ctx, 'pwd')

    async def test_removed_run_cwd_retries_and_clears_workspace_state(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        ctx = _ctx(shell_dir)
        ctx.run_id = 'removed-directory-run'
        await persist_toolset.run_command(ctx, 'cd subdir')
        (shell_dir / 'subdir').rename(shell_dir / 'moved-subdir')

        # A new worker reads the saved cwd rather than the original toolset's memory.
        fresh = await persist_toolset.for_run(ctx)
        assert isinstance(fresh, ShellToolset)
        with pytest.raises(ModelRetry, match=f'The previous directory was removed; now in {shell_dir}'):
            await fresh.run_command(ctx, 'pwd')
        assert str(shell_dir) in await fresh.run_command(ctx, 'pwd')

    async def test_saved_directory_is_checked_once_per_run(
        self, persist_toolset: ShellToolset[None], shell_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Once a save landed, the wrapper only replaces the state file, so later commands skip the extra round trip.
        checked: list[str] = []
        exists = Workspace.exists

        async def counting_exists(self: Workspace, path: str) -> bool:
            checked.append(path)
            return await exists(self, path)

        monkeypatch.setattr(Workspace, 'exists', counting_exists)
        ctx = _ctx(shell_dir)
        await persist_toolset.run_command(ctx, 'cd subdir')
        await persist_toolset.run_command(ctx, 'pwd')
        await persist_toolset.run_command(ctx, 'true')
        assert len([path for path in checked if '/shell/run-state/' in path]) == 1

    async def test_non_utf8_saved_directory_retries_start_command(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        # macOS refuses non-UTF-8 file names, so write the saved path a Linux `cd` would leave.
        ctx = _ctx(shell_dir)
        await persist_toolset.run_command(ctx, 'cd subdir')
        (state_file,) = (shell_dir / '.pydantic-ai-harness/shell/run-state').iterdir()
        state_file.write_bytes(bytes(shell_dir / 'subdir') + b'/\xff')
        with pytest.raises(ModelRetry, match=f'The previous directory was removed; now in {shell_dir}'):
            await persist_toolset.start_command(ctx, 'pwd')
        assert not state_file.exists()

    async def test_removed_cwd_retries_through_extra_output(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        ctx = _run_context(Workspace(_NoisyStreams(shell_dir)))
        await persist_toolset.run_command(ctx, 'cd subdir')
        (shell_dir / 'subdir').rename(shell_dir / 'moved-subdir')
        with pytest.raises(ModelRetry, match='The previous directory was removed'):
            await persist_toolset.run_command(ctx, 'pwd')

    async def test_clearing_the_run_cwd_outside_a_run_resets_the_directory(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        # Without a run ID the directory is saved under the toolset instance, and clearing removes it.
        ctx = _ctx(shell_dir)
        await persist_toolset.run_command(ctx, 'cd subdir')
        await persist_toolset.clear_run_cwd(ctx)
        assert await persist_toolset.run_command(ctx, 'pwd') == f'[stdout]\n{shell_dir.resolve()}\n'


class TestCancelledRunCwd:
    async def test_worker_interruption_retains_cwd_for_recovery(self, shell_dir: Path) -> None:
        shell = Shell(persist_cwd=True)
        # The capability state an agent run supplies, which `wrap_run` marks itself in.
        ctx = _ctx(shell_dir).with_capability_state()
        ctx.run_id = 'interrupted-run'
        toolset = shell.get_toolset()
        await toolset.run_command(ctx, 'cd subdir')

        async def interrupted() -> NoReturn:
            await anyio.sleep_forever()
            raise AssertionError('unreachable')  # pragma: no cover

        async def run() -> None:
            await shell.wrap_run(ctx, handler=interrupted)

        async with anyio.create_task_group() as tg:
            tg.start_soon(run)
            await anyio.sleep(0)
            tg.cancel_scope.cancel()
        fresh = await toolset.for_run(ctx)
        assert isinstance(fresh, ShellToolset)
        assert str(shell_dir / 'subdir') in await fresh.run_command(ctx, 'pwd')


class TestCompletedRunCwd:
    @pytest.mark.parametrize(
        ('deferred', 'recorded_before', 'left'),
        [
            pytest.param(True, False, 0, id='loaded-mid-run'),
            pytest.param(False, False, 0, id='always-on'),
            pytest.param(True, True, 1, id='loaded-mid-run-recorded-before-the-change'),
        ],
    )
    async def test_a_completed_run_removes_its_saved_directory(
        self, shell_dir: Path, monkeypatch: pytest.MonkeyPatch, deferred: bool, recorded_before: bool, left: int
    ) -> None:
        """A run that completes removes the directory it saved, also for a copy loaded mid-run (#18392).

        Such a copy gets no `wrap_run`, which removes it for an always-on one, so before this its file was left behind.
        A run a durable engine recorded before the change replays without the removal, as it ran then. Not a VCR test:
        the model is scripted, and it's about the workspace state the run leaves.
        """
        if recorded_before:

            async def _patched(self: RunDurability, patch_id: str) -> bool:
                return patch_id != 'pydantic_ai_harness:shell_clear_cwd_on_deactivate'

            monkeypatch.setattr(RunDurability, '_patched', _patched)
        state_dir = shell_dir / '.pydantic-ai-harness' / 'shell' / 'run-state'
        saved: list[int] = []
        load: list[tuple[str, dict[str, object]]] = [('load_capability', {'id': 'shell'})] if deferred else []
        agent = Agent(
            scripted_model([*load, ('run_command', {'command': 'cd subdir'}), ('count_saved', {})]),
            deps_type=type(None),
            capabilities=[Shell[None](id='shell', persist_cwd=True, defer_loading=deferred)],
        )

        @agent.tool_plain
        def count_saved() -> str:
            saved.append(len(list(state_dir.iterdir())))
            return 'counted'

        await agent.run('go', workspace=LocalWorkspaceBackend(shell_dir))
        assert saved == [1]
        assert len(list(state_dir.iterdir())) == left

    def test_persisting_the_directory_declares_its_replay_patch_for_the_run_to_ask_as_it_starts(self) -> None:
        """A durable engine asks a patch first at the same point of every run, so the declaration is pinned here.

        Not a VCR test: it checks a declared durable trait, which no model request exercises outside a durable engine.
        """
        assert Shell[None](persist_cwd=True).durable_traits().deferred_replay_patches == (
            'pydantic_ai_harness:shell_clear_cwd_on_deactivate',
        )
        assert Shell[None]().durable_traits().deferred_replay_patches == ()

    async def test_a_failed_run_keeps_the_saved_directory_of_a_copy_loaded_mid_run(self, shell_dir: Path) -> None:
        """As for an always-on copy, a worker taking over the run may still need it. Not a VCR test: scripted model."""
        agent = Agent(
            scripted_model(
                [('load_capability', {'id': 'shell'}), ('run_command', {'command': 'cd subdir'}), ('fail', {})]
            ),
            deps_type=type(None),
            capabilities=[Shell[None](id='shell', persist_cwd=True, defer_loading=True)],
        )

        @agent.tool_plain
        def fail() -> str:
            raise RuntimeError('the run fails')

        with pytest.raises(RuntimeError, match='the run fails'):
            await agent.run('go', workspace=LocalWorkspaceBackend(shell_dir))
        assert len(list((shell_dir / '.pydantic-ai-harness' / 'shell' / 'run-state').iterdir())) == 1

    async def test_a_copy_unloaded_and_loaded_again_carries_on_in_its_saved_directory(self, shell_dir: Path) -> None:
        """Unloading isn't the run ending, so the directory stays for a later load, which removes it at the run's end.

        Not a VCR test: scripted model.
        """
        state_dir = shell_dir / '.pydantic-ai-harness' / 'shell' / 'run-state'
        saved: list[int] = []
        agent = Agent(
            scripted_model(
                [
                    ('load_capability', {'id': 'shell'}),
                    ('run_command', {'command': 'cd subdir'}),
                    ('stop_using_the_shell', {}),
                    ('count_saved', {}),
                    ('load_capability', {'id': 'shell'}),
                    ('run_command', {'command': 'pwd'}),
                ]
            ),
            deps_type=type(None),
            capabilities=[Shell[None](id='shell', persist_cwd=True, defer_loading=True)],
        )

        @agent.tool
        def stop_using_the_shell(ctx: RunContext[None]) -> str:
            ctx.unload_capability('shell')
            return 'unloaded'

        @agent.tool_plain
        def count_saved() -> str:
            saved.append(len(list(state_dir.iterdir())))
            return 'counted'

        result = await agent.run('go', workspace=LocalWorkspaceBackend(shell_dir))
        assert saved == [1]
        assert f'[stdout]\n{(shell_dir / "subdir").resolve()}\n' in result.output
        assert 'saved working directory was lost' not in result.output
        assert list(state_dir.iterdir()) == []

    @pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
    async def test_a_copy_a_per_step_factory_drops_for_a_step_carries_on_in_its_saved_directory(
        self, shell_dir: Path
    ) -> None:
        """A step without it deactivates it, but the run isn't ending: the directory stays for the step returning it.

        Not a VCR test: scripted model.
        """
        state_dir = shell_dir / '.pydantic-ai-harness' / 'shell' / 'run-state'
        saved: list[int] = []
        shell = Shell[None](id='shell', persist_cwd=True, defer_loading=True)
        agent = Agent(
            scripted_model(
                [
                    ('load_capability', {'id': 'shell'}),
                    ('run_command', {'command': 'cd subdir'}),
                    ('count_saved', {}),
                    # Left out for a step, it's unloaded, so the model loads it again.
                    ('load_capability', {'id': 'shell'}),
                    ('run_command', {'command': 'pwd'}),
                ]
            ),
            deps_type=type(None),
            # The third request, where the model counts the saved directories, runs without the shell.
            capabilities=[DynamicCapability(lambda ctx: None if ctx.run_step == 3 else shell, per_run_step=True)],
        )

        @agent.tool_plain
        def count_saved() -> str:
            saved.append(len(list(state_dir.iterdir())))
            return 'counted'

        result = await agent.run('go', workspace=LocalWorkspaceBackend(shell_dir))
        assert saved == [1]
        assert f'[stdout]\n{(shell_dir / "subdir").resolve()}\n' in result.output
        assert 'saved working directory was lost' not in result.output
        assert list(state_dir.iterdir()) == []


class TestSameRunConcurrentCwd:
    async def test_last_completed_command_wins(self, persist_toolset: ShellToolset[None], shell_dir: Path) -> None:
        (shell_dir / 'other').mkdir()
        ctx = _ctx(shell_dir)
        ctx.run_id = 'parallel-run'
        # Both commands start at the root; the slower completion publishes its cwd last.
        results: list[str] = []
        b_finished = anyio.Event()

        async def run_a() -> None:
            results.append(
                await persist_toolset.run_command(
                    ctx, f'touch started-a; {bounded_until("[ -f release-a ]")}; cd subdir'
                )
            )

        async def run_b() -> None:
            results.append(
                await persist_toolset.run_command(
                    ctx, f'touch started-b; {bounded_until("[ -f started-a ]")}; cd other'
                )
            )
            b_finished.set()

        async with anyio.create_task_group() as tg:
            tg.start_soon(run_a)
            tg.start_soon(run_b)
            with anyio.fail_after(60):
                await b_finished.wait()
            (shell_dir / 'release-a').touch()
        assert len(results) == 2 and all('[exit code:' not in result for result in results)
        assert str(shell_dir / 'subdir') in await persist_toolset.run_command(ctx, 'pwd')


class TestPersistCwdHardening:
    """B4: regression tests for the old stdout-sentinel footguns -- a command's
    output spoofing the cwd, and `;` silently disabling tracking."""

    async def test_cd_persists_even_with_semicolon(self, persist_toolset: ShellToolset[None], tmp_path: Path) -> None:
        # The old mechanism skipped tracking whenever ';' appeared, silently
        # dropping a real `cd`. The out-of-band capture records it regardless.
        await persist_toolset.run_command(_ctx(tmp_path), 'cd subdir ; true')
        result = await persist_toolset.run_command(_ctx(tmp_path), 'pwd')
        assert 'subdir' in result


class TestSpawnFailures:
    """Failures raised by the spawn itself, which reached past `_recoverable`
    when it only caught `PermissionError` and aborted the whole run."""

    async def _toolset_in(self, shell_dir: Path) -> ShellToolset[None]:
        """A toolset whose tracked directory is `shell_dir / 'subdir'`, after the model's own `cd`."""
        toolset = ShellToolset[None](
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=True,
            allow_interactive=False,
        )
        await toolset.run_command(_ctx(shell_dir), 'cd subdir')
        return toolset

    async def test_cwd_deleted(self, shell_dir: Path) -> None:
        # The model's own earlier command can do this: `mv "$PWD" "$PWD-old"`
        # passes the denylist, which only inspects the first token.
        target = shell_dir / 'subdir'
        ts = await self._toolset_in(shell_dir)
        shutil.rmtree(target)
        with pytest.raises(ModelRetry, match='previous directory was removed'):
            await ts.run_command(_ctx(shell_dir), 'echo hello')

    async def test_cwd_replaced_by_file(self, shell_dir: Path) -> None:
        target = shell_dir / 'subdir'
        ts = await self._toolset_in(shell_dir)
        shutil.rmtree(target)
        target.write_text('not a directory\n')
        with pytest.raises(ModelRetry, match='previous directory was removed'):
            await ts.run_command(_ctx(shell_dir), 'echo hello')

    async def test_cwd_deleted_start_command(self, shell_dir: Path) -> None:
        target = shell_dir / 'subdir'
        ts = await self._toolset_in(shell_dir)
        shutil.rmtree(target)
        with pytest.raises(ModelRetry, match='previous directory was removed'):
            await ts.start_command(_ctx(shell_dir), 'sleep 30')

    async def test_message_omits_host_path(self, shell_dir: Path) -> None:
        target = shell_dir / 'subdir'
        ts = await self._toolset_in(shell_dir)
        shutil.rmtree(target)
        with pytest.raises(ModelRetry) as exc_info:
            await ts.run_command(_ctx(shell_dir), 'echo hello')
        assert str(target) not in str(exc_info.value)

    @pytest.mark.parametrize(
        ('command', 'expected'),
        [('echo hi\x00there', 'NUL byte'), ('echo \ud800', 'cannot be encoded for the operating system')],
    )
    async def test_unspawnable_command_string(
        self, toolset: ShellToolset[None], command: str, expected: str, tmp_path: Path
    ) -> None:
        with pytest.raises(ModelRetry, match=expected):
            await toolset.run_command(_ctx(tmp_path), command)

    async def test_unspawnable_command_string_start_command(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        with pytest.raises(ModelRetry, match='NUL byte'):
            await toolset.start_command(_ctx(tmp_path), 'echo \x00')

    @pytest.mark.parametrize('escaped', ['\udc80', '\udcff'])
    async def test_surrogateescape_command_still_runs(
        self, toolset: ShellToolset[None], escaped: str, tmp_path: Path
    ) -> None:
        # The spawn encodes with `surrogateescape`, which round-trips this range
        # back to the raw byte it came from. Screening the command as plain
        # UTF-8 would reject a command the OS runs.
        result = await toolset.run_command(_ctx(tmp_path), f'echo {escaped}')
        assert '[exit code' not in result

    @pytest.mark.parametrize('env', [{'FOO': 'bar\x00baz'}, {'FO\x00O': 'bar'}, {'FOO': 'bar\ud800'}])
    async def test_unspawnable_env_aborts(self, shell_dir: Path, env: dict[str, str]) -> None:
        # The spawn reports a NUL or an unencodable character as the same
        # `ValueError` wherever it came from. This one came from the
        # application's `env`, so the model cannot fix it and must not be asked
        # to retry.
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
            env=env,
        )
        with pytest.raises(ValueError) as exc_info:
            await ts.run_command(_ctx(shell_dir), 'echo hello')
        assert not isinstance(exc_info.value, ModelRetry)

    async def test_argument_or_environment_too_long_propagates(
        self, toolset: ShellToolset[None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # E2BIG does not identify whether the model's command or the
        # application's environment crossed the combined platform limit. When a
        # short command can't start either, it is the environment, and an
        # application configuration error must not become an unwinnable retry.
        monkeypatch.setattr(anyio, 'open_process', _raise_oserror(errno.E2BIG, 'Argument list too long'))
        with pytest.raises(OSError, match='Argument list too long'):
            await toolset.run_command(_ctx(tmp_path), 'echo hello')

    @pytest.mark.parametrize('tool', ['run_command', 'shell'])
    async def test_a_command_too_long_to_start_goes_back_to_the_model(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tool: str
    ) -> None:
        # Only the model's long command is refused, so a short one starts and the model is asked to send less;
        # `call_tool` finishing the run shows the run goes on.
        long_command = 'echo ' + 'a' * 100_000
        spawn = anyio.open_process

        async def refuse_long(command: str | Sequence[str], **kwargs: Any) -> anyio.abc.Process:
            if long_command in (command if isinstance(command, str) else command[-1]):
                raise OSError(errno.E2BIG, 'Argument list too long')
            return await spawn(command, **kwargs)

        monkeypatch.setattr(anyio, 'open_process', refuse_long)
        output = await call_tool(
            [Shell[None](tools=[tool])], tool, {'command': long_command}, workspace=LocalWorkspaceBackend(tmp_path)
        )

        assert output == (
            'The command is too long to start; write the script to a file, with a file tool or in several shorter '
            'commands, then run the file.'
        )

    async def test_a_launch_too_long_without_the_models_command_propagates(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The toolset's own launcher crosses the limit (here, any argument over 1000 characters), so any
        # command would fail: the application has to fix it, and the model must not be sent into retries.

        async def refuse_long_arguments(command: Sequence[str], **kwargs: Any) -> NoReturn:
            # The launch and the probe that follows it both carry the launcher script.
            assert any(len(part) > 1000 for part in command)
            raise OSError(errno.E2BIG, 'Argument list too long')

        monkeypatch.setattr(anyio, 'open_process', refuse_long_arguments)
        with pytest.raises(OSError, match='Argument list too long'):
            await call_tool(
                [Shell[None](tools=['shell'])],
                'shell',
                {'command': 'echo hi'},
                workspace=LocalWorkspaceBackend(tmp_path),
            )

    async def test_non_recoverable_errno_propagates(
        self, toolset: ShellToolset[None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A host that can't fork is not something the model can retry its way
        # out of, so it must keep aborting the run.
        monkeypatch.setattr(anyio, 'open_process', _raise_oserror(errno.ENOMEM, 'Cannot allocate memory'))
        with pytest.raises(OSError, match='Cannot allocate memory'):
            await toolset.run_command(_ctx(tmp_path), 'echo hello')

    @pytest.mark.parametrize(
        ('code', 'reason'),
        [
            (errno.ENOENT, 'The working directory no longer exists.'),
            (errno.ENOTDIR, 'The working directory is no longer a directory.'),
        ],
    )
    async def test_spawn_refused_for_the_working_directory_is_recoverable(
        self, toolset: ShellToolset[None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, code: int, reason: str
    ) -> None:
        # A shell is always there to run the command string, so these errnos name the working directory.
        monkeypatch.setattr(anyio, 'open_process', _raise_oserror(code, f'{tmp_path}: unusable'))
        with pytest.raises(ModelRetry) as exc_info:
            await toolset.run_command(_ctx(tmp_path), 'echo hello')
        assert str(exc_info.value) == reason


class TestRunCommand:
    async def test_basic_echo(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(_ctx(tmp_path), 'echo hello')
        assert '[stdout]' in result
        assert 'hello' in result

    async def test_stderr_output(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(_ctx(tmp_path), 'echo error >&2')
        assert '[stderr]' in result
        assert 'error' in result

    async def test_mixed_output(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(_ctx(tmp_path), 'echo out && echo err >&2')
        assert '[stdout]' in result
        assert '[stderr]' in result

    async def test_exit_code_reported(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(_ctx(tmp_path), 'exit 42')
        assert '[exit code: 42]' in result

    async def test_exit_code_zero_not_shown(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(_ctx(tmp_path), 'echo ok')
        assert 'exit code' not in result

    async def test_no_output(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(_ctx(tmp_path), 'true')
        assert result == '(no output)'

    async def test_output_truncation(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir, max_output_chars=50)
        result = await _call_shell_tool(
            ts, shell_dir, 'run_command', command=f'{sys.executable} -c "print(\'x\' * 200)"'
        )
        assert len(result) == 50
        assert 'truncated, showing last 5 chars' in result

    async def test_output_truncation_caps_complete_failure_response(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir, max_output_chars=200)
        command = f'{sys.executable} -c "import sys; sys.stdout.write(\'x\' * 400); sys.exit(7)"'
        result = await _call_shell_tool(ts, shell_dir, 'run_command', command=command)
        assert len(result) == 200
        assert result.startswith('[... output truncated, showing last 153 chars]\n')
        assert result.endswith('[exit code: 7]')

    async def test_persist_cwd(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=True,
            allow_interactive=False,
        )
        await ts.run_command(_ctx(shell_dir), 'cd subdir')
        result = await ts.run_command(_ctx(shell_dir), 'pwd')
        assert 'subdir' in result

    async def test_persist_cwd_keeps_directory_trailing_space(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        (shell_dir / 'trailing ').mkdir()
        ctx = _ctx(shell_dir)
        await persist_toolset.run_command(ctx, command="cd 'trailing '")
        result = await persist_toolset.run_command(ctx, command='pwd')
        assert result == f'[stdout]\n{shell_dir / "trailing "}\n'

    async def test_persist_cwd_does_not_save_a_path_with_a_newline(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        """The saved directory is read back as one line, so a path with a newline in it is not saved."""
        (shell_dir / 'two\nlines').mkdir()
        ctx = _ctx(shell_dir)
        await persist_toolset.run_command(ctx, 'cd subdir')
        assert await persist_toolset.run_command(ctx, "cd '../two\nlines'") == '(no output)'
        assert await persist_toolset.run_command(ctx, 'pwd') == f'[stdout]\n{shell_dir / "subdir"}\n'

    async def test_persist_cwd_only_on_success(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=True,
            allow_interactive=False,
        )
        await ts.run_command(_ctx(shell_dir), 'cd subdir && false')
        assert await ts.run_command(_ctx(shell_dir), 'pwd') == f'[stdout]\n{shell_dir}\n'

    async def test_denied_command_in_run(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        # B2: a denied command is model-correctable, so it surfaces as ModelRetry
        # (which pyai feeds back to the model) rather than aborting the run.
        with pytest.raises(ModelRetry, match="'rm' is denied"):
            await toolset.run_command(_ctx(tmp_path), 'rm -rf /')

    async def test_cwd_used(self, toolset: ShellToolset[None], shell_dir: Path) -> None:
        result = await toolset.run_command(_ctx(shell_dir), 'cat test.txt')
        assert 'hello' in result

    async def test_multiline_output(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(_ctx(tmp_path), f'{sys.executable} -c "print(\'a\\nb\\nc\\n\')"')
        assert '[stdout]' in result

    async def test_timeout_reports_value(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=0.5,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        result = await ts.run_command(_ctx(shell_dir), 'sleep 10')
        assert 'timed out after 0.5s' in result

    async def test_custom_timeout_overrides_default(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=30.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        result = await ts.run_command(_ctx(shell_dir), 'sleep 10', timeout=0.5)
        assert 'timed out after 0.5s' in result

    def test_run_command_schema_says_timeout_and_still_takes_timeout_seconds(self) -> None:
        """Not a VCR test: it asserts the published argument schema and its validation alias, which no recording pins."""
        toolset = Shell[None]().get_toolset()
        assert isinstance(toolset, ShellToolset)
        schema = toolset.tools['run_command'].function_schema
        assert set(schema.json_schema['properties']) == {'command', 'timeout'}
        description = schema.json_schema['properties']['timeout']['description']
        assert description == 'Maximum seconds to wait (default: the configured timeout).'
        assert schema.validator.validate_python({'command': 'ls', 'timeout_seconds': 1})['timeout'] == 1

    async def test_persist_cwd_disabled_no_update(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        await ts.run_command(_ctx(shell_dir), 'cd subdir')
        assert await ts.run_command(_ctx(shell_dir), 'pwd') == f'[stdout]\n{shell_dir}\n'

    async def test_nonzero_exit_shows_code(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(_ctx(tmp_path), 'exit 1')
        assert '[exit code: 1]' in result

    async def test_stdout_stderr_separated_by_newline(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(_ctx(tmp_path), 'echo out && echo err >&2')
        assert '[stdout]\nout\n\n[stderr]\nerr' in result

    async def test_non_ascii_stdout(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(
            _ctx(tmp_path), f'{sys.executable} -c "import sys; sys.stdout.buffer.write(b\'hello \\xff\\xfe world\\n\')"'
        )
        assert 'hello' in result

    async def test_non_ascii_stderr(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(
            _ctx(tmp_path), f'{sys.executable} -c "import sys; sys.stderr.buffer.write(b\'err \\xff\\xfe msg\\n\')"'
        )
        assert 'err' in result

    async def test_stdout_chunk_join(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.run_command(_ctx(tmp_path), f"{sys.executable} -c \"print('A' * 100 + 'B' * 100)\"")
        assert 'A' * 100 + 'B' * 100 in result

    async def test_exit_code_fallback_to_zero(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=True,
            allow_interactive=False,
        )
        result = await ts.run_command(_ctx(shell_dir), 'echo ok')
        assert 'exit code' not in result

    async def test_error_message_content(self, shell_dir: Path) -> None:
        with pytest.raises(ValueError, match=r'^Specify allowed_commands or denied_commands, not both\.$'):
            ShellToolset(
                allowed_commands=['echo'],
                denied_commands=['rm'],
                denied_operators=[],
                default_timeout=10.0,
                max_output_chars=50_000,
                persist_cwd=False,
                allow_interactive=False,
            )

    def test_non_positive_max_output_chars_rejected(self, shell_dir: Path) -> None:
        # Matches LocalStackToolset: a cap of 0 would blank every response,
        # including start_command's ID line, leaving its process unstoppable.
        with pytest.raises(ValueError, match=r'max_output_chars must be a positive integer.'):
            _shell_toolset(shell_dir, max_output_chars=0)

    async def test_stdout_chunks_joined_cleanly(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=30.0,
            max_output_chars=500_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        result = await ts.run_command(_ctx(shell_dir), "printf '%05000d\\n' $(seq 1 100)")
        assert 'XXXX' not in result

    async def test_stderr_chunks_joined_cleanly(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=30.0,
            max_output_chars=500_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        result = await ts.run_command(_ctx(shell_dir), "printf '%0500d\\n' $(seq 1 100) >&2")
        assert 'XXXX' not in result

    async def test_persist_cwd_without_standard_path(self, shell_dir: Path) -> None:
        """The saved directory survives a `PATH` that has no standard tools, whether set by `env` or the command."""
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=True,
            allow_interactive=False,
            env={'PATH': '/nonexistent'},
        )
        (shell_dir / 'subdir' / 'nested').mkdir()
        await ts.run_command(_ctx(shell_dir), 'cd subdir')
        await ts.run_command(_ctx(shell_dir), 'PATH=/nonexistent; cd nested')
        assert await ts.run_command(_ctx(shell_dir), 'echo "$PWD"') == f'[stdout]\n{shell_dir / "subdir" / "nested"}\n'

    async def test_persist_cwd_ignores_functions_and_variables_the_command_defines(
        self, persist_toolset: ShellToolset[None], shell_dir: Path, tmp_path_factory: pytest.TempPathFactory
    ) -> None:
        """A command's own functions and aliases don't change how its directory is saved, and it can't point the save elsewhere."""
        command = 'test() { return 1; }; printf() { :; }; mv() { :; }; alias mv=false; cd subdir'
        assert await persist_toolset.run_command(_ctx(shell_dir), command) == '(no output)'
        elsewhere = tmp_path_factory.mktemp('elsewhere') / 'state'
        output = await persist_toolset.run_command(
            _ctx(shell_dir), f'unset __harness_state; __harness_state={elsewhere}; cd ..'
        )
        assert 'read' in output
        assert not elsewhere.exists()
        assert (
            await persist_toolset.run_command(_ctx(shell_dir), 'echo "$PWD"') == f'[stdout]\n{shell_dir / "subdir"}\n'
        )

    async def test_persist_cwd_save_runs_no_program_the_command_names(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        """The command can call the wrapper's save step, but can't make it run a program, which would skip `denied_commands`."""
        ran = shell_dir / 'ran'
        await persist_toolset.run_command(_ctx(shell_dir), f'__harness_save sh "touch {ran}"')
        assert not ran.exists()

    async def test_persist_cwd_command_signals_its_own_shell(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        # `$$` is the shell running the command, as without `persist_cwd`, so its own trap handles the signal.
        command = "trap 'echo handled' TERM; kill -TERM $$; echo continued"
        assert await persist_toolset.run_command(_ctx(shell_dir), command) == '[stdout]\nhandled\ncontinued\n'

    async def test_persist_cwd_saved_after_an_unterminated_heredoc(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        """The command is parsed on its own, so a heredoc it leaves open can't swallow the step that saves its directory."""
        await persist_toolset.run_command(_ctx(shell_dir), 'cd subdir; cat <<EOF\nhello')
        assert (
            await persist_toolset.run_command(_ctx(shell_dir), 'echo "$PWD"') == f'[stdout]\n{shell_dir / "subdir"}\n'
        )


class TestProcessGroupKill:
    async def test_timeout_kills_subprocess_tree(self, shell_dir: Path) -> None:
        """On timeout, the entire process group should be killed."""
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=0.5,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        result = await ts.run_command(_ctx(shell_dir), 'bash -c "sleep 100 & sleep 100"')
        assert 'timed out' in result

    async def test_timeout_with_output_before_timeout(self, shell_dir: Path) -> None:
        """Output produced before timeout should still result in timeout message."""
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=0.5,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        result = await ts.run_command(_ctx(shell_dir), 'echo before_timeout && sleep 100')
        assert 'timed out' in result

    async def test_persist_cwd_cancelled_keeps_the_saved_directory_and_no_staged_file(
        self, persist_toolset: ShellToolset[None], shell_dir: Path
    ) -> None:
        """A command stopped before it finished leaves the saved directory as it was and its staged file removed."""
        ctx = _ctx(shell_dir)
        started = shell_dir / 'command-started'
        await persist_toolset.run_command(ctx, 'cd subdir')

        async def run_until_cancelled() -> None:
            # The command creates the staged file itself, as the save step would just before it is stopped.
            await persist_toolset.run_command(ctx, f'cd ..; : >"$__harness_staged"; touch {started}; sleep 100')

        async with anyio.create_task_group() as tg:
            tg.start_soon(run_until_cancelled)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                # real-wait: the command signals readiness from a real subprocess, which sets no event
                while not started.exists():
                    await anyio.sleep(0.01)
            tg.cancel_scope.cancel()
        assert await persist_toolset.run_command(ctx, 'pwd') == f'[stdout]\n{shell_dir / "subdir"}\n'
        assert len(list((shell_dir / '.pydantic-ai-harness' / 'shell' / 'run-state').iterdir())) == 1

    async def test_start_new_session_used(self, shell_dir: Path) -> None:
        """Verify the child is in a different process group from the parent."""
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        parent_pgrp = os.getpgrp()
        result = await ts.run_command(
            _ctx(shell_dir), f'{sys.executable} -c "import os; print(os.getpgrp() != {parent_pgrp})"'
        )
        assert 'True' in result


class TestBackgroundCommands:
    async def test_start_command_returns_id(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir)
        result = await _call_shell_tool(ts, shell_dir, 'start_command', command='sleep 100')
        assert 'ID:' in result
        assert 'Started background command' in result
        command_id = _parse_command_id(result)
        await ts.stop_command(_ctx(shell_dir), command_id)

    async def test_start_command_long_echo_is_capped_keeping_id(self, shell_dir: Path) -> None:
        # The command echo is subject to the cap like any other output; the ID
        # line is the tail, so truncation keeps it usable for check/stop calls.
        ts = _shell_toolset(shell_dir, max_output_chars=100)
        result = await _call_shell_tool(ts, shell_dir, 'start_command', command='true ' + 'x' * 200)
        assert len(result) == 100
        assert 'output truncated' in result
        command_id = _parse_command_id(result)
        assert len(command_id) == 32
        await ts.stop_command(_ctx(shell_dir), command_id)

    async def test_check_unknown_id(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.check_command(_ctx(tmp_path), 'nonexistent_id')
        assert 'unknown command ID' in result

    async def test_stop_unknown_id(self, toolset: ShellToolset[None], tmp_path: Path) -> None:
        result = await toolset.stop_command(_ctx(tmp_path), 'nonexistent_id')
        assert 'unknown command ID' in result

    async def test_start_and_stop(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        start_result = await ts.start_command(_ctx(shell_dir), 'echo hello_bg')
        command_id = _parse_command_id(start_result)

        await _check_until(ts, shell_dir, command_id, '[status: finished]')

        stop_result = await ts.stop_command(_ctx(shell_dir), command_id)
        assert 'stopped' in stop_result
        assert 'hello_bg' in stop_result
        assert stop_result.splitlines()[-2:] == ['[stopped]', '[exit code: 0]']

    async def test_start_and_check_running(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        start_result = await ts.start_command(_ctx(shell_dir), 'sleep 100')
        command_id = _parse_command_id(start_result)

        check_result = await ts.check_command(_ctx(shell_dir), command_id)
        assert 'running' in check_result
        assert check_result.endswith('[status: running]')

        await ts.stop_command(_ctx(shell_dir), command_id)

    async def test_check_and_stop_respect_output_cap(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir, max_output_chars=200)
        start_result = await ts.start_command(_ctx(shell_dir), "printf '%0400d' 0; sleep 30")
        command_id = _parse_command_id(start_result)
        await _check_until(ts, shell_dir, command_id, '0' * 400)

        try:
            check_result = await _call_shell_tool(ts, shell_dir, 'check_command', command_id=command_id)
            assert len(check_result) == 200
            assert 'output truncated' in check_result
            assert check_result.endswith('[status: running]')
        finally:
            stop_result = await _call_shell_tool(ts, shell_dir, 'stop_command', command_id=command_id)
        assert len(stop_result) == 200
        assert 'output truncated' in stop_result
        stop_lines = stop_result.splitlines()
        assert stop_lines[-2] == '[stopped]'
        assert stop_lines[-1].startswith('[exit code:')

    async def test_new_string_tool_is_capped_at_dispatch(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir, max_output_chars=1)

        def text() -> str:
            return 'xx'

        ts.add_function(text)
        assert await _call_shell_tool(ts, shell_dir, 'text') == 'x'

    async def test_non_string_tool_result_is_unchanged(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir, max_output_chars=1)

        def number() -> int:
            return 42

        ts.add_function(number)
        ctx = _ctx(shell_dir)
        tools = await ts.get_tools(ctx)
        assert await ts.call_tool('number', {}, ctx, tools['number']) == 42

    async def test_tool_return_dispatch_handles_string_and_non_string_values(self, shell_dir: Path) -> None:
        ts = _secret_toolset(max_output_chars=40)
        non_string = ToolReturn(123, metadata={'exit_code': 9})

        def structured() -> ToolReturn[int]:
            return non_string

        def masked() -> ToolReturn[str]:
            return ToolReturn(f'{"x" * 50}{_SECRET}-tail', metadata={'exit_code': 3})

        ts.add_function(structured)
        ts.add_function(masked)
        ctx = _ctx(shell_dir)
        tools = await ts.get_tools(ctx)

        passthrough = await ts.call_tool('structured', {}, ctx, tools['structured'])
        assert passthrough is non_string
        assert passthrough == ToolReturn(123, metadata={'exit_code': 9})

        result = await ts.call_tool('masked', {}, ctx, tools['masked'])
        assert isinstance(result, ToolReturn)
        assert isinstance(result.return_value, str)
        assert len(result.return_value) <= 40
        assert result.return_value.endswith('[REDACTED:TMP_TOKEN]-tail')
        assert _SECRET not in result.return_value
        # The cap is below the marker's length, so the cut tail is flagged beside the exit code the tool set.
        assert result.metadata == {'exit_code': 3, 'truncated': True}

    async def test_start_and_check_finished(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        start_result = await ts.start_command(_ctx(shell_dir), 'echo done_quick')
        command_id = _parse_command_id(start_result)

        check_result = await _check_until(ts, shell_dir, command_id, '[status: finished]')
        assert 'finished' in check_result
        assert 'done_quick' in check_result
        assert check_result.splitlines()[-2:] == ['[status: finished]', '[exit code: 0]']

        await ts.stop_command(_ctx(shell_dir), command_id)

    async def test_start_denied_command_raises(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=['rm'],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        with pytest.raises(ModelRetry, match="'rm' is denied"):
            await ts.start_command(_ctx(shell_dir), 'rm -rf /')

    async def test_stop_captures_stderr(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        start_result = await ts.start_command(_ctx(shell_dir), 'echo err_bg >&2')
        command_id = _parse_command_id(start_result)

        await _check_until(ts, shell_dir, command_id, '[status: finished]')

        stop_result = await ts.stop_command(_ctx(shell_dir), command_id)
        assert 'err_bg' in stop_result

    async def test_stop_no_output(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        start_result = await ts.start_command(_ctx(shell_dir), 'true')
        command_id = _parse_command_id(start_result)

        await _check_until(ts, shell_dir, command_id, '[status: finished]')

        stop_result = await ts.stop_command(_ctx(shell_dir), command_id)
        assert '(no output)' in stop_result

    async def test_check_no_output_yet(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        start_result = await ts.start_command(_ctx(shell_dir), 'sleep 100')
        command_id = _parse_command_id(start_result)

        check_result = await ts.check_command(_ctx(shell_dir), command_id)
        assert 'no output yet' in check_result

        await ts.stop_command(_ctx(shell_dir), command_id)

    async def test_check_command_captures_stderr(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        start_result = await ts.start_command(_ctx(shell_dir), 'echo err_check >&2')
        command_id = _parse_command_id(start_result)

        await _check_until(ts, shell_dir, command_id, '[status: finished]')

        check_result = await ts.check_command(_ctx(shell_dir), command_id)
        assert '[stderr]' in check_result
        assert 'err_check' in check_result

        await ts.stop_command(_ctx(shell_dir), command_id)

    async def test_start_command_uses_cwd(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        start_result = await ts.start_command(_ctx(shell_dir), 'pwd')
        command_id = _parse_command_id(start_result)

        await _check_until(ts, shell_dir, command_id, '[status: finished]')

        stop_result = await ts.stop_command(_ctx(shell_dir), command_id)
        assert str(shell_dir) in stop_result

    async def test_stop_removes_from_registry(self, shell_dir: Path) -> None:
        """After stop, the command_id should no longer be known."""
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        start_result = await ts.start_command(_ctx(shell_dir), 'true')
        command_id = _parse_command_id(start_result)

        await _check_until(ts, shell_dir, command_id, '[status: finished]')

        await ts.stop_command(_ctx(shell_dir), command_id)

        # Should now be unknown
        check_result = await ts.check_command(_ctx(shell_dir), command_id)
        assert 'unknown command ID' in check_result

    async def test_start_command_cleans_temp_files_on_failure(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        with patch('anyio.open_process', side_effect=OSError('spawn failed')):
            with pytest.raises(OSError, match='spawn failed'):
                await ts.start_command(_ctx(shell_dir), 'echo hi')

    async def test_background_command_outlives_the_run(self, shell_dir: Path) -> None:
        # A conversation is several runs: a later run's toolset checks and stops a job an earlier one started.
        shared = _shell_toolset(shell_dir)
        first = await shared.for_run(_ctx(shell_dir))
        assert isinstance(first, ShellToolset)
        pid_pipe = shell_dir / 'pid'
        os.mkfifo(pid_pipe)
        async with first:
            command_id = _parse_command_id(
                await first.start_command(_ctx(shell_dir), f'echo $$ > {pid_pipe}; exec sleep 300')
            )
            # Reading the FIFO blocks until the command has written its PID: no polling, so no timing.
            with anyio.fail_after(10):
                pid = int(await anyio.to_thread.run_sync(pid_pipe.read_text))

        second = await shared.for_run(_ctx(shell_dir))
        assert isinstance(second, ShellToolset)
        assert (await second.check_command(_ctx(shell_dir), command_id)).endswith('[status: running]')
        stopped = await second.stop_command(_ctx(shell_dir), command_id)
        assert stopped.splitlines()[-2:] == ['[stopped]', '[exit code: 143]']
        await _wait_for_exit(pid)

    @pytest.mark.parametrize('command_id', ['../../etc', 'f' * 32])
    async def test_id_naming_no_job_is_unknown(self, shell_dir: Path, command_id: str) -> None:
        ts = _shell_toolset(shell_dir)
        assert 'unknown command ID' in await ts.check_command(_ctx(shell_dir), command_id)

    async def test_handle_that_is_a_directory_is_unknown(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir)
        command_id = 'd' * 32
        (Path(await ts._jobs_base(_ctx(shell_dir))) / command_id / 'handle').mkdir(parents=True)  # pyright: ignore[reportPrivateUsage]
        assert 'unknown command ID' in await ts.check_command(_ctx(shell_dir), command_id)

    async def test_unreadable_handle_is_unknown(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir)
        command_id = 'e' * 32
        job_dir = Path(await ts._jobs_base(_ctx(shell_dir))) / command_id  # pyright: ignore[reportPrivateUsage]
        job_dir.mkdir()
        (job_dir / 'handle').write_text('garbage\n')
        assert 'unknown command ID' in await ts.stop_command(_ctx(shell_dir), command_id)
        # A job whose group was not its own to signal records `-`; checking it signals nothing.
        (job_dir / 'handle').write_text(f'{2**22 + 12345} -\n')
        job = await _job(ts, _ctx(shell_dir), command_id)
        assert job.pgid is None
        assert await ts.check_command(_ctx(shell_dir), command_id) == '(no output yet)\n[status: running]'


class TestEdgeCases:
    async def test_toolset_tool_names(self, toolset: ShellToolset[None]) -> None:
        tool_names = list(toolset.tools.keys())
        assert 'run_command' in tool_names
        assert 'start_command' in tool_names
        assert 'check_command' in tool_names
        assert 'stop_command' in tool_names

    async def test_run_command_uses_actual_cwd(self, shell_dir: Path) -> None:
        ts = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10.0,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        result = await ts.run_command(_ctx(shell_dir), 'pwd')
        assert str(shell_dir) in result


class TestShellCapability:
    def test_default_construction(self) -> None:
        shell = Shell()
        assert shell.default_timeout == 30.0
        assert 'rm' in shell.denied_commands

    def test_custom_construction(self) -> None:
        shell = Shell(
            allowed_commands=['echo', 'cat'],
            denied_commands=[],
            default_timeout=60.0,
        )
        assert shell.default_timeout == 60.0
        shell.get_toolset()

    async def test_empty_allowlist_keeps_default_denylist(self, tmp_path: Path) -> None:
        toolset = Shell(allowed_commands=[]).get_toolset()

        with pytest.raises(ModelRetry, match="'rm' is denied"):
            await toolset.run_command(_ctx(tmp_path), 'rm --version')
        assert 'hello' in await toolset.run_command(_ctx(tmp_path), 'echo hello')

    def test_explicit_default_denylist_conflicts_with_allowlist(self) -> None:
        denied_commands = Shell().denied_commands
        shell = Shell(allowed_commands=['rm'], denied_commands=denied_commands)

        with pytest.raises(ValueError, match='Specify allowed_commands or denied_commands'):
            shell.get_toolset()

    def test_agent_accepts_allowlist_without_explicit_denylist(self, tmp_path: Path) -> None:
        Agent(TestModel(), capabilities=[Shell(allowed_commands=['ls', 'cat', 'rg'])])

    def test_get_toolset_returns_toolset(self, tmp_path: Path) -> None:
        shell = Shell()
        toolset = shell.get_toolset()
        assert isinstance(toolset, ShellToolset)

    def test_default_denied_commands(self) -> None:
        shell = Shell()
        assert 'rm' in shell.denied_commands
        assert 'dd' in shell.denied_commands
        assert 'shutdown' in shell.denied_commands

    async def test_agent_integration(self, tmp_path: Path) -> None:
        model = TestModel(custom_output_text='done', call_tools=[])
        agent: Agent[None, str] = Agent(model, capabilities=[Shell()])
        result = await agent.run('run echo hello', workspace=LocalWorkspaceBackend(tmp_path))
        assert result.output == 'done'

    async def test_no_workspace_fails_the_run(self) -> None:
        if sniffio.current_async_library() != 'asyncio':  # pragma: no cover
            pytest.skip('Agent.run() requires asyncio')
        agent: Agent[None, str] = Agent(TestModel(call_tools=[]), capabilities=[Shell()])
        with pytest.raises(UserError, match='`Shell` needs a workspace'):
            await agent.run('run echo hello')

    async def test_hand_built_toolset_without_workspace_fails_the_run(self, tmp_path: Path) -> None:
        if sniffio.current_async_library() != 'asyncio':  # pragma: no cover
            pytest.skip('Agent.run() requires asyncio')
        agent: Agent[None, str] = Agent(
            TestModel(call_tools=[]), deps_type=type(None), toolsets=[_shell_toolset(tmp_path)]
        )
        with pytest.raises(UserError, match='`ShellToolset` needs a workspace'):
            await agent.run('run echo hello')


async def _tools_offered_to_model(cwd: Path, *, shell_first: bool) -> tuple[dict[str, str | None], str]:
    """Run an agent with Shell and CodeMode and return the tools the model was offered and its instructions.

    `CodeMode` sends the catalog of sandboxed functions in the instructions (`dynamic_catalog=True`).
    """
    offered: dict[str, str | None] = {}
    instructions: list[str] = []

    def capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.update({tool.name: tool.description for tool in info.function_tools})
        instructions.append(info.instructions or '')
        return ModelResponse(parts=[TextPart('done')])

    shell = Shell[object]()
    code_mode = CodeMode[object]()
    capabilities: list[AbstractCapability[object]] = [shell, code_mode] if shell_first else [code_mode, shell]
    agent: Agent[None, str] = Agent(FunctionModel(capture), capabilities=capabilities)
    await agent.run('go', workspace=LocalWorkspaceBackend(cwd))
    return offered, instructions[-1]


class TestCodeModeInterop:
    """CodeMode leaves every command tool native.

    Folding `run_command` or `start_command` into `run_code` would make the model write a Monty script whose
    argument is a shell script quoted as a Python string. `check_command` and `stop_command` stay beside
    `start_command`, so a background command's id never crosses between a tool result and generated code.
    """

    @pytest.mark.parametrize('shell_first', [True, False], ids=['shell-first', 'code-mode-first'])
    async def test_command_tools_stay_native(self, tmp_path: Path, shell_first: bool) -> None:

        if sniffio.current_async_library() != 'asyncio':  # pragma: no cover
            pytest.skip('Agent.run() requires asyncio')
        tools, catalog = await _tools_offered_to_model(tmp_path, shell_first=shell_first)

        assert 'run_code' in tools
        for name in ('run_command', 'start_command', 'check_command', 'stop_command'):
            assert name in tools
            assert f'async def {name}' not in catalog


class TestStopEscalation:
    async def test_finished_job_status_is_read_once(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir)
        command_id = _parse_command_id(await ts.start_command(_ctx(shell_dir), 'true'))
        job = await _job(ts, _ctx(shell_dir), command_id)
        with anyio.fail_after(10):
            while (await job.status())[0]:
                await anyio.sleep(0.01)  # pragma: lax no cover
        await job.cleanup()
        assert (await job.status())[0] is False

    async def test_stop_signals_group_after_wrapper_exits(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir)
        ready = shell_dir / 'finished-group-ready'
        start = await ts.start_command(
            _ctx(shell_dir), f"trap '' TERM; echo ready > {shlex.quote(str(ready))}; while :; do sleep 1; done"
        )
        command_id = _parse_command_id(start)
        job = await _job(ts, _ctx(shell_dir), command_id)
        try:
            with anyio.fail_after(10):
                while not ready.exists() or not ready.read_text().strip():
                    await anyio.sleep(0.01)  # pragma: lax no cover
            # Published completion can precede a surviving group member; it must need SIGKILL, not win a TERM race.
            with patch.object(Job, 'status', return_value=(False, 0)):
                assert '[stopped]' in await ts.stop_command(_ctx(shell_dir), command_id)
            await _wait_for_exit(job.pid)
        finally:
            with anyio.CancelScope(shield=True):
                await job.kill()
                await _wait_for_exit(job.pid)
                await job.cleanup()

    async def test_stop_escalates_to_sigkill(self, shell_dir: Path) -> None:
        """A group that ignores SIGTERM is killed after the grace period, with no exit code to report."""
        ts = _shell_toolset(shell_dir)
        ready = shell_dir / 'ready'
        start = await ts.start_command(_ctx(shell_dir), f"trap '' TERM; echo $$ > {ready}; while :; do sleep 1; done")
        command_id = _parse_command_id(start)
        with anyio.fail_after(10):
            while not ready.exists() or not ready.read_text().strip():
                await anyio.sleep(0.01)  # pragma: lax no cover
        pid = int(ready.read_text())
        with patch('pydantic_ai_harness.shell._jobs._KILL_GRACE_PERIOD', 0.2):
            result = await ts.stop_command(_ctx(shell_dir), command_id)
        assert result.endswith('[stopped]')
        await _wait_for_exit(pid)

    async def test_stop_after_process_already_exited(self, shell_dir: Path) -> None:
        """A job that exited between the status read and the signal is not an error."""
        ts = _shell_toolset(shell_dir)
        command_id = _parse_command_id(await ts.start_command(_ctx(shell_dir), 'true'))
        job = await _job(ts, _ctx(shell_dir), command_id)
        with anyio.fail_after(10):
            while (await job.status())[0]:
                await anyio.sleep(0.01)  # pragma: lax no cover
        job.pgid = None
        job.pid = 2**22 + 12345  # beyond any live PID, so `kill` finds no process
        await job.kill()


_KILL_SCRIPT = 'true 2> /dev/null > "$3"; kill -s "$1" -- "$2"'


class _RecordingKill(LocalWorkspaceBackend):
    """A local backend that records every argv command and can answer the signal command itself.

    With an answer for the signal command, the check `Job` runs after a refused group signal runs as on macOS on any OS.
    """

    def __init__(self, working_dir: str | Path, *, kill_result: CommandResult | None = None) -> None:
        super().__init__(working_dir)
        self.argv: list[list[str]] = []
        self.kill_result = kill_result

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        if not isinstance(command, str):
            self.argv.append(list(command))
            if self.kill_result is not None and command[:3] == ['sh', '-c', _KILL_SCRIPT]:
                return self.kill_result
            if self.kill_result is not None and command[:2] == ['sh', '-c']:
                command = [*command[:2], command[2].replace('"$(uname -s 2> /dev/null)"', 'Darwin'), *command[3:]]
        return await super().run(command, shell=shell, env=env, timeout=timeout)


class _NeverReady(LocalWorkspaceBackend):
    """A local backend whose wrapper waits for a `release` file the launcher never creates, instead of `handle`.

    With `launcher_alive`, the wrapper is handed a PID that outlives the launcher (this process),
    so it keeps waiting; otherwise the launcher exits before the wrapper starts the command, as a cancelled one does.
    """

    def __init__(self, working_dir: str | Path, *, launcher_alive: bool = True) -> None:
        super().__init__(working_dir)
        self.launcher_alive = launcher_alive

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        assert not isinstance(command, str)  # the launch and the signals, each `sh -c <script> ...`
        script = command[2].replace('"$dir/handle" ]', '"$dir/release" ]')
        if self.launcher_alive:
            script = script.replace('"$limit" $$ <', f'"$limit" {os.getpid()} <')
        command = [*command[:2], script, *command[3:]]
        return await super().run(command, shell=shell, env=env, timeout=timeout)


class TestSignalling:
    async def test_signals_go_through_the_shell_builtin(self, shell_dir: Path) -> None:
        # Slim images ship no `kill` executable, so no argv may start with a bare `kill`.
        backend = _RecordingKill(shell_dir)
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(backend))
        command_id = _parse_command_id(await ts.start_command(ctx, 'exec sleep 300'))
        job = await _job(ts, ctx, command_id)
        stopped = await ts.stop_command(ctx, command_id)
        assert stopped.splitlines()[-2:] == ['[stopped]', '[exit code: 143]']
        signals = [argv for argv in backend.argv if argv[:3] == ['sh', '-c', _KILL_SCRIPT]]
        target = f'-{job.pgid}' if job.pgid is not None else str(job.pid)
        stop_file = posixpath.join(job.directory, 'stop')
        assert signals[0] == ['sh', '-c', _KILL_SCRIPT, 'kill', 'TERM', target, stop_file]
        # The group is probed until it is empty; a member still in it once the wrapper has published
        # its status (the wrapper itself on its way out, or its unreaped zombie) is sent `SIGKILL`.
        assert all(argv[-3:] in (['0', target, stop_file], ['KILL', target, stop_file]) for argv in signals[1:])
        assert all(argv[0] != 'kill' for argv in backend.argv)
        await _wait_for_exit(job.pid)

    async def test_stop_before_the_command_starts_never_starts_it(self, shell_dir: Path) -> None:
        # Without `release` the wrapper waits forever, so the stop always lands before the command.
        backend = _NeverReady(shell_dir)
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(backend))
        command_id = _parse_command_id(await ts.start_command(ctx, 'echo started; exec sleep 300'))
        job = await _job(ts, ctx, command_id)
        stopped = await ts.stop_command(ctx, command_id)
        assert stopped.splitlines() == ['(no output)', '[stopped]', '[exit code: 143]']
        await _wait_for_exit(job.pid)

    async def test_a_stop_file_keeps_the_command_from_starting(self, shell_dir: Path) -> None:
        # A SIGTERM lost while the command's subshell forks leaves only the stop file `Job.kill` creates first.
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(_NeverReady(shell_dir)))
        command_id = _parse_command_id(await ts.start_command(ctx, 'echo started'))
        job = await _job(ts, ctx, command_id)
        (Path(job.directory) / 'stop').touch()
        (Path(job.directory) / 'release').touch()
        with anyio.fail_after(30):
            while (status := await job.status())[0]:
                await anyio.sleep(0.05)  # pragma: lax no cover
        assert status == (False, 143)
        assert Path(job.output_path).read_text(encoding='utf-8') == ''
        await job.cleanup()

    async def test_a_launcher_gone_before_start_never_starts_the_command(self, shell_dir: Path) -> None:
        # A launch cancelled before it publishes `handle` must not leave its detached wrapper waiting forever.
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(_NeverReady(shell_dir, launcher_alive=False)))
        command_id = _parse_command_id(await ts.start_command(ctx, 'echo started'))
        job = await _job(ts, ctx, command_id)
        with anyio.fail_after(30):  # hang guard only
            while (status := await job.status())[0]:
                await anyio.sleep(0.05)  # pragma: lax no cover
        assert status == (False, 143)
        assert Path(job.output_path).read_text(encoding='utf-8') == ''
        await job.cleanup()

    async def test_stop_outside_its_own_group_signals_only_the_wrapper(self, shell_dir: Path) -> None:
        backend = _RecordingKill(shell_dir)
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(backend))
        ready = shell_dir / 'ready'
        command_id = _parse_command_id(await ts.start_command(ctx, f'echo $$ > {ready}; exec sleep 300'))
        job = await _job(ts, ctx, command_id)
        group = job.pgid
        assert group is not None
        with anyio.fail_after(10):
            while not ready.exists() or not ready.read_text().strip():
                await anyio.sleep(0.01)  # pragma: lax no cover
        # A job whose group was not its own to signal records `-`, so only its wrapper's PID may be signalled.
        (Path(job.directory) / 'handle').write_text(f'{job.pid} -\n')
        try:
            # The wrapper traps `SIGTERM` and waits on the command, which the signal never reached: no exit code yet.
            assert await ts.stop_command(ctx, command_id) == '(no output)\n[stopped]'
            signals = [argv for argv in backend.argv if argv[:3] == ['sh', '-c', _KILL_SCRIPT]]
            stop_file = posixpath.join(job.directory, 'stop')
            assert signals == [['sh', '-c', _KILL_SCRIPT, 'kill', 'TERM', str(job.pid), stop_file]]
        finally:
            os.killpg(group, signal.SIGKILL)
        await _wait_for_exit(job.pid)

    async def test_stop_of_a_finished_job_outside_its_own_group_sends_no_signal(self, shell_dir: Path) -> None:
        backend = _RecordingKill(shell_dir)
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(backend))
        command_id = _parse_command_id(await ts.start_command(ctx, 'echo done'))
        job = await _job(ts, ctx, command_id)
        with anyio.fail_after(10):
            while (await job.status())[0]:
                await anyio.sleep(0.01)  # pragma: lax no cover
        (Path(job.directory) / 'handle').write_text(f'{job.pid} -\n')
        assert await ts.stop_command(ctx, command_id) == '[stdout]\ndone\n\n[stopped]\n[exit code: 0]'
        assert [argv for argv in backend.argv if argv[:3] == ['sh', '-c', _KILL_SCRIPT]] == []

    async def test_failed_signal_is_not_reported_as_stopped(self, shell_dir: Path) -> None:
        backend = _RecordingKill(
            shell_dir, kill_result=CommandResult(exit_code=1, stdout='', stderr='kill: Operation not permitted')
        )
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(backend))
        command_id = _parse_command_id(await ts.start_command(ctx, 'exec sleep 300'))
        job = await _job(ts, ctx, command_id)
        try:
            tools = await ts.get_tools(ctx)
            with pytest.raises(ToolFailed, match='Operation not permitted'):
                await ts.call_tool('stop_command', {'command_id': command_id}, ctx, tools['stop_command'])
            assert (await job.status())[0]
        finally:
            backend.kill_result = None
            await job.kill()
            await job.cleanup()

    async def test_failed_signal_without_stderr_names_the_signal(self, shell_dir: Path) -> None:
        backend = _RecordingKill(shell_dir, kill_result=CommandResult(exit_code=2, stdout='', stderr=''))
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(backend))
        command_id = _parse_command_id(await ts.start_command(ctx, 'exec sleep 300'))
        job = await _job(ts, ctx, command_id)
        try:
            with pytest.raises(WorkspaceError, match=f'Unable to send SIGTERM to job {job.pid}'):
                await job.kill()
        finally:
            backend.kill_result = None
            await job.kill()
            await job.cleanup()

    async def test_a_refused_signal_to_a_lone_wrapper_raises(self, shell_dir: Path) -> None:
        # A lone zombie takes a signal, so only a refused group signal is checked for zombies.
        backend = _RecordingKill(
            shell_dir, kill_result=CommandResult(exit_code=1, stdout='', stderr='kill: Operation not permitted')
        )
        job = Job(
            workspace=Workspace(backend), directory=str(shell_dir / 'job'), pid=os.getpid(), pgid=None, combined=True
        )
        with pytest.raises(WorkspaceError, match='Operation not permitted'):
            await job.kill()
        assert [argv[:3] for argv in backend.argv] == [['sh', '-c', _KILL_SCRIPT]]

    async def test_a_group_left_with_only_zombies_is_stopped(self, shell_dir: Path) -> None:
        # Between a wrapper's exit and its reap, the job's process group holds only zombies, and macOS refuses
        # a signal to such a group with EPERM, where Linux answers 0. The test holds that state open with a
        # zombie of its own, and answers each signal as macOS does.
        backend = _RecordingKill(
            shell_dir, kill_result=CommandResult(exit_code=1, stdout='', stderr='kill: Operation not permitted')
        )
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(backend))
        command_id = _parse_command_id(await ts.start_command(ctx, 'echo done'))
        job = await _job(ts, ctx, command_id)
        with anyio.fail_after(10):
            while (await job.status())[0]:
                await anyio.sleep(0.01)  # pragma: lax no cover
        zombie = subprocess.Popen(['true'], start_new_session=True)
        try:
            with anyio.fail_after(10):
                while (
                    not (await anyio.run_process(['ps', '-o', 'stat=', '-p', str(zombie.pid)]))
                    .stdout.strip()
                    .startswith(b'Z')
                ):
                    await anyio.sleep(0.01)  # pragma: lax no cover
            (Path(job.directory) / 'handle').write_text(f'{job.pid} {zombie.pid}\n')
            assert await ts.stop_command(ctx, command_id) == '[stdout]\ndone\n\n[stopped]\n[exit code: 0]'
        finally:
            zombie.wait()
        assert not Path(job.directory).exists()


async def _wait_for_exit(pid: int) -> None:
    """Wait for `pid` to be reaped; a process init reaps may linger as a zombie for a moment."""
    with anyio.fail_after(10):
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            await anyio.sleep(0.01)  # pragma: lax no cover


class _KillGroupOnExit(LocalWorkspaceBackend):
    """A local backend that kills each command's process group the moment the command exits, as Sprites does."""

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        async with await anyio.open_process(
            ['/bin/sh', '-c', command] if isinstance(command, str) else command,
            cwd=await self.working_dir(),
            env={**self._env, **(env or {})},
            start_new_session=True,
        ) as process:
            assert process.stdout is not None
            stdout = b''.join([chunk async for chunk in process.stdout])
            exit_code = await process.wait()
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        return CommandResult(exit_code=exit_code, stdout=stdout.decode(), stderr='')


class TestLaunch:
    async def test_the_job_survives_its_launcher_process_group_being_killed(self, tmp_path: Path) -> None:
        # A `setsid` that detaches only after a delay: the launcher must wait for it before exiting.
        bin_dir = tmp_path / 'bin'
        bin_dir.mkdir()
        gate = tmp_path / 'gate'
        os.mkfifo(gate)
        slow_setsid = bin_dir / 'setsid'
        slow_setsid.write_text(
            f'#!{sys.executable}\n'
            'import os, sys\n'
            f'open({str(tmp_path / "ready")!r}, "w").close()\n'
            f'with open({str(gate)!r}, "rb") as fifo: fifo.read(1)\n'
            'os.setsid()\n'
            'os.execvp(sys.argv[1], sys.argv[1:])\n'
        )
        slow_setsid.chmod(0o755)
        backend = _KillGroupOnExit(tmp_path, env={'PATH': f'{bin_dir}:{os.environ["PATH"]}'})
        ts = _shell_toolset(tmp_path)
        ctx = _run_context(Workspace(backend))
        launched = anyio.Event()
        ids: list[str] = []

        async def launch() -> None:
            ids.append(_parse_command_id(await ts.start_command(ctx, 'echo finished')))
            launched.set()

        async with anyio.create_task_group() as tg:
            tg.start_soon(launch)
            with anyio.fail_after(60):
                while not (tmp_path / 'ready').exists():
                    await anyio.sleep(0.01)
                await anyio.to_thread.run_sync(gate.write_bytes, b'go')
                await launched.wait()
        job = await _job(ts, ctx, ids[0])
        with anyio.fail_after(60):
            while (status := await job.status())[0]:
                await anyio.sleep(0.05)  # pragma: lax no cover
        assert status == (False, 0)
        assert Path(job.output_path).read_text(encoding='utf-8') == 'finished\n'

    @pytest.mark.parametrize(('lacking', 'named'), [(('mv',), '`mv`'), (('mv', 'base64'), '`mv` and `base64`')])
    async def test_missing_job_tools_fail_the_launch_by_name(
        self, tmp_path: Path, lacking: tuple[str, ...], named: str
    ) -> None:
        bin_dir = tmp_path / 'bin'
        bin_dir.mkdir()
        for source in (Path('/usr/bin'), Path('/bin')):
            for tool in source.iterdir():
                if tool.name not in lacking and not os.path.lexists(bin_dir / tool.name):
                    (bin_dir / tool.name).symlink_to(tool)
        backend = LocalWorkspaceBackend(tmp_path, env={'PATH': str(bin_dir)})
        with pytest.raises(ToolFailed) as failed:
            await _shell_toolset(tmp_path).start_command(_run_context(Workspace(backend)), 'echo hello')
        assert failed.value.message == (
            f'Shell needs `mv` and `base64` on PATH in the workspace; this image lacks {named}.'
        )


class _RemovesFileOnReadCheck(LocalWorkspaceBackend):
    """A local backend whose shell removes a file just as `test -r` checks it, as a concurrent command can."""

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        if isinstance(command, str):  # the log reads; the launch is an argv
            command = 'test() { if [ "$1" = -r ]; then rm -f "$2"; fi; command test "$@"; }\n' + command
        return await super().run(command, shell=shell, env=env, timeout=timeout)


class TestReadBgOutputEdgeCases:
    async def test_missing_logs_read_as_empty(self, shell_dir: Path) -> None:
        """A log removed from the workspace reads as empty rather than failing the check."""
        ts = _shell_toolset(shell_dir)
        command_id = _parse_command_id(await ts.start_command(_ctx(shell_dir), 'exec sleep 300'))
        job = await _job(ts, _ctx(shell_dir), command_id)
        (Path(job.directory) / 'stdout.log').unlink()
        (Path(job.directory) / 'stderr.log').unlink()
        try:
            result = await ts.check_command(_ctx(shell_dir), command_id)
            assert result == '(no output yet)\n[status: running]'
        finally:
            await ts.stop_command(_ctx(shell_dir), command_id)

    async def test_unreadable_log_is_a_failed_call(self, shell_dir: Path) -> None:
        """A log the workspace cannot read is reported to the model as a failed tool call."""
        ts = _shell_toolset(shell_dir)
        command_id = _parse_command_id(await ts.start_command(_ctx(shell_dir), 'exec sleep 300'))
        job = await _job(ts, _ctx(shell_dir), command_id)
        stdout_log = Path(job.directory) / 'stdout.log'
        stdout_log.write_text('secret')
        stdout_log.chmod(0)
        try:
            if os.access(stdout_log, os.R_OK):  # pragma: no cover - root reads regardless of mode bits
                pytest.skip('mode bits do not bind this user')
            with pytest.raises(ToolFailed) as exc_info:
                await ts.check_command(_ctx(shell_dir), command_id)
            assert exc_info.value.message == 'Unable to read job log ' + repr(str(stdout_log)) + '.'
        finally:
            stdout_log.chmod(0o600)
            await ts.stop_command(_ctx(shell_dir), command_id)

    async def test_log_removed_between_the_read_checks_reads_as_empty(self, shell_dir: Path) -> None:
        """A log removed after its existence check but before its readability check reads as empty."""
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(_RemovesFileOnReadCheck(shell_dir)))
        command_id = _parse_command_id(await ts.start_command(ctx, 'printf removed'))
        job = await _job(ts, ctx, command_id)
        # A running wrapper can still open, and so recreate, its log after the check removes it.
        with anyio.fail_after(5):
            while (await job.status())[0]:
                await anyio.sleep(0.05)  # pragma: lax no cover
        assert await ts.check_command(ctx, command_id) == '(no output yet)\n[status: finished]\n[exit code: 0]'


class _NoStatSizes(LocalWorkspaceBackend):
    """A backend whose `stat` reports no file sizes, as the workspace protocol allows."""

    async def stat(self, path: str) -> FileEntry:
        return replace(await super().stat(path), size=None)


class TestJobLogSizes:
    async def test_log_is_counted_in_the_workspace_when_stat_has_no_size(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(_NoStatSizes(shell_dir)))
        job = await _job(ts, ctx, _parse_command_id(await ts.start_command(ctx, 'echo finished')))
        with anyio.fail_after(5):
            while (await job.status())[0]:
                await anyio.sleep(0.05)  # pragma: lax no cover
        assert await job.size(job.output_path) == len(b'finished\n')
        assert await job.tail(job.output_path, 100) == b'finished\n'
        with pytest.raises(WorkspaceError, match='Is a directory'):
            await job.size(job.directory)


class TestJobStatusEdgeCases:
    async def test_unparseable_status_counts_as_running(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir)
        command_id = _parse_command_id(await ts.start_command(_ctx(shell_dir), 'exec sleep 300'))
        job = await _job(ts, _ctx(shell_dir), command_id)
        try:
            (Path(job.directory) / 'status.json').write_text('not json')
            assert (await ts.check_command(_ctx(shell_dir), command_id)).endswith('[status: running]')
            (Path(job.directory) / 'status.json').unlink()
            assert (await ts.check_command(_ctx(shell_dir), command_id)).endswith('[status: running]')
        finally:
            await ts.stop_command(_ctx(shell_dir), command_id)


class TestCleanupBgFilesEdgeCases:
    async def test_cleanup_of_removed_directory(self, shell_dir: Path) -> None:
        """A job directory already removed from the workspace is not an error."""
        ts = _shell_toolset(shell_dir)
        command_id = _parse_command_id(await ts.start_command(_ctx(shell_dir), 'true'))
        job = await _job(ts, _ctx(shell_dir), command_id)
        with anyio.fail_after(10):
            # Removing the directory while the wrapper still publishes its status races the wrapper.
            while (await job.status())[0]:
                await anyio.sleep(0.01)  # pragma: lax no cover
        await job.cleanup()
        await job.cleanup()
        assert not Path(job.directory).exists()


class TestStopCommandAlreadyFinished:
    async def test_stop_already_finished_process(self, shell_dir: Path) -> None:
        """stop_command on an already-finished process skips the kill and reports its exit code."""
        ts = _shell_toolset(shell_dir)
        command_id = _parse_command_id(await ts.start_command(_ctx(shell_dir), 'exit 3'))
        job = await _job(ts, _ctx(shell_dir), command_id)
        with anyio.fail_after(10):
            while (await job.status())[0]:
                await anyio.sleep(0.01)  # pragma: lax no cover
        result = await ts.stop_command(_ctx(shell_dir), command_id)
        assert result.splitlines()[-2:] == ['[stopped]', '[exit code: 3]']


@pytest.fixture
def writable_after(shell_dir: Path) -> Iterator[Path]:
    """`shell_dir` for a command that takes write permission away, given back afterwards so it can be removed."""
    if os.geteuid() == 0:  # pragma: no cover
        pytest.skip('root writes regardless of mode bits')
    yield shell_dir
    for path in (shell_dir, *shell_dir.rglob('*')):
        path.chmod(path.stat().st_mode | 0o200)


class TestReadOnlyJobDirectory:
    @pytest.mark.parametrize(
        'command',
        [
            pytest.param('chmod 500 .pydantic-ai-harness/shell/*', id='job-directory'),
            pytest.param('chmod -R a-w .', id='workspace'),
        ],
    )
    async def test_the_exit_code_is_published(self, writable_after: Path, command: str) -> None:
        ts = _shell_toolset(writable_after)
        command_id = _parse_command_id(await ts.start_command(_ctx(writable_after), command))
        await _wait_for_exit((await _job(ts, _ctx(writable_after), command_id)).pid)
        result = await ts.check_command(_ctx(writable_after), command_id)
        assert result.splitlines()[-2:] == ['[status: finished]', '[exit code: 0]']

    async def test_stop_reports_a_job_directory_it_cannot_remove(self, writable_after: Path) -> None:
        ts = _shell_toolset(writable_after)
        command_id = _parse_command_id(await ts.start_command(_ctx(writable_after), 'chmod -R a-w .'))
        job = await _job(ts, _ctx(writable_after), command_id)
        await _wait_for_exit(job.pid)
        result = await ts.stop_command(_ctx(writable_after), command_id)
        assert result.splitlines()[-3:] == [
            '[stopped]',
            '[exit code: 0]',
            '[job directory not removed: permission denied]',
        ]
        # The job directory is writable again, so its files go; the read-only jobs directory keeps it.
        assert list(Path(job.directory).iterdir()) == []
        assert 'unknown command ID' in await ts.check_command(_ctx(writable_after), command_id)


class TestResolveEnv:
    """Unit coverage for the env-resolution branches."""

    def test_adds_nothing_when_unconfigured(self, shell_dir: Path) -> None:
        # No env -> None: commands get the workspace's own environment unchanged.
        assert _env_toolset(shell_dir)._resolve_env() is None  # pyright: ignore[reportPrivateUsage]

    def test_patterns_alone_add_nothing(self, shell_dir: Path) -> None:
        # Patterns filter only an explicit `env`; the workspace environment is its provider's.
        assert _env_toolset(shell_dir, denied_env_patterns=['OPENAI_*'])._resolve_env() is None  # pyright: ignore[reportPrivateUsage]

    def test_explicit_env_is_added(self, shell_dir: Path) -> None:
        resolved = _env_toolset(shell_dir, env={'FOO': 'bar'})._resolve_env()  # pyright: ignore[reportPrivateUsage]
        assert resolved == {'FOO': 'bar'}

    def test_explicit_empty_env(self, shell_dir: Path) -> None:
        assert _env_toolset(shell_dir, env={})._resolve_env() == {}  # pyright: ignore[reportPrivateUsage]

    def test_patterns_strip_from_explicit_env(self, shell_dir: Path) -> None:
        resolved = _env_toolset(
            shell_dir,
            env={'OPENAI_API_KEY': 'secret', 'PATH': '/usr/bin'},
            denied_env_patterns=['OPENAI_*'],
        )._resolve_env()  # pyright: ignore[reportPrivateUsage]
        assert resolved == {'PATH': '/usr/bin'}

    def test_patterns_no_match_keeps_base(self, shell_dir: Path) -> None:
        resolved = _env_toolset(
            shell_dir,
            env={'FOO': 'bar'},
            denied_env_patterns=['OPENAI_*'],
        )._resolve_env()  # pyright: ignore[reportPrivateUsage]
        assert resolved == {'FOO': 'bar'}

    def test_pattern_match_is_case_sensitive(self, shell_dir: Path) -> None:
        # Env var names are case-sensitive on POSIX; lowercase must not match.
        resolved = _env_toolset(
            shell_dir,
            env={'openai_api_key': 'secret'},
            denied_env_patterns=['OPENAI_*'],
        )._resolve_env()  # pyright: ignore[reportPrivateUsage]
        assert resolved == {'openai_api_key': 'secret'}


class TestEnvControlExecution:
    """End-to-end: the resolved env actually reaches spawned subprocesses."""

    async def test_explicit_env_seen_by_command(self, shell_dir: Path) -> None:
        ts = _env_toolset(shell_dir, env={'MY_TOKEN': 'present'})
        result = await ts.run_command(_ctx(shell_dir), _read_env_var('MY_TOKEN'))
        assert 'present' in result

    async def test_host_environment_does_not_reach_commands(
        self, shell_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A local workspace passes on only the host's `PATH`, `HOME`, `LANG`, `LC_ALL` and `LC_CTYPE`.
        monkeypatch.setenv('ANTHROPIC_API_KEY', 'leak-me')
        monkeypatch.setenv('HARNESS_INHERITED', 'yes')
        ts = _env_toolset(shell_dir)
        result = await ts.run_command(
            _ctx(shell_dir), _read_env_var('ANTHROPIC_API_KEY') + '; ' + _read_env_var('HARNESS_INHERITED')
        )
        assert 'leak-me' not in result and 'yes' not in result

    async def test_workspace_environment_passes_through(self, shell_dir: Path) -> None:
        ts = _env_toolset(shell_dir, denied_env_patterns=['ANTHROPIC_*'])
        result = await ts.run_command(_ctx(shell_dir), 'printf "$PATH"')
        assert os.environ['PATH'] in result

    async def test_env_and_patterns_compose_at_spawn(self, shell_dir: Path) -> None:
        # Both set: a pattern strips a key from the explicit env, the rest survives.
        ts = _env_toolset(
            shell_dir,
            env={'SECRET_KEY': 'leak-me', 'KEEP_VAR': 'kept'},
            denied_env_patterns=['SECRET_*'],
        )
        stripped = await ts.run_command(_ctx(shell_dir), _read_env_var('SECRET_KEY'))
        assert 'ABSENT' in stripped
        assert 'leak-me' not in stripped
        survived = await ts.run_command(_ctx(shell_dir), _read_env_var('KEEP_VAR'))
        assert 'kept' in survived

    async def test_background_command_honors_env(self, shell_dir: Path) -> None:
        ts = _env_toolset(shell_dir, env={'BG_TOKEN': 'bg-present'})
        start_result = await ts.start_command(_ctx(shell_dir), _read_env_var('BG_TOKEN'))
        command_id = _parse_command_id(start_result)
        await _check_until(ts, shell_dir, command_id, '[status: finished]')
        stop_result = await ts.stop_command(_ctx(shell_dir), command_id)
        assert 'bg-present' in stop_result


class TestEnvControlPropagation:
    """The capability and `for_run` carry env control through unchanged."""

    async def test_for_run_propagates_env(self, shell_dir: Path) -> None:
        ts = _env_toolset(shell_dir, env={'FOO': 'bar'}, denied_env_patterns=['OPENAI_*'])
        run_ts = await ts.for_run(_ctx(shell_dir))
        assert isinstance(run_ts, ShellToolset)
        assert run_ts._resolve_env() == {'FOO': 'bar'}  # pyright: ignore[reportPrivateUsage]

    def test_capability_defaults_add_nothing(self) -> None:
        shell = Shell()
        assert shell.env is None
        assert list(shell.denied_env_patterns) == []

    def test_capability_passes_env_to_toolset(self, tmp_path: Path) -> None:
        shell = Shell(
            env={'FOO': 'bar'},
            denied_env_patterns=['OPENAI_*'],
        )
        toolset = shell.get_toolset()
        assert isinstance(toolset, ShellToolset)
        assert toolset._resolve_env() == {'FOO': 'bar'}  # pyright: ignore[reportPrivateUsage]

    def test_llm_pattern_constant_strips_provider_keys(self, tmp_path: Path) -> None:
        env = {name: 'secret' for name in ('ANTHROPIC_API_KEY', 'OPENAI_API_KEY', 'OPENROUTER_API_KEY')}
        env |= {'GEMINI_API_KEY': 'secret', 'GOOGLE_API_KEY': 'secret', 'GATEWAY_KEY': 'secret'}
        env |= {'PYDANTIC_AI_GATEWAY_API_KEY': 'secret', 'PATH': '/usr/bin'}
        shell = Shell(env=env, denied_env_patterns=list(LLM_API_KEY_ENV_PATTERNS))
        toolset = shell.get_toolset()
        assert isinstance(toolset, ShellToolset)
        # None of the provider-credential prefixes survive.
        assert toolset._resolve_env() == {'PATH': '/usr/bin'}  # pyright: ignore[reportPrivateUsage]


class _NoisyStreams(LocalWorkspaceBackend):
    """Adds output the wrapper didn't write, like an SSH server banner or a shell profile."""

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        result = await super().run(command, shell=shell, env=env, timeout=timeout)
        return replace(result, stdout=f'profile\n{result.stdout}', stderr=f'banner\n{result.stderr}')


_SECRET = 'sk-secret-123abc'


def _secret_toolset(
    *,
    env: Mapping[str, str] | None = None,
    denied_env_patterns: Sequence[str] = (),
    max_output_chars: int = 50_000,
    secret_env: Mapping[str, str] | None = None,
) -> ShellToolset[None]:
    return ShellToolset(
        allowed_commands=[],
        denied_commands=[],
        denied_operators=[],
        default_timeout=10.0,
        max_output_chars=max_output_chars,
        persist_cwd=False,
        allow_interactive=False,
        env=env,
        denied_env_patterns=denied_env_patterns,
        secret_env={'TMP_TOKEN': _SECRET, 'EMPTY': ''} if secret_env is None else secret_env,
    )


class TestShellSecretEnv:
    """`secret_env` reaches commands and is masked in what the tools return to the model."""

    async def test_run_command_output_is_masked(self, tmp_path: Path) -> None:
        output = await call_tool(
            [Shell(secret_env={'TMP_TOKEN': _SECRET}), LocalWorkspace(tmp_path)],
            'run_command',
            {'command': 'printf "token=%s" "$TMP_TOKEN"'},
        )
        assert output == '[stdout]\ntoken=[REDACTED:TMP_TOKEN]'

    async def test_background_output_is_masked(self, shell_dir: Path) -> None:
        ts = _secret_toolset()
        command_id = _parse_command_id(
            await _call_shell_tool(ts, shell_dir, 'start_command', command='printf "%s" "$TMP_TOKEN"')
        )
        await _check_until(ts, shell_dir, command_id, '[status: finished]')
        stopped = await _call_shell_tool(ts, shell_dir, 'stop_command', command_id=command_id)
        assert stopped.startswith('[stdout]\n[REDACTED:TMP_TOKEN]\n')

    async def test_persistent_output_is_masked(self, tmp_path: Path) -> None:
        output = await call_tool(
            [Shell(tools=['shell'], secret_env={'TMP_TOKEN': _SECRET}), LocalWorkspace(tmp_path)],
            'shell',
            {'command': 'printf "%s\\n" "$TMP_TOKEN"'},
        )
        assert output.startswith('[REDACTED:TMP_TOKEN]\n')
        assert _SECRET not in output

    async def test_masked_before_output_cap(self, shell_dir: Path) -> None:
        ts = _secret_toolset(max_output_chars=30)
        output = await _call_shell_tool(ts, shell_dir, 'run_command', command=f'printf "%s{"y" * 20}" "$TMP_TOKEN"')
        assert output.endswith('y' * 20)
        assert '123abc' not in output

    async def test_masking_reads_only_the_end_of_long_output(self, shell_dir: Path) -> None:
        ts = _secret_toolset(secret_env={'Q': 'q'}, max_output_chars=200)
        output = await _call_shell_tool(ts, shell_dir, 'run_command', command='printf "%10000s" | tr " " q')
        assert output.startswith('[... output truncated, showing last ')
        assert output.endswith('[REDACTED:Q]')
        assert 'q' not in output

    async def test_capped_output_masks_a_chain_of_overlapping_secrets_whole(self, shell_dir: Path) -> None:
        ts = _secret_toolset(secret_env={'TOKEN': _SECRET, 'JOIN': 'abcsk-'}, max_output_chars=100)
        command = 'printf "hello "; for i in $(seq 1000); do printf %s "$TOKEN"; done; echo'
        output = await _call_shell_tool(ts, shell_dir, 'run_command', command=command)
        assert output == '[stdout]\nhello [REDACTED:TOKEN]\n'

    async def test_persistent_tail_does_not_split_a_secret(self, tmp_path: Path) -> None:
        # One line, so the tail keeps the line it cuts: 16,003 bytes after the secret's first three.
        output = await call_tool(
            [Shell(tools=['shell'], secret_env={'TMP_TOKEN': _SECRET}), LocalWorkspace(tmp_path)],
            'shell',
            {'command': f'printf "%s%s" "$TMP_TOKEN" "$(printf "%{16_003 - len(_SECRET) + 3}s")"'},
        )
        assert output.startswith('[... output truncated, ')
        # The job's log paths sit under a random hex directory, which can itself contain `123abc`.
        assert '123abc' not in re.sub(r'shell/[0-9a-f]+/', 'shell/<job>/', output)

    async def test_persistent_tail_does_not_split_overlapping_secrets(self, tmp_path: Path) -> None:
        # The cut lands after `X`; moving it past `SHORT` lands inside `LONG`, which also starts before it.
        secret_env = {'LONG': 'abcdefghijk', 'SHORT': 'XYZabc'}
        output = await call_tool(
            [Shell(tools=['shell'], secret_env=secret_env), LocalWorkspace(tmp_path)],
            'shell',
            {'command': 'printf "XYZabcdefghijk%15976sabcdefghijk"'},
        )
        assert output.startswith('[... output truncated, 14 earlier bytes omitted]\n')
        assert 'defghijk' not in output
        assert output.count('[REDACTED:LONG]') == 1

    async def test_persistent_tail_line_start_does_not_split_a_secret(self, tmp_path: Path) -> None:
        # The byte cut lands where the secret starts; the line it then drops ends inside the secret.
        output = await call_tool(
            [Shell(tools=['shell'], secret_env={'KEY': 'AAAA\nBBBB'}), LocalWorkspace(tmp_path)],
            'shell',
            {'command': 'printf "%100s" | tr " " z; printf "pre%s\\n" "$KEY"; printf "%15990s" | tr " " w'},
        )
        assert output.startswith('[... output truncated, 112 earlier bytes omitted]\n\nwww')
        assert 'BBBB' not in output

    def test_repr_hides_secret_env(self) -> None:
        assert _SECRET not in repr(Shell(secret_env={'TMP_TOKEN': _SECRET}))

    async def test_longer_secret_is_masked_whole(self, shell_dir: Path) -> None:
        ts = _secret_toolset(secret_env={'SHORT': 'abc', 'LONG': 'abcdef'})
        output = await _call_shell_tool(ts, shell_dir, 'run_command', command='echo abcdef abc')
        assert output == '[stdout]\n[REDACTED:LONG] [REDACTED:SHORT]\n'

    async def test_overlapping_secrets_are_masked_as_one(self, shell_dir: Path) -> None:
        ts = _secret_toolset(secret_env={'LONG': 'abcdefghijk', 'SHORT': 'XYZabc'})
        output = await _call_shell_tool(ts, shell_dir, 'run_command', command='echo XYZabcdefghijk XYZabc')
        assert output == '[stdout]\n[REDACTED:SHORT] [REDACTED:SHORT]\n'

    async def test_retry_message_is_masked(self, shell_dir: Path) -> None:
        with pytest.raises(ModelRetry) as exc_info:
            await _call_shell_tool(_secret_toolset(), shell_dir, 'run_command', command=f'vi {_SECRET}')
        assert exc_info.value.message == "Interactive commands are not allowed. Command: 'vi [REDACTED:TMP_TOKEN]'"
        assert exc_info.value.__suppress_context__

    async def test_failure_message_is_masked(self, shell_dir: Path) -> None:
        ts = _secret_toolset()
        with patch.object(ShellToolset, '_job', side_effect=WorkspaceError(f'refused {_SECRET}')):
            with pytest.raises(ToolFailed) as exc_info:
                await _call_shell_tool(ts, shell_dir, 'check_command', command_id='0' * 32)
        assert exc_info.value.message == 'refused [REDACTED:TMP_TOKEN]'

    async def test_retry_message_without_a_secret_is_unchanged(self, shell_dir: Path) -> None:
        with pytest.raises(ModelRetry, match='Interactive commands are not allowed') as exc_info:
            await _call_shell_tool(_secret_toolset(), shell_dir, 'run_command', command='vi x')
        assert isinstance(exc_info.value.__cause__, PermissionError)

    def test_secret_env_is_added_unfiltered(self, shell_dir: Path) -> None:
        ts = _secret_toolset(env={'FOO': 'bar', 'TMP_X': 'drop'}, denied_env_patterns=['TMP_*'])
        assert ts._resolve_env() == {'FOO': 'bar', 'TMP_TOKEN': _SECRET, 'EMPTY': ''}  # pyright: ignore[reportPrivateUsage]

    async def test_for_run_and_capability_carry_secret_env(self, shell_dir: Path) -> None:
        toolset = Shell(secret_env={'TMP_TOKEN': _SECRET}, persist_cwd=True).get_toolset()
        run_ts = await toolset.for_run(_ctx(shell_dir))
        assert isinstance(run_ts, ShellToolset)
        assert run_ts._resolve_env() == {'TMP_TOKEN': _SECRET}  # pyright: ignore[reportPrivateUsage]


async def test_background_tools_push_run_command_output(tmp_path: Path) -> None:
    """With `BackgroundTools`, a `run_command` result reaches the model when the command ends, without polling."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('run_command', {'command': 'echo built'})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(respond),
        capabilities=[LocalWorkspace(tmp_path), Shell(), BackgroundTools(tools=['run_command'])],
    )
    result = await agent.run('build')
    pushed = [
        part.content
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, BackgroundToolResultPart)
    ]
    assert pushed == ['[stdout]\nbuilt\n']


class _RefusesRemove(LocalWorkspaceBackend):
    async def remove(self, path: str) -> None:
        raise WorkspaceReadOnlyError('read-only')


class TestReadOnlyWorkspace:
    """A read-only workspace refuses `run`, so the shell offers no tools and reports a refusal as a failure."""

    async def test_agent_is_offered_no_shell_tools(self, tmp_path: Path) -> None:
        if sniffio.current_async_library() != 'asyncio':  # pragma: no cover
            pytest.skip('Agent.run() requires asyncio')
        model = TestModel(call_tools=[])
        capabilities: list[AbstractCapability[None]] = [
            Shell[None](tools=['run_command', 'shell']),
            LocalWorkspace[None](tmp_path, read_only=True),
        ]
        await Agent(model, deps_type=type(None), capabilities=capabilities).run('Inspect tools')
        assert model.last_model_request_parameters is not None
        assert model.last_model_request_parameters.function_tools == []

    async def test_get_tools_is_empty(self, tmp_path: Path) -> None:
        ts = _shell_toolset(tmp_path)
        read_only = _run_context(ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path))))
        assert await ts.get_tools(read_only) == {}
        assert set(await ts.get_tools(_ctx(tmp_path))) == {
            'run_command',
            'start_command',
            'check_command',
            'stop_command',
        }

    async def test_refusal_is_a_failed_tool_call(self, tmp_path: Path) -> None:
        ts = _shell_toolset(tmp_path)
        writable = _ctx(tmp_path)
        tools = await ts.get_tools(writable)
        read_only = _run_context(ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path))))
        with pytest.raises(ToolFailed) as exc_info:
            await ts.call_tool('run_command', {'command': 'echo hi'}, read_only, tools['run_command'])
        assert exc_info.value.message == READ_ONLY_FAILURE

    async def test_a_read_only_workspace_still_fails_the_stop(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir)
        command_id = _parse_command_id(await ts.start_command(_ctx(shell_dir), 'true'))
        await _wait_for_exit((await _job(ts, _ctx(shell_dir), command_id)).pid)
        with pytest.raises(ToolFailed) as failed:
            await ts.stop_command(_run_context(Workspace(_RefusesRemove(shell_dir))), command_id)
        assert failed.value.message == READ_ONLY_FAILURE


class TestDetachedJobRoundTrip:
    async def test_start_check_stop(self, tmp_path: Path) -> None:
        ts = _shell_toolset(tmp_path)
        command_id = _parse_command_id(
            # `started` comes last, so once it shows, the stderr line and `made.txt` are already written.
            await ts.start_command(_ctx(tmp_path), 'echo made > made.txt; echo warn >&2; echo started; exec sleep 300')
        )
        job_dir = Path((await _job(ts, _ctx(tmp_path), command_id)).directory)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while 'started' not in (checked := await ts.check_command(_ctx(tmp_path), command_id)):
                await anyio.sleep(0.05)  # pragma: lax no cover
        assert checked.endswith('[status: running]')
        assert '[stderr]\nwarn' in checked
        assert (tmp_path / 'made.txt').read_text() == 'made\n'
        assert json.loads((job_dir / 'status.json').read_text())['exit_code'] is None

        stopped = await ts.stop_command(_ctx(tmp_path), command_id)
        assert stopped.splitlines()[-2:] == ['[stopped]', '[exit code: 143]']
        assert 'started' in stopped
        assert not job_dir.exists()
        assert 'unknown command ID' in await ts.check_command(_ctx(tmp_path), command_id)

    async def test_persistent_background_job(self, tmp_path: Path) -> None:
        if sniffio.current_async_library() != 'asyncio':  # pragma: no cover
            pytest.skip('Agent.run() requires asyncio')
        shell = Shell[None](tools=['shell'])
        output = await call_tool(
            [shell],
            'shell',
            {'command': 'exec sleep 300', 'mode': 'background'},
            workspace=LocalWorkspaceBackend(tmp_path),
        )
        pid = int(output.split('PID: ')[1].split()[0])
        stop = output.split('use `')[1].split('`')[0]
        status = Path(output.split('Status: ')[1].splitlines()[0])
        try:
            assert json.loads(status.read_text(encoding='utf-8')) == {'pid': pid, 'exit_code': None}
            assert '"exit_code": null' in output
            # The wait for the published exit code runs in the workspace shell, with the model's own tool.
            wait = f'{stop} && while grep -q \'"exit_code": null\' {shlex.quote(str(status))}; do sleep 0.05; done'
            result = await call_tool(
                [Shell[None](tools=['run_command'], denied_commands=[])],
                'run_command',
                {'command': wait, 'timeout': 10},
                workspace=LocalWorkspaceBackend(tmp_path),
            )
            assert 'exit code' not in result and 'timed out' not in result
            assert json.loads(status.read_text(encoding='utf-8')) == {'pid': pid, 'exit_code': 143}
        finally:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
            shutil.rmtree(status.parent, ignore_errors=True)


class _RaisingWorkspace(LocalWorkspaceBackend):
    """A local backend whose every command raises the configured workspace error."""

    def __init__(self, working_dir: str | Path, error: WorkspaceError) -> None:
        super().__init__(working_dir)
        self.error = error

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        raise self.error


class _SlowReads(LocalWorkspaceBackend):
    async def read_bytes(self, path: str) -> bytes:
        raise WorkspaceTimeoutError('read timed out after 5 seconds')


class TestWorkspaceFailures:
    """Deliberate workspace failures reach the model as failed calls; a vanished workspace ends the run."""

    @pytest.mark.parametrize(
        ('error', 'message'),
        [
            (WorkspaceTimeoutError('command timed out after 30 seconds'), 'command timed out after 30 seconds'),
            (WorkspaceTimeoutError(''), 'The workspace operation timed out.'),
            (WorkspaceError('backend refused'), 'backend refused'),
            (WorkspaceError(), 'The workspace operation failed (WorkspaceError).'),
        ],
    )
    async def test_failed_call(self, shell_dir: Path, error: WorkspaceError, message: str) -> None:
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(_RaisingWorkspace(shell_dir, error)))
        tools = await ts.get_tools(ctx)
        with pytest.raises(ToolFailed) as failed:
            await ts.call_tool('start_command', {'command': 'true'}, ctx, tools['start_command'])
        assert failed.value.message == message

    async def test_timed_out_handle_read_is_not_an_unknown_id(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir)
        with pytest.raises(ToolFailed, match='timed out'):
            await ts.check_command(_run_context(Workspace(_SlowReads(shell_dir))), 'c' * 32)

    async def test_unavailable_workspace_ends_the_run(self, shell_dir: Path) -> None:
        ts = _shell_toolset(shell_dir)
        ctx = _run_context(Workspace(_RaisingWorkspace(shell_dir, WorkspaceUnavailableError('sandbox expired'))))
        tools = await ts.get_tools(ctx)
        with pytest.raises(WorkspaceUnavailableError, match='sandbox expired'):
            await ts.call_tool('run_command', {'command': 'true'}, ctx, tools['run_command'])


_ALL_TOOLS = ['run_command', 'shell', 'start_command', 'check_command', 'stop_command']


class _WindowsCommandsBackend:
    """A `'windows'` workspace that runs nothing, for the tools offered on one."""

    ref = WorkspaceRef(provider='windows', id='C:\\project')
    workspace_platform = 'windows'

    async def working_dir(self) -> str:
        return 'C:\\project'

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        raise NotImplementedError


_POWERSHELL_SINGLE_QUOTES = ("'", '\u2018', '\u2019', '\u201a', '\u201b')


def _read_powershell_literal(text: str) -> tuple[str, str]:
    """The value of the single-quoted PowerShell string `text` starts with, and the text after that string.

    PowerShell ends a single-quoted string at any of `_POWERSHELL_SINGLE_QUOTES` not followed by another one.
    """
    assert text[0] in _POWERSHELL_SINGLE_QUOTES
    value: list[str] = []
    index = 1
    while True:
        if text[index] in _POWERSHELL_SINGLE_QUOTES:
            if text[index + 1 : index + 2] not in _POWERSHELL_SINGLE_QUOTES:
                break
            index += 1
        value.append(text[index])
        index += 1
    return ''.join(value), text[index + 1 :]


class _RecordsLaunchers(_WindowsCommandsBackend):
    """A `'windows'` workspace in `root` that records each job launcher and reports it failed, without running it.

    Every other command, the file operations that set up the job base directory, succeeds.
    """

    def __init__(self, root: str) -> None:
        self.root = root
        self.launchers: list[str] = []

    async def working_dir(self) -> str:
        return self.root

    async def realpath(self, path: str) -> str:
        return path

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        if isinstance(command, str) and command.startswith('$dir = '):
            self.launchers.append(command)
            return CommandResult(exit_code=1, stdout='', stderr='not run')
        return CommandResult(exit_code=0, stdout='', stderr='')


class TestShellOnWindowsWorkspace:
    @pytest.mark.parametrize('quote', _POWERSHELL_SINGLE_QUOTES)
    async def test_the_launcher_keeps_any_single_quote_inside_its_strings(self, quote: str) -> None:
        """PowerShell ends a single-quoted string at a typographic single quote too, so the launcher doubles each kind.

        It reads the launcher script instead of running it, so the quoting is checked on every platform: the end-to-end
        test in `tests/harness/coder/test_windows.py` runs only in the Windows CI job.
        """
        command = f'Write-Output "it{quote}s {quote}{quote}"; exit 3'
        backend = _RecordsLaunchers(f'C:\\it{quote}s')
        await call_tool(
            [Shell[None](tools=['start_command'])], 'start_command', {'command': command}, workspace=backend
        )
        [launcher] = backend.launchers
        directory, rest = _read_powershell_literal(launcher.removeprefix('$dir = '))
        assert directory.startswith(f'C:\\it{quote}s') and rest.startswith('\n$exclusive = ')
        script, rest = _read_powershell_literal(rest.split('\n$script = ', 1)[1])
        assert command in script and rest.startswith('\n$supervisor = ')

    async def test_the_wrapper_starts_the_command_only_once_the_handle_is_published(self) -> None:
        """A launch killed between a separate start signal and the handle left a running command no retry could find.

        It reads the launcher script instead of running it, as the test above does; the end-to-end tests in
        `tests/harness/coder/test_windows.py` start, attach to and stop jobs through it in the Windows CI job.
        """
        backend = _RecordsLaunchers('C:\\work')
        await call_tool(
            [Shell[None](tools=['start_command'])], 'start_command', {'command': 'Write-Output hi'}, workspace=backend
        )
        [launcher] = backend.launchers
        supervisor, rest = _read_powershell_literal(launcher.split('\n$supervisor = ', 1)[1])
        _, launch_body = _read_powershell_literal(rest.split('\n$stop = ', 1)[1])
        assert 'launch.ready' not in launcher
        assert "$handle = Join-Path $dir 'handle'" in supervisor
        assert 'while (-not (Test-Path -LiteralPath $handle))' in supervisor
        publish = launch_body.index('Move-Item -LiteralPath "$handle.tmp" -Destination $handle')
        # The wrapper has published its status, and every other job file is written, before the handle is renamed in.
        assert launch_body.index("'status.json'") < publish
        assert launch_body.rindex('[IO.File]::WriteAllText((Join-Path $dir') < publish
        assert launch_body.index('[IO.File]::WriteAllText("$handle.tmp"') < publish
        # Printed before the command can start, so nothing it writes into the launcher's output comes first.
        assert launch_body.index('[Console]::Out.Write("$($wrapper.Id) -")') < publish

    async def test_tools_name_powershell_and_leave_out_run_command(self) -> None:
        """`run_command` wraps commands in `sh`, and the `shell` description would otherwise teach `tail` and `kill`."""
        offered: dict[str, str | None] = {}

        def capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            offered.update({tool.name: tool.description for tool in info.function_tools})
            return ModelResponse(parts=[TextPart('done')])

        agent: Agent[None, str] = Agent(FunctionModel(capture), capabilities=[Shell[object](tools=_ALL_TOOLS)])
        await agent.run('go', workspace=_WindowsCommandsBackend())
        assert sorted(offered) == snapshot(['check_command', 'shell', 'start_command', 'stop_command'])
        # Fails, rather than only changing the snapshot, if rewording `shell`'s docstring breaks the replacement.
        assert offered['shell'] is not None and '`kill`' not in offered['shell'] and 'PowerShell' in offered['shell']
        assert offered['shell'] == snapshot("""\
Run a shell command and return its output.

Foreground (the default) waits up to `timeout` seconds (at most 270) and
returns the command's combined stdout/stderr inline (the last ~16 KB; any
earlier output is marked as truncated), then the PID, log path, status file
and exit status. A command that finished in the foreground needs no further
reads: do not open its log or status file. Chain related commands in one
call (e.g. `cmd1; cmd2`); read files with `read_file`, not `cat`, since long
output is truncated. Background mode returns the handles
immediately; only for background jobs, a foreground command still running
at its timeout, or truncated long output, read the log or status file (e.g.
`Get-Content -Tail` in a later shell call) and stop the process tree with the
stop command the result names. Commands run in PowerShell, not `sh`. No notification arrives when a background job finishes.\
""")


async def test_start_command_still_starts_a_command_under_background_tools(tmp_path: Path) -> None:
    """`BackgroundTools` runs a tool marked `background` as a background task; `start_command` is not one."""
    output = await call_tool(
        [Shell[None](denied_commands=[], tools=['start_command']), BackgroundTools()],
        'start_command',
        {'command': 'true'},
        workspace=LocalWorkspaceBackend(tmp_path),
    )
    assert output.startswith("Started background command: 'true'")


class _RefusedReads(_WindowsCommandsBackend):
    """A workspace that refuses its first `refusals` reads with `error`, as Windows refuses an open that does not
    share delete while a publish holds `status.json` open for `DELETE`."""

    def __init__(self, error: OSError, refusals: int, platform: Literal['posix', 'windows'] = 'windows') -> None:
        self.error = error
        self.refusals = refusals
        self.workspace_platform = platform
        self.reads = 0

    async def read_bytes(self, path: str) -> bytes:
        self.reads += 1
        if self.reads <= self.refusals:
            raise self.error
        return b'{"pid": 1, "exit_code": 0}'

    async def write_bytes(self, path: str, data: bytes) -> None:
        raise NotImplementedError

    async def stat(self, path: str) -> FileEntry:
        raise NotImplementedError

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        raise NotImplementedError

    async def make_dir(self, path: str) -> None:
        raise NotImplementedError

    async def remove(self, path: str) -> None:
        raise NotImplementedError

    async def exists(self, path: str) -> bool:
        raise NotImplementedError


class TestJobStatusReads:
    @pytest.fixture(autouse=True)
    def few_attempts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr('pydantic_ai_harness.shell._jobs._STATUS_READ_ATTEMPTS', 3)
        monkeypatch.setattr('pydantic_ai_harness.shell._jobs._STATUS_READ_DELAY', 0)

    @staticmethod
    def _job_on(backend: _RefusedReads) -> Job:
        directory = 'C:\\project\\job' if backend.workspace_platform == 'windows' else '/project/job'
        return Job(workspace=Workspace(backend), directory=directory, pid=1, pgid=None, combined=True)

    async def test_a_windows_refusal_is_read_again(self) -> None:
        backend = _RefusedReads(PermissionError(errno.EACCES, 'Permission denied'), refusals=2)
        assert await self._job_on(backend).status() == (False, 0)
        assert backend.reads == 3

    @pytest.mark.parametrize(
        ('error', 'refusals', 'platform', 'reads'),
        [
            pytest.param(
                PermissionError(errno.EACCES, 'Permission denied'), 3, 'windows', 3, id='windows-past-attempts'
            ),
            pytest.param(PermissionError(errno.EACCES, 'Permission denied'), 1, 'posix', 1, id='posix'),
            pytest.param(WorkspaceReadOnlyError('read-only'), 1, 'windows', 1, id='workspace-error'),
        ],
    )
    async def test_a_refusal_is_raised(
        self, error: OSError, refusals: int, platform: Literal['posix', 'windows'], reads: int
    ) -> None:
        """A refusal that outlasts the attempts is raised, as is one on POSIX, where `mv` replaces the file at once."""
        backend = _RefusedReads(error, refusals, platform)
        with pytest.raises(type(error)) as exc_info:
            await self._job_on(backend).status()
        assert (exc_info.value, backend.reads) == (error, reads)


class _QuietWindowsCommand(_WindowsCommandsBackend):
    """A `'windows'` workspace whose command writes nothing, and ends once its log was read twice."""

    def __init__(self) -> None:
        self.commands: list[WorkspaceCommand] = []
        self.log_reads = 0
        self.read_twice = anyio.Event()

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        self.commands.append(command)
        if isinstance(command, str) and command.startswith('$dir = '):
            await self.read_twice.wait()
            return CommandResult(exit_code=0, stdout='1 -', stderr='')
        self.log_reads += 'output.log' in command
        if self.log_reads == 2:
            self.read_twice.set()
        return CommandResult(exit_code=0, stdout='', stderr='')

    async def realpath(self, path: str) -> str:
        return path

    async def read_bytes(self, path: str) -> bytes:
        return b'1 -'

    async def write_bytes(self, path: str, data: bytes) -> None:
        raise NotImplementedError

    async def stat(self, path: str) -> FileEntry:
        return FileEntry(name=path, path=path, is_dir=False, size=0)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        raise NotImplementedError

    async def make_dir(self, path: str) -> None:
        return None

    async def remove(self, path: str) -> None:
        raise NotImplementedError

    async def exists(self, path: str) -> bool:
        return True


async def test_a_quiet_windows_command_is_not_waited_for_in_the_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """The wait is a `sh` script, so on Windows the log is only read again after each pause.

    Not a VCR test: the workspace is a fake, so there is no provider exchange to record.
    """
    monkeypatch.setattr('pydantic_ai_harness.shell._persistent.POLL_MAX', 0.05)
    backend = _QuietWindowsCommand()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        output = await call_tool([Shell[None](tools=['shell'])], 'shell', {'command': 'Wait-Job 1'}, workspace=backend)
    assert '"exit_code": 0' in output
    assert [command for command in backend.commands if not isinstance(command, str)] == []


async def test_a_cap_below_the_marker_keeps_the_shell_exit_code_beside_the_truncated_flag(tmp_path: Path) -> None:
    agent = Agent(
        scripted_model([('shell', {'command': 'echo hello world'})]),
        deps_type=type(None),
        capabilities=[LocalWorkspace(tmp_path), Shell[None](denied_commands=[], tools=['shell'], max_output_chars=5)],
    )
    result = await agent.run('go')
    [metadata] = [
        part.metadata
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'shell'
    ]
    assert metadata == {'exit_code': 0, 'truncated': True}
