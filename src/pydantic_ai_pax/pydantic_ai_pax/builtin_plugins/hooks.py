"""Run commands from a `hooks` table before and after tool calls, and as a turn starts and ends.

The built-in `hooks` plugin runs your own table, saved as its settings. `project_hooks` runs the table a
project's `.pax/settings.json` (or `.clai/settings.json` fallback) declares, once `/plugins enable project_hooks` approves it.
"""

import asyncio
import errno
import hashlib
import ntpath
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from subprocess import DEVNULL
from typing import IO, Literal
from uuid import uuid4

import anyio
from opentelemetry.trace import INVALID_SPAN, Span, StatusCode
from pydantic_core import to_json

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, Hooks, ValidatedToolArgs
from pydantic_ai.exceptions import SkipToolExecution
from pydantic_ai.messages import ToolCallPart, ToolReturn
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_pax.config.hooks import (
    HOOKS_FACTORY,
    PROJECT_HOOKS,
    HookCommand,
    HookEvent,
    HooksSettings,
    command_files,
    project_program,
)
from pydantic_ai_pax.config.project_settings import load_project_settings
from pydantic_ai_pax.config.settings_store import SettingsStore, read_regular_file
from pydantic_ai_pax.paths import state_dir
from pydantic_ai_pax.plugins import DepsT, Plugin, PluginHost, TurnEnd, TurnStart
from pydantic_ai_pax.runtime import agent_instrumentation
from pydantic_ai_pax.runtime.processes import kill_process_tree, program_executable

BLOCK = 2
"""The exit code with which a `before_tool` command stops the call; the model gets its stderr as the result."""
RESULT_CHARS = 4000
"""How much of a tool's result an `after_tool` payload carries."""
SHOWN_CHARS = 1000
"""How much of a command, with its filled arguments, a warning or span shows."""
_PLACEHOLDER = re.compile(r'\{(\w+)\}')
_BATCH_VALUE = re.compile(r'[A-Za-z0-9_ .:/\\@+-]*')
"""What a value filled into the arguments of a `.bat` or `.cmd` program, or of `cmd` itself, may hold on Windows."""
_INTERPRETERS = [
    (re.compile(r'(?:(?:ba|da|k|z)?sh|fish)(?:\.exe)?', re.IGNORECASE), re.compile(r'-\w*c\w*|--command')),
    (re.compile(r'(?:pythonw?[\d.]*|py)(?:\.exe)?', re.IGNORECASE), re.compile(r'-\w*[cm]\w*')),
    (re.compile(r'(?:node|bun|deno)(?:\.exe)?', re.IGNORECASE), re.compile(r'-[ep]|--eval|--print')),
    (re.compile(r'(?:ruby|perl)(?:\.exe)?', re.IGNORECASE), re.compile(r'-\w*[eE]\w*')),
    (re.compile(r'php(?:\.exe)?', re.IGNORECASE), re.compile(r'-[rBRE]')),
    (
        re.compile(r'(?:pwsh|powershell)(?:\.exe)?', re.IGNORECASE),
        re.compile(r'-(?:c|command|e|ec|encodedcommand)', re.IGNORECASE),
    ),
    (re.compile(r'lua(?:\.exe)?', re.IGNORECASE), re.compile(r'-e')),
]
"""Programs that run a script they are given, which a pinned project hook runs from a copy, each with the options
after which no word is a script, as they take inline code or a module, as with `sh -c` or `python -m`."""

HookOutcome = Literal['ok', 'blocked', 'failed', 'timeout']


@dataclass(frozen=True, kw_only=True)
class HookRun:
    """What one command did: its outcome, and its stderr or the reason it did not run."""

    outcome: HookOutcome
    stderr: str = ''


def fill(part: str, args: Mapping[str, object]) -> str:
    """`part` with each `{name}` replaced by the tool's argument `name`; one that is absent or not a scalar stays."""

    def value(match: re.Match[str]) -> str:
        found = args.get(match[1])
        return str(found) if isinstance(found, str | int | float) else match[0]

    return _PLACEHOLDER.sub(value, part)


def summary(result: object) -> str:
    """A tool result as text, cut to `RESULT_CHARS`."""
    if isinstance(result, ToolReturn):
        result = result.return_value
    return _cut(result if isinstance(result, str) else to_json(result, fallback=str).decode(), RESULT_CHARS)


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else f'{text[:limit]}...'


async def communicate(command: str | list[str], data: bytes, *, cwd: Path) -> tuple[int, bytes]:
    """Run `command` with `data` on stdin in a process group of its own; its exit code and stderr.

    Stdout is discarded. Stdin and stderr are files, not pipes, so a child the command leaves running in
    the background cannot keep it waiting. Cancelled, the whole process group is killed.
    """
    stdin, stderr = await anyio.to_thread.run_sync(_files, data)
    try:
        return await _run(command, cwd=cwd, stdin=stdin, stderr=stderr)
    finally:
        stdin.close()
        stderr.close()


def _files(data: bytes) -> tuple[IO[bytes], IO[bytes]]:
    stdin = tempfile.TemporaryFile()
    stdin.write(data)
    stdin.seek(0)
    return stdin, tempfile.TemporaryFile()


def _read(file: IO[bytes]) -> bytes:
    file.seek(0)
    return file.read()


async def _run(command: str | list[str], *, cwd: Path, stdin: IO[bytes], stderr: IO[bytes]) -> tuple[int, bytes]:
    if isinstance(command, str):
        spawning = asyncio.create_subprocess_shell(
            command, cwd=cwd, start_new_session=True, stdin=stdin, stdout=DEVNULL, stderr=stderr
        )
    else:
        program, *args = command
        executable = await anyio.to_thread.run_sync(program_executable, program)
        spawning = asyncio.create_subprocess_exec(
            executable, *args, cwd=cwd, start_new_session=True, stdin=stdin, stdout=DEVNULL, stderr=stderr
        )
    spawn = asyncio.ensure_future(spawning)
    try:
        process = await asyncio.shield(spawn)
        returncode = await process.wait()
    except BaseException:
        with anyio.CancelScope(shield=True):
            # Interrupted while it started, its start finishes first. A start that failed leaves nothing to stop,
            # and what goes on is the interrupt, not that failure.
            [started] = await asyncio.gather(spawn, return_exceptions=True)
            if isinstance(started, asyncio.subprocess.Process):
                await kill_process_tree(started)
                await started.wait()
        raise
    return returncode, await anyio.to_thread.run_sync(_read, stderr)


def _batch_refusal(command: HookCommand, argv: str | list[str], args: Mapping[str, object]) -> str | None:
    """Why a `.bat` or `.cmd` program, or `cmd` itself, on Windows cannot take a value filled into `argv`, if it cannot."""
    # Windows drops trailing dots and spaces from a file name.
    base = '' if isinstance(argv, str) else ntpath.basename(argv[0].rstrip('. ')).lower()
    if sys.platform != 'win32' or not (ntpath.splitext(base)[1] in ('.bat', '.cmd') or base in ('cmd', 'cmd.exe')):
        return None
    for name in _PLACEHOLDER.findall(' '.join(command.command[1:])):
        value = args.get(name)
        if isinstance(value, str) and not _BATCH_VALUE.fullmatch(value):
            return (
                f'The hook cannot take these arguments: {argv[0]} takes only ASCII letters, digits,'
                f' spaces and _-.:/\\@+ in a filled value, and {{{name}}} has others.'
            )
    return None


class _Unpinned(Exception):
    """Why a pinned command cannot run from a copy."""


def _copy(file: Path, contents: bytes, root: Path, copies: Path) -> Path:
    """`file` with `contents` in `copies`, with the rest of its folder so a sibling it imports or sources is there.

    A file in the project's top folder is copied alone, as its folder is the whole project.
    """
    folder = Path(os.path.normpath(file.parent))
    copies.mkdir(mode=0o700, parents=True)
    if folder == Path(os.path.normpath(root)):
        copy = copies / file.name
    else:
        shutil.copytree(folder, copies / folder.name, symlinks=True)
        _own(copies / folder.name, folder)
        copy = copies / folder.name / file.name
        copy.unlink()  # It may be a symlink, which writing would follow.
    copy.write_bytes(contents)
    copy.chmod(0o700)
    return copy


def _own(copied: Path, folder: Path) -> None:
    """Make `copied`, a copy of `folder`, writable and its relative symlinks point where the originals do.

    Writable, it takes the script and can be removed, also when `folder` is read-only.
    """
    for directory, folders, files in os.walk(copied):
        os.chmod(directory, 0o700)
        for name in (*folders, *files):
            link = Path(directory, name)
            if link.is_symlink() and not os.path.isabs(target := os.readlink(link)):
                link.unlink()
                link.symlink_to((folder / link.relative_to(copied)).parent / target)


def _approved(workspace: Path, settings: HooksSettings) -> bool:
    """Whether the project `workspace` is in still declares exactly the approved table `settings`."""
    declared = load_project_settings(workspace).plugins
    return any(
        plugin.id == PROJECT_HOOKS and HooksSettings.model_validate(plugin.settings) == settings for plugin in declared
    )


class HooksPlugin(Plugin[HooksSettings, DepsT]):
    """Run commands you configure, or a project's `hooks` table, before and after tools and turns."""

    def __init__(self, host: PluginHost[DepsT], settings: HooksSettings) -> None:
        super().__init__(host, settings)
        self.root = None if settings.project is None else Path(settings.project)
        # The approval of a project's table is saved with your settings, which every repository shares:
        # it runs only while the session's project file declares that very table.
        self.active = self.root is None or _approved(host.directory, settings)
        database = host.settings_database
        self.store = None if self.root is None or database is None else SettingsStore(database)

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        capabilities: list[AgentCapability[DepsT]] = []
        if before := self.table('before_tool'):
            hooks = Hooks[DepsT]()
            for command in before:
                hooks.on.before_tool_execute(tools=command.tools)(self._before(command))
            capabilities.append(hooks)
        if after := self.table('after_tool'):
            capabilities.append(_ReportAfterTools(self, after))
        return capabilities

    def _before(self, command: HookCommand):
        async def before_tool(
            ctx: RunContext[DepsT], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
        ) -> ValidatedToolArgs:
            payload = {'tool_name': call.tool_name, 'args': args}
            done = await self.run('before_tool', command, payload, args=args, tool=call.tool_name)
            if done.outcome == 'blocked':
                raise SkipToolExecution(done.stderr or f'A before_tool hook blocked {call.tool_name}.')
            return args

        return before_tool

    def table(self, event: HookEvent) -> list[HookCommand]:
        """The commands for `event`, or none in a session outside the project whose table this is."""
        return self.settings.commands(event) if self.active else []

    async def on_turn_start(self, event: TurnStart) -> None:
        for command in self.table('turn_start'):
            await self.run('turn_start', command, {'prompt': event.text})

    async def on_turn_end(self, event: TurnEnd) -> None:
        for command in self.table('turn_end'):
            await self.run('turn_end', command, {'prompt': event.text, 'outcome': event.outcome})

    async def run(
        self,
        event: HookEvent,
        command: HookCommand,
        fields: Mapping[str, object],
        *,
        args: Mapping[str, object] | None = None,
        tool: str | None = None,
    ) -> HookRun:
        """Run `command` with the event's JSON payload on stdin; report anything but success, never raise."""
        workspace = self.host.directory
        payload = {'event': event, 'session_id': self.host.session_id, 'cwd': str(workspace), **fields}
        configured = command.command
        argv = configured if isinstance(configured, str) else self._argv(configured, args or {})
        shown = _cut(argv if isinstance(argv, str) else ' '.join(argv), SHOWN_CHARS)
        instrumentation = agent_instrumentation.settings()
        # Filled placeholders and stderr can carry conversation content, which tracing may be told to leave out.
        content = instrumentation is not None and instrumentation.include_content
        traced = shown if content else configured if isinstance(configured, str) else ' '.join(configured)
        attributes = {'pax.hook.event': event, 'pax.hook.command': traced, 'pax.hook.tool': tool or ''}
        span_context = (
            instrumentation.tracer.start_as_current_span(f'pax hook {event}', attributes=attributes)
            if instrumentation is not None
            else nullcontext(INVALID_SPAN)
        )
        with span_context as span:
            copies = state_dir() / 'hooks' / uuid4().hex if self.root is not None and command.pin else None
            try:
                checked = await self._checked(command, argv, copies, args=args or {}, event=event)
                done = (
                    checked
                    if isinstance(checked, HookRun)
                    else await self._spawn(checked, payload, cwd=workspace, timeout=command.timeout, event=event)
                )
            finally:
                if copies is not None:
                    with anyio.CancelScope(shield=True):
                        await anyio.to_thread.run_sync(partial(shutil.rmtree, copies, ignore_errors=True))
            self._report(span, event, shown, done, tool=tool, timeout=command.timeout, content=content)
        return done

    async def _checked(
        self,
        command: HookCommand,
        argv: str | list[str],
        copies: Path | None,
        *,
        args: Mapping[str, object],
        event: HookEvent,
    ) -> HookRun | str | list[str]:
        """The refusal of a command that does not run as filled, or what to run.

        On Windows, a `.bat` or `.cmd` program, or `cmd` itself, takes only filled values that `_BATCH_VALUE`
        matches whole. A project file the command runs, by `command_files`, runs only with the bytes
        `/plugins enable` approved. The approval is read each time, so `/plugins enable` takes effect at once.
        An argv's project program or script runs from a private copy of the bytes checked, made in `copies`.
        Like an argument the OS cannot take, a refusal stops a `before_tool` call, so editing a guard does not skip it.
        """
        refused: HookOutcome = 'blocked' if event == 'before_tool' else 'failed'
        if (batch := _batch_refusal(command, argv, args)) is not None:
            return HookRun(outcome=refused, stderr=batch)
        if self.root is None:
            return (
                HookRun(outcome=refused, stderr="pin works only in a project's hooks table.") if command.pin else argv
            )
        try:
            checked = await anyio.to_thread.run_sync(self._verified, command, argv, self.root, copies)
        except _Unpinned as exc:
            return HookRun(outcome=refused, stderr=f'The hook is pinned, but {exc}.')
        except OSError as exc:
            return HookRun(outcome=refused, stderr=f'The hook could not be copied to run: {exc}')
        if not isinstance(checked, Path):
            return checked
        return HookRun(
            outcome=refused,
            stderr=f'{checked} is not as you approved it; run /plugins enable {PROJECT_HOOKS} to approve it as it is now.',
        )

    def _verified(
        self, command: HookCommand, argv: str | list[str], root: Path, copies: Path | None
    ) -> Path | str | list[str]:
        """The first project file `command`, run as `argv`, runs without the contents `/plugins enable` approved.

        Else what to run, by `_pinned` when pinned, with `copies` set. A word the tool call filled is the call's, such as a file it edits, so only
        words left as written count.
        """
        configured = command.command
        if isinstance(configured, list):
            configured = [configured[0], *(word for word, run in zip(configured[1:], argv[1:]) if word == run)]
        approved: dict[Path, bytes] = {}
        for path in command_files(configured, root, self.host.directory):
            try:
                contents = read_regular_file(path)
            except OSError:
                return path
            digest = hashlib.sha256(contents).hexdigest()
            if self.store is None or self.store.approved_sha256(path, HOOKS_FACTORY) != digest:
                return path
            approved[path] = contents
        return argv if isinstance(argv, str) or copies is None else self._pinned(command, argv, approved, root, copies)

    def _pinned(
        self, command: HookCommand, argv: list[str], approved: Mapping[Path, bytes], root: Path, copies: Path
    ) -> Path | list[str]:
        """`argv` running its program or script from a copy of the `approved` bytes, so a later write does not run.

        The script is an `_INTERPRETERS` program's first word as written naming an approved file, before an option
        taking inline code, and `_copy` puts the copy in the new folder `copies`. A script whose approved file was
        missing at the check is returned to refuse; with nothing to pin, or a symlink, `_Unpinned` is raised.
        """
        if Path(argv[0]) in approved:
            index, path = 0, Path(argv[0])
        elif index := self._script(command.command[1:], argv):
            path = self.host.directory / argv[index]
        else:
            raise _Unpinned('it runs no project program or script Pax can copy')
        if path not in approved:
            return path
        if path.is_symlink():
            # A copy of a link's folder is not its target's, where an interpreter would look for imports.
            raise _Unpinned(f'{path} is a symlink: pin the file it points to')
        return [*argv[:index], str(_copy(path, approved[path], root, copies)), *argv[index + 1 :]]

    def _script(self, written: Sequence[str], argv: list[str]) -> int:
        """The index in `argv` of the approved script its `_INTERPRETERS` program runs, as `_pinned` says; else 0."""
        name = ntpath.basename(argv[0])
        inline = next((inline for program, inline in _INTERPRETERS if program.fullmatch(name)), None)
        if inline is None:
            return 0
        for index, (word, run) in enumerate(zip(written, argv[1:]), 1):
            if inline.fullmatch(word):
                return 0
            path = self.host.directory / word
            if word == run and self.store is not None and self.store.approved_sha256(path, HOOKS_FACTORY) is not None:
                return index
        return 0

    def _argv(self, argv: list[str], args: Mapping[str, object]) -> list[str]:
        """The arguments after the program with placeholders filled, so tool arguments never choose the program.

        A project's relative program path, such as `./scripts/x.sh`, is taken from the project root.
        """
        program, *rest = argv
        if self.root is not None:
            program = project_program(program, self.root)
        return [program, *(fill(part, args) for part in rest)]

    @staticmethod
    async def _spawn(
        argv: str | list[str], payload: Mapping[str, object], *, cwd: Path, timeout: float, event: HookEvent
    ) -> HookRun:
        try:
            with anyio.fail_after(timeout):
                returncode, raw = await communicate(argv, to_json(payload, fallback=str), cwd=cwd)
        except TimeoutError:
            return HookRun(outcome='timeout')
        except (OSError, ValueError) as exc:
            if isinstance(exc, OSError) and exc.errno != errno.E2BIG:
                return HookRun(outcome='failed', stderr=str(exc))
            # A command or filled argument the OS cannot take: one with a NUL byte, or one past the length limit.
            # The model chooses tool arguments, so a guard it could skip that way stays closed.
            blocked = event == 'before_tool'
            return HookRun(
                outcome='blocked' if blocked else 'failed', stderr=f'The hook cannot take these arguments: {exc}'
            )
        stderr = raw.decode(errors='replace').strip()
        if returncode == 0:
            return HookRun(outcome='ok', stderr=stderr)
        if returncode == BLOCK and event == 'before_tool':
            return HookRun(outcome='blocked', stderr=stderr)
        return HookRun(outcome='failed', stderr=stderr or f'exit code {returncode}')

    def _report(
        self,
        span: Span,
        event: HookEvent,
        shown: str,
        done: HookRun,
        *,
        tool: str | None,
        timeout: float,
        content: bool,
    ) -> None:
        """Record the outcome on the span, and print anything but success."""
        span.set_attribute('pax.hook.outcome', done.outcome)
        if done.outcome == 'ok':
            return
        if done.outcome == 'blocked':
            headline = f'{event} hook blocked {tool}'
            message = f'{headline}: {done.stderr or shown}'
        elif done.outcome == 'timeout':
            headline = f'{event} hook timed out after {timeout:g}s'
            message = f'{headline}: {shown}'
        else:
            headline = f'{event} hook failed'
            message = f'{headline}: {shown}: {done.stderr}'
        span.set_status(StatusCode.ERROR, message if content else headline)
        self.host.warn(message)
        self.host.console.print()


@dataclass
class _ReportAfterTools(AbstractCapability[DepsT]):
    """Run a table's `after_tool` commands, which report a call's outcome and never stop it.

    Not a `Hooks`: code mode leaves the workspace unmounted with any `Hooks` bound, because which tools
    one checks can't be read before the run, and a table that only reports stops nothing `pathlib` could skip.
    """

    plugin: HooksPlugin[DepsT]
    commands: Sequence[HookCommand]

    async def after_tool_execute(
        self,
        ctx: RunContext[DepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        payload = {'tool_name': call.tool_name, 'args': args, 'result': summary(result)}
        for command in self.commands:
            if command.tools is None or call.tool_name in command.tools:
                await self.plugin.run('after_tool', command, payload, args=args, tool=call.tool_name)
        return result
