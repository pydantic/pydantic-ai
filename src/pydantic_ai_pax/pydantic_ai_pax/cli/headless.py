"""One-shot CLI execution without terminal input or stream rendering."""

import os
import re
import sys
from collections.abc import AsyncGenerator, Collection, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypeVar, cast

from anyio import CancelScope
from pydantic_core import to_json
from rich.console import Console

from pydantic_ai.agent import AbstractAgent
from pydantic_ai.usage import UsageLimits
from pydantic_ai_pax.app import create_stock_agent as create_agent
from pydantic_ai_pax.cli.cli import OutputFormat
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS, STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.errors import error_message
from pydantic_ai_pax.plugins import SessionEndReason, TurnEnd, TurnStart
from pydantic_ai_pax.plugins.compatibility import AGENT_OWNER, agent_skip_notice
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.plugins.process_plugins import handling
from pydantic_ai_pax.runtime.imported_sessions import ImportSource
from pydantic_ai_pax.runtime.launch import launch_session_id
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.workspace_trust import undecided_notice
from pydantic_ai_pax.ui.rendering.tool_output import terminal_plain_text

DepsT = TypeVar('DepsT')


@asynccontextmanager
async def no_screen() -> AsyncGenerator[None]:
    """Fail before a cooperating plugin can open a terminal widget."""
    raise RuntimeError('User interaction is unavailable in headless mode')
    yield  # pragma: no cover -- async context manager protocol.


def _report_pending(project: ProjectSettings) -> None:
    """Name the project settings left out on stderr: nobody is at a prompt to approve them, and stdout is the answer."""
    if project.pending_notice is not None:
        print(project.pending_notice, file=sys.stderr)


def _resume_warning(notice: str) -> str | None:
    """The notice line that carries a warning (an interrupted restore or an automatic fork), else `None`.

    `--fork-session` appends the fork notice on its own line, so check each line.
    Match a line's ending, never its middle: the session title sits there, and any text can appear in it.
    """
    for line in notice.splitlines():
        if line.endswith(('No tools were replayed.', 'may still change files.', 'will be denied.')):
            return line
    return None


async def run_headless(
    *,
    text: str,
    settings: Settings,
    store: SettingsStore,
    project: ProjectSettings,
    resume: str | None = None,
    resume_from: ImportSource | None = None,
    agent: AbstractAgent[DepsT, object] | None = None,
    deps: DepsT = None,
    session_id: str | None = None,
    fork_session: bool = False,
    only_plugins: Collection[str] | None = None,
    output_format: OutputFormat = 'text',
    launch_plugins: Sequence[str] = (),
    agent_folder: Path | None = None,
) -> int:
    """Print only the final answer; preserve sessions and report failures on stderr.

    `resume_from` imports the `resume` session from Claude Code or Codex first.

    A supplied `agent` runs with `deps` and without plugins unless `only_plugins` is passed (pass
    `only_plugins=()` with `launch_plugins` to load only the launched ones, as `pax --agent ... -x NAME` does).
    `resume`, `session_id`, `fork_session`, `only_plugins`, and `launch_plugins` work as for `chat`, except that
    `resume` needs an ID.
    Restore warnings (interruption, automatic fork) print on stderr; stdout stays answer-only.

    `output_format='text'` prints a `str` output as is and any other output as JSON;
    `'json'` prints `{"output": ...}` for any output.
    """
    if resume == '':
        # The browser needs a terminal, which a headless run has none of.
        raise ValueError('A headless run needs an explicit `resume` (`--resume SESSION-ID`)')
    session_id = launch_session_id(resume=resume, session_id=session_id, fork=fork_session)
    _report_pending(project)
    own_agent = agent is not None
    load_plugins = not own_agent or only_plugins is not None
    # The stock agent takes no deps, and `deps` is `None` without an `agent`.
    agent = cast('AbstractAgent[DepsT, object]', create_agent()) if agent is None else agent
    if settings.model is None and agent.model is None:
        raise ValueError('Choose a model with -m PROVIDER:NAME')
    reason: SessionEndReason = 'error'
    with open(os.devnull, 'w', encoding='utf-8') as sink:
        shell = create_shell(
            agent,
            deps=deps,
            plugins=(),
            usage_limits=UsageLimits(request_limit=settings.request_limit),
            console=Console(file=sink, force_terminal=False),
            settings=settings,
            store=store,
            builtin_plugins=DEFAULT_PLUGINS if own_agent else STOCK_PLUGINS,
            project=project,
            headless=True,
            load_plugins=load_plugins,
            only_plugins=only_plugins,
            agent_folder=agent_folder,
            launch_plugins=launch_plugins,
        )
        # Nobody is asked in a headless run, so a folder you never decided about stays untrusted.
        if (notice := undecided_notice(shell.session.trust)) is not None:
            print(notice, file=sys.stderr)
        async with shell.process, agent:
            with shell.screen.bound(no_screen):  # pragma: no branch -- bound never suppresses exceptions.
                try:
                    # Restore first, so plugins start with the conversation the user asked for.
                    if resume is not None or session_id is not None:
                        notice = await shell.sessions.start(
                            resume=resume,
                            resume_from=resume_from,
                            session_id=session_id,
                            fork=fork_session,
                            defer_notify=True,
                            unattended=True,
                        )
                        if warning := _resume_warning(notice):
                            print(warning, file=sys.stderr)
                    with shell.loader.starting():
                        await _load_plugins(shell.loader)
                    # Now that observability has subscribed and plugins have loaded.
                    await shell.sessions.finish_start()
                    start = TurnStart(text=text)
                    ended = TurnEnd(text=text, outcome='cancelled')
                    with handling(shell.live_session):
                        try:
                            ended = await shell.run_turn(start, headless=True)
                        finally:
                            with CancelScope(shield=True):
                                await shell.loader.fire(ended)
                    if ended.outcome != 'completed':
                        if ended.error is not None:
                            raise ended.error
                        raise RuntimeError(start.cancel_reason or 'Turn cancelled by a plugin')
                    assert ended.result is not None
                    answer = _answer(ended.result.output, output_format, tty=sys.stdout.isatty())
                    reason = 'exit'
                except Exception as exc:  # noqa: BLE001 -- CLI boundary, stdout must remain answer-only.
                    Console(stderr=True).print(
                        _tty_text(error_message(exc), tty=sys.stderr.isatty()), markup=False, highlight=False
                    )
                    return 1
                finally:
                    with CancelScope(shield=True):  # pragma: no branch -- this scope is never cancelled.
                        await shell.close(reason)
    print(answer)
    return 0


def _tty_text(text: str, *, tty: bool) -> str:
    """Escape control characters only when writing to a terminal, keeping raw output for pipes."""
    return terminal_plain_text(text) if tty else text


def _answer(output: object, output_format: OutputFormat, *, tty: bool) -> str:
    """What stdout holds: scripts can parse a structured output, where `str()` would print its repr."""
    if output_format == 'text' and isinstance(output, str):
        return _tty_text(output, tty=tty)
    answer = to_json({'output': output} if output_format == 'json' else output, fallback=str).decode()
    # JSON already escapes C0. Use JSON escapes for DEL and C1 too, so the value round-trips.
    return re.sub(r'[\x7f-\x9f]', lambda m: f'\\u{ord(m[0]):04x}', answer) if tty else answer


async def _load_plugins(loader: SessionPlugins[DepsT]) -> None:
    """Load every enabled or launched plugin but `ask_user`, skipping one the agent or an earlier plugin includes."""
    # Skip before activation, even when a saved declaration overrides the built-in.
    for entry in loader.registration_order():
        if not loader.wanted(entry) or entry.name == 'ask_user':
            continue
        # Read afresh: a plugin loaded earlier in this loop may include this one.
        current = next(other for other in loader.entries() if other.name == entry.name)
        if current.included_in is None:
            await loader.load(entry.name, reason='startup')
        elif current.included_in == AGENT_OWNER:
            print(agent_skip_notice(entry.name), file=sys.stderr)
