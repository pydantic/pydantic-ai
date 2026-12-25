"""CLI settings resolution and interactive application startup."""

import argparse
import asyncio
import difflib
import gc
import json
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, TypeAlias, get_args

from pydantic_ai_pax.cli import config_env
from pydantic_ai_pax.dotenv_loading import load_launch_dotenv, loading_after_trust, untrusted_notice
from pydantic_ai_pax.runtime.launch import launch_session_id
from pydantic_ai_pax.ui.rendering.splash import Splash
from pydantic_ai_pax.ui.stderr_relay import relay_stderr

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from pydantic import JsonValue

    from pydantic_ai.agent import AbstractAgent
    from pydantic_ai_pax.cli.self_update import Relaunch, WebHandoff
    from pydantic_ai_pax.config import UpdateChannel
    from pydantic_ai_pax.config.managed import LaunchSettings
    from pydantic_ai_pax.config.settings_store import SettingsStore
    from pydantic_ai_pax.runtime.imported_sessions import ImportSource
    from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust
    from pydantic_ai_pax.runtime.worktrees import Worktree

OutputFormat: TypeAlias = Literal['text', 'json']
"""How a headless run prints its answer; here rather than in the heavier `headless` module, which `--output-format` needs."""
_SUBCOMMANDS = ('acp', 'config', 'plugins', 'sessions', 'update')
"""First positional arguments that name a subcommand; any other first positional starts a prompt."""
_RELAUNCH_WORKTREE = 'PAX_RELAUNCH_WORKTREE'
_LEGACY_RELAUNCH_WORKTREE = 'CLAI_RELAUNCH_WORKTREE'
"""Carries a removable checkout's launch `HEAD` across `/update`; an environment variable, so older builds ignore it."""
_RELAUNCH_WORKSPACE = 'PAX_RELAUNCH_WORKSPACE'
_LEGACY_RELAUNCH_WORKSPACE = 'CLAI_RELAUNCH_WORKSPACE'
"""Carries across `/update` the directory a terminal session moved to, so the new build's session starts there."""
_RELAUNCH_ONLY = 'PAX_RELAUNCH_ONLY'
_LEGACY_RELAUNCH_ONLY = 'CLAI_RELAUNCH_ONLY'
"""Carries across `/update` the plugins a `--minimal` or `--agent -x` launch may load, one per line, with those enabled since."""
_RELAUNCH_DATABASE_AS_TYPED = 'PAX_RELAUNCH_DATABASE_AS_TYPED'
"""Carries across `/update` the `--database` path as typed, only to keep it protected: `--database` stays the resolved path."""
_RELAUNCH_LAUNCH_FOLDER = 'PAX_RELAUNCH_LAUNCH_FOLDER'
"""The directory Pax was launched in, kept when `/update` restarts it in another one."""

_CURLY_SINGLE_QUOTES = frozenset('\u2018\u2019\u201a\u201b')
"""PowerShell's curly single quotes, the other `single-quote-character` productions of its language specification."""
_MISREAD_IN_SINGLE_QUOTES = frozenset("'\\!") | _CURLY_SINGLE_QUOTES
"""Characters that still mean something to bash, zsh, POSIX sh, fish, tcsh or PowerShell inside single quotes.

An apostrophe ends the string, fish reads a backslash before one as an escape, tcsh runs history substitution on
`!`, and PowerShell closes the string at a curly single quote. Every other character is literal there.
"""
_MISREAD_IN_DOUBLE_QUOTES = frozenset('"%$`!\u201c\u201d\u201e')
"""Characters that still mean something to cmd or PowerShell inside double quotes.

The last three are PowerShell's curly double quotes, the other `double-quote-character` productions of its
language specification beside the ASCII one: each closes a string an ASCII `"` opened.
"""
_BARE_ARGUMENT = re.compile(r'(?!-(?!-))[\w./:\\-]+', re.ASCII)
"""Arguments no target shell treats specially: ASCII letters, digits and `_ . / : \\ -`, not starting with a single `-`.

`shlex.join`'s wider set does not hold: zsh expands a leading `=`, and PowerShell splats `@`, makes an array from `,`
and splits a word such as `-a.b` at its dot.
"""


_RELAUNCH_WEB = 'PAX_RELAUNCH_WEB'
_LEGACY_RELAUNCH_WEB = 'CLAI_RELAUNCH_WEB'
"""Carries the web UI's port and token across `/update`, so its open pages reconnect.

In the environment, which only you can read, rather than on the command line `ps` shows every user.
"""


def _env_model() -> str | None:
    return os.getenv('PAX_MODEL') or os.getenv('CLAI_MODEL')


def _pop_env(name: str, legacy: str) -> str | None:
    """Pop `name` and its `legacy` fallback from `os.environ`, preferring `name`."""
    value = os.environ.pop(name, None)
    fallback = os.environ.pop(legacy, None)
    return value if value is not None else fallback


def _list_live_sessions(*, as_json: bool = False) -> None:
    from pydantic_ai_pax.runtime.live_registry import ControlProtocolError, SessionsStatus, SessionStatusEntry, listing
    from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

    if sys.platform == 'win32':
        raise SystemExit('`pax sessions` requires Unix sockets.')
    try:
        sessions = [session for record in asyncio.run(listing()) for session in record.sessions]
    except (ControlProtocolError, OSError) as exc:
        raise SystemExit(terminal_text(str(exc), keep='')) from exc
    if as_json:
        print(SessionsStatus(sessions=[SessionStatusEntry.from_live(entry) for entry in sessions]).dump_json())
        return
    prefixes = _unique_prefixes({session.id for session in sessions})
    if sessions:
        print('ID\tName\tStatus\tTitle\tWorkspace')
        for session in sessions:
            fields = (prefixes[session.id], session.name, session.status, session.title, session.workspace)
            print('\t'.join(terminal_text(value, keep='') for value in fields))
    else:
        print('No live sessions.')


async def _live_target(target: str) -> tuple[Path, str]:
    """The socket of the one live session `target` names by ID prefix or conversation ID, and the ID to send to.

    A conversation ID stays the target, so a session that resumed another conversation meanwhile refuses it.
    """
    from pydantic_ai_pax.runtime.live_registry import ControlProtocolError, listing

    matches = [
        (record, session)
        for record in await listing()
        for session in record.sessions
        if target and (session.id.startswith(target) or session.conversation_id == target)
    ]
    if len(matches) != 1:
        raise ControlProtocolError(
            f'{"Several live sessions match" if matches else "No live session matches"} {target!r}'
        )
    record, session = matches[0]
    return Path(record.socket), target if target == session.conversation_id else session.id


def _sender(name: str) -> str:
    if not 1 <= len(name) <= 64:
        raise argparse.ArgumentTypeError('a sender name is 1-64 characters')
    return name


def _send_to_live_session(arguments: list[str]) -> None:
    """`pax sessions send TARGET TEXT`: message a live session, whose model reads it as a peer's words."""
    from pydantic_ai_pax.runtime.live_registry import ControlProtocolError, SendRequest, request
    from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

    parser = argparse.ArgumentParser(
        prog='pax sessions send',
        description="Message a live session. Its model reads the message as a peer's words, never as its user's.",
    )
    parser.add_argument('target', help='A session ID prefix, as `pax sessions` lists it, or its conversation ID')
    parser.add_argument('text', help='The message; - reads it from stdin')
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument(
        '--steer', action='store_true', help='Deliver it to a running turn at its next model request (the default)'
    )
    timing.add_argument(
        '--when-idle',
        action='store_true',
        help='Deliver it only when the running turn would end, not at its next request',
    )
    parser.add_argument(
        '--as',
        dest='sender',
        default='cli',
        type=_sender,
        help='The name the message is from, 1-64 characters (default: cli)',
    )
    args = parser.parse_args(arguments)
    if sys.platform == 'win32':
        raise SystemExit('`pax sessions` requires Unix sockets.')
    text = sys.stdin.read().rstrip('\n') if args.text == '-' else args.text

    async def send() -> str:
        socket, target = await _live_target(args.target)
        frame = SendRequest(session=target, text=text, sender=args.sender, steer=not args.when_idle)
        reply = await request(socket, frame)
        return reply.delivered if reply.waiting_for is None else f'{reply.delivered}, waiting for {reply.waiting_for}'

    try:
        print(terminal_text(asyncio.run(send()), keep=''))
    except (ControlProtocolError, OSError, ValueError) as exc:
        raise SystemExit(terminal_text(str(exc), keep='')) from exc


def _prune_sessions(arguments: list[str], *, settings: Path | None) -> None:
    """`pax sessions prune --older-than DAYS`: delete the step data of runs that finished more than DAYS ago.

    The sessions are the ones beside the `settings` database, where Pax opens them.
    """
    from datetime import UTC, datetime, timedelta

    from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
    from pydantic_ai_pax.config.settings_store import SettingsStore

    parser = argparse.ArgumentParser(
        prog='pax sessions prune',
        description='Delete the step checkpoints, events and tool effects of runs, delegated ones included, '
        'that finished more than DAYS ago. Saved conversations stay resumable, but conversation search no longer '
        'finds messages compaction dropped from those runs, or their mid-run steps.',
    )
    parser.add_argument('--older-than', metavar='DAYS', type=_days, required=True)
    parser.add_argument('--database', type=Path, default=settings, help='Settings database the sessions are beside')
    args = parser.parse_args(arguments)
    store = SqliteSessionStore(database=SettingsStore(args.database).path.with_name('sessions.db'))
    pruned = asyncio.run(store.prune_runs(finished_before=datetime.now(UTC) - timedelta(days=args.older_than)))
    runs = 'run' if pruned == 1 else 'runs'
    print(f'Deleted the step data of {pruned} finished {runs}. Run `VACUUM` with every Pax closed to shrink the file.')


def _days(value: str) -> int:
    if not value.isdigit() or int(value) > 36500:
        raise argparse.ArgumentTypeError('DAYS is a whole number of days, from 0 to 36500')
    return int(value)


def _compact_sessions(arguments: list[str], *, settings: Path | None) -> None:
    """`pax sessions compact`: store the repeated parts of old step checkpoints once, as newer ones do.

    Stores the history and long instructions that checkpoints saved before Pax 0.81 kept inline, then rewrites
    earlier full-reference snapshots of a run into deltas of later ones. The sessions are the ones beside the
    `settings` database, where Pax opens them.
    """
    import sqlite3

    from pydantic_ai_harness.step_persistence import SqliteStepStore
    from pydantic_ai_pax.config.settings_store import SettingsStore
    from pydantic_ai_pax.runtime.sessions_db import is_lock_error

    parser = argparse.ArgumentParser(
        prog='pax sessions compact',
        description='Shrink the step checkpoints Pax saved in sessions.db before they were stored compactly: store '
        "each old checkpoint's messages once, and rewrite earlier snapshots of a run as deltas of later ones. "
        'Sessions keep running meanwhile.',
    )
    parser.add_argument('--database', type=Path, default=settings, help='Settings database the sessions are beside')
    database = SettingsStore(parser.parse_args(arguments).database).path.with_name('sessions.db')
    store = SqliteStepStore(database=database, media_store=None)
    try:
        inline = asyncio.run(store.compact_inline_snapshots()) if database.exists() else 0
        deltas = asyncio.run(store.compact_snapshot_deltas()) if database.exists() else 0
    except sqlite3.OperationalError as exc:
        if not is_lock_error(exc):
            raise
        raise SystemExit(f'{database} stayed locked by another Pax; run it again to compact the rest.') from exc
    reported: list[str] = []
    if inline:
        reported.append(f'Stored checkpoints and messages compacted: {inline}.')
    if deltas:
        reported.append(f'Snapshots rewritten as deltas of later ones: {deltas}.')
    if not reported:
        print('Nothing to compact.')
        return
    print(
        ' '.join(reported) + ' To return the freed space to the disk, close every Pax and run '
        f"`sqlite3 sessions.db 'VACUUM'` in {database.parent}."
    )


def _unique_prefixes(identifiers: set[str]) -> dict[str, str]:
    """The shortest prefix of each ID, from eight characters up, that no other ID shares."""
    prefixes: dict[str, str] = {}
    for identifier in identifiers:
        length = min(8, len(identifier))
        while length < len(identifier) and any(
            other != identifier and other.startswith(identifier[:length]) for other in identifiers
        ):
            length += 1
        prefixes[identifier] = identifier[:length]
    return prefixes


def run(*, splash: Splash | None = None) -> None:
    """Parse explicit overrides without replacing persisted preferences."""
    parser = argparse.ArgumentParser(description='Pax: streaming Pydantic AI terminal')
    _add_resume_flags(parser)
    parser.add_argument(
        '--session-id',
        metavar='UUID',
        help='Start the new session under this ID, or with --fork-session, save the copy under it',
    )
    parser.add_argument(
        '--fork-session',
        action='store_true',
        help=(
            'With --resume or --continue, continue in a copy of the session under a new ID, leaving the original as it was'
        ),
    )
    parser.add_argument(
        '--worktree',
        '-w',
        nargs='?',
        const='',
        metavar='NAME',
        help='Start in a Git worktree, reopening NAME if it exists; omit NAME to generate one',
    )
    parser.add_argument(
        '-a',
        '--agent',
        metavar='MODULE:ATTR|FILE',
        help=(
            'Chat with an existing Pydantic AI Agent instance, e.g. pydantic_ai.main:my_cool_agent, with the '
            'agent and deps a zero-argument function returns as (agent, deps), or with a YAML or JSON agent spec '
            'file such as agent.yml; loads no plugins unless -x names them (with --web, also web), '
            "and keeps the agent's model unless -m is given"
        ),
    )
    parser.add_argument('-m', '--model', help='Provider-qualified model name')
    parser.add_argument(
        '--minimal',
        action='store_true',
        help=(
            'Load only the coding tools, ask_user, and saved sessions for this launch, whatever plugins are enabled; '
            '/plugins enable loads more'
        ),
    )
    parser.add_argument(
        '-x',
        '--plugin',
        action='append',
        default=[],
        metavar='NAME',
        help=(
            'Load this plugin for this launch only, even if it is disabled; repeat for more; nothing is saved. '
            'With --agent, these are the only plugins loaded'
        ),
    )
    parser.add_argument(
        '-p',
        '--prompt',
        nargs='?',
        const='-',
        metavar='TEXT',
        help='Run one prompt without interaction and print only the answer; no TEXT, or -, reads it from stdin',
    )
    parser.add_argument(
        '--output-format',
        choices=get_args(OutputFormat),
        help=(
            'With a prompt, print the answer as text (the default; output that is not a string prints as JSON) '
            'or as a JSON object with an "output" key'
        ),
    )
    parser.add_argument(
        '--web',
        action='store_true',
        help='(alpha) Drive Pax from a local web UI instead of the terminal prompt; prints the address and opens it',
    )
    parser.add_argument(
        '--port',
        type=int,
        metavar='PORT',
        help='With --web, listen on PORT for this launch instead of the saved port; 0 picks a free one',
    )
    parser.add_argument(
        '--token-file',
        type=Path,
        metavar='PATH',
        help=(
            "With --web, read this launch's access token from PATH, a file only you can read, instead of making one; "
            'the address printed leaves it out and no browser opens'
        ),
    )
    parser.add_argument(
        '--update',
        action='store_true',
        help='Install the newest Pax from the updates.channel setting with uv, then exit',
    )
    parser.add_argument(
        '--login',
        nargs='?',
        const='',
        metavar='NAME[@PROFILE]',
        help='Sign in to NAME, or pick a sign-in, then exit; also after acp, which ACP clients run to sign in',
    )
    parser.add_argument(
        '--stock',
        action='store_true',
        help='With acp, serve the stock agent alone without saved or drop-in plugins',
    )
    parser.add_argument('--version', action='store_true', help='Print the installed Pax version and exit')
    parser.add_argument('--request-limit', type=int)
    parser.add_argument('--database', type=Path, help='Settings database location')
    parser.set_defaults(database_as_typed=())
    parser.add_argument(
        'command',
        nargs='?',
        metavar='PROMPT',
        help='Run PROMPT, and any words after it, as -p does; acp, config, plugins, sessions, and update are subcommands',
    )
    parser.add_argument('--relaunch-only', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('arguments', nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = _parse_args(parser)
    if args.version:
        # Like argparse's own `version` action, this wins over every other argument.
        print(_version())
        return
    _resume_source(args)
    _validate_args(args, parser)
    if args.command == 'sessions':
        if args.arguments[:1] == ['prune']:
            _prune_sessions(args.arguments[1:], settings=args.database)
        elif args.arguments[:1] == ['compact']:
            _compact_sessions(args.arguments[1:], settings=args.database)
        elif args.arguments[:1] == ['send']:
            _send_to_live_session(args.arguments[1:])
        else:
            _list_live_sessions(as_json=args.arguments == ['--json'])
        return
    _launch(args, parser, splash)


def _only_plugins(args: argparse.Namespace, *, handed_over: str | None) -> frozenset[str] | None:
    """The plugins a `--minimal` or `--agent -x` launch loads, with `web` for `--web`; `None` loads every enabled one.

    `handed_over` is what the build before `/update` let in since its own launch, as `_RELAUNCH_ONLY` holds it.
    """
    if args.minimal:
        from pydantic_ai_pax.config.builtins import MINIMAL_PLUGINS

        only: frozenset[str] = MINIMAL_PLUGINS | {'web'} if args.web else MINIMAL_PLUGINS
    elif args.agent is not None and (args.plugin or args.relaunch_only):
        only = frozenset({'web'}) if args.web else frozenset()
        if not args.relaunch_only:  # Only an `/update` relaunch hands plugins over, never an ambient `.env`.
            return only
    else:
        return None
    return only | {name for name in (handed_over or '').splitlines() if name}


def _agent_folder(args: argparse.Namespace) -> Path | None:
    """Where `--agent` is imported: a `LocalWorkspace('.')` it builds stays there when `--resume` moves Pax."""
    return None if args.agent is None else Path.cwd().resolve()


def _import_agent(args: argparse.Namespace) -> 'tuple[AbstractAgent[object, object] | None, object, str | None]':
    """The `--agent` agent, its deps and its spec file's model name."""
    if args.agent is None:
        return None, None, None
    from pydantic_ai_pax.cli.agent_import import import_agent

    imported = import_agent(args.agent)
    return imported.agent, imported.deps, imported.spec_model


def _launch(args: argparse.Namespace, parser: argparse.ArgumentParser, splash: Splash | None) -> None:
    """Run the parsed command, or start the session it asks for."""
    try:
        with _frozen_imports(enabled=splash is not None):
            from pydantic_ai.usage import UsageLimits
            from pydantic_ai_pax.app import chat, create_stock_agent as create_agent
            from pydantic_ai_pax.cli.self_update import Relaunch, hold_environment
            from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS, STOCK_PLUGINS
            from pydantic_ai_pax.config.project_settings import load_project_settings
            from pydantic_ai_pax.config.settings_store import SettingsStore
            from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust
            from pydantic_ai_pax.runtime.worktrees import offer_worktree_cleanup
    finally:
        if splash is not None:
            splash.stop()
    _resolve_paths(args)
    _held = hold_environment()  # Open until exit, so `/update` elsewhere does not replace the code this one runs.
    # Popped so tools and later launches never see them, and the model never reads the web token.
    relaunched = _pop_env(_RELAUNCH_WORKTREE, _LEGACY_RELAUNCH_WORKTREE)
    served = _web_handoff(_pop_env(_RELAUNCH_WEB, _LEGACY_RELAUNCH_WEB))
    moved_to = _pop_env(_RELAUNCH_WORKSPACE, _LEGACY_RELAUNCH_WORKSPACE)
    handed_only = _pop_env(_RELAUNCH_ONLY, _LEGACY_RELAUNCH_ONLY)
    worktree = launched = launch_folder = store = None
    resumable: list[tuple[str, Path]] = []
    try:
        store = SettingsStore(args.database, typed_paths=args.database_as_typed)
        store.path = store.path.resolve()
        # Read before the `.env` loads, so nothing in it can change which decision is read.
        launch_trust = WorkspaceTrust.saved(store, Path.cwd())
        dotenv_after_trust = _load_launch_dotenv(args, Path.cwd(), launch_trust)
        if _ran_without_a_session(args, store):
            return
        if args.command:
            print(_run_command(args, store))
            return
        if args.update:
            # `updates.channel` is user-only, so the project file here is not read.
            raise SystemExit(asyncio.run(_update(store.load().update_channel)))
        agent_folder = _agent_folder(args)
        # Where the shell that runs the resume command is, also after `/update` restarted Pax elsewhere.
        launch_folder = os.environ.pop(_RELAUNCH_LAUNCH_FOLDER, str(Path.cwd().resolve()))
        agent, deps, spec_model = _import_agent(args)
        worktree = _enter_launch_directory(args, store=store, moved_to=moved_to)
        project = load_project_settings(Path.cwd(), store=store)
        _continue_session(args, store)
        model = args.model or _env_model() or spec_model
        settings_for = _settings_for(
            store,
            model=model,
            request_limit=args.request_limit,
            agent=agent is not None,
            # Keep the agent's own model over saved, project, and default ones; only -m or PAX_MODEL replaces it.
            agent_model=agent is not None and agent.model is not None and not model,
        )
        settings = settings_for(project)
        only_plugins = _only_plugins(args, handed_over=handed_only)
        if args.prompt is not None:
            from pydantic_ai_pax.cli.headless import run_headless

            raise SystemExit(
                asyncio.run(
                    run_headless(
                        text=args.prompt,
                        output_format=args.output_format or 'text',
                        settings=settings,
                        store=store,
                        project=project,
                        resume=args.resume,
                        resume_from=args.resume_from,
                        agent=agent,
                        deps=deps,
                        session_id=args.session_id,
                        fork_session=args.fork_session,
                        only_plugins=only_plugins,
                        launch_plugins=args.plugin,
                        agent_folder=agent_folder,
                    )
                )
            )
        if args.web:
            from rich.console import Console

            from pydantic_ai_pax.cli.web import run_web

            asyncio.run(
                run_web(
                    settings_for=settings_for,
                    store=store,
                    project=project,
                    console=Console(force_terminal=False, highlight=False),
                    agent=agent,
                    deps=deps,
                    resume=args.resume,
                    resume_from=args.resume_from,
                    session_id=args.session_id,
                    fork_session=args.fork_session,
                    port=args.port,
                    token=None if args.token_file is None else read_token(args.token_file),
                    restart=served,
                    only_plugins=only_plugins,
                    launch_plugins=args.plugin,
                    agent_folder=agent_folder,
                )
            )
            return
        # `chat` relays stderr itself; this also covers the `git` calls around it.
        with relay_stderr(), loading_after_trust(dotenv_after_trust):
            # Before the session, so commits made during it count as changes on exit.
            launched = worktree or _launched_worktree(relaunched=relaunched)
            try:
                launch = partial(
                    chat,
                    usage_limits=UsageLimits(request_limit=settings.request_limit),
                    settings=settings,
                    store=store,
                    builtin_plugins=DEFAULT_PLUGINS if args.agent else STOCK_PLUGINS,
                    project=project,
                    resume=args.resume,
                    resume_from=args.resume_from,
                    load_plugins=agent is None or only_plugins is not None,
                    session_id=args.session_id,
                    fork_session=args.fork_session,
                    worktree=worktree,
                    web=served,
                    settings_for=settings_for,
                    only_plugins=only_plugins,
                    launch_plugins=args.plugin,
                    agent_folder=agent_folder,
                    on_resumable_exit=lambda session_id, folder: resumable.append((session_id, folder)),
                )
                # Two calls, so each agent is typed with the deps it gets: the stock agent takes none.
                asyncio.run(launch(create_agent(), deps=None) if agent is None else launch(agent, deps=deps))
                offer_worktree_cleanup(
                    worktree=launched, read_remove_commands=store.worktree_remove_commands, store=store
                )
            finally:
                # Last, once cleanup settled whether the session's folder is still there.
                _print_resume_commands(resumable, launch_folder=launch_folder, database=store.path, agent=args.agent)
    except Relaunch as relaunch:
        _relaunch(args, relaunch, launched=launched, launch_folder=launch_folder)
    except (ValueError, TypeError, ImportError, AttributeError, LookupError, OSError) as exc:
        _report_kept_worktree(worktree)
        _launch_error(parser, exc, store=store)
    except KeyboardInterrupt:
        if _interrupt_fails(args):
            raise SystemExit(130) from None


def _print_resume_commands(
    sessions: 'Sequence[tuple[str, Path]]', *, launch_folder: str | None, database: Path, agent: str | None
) -> None:
    """Print the command that resumes each of `sessions`, an ID and the directory it worked in, for this platform."""
    from pydantic_ai_pax.cli.agent_import import imported_from
    from pydantic_ai_pax.cli.install import resume_argv

    local_agent = agent is not None and launch_folder is not None and imported_from(agent, Path(launch_folder))
    for session_id, folder in sessions:
        removed = not folder.is_dir()
        # An agent module found in the launch folder imports differently from another folder.
        if local_agent and not removed and str(folder) != launch_folder:
            continue
        # `--resume ID` refuses a session from a folder that is gone; the browser can continue it elsewhere.
        argv = resume_argv(None if removed else session_id, database=database)
        if agent is not None:
            argv += ['--agent', agent]
        heading = _resume_heading(session_id, folder, removed=removed, launch_folder=launch_folder)
        if (command := _shell_command(argv)) is None or heading is None:
            continue
        print(f'{heading}\n{command}')


def _resume_heading(session_id: str, folder: Path, *, removed: bool, launch_folder: str | None) -> str | None:
    """The line printed above the resume command; `None` when the ID or folder it names cannot be quoted.

    Pasted together with the command, the line runs too, so bash, zsh, POSIX sh, fish, tcsh, PowerShell and cmd
    must read the ID and folder in it as literal text: `_shell_command` quotes each as it does an argument.
    """
    if not removed and str(folder) == launch_folder:
        return 'Resume this session with:'
    if (shown := _shell_command([str(folder)])) is None:
        return None
    if not removed:
        return f'Resume this session from {shown} with:'
    if (named := _shell_command([session_id])) is None:
        return None
    return f'The folder of session {named}, {shown}, was removed. Select the session in the browser:'


def _shell_command(argv: 'Sequence[str]') -> str | None:
    """`argv` as a line to paste into this platform's shell; `None` when no quoting carries an argument intact.

    Off Windows the line goes to bash, zsh, POSIX sh, fish, tcsh or PowerShell 7.3 or later, on Windows to cmd or
    PowerShell. An argument that is not bare is wrapped in single quotes, or double quotes on Windows. PowerShell drops
    `--%` however it is quoted, and on Windows a closing `"` after a backslash is read as a literal quote ("Parsing C
    command-line arguments" in Microsoft's documentation).
    """
    windows = sys.platform == 'win32'
    refused = _MISREAD_IN_DOUBLE_QUOTES if windows else _MISREAD_IN_SINGLE_QUOTES
    if any(
        not argument.isprintable()
        or argument == '--%'
        or argument.endswith('\\')
        or any(character in refused for character in argument)
        for argument in argv
    ):
        return None
    quote = '"' if windows else "'"
    return ' '.join(
        argument if _BARE_ARGUMENT.fullmatch(argument) else f'{quote}{argument}{quote}' for argument in argv
    )


@contextmanager
def _frozen_imports(*, enabled: bool) -> 'Generator[None]':
    """Import with the garbage collector off, then freeze what was imported out of later collections.

    Startup's imports create about 300,000 objects that live until exit; with the collector on, it walks them
    again and again as they arrive. Freezing without collecting first keeps the few that are garbage, about
    2 MB, for the life of the process: a collection here would cost the 70 ms this saves. Freezing takes
    every object in the process, so only a launch from `main`, the one passing a splash, is `enabled`.
    """
    if not enabled or not gc.isenabled():
        yield
        return
    gc.disable()
    try:
        yield
    finally:
        gc.freeze()
        gc.enable()


def _launch_error(parser: argparse.ArgumentParser, exc: Exception, *, store: 'SettingsStore | None') -> NoReturn:
    """Exit for `exc`, naming each saved setting that stops Pax from starting and the command that clears it.

    The command names the same program and settings database as a resume command does.
    """
    from pydantic import ValidationError

    from pydantic_ai_pax.cli.install import command_name, database_argv

    if store is not None and isinstance(exc, ValidationError) and (invalid := store.invalid()):
        reset = [command_name(), *database_argv(store.path), 'config', 'reset']
        lines: list[str] = []
        for key, why in invalid.items():
            # A path no quoting carries intact gets no command to paste, as a resume command does not.
            command = _shell_command([*reset, key])
            fix = f' Run `{command}` to fix it.' if command is not None else ''
            lines.append(f'{parser.prog}: saved setting {key} is invalid: {why.rstrip(".")}.{fix}\n')
        parser.exit(2, ''.join(lines))
    parser.error(str(exc))


def _load_launch_dotenv(args: argparse.Namespace, launch: Path, trust: 'WorkspaceTrust') -> Path | None:
    """Load the launch folder's `.env` when the folder is trusted; `launch` when a Yes at this session's question may.

    It loads at startup, before anything reads the environment, for a folder saved as trusted, whatever the command
    and wherever the workspace is. The terminal session asks about an undecided folder, and `app._decide_trust` loads
    its `.env` on Yes when that question is about the launch folder's trust scope. Nowhere else is anyone asked, so
    there, and for a folder you said you don't trust, the `.env` stays unloaded, with a notice. A restart after
    `/update` runs where the session moved to, with the environment the first start loaded, so it loads nothing.
    """
    if _RELAUNCH_LAUNCH_FOLDER in os.environ:
        return None
    if trust.trusted:
        # An editor starts `pax acp` in whatever checkout is open, so even a trusted `.env` doesn't set these for it.
        launcher_env = config_env.launcher_env_vars() if args.command == 'acp' else None
        load_launch_dotenv(launch)
        if launcher_env is not None and (skipped := config_env.restore_launcher_env(launcher_env)):
            print(
                f'Ignoring `.env` values `pax acp` takes only from its launcher: {", ".join(skipped)}', file=sys.stderr
            )
        return None
    sessionless = args.login is not None or args.command or args.update
    asked = (
        not trust.decided
        and not (sessionless or args.prompt is not None or args.web)
        and sys.stdin.isatty()
        and sys.stdout.isatty()
    )
    if not asked and (notice := untrusted_notice(launch, undecided=not trust.decided)) is not None:
        print(notice, file=sys.stderr)
    return launch if asked else None


def _resolve_paths(args: argparse.Namespace) -> None:
    """Resolve `--database`, `--token-file`, and a spec-file `--agent` against the launch directory."""
    relaunched_as_typed = os.environ.pop(_RELAUNCH_DATABASE_AS_TYPED, '')
    if args.database is not None:
        from pydantic import TypeAdapter, ValidationError

        # Before `--worktree` changes directory, so a restart after `/update` reopens the same database.
        resolved = args.database.resolve()
        # `abspath` drops `..`, as the paths of a command are normalized. A spelling handed over by `/update` counts
        # only when it names the database being opened, and beside the one typed now, so a value loaded from a dotenv
        # file can add a protected spelling but never replace the typed one.
        try:
            handed = [Path(spelling) for spelling in TypeAdapter(list[str]).validate_json(relaunched_as_typed or '[]')]
        except ValidationError:
            handed = []
        args.database_as_typed = tuple(
            dict.fromkeys(
                [Path(os.path.abspath(args.database)), *(path for path in handed if path.resolve() == resolved)]
            )
        )
        args.database = resolved
    if args.token_file is not None:
        args.token_file = args.token_file.resolve()  # Also before `--worktree` changes directory.
    if args.agent is not None:
        from pydantic_ai_pax.cli.agent_import import is_spec_file

        if is_spec_file(args.agent):
            args.agent = str(Path(args.agent).resolve())


def _ran_without_a_session(args: argparse.Namespace, store: 'SettingsStore') -> bool:
    """Run `--login` or `acp`, which open no terminal session; whether the launch was one of them."""
    if args.login is not None:
        from pydantic_ai_pax.cli.login import sign_in

        raise SystemExit(asyncio.run(sign_in(args.login, store=store)))
    if args.command == 'acp':
        _serve_acp(args, store)
        return True
    return False


def _serve_acp(args: argparse.Namespace, store: 'SettingsStore') -> None:
    """`pax acp`: serve Pax over ACP on stdio, on the model `-m`, `PAX_MODEL` (or `CLAI_MODEL`), or your settings name it.

    Reads no `.pax/settings.json`: each ACP session opens a folder of its own.
    With `--stock`, serves `open_stock_agent` without saved or drop-in plugins.
    """
    from pydantic_ai.usage import UsageLimits
    from pydantic_ai_pax.cli.acp import serve_acp
    from pydantic_ai_pax.cli.install import command_name
    from pydantic_ai_pax.config.project_settings import ProjectSettings
    from pydantic_ai_pax.models.chains import chain_name

    model = args.model or _env_model()
    settings = _settings_for(store, model=model, request_limit=args.request_limit)(ProjectSettings())
    if settings.model is None:
        raise ValueError('Choose a model with -m PROVIDER:NAME')
    if args.stock and chain_name(settings.model) is not None:
        # `open_stock_agent` resolves models without your settings database, where chains are saved.
        raise ValueError(
            f'{command_name()} acp --stock cannot run {settings.model}; choose a model with -m PROVIDER:NAME'
        )
    asyncio.run(
        serve_acp(
            workspace=Path.cwd(),
            model=settings.model,
            store=store,
            usage_limits=UsageLimits(request_limit=settings.request_limit),
            settings=settings,
            stock=args.stock,
            launch_plugins=args.plugin,
        )
    )


def _run_command(args: argparse.Namespace, store: 'SettingsStore') -> str:
    """Run `pax config` or `pax plugins` with its arguments, returning what to print."""
    from pydantic_ai_pax.commands import config_command, plugins_command, refuse_locked, refuse_widening
    from pydantic_ai_pax.config.builtins import STOCK_PLUGINS
    from pydantic_ai_pax.config.managed import load_managed_settings
    from pydantic_ai_pax.config.project_settings import load_project_settings

    if args.command == 'plugins':
        project = load_project_settings(Path.cwd(), store=store)
        return plugins_command(store, args.arguments, builtin=STOCK_PLUGINS, project=project.plugins)
    managed = load_managed_settings()
    refuse_locked(managed, args.arguments)
    refuse_widening(store, args.arguments)
    return config_command(store, args.arguments, managed=managed)


def _relaunch(
    args: argparse.Namespace, relaunch: 'Relaunch', *, launched: 'Worktree | None', launch_folder: str | None
) -> None:
    """Replace this process with the new build; the working directory, a worktree included, carries over."""
    from pydantic_ai_pax.cli.self_update import moved_notice

    if (notice := moved_notice(relaunch.session_id)) is not None:
        print(notice)
    argv = relaunch_argv(
        args,
        executable=relaunch.executable,
        session_id=relaunch.session_id,
        new_session_id=relaunch.new_session_id,
        launch_plugins=relaunch.launch_plugins,
        relaunch_only=args.agent is not None and relaunch.only_plugins is not None,
        model=relaunch.model,
    )
    _remember_worktree(_hand_over_workspace(relaunch.workspace, launched))
    if launch_folder not in (None, str(Path.cwd().resolve())):
        os.environ[_RELAUNCH_LAUNCH_FOLDER] = launch_folder
    if args.database_as_typed:
        os.environ[_RELAUNCH_DATABASE_AS_TYPED] = json.dumps(list(map(str, args.database_as_typed)))
    if relaunch.web is not None:
        # Written under the legacy name so downgrading via `/update` hands off cleanly without leaving an unpopped token.
        os.environ[_LEGACY_RELAUNCH_WEB] = f'{relaunch.web.port} {relaunch.web.token}'
    if relaunch.only_plugins is not None:
        # Kept through `/update` as through `/reload`: a plugin enabled meanwhile, such as `web` for `/web`.
        os.environ[_LEGACY_RELAUNCH_ONLY] = '\n'.join(sorted(relaunch.only_plugins))
    sys.stdout.flush()
    os.execv(relaunch.executable, argv)


def _hand_over_workspace(workspace: str | None, launched: 'Worktree | None') -> 'Worktree | None':
    """Have the new build start in `workspace`, where the session moved, and return the checkout to hand over.

    The new build changes directory only once it has imported `--agent` and read `.env` where Pax started. A
    checkout the session left is kept, and not handed over, so exit cleanup looks at the directory the session
    works in.
    """
    if workspace is None or workspace == str(Path.cwd().resolve()):
        return launched
    os.environ[_LEGACY_RELAUNCH_WORKSPACE] = workspace
    if launched is not None and Path(workspace).is_relative_to(launched.path):
        return launched
    _report_kept_worktree(launched)
    return None


def _report_kept_worktree(worktree: 'Worktree | None') -> None:
    """Name the `--worktree` checkout a failed launch leaves behind: a startup error can come before the banner."""
    if worktree is not None:
        print(f'Worktree kept at {worktree.path} (branch: {worktree.branch}).', file=sys.stderr)


def _interrupt_fails(args: argparse.Namespace) -> bool:
    """Whether Ctrl+C ends this launch with status 130: with `acp`, `--login`, `--prompt`, `--web`, or `--update`."""
    return args.command == 'acp' or args.login is not None or args.prompt is not None or args.web or args.update


def _version() -> str:
    """`pax --version`: the command, its installed version, and the commit for a `main` install."""
    from pydantic_ai_pax.cli.install import command_name
    from pydantic_ai_pax.cli.self_update import installed

    # `pydantic-clai2` pins `pydantic-ai-pax` exactly, so the version is Pax's under either name.
    running = installed()
    return f'{command_name()} {running.version}' + (f' ({running.label})' if running.commit else '')


def _parse_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Normalize the update command before validating modes and session options.

    Everything after the first `--` is taken literally: prompt words for a prompt, or a subcommand's arguments as
    before, never options, however often the words before it are parsed again.
    """
    argv = sys.argv[1:]
    literal: list[str] | None = None
    if '--' in argv:
        end = argv.index('--')
        argv, literal = argv[:end], argv[end + 1 :]
    args = parser.parse_args(argv)
    args.literal_prompt = False
    updating = args.command == 'update'
    while args.command == 'update':
        # `pax update` is `pax --update`; options after it parse as they would before it.
        parser.parse_args(args.arguments, namespace=args)
        args.update = True
    if args.command == 'acp':
        _acp_options(args, parser, literal)
    if updating and args.command is not None and args.command not in _SUBCOMMANDS:
        # `pax update the docs` reads as a prompt, but `update` is the subcommand.
        parser.error(f'`{parser.prog} update` takes no prompt; to send it as a prompt, use -p or put it after --')
    if args.command in _SUBCOMMANDS:
        if literal is not None:
            args.arguments = [*args.arguments, '--', *literal]
    elif args.command is not None or literal:
        _positional_prompt(args, parser, literal or [])
    return args


def _acp_options(args: argparse.Namespace, parser: argparse.ArgumentParser, literal: list[str] | None) -> None:
    """Parse the options after `pax acp`, like those after `pax update`; it takes no command or prompt after it."""
    if args.arguments:
        # Parsing again resets `command`, so only a word left over sets it.
        parser.parse_args(args.arguments, namespace=args)
        if args.command is not None:
            parser.error('`acp` does not accept arguments')
    if literal is not None:
        parser.error('`acp` does not accept arguments')
    args.command = 'acp'


def _positional_prompt(args: argparse.Namespace, parser: argparse.ArgumentParser, literal: list[str]) -> None:
    """`pax WORDS...` runs the words, joined by spaces, as `-p` would; options may follow any of them before `--`.

    `literal`, the words after `--`, are added as they are: a prompt made only of them is never read from stdin.
    """
    words: list[str] = []
    while args.command is not None:
        words.append(args.command)
        # Like `update` above: options after a word parse as they would before it, and the next word is the next one.
        parser.parse_args(args.arguments, namespace=args)
    if args.prompt == '-' and not words and literal:
        # `pax -p -- TEXT`: a bare `-p` takes the words after `--`, so a prompt can start with `-`.
        args.prompt = None
    if args.prompt is not None:
        parser.error('Give the prompt once: either with -p or after the options')
    # A lowercase near-miss of a subcommand, like `pax plugin list`, is a typo more likely than a prompt.
    if words and words[0].islower() and (near := difflib.get_close_matches(words[0], _SUBCOMMANDS, n=1, cutoff=0.85)):
        parser.error(f'did you mean `{parser.prog} {near[0]}`? To send it as a prompt, use -p or put it after --')
    args.prompt = ' '.join([*words, *literal])
    args.literal_prompt = not words


async def _update(channel: 'UpdateChannel') -> int:
    """`pax --update`: install the newest Pax on `channel` as `/update now` does, print how it went, and exit.

    No shell runs, so nothing restarts: the next `pax` is the new build. Exits 1 when uv failed or is missing,
    or other `pax` processes run from the install.
    On Windows, installing requires this process to exit first; refuse rather than report success before uv runs.
    """
    import httpx

    from pydantic_ai_pax.cli.self_update import Updates

    async def no_relaunch(uv: str) -> None:
        return None

    updates = Updates(channel=lambda: channel, locate=no_relaunch)
    if updates.windows:
        print(
            '`pax --update` cannot install on Windows. Use `/update now` in an interactive session.',
            file=sys.stderr,
        )
        return 1
    try:
        print(await updates.command([]))
    except (httpx.HTTPError, ValueError) as exc:  # Offline, rate-limited, or an unexpected release listing.
        print(f'Could not check for a newer Pax: {exc}', file=sys.stderr)
        return 1
    return 1 if updates.failed else 0


def _settings_for(
    store: 'SettingsStore',
    *,
    model: str | None,
    request_limit: int | None,
    agent: bool = False,
    agent_model: bool = False,
) -> 'LaunchSettings':
    """The settings Pax starts with beside a project file: saved ones, then the project's, then the launch flags.

    The managed settings file, when there is one, sits under the saved settings (its `defaults`) and over every
    layer (its `locked` keys); a launch flag naming a locked key raises. With `agent`, launched with `--agent`:
    code mode off. With `agent_model`, no model: the agent's own one is used.
    """
    from pydantic_ai_pax.config.managed import LaunchSettings, load_managed_settings

    flags: dict[str, JsonValue] = {}
    if model:
        flags['model'] = model
    if request_limit is not None:
        flags['run.request_limit'] = request_limit
    return LaunchSettings(
        store=store,
        flags=flags,
        implied={'run.code_mode': False, 'run.speculative_code_mode': False} if agent else {},
        managed=load_managed_settings(),
        agent_model=agent_model,
    )


def _enter_worktree(*, name: str, headless: bool, store: 'SettingsStore') -> 'Worktree':
    """Open the `--worktree` checkout and change into it, marking it for exit cleanup when that will run.

    A checkout a saved choice keeps, or whose choice cannot be read, is not marked for removal once pushed.
    """
    from pydantic_ai_pax.runtime.worktrees import kept_checkout, open_worktree

    worktree = open_worktree(name=name)
    if headless:
        # Headless stdout carries only the answer; the shell shows the notice under its banner instead.
        print(worktree.notice, file=sys.stderr)
    else:
        # Exit cleanup needs a terminal; piped input keeps even an unchanged checkout.
        terminal = sys.stdin.isatty()
        worktree = replace(
            worktree,
            remove_if_unchanged=worktree.created and terminal,
            remove_if_pushed=terminal and kept_checkout(worktree.path, store=store) is False,
        )
    os.chdir(worktree.path)
    return worktree


def _enter_launch_directory(
    args: argparse.Namespace, *, store: 'SettingsStore', moved_to: str | None
) -> 'Worktree | None':
    """Change into the `--worktree` checkout, returning it, or the directory the session works in.

    That is `moved_to`, where the session worked before `/update` restarted Pax, or the directory the
    Claude Code or Codex session `--resume-claude`, `--resume-codex`, or `--resume` names ran in.
    """
    if args.worktree is not None:
        return _enter_worktree(name=args.worktree, headless=args.prompt is not None or args.web, store=store)
    if moved_to is not None:
        os.chdir(moved_to)
    elif args.resume_from is not None and args.resume:
        _enter_imported_project(args.resume_from, args.resume)
    elif args.resume and not args.web:
        # `run_web` moves the session it resumes into that session's directory itself.
        _enter_copy_project(args.resume, store=store)
    return None


def _enter_imported_project(source: 'ImportSource', native_id: str) -> None:
    """Change into the directory the Claude Code or Codex session `native_id` was saved in, to start there."""
    from pydantic_ai_pax.runtime.imported_sessions import find_import
    from pydantic_ai_pax.runtime.session_workspace import workspace_directory

    os.chdir(workspace_directory(find_import(source, native_id).summary.workspace))


def _enter_copy_project(conversation_id: str, *, store: 'SettingsStore') -> None:
    """Change into the directory of Pax's copy of a Claude Code or Codex session, while it exists, as `/resume` does.

    Pax's own sessions, and an ID no session has, which resuming it reports, start where Pax was launched.
    """
    from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
    from pydantic_ai_pax.runtime.imported_sessions import source_of

    conversations = SqliteSessionStore(database=store.path.with_name('sessions.db'))
    try:
        summary = asyncio.run(conversations.get(conversation_id=conversation_id)).summary
    except LookupError:
        return
    if source_of(summary) is not None and Path(summary.workspace).is_dir():
        os.chdir(summary.workspace)


def _launched_worktree(*, relaunched: str | None) -> 'Worktree | None':
    """The linked checkout Pax starts inside, restoring the first launch's snapshot after `/update`."""
    from pydantic_ai_pax.runtime.worktrees import current_worktree

    worktree = current_worktree()
    if worktree is None or relaunched is None:
        return worktree
    first, _, second = relaunched.partition(' ')
    created, terminal = first != 'reopened', sys.stdin.isatty()
    return replace(
        worktree,
        head=first if created else second,
        created=created,
        new_branch=second == 'new-branch',
        remove_if_unchanged=created and terminal,
        remove_if_pushed=terminal,
    )


def _remember_worktree(worktree: 'Worktree | None') -> None:
    """Hand a checkout exit may remove to the relaunched build, which starts without `--worktree`."""
    if worktree is None or not (worktree.remove_if_unchanged or worktree.remove_if_pushed):
        return
    head = worktree.head
    # An older build takes the first word as the commit of a checkout it created; `reopened` never matches, so it asks.
    os.environ[_LEGACY_RELAUNCH_WORKTREE] = (
        f'{head} new-branch' if worktree.new_branch else head if worktree.created else f'reopened {head}'
    )


def relaunch_argv(
    args: argparse.Namespace,
    *,
    executable: str,
    session_id: str | None,
    new_session_id: str | None = None,
    launch_plugins: 'Sequence[str]' = (),
    relaunch_only: bool = False,
    model: str | None = None,
) -> list[str]:
    """The launch options to restart with after `/update`, resuming `session_id` instead of any `--resume`.

    An unsaved conversation started with `--session-id` restarts under `new_session_id`. The token
    `--token-file` names stays in its file. `launch_plugins` are the `-x` plugins the launch still loads,
    read from the process rather than `args.plugin`, so one disabled or removed meanwhile stays off.
    `relaunch_only` adds `--relaunch-only` to an `--agent -x` launch, the one way it takes the handed-over
    `PAX_RELAUNCH_ONLY`, so an ambient one from `.env` never widens a fresh `--agent` launch.
    `model` replaces the launch's `--model` flag with the model the session switched to, and only when the
    launch passed `--model`.
    """
    argv = [executable]
    if args.web:
        argv.append('--web')
        if args.port is not None:
            argv += ['--port', str(args.port)]
        if args.token_file is not None:
            argv += ['--token-file', str(args.token_file)]
    if args.minimal:
        argv.append('--minimal')
    if args.agent is not None:
        argv += ['--agent', args.agent]
    if args.model is not None:
        argv += ['--model', model or args.model]
    if args.request_limit is not None:
        argv += ['--request-limit', str(args.request_limit)]
    for name in launch_plugins:
        argv += ['--plugin', name]
    if relaunch_only:
        argv.append('--relaunch-only')
    if args.database is not None:
        argv += ['--database', str(args.database)]
    if session_id is not None:
        argv += ['--resume', session_id]
    elif new_session_id is not None:
        argv += ['--session-id', new_session_id]
    return argv


_TOKEN = re.compile(r'[A-Za-z0-9_-]{32,256}')


def _web_handoff(value: str | None) -> 'WebHandoff | None':
    """The web UI `/update` handed over as `PORT TOKEN`; `None` when there is none, or it is malformed."""
    from pydantic_ai_pax.cli.self_update import WebHandoff

    port, _, token = (value or '').partition(' ')
    if not port.isdigit() or int(port) > 65535 or not _TOKEN.fullmatch(token):
        return None
    return WebHandoff(port=int(port), token=token)


def read_token(path: Path) -> str:
    """The access token in `path`; `ValueError` unless only this user can read the file and it holds a long random token."""
    info = path.stat()
    if sys.platform != 'win32' and (info.st_mode & 0o077 or info.st_uid != os.geteuid()):
        raise ValueError(f'{path} must belong to you and be readable by you alone (mode 0600).')
    token = path.read_text(encoding='utf-8').strip()
    if not _TOKEN.fullmatch(token):
        raise ValueError(f'{path} must hold one URL-safe token of at least 32 characters.')
    return token


def _continue_session(args: argparse.Namespace, store: 'SettingsStore') -> None:
    """With `--continue`, resume this directory's latest session, or start a new one when there is none."""
    if not args.continue_session:
        return
    args.resume = asyncio.run(_latest_session(store))
    if args.resume is None:
        print(f'No saved session in {Path.cwd()}; starting a new one.', file=sys.stderr)
        args.fork_session = False  # Nothing to copy: the new session takes any `--session-id`.


async def _latest_session(store: 'SettingsStore') -> str | None:
    """The ID of the newest unarchived conversation saved in this directory, for `--continue`; `None` when there is none."""
    from anyio import to_thread

    from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore

    conversations = SqliteSessionStore(database=store.path.with_name('sessions.db'))
    workspace = str(await to_thread.run_sync(lambda: Path.cwd().resolve()))  # As `Session.workspace` saves it.
    offset = 0
    # The listing spans every directory, newest first, so page through it until one was saved here.
    while page := await conversations.listing(limit=200, offset=offset, archived=False):
        if (found := next((entry.id for entry in page if entry.workspace == workspace), None)) is not None:
            return found
        offset += len(page)
    return None


def _add_resume_flags(parser: argparse.ArgumentParser) -> None:
    """`--resume`, `--continue`, and the Claude Code and Codex counterparts of `--resume`, of which one may be given."""
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument(
        '--resume', nargs='?', const='', metavar='SESSION-ID', help='Restore a saved session; no ID opens the browser'
    )
    flags.add_argument(
        '-c',
        '--continue',
        dest='continue_session',
        action='store_true',
        help="Restore this directory's most recent saved session, or start a new one when there is none",
    )
    for flag, name in (('--resume-claude', 'Claude Code'), ('--resume-codex', 'Codex')):
        flags.add_argument(
            flag,
            nargs='?',
            const='',
            metavar='SESSION-ID',
            help=f'Import and restore a {name} session; no ID browses {name} sessions',
        )


def _resume_source(args: argparse.Namespace) -> None:
    """Fold `--resume-claude` and `--resume-codex` into `resume`, so the same rules check all three."""
    args.resume_from = None
    for source, session_id in (('claude', args.resume_claude), ('codex', args.resume_codex)):
        if session_id is not None:
            args.resume_from, args.resume = source, session_id


_SESSION_FLAGS = ('resume', 'continue_session', 'session_id', 'fork_session', 'worktree', 'agent', 'minimal')
"""The options that choose the session a chat starts in, or the agent and plugins it runs."""
_LOGIN_ALONE = (
    '--login can only be combined with acp (with --stock or --plugin), --model, --request-limit, and'
    ' --database: it signs in and exits'
)
_SESSIONS_ALONE = (
    '`sessions` takes only `--json`, `send`, or `prune` or `compact` with `--database`, and no chat or settings options'
)
_UPDATE_ALONE = (
    '--update cannot be combined with config, plugins, sessions, --prompt, --web, --resume, --continue, '
    '--session-id, --agent, --worktree, --model, --request-limit, or --plugin'
)


def _given(args: argparse.Namespace, names: 'Sequence[str]') -> bool:
    """Whether any of the options `names` was given: set (even to 0), switched on, or repeated at least once."""
    return any((value := getattr(args, name)) is not None and value is not False and value != [] for name in names)


def _refusals(args: argparse.Namespace) -> 'list[tuple[bool, Sequence[str], str]]':
    """Each mode and the options it refuses (none: the mode alone is refused), in the order their errors win."""
    acp = args.command == 'acp'
    takes_database = args.arguments[:1] in (['prune'], ['compact'])
    return [
        # `--login` alone, or after `acp`, whose options it ignores, as a client may append it.
        (
            args.login is not None and (args.command not in (None, 'acp') or (bool(args.plugin) and not acp)),
            (),
            _LOGIN_ALONE,
        ),
        (args.login is not None, ('prompt', 'web', 'update', *_SESSION_FLAGS), _LOGIN_ALONE),
        (args.stock and not acp, (), '--stock can only be combined with acp'),
        (
            acp,
            ('prompt', 'web', 'update', *_SESSION_FLAGS),
            '`acp` cannot be combined with --prompt, --web, --update, --resume, --continue, --session-id, '
            '--fork-session, --worktree, --agent, or --minimal',
        ),
        (args.stock, ('plugin',), '--plugin cannot be combined with --stock'),
        (
            args.command == 'sessions'
            and args.arguments not in ([], ['--json'])
            and args.arguments[:1] not in (['send'], ['prune'], ['compact']),
            (),
            _SESSIONS_ALONE,
        ),
        (
            args.command == 'sessions',
            (
                'model',
                'prompt',
                'request_limit',
                *(() if takes_database else ('database',)),
                'web',
                'port',
                'token_file',
            ),
            _SESSIONS_ALONE,
        ),
        (
            bool(args.command) and not acp,
            (*_SESSION_FLAGS, 'plugin'),
            '--resume, --continue, --session-id, --fork-session, --worktree, --agent, --minimal, and --plugin cannot be'
            ' combined with config, plugins, or sessions',
        ),
        (args.minimal, ('agent', 'update'), '--minimal cannot be combined with --agent or --update'),
        (args.update and bool(args.command), (), _UPDATE_ALONE),
        (
            args.update,
            (
                'prompt',
                'web',
                'resume',
                'continue_session',
                'session_id',
                'agent',
                'worktree',
                'model',
                'request_limit',
                'plugin',
            ),
            _UPDATE_ALONE,
        ),
    ]


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    for mode, refused, message in _refusals(args):
        if mode and (not refused or _given(args, refused)):
            parser.error(message)
    _validate_session_args(args, parser)
    _validate_web_args(args, parser)
    _validate_prompt_args(args, parser)


def _validate_session_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    # `--continue` resumes the session it finds at startup, so it is checked as a `--resume` would be.
    resume = '' if args.continue_session else args.resume
    if args.continue_session and args.session_id is not None and not args.fork_session:
        parser.error('--session-id can only be combined with --continue when --fork-session is given')
    try:
        args.session_id = launch_session_id(resume=resume, session_id=args.session_id, fork=args.fork_session)
    except ValueError as exc:
        parser.error(str(exc))
    if args.worktree is not None and resume is not None:
        parser.error(
            '--worktree cannot be combined with --resume or --continue; resume from an existing worktree directory'
        )
    if args.worktree is not None and args.agent is not None:
        # The agent's `LocalWorkspace('.')` stays where Pax was launched, out of the worktree.
        parser.error('--worktree cannot be combined with --agent; start Pax inside the worktree instead')


def _validate_web_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.web:
        if args.command or args.prompt is not None:
            parser.error('--web cannot be combined with config, plugins, sessions, or --prompt')
        if args.resume == '':
            parser.error('--web requires an explicit --resume SESSION-ID')
    elif args.port is not None or args.token_file is not None:
        parser.error('--port and --token-file need --web')
    if args.port is not None and not 0 <= args.port < 65536:
        parser.error('--port must be between 0 and 65535')


def _validate_prompt_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.prompt is None:
        if args.output_format is not None:
            parser.error('--output-format needs a prompt, given with -p or after the options')
        return
    if args.command:
        parser.error('--prompt cannot be combined with config, plugins, or sessions')
    if args.resume == '':
        parser.error('--prompt requires an explicit --resume SESSION-ID')
    if args.prompt == '-' and not args.literal_prompt:
        if sys.stdin.isatty():
            parser.error('-p without TEXT, or the prompt -, reads the prompt from stdin; pipe it in or give TEXT')
        args.prompt = sys.stdin.read()
    if not args.prompt.strip():
        parser.error('the prompt is empty; give text with -p, after the options, or on stdin')
