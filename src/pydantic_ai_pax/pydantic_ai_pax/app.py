"""The terminal app: `chat`, its stock agent, and `open_stock_agent` for runs from code."""

import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import TypeVar

from anyio import create_task_group, to_thread
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, RunContext
from pydantic_ai._deferred_capabilities import parse_loaded_capabilities
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.report_tool_errors import ReportToolErrors
from pydantic_ai_pax import warm_imports
from pydantic_ai_pax.cli.self_update import WebHandoff
from pydantic_ai_pax.config import SETTING_FIELDS, PluginSettings, Settings
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS, STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings, opened_project, with_current_approvals
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.dotenv_loading import load_launch_dotenv, loads_after_trust, pending_variables, untrusted_notice
from pydantic_ai_pax.pax_docs import LEGACY_CAPABILITY_ID, ClaiDocs, PaxDocs
from pydantic_ai_pax.plugins import SessionEndReason
from pydantic_ai_pax.plugins.loader import SessionPlugins, plugin_summary, plugin_tool_names
from pydantic_ai_pax.runtime.imported_sessions import ImportSource
from pydantic_ai_pax.runtime.launch import launch_session_id
from pydantic_ai_pax.runtime.reloading import reload_pax
from pydantic_ai_pax.runtime.session import StockAgent
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell, saved_id
from pydantic_ai_pax.runtime.stock_agent import open_configured_stock_agent
from pydantic_ai_pax.runtime.termination import end_on_signals
from pydantic_ai_pax.runtime.workspace_trust import (
    WorkspaceTrust,
    display_path,
    prompt_detail,
    trust_folder,
    trust_scope,
)
from pydantic_ai_pax.runtime.worktrees import Worktree
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.terminal import Terminal
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.tool_output import terminal_plain_text
from pydantic_ai_pax.ui.rendering.welcome import print_welcome
from pydantic_ai_pax.ui.stderr_relay import relay_stderr
from pydantic_ai_pax.ui.telemetry_log import runtime_log, telemetry_log, unhandled_log
from pydantic_ai_pax.ui.terminal_background import TerminalBackground, terminal_background

DepsT = TypeVar('DepsT')
OutputT = TypeVar('OutputT')


def _resumed_docs(ctx: RunContext[None]) -> ClaiDocs | None:
    return ClaiDocs() if LEGACY_CAPABILITY_ID in parse_loaded_capabilities(ctx.messages) else None


def create_agent(model: str | None = None) -> Agent[None, str]:
    """Build the base Pax agent. The coding tools come from the built-in `coder` plugin, not from here.

    Args:
        model: The model the agent runs; without one, each run must pass one.
    """
    return Agent(model, deps_type=type(None), capabilities=[PaxDocs(), _resumed_docs])


def create_stock_agent(model: Model | str | None = None) -> StockAgent[None, str]:
    """Build the CLI-owned template; caller-supplied agents are never reconstructed.

    It is named `pax`, which its run spans carry and which Logfire Agent Control addresses it by.
    It binds harness `ReportToolErrors`, so an exception a plugin or MCP tool raises reaches the model
    as a failed tool result instead of ending the turn.
    """
    return StockAgent(
        model,
        deps_type=type(None),
        output_type=str,
        capabilities=[PaxDocs(), _resumed_docs, ReportToolErrors()],
        name='pax',
    )


@asynccontextmanager
async def open_stock_agent(
    *,
    workspace: str | Path,
    model: Model | str | None = None,
    capabilities: Sequence[AgentCapability[None]] = (),
    plugin_settings: Mapping[str, Mapping[str, JsonValue]] | None = None,
) -> AsyncGenerator[Agent[None, str]]:
    """Open Pax's stock coding agent for runs from code, without the terminal.

    The agent has the `coder`, `repo_context`, and `compaction` built-ins as the CLI configures them,
    then `capabilities`, all bound at construction so delegated tasks carry them too.
    Commands get this process's environment minus LLM provider API keys.
    Unlike in the CLI, `coder`'s `task_control` and `repo_context`'s `global_files` are off, and nothing saved for
    the `pax` CLI applies: no saved or drop-in plugins, no project `.pax/settings.json` (or `.clai/settings.json`),
    no saved model settings or `chain:` fallback chains. The agent and its plugins close when the context exits.

    Args:
        workspace: The directory on this machine the agent works in, unless one of `capabilities` supplies a
            workspace, such as a sandbox.
        model: The agent's model. Model names, this one and any a run passes, resolve as in the CLI and get
            Pax's per-model defaults. Without it, each run must pass one.
        capabilities: Capabilities bound after the built-ins.
        plugin_settings: Maps a built-in's id to settings merged over its stock ones, such as
            `{'coder': {'sub_agents': False}}`. Pass `{'coder': {'task_control': True}}` to give the model the
            task tools and background delegation, or `{'repo_context': {'global_files': True}}` to also load
            user-global instruction files.

    Raises:
        UserError: `plugin_settings` names another plugin.
        PluginSettingsError: A built-in rejects its merged settings.
    """
    async with open_configured_stock_agent(
        workspace=workspace,
        model=model,
        capabilities=capabilities,
        plugin_settings=plugin_settings,
    ) as agent:
        yield agent


async def chat(
    agent: AbstractAgent[DepsT, OutputT],
    *,
    deps: DepsT,
    plugins: Sequence[AgentCapability[DepsT]] = (),
    usage_limits: UsageLimits | None = None,
    console: Console | None = None,
    settings: Settings | None = None,
    store: SettingsStore | None = None,
    builtin_plugins: Sequence[PluginSettings] = (),
    project: ProjectSettings | None = None,
    resume: str | None = None,
    resume_from: ImportSource | None = None,
    load_plugins: bool = True,
    session_id: str | None = None,
    fork_session: bool = False,
    worktree: Worktree | None = None,
    web: WebHandoff | None = None,
    settings_for: Callable[[ProjectSettings], Settings] | None = None,
    only_plugins: Collection[str] | None = None,
    launch_plugins: Sequence[str] = (),
    on_resumable_exit: Callable[[str, Path], None] | None = None,
    agent_folder: Path | None = None,
) -> None:
    """Start an asyncio terminal conversation with a caller-supplied agent.

    Esc cancels the current turn; Ctrl+C also clears idle input. Ctrl+D and `/exit` quit.
    Failed and cancelled turns retain their captured history. Resume never replays tools.

    On Unix, in the main thread, `SIGTERM` and `SIGHUP` end the conversation as `/exit` does, cancelling a running
    turn, unless your application ignores or handles them. The process then exits within 8 seconds, whatever still
    runs, and a `SIGTERM` after the first signal ends it at once.

    Args:
        agent: The agent each turn runs.
        deps: The dependencies each run gets.
        plugins: Capabilities the agent runs with, before the plugins Pax loads.
        usage_limits: Limits each run is held to.
        console: Where the conversation is drawn; a new `Console` by default.
        settings: The settings to start with; Pax's defaults with no model override by default.
        store: Where settings, plugin preferences and trust decisions are saved, with saved conversations and logs
            beside it; your user config by default.
        builtin_plugins: The built-in plugins to offer, such as `DEFAULT_PLUGINS`; none by default.
        project: The parsed `.pax/settings.json` (or `.clai/settings.json` fallback); layer its overrides into
            `settings` yourself.
        resume: The ID of a saved conversation to restore; `''` opens the browser.
        resume_from: Import `resume` from Claude Code or Codex instead; an empty `resume` browses its sessions.
        load_plugins: `False` loads no built-in, project, saved, or drop-in plugin and turns `/plugins` off for
            this session only; saved plugin preferences are untouched.
        session_id: The ID of the new conversation, or of the copy with `fork_session`.
        fork_session: Continue the `resume`d conversation in a copy.
        worktree: The checkout `--worktree` opened; its path and branch are shown under the launch banner.
        web: The web UI Pax served before `/update` restarted it: the `web` plugin serves it again, with no
            browser opening, so its open pages reconnect.
        settings_for: Gives the settings of a session the web UI opens in another directory, beside that one's
            project file; without it, such a session starts with `settings`. `/reload` also takes from it each
            setting saved since the session applied it; without it, the session keeps its own. The terminal
            shows one session at a time: `/resume` of one the web UI has open shows that one, and the other
            stays live.
        only_plugins: Load only these plugins until Pax exits, as `pax --minimal` does; `/plugins enable` and
            `/plugins add` load more. Nothing is saved for the plugins it leaves off.
        launch_plugins: Plugins to load for this launch even when disabled, as `pax -x NAME` does; nothing saved
            changes, and `/reload` keeps them.
        on_resumable_exit: Called once as `chat` ends, also by an exception, with the ID and directory of the
            session the terminal showed last. Not called for a session never saved, or when `/update` restarts Pax.
        agent_folder: Where the launch imported the agent, which a `LocalWorkspace('.')` it builds pins its root
            to; the trust question is about that folder rather than the one `--resume` moved to. Set, Pax adds no
            workspace of its own, so an agent without one runs with none and gets no trust question. `None` for
            the stock agent and an agent you pass yourself.

    Raises:
        ValueError: Before anything is drawn, for a combination of `resume`, `fork_session` and `session_id` the
            CLI rejects or a `session_id` that is not a UUID; before the session starts, for a `launch_plugins`
            name no plugin has, one only the project declares, or any with `load_plugins=False`.
        SystemExit: With `128 + signal` as its code, once a `SIGTERM` or `SIGHUP` has ended the conversation.
    """
    # Before anything is drawn, as the CLI checks these before it starts.
    session_id = launch_session_id(resume=resume, session_id=session_id, fork=fork_session)
    console = console or Console()
    rebuild_stock = agent.with_plugins if isinstance(agent, StockAgent) else None
    transcript = TranscriptBuffer()
    use_defaults = builtin_plugins is DEFAULT_PLUGINS
    use_stock_defaults = builtin_plugins is STOCK_PLUGINS
    # Before the banner, the first output painted in the theme's colours.
    background = _terminal_background(console)
    shell: SessionRuntime[DepsT, OutputT] = _create_home_shell(
        agent,
        deps=deps,
        plugins=plugins,
        usage_limits=usage_limits,
        console=console,
        settings=settings,
        store=store,
        builtin_plugins=builtin_plugins,
        project=project,
        transcript=transcript,
        load_plugins=load_plugins,
        settings_for=settings_for,
        worktree=worktree,
        background=background,
        only_plugins=only_plugins,
        launch_plugins=launch_plugins,
        agent_folder=agent_folder,
    )
    with (
        theme.use(
            lambda: shell.context.settings.theme,
            background=background.colour,
            reported=background.reported,
            diff_blocks=lambda: shell.context.settings.diff_blocks,
        ),
        transcript.capture(console),
    ):
        await _decide_trust(shell, console=console)
    fresh = False
    before: frozenset[str] | None = None
    warming: warm_imports.Warming | None = None
    served: WebHandoff | None = None
    with (
        end_on_signals() as termination,
        telemetry_log(shell.context.store.path.with_name('telemetry.log'), console=console),
        unhandled_log(
            shell.context.store.path.with_name('asyncio.log'),
            ('asyncio',),
            notice='The event loop reported problems, such as connections reset while closing',
            console=console,
        ),
        runtime_log(shell.context.store.path.with_name('pax.log'), console=console),
        relay_stderr() if console.is_terminal else nullcontext(),
    ):
        async with AsyncExitStack() as stack:
            stack.push_async_callback(lambda: shell.process.aclose())
            await stack.enter_async_context(agent)
            stack.callback(lambda: _stop_warming(warming))
            while True:
                reason: SessionEndReason = 'error'
                completed = False
                # The terminal shows this session, live again after a failed reload.
                shell.join()
                shell.process.live.focused = shell.live_session.id
                terminal = shell.terminal
                assert terminal is not None, 'a shell built for the terminal is shown in it'
                shell.process.live.build = _opener(
                    shell,
                    agent=lambda: rebuild_stock(()) if rebuild_stock is not None else agent,
                    deps=deps,
                    plugins=plugins,
                    settings=lambda project: (
                        settings_for(project) if settings_for is not None else shell.context.settings
                    ),
                    load_plugins=load_plugins,
                    console=terminal.session_console,
                )
                with theme.use(
                    lambda terminal=terminal: (terminal.shown or shell).context.settings.theme,
                    output=console.file if console.is_terminal else None,
                    background=background.colour,
                    reported=background.reported,
                    diff_blocks=lambda terminal=terminal: (terminal.shown or shell).context.settings.diff_blocks,
                ):
                    try:
                        # Sessions the web UI opens run beside this one, from the start: plugins may open some.
                        async with create_task_group() as workers, shell.process.live.serving():
                            termination.cancels(workers.cancel_scope)
                            workers.start_soon(shell.process.namer.run)
                            try:
                                with transcript.capture(console):
                                    await _start_session(
                                        shell,
                                        resume=resume,
                                        resume_from=resume_from,
                                        session_id=session_id,
                                        fork=fork_session,
                                        fresh=fresh,
                                        before=before,
                                        web=web,
                                        console=console,
                                    )
                                    # Applied once: a failed reload resumes the session shown without them.
                                    resume = session_id = resume_from = web = None
                                    fork_session = False
                                warming = warming or warm_imports.start()
                                reason = await shell.run()
                            finally:
                                workers.cancel_scope.cancel()
                        termination.exit_if_signalled()
                        completed = True
                    except BaseExceptionGroup as exc:
                        if len(exc.exceptions) == 1:
                            raise exc.exceptions[0] from None
                        raise
                    finally:
                        served = terminal.served
                        before = _loaded_names(shell, terminal)
                        last = await _close_home_shell(
                            shell,
                            terminal,
                            reason=termination.end_reason(reason),
                            completed=completed,
                            transcript=transcript,
                            console=console,
                            on_resumable_exit=on_resumable_exit,
                        )
                assert warming is not None, 'a finished run started warming'
                if not termination.restarts(last.reload_requested):
                    break
                last.reload_requested = False
                warming.join()
                try:
                    reloaded = _reload_shell(
                        last,
                        agent=agent,
                        rebuild_stock=rebuild_stock,
                        deps=deps,
                        plugins=plugins,
                        console=console,
                        builtin_plugins=builtin_plugins,
                        use_defaults=use_defaults,
                        use_stock_defaults=use_stock_defaults,
                        transcript=transcript,
                        load_plugins=load_plugins,
                        settings_for=settings_for,
                    )
                except Exception as exc:  # noqa: BLE001 -- development edits must not discard the conversation.
                    with transcript.capture(console):
                        _report_reload_failure(exc, console=console)
                    fresh = False
                    resume = _continued_conversation(last, home=shell)
                else:
                    old_process, shell = shell.process, reloaded
                    await old_process.aclose()
                    with transcript.capture(console):
                        console.print('Pax reloaded. Conversation preserved.', style=theme.color(theme.INFO))
                    fresh = True
            if (relaunch := termination.restarts(last.relaunch(web=served))) is not None:
                raise relaunch
            _report_resumable(last, on_resumable_exit)


def _stop_warming(warming: warm_imports.Warming | None) -> None:
    """Stop the import warm-up however the run ends, so exiting waits only for the module being imported."""
    if warming is not None:
        warming.stop()


def _report_resumable(shell: SessionRuntime[DepsT, OutputT], report: Callable[[str, Path], None] | None) -> None:
    """Hand `report` the ID and directory of the conversation of `shell`, once saved: only then can it be resumed."""
    if report is not None and (session_id := saved_id(shell.session)) is not None:
        report(session_id, Path(shell.session.workspace))


def _terminal_background(console: Console) -> TerminalBackground:
    """The terminal's background, asked only when `console` is that terminal, as `theme.use(output=...)` is gated."""
    return terminal_background() if console.is_terminal else TerminalBackground(colour=None, reported=False)


def _create_home_shell(
    agent: AbstractAgent[DepsT, OutputT],
    *,
    deps: DepsT,
    plugins: Sequence[AgentCapability[DepsT]],
    usage_limits: UsageLimits | None,
    console: Console,
    settings: Settings | None,
    store: SettingsStore | None,
    builtin_plugins: Sequence[PluginSettings],
    project: ProjectSettings | None,
    transcript: TranscriptBuffer,
    load_plugins: bool,
    settings_for: Callable[[ProjectSettings], Settings] | None,
    worktree: Worktree | None,
    background: TerminalBackground,
    only_plugins: Collection[str] | None,
    launch_plugins: Sequence[str],
    agent_folder: Path | None,
) -> SessionRuntime[DepsT, OutputT]:
    """Build the session Pax starts with, under the launch banner, in colours for the terminal's `background`."""
    with (
        theme.use(
            lambda: settings.theme if settings is not None else 'default',
            background=background.colour,
            reported=background.reported,
        ),
        transcript.capture(console),
    ):
        project = project or ProjectSettings()
        print_welcome(project, console, worktree=worktree)
        return create_shell(
            agent,
            deps=deps,
            plugins=plugins,
            usage_limits=usage_limits,
            console=console,
            settings=settings,
            store=store,
            builtin_plugins=builtin_plugins,
            project=project,
            transcript=transcript,
            load_plugins=load_plugins,
            settings_for=settings_for,
            only_plugins=only_plugins,
            launch_plugins=launch_plugins,
            agent_folder=agent_folder,
        )


async def _decide_trust(
    shell: SessionRuntime[DepsT, OutputT],
    *,
    console: Console,
    ask: Callable[[str, str], Awaitable[bool | None]] | None = None,
) -> None:
    """Ask whether you trust the folder of `shell`, the session Pax starts with, unless you decided before.

    Asked only with a terminal to answer in, before any plugin loads or turn runs, through `ask` (by default
    the two-line inline prompt), and kept in your settings unless dismissed (`None`), which keeps the folder
    untrusted for this session and asks again next launch. Nothing the folder holds is read to decide whether
    to ask, only its file names to say what answering No leaves untrusted.
    """
    trust = shell.session.trust
    if trust is None or trust.decided or not (console.is_terminal and sys.stdin.isatty()):
        # No question about the launch folder here; without a question at all (a pinned workspace), `/trust` is the way,
        # except in the home folder or the filesystem root, whose notice says so.
        await _say_dotenv_untrusted(console, loads_after_trust(), undecided=trust is not None)
        return
    target, detail = await to_thread.run_sync(
        lambda: (
            display_path(trust.scope.key),
            prompt_detail(
                trust,
                trust_folder(
                    shell.session.configured_capabilities,
                    Path(shell.session.workspace),
                    agent_folder=shell.session.agent_folder,
                ),
            ),
        )
    )
    # The launch folder whose `.env` waits for a Yes, when this question is about its trust scope.
    dotenv = await _dotenv_for_question(console, trust)
    if dotenv is not None:
        detail = await _with_dotenv_variables(detail, dotenv)
    if ask is None:
        from pydantic_ai_pax.ui.menus.trust_prompt import ask_trust

        trusted = await ask_trust(detail, console=console, target=target)
    else:
        trusted = await ask(target, detail)
    if trusted is None:
        await _say_dotenv_untrusted(console, dotenv)
        console.print(
            'Untrusted for this session. /trust changes it.',
            style=theme.color(theme.INFO),
            markup=False,
        )
        return
    await shell.process.decide_trust(trust, trusted=trusted)
    if trusted:
        if dotenv is not None:
            await to_thread.run_sync(lambda: load_launch_dotenv(dotenv))
        return
    await _say_dotenv_untrusted(console, dotenv)
    held = '' if trust.scope.remembered else ' for this session'
    console.print(f'Untrusted{held}. /trust changes it.', style=theme.color(theme.INFO), markup=False)


async def _with_dotenv_variables(detail: str, folder: Path) -> str:
    """`detail`, with the variables a Yes would apply from `folder`'s `.env` named on a line of their own."""
    dotenv = await to_thread.run_sync(lambda: pending_variables(folder))
    return detail if dotenv is None else f'{detail}\n{dotenv}'


async def _dotenv_for_question(console: Console, trust: WorkspaceTrust) -> Path | None:
    """The launch folder whose `.env` a Yes to `trust`'s question loads, saying why when the question is about another.

    Only the `pax` command sets a launch folder (`loads_after_trust`); a `chat()` called from code never touches a
    `.env`. A session that `--resume` moved into another repository is asked about that one, which doesn't cover it.
    """
    dotenv = loads_after_trust()
    if dotenv is None or await to_thread.run_sync(lambda: trust_scope(dotenv).key == trust.scope.key):
        return dotenv
    await _say_dotenv_untrusted(console, dotenv, undecided=True)
    return None


async def _say_dotenv_untrusted(console: Console, folder: Path | None, *, undecided: bool = False) -> None:
    """Say that `folder`'s `.env` is not loaded because the folder isn't trusted, when there is one; `None` says nothing."""
    if folder is None:
        return
    notice = await to_thread.run_sync(lambda: untrusted_notice(folder, undecided=undecided))
    if notice is not None:
        console.print(notice, style=theme.color(theme.INFO), markup=False)


def _loaded_names(shell: SessionRuntime[DepsT, OutputT], terminal: Terminal[DepsT, OutputT]) -> frozenset[str]:
    """The plugins loaded in the session `/reload` rebuilds, the one the terminal ended in, to tell a load again."""
    last = terminal.ended_in or shell
    return frozenset(entry.name for entry in last.loader.entries() if entry.loaded is not None)


async def _start_session(
    shell: SessionRuntime[DepsT, OutputT],
    *,
    resume: str | None,
    resume_from: ImportSource | None,
    session_id: str | None,
    fork: bool,
    fresh: bool,
    before: Collection[str] | None,
    web: WebHandoff | None,
    console: Console,
) -> None:
    """Apply the launch options to `shell`, then load its plugins and serve `web` again.

    `before` names the plugins the previous shell had loaded, after `/reload`; `None` at launch.
    """
    # Apply launch options first, so plugins start with the conversation they name. The browser waits for
    # plugins, whose models may name its sessions, and until it picks one, telemetry has no session to assign.
    browse = resume == ''
    with shell.defer_identity() if browse else nullcontext():
        async with shell.sessions.launching(
            resume=resume, resume_from=resume_from, session_id=session_id, fork=fork
        ) as notice:
            await shell.loader.load_all(fresh=fresh, before=before)
            _report_project_plugins(shell.loader, console)
            _report_own_plugins(shell.loader, console)
            await _serve_again(shell.loader, web, console=console)
        if resume:
            await shell.sessions.show_resumed()
        if browse:
            notice = await shell.sessions.start(resume='', resume_from=resume_from, session_id=session_id, fork=fork)
        if notice:
            console.print(terminal_plain_text(notice), markup=False)


async def _close_home_shell(
    shell: SessionRuntime[DepsT, OutputT],
    terminal: Terminal[DepsT, OutputT],
    *,
    reason: SessionEndReason,
    completed: bool,
    transcript: TranscriptBuffer,
    console: Console,
    on_resumable_exit: Callable[[str, Path], None] | None,
) -> SessionRuntime[DepsT, OutputT]:
    """Close `shell`, the session Pax started with, unless it closed already; return the session shown last."""
    # The session shown last restarts Pax: `/reload` and `/update` work in it.
    last = terminal.ended_in or shell
    closed = terminal.home_closed
    try:
        if not closed:
            with transcript.capture(console):
                # It ends for good when another session's reload or exit restarts or ends Pax.
                await shell.close(reason if last is shell else 'exit')
            closed = True
    finally:
        # An exception is ending Pax, so `chat` gets no further. A session can end with reason `'error'` without one.
        if not (completed and closed):
            _report_resumable(last, on_resumable_exit)
    return last


def _reload_shell(
    last: SessionRuntime[DepsT, OutputT],
    *,
    agent: AbstractAgent[DepsT, OutputT],
    rebuild_stock: Callable[[Sequence[AgentCapability[DepsT]]], AbstractAgent[DepsT, OutputT]] | None,
    deps: DepsT,
    plugins: Sequence[AgentCapability[DepsT]],
    console: Console,
    builtin_plugins: Sequence[PluginSettings],
    use_defaults: bool,
    use_stock_defaults: bool,
    transcript: TranscriptBuffer,
    load_plugins: bool,
    settings_for: Callable[[ProjectSettings], Settings] | None,
) -> SessionRuntime[DepsT, OutputT]:
    """Reload Pax's modules and rebuild the session Pax started with from `last`, the session shown last.

    A setting saved since `last` applied it, such as with `pax config set`, takes the value `settings_for` starts
    Pax with, where launch flags and the project file still win; without `settings_for`, `last` keeps its own.
    """
    settings, usage_limits, project = last.context.settings, last.session.usage_limits, last.context.project
    if settings_for is not None:
        # The project keys are checked again against what is approved and saved now; the file is not read again.
        project = with_current_approvals(project, store=last.context.store)
        held = settings.model_dump(exclude_unset=True)
        saved = last.context.store.load().model_dump(exclude_unset=True)
        starting = settings_for(project).model_dump(exclude_unset=True)
        updated: dict[str, object] = {}
        for field in SETTING_FIELDS.values():
            # A key the session holds as saved keeps its value, also one `/set` chose over a launch flag.
            values = held if held.get(field, ...) == saved.get(field, ...) else starting
            if field in values:
                updated[field] = values[field]
        settings = Settings.model_validate(updated)
        # A caller's own cap stays unless the reload changes the limit.
        if settings.request_limit != last.context.settings.request_limit:
            usage_limits = replace(usage_limits or UsageLimits(), request_limit=settings.request_limit)

    def rebuild(shell: SessionRuntime[DepsT, OutputT] = last) -> SessionRuntime[DepsT, OutputT]:
        rebuilt = create_shell(
            rebuild_stock(()) if rebuild_stock is not None else agent,
            deps=deps,
            plugins=plugins,
            usage_limits=usage_limits,
            console=console,
            settings=settings,
            store=SettingsStore(shell.context.store.path, typed_paths=shell.context.store.typed_paths),
            builtin_plugins=(
                STOCK_PLUGINS if use_stock_defaults else DEFAULT_PLUGINS if use_defaults else builtin_plugins
            ),
            project=project,
            message_history=shell.session.messages,
            summary=shell.session.summary,
            launched=shell.sessions.launched,
            transcript=transcript,
            load_plugins=load_plugins,
            workspace=Path(shell.session.workspace),
            agent_folder=shell.session.agent_folder,
            settings_for=shell.context.settings_for,
            # The launch's limit, with what `/plugins enable` and `/plugins add` allowed since.
            only_plugins=shell.process.plugins.only,
            launch_plugins=tuple(shell.process.plugins.launch),
            # A reload keeps the decision, also one held for the session only, as in your home folder.
            trust=shell.session.trust,
        )
        # The same saved conversation: keep the diffs its earlier writes recorded.
        rebuilt.session.track_write_diffs(shell.session.write_diff_entries())
        return rebuilt

    return reload_pax(rebuild)


def _continued_conversation(
    last: SessionRuntime[DepsT, OutputT], *, home: SessionRuntime[DepsT, OutputT]
) -> str | None:
    """The conversation `home` resumes after a failed reload: that of `last`, the session shown that asked for it.

    `home`, the session Pax started with, resumes nothing when it asked for the reload itself.
    """
    return None if last is home else last.session.conversation_id


def _report_reload_failure(exc: Exception, *, console: Console) -> None:
    message = f'Reload failed: {type(exc).__name__}: {exc}'
    console.print(terminal_plain_text(message), style=theme.color(theme.ERROR), markup=False)
    if isinstance(exc, ImportError) and exc.name and exc.name.startswith('pydantic_ai_harness'):
        console.print(
            'Harness is not refreshed by /reload. Restart Pax with the same launch options and '
            '--resume to continue this session. Keep the worktree if asked to remove it.',
            style=theme.color(theme.INFO),
            markup=False,
        )


async def _serve_again(loader: SessionPlugins[DepsT], web: WebHandoff | None, *, console: Console) -> None:
    """Serve `web` again, the web UI Pax served before `/update` restarted it; nothing without one."""
    if web is not None:
        from pydantic_ai_pax.cli.web import serve_again
        from pydantic_ai_pax.ui.rendering.rendering import linkify_text

        console.print(linkify_text(await serve_again(loader, web)), highlight=False)


def _opener(
    shell: SessionRuntime[DepsT, OutputT],
    *,
    agent: Callable[[], AbstractAgent[DepsT, OutputT]],
    deps: DepsT,
    plugins: Sequence[AgentCapability[DepsT]],
    settings: Callable[[ProjectSettings], Settings],
    load_plugins: bool,
    console: Callable[[], Console],
) -> Callable[[Path | None], SessionRuntime[DepsT, OutputT]]:
    """Builds a session the web UI opens beside `shell`, in a directory, by default the one Pax started in."""
    launched_in, launch_project = Path(shell.session.workspace), shell.context.project

    def build(directory: Path | None) -> SessionRuntime[DepsT, OutputT]:
        workspace, project = opened_project(
            directory, launched_in=launched_in, launch_project=launch_project, store=shell.context.store
        )
        return create_shell(
            agent(),
            deps=deps,
            plugins=plugins,
            usage_limits=shell.session.usage_limits,
            console=console(),
            settings=settings(project),
            store=None,
            builtin_plugins=(),
            project=project,
            headless=True,
            load_plugins=load_plugins,
            workspace=workspace,
            agent_folder=shell.session.agent_folder,
            process=shell.process,
            signals=False,
            settings_for=settings,
        )

    return build


def _report_own_plugins(loader: SessionPlugins[DepsT], console: Console) -> None:
    """One line for each loaded plugin Pax does not ship, naming the tools it gives the model."""
    shipped = {declaration.factory for declaration in loader.process.builtin.values()}
    for entry in loader.entries():
        if entry.loaded is None or entry.declaration.factory in shipped:
            continue
        tools = plugin_tool_names(entry.loaded)
        offers = f'tools {", ".join(tools)}' if tools else plugin_summary(entry.loaded)
        line = terminal_plain_text(f'Plugin {entry.name}: {offers}')
        console.print(line, style=theme.color(theme.INFO), markup=False, highlight=False)


def _report_project_plugins(loader: SessionPlugins[DepsT], console: Console) -> None:
    waiting = [entry.name for entry in loader.entries() if entry.project and entry.loaded is None]
    if waiting:
        console.print(
            f'Project plugins not loaded; approve one with /plugins enable NAME: {terminal_plain_text(", ".join(waiting))}',
            style=theme.color(theme.INFO),
            markup=False,
        )
