"""The terminal app: `chat`, its stock agent, and `open_stock_agent` for runs from code."""

import os
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Thread
from typing import TypeVar

from anyio import CancelScope, create_task_group, to_thread
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, RunContext
from pydantic_ai._deferred_capabilities import parse_loaded_capabilities
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits
from pydantic_ai_pax import warm_imports
from pydantic_ai_pax.cli.self_update import WebHandoff
from pydantic_ai_pax.commands import (
    Commands,
)
from pydantic_ai_pax.config import SETTING_FIELDS, PluginSettings, Settings
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS, STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings, load_project_settings, with_current_approvals
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.pax_docs import LEGACY_CAPABILITY_ID, ClaiDocs, PaxDocs
from pydantic_ai_pax.plugins import (
    SessionEndReason,
    SessionStart,
)
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.runtime.imported_sessions import ImportSource
from pydantic_ai_pax.runtime.launch import launch_session_id
from pydantic_ai_pax.runtime.reloading import reload_clai
from pydantic_ai_pax.runtime.session import (
    ModelDefaults,
    SessionModels,
    StockAgent,
    local_workspace,
    resolve_model_name,
)
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.strict_schemas import NON_STRICT_SCHEMAS
from pydantic_ai_pax.runtime.temporary_directory import temporary_directory
from pydantic_ai_pax.runtime.workspace_trust import describe
from pydantic_ai_pax.runtime.worktrees import Worktree
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.terminal import Terminal
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.welcome import print_welcome
from pydantic_ai_pax.ui.stderr_relay import relay_stderr
from pydantic_ai_pax.ui.telemetry_log import telemetry_log, unhandled_log
from pydantic_ai_pax.ui.terminal_background import terminal_background

DepsT = TypeVar('DepsT')
OutputT = TypeVar('OutputT')


def _resumed_docs(ctx: RunContext[None]) -> ClaiDocs | None:
    return ClaiDocs() if LEGACY_CAPABILITY_ID in parse_loaded_capabilities(ctx.messages) else None


def create_agent(model: str | None = None) -> Agent[None, str]:
    """Build the base Pax agent. The coding tools come from the built-in `coder` plugin, not from here."""
    return Agent(model, deps_type=type(None), capabilities=[PaxDocs(), _resumed_docs])


def create_stock_agent(model: Model | str | None = None) -> StockAgent[None, str]:
    """Build the CLI-owned template; caller-supplied agents are never reconstructed.

    It is named `clai2`, which its run spans carry and which Logfire Agent Control addresses it by.
    """
    return StockAgent(
        model,
        deps_type=type(None),
        output_type=str,
        capabilities=[PaxDocs(), _resumed_docs],
        name='clai2',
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
    then `capabilities`, all bound at construction so delegated tasks carry them too. It works in
    `workspace` on this machine unless one of `capabilities` supplies a workspace, such as a sandbox.
    Commands get this process's environment minus LLM provider API keys. Model names, the agent's own
    and any a run passes, resolve as in the CLI and get Pax's per-model defaults. Without `model`,
    each run must pass one.

    `plugin_settings` maps a built-in's id to settings merged over its stock ones, such as
    `{'coder': {'sub_agents': False}}`. Unlike in the CLI, `coder`'s `task_control` is off: pass
    `{'coder': {'task_control': True}}` to give the model the task tools and background delegation.
    Nothing saved for the `pax` CLI applies: no saved or drop-in
    plugins, no project `.clai/settings.json`, no saved model settings or `chain:` fallback chains.
    Raises `UserError` when `plugin_settings` names another plugin, and `PluginSettingsError` when a
    built-in rejects its merged settings.

    The agent and its plugins close when the context exits.
    """
    from pydantic_ai_pax.models.model_settings import default_model_settings

    stock = {plugin.id: plugin for plugin in STOCK_PLUGINS if plugin.id in ('coder', 'repo_context', 'compaction')}
    # Task control is opt-in for an application's agent, unlike in the CLI.
    defaults: Mapping[str, Mapping[str, JsonValue]] = {'coder': {'task_control': False}}
    overrides = plugin_settings or {}
    if unknown := sorted(overrides.keys() - stock.keys()):
        raise UserError(
            f'`plugin_settings` configures only {", ".join(map(repr, stock))}, not {", ".join(map(repr, unknown))}.'
        )
    declarations = [
        plugin.model_copy(
            update={'settings': {**plugin.settings, **defaults.get(plugin.id, {}), **overrides.get(plugin.id, {})}}
        )
        for plugin in stock.values()
    ]
    # Unlike `create_stock_agent`, no guide to customizing the terminal app, whose plugins never load here.
    template = StockAgent(
        model if isinstance(model, Model) else None, deps_type=type(None), output_type=str, capabilities=[]
    )
    reason: SessionEndReason = 'error'
    # A private settings store keeps the user's saved and drop-in plugins out; plugin output goes nowhere.
    root = Path(workspace).resolve()
    async with temporary_directory(prefix='pax-') as config:
        with open(os.devnull, 'w', encoding='utf-8') as sink:
            console = Console(file=sink, force_terminal=False)
            store = SettingsStore(config / 'config.db')
            models = ModelResolver(console=console, store=store)
            model_defaults = ModelDefaults[None](lambda name: default_model_settings(model=name, saved={}))
            loader = SessionPlugins[None](
                store=store,
                console=console,
                commands=Commands(workspace=lambda: root),
                session_start=lambda: SessionStart(
                    agent=template, settings=Settings(model=model if isinstance(model, str) else None)
                ),
                builtin=declarations,
                workspace=lambda: root,
                resolve_model=models.resolve,
                model_settings=model_defaults.defaults,
            )
            models.plugins = loader.model_providers
            try:
                for declaration in declarations:
                    await loader.load(declaration.id)
                bound: list[AgentCapability[None]] = [*loader.run_capabilities(), *capabilities, NON_STRICT_SCHEMAS]
                if (local := local_workspace(bound, root)) is not None:
                    bound.append(local)
                agent = template.with_plugins(
                    [
                        *bound,
                        SessionModels[None](lambda _, name: resolve_model_name(models.resolve, name)),
                        model_defaults,
                    ],
                    model=model if isinstance(model, str) else None,
                )
                async with agent:
                    yield agent
                reason = 'exit'
            finally:
                with CancelScope(shield=True):
                    await loader.close(reason)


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
    launch_plugins: Sequence[str] = (),
) -> None:
    """Start an asyncio terminal conversation with a caller-supplied agent.

    Esc cancels the current turn; Ctrl+C also clears idle input. Ctrl+D and `/exit` quit.
    Failed and cancelled turns retain their captured history. Resume never replays tools.
    `resume_from` imports `resume` from Claude Code or Codex instead; an empty `resume` browses its sessions.
    `project` is the parsed `.clai/settings.json`; layer its overrides into `settings` yourself.
    `load_plugins=False` loads no built-in, project, saved, or drop-in plugin and turns `/plugins` off for this
    session only; saved plugin preferences are untouched.
    `launch_plugins` names plugins to load for this launch even when disabled, as `pax -x NAME` does; nothing
    saved changes, and `/reload` keeps them. A name no plugin has, one only the project declares, or any with
    `load_plugins=False` raises `ValueError` before the session starts.
    `resume` restores a saved conversation (`''` opens the browser); `fork_session` then continues in a copy.
    `session_id` names the new conversation, or the copy. These follow the CLI's rules: a bad combination,
    or a `session_id` that is not a UUID, raises `ValueError` before anything is drawn.
    `worktree` is the checkout `--worktree` opened; its path and branch are shown under the launch banner.
    `web` is the web UI Pax served before `/update` restarted it: the `web` plugin serves it again, with no
    browser opening, so its open pages reconnect.
    `settings_for` gives the settings of a session the web UI opens in another directory, beside that one's
    project file; without it, such a session starts with `settings`. `/reload` also takes from it each setting
    saved since the session applied it; without it, the session keeps its own. The terminal shows one session at a
    time: `/resume` of one the web UI has open shows that one, and the other stays live.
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
        launch_plugins=launch_plugins,
    )
    with theme.use(lambda: shell.context.settings.theme, background=background), transcript.capture(console):
        await _decide_trust(shell, console=console)
    fresh = False
    warming: Thread | None = None
    served: WebHandoff | None = None
    with (
        telemetry_log(shell.context.store.path.with_name('telemetry.log'), console=console),
        unhandled_log(
            shell.context.store.path.with_name('asyncio.log'),
            ('asyncio',),
            notice='The event loop reported problems, such as connections reset while closing',
            console=console,
        ),
        relay_stderr() if console.is_terminal else nullcontext(),
    ):
        async with agent:
            while True:
                reason: SessionEndReason = 'error'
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
                    background=background,
                ):
                    try:
                        # Sessions the web UI opens run beside this one, from the start: plugins may open some.
                        async with create_task_group() as workers, shell.process.live.serving():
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
                    except BaseExceptionGroup as exc:
                        if len(exc.exceptions) == 1:
                            raise exc.exceptions[0] from None
                        raise
                    finally:
                        served = terminal.served
                        last = await _close_home_shell(
                            shell, terminal, reason=reason, transcript=transcript, console=console
                        )
                if not last.reload_requested:
                    break
                last.reload_requested = False
                assert warming is not None, 'a reload follows a run, which started warming'
                warming.join()
                try:
                    shell = _reload_shell(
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
                    with transcript.capture(console):
                        console.print('Pax reloaded. Conversation preserved.', style=theme.color(theme.INFO))
                    fresh = True
            if (relaunch := last.relaunch(web=served)) is not None:
                raise relaunch


def _terminal_background(console: Console) -> str | None:
    """The terminal's background, asked only when `console` is that terminal, as `theme.use(output=...)` is gated."""
    return terminal_background() if console.is_terminal else None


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
    background: str | None,
    launch_plugins: Sequence[str],
) -> SessionRuntime[DepsT, OutputT]:
    """Build the session Pax starts with, under the launch banner, in colours for the terminal's `background`."""
    with (
        theme.use(lambda: settings.theme if settings is not None else 'default', background=background),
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
            launch_plugins=launch_plugins,
        )


async def _decide_trust(
    shell: SessionRuntime[DepsT, OutputT],
    *,
    console: Console,
    ask: Callable[[str], Awaitable[bool | None]] | None = None,
) -> None:
    """Ask whether you trust the folder of `shell`, the session Pax starts with, unless you decided before.

    Asked only with a terminal to answer in, before any plugin loads or turn runs, through `ask` (by default
    the inline question), and kept in your settings unless dismissed (`None`), which keeps the folder untrusted
    for this session and asks again next launch. Nothing the folder holds is read to decide whether to ask,
    only its file names to say what trusting it covers.
    """
    trust = shell.session.trust
    assert trust is not None, 'create_shell sets the trust of every session it builds'
    if trust.decided or not (console.is_terminal and sys.stdin.isatty()):
        return
    if ask is None:
        from pydantic_ai_pax.ui.menus.trust_prompt import ask_trust

        ask = partial(ask_trust, console=console)
    trusted = await ask(await to_thread.run_sync(describe, trust, Path(shell.session.workspace)))
    if trusted is None:
        console.print(
            "Untrusted for this session: instruction files and skills reach the model as the repository's. "
            '/trust changes it.',
            style=theme.color(theme.INFO),
            markup=False,
        )
        return
    await shell.process.decide_trust(trust, trusted=trusted)
    level = 'Trusted' if trusted else "Untrusted: instruction files and skills reach the model as the repository's"
    held = '' if trust.scope.remembered else ' for this session'
    console.print(f'{level}{held}. /trust changes it.', style=theme.color(theme.INFO), markup=False)


async def _start_session(
    shell: SessionRuntime[DepsT, OutputT],
    *,
    resume: str | None,
    resume_from: ImportSource | None,
    session_id: str | None,
    fork: bool,
    fresh: bool,
    web: WebHandoff | None,
    console: Console,
) -> None:
    """Apply the launch options to `shell`, then load its plugins and serve `web` again."""
    # Apply launch options first, so plugins start with the conversation they name. The browser waits for
    # plugins, whose models may name its sessions, and until it picks one, telemetry has no session to assign.
    browse = resume == ''
    restored = bool(resume)
    notice = ''
    if not browse and (resume is not None or session_id is not None):
        notice = await shell.sessions.start(resume=resume, resume_from=resume_from, session_id=session_id, fork=fork)
    with shell.defer_identity() if browse else nullcontext():
        await shell.loader.load_all(fresh=fresh)
        _report_project_plugins(shell.loader, console)
        await _serve_again(shell.loader, web, console=console)
        if restored:
            # Now that observability has subscribed and renderers have loaded.
            shell.session.record_resumed()
            await shell.sessions.show_resumed()
        if browse:
            notice = await shell.sessions.start(resume='', resume_from=resume_from, session_id=session_id, fork=fork)
        if notice:
            console.print(notice, markup=False)


async def _close_home_shell(
    shell: SessionRuntime[DepsT, OutputT],
    terminal: Terminal[DepsT, OutputT],
    *,
    reason: SessionEndReason,
    transcript: TranscriptBuffer,
    console: Console,
) -> SessionRuntime[DepsT, OutputT]:
    """Close `shell`, the session Pax started with, unless it closed already; return the session shown last."""
    # The session shown last restarts Pax: `/reload` and `/update` work in it.
    last = terminal.ended_in or shell
    if not terminal.home_closed:
        with transcript.capture(console):
            # It ends for good when another session's reload or exit restarts or ends Pax.
            await shell.close(reason if last is shell else 'exit')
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

    A setting saved since `last` applied it, such as with `/config set`, takes the value `settings_for` starts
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
    return reload_clai(
        lambda shell=last: create_shell(
            rebuild_stock(()) if rebuild_stock is not None else agent,
            deps=deps,
            plugins=plugins,
            usage_limits=usage_limits,
            console=console,
            settings=settings,
            store=SettingsStore(shell.context.store.path),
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
            settings_for=shell.context.settings_for,
            launch_plugins=tuple(shell.process.plugins.launch),
            # A reload keeps the decision, also one held for the session only, as in your home folder.
            trust=shell.session.trust,
        )
    )


def _continued_conversation(
    last: SessionRuntime[DepsT, OutputT], *, home: SessionRuntime[DepsT, OutputT]
) -> str | None:
    """The conversation `home` resumes after a failed reload: that of `last`, the session shown that asked for it.

    `home`, the session Pax started with, resumes nothing when it asked for the reload itself.
    """
    return None if last is home else last.session.conversation_id


def _report_reload_failure(exc: Exception, *, console: Console) -> None:
    console.print(f'Reload failed: {type(exc).__name__}: {exc}', style=theme.color(theme.ERROR), markup=False)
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

        console.print(await serve_again(loader, web), markup=False)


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
        project = (
            with_current_approvals(launch_project, store=shell.context.store)
            if directory in (None, launched_in)
            else load_project_settings(directory, store=shell.context.store)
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
            workspace=directory or launched_in,
            process=shell.process,
            signals=False,
            settings_for=settings,
        )

    return build


def _report_project_plugins(loader: SessionPlugins[DepsT], console: Console) -> None:
    waiting = [entry.name for entry in loader.entries() if entry.project and entry.loaded is None]
    if waiting:
        console.print(
            f'Project plugins not loaded; approve one with /plugins enable NAME: {", ".join(waiting)}',
            style=theme.color(theme.INFO),
        )
