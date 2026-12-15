"""`pax --web`: Pax with no terminal prompt, driven only from the web UI, logging the conversation as it goes."""

import os
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import cast

from anyio import CancelScope, create_task_group, get_cancelled_exc_class, to_thread
from rich.console import Console

from pydantic_ai.agent import AbstractAgent
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.builtin_plugins.web import WebPlugin
from pydantic_ai_pax.cli.self_update import WebHandoff
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS, STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings, load_project_settings, with_current_approvals
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import DepsT, SessionEndReason
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.plugins.process_plugins import handling
from pydantic_ai_pax.runtime.imported_sessions import ImportSource
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.session_workspace import SessionWorkspace, workspace_directory
from pydantic_ai_pax.runtime.workspace_trust import undecided_notice
from pydantic_ai_pax.ui.rendering.rendering import linkify_text

WEB = 'web'
LAUNCHER_HOST = '127.0.0.1'
"""The built-in plugin `--web` loads for this session, whether or not it is enabled."""


async def run_web(
    *,
    settings_for: Callable[[ProjectSettings], Settings],
    store: SettingsStore,
    project: ProjectSettings,
    console: Console,
    agent: AbstractAgent[object, object] | None = None,
    deps: object = None,
    resume: str | None = None,
    resume_from: ImportSource | None = None,
    session_id: str | None = None,
    fork_session: bool = False,
    port: int | None = None,
    token: str | None = None,
    restart: WebHandoff | None = None,
    only_plugins: Collection[str] | None = None,
    launch_plugins: Sequence[str] = (),
    agent_folder: Path | None = None,
) -> None:
    """Load the stock plugins and `web`, start the web UI, and run turns the browser enters until Ctrl+C.

    `console` gets the transcript as plain text. Nothing saved changes: `web` loads for this launch only, as do
    `launch_plugins`, in every session.
    `agent`, from `--agent`, replaces the stock agent in every session, which then loads no plugin but `web`
    unless `only_plugins` is passed (pass `only_plugins=('web',)` with `launch_plugins` to load `web` and the
    launched ones, as `pax --web --agent ... -x NAME` does); it runs with `deps`.
    `resume`, `session_id`, and `fork_session` work as for `chat`, except that `resume` needs an ID.
    `only_plugins` loads only those plugins, as for `chat`; name `web` among them.

    `project` is the launch directory's project file and `settings_for` the settings Pax starts with
    beside a project file. Each session runs in its own directory: `resume` starts there, `/resume ID`
    moves there, and `/cd DIRECTORY` starts a new session in another one (see `SessionWorkspace`).

    `port` replaces the saved port for this launch. `token` replaces the token `web` makes, for a launcher
    that keeps it, such as the `worktrees` plugin: Pax then listens on 127.0.0.1 whatever the saved
    address, prints the address without the token as `Web UI running at http://127.0.0.1:PORT/`, which
    is how a launcher that passed port 0 learns the port, and opens no browser.

    `restart` is the web UI the build before `/update` served: Pax serves it again on that port with that
    token, opening no browser, so the pages it had reconnect. After `/update`, this raises `Relaunch`.
    """
    if resume == '':
        raise ValueError('--web needs an explicit --resume SESSION-ID; the sidebar lists the others')
    launched_in, launch_project = await to_thread.run_sync(lambda: Path.cwd().resolve()), project
    workspace = None
    if resume and resume_from is None and (saved := await _start_in(store=store, conversation_id=resume)):
        workspace, project = saved
    if project.pending_notice is not None:
        console.print(project.pending_notice, markup=False)
    shell = _web_session(
        settings_for=settings_for,
        project=project,
        console=console,
        workspace=workspace,
        agent=agent,
        deps=deps,
        store=store,
        only_plugins=only_plugins,
        launch_plugins=launch_plugins,
        agent_folder=agent_folder,
    )
    if (notice := undecided_notice(shell.session.trust)) is not None:
        console.print(notice, markup=False)
    # Sessions opened from the browser name the input they drop here, as no terminal shows them.
    shell.process.live.shown_console = console
    with open(os.devnull, 'w', encoding='utf-8') as sink:
        # Sessions opened from the browser log nothing: their output would interleave with this one's.
        shell.process.live.build = lambda directory: _web_session(
            settings_for=settings_for,
            project=with_current_approvals(launch_project, store=store)
            if directory in (None, launched_in)
            else load_project_settings(directory, store=store),
            console=Console(file=sink, force_terminal=False),
            workspace=directory or launched_in,
            agent=agent,
            deps=deps,
            process=shell.process,
            agent_folder=agent_folder,
        )
        await _serve_web(
            shell,
            console=console,
            resume=resume,
            resume_from=resume_from,
            session_id=session_id,
            fork_session=fork_session,
            port=port,
            token=token,
            restart=restart,
            own_agent=agent is not None,
        )


def _web_session(
    *,
    settings_for: Callable[[ProjectSettings], Settings],
    project: ProjectSettings,
    console: Console,
    workspace: Path | None,
    agent: AbstractAgent[object, object] | None,
    deps: object = None,
    store: SettingsStore | None = None,
    process: PaxProcess[object] | None = None,
    only_plugins: Collection[str] | None = None,
    launch_plugins: Sequence[str] = (),
    agent_folder: Path | None = None,
) -> SessionRuntime[object, object]:
    """A session of `pax --web` in `workspace`: over a new process with `store`, or joining `process`.

    With `agent`, the session runs it with `web` (and, when `only_plugins` is set, the allowed and launched
    plugins); without, a new stock agent with the plugins.
    """
    settings = settings_for(project)
    load_plugins = agent is None or (
        process.plugins.only is not None if process is not None else only_plugins is not None
    )
    shell = create_shell(
        # The stock agent runs with `deps=None`, as `--agent` is what passes deps.
        cast('AbstractAgent[object, object]', create_stock_agent()) if agent is None else agent,
        deps=deps,
        plugins=(),
        usage_limits=UsageLimits(request_limit=settings.request_limit),
        console=console,
        settings=settings,
        store=store,
        builtin_plugins=() if process is not None else STOCK_PLUGINS if agent is None else DEFAULT_PLUGINS,
        project=project,
        headless=True,
        load_plugins=load_plugins,
        # The browser reaches the session through `web`, so it loads even where every other plugin is off.
        kept_plugins=frozenset({WEB}),
        workspace=workspace,
        agent_folder=agent_folder,
        process=process,
        # Ctrl+C reaches the session Pax started with, which ends Pax; the others are interrupted from the browser.
        signals=process is None,
        settings_for=settings_for,
        only_plugins=only_plugins,
        launch_plugins=launch_plugins,
    )
    SessionWorkspace(
        session=shell.session,
        context=shell.context,
        loader=shell.loader,
        status=shell.status,
        settings=settings_for,
        busy=shell.background_running,
    ).attach(sessions=shell.sessions, commands=shell.commands)
    return shell


async def _serve_web(
    shell: SessionRuntime[object, object],
    *,
    console: Console,
    resume: str | None,
    resume_from: ImportSource | None,
    session_id: str | None,
    fork_session: bool,
    port: int | None,
    token: str | None,
    restart: WebHandoff | None,
    own_agent: bool,
) -> None:
    """Run `shell`, the session Pax started with, serving the web UI until it ends; other live sessions end first."""
    reason: SessionEndReason = 'error'
    served: WebHandoff | None = None
    async with shell.process, shell.agent:
        try:
            # Closed once naming has stopped, so naming never runs on a closing session.
            async with create_task_group() as workers:
                workers.start_soon(shell.process.namer.run)
                try:
                    notice = ''
                    if resume is not None or session_id is not None:
                        notice = await shell.sessions.start(
                            resume=resume,
                            resume_from=resume_from,
                            session_id=session_id,
                            fork=fork_session,
                            defer_notify=True,
                        )
                    await shell.loader.load_all()
                    if _loaded_web(shell.loader) is None:
                        with shell.loader.starting():
                            await shell.loader.load(WEB, reason='startup')
                    web = _loaded_web(shell.loader)
                    assert web is not None, 'a failed load raises'
                    # An agent of your own gets its approvals answered in the browser, but no tool it didn't define.
                    web.own_agent = own_agent
                    # Now that observability has subscribed and plugins have loaded.
                    await shell.sessions.finish_start()
                    if notice:
                        console.print(notice, markup=False)
                    # Before the page is reachable, so a browser opening a session at once finds Pax serving them.
                    async with shell.process.live.serving():
                        web.port = port
                        if restart is not None:
                            web.port, web.token = restart.port, restart.token
                        if token is not None:
                            # A launcher talks to it on this machine alone, whatever address the saved settings name.
                            web.token, web.listen = token, LAUNCHER_HOST
                        with handling(shell.loader.live_session):
                            if token is None and restart is None:
                                console.print(
                                    linkify_text(await shell.commands.execute_async(f'/{WEB}')), highlight=False
                                )
                            else:
                                url = await web.start()
                                # A launcher keeps its token, so the address it reads leaves the token out.
                                console.print(
                                    linkify_text(
                                        f'Web UI running at {url if token is None else url.partition("?")[0]}'
                                    ),
                                    highlight=False,
                                )
                        console.print('Prompts entered in the browser run here. Press Ctrl+C to quit.', markup=False)
                        reason = await shell.run()
                except get_cancelled_exc_class():
                    reason = 'exit'
                    raise
                finally:
                    workers.cancel_scope.cancel()
        finally:
            # Before closing the plugins stops the web UI.
            served = serving(shell.loader)
            with CancelScope(shield=True):
                await shell.close(reason)
    if (relaunch := shell.relaunch(web=served)) is not None:
        raise relaunch


def _loaded_web(loader: SessionPlugins[DepsT]) -> WebPlugin | None:
    loaded = next((entry.loaded for entry in loader.entries() if entry.name == WEB), None)
    return loaded.plugin if loaded is not None and isinstance(loaded.plugin, WebPlugin) else None


def serving(loader: SessionPlugins[DepsT]) -> WebHandoff | None:
    """The port and token of the web UI `loader`'s `web` plugin serves now; `None` while it serves none."""
    web = _loaded_web(loader)
    if web is None or web.server is None:
        return None
    return WebHandoff(port=web.server.port, token=web.token)


async def serve_again(loader: SessionPlugins[DepsT], handoff: WebHandoff) -> str:
    """Serve the web UI on the port and with the token Pax used before `/update`, opening no browser."""
    web = _loaded_web(loader)
    if web is None:
        return 'The web UI did not start again: the web plugin is off. Turn it on with /plugins enable web.'
    web.port, web.token = handoff.port, handoff.token
    try:
        return f'Web UI running at {await web.start()}'
    except OSError as exc:
        return f'The web UI did not start again on port {handoff.port}: {exc}. Start it on another with /web.'


async def _start_in(*, store: SettingsStore, conversation_id: str) -> tuple[Path, ProjectSettings] | None:
    """The directory a resumed session was saved in, with its project file; `None` when it is here."""
    conversations = SqliteSessionStore(database=store.path.with_name('sessions.db'))
    try:
        workspace = (await conversations.get(conversation_id=conversation_id)).summary.workspace
    except LookupError:
        return None  # Restoring it reports the unknown ID.
    if workspace == str(await to_thread.run_sync(lambda: Path.cwd().resolve())):
        return None
    try:
        directory = await to_thread.run_sync(workspace_directory, workspace)
    except ValueError as exc:
        raise ValueError(
            f'{exc} Session {conversation_id} was saved there; start without --resume to read it in the sidebar.'
        ) from exc
    return directory, await to_thread.run_sync(lambda: load_project_settings(directory, store=store))
