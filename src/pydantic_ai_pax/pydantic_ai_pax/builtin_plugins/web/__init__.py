"""Open this session in your browser: a local web UI with streaming chat, tool cards, and a sessions sidebar.

The built-in `web` plugin, off by default. `/web` starts the server and opens the browser; `pax --web`
starts Pax with only the browser to drive it. The terminal and the browser drive the same session.
"""

import html
import ipaddress
import os
import secrets
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from anyio import CancelScope, to_thread
from pydantic import BaseModel, ConfigDict, Field, field_validator
from rich.console import RenderableType

from pydantic_ai import AgentStreamEvent
from pydantic_ai.agent.abstract import AgentInstructions
from pydantic_ai.capabilities import AgentCapability, HandleDeferredToolCalls, WrapperCapability
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, RunContext
from pydantic_ai.toolsets import AgentToolset
from pydantic_ai_harness.ask_user import AskUser
from pydantic_ai_pax.builtin_plugins.ask_user_menu import TerminalAnswerer, render_question
from pydantic_ai_pax.builtin_plugins.web.app import ASGIApp, create_app
from pydantic_ai_pax.builtin_plugins.web.server import WebServer
from pydantic_ai_pax.builtin_plugins.web.service import Observer, WebService
from pydantic_ai_pax.builtin_plugins.web.workspaces import conversation_switched
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.mcp.settings import LOOPBACK_HOSTS
from pydantic_ai_pax.plugins import (
    CommandEnd,
    ConversationChanged,
    ForkEnd,
    HistoryReplaced,
    InstallProgress,
    Plugin,
    PluginHost,
    SessionEnd,
    TaskProgress,
    TurnEnd,
)
from pydantic_ai_pax.runtime.permissions import approval_handler, ask_call_approvals
from pydantic_ai_pax.ui.browser import open_browser

USAGE = 'Usage: /web [start|stop|status]'


HTTP_PORT = 80


def _unspecified(host: str) -> bool:
    """Whether `host` is an address meaning every interface, in any spelling, such as `0.0.0.0` or `::0`."""
    try:
        return ipaddress.ip_address(host).is_unspecified
    except ValueError:  # A host name, not an address.
        return False


class WebSettings(BaseModel):
    """Where the web UI listens, and whether `/web` opens the browser."""

    model_config = ConfigDict(extra='forbid', use_attribute_docstrings=True)

    host: str = '127.0.0.1'
    """The address to listen on. Keep it local: anyone who reaches it with the token can run commands as you."""

    @field_validator('host')
    @classmethod
    def _one_address(cls, value: str) -> str:
        value = value.strip().removeprefix('[').removesuffix(']')
        if not value or _unspecified(value):
            # Requests must name the address the server listens on, which a wildcard does not say.
            raise ValueError('listen on one address, such as 127.0.0.1, not on every interface')
        return value

    port: int = Field(default=0, ge=0, le=65535)
    """The port to listen on; 0 picks a free one each launch."""
    open_browser: bool = True
    """Open the browser when the server starts."""
    ask_user: bool = True
    """Answer the model's questions and `/permissions` approvals in the browser too, taking over from `ask_user` while loaded."""


class WebPlugin(Plugin[WebSettings]):
    """Drive this session from a local web UI: streaming chat, tool cards, sessions sidebar. /web starts it."""

    scope = 'process'
    """One server for the whole process, which shows every live session; see `WebService`."""

    def __init__(self, host: PluginHost[None], settings: WebSettings) -> None:
        super().__init__(host, settings)
        self.token = secrets.token_urlsafe(32)
        """Checked on every request; new each launch, so an old link stops working, but kept across `/update`."""
        self.port: int | None = None
        """This launch's port, replacing the saved one, as `pax --web --port` sets it."""
        self.listen: str | None = None
        """This launch's address, replacing the saved one: loopback for a launcher's `pax --web --token-file`."""
        # Composer, screen, and picker console all follow the session asking.
        terminal = (
            TerminalAnswerer(full_screen=host.full_screen, console=host.console, composer=host.ask_in_composer)
            if host.console.is_terminal
            else None
        )
        self.service = WebService(host=host, terminal=terminal)
        self.server: WebServer | None = None
        self.url: str | None = None
        self._launch_page: Path | None = None
        self.own_agent = False
        """Whether the sessions run an agent of your own, as `pax --web --agent` sets: it gets no `ask_user_question`,
        a tool it didn't define, and the browser answers its other approvals, such as `requires_approval=True` tools',
        as well as the ones `/permissions` holds."""

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        observer = Observer(self.service)
        if not self.settings.ask_user:
            return (observer,)
        questions = _OfferedQuestions(AskUser(answerer=self.service.answerer), offered=lambda: not self.own_agent)
        own_approvals = HandleDeferredToolCalls[None](self._own_agent_approvals)
        return (
            observer,
            questions,
            approval_handler(self.service.answerer.approve, approve_plan=self.service.answerer.approve_plan),
            own_approvals,
        )

    def get_commands(self) -> Sequence[Command]:
        return (
            Command.subcommands(
                'web',
                'Open this session in your browser; /web stop ends the web UI',
                {'start': self._start_command, 'stop': self._stop_command, 'status': self._status_command},
                default='start',
                usage=USAGE,
                during_turn=True,
                args_during_turn=True,
            ),
        )

    def render(self, event: AgentStreamEvent) -> RenderableType | None:
        # With `ask_user` taken over, its call header and answer lines still belong in the transcript.
        return render_question(event) if self.settings.ask_user else None

    async def _start_command(self) -> str:
        started = self.url is None
        url = await self.start()
        if self.settings.open_browser:
            page = await to_thread.run_sync(_launch_page, url)
            previous, self._launch_page = self._launch_page, page
            if previous is not None:
                await to_thread.run_sync(partial(previous.unlink, missing_ok=True))
            # A `$BROWSER` command with `%s` runs in the foreground until the browser quits.
            await to_thread.run_sync(open_browser, page.as_uri(), abandon_on_cancel=True)
        return f'Web UI {"running" if started else "already running"} at {url}' + (
            '' if self._host in LOOPBACK_HOSTS else '\nOther machines can reach it: keep the link private.'
        )

    async def _stop_command(self) -> str:
        if self.url is None:
            return 'The web UI is not running.'
        if not self.host.console.is_terminal:
            raise ValueError('The browser is the only way to drive this Pax. Press Ctrl+C where it runs to quit.')
        await self.stop()
        return 'Web UI stopped.'

    def _status_command(self) -> str:
        if self.url is None:
            return 'The web UI is not running. Start it with /web.'
        return f'Web UI at {self.url} with {self.service.hub.clients} browser(s) connected.'

    @property
    def _host(self) -> str:
        """The address the server binds: the launcher's `listen`, else the setting."""
        return self.settings.host if self.listen is None else self.listen

    async def start(self) -> str:
        """Start serving, once; return the address with this launch's token."""
        if self.url is not None:
            return self.url
        host = self._host
        address = f'[{host}]' if ':' in host else host

        def app(port: int) -> ASGIApp:
            names = ('127.0.0.1', 'localhost', '[::1]', address)
            hosts = frozenset(f'{name}:{port}' for name in names)
            if port == HTTP_PORT:
                # Browsers leave the scheme's default port out of `Host`.
                hosts |= frozenset(names)
            return create_app(service=self.service, token=self.token, hosts=hosts)

        self.server = WebServer.serve(app, host=host, port=self.settings.port if self.port is None else self.port)
        self.url = f'http://{address}:{self.server.port}/?token={self.token}'
        return self.url

    async def stop(self) -> None:
        server, self.server, self.url = self.server, None, None
        # An action waiting on a dialog nobody can now answer backs out, which also lets its menu close.
        self.service.dialogs.cancel_all()
        if self._launch_page is not None:
            launch_page, self._launch_page = self._launch_page, None
            with CancelScope(shield=True):
                await to_thread.run_sync(partial(launch_page.unlink, missing_ok=True))
        if server is not None:
            await server.stop()
        # Its chat is in the page alone: a turn no page can watch, or answer, stops.
        await self.service.orchestrator.close()

    async def on_session_end(self, event: SessionEnd) -> None:
        await self.stop()
        self.service.close()

    async def on_turn_end(self, event: TurnEnd) -> None:
        # The run ended before the session saved its outcome; the browser's turn ended with the run.
        self.service.turn_ended()

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        try:
            # Before the page and the orchestrator follow the switch, so they find the workspace naming it.
            await conversation_switched(self.service, event)
        finally:
            self.service.conversation_changed(event)

    async def on_history_replaced(self, event: HistoryReplaced) -> None:
        self.service.history_replaced(event)

    async def on_command_end(self, event: CommandEnd) -> None:
        self.service.command_ended(event)

    async def on_task_progress(self, event: TaskProgress) -> None:
        self.service.task_progress(event)

    async def on_fork_end(self, event: ForkEnd) -> None:
        self.service.fork_ended(event)

    async def on_install_progress(self, event: InstallProgress) -> None:
        self.service.install_progress(event)

    async def _own_agent_approvals(
        self, ctx: RunContext[None], requests: DeferredToolRequests
    ) -> DeferredToolResults | None:
        # The stock agent's sessions leave these calls as they were, for a later handler or the run's output.
        if not self.own_agent:
            return None
        return await ask_call_approvals(requests, self.service.answerer.approve_call)


def _launch_page(url: str) -> Path:
    """A new page only you can read that forwards to `url`, so the token never appears in a browser command line.

    It is written through the descriptor `mkstemp` opened, never reopened by path, so it stays private.
    """
    descriptor, name = tempfile.mkstemp(prefix='pax-web-', suffix='.html')
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
        file.write(
            f'<!doctype html><meta http-equiv="refresh" content="0;url={html.escape(url)}">'
            f'<a href="{html.escape(url)}">Open Pax</a>'
        )
    return Path(name)


@dataclass
class _OfferedQuestions(WrapperCapability[None]):
    """`AskUser`, whose `ask_user_question` tool and its instructions the agent gets only while `offered()` says so."""

    offered: Callable[[], bool]

    def get_toolset(self) -> AgentToolset[None] | None:
        return super().get_toolset() if self.offered() else None

    def get_instructions(self) -> AgentInstructions[None] | None:
        # Its guidance names the tool, so it goes wherever the tool does.
        return super().get_instructions() if self.offered() else None
