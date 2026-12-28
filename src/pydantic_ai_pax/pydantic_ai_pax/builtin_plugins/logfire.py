"""Send traces of your agent runs to Logfire.

The default-enabled `observability` plugin: Logfire instrumentation owned by the plugin, not the process.

The same instance records failures Pax reports and recovers from: startup plugin load failures, failed turns,
failed slash commands other than usage errors, and failing plugin handlers; with `include_content` off, these
keep only the exception's type. With `ui_events` on, it also records
Pax's UI interactions (see `pydantic_ai_pax.ui.telemetry`).
With `token` naming a `/keys` entry, everything goes to that key's Logfire project, such as one a team shares.
With `variables_key` naming one holding a Logfire API key, the same instance can read the project's managed variables.

`settings_menu` declares the settings menu, shown in the terminal (turning the plugin on, `c` in `/plugins`, or
`/plugins configure observability`) and in the web UI's plugins panel. Each edit is saved at once, and the loader
loads the plugin again afterwards, so the next run uses it. Its first row runs the project setup in `logfire_setup`.
"""

import asyncio
import os
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal

import logfire
from anyio import CancelScope, to_thread
from opentelemetry.propagate import get_global_textmap, set_global_textmap
from opentelemetry.sdk.environment_variables import OTEL_BSP_MAX_EXPORT_BATCH_SIZE, OTEL_BSP_MAX_QUEUE_SIZE
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, JsonValue

from pydantic_ai.capabilities import AgentCapability, Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai_pax.builtin_plugins.logfire_destination import logfire_dir, parse_destination, remembered
from pydantic_ai_pax.builtin_plugins.logfire_live import live_view_url, project_url
from pydantic_ai_pax.builtin_plugins.logfire_session import SessionTracing, git_email
from pydantic_ai_pax.builtin_plugins.logfire_setup import Setup, run_setup
from pydantic_ai_pax.cli.self_update import installed
from pydantic_ai_pax.config.api_keys import KeyReference, load_keys
from pydantic_ai_pax.config.managed import load_managed_settings
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    ConversationDeleted,
    LiveSession,
    LiveSessions,
    PanelView,
    Plugin,
    PluginHost,
    PluginLoadFailed,
    SessionEnd,
    SessionStart,
    SidePanel,
    TurnEnd,
)
from pydantic_ai_pax.plugins.keys import choose_key
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, ModelFieldSource, SettingsMenu
from pydantic_ai_pax.runtime import agent_instrumentation
from pydantic_ai_pax.ui import telemetry

if TYPE_CHECKING:
    from opentelemetry.instrumentation.httpx import HTTPX2ClientInstrumentor, HTTPXClientInstrumentor


class LogfireAccount(BaseModel):
    """The Logfire account that signed in during project setup, and the `/keys` entry that setup saved."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True, hide_input_in_errors=True)
    email: str
    token: KeyReference


def _base_url(text: str) -> str:
    return parse_destination(text).base_url


class LogfireSettings(BaseModel):
    """Non-secret telemetry options; a token stays in `LOGFIRE_TOKEN`, Logfire's credential file, or `/keys`."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True, hide_input_in_errors=True)
    service_name: str = Field(default='pydantic-ai-pax', min_length=1)
    send_to_logfire: Literal[False, 'if-token-present'] = 'if-token-present'
    # Off unless chosen here, so a `LOGFIRE_TOKEN` set for another project never receives prompts or files.
    include_content: bool = False
    include_binary_content: bool = False
    user_tag: Literal['logfire-account', 'git-email', False] = Field(
        default='logfire-account',
        description='Tag session roots with the email of the Logfire account that signed in during project setup, '
        'or with git config user.email. Only the root and its `Pax session opened` log carry it.',
    )
    account: LogfireAccount | None = Field(
        default=None,
        description='Saved by project setup. Its email tags session roots only while `token` still names the '
        '/keys entry that setup saved, so pointing `token` elsewhere from any Pax build drops the tag.',
    )
    token: KeyReference | None = Field(
        default=None,
        description='A /keys entry holding the Logfire write token to send with, instead of LOGFIRE_TOKEN or the '
        'credentials file; its project receives the telemetry.',
    )
    variables_key: KeyReference | None = Field(
        default=None,
        description='A /keys entry holding a Logfire API key with the project:read_variables scope, instead of '
        "LOGFIRE_API_KEY, so capabilities can read managed variables through this plugin's Logfire instance. "
        'Write tokens cannot read them.',
    )
    base_url: Annotated[str, AfterValidator(_base_url)] | None = Field(
        default=None,
        description='The Logfire to send to, as the setup menu saves it: a host, its URL, or its MCP URL, saved as '
        'its https origin. Unset, the SDK uses LOGFIRE_BASE_URL, else the region the token names.',
    )
    httpx: bool = Field(
        default=False,
        description='Also trace HTTP requests made with httpx or httpx2. With message content included, capture headers and request and response bodies.',
    )
    ui_events: bool = Field(
        default=True,
        description='Also record UI interactions: menus, commands, settings, plugins, keys, and prompt actions. '
        'With message content included, submitted prompts carry their text.',
    )


SPAN_QUEUE_SIZE = 512
"""Finished spans held while export lags: OTel's default of 2,048 let a stalled exporter hold ~1 GiB with content."""


def _bound_span_queue() -> bool:
    """Size the batch span queues `logfire.configure` builds, unless `OTEL_BSP_MAX_QUEUE_SIZE` is set; whether it did."""
    if OTEL_BSP_MAX_QUEUE_SIZE in os.environ:
        return False
    batch = 0
    with suppress(ValueError):
        batch = int(os.environ.get(OTEL_BSP_MAX_EXPORT_BATCH_SIZE, ''))
    os.environ[OTEL_BSP_MAX_QUEUE_SIZE] = str(max(SPAN_QUEUE_SIZE, batch))
    return True


class LogfirePlugin(Plugin[LogfireSettings]):
    """Core instrumentation for every agent, without changing the supplied agent or global OTel providers.

    Pax's own turns get the per-run `Instrumentation` capability. Agents built elsewhere, such as
    the compaction summarizer and sub-agents, follow `Agent.instrument_all`, which the plugin points
    at the same instance while it is loaded and restores when it unloads.
    """

    shapes_context = False

    scope = 'process'
    """Global instrumentation, configured once for the process; `SessionTracing` keeps a root per session."""
    _active_httpx: ClassVar[list['LogfirePlugin']] = []
    """Live opt-in instances, ordered so HTTPX instrumentation can move to a remaining instance on unload."""

    def __init__(self, host: PluginHost[None], settings: LogfireSettings) -> None:
        super().__init__(host, settings)
        self._unsubscribe: list[Callable[[], None]] = []
        self._emails: dict[Path, str | None] = {}
        """With `git-email`, each live session workspace's email, `None` until Git answers: repositories can differ."""
        self._identifying: set[asyncio.Task[None]] = set()
        self._httpx_instrumentors: list[HTTPXClientInstrumentor | HTTPX2ClientInstrumentor] = []
        token, send_to_logfire = _destination(settings, host)
        self._sending = send_to_logfire is not False
        self._project: str | None = None
        """The project's page in Logfire, once Logfire named it."""
        api_key = _variables_key(settings, host)
        private_dir = logfire_dir()
        propagator = get_global_textmap()
        # Logfire has no queue size option, so the OTel variable is set process-wide only while it configures.
        bounded = _bound_span_queue()
        try:
            self.instance = logfire.configure(
                local=True,
                send_to_logfire=send_to_logfire,
                token=token,
                # Unset, the SDK reads `LOGFIRE_API_KEY`. It only uses the key once something reads a variable.
                api_key=api_key,
                service_name=settings.service_name,
                # Unset, the SDK runs `git rev-parse HEAD` in the launch directory and reports that repo's commit.
                service_version=installed().label,
                console=False,
                # Pax passes attributes, never f-strings. Inspecting the caller's source fails once that file
                # changes on disk mid-session, and the warning it prints to stderr tears through the live display.
                inspect_arguments=False,
                config_dir=private_dir,
                data_dir=private_dir,
                # UI events and handled errors name settings, keys, plugins, and events, such as `sessions.naming`,
                # `OPENAI_API_KEY`, or `SessionEnd`, that look like secrets. The callback only keeps those names, and
                # only on Pax's own records, so everything else is scrubbed as usual.
                # The default patterns miss Agent37's key header. With `OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_REQUEST`
                # naming it, HTTPX instrumentation exports it under both hyphen and underscore spellings.
                # The anchored pattern matches only the whole attribute name, so no other text matches.
                scrubbing=logfire.ScrubbingOptions(
                    callback=telemetry.keep_names,
                    extra_patterns=[r'^http\.request\.header\.x[-_]agent37[-_]key\Z'],
                ),
                advanced=logfire.AdvancedOptions(base_url=settings.base_url) if settings.base_url else None,
            )
        finally:
            # Even local SDK configuration replaces the process-wide propagator.
            set_global_textmap(propagator)
            if bounded:
                del os.environ[OTEL_BSP_MAX_QUEUE_SIZE]
        try:
            self.instrumentation = Instrumentation(
                settings=InstrumentationSettings(
                    tracer_provider=self.instance.config.get_tracer_provider(),
                    meter_provider=self.instance.config.get_meter_provider(),
                    include_content=settings.include_content,
                    include_binary_content=settings.include_binary_content,
                    # The run span keeps the whole history; repeating it on every model span grows the export queue.
                    include_message_history=False,
                )
            )
        except BaseException:
            _shutdown(self.instance)
            raise
        managed = load_managed_settings()
        self._session_tracing = SessionTracing(
            instance=self.instance,
            session_id=lambda: self.host.session_id,
            email=self._email,
            attributes={} if managed is None else managed.span_attributes(),
        )
        # UI records and plugin errors are Pax's own, so they share the session root's scope.
        self._pax = logfire.Logfire(config=self.instance.config, otel_scope=telemetry.SCOPE)

    # Tag the identity settings so older builds sharing the database can ignore them.
    requires = {
        'user_tag': ['logfire-user-tag'],
        'account': ['logfire-user-tag'],
        'httpx': ['logfire-httpx'],
        'variables_key': ['logfire-variables-key'],
    }

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (self._session_tracing, self.instrumentation)

    def get_side_panels(self) -> Sequence[SidePanel]:
        return (SidePanel(id='live', title='Logfire live view', icon='traces', view=self._live_view),)

    async def _live_view(self) -> PanelView:
        """The live view of the conversation's trace, focused on its latest run, once traces go to a project."""
        config = self.instance.config
        tokens = [config.token] if isinstance(config.token, str) else config.token or []
        if not self._sending or not tokens:
            return PanelView(note=NOT_SENDING)
        if self._project is None:
            base_url = config.advanced.generate_base_url(tokens[0])
            self._project = await project_url(SETUP, base_url=base_url, token=tokens[0])
            if self._project is None:
                return PanelView(note=f'{base_url} did not say which project the write token belongs to.')
        turn = self._session_tracing.turn()
        if turn is None:
            return PanelView(url=self._project)
        trace, run = turn
        return PanelView(url=live_view_url(self._project, trace=trace, run=run))

    def settings_menu(self) -> SettingsMenu:
        """The settings menu; its project row runs setup and its variables key row picks a `/keys` entry."""
        source = LogfireSource(self.host)
        return SettingsMenu(
            source=source,
            actions={
                PROJECT: partial(_set_up, host=self.host),
                VARIABLES_KEY: partial(_pick_variables_key, source=source),
            },
        )

    # The UI lifecycle goes only to this plugin's own instance: every enabled copy of the plugin hears these events.
    async def on_session_start(self, event: SessionStart) -> None:
        if self.settings.user_tag == 'git-email':
            await self._identify(self.host.directory)
        self._session_tracing.start()
        agent_instrumentation.claim(self.instrumentation.settings)
        if self.settings.httpx:
            # Joined before instrumenting, so a session starting meanwhile doesn't instrument too.
            first = not self._active_httpx
            self._active_httpx.append(self)
            if first:
                await to_thread.run_sync(self._instrument_httpx)
        # Subscribed even without `ui_events`, so handled errors are recorded and the root is bound as soon as
        # startup selects the conversation.
        self._unsubscribe.append(
            telemetry.subscribe(
                self._pax,
                root=self._session_tracing.root,
                include_content=self.settings.include_content,
                ui_events=self.settings.ui_events,
            )
        )
        if self.host.live is not None:
            self._unsubscribe.append(self.host.live.subscribe(partial(self._live_changed, self.host.live)))
        if self.settings.ui_events:
            model: JsonValue = None
            with suppress(KeyError):
                model = self.host.setting('model')
            with telemetry.parent_span(self._session_tracing.root()):
                self._pax.log('info', 'session started', attributes={'model': model or 'agent default'})

    def _instrument_httpx(self) -> None:
        # Imported here: HTTPX instrumentation is off by default, and the instrumentors are slow to import.
        from opentelemetry.instrumentation.httpx import HTTPX2ClientInstrumentor, HTTPXClientInstrumentor

        instrumentors = (HTTPXClientInstrumentor(), HTTPX2ClientInstrumentor())
        available = [
            instrumentor for instrumentor in instrumentors if not instrumentor.is_instrumented_by_opentelemetry
        ]
        provider = self.instance.config.get_tracer_provider()
        self.instance.instrument_httpx(
            capture_all=self.settings.include_content,
            tracer_provider=provider
            if self.settings.include_content
            else telemetry.ContentFreeTracerProvider(provider),
        )
        self._httpx_instrumentors = [
            instrumentor for instrumentor in available if instrumentor.is_instrumented_by_opentelemetry
        ]

    async def on_plugin_load_failed(self, event: PluginLoadFailed) -> None:
        with telemetry.parent_span(self._session_tracing.root()):
            telemetry.log_error(
                self._pax,
                'Plugin {plugin!r} failed to load',
                event.error,
                content=self.settings.include_content,
                attributes={'plugin': event.plugin},
            )

    async def on_turn_end(self, event: TurnEnd) -> None:
        with telemetry.parent_span(self._session_tracing.root()):
            # An error that left the agent run is already on the run's span; this records the rest, such as a
            # model that could not be resolved or a failing `on_turn_start`, which fail the turn before the run.
            if event.error is not None and not self._session_tracing.raised_in_run(event.error):
                telemetry.log_error(self._pax, 'Turn failed', event.error, content=self.settings.include_content)
            if self.settings.ui_events:
                self._pax.log('info', 'turn {outcome}', attributes={'outcome': event.outcome})

    def _email(self) -> str | None:
        """The email `user_tag` names for the current session: its workspace's Git email only with `git-email`."""
        if self.settings.user_tag == 'git-email':
            return self._emails.get(self.host.directory)
        account = self.settings.account
        if self.settings.user_tag == 'logfire-account' and account is not None and account.token == self.settings.token:
            return account.email
        return None

    async def _identify(self, workspace: Path) -> None:
        email = await git_email(cwd=workspace)
        self._emails[workspace] = email
        if email and self.host.live is not None:
            live = [session for session in self.host.live.listing() if session.directory == workspace]
            self._session_tracing.identify(_held(live), email)

    def _live_changed(self, sessions: LiveSessions) -> None:
        """End the roots of sessions that closed, and with `git-email` look up each new workspace's email."""
        live = sessions.listing()
        # The last session left: `on_session_end` ends its root with the reason.
        if not live:
            return
        self._session_tracing.switch(_held(live))
        if self.settings.user_tag != 'git-email':
            return
        for workspace in {session.directory for session in live} - self._emails.keys():
            self._emails[workspace] = None
            identifying = asyncio.get_running_loop().create_task(self._identify(workspace))
            self._identifying.add(identifying)
            identifying.add_done_callback(self._identifying.discard)

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        self._session_tracing.switch(_held(self.host.live.listing() if self.host.live is not None else []))

    async def on_conversation_deleted(self, event: ConversationDeleted) -> None:
        self._session_tracing.forget(event.conversation_id)

    async def on_session_end(self, event: SessionEnd) -> None:
        # HTTPX instrumentors are global: if another plugin instance remains, point them at its live provider.
        if self in self._active_httpx:
            self._active_httpx.remove(self)
        if self._httpx_instrumentors:
            for instrumentor in self._httpx_instrumentors:
                instrumentor.uninstrument()
            self._httpx_instrumentors.clear()
            if self._active_httpx:
                with CancelScope(shield=True):
                    await to_thread.run_sync(self._active_httpx[-1]._instrument_httpx)
        for unsubscribe in self._unsubscribe:
            unsubscribe()
        self._unsubscribe.clear()
        for identifying in tuple(self._identifying):
            identifying.cancel()
        agent_instrumentation.release(self.instrumentation.settings)
        self._session_tracing.end(event.reason)
        with CancelScope(shield=True):
            finished = await to_thread.run_sync(_shutdown, self.instance)
            if not finished:
                self.host.warn('Logfire shutdown timed out; some telemetry may not have been sent.')


def _held(live: Sequence[LiveSession]) -> set[str]:
    """The conversations `live` sessions hold."""
    return {session.session_id for session in live if session.session_id is not None}


NOT_SENDING = (
    'Traces stay on this machine: no Logfire project is set up. Pick one on the Logfire project row of '
    "this plugin's settings, and its live view shows here."
)
"""The live view panel without a project to show."""

CREDENTIALS_FILE = 'logfire_credentials.json'
"""The file the SDK writes on `logfire auth`/`projects use` and reads from `data_dir`."""
PROJECT = 'project'
"""The row that runs the project setup instead of editing a value."""
VARIABLES_KEY = 'variables_key'
"""The row naming the `/keys` entry managed variables are read with."""


def credentials() -> str:
    """Where the SDK would find a write token when no `/keys` entry is chosen, as a short note."""
    if os.getenv('LOGFIRE_TOKEN'):
        return 'LOGFIRE_TOKEN is set'
    if (logfire_dir() / CREDENTIALS_FILE).is_file():
        return 'credentials file found'
    return 'no LOGFIRE_TOKEN or credentials file'


_BOOLEAN = ('true', 'false')
_INCLUDED = {'true': 'included', 'false': 'left out'}
_PROJECT_ROW = FieldRow(
    key=PROJECT,
    label='Logfire project',
    # One short line each: the preview panel cuts long lines off.
    description='\n'.join(
        [
            'The Logfire project traces go to.',
            'Enter: choose a Logfire (US, EU, or another),',
            '  sign in in your browser, and pick a project.',
            '  Its write token is saved in /keys; only the',
            '  key name and your email are kept here.',
            'R: forget it, and use LOGFIRE_TOKEN or the',
            '  credentials file in pydantic-ai-pax/logfire/',
            '  under ~/.config (or $XDG_CONFIG_HOME).',
        ]
    ),
    default='LOGFIRE_TOKEN or credentials file',
)
_ROWS = (
    _PROJECT_ROW,
    FieldRow(
        key='send_to_logfire',
        label='Send to Logfire',
        description='Export traces when a token is found. Without one nothing is sent. Tokens never live here.',
        default='if-token-present',
        choices=('if-token-present', 'false'),
        choice_labels={'if-token-present': 'when a token is found', 'false': 'never'},
        allow_custom=False,
    ),
    FieldRow(
        key='service_name',
        label='Service name',
        description='The OpenTelemetry service.name that Pax traces are filed under in Logfire.',
        default='pydantic-ai-pax',
    ),
    FieldRow(
        key='include_content',
        label='Message content',
        description='Record prompts, responses, and tool arguments and results in spans.',
        default='false',
        choices=_BOOLEAN,
        choice_labels=_INCLUDED,
        allow_custom=False,
    ),
    FieldRow(
        key='include_binary_content',
        label='Binary content',
        description='Record images, audio, and other file data in spans. Needs message content included.',
        default='false',
        choices=_BOOLEAN,
        choice_labels=_INCLUDED,
        allow_custom=False,
    ),
    FieldRow(
        key='user_tag',
        label='User tag',
        description=LogfireSettings.model_fields['user_tag'].description or '',
        default='logfire-account',
        choices=('logfire-account', 'git-email', 'false'),
        choice_labels={'logfire-account': 'Logfire sign-in email', 'git-email': 'Git email', 'false': 'off'},
        allow_custom=False,
    ),
    FieldRow(
        key='httpx',
        label='HTTP requests',
        description=LogfireSettings.model_fields['httpx'].description or '',
        default='false',
        choices=_BOOLEAN,
        choice_labels={'true': 'recorded', 'false': 'off'},
        allow_custom=False,
    ),
    FieldRow(
        key='ui_events',
        label='UI events',
        description=LogfireSettings.model_fields['ui_events'].description or '',
        default='true',
        choices=_BOOLEAN,
        choice_labels={'true': 'recorded', 'false': 'off'},
        allow_custom=False,
    ),
    FieldRow(
        key=VARIABLES_KEY,
        label='Variables API key',
        description='\n'.join(
            [
                'Logfire API key (project:read_variables scope) for',
                '  capabilities that read managed variables, such as',
                '  Agent Control. Write tokens cannot read them.',
                'Enter: pick a saved key in /keys, or paste a new',
                '  one to save as LOGFIRE_API_KEY.',
                'R: forget it, and read LOGFIRE_API_KEY if set.',
            ]
        ),
        default='LOGFIRE_API_KEY, if set',
    ),
)


class LogfireSource(ModelFieldSource[LogfireSettings]):
    """The settings menu's rows, read from and saved straight to the plugin's settings; a `FieldSource`."""

    title = 'Observability (Logfire)'

    def __init__(self, host: PluginHost[None]) -> None:
        """Every edit goes through `host.save_settings`."""
        super().__init__(host, LogfireSettings, title=self.title)

    def rows(self) -> Sequence[FieldRow]:
        """Every option; notes say where a token would come from without one chosen, and when a key is gone."""
        settings = self.settings
        key = settings.variables_key
        notes = {
            PROJECT: '' if settings.token else credentials(),
            VARIABLES_KEY: 'missing from /keys' if key is not None and key.name not in load_keys() else '',
        }
        return [replace(row, note=notes.get(row.key, '')) for row in _ROWS]

    def current(self, row: FieldRow) -> str:
        """The value as the user would type it; the project row names the `/keys` entry and the server."""
        settings = self.settings
        if row.key == PROJECT:
            if settings.token is None:
                return row.default
            where = f' at {parse_destination(settings.base_url).label}' if settings.base_url else ''
            return settings.token.name + where
        if row.key == VARIABLES_KEY:
            return settings.variables_key.name if settings.variables_key else row.default
        return super().current(row)

    def parse(self, row: FieldRow, raw: str) -> JsonValue:
        if row.key == VARIABLES_KEY:
            return {'name': raw}
        return super().parse(row, raw)

    def reset(self, row: FieldRow) -> str:
        """Restore one option's default; the project row forgets the chosen key, server, and sign-in email."""
        if row.key == PROJECT:
            data = self.settings.model_dump(mode='json')
            for key in ('token', 'base_url', 'account'):
                data.pop(key, None)
            self.save(LogfireSettings.model_validate(data))
            return f'Reset {row.label}.'
        return super().reset(row)


SETUP = Setup()
"""How setup reaches the browser and Logfire; tests swap in scripted ones."""


async def _set_up(dialogs: Dialogs, /, *, host: PluginHost[None]) -> list[str]:
    """The project row; saving new settings makes the loader load the plugin again, now sending to the project."""
    config = host.settings(LogfireSettings)
    # Start from the Logfire this plugin sends to, else the one last set up here or in `logfire_mcp`.
    current = parse_destination(config.base_url) if config.base_url else await to_thread.run_sync(remembered)
    chosen = await run_setup(dialogs, SETUP, current=current, owned=config.token)
    if chosen is None:
        return ['Logfire setup cancelled; settings unchanged.']
    # Setting up a project means sending to it, even if sending had been turned off.
    email = chosen.account_email
    update = {
        'token': chosen.token,
        'base_url': chosen.destination.base_url,
        'account': LogfireAccount(email=email, token=chosen.token) if email else None,
        'send_to_logfire': 'if-token-present',
    }
    await to_thread.run_sync(host.save_settings, config.model_copy(update=update))
    kept = (
        'only that name and the email you signed in with'
        if email
        else 'only that name; Logfire did not share your email'
    )
    return [
        f'Logfire traces now go to {chosen.project.label}. Its write token is saved in /keys as '
        f'{chosen.token.name}; plugin settings keep {kept}.'
    ]


async def _pick_variables_key(dialogs: Dialogs, /, *, source: LogfireSource) -> list[str]:
    """The Variables API key row: a key saved in `/keys`, or a new one saved there as `LOGFIRE_API_KEY`."""
    key = await choose_key(
        name='LOGFIRE_API_KEY',
        label='Logfire API key (saved in /keys as LOGFIRE_API_KEY)',
        dialogs=dialogs,
    )
    if key is None:
        return []
    await to_thread.run_sync(source.save, source.settings.model_copy(update={VARIABLES_KEY: key}))
    return [f'Observability reads managed variables with {key.name}. Manage it in /keys.']


def _destination(
    config: LogfireSettings, host: PluginHost[None]
) -> tuple[str | None, Literal[False, 'if-token-present']]:
    """The token to send with, and whether to send: a chosen key missing from `/keys` keeps telemetry local.

    Falling back to `LOGFIRE_TOKEN` instead would send to a project the user did not choose.
    """
    if config.token is None or config.send_to_logfire is False:
        return None, config.send_to_logfire
    problem = f'Logfire is not sending telemetry: {config.token.name} is not in /keys.'
    if (token := _resolve_optional_key(config.token, host, problem)) is None:
        return None, False
    return token, config.send_to_logfire


def _variables_key(config: LogfireSettings, host: PluginHost[None]) -> str | None:
    """The API key to read managed variables with: the chosen `/keys` entry, else none, so the SDK reads `LOGFIRE_API_KEY`."""
    if config.variables_key is None:
        return None
    name = config.variables_key.name
    return _resolve_optional_key(
        config.variables_key, host, f'Logfire cannot read managed variables with {name}: it is not in /keys.'
    )


def _resolve_optional_key(reference: KeyReference, host: PluginHost[None], problem: str) -> str | None:
    """The `/keys` value `reference` names, or `None` after warning `problem` when it is not saved there."""
    if (key := load_keys().get(reference.name)) is None:
        host.warn(f'{problem} Save it there, then run /plugins reload observability.')
        return None
    return key.get_secret_value()


def _shutdown(instance: logfire.Logfire) -> bool:
    timeout_seconds = 3
    result: Future[bool] = Future()

    def shutdown() -> None:
        try:
            # SDK shutdown with flush=True can return on a flush timeout before stopping providers.
            try:
                flushed = instance.force_flush(timeout_millis=timeout_seconds * 1000)
            finally:
                stopped = instance.shutdown(timeout_millis=timeout_seconds * 1000, flush=False)
            result.set_result(flushed and stopped)
        except BaseException as exc:  # noqa: BLE001 -- transfer worker failures back to the caller.
            result.set_exception(exc)

    # OTel can ignore its flush timeout: https://github.com/open-telemetry/opentelemetry-python/issues/4568
    # A daemon lets cleanup finish later without adding an interpreter-exit thread join.
    worker = Thread(target=shutdown, name='pax-logfire-shutdown', daemon=True)
    worker.start()
    worker.join(timeout_seconds)
    if worker.is_alive():
        return False
    return result.result()
