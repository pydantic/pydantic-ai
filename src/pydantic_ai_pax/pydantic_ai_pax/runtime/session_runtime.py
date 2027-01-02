"""One live Pax session: its conversation, plugins, commands, input, and the turn it runs."""

import asyncio
import errno
import math
import sys
import time
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Generator, Sequence
from contextlib import (
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
    nullcontext,
    suppress,
)
from dataclasses import dataclass, field, replace
from functools import cache, partial
from pathlib import Path
from typing import Generic, TypeAlias, TypeVar, cast

from anyio import (
    CancelScope,
    Event,
    Lock,
    create_memory_object_stream,
    create_task_group,
    get_cancelled_exc_class,
    sleep,
    to_thread,
)
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from prompt_toolkit import PromptSession
from pydantic import ValidationError
from rich.console import Console, RenderableType

from pydantic_ai import Agent, AgentRunResult, AgentStreamEvent
from pydantic_ai._context_size import context_tokens
from pydantic_ai._utils import cancel_and_drain
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import AgentCapability, HandleDeferredToolCalls
from pydantic_ai.exceptions import SkipModelRequest, UserError
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    TextPart,
)
from pydantic_ai.models import Model, infer_model_profile
from pydantic_ai.models._transport_errors import redact_echoed_header_value
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness._capability_tree import capabilities_of_type
from pydantic_ai_harness.ask_user import AskUserRequest, AskUserResponse
from pydantic_ai_harness.plan_mode import plan_approval_ask
from pydantic_ai_harness.shell import ShellJobWatcher
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_harness.sub_agents import DelegationTask, SubAgents, TaskQuestionAskedEvent
from pydantic_ai_pax.builtin_plugins.ask_user_menu import TerminalAnswerer, terminal_plan_approver
from pydantic_ai_pax.builtin_plugins.coder import CoderSettings, operator_paths
from pydantic_ai_pax.builtin_plugins.planning import PLAN_DATABASE
from pydantic_ai_pax.builtin_plugins.repo_context import active_global_file_paths
from pydantic_ai_pax.builtin_plugins.work_logs import WORK_LOGS, delete_work_logs
from pydantic_ai_pax.cli.bang_lines import BangLine, BangLines
from pydantic_ai_pax.cli.command_context import CommandContext, CommandProvider
from pydantic_ai_pax.cli.effort import effort_command, effort_completions
from pydantic_ai_pax.cli.self_update import Relaunch, Updates, WebHandoff, running
from pydantic_ai_pax.cli.shell_passthrough import (
    HELP as SHELL_HELP,
    run_shell_command,
    run_workspace_command,
    shell_command,
)
from pydantic_ai_pax.commands import (
    Command,
    Commands,
    config_completions,
    expand_bare_command,
    is_command_input,
    is_silent,
    set_completions,
)
from pydantic_ai_pax.config import (
    PERMISSION_MODES,
    PERMISSIONS_SETTING as PERMISSIONS,
    SETTING_FIELDS,
    PluginSettings,
    Settings,
)
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore, canonical_plugin_declarations
from pydantic_ai_pax.errors import error_message
from pydantic_ai_pax.models import claude_code, login_names
from pydantic_ai_pax.models.chains import settings_model as chain_settings_model
from pydantic_ai_pax.models.context_window import saved_context_window
from pydantic_ai_pax.models.profiles import base_model, provider_of
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import (
    BackgroundWork,
    CommandEnd,
    ConversationChanged,
    ConversationDeleted,
    HistoryReplaced,
    InstallProgress,
    MessageDelivery,
    PluginError,
    QueuedInput,
    Renderer,
    SessionEndReason,
    SessionStart,
    TaskProgress,
    TranscriptBlock,
    TranscriptSelection,
    TurnEnd,
    TurnStart,
    bare_screen,
)
from pydantic_ai_pax.plugins.compatibility import agent_included, agent_yielded
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.plugins.menus import SettingsMenu
from pydantic_ai_pax.plugins.process_plugins import LiveRuntime, handling
from pydantic_ai_pax.runtime import image_codec
from pydantic_ai_pax.runtime.capability_guard import CapabilitySetupError
from pydantic_ai_pax.runtime.diff_review import delete_checkpoint
from pydantic_ai_pax.runtime.footer_activity import FooterActivity
from pydantic_ai_pax.runtime.forks import Forks
from pydantic_ai_pax.runtime.git_actions import git_commands
from pydantic_ai_pax.runtime.imported_sessions import IMPORT_SOURCES
from pydantic_ai_pax.runtime.live_runtimes import Served
from pydantic_ai_pax.runtime.peer_input import NO_MESSAGES
from pydantic_ai_pax.runtime.permissions import (
    has_approval_handler,
    is_capability,
    permissions_command,
    session_permissions,
    unattended_only,
)
from pydantic_ai_pax.runtime.plan_mode import (
    SUBCOMMANDS as PLAN_SUBCOMMANDS,
    SessionPlanMode,
    has_plan_mode_guard,
    has_plan_panels,
    has_planning_capability,
)
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.project_instructions import ProjectInstructions
from pydantic_ai_pax.runtime.prompt_overrides import (
    InlineEffortError,
    PromptOverrideError,
    PromptOverrides,
    parse_prompt_overrides,
)
from pydantic_ai_pax.runtime.question_status import QuestionStatus
from pydantic_ai_pax.runtime.session import (
    SESSION_CLOSED_TOOL_REASON,
    Session,
    StockAgent,
    agent_capabilities,
    attach_conversation_workspace,
    current_session_id,
    runs_unwrapped,
    shell_line_workspace,
    shell_line_workspace_name,
    supplies_workspace,
    unavailable_workspace,
    unknown_outcome_notice,
    unreachable_workspace,
    wrapped_shell_line_workspace,
)
from pydantic_ai_pax.runtime.session_settings import SessionSettings
from pydantic_ai_pax.runtime.session_workspace import SessionWorkspace
from pydantic_ai_pax.runtime.sessions import Sessions
from pydantic_ai_pax.runtime.speculation import Speculation
from pydantic_ai_pax.runtime.strict_schemas import NON_STRICT_SCHEMAS
from pydantic_ai_pax.runtime.tasks import BackgroundToolRecord, PickerRequest, Tasks, question_row, resume_prompt
from pydantic_ai_pax.runtime.workspace_trust import (
    WorkspaceTrust,
    folder_pax_picked,
    needs_folder_trust,
    trust_folder,
    trust_scope,
)
from pydantic_ai_pax.ui import telemetry
from pydantic_ai_pax.ui.copy_response import run_copy_command
from pydantic_ai_pax.ui.menus.dialogs import run_settings_menu
from pydantic_ai_pax.ui.menus.fork import fork_conversation
from pydantic_ai_pax.ui.menus.input_menu import input_menu
from pydantic_ai_pax.ui.menus.key_menu import keys_command, keys_menu
from pydantic_ai_pax.ui.menus.menu_worker import without_terminal
from pydantic_ai_pax.ui.menus.model_picker import MODEL_SUBCOMMANDS, model_command, model_completions, models_menu
from pydantic_ai_pax.ui.menus.plugin_menu import open_plugins_menu
from pydantic_ai_pax.ui.menus.rewind import rewind
from pydantic_ai_pax.ui.menus.set_menu import set_command, settings_menu
from pydantic_ai_pax.ui.menus.spinner_picker import spinner_command, spinner_completions
from pydantic_ai_pax.ui.menus.system_prompt_menu import system_prompt_command, system_prompt_menu
from pydantic_ai_pax.ui.menus.task_view import open_tasks
from pydantic_ai_pax.ui.menus.theme_picker import theme_command
from pydantic_ai_pax.ui.menus.update_menu import update_menu
from pydantic_ai_pax.ui.prompt.image_input import ImageInput
from pydantic_ai_pax.ui.prompt.input_history import input_history
from pydantic_ai_pax.ui.prompt.interrupts import STILL_INTERRUPTING, Interrupts
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt, PromptRewind
from pydantic_ai_pax.ui.prompt.prompt_questions import PromptQuestions
from pydantic_ai_pax.ui.prompt.prompt_queue import (
    PromptInbox,
    PromptWakeup,
    QueuedPrompt,
    can_steer,
    find_queued,
    input_kind,
)
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.screen import Screen
from pydantic_ai_pax.ui.prompt.source_span import SelectedSpan
from pydantic_ai_pax.ui.prompt.terminal import Terminal
from pydantic_ai_pax.ui.prompt.text_clipboard import copy_text, local_copy_command
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.compact_renderer import CompactStreamRenderer
from pydantic_ai_pax.ui.rendering.duration import format_duration
from pydantic_ai_pax.ui.rendering.history import render_history
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer, linkify_text, print_prompt
from pydantic_ai_pax.ui.rendering.spinners import Spinner, Spinners
from pydantic_ai_pax.ui.rendering.status import Status, StatusLine
from pydantic_ai_pax.ui.rendering.tool_output import (
    BackgroundCompletionLookup,
    one_line,
    terminal_plain_text,
    terminal_text,
)
from pydantic_ai_pax.ui.rendering.usage_report import session_usage
from pydantic_ai_pax.ui.rendering.welcome import print_welcome
from pydantic_ai_pax.ui.terminal_osc import osc_title, terminal_writable

DepsT = TypeVar('DepsT')
OutputT = TypeVar('OutputT')


_LINE_TERMINAL_POLL = 0.05
"""Seconds between a `!` line's checks for the terminal while a menu, dialog or command has it."""


@dataclass(frozen=True)
class _FinishedLine:
    """A finished `!` line's parts, for the conversation it started in."""

    command: str
    conversation_id: str
    parts: list[ModelRequestPart]


_MidTurnAction: TypeAlias = str | Callable[[], Awaitable[None]]
_PLUGIN_ACTIONS = ('list', 'add', 'enable', 'disable', 'remove', 'reload', 'configure')
_PLUGINS_OFF = 'Plugins are off for this session; saved plugin settings are unchanged.'
_PLUGINS_WAIT = 'Plugin changes wait for delegated tasks. Stop them in /tasks or wait for completion.'


def _operator_paths(loader: SessionPlugins[DepsT]) -> list[str]:
    """Your home files an untrusted folder keeps at `'operator'`, from the `coder` settings in use now."""
    coder = loader.loaded_settings(CoderSettings)
    return operator_paths(coder if coder is not None else CoderSettings(), home=Path.home())


def _delegate_tool(capabilities: Sequence[AgentCapability[DepsT]]) -> str:
    """The delegate tool name of the first `SubAgents` in `capabilities`, else the default."""
    found = capabilities_of_type((cap for cap in capabilities if is_capability(cap)), SubAgents)
    return found[0].tool_name if found else SubAgents.tool_name


async def _default_model(
    *, store: SettingsStore, models: ModelResolver, fallback: Model | str | None
) -> Model | str | None:
    """The model a new session starts with: the saved `model` setting, else the agent's own, `fallback`."""
    saved = (await to_thread.run_sync(store.overrides)).get('model')
    return await models.resolve(saved) if isinstance(saved, str) else fallback


_RESTART_ELSEWHERE = (
    '/reload and /update restart Pax. Enter them in the session the terminal shows, '
    'or with no terminal, in the session Pax started with.'
)


async def _default_model_name(*, store: SettingsStore, fallback: Model | str | None) -> str | None:
    """The name of the model a new session starts with, as `/model` shows it; nothing is built or signed in."""
    saved = (await to_thread.run_sync(store.overrides)).get('model')
    if isinstance(saved, str):
        return saved
    return fallback if fallback is None or isinstance(fallback, str) else fallback.model_name


def _process(
    *,
    process: PaxProcess[DepsT] | None,
    store: SettingsStore | None,
    builtin_plugins: Sequence[PluginSettings],
    only_plugins: Collection[str] | None,
    launch_plugins: Sequence[str],
) -> PaxProcess[DepsT]:
    """The process a session joins: `process`, else a new one over `store` with `builtin_plugins` and `launch_plugins`."""
    if process is not None and store is not None:
        raise TypeError('create_shell takes `store` or `process`, not both: the process holds its store.')
    return process or PaxProcess[DepsT].open(
        store,
        builtin_plugins=tuple(PluginSettings.model_validate(plugin.model_dump()) for plugin in builtin_plugins),
        only_plugins=only_plugins,
        launch_plugins=launch_plugins,
    )


def _check_launch(
    names: Sequence[str],
    *,
    process: PaxProcess[DepsT],
    project: ProjectSettings,
    load_plugins: bool,
    console: Console,
) -> None:
    """Fail on `launch_plugins` a session can't load: unknown, only the project's, or with plugins off.

    Fail too on an `only_plugins` name no declaration has, which would otherwise hold off nothing it means to keep.
    """
    if not names and process.plugins.only is None:
        return
    if names and not load_plugins:
        raise ValueError('`launch_plugins` needs `load_plugins=True`: a session without plugins loads none of them.')
    process.plugins.check_launch(canonical_plugin_declarations(project.plugins), console=console)


def _fast_command(
    args: list[str],
    *,
    session: Session[DepsT, OutputT],
    agent: AbstractAgent[DepsT, OutputT],
    context: CommandContext,
    store: SettingsStore,
) -> str:
    """`/fast [on|off|ultrafast]`: set the session model's Codex speed.

    No argument toggles standard and the model's default speed, ultrafast where it is offered, else fast.
    """
    from pydantic_ai_pax.models.model_settings import (
        CodexSpeed,
        model_defaults,
        model_settings_from_json,
        with_codex_speed,
    )

    if args not in ([], ['on'], ['off'], ['ultrafast']):
        raise ValueError('Usage: /fast [on|off|ultrafast]')
    model = session.model or _model_label(agent)
    saved = store.model_settings(model)
    custom = saved.get('custom_params')
    if isinstance(custom, dict) and any(key.partition('.')[0] == 'service_tier' for key in custom):
        raise ValueError('Custom service_tier overrides the Codex speed. Remove it with /model settings first.')
    speeds: dict[str, CodexSpeed] = {'on': 'fast', 'off': 'standard', 'ultrafast': 'ultrafast'}
    if args:
        speed = speeds[args[0]]
    else:
        settings_as = context.settings_model(model)
        form = model_settings_from_json(saved, model=settings_as)
        on = 'ultrafast' if model_defaults(model=settings_as).get('codex_speed') == 'ultrafast' else 'fast'
        speed = on if form.codex_speed in (None, 'standard') else 'standard'
    store.save_model_settings(model, with_codex_speed(saved, speed))
    return f'Codex speed {speed} for {model}. Applies on the next request.' + (
        ' Uses more ChatGPT credits; availability depends on your model and account.' if speed != 'standard' else ''
    )


def _attach_trust(
    session: Session[DepsT, OutputT],
    trust: WorkspaceTrust | None,
    *,
    process: PaxProcess[DepsT],
    status: Status,
    commands: Commands,
) -> None:
    """Give `session` its folder's shared trust on `process`, with its footer indicator and `/trust`.

    A session whose agent, or a caller's plugins, chose its own workspace folder (see `needs_folder_trust`) gets
    none: its workspace keeps the authority the agent declared, nobody is asked, and nothing says the folder is
    untrusted. What Pax derives from the session's folder still gets the folder's saved decision, which `/trust`
    shows and changes.
    """
    session.resolve_trust = process.resolve_trust
    commands.register(
        Command(
            name='trust',
            description="Show whether you trust this session's folder, or change it: /trust [yes|no]",
            handler=lambda args: _trust_command(session, process, args),
            complete=lambda args: ('yes', 'no') if len(args) <= 1 else (),
            during_turn=True,
        )
    )
    if not needs_folder_trust(
        session.configured_capabilities,
        folder_pax_picked(Path(session.workspace), agent_folder=session.agent_folder),
        workspaceless=session.agent_folder is not None and not supplies_workspace(session.configured_capabilities),
    ):
        session.folder_trust = process.trust_for(Path(session.workspace))
        return
    session.trust = process.trust_for(
        trust_folder(session.configured_capabilities, Path(session.workspace), agent_folder=session.agent_folder),
        initial=trust,
    )

    # Shown only beside a folder the decision covers, as a resumed session can work outside the agent's workspace.
    @cache
    def scope_key(workspace: str) -> Path:
        return trust_scope(Path(workspace)).key

    status.trust = lambda: (
        None
        if session.trust is None or scope_key(session.workspace) != session.trust.scope.key
        else session.trust.level
    )


PINNED_TRUST_NOTE = (
    "Your agent's own workspace keeps the authority it declares; "
    'this decision applies to what Pax copies from this folder, such as `/workspace` and `!` lines.'
)


async def _trust_command(session: Session[DepsT, OutputT], process: PaxProcess[DepsT], args: list[str]) -> str:
    """`/trust` for `session`: its folder's decision, or for a pinned-root session, the one its derived workspaces get."""
    if session.trust is None:
        assert session.folder_trust is not None, '`_attach_trust` gives every session one or the other'
        reply = await process.run_trust_command(session.folder_trust, Path(session.workspace), args)
        return f'{reply}\n{PINNED_TRUST_NOTE}'
    folder = trust_folder(session.configured_capabilities, Path(session.workspace), agent_folder=session.agent_folder)
    return await process.run_trust_command(session.trust, folder, args)


async def _delete_conversation_files(event: ConversationDeleted, *, settings_database: Path, workspace: Path) -> None:
    """Delete a conversation's work logs and `/diffs` checkpoint ref, whether or not their plugins are loaded."""
    await delete_work_logs(settings_database.with_name(WORK_LOGS), event.conversation_id)
    for folder in {event.directory, event.repository, workspace}:
        if folder is not None:
            await delete_checkpoint(folder, event.conversation_id, is_git_dir=folder == event.repository)


def create_shell(
    agent: AbstractAgent[DepsT, OutputT],
    *,
    deps: DepsT,
    plugins: Sequence[AgentCapability[DepsT]],
    usage_limits: UsageLimits | None,
    console: Console,
    settings: Settings | None,
    store: SettingsStore | None,
    builtin_plugins: Sequence[PluginSettings],
    project: ProjectSettings,
    message_history: Sequence[ModelMessage] = (),
    summary: ConversationSummary | None = None,
    launched: str | None = None,
    transcript: TranscriptBuffer | None = None,
    headless: bool = False,
    load_plugins: bool = True,
    kept_plugins: frozenset[str] = frozenset(),
    workspace: Path | None = None,
    process: PaxProcess[DepsT] | None = None,
    signals: bool = True,
    settings_for: Callable[[ProjectSettings], Settings] | None = None,
    only_plugins: Collection[str] | None = None,
    launch_plugins: Sequence[str] = (),
    trust: WorkspaceTrust | None = None,
    agent_folder: Path | None = None,
) -> 'SessionRuntime[DepsT, OutputT]':
    """Build one session's runtime, without attaching terminal input in headless mode.

    `workspace` is the directory the session works in, by default the current one. `process` holds
    what the session shares with the others in this Pax, its built-in plugins included; without one,
    it gets its own over `store`, `builtin_plugins` and `launch_plugins`, which are otherwise unused, limited to
    `only_plugins`.
    `signals` lets Ctrl+C cancel this session's turns; only the session the terminal shows takes it.
    `settings_for` gives the settings Pax starts with beside a project file, which `/project` applies from.
    A `launch_plugins` name that no plugin has, or one only `project` declares, raises `ValueError`, as does
    `launch_plugins` with `load_plugins=False`.
    `kept_plugins` stay listed with `load_plugins=False` and never come from an unapproved project declaration.
    `trust` is whether you trust the session's directory; by default, what you decided before, else untrusted.
    """
    settings = (
        Settings.model_validate(settings.model_dump(exclude_unset=True))
        if settings is not None
        else Settings(model=None)
    )
    process = _process(
        process=process,
        store=store,
        builtin_plugins=builtin_plugins,
        only_plugins=only_plugins,
        launch_plugins=launch_plugins,
    )
    _check_launch(launch_plugins, process=process, project=project, load_plugins=load_plugins, console=console)
    store, conversations = process.store, process.conversations
    session = Session(
        agent,
        deps=deps,
        plugins=plugins,
        usage_limits=usage_limits,
        message_history=message_history,
        conversations=conversations,
        summary=summary,
        workspace=workspace,
        search_index=process.search_index,
    )
    session.agent_folder = agent_folder
    session.model = settings.model
    session.model_chosen = 'model' in settings.model_fields_set
    session.model_cooldowns = process.model_cooldowns
    session.tool_retries = settings.tool_retries
    session.instructions = settings.instructions
    session.interrupt_note = settings.interrupt_note
    models = ModelResolver(
        console=console,
        store=store,
        codex_providers=process.codex_providers,
        hold_codex_provider=process.hold_codex_provider,
        release_codex_provider=process.release_codex_provider,
    )
    session.resolve_model = models.resolve
    session.expand_model = models.expand
    session.saved_context_window = partial(saved_context_window, store)
    if session.model is None and agent.model is None:
        console.print('Add a model with /model add.', style=theme.color(theme.INFO))

    session_settings = SessionSettings(session=session, console=console, settings=settings)

    def apply_setting(key: str, settings: Settings) -> None:
        session_settings(key, settings)
        # A model chosen outside the prompt, as from the web UI, shows at once, not at the next read; a running
        # turn holds the change, and its model, until it ends.
        shell.show_model()

    context = CommandContext(
        settings=settings,
        store=store,
        apply_setting=apply_setting,
        project=project,
        settings_for=settings_for,
        workspace=lambda: Path(session.workspace),
        cooldowns=process.model_cooldowns,
    )
    session.project_instructions = lambda: ProjectInstructions[DepsT].pending(context.project)
    session.saved_model_settings = context.live_model_overrides
    session.saved_model_defaults = context.model_defaults
    models.settings = lambda: context.settings
    models.select_default = partial(_select_default, context)

    sessions = Sessions(
        session=session,
        store=conversations,
        context=context,
        launched=launched,
        namer=process.namer,
        tasks=process.tasks,
    )
    commands = Commands(workspace=lambda: Path(session.workspace))

    def reset_screen() -> None:
        _clear_screen(console, shell.transcript)
        print_welcome(project, console)

    updates = _register_builtin_commands(
        commands,
        session=session,
        sessions=sessions,
        context=context,
        models=models,
        agent=agent,
        console=console,
        reset_screen=reset_screen,
        shell=lambda: shell,
    )
    screen = Screen()

    async def ask_in_composer(
        request: AskUserRequest, /, *, approval: bool, preamble: RenderableType | None
    ) -> AskUserResponse | None:
        return await shell.ask_in_composer(request, approval=approval, preamble=preamble)

    status = Status(
        fields=lambda: context.settings.footer_fields,
        permissions=context.effective_permissions,
        permissions_managed=lambda: context.effective_permissions() != context.settings.permissions,
        unwrapped=lambda: shell.runs_unwrapped(),
    )
    _attach_trust(session, trust, process=process, status=status, commands=commands)
    status.restore_text_age(session.messages)
    loader = SessionPlugins[DepsT](
        process=process.plugins,
        console=console,
        commands=commands,
        session_start=lambda: SessionStart(agent=agent, conversation_chosen=sessions.chosen),
        full_screen=screen.full,
        project=tuple(PluginSettings.model_validate(plugin.model_dump()) for plugin in project.plugins),
        conversation=session,
        session_id=lambda: shell.session_id,
        status=status,
        enabled=load_plugins,
        kept=kept_plugins,
        supplied=plugins,
        agent_includes=agent_included(agent_capabilities(agent) or ()),
        agent_yields=agent_yielded(agent_capabilities(agent) or ()),
        submit_prompt=lambda text: shell.submit_prompt(text),
        send_input=lambda text, images: shell.send_input(text, images=images),
        wake=None if headless else (lambda: shell.wake()),
        can_wake=None if headless else (lambda: shell.can_wake),
        idle=lambda: shell.idle,
        interrupt=lambda: shell.interrupts.cancel(exit_on_repeat=False),
        interrupt_without_hold=lambda: shell.interrupts.cancel(exit_on_repeat=False, hold=False),
        sessions=sessions,
        setting=context.setting,
        tasks=lambda: shell.tasks if shell.session.delegations is not None else None,
        workspace=lambda: Path(session.workspace),
        running=lambda: shell.turning,
        default_model=partial(_default_model, store=store, models=models, fallback=agent.model),
        default_model_name=partial(_default_model_name, store=store, fallback=agent.model),
        resolve_model=models.resolve,
        expand_model=models.expand,
        model_settings=context.model_settings,
        composer=ask_in_composer,
        append_to_draft=lambda text: shell.append_to_draft(text),
        transcript_blocks=lambda: shell.transcript_blocks(),
        inputs=lambda: shell,
        forks=lambda: shell.forks.listing(),
        title_state=lambda: shell.terminal.title_state if shell.terminal is not None else None,
    )
    footer = _ConversationFooter(
        status=status,
        fire=loader.fire,
        shown=session.conversation_id,
        history=lambda: session.messages,
        refresh_cost=lambda: _refresh_status_cost(status, session.messages, session),
    )
    session.on_change = footer.changed
    session.on_history_replaced = lambda: loader.fire(HistoryReplaced(conversation_id=session.conversation_id))
    updates.report = lambda: loader.fire if loader.handles(InstallProgress) else None
    # Only a page has no terminal to watch uv in; elsewhere uv keeps drawing its progress there.
    updates.capture = lambda: web_serving(loader) is not None
    updates.serving = lambda: web_serving(loader)
    # Deliberately no `--session-id` for an unsaved conversation, unlike `relaunch`: it has nothing to resume yet.
    updates.resume = lambda: saved_id(shell.session)
    models.plugins = loader.model_providers
    models.logins = loader.logins
    # Your home's own files stay at `'operator'` authority in a folder you do not trust.
    session.operator_paths = partial(_operator_paths, loader)
    context.plugin_models = loader.model_names
    context.sole_context = loader.sole_context
    context.settings_model = lambda model: loader.settings_model(chain_settings_model(context.chains(), model))
    session.untrusted_paths = lambda: context.settings.workspace_untrusted_paths
    session.global_instruction_files = lambda: active_global_file_paths(loader.loaded_plugins())
    spinners = Spinners(selected=lambda: context.settings.spinner, registered=loader.spinners)
    commands.register(
        Command(
            name='spinner',
            description='Select the working animation; no arguments opens the picker',
            handler=lambda args: spinner_command(context, spinners, args),
            complete=lambda args: spinner_completions(spinners, args),
            during_turn=True,
            args_during_turn=True,
            menu=lambda: settings_menu(context, keys=('display.spinner',), title='Working animation'),
        )
    )
    commands.register(
        Command(
            name='plugins',
            description='Manage plugins; no arguments opens the menu',
            handler=lambda args: (
                _PLUGINS_OFF if not loader.enabled else loader.command(args) if args else open_plugins_menu(loader)
            ),
            complete=lambda args: _PLUGIN_ACTIONS if len(args) <= 1 else (entry.name for entry in loader.entries()),
            during_turn=True,
            args_during_turn=True,
        )
    )
    for plugin in plugins:
        if isinstance(plugin, CommandProvider):
            commands.register_many(plugin.get_commands(context))
    shell = SessionRuntime(
        process=process,
        agent=agent,
        session=session,
        plugins=tuple(plugins),
        loader=loader,
        commands=commands,
        console=console,
        context=context,
        status=status,
        interrupts=Interrupts(signals=signals),
        screen=screen,
        sessions=sessions,
        speculation=Speculation(
            context=context,
            console=console,
            repl_states=session.repl_states,
            session_id=lambda: session.summary.id,
        ),
        session_settings=session_settings,
        spinners=spinners,
        updates=updates,
    )

    async def on_conversation_switch() -> None:
        shell.plan_mode.reset()
        shell.shell_jobs.wake_if_waiting()
        await shell.tasks.reconcile()
        shell.tasks.wake_if_waiting()
        await shell.speculation.close()

    footer.on_switch = on_conversation_switch

    async def on_delete(event: ConversationDeleted) -> None:
        await shell.plan_mode.clear_conversation(event.conversation_id)
        shell.shell_jobs.clear(conversation_id=event.conversation_id)
        await shell.tasks.clear_tools(conversation_id=event.conversation_id)
        # Plugins first, so `compaction` stops a running task writing to a log being deleted.
        await loader.fire(event)
        await _delete_conversation_files(event, settings_database=store.path, workspace=Path(session.workspace))

    session.on_delete = on_delete
    _register_session_commands(commands, shell)

    async def show_resumed(messages: Sequence[ModelMessage]) -> None:
        # The live panel swaps to the restored conversation; startup output above it stays.
        if shell.editor is not None:
            reset_screen()
        renderer = _stream_renderer(console, settings=context.settings, renderers=loader.renderers(), smooth=False)
        await render_history(messages, console=console, renderer=renderer)

    sessions.on_resume = show_resumed
    sessions.show_live = shell.show_live
    shell.session.claim = lambda conversation_id: process.live.claim(conversation_id, holder=shell.live_session)
    if not headless:
        shell.session.running_calls = lambda: shell.tasks.calls if shell.can_wake else None
        shell.session.tool_reports = shell.tasks.tool_reports
        shell.session.resolve_background_tools = shell.tasks.draining_tools
    _go_live(shell, transcript=transcript, headless=headless, settings_for=settings_for)
    return shell


def _register_builtin_commands(
    commands: Commands,
    *,
    session: Session[DepsT, OutputT],
    sessions: Sessions[DepsT, OutputT],
    context: CommandContext,
    models: ModelResolver,
    agent: AbstractAgent[DepsT, OutputT],
    console: Console,
    reset_screen: Callable[[], None],
    shell: Callable[[], 'SessionRuntime[DepsT, OutputT]'],
) -> Updates:
    """Register the commands that need no session runtime yet (`shell` returns it later); return `/update`'s `Updates`."""
    store = context.store

    def effort_menu() -> SettingsMenu:
        # Model settings load provider SDKs; keep them off the startup path.
        from pydantic_ai_pax.ui.menus.model_menu import model_settings_menu

        model = session.model or _model_label(agent)
        return model_settings_menu(store, model, settings_as=context.settings_model(model))

    commands.register_many(
        git_commands(workspace=lambda: Path(session.workspace), conversation=session, record_usage=session.record_usage)
    )
    commands.register(
        Command(
            name='effort',
            description='View or set reasoning effort: /effort [VALUE|reset]',
            handler=lambda args: effort_command(context, args, model=session.model or _model_label(agent)),
            complete=lambda args: effort_completions(context, args, model=session.model or _model_label(agent)),
            during_turn=True,
            args_during_turn=True,
            menu=effort_menu,
        )
    )
    commands.register(
        Command(
            name='fast',
            description='Set the Codex speed: /fast [on|off|ultrafast] (faster uses more ChatGPT credits)',
            handler=partial(_fast_command, session=session, agent=agent, context=context, store=store),
            complete=lambda args: ('on', 'off', 'ultrafast') if len(args) <= 1 else (),
            available=lambda: (
                provider_of(context.settings_model(session.model or _model_label(agent))) == 'openai-codex'
            ),
            during_turn=True,
            args_during_turn=True,
        )
    )
    commands.register(
        Command(
            name='resume',
            description='Browse or restore a saved session; claude or codex imports theirs',
            handler=sessions.command,
            complete=lambda args: IMPORT_SOURCES if len(args) <= 1 else (),
            during_turn=True,
        )
    )
    commands.register(
        Command(
            name='keys',
            description='Manage saved API keys',
            handler=partial(keys_command, store=store),
            during_turn=True,
            menu=partial(keys_menu, store=store),
        )
    )
    commands.register(
        Command(
            name='login',
            description=(
                'Sign in: openai-codex, github-copilot, claude-agent, or one a plugin adds; '
                'NAME@PROFILE adds another account'
            ),
            handler=models.login,
            complete=lambda args: login_names(models.logins()) if len(args) <= 1 else (),
            during_turn=True,
            menu=models.accounts_menu,
        )
    )
    commands.register(
        Command(
            name='accounts',
            description='Add, rename, reorder, and sign out of accounts; MODEL@* tries them all in order',
            handler=models.accounts,
            during_turn=True,
            menu=models.accounts_menu,
        )
    )
    set_ = Command(
        name='set',
        description='Change settings; no arguments opens the menu',
        handler=lambda args: set_command(context, args),
        complete=lambda args: set_completions(
            args, plugin_models=context.plugin_models(), saved_models=context.models()
        ),
        during_turn=True,
        menu=lambda: settings_menu(context),
    )
    commands.register(set_)
    commands.register(replace(set_, name='settings', description='Alias of /set'))
    commands.register(
        Command(
            name='project',
            description='Review what .pax/settings.json sets: /project [approve NAME...|all | revoke NAME...|all]',
            handler=context.project_command,
            complete=context.project_completions,
            during_turn=True,
            during_turn_subcommands=('list',),
        )
    )
    commands.register(
        Command(
            name='theme',
            description='Select a Termflow palette; no arguments opens the picker',
            handler=lambda args: theme_command(context, args),
            complete=lambda args: theme.names() if len(args) <= 1 else (),
            during_turn=True,
            menu=lambda: settings_menu(context, keys=('display.theme',), title='Theme'),
            args_during_turn=True,
        )
    )
    commands.register(
        Command(
            name='permissions',
            description='Choose what runs without asking: /permissions [full|auto|read-only]',
            handler=lambda args: permissions_command(context, args),
            complete=lambda args: PERMISSION_MODES if len(args) <= 1 else (),
            during_turn=True,
            args_during_turn=True,
            menu=lambda: settings_menu(context, keys=(PERMISSIONS,), title='Permissions'),
        )
    )
    system_prompt = Command(
        name='system-prompt',
        description='View the system prompt and edit your own instructions, sent after the built-in ones',
        handler=lambda args: system_prompt_command(context, args, history=lambda: session.messages),
        during_turn=True,
        menu=lambda: system_prompt_menu(context, history=lambda: session.messages),
    )
    commands.register(system_prompt)
    commands.register(replace(system_prompt, name='system_prompt', description='Deprecated: use /system-prompt'))
    commands.register(
        Command(
            name='model',
            description=(
                'Select any model or fallback chain, or open the picker; also /model add [NAME], '
                '/model settings [NAME], and /model chains'
            ),
            handler=lambda args: model_command(context, args, console=console),
            complete=lambda args: model_completions(context, args),
            during_turn=True,
            during_turn_subcommands=MODEL_SUBCOMMANDS,
            menu=lambda: models_menu(context),
        )
    )
    # Deprecated spellings of `/model add`, `/model settings`, and `/model chains`, kept working for existing habits.
    commands.register(
        Command(
            name='add_model',
            description='Deprecated: use /model add',
            handler=lambda args: model_command(context, ['add', *args], console=console),
            complete=lambda args: model_completions(context, ['add', *args]),
            during_turn=True,
        )
    )
    commands.register(
        Command(
            name='model_settings',
            description='Deprecated: use /model settings',
            handler=lambda args: model_command(context, ['settings', *args], console=console),
            complete=lambda args: model_completions(context, ['settings', *args]),
            during_turn=True,
        )
    )
    commands.register(
        Command(
            name='chain',
            description='Alias of /model chains: fallback chains live in the /model picker',
            handler=lambda args: model_command(context, ['chains', *args], console=console),
            during_turn=True,
        )
    )
    commands.register(
        Command(
            name='help',
            description='Show commands',
            handler=lambda args: f'{commands.help(args)}\n{SHELL_HELP}',
            during_turn=True,
            args_during_turn=True,
        )
    )

    async def clear(_: list[str]) -> str:
        await session.clear()
        reset_screen()
        return ''

    clear_ = Command(
        name='clear',
        description='Start a new session on a clear screen; the previous session stays saved',
        handler=clear,
    )
    commands.register(clear_)
    commands.register(replace(clear_, name='new', description='Alias of /clear'))
    commands.register(
        Command(
            name='usage',
            description='Show tokens and cost per turn',
            handler=lambda _: sessions.usage(console=console),
            during_turn=True,
        )
    )
    commands.register(
        Command(
            name='cost',
            description='Show retained history and auxiliary cost and tokens',
            handler=lambda _: sessions.cost(),
            during_turn=True,
        )
    )
    commands.register(
        Command(
            name='copy',
            description="Copy the last response's Markdown to the clipboard; /copy N copies the Nth-latest",
            handler=lambda args: run_copy_command(args, messages=shell().session.messages, copy=shell().copy),
            during_turn=True,
            args_during_turn=True,
        )
    )
    commands.register(Command(name='exit', description='Quit Pax', handler=lambda _: 'Goodbye.'))
    updates = Updates(channel=lambda: context.settings.update_channel, current=running())

    commands.register(
        Command(
            name='update',
            description='Show whether a newer Pax is out on updates.channel (stable or main); /update now installs it',
            handler=lambda args: shell().update(args),
            complete=lambda args: ('now',) if len(args) <= 1 else (),
            menu=lambda: update_menu(
                context,
                updates,
                # Whichever session's page asks, the install runs in the session Pax restarts from.
                run=lambda text: shell().restarter().send_input(text),
                refusal=lambda: shell().restarter().restart_refusal(),
                # Every `host.command_menu('update')` caller is a remote UI; the terminal builds its own menu.
                raise_refusal=True,
            ),
        )
    )
    commands.register(
        Command(
            name='config',
            description='show|get|set|reset settings',
            handler=context.config_command,
            complete=config_completions,
            during_turn=True,
            during_turn_subcommands=('show',),
        )
    )
    return updates


def _register_session_commands(commands: Commands, shell: 'SessionRuntime[DepsT, OutputT]') -> None:
    """Register the commands `shell` handles itself."""
    commands.register(
        Command(
            name='plan',
            description='Toggle plan mode (read-only tools and planning until you approve): /plan [on|off|status]',
            handler=shell.plan_mode.command,
            complete=lambda args: PLAN_SUBCOMMANDS if len(args) <= 1 else (),
            during_turn=True,
            args_during_turn=True,
        )
    )
    commands.register(
        Command(
            name='input',
            description='Keyboard setup, bindings and question preference; /input test safely tests a key',
            handler=shell.input_command,
            during_turn=True,
            args_during_turn=True,
        )
    )
    rename = Command(
        name='rename',
        description='Rename this session: /rename TITLE; no title shows the current one',
        handler=shell.rename_command,
        raw=True,
        during_turn=True,
        args_during_turn=True,
    )
    commands.register(rename)
    commands.register(replace(rename, name='name', description='Alias of /rename'))
    commands.register(
        Command(name='reload', description='Reload Pax code without restarting', handler=shell.request_reload)
    )
    commands.register(
        Command(
            name='fork',
            description='Fork this session from a chosen point, or run a copy in the background: /fork [$model] PROMPT',
            handler=shell.forks.fork_command,
            complete=shell.forks.complete,
            raw=True,
        )
    )
    commands.register(
        Command(
            name='tasks',
            description='Inspect and control delegated tasks',
            handler=shell.tasks_command,
            during_turn=True,
        )
    )
    commands.register(
        Command(name='forks', description='Show background forks', handler=shell.forks.status_command, during_turn=True)
    )
    commands.register(
        Command(
            name='monty',
            description="Run your own Python in Monty, this session's run_code sandbox: /monty CODE",
            handler=shell.monty_command,
            raw=True,
            live=True,
        )
    )


def _go_live(
    shell: 'SessionRuntime[DepsT, OutputT]',
    *,
    transcript: TranscriptBuffer | None,
    headless: bool,
    settings_for: Callable[[ProjectSettings], Settings] | None,
) -> None:
    """Count `shell` among its process's live sessions and show it in the terminal; failing, it leaves them again."""
    try:
        _follow_imports(shell, headless=headless, settings_for=settings_for)
        shell.process.live.add(shell)
        # Headless, a session still edits prompts in a terminal console, but reads no lines from a pipe.
        if not headless or shell.console.is_terminal:
            _show_in_terminal(shell, transcript=transcript, shows_others=not headless)
    except BaseException:
        shell.leave()
        raise


def _follow_imports(
    shell: 'SessionRuntime[DepsT, OutputT]',
    *,
    headless: bool,
    settings_for: Callable[[ProjectSettings], Settings] | None,
) -> None:
    """Make resuming a Claude Code or Codex session in the terminal move `shell` into the directory it was saved in."""
    if headless:
        return
    context = shell.context
    shell.sessions.follow_imports = SessionWorkspace(
        session=shell.session,
        context=context,
        loader=shell.loader,
        status=shell.status,
        settings=settings_for or (lambda project: context.settings),
        busy=shell.background_running,
    ).move


def _show_in_terminal(
    shell: 'SessionRuntime[DepsT, OutputT]', *, transcript: TranscriptBuffer | None, shows_others: bool
) -> None:
    """Show `shell` in a new `Terminal`, keeping the output `transcript` retains, as across a reload.

    With `shows_others`, `/resume` of a conversation another live session holds shows that session there;
    `pax --web` keeps its terminal on the session it started with.
    """
    Terminal[DepsT, OutputT](
        console=shell.console,
        shows_others=shows_others,
        transcript=transcript if transcript is not None else TranscriptBuffer(),
        history=input_history(shell.process.store.path.with_name('input-history')),
    ).attach(shell)
    # Mutate retained state only after the rebuild has succeeded, so reload failures can roll back.
    if transcript is not None:
        TranscriptBuffer.rebind(transcript)


def saved_id(session: Session[DepsT, OutputT]) -> str | None:
    """The conversation's ID once it is saved: only then can `--resume` open it, as `relaunch` resumes it."""
    return session.summary.id if session.summary.revision else None


def web_serving(loader: SessionPlugins[DepsT]) -> WebHandoff | None:
    """The port and token of the web UI the `web` plugin serves now; `None` while it serves none."""
    from pydantic_ai_pax.cli.web import serving

    return serving(loader)


def _refresh_status_cost(status: Status, messages: Sequence[ModelMessage], session: Session[DepsT, OutputT]) -> None:
    """Update `status`'s cost fields from `messages` plus `session`'s recorded auxiliary usage."""
    total = session_usage(messages, auxiliary=session.auxiliary_usage).total
    status.cost = total.cost
    status.cost_is_lower_bound = bool(total.unmeasured_requests)


_DROPPED_SHOWN = 20

_FAILED_TURNS_BEFORE_HOLDING_WAKES = 3
"""Turns failing in a row after which wake-ups wait for a prompt; a `UserError` holds them after one."""

_STOPPING = 'Stopping background work...'

_WORK_NAME_CHARS = 40
"""How much of a command or timer prompt tells one piece of background work from another."""

_WAKES_HELD = (
    'Automatic wake-ups are paused after this error, so it does not repeat. '
    'What woke this turn waits for your next prompt.'
)


def _clear_screen(console: Console, transcript: TranscriptBuffer | None) -> None:
    """Clear the screen and forget `transcript`, or a resize or the exit printout would show the old output again.

    Rich's clear controls never reach the terminal through the live panel, so it clears itself.
    """
    if isinstance(console.file, PromptSurface):
        console.file.clear()
        return
    console.clear()
    if transcript is not None:
        transcript.clear()


async def _no_switch() -> None:
    """Default no-op conversation-switch hook before `create_shell` binds session cleanup."""


@dataclass(kw_only=True)
class _ConversationFooter:
    """Tells plugins about a conversation change, starting the footer afresh when the ID changed."""

    status: Status
    fire: Callable[[ConversationChanged], Awaitable[None]]
    shown: str
    history: Callable[[], Sequence[ModelMessage]]
    refresh_cost: Callable[[], None] = lambda: None
    on_switch: Callable[[], Awaitable[None]] = _no_switch

    async def changed(self, event: ConversationChanged) -> None:
        # The footer belongs to one conversation: any switch, by command or plugin, starts it afresh.
        if event.conversation_id != self.shown:
            self.shown = event.conversation_id
            await self.on_switch()
            self.status.clear_conversation()
            self.status.restore_text_age(self.history(), keep_live=False)
            self.refresh_cost()
        await self.fire(event)


class Inbox:
    """Input waiting for a session's read loop, readable so the images its markers name are kept.

    `SessionRuntime` now queues through `PromptInbox`, whose entries can be edited and removed;
    this class stays so code that imports it keeps working.
    """

    def __init__(self) -> None:
        self.texts = deque[str]()
        self._arrived = asyncio.Event()

    def put(self, text: str) -> None:
        self.texts.append(text)
        self._arrived.set()

    async def get(self) -> str:
        while not self.texts:
            self._arrived.clear()
            await self._arrived.wait()
        return self.texts.popleft()


@dataclass(kw_only=True)
class SessionRuntime(Generic[DepsT, OutputT]):
    """One live session and its prompt loop; one turn is one `TurnStart`, one agent run, one `TurnEnd`.

    While a `Terminal` shows it, it reads the terminal's editor, or its line prompt when the console is
    not a terminal; otherwise it reads only what `send_input` gives it.
    """

    process: PaxProcess[DepsT]
    agent: AbstractAgent[DepsT, OutputT]
    session: Session[DepsT, OutputT]
    plugins: tuple[AgentCapability[DepsT], ...]
    loader: SessionPlugins[DepsT]
    commands: Commands
    console: Console
    context: CommandContext
    status: Status
    interrupts: Interrupts
    screen: Screen
    sessions: Sessions[DepsT, OutputT]
    speculation: Speculation
    session_settings: SessionSettings[DepsT, OutputT]
    spinners: Spinners
    updates: Updates
    terminal: 'Terminal[DepsT, OutputT] | None' = None
    """The terminal showing this session; `None` while it shows another, or in a Pax without one."""
    images: ImageInput = field(default_factory=ImageInput)
    """Images pasted for the next prompt: the terminal's while it shows this session."""
    submitted: list[str] | None = None
    """Prompts the running `/command` submitted with `host.submit_prompt`; `None` while no command runs."""
    reload_requested: bool = False
    served: bool = False
    """Whether it runs with no terminal of its own, as one the browser opened: it restarts Pax only while shown."""
    editor: LivePrompt | None = None
    """The terminal's editor, while the terminal shows this session and its console is a terminal."""
    questions: PromptQuestions = field(init=False)
    """The questions and approvals asked in this session's composer, shown while the terminal shows it."""
    _editor_bound: Event = field(init=False, repr=False)
    """Set while an editor reads for this session, so a request asked while hidden waits for it."""
    _redrawn: Event = field(init=False, repr=False)
    """Set outside `redrawn`, so a picker asked during a show redraw waits for it to finish."""
    _redrawing: bool = field(default=False, init=False, repr=False)
    """Whether the terminal redraws this session to show it; see `redrawn`."""
    forks: Forks[DepsT, OutputT] = field(init=False)
    tasks: Tasks = field(init=False)
    shell_jobs: ShellJobWatcher = field(init=False)
    """Per-session watcher for background shell jobs launched by this conversation's runs."""
    bang_lines: BangLines = field(default_factory=BangLines, init=False)
    """The `!` lines running beside the live composer."""
    _shell_parts: list[_FinishedLine] = field(default_factory=list[_FinishedLine], init=False, repr=False)
    """Finished `!` lines, saved once no run holds the conversation, into the one each started in."""
    plan_mode: SessionPlanMode[DepsT] = field(init=False)
    """Per-session plan-mode toggle (`/plan` and `Shift+Tab`), off by default."""
    permissions: tuple[AgentCapability[DepsT], ...] = field(init=False)
    """`Permissions` for `run.permissions`, read on each tool call, and its denial of last resort; kept across runs."""
    _plan_approvals: HandleDeferredToolCalls[DepsT] | None = field(default=None, init=False, repr=False)
    _mid_turn_commands: MemoryObjectSendStream['_MidTurnAction'] | None = field(default=None, init=False, repr=False)
    _picker_pending: bool = field(default=False, init=False, repr=False)
    _steering: MemoryObjectSendStream[str] | None = field(default=None, init=False, repr=False)
    _line_holding: Event | None = field(default=None, init=False, repr=False)
    """Set when the `!` line that `_line_terminal` granted the terminal gives it back; `None` while none holds it."""
    _run_ended: bool = field(default=False, init=False, repr=False)
    """Whether the running turn's run has ended while the turn still finishes."""
    _run_began: bool = field(default=False, init=False, repr=False)
    """Whether the running turn's run has started, so a session no longer running means it is over."""
    _closing: bool = field(default=False, init=False, repr=False)
    _input_tasks: set[asyncio.Task[None]] = field(default_factory=set[asyncio.Task[None]], init=False, repr=False)
    _identity_pending: bool = field(default=False, init=False)
    _question_status: QuestionStatus[DepsT] = field(init=False, repr=False)
    _footer_activity: FooterActivity[DepsT] = field(init=False, repr=False)
    _measured_model: str | None = field(default=None, init=False, repr=False)
    """The model whose completed turn measured the status row's figures; `None` once the model changes."""
    _persistent_reasoning_noticed: bool = field(default=False, init=False, repr=False)
    """Whether this session already recorded the one-time persistent reasoning notice, so later turns skip the write."""
    _inbox: PromptInbox = field(default_factory=PromptInbox, init=False, repr=False)
    """Input `send_input` entered while no editor reads keys, as in a shell driven only by a plugin."""
    _wake_requested: bool = field(default=False, init=False, repr=False)
    """Whether a plugin requested an automated wake-up turn via `wake()`."""
    _peer_wake_requested: bool = field(default=False, init=False, repr=False)
    """Whether a peer message told its sender a turn started, waking through failure holds (not an interrupt hold)."""
    _failed_turns: int = field(default=0, init=False, repr=False)
    """Turns that failed in a row, since the last one that completed."""
    _wakes_held: bool = field(default=False, init=False, repr=False)
    """Whether wake-ups wait for the next prompt, as failing turns would fail the same way again.

    A wake-up a failed run leaves, like a timer's it did not deliver, wakes the session again straight away.
    """
    _stop_offer: set[tuple[str, str]] = field(default_factory=set[tuple[str, str]], init=False, repr=False)
    """The kind and ID of the work the last Ctrl+X named, which a second one stops."""
    _interrupted_conversation: str | None = field(default=None, init=False, repr=False)
    """The conversation whose automated wake-ups wait for the user after its turn was interrupted."""
    _held_wake: str | None = field(default=None, init=False, repr=False)
    """The conversation a plugin wake-up was held for while its interrupt hold was on."""
    _held_notice: str = field(default='', init=False, repr=False)
    """The held-wake line last printed without an editor, so a later wake does not repeat it."""
    turning: bool = field(default=False, init=False)
    """Whether a turn runs: from its `TurnStart` until its run ends, before plugins hear `TurnEnd`."""
    _handling: bool = field(default=False, init=False, repr=False)
    """Whether input, a turn or a command, is being handled."""
    _reading: CancelScope | None = field(default=None, init=False, repr=False)
    """Cancelled to read again from where input comes now, as when the terminal starts or stops showing it."""
    _batch_after_interrupt: bool = field(default=False, init=False, repr=False)
    """Whether the next read may batch consecutive plain queued follow-ups after an interrupted turn."""
    _unsaved_prompts: list[tuple[str, Sequence[BinaryContent]]] = field(
        default_factory=list[tuple[str, Sequence[BinaryContent]]], init=False, repr=False
    )
    """Prompts popped for the active turn until `Session.prompt()` takes ownership of saving them."""

    @property
    def prompt(self) -> PromptSession[str] | None:
        """The terminal's line prompt, while the terminal shows this session and its console is not a terminal."""
        return self.terminal.prompt if self.terminal is not None else None

    @property
    def transcript(self) -> TranscriptBuffer | None:
        """The output the terminal showing this session retains for redrawing."""
        return self.terminal.transcript if self.terminal is not None else None

    @property
    def live_session(self) -> LiveRuntime:
        """This session as `host.live` lists it."""
        return self.loader.live_session

    def _end_run(self) -> None:
        self._run_ended = True

    @property
    def run_ending(self) -> bool:
        """Whether the active turn's run has no checkpoint left, so the next prompt is the earliest delivery."""
        return self._run_ended or self.session.steering_closed

    @property
    def _run_over(self) -> bool:
        """Whether the active turn's run reads no more input: it is ending, or the session's prompt has returned.

        The session clears `steering_closed` as its prompt returns, before the turn marks its run ended.
        """
        return self.run_ending or (self._run_began and not self.session.running)

    def _begin_run(self) -> None:
        """Note that the turn's run started, and clear the wake-ups it delivers (`_clear_delivered_wakes`)."""
        self._run_began = True
        self._clear_delivered_wakes()

    @property
    def queued(self) -> int:
        """How many inputs wait for the running turn or command to end."""
        return len(self._queued_prompts())

    def _queued_prompts(self) -> list[QueuedPrompt]:
        """What waits where input comes from now: the terminal's editor while it shows this session, else the inbox."""
        return self.editor.queued_prompts() if self.editor is not None else self._inbox.entries

    def _runnable_queued(self) -> list[QueuedPrompt]:
        """Queued prompts that can run now, leaving out any entry currently held for editing."""
        return self.editor.runnable_prompts() if self.editor is not None else self._inbox.entries

    @property
    def queue(self) -> list[QueuedInput]:
        """The inputs waiting for the running turn or command to end, oldest first, as `host.live` lists them."""
        return [QueuedInput(id=entry.id, text=entry.text) for entry in self._queued_prompts()]

    def edit_queued(self, input_id: str, text: str) -> None:
        """Rewrite a waiting input, as Enter on a recalled queued prompt does; blank text is refused.

        It keeps its place, unless the rewrite changes whether it runs ahead (see `requeue_index`).
        """
        text = expand_bare_command(text.strip())
        if not text:
            raise ValueError('Type a prompt or a /command.')
        entry = find_queued(self._queued_prompts(), input_id)
        if self.editor is not None:
            self.editor.rewrite(entry, text)  # which tells `host.live` through its `queue_changed`
        else:
            self._inbox.rewrite(entry, text, runs_ahead=self.commands.runs_ahead)
            self.live_session.changed()

    def remove_queued(self, input_id: str) -> None:
        """Drop a waiting input, as clearing a recalled queued prompt before Enter does."""
        entry = find_queued(self._queued_prompts(), input_id)
        if self.editor is not None:
            self.editor.discard(entry)
        else:
            self._inbox.remove(entry)
            self.live_session.changed()

    @property
    def handling(self) -> bool:
        """Whether the prompt handles an input now: a turn, a command, or a rewind."""
        return self._handling

    @property
    def _wakes_held_by_interrupt(self) -> bool:
        """Whether the conversation shown now is the one held after its turn was interrupted."""
        return self._interrupted_conversation == self.session.summary.id

    @property
    def idle(self) -> bool:
        """Whether nothing runs or waits: no turn, command, input, fork, task, or peer message held after Esc."""
        return not (
            self._handling
            or self.session.running
            or self.queued
            or self.background_running()
            # A peer message held after Esc was promised to the session: closing it would drop it.
            or (self._wakes_held_by_interrupt and bool(self.session.peer_input.pending))
        )

    async def serve(self, *, resume: str | None, ready: Callable[[], None]) -> SessionEndReason:
        """Run as a session with no terminal of its own, as one the browser opened, until it ends or is cancelled.

        Opens the agent, restores the conversation `resume`, loads the plugins, calls `ready`, then
        takes input. The plugins end on the way out, with `'exit'` when cancelled, as idle closing does.
        """
        reason: SessionEndReason = 'error'
        try:
            async with self.agent:
                if resume is not None and (notice := await self.sessions.start(resume=resume)):
                    self.console.print(terminal_plain_text(notice), markup=False)
                await self.loader.load_all()
                if resume is not None:
                    self.session.record_resumed()
                self.served = True
                ready()
                reason = await self.run()
        except get_cancelled_exc_class():
            reason = 'exit'
            raise
        finally:
            with CancelScope(shield=True):
                await self.close(reason)
        return reason

    def join(self) -> None:
        """Count this session among the process's live sessions, as again after a failed `/reload`; `close` leaves them."""
        self._closing = False
        self.sessions.join()
        self.tasks.join()
        self.process.live.add(self)

    def _dropped_console(self) -> tuple[Console, str]:
        shown = self.process.live.shown_console
        out = self.console if self.terminal is not None or shown is None else shown
        where = '' if out is self.console else f' in session {self.session.conversation_id}'
        return out, where

    def _report_unread_steering(self, unread: Sequence[str]) -> None:
        out, where = self._dropped_console()
        preview = ', '.join(one_line(text) for text in unread[:_DROPPED_SHOWN])
        if len(unread) > _DROPPED_SHOWN:
            preview += f' (+{len(unread) - _DROPPED_SHOWN} more)'
        with suppress(UnicodeError, OSError):
            out.print(
                f'Steering not delivered{where}: {preview}',
                style=theme.color(theme.WARNING),
                markup=False,
                highlight=False,
            )

    async def _close_tools(self) -> None:
        """Persist any running or undelivered detached tool outcomes into history, then close the handle."""
        await self.session.flush_background_tools()
        await self.tasks.aclose_tools(reason=SESSION_CLOSED_TOOL_REASON)

    async def close(self, reason: SessionEndReason) -> None:
        """Name the input this drops, end this session's plugins, and leave the process's live sessions.

        A new selection is refused until `join` brings the session back, and a plugin's selection handler still running
        is cancelled and awaited first: a handler that swallows its cancellation holds `close` up.
        """
        self._closing = True
        dropped = [
            *((text, ' (steering)') for text in self.session.unread_steering),
            *((peer.text, f' (from {one_line(peer.sender.handle)})') for peer in self.session.peer_input.pending),
            *((entry.text, '') for entry in self._queued_prompts()),
        ]
        out, where = self._dropped_console()
        if dropped:
            lines = [
                f'Input that never ran{where} is dropped:',
                *(f'  {one_line(text)}{label}' for text, label in dropped[:_DROPPED_SHOWN]),
            ]
            if len(dropped) > _DROPPED_SHOWN:
                lines.append(f'  ... and {len(dropped) - _DROPPED_SHOWN} more')
            # Best-effort: a console that can't encode the preview must not keep the session from closing.
            with suppress(UnicodeError, OSError):
                out.print('\n'.join(lines), style=theme.color(theme.WARNING), markup=False, highlight=False)
        self.process.live.leaving(self)
        try:
            try:
                try:
                    try:
                        await cancel_and_drain(*self._input_tasks)
                        await self._close_tools()
                        await self.session.save_unsaved_turn()
                    finally:
                        await self.session.close_models()
                finally:
                    await self.speculation.close()
            finally:
                await self.loader.close(reason)
        finally:
            self.leave()

    def leave(self) -> None:
        """Leave the process's live sessions, naming and tasks, as `close` does last; `join` rejoins them."""
        self.sessions.close()
        self.tasks.close()
        self.process.live.remove(self)

    @contextmanager
    def _handling_input(self) -> Generator[None]:
        self._handling = True
        self.live_session.changed()
        try:
            yield
        finally:
            self._handling = False
            self.live_session.changed()

    def handoff(self) -> WebHandoff | None:
        """The web UI to serve again once `/update` restarts Pax as this session; `None` when it does not, or none runs."""
        return self.updates.web

    def relaunch(self, *, web: WebHandoff | None) -> Relaunch | None:
        """Restart as the build `/update` installed, resuming this conversation and serving `web` again; else `None`."""
        if (executable := self.updates.relaunch) is None:
            return None
        summary = self.session.summary
        return Relaunch(
            executable=executable,
            session_id=saved_id(self.session),
            # A conversation named with `--session-id` keeps its ID until its first prompt saves it.
            new_session_id=summary.id if not summary.revision and self.sessions.chosen else None,
            web=web,
            launch_plugins=sorted(self.process.plugins.launch),
            only_plugins=self.process.plugins.only,
            # A terminal session moves into a resumed Claude Code or Codex session's directory, and stays there.
            workspace=self.session.workspace if self.sessions.follow_imports is not None else None,
            model=self.context.settings.model,
        )

    @property
    def session_id(self) -> str | None:
        """The active saved ID, unavailable while startup is choosing a conversation to resume."""
        return None if self._identity_pending else current_session_id() or self.session.summary.id

    @contextmanager
    def defer_identity(self) -> Generator[None]:
        """Keep startup telemetry unassigned until the requested conversation is selected, then bind roots to it."""
        self._identity_pending = True
        try:
            yield
        finally:
            self._identity_pending = False
        telemetry.conversation_selected()

    def __post_init__(self) -> None:
        self.questions = PromptQuestions(
            paint=lambda: self.editor.paint() if self.editor is not None else None,
            preference=lambda: self.context.settings.question_submit,
            remember=lambda preference: self.context.set_setting(['input.question_submit', preference]),
            # A preamble printed while hidden, or before a show's redraw, is lost: `redrawn` prints it again.
            show=lambda preamble: None if self.editor is None or self._redrawing else self.console.print(preamble),
        )
        self._editor_bound = Event()
        self._redrawn = Event()
        self._redrawn.set()
        self._question_status = QuestionStatus(self.live_session)
        if self.session.write_diffs is None:
            self.session.track_write_diffs()
        # Stable capability identity keeps the stock agent bound across turns and layout edits.
        self._footer_activity = FooterActivity(status=self.status, run_id=lambda: self.session.summary.run_id)

        def wake() -> None:  # the watcher schedules only; `can_wake` below is the gate
            self.wake()

        self.tasks = Tasks(
            console=self.console,
            conversation_id=lambda: self.session.summary.id,
            router=self.process.tasks,
            fire=self.loader.fire,
            listening=lambda: self.loader.handles(TaskProgress),
            send_input=self.send_input,
            prompt_task=self.prompt_task,
            show_task_models=lambda: self.context.settings.task_models,
            task_renderers=self.loader.task_renderers,
            delegate_tool=lambda: _delegate_tool(self._existing_capabilities()),
            detach_tools=True,
            can_wake=lambda: self.can_wake,
            wake_session=self._wake_prompt,
            request_picker=self._request_background_picker,
        )

        self.shell_jobs = ShellJobWatcher(
            conversation_id=lambda: self.session.summary.id,
            can_wake=lambda: self.can_wake,
            wake=wake,
        )
        self.status.sub_agent = self.tasks.focused
        self.session.runs_task = self.tasks.runs

        # The footer counts what can run: a prompt the terminal edits stays in the queue plugins see, not in the count.
        self.status.queued = lambda: len(self._runnable_queued())
        self.status.queued_at = lambda: next((entry.queued_at for entry in self._runnable_queued()), None)
        self.status.updates = self.updates.segment
        self.status.live = self._live_segment
        self.forks = Forks(
            console=self.console,
            history=lambda: self.session.messages,
            spawn=self.fork_session,
            fire=self.loader.fire,
            models=self.context.store.models,
            branch=lambda: fork_conversation(self.session, before_fork=self._save_shell_parts),
            model_word=self._fork_model,
        )
        self.sessions.quiet = self.forks.quiet
        self.sessions.before_switch = self._save_shell_parts
        self.session.on_unread_steering = self._report_unread_steering
        self.session.on_setup_error = self.capability_failed
        self.session.on_usage_changed = self.refresh_cost
        self.session.on_cancel_stage = self.interrupts.set_stage
        self.interrupts.on_change = self._interrupt_changed
        self.refresh_cost()
        plan_database = (
            self.process.store.path.with_name(PLAN_DATABASE) if self.session.conversations is not None else None
        )
        self.plan_mode = SessionPlanMode[DepsT](
            conversation_id=lambda: self.session.summary.id,
            database=plan_database,
            on_change=self.live_session.changed,
            managed_externally=self._has_external_plan_mode,
        )
        self.status.plan_mode = lambda: self.plan_mode.active
        self.permissions = session_permissions(
            lambda: 'read-only' if self.plan_mode.pending_on else self.context.settings.permissions,
            conversation_id=lambda: self.session.summary.id,
            typed_prompt=lambda: self.session.typed_prompt,
            record_usage=lambda conversation_id, messages: self.session.record_usage(
                'permissions_review', messages, conversation_id=conversation_id
            ),
            plan_mode=lambda: self.plan_mode.active,
            store=self.context.store,
            managed=self.context.managed,
        )

    def _existing_capabilities(self) -> tuple[AgentCapability[DepsT], ...]:
        """Supplied capabilities, plugin capabilities, and the agent's own capabilities (excluding session plan mode)."""
        return (*self.plugins, *self.loader.run_capabilities(), *(agent_capabilities(self.agent) or ()))

    def _has_external_plan_mode(self) -> bool:
        """Whether the supplied agent or a plugin already binds its own `PlanModeGuard`."""
        return has_plan_mode_guard(self._existing_capabilities())

    def _plan_approval_handler(self) -> HandleDeferredToolCalls[DepsT]:
        """Terminal fallback answering `exit_plan_mode` when plugins (such as `ask_user`) are off, e.g. `pax --agent`."""
        if self._plan_approvals is None:
            answerer = TerminalAnswerer(
                full_screen=self.screen.full, console=self.console, composer=self.ask_in_composer
            )
            self._plan_approvals = HandleDeferredToolCalls[DepsT](plan_approval_ask(terminal_plan_approver(answerer)))
        return self._plan_approvals

    def refresh_cost(self) -> None:
        """Update the footer cost from the retained history and recorded auxiliary usage."""
        _refresh_status_cost(self.status, self.session.messages, self.session)

    def run_plugins(self) -> tuple[AgentCapability[DepsT], ...]:
        """Capabilities bound to the next run: supplied, plugin-registered (guarded), plan mode and its terminal approval fallback, permissions, UI hooks, strict mode off, then speculation.

        Speculation sees the others unguarded, and the agent's own capabilities too, so its sandbox
        mount stays within every `FileSystem`, `ToolGuardrail`, `ToolCallJudge`, `Hooks` and `Permissions`
        the run has.
        """
        supplied = (*self.plugins, *self.loader.run_capabilities())
        own = agent_capabilities(self.agent)
        existing = self._existing_capabilities()
        has_own_plan = self._has_external_plan_mode()
        plan_caps = self.plan_mode.capabilities(
            has_plan_mode=has_own_plan,
            has_planning=has_planning_capability(existing),
            has_panels=has_plan_panels(existing),
        )
        plan_approvals: tuple[AgentCapability[DepsT], ...] = (
            (self._plan_approval_handler(),)
            if (plan_caps or has_own_plan) and not has_approval_handler(supplied) and self.console.is_terminal
            else ()
        )
        permissions = unattended_only(self.permissions, supplied)
        granted = (*self.plugins, *self.loader.capabilities(), *plan_caps, *permissions)
        bound = (
            *supplied,
            *plan_caps,
            *plan_approvals,
            *permissions,
            self._question_status,
            self._footer_activity,
            self.loader.prompt_plugins(),
            NON_STRICT_SCHEMAS,
        )
        if self.session.delegations is not None:
            granted = (*granted, self.tasks.presentation)
            bound = (*bound, self.tasks.presentation)
        # An agent that hides its capabilities may guard tools a mount would bypass, so it gets none.
        return (*bound, *self.speculation.capabilities(None if own is None else (*own, *granted)))

    def capability_failed(self, error: CapabilitySetupError) -> None:
        """Report that a failing settings-built capability is left out of later turns."""
        notice = terminal_plain_text(self.loader.suspend(error))
        self.console.print(notice, style=theme.color(theme.WARNING), markup=False)

    async def _fork_model(self, word: str) -> str | None:
        """The model a `/fork $MODEL` word names, resolved as in a prompt; `/fork` has no `+EFFORT`."""
        found = await parse_prompt_overrides(
            word,
            session_model=self.session.model or _model_label(self.agent),
            expand_model=self.session.expand_model,
            resolve_model=self.session.resolve_model,
            settings_model=self.context.settings_model,
            known_models=lambda: (*self.context.models(), *self.context.plugin_models()),
        )
        if found.effort is not None:
            raise ValueError("/fork takes no +EFFORT: a fork runs at its model's saved effort.")
        return found.model

    async def fork_session(self, model: str | None, history: Sequence[ModelMessage]) -> Session[DepsT, OutputT]:
        """A separately saved session configured like the foreground one, seeded with `history`."""
        child = Session(
            self.agent,
            deps=self.session.deps,
            plugins=self.run_plugins(),
            message_history=history,
            usage_limits=self.session.usage_limits,
            conversations=self.session.conversations,
            workspace=Path(self.session.workspace),
            search_index=self.process.search_index,
        )
        child.model = model or self.session.model
        child.model_chosen = model is not None or self.session.model_chosen
        child.tool_retries = self.session.tool_retries
        child.instructions = self.session.instructions
        child.interrupt_note = self.session.interrupt_note
        child.trust = self.session.trust
        child.resolve_trust = self.session.resolve_trust
        child.folder_trust = self.session.folder_trust
        child.track_write_diffs(self.session.write_diff_entries())
        child.agent_folder = self.session.agent_folder
        # Your own files are kept no higher than in the parent: the same paths, capped by the same untrusted paths.
        child.operator_paths = self.session.operator_paths
        child.untrusted_paths = self.session.untrusted_paths
        child.global_instruction_files = self.session.global_instruction_files
        child.project_instructions = self.session.project_instructions
        child.resolve_model = self.session.resolve_model
        child.expand_model = self.session.expand_model
        child.saved_context_window = self.session.saved_context_window
        child.saved_model_settings = self.session.saved_model_settings
        child.saved_model_defaults = self.session.saved_model_defaults
        child.model_settings = self.context.live_model_overrides(child.model or _model_label(self.agent))
        child.model_defaults = self.context.model_defaults(child.model or _model_label(self.agent))
        child.on_setup_error = self.capability_failed
        if child.repl_states is not None:
            await to_thread.run_sync(
                partial(child.repl_states.copy, source=self.session.summary.id, target=child.summary.id)
            )
        return child

    async def ask_in_composer(
        self, request: AskUserRequest, /, *, approval: bool = False, preamble: RenderableType | None = None
    ) -> AskUserResponse | None:
        """Ask in the composer of the terminal showing this session; `None` while it shows it with no editor open.

        While the terminal shows another session, the request waits to be shown, printing nothing and reading no
        keys meanwhile: a browser racing it can still answer it. `None` too unless `input.questions` chooses the
        composer, so questions and approvals keep the picker by default, but only once the session is shown: the
        picker reads the terminal's keys, which are typed for the session it shows.
        """
        if self.editor is None and (self.terminal is not None or not self.process.live.composer):
            # Shown before its editor opens, or in a Pax whose terminal, if any, never opens one.
            return None
        while self.editor is None or (self._redrawing and self.context.settings.question_placement != 'composer'):
            await (self._editor_bound if self.editor is None else self._redrawn).wait()
        if self.context.settings.question_placement != 'composer':
            return None
        return await self.questions.ask(request, approval=approval, preamble=preamble)

    @contextmanager
    def redrawn(self) -> Generator[None]:
        """Defer held-command prints while the terminal redraws this session to show it, then print the active one's.

        The redraw prints the history on a clear screen, which drops a held command printed before it. A request
        asked meanwhile takes the composer at once; one asked while the session was hidden wakes once the redraw ends.
        """
        self._redrawing = True
        self._redrawn = Event()
        try:
            yield
        finally:
            self._redrawing = False
            self._redrawn.set()
            if self.editor is not None:
                self._editor_bound.set()
                self.questions.show_preamble()

    def test_input_key(self) -> None:
        """Capture only after an explicit action; the editor remains the sole input reader."""
        if self.editor is None:
            raise ValueError('Key testing needs the terminal composer.')
        self.editor.calibration.start()

    async def input_command(self, args: list[str]) -> str:
        """Open setup, or explicitly start safe key capture after the command releases the screen."""
        if args == ['test']:
            self.test_input_key()
            return 'Test a key now. Ctrl+G closes.'
        if args == ['reset']:
            return '\n'.join(self.context.reset_setting(key) for key in SETTING_FIELDS if key.startswith('input.'))
        if args:
            raise ValueError('Usage: /input [test|reset]')
        return '\n'.join(await run_settings_menu(input_menu(self.context, start_test=self.test_input_key)))

    async def tasks_command(self, args: list[str]) -> str:
        if not args:
            return await open_tasks(self.tasks)
        if len(args) != 2 or args[0] not in ('stop', 'background', 'resume'):
            raise ValueError('Usage: /tasks [stop|background|resume ID]')
        if (stopped := self._stop_line(f'/tasks {args[0]} {args[1]}')) is not None:
            return stopped
        if (line := self.bang_lines.find(args[1])) is not None:
            raise ValueError(f'A `!` line [{line.id}] can only be stopped.')
        target = self.tasks.resolve_target(args[1])
        if isinstance(target, BackgroundToolRecord):
            name = terminal_text(target.tool_name, keep='')
            short_id = terminal_text(target.id[:8], keep='')
            if args[0] == 'stop':
                self.tasks.stop_tool(target.id)
                return f'Stopped tool `{name}` [{short_id}].'
            if args[0] == 'background':
                raise ValueError(f'Tool `{name}` [{short_id}] is already running in the background.')
            raise ValueError(f'Tool `{name}` [{short_id}] cannot be resumed.')
        record = target
        if args[0] == 'stop':
            await self.tasks.stop(record.id)
            return f'Stopping task {record.id[:8]} and its descendants.'
        if args[0] == 'background':
            self.tasks.background(record.id)
            return f'Task {record.id[:8]} moved to background.'
        await self.tasks.owner.allow_resume(record.id)
        if self.editor is None:
            return f'Task {record.id} may now be resumed with {self.tasks.delegate_tool()}(resume={record.id!r}).'
        self.editor.submit(resume_prompt(record, tool=self.tasks.delegate_tool()))
        return f'Resume requested for task {record.id[:8]}.'

    async def prompt_task(self, record: DelegationTask, text: str) -> None:
        """Resume `record` with `text` as the user's message, outside the conversation, with this session's plugins.

        A turn running meanwhile keeps the plugins it bound, which the task gets too.
        """
        if not self.turning:
            self.session.plugins = self.run_plugins()
        with handling(self.loader.live_session):
            await self.session.prompt_task(agent_name=record.agent_name, task_id=record.id, text=text)

    def append_to_draft(self, text: str) -> bool:
        """Append `text` to the editor's draft; `False` without an editor or when the draft is a command line."""
        return self.editor is not None and self.editor.append_to_draft(text)

    def submit_prompt(self, text: str) -> None:
        """Queue `text` to run as a turn once the running `/command` returns."""
        if self.submitted is None:
            raise RuntimeError('`submit_prompt` works only in a /command handler run between turns.')
        self.submitted.append(text)

    async def monty_command(self, args: list[str]) -> str:
        """`/monty CODE`: run a cell in Monty, code mode's sandbox; the next prompt tells the model."""
        code = args[0].strip() if args else ''
        if not code:
            raise ValueError("Usage: /monty CODE runs your own cell in Monty, this session's run_code sandbox.")
        if not (self.speculation.enabled or self.speculation.code_mode):
            raise ValueError('Code mode is off, so there is no Monty sandbox. Turn it on with /set run.code_mode true.')
        if self.context.settings.code_mode_backend == 'ipython':
            raise ValueError(
                'Code mode is using the IPython backend, so there is no Monty sandbox. '
                'Switch back with /set run.code_mode_backend monty.'
            )
        if self.session.repl_states is None:
            raise ValueError('This Pax saves no sessions, so no Monty state outlives a run.')
        self.session.plugins = self.run_plugins()
        cell = await self.session.run_in_monty(code)
        if cell.failed:
            raise ValueError(f'The cell failed:\n{cell.report()}')
        return cell.report() or '(no output)'

    def send_input(self, text: str, *, images: Sequence[BinaryContent] = ()) -> None:
        """Enter `text` as Enter at the prompt does: trimmed, bare `clear` as `/clear`, blank ignored.

        A `during_turn` command opens over a running turn; other input queues in the editor, or, while no
        editor reads keys yet or at all, in the inbox the read loop takes it from. A line-mode prompt,
        used when Pax's output is not a terminal, reads only its own input, so it takes none.

        `images` are attached as pasted ones are, by markers in the text that the turn resolves.
        """
        if self.prompt is not None and self.editor is None:
            raise RuntimeError('This Pax reads its prompts line by line, as its output is not a terminal.')
        text = expand_bare_command(text.strip())
        if images:
            if input_kind(text) != 'prompt':
                raise ValueError('Images go with a prompt, not with a /command or ! line.')
            if sum(len(image.data) for image in images) > image_codec.MAX_PENDING_BYTES:
                raise ValueError('These images exceed the 32 MiB limit; send fewer at a time.')
            try:
                markers = self.images.attach(images)
            except ValueError as exc:
                # The sender may not see the images waiting here, such as a terminal draft's.
                raise ValueError(
                    "Images waiting in this session's prompt leave no room for these (32 MiB limit)."
                ) from exc
            text = f'{text} {markers}'.strip()
        if not text or self.run_now(text):
            return
        if self.editor is not None:
            self.editor.submit(text)
        else:
            self._inbox.put(QueuedPrompt(text), runs_ahead=self.commands.runs_ahead)
        self.live_session.changed()

    def send_message(self, text: str, *, sender: str, steer: bool = False) -> MessageDelivery:
        """Hold `text` from the peer `sender` for this session's run, starting one when it is idle.

        Typed input, its queue, and an open question or approval are never touched: the run reads it as peer data.
        A message that arrives once the turn's run reads no more input, or while the turn is being cancelled, starts
        the next turn, as when idle, however that run ends (#19610, #19861), unless the user is interrupting the turn
        to hold its wake-ups.
        """
        accepts = self.context.settings.session_accept_messages and self.can_wake and not self._closing
        if not (accepts and self.session.reads_peer_input):
            raise RuntimeError(NO_MESSAGES)
        # The turn's own operation, not the newest one `interrupts` runs, which may be another started meanwhile.
        interruption = self.interrupts.interruption(self) if self.turning else None
        running = self.turning and not self._run_over and interruption is None
        held = self._wakes_held_by_interrupt or bool(interruption)
        self.session.peer_input.put(text, sender=sender, recipient=self.live_session.id, steer=steer)
        if not running:
            self._peer_wake_requested = True
            self.wake()
        self.live_session.changed()
        return 'started' if not running and not held else 'steered' if running and steer else 'queued'

    @property
    def can_wake(self) -> bool:
        """Whether this runtime can wake an idle prompt loop (`False` for a line-mode or headless prompt)."""
        if self.terminal is not None and self.terminal.lines:
            return False
        return not (self.prompt is not None and self.editor is None)

    def _wake_prompt(self) -> None:
        """Wake the idle prompt loop, the attached editor's or the inbox, without requesting a turn.

        Callers check `can_wake`. A turn then runs only if something still waits, so a report the open run read
        starts none.
        """
        (self.tasks.wake or self._inbox.wake)()

    def wake(self) -> bool:
        """Wake an idle prompt loop for an automated turn; `False` for a line-mode or headless prompt."""
        if not self.can_wake:
            return False
        self._wake_requested = True
        if self.editor is not None:
            self.editor.wake()
        else:
            self._inbox.wake()
        self.live_session.changed()
        return True

    def copy(self, text: str) -> bool:
        """Put `text` on the clipboard, as a drag over the transcript does; `False` when nothing can.

        Without a clipboard command, only the terminal can copy, over OSC 52: a session with no terminal, like one
        the browser opened on a server, has none to ask.
        """
        # While the editor is open this is its surface, which sends the OSC 52 request to the terminal between frames.
        output = self.console.file
        if local_copy_command() is None and not output.isatty():
            return False
        copy_text(text, output=output)
        return True

    async def rename_command(self, args: list[str]) -> str:
        """`/rename TITLE` retitles this session, saying so if its terminal tab won't show it; bare, it shows the title."""
        if not args:
            title = self.session.title
            shown = 'This session has no title yet.' if title is None else f'Session title: {title}'
            return f'{shown}\nUsage: /rename TITLE'
        await self.sessions.rename(self.session.conversation_id, args[0])
        return f'Renamed this session to: {self.session.title}{self._tab_title_note()}'

    def _tab_title_note(self) -> str:
        """How to have Pax title the terminal's tab, when one shows this session under another title."""
        if self.terminal is None or not terminal_writable(self.console):
            return ''
        if self.terminal.title_state.last == osc_title(self.session.title or ''):
            return ''
        if self.loader.loaded('terminal_status') is None:
            return "\nPax isn't setting the tab title: turn that on with /plugins enable terminal_status."
        return "\nPax isn't setting the tab title here: set Tab title to on in /plugins configure terminal_status."

    def request_reload(self, args: list[str]) -> str:
        if args:
            raise ValueError('Usage: /reload')
        self._refuse_restart_while_others_run()
        self.reload_requested = True
        return 'Reloading Pax...'

    async def update(self, args: list[str]) -> str:
        """`/update` opens the update menu and `/update now` installs, refused while another session runs a turn.

        The restart after an install would end that turn. The menu's Update action installs here once it has closed.
        """
        if args:
            self._refuse_restart_while_others_run()
            return await self.updates.command(args)
        if self.terminal is None:
            raise ValueError(self.restart_refusal() or 'The update menu needs a terminal; open About in the web UI.')
        entered: list[str] = []
        menu = update_menu(self.context, self.updates, run=entered.append, refusal=self.restart_refusal)
        messages = await run_settings_menu(menu)
        if not entered:
            return '\n'.join(messages)
        self.console.print(terminal_plain_text('\n'.join(messages)), markup=False, highlight=False)
        return await self.update(['now'])

    def _refuse_restart_while_others_run(self) -> None:
        if (refusal := self.restart_refusal()) is not None:
            raise ValueError(refusal)

    def restarts_pax(self) -> bool:
        """Whether Pax restarts from this session: the one the terminal shows, or with no terminal, the one it started with."""
        return self.terminal is not None or (
            not self.served and self.process.live.focused in (None, self.live_session.id)
        )

    def restarter(self) -> Served:
        """The live session Pax restarts from, as the web UI's About installs in it; this one when none is."""
        return self.process.live.restarter() or self

    def restart_refusal(self) -> str | None:
        """Why `/reload` and `/update` cannot restart Pax from this session now; `None` when they can."""
        if not self.restarts_pax():
            return _RESTART_ELSEWHERE
        home = self.terminal.home if self.terminal is not None else None
        if home is not None and home is not self and self.session.workspace != home.session.workspace:
            # The restart resumes this conversation where Pax started, which works only in its own folder.
            return (
                f'Pax restarts in {home.session.workspace}, where it started, and this session works in '
                f'{self.session.workspace}; restart it from a session there.'
            )
        running = sum(
            1 for session in self.process.live.listing() if session.running and session.id != self.live_session.id
        )
        if running > 1:
            return f'{running} other sessions are running turns; try again when they finish.'
        if running:
            return '1 other session is running a turn; try again when it finishes.'
        return None

    async def run(self) -> SessionEndReason:
        """Take input until this session ends; with a terminal, until the session the terminal shows ends."""
        if self.terminal is not None:
            return await self.terminal.drive(self)
        return await self.loop()

    async def loop(self) -> SessionEndReason:
        """Take input until this session ends, telling the terminal when it shows this session."""
        reason: SessionEndReason = 'error'
        try:
            # Commands and turns run here: a process-scoped plugin's host follows this session meanwhile.
            with handling(self.loader.live_session):
                async with (
                    self.process.tasks.opened(view=self.tasks) as owner,
                    self.shell_jobs.opened(),
                    self.bang_lines.opened(),
                ):
                    if isinstance(self.agent, StockAgent):
                        self.session.delegations = owner
                    self.session.shell_jobs = self.shell_jobs
                    # Reports a task left while no Pax ran are known once the owner opened.
                    self.tasks.wake_if_waiting()
                    # The first window lookup imports the model's provider SDK, a fifth of a second for OpenAI's.
                    # Done here on a worker thread, keys typed at the new prompt echo meanwhile.
                    if (profiled := self._window_model()) is not None and (
                        missing := await to_thread.run_sync(_missing_sdk, profiled)
                    ):
                        self.console.print(
                            terminal_text(missing, keep=''), style=theme.color(theme.WARNING), markup=False
                        )
                    reason = await self._read_loop()
                    return reason
        finally:
            self.session.delegations = None
            self.session.shell_jobs = None
            with CancelScope(shield=True):
                # However the session ends, a finished line's output stays saved, as its footer said.
                try:
                    await self._save_shell_parts()
                except Exception as exc:  # noqa: BLE001 -- a failed save must not stop the teardown.
                    self.console.print(f'`!` output not saved: {exc}', style=theme.color(theme.WARNING), markup=False)
                await self._close_tools()
            await self.forks.close()
            if self.terminal is not None:
                self.terminal.ended(self, reason)

    def shown_in(self, terminal: 'Terminal[DepsT, OutputT] | None') -> None:
        """Read the input of `terminal`, which shows this session now, and take its Ctrl+C; `None` stops that.

        The terminal hands its console output over itself.
        """
        self.terminal = terminal
        previous, self.images = self.images, terminal.images if terminal is not None else ImageInput()
        # Queued prompts, and the one rejected for retry, keep their images as the terminal moves.
        self.images.pending.update(previous.pending)
        if previous.retry_text:
            # The terminal's goes with the session leaving it, and the one shown brings its own.
            self.images.retry_text, previous.retry_text = previous.retry_text, ''
        self.interrupts.focus(signals=terminal is not None)
        if terminal is not None:
            self.process.live.focused = self.live_session.id
            self.process.live.composer = not terminal.lines
            self.process.live.shown_console = self.console
        self.bind(terminal.editor if terminal is not None else None)
        # Both now hold every image; each keeps those its own texts use, so none counts twice against the limit.
        self._retain_images()
        self.live_session.changed()

    def _retain_images(self) -> None:
        """Let go of images that neither the draft nor a queued prompt of this session uses."""
        self.images.retain(
            self.editor.drafts if self.editor is not None else [entry.text for entry in self._inbox.entries]
        )

    def bind(self, editor: LivePrompt | None) -> None:
        """Read from `editor`, the open editor of the terminal showing this session; `None` stops that."""
        # Question focus never outlives the screen it was taken on: a key read later must not answer unseen.
        self.questions.focused = self.questions.routing = False
        if self.editor is not None and editor is None:
            self.editor.on_empty_enter = None
            self.editor.clear_escape_guard()
            # Prompts queued for this session, and its wakeup, stay its own while the terminal shows another.
            queued, woken = self.editor.hand_off()
            for entry in queued:
                self._inbox.put(entry)
            if woken:
                self._inbox.wake()
        self.editor = editor
        self.screen.editor = editor.suspended if editor is not None else None
        self.tasks.wake = editor.wake if editor is not None else None
        if editor is not None:
            self._attach_editor(editor)
        elif self._editor_bound.is_set():
            self._editor_bound = Event()
        if self._reading is not None:
            self._reading.cancel()

    def _attach_editor(self, editor: LivePrompt) -> None:
        editor.questions = self.questions
        editor.on_empty_enter = self._continue_held_wakes
        if not self._redrawing:
            self._editor_bound.set()
        # Input a plugin entered while the editor read for another session, or did not exist yet.
        for entry in self._inbox.take():
            editor.submit(entry)
        if (
            self._inbox.take_wake()
            or self._wake_requested
            or self.tasks.waiting(self.session.summary.id)
            or self.shell_jobs.waiting(self.session.summary.id)
        ):
            editor.wake()
        if self._wakes_held_by_interrupt:
            self._show_held_wakes()

    async def show_live(self, conversation_id: str) -> str | None:
        """Show in the terminal the other live session holding `conversation_id`; `None` when none does.

        As `/resume` does, the terminal then shows that session's history; this one stays live.
        """
        other = self.process.live.runtime(conversation_id)
        if (
            self.terminal is None
            or not self.terminal.shows_others
            or other is None
            or other is self
            or not isinstance(other, SessionRuntime)
        ):
            return None
        # Every session of a process runs the same agent, so it has the same types.
        await self.terminal.show(cast('SessionRuntime[DepsT, OutputT]', other))
        return ''

    async def _next_input(self) -> str:
        """The next input from where it comes now, which moves when the terminal starts or stops showing this session."""
        while True:
            with CancelScope() as self._reading:
                try:
                    if self.editor is not None:
                        return await self.editor.read()
                    if self.prompt is not None:
                        return expand_bare_command((await self.prompt.prompt_async('> ')).strip())
                    return (await self._inbox.get()).strip()
                finally:
                    self._reading = None

    def steer(self, text: str) -> bool:
        """Enqueue steering in core and hand transcript feedback to the active turn.

        `False` when no run takes it, and for a `/command` (bare `clear` included) or `!` shell line, which never steer.
        """
        if not can_steer(expand_bare_command(text)):
            return False
        try:
            resolved, images = self.images.resolve(text)
        except ValueError as exc:
            self.images.notice = str(exc)
            return True
        if not self.session.steer(resolved, images=images):
            return False
        self.images.notice = ''
        if self._steering is not None:
            self._steering.send_nowait(text)
        else:
            # The session already accepted the correction. A failed echo must not invite a duplicate retry.
            with suppress(UnicodeError, OSError):
                print_prompt(self.console, text)
        return True

    @asynccontextmanager
    async def _released(self) -> AsyncGenerator[None]:
        """Hand the terminal to a command or shell, restoring the editor afterwards.

        Waits while a `!` line holds the terminal, as for a password it relays keys for: a menu or command entering
        beside it would read the same keys.
        """
        while (holding := self._line_holding) is not None:
            await holding.wait()
        async with (self.editor.suspended if self.editor is not None else bare_screen)():
            yield

    @asynccontextmanager
    async def _line_terminal(self) -> AsyncGenerator[bool]:
        """Whether a `!` line may have the terminal: once no menu, dialog or command has it, one line at a time.

        `False` once this session no longer shows on the terminal.
        """
        while (editor := self.editor) is not None:
            if editor.stepped_aside < 1:
                async with self.screen.overlay():
                    # Taken whole: nothing else stepped the editor aside while the line waited for its turn.
                    if editor.stepped_aside == 1 and self.editor is editor:
                        self._line_holding = holding = Event()
                        try:
                            yield True
                        finally:
                            self._line_holding = None
                            holding.set()
                        return
            await sleep(_LINE_TERMINAL_POLL)
        yield False

    def run_now(self, text: str) -> bool:
        """Run a `during_turn` command, or a `!` line, over a streaming turn instead of queueing it.

        Key handlers call this from an input reader callback, which runs on the event loop but
        outside any task, so it hands the command to the turn's task rather than spawning one.
        """
        if self._mid_turn_commands is None:
            return False
        if (stopped := self._stop_line(text)) is not None:
            # A line Esc doesn't reach stops at once: it needs no screen, so it waits for no menu or turn.
            if self.editor is not None:
                self.editor.notice = stopped
            return True
        if self._runs_beside(command := shell_command(text)):
            # Out of `interrupts`, so Esc keeps stopping the turn: it runs as in the background.
            assert command is not None
            self._start_line(command, foreground=False)
            return True
        if not self.commands.runs_during_turn(text):
            return False
        self._mid_turn_commands.send_nowait(text)
        return True

    def select(self, spans: Callable[[], Sequence[SelectedSpan]]) -> None:
        """Tell plugins which assistant text the user selected; see `Plugin.on_transcript_selection`.

        `spans` is only called when a plugin handles the selection.

        Called from the input reader callback, so it spawns a task, with or without a turn running.
        """
        if self._closing or not self.loader.handles(TranscriptSelection):
            return
        events = [
            TranscriptSelection(block=block, start=start, end=end)
            for part, start, end in spans()
            if (block := self._block_of(part))
        ]
        if events:
            # One task per selection, so a drag over several answers reaches the plugin in transcript order.
            task = asyncio.create_task(self._fire_in_order(events))
            self._input_tasks.add(task)
            task.add_done_callback(self._input_tasks.discard)

    async def _fire_in_order(self, events: Sequence[TranscriptSelection]) -> None:
        async with self.loader.hold():
            for event in events:
                if self._closing:
                    return
                await self.loader.fire(event)

    def _block_of(self, part: TextPart) -> TranscriptBlock | None:
        located = self.session.locate_part(part)
        return None if located is None else TranscriptBlock(response=located[0], part_index=located[1])

    def transcript_blocks(self) -> Sequence[TranscriptBlock]:
        """The finished assistant text parts this session's live transcript shows, oldest first; none without one."""
        surface = self.console.file
        if not isinstance(surface, PromptSurface):
            return ()
        return [block for part in surface.transcript.parts() if (block := self._block_of(part))]

    def _request_background_picker(self) -> PickerRequest:
        """Schedule the Ctrl+B picker as a mid-turn overlay when a turn is running."""
        if self._picker_pending:
            return 'pending'
        if self._mid_turn_commands is None:
            return 'unavailable'
        self._picker_pending = True
        self._mid_turn_commands.send_nowait(self._run_background_picker)
        return 'opened'

    async def _run_background_picker(self) -> None:
        from pydantic_ai_pax.ui.menus.background_picker import open_background_picker

        if message := await open_background_picker(self.tasks):
            if self.editor is not None:
                self.editor.notice = message
                self.editor.paint()
            else:
                self.console.print(message, markup=False)

    async def _serve_mid_turn(self, commands: MemoryObjectReceiveStream['_MidTurnAction']) -> None:
        async with commands, create_task_group() as menus:
            async for action in commands:
                if isinstance(action, str):
                    menus.start_soon(self._run_mid_turn, action)
                else:
                    menus.start_soon(self._run_mid_turn_action, action)

    async def _run_mid_turn_action(self, action: Callable[[], Awaitable[None]]) -> None:
        try:
            async with self.screen.overlay():
                await action()
        finally:
            self._picker_pending = False

    def background_running(self) -> bool:
        """Whether a background fork, delegated task, tool call, or watched shell job runs or awaits delivery."""
        return (
            any(record.status == 'running' for record in self.forks.records)
            or self.tasks.running()
            or self.tasks.tools_busy(self.session.summary.id)
            or self.shell_jobs.busy(self.session.summary.id)
            or self.bang_lines.busy()
        )

    def promote_background(self) -> str:
        """Ctrl+B: move a foreground `!` line to the background, else the turn's tasks or tool calls."""
        return self.bang_lines.promote() or self.tasks.promote()

    def _background_work(self) -> list[BackgroundWork]:
        """The conversation's background tasks, tool calls, shell jobs and timers; not `!` lines, which no turn started."""
        return [
            *self.tasks.background_work(),
            *(
                BackgroundWork(
                    id=job.job_id,
                    kind='shell job',
                    name=job.command,
                    stop=partial(self.shell_jobs.stop, job.job_id),
                )
                for job in self.shell_jobs.running(self.session.summary.id)
            ),
            *self.loader.background_work(),
        ]

    def offer_stop(self) -> str:
        """Ctrl+X after Esc: name the background work that a second Ctrl+X stops, or count it where the names don't fit."""
        work = self._background_work() if self._wakes_held_by_interrupt else []
        self._stop_offer = {(item.kind, item.id) for item in work}
        if not work:
            return ''
        named, counted = (f'{self._stop_key()} again stops {_name_work(work, names=names)}.' for names in (True, False))
        return named if len(named) <= self.console.width else counted

    def stop_offered(self) -> str:
        """Stop the work the first Ctrl+X named that still runs, and nothing started since."""
        offered, self._stop_offer = self._stop_offer, set[tuple[str, str]]()
        work = [item for item in self._background_work() if (item.kind, item.id) in offered]
        if not work:
            return ''
        task = asyncio.create_task(self._stop_work(work))
        self._input_tasks.add(task)
        task.add_done_callback(self._input_tasks.discard)
        return _STOPPING

    async def _stop_work(self, work: Sequence[BackgroundWork]) -> None:
        failed: dict[tuple[str, str], str] = {}

        async def stop(item: BackgroundWork) -> None:
            try:
                await item.stop()
            except Exception as exc:  # noqa: BLE001 -- one that fails to stop must not keep the others running.
                reason = one_line(error_message(exc))
                failed[item.kind, item.id] = f'Could not stop {item.kind} {one_line(item.name)}: {reason}'

        async with create_task_group() as stops:
            for item in work:
                stops.start_soon(stop, item)
        if stopped := [item for item in work if (item.kind, item.id) not in failed]:
            _report_muted(f'Stopped {_name_work(stopped)}.', self.console)
        for message in failed.values():
            self.console.print(message, style=theme.color(theme.WARNING), markup=False)
        if self.editor is not None and self.editor.notice == _STOPPING:
            self.editor.notice = ''
            self.editor.paint()
        if self._wakes_held_by_interrupt:
            self._show_held_wakes()

    def _stop_key(self) -> str:
        assert self.editor is not None
        return self.editor.control_hints().hint('task-stop').label

    def plugins_busy(self, text: str) -> bool:
        """Keep plugin-owned transports alive until all children using them settle."""
        if text.split(maxsplit=1)[0] != '/plugins':
            return False
        if not self.tasks.running():
            return False
        self.console.print(_PLUGINS_WAIT, markup=False)
        return True

    async def _refused(self, text: str) -> bool:
        """`plugins_busy`, telling plugins the command was refused, as `send_input` callers wait for its end."""
        if not self.plugins_busy(text):
            return False
        await self.loader.fire(CommandEnd(text=text, error=RuntimeError(_PLUGINS_WAIT)))
        return True

    async def _run_mid_turn(self, text: str) -> None:
        async with self.screen.overlay():
            print_prompt(self.console, text)
            if await self._refused(text):
                return
            with self._without_terminal(text):
                await self.loader.fire(await _execute_command(self.commands, text, console=self.console))
            self._show_status_segments()

    def show_model(self) -> None:
        """Show the model the next prompt runs on in the status row, forgetting the last one's window if it changed.

        Its known window (one `/model settings` saved for it or a chain's first model, else a plugin model's from its
        `settings_from` provider), and the conversation's last response's context (zero when empty) show until a
        turn on it measures them.
        """
        if not self.turning:
            self.status.restore_text_age(self.session.messages)
        model = self.session.model or _model_label(self.agent)
        if model != self.status.model:
            self.status.context_window = None
            self.status.context_alert = False
            self._measured_model = None
        self.status.model = model
        agent_model = self.agent.model
        if self.status.context_tokens is not None and model == self._measured_model:
            # A request left the window unresolved, as for a fallback model: the selected one's would be a guess.
            self.status.model_window = None
        elif (profiled := self._window_model()) is not None:
            saved = saved_context_window(self.context.store, chain_settings_model(self.context.chains(), model))
            self.status.model_window = saved or _profile_window(profiled)
        else:
            assert isinstance(agent_model, Model), "only the agent's own `Model` gives no model to profile"
            self.status.model_window = agent_model.context_window
        if self.status.context_tokens is None:
            self.status.context_tokens = _last_context_tokens(self.session.messages)

    def _window_model(self) -> str | None:
        """The model whose profile gives the selected model's window, a plugin model's `settings_from` one.

        `None` when the agent's own `Model` runs the prompt and knows its window.
        """
        if self.session.model is None and isinstance(self.agent.model, Model):
            return None
        return base_model(self.loader.settings_model(self.session.model or _model_label(self.agent)))

    def _show_status_segments(self) -> None:
        """Paint the status segments of the plugins loaded now."""
        self.status.status_segments = tuple(self.loader.status_segments())

    def _live_segment(self) -> str:
        """How many sessions are live in this Pax, and how many other ones wait on the user."""
        sessions = self.process.live.listing()
        if self.terminal is None or len(sessions) <= 1:
            return ''
        waiting = sum(session.id != self.live_session.id and session.waiting_for is not None for session in sessions)
        return f'{len(sessions)} live · {waiting} waiting' if waiting else f'{len(sessions)} live'

    async def _rewind(self) -> None:
        assert self.editor is not None
        # Saved first, so a rewind that drops them drops them, as it drops any other history after its point.
        await self._save_shell_parts()
        with self._handling_input():
            async with self.forks.busy(), self._released():
                try:
                    notice = await rewind(self.session, self.editor)
                except Exception as exc:  # noqa: BLE001 -- a failed save must not end the shell.
                    self.console.print(f'Rewind failed: {exc}', style=theme.color(theme.WARNING), markup=False)
                else:
                    self.status.restore_text_age(self.session.messages, keep_live=False)
                    self.console.print(notice, markup=False)

    async def _read_loop(self) -> SessionEndReason:
        while True:
            self._retain_images()
            self.show_model()
            self.status.workspace = self.session.workspace
            self._show_status_segments()
            reason = await self._resume_pending() if self._has_resumable_pending() else await self._read_once()
            if reason is not None:
                return reason

    async def _read_once(self) -> SessionEndReason | None:
        batch = self._batch_after_interrupt
        self._batch_after_interrupt = False
        try:
            text = await self._next_input()
        except PromptRewind:
            await self._rewind()
            return None
        except PromptWakeup:
            return await self._automated_turn()
        except KeyboardInterrupt:
            return self._input_interrupted()
        except EOFError:
            return 'eof'
        return await self._handle_submission(text, batch=batch)

    def _has_resumable_pending(self) -> bool:
        return self.session.pending_deferred is not None and (
            self.session.model is not None or self.agent.model is not None
        )

    async def _resume_pending(self) -> SessionEndReason | None:
        """Re-ask pending approvals or questions left by a resumed session and continue its turn."""
        with self._handling_input():
            async with self.forks.busy():
                exiting = await self._turn(None)
        if self.session.pending_deferred is not None:
            await self.session.dismiss_pending_deferred()
        return 'exit' if exiting else None

    def _enter_continues(self) -> bool:
        """Whether empty Enter can run what waits: only an editor reads it, and a failure hold yields to peers alone."""
        return self.editor is not None and (not self._wakes_held or bool(self.session.peer_input.pending))

    def _continue_held_wakes(self) -> bool:
        if not (self._wakes_held_by_interrupt and self._waiting_wake_summary() and self._enter_continues()):
            return False
        self._interrupted_conversation = None
        if self._held_wake == self.session.summary.id or self.session.peer_input.pending:
            self._held_wake = None
            self._wake_requested = True
            self._peer_wake_requested = bool(self.session.peer_input.pending)
        return True

    def _waiting_wake_summary(self) -> str:
        cid = self.session.summary.id
        parts: list[str] = []
        if self._held_wake == cid:
            parts.append('automated wake-up')
        if self.tasks.waiting(cid):
            parts.append('background task results')
        if self.shell_jobs.waiting(cid):
            parts.append('background shell output')
        if self.session.peer_input.pending:
            parts.append('peer message')
        return ', '.join(parts)

    def _show_held_wakes(self) -> None:
        if not (summary := self._waiting_wake_summary()):
            return
        resume = 'Enter continues.' if self._enter_continues() else 'Send a prompt to continue.'
        message = f'Waiting while paused: {summary}. {resume}'
        if self.editor is not None:
            self.editor.notice = message
            self.editor.paint()
        elif message != self._held_notice:
            self._held_notice = message
            _report_muted(message, self.console)

    def _hold_wakes_after_interrupt(self) -> None:
        self._interrupted_conversation = self.session.summary.id
        self._held_notice = ''
        if running := self._background_work():
            hint = f' {self._stop_key()} stops all of it.' if self.editor is not None else ''
            _report_muted(f'Still running in background: {_name_work(running)}.{hint}', self.console)
        self._show_held_wakes()

    async def _automated_turn(self) -> SessionEndReason | None:
        """Run an automated turn for a waiting task report, shell job, or plugin wake-up; `'exit'` ends the session."""
        wake_requested = self._wake_requested
        self._wake_requested = False
        peer_wake_requested = self._peer_wake_requested
        self._peer_wake_requested = False
        if self._wakes_held_by_interrupt:
            if wake_requested and not peer_wake_requested:
                self._held_wake = self.session.summary.id
            self._show_held_wakes()
            return None
        # A new peer message is new input, which may not fail the same way; its sender was told it started.
        if self._wakes_held and not peer_wake_requested:
            return None
        if not (
            wake_requested
            or self.tasks.waiting(self.session.summary.id)
            or self.shell_jobs.waiting(self.session.summary.id)
        ):
            return None
        await self._save_shell_parts()
        with self._handling_input():
            async with self.forks.busy():
                if await self._turn(None):
                    return 'exit'
        return None

    def _input_interrupted(self) -> SessionEndReason | None:
        """Ctrl+C at the prompt: `'exit'` on a second press in time, else clear the input and say how to exit."""
        if self.interrupts.press():
            return 'exit'
        self.console.print(
            'Input cleared. Press Ctrl+C again within 2 seconds to exit.', style=theme.color(theme.MUTED)
        )
        return None

    async def _handle_submission(self, text: str, *, batch: bool = False) -> SessionEndReason | None:
        """Echo and run a line submitted at the prompt, skipping an empty one; `'exit'` ends the session."""
        self.images.notice = ''
        if not text:
            return None
        # A line-mode prompt shows the line as it was typed; other input is echoed like the editor's.
        if self.prompt is None:
            print_prompt(self.console, text)
        else:
            self.console.print()
        with self._handling_input():
            if await self._dispatch_input(text, batch=batch):
                return 'exit'
        return None

    async def _dispatch_input(self, text: str, *, batch: bool = False) -> bool:
        await self._save_shell_parts()
        if (command := shell_command(text)) is not None:
            if self._runs_beside(command):
                async with self.forks.busy():
                    await self._bang_line(command)
            else:
                async with self.forks.busy(), self._released():
                    self._finished(command, self.session.summary.id, await self._shell_line(command))
            await self._save_shell_parts()
            return self.interrupts.exit_requested
        if is_command_input(text):
            return await self._command(text)
        return await self._prompt(text, batch=batch)

    def shell_workspace_label(self) -> tuple[str, bool | None]:
        """`(workspace_name, is_local)` for the composer's shell-mode hint, matching `_shell_line`'s routing.

        `is_local` is `None` when `_shell_line` would refuse the line.
        """
        run_level = (*self.plugins, *self.loader.run_capabilities())
        configured = (*(agent_capabilities(self.session.agent) or ()), *run_level)
        if (ref := unavailable_workspace(configured, self.session.messages)) is not None:
            return f'the {ref.provider!r} workspace', None
        folder = folder_pax_picked(Path(self.session.workspace), agent_folder=self.session.agent_folder)
        if name := shell_line_workspace_name(
            configured,
            self.session.messages,
            folder=folder,
            attaches=self.session.agent_folder is None,
            run_level=run_level,
            linked=self.session.linked_root(folder),
        ):
            return name, False
        workspace = Path(self.session.workspace)
        return workspace.name or str(workspace), True

    def runs_unwrapped(self) -> bool:
        """Whether the conversation's next run works straight in this machine's folder, with no sandbox around it.

        Read on every footer paint, so it skips `run_plugins`: what it adds besides the supplied capabilities,
        such as speculation's code mode, supplies no workspace.
        """
        run_level = (*self.plugins, *self.loader.run_capabilities())
        supplied = (*(agent_capabilities(self.session.agent) or ()), *run_level)
        folder = folder_pax_picked(Path(self.session.workspace), agent_folder=self.session.agent_folder)
        return runs_unwrapped(
            supplied,
            self.session.messages,
            folder=folder,
            attaches=self.session.agent_folder is None,
            run_level=run_level,
            linked=self.session.linked_root(folder),
        )

    def _runs_beside(self, command: str | None) -> bool:
        """Whether `command` runs beside the live composer: a `!` line, not a `!!` one that takes the terminal."""
        return command is not None and not command.startswith('!') and self.editor is not None and self.bang_lines.open

    def _stop_line(self, text: str) -> str | None:
        """Stop the `!` line `text` names as `/tasks stop ID`, returning the notice; `None` if it names none."""
        words = text.split()
        if len(words) != 3 or words[:2] != ['/tasks', 'stop'] or (line := self.bang_lines.find(words[2])) is None:
            return None
        line.cancel()
        return f'Stopping `! {one_line(line.command)}` [{line.id}].'

    def _finished(self, command: str, conversation_id: str, parts: list[ModelRequestPart] | None) -> None:
        if parts:
            self._shell_parts.append(_FinishedLine(command, conversation_id, parts))

    def _start_line(self, command: str, *, foreground: bool) -> BangLine:
        conversation_id = self.session.summary.id

        async def execute(line: BangLine) -> None:
            self._finished(command, conversation_id, await self._shell_line(command, line=line))

        return self.bang_lines.start(command, execute, echo=foreground)

    async def _bang_line(self, command: str) -> None:
        """Run `command` beside the composer until it ends, Esc stops it, or Ctrl+B moves it to the background."""
        line = self._start_line(command, foreground=True)
        if not await self.interrupts.run(line.settled()):
            line.cancel()
            await line.done.wait()

    async def _save_shell_parts(self) -> None:
        """Save finished `!` lines' parts for the next prompt, between runs.

        The read loop does, and so do the `/resume` browser and `/fork` before they switch, as a line can end while they are open.
        """
        if not self._shell_parts or self.session.running:
            return
        finished, self._shell_parts = self._shell_parts, []
        current = self.session.summary.id
        for line in finished:
            if line.conversation_id != current:
                # Its conversation was cleared or switched away while it ran: its output stays out of this one.
                _report_muted(
                    f'Not saved: `! {one_line(line.command)}` ended after you left its conversation.', self.console
                )
        if parts := [part for line in finished if line.conversation_id == current for part in line.parts]:
            try:
                await self.session.commit_messages([*self.session.messages, ModelRequest(parts=parts)])
            except BaseException:
                # Kept for the next save, as a write that failed or was cancelled saved nothing.
                self._shell_parts = [
                    *(line for line in finished if line.conversation_id == current),
                    *self._shell_parts,
                ]
                raise

    async def _shell_line(self, command: str, *, line: BangLine | None = None) -> list[ModelRequestPart] | None:
        """Run a `!` line where the conversation's runs work, its sandbox, wrapper or this machine; return what to save."""
        session = self.session
        # What a run's workspace is chosen from: the agent's own capabilities, then the next run's.
        run_level = self.run_plugins()
        configured = [*(agent_capabilities(session.agent) or ()), *run_level]
        try:
            await attach_conversation_workspace(configured, session.messages)
            with session.shell_line_scope():
                place = shell_line_workspace(configured, session.messages)
            if (ref := unavailable_workspace(configured, session.messages)) is not None:
                raise UserError(
                    f"This conversation's commands run in its {ref.provider!r} workspace, which isn't available here. "
                    'Nothing ran.'
                )
            if place is None:
                place = await to_thread.run_sync(
                    partial(
                        wrapped_shell_line_workspace,
                        configured,
                        folder_pax_picked(Path(session.workspace), agent_folder=session.agent_folder),
                        session.workspace,
                        session.messages,
                        attaches=session.agent_folder is None,
                        run_level=run_level,
                    )
                )
            if place is None and (supplier := unreachable_workspace(configured, session.messages)) is not None:
                # Off this machine, such as an `SSHWorkspace`: Pax asks the agent for it, as the next run would.
                place = await session.agent_shell_line_workspace(run_level, supplier)
        except Exception as exc:  # noqa: BLE001 -- a refused line, or a sandbox that cannot be opened, as when deleted, must not end the shell.
            message = terminal_plain_text(error_message(exc))
            self.console.print(message, style=theme.color(theme.ERROR), markup=False)
            return None
        if line is not None:
            line.activity = ''
        if place is not None:
            return await run_workspace_command(
                command, place=place, console=self.console, interrupts=self.interrupts, line=line
            )
        return await run_shell_command(
            command,
            console=self.console,
            interrupts=self.interrupts,
            cwd=Path(session.workspace),
            line=line,
            released=self._line_terminal,
        )

    def _plain_followups(self) -> tuple[QueuedPrompt, ...]:
        return self.editor.plain_followups() if self.editor is not None else self._inbox.plain_followups()

    def _pop_followup(self, entry: QueuedPrompt, *, expected_text: str) -> bool:
        if self.editor is not None:
            return self.editor.pop_followup(entry, expected_text=expected_text)
        if not self._inbox.pop_followup(entry, expected_text=expected_text):
            return False
        self.live_session.changed()
        return True

    async def _has_prompt_override(self, text: str) -> bool:
        """Whether `text` carries a one-turn `$MODEL`/`+EFFORT` override or an invalid override token."""
        if '$' not in text and '+' not in text:
            return False
        session_model = self.session.model or _model_label(self.agent)
        try:
            override = await parse_prompt_overrides(
                text,
                session_model=session_model,
                expand_model=self.session.expand_model,
                resolve_model=self.session.resolve_model,
                settings_model=self.context.settings_model,
                known_models=lambda: (*self.context.models(), *self.context.plugin_models()),
                saved_settings=self.context.store.model_settings,
            )
        except Exception:  # noqa: BLE001 -- invalid overrides run alone so their error reports on their own turn.
            return True
        return override.active

    async def _fire_batched_turn_start(
        self, extra_start: TurnStart, resolved_text: str, next_images: Sequence[BinaryContent]
    ) -> bool:
        """Run `TurnStart` and post-hook checks for one candidate batched follow-up."""
        try:
            await self.loader.fire(extra_start)
        except PluginError:
            return False
        if extra_start.cancelled or (not extra_start.text.strip() and not next_images):
            return False
        return not (extra_start.text != resolved_text and await self._has_prompt_override(extra_start.text))

    async def _accept_batched_followup(self, candidate: QueuedPrompt) -> tuple[str, Sequence[BinaryContent]] | None:
        """Run one queued follow-up through image resolution, `TurnStart`, override checks, and queue pop."""
        raw_text = candidate.text
        try:
            resolved_text, next_images = self.images.resolve(raw_text)
        except ValueError:
            return None
        if await self._has_prompt_override(resolved_text):
            return None
        extra_start = TurnStart(text=resolved_text, automated=False)
        if await self._fire_batched_turn_start(extra_start, resolved_text, next_images) and self._pop_followup(
            candidate, expected_text=raw_text
        ):
            return extra_start.text, next_images
        await self.loader.fire(TurnEnd(text=extra_start.text, outcome='cancelled'))
        return None

    async def _take_batched_followups(self) -> tuple[tuple[str, Sequence[BinaryContent]], ...]:
        """Drain consecutive plain queued follow-ups after an interrupt, stopping at hooks, overrides, or edits."""
        extra: list[tuple[str, Sequence[BinaryContent]]] = []
        while candidates := self._plain_followups():
            candidate = candidates[0]
            raw_text = candidate.text
            accepted = await self._accept_batched_followup(candidate)
            if accepted is None:
                break
            print_prompt(self.console, raw_text)
            extra.append(accepted)
            self._unsaved_prompts.append(accepted)
        return tuple(extra)

    async def _prompt(self, text: str, *, batch: bool = False) -> bool:
        if self.session.model is None and self.agent.model is None:
            self.images.retry_text = text
            self.console.print('Choose a model first: /set model <Tab>', style=theme.color(theme.WARNING))
            return False
        try:
            # Before waiting for the terminal: once the prompt left the queue, only this holds its images.
            resolved_text, images = self.images.resolve(text)
        except ValueError as exc:
            self.console.print(str(exc), style=theme.color(theme.ERROR), markup=False)
            return False
        self._interrupted_conversation = None
        self._held_wake = None
        try:
            async with self.forks.busy():
                return await self._turn(resolved_text, images, batch=batch and self.prompt is None)
        finally:
            if self.editor is not None:
                await self.editor.output.drain()

    async def _command(self, text: str) -> bool:
        if await self._refused(text):
            return False
        self.submitted = submitted = list[str]()
        ended: list[CommandEnd] = []
        try:
            if self.editor is not None and self.commands.runs_live(text):
                completed = await self._live_command(text, self.editor, ended)
                exiting = self.interrupts.exit_requested
            else:
                async with self.forks.busy(), self._released():
                    completed = await self.interrupts.run(self._execute(text, ended))
                exiting = (
                    text == '/exit'
                    or self.interrupts.exit_requested
                    or self.reload_requested
                    or self.updates.restart_required
                )
        finally:
            self.submitted = None
        # Plugins hear of the command once Esc no longer reaches it, so a slow handler cannot cancel it.
        for event in ended:
            await self.loader.fire(event)
        # A cancelled command's prompts are cancelled with it.
        while completed and submitted and not exiting:
            exiting = await self._prompt(submitted.pop(0))
        return exiting

    async def _execute(self, text: str, ended: list[CommandEnd]) -> None:
        """Run a command, adding its `CommandEnd` to `ended` unless it is cancelled first."""
        with self._without_terminal(text), self.session.shell_line_scope():
            ended.append(await _execute_command(self.commands, text, console=self.console))

    def _without_terminal(self, text: str) -> AbstractContextManager[None]:
        """Fail the terminal menus and prompts command `text` opens while Pax has no terminal for them.

        That is when no terminal shows this session and stdin is not one either, as under `pax --web`
        started from a script: a menu would read EOF and close as cancelled. What can ask through a
        remote UI's dialogs asks there instead.
        """
        stdin = sys.stdin
        if self.terminal is not None or (stdin is not None and not stdin.closed and stdin.isatty()):
            return nullcontext()
        return without_terminal(text, instead=self._page_menu(text), dialogs=self.process.live.dialogs)

    def _page_menu(self, text: str) -> str | None:
        """`/NAME` when `text` gives arguments to a command whose bare form opens its menu in the page."""
        name, *args = text.split()
        command = self.commands.get(name[1:])
        return name if args and command is not None and command.menu is not None else None

    async def _live_command(self, text: str, editor: LivePrompt, ended: list[CommandEnd]) -> bool:
        """Run a slow `live` command such as `/compact` with the spinner up and its cancel keys working.

        Suspending the editor instead would freeze its last frame, an idle prompt and a `ready`
        footer, for as long as the command runs, and echo keys raw into the terminal.

        Returns whether the command completed: `False` when the user cancelled it.
        """
        async with self.forks.busy():
            self.status.activity = 'working'
            try:
                completed = await self.interrupts.run(self._execute(text, ended))
            finally:
                self.status.activity = 'ready'
                await editor.output.drain()
        if not completed:
            self.console.print('Command cancelled.', style=theme.color(theme.MUTED))
            self.console.print()
        return completed

    def _report_interrupted(self) -> None:
        _report_unknown_outcomes(self.session, self.console)
        queued = () if self.interrupts.exit_requested else self._plain_followups()
        if queued:
            noun = 'message' if len(queued) == 1 else 'messages'
            _report_muted(f'Interrupted. Sending {len(queued)} queued {noun}...', self.console)
        else:
            _report_muted('Interrupted. Type what to do instead.', self.console)

    async def _run_interruptible_turn(self, run_turn: Callable[[], Awaitable[None]], *, batch: bool) -> bool:
        editor = self.editor
        if batch and editor is not None:
            editor.guard_queued_escape(count=1 + len(self._plain_followups()))
        try:
            return await self.interrupts.run(run_turn(), owner=self)
        finally:
            # The terminal shares its editor across sessions: leave a guard another one set alone.
            if editor is not None and self.editor is editor:
                editor.clear_escape_guard()

    @asynccontextmanager
    async def _cleanup_when_stopped(
        self, previous_tasks: set[tuple[str, int]], cleaned: list[bool]
    ) -> AsyncGenerator[None]:
        """Clean up a turn the user stopped inside its run, so the rule, status and a repeat Esc say it is stopping.

        Appends to `cleaned` once done; a run cancelled before it began is cleaned up by the caller.
        """
        try:
            yield
        except get_cancelled_exc_class():
            if self.interrupts.stopped_by_user:
                with CancelScope(shield=True):
                    await self._cleanup_interrupted_turn(previous_tasks)
                cleaned.append(True)
            raise

    async def _cleanup_interrupted_turn(self, previous_tasks: set[tuple[str, int]]) -> None:
        if self._unsaved_prompts:
            self.interrupts.set_stage('saving turn')
            await self.session.save_cancelled_prompts(self._unsaved_prompts)
            self._unsaved_prompts.clear()
        # An interrupt is the final answer to a waiting approval or question; closing the session is not.
        await self.session.settle_pending_checkpoint()
        stopping = [
            record.id
            for record in self.tasks.records()
            if (record.id, record.generation) not in previous_tasks
            and not record.background
            and record.outcome == 'cancelled'
        ]
        if stopping:
            self.interrupts.set_stage('stopping tasks')
        async with create_task_group() as cancels:
            for task_id in stopping:
                cancels.start_soon(self.tasks.router.cancel, task_id)

    def _interrupt_changed(self) -> None:
        if self.interrupts.interrupting:
            self.status.set_interrupting(self.interrupts.stage)
        elif self.status.interrupting is not None:
            self.status.set_interrupting(None)
        self.live_session.changed()
        if self.editor is not None:
            if not self.interrupts.interrupting and self.editor.notice.startswith(STILL_INTERRUPTING):
                self.editor.notice = ''
            try:
                self.editor.paint()
            except OSError as exc:
                # A closed terminal. Raising here would leave `Interrupts.run` before the cancelled turn is saved.
                if exc.errno != errno.EIO:
                    raise
                self.interrupts.terminal_gone.set()

    async def _turn(
        self,
        text: str | None,
        images: Sequence[BinaryContent] = (),
        *,
        batch: bool = False,
    ) -> bool:
        """Run a turn on `text` and its resolved `images`, or an automated one, as a task's report, on `None`."""
        # Any pending plugin wake-up is drained by this turn's capabilities; clear the flag so a queued
        # user prompt cannot leave a stale wake behind to trigger a second unsolicited automated turn.
        self._wake_requested = False
        self._peer_wake_requested = False
        automated = text is None
        start = TurnStart(text=text or '', automated=automated)
        ended: TurnEnd | None = None
        self._unsaved_prompts = [(text, images)] if text is not None else []

        previous_tasks = {(record.id, record.generation) for record in self.tasks.records()}
        cleaned: list[bool] = []

        async def run_turn() -> None:
            nonlocal ended
            async with self._cleanup_when_stopped(previous_tasks, cleaned):
                ended = await self.run_turn(start, images=images, batch=batch, automated=automated)

        started = time.monotonic()
        completed = await self._run_interruptible_turn(run_turn, batch=batch)
        hold = not completed and self.interrupts.last_hold
        if not completed and not cleaned:  # pragma: lax no cover -- a cancel before the run took its first step
            await self._cleanup_interrupted_turn(previous_tasks)
        self._unsaved_prompts.clear()
        self.sessions.namer.submit(self.session.summary.id, client=self.sessions.naming)
        if self.editor is not None:
            await self.editor.output.drain()
        if not completed:
            self._report_interrupted()
        elif ended is not None and ended.outcome == 'completed':
            _report_muted(f'Done in {format_duration(time.monotonic() - started)}', self.console)
        self._count_failure(ended)
        if not completed and (cancelled := self.forks.cancel_running()):
            self.console.print(
                f'Cancelled {cancelled} running fork(s) with the turn.',
                style=theme.color(theme.MUTED),
            )
            self.console.print()
        await self.interrupts.run(
            self.loader.fire(ended or TurnEnd(text=start.text, outcome='cancelled')),
            visible=False,
        )
        self._run_ended = self._run_began = False
        self._finish_interrupted(completed=completed, hold=hold)
        return self.interrupts.exit_requested

    def _clear_delivered_wakes(self) -> None:
        """Clear a wake-up requested after this turn started but before its run took the pending input.

        Called when the run starts: its capabilities have taken what was pending for its first request, so a
        wake requested before then would start an automated turn with nothing to send. A wake requested after
        it, even before the first response, still starts its own turn.
        """
        self._wake_requested = False
        self._peer_wake_requested = False

    def _finish_interrupted(self, *, completed: bool, hold: bool) -> None:
        """Batch the queued follow-ups of an interrupted turn, or else, with `hold`, hold wake-ups for the user."""
        interrupted = not completed and not self.interrupts.exit_requested
        self._batch_after_interrupt = interrupted and bool(self._runnable_queued())
        if interrupted and hold and not self._batch_after_interrupt:
            self._hold_wakes_after_interrupt()

    def _count_failure(self, ended: TurnEnd | None) -> None:
        """Hold wake-ups once turns keep failing, so a failure that will repeat doesn't start turn after turn."""
        if ended is None:
            return
        if ended.outcome == 'completed':
            self._failed_turns = 0
            self._wakes_held = False
            return
        if ended.outcome != 'failed':
            return
        self._failed_turns += 1
        if self._wakes_held:
            return
        if isinstance(ended.error, UserError) or self._failed_turns >= _FAILED_TURNS_BEFORE_HOLDING_WAKES:
            self._wakes_held = True
            _report_muted(_WAKES_HELD, self.console)

    def _update_unsaved_primary(self, text: str, images: Sequence[BinaryContent]) -> None:
        if self._unsaved_prompts:
            self._unsaved_prompts[0] = (text, images)

    async def run_turn(
        self,
        start: TurnStart,
        *,
        images: Sequence[BinaryContent] = (),
        batch: bool = False,
        headless: bool = False,
        automated: bool = False,
    ) -> TurnEnd:
        """Apply turn hooks and settings, then run with optional terminal rendering."""
        self.status.restore_text_age(self.session.messages, keep_live=False)
        self._run_ended = self._run_began = False
        self.turning = True
        self.live_session.changed()
        try:
            ended = await self._run_turn(start, images=images, batch=batch, headless=headless, automated=automated)
        finally:
            self.turning = False
            self.live_session.changed()
        # Messages a completed run left unread start the next turn; after a failed or interrupted run, those that came
        # while it could still read them wait (`send_message` wakes for those that came once it read no more).
        if ended.outcome == 'completed' and self.session.peer_input.pending and self.session.reads_peer_input:
            self.wake()
        return ended

    async def _run_turn(
        self,
        start: TurnStart,
        *,
        images: Sequence[BinaryContent],
        batch: bool,
        headless: bool,
        automated: bool,
    ) -> TurnEnd:
        try:
            await self.loader.fire(start)
        except PluginError as exc:
            message = terminal_plain_text(str(exc))
            self.console.print(message, style=theme.color(theme.ERROR), markup=False)
            self.console.print()
            return TurnEnd(text=start.text, outcome='failed', error=exc)
        except get_cancelled_exc_class():
            # Keep what the hooks that already ran made of the prompt, or nothing if one cancelled it.
            if start.cancelled:
                self._unsaved_prompts.clear()
            else:
                self._update_unsaved_primary(start.text, images)
            raise
        if start.cancelled:
            reason = start.cancel_reason or 'no reason given'
            self.console.print(
                f'Turn cancelled by a plugin: {terminal_plain_text(reason)}',
                style=theme.color(theme.WARNING),
                markup=False,
            )
            self.console.print()
            return TurnEnd(text=start.text, outcome='cancelled')
        self._update_unsaved_primary(start.text, images)
        await self.speculation.close_unused()
        self.session.plugins = self.run_plugins()
        session_model = self.session.model or _model_label(self.agent)
        prepared = await self._prepare_turn(start, session_model=session_model, images=images, automated=automated)
        if isinstance(prepared, TurnEnd):
            return prepared
        override_settings, override = prepared
        self._update_unsaved_primary(override.text, images)
        if headless:
            return await self._run_headless_turn(
                start,
                override,
                model=override.model,
                model_settings=override_settings,
                automated=automated,
                images=images,
            )
        # Drain follow-ups only after `TurnStart` and override checks leave a non-empty plain prompt.
        extra_prompts = (
            await self._take_batched_followups()
            if batch and not override.active and (override.text.strip() or images)
            else ()
        )
        self._unsaved_prompts.clear()
        return await self._run_interactive_turn(
            start,
            override,
            model=override.model,
            model_settings=override_settings,
            session_model=session_model,
            images=images,
            extra_prompts=extra_prompts,
            automated=automated,
        )

    async def _prepare_turn(
        self, start: TurnStart, *, session_model: str, images: Sequence[BinaryContent], automated: bool
    ) -> tuple[ModelSettings | None, PromptOverrides] | TurnEnd:
        """Parse one turn's override words; a `TurnEnd` is already reported as failed or cancelled.

        Returns the one-turn model and inline-effort settings for `Session.prompt(model=...,
        model_settings=...)`; the session keeps its own model's saved settings either way, so
        compaction and other between-turn work see them.
        """
        try:
            override = (
                PromptOverrides(text=start.text)
                if automated
                else await parse_prompt_overrides(
                    start.text,
                    session_model=session_model,
                    expand_model=self.session.expand_model,
                    resolve_model=self.session.resolve_model,
                    settings_model=self.context.settings_model,
                    known_models=lambda: (*self.context.models(), *self.context.plugin_models()),
                    saved_settings=self.context.store.model_settings,
                )
            )
        except InlineEffortError as exc:
            self._report_effort_error(exc, session_model)
            return TurnEnd(text=start.text, outcome='failed', error=exc)
        except PromptOverrideError as exc:
            self.console.print(terminal_plain_text(str(exc)), style=theme.color(theme.ERROR), markup=False)
            self.console.print()
            return TurnEnd(text=start.text, outcome='failed', error=exc)
        except Exception as exc:  # noqa: BLE001 -- the parser probes models outside the turn's own boundary.
            message = f'{type(exc).__name__}: {error_message(exc)}'
            self.console.print(terminal_plain_text(message), style=theme.color(theme.ERROR), markup=False)
            self.console.print()
            return TurnEnd(text=start.text, outcome='failed', error=exc)
        if override.needs_prompt and not images:
            error = PromptOverrideError('Add a prompt after `$MODEL`/`+EFFORT`.')
            self.console.print(str(error), style=theme.color(theme.ERROR), markup=False)
            self.console.print()
            return TurnEnd(text=start.text, outcome='failed', error=error)
        target_model = override.model or session_model
        # The session's own saved settings refresh every turn, override or not, so between-turn
        # work (compaction above all) sees them; invalid ones fail the turn before any request.
        try:
            self.session.model_settings = self.context.live_model_overrides(session_model)
            self.session.model_defaults = self.context.model_defaults(session_model)
        except ValidationError as exc:
            self._report_invalid_model_settings(session_model, exc)
            return TurnEnd(text=start.text, outcome='failed', error=exc)
        if override.active:
            return self._override_settings(start, override, target_model)
        return None, override

    def _override_settings(
        self, start: TurnStart, override: PromptOverrides, target_model: str
    ) -> tuple[ModelSettings | None, PromptOverrides] | TurnEnd:
        """Validate the override model's saved settings; the inline effort rides over them as `model_settings`.

        `Session.prompt` looks them up again per request. The session keeps its own model's, so an
        override turn leaves between-turn work untouched.
        """
        from pydantic_ai_pax.models.model_settings import (
            live_model_overrides,  # Loaded here, not at import time: model_settings is a first-use module.
            model_settings_from_json,
        )

        try:
            live_model_overrides(self.context.store, target_model)
        except ValidationError as exc:
            self._report_invalid_model_settings(target_model, exc)
            return TurnEnd(text=start.text, outcome='failed', error=exc)
        extra = override.extra_settings
        return (model_settings_from_json(extra).to_model_settings() if extra is not None else None), override

    def _announce_persistent_reasoning(self, model: str, override: PromptOverrides) -> None:
        """Say once per user, on their first turn with it on, that persistent reasoning is on and where to turn it off."""
        from pydantic_ai_pax.models.model_settings import PERSISTENT_REASONING_NOTICE, persistent_reasoning_on

        if self._persistent_reasoning_noticed or override.effort is not None or _agent_sets_reasoning(self.agent):
            return
        saved = {**self.context.account_settings(model), **self.context.store.model_settings(model)}
        if not persistent_reasoning_on(model=self.context.settings_model(model), saved=saved):
            return
        self._persistent_reasoning_noticed = True
        if self.context.store.first_notice('persistent-reasoning'):
            _report_muted(PERSISTENT_REASONING_NOTICE, self.console)

    def _report_effort_error(self, exc: InlineEffortError, session_model: str) -> None:
        """Report a refused inline effort: invalid saved settings get the friendly settings failure."""
        invalid = exc.__cause__ if isinstance(exc.__cause__, ValidationError) else None
        if invalid is not None:
            self._report_invalid_model_settings(exc.model or session_model, invalid)
        else:
            self.console.print(terminal_plain_text(str(exc)), style=theme.color(theme.ERROR), markup=False)
            self.console.print()

    def _report_invalid_model_settings(self, model: str, exc: ValidationError) -> None:
        self.console.print(
            terminal_plain_text(
                f'Invalid saved model settings for {model}. Fix or reset them with /model settings {model}.'
            ),
            style=theme.color(theme.ERROR),
            markup=False,
        )
        for error in exc.errors(include_input=False, include_url=False):
            location = '.'.join(str(part) for part in error['loc'])
            line = terminal_plain_text(f'{location}: {error["msg"]}')
            self.console.print(line, style=theme.color(theme.ERROR), markup=False)
        self.console.print()

    async def _run_headless_turn(
        self,
        start: TurnStart,
        override: PromptOverrides,
        *,
        model: str | None,
        model_settings: ModelSettings | None,
        automated: bool,
        images: Sequence[BinaryContent],
    ) -> TurnEnd:
        try:
            result = await self.session.prompt(
                None if automated else override.text, images=images, model=model, model_settings=model_settings
            )
        except Exception as exc:  # noqa: BLE001 -- report a failed headless turn to the CLI.
            return TurnEnd(text=start.text, outcome='failed', error=exc)
        return TurnEnd(text=start.text, outcome='completed', result=result)

    async def _run_interactive_turn(
        self,
        start: TurnStart,
        override: PromptOverrides,
        *,
        model: str | None,
        model_settings: ModelSettings | None,
        session_model: str,
        images: Sequence[BinaryContent],
        extra_prompts: Sequence[tuple[str, Sequence[BinaryContent]]],
        automated: bool,
    ) -> TurnEnd:
        if override.active:
            _report_muted(override.notice(session_model=session_model), self.console)
        self._announce_persistent_reasoning(override.model or session_model, override)
        if override.model is not None:
            self.status.model = override.model
            self.status.context_window = None
        # Menus open mid-turn only after this turn has captured its settings and plugins; session
        # changes they save apply once it ends, as does the teardown of plugins they unload, while
        # this model's saved settings reach its next request. A menu still open when it ends delays
        # the next prompt.
        turn_text = (
            '\n'.join((start.text, *(extra_text for extra_text, _ in extra_prompts))) if extra_prompts else start.text
        )
        ended = TurnEnd(text=turn_text, outcome='cancelled')
        plan_bound = has_plan_mode_guard((*self._existing_capabilities(), *self.session.plugins))
        try:
            with self.session_settings.turn(), self.speculation.turn(), self.plan_mode.turn(bound=plan_bound):
                send, receive = create_memory_object_stream[_MidTurnAction](math.inf)
                steering_send, steering_receive = create_memory_object_stream[str](math.inf)
                async with self.loader.turn(), create_task_group() as mid_turn:
                    mid_turn.start_soon(self._serve_mid_turn, receive)
                    self._mid_turn_commands = send
                    self._steering = steering_send
                    try:
                        ended = await _run_prompt(
                            self.session,
                            None if automated else override.text,
                            model=model,
                            model_settings=model_settings,
                            turn_text=turn_text,
                            images=images,
                            extra_prompts=extra_prompts,
                            console=self.console,
                            settings=self.context.settings,
                            status=self.status,
                            renderers=(*self.loader.renderers(), self.plan_mode.render),
                            screen=self.screen,
                            spinner=self.spinners.active,
                            steering=(steering_send, steering_receive),
                            run_ended=self._end_run,
                            run_started=self._begin_run,
                            tasks=self.tasks if self.session.delegations is not None else None,
                            background_tools=self.tasks,
                        )
                    finally:
                        self._end_run()
                        self._mid_turn_commands = None
                        self._steering = None
                        self._picker_pending = False
                        steering_send.close()
                        steering_receive.close()
                        send.close()
        finally:
            if override.model is not None:
                self.status.context_window = None
                self.show_model()
        if ended.outcome == 'completed' and override.model is None:
            self._measured_model = session_model
        await self._save_shell_parts()
        return ended


def _missing_sdk(model: str) -> str | None:
    """Import `model`'s provider SDK, as its profile lookup does; what to install when it is missing."""
    if provider_of(model) == claude_code.ACCOUNT:
        claude_code.add_sdk_path()
    try:
        infer_model_profile(model)
    except ImportError as exc:
        from pydantic_ai_pax.models.model_catalog import check_installed

        missing = str(exc)
        try:
            check_installed(model)
        except ValueError as checked:
            missing = str(checked)
        return missing
    return None


def _profile_window(model: str) -> int | None:
    """`model`'s window from its profile; none while its provider's SDK is missing, which a turn reports."""
    try:
        return infer_model_profile(model).get('context_window')
    except ImportError:
        return None


def _last_context_tokens(messages: Sequence[ModelMessage]) -> int | None:
    """The context a conversation's last response left, as a resumed one reads before its next turn.

    An empty conversation reads `0`; one without a response that reported usage stays unknown.
    """
    if not messages:
        return 0
    response = next((message for message in reversed(messages) if isinstance(message, ModelResponse)), None)
    return None if response is None else context_tokens(response) or None


def _report_unknown_outcomes(session: Session[DepsT, OutputT], console: Console) -> None:
    """Name the tools whose calls the stopped turn left running, which never run again, when there are any."""
    if session.unknown_outcome_calls:
        console.print(
            unknown_outcome_notice(session.unknown_outcome_calls), style=theme.color(theme.WARNING), markup=False
        )


def _agent_sets_reasoning(agent: AbstractAgent[DepsT, OutputT]) -> bool:
    """Whether a supplied agent's own settings may set the reasoning, which Pax's persistent reasoning default yields to."""
    if isinstance(agent, StockAgent) or not isinstance(agent, Agent):
        return False
    own = agent.model_settings
    return callable(own) or bool(
        own and own.keys() & {'thinking', 'openai_reasoning_effort', 'openai_reasoning_deadline'}
    )


def _name_work(work: Sequence[BackgroundWork], *, names: bool = True) -> str:
    """`2 background tasks (Explore 1a2b3c4d, worker 5e6f7a8b), 1 timer (check CI)`, or only the counts."""
    kinds: dict[tuple[str, str], list[str]] = {}
    for item in work:
        name = one_line(item.name)
        kinds.setdefault((item.kind, item.plural or f'{item.kind}s'), []).append(
            name if len(name) <= _WORK_NAME_CHARS else f'{name[: _WORK_NAME_CHARS - 3]}...'
        )
    return ', '.join(
        f'{len(found)} {kind if len(found) == 1 else plural}' + (f' ({", ".join(found)})' if names else '')
        for (kind, plural), found in kinds.items()
    )


def _report_muted(text: str, console: Console) -> None:
    console.print(text, style=theme.color(theme.MUTED), markup=False, highlight=False)
    console.print()


async def _execute_command(commands: Commands, text: str, *, console: Console) -> CommandEnd:
    """Run a command and show its result; the caller tells plugins, outside the scope that Esc cancels."""
    try:
        result = await commands.execute_async(text)
        # The echoed command already ends in a blank line; a menu closed without changes adds nothing.
        if is_silent(result):
            return CommandEnd(text=text)
        console.print(linkify_text(terminal_plain_text(result)), highlight=False)
        console.print()
    except Exception as exc:  # noqa: BLE001 -- command failures must not exit the interactive shell.
        console.print(
            terminal_plain_text(redact_echoed_header_value(str(exc))),
            style=theme.color(theme.ERROR),
            markup=False,
            highlight=False,
        )
        console.print()
        return CommandEnd(text=text, error=exc)
    return CommandEnd(text=text, output=result)


def _select_default(context: CommandContext, model: str) -> bool:
    """Select `model` unless a model was chosen for this session; whether it did."""
    if 'model' in context.settings.model_fields_set:
        return False
    context.set_setting(['model', model])
    return True


def _model_label(agent: AbstractAgent[DepsT, OutputT]) -> str:
    model = agent.model
    if isinstance(model, str):  # pragma: no cover -- concrete Agent resolves string models before chat.
        return model
    return model.model_name if model else 'agent default'


def _stream_renderer(
    console: Console,
    *,
    settings: Settings,
    renderers: Sequence[Renderer],
    smooth: bool = True,
    consume_background_handoff: Callable[[str], bool] | None = None,
    background_completion: BackgroundCompletionLookup | None = None,
) -> StreamRenderer:
    """The renderer for a turn's events, configured by the display settings."""
    renderer_cls = CompactStreamRenderer if settings.transcript == 'compact' else StreamRenderer
    return renderer_cls(
        console,
        stop_loading=lambda: None,
        show_thinking=settings.thinking,
        smooth_seconds=settings.smooth_seconds,
        show_tool_output=settings.tool_output,
        shell_lines=settings.shell_lines,
        grep_lines=settings.grep_lines,
        tool_arg_chars=settings.tool_arg_chars,
        tool_calls=settings.tool_calls,
        renderers=renderers,
        smooth=smooth,
        is_background_handoff=consume_background_handoff,
        background_completion=background_completion,
    )


async def _prompt_with_steering(
    session: Session[DepsT, OutputT],
    text: str | None,
    images: Sequence[BinaryContent],
    steering: tuple[MemoryObjectSendStream[str], MemoryObjectReceiveStream[str]],
    echo: Callable[[str], Awaitable[None]],
    ended: Callable[[], None],
    *,
    extra_prompts: Sequence[tuple[str, Sequence[BinaryContent]]] = (),
    model: str | None = None,
    model_settings: ModelSettings | None = None,
) -> AgentRunResult[OutputT]:
    """Own feedback alongside the prompt, draining accepted messages at normal EOF; `ended` hears the run end."""
    send, receive = steering

    async def consume() -> None:
        async with receive:
            async for message in receive:
                await echo(message)

    error: Exception | None = None
    result: AgentRunResult[OutputT] | None = None
    async with create_task_group() as feedback:
        feedback.start_soon(consume)
        try:
            result = await session.prompt(
                text, images=images, extra_prompts=extra_prompts, model=model, model_settings=model_settings
            )
        except Exception as exc:  # noqa: BLE001 -- preserve the prompt error outside the task group.
            error = exc
        finally:
            ended()
            send.close()
    if error is not None:
        raise error
    assert result is not None
    return result


def _run_events(
    observe: Callable[[AgentStreamEvent], Awaitable[None]], tasks: Tasks | None
) -> Callable[[AgentStreamEvent], Awaitable[None]]:
    """The main run's stream handler. With the tasks' feed, a task's question shows once, from that feed.

    The run streams only the questions asked while it is open to them; the feed gets every one.
    """
    if tasks is None:
        return observe

    async def observe_run(event: AgentStreamEvent) -> None:
        if not isinstance(event, TaskQuestionAskedEvent):
            await observe(event)

    return observe_run


@contextmanager
def _bind_status_usage(session: Session[DepsT, OutputT], status: Status) -> Generator[None]:
    """Wire live context-usage, window, and cost callbacks onto `session` for one prompt run."""

    def context_usage(tokens: int) -> None:
        status.context_tokens = tokens
        status.context_estimated = False

    def context_window(window: int) -> None:
        # The `compaction` gauge, when loaded, already measured this request, honouring its override.
        if status.context_window is None:
            status.context_window = window

    active_messages: Sequence[ModelMessage] = session.messages

    def usage(messages: Sequence[ModelMessage]) -> None:
        nonlocal active_messages
        active_messages = messages
        _refresh_status_cost(status, messages, session)

    previous_usage_changed = session.on_usage_changed
    session.on_context_usage = context_usage
    session.on_usage = usage
    session.on_usage_changed = lambda: usage(active_messages)
    session.on_context_window = context_window
    try:
        yield
    finally:
        usage(session.messages)
        session.on_context_usage = None
        session.on_usage = None
        session.on_usage_changed = previous_usage_changed
        session.on_context_window = None


def _kept_refusal(session: Session[DepsT, OutputT], skip: SkipModelRequest) -> bool:
    """Whether the session's history ends with `skip`'s response, as it does once a late refusal failed the turn."""
    last = session.messages[-1] if session.messages else None
    return isinstance(last, ModelResponse) and last.parts == skip.response.parts


async def _run_prompt(
    session: Session[DepsT, OutputT],
    text: str | None,
    *,
    model: str | None = None,
    model_settings: ModelSettings | None = None,
    console: Console,
    settings: Settings,
    status: Status,
    renderers: Sequence[Renderer],
    screen: Screen,
    spinner: Callable[[], Spinner],
    steering: tuple[MemoryObjectSendStream[str], MemoryObjectReceiveStream[str]],
    run_ended: Callable[[], None],
    run_started: Callable[[], None],
    images: Sequence[BinaryContent] = (),
    extra_prompts: Sequence[tuple[str, Sequence[BinaryContent]]] = (),
    tasks: Tasks | None = None,
    background_tools: Tasks,
    turn_text: str | None = None,
) -> TurnEnd:
    """Run one interactive prompt; `run_started` is called when its run starts, before its first request."""
    # Without the tasks' feed, a task-control run of a custom agent still shows its tasks' questions.
    renderer = _stream_renderer(
        console,
        settings=settings,
        renderers=[*renderers, tasks.row if tasks is not None else question_row],
        consume_background_handoff=background_tools.consume_background_handoff,
        background_completion=background_tools.consume_completion_info,
    )
    status.streamed_chars = 0
    status.output_tokens = None
    status.activity = 'waiting'

    render_lock = Lock()

    async def observe(event: AgentStreamEvent) -> None:
        async with render_lock:
            background_tools.note_tool_call(event)
            status.observe(event)
            await renderer.on_stream_event(event)

    async def echo_steering(text: str) -> None:
        async with render_lock:
            await renderer.echo_prompt(text)

    async def render_task_output(renderable: RenderableType) -> None:
        async with render_lock:
            await renderer.print_renderable(renderable)

    if tasks is not None:
        tasks.sink = observe
        tasks.render_sink = render_task_output

    session.on_stream_event = _run_events(observe, tasks)
    session.on_run_start = run_started
    # A session the terminal does not show yet prints nowhere: no footer of its own may draw over the editor later.
    status_line = StatusLine(console, status, enabled=screen.editor is None and console.is_terminal, spinner=spinner)

    @asynccontextmanager
    async def take_screen() -> AsyncGenerator[None]:
        async with render_lock:
            await renderer.pause()
        async with status_line.paused():
            yield

    with _bind_status_usage(session, status):
        try:
            with screen.bound(take_screen):
                async with status_line:
                    result = await _prompt_with_steering(
                        session,
                        text,
                        images,
                        steering,
                        echo_steering,
                        run_ended,
                        extra_prompts=extra_prompts,
                        model=model,
                        model_settings=model_settings,
                    )
                    await renderer.finish()
            status.output_tokens = result.usage.output_tokens
            for message in reversed(result.all_messages()):  # pragma: no branch -- successful runs contain a response.
                if isinstance(message, ModelResponse):
                    status.context_tokens = context_tokens(message) or None
                    status.context_estimated = False
                    break
            if not renderer.rendered_text or not isinstance(result.output, str):
                output = str(result.output)
                console.print(terminal_plain_text(output), markup=False)
                console.print()
            return TurnEnd(
                text=turn_text if turn_text is not None else (text or ''), outcome='completed', result=result
            )
        except asyncio.CancelledError:
            await renderer.abort()
            raise
        except Exception as exc:  # noqa: BLE001 -- interactive boundary reports plugin/provider failures.
            await renderer.finish()
            if isinstance(exc, SkipModelRequest) and _kept_refusal(session, exc):
                # Raised once the response streamed, as a parallel `InputGuardrail`'s late refusal is: the answer shown
                # above is not kept, and the history ends with the refusal (`Session._with_skip_response`).
                console.print(
                    f'Refused: {terminal_text(exc.response.text or "no reason given")}',
                    style=theme.color(theme.ERROR),
                    markup=False,
                )
                console.print(
                    'The streamed response above was discarded; the conversation keeps this refusal instead.',
                    style=theme.color(theme.MUTED),
                )
                console.print()
                return TurnEnd(text=turn_text if turn_text is not None else (text or ''), outcome='failed', error=exc)
            message = terminal_plain_text(error_message(exc))
            console.print(f'{type(exc).__name__}: {message}', style=theme.color(theme.ERROR), markup=False)
            console.print(
                'Turn failed. Retained history may include partial progress. External tool side effects may already have occurred.',
                style=theme.color(theme.MUTED),
            )
            _report_unknown_outcomes(session, console)
            console.print()
            return TurnEnd(text=turn_text if turn_text is not None else (text or ''), outcome='failed', error=exc)
        finally:
            session.on_stream_event = None
            session.on_run_start = None
            if tasks is not None:
                tasks.sink = None
                tasks.render_sink = None
            background_tools.clear_turn_tracking()
            # A cancelled turn is still stopping here: the interrupt resets `activity` once it has.
            if status.interrupting is None:
                status.activity = 'ready'
            await renderer.finish()
