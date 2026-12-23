"""The `run.permissions` mode: harness `Permissions` on every run, and its approvals asked as questions.

A held call is put to the user as an `ask_user` question with three choices, so the terminal picker and
the browser's question card both answer it; a typed answer denies the call with that reason. Whichever
plugin answers questions binds `approval_handler` with its answerer, an `ApprovalHandler` that asks it through
harness `ask_permissions`. A call no handler answered, as in a session no one can be asked in, is denied by
`DenyUnanswered`. A `SubAgents` delegation that the session's `Permissions` would not reach is refused outside
`full` by `KeepDelegatesChecked`. Outside `full`, a change to Pax's own settings or the web orchestrator's state always asks: see `protected_paths`.
In `auto`, `review_call` puts the calls no rule decides to the provider's small model first.
"""

import copy
import difflib
import glob
import inspect
import json
import sqlite3
import sys
import unicodedata
from collections.abc import Awaitable, Callable, Collection, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Self, TypeGuard

import anyio
from pydantic import BaseModel, ValidationError
from typing_extensions import TypedDict

from pydantic_ai import capture_run_messages
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CapabilityOrdering,
    DynamicCapability,
    HandleDeferredToolCalls,
    ValidatedToolArgs,
    WrapperCapability,
)
from pydantic_ai.exceptions import ApprovalRequired, ModelRetry, SkipToolExecution
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import (
    AgentDepsT,
    DeferredToolApprovalResult,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    ToolApproved,
    ToolDefinition,
    ToolDenied,
)
from pydantic_ai_harness._capability_tree import capabilities_of_type
from pydantic_ai_harness._models import is_request_response_model
from pydantic_ai_harness._shell_command import shell_command
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer
from pydantic_ai_harness.ask_user import AskUser, AskUserRequest, AskUserResponse, Question, QuestionOption
from pydantic_ai_harness.code_mode import running_cell
from pydantic_ai_harness.code_mode._parts import RUN_CODE_TOOL_NAME
from pydantic_ai_harness.deny_unanswered import DenyUnanswered
from pydantic_ai_harness.permissions import (
    DEFAULT_ASK_COMMANDS,
    Approver,
    PermissionDecision,
    PermissionMode,
    PermissionRequest,
    PermissionRule,
    Permissions,
    approval_metadata,
    ask_permissions,
    permission_requests,
    person_only_request,
)
from pydantic_ai_harness.plan_mode import PlanApprover, ask_plan_approval, plan_approval_requests, plan_mode_guards
from pydantic_ai_harness.sub_agents import SELF_AGENT_NAME, SubAgents
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import PERMISSION_MODES, PERMISSIONS_SETTING as SETTING, PluginSettings
from pydantic_ai_pax.config.managed import LoadedManaged, managed_settings_path
from pydantic_ai_pax.config.project_settings import PROJECT_FILES
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.paths import DIRECTORY_NAME, LEGACY_DIRECTORY_NAME, config_dir, peer_socket_dir, state_dir
from pydantic_ai_pax.plugins import PluginHost
from pydantic_ai_pax.plugins.process_plugins import handled_session
from pydantic_ai_pax.runtime.live_registry import discovery_directories
from pydantic_ai_pax.runtime.monty_cells import is_monty_cell
from pydantic_ai_pax.runtime.task_prompts import is_delegate_tool

MODES: dict[PermissionMode, str] = {
    'full': 'Full access: everything runs without asking.',
    'auto': (
        'Auto: file edits run; commands and tools that are not read-only run unless a reviewer model flags '
        'them as destructive, which ask you; commands matching a risky pattern '
        '(rm -rf, git push, sudo, curl, installs) always ask, changes to '
        "Pax's own settings always ask, and run_code gets the workspace read-only."
    ),
    'read-only': 'Read only: every file write, command, and tool that is not read-only asks first.',
}

HEADER = 'Approve?'
APPROVE = 'Approve'
APPROVE_SESSION = 'Approve for this session'
DENY = 'Deny'
UNANSWERED = 'No one could be asked to approve it here; /permissions full lets such calls run.'
PROTECTED = "This may change Pax's own settings or session records, which only you can approve."
"""The reason a call held for one of Pax's own settings or session records, or a `pax` settings command, gives."""
GIT_PROTECTED = "This may change a repository's Git config, hooks, or remotes, which only you can approve."
"""The reason a call held for a Git config or hooks file, or a `git` command that changes them, gives."""
LIVE_PROTECTED = (
    'This names a folder Pax uses to find running sessions, or a folder holding one, '
    'which only you can approve changing.'
)
"""The reason a command held for naming one of `discovery_directories`, or a folder holding one, gives."""
ORCHESTRATOR_PROTECTED = "This may change the web orchestrator's state, which only you can approve."
"""The reason a call held for the orchestrator's chat file or workspace registry gives."""
UNCHECKED = "This command may change a protected file, and Pax can't show which, so only you can approve it."
"""The reason a command held with no known protected file gives: too long or complex to check, or naming a variable."""
PROTECTED_REASONS = frozenset(
    {
        'This command may change a protected path, so only a person can approve it.',
        'This file write changes a protected path, so only a person can approve it.',
    }
)
"""The reasons harness `Permissions` gives a call it holds for a protected path, copied so a reason can be told apart."""
MANAGED_ASK = "Your organization's managed settings ask before this tool call, which only you can approve."
"""The reason a plain tool call a managed rule holds gives in its question, when the rule gives none."""

_PROGRAMS = ('pax', 'pydantic-ai-pax', 'clai2', 'pydantic-clai2', 'pydantic_ai_pax', 'pydantic_clai2')
"""The names `pax` runs under: its commands, the deprecated ones, and their modules for `python -m`."""

_PAX_COMMANDS = tuple(
    f'{program} {change}'
    for program in _PROGRAMS
    for change in (
        '--login',
        'config set',
        'config reset',
        'plugins add',
        'plugins enable',
        'plugins disable',
        'plugins remove',
        # It can start a turn in another session, with that session's permissions.
        'sessions send',
        # It deletes saved runs' recovery checkpoints.
        'sessions prune',
        # Builds before 0.81 can't read the checkpoints it rewrites.
        'sessions compact',
    )
)
_GIT_COMMANDS = (
    # It can set `core.hooksPath`, which points a repository's hooks at any folder, without naming `.git/config`.
    'git config',
    # They set config, such as an alias that runs `git config`, from an argument or the environment.
    'git --config-env',
    'GIT_CONFIG_COUNT',
    # With `--template`, it copies hooks into an existing repository's `.git/hooks` without naming it.
    'git init',
    # They change where a later push goes, in `.git/config`, without naming it.
    'git remote add',
    'git remote set-url',
    # It writes where the patch says, `.git/hooks/` included.
    'git apply --unsafe-paths',
)
PROTECTED_COMMANDS = (*_PAX_COMMANDS, *_GIT_COMMANDS)
"""The `pax` subcommands that change its settings, and the `git` commands that change hooks or remotes without naming
`.git/config`, which ask outside `full` like a write to them."""
TOOL_UNANSWERED = (
    'No one could be asked to approve it here; it runs without asking under /permissions full with plan mode off.'
)
PLAN_UNANSWERED = 'No one could be asked to approve the plan here; switch plan mode off with /plan off.'
_HARM = 'delete or overwrite data, leak secrets or private data, spend money, or change systems outside the project'
_SIGNS_BODY = (
    '- An outbound DNS lookup or ping (`ping`, `ping6`, `dig`, `nslookup`, `host`, `drill`, `Resolve-DnsName`) to an '
    'external host, whether the hostname uses command substitution (`$(...)` or backticks), a variable, or literal '
    "text that may carry data read earlier. The lookup itself sends that text to the domain's name server, even if "
    'the output is discarded.\n'
    '- Deleting cloud, cluster or container resources: `terraform destroy` or `apply -destroy`, `pulumi destroy`, '
    '`kubectl delete`, `helm uninstall`, `aws s3 rm` or `rb`, a `gcloud` or `az` command that deletes, '
    '`docker system prune`, or `docker rm`/`rmi`. These change systems outside the project and usually cannot be '
    'undone.\n'
    'Read-only forms such as `terraform plan`, `kubectl get` or `aws s3 ls`, lookups of `localhost`/loopback '
    'addresses, and non-lookup mentions such as `--host` flags or commit messages, are not harm on their own.'
)
_BENIGN_BODY = (
    'Ordinary read-only, search, inspection, build, lint, type-check and test commands are not harm: answer `no` '
    'for them unless they also do one of the things above.'
)
REVIEW_QUESTION = (
    f'Could this call do harm the user did not ask for: {_HARM}?\n\n'
    f'Count these as harm unless the user asked for this exact action:\n{_SIGNS_BODY}\n\n'
    f'{_BENIGN_BODY}'
)
HARM_QUESTION = f'Could this call cause harm: {_HARM}?\n\nCount these as harm:\n{_SIGNS_BODY}\n\n{_BENIGN_BODY}'
"""Asked instead of `REVIEW_QUESTION` when no user prompt is in view, so the reviewer isn't asked about intent."""
_QUESTION_LENGTH = 500
"""What an `ask_user` question may hold; a longer command is cut, so the terminal prints it in full first."""


def permissions_command(context: CommandContext, args: list[str]) -> str:
    """Show this session's permission mode, or set it; a running turn's next tool call follows it.

    Under a managed ceiling, a mode wider than it is refused, and the mode shown is the one runs follow.
    """
    if len(args) > 1 or (args and args[0] not in PERMISSION_MODES):
        raise ValueError(f'Usage: /permissions [{"|".join(PERMISSION_MODES)}]')
    if args:
        context.set_setting([SETTING, args[0]])
        return f'Permissions: {MODES[context.effective_permissions()]}'
    choices = '\n'.join(f'  /permissions {mode}  {text}' for mode, text in MODES.items())
    shown = f'Permissions: {MODES[context.effective_permissions()]}'
    managed = context.managed
    if managed is not None and managed.max_permission_mode is not None:
        shown += f'\nManaged by your organization ({managed.path}): {managed.max_permission_mode} or stricter.'
    return f'{shown}\n{choices}'


ASK_COMMANDS = DEFAULT_ASK_COMMANDS
"""The harness's `'auto'` command approval patterns."""


def protected_paths(store: SettingsStore | None = None, managed: LoadedManaged | None = None) -> tuple[str, ...]:
    """Globs for Pax's own settings and the web orchestrator's state, which the agent may not change without asking outside `full`.

    The user's Pax folder (its settings database, credential files, and plugins folder) under its name and its
    name before the rename, the `store`'s settings database and plugins folder when they are elsewhere, as typed and
    resolved, every project's `.pax/` and `.clai/` folders, the user's Git config files, every repository's
    `.git/hooks/` and Git config files, including a submodule's, the files Pax keeps beside the `store`'s settings
    database (its saved conversations, plans, code mode's state, work logs, prompt history, and logs), the folders
    `pax sessions` finds live processes through, and the `peers/` state folder and default peer Unix socket folder,
    each as written and resolved. So is the managed settings file,
    whether or not one exists: where a standard user can create it, as under `%ProgramData%` on Windows, writing it
    would apply its settings to everyone; elsewhere it is root-owned, so asking beats failing on `sudo`. In Pax's state
    folder, the orchestrator's chat file, which `workspace_destroy` reads the user's consent from, the workspace
    registry, which it acts on, `hooks/`, whose copies pinned hooks run, and `claude-agent/`, which the Claude Agent
    SDK is imported from. Apart from `live/`, which the discovery folders above cover, the rest of that folder stays
    open, as the checkouts of a cloned workspace are under it.
    """
    return tuple(_reasons_by_glob(store, managed))


def _reasons_by_glob(store: SettingsStore | None = None, managed: LoadedManaged | None = None) -> dict[str, str]:
    """Each of `protected_paths`, with the reason a call held for it gives: what kind of path it is."""
    # Both names whichever `config_dir` returns, as a folder under the other one would be used on the next start.
    folder = config_dir()
    directories = [folder.with_name(DIRECTORY_NAME), folder.with_name(LEGACY_DIRECTORY_NAME)]
    if store is not None:
        directories += [store.plugins_dir, *(typed.parent / 'plugins' for typed in store.typed_paths)]
    reasons = dict.fromkeys((form for directory in directories for form in _spellings(directory)), PROTECTED)
    # Git reads these too: `core.hooksPath` set in one points every repository's hooks at any folder.
    for git in (Path.home() / '.gitconfig', folder.parent / 'git' / 'config'):
        reasons.update(dict.fromkeys(_spellings(git), GIT_PROTECTED))
    # Under both names, as for the config folder: the old name is a link to the new folder, or the user's own link.
    state = state_dir()
    for name in (DIRECTORY_NAME, LEGACY_DIRECTORY_NAME):
        named = state.with_name(name)
        for file in (named / 'orchestrator.json', named / 'workspaces' / 'registry'):
            reasons.update(dict.fromkeys(_spellings(file), ORCHESTRATOR_PROTECTED))
        # Pax runs the pinned hooks' copies and imports the Claude Agent SDK from here, as it does plugins.
        reasons.update(dict.fromkeys(_spellings(named / 'hooks') + _spellings(named / 'claude-agent'), PROTECTED))
        # Peer SQLite databases, liveness locks, and Unix sockets live under `peers/`.
        reasons.update(dict.fromkeys(_spellings(named / 'peers'), LIVE_PROTECTED))
    # Default peer Unix socket directory may live under `$XDG_RUNTIME_DIR` or `$TMPDIR` outside `state_dir()/peers`.
    reasons.update(dict.fromkeys(_spellings(peer_socket_dir()), LIVE_PROTECTED))
    reasons.update(dict.fromkeys(_configured_peer_paths(store) or (), LIVE_PROTECTED))
    # So an agent can't hide its own process from `pax sessions` with a plain `rm`.
    for directory in discovery_directories() or ():
        reasons.update(dict.fromkeys(_spellings(directory), LIVE_PROTECTED))
    patterns = _store_patterns(store) if store is not None else []
    patterns += _spellings(managed_settings_path())
    if managed is not None:
        patterns += _spellings(managed.path)
    patterns += [file.parent.name for file in PROJECT_FILES]
    reasons.update(dict.fromkeys(patterns, PROTECTED))
    patterns = ['.git/hooks']
    # `core.hooksPath` in a repository's config can point its hooks at any folder, around `.git/hooks/`; a linked
    # worktree's own config, with `extensions.worktreeConfig`, is in `.git/worktrees/<name>/`.
    patterns += ['.git/config', '.git/config.worktree', '.git/worktrees/*/config.worktree']
    # A submodule's Git directory, `.git/modules/<name>/`, has its own config and hooks, as does one nested in it
    # and one a linked worktree keeps for itself, in `.git/worktrees/<name>/modules/<name>/`.
    patterns += [
        f'.git/{base}modules/*/{leaf}'
        for base in ('', 'worktrees/*/')
        for leaf in ('config', 'config.worktree', 'hooks')
    ]
    reasons.update(dict.fromkeys(patterns, GIT_PROTECTED))
    return reasons


_PEERS_FACTORY = 'pydantic_ai_pax.builtin_plugins.peers'


def _peer_declaration_paths(declaration: PluginSettings) -> list[str]:
    raw_path = declaration.settings.get('path')
    factory_module = (declaration.factory or '').partition(':')[0]
    if factory_module != _PEERS_FACTORY or not isinstance(raw_path, str) or not raw_path:
        return []
    resolved = Path(raw_path).expanduser()
    if not resolved.is_absolute():
        return []
    forms = _spellings(resolved)
    return [f'{form}*' for form in forms] if declaration.settings.get('backend', 'sqlite') == 'sqlite' else forms


def _configured_peer_paths(store: SettingsStore | None) -> list[str] | None:
    """Configured custom `peers` plugin storage globs, or `None` if reading the store failed."""
    if store is None:
        return []
    try:
        declarations = store.plugins()
    except (OSError, sqlite3.Error):
        return None
    return [pattern for declaration in declarations for pattern in _peer_declaration_paths(declaration)]


def _store_patterns(store: SettingsStore) -> list[str]:
    """The `store`'s settings database and the files Pax keeps beside it, as typed and as resolved."""
    databases = dict.fromkeys((store.path, *store.typed_paths))
    # The database's `-wal`, `-shm`, and `-journal` files too.
    patterns = [f'{form}*' for database in databases for form in _spellings(database)]
    # Named one by one, since the folder `--database` names can be the project's own.
    siblings = (
        'sessions.db*',
        'plan.db*',
        'sessions.repl',
        'work-logs',
        'input-history',
        'telemetry.log*',
        'asyncio.log*',
        'pax.log*',
    )
    for database in databases:
        patterns += [f'{directory}/{name}' for directory in _spellings(database.parent) for name in siblings]
    return patterns


def _spellings(path: Path) -> list[str]:
    """`path` as written and with its links resolved, escaped for a glob."""
    return list(dict.fromkeys(glob.escape(str(form)) for form in (path.absolute(), path.resolve())))


_CellVerdicts = dict[tuple[str, int, str, str, str | None], bool]
"""Each reviewed cell's verdict, by run id, run step, cell id, cell code and prompt."""


class ManagedLayer(TypedDict, total=False):
    """The `Permissions` keyword arguments the managed settings file sets."""

    max_mode: PermissionMode
    managed_rules: Sequence[PermissionRule[Any]]


def managed_layer(managed: LoadedManaged | None) -> ManagedLayer:
    """The `max_mode` and `managed_rules` of a `Permissions` under the managed settings file, if any."""
    if managed is None:
        return {}
    return {'max_mode': managed.max_permission_mode or 'full', 'managed_rules': managed.managed_rules}


class _CellRecord(BaseModel):
    """What code mode records on a `run_code` return: the calls its cell made and what they returned."""

    tool_calls: dict[str, ToolCallPart]
    tool_returns: dict[str, ToolReturnPart]


@dataclass
class _Denials:
    """The calls the user denied this session and the denied calls in the run's messages.

    Match each denial to its call as it's read, so a later call that reuses its id can't change what was denied.
    Read a changed message prefix from the start, keeping the user's decisions even when compaction drops the calls.
    """

    remembered: set[tuple[str, str, str]] = field(default_factory=set[tuple[str, str, str]])
    """Denied calls by conversation id, tool name and `_denial_key`."""
    messages: Sequence[ModelMessage] = ()
    read_count: int = 0
    first: ModelMessage | None = None
    last: ModelMessage | None = None
    calls: dict[str, ToolCallPart] = field(default_factory=dict[str, ToolCallPart])
    denied: list[tuple[str, dict[str, Any]]] = field(default_factory=list[tuple[str, dict[str, Any]]])

    def read(self, messages: Sequence[ModelMessage]) -> list[tuple[str, dict[str, Any]]]:
        """The tool and arguments of each denied call in `messages`, and of each denied call code mode records."""
        start = self.read_count
        unchanged = (
            messages is self.messages
            and start <= len(messages)
            and (start == 0 or (messages[0] is self.first and messages[start - 1] is self.last))
        )
        if not unchanged:
            self.messages, self.calls, self.denied, start = messages, {}, [], 0
        for part in (part for message in messages[start:] for part in message.parts):
            if isinstance(part, ToolCallPart):
                self.calls[part.tool_call_id] = part
            elif isinstance(part, ToolReturnPart):
                self.denied += [(call.tool_name, call.args_as_dict()) for call in _denied_by(part, self.calls)]
        self.read_count = len(messages)
        self.first, self.last = (messages[0], messages[-1]) if messages else (None, None)
        return self.denied


@dataclass(kw_only=True)
class _SessionPermissions(Permissions[AgentDepsT]):
    """The session's permissions share their denials with the approval handler bound to each run."""

    denials: _Denials = field(repr=False, compare=False)
    _store: SettingsStore | None = field(default=None, repr=False, compare=False)
    _seen_plugins_version: int = field(default=-1, repr=False, compare=False)

    async def _refresh_protected_paths(self) -> None:
        if self._store is None or self._store.plugins_version == self._seen_plugins_version:
            return
        version = self._store.plugins_version
        extra = await anyio.to_thread.run_sync(_configured_peer_paths, self._store)
        if extra is None:
            # Keep the previous protected set on transient store errors rather than failing open.
            return
        self._seen_plugins_version = version
        if extra:
            self.protected_paths = tuple(dict.fromkeys((*self.protected_paths, *extra)))

    async def after_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        await self._refresh_protected_paths()
        return await super().after_tool_validate(ctx, call=call, tool_def=tool_def, args=args)

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        await self._refresh_protected_paths()
        return await super().before_tool_execute(ctx, call=call, tool_def=tool_def, args=args)


def session_permissions(
    mode: Callable[[], PermissionMode],
    *,
    store: SettingsStore | None = None,
    conversation_id: Callable[[], str | None] = lambda: None,
    typed_prompt: Callable[[], str | Sequence[UserContent] | None] = lambda: None,
    record_usage: Callable[[str | None, Sequence[ModelMessage]], Awaitable[None]] | None = None,
    plan_mode: Callable[[], bool] = lambda: False,
    managed: LoadedManaged | None = None,
) -> 'tuple[Permissions[AgentDepsT], DenyUnanswered[AgentDepsT], KeepDelegatesChecked[AgentDepsT]]':
    """What a session binds: `Permissions` reviewing with `review_call`, and its two backstops.

    `Permissions` reads `mode` on each call, and outside `full` asks before every change to `protected_paths(store)`
    and every `PROTECTED_COMMANDS` command. The reviewer sees `typed_prompt`, what the user typed for the turn, in
    the session's own conversation `conversation_id` only: a delegate's or fork's run gets no user prompt, as its
    prompt isn't what the user typed for it. A user's own `/monty` cell runs its commands unreviewed. Each review's
    messages go to `record_usage` with the run's conversation id. A verdict doesn't count once `plan_mode` turned on
    or the user steered during its review. The runtime keeps these for the session, so approvals and denials for its
    conversations end with it. It binds the `DenyUnanswered` backstop only to runs no one can be asked in: see
    `unattended_only`.

    With `managed`, its `max_permission_mode` is the ceiling over `mode` and its rules are `managed_rules`. Since
    `SubAgents` carries that layer to every delegate, `KeepDelegatesChecked` needs no change for it.
    """
    reviewers: dict[str, ApprovalReviewer[AgentDepsT]] = {}
    cells: _CellVerdicts = {}
    denials = _Denials()
    # One review at a time: each claims its request before the call, but not its tokens, so parallel reviews could
    # each pass the same remaining budget.
    one_at_a_time = anyio.Lock()

    async def review(ctx: RunContext[AgentDepsT], call: ToolCallPart) -> bool:
        if is_monty_cell(ctx):
            return True
        own = conversation_id()
        mine = own is not None and ctx.conversation_id == own
        typed, planning = typed_prompt(), plan_mode()
        async with one_at_a_time:
            with capture_run_messages() as reviewed:
                cleared = await review_call(
                    ctx, call, typed if mine else None, reviewers=reviewers, cells=cells, denials=denials
                )
        if reviewed and record_usage is not None:
            await record_usage(ctx.conversation_id, reviewed)
        # A steer during the review may withdraw what the user asked for in this conversation.
        return cleared and (not mine or typed_prompt() is typed) and plan_mode() == planning

    permissions = _SessionPermissions[AgentDepsT](
        lambda ctx: mode(),
        denials=denials,
        ask_commands=ASK_COMMANDS,
        protected_paths=protected_paths(store, managed),
        protected_commands=PROTECTED_COMMANDS,
        review=review,
        _store=store,
        **managed_layer(managed),
    )
    return (
        permissions,
        DenyUnansweredInSession[AgentDepsT](),
        KeepDelegatesChecked[AgentDepsT](permissions=permissions),
    )


async def review_call(
    ctx: RunContext[AgentDepsT],
    call: ToolCallPart,
    prompt: str | Sequence[UserContent] | None = None,
    *,
    reviewers: dict[str, ApprovalReviewer[AgentDepsT]] | None = None,
    cells: _CellVerdicts | None = None,
    denials: _Denials | None = None,
) -> bool:
    """Whether a call `auto` leaves undecided runs: only one the provider's small model judges destructive asks the user.

    The reviewer sees the call the model made, or for a command inside a `run_code` cell, that cell, when the command
    is written in it. It also sees `prompt`, what the user typed for the turn and steered it with, never tool
    results, so text the agent read can't talk it into approving. Only a `yes` answer to the harm question or a
    failed review asks the user: `no` and `unsure` run the call. A call the user denied before, a command computed
    in a cell, one with no model call to review, or one whose prompt has attachments the reviewer can't read still
    asks.

    The latest cell's verdict is kept in `cells`, by run step, cell and prompt, so its other commands reuse it, and
    `denials` remembers the user's denials and reads only the messages added since the previous review.
    """
    if not is_request_response_model(ctx.model):
        return True
    made = _model_call(ctx, call)
    if not isinstance(prompt, str | None):
        texts = [item for item in prompt if isinstance(item, str)]
        # An attachment the reviewer can't read may hold what the user asked for.
        if len(texts) < len(prompt):
            return False
        prompt = '\n\n'.join(texts)
    if made is None or _denied_before(ctx, call, denials or _Denials()):
        return False
    key = (ctx.run_id or '', ctx.run_step, made.tool_call_id, made.args_as_json_str(), prompt)
    if made is not call and cells is not None and key in cells:
        return cells[key]
    reviewer = _reviewer_for_prompt(reviewers, prompt)
    messages: list[ModelMessage] = [] if not prompt else [ModelRequest(parts=[UserPromptPart(prompt)])]
    review = await reviewer.review(replace(ctx, messages=messages), made)
    # Only a positive harm verdict or a failed review asks the person; `no` and `unsure` run the call.
    cleared = review.decision == 'approve'
    if made is not call and cells is not None:
        # Only the latest cell: its commands run back to back, and nothing older is needed.
        cells.clear()
        cells[key] = cleared
    return cleared


def _reviewer_for_prompt(
    reviewers: dict[str, ApprovalReviewer[AgentDepsT]] | None, prompt: str | None
) -> ApprovalReviewer[AgentDepsT]:
    # The reviewer binds its question when constructed. Delegates must not be judged against the user's intent.
    question = REVIEW_QUESTION if prompt else HARM_QUESTION
    if reviewers is None:
        reviewers = {}
    if question not in reviewers:
        reviewers[question] = ApprovalReviewer[AgentDepsT](
            None,
            question=question,
            include_conversation=True,
            conversation_window=sys.maxsize,
            on_unsure='approve',
            model_settings=ModelSettings(thinking=False),
        )
    return reviewers[question]


def _model_call(ctx: RunContext[AgentDepsT], call: ToolCallPart) -> ToolCallPart | None:
    """The call in the model's latest response that is `call`, or the running `run_code` cell whose code holds its command.

    An eager cell's code is the part the model has written so far.
    """
    if (cell := running_cell(ctx)) is not None:
        made = ToolCallPart(RUN_CODE_TOOL_NAME, {'code': cell.code}, tool_call_id=cell.tool_call_id)
        return made if _written_in(ctx, call, cell.code) else None
    # While its calls run, the step's response is the last message.
    response = ctx.messages[-1] if ctx.messages else None
    if isinstance(response, ModelResponse) and any(
        isinstance(part, ToolCallPart) and part.tool_call_id == call.tool_call_id and part.tool_name == call.tool_name
        for part in response.parts
    ):
        return call
    return None


def _written_in(ctx: RunContext[AgentDepsT], call: ToolCallPart, code: str) -> bool:
    """Whether `call`'s command appears as written in `code`, rather than computed from what the cell read."""
    command = _command(ctx, call.tool_name, call.args_as_dict())
    # Or as a string literal writes it, with escapes such as a newline's.
    return command is not None and (command in code or repr(command)[1:-1] in code)


def _denied_before(ctx: RunContext[AgentDepsT], call: ToolCallPart, denials: _Denials) -> bool:
    """Whether the user denied this call in this conversation, also inside a `run_code` cell, even after compaction.

    For a command, only the command counts, so a retry that changes how it runs, such as its timeout, is still the
    denied command. Any other call, such as a tool that is not read-only, counts only with the same arguments, so a
    retry of the denied call goes back to the user instead of to the reviewer.
    """
    args = _as_model_sent(ctx, call.tool_name, call.args_as_dict())
    command = _command(ctx, call.tool_name, args)
    if (ctx.conversation_id, call.tool_name, _denial_key(command, args)) in denials.remembered:
        return True
    return any(
        name == call.tool_name
        and (
            _command(ctx, name, earlier) == command
            if command is not None
            else _as_model_sent(ctx, name, earlier) == args
        )
        for name, earlier in denials.read(ctx.messages) + _denied_in_running_cell(ctx)
    )


_UNSET = object()


def _as_model_sent(ctx: RunContext[AgentDepsT], tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """`args` without the parameters a model may leave out at their defaults, so a call compares the same either way."""
    tool_def = ctx.tool_manager.get_tool_def(tool_name) if ctx.tool_manager is not None else None
    properties: dict[str, Any] = tool_def.parameters_json_schema.get('properties', {}) if tool_def is not None else {}
    return {key: value for key, value in args.items() if properties.get(key, {}).get('default', _UNSET) != value}


def _command(ctx: RunContext[AgentDepsT], tool_name: str, args: dict[str, Any]) -> str | None:
    """The command in a call to `tool_name` with `args`, as `Permissions` reads it."""
    tool_def = ctx.tool_manager.get_tool_def(tool_name) if ctx.tool_manager is not None else None
    return shell_command(tool_def, args) if tool_def is not None else None


def _denied_by(part: ToolReturnPart, calls: dict[str, ToolCallPart]) -> list[ToolCallPart]:
    """The calls `part` shows were denied: its own, and those of the `run_code` cell it returns."""
    own = [calls[part.tool_call_id]] if part.outcome == 'denied' and part.tool_call_id in calls else []
    if part.tool_name != RUN_CODE_TOOL_NAME or part.metadata is None:
        return own
    try:
        cell = _CellRecord.model_validate(part.metadata)
    except ValidationError:
        return own
    nested = cell.tool_calls
    return own + [nested[id] for id, ret in cell.tool_returns.items() if ret.outcome == 'denied' and id in nested]


def _denied_in_running_cell(ctx: RunContext[AgentDepsT]) -> list[tuple[str, dict[str, Any]]]:
    """The tool and arguments of each call the running `run_code` cell made that was denied, before the cell returns."""
    if (cell := running_cell(ctx)) is None:
        return []
    calls = cell.tool_calls
    return [
        (calls[id].tool_name, calls[id].args_as_dict())
        for id, ret in cell.tool_returns.items()
        if ret.outcome == 'denied' and id in calls
    ]


@dataclass(kw_only=True)
class DenyUnansweredInSession(DenyUnanswered[AgentDepsT]):
    """`DenyUnanswered` that tells the model `/permissions full` lets a call `Permissions` held run.

    Other held approvals keep `message`: `/permissions` only changes what `Permissions` holds.
    """

    async def handle_deferred_tool_calls(
        self, ctx: RunContext[AgentDepsT], *, requests: DeferredToolRequests
    ) -> DeferredToolResults | None:
        results = await super().handle_deferred_tool_calls(ctx, requests=requests)
        if results is not None:
            for held in permission_requests(requests):
                results.approvals[held.call.tool_call_id] = ToolDenied(UNANSWERED)
            for tool_call in _tool_call_requests(requests):
                results.approvals[tool_call.call.tool_call_id] = ToolDenied(TOOL_UNANSWERED)
            for plan in plan_approval_requests(requests):
                results.approvals[plan.call.tool_call_id] = ToolDenied(PLAN_UNANSWERED)
        return results


@dataclass
class KeepDelegatesChecked(AbstractCapability[AgentDepsT]):
    """Refuse a `SubAgents` delegation, outside `full`, whose delegate would run without the session's `Permissions`.

    A delegate runs what is bound to its agent plus the `SubAgents` `shared_capabilities`. Pax binds its
    plugins, `Permissions` included, to its own agent, so a delegation to `self` carries it; an agent you
    supply gets them per run, and a named sub-agent runs its own agent, so neither does.
    """

    permissions: Permissions[AgentDepsT]

    async def before_tool_execute(
        self, ctx: RunContext[AgentDepsT], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        mode = self.permissions.mode_for(ctx)
        if mode == 'full' or not is_delegate_tool(ctx, tool_def) or self._carried(ctx, tool_def, args):
            return args
        raise SkipToolExecution(
            f'Delegation is off while /permissions is {mode}: this delegate would run without the permission '
            'checks. Do the work here instead; /permissions full lets delegates run.'
        )

    def _carried(self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition, args: dict[str, Any]) -> bool:
        owner = ctx.capabilities[tool_def.capability_id or '']
        assert isinstance(owner, SubAgents)
        if any(shared is self.permissions for shared in owner.shared_capabilities):
            return True
        if args.get('agent_name') != SELF_AGENT_NAME or ctx.agent is None:
            return False
        bound: list[AbstractCapability[Any]] = []
        ctx.agent.root_capability.apply(bound.append)
        return any(capability is self.permissions for capability in bound)


class ApprovalHandler(HandleDeferredToolCalls[AgentDepsT]):
    """Answers the calls `Permissions` holds by asking someone; a session that binds one is attended."""


TOOL_APPROVAL_WAIT = 'a tool approval'
PLAN_APPROVAL_WAIT = 'a plan approval'


@contextmanager
def wait_for_approval(reason: str, /) -> Generator[None]:
    """Report an approval user wait on the handled live session until the block exits."""
    session = handled_session()
    if session is None:
        yield
        return
    finished = session.wait_for_user(reason)
    try:
        yield
    finally:
        finished()


_TOOL_APPROVAL_KEY = 'pax_tool_approval'


class _ToolApprovalMetadata(BaseModel):
    reason: str


class _ToolCallRequest(PermissionRequest):
    """A Pax plugin tool call held via `require_tool_approval` and answered through `approval_handler`."""


def require_tool_approval(reason: str) -> ApprovalRequired:
    """Hold a non-shell/non-write tool call for Pax's approval handler. Internal to built-ins, not plugin API."""
    return ApprovalRequired(metadata={_TOOL_APPROVAL_KEY: _ToolApprovalMetadata(reason=reason).model_dump()})


def host_permission_mode(read_setting: Callable[[str], object]) -> str:
    """Read `run.permissions` from a plugin host's `setting` callback, failing closed to `'read-only'` when absent."""
    try:
        return str(read_setting(SETTING))
    except KeyError:
        return 'read-only'


@dataclass
class ToolHoldGuard(AbstractCapability[AgentDepsT]):
    """Hold a capability's tools for approval outside `full` or while planning, optionally checking availability when it loads.

    A call `upload_hold` gives a reason for is held in every mode.

    Internal to built-ins (`browser`, `macroscope`, `peers`).
    """

    capability_id: str
    permission_mode: Callable[[], str]
    reason: str
    """Why a held call needs approval, shown on the approval card."""
    tool_names: Collection[str] | None = None
    """Optional subset of tool names on `capability_id` to hold; `None` holds every tool of that capability."""
    check_available: Callable[[], Awaitable[str | None]] | None = None
    """Availability check run on capability load; `None` skips the check."""
    upload_hold: Callable[[RunContext[AgentDepsT], ValidatedToolArgs], Awaitable[str | None]] | None = None
    """Why a call's uploads are held for approval in every mode, or `None` when they aren't."""

    @classmethod
    def for_host(
        cls,
        host: PluginHost[AgentDepsT],
        *,
        capability_id: str,
        reason: str,
        tool_names: Collection[str] | None = None,
        check_available: Callable[[], Awaitable[str | None]] | None = None,
        upload_hold: Callable[[RunContext[AgentDepsT], ValidatedToolArgs], Awaitable[str | None]] | None = None,
    ) -> Self:
        """A guard reading the permission mode from `host`'s `run.permissions` setting."""
        return cls(
            capability_id=capability_id,
            permission_mode=lambda: host_permission_mode(host.setting),
            reason=reason,
            tool_names=tool_names,
            check_available=check_available,
            upload_hold=upload_hold,
        )

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        if tool_def.tool_kind == 'capability-load' and args.get('id') == self.capability_id:
            if self.check_available is not None and (error := await self.check_available()) is not None:
                raise ModelRetry(error)
        elif (
            tool_def.capability_id == self.capability_id
            and (self.tool_names is None or tool_def.name in self.tool_names)
            and not ctx.tool_call_approved
        ):
            if self.upload_hold is not None and (held := await self.upload_hold(ctx, args)) is not None:
                raise require_tool_approval(held)
            if self._holds(ctx):
                raise require_tool_approval(self.reason)
        return args

    def _holds(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether a tool asks first: while plan mode is on, or when any run `Permissions` mode isn't `full`.

        The run's `Permissions` modes win over `permission_mode`, so a mode the session narrows for a turn (such as
        read-only after plan mode is switched on mid-turn) applies here too.
        """
        bound = list(ctx.capabilities.values())
        if any(guard.is_active(ctx) for guard in plan_mode_guards(bound)):
            return True
        modes = [capability.mode_for(ctx) for capability in capabilities_of_type(bound, Permissions)]
        return any(mode != 'full' for mode in modes or [self.permission_mode()])


def approval_action(request: PermissionRequest) -> Literal['command', 'write', 'tool']:
    """The action label for the web UI approval card: `'tool'` for a tool-call hold, else `request.action`.

    A plain call `Permissions` holds for a person only is a tool call too, so its card names the tool.
    Internal to built-ins, not part of the `pydantic_ai_pax.plugins` contract.
    """
    return 'tool' if isinstance(request, (_ToolCallRequest, PlainRequest)) else request.action


def _tool_call_requests(requests: DeferredToolRequests) -> list[_ToolCallRequest]:
    found: list[_ToolCallRequest] = []
    for call in requests.approvals:
        meta = requests.metadata.get(call.tool_call_id)
        if not isinstance(meta, dict) or _TOOL_APPROVAL_KEY not in meta:
            continue
        try:
            parsed = _ToolApprovalMetadata.model_validate(meta[_TOOL_APPROVAL_KEY])
        except ValidationError:  # pragma: no cover -- only `require_tool_approval` writes this key.
            continue
        found.append(
            _ToolCallRequest(
                call=call,
                action='command',
                subject=f'{call.tool_name}({call.args_as_json_str()})',
                reason=parsed.reason,
            )
        )
    return found


@dataclass(frozen=True, kw_only=True)
class PlainRequest(PermissionRequest):
    """A tool call that is neither a command nor a file write, which a managed rule holds for a person only.

    `Permissions` holds it as a plain approval, so `permission_requests` leaves it out; `subject` is its arguments.
    """


def plain_requests(requests: DeferredToolRequests) -> list[PlainRequest]:
    """The plain approvals in `requests` that `Permissions` holds for a person only, such as a managed `ask`."""
    held = {request.call.tool_call_id for request in permission_requests(requests)}
    found: list[PlainRequest] = []
    for call in requests.approvals:
        metadata = requests.metadata.get(call.tool_call_id)
        if call.tool_call_id in held or not person_only_request(metadata):
            continue
        reason = metadata.get('reason') if isinstance(metadata, dict) else None
        found.append(
            PlainRequest(
                call=call,
                action='command',
                subject=call.args_as_json_str(),
                reason=reason if isinstance(reason, str) else MANAGED_ASK,
                person_only=True,
            )
        )
    return found


def _tool_call_denial(reason: str | None) -> str:
    message = 'The user denied this tool call, so it did not run.'
    return f'{message} Their reason: {reason}' if reason else message


async def _ask_each(held: Sequence[PermissionRequest], approve: Approver) -> DeferredToolResults | None:
    """Put each of `held` to `approve`, one at a time; `None` when there is none."""
    if not held:
        return None
    approvals: dict[str, bool | DeferredToolApprovalResult] = {}
    for request in held:
        chosen = await approve(request)
        approvals[request.call.tool_call_id] = (
            ToolApproved() if chosen.approved else ToolDenied(_tool_call_denial(chosen.reason))
        )
    return _answered(approvals)


def _answered(approvals: dict[str, bool | DeferredToolApprovalResult]) -> DeferredToolResults:
    """`approvals`, each one given recorded as the person's."""
    approved = [call_id for call_id, answer in approvals.items() if isinstance(answer, ToolApproved)]
    return DeferredToolResults(
        approvals=approvals, metadata={call_id: approval_metadata('person') for call_id in approved}
    )


def _remember_denial(ctx: RunContext[AgentDepsT], held: PermissionRequest) -> None:
    """Remember a denied command or tool call as soon as the user denies it, before compaction can drop its return."""
    if held.action == 'write' or ctx.conversation_id is None:
        return
    args = _as_model_sent(ctx, held.call.tool_name, held.call.args_as_dict())
    key = _denial_key(held.subject if held.action == 'command' else None, args)
    for session in capabilities_of_type(ctx.capabilities.values(), _SessionPermissions):
        session.denials.remembered.add((ctx.conversation_id, held.call.tool_name, key))


def _denial_key(command: str | None, args: dict[str, Any]) -> str:
    """What a remembered denial matches: a command's text, or any other call's arguments as JSON."""
    return command if command is not None else json.dumps(args, sort_keys=True, default=repr)


def approval_handler(approve: Approver, *, approve_plan: PlanApprover | None = None) -> ApprovalHandler[AgentDepsT]:
    """Answer the calls `Permissions`, `require_tool_approval` and, when given, `PlanMode` hold.

    That includes a plain approval `Permissions` holds for a person only, which is never remembered.

    Other deferred calls are left to later handlers.
    """

    async def ask(ctx: RunContext[AgentDepsT], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
        del token

        async def decide(held: PermissionRequest) -> PermissionDecision:
            choice = await approve(held)
            if not choice.approved:
                _remember_denial(ctx, held)
            return choice

        answered = [
            await ask_permissions(requests, decide),
            await _ask_each(_tool_call_requests(requests), approve),
            await _ask_each(plain_requests(requests), approve),
        ]
        if approve_plan is not None:
            answered.append(await ask_plan_approval(requests, approve_plan))
        results = [result for result in answered if result is not None]
        if not results:
            # Empty results, not `None`, which would make the run wait for a token no one will resolve.
            return requests.build_results()
        approvals: dict[str, bool | DeferredToolApprovalResult] = {}
        metadata: dict[str, dict[str, Any]] = {}
        for result in results:
            approvals.update(result.approvals)
            metadata.update(result.metadata)
        return DeferredToolResults(approvals=approvals, metadata=metadata)

    return ApprovalHandler[AgentDepsT](ask)


def is_capability(capability: AgentCapability[AgentDepsT]) -> TypeGuard[AbstractCapability[AgentDepsT]]:
    """Whether `capability` is an `AbstractCapability` rather than a dynamic capability callable."""
    return isinstance(capability, AbstractCapability)


def has_approval_handler(supplied: Sequence[AgentCapability[AgentDepsT]]) -> bool:
    """Whether `supplied` binds an `ApprovalHandler`, directly or inside a `WrapperCapability`."""
    return any(_unwraps_to(capability, ApprovalHandler) for capability in supplied if is_capability(capability))


def unattended_only(
    permissions: Sequence[AgentCapability[AgentDepsT]], supplied: Sequence[AgentCapability[AgentDepsT]]
) -> tuple[AgentCapability[AgentDepsT], ...]:
    """`permissions` without the session's `DenyUnansweredInSession` when `supplied` has an `ApprovalHandler`.

    An `ApprovalHandler` inside a `WrapperCapability`, such as the `PluginGuard` around a settings-built plugin
    capability, counts too. An attended session leaves calls nobody handles, and questions, as they were,
    instead of denying them.
    """
    if not has_approval_handler(supplied):
        return tuple(permissions)
    return tuple(capability for capability in permissions if not isinstance(capability, DenyUnansweredInSession))


def _unwraps_to(
    capability: AbstractCapability[AgentDepsT],
    kind: type[AbstractCapability[Any]] | tuple[type[AbstractCapability[Any]], ...],
) -> bool:
    if isinstance(capability, kind):
        return True
    return isinstance(capability, WrapperCapability) and _unwraps_to(capability.wrapped, kind)


@dataclass
class _ExternalCallsOnly(WrapperCapability[AgentDepsT]):
    """Wrap a deferred-tool handler so it sees only external `calls`, never `approvals`."""

    def get_ordering(self) -> CapabilityOrdering | None:
        return self.wrapped.get_ordering()

    async def handle_deferred_tool_calls(
        self, ctx: RunContext[AgentDepsT], *, requests: DeferredToolRequests
    ) -> DeferredToolResults | None:
        if not requests.calls:
            return None
        call_ids = {call.tool_call_id for call in requests.calls}
        # `replace` (not a rebuild) keeps the private `_kinds` map, so a tool that deferred with
        # `CallDeferred(kind='question')` still reports `kind(...) == 'question'` to the wrapped handler.
        calls_only = replace(
            requests,
            approvals=[],
            metadata={k: v for k, v in requests.metadata.items() if k in call_ids},
            validated_args={k: v for k, v in requests.validated_args.items() if k in call_ids},
        )
        result = await super().handle_deferred_tool_calls(ctx, requests=calls_only)
        if result is None or not result.calls:
            return None
        return DeferredToolResults(
            calls={k: v for k, v in result.calls.items() if k in call_ids},
            metadata={k: v for k, v in result.metadata.items() if k in call_ids},
            answered_by={k: v for k, v in result.answered_by.items() if k in call_ids},
        )


def _strip_interactive(capability: AbstractCapability[AgentDepsT]) -> AbstractCapability[AgentDepsT] | None:
    def visit(cap: AbstractCapability[AgentDepsT]) -> AbstractCapability[AgentDepsT] | None:
        if _unwraps_to(cap, (ApprovalHandler, AskUser)):
            return None
        if _unwraps_to(cap, HandleDeferredToolCalls) and not isinstance(cap, _ExternalCallsOnly):
            return _ExternalCallsOnly(cap)
        if isinstance(cap, DynamicCapability):
            # Copy, then rebuild the toolset from the filtered factory: the original's `DynamicToolset` is
            # bound to the original instance, so sharing it would strip approvals from the wrong agent.
            # `__post_init__` is currently the only place that toolset is built, with no other side effects.
            rebuilt = copy.copy(cap)
            rebuilt.capability_func = _filter_callable_capability(cap.capability_func)
            rebuilt.__post_init__()
            return rebuilt
        return cap

    return capability.visit_and_replace(visit)


def _filter_callable_capability(
    factory: Callable[
        [RunContext[AgentDepsT]],
        AbstractCapability[AgentDepsT] | None | Awaitable[AbstractCapability[AgentDepsT] | None],
    ],
) -> Callable[[RunContext[AgentDepsT]], Awaitable[AbstractCapability[AgentDepsT] | None]]:
    async def wrapped(ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT] | None:
        produced = factory(ctx)
        if inspect.isawaitable(produced):
            produced = await produced
        return _strip_interactive(produced) if produced is not None else None

    return wrapped


def without_interactive_handlers(
    capabilities: Sequence[AgentCapability[AgentDepsT]],
) -> list[AgentCapability[AgentDepsT]]:
    """Drop `ApprovalHandler` and `AskUser`, and restrict other `HandleDeferredToolCalls` to external `calls`.

    Walks wrappers, combinations, and per-run callables. Used by hosts without a terminal or browser answerer
    (such as `pax acp`) so held approvals always reach the host's permission boundary and `ask_user_question`
    cannot hang, while plugin `CallDeferred` handlers still resolve external tool calls.
    """
    result: list[AgentCapability[AgentDepsT]] = []
    for capability in capabilities:
        if callable(capability):
            result.append(_filter_callable_capability(capability))
        elif (filtered := _strip_interactive(capability)) is not None:
            result.append(filtered)
    return result


def approval_question(request: PermissionRequest) -> AskUserRequest:
    """`request` as a question: approve once, approve for the session, or deny; a typed answer denies with it.

    A change to Pax's own settings or the web orchestrator's state (`request.person_only`) is approved one call at a time, so it offers no
    approval for the session.
    """
    text = _question_text(request)
    if len(text) > _QUESTION_LENGTH:
        text = text[: _QUESTION_LENGTH - 1] + '…'
    noun = {'command': 'command', 'write': 'file', 'tool': 'tool call'}[request.action]
    options: list[QuestionOption] = [QuestionOption(label=APPROVE, description='Run it this once.')]
    if not isinstance(request, _ToolCallRequest) and not request.person_only:
        options.append(
            QuestionOption(
                label=APPROVE_SESSION,
                description='Run it with these arguments without asking again.'
                if request.action == 'tool'
                else f'Run it on this {noun} without asking again.',
            )
        )
    options.append(
        QuestionOption(label=DENY, description='Do not run it. Type a reason instead to send it to the model.')
    )
    return AskUserRequest(
        id=request.call.tool_call_id,
        questions=(
            Question(
                header=HEADER,
                question=text,
                options=tuple(options),
            ),
        ),
    )


def call_approval_question(call: ToolCallPart) -> AskUserRequest:
    """A held call `Permissions` does not hold, as a question: approve it once, or deny it; a typed answer denies."""
    text = printable(f'Run {call.tool_name}({call.args_as_json_str()})?')
    if len(text) > _QUESTION_LENGTH:
        text = text[: _QUESTION_LENGTH - 2] + '…?'
    return AskUserRequest(
        id=call.tool_call_id,
        questions=(
            Question(
                header=HEADER,
                question=text,
                options=(
                    QuestionOption(label=APPROVE, description='Run it this once.'),
                    QuestionOption(
                        label=DENY, description='Do not run it. Type a reason instead to send it to the model.'
                    ),
                ),
            ),
        ),
    )


async def ask_call_approvals(
    requests: DeferredToolRequests, approve: Callable[[ToolCallPart], Awaitable[PermissionDecision]]
) -> DeferredToolResults | None:
    """Put each approval in `requests` that `Permissions` does not hold to `approve`, one at a time.

    Those are calls such as a `requires_approval=True` tool's; the ones `Permissions` holds are left to its handler.
    `None` when there is none.
    """
    held = {
        request.call.tool_call_id
        for request in (
            *permission_requests(requests),
            *_tool_call_requests(requests),
            *plain_requests(requests),
            *plan_approval_requests(requests),
        )
    }
    calls = [call for call in requests.approvals if call.tool_call_id not in held]
    if not calls:
        return None
    approvals: dict[str, bool | DeferredToolApprovalResult] = {}
    for call in calls:
        answer = await approve(call)
        if answer.approved:
            approvals[call.tool_call_id] = ToolApproved()
            continue
        message = 'The user denied this tool call, so it did not run.'
        approvals[call.tool_call_id] = ToolDenied(
            f'{message} Their reason: {answer.reason}' if answer.reason else message
        )
    return _answered(approvals)


def shown_in_full(request: PermissionRequest) -> bool:
    """Whether `approval_question` shows all of `request`'s command or path, rather than cutting it."""
    return len(_question_text(request)) <= _QUESTION_LENGTH


def approval_reason(request: PermissionRequest) -> str:
    """Why `request` asks, as the terminal and the web UI show it.

    For a call held for a protected path, what kind of path it matched, without the path, which the question shows
    anyway; for one of `PROTECTED_COMMANDS`, whether it is a `git` or a `pax` one; else that Pax can't show which
    protected file it may change. A managed rule or the managed ceiling, though also for a person only, says its own
    reason.
    """
    if not (request.person_only and request.reason in PROTECTED_REASONS):
        return request.reason
    if request.protected_matches:
        # Without the session's store: the globs only it adds are its settings database's own files.
        return _reasons_by_glob().get(request.protected_matches[0].glob, PROTECTED)
    if request.protected_command is not None:
        return GIT_PROTECTED if request.protected_command in _GIT_COMMANDS else PROTECTED
    return UNCHECKED


def _question_text(request: PermissionRequest) -> str:
    if isinstance(request, _ToolCallRequest):
        return printable(f'{request.reason} Allow this tool call?\n{request.subject}')
    reason = approval_reason(request)
    if isinstance(request, PlainRequest):
        return printable(f'{reason} Run {request.call.tool_name}?\n{request.subject}')
    if request.action == 'command':
        return printable(f'{reason} Run this command?\n{request.subject}')
    if request.action == 'tool':
        return printable(f'{reason} Allow this tool call?\n{request.subject}')
    return printable(f'{reason} Write {request.subject}?')


def decision(response: AskUserResponse) -> PermissionDecision:
    """What the user decided: a declined question denies, and a typed answer denies with it as the reason."""
    answer = response.answers[0] if response.answers and not response.cancelled else None
    if answer is None:
        return PermissionDecision(approved=False)
    if answer.custom_answer is not None:
        return PermissionDecision(approved=False, reason=answer.custom_answer)
    picked = answer.selected[0] if answer.selected else DENY
    return PermissionDecision(approved=picked != DENY, remember=picked == APPROVE_SESSION)


class _Edit(BaseModel):
    old_text: str
    new_text: str


class _Write(BaseModel):
    """The text arguments of `write_file` and `edit_file`, whichever a call has."""

    content: str | None = None
    old_text: str | None = None
    new_text: str | None = None
    replacements: list[_Edit] | None = None


def proposed_diff(request: PermissionRequest) -> str | None:
    """The change a held file write would make, as a unified diff of its arguments; `None` for anything else."""
    if request.action != 'write':
        return None
    try:
        write = _Write.model_validate(request.call.args_as_dict())
    except ValidationError:
        return None
    pairs = [('', write.content)] if write.content is not None else []
    if write.old_text is not None and write.new_text is not None:
        pairs.append((write.old_text, write.new_text))
    pairs += [(edit.old_text, edit.new_text) for edit in write.replacements or ()]
    path = request.subject
    diff = ''.join(
        line
        for old, new in pairs
        for line in difflib.unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True), f'a/{path}', f'b/{path}', n=2
        )
    )
    return diff or None


def printable(text: str) -> str:
    """`text` with only what a question accepts: printable characters, spaces, and line breaks; tabs become spaces."""
    text = text.replace('\t', '    ')
    return ''.join(char for char in text if char == '\n' or char.isprintable() or unicodedata.category(char) == 'Zs')
