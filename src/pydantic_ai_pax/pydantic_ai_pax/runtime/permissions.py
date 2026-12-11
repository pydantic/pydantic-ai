"""The `run.permissions` mode: harness `Permissions` on every run, and its approvals asked as questions.

A held call is put to the user as an `ask_user` question with three choices, so the terminal picker and
the browser's question card both answer it; a typed answer denies the call with that reason. Whichever
plugin answers questions binds `approval_handler` with its answerer, an `ApprovalHandler` that asks it through
harness `ask_permissions`. A call no handler answered, as in a session no one can be asked in, is denied by
`DenyUnanswered`. A `SubAgents` delegation that the session's `Permissions` would not reach is refused outside
`full` by `KeepDelegatesChecked`. Outside `full`, a change to Pax's own settings always asks, and a write to a
rule file (`run.rule_files`) asks wherever it happens: see `protected_paths`.
"""

import copy
import difflib
import glob
import inspect
import shlex
import unicodedata
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import Any, Literal, TypeGuard

from pydantic import BaseModel, ValidationError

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
from pydantic_ai.messages import ToolCallPart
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
from pydantic_ai.workspaces import WorkspaceError
from pydantic_ai_harness._capability_tree import capabilities_of_type
from pydantic_ai_harness.ask_user import AskUser, AskUserRequest, AskUserResponse, Question, QuestionOption
from pydantic_ai_harness.deny_unanswered import DenyUnanswered
from pydantic_ai_harness.permissions import (
    DEFAULT_ASK_COMMANDS,
    Approver,
    PermissionDecision,
    PermissionMode,
    PermissionRequest,
    PermissionRule,
    Permissions,
    ask_permissions,
    permission_requests,
)
from pydantic_ai_harness.permissions._rules import command_matches as _command_matches, command_write_targets
from pydantic_ai_harness.plan_mode import PlanApprover, ask_plan_approval, plan_approval_requests, plan_mode_guards
from pydantic_ai_harness.sub_agents import SELF_AGENT_NAME, SubAgents
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import DEFAULT_RULE_FILES, PERMISSION_MODES, PERMISSIONS_SETTING as SETTING
from pydantic_ai_pax.config.project_settings import PROJECT_FILES
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.paths import DIRECTORY_NAME, LEGACY_DIRECTORY_NAME, config_dir
from pydantic_ai_pax.plugins.process_plugins import handled_session
from pydantic_ai_pax.runtime.task_prompts import is_delegate_tool

MODES: dict[PermissionMode, str] = {
    'full': 'Full access: everything runs without asking.',
    'auto': (
        'Auto: file edits and commands run; commands that delete, push, install, or reach the network ask first, '
        "changes to Pax's own settings and rule files always ask, and run_code gets the workspace read-only."
    ),
    'read-only': 'Read only: every file write and command asks first.',
}

HEADER = 'Approve?'
RULE_FILE_HEADER = 'Edit a rule file?'
APPROVE = 'Approve'
APPROVE_SESSION = 'Approve for this session'
DENY = 'Deny'
UNANSWERED = 'No one could be asked to approve it here; /permissions full lets such calls run.'
RULE_FILE_UNANSWERED = (
    "{paths} changes a rule file, and editing one needs a person's approval, which no one could give in this session. "
    'Say what you would change instead.'
)
RuleFileKind = Literal['instruction', 'skill', 'agent', 'custom']
_RULE_FILE_KINDS: dict[RuleFileKind, str] = {
    'instruction': 'instructs every future session in this project',
    'skill': 'is a skill the agent can load',
    'agent': 'defines a sub-agent the agent can delegate to',
    'custom': 'steers future sessions in this project',
}
_DEFAULT_GLOBS = frozenset(glob.lower() for glob in DEFAULT_RULE_FILES)
_RULE_FILE_KEY = 'pax_rule_file'
_PREVIEW_LIMIT = 100_000
"""Characters of file and arguments past which a rule-file question shows the path instead of a diff."""
_COMMAND_LIMIT = 65536
"""Characters of a held command past which its question doesn't look for rule files, as `Permissions` doesn't."""
_LISTED_LIMIT = 10
"""Rule files a command's question names at most."""
PROTECTED = "This may change Pax's own settings or a rule file, which only you can approve."
"""The reason a call `Permissions` holds for `protected_paths` or `PROTECTED_COMMANDS` gives in its question."""
RULE_FILE_REASON = 'This changes a rule file, which only you can approve.'

_PROGRAMS = ('pax', 'pydantic-ai-pax', 'clai2', 'pydantic-clai2', 'pydantic_ai_pax', 'pydantic_clai2')
"""The names `pax` runs under: its commands, the deprecated ones, and their modules for `python -m`."""

PROTECTED_COMMANDS = (
    *(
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
        )
    ),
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
"""The `pax` subcommands that change its settings, and the `git` commands that change hooks or remotes without naming
`.git/config`, which ask outside `full` like a write to them."""
TOOL_UNANSWERED = (
    'No one could be asked to approve it here; it runs without asking under /permissions full with plan mode off.'
)
PLAN_UNANSWERED = 'No one could be asked to approve the plan here; switch plan mode off with /plan off.'
_QUESTION_LENGTH = 500
"""What an `ask_user` question may hold; a longer command is cut, so the terminal prints it in full first."""


def permissions_command(context: CommandContext, args: list[str]) -> str:
    """Show this session's permission mode, or set it; a running turn's next tool call follows it."""
    if len(args) > 1 or (args and args[0] not in PERMISSION_MODES):
        raise ValueError(f'Usage: /permissions [{"|".join(PERMISSION_MODES)}]')
    if args:
        context.set_setting([SETTING, args[0]])
        return f'Permissions: {MODES[context.settings.permissions]}'
    choices = '\n'.join(f'  /permissions {mode}  {text}' for mode, text in MODES.items())
    return f'Permissions: {MODES[context.settings.permissions]}\n{choices}'


ASK_COMMANDS = (*DEFAULT_ASK_COMMANDS, r'\bplaywright\s+install\b')
"""The harness's `'auto'` asks, plus the Chromium installer the `browser` plugin suggests."""


def protected_paths(store: SettingsStore | None = None) -> tuple[str, ...]:
    """Globs for Pax's own settings, which the agent may not change without asking outside `full`.

    The user's Pax folder (its settings database, credential files, and plugins folder) under its name and its
    name before the rename, the `store`'s settings database and plugins folder when they are elsewhere, every
    project's `.pax/` and `.clai/` folders, the user's Git config files, and every repository's `.git/hooks/` and
    Git config files, each as written and resolved.
    """
    # Both names whichever `config_dir` returns, as a folder under the other one would be used on the next start.
    folder = config_dir()
    directories = [folder.with_name(DIRECTORY_NAME), folder.with_name(LEGACY_DIRECTORY_NAME)]
    if store is not None:
        directories.append(store.plugins_dir)
    # Git reads these too: `core.hooksPath` set in one points every repository's hooks at any folder.
    directories += [Path.home() / '.gitconfig', folder.parent / 'git' / 'config']
    patterns = [form for directory in directories for form in _spellings(directory)]
    if store is not None:
        # The database's `-wal`, `-shm`, and `-journal` files too.
        patterns += [f'{form}*' for form in _spellings(store.path)]
    patterns += [*(file.parent.name for file in PROJECT_FILES), '.git/hooks']
    # `core.hooksPath` in a repository's config can point its hooks at any folder, around `.git/hooks/`; a linked
    # worktree's own config, with `extensions.worktreeConfig`, is in `.git/worktrees/<name>/`.
    patterns += ['.git/config', '.git/config.worktree', '.git/worktrees/*/config.worktree']
    return tuple(dict.fromkeys(patterns))


def _spellings(path: Path) -> list[str]:
    """`path` as written and with its links resolved, escaped for a glob."""
    return list(dict.fromkeys(glob.escape(str(form)) for form in (path.absolute(), path.resolve())))


def session_permissions(
    mode: Callable[[], PermissionMode],
    *,
    store: SettingsStore | None = None,
    rule_files: Sequence[str] = DEFAULT_RULE_FILES,
) -> 'tuple[Permissions[AgentDepsT], DenyUnanswered[AgentDepsT], KeepDelegatesChecked[AgentDepsT]]':
    """What a session binds: `Permissions` reading `mode` on each call, and its two backstops.

    Outside `full`, `Permissions` asks before every change to `protected_paths(store)` and every
    `PROTECTED_COMMANDS` command. The runtime keeps them for the session, so approvals remembered for its
    conversations end with it. It binds the `DenyUnanswered` backstop only to runs no one can be asked in: see
    `unattended_only`.
    """
    permissions = RuleFilePermissions[AgentDepsT](
        lambda ctx: mode(),
        ask_commands=ASK_COMMANDS,
        protected_paths=protected_paths(store),
        protected_write_paths=rule_files,
        protected_commands=PROTECTED_COMMANDS,
        rule_files=rule_files,
    )
    return (
        permissions,
        DenyUnansweredInSession[AgentDepsT](),
        KeepDelegatesChecked[AgentDepsT](permissions=permissions),
    )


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
                note = _rule_file_note(requests, held)
                results.approvals[held.call.tool_call_id] = ToolDenied(
                    UNANSWERED if note is None else RULE_FILE_UNANSWERED.format(paths=_listed(note.paths))
                )
            for tool_call in _tool_call_requests(requests):
                results.approvals[tool_call.call.tool_call_id] = ToolDenied(TOOL_UNANSWERED)
            for plan in plan_approval_requests(requests):
                results.approvals[plan.call.tool_call_id] = ToolDenied(PLAN_UNANSWERED)
        return results


class _RuleFileNote(BaseModel):
    kind: RuleFileKind
    paths: list[str]
    """The rule files the call changes, as written in it."""
    diff: str | None = None


@dataclass(frozen=True, kw_only=True)
class _RuleFileRequest(PermissionRequest):
    """A held edit of a rule file, with what its question shows."""

    note: _RuleFileNote


@dataclass(kw_only=True)
class RuleFilePermissions(Permissions[AgentDepsT]):
    """`Permissions` that notes, on a held edit of a rule file, which files it changes and the diff to show."""

    rule_files: Sequence[str] = ()
    """Globs for the rule files, matched at any depth, a folder with everything in it."""

    async def after_tool_validate(
        self, ctx: RunContext[AgentDepsT], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        try:
            return await super().after_tool_validate(ctx, call=call, tool_def=tool_def, args=args)
        except ApprovalRequired as held:
            metadata = held.metadata or {}
            [request] = permission_requests(
                DeferredToolRequests(approvals=[call], metadata={call.tool_call_id: metadata})
            )
            note = await _note(ctx, request, self.rule_files, self.protected_paths, self.protected_commands)
            if note is None:
                raise
            raise ApprovalRequired(metadata={**metadata, _RULE_FILE_KEY: note.model_dump()}) from None


async def _note(
    ctx: RunContext[Any],
    request: PermissionRequest,
    globs: Sequence[str],
    others: Sequence[str],
    protected: Sequence[str],
) -> _RuleFileNote | None:
    """What the question about a held call shows, when it changes a rule file; the diff only when small enough."""
    posix = ctx.workspace.platform != 'windows'
    if request.action == 'command':
        return _command_note(request.subject, globs, others, protected, posix=posix)
    path = request.subject
    kind = _kind(path, globs)
    if kind is None:
        # Only a link whose own spelling matches nothing is resolved: a symlink to a rule file counts as one.
        real = await _realpath(ctx, path)
        kind = _kind(real, globs) if real else None
        if kind is None:
            return None
        current_path = real or path
    else:
        # Reading the current contents goes through where the path leads, usually itself resolved.
        current_path = await _realpath(ctx, path) or path
    current = await _current(ctx, current_path)
    if current is None or len(current) + len(request.call.args_as_json_str()) > _PREVIEW_LIMIT:
        return _RuleFileNote(kind=kind, paths=[path])
    return _RuleFileNote(kind=kind, paths=[path], diff=_diff(request, current))


def _command_note(
    command: str,
    globs: Sequence[str],
    others: Sequence[str],
    protected: Sequence[str],
    *,
    posix: bool,
) -> _RuleFileNote | None:
    """The rule files `command` names; none when it also names another protected path or a protected command."""
    if len(command) > _COMMAND_LIMIT or _matches_protected(command, protected, posix=posix):
        return None
    # Only a write target can change a rule file, so only those name the files the question lists.
    targets = dict.fromkeys(_write_targets(command, posix=posix))
    if any(_matched(word, others) for word in targets):
        return None
    matched: list[tuple[str, RuleFileKind]] = [(word, kind) for word in targets if (kind := _kind(word, globs))]
    # List in command order, as the destination came first among the targets for a copy into a folder.
    matched.sort(key=lambda item: command.find(item[0]))
    return _RuleFileNote(kind=matched[0][1], paths=[word for word, _ in matched[:_LISTED_LIMIT]]) if matched else None


def _write_targets(command: str, *, posix: bool) -> list[str]:
    """The paths `command` writes, best effort, as the harness finds them; every word when it cannot tell."""
    if not posix:
        return _words(command, posix=posix)
    targets = command_write_targets(command)
    return _words(command, posix=posix) if targets is None else targets


def _matches_protected(command: str, rules: Sequence[str], *, posix: bool) -> bool:
    """Whether `command` matches one of the protected command strings, as `Permissions` matches its own."""
    protected = [PermissionRule('ask', command=rule) for rule in rules]
    return _command_matches(protected, command, posix=posix)


def _kind(path: str, globs: Sequence[str]) -> RuleFileKind | None:
    """The kind of rule file `path` is, by the first of `globs` matching it; `custom` for a glob not in the defaults."""
    if (matched := _matched(path, globs)) is None:
        return None
    if matched not in _DEFAULT_GLOBS:
        return 'custom'
    parts = PurePosixPath(matched).parts
    return 'skill' if 'skills' in parts else 'agent' if 'agents' in parts else 'instruction'


def _matched(path: str, globs: Sequence[str]) -> str | None:
    """The first of `globs`, folded, matching `path`, its end, or a folder it is in.

    Matched as `Permissions.protected_paths` is, case-insensitively with `*` crossing `/`; a `path` with wildcards,
    as a command's word may be, also matches a glob it could expand to, by its last name.
    """
    location = path.replace('\\', '/').lower().rstrip('/') or '/'
    names = (location, location.rpartition('/')[2]) if any(char in location for char in '*?[') else ()
    for pattern in globs:
        folded = pattern.lower().rstrip('/')
        # A folder holding a glob, as `.claude/` holds `.claude/skills`, counts too: a copy into it may land there.
        parents = [folded.rpartition('/')[0]] if '/' in folded else []
        forms = (
            folded,
            f'{folded}/*',
            f'*/{folded}',
            f'*/{folded}/*',
            *parents,
            *(f'*/{parent}' for parent in parents),
        )
        if any(fnmatchcase(location, form) for form in forms) or any(fnmatchcase(folded, name) for name in names):
            return folded
    return None


def _words(command: str, *, posix: bool) -> list[str]:
    """`command`'s words, split at whitespace and shell operators as the shell would, best effort."""
    lexer = shlex.shlex(command, posix=posix, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        return [word.strip('\'"') for word in lexer]
    except ValueError:
        return command.split()


async def _realpath(ctx: RunContext[Any], path: str) -> str | None:
    """Where `path` leads, with its links resolved against the working directory."""
    workspace = ctx.workspace
    try:
        root = await workspace.realpath(await workspace.working_dir())
        return await workspace.realpath(await workspace.resolve(path, base=root))
    except (OSError, WorkspaceError):
        return None


async def _current(ctx: RunContext[Any], real: str) -> str | None:
    """The text at `real` to diff against: `''` for a new file or one outside the working directory.

    `None` when it exists but can't be read, or is too large to show, which is checked before reading it.
    """
    workspace = ctx.workspace
    try:
        root = await workspace.realpath(await workspace.working_dir())
        inside = real == root or real.startswith(workspace.paths.join(root, ''))
        if not (inside and await workspace.exists(real)):
            return ''
        size = (await workspace.stat(real)).size
        return None if size is None or size > _PREVIEW_LIMIT else await workspace.read_text(real)
    except (OSError, UnicodeDecodeError, WorkspaceError):
        return None


def _rule_file_note(requests: DeferredToolRequests, request: PermissionRequest) -> _RuleFileNote | None:
    try:
        return _RuleFileNote.model_validate(requests.metadata.get(request.call.tool_call_id, {})[_RULE_FILE_KEY])
    except (KeyError, ValidationError):
        return None


def _listed(paths: Sequence[str]) -> str:
    return ', '.join(f'`{path}`' for path in paths)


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

    A call uploading a file from outside the workspace is held in every mode.

    Internal to built-ins (`cdp_browser`, `browser`, `macroscope`).
    """

    capability_id: str
    permission_mode: Callable[[], str]
    reason: str
    """Why a held call needs approval, shown on the approval card."""
    check_available: Callable[[], Awaitable[str | None]] | None = None
    """Availability check run on capability load; `None` skips the check."""
    outside_uploads: Callable[[ValidatedToolArgs], Awaitable[Sequence[str]]] | None = None
    """The files a call uploads from outside the workspace, which are held for approval in every mode."""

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
        elif tool_def.capability_id == self.capability_id and not ctx.tool_call_approved:
            if self.outside_uploads is not None and (outside := await self.outside_uploads(args)):
                raise require_tool_approval(
                    'Uploads files from outside the workspace, which the page can send to any site it may reach: '
                    + ', '.join(outside)
                )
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
    """The action label for the web UI approval card: `'tool'` for built-in tool-call holds, else `request.action`.

    Internal to built-ins, not part of the `pydantic_ai_pax.plugins` contract.
    """
    return 'tool' if isinstance(request, _ToolCallRequest) else request.action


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


def _tool_call_denial(reason: str | None) -> str:
    message = 'The user denied this tool call, so it did not run.'
    return f'{message} Their reason: {reason}' if reason else message


async def _ask_tool_calls(requests: DeferredToolRequests, approve: Approver) -> DeferredToolResults | None:
    """Put each call held with `require_tool_approval` to `approve`, one at a time; `None` when there is none."""
    held = _tool_call_requests(requests)
    if not held:
        return None
    approvals: dict[str, bool | DeferredToolApprovalResult] = {}
    for request in held:
        chosen = await approve(request)
        approvals[request.call.tool_call_id] = (
            ToolApproved() if chosen.approved else ToolDenied(_tool_call_denial(chosen.reason))
        )
    return DeferredToolResults(approvals=approvals)


def approval_handler(approve: Approver, *, approve_plan: PlanApprover | None = None) -> ApprovalHandler[AgentDepsT]:
    """Answer the calls `Permissions`, `require_tool_approval` and, when given, `PlanMode` hold.

    Other deferred calls are left to later handlers.
    """

    async def ask(ctx: RunContext[AgentDepsT], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
        del ctx, token

        async def approve_noted(request: PermissionRequest) -> PermissionDecision:
            note = _rule_file_note(requests, request)
            return await approve(request if note is None else _RuleFileRequest(**vars(request), note=note))

        answered = [await ask_permissions(requests, approve_noted), await _ask_tool_calls(requests, approve)]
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

    A change to Pax's own settings (`request.person_only`) is approved one call at a time, so it offers no
    approval for the session.
    """
    text = _question_text(request)
    if len(text) > _QUESTION_LENGTH:
        text = text[: _QUESTION_LENGTH - 1] + '…'
    noun = 'command' if request.action == 'command' else 'file'
    options: list[QuestionOption] = [QuestionOption(label=APPROVE, description='Run it this once.')]
    if not isinstance(request, _ToolCallRequest) and not request.person_only:
        options.append(
            QuestionOption(label=APPROVE_SESSION, description=f'Run it on this {noun} without asking again.')
        )
    options.append(
        QuestionOption(label=DENY, description='Do not run it. Type a reason instead to send it to the model.')
    )
    return AskUserRequest(
        id=request.call.tool_call_id,
        questions=(
            Question(
                header=RULE_FILE_HEADER if isinstance(request, _RuleFileRequest) else HEADER,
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
    return DeferredToolResults(approvals=approvals)


def shown_in_full(request: PermissionRequest) -> bool:
    """Whether `approval_question` shows all of `request`'s command or path, rather than cutting it.

    A rule file's diff never is: the picker cuts its question to a few rows.
    """
    diff = isinstance(request, _RuleFileRequest) and request.note.diff
    return not diff and len(_question_text(request)) <= _QUESTION_LENGTH


def approval_reason(request: PermissionRequest) -> str:
    """Why `request` asks, as the terminal and the web UI show it: `RULE_FILE_REASON` or `PROTECTED` for a person's."""
    if isinstance(request, _RuleFileRequest):
        return RULE_FILE_REASON
    return PROTECTED if request.person_only else request.reason


def held_text(request: PermissionRequest) -> str:
    """What the terminal prints in full before a question that cuts it: a rule file's whole question, else the subject."""
    return _question_text(request) if isinstance(request, _RuleFileRequest) else request.subject


def _question_text(request: PermissionRequest) -> str:
    if isinstance(request, _RuleFileRequest):
        note = request.note
        shown = f'```diff\n{note.diff}```' if note.diff else f'```\n{request.subject}\n```'
        return printable(
            f'The agent wants to change {_listed(note.paths)}, which {_RULE_FILE_KINDS[note.kind]}. '
            f'Approve only if you want this as a standing instruction:\n{shown}'
        )
    if isinstance(request, _ToolCallRequest):
        return printable(f'{request.reason} Allow this tool call?\n{request.subject}')
    reason = approval_reason(request)
    if request.action == 'command':
        return printable(f'{reason} Run this command?\n{request.subject}')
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
    """The change a held file write would make, as a unified diff; `None` for anything else.

    A rule file's whole-file write is diffed against the current file, any other against an empty one.
    """
    if isinstance(request, _RuleFileRequest):
        return request.note.diff
    return _diff(request) if request.action == 'write' else None


def _diff(request: PermissionRequest, current: str = '') -> str | None:
    try:
        write = _Write.model_validate(request.call.args_as_dict())
    except ValidationError:
        return None
    pairs = [(current, write.content)] if write.content is not None else []
    if write.old_text is not None and write.new_text is not None:
        pairs.append((write.old_text, write.new_text))
    pairs += [(edit.old_text, edit.new_text) for edit in write.replacements or ()]
    path = request.subject
    diff = ''.join(
        line if line.endswith('\n') else f'{line}\n'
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
