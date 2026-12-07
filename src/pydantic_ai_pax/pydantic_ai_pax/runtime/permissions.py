"""The `run.permissions` mode: harness `Permissions` on every run, and its approvals asked as questions.

A held call is put to the user as an `ask_user` question with three choices, so the terminal picker and
the browser's question card both answer it; a typed answer denies the call with that reason. Whichever
plugin answers questions binds `approval_handler` with its answerer, an `ApprovalHandler` that asks it through
harness `ask_permissions`. A call no handler answered, as in a session no one can be asked in, is denied by
`DenyUnanswered`. A `SubAgents` delegation that the session's `Permissions` would not reach is refused outside
`full` by `KeepDelegatesChecked`. Outside `full`, every write to a rule file (`run.rule_files`) asks, and is never
remembered.
"""

import difflib
import unicodedata
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass
from pathlib import PurePosixPath
from typing import Any, Literal, TypeGuard

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from pydantic_ai.capabilities import AbstractCapability, AgentCapability, HandleDeferredToolCalls, WrapperCapability
from pydantic_ai.exceptions import ApprovalRequired, SkipToolExecution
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
from pydantic_ai_harness.ask_user import AskUserRequest, AskUserResponse, Question, QuestionOption
from pydantic_ai_harness.deny_unanswered import DenyUnanswered
from pydantic_ai_harness.deny_unanswered._capability import find_deny_unanswered
from pydantic_ai_harness.permissions import (
    Approver,
    PermissionDecision,
    PermissionMode,
    PermissionRequest,
    PermissionRule,
    Permissions,
    ask_permissions,
    permission_requests,
    shell_write_targets,
)
from pydantic_ai_harness.plan_mode import PlanApprover, ask_plan_approval, plan_approval_requests
from pydantic_ai_harness.sub_agents import SELF_AGENT_NAME, SubAgents
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import (
    DEFAULT_RULE_FILES,
    PERMISSION_MODES,
    PERMISSIONS_SETTING as SETTING,
    SETTING_KEYS,
    Settings,
    resolve_settings,
)
from pydantic_ai_pax.config.project_settings import PROJECT_FILES, widens
from pydantic_ai_pax.runtime.task_prompts import is_delegate_tool

MODES: dict[PermissionMode, str] = {
    'full': 'Full access: everything runs without asking.',
    'auto': 'Auto: file edits and commands run; commands that delete, push, install, or reach the network ask first.',
    'read-only': 'Read only: every file write and command asks first.',
}

HEADER = 'Approve?'
RULE_FILE_HEADER = 'Edit a rule file?'
APPROVE = 'Approve'
APPROVE_SESSION = 'Approve for this session'
DENY = 'Deny'
UNANSWERED = 'No one could be asked to approve it here; /permissions full lets such calls run.'
TOOL_UNANSWERED = (
    'No one could be asked to approve it here; it runs without asking under /permissions full with plan mode off.'
)
PLAN_UNANSWERED = 'No one could be asked to approve the plan here; switch plan mode off with /plan off.'
RULE_FILE_UNANSWERED = (
    "`{path}` is a rule file, and editing one needs a person's approval, which no one could give in this session. "
    'Say what you would change instead.'
)
RuleFileKind = Literal['instruction', 'skill', 'agent', 'config']
_RULE_FILE_KINDS: dict[RuleFileKind, str] = {
    'instruction': 'instructs every future session in this project',
    'skill': 'is a skill the agent can load',
    'agent': 'defines a sub-agent the agent can delegate to',
    'config': "is Pax's project config",
}
_RULE_FILE_REASONS: dict[str, RuleFileKind] = {
    f'This rule file {what}.': kind for kind, what in _RULE_FILE_KINDS.items()
}
_RULE_FILE_KEY = 'pax_rule_file'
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


def session_permissions(
    mode: Callable[[], PermissionMode],
    *,
    rule_files: Sequence[str] = DEFAULT_RULE_FILES,
    saved: Callable[[], Settings] = Settings,
) -> 'tuple[Permissions[AgentDepsT], DenyUnanswered[AgentDepsT], KeepDelegatesChecked[AgentDepsT]]':
    """What a session binds: `Permissions` reading `mode` on each call, and its two backstops.

    Outside `full`, writes to `rule_files` ask once per edit; `saved` is your own settings, which say whether a
    project config edit widens what the agent may do. The runtime keeps them for the session, so approvals
    remembered for its conversations end with it. It binds the `DenyUnanswered` backstop only to runs no one can be
    asked in: see `unattended_only`.
    """
    permissions = RuleFilePermissions[AgentDepsT](
        lambda ctx: mode(), rules=rule_file_rules(rule_files, mode), saved=saved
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
                    UNANSWERED if note is None else RULE_FILE_UNANSWERED.format(path=note.paths or held.subject)
                )
            for tool_call in _tool_call_requests(requests):
                results.approvals[tool_call.call.tool_call_id] = ToolDenied(TOOL_UNANSWERED)
            for plan in plan_approval_requests(requests):
                results.approvals[plan.call.tool_call_id] = ToolDenied(PLAN_UNANSWERED)
        return results


def _glob_kind(glob: str) -> RuleFileKind:
    if glob.startswith(tuple(f'{file.parts[0]}/' for file in PROJECT_FILES)):
        return 'config'
    folder = f'/{glob}'
    return 'skill' if '/skills/' in folder else 'agent' if '/agents/' in folder else 'instruction'


def rule_file_rules(globs: Sequence[str], mode: Callable[[], PermissionMode]) -> list[PermissionRule[Any]]:
    """Ask rules for writes to `globs` outside `full`, never remembered; instruction files first, as the strictest."""

    def checked(ctx: RunContext[Any], tool_def: ToolDefinition) -> bool:
        return mode() != 'full'

    return [
        PermissionRule('ask', tools=checked, writes=kind_globs, remember=False, reason=reason)
        for reason, kind in _RULE_FILE_REASONS.items()
        if (kind_globs := [glob for glob in globs if _glob_kind(glob) == kind])
    ]


class _RuleFileNote(BaseModel):
    kind: RuleFileKind
    paths: str
    """The rule files written, as the question names them; empty for a command too complex to split."""
    diff: str | None = None
    widening: list[str] | None = None
    """For project settings, the keys that widen what the agent may do; `None` when that can't be known."""


@dataclass
class RuleFilePermissions(Permissions[AgentDepsT]):
    """`Permissions` that notes, on a held rule-file write, what the question about it shows.

    In an `auto` run no one can be asked in, a project settings edit that only narrows runs instead of being held.
    """

    _: KW_ONLY
    saved: Callable[[], Settings] = Settings
    """Your own settings, which `widens` compares a project config edit against."""

    async def before_tool_execute(
        self, ctx: RunContext[AgentDepsT], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            return await super().before_tool_execute(ctx, call=call, tool_def=tool_def, args=args)
        except ApprovalRequired as held:
            metadata = held.metadata or {}
            held_requests = permission_requests(
                DeferredToolRequests(approvals=[call], metadata={call.tool_call_id: metadata})
            )
            kind = _RULE_FILE_REASONS.get(held_requests[0].reason) if held_requests else None
            if kind is None:
                raise
            unattended = isinstance(find_deny_unanswered(ctx), DenyUnansweredInSession)
            note = await _note(ctx, held_requests[0], kind, self.saved(), preview=not unattended)
            if note.widening == [] and unattended and self.mode_for(ctx) == 'auto':
                return args
            raise ApprovalRequired(metadata={**metadata, _RULE_FILE_KEY: note.model_dump()}) from None


async def _note(
    ctx: RunContext[Any], request: PermissionRequest, kind: RuleFileKind, saved: Settings, *, preview: bool
) -> _RuleFileNote:
    """What a question about a held rule-file write shows; the diff only with `preview`, and when small enough.

    Only an edit of an existing settings file is classified: a new one could shadow another settings file.
    """
    if request.action == 'command':
        return _RuleFileNote(kind=kind, paths=', '.join(shell_write_targets(request.subject) or ()))
    path = request.subject
    current = await _read_inside(ctx, path)
    write = _write(request)
    written = None if write is None or not current else write.applied(current)
    settings = PurePosixPath(path.replace('\\', '/')).parts[-2:] in _SETTINGS_PARTS
    widening = None
    if kind == 'config' and settings and current and written is not None:
        widening = _widening(current, written, saved)
    small = len(current or '') + len(request.call.args_as_json_str()) <= _PREVIEW_LIMIT
    diff = _diff(request, current or '') if preview and small else None
    return _RuleFileNote(kind=kind, paths=path, diff=diff, widening=widening)


async def _read_inside(ctx: RunContext[Any], path: str) -> str | None:
    """The text of `path` inside the working directory, `''` when there is none, or `None` for one outside it."""
    workspace = ctx.workspace
    try:
        root = await workspace.realpath(await workspace.working_dir())
        real = await workspace.realpath(await workspace.resolve(path, base=root))
        if real != root and not real.startswith(workspace.paths.join(root, '')):
            return None
        return await workspace.read_text(real) if await workspace.exists(real) else ''
    except (OSError, UnicodeDecodeError, WorkspaceError):
        return None


_SETTINGS_PARTS = tuple(file.parts for file in PROJECT_FILES)
_PREVIEW_LIMIT = 100_000
"""Characters of file and arguments past which a rule-file question shows the path instead of a diff."""
_SETTINGS_FILE: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])


def _widening(current: str, written: str, saved: Settings) -> list[str] | None:
    """The keys a settings edit changes that could widen what the agent may do; `None` for an invalid result.

    That is a removed key, an unknown one, or a value `widens` over your `saved` settings or over the file's own.
    """
    try:
        old = _SETTINGS_FILE.validate_json(current)
        new = _SETTINGS_FILE.validate_json(written)
        before, _ = (_known(values) for values in (old, new))
    except ValueError:
        return None
    removed = [name for name in old if name not in new]
    changed = [
        name
        for name, value in new.items()
        if (name not in old or old[name] != value)
        and (
            name not in SETTING_KEYS
            or any(widens(SETTING_KEYS[name], value, saved=baseline) for baseline in (saved, before))
        )
    ]
    return removed + changed


def _known(values: dict[str, JsonValue]) -> Settings:
    """The settings a project file holding `values` sets; `ValueError` for an invalid one."""
    return resolve_settings(
        {SETTING_KEYS[name]: value for name, value in values.items() if name in SETTING_KEYS}, stored=True
    )


def _rule_file_note(requests: DeferredToolRequests, request: PermissionRequest) -> _RuleFileNote | None:
    try:
        return _RuleFileNote.model_validate(requests.metadata.get(request.call.tool_call_id, {})[_RULE_FILE_KEY])
    except (KeyError, ValidationError):
        return None


@dataclass(frozen=True, kw_only=True)
class _RuleFileRequest(PermissionRequest):
    """A held rule-file write, with what its question shows."""

    note: _RuleFileNote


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


_TOOL_APPROVAL_KEY = 'pax_tool_approval'


class _ToolApprovalMetadata(BaseModel):
    reason: str


class _ToolCallRequest(PermissionRequest):
    """A Pax plugin tool call held via `require_tool_approval` and answered through `approval_handler`."""


def require_tool_approval(reason: str) -> ApprovalRequired:
    """Hold a non-shell/non-write tool call for Pax's approval handler. Internal to built-ins, not plugin API."""
    return ApprovalRequired(metadata={_TOOL_APPROVAL_KEY: _ToolApprovalMetadata(reason=reason).model_dump()})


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
    return any(_is_approval_handler(capability) for capability in supplied if is_capability(capability))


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


def _is_approval_handler(capability: AbstractCapability[AgentDepsT]) -> bool:
    if isinstance(capability, ApprovalHandler):
        return True
    return isinstance(capability, WrapperCapability) and _is_approval_handler(capability.wrapped)


def approval_question(request: PermissionRequest) -> AskUserRequest:
    """`request` as a question: approve once, approve for the session, or deny; a typed answer denies with it."""
    text = approval_text(request)
    if len(text) > _QUESTION_LENGTH:
        text = text[: _QUESTION_LENGTH - 1] + '…'
    noun = 'command' if request.action == 'command' else 'file'
    options: list[QuestionOption] = [QuestionOption(label=APPROVE, description='Run it this once.')]
    if request.remember and not isinstance(request, _ToolCallRequest):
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
    """Whether `approval_question` shows all of `request`'s command or path, rather than cutting it."""
    return len(approval_text(request)) <= _QUESTION_LENGTH


def approval_text(request: PermissionRequest) -> str:
    """The whole text of `approval_question` about `request`, before it is cut to fit."""
    if isinstance(request, _RuleFileRequest):
        return printable(_rule_file_text(request))
    if isinstance(request, _ToolCallRequest):
        return printable(f'{request.reason} Allow this tool call?\n{request.subject}')
    if request.action == 'command':
        return printable(f'{request.reason} Run this command?\n{request.subject}')
    return printable(f'{request.reason} Write {request.subject}?')


def _rule_file_text(request: _RuleFileRequest) -> str:
    note = request.note
    what = f'`{note.paths}`' if note.paths else 'a rule file'
    lines = [
        f'The agent wants to change {what}, which {_RULE_FILE_KINDS[note.kind]}. '
        'Approve only if you want this as a standing instruction:'
    ]
    if note.widening:
        keys = ', '.join(f'`{key}`' for key in note.widening)
        lines.append(f'Keys that widen what the agent may do ({keys}) still wait for `/project approve`.')
    elif note.widening == []:
        lines.append('This only narrows what the agent may do.')
    lines.append(f'```diff\n{note.diff}```' if note.diff else f'```\n{request.subject}\n```')
    return '\n'.join(lines)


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

    def pairs(self, current: str = '') -> list[tuple[str, str]]:
        """Old and new text for each change, a whole-file write's against `current`."""
        pairs = [(current, self.content)] if self.content is not None else []
        if self.old_text is not None and self.new_text is not None:
            pairs.append((self.old_text, self.new_text))
        return pairs + [(edit.old_text, edit.new_text) for edit in self.replacements or ()]

    def applied(self, current: str) -> str | None:
        """The file after the write, or `None` when an edit's old text isn't in `current` exactly once."""
        if self.content is not None:
            return self.content
        for old, new in self.pairs():
            if current.count(old) != 1:
                return None
            current = current.replace(old, new)
        return current


def _write(request: PermissionRequest) -> _Write | None:
    try:
        return _Write.model_validate(request.call.args_as_dict())
    except ValidationError:
        return None


def proposed_diff(request: PermissionRequest) -> str | None:
    """The change a held file write would make, as a unified diff of its arguments; `None` for anything else."""
    if isinstance(request, _RuleFileRequest):
        return request.note.diff
    return _diff(request) if request.action == 'write' else None


def _diff(request: PermissionRequest, current: str = '') -> str | None:
    write = _write(request)
    if write is None:
        return None
    pairs = write.pairs(current)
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
