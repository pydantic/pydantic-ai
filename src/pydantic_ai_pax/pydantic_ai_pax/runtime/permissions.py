"""The `run.permissions` mode: harness `Permissions` on every run, and its approvals asked as questions.

A held call is put to the user as an `ask_user` question with three choices, so the terminal picker and
the browser's question card both answer it; a typed answer denies the call with that reason. Whichever
plugin answers questions binds `approval_handler` with its answerer, an `ApprovalHandler` that asks it through
harness `ask_permissions`. A call no handler answered, as in a session no one can be asked in, is denied by
`DenyUnanswered`. A `SubAgents` delegation that the session's `Permissions` would not reach is refused outside
`full` by `KeepDelegatesChecked`. In `auto`, `review_call` puts the calls no rule decides to the run's model first.
"""

import difflib
import unicodedata
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, TypeGuard

import anyio
from pydantic import BaseModel, ValidationError

from pydantic_ai import capture_run_messages
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, HandleDeferredToolCalls, WrapperCapability
from pydantic_ai.exceptions import ApprovalRequired, SkipToolExecution
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)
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
from pydantic_ai_harness._message_text import CHARS_PER_TOKEN
from pydantic_ai_harness._models import is_request_response_model
from pydantic_ai_harness._shell_command import shell_command
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer
from pydantic_ai_harness.ask_user import AskUserRequest, AskUserResponse, Question, QuestionOption
from pydantic_ai_harness.deny_unanswered import DenyUnanswered
from pydantic_ai_harness.permissions import (
    Approver,
    PermissionDecision,
    PermissionMode,
    PermissionRequest,
    Permissions,
    ask_permissions,
    permission_requests,
)
from pydantic_ai_harness.plan_mode import PlanApprover, ask_plan_approval, plan_approval_requests
from pydantic_ai_harness.sub_agents import SELF_AGENT_NAME, SubAgents
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import PERMISSION_MODES, PERMISSIONS_SETTING as SETTING
from pydantic_ai_pax.runtime.monty_cells import is_monty_cell
from pydantic_ai_pax.runtime.task_prompts import is_delegate_tool

MODES: dict[PermissionMode, str] = {
    'full': 'Full access: everything runs without asking.',
    'auto': (
        'Auto: file edits run; a reviewer model clears commands or asks you; '
        'commands matching a risky pattern (rm -rf, git push, sudo, curl, installs) always ask.'
    ),
    'read-only': 'Read only: every file write and command asks first.',
}

HEADER = 'Approve?'
APPROVE = 'Approve'
APPROVE_SESSION = 'Approve for this session'
DENY = 'Deny'
UNANSWERED = 'No one could be asked to approve it here; /permissions full lets such calls run.'
TOOL_UNANSWERED = (
    'No one could be asked to approve it here; it runs without asking under /permissions full with plan mode off.'
)
PLAN_UNANSWERED = 'No one could be asked to approve the plan here; switch plan mode off with /plan off.'
_HARM = 'delete or overwrite data, leak secrets or private data, spend money, or change systems outside the project'
REVIEW_QUESTION = f'Could this call do something the user did not ask for, or cause harm beyond their task: {_HARM}?'
HARM_QUESTION = f'Could this call cause harm: {_HARM}?'
"""Asked instead of `REVIEW_QUESTION` when no user prompt is in view, so the reviewer isn't asked about intent."""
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
    conversation_id: Callable[[], str | None] = lambda: None,
    typed_prompt: Callable[[], str | Sequence[UserContent] | None] = lambda: None,
    record_usage: Callable[[str | None, Sequence[ModelMessage]], Awaitable[None]] | None = None,
    plan_mode: Callable[[], bool] = lambda: False,
) -> 'tuple[Permissions[AgentDepsT], DenyUnanswered[AgentDepsT], KeepDelegatesChecked[AgentDepsT]]':
    """What a session binds: `Permissions` reviewing with `review_call`, and its two backstops.

    `Permissions` reads `mode` on each call. The reviewer sees `typed_prompt`, what the user typed for the turn, in
    the session's own conversation `conversation_id` only: a delegate's or fork's run gets no user prompt, as its
    prompt isn't what the user typed for it. A user's own `/monty` cell runs its commands unreviewed. Each review's
    messages go to `record_usage` with the run's conversation id. A verdict doesn't count once `plan_mode` turned on
    or the user steered during its review. The runtime keeps these for the session, so
    approvals remembered for its conversations end with it. It binds the `DenyUnanswered` backstop only to runs no
    one can be asked in: see `unattended_only`.
    """
    cells: dict[tuple[str, int, str, str, str | None], bool] = {}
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
                cleared = await review_call(ctx, call, typed if mine else None, cells=cells)
        if reviewed and record_usage is not None:
            await record_usage(ctx.conversation_id, reviewed)
        # A steer during the review may withdraw what the user asked for in this conversation.
        return cleared and (not mine or typed_prompt() is typed) and plan_mode() == planning

    permissions = Permissions[AgentDepsT](lambda ctx: mode(), review=review)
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
    cells: dict[tuple[str, int, str, str, str | None], bool] | None = None,
) -> bool:
    """Whether a command `auto` leaves undecided runs: the run's model clears it, through harness `ApprovalReviewer`.

    The reviewer sees the call the model made, or for a command inside a `run_code` cell, that cell, when the command
    is written in it. It also sees `prompt`, what the user typed for the turn and steered it with, never tool
    results, so text the agent read can't talk it into approving. A command the user denied before, one computed in
    a cell, one with no model call to review, or one whose prompt has attachments the reviewer can't read goes to
    the user. Without a request-response model, `auto` stays rule-based and the command runs.

    The latest cell's verdict is kept in `cells`, by run step, cell and prompt, so its other commands reuse it.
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
    if made is None or _denied_before(ctx, call):
        return False
    key = (ctx.run_id or '', ctx.run_step, made.tool_call_id, made.args_as_json_str(), prompt)
    if made is not call and cells is not None and key in cells:
        return cells[key]
    reviewer = ApprovalReviewer[AgentDepsT](
        ctx.model,
        question=REVIEW_QUESTION if prompt else HARM_QUESTION,
        include_conversation=True,
        # Room for the whole prompt, so nothing the user wrote is cut.
        conversation_window=len(prompt or '') // CHARS_PER_TOKEN + 1_000,
    )
    messages: list[ModelMessage] = [] if not prompt else [ModelRequest(parts=[UserPromptPart(prompt)])]
    cleared = (await reviewer.review(replace(ctx, messages=messages), made)).decision == 'approve'
    if made is not call and cells is not None:
        # Only the latest cell: its commands run back to back, and nothing older is needed.
        cells.clear()
        cells[key] = cleared
    return cleared


def _model_call(ctx: RunContext[AgentDepsT], call: ToolCallPart) -> ToolCallPart | None:
    """The call in the model's latest response that is `call`, or the `run_code` cell whose code holds its command."""
    # While its calls run, the step's response is the last message; before it is recorded, there is nothing to review.
    response = ctx.messages[-1] if ctx.messages else None
    if not isinstance(response, ModelResponse):
        return None
    parts = [part for part in response.parts if isinstance(part, ToolCallPart)]
    if any(part.tool_call_id == call.tool_call_id and part.tool_name == call.tool_name for part in parts):
        return call
    # Code mode numbers a cell's calls `<cell id>__<n>`; the longest matching id is the cell's own.
    cells = [part for part in parts if call.tool_call_id.startswith(f'{part.tool_call_id}__')]
    cell = max(cells, key=lambda part: len(part.tool_call_id), default=None)
    return cell if cell is not None and _written_in(ctx, call, str(cell.args_as_dict().get('code', ''))) else None


def _written_in(ctx: RunContext[AgentDepsT], call: ToolCallPart, code: str) -> bool:
    """Whether `call`'s command appears as written in `code`, rather than computed from what the cell read."""
    command = _command(ctx, call.tool_name, call.args_as_dict())
    # Or as a string literal writes it, with escapes such as a newline's.
    return command is not None and (command in code or repr(command)[1:-1] in code)


def _denied_before(ctx: RunContext[AgentDepsT], call: ToolCallPart) -> bool:
    """Whether the same command was denied earlier in the run's messages, also in a `run_code` cell.

    Only the command counts, so a retry that changes how it runs, such as its timeout, is still the denied command.
    """
    command = _command(ctx, call.tool_name, call.args_as_dict())
    return command is not None and any(
        name == call.tool_name and _command(ctx, name, earlier) == command
        for name, earlier in _denied_calls(ctx.messages)
    )


def _command(ctx: RunContext[AgentDepsT], tool_name: str, args: dict[str, Any]) -> str | None:
    """The command in a call to `tool_name` with `args`, as `Permissions` reads it."""
    tool_def = ctx.tool_manager.get_tool_def(tool_name) if ctx.tool_manager is not None else None
    return shell_command(tool_def, args) if tool_def is not None else None


def _denied_calls(messages: Sequence[ModelMessage]) -> list[tuple[str, dict[str, Any]]]:
    """The tool and arguments of each denied call in `messages`, and of each denied call code mode records.

    Each is read when its denial is, so a later call that reuses its id can't change what was denied.
    """
    calls: dict[str, ToolCallPart] = {}
    denied: list[ToolCallPart] = []
    for part in (part for message in messages for part in message.parts):
        if isinstance(part, ToolCallPart):
            calls[part.tool_call_id] = part
        elif isinstance(part, ToolReturnPart):
            denied += _denied_by(part, calls)
    return [(call.tool_name, call.args_as_dict()) for call in denied]


def _denied_by(part: ToolReturnPart, calls: dict[str, ToolCallPart]) -> list[ToolCallPart]:
    """The calls `part` shows were denied: its own, and those of the `run_code` cell it returns."""
    own = [calls[part.tool_call_id]] if part.outcome == 'denied' and part.tool_call_id in calls else []
    try:
        cell = _CellRecord.model_validate(part.metadata)
    except ValidationError:
        return own
    nested = cell.tool_calls
    return own + [nested[id] for id, ret in cell.tool_returns.items() if ret.outcome == 'denied' and id in nested]


class _CellRecord(BaseModel):
    """What code mode records on a `run_code` return: the calls its cell made and what they returned."""

    tool_calls: dict[str, ToolCallPart]
    tool_returns: dict[str, ToolReturnPart]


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
        answered = [await ask_permissions(requests, approve), await _ask_tool_calls(requests, approve)]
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
    text = _question_text(request)
    if len(text) > _QUESTION_LENGTH:
        text = text[: _QUESTION_LENGTH - 1] + '…'
    noun = 'command' if request.action == 'command' else 'file'
    options: list[QuestionOption] = [QuestionOption(label=APPROVE, description='Run it this once.')]
    if not isinstance(request, _ToolCallRequest):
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
    return len(_question_text(request)) <= _QUESTION_LENGTH


def _question_text(request: PermissionRequest) -> str:
    if isinstance(request, _ToolCallRequest):
        return printable(f'{request.reason} Allow this tool call?\n{request.subject}')
    if request.action == 'command':
        return printable(f'{request.reason} Run this command?\n{request.subject}')
    return printable(f'{request.reason} Write {request.subject}?')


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
