"""Ask before tool calls that write files or run commands, by permission mode and rules."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, MutableSet, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import Any, Literal, NamedTuple, cast

from opentelemetry.trace import NoOpTracer, get_current_span
from pydantic import BaseModel, ValidationError

from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.exceptions import ApprovalRequired, SkipToolExecution, UserError
from pydantic_ai.messages import ModelMessage, ToolCallPart, ToolReturn, ToolReturnPart
from pydantic_ai.tools import (
    AgentDepsT,
    DeferredToolApprovalResult,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    ToolApproved,
    ToolDefinition,
    ToolDenied,
    matches_tool_selector,
)
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool
from pydantic_ai_harness._ipython_code_mode_kinds import IPYTHON_RUN_CODE_KIND
from pydantic_ai_harness._shell_command import shell_command, shell_command_arg
from pydantic_ai_harness._warn import warn_deferred_control
from pydantic_ai_harness.file_system._events import FileOperation
from pydantic_ai_harness.file_system._tool_kinds import (
    COPY_FILE_KIND,
    CREATE_DIRECTORY_KIND,
    DELETE_FILE_KIND,
    EDIT_FILE_KIND,
    MOVE_FILE_KIND,
    WRITE_FILE_KIND,
    WRITE_TOOL_KINDS,
    written_paths,
)
from pydantic_ai_harness.file_system._toolset import FileSystemToolset, creates_parents, parents_to_create
from pydantic_ai_harness.permissions._protected import (
    ProtectedMatch,
    command_locations,
    command_names_variable,
    protected_matches,
    working_dir,
    write_locations,
)
from pydantic_ai_harness.permissions._rules import (
    COMMAND_LIMIT,
    PermissionRule,
    PermissionRuleSpec,
    PermissionVerdict,
    command_matches,
    decide,
)

PermissionMode = Literal['full', 'auto', 'read-only']
"""How much the agent may do without asking.

- `'full'`: every call runs without asking.
- `'auto'`: file writes, commands, and IPython cells run, except commands and cells matching
  `Permissions.ask_commands` and changes to `Permissions.protected_paths`.
- `'read-only'`: every file write, command, and IPython cell asks first, and `CodeMode`'s `'read-write'` mounts
  are read-only.
"""

_STRICTNESS: dict[PermissionMode, int] = {'full': 0, 'auto': 1, 'read-only': 2}


PermissionAction = Literal['command', 'write']
"""What a call that asks would do: run a shell command or an IPython cell, or write a file."""

_WHAT: dict[PermissionAction, str] = {'command': 'command', 'write': 'file write'}

DEFAULT_ASK_COMMANDS: tuple[str, ...] = (
    r'\brm\s+(-\S*[rRf]|--recursive\b|--force\b)',
    r'\bgit\s+push\b',
    r'\bgit\s+(reset\s+--hard|clean)\b',
    r'\bsudo\b',
    r'\b(curl|wget|ssh|scp|sftp|rsync|ftp|telnet|nc|ncat)\b',
    r'\b(pip3?|npm|pnpm|yarn|gem|cargo|brew|apt|apt-get)\s+(install|add)\b',
    r'\buv\s+(add|pip\s+install|tool\s+install)\b',
    r'\b(mkfs|dd)\b',
)
"""Regular expressions for the commands `'auto'` asks about: forced or recursive deletes, `git push` and
history rewrites, `sudo`, network clients, and package installs. Each is searched for anywhere in the command."""

_PROTECTED_REASONS: dict[PermissionAction, str] = {
    'command': 'This command may change a protected path, so only a person can approve it.',
    'write': 'This file write changes a protected path, so only a person can approve it.',
}


class _Asked(BaseModel):
    action: PermissionAction
    subject: str
    reason: str
    person_only: bool = False
    operation: FileOperation | None = None
    creates: tuple[str, ...] | None = None
    """The directories the call creates, which an approval of `subject` alone doesn't cover.

    `None` when the call can't create any that a `create_directory` rule covers: no `create_parents`, or no such rule.
    Then an approval records nothing about directories, as before `create_parents` existed.
    """
    protected_matches: tuple[ProtectedMatch, ...] = ()


class _PersonOnly(BaseModel):
    person_only: bool = False


class _PersonOnlyMetadata(BaseModel):
    """The `person_only` flag of a call `Permissions` holds, whether as a `PermissionRequest` or a plain approval."""

    permissions: _PersonOnly


class _Decision(NamedTuple):
    verdict: PermissionVerdict
    source: Literal['rule', 'protected', 'mode', 'approved', 'remembered']
    asked: _Asked | None = None
    reason: str | None = None
    action: PermissionAction | None = None
    """What a denied call would have done, `None` for a call that runs no command and writes no file."""
    managed: bool = False
    """Whether one of `managed_rules` decided the call, so only a person may approve it."""

    @property
    def person_only(self) -> bool:
        return self.managed or (self.asked is not None and self.asked.person_only)


class _AskedMetadata(BaseModel):
    """What `Permissions` attaches to a call it holds, read back by `permission_requests`."""

    permissions: _Asked


ApprovedBy = Literal['person', 'agent']
"""Who gave an approval: a person, or an agent, such as an `ApprovalReviewer`'s model or code answering on its own."""


class _Approval(BaseModel):
    approved_by: ApprovedBy
    remember: bool = False
    creates: tuple[str, ...] | None = None
    """The directories the approved request said a file write creates; `None` when it said nothing about them."""


class _ApprovalMetadata(BaseModel):
    """What an approval records in its call's metadata, read back by `Permissions` and `approved_by`."""

    approval: _Approval


class _Remembered(BaseModel):
    conversation_id: str | None
    subject: str
    creates: tuple[str, ...] = ()


class _RememberedMetadata(BaseModel):
    """What `Permissions` attaches to the return of a call remembered inside a durable run, read back from history."""

    permissions: _Remembered


class RememberedApproval(NamedTuple):
    """A call approved with `remember=True`: the same tool on the same subject runs unasked in its conversation."""

    conversation_id: str | None
    """The conversation the approval holds for."""

    tool_name: str
    """The tool approved."""

    subject: str
    """The command, or the path written, approved."""

    creates: tuple[str, ...] = ()
    """The directories the call creates, as `PermissionRequest.creates`: the approval holds only for those."""


@dataclass(frozen=True, kw_only=True)
class PermissionRequest:
    """A call `Permissions` holds until a person approves it."""

    call: ToolCallPart
    """The call waiting for approval, with the arguments it will run with."""

    action: PermissionAction
    """Whether the call runs a command or writes a file."""

    subject: str
    """The command, or the path written: `'"source" -> "destination"'`, each quoted as a JSON string, for a move,
    which removes its source, and for a copy, whose content comes from it. Followed by `creates`, as in
    `'out/report.txt (creates "out")'`, when the call creates directories."""

    reason: str
    """Why the current mode or a rule asks about this call, for the person deciding."""

    person_only: bool = False
    """Only a person may approve this call: an `ApprovalReviewer` skips it and no session approval covers it.

    `Permissions` sets it for a call that changes one of its `protected_paths` or runs one of its `protected_commands`.
    """

    operation: FileOperation | None = None
    """The change a `'write'` makes, such as `'delete'`, `'move'` or `'copy'`, so a prompt can name it; `None` for a
    command."""

    creates: tuple[str, ...] = ()
    """The missing parent directories a write creates, when a `create_directory` rule asks about them.

    An approval answered through `ask_permissions` covers only these: if the call needs to create another by the
    time it runs, it is asked about again. A remembered approval holds only for the same file and directories.
    """

    protected_matches: tuple[ProtectedMatch, ...] = ()
    """The `protected_paths` this call matched, each with the location it matched, in the order found.

    Empty for a call held for another reason, for one of `protected_commands`, for a command whose paths can't be
    checked, which counts as protected, or for one naming an environment variable, which may hold a secret.
    """


@dataclass(frozen=True, kw_only=True)
class PermissionDecision:
    """The answer to one `PermissionRequest`."""

    approved: bool
    """Run the call, or send the model a denial instead."""

    remember: bool = False
    """With `approved`, also run this tool on the same subject without asking, for the rest of the conversation."""

    reason: str | None = None
    """When denied, the person's reason, sent to the model with the denial."""


Approver = Callable[[PermissionRequest], Awaitable[PermissionDecision]]
"""Asks a person about one `PermissionRequest`, such as with a prompt in a UI."""


@dataclass
class Permissions(AbstractCapability[AgentDepsT]):
    """Ask before file writes and shell commands by permission mode, and allow, ask, or deny tool calls by rule.

    A call the mode asks about raises [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired], so it
    joins the run's deferred approval flow: a
    [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] whose handler is
    `approval_ask(approver)` puts it to a person inside the run, and without a handler the run ends with
    it in its [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output.

    `rules` decide calls to any tool before the mode does: a matching `'allow'` rule runs the call, `'ask'`
    holds it, and `'deny'` refuses it with a `ToolReturnPart` whose `outcome` is `'denied'`, even when it was
    approved. Calls no rule matches follow the mode.

    The mode checks file writes, the `FileSystem` tools `write_file`, `edit_file`, `create_directory`, and the
    opt-in `delete_file`, `move_file`, and `copy_file`, and the ACP editor's `write_file`, recognized by their tool
    kind whatever they are named, and commands, the tools whose metadata declares `code_arg_language='shell'` and a
    `code_arg_name`, as the `Shell` tools that take a command do, and `IPythonCodeMode`'s `run_code` cells,
    recognized by their tool kind. In `'read-only'`, `CodeMode`'s `'read-write'` mounts are read-only, as `PlanMode`
    makes them, since their writes can't be asked about. Sub-agents' runs this capability does not reach are not
    checked: pass it in `SubAgents(shared_capabilities=[...])`.

    `mode` can be a function of the run context. It is read on every call, so a mode changed during a run
    applies from the run's next call.

    Outside `'full'`, a call that changes one of `protected_paths`, or runs one of `protected_commands`, always
    asks, whatever the rules allow, and an `ApprovalReviewer` leaves it to the person. Writes through a `CodeMode`
    mount and the code of an IPython cell aren't checked against them.

    `max_mode` and `managed_rules` are limits set by whoever configures the agent for the people who run it,
    such as an organization's managed settings: `mode` and `rules`, which the person running it may choose,
    can't loosen them. Every `'deny'`, managed or not, is checked before any `'ask'`, so approving a call
    never runs one a rule denies. A call held by a managed rule or by `max_mode` is `person_only`, like a
    protected change.
    """

    mode: PermissionMode | Callable[[RunContext[AgentDepsT]], PermissionMode] = 'full'
    """The permission mode, or a function returning it for a run."""

    _: KW_ONLY

    rules: Sequence[PermissionRule[AgentDepsT]] = ()
    """Rules that allow, ask about, or deny matching calls, checked before the mode."""

    max_mode: PermissionMode | Callable[[RunContext[AgentDepsT]], PermissionMode] = 'full'
    """The widest mode `mode` may take, or a function returning it for a run: a wider `mode` acts as this one.

    It is checked on its own, before the `'ask'` rules in `rules` and before `mode`: only an `'allow'` in
    `managed_rules` skips the blanket ask of a `'read-only'` `max_mode`, so an `'allow'` in `rules` doesn't lift
    a call over it. What it asks about is `person_only`.
    """

    managed_rules: Sequence[PermissionRule[AgentDepsT]] = ()
    """Rules checked before `rules`, which `rules`, approvals and the mode can't loosen.

    A managed `'deny'` refuses a call even when it was approved. A managed `'ask'` holds a call even when a rule
    allows it, and only a person may approve it (`person_only`). A managed `'allow'` skips the blanket ask of a
    `'read-only'` `max_mode`, but not a `'deny'` or `'ask'` in `rules`, a stricter `mode`, or `protected_paths`.
    A command longer than `COMMAND_LIMIT` is refused while any managed `'deny'` applies to commands, since it is
    too long to check against one.
    """

    ask_commands: Sequence[str] = DEFAULT_ASK_COMMANDS
    """Regular expressions for the commands and IPython cells `'auto'` asks about, searched for anywhere in the command
    or in the cell's whole code, Python included, so a name such as `dd` matches too."""

    protected_paths: Sequence[str] = ()
    """Globs for paths only a person may approve a change to, such as the agent's own settings.

    Outside `'full'`, a file write to a matching path asks, and so does a command naming one in any word, a
    redirection target included, unless it only runs programs that read files, such as `cat` or `grep`. A rule's
    allow does not let either run, a rule's deny still refuses it, and an `ApprovalReviewer` leaves it to the
    person, who approves each such call on its own: `PermissionDecision(remember=True)` is ignored for it. A glob
    is matched against the path resolved against the working directory, and a relative glob also
    against its end, so `'.git/hooks'` covers every repository's hooks. A glob that matches a folder also covers
    everything in it, as in `.gitignore`. Case is ignored. Commands are checked best effort, by their words,
    split as the shell would: a path a command builds at run time, such as with `cd` first, is not seen.

    A command that can't be checked asks, such as one over 64 KiB; the Protected paths section of the permissions
    docs lists every case. Writes through a `CodeMode` mount and the code of an IPython cell aren't checked.
    """

    protected_commands: Sequence[str] = ()
    """Shell commands, as words like an ask rule's `PermissionRule.command`, held like a change to a protected path.

    Use it for a program that changes what `protected_paths` protects, such as the agent's own settings CLI.
    """

    remembered: MutableSet[RememberedApproval] = field(
        default_factory=set[RememberedApproval], repr=False, compare=False
    )
    """Calls approved with `remember=True`, which run without asking.

    The caller owns it: pass one to share it, bound it, or drop it with the conversation it is for. It is
    in-process memory, so inside a durable workflow or flow it is not used: approvals are remembered in the
    message history instead, in the metadata of the approved call's `ToolReturnPart`.
    """

    _patterns: tuple[re.Pattern[str], ...] = field(init=False, repr=False, compare=False)
    _protected_rules: tuple[PermissionRule[AgentDepsT], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Compile `ask_commands` and `protected_commands`, so a bad one fails when the capability is built."""
        warn_deferred_control('Permissions', self.defer_loading)
        try:
            self._patterns = tuple(re.compile(pattern) for pattern in self.ask_commands)
        except re.error as error:
            raise UserError(f'Permissions.ask_commands has an invalid pattern: {error}') from error
        self._protected_rules = tuple(PermissionRule[AgentDepsT]('ask', command=c) for c in self.protected_commands)

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Return the stable name used in agent specs."""
        return 'Permissions'

    @classmethod
    def from_spec(
        cls,
        mode: PermissionMode = 'full',
        *,
        rules: Sequence[PermissionRuleSpec] = (),
        max_mode: PermissionMode = 'full',
        managed_rules: Sequence[PermissionRuleSpec] = (),
        ask_commands: Sequence[str] = DEFAULT_ASK_COMMANDS,
        protected_paths: Sequence[str] = (),
        protected_commands: Sequence[str] = (),
        id: str | None = None,
        description: str | None = None,
        defer_loading: bool = False,
    ) -> Permissions[AgentDepsT]:
        """Build the serializable configuration: fixed modes, and rules as mappings of `PermissionRule` fields."""
        return cls(
            mode,
            rules=[PermissionRule[AgentDepsT](**rule) for rule in rules],
            max_mode=max_mode,
            managed_rules=[PermissionRule[AgentDepsT](**rule) for rule in managed_rules],
            ask_commands=ask_commands,
            protected_paths=protected_paths,
            protected_commands=protected_commands,
            id=id,
            description=description,
            defer_loading=defer_loading,
        )

    def mode_for(self, ctx: RunContext[AgentDepsT]) -> PermissionMode:
        """The permission mode for `ctx`'s run, as it stands now: `mode`, held to `max_mode`."""
        return _stricter(*self._modes(ctx))

    def _modes(self, ctx: RunContext[AgentDepsT]) -> tuple[PermissionMode, PermissionMode]:
        """`mode` and `max_mode` as they stand now, each function read once."""
        return _read(self.mode, ctx), _read(self.max_mode, ctx)

    def requires_read_only_mounts(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Downgrade `CodeMode`'s `'read-write'` mounts in `'read-only'` mode, as their writes can't be asked about."""
        return self.mode_for(ctx) == 'read-only'

    async def after_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        """Hold a call for a person as soon as its arguments are valid, when only a person may approve it.

        This is before core defers a tool registered with `requires_approval=True`, and before any
        `before_tool_execute` hook asks, so whichever mechanism defers the call, its request says that only
        a person may approve it: a protected change, a managed `'ask'`, or a hold of `max_mode`.
        """
        if ctx.tool_call_approved or not _holds_for_a_person(self):
            return args
        decision = await self._decide(ctx, *self._modes(ctx), tool_def=tool_def, args=args)
        # A denied call is left to `before_tool_execute`, which refuses it.
        if decision.verdict == 'ask' and decision.person_only:
            raise _refusal(decision)
        return args

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        """Refuse a call a rule denies, and hold one asked about until it is approved, unless remembered."""
        # Decide again rather than reuse what `after_tool_validate` decided: core validates every call in a model
        # response before running any, and an earlier call can change the workspace in between (a symlink into a
        # protected folder, then a write through it), so the protected check has to read the workspace now.
        person, ceiling = self._modes(ctx)
        decision = await self._decide(ctx, person, ceiling, tool_def=tool_def, args=args)
        mode = _stricter(person, ceiling)
        decision = self._settle(ctx, call.tool_name, decision)
        _trace(ctx, mode, decision)
        if decision.verdict == 'allow':
            return args
        raise _refusal(decision)

    def _settle(self, ctx: RunContext[AgentDepsT], tool_name: str, decision: _Decision) -> _Decision:
        """Allow a call asked about that was approved, remembering it if asked to, or was remembered before."""
        asked = decision.asked
        if decision.verdict != 'ask':
            return decision
        person_only = decision.person_only
        if ctx.tool_call_approved:
            return self._settle_approved(ctx, tool_name, decision)
        # A protected change is approved one call at a time: no remembered approval covers it.
        if asked is not None and not person_only and self._remembered(ctx, tool_name, asked):
            return decision._replace(verdict='allow', source='remembered')
        return decision

    def _settle_approved(self, ctx: RunContext[AgentDepsT], tool_name: str, decision: _Decision) -> _Decision:
        """Allow an approved call asked about, remembering it if asked to, unless the approval doesn't cover it."""
        asked = decision.asked
        person_only = decision.person_only
        if person_only and (by := approved_by(ctx.tool_call_metadata)) != 'person':
            # An agent's approval leaves the call for a person; one recording no one is refused, so it ends
            # visibly instead of being asked about again and again.
            return decision if by == 'agent' else decision._replace(verdict='deny', source='approved')
        approval = _approval(ctx.tool_call_metadata)
        shown = None if approval is None else approval.creates
        if asked is not None and shown is not None and not set(asked.creates or ()) <= set(shown):
            # The call now creates a directory the person wasn't shown, such as one removed meanwhile.
            return decision
        if (
            asked is not None
            and not person_only
            and not ctx.durability.active
            and approval is not None
            and approval.remember
        ):
            self.remembered.add(RememberedApproval(ctx.conversation_id, tool_name, asked.subject, asked.creates or ()))
        return decision._replace(verdict='allow', source='approved')

    def _remembered(self, ctx: RunContext[AgentDepsT], tool_name: str, asked: _Asked) -> bool:
        if ctx.durability.active:
            # In-process memory would not survive a replay or a move to another worker; history does.
            remembered = _Remembered(
                conversation_id=ctx.conversation_id, subject=asked.subject, creates=asked.creates or ()
            )
            return _remembered_in(ctx.messages, remembered, tool_name)
        return RememberedApproval(ctx.conversation_id, tool_name, asked.subject, asked.creates or ()) in self.remembered

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        """Inside a durable run, record a call approved with `remember=True` in its `ToolReturnPart`'s metadata."""
        if not (ctx.tool_call_approved and ctx.durability.active and _remember(ctx.tool_call_metadata)):
            return result
        asked = (await self._decide(ctx, *self._modes(ctx), tool_def=tool_def, args=args)).asked
        if asked is None or asked.person_only or _nests_tool_return(result):
            return result
        tool_return = cast(ToolReturn[Any], result) if isinstance(result, ToolReturn) else ToolReturn[Any](result)
        existing: object = {} if tool_return.metadata is None else tool_return.metadata
        if not isinstance(existing, dict) or 'permissions' in existing:
            return tool_return
        remembered = _RememberedMetadata(
            permissions=_Remembered(
                conversation_id=ctx.conversation_id, subject=asked.subject, creates=asked.creates or ()
            )
        )
        dumped = remembered.model_dump(mode='json', exclude_defaults=True)
        return replace(tool_return, metadata={**existing, **dumped})

    async def _decide(
        self,
        ctx: RunContext[AgentDepsT],
        person: PermissionMode,
        ceiling: PermissionMode,
        *,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> _Decision:
        """Whether the rules, protected paths, or mode allow, ask about, or deny this call, before approvals and memory."""
        command = shell_command(tool_def, args)
        posix = ctx.workspace.platform != 'windows'
        managed, rule, creates = await self._rules(ctx, tool_def=tool_def, args=args, command=command, posix=posix)
        subject = _subject(tool_def, args, command)
        # Every deny before any ask: a person approving a managed ask must not run a call a rule denies.
        action = None if subject is None else subject[0]
        if managed is not None and managed.verdict == 'deny':
            return _Decision('deny', 'rule', reason=managed.reason, action=action, managed=True)
        if rule is not None and rule.verdict == 'deny':
            return _Decision('deny', 'rule', reason=rule.reason, action=action)
        if managed is not None and managed.verdict == 'ask':
            asked = _rule_asks(managed, subject, tool_def, creates, managed=True)
            return _Decision('ask', 'rule', asked, managed.reason, managed=True)
        if (
            _stricter(person, ceiling) != 'full'
            and (protected := await self._protected(ctx, tool_def, args, subject, creates, posix=posix)) is not None
        ):
            return _Decision('ask', 'protected', protected, protected.reason)
        # The ceiling before the person's own ask rules, so one of theirs can't drop its hold for a person only. Each
        # layer's own allow skips only its own mode's blanket ask.
        held = self._mode_asks(
            ceiling,
            tool_def=tool_def,
            args=args,
            command=command,
            allowed=managed is not None,
            creates=creates,
            ceiling=True,
        )
        if held is not None:
            return _Decision('ask', 'mode', held, held.reason)
        if rule is not None and rule.verdict == 'ask':
            return _Decision('ask', 'rule', _rule_asks(rule, subject, tool_def, creates), rule.reason)
        asked = self._mode_asks(
            person, tool_def=tool_def, args=args, command=command, allowed=rule is not None, creates=creates
        )
        if asked is not None:
            return _Decision('ask', 'mode', asked, asked.reason)
        allowing = rule or managed
        return _Decision('allow', 'mode') if allowing is None else _Decision('allow', 'rule', reason=allowing.reason)

    async def _rules(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        command: str | None,
        posix: bool,
    ) -> tuple[PermissionRule[AgentDepsT] | None, PermissionRule[AgentDepsT] | None, tuple[str, ...] | None]:
        """The managed rule and the rule deciding a call, and the parent directories it creates that either covers."""
        # A managed deny inside quotes stays a deny: the person it restricts mustn't approve their way past it.
        managed, managed_creates = await _decided(
            ctx, self.managed_rules, tool_def=tool_def, args=args, command=command, posix=posix, strict=True
        )
        rule, creates = await _decided(ctx, self.rules, tool_def=tool_def, args=args, command=command, posix=posix)
        # Whichever rules cover the directories the call creates, they are part of what is asked about.
        return managed, rule, creates if creates is not None else managed_creates

    async def _protected(
        self,
        ctx: RunContext[AgentDepsT],
        tool_def: ToolDefinition,
        args: dict[str, Any],
        subject: tuple[PermissionAction, str] | None,
        creates: tuple[str, ...] | None,
        *,
        posix: bool,
    ) -> _Asked | None:
        if subject is None or (matched := await self._protects(ctx, tool_def, args, subject, posix=posix)) is None:
            return None
        action, text = subject
        operation = _OPERATIONS.get(tool_def.tool_kind) if action == 'write' else None
        return _Asked(
            action=action,
            subject=text,
            reason=_PROTECTED_REASONS[action],
            person_only=True,
            operation=operation,
            creates=creates,
            protected_matches=matched,
        )

    async def _protects(
        self,
        ctx: RunContext[AgentDepsT],
        tool_def: ToolDefinition,
        args: dict[str, Any],
        subject: tuple[PermissionAction, str],
        *,
        posix: bool,
    ) -> tuple[ProtectedMatch, ...] | None:
        """The `protected_paths` a protected file write or command matched, `None` when it isn't protected.

        Empty for one of `protected_commands`, a command that can't be checked and so counts as protected, or one
        naming a variable, whose value, maybe a secret, the request's metadata would otherwise hold.
        """
        action, text = subject
        if not (self.protected_paths or self.protected_commands):
            return None
        if action == 'command' and (
            # Too long to check in reasonable time: it counts as protected.
            len(text) > COMMAND_LIMIT or command_matches(self._protected_rules, text, posix=posix)
        ):
            return ()
        if not self.protected_paths:
            return None
        durable = ctx.durability.active
        if action == 'write':
            written = await _written_locations(ctx, tool_def, args)
            found = protected_matches(written, self.protected_paths, posix=posix)
        else:
            cwd = await working_dir(ctx.workspace)
            # Inside a durable run, expanding `~` or a variable from this process's environment could decide
            # differently on replay: such a command counts as protected.
            locations = await command_locations(ctx.workspace, text, cwd=cwd, posix=posix, expand=not durable)
            found = (
                None
                if locations is None
                else protected_matches(
                    locations, self.protected_paths, posix=posix, pattern=True, home=not durable, cwd=cwd
                )
            )
            # This process's `os.path.expandvars` reads `%X%` on a Windows host, whatever the workspace.
            if found and command_names_variable(text, posix=posix):
                return ()
        return () if found is None else tuple(found) or None

    def _mode_asks(
        self,
        mode: PermissionMode,
        *,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        command: str | None,
        allowed: bool,
        creates: tuple[str, ...] | None,
        ceiling: bool = False,
    ) -> _Asked | None:
        """What the mode asks about a call; a rule's allow skips read-only's blanket ask, not `ask_commands`.

        With `ceiling`, `mode` is `max_mode`, so what it asks about is for a person only.
        """
        if mode == 'full':
            return None
        label = f'The maximum permission mode, {mode!r},' if ceiling else f'{mode.capitalize()} mode'
        if tool_def.tool_kind in WRITE_TOOL_KINDS:
            # The `FileSystem` tools only reach files inside their root, so `'auto'` lets them write. The ACP editor's
            # `write_file` has the same kind but its reach is the client's, and `'auto'` lets it write too.
            subject = _written(tool_def, args)
            if mode == 'read-only' and not allowed and subject is not None:
                return _Asked(
                    action='write',
                    subject=subject,
                    reason=f'{label} asks before every file write.',
                    person_only=ceiling,
                    operation=_OPERATIONS.get(tool_def.tool_kind),
                    creates=creates,
                )
            return None
        what = 'command'
        if tool_def.tool_kind == IPYTHON_RUN_CODE_KIND.id and isinstance(code := args.get('code'), str):
            # A cell can write files and run `!` shell lines, so it asks as a command does.
            command, what = code, 'IPython cell'
        if command is None:
            return None
        if mode == 'read-only' and not allowed:
            reason = f'{label} asks before every {what}.'
            return _Asked(action='command', subject=command, reason=reason, person_only=ceiling)
        if any(pattern.search(command) for pattern in self._patterns):
            reason = f'{label} asks before {what}s that delete, push, install, or reach the network.'
            return _Asked(action='command', subject=command, reason=reason, person_only=ceiling)
        return None


def _stricter(person: PermissionMode, ceiling: PermissionMode) -> PermissionMode:
    return max(person, ceiling, key=_STRICTNESS.__getitem__)


def _read(
    mode: PermissionMode | Callable[[RunContext[AgentDepsT]], PermissionMode], ctx: RunContext[AgentDepsT]
) -> PermissionMode:
    return mode(ctx) if callable(mode) else mode


async def _decided(
    ctx: RunContext[AgentDepsT],
    rules: Sequence[PermissionRule[AgentDepsT]],
    *,
    tool_def: ToolDefinition,
    args: dict[str, Any],
    command: str | None,
    posix: bool,
    strict: bool = False,
) -> tuple[PermissionRule[AgentDepsT] | None, tuple[str, ...] | None]:
    """The rule among `rules` deciding a call, or `None` when none applies; see `decide` for `strict`.

    Also the parent directories the call creates, when a `create_directory` rule among `rules` applies to them, and
    `None` when the call can't create any such rule covers.
    """
    applying = [rule for rule in rules if await matches_tool_selector(rule.tools, ctx, tool_def)]
    rule = decide(
        applying, command=command, command_arg=shell_command_arg(tool_def), args=args, posix=posix, strict=strict
    )
    rule = _strictest_of(rule, _strictest_endpoint_rule(applying, tool_def, args, posix=posix))
    creates: tuple[str, ...] | None = None
    if (parent := await _parent_rule(ctx, rules, tool_def, args, posix=posix)) is not None:
        # Whichever rule decides, the directories are part of what is asked about, so an approval of the file
        # alone, or of other directories, doesn't cover them.
        parent_rule, creates = parent[0], tuple(parent[1])
        rule = _strictest_of(rule, parent_rule)
    return rule, creates


def _strictest_of(
    rule: PermissionRule[AgentDepsT] | None, other: PermissionRule[AgentDepsT] | None
) -> PermissionRule[AgentDepsT] | None:
    """`other` if its verdict is stricter than `rule`'s, else `rule`."""
    if other is not None and (rule is None or _VERDICT_RANK[other.verdict] > _VERDICT_RANK[rule.verdict]):
        return other
    return rule


async def _parent_rule(
    ctx: RunContext[AgentDepsT],
    rules: Sequence[PermissionRule[AgentDepsT]],
    tool_def: ToolDefinition,
    args: dict[str, Any],
    *,
    posix: bool,
) -> tuple[PermissionRule[AgentDepsT] | None, list[str]] | None:
    """The rule among `rules` that denies or asks about creating a missing parent of the file a write, move or copy makes.

    With `create_parents`, `FileSystem` creates those directories without a `create_directory` call, so that
    tool's rules are applied to each of them here, with a reason naming the directory. Returns the rule, if one
    denies or asks, and the parents the call would create; `None` when the check doesn't apply: no
    `create_parents`, or no such rule. The workspace is only checked when it does.
    """
    name = _PARENT_CREATING_ARGS.get(tool_def.tool_kind)
    if name is None or not isinstance(path := args.get(name), str):
        return None
    if (found := _calling_file_system(ctx, tool_def)) is None:
        return None
    file_system, directory_def = found
    if not creates_parents(file_system):
        return None
    directory_rules = [
        rule
        for rule in rules
        if rule.verdict != 'allow' and await matches_tool_selector(rule.tools, ctx, directory_def)
    ]
    if not directory_rules:
        return None
    # Only the parents `FileSystem` would create: none without `create_parents`, or for a path it refuses.
    parents = await parents_to_create(file_system, ctx.workspace, path)
    return _strictest_parent_rule(directory_rules, parents, posix=posix), parents


_PARENT_CREATING_ARGS: dict[str | None, str] = {
    WRITE_FILE_KIND.id: 'path',
    MOVE_FILE_KIND.id: 'destination',
    COPY_FILE_KIND.id: 'destination',
}
"""The argument naming the file written, for each `FileSystem` tool that can create missing parent directories."""

_TRANSFER_ARGS: dict[str | None, tuple[str, str]] = {
    MOVE_FILE_KIND.id: ('source', 'destination'),
    COPY_FILE_KIND.id: ('source', 'destination'),
}
"""The arguments naming the two files a move or copy touches, which ask and deny rules on `path` also cover."""

_VERDICT_RANK: dict[PermissionVerdict, int] = {'allow': 0, 'ask': 1, 'deny': 2}

_OPERATIONS: dict[str | None, FileOperation] = {
    WRITE_FILE_KIND.id: 'write',
    EDIT_FILE_KIND.id: 'edit',
    CREATE_DIRECTORY_KIND.id: 'create_directory',
    DELETE_FILE_KIND.id: 'delete',
    MOVE_FILE_KIND.id: 'move',
    COPY_FILE_KIND.id: 'copy',
}
"""The change each `FileSystem` write tool makes, for the approval prompt."""


def _strictest_endpoint_rule(
    rules: Sequence[PermissionRule[AgentDepsT]], tool_def: ToolDefinition, args: dict[str, Any], *, posix: bool
) -> PermissionRule[AgentDepsT] | None:
    """The ask or deny rule on `path` that applies to either file a move or copy touches; `None` for another call.

    Such a rule protects a file from the tools that take a `path`, and would otherwise match neither `source` nor
    `destination`, so a copy could read the file and a move replace it. An allow rule isn't applied this way:
    allowing a `path` doesn't allow moving or copying it.
    """
    names = _TRANSFER_ARGS.get(tool_def.tool_kind, ())
    path_rules = [rule for rule in rules if rule.verdict != 'allow' and 'path' in rule.args]
    paths = [path for name in names if isinstance(path := args.get(name), str)]
    return _strictest_path_rule(path_rules, paths, posix=posix, doing='') if path_rules else None


def _strictest_parent_rule(
    rules: Sequence[PermissionRule[AgentDepsT]], parents: Sequence[str], *, posix: bool
) -> PermissionRule[AgentDepsT] | None:
    """The first rule denying any of `parents`, else the first asking about one, with a reason naming it."""
    return _strictest_path_rule(rules, parents, posix=posix, doing='creating ')


def _strictest_path_rule(
    rules: Sequence[PermissionRule[AgentDepsT]], paths: Sequence[str], *, posix: bool, doing: str
) -> PermissionRule[AgentDepsT] | None:
    """The first rule denying any of `paths`, each matched as `path`, else the first asking about one, naming it."""
    asked: PermissionRule[AgentDepsT] | None = None
    for path in paths:
        rule = decide(rules, command=None, command_arg=None, args={'path': path}, posix=posix)
        if rule is None:
            continue
        rule = replace(rule, reason=rule.reason or f'A permission rule applies to {doing}{path!r}.')
        if rule.verdict == 'deny':
            return rule
        asked = asked or rule
    return asked


def _shown(asked: _Asked) -> str:
    """The subject a request shows: `asked.subject`, naming the directories the call creates too."""
    if not asked.creates:
        return asked.subject
    created = ', '.join(json.dumps(parent, ensure_ascii=False) for parent in asked.creates)
    return f'{asked.subject} (creates {created})'


def _calling_file_system(
    ctx: RunContext[Any], tool_def: ToolDefinition
) -> tuple[FileSystemToolset[Any], ToolDefinition] | None:
    """The `FileSystem` toolset handling a call, with its own `create_directory` tool; `None` for another tool.

    That tool, whatever it is named, not another `FileSystem`'s: its rules are the ones for the directories the
    call creates. A `FileSystem` without one gets a definition named `create_directory`.
    """
    tools = {} if ctx.tool_manager is None else ctx.tool_manager.tools or {}
    if (calling := tools.get(tool_def.name)) is None or (file_system := _file_system_of(calling)) is None:
        return None
    directory_def = next(
        (
            tool.tool_def
            for tool in tools.values()
            if tool.tool_def.tool_kind == CREATE_DIRECTORY_KIND.id and _file_system_of(tool) is file_system
        ),
        ToolDefinition(name='create_directory', tool_kind=CREATE_DIRECTORY_KIND.id),
    )
    return file_system, directory_def


def _file_system_of(tool: ToolsetTool[Any]) -> FileSystemToolset[Any] | None:
    """The `FileSystem` toolset a tool comes from, through any wrapper, such as a prefix; `None` for another tool."""
    found: list[FileSystemToolset[Any]] = []

    def visit(toolset: AbstractToolset[Any]) -> None:
        if isinstance(toolset, FileSystemToolset):
            found.append(toolset)

    tool.toolset.apply(visit)
    return found[0] if found else None


def _subject(
    tool_def: ToolDefinition, args: dict[str, Any], command: str | None
) -> tuple[PermissionAction, str] | None:
    """Whether a call runs a command or writes a file, and which; `None` for any other call."""
    if command is not None:
        return 'command', command
    if (written := _written(tool_def, args)) is not None:
        return 'write', written
    return None


def _written(tool_def: ToolDefinition, args: dict[str, Any]) -> str | None:
    """The path a file write changes, or `'"source" -> "destination"'` for a move or copy; `None` for any other call.

    A copy's source is part of it, so a remembered copy doesn't approve copying another file to the same path.
    """
    paths = written_paths(tool_def.tool_kind, args)
    if paths is None:
        return None
    if tool_def.tool_kind == COPY_FILE_KIND.id and isinstance(source := args.get('source'), str):
        paths = (source, *paths)
    if len(paths) == 1:
        return paths[0]
    # Quoted as JSON strings, so no two moves or copies share a subject, and with it a remembered approval, even
    # when a path holds ` -> `.
    return ' -> '.join(json.dumps(path, ensure_ascii=False) for path in paths)


async def _written_locations(ctx: RunContext[Any], tool_def: ToolDefinition, args: dict[str, Any]) -> list[str]:
    """Where the paths a file write changes land: a move's source, which it removes, and destination, too."""
    locations: list[str] = []
    for path in written_paths(tool_def.tool_kind, args) or ():
        locations += await write_locations(ctx.workspace, path)
    return locations


def _rule_asks(
    rule: PermissionRule[Any],
    subject: tuple[PermissionAction, str] | None,
    tool_def: ToolDefinition,
    creates: tuple[str, ...] | None,
    *,
    managed: bool = False,
) -> _Asked | None:
    """What a rule asks about a call that runs a command or writes a file; `None` for any other call.

    A managed rule's ask is for a person only.
    """
    if subject is None:
        return None
    source = 'A managed permission rule' if managed else 'A permission rule'
    reason = rule.reason or f'{source} asks before this {_WHAT[subject[0]]}.'
    operation = _OPERATIONS.get(tool_def.tool_kind) if subject[0] == 'write' else None
    return _Asked(
        action=subject[0],
        subject=subject[1],
        reason=reason,
        person_only=managed,
        operation=operation,
        creates=creates,
    )


_UNRECORDED = (
    "Only a person may approve this call, and its approval doesn't record that a person gave it, so it did not run."
)
"""Why a `person_only` call approved without `approval_metadata('person')` is refused."""


def _refusal(decision: _Decision) -> SkipToolExecution | ApprovalRequired:
    """The exception that refuses a call `decision` denies, or holds one it asks about."""
    asked, reason = decision.asked, decision.reason
    if decision.verdict == 'deny' and decision.source == 'approved':
        return SkipToolExecution(ToolDenied(_UNRECORDED))
    if decision.verdict == 'deny':
        what = 'tool call' if decision.action is None else _WHAT[decision.action]
        source = 'A managed permission rule' if decision.managed else 'A permission rule'
        message = f'{source} denied this {what}, so it did not run. Do not retry it.'
        return SkipToolExecution(ToolDenied(f'{message} Reason: {reason}' if reason else message))
    if asked is None:
        # Not a command or file write, so it takes the plain approval flow, like `requires_approval=True`.
        metadata: dict[str, Any] = {'reason': reason} if reason else {}
        if decision.managed:
            metadata |= _PersonOnlyMetadata(permissions=_PersonOnly(person_only=True)).model_dump()
        return ApprovalRequired(metadata=metadata or None)
    return ApprovalRequired(metadata=_AskedMetadata(permissions=asked).model_dump())


def _trace(ctx: RunContext[AgentDepsT], mode: PermissionMode, decision: _Decision) -> None:
    """Record the decision on the open `execute_tool` span; the reason only with `trace_include_content`."""
    span = get_current_span()
    if isinstance(ctx.tracer, NoOpTracer) or not span.is_recording():
        return
    span.set_attributes(
        {'permissions.decision': decision.verdict, 'permissions.source': decision.source, 'permissions.mode': mode}
    )
    if decision.reason is not None and ctx.trace_include_content:
        span.set_attribute('permissions.reason', decision.reason)


def _nests_tool_return(result: object) -> bool:
    """Whether `result` is a list holding a `ToolReturn`, which core rejects with a clear error."""
    return isinstance(result, list) and any(isinstance(item, ToolReturn) for item in cast(list[object], result))


def _remembered_in(messages: Sequence[ModelMessage], remembered: _Remembered, tool_name: str) -> bool:
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.tool_name == tool_name:
                try:
                    if _RememberedMetadata.model_validate(part.metadata).permissions == remembered:
                        return True
                except ValidationError:
                    continue
    return False


def person_only_request(metadata: object) -> bool:
    """Whether a deferred call's metadata says `Permissions` holds it for a person only to approve."""
    try:
        return _PersonOnlyMetadata.model_validate(metadata).permissions.person_only
    except ValidationError:
        return False


def _holds_for_a_person(permissions: Permissions[Any]) -> bool:
    """Whether `permissions` can hold a call that only a person may approve.

    Protected paths and commands, managed rules, and a `max_mode` other than `'full'` can; a `max_mode` function
    counts too, since what it returns isn't known until a call.
    """
    return bool(permissions.protected_paths or permissions.protected_commands or permissions.managed_rules) or (
        permissions.max_mode != 'full'
    )


def approval_metadata(approved_by: ApprovedBy, *, remember: bool = False) -> dict[str, Any]:
    """The `DeferredToolResults.metadata` entry for an approved call, recording who approved it.

    A `person_only` call runs only on an approval recorded as `'person'`. With `remember`, `Permissions` also runs
    the same tool on the same subject without asking, for the rest of the conversation.
    """
    return _ApprovalMetadata(approval=_Approval(approved_by=approved_by, remember=remember)).model_dump(
        exclude_none=True
    )


def approved_by(metadata: object) -> ApprovedBy | None:
    """Who approved a call, from its metadata, such as `ctx.tool_call_metadata`; `None` when it doesn't record it."""
    approval = _approval(metadata)
    return None if approval is None else approval.approved_by


def _approval(metadata: object) -> _Approval | None:
    try:
        return _ApprovalMetadata.model_validate(metadata).approval
    except ValidationError:
        return None


def _remember(metadata: object) -> bool:
    approval = _approval(metadata)
    return approval is not None and approval.remember


def permission_requests(requests: DeferredToolRequests) -> list[PermissionRequest]:
    """The approvals in `requests` that `Permissions` holds, in order; approvals others asked for are left out."""
    found: list[PermissionRequest] = []
    for call in requests.approvals:
        try:
            asked = _AskedMetadata.model_validate(requests.metadata.get(call.tool_call_id)).permissions
        except ValidationError:
            continue
        found.append(
            PermissionRequest(
                call=call,
                action=asked.action,
                subject=_shown(asked),
                reason=asked.reason,
                person_only=asked.person_only,
                operation=asked.operation,
                creates=asked.creates or (),
                protected_matches=asked.protected_matches,
            )
        )
    return found


def _asked_creates(requests: DeferredToolRequests, call_id: str) -> tuple[str, ...] | None:
    """The directories the held call `call_id` was asked about creating.

    `None` when it can't create any a rule covers.
    """
    return _AskedMetadata.model_validate(requests.metadata[call_id]).permissions.creates


async def ask_permissions(requests: DeferredToolRequests, approver: Approver) -> DeferredToolResults | None:
    """Put each call `Permissions` holds in `requests` to `approver`, one at a time; `None` when it holds none.

    Call it from the handler of a [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]
    capability, or pass `approval_ask(approver)` to one as its handler. Approvals other capabilities asked
    for are left for the next handler. `approver` must be a person's answer: each approval is recorded as the person's (see
    `approval_metadata`).
    """
    asked = permission_requests(requests)
    if not asked:
        return None
    approvals: dict[str, bool | DeferredToolApprovalResult] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for request in asked:
        decision = await approver(request)
        call_id = request.call.tool_call_id
        if not decision.approved:
            approvals[call_id] = ToolDenied(denial_message(request, reason=decision.reason))
            continue
        approvals[call_id] = ToolApproved()
        # A file write that could create directories a rule covers records the ones it was shown, so the call
        # creates no others. Any other approval records nothing about directories, as before `create_parents`.
        approval = _Approval(
            approved_by='person', remember=decision.remember, creates=_asked_creates(requests, call_id)
        )
        metadata[call_id] = _ApprovalMetadata(approval=approval).model_dump(mode='json', exclude_none=True)
    return DeferredToolResults(approvals=approvals, metadata=metadata)


def approval_ask(
    approver: Approver,
) -> Callable[[RunContext[AgentDepsT], DeferredToolRequests, str], Awaitable[DeferredToolResults]]:
    """A [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler that asks `approver`.

    `approver` answers each call `Permissions` holds in place, as `ask_permissions` asks it. Approvals other
    capabilities asked for, and external calls, are left pending for the next handler, or for the run's
    `DeferredToolRequests` output.

    The handler takes a resume token, so a durable run records it, and the durable runs of engines without
    external event support, every engine but AWS Lambda so far, refuse it: there, use the two-parameter
    handler `lambda ctx, requests: ask_permissions(requests, approver)`. On Lambda, the handler runs in a
    step that records the answer, so the approver must answer quickly.
    """

    async def ask(ctx: RunContext[AgentDepsT], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
        # Empty results, not `None`, which would make the run wait for a token no one will resolve.
        return await ask_permissions(requests, approver) or requests.build_results()

    return ask


def denial_message(request: PermissionRequest, *, reason: str | None = None) -> str:
    """What the model is told when `request` is denied, with the person's `reason` when they gave one."""
    message = f'The user denied this {_WHAT[request.action]}, so it did not run.'
    return f'{message} Their reason: {reason}' if reason else message
