"""Ask before tool calls that write files or run commands, by permission mode and rules."""

from __future__ import annotations

import hashlib
import hmac
import itertools
import json
import re
import secrets
from collections.abc import Awaitable, Callable, Generator, Iterable, Iterator, MutableSet, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import KW_ONLY, dataclass, field, fields, is_dataclass, replace
from typing import Any, ClassVar, Literal, NamedTuple, NotRequired, Protocol, cast, runtime_checkable

from pydantic import BaseModel, TypeAdapter, ValidationError
from pydantic_core import to_jsonable_python
from typing_extensions import TypedDict

from pydantic_ai._enqueue import register_acted_on_metadata
from pydantic_ai._run_context import set_permission_layers  # Private core waiver, #18151.
from pydantic_ai._utils import is_str_dict
from pydantic_ai.capabilities import AbstractCapability, DurableTraits, ValidatedToolArgs
from pydantic_ai.capabilities.abstract import leaf_capabilities
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.exceptions import ApprovalRequired, SkipToolExecution, UserError
from pydantic_ai.messages import (
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    ModelMessage,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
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
    matches_tool_selector,
)
from pydantic_ai.toolsets import DynamicToolset
from pydantic_ai.workspaces import Workspace, WorkspaceError, WorkspacePaths, WorkspaceRef
from pydantic_ai_harness._capabilities import wrapper_chain
from pydantic_ai_harness._ipython_code_mode_kinds import IPYTHON_RUN_CODE_KIND
from pydantic_ai_harness._judge import SerializableToolSelector
from pydantic_ai_harness._shell_command import shell_command, shell_command_arg
from pydantic_ai_harness._typeguards import is_object_list, is_str_keyed_dict
from pydantic_ai_harness._warn import warn_deferred_control
from pydantic_ai_harness.file_system._tool_kinds import FILE_SYSTEM_TOOL_KINDS, WRITE_TOOL_KINDS
from pydantic_ai_harness.permissions._protected import (
    ProtectedMatch,
    command_locations,
    command_names_variable,
    protected_matches,
    working_dir,
    write_matches,
)
from pydantic_ai_harness.permissions._rules import (
    COMMAND_LIMIT,
    PermissionRule,
    PermissionRuleSpec,
    PermissionVerdict,
    decide,
    matching_rule,
    tool_names,
)

PermissionMode = Literal['full', 'auto', 'read-only']
"""How much the agent may do without asking.

- `'full'`: every call runs without asking.
- `'auto'`: file writes, commands, and IPython cells run, except commands and cells matching
  `Permissions.ask_commands` and changes to `Permissions.protected_paths`. A tool annotated
  `ToolAnnotations(read_only=False)` asks first too. With `Permissions.review`, the other commands and such tools
  run only once it clears them; cells and other tools run unreviewed.
- `'read-only'`: every file write, command, IPython cell, and tool annotated `ToolAnnotations(read_only=False)`
  asks first, and `CodeMode`'s `'read-write'` mounts are read-only.
"""

_STRICTNESS: dict[PermissionMode, int] = {'full': 0, 'auto': 1, 'read-only': 2}

_FILE_SYSTEM_KINDS = frozenset(kind.id for kind in FILE_SYSTEM_TOOL_KINDS.values())
"""The kinds of `FileSystem`'s tools, whose `path` argument names a file in the workspace."""

_RESOLVED_PATHS_PATCH = 'pydantic_ai_harness.permissions.resolved_paths'
"""Matching `'ask'` and `'deny'` path rules against the file a call reaches.

That looks up the workspace, in durable units a run recorded before doesn't have: such a run replays matching the path
as given, as it ran.
"""


PermissionAction = Literal['command', 'write', 'tool']
"""What a call that asks would do: run a shell command or an IPython cell, write a file, or run a tool
annotated `ToolAnnotations(read_only=False)`."""

_WHAT: dict[PermissionAction, str] = {'command': 'command', 'write': 'file write', 'tool': 'tool call'}

_PROGRAM_END = r"""(\.(exe|cmd|bat))?["']?"""
"""What may follow a program's name before its arguments: a Windows suffix such as `.exe`, and a closing quote."""

DEFAULT_ASK_COMMANDS: tuple[str, ...] = (
    rf'\brm{_PROGRAM_END}\s+(-\S*[rRf]|--recursive\b|--force\b)',
    rf'\bgit{_PROGRAM_END}\s+push\b',
    rf'\bgit{_PROGRAM_END}\s+(reset\s+--hard|clean)\b',
    r'\bsudo\b',
    r'\b(curl|wget|ssh|scp|sftp|rsync|ftp|telnet|nc|ncat)\b',
    rf'\b(pip3?|npm|pnpm|yarn|gem|cargo|brew|apt|apt-get){_PROGRAM_END}\s+(install|add)\b',
    rf'\buv{_PROGRAM_END}\s+(add|pip\s+install|tool\s+install)\b',
    r'\b(mkfs|dd)\b',
)
"""Regular expressions for the commands `'auto'` asks about: forced or recursive deletes, `git push` and
history rewrites, `sudo`, network clients, and package installs. Each is searched for anywhere in the command,
ignoring case, and again with the options `git` and the install programs take before their subcommands removed, so
`git -C repo push` and `npm --prefix /tmp install left-pad` ask. A command in a form that removal does not follow,
such as an unquoted `$(git rev-parse --show-toplevel)` value, can still hide the subcommand. A program's name may
end in a Windows suffix such as `.exe`, or be quoted, as in `git.exe push`."""

_SHELL_WORDS = (
    r"""[^\s"'\\;&|<>]|\\.|"(?:[^"\\]|\\.)*+"|'[^']*'""",
    r"""[^\s"';&|<>]|"[^"]*"|'[^']*'""",
)
"""One shell word under two readings of a backslash: escaping the next character, as POSIX shells do, and part of a
value, as in the Windows path `C:\\repo\\`. Every repeat in a word is possessive, so a word has one reading."""


_GIT_VALUE_OPTIONS = r'(?-i:-[Cc])|--(?:git-dir|work-tree|namespace|config-env|attr-source|shallow-file|super-prefix)'
"""The options `git` takes before its subcommand whose value is the next word, as in `-C repo` or `--git-dir .git`."""
_GIT_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bgit{_PROGRAM_END})(?:\s++(?:(?:{_GIT_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_PIP_VALUE_OPTIONS = (
    r'--(?:python|log|log-file|local-log|keyring-provider|proxy|retries|timeout|exists-action|trusted-host|cert|client-cert|'
    r'cache-dir|use-feature|use-deprecated|resume-retries)'
)
"""`pip`'s general options before its subcommand whose value is the next word, as in `--python /path/to/python`."""
_PIP_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bpip3?{_PROGRAM_END})(?:\s++(?:(?:{_PIP_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_NPM_VALUE_OPTIONS = (
    r'(?-i:-[BDEHOPSadfghlnpqsvy]*[CcLmw])|--(?:prefix|location|call|cache|registry|userconfig|globalconfig|proxy|https-proxy|noproxy|'
    r'cafile|cert|key|ca|loglevel|workspace|include|omit|only|tag|before|save-prefix|fetch-retries|'
    r'fetch-retry-factor|fetch-retry-mintimeout|fetch-retry-maxtimeout|fetch-timeout|maxsockets|otp|editor|'
    r'shell|script-shell|message)'
)
"""`npm`'s config options before its subcommand whose value is the next word, as in `--prefix /tmp` or `-C /tmp`."""
_NPM_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bnpm{_PROGRAM_END})(?:\s++(?:(?:{_NPM_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_PNPM_VALUE_OPTIONS = (
    r'(?-i:-[DEHLOPSdfghilpqrsvw]*[CF])|--(?:dir|filter|store-dir|state-dir|npmrc-auth-file|userconfig|workspace-packages|registry|'
    r'https-proxy|http-proxy|no-proxy|reporter|loglevel|filter-prod|test-pattern|changed-files-ignore-pattern|'
    r'workspace-concurrency|env-file)'
)
"""`pnpm`'s rc-options before its subcommand whose value is the next word, as in `--dir /tmp` or `-F pkg`."""
_PNPM_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bpnpm{_PROGRAM_END})(?:\s++(?:(?:{_PNPM_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_YARN_VALUE_OPTIONS = (
    r'--(?:emoji|prod|production|scripts-prepend-node-path)(?!\s++(?:-|install\b))|'
    r'--(?:cache-folder|cwd|global-folder|https-proxy|link-folder|modules-folder|mutex|network-concurrency|'
    r'network-timeout|otp|preferred-cache-folder|proxy|registry|use-yarnrc)'
)
"""`yarn`'s options before its subcommand whose value is the next word, as in `--cwd /tmp`. Its `--emoji`,
`--prod`/`--production` and `--scripts-prepend-node-path` take an optional value. Yarn 1's parser binds the next
non-option word to them, `install` included. This pattern leaves `install` unbound, because `yarn --prod install`
then has no command word and runs yarn's default `install`, so reading `install` as the subcommand asks for that
install; `yarn --prod install left-pad`, which runs the script `left-pad`, asks too."""
_YARN_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\byarn{_PROGRAM_END})(?:\s++(?:(?:{_YARN_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_GEM_VALUE_OPTIONS = r'(?-i:-C)|--config-file'
"""`gem -C PATH`, which changes directory before the command, and `--config-file`, its common option taking a
separate value. `--install-dir`, `--user-install` and `-v VERSION` come after `install`."""
_GEM_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bgem{_PROGRAM_END})(?:\s++(?:(?:{_GEM_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_CARGO_VALUE_OPTIONS = r'(?-i:-[hqvV]*[ZC])|--(?:color|config|explain)'
"""`cargo`'s options before its subcommand whose value is the next word, as in `--color always` or `-Z flag`."""
_CARGO_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bcargo{_PROGRAM_END})(?:\s++(?:\+(?:{part})++|(?:{_CARGO_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_BREW_GLOBAL_OPTIONS = tuple(
    re.compile(rf'((?<!\.)\bbrew{_PROGRAM_END})(?:\s++(?:-(?:{part})++))++\s*+', re.IGNORECASE) for part in _SHELL_WORDS
)
"""`brew` takes no option value before its subcommand: its `--prefix`, `--cellar` and `--cache` words are info
commands taking no value, and its other options follow the subcommand."""

_APT_VALUE_OPTIONS = (
    r'(?-i:-[bdfhimqsuvyUV]*[octaPSe])|--(?:option|config-file|target-release|default-release|host-architecture|build-profiles|'
    r'snapshot|comment|cli-version|error-on|with-source)'
)
"""`apt`'s and `apt-get`'s options before their subcommand whose value is the next word, as in `-o k=v`."""
_APT_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bapt{_PROGRAM_END})(?:\s++(?:(?:{_APT_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)
_APT_GET_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\bapt-get{_PROGRAM_END})(?:\s++(?:(?:{_APT_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_UV_VALUE_OPTIONS = (
    r'--(?:cache-dir|color|allow-insecure-host|trusted-host|tls-ca-store|directory|project|config-file|'
    r'preview-features|python-preference|python-fetch)'
)
"""`uv`'s global options before its subcommand whose value is the next word, as in `--directory pkg`."""
_UV_GLOBAL_OPTIONS = tuple(
    re.compile(
        rf'((?<!\.)\buv{_PROGRAM_END})(?:\s++(?:(?:{_UV_VALUE_OPTIONS})\s++(?:{part})++|-(?:{part})++))++\s*+',
        re.IGNORECASE,
    )
    for part in _SHELL_WORDS
)

_GLOBAL_OPTIONS_BY_PROGRAM: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = (
    ('git', _GIT_GLOBAL_OPTIONS),
    ('pip', _PIP_GLOBAL_OPTIONS),
    ('npm', _NPM_GLOBAL_OPTIONS),
    ('pnpm', _PNPM_GLOBAL_OPTIONS),
    ('yarn', _YARN_GLOBAL_OPTIONS),
    ('gem', _GEM_GLOBAL_OPTIONS),
    ('cargo', _CARGO_GLOBAL_OPTIONS),
    ('brew', _BREW_GLOBAL_OPTIONS),
    ('apt', _APT_GLOBAL_OPTIONS),
    ('apt-get', _APT_GET_GLOBAL_OPTIONS),
    ('uv', _UV_GLOBAL_OPTIONS),
)
"""Each program whose options before its subcommand are read out, with the patterns that match them, in both
readings of a backslash: `program` and one or more options before its subcommand, each with its value when it
takes one, quoted or not. Each program's value options are its `_X_VALUE_OPTIONS` string beside its patterns: a
listed option takes the next word as its value, any other option counts as taking none, and a dotted program
name is a folder, not the program. A joined short-option word made of the program's no-value shorts and ending
in a listed letter, as in `npm -gC /tmp`, takes the next word for that letter; a value-taking letter ends the
scan, so an attached value such as apt's `-tunstable` is never re-read as more shorts. Short options are scoped
`(?-i:...)`, so an option's other case never takes a value. Every repeat is possessive, so each word has one
reading and a command is read once, in linear time."""


def _command_readings(command: str, programs: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...]) -> tuple[str, ...]:
    """The command as written, and with each named program's pre-subcommand options removed.

    Only a program the command names, searched the way the patterns search with `re.IGNORECASE` (so `İ` and `ı`
    count as `i`), is read out. Each match is replaced by the program name and
    one space, so what follows the options stays a word of its own, as in `git -C repo"push`.
    """
    return tuple(
        dict.fromkeys(
            (
                command,
                *(
                    options.sub(r'\1 ', command)
                    for name, patterns in programs
                    if re.search(re.escape(name), command, re.IGNORECASE)
                    for options in patterns
                ),
            )
        )
    )


_REVIEW_REASON = 'Auto mode asks about this command: no rule allows it, and no review cleared it.'
_TOOL_REVIEW_REASON = 'Auto mode asks about this tool call: no rule allows it, and no review cleared it.'
_PROTECTED_REASONS: dict[Literal['command', 'write'], str] = {
    'command': 'This command may change a protected path, so only a person can approve it.',
    'write': 'This file write changes a protected path, so only a person can approve it.',
}


class _Asked(BaseModel):
    action: PermissionAction
    subject: str
    reason: str
    person_only: bool = False
    protected_matches: tuple[ProtectedMatch, ...] = ()
    protected_command: str | None = None


class _PersonOnly(BaseModel):
    person_only: bool = False


class _PersonOnlyMetadata(BaseModel):
    """The `person_only` flag of a call `Permissions` holds, whether as a `PermissionRequest` or a plain approval."""

    permissions: _PersonOnly


class _Decision(NamedTuple):
    verdict: PermissionVerdict
    source: Literal['rule', 'protected', 'mode', 'approved', 'remembered', 'reviewed']
    asked: _Asked | None = None
    reason: str | None = None
    action: PermissionAction | None = None
    """What a denied call would have done, `None` for a call with no subject."""
    review: bool = False
    """Whether `Permissions.review` may clear the call in place of a person."""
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


class _ApprovalMetadata(BaseModel):
    """What an approval records in its call's metadata, read back by `Permissions` and `approved_by`."""

    approval: _Approval


class _Remembered(BaseModel):
    conversation_id: str | None
    subject: str
    workspace: WorkspaceRef | None = None
    """The workspace the call ran in; `None` for none, and on an entry recorded before it was kept."""


class _RememberedMetadata(BaseModel):
    """What `Permissions` attaches to the return of a call remembered inside a durable run, read back from history.

    It sits under the return's reserved `__pydantic_ai__` metadata key, which `sanitize_messages` drops from a
    client-held history.
    """

    permissions: _Remembered


# Read back from history, so a model request hook of a capability below operator authority can't add or change it.
register_acted_on_metadata(_PYDANTIC_AI_METADATA_KEY, 'permissions')


class RememberedApproval(NamedTuple):
    """A call approved with `remember=True`: the same tool on the same subject runs unasked in its conversation."""

    conversation_id: str | None
    """The conversation the approval holds for."""

    tool_name: str
    """The tool approved."""

    subject: str
    """The command, the path written as the call gave it, or the tool call as `name(args)`, approved."""

    workspace: WorkspaceRef | None = None
    """The workspace the approval holds in, `None` for a run without one.

    Also `None` for a tool call that is neither a command nor a file write, whose approval doesn't depend on the
    workspace.

    An approval doesn't carry over to another workspace, even one with a file at the same path.
    """

    target: str | None = None
    """Where a file write landed: the path resolved against the working directory, symlinks followed.

    `None` for any other call. A write to the same path that lands elsewhere, such as through a link since pointed
    at another folder, asks again. Inside durable execution, where approvals are remembered in the message history,
    the target isn't kept: looking it up would add a durable unit that a run recorded before doesn't have.
    """


@dataclass(frozen=True, kw_only=True)
class PermissionRequest:
    """A call `Permissions` holds until a person approves it."""

    call: ToolCallPart
    """The call waiting for approval, with the arguments it will run with."""

    action: PermissionAction
    """Whether the call runs a command, writes a file, or runs a tool that is not read-only."""

    subject: str
    """The command, the path written, or the tool call as `name(args)`."""

    reason: str
    """Why the current mode or a rule asks about this call, for the person deciding."""

    person_only: bool = False
    """Only a person may approve this call: an `ApprovalReviewer` skips it and no session approval covers it.

    `Permissions` sets it for a call that changes one of its `protected_paths` or runs one of its `protected_commands`.
    """

    protected_matches: tuple[ProtectedMatch, ...] = ()
    """The `protected_paths` this call matched, each with the location it matched, in the order found.

    Empty for a call held for another reason, for one of `protected_commands`, for a command whose paths can't be
    checked, which counts as protected, or for one naming an environment variable, which may hold a secret.
    """

    protected_command: str | None = None
    """The one of `protected_commands` this command matched, as given; `None` for any other call.

    Also `None` for a command too long to check, which counts as protected whatever it runs. When several entries
    match, this is only one of them.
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

    The mode checks file writes, the `FileSystem` tools `write_file`, `edit_file`, and `create_directory` and the ACP
    editor's `write_file`, recognized by their tool kind whatever they are named, commands, the tools whose metadata
    declares `code_arg_language='shell'` and a `code_arg_name`, as the `Shell` tools that take a command do,
    `IPythonCodeMode`'s `run_code` cells, recognized by their tool kind, and any other tool annotated
    `ToolAnnotations(read_only=False)`, such as a mutating MCP tool; a tool with no annotation, or `read_only=True`,
    is not checked. In `'read-only'`, `CodeMode`'s `'read-write'`
    mounts are read-only, as `PlanMode` makes them, since their writes can't be asked about. Sub-agents' runs this
    capability does not reach are not checked by `mode` and `rules`: pass it in `SubAgents(shared_capabilities=[...])`.
    Its `max_mode` and `managed_rules` reach every `SubAgents` delegate on their own, durable ones included, and a
    remote delegate is refused while they apply.

    `mode` can be a function of the run context. It is read on every call, so a mode changed during a run
    applies from the run's next call.

    Outside `'full'`, a call that changes one of `protected_paths`, or runs one of `protected_commands`, always
    asks, whatever the rules allow, and an `ApprovalReviewer` leaves it to the person. Writes through a `CodeMode`
    mount and the code of an IPython cell aren't checked against them.

    `max_mode` and `managed_rules` are limits set by whoever configures the agent for the people who run it,
    such as an organization's managed settings: `mode` and `rules`, which the person running it may choose,
    can't loosen them, and `SubAgents` holds each delegate to them, and the delegate's own delegates, whatever
    it shares, or refuses a delegation it can't hold to them. Every `'deny'`, managed or not, is checked before
    any `'ask'`, so approving a call never runs one a rule denies. A call held by a managed rule or by `max_mode`
    is `person_only`, like a protected change.
    """

    telemetry_namespace = 'permissions'

    mode: PermissionMode | Callable[[RunContext[AgentDepsT]], PermissionMode] = 'full'
    """The permission mode, or a function returning it for a run, which must be deterministic in a durable run."""

    _: KW_ONLY

    rules: Sequence[PermissionRule[AgentDepsT]] = ()
    """Rules that allow, ask about, or deny matching calls, checked before the mode."""

    max_mode: PermissionMode | Callable[[RunContext[AgentDepsT]], PermissionMode] = 'full'
    """The widest mode `mode` may take, or a function returning it for a run: a wider `mode` acts as this one.

    It is checked on its own, before the `'ask'` rules in `rules` and before `mode`: only an `'allow'` in
    `managed_rules` skips the blanket ask of a `'read-only'` `max_mode`, so an `'allow'` in `rules` doesn't lift
    a call over it. What it asks about is `person_only`. A function must be deterministic in a durable run, where
    a replay reads it again.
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
    or in the cell's whole code, Python included, so a name such as `dd` matches too.

    Each is searched for as written and ignoring case, as macOS and Windows find programs by default, so `GIT push`
    asks like `git push`.

    Each is also searched for in the command with the options `git` and the install programs (`pip`, `npm`,
    `pnpm`, `yarn`, `gem`, `cargo`, `brew`, `apt`, `apt-get`, `uv`) take before their subcommands removed, so
    `git -C repo push` asks like `git push` and `npm --prefix /tmp install left-pad` asks like `npm install`.
    Removal knows a fixed list of each program's options that take a value. Any other option counts as taking
    none, so a value it does take, as in `npm --scope @x install left-pad`, can still hide the subcommand. A command
    in a form that removal does not follow, such as an unquoted `$(git rev-parse --show-toplevel)` value, can still
    hide the subcommand. A pattern that exempts a spelling with a negative lookahead, such as
    `^(?!git -C repo status$).+`, does not exempt the command without the options, so that command asks.
    """

    review: Callable[[RunContext[AgentDepsT], ToolCallPart], Awaitable[bool]] | None = field(
        default=None, repr=False, compare=False
    )
    """In `'auto'`, decides the calls no rule allows, which otherwise run or ask: `True` runs the call, and
    `False` holds it for the person like any other ask.

    These are the commands no `ask_commands` pattern matches and the tools annotated
    `ToolAnnotations(read_only=False)`; IPython cells aren't reviewed. Calls approved or remembered before
    are not reviewed again, and a call whose arguments validation or a hook changed is held for the person unreviewed.
    """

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
    message history instead, in the reserved `__pydantic_ai__` metadata of the approved call's `ToolReturnPart`.
    """

    _patterns: tuple[re.Pattern[str], ...] = field(init=False, repr=False, compare=False)
    _protected_rules: tuple[PermissionRule[AgentDepsT], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Compile `ask_commands` and `protected_commands`, so a bad one fails when the capability is built."""
        warn_deferred_control('Permissions', self.defer_loading)
        try:
            # Both, since ignoring case can drop a match: `(?!cat PUBLIC)` excludes `cat public` only then.
            self._patterns = tuple(
                re.compile(pattern, flags) for pattern in self.ask_commands for flags in (0, re.IGNORECASE)
            )
        except re.error as error:
            raise UserError(f'Permissions.ask_commands has an invalid pattern: {error}') from error
        self._protected_rules = tuple(PermissionRule[AgentDepsT]('ask', command=c) for c in self.protected_commands)

    def durable_traits(self) -> DurableTraits:
        """The replay patch for resolved paths, asked when a rule globs `path`, before any call is decided."""
        return DurableTraits(replay_patches=(_RESOLVED_PATHS_PATCH,) if self._resolves_paths else ())

    @property
    def _resolves_paths(self) -> bool:
        """Whether an `'ask'` or `'deny'` rule globs `path`, so a `FileSystem` call's resolved file is matched too."""
        return any(rule.verdict != 'allow' and 'path' in rule.args for rule in (*self.managed_rules, *self.rules))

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

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        """Raise `UserError` for an ask or deny rule naming an offered tool that takes one of its `args` as a non-string.

        Such a rule matches no call to that tool, so those calls would follow the mode instead. A rule selecting tools
        by `'all'`, metadata or a predicate isn't checked: its `args` may be what picks among the tools it covers, and
        which of those a step offers can change from step to step. Nor is an argument the schema doesn't declare: a
        function tool's arguments are matched by their Python names, which an alias keeps out of the schema, so such a
        rule is matched when the tool is called instead, where an argument none of the tools it names declares counts
        as matching.
        """
        named = [
            rule
            for rule in (*self.managed_rules, *self.rules)
            if rule.verdict != 'allow' and rule.args and tool_names(rule) is not None
        ]
        for rule in named:
            for tool_def in tool_defs:
                if await matches_tool_selector(rule.tools, ctx, tool_def):
                    _check_args(rule, tool_def)
        return tool_defs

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
        decision = await self._decide(ctx, *self._modes(ctx), call=call, tool_def=tool_def, args=args)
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
        """Refuse a call a rule denies, and hold one asked about until it is approved, unless remembered or reviewed."""
        # Decide again rather than reuse what `after_tool_validate` decided: core validates every call in a model
        # response before running any, and an earlier call can change the workspace in between (a symlink into a
        # protected folder, then a write through it), so the protected check has to read the workspace now.
        person, ceiling = self._modes(ctx)
        decision = await self._decide(ctx, person, ceiling, call=call, tool_def=tool_def, args=args)
        mode = _stricter(person, ceiling)
        decision = await self._settle(ctx, call.tool_name, decision)
        if (
            decision.verdict == 'ask'
            and decision.review
            and await self._cleared(ctx, call, tool_def, args, person, ceiling)
        ):
            decision = decision._replace(verdict='allow', source='reviewed', reason=None)
        _trace(ctx, mode, decision)
        if decision.verdict == 'allow':
            _carry_layer(ctx, call)
            return args
        raise _refusal(decision)

    async def _cleared(
        self,
        ctx: RunContext[AgentDepsT],
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        person: PermissionMode,
        ceiling: PermissionMode,
    ) -> bool:
        """Whether `review` clears a call it may decide, with the modes and rules unchanged while it ran."""
        if self.review is None or not _as_sent(call, tool_def, args):
            return False
        if not await self.review(ctx, replace(call, args=args)):
            return False
        # Read the modes last: they may change while the review or this decision awaits.
        decided = await self._decide(ctx, person, ceiling, call=call, tool_def=tool_def, args=args)
        return decided.review and self._modes(ctx) == (person, ceiling)

    async def _settle(self, ctx: RunContext[AgentDepsT], tool_name: str, decision: _Decision) -> _Decision:
        """Allow a call asked about that was approved, remembering it if asked to, or was remembered before."""
        asked = decision.asked
        if decision.verdict != 'ask':
            return decision
        person_only = decision.person_only
        if ctx.tool_call_approved:
            if person_only and (by := approved_by(ctx.tool_call_metadata)) != 'person':
                # An agent's approval leaves the call for a person; one recording no one is refused, so it ends
                # visibly instead of being asked about again and again.
                return decision if by == 'agent' else decision._replace(verdict='deny', source='approved')
            if (
                asked is not None
                and not person_only
                and not ctx.durability.active
                and _remember(ctx.tool_call_metadata)
            ):
                workspace, target = await _remembered_as(ctx, asked)
                self.remembered.add(
                    RememberedApproval(ctx.conversation_id, tool_name, asked.subject, workspace, target)
                )
            return decision._replace(verdict='allow', source='approved')
        # A protected change is approved one call at a time: no remembered approval covers it.
        if asked is not None and not person_only and await self._remembered(ctx, tool_name, asked):
            return decision._replace(verdict='allow', source='remembered')
        return decision

    async def _remembered(self, ctx: RunContext[AgentDepsT], tool_name: str, asked: _Asked) -> bool:
        # Read the workspace only when an approval of this tool in this conversation could hold.
        if not self._may_remember(ctx, tool_name):
            return False
        if ctx.durability.active:
            # In-process memory would not survive a replay or a move to another worker; history does.
            return _remembered_in(ctx.messages, _remembered_entry(ctx, asked), tool_name)
        workspace, target = await _remembered_as(ctx, asked)
        return RememberedApproval(ctx.conversation_id, tool_name, asked.subject, workspace, target) in self.remembered

    def _may_remember(self, ctx: RunContext[AgentDepsT], tool_name: str) -> bool:
        """Whether an approval of `tool_name` is remembered in this conversation, on any subject."""
        conversation_id = ctx.conversation_id
        if ctx.durability.active:
            found = (_remembered_by(part, tool_name) for message in ctx.messages for part in message.parts)
            return any(entry is not None and entry.conversation_id == conversation_id for entry in found)
        return any(
            entry.conversation_id == conversation_id and entry.tool_name == tool_name for entry in self.remembered
        )

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        """Inside a durable run, record a call approved with `remember=True` in its `ToolReturnPart`'s reserved metadata."""
        if not (ctx.tool_call_approved and ctx.durability.active and _remember(ctx.tool_call_metadata)):
            return result
        asked = (await self._decide(ctx, *self._modes(ctx), call=call, tool_def=tool_def, args=args)).asked
        if asked is None or asked.person_only or _nests_tool_return(result):
            return result
        tool_return = cast(ToolReturn[Any], result) if isinstance(result, ToolReturn) else ToolReturn[Any](result)
        existing: object = {} if tool_return.metadata is None else tool_return.metadata
        if not is_str_dict(existing):
            return tool_return
        namespace: object = existing.get(_PYDANTIC_AI_METADATA_KEY, {})
        if not is_str_dict(namespace) or 'permissions' in namespace:
            return tool_return
        remembered = _RememberedMetadata(permissions=_remembered_entry(ctx, asked))
        # Without a workspace, the entry keeps the shape it had before the workspace was recorded.
        dumped = remembered.model_dump(exclude_defaults=True)
        return replace(tool_return, metadata={**existing, _PYDANTIC_AI_METADATA_KEY: {**namespace, **dumped}})

    async def _decide(
        self,
        ctx: RunContext[AgentDepsT],
        person: PermissionMode,
        ceiling: PermissionMode,
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> _Decision:
        """Whether the rules, protected paths, or mode allow, ask about, or deny this call, before approvals and memory."""
        command = shell_command(tool_def, args)
        posix = ctx.workspace.platform != 'windows'
        sent = _with_defaults(call.args_as_dict(), tool_def, args)
        resolved = await self._resolved(ctx, tool_def, args)
        # A managed deny inside quotes stays a deny: the person it restricts mustn't approve their way past it.
        managed = await _decided(
            ctx,
            self.managed_rules,
            tool_def=tool_def,
            args=args,
            sent=sent,
            resolved=resolved,
            command=command,
            posix=posix,
            strict=True,
        )
        rule = await _decided(
            ctx, self.rules, tool_def=tool_def, args=args, sent=sent, resolved=resolved, command=command, posix=posix
        )
        subject = _subject(tool_def, args, command)
        # Every deny before any ask: a person approving a managed ask must not run a call a rule denies.
        action = None if subject is None else subject[0]
        if managed is not None and managed.verdict == 'deny':
            return _Decision('deny', 'rule', reason=managed.reason, action=action, managed=True)
        if rule is not None and rule.verdict == 'deny':
            return _Decision('deny', 'rule', reason=rule.reason, action=action)
        if managed is not None and managed.verdict == 'ask':
            return _Decision('ask', 'rule', _rule_asks(managed, subject, managed=True), managed.reason, managed=True)
        if (
            _stricter(person, ceiling) != 'full'
            and (protected := await self._protected(ctx, subject, posix=posix)) is not None
        ):
            return _Decision('ask', 'protected', protected, protected.reason)
        # The ceiling before the person's own ask rules, so one of theirs can't drop its hold for a person only. Each
        # layer's own allow skips only its own mode's blanket ask.
        held = self._mode_asks(
            ceiling, tool_def=tool_def, args=args, command=command, allowed=managed is not None, ceiling=True
        )
        if held is not None:
            return _Decision('ask', 'mode', held, held.reason)
        if rule is not None and rule.verdict == 'ask':
            return _Decision('ask', 'rule', _rule_asks(rule, subject), rule.reason)
        asked = self._mode_asks(person, tool_def=tool_def, args=args, command=command, allowed=rule is not None)
        if asked is not None:
            return self._held_by_mode(asked, person)
        allowing = rule or managed
        if allowing is not None:
            return _Decision('allow', 'rule', reason=allowing.reason)
        return self._undecided(_stricter(person, ceiling), command, tool_def=tool_def, args=args)

    async def _resolved(
        self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, list[tuple[str, str]]]:
        """Where a `FileSystem` tool's `path` leads, for an `'ask'` or `'deny'` rule on it to match too.

        Resolved against the working directory and with symlinks followed, so a relative path, `..` or a link
        doesn't get past a rule on the file it reaches. Each location is paired with its absolute form, for an
        absolute glob; for any other glob, one inside the working directory is relative to it, so the rule doesn't
        match the names of the folders the workspace itself is in. Read only when such a rule globs `path`.

        Symlinks are followed only from a location inside the working directory: looking up one outside it, such
        as a Windows network share, would reach it before `FileSystem` refuses the call.
        """
        path = args.get('path')
        workspace = ctx.workspace
        if (
            tool_def.tool_kind not in _FILE_SYSTEM_KINDS
            or not isinstance(path, str)
            or not self._resolves_paths
            or not await replay_patched(ctx, _RESOLVED_PATHS_PATCH)
            or not await self._globs_path(ctx, tool_def)
            or (root := await working_dir(workspace)) is None
        ):
            return {}
        locations = await _reached(workspace, path, root)
        return {'path': [(_from_root(workspace.paths, location, root), location) for location in locations]}

    async def _globs_path(self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> bool:
        """Whether an `'ask'` or `'deny'` rule that applies to `tool_def` globs `path`."""
        for rule in (*self.managed_rules, *self.rules):
            globs = rule.verdict != 'allow' and 'path' in rule.args
            if globs and await matches_tool_selector(rule.tools, ctx, tool_def):
                return True
        return False

    def _held_by_mode(self, asked: _Asked, person: PermissionMode) -> _Decision:
        """What the person's mode asks; in `'auto'`, `review` decides a tool that is not read-only first."""
        if asked.action == 'tool' and person == 'auto' and self.review is not None:
            asked = asked.model_copy(update={'reason': _TOOL_REVIEW_REASON})
            return _Decision('ask', 'mode', asked, asked.reason, review=True)
        return _Decision('ask', 'mode', asked, asked.reason)

    def _undecided(
        self, mode: PermissionMode, command: str | None, *, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> _Decision:
        """A call no rule or mode decides: in `'auto'`, `review` decides a command; anything else runs.

        Under an `'auto'` `max_mode`, a tool that is not read-only is held as the person's own `'auto'` holds it.
        """
        if (
            mode == 'auto'
            # Commands, file writes and IPython cells keep their own handling, as in `_mode_asks`.
            and command is None
            and tool_def.tool_kind not in {*WRITE_TOOL_KINDS, IPYTHON_RUN_CODE_KIND.id}
            and (asked := _tool_asks(tool_def, args, "The maximum permission mode, 'auto',"))
        ):
            return self._held_by_mode(asked, mode)
        if self.review is not None and mode == 'auto' and command is not None:
            asked = _Asked(action='command', subject=command, reason=_REVIEW_REASON)
            return _Decision('ask', 'mode', asked, _REVIEW_REASON, review=True)
        return _Decision('allow', 'mode')

    async def _protected(
        self, ctx: RunContext[AgentDepsT], subject: tuple[PermissionAction, str] | None, *, posix: bool
    ) -> _Asked | None:
        if subject is None:
            return None
        action, text = subject
        # `protected_paths` and `protected_commands` don't reach a tool call's subject.
        if action == 'tool' or (matched := await self._protects(ctx, subject, posix=posix)) is None:
            return None
        matches, command = ((), matched) if isinstance(matched, str) else (matched, None)
        return _Asked(
            action=action,
            subject=text,
            reason=_PROTECTED_REASONS[action],
            person_only=True,
            protected_matches=matches,
            protected_command=command,
        )

    async def _protects(
        self, ctx: RunContext[AgentDepsT], subject: tuple[PermissionAction, str], *, posix: bool
    ) -> tuple[ProtectedMatch, ...] | str | None:
        """The `protected_paths` a protected file write or command matched, `None` when it isn't protected.

        For one of `protected_commands`, that command, as given. Empty for a command that can't be checked and so
        counts as protected, one naming a variable, whose value, maybe a secret, the request's metadata would
        otherwise hold, or a file write whose location can't be checked without connecting to a Windows network share.
        """
        action, text = subject
        if not (self.protected_paths or self.protected_commands):
            return None
        if action == 'command' and (held := self._protected_command(text, posix=posix)) is not None:
            return held
        if not self.protected_paths:
            return None
        durable = ctx.durability.active
        if action == 'write':
            found = await write_matches(ctx.workspace, text, self.protected_paths, posix=posix)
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

    def _protected_command(self, text: str, *, posix: bool) -> tuple[()] | str | None:
        """The one of `protected_commands` command `text` runs, `()` when it is too long to check, else `None`."""
        # Too long to check in reasonable time: it counts as protected.
        if len(text) > COMMAND_LIMIT:
            return ()
        rule = matching_rule(self._protected_rules, text, posix=posix)
        return None if rule is None else rule.command or ()

    def _mode_asks(
        self,
        mode: PermissionMode,
        *,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        command: str | None,
        allowed: bool,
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
            path = args.get('path')
            if mode == 'read-only' and not allowed and isinstance(path, str):
                reason = f'{label} asks before every file write.'
                return _Asked(action='write', subject=path, reason=reason, person_only=ceiling)
            return None
        what = 'command'
        if tool_def.tool_kind == IPYTHON_RUN_CODE_KIND.id and isinstance(code := args.get('code'), str):
            # A cell can write files and run `!` shell lines, so it asks as a command does.
            command, what = code, 'IPython cell'
        if command is None:
            return None if allowed else _tool_asks(tool_def, args, label, ceiling=ceiling, mode=mode)
        if mode == 'read-only' and not allowed:
            reason = f'{label} asks before every {what}.'
            return _Asked(action='command', subject=command, reason=reason, person_only=ceiling)
        # `git -C repo --no-pager push` runs `git push` and `npm --prefix /tmp install x` runs `npm install`, so each
        # pattern also sees the command without those options. The space keeps what follows them a word of its own,
        # as in `git -C repo"push`.
        readings = _command_readings(command, _GLOBAL_OPTIONS_BY_PROGRAM)
        if any(pattern.search(reading) for reading, pattern in itertools.product(readings, self._patterns)):
            reason = f'{label} asks before {what}s that delete, push, install, or reach the network.'
            return _Asked(action='command', subject=command, reason=reason, person_only=ceiling)
        return None


def _tool_asks(
    tool_def: ToolDefinition,
    args: dict[str, Any],
    label: str,
    *,
    ceiling: bool = False,
    mode: PermissionMode = 'auto',
) -> _Asked | None:
    """What a mode asks about a call to a tool that is not read-only, `None` for any other tool.

    An `'auto'` ceiling holds none: `_undecided` holds them as the person's own `'auto'` would, so `review` and
    remembering still apply.
    """
    if not _not_read_only(tool_def) or (ceiling and mode == 'auto'):
        return None
    reason = f'{label} asks before a tool that is not read-only.'
    return _Asked(action='tool', subject=_tool_subject(tool_def, args), reason=reason, person_only=ceiling)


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
    sent: dict[str, Any],
    resolved: dict[str, list[tuple[str, str]]],
    command: str | None,
    posix: bool,
    strict: bool = False,
) -> PermissionRule[AgentDepsT] | None:
    """The rule among `rules` deciding a call, or `None` when none applies.

    See `decide` for `sent`, `resolved` and `strict`.
    """
    applying = [rule for rule in rules if await matches_tool_selector(rule.tools, ctx, tool_def)]
    offered = ctx.tools

    def takes(rule: PermissionRule[Any], name: str) -> bool:
        """Whether the called tool or another tool `rule` names declares argument `name`; one not offered now may."""
        others = [offered.get(other) for other in tool_names(rule) or () if other != tool_def.name]
        return _declares(tool_def, name) or any(tool is None or _declares(tool, name) for tool in others)

    return decide(
        applying,
        command=command,
        command_arg=shell_command_arg(tool_def),
        args=args,
        sent=sent,
        takes=takes,
        resolved=resolved,
        posix=posix,
        strict=strict,
    )


def _with_defaults(sent: dict[str, Any], tool_def: ToolDefinition, args: dict[str, Any]) -> dict[str, Any]:
    """`sent` plus the schema default of each argument `tool_def` declares that neither `sent` nor `args` holds.

    Some tools get their arguments only parsed, not validated, before they run, such as a dynamic tool under durable
    execution or an MCP tool, so `args` lacks the defaults filled in when the tool runs. An ask or deny rule has to
    match the value the tool runs with. An allow rule reads only `args`, so a default never makes one match.
    """
    properties = tool_def.parameters_json_schema.get('properties')
    # An external schema, such as an MCP server's, may hold anything here.
    if not is_str_keyed_dict(properties):
        return sent
    defaults: dict[str, Any] = {
        name: schema['default']
        for name, schema in properties.items()
        if name not in sent and name not in args and is_str_keyed_dict(schema) and 'default' in schema
    }
    return {**defaults, **sent}


def _declares(tool_def: ToolDefinition, name: str) -> bool:
    """Whether `tool_def`'s schema declares argument `name`, or sets `additionalProperties` to anything but `false`."""
    schema = tool_def.parameters_json_schema
    properties = schema.get('properties')
    return schema.get('additionalProperties', False) is not False or (
        is_str_keyed_dict(properties) and name in properties
    )


def _check_args(rule: PermissionRule[Any], tool_def: ToolDefinition) -> None:
    """Raise `UserError` when `tool_def`'s schema types one of `rule.args` as something other than a string."""
    schema = tool_def.parameters_json_schema
    properties = schema.get('properties')
    if not is_str_keyed_dict(properties):
        return
    found = schema.get('$defs')
    defs: dict[str, object] = found if is_str_keyed_dict(found) else {}
    memo: dict[str, bool] = {}
    typed = [name for name in rule.args if name in properties and not _may_be_string(properties[name], defs, memo)]
    if typed:
        names = ', '.join(f'`{name}`' for name in typed)
        raise UserError(
            f'A permission rule that {"denies" if rule.verdict == "deny" else "asks about"} calls to '
            f'`{tool_def.name}` globs {names}, which `{tool_def.name}` takes as something other than a string, so '
            'the rule would match none of its calls.'
        )


def _may_be_string(schema: object, defs: dict[str, object], memo: dict[str, bool]) -> bool:
    """Whether a JSON schema may accept a string, following `$ref`s into `defs`; one without a `type` may.

    Each reference is followed once and its answer kept in `memo`, so shared definitions take linear time; one met
    again while it is still being followed, in a cycle, may be a string.
    """
    if schema is True:
        return True
    if not is_str_keyed_dict(schema):
        return False
    ref = schema.get('$ref')
    if (
        isinstance(ref, str)
        and ref.startswith('#/$defs/')
        and (target := defs.get(ref.removeprefix('#/$defs/'))) is not None
    ):
        if ref not in memo:
            memo[ref] = True
            memo[ref] = _may_be_string(target, defs, memo)
        return memo[ref]
    variants = [variant for key in ('anyOf', 'oneOf') if is_object_list(found := schema.get(key)) for variant in found]
    if variants:
        return any(_may_be_string(variant, defs, memo) for variant in variants)
    kind = schema.get('type')
    return kind is None or kind == 'string' or (is_object_list(kind) and 'string' in kind)


_NO_DEFAULT = object()


def _as_sent(call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]) -> bool:
    """Whether `args` are the model's own arguments plus parameter defaults, so a review sees nothing the model didn't.

    A call whose arguments validation coerced or a hook changed is not, and goes to the person unreviewed.
    """
    sent = call.args_as_dict()
    properties: dict[str, Any] = tool_def.parameters_json_schema.get('properties', {})
    return sent.keys() <= args.keys() and all(
        value == sent[key] if key in sent else value == properties.get(key, {}).get('default', _NO_DEFAULT)
        for key, value in args.items()
    )


def _not_read_only(tool_def: ToolDefinition) -> bool:
    """Whether the tool is annotated `ToolAnnotations(read_only=False)`; unset or `True` never counts."""
    return tool_def.annotations is not None and tool_def.annotations.read_only is False


_SECRET_KEY = secrets.token_bytes(32)
"""Keys tool-subject fingerprints to this process, so one seen elsewhere can't be checked against guesses offline."""


def _tool_subject(tool_def: ToolDefinition, args: dict[str, Any]) -> str:
    """A tool call as `name(args)`, the arguments as they serialize, so secrets stay masked and excluded fields out.

    When serialization hides a difference -- a secret's value, an excluded field, an extra apart from the declared
    fields -- a fingerprint keyed to this process follows, so two calls share a subject only when their arguments do.
    """
    shown = json.dumps(to_jsonable_python(args, fallback=repr), sort_keys=True)
    every = json.dumps(to_jsonable_python(_every_value(args), fallback=repr), sort_keys=True)
    if every == shown:
        return f'{tool_def.name}({shown})'
    return f'{tool_def.name}({shown}) [fingerprint {hmac.new(_SECRET_KEY, every.encode(), hashlib.sha256).hexdigest()[:16]}]'


def _every_value(value: object) -> object:
    """`value` with each secret unmasked and models and dataclasses as dicts of all their fields and extras.

    Only ever fingerprinted, never shown.
    """
    if callable(get_secret_value := getattr(value, 'get_secret_value', None)):
        return _every_value(get_secret_value())
    if isinstance(value, BaseModel):
        declared = {name: _every_value(getattr(value, name)) for name in type(value).model_fields}
        # Kept apart from the declared fields, so an extra can't pass for one.
        extra = value.__pydantic_extra__
        return declared | {'__pydantic_extra__': _every_value(extra)} if extra else declared
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _every_value(getattr(value, item.name)) for item in fields(value)}
    return _every_item(value)


def _every_item(value: object) -> object:
    """`value` with each key and item of a container passed through `_every_value`, a set's in a stable order."""
    if isinstance(value, dict):
        items = cast(dict[object, object], value).items()
        # A key that isn't a string, such as a secret, by its unmasked `repr`, which JSON keys allow.
        return {key if isinstance(key, str) else repr(_every_value(key)): _every_value(item) for key, item in items}
    if isinstance(value, set | frozenset):
        return sorted((_every_value(item) for item in cast('set[object]', value)), key=repr)
    if isinstance(value, list | tuple):
        return [_every_value(item) for item in cast('list[object]', value)]
    return value


def _subject(
    tool_def: ToolDefinition, args: dict[str, Any], command: str | None
) -> tuple[PermissionAction, str] | None:
    """What a call does, and which; `None` for a call with no subject."""
    if command is not None:
        return 'command', command
    path = args.get('path')
    if tool_def.tool_kind in WRITE_TOOL_KINDS and isinstance(path, str):
        return 'write', path
    if _not_read_only(tool_def):
        return 'tool', _tool_subject(tool_def, args)
    return None


def _rule_asks(
    rule: PermissionRule[Any], subject: tuple[PermissionAction, str] | None, *, managed: bool = False
) -> _Asked | None:
    """What a rule asks about a call with a subject; `None` for a call without one.

    A managed rule's ask is for a person only.
    """
    if subject is None:
        return None
    source = 'A managed permission rule' if managed else 'A permission rule'
    reason = rule.reason or f'{source} asks before this {_WHAT[subject[0]]}.'
    return _Asked(action=subject[0], subject=subject[1], reason=reason, person_only=managed)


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
        # No subject, so it takes the plain approval flow, like `requires_approval=True`.
        metadata: dict[str, Any] = {'reason': reason} if reason else {}
        if decision.managed:
            metadata |= _PersonOnlyMetadata(permissions=_PersonOnly(person_only=True)).model_dump()
        return ApprovalRequired(metadata=metadata or None)
    return ApprovalRequired(metadata=_AskedMetadata(permissions=asked).model_dump())


def _trace(ctx: RunContext[AgentDepsT], mode: PermissionMode, decision: _Decision) -> None:
    """Record the decision on the call's `execute_tool` span; the reason only with `trace_include_content`."""
    ctx.instrumentation.annotate_tool_call(
        {
            'pydantic_ai.permissions.decision': decision.verdict,
            'pydantic_ai.permissions.source': decision.source,
            'pydantic_ai.permissions.mode': mode,
        },
        content=None if decision.reason is None else {'pydantic_ai.permissions.reason': decision.reason},
    )


def _nests_tool_return(result: object) -> bool:
    """Whether `result` is a list holding a `ToolReturn`, which core rejects with a clear error."""
    return isinstance(result, list) and any(isinstance(item, ToolReturn) for item in cast(list[object], result))


async def _remembered_as(ctx: RunContext[Any], asked: _Asked) -> tuple[WorkspaceRef | None, str | None]:
    """The workspace an approval of `asked` holds in, and where a file write lands, besides its subject.

    The subject stays the path as written: a tool such as an editor's `write_file` may resolve it against another
    directory than the workspace's, so the target alone mustn't let a differently written path run unasked.
    """
    workspace = ctx.workspace
    # A tool's approval doesn't depend on the workspace, which may not exist yet when it is given.
    if asked.action == 'tool':
        return None, None
    # A workspace has its ref once it exists: name the one the call runs in, not none.
    root = await working_dir(workspace)
    if asked.action != 'write' or root is None:
        return workspace.ref, None
    return workspace.ref, (await _reached(workspace, asked.subject, root))[-1]


async def _reached(workspace: Workspace, path: str, root: str) -> list[str]:
    """Where `path` leads from the working directory `root`: joined to it, then with symlinks followed.

    Symlinks are followed only from a location inside the working directory: looking up one outside it, such as a
    Windows network share, would reach it before `FileSystem` refuses the call.
    """
    written = await workspace.resolve(path, base=root)
    if _from_root(workspace.paths, written, root) == written:
        return [written]
    try:
        return [written, await workspace.realpath(written)]
    # `ValueError`: the host can't look up a path holding a NUL, which the model's arguments can.
    except (WorkspaceError, OSError, ValueError):
        return [written]


def _remembered_entry(ctx: RunContext[Any], asked: _Asked) -> _Remembered:
    """The entry a durable run remembers an approval of `asked` by in history: with the workspace the run names.

    Without looking the workspace up, which would add a durable unit that a run recorded before doesn't have, so
    without a write's target either. An approval given before the workspace exists names none, and so holds in any,
    like an entry recorded before approvals named a workspace (see `_remembered_in`).
    """
    workspace = None if asked.action == 'tool' else ctx.workspace.ref
    return _Remembered(conversation_id=ctx.conversation_id, subject=asked.subject, workspace=workspace)


def _from_root(paths: WorkspacePaths, location: str, root: str) -> str:
    """`location` relative to the working directory `root` when inside it, else as it is."""
    inside = location == root or location.startswith(paths.join(root, ''))
    return paths.relpath(location, root) if inside else location


def _remembered_in(messages: Sequence[ModelMessage], remembered: _Remembered, tool_name: str) -> bool:
    """Whether `messages` remember `remembered`; an entry recorded before approvals named a workspace holds in any."""
    for message in messages:
        for part in message.parts:
            found = _remembered_by(part, tool_name)
            if found is not None and found.workspace is None:
                found = found.model_copy(update={'workspace': remembered.workspace})
            if found == remembered:
                return True
    return False


def _remembered_by(part: object, tool_name: str) -> _Remembered | None:
    """The approval a `tool_name` return remembers, read only from the plain data `Permissions` writes.

    That is the shape the registration above holds to a capability's ceiling.
    """
    if not (isinstance(part, ToolReturnPart) and part.tool_name == tool_name and is_str_dict(part.metadata)):
        return None
    namespace = part.metadata.get(_PYDANTIC_AI_METADATA_KEY)
    if not is_str_dict(namespace):
        return None
    try:
        return _RememberedMetadata.model_validate(namespace).permissions
    except ValidationError:
        return None


def person_only_request(metadata: object) -> bool:
    """Whether a deferred call's `metadata` says `Permissions` holds it for a person only to approve.

    A `PermissionRequest` carries the flag as `person_only`. This reads it from a plain approval's metadata, the
    flow a managed `'ask'` on a tool that is neither a command nor a file write takes, so an approval handler can
    offer such a call no approval for the session. Pass `DeferredToolRequests.metadata` for the call; any other
    value is `False`.
    """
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
    return _ApprovalMetadata(approval=_Approval(approved_by=approved_by, remember=remember)).model_dump()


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
                subject=asked.subject,
                reason=asked.reason,
                person_only=asked.person_only,
                protected_matches=asked.protected_matches,
                protected_command=asked.protected_command,
            )
        )
    return found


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
        metadata[call_id] = approval_metadata('person', remember=decision.remember)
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


@dataclass
class _InheritedPermissions(Permissions[AgentDepsT]):
    """The managed layer of a parent run's `Permissions`, as `SubAgents` adds it to a delegate's run."""

    # It holds no `protected_paths`, contributes no toolsets or durable operations, and every call it holds is for a
    # person only, so it never records an approval: it decides from the call alone, and `SubAgents` can add it to a
    # child run under durable execution.
    _safe_at_runtime: ClassVar[bool] = True

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Return `None`: only `SubAgents` builds it, so no agent spec names it."""
        return None

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        """Check no rule here: the parent's `Permissions` checks them against its tools, which a delegate may lack."""
        return tool_defs


class CarriedLayer(TypedDict):
    """The managed layer of one `Permissions`, as data a durable unit's arguments carry."""

    max_mode: PermissionMode
    managed_rules: list[PermissionRuleSpec]
    ask_commands: list[str]
    uncarriable: NotRequired[bool]
    """Set on the one layer that stands in for a layer that couldn't be carried: a delegation in the unit refuses."""


_UNCARRIABLE_RULE = (
    'A `managed_rules` rule whose `tools` is a predicate, or a metadata match JSON would change, such as one holding '
    'a tuple, cannot be carried into a durable unit, such as a `SubAgents` delegation: name the tools, or match '
    'metadata with JSON values.'
)
_UNCARRIABLE = CarriedLayer(max_mode='read-only', managed_rules=[], ask_commands=[], uncarriable=True)

_carried: ContextVar[Sequence[CarriedLayer] | None] = ContextVar('_carried_managed_layer', default=None)
_CARRIED_LAYERS = TypeAdapter(list[CarriedLayer])


def carried_layers(data: object) -> list[CarriedLayer]:
    """The managed layer a durable unit received, validated, so a malformed journal entry fails closed here."""
    return _CARRIED_LAYERS.validate_python(data)


def managed_layer_specs(ctx: RunContext[Any]) -> list[CarriedLayer]:
    """The managed layer of each `Permissions` on `ctx`'s run, as data to carry into a durable unit.

    Raises:
        UserError: a rule's `tools` is a predicate, or a metadata match that JSON doesn't keep, such as a tuple.
    """
    layers = inherited_managed_permissions(ctx)
    return [
        CarriedLayer(
            max_mode=_read(layer.max_mode, ctx),
            managed_rules=[_rule_spec(rule) for rule in layer.managed_rules],
            ask_commands=list(layer.ask_commands),
        )
        for layer in layers
    ]


@contextmanager
def carrying_managed_layer(layers: Sequence[CarriedLayer] | None) -> Generator[None]:
    """Read `layers` as the delegating run's managed layer inside the durable units started meanwhile."""
    token = _carried.set(layers)
    try:
        yield
    finally:
        _carried.reset(token)


@runtime_checkable
class _Delegates(Protocol):
    def _delegates_tool(self, tool_name: str) -> bool: ...


def _carry_layer(ctx: RunContext[Any], call: ToolCallPart) -> None:
    """Carry the run's managed layer into the durable units a delegation starts, only when there is one.

    Set on the call's own context, which a unit receives only when set, so a durable engine records other calls, and
    every call without a layer, as before. A private core field (waiver, #18151).
    """
    if not (ctx.durability.active and (delegation := _delegation(ctx, call))):
        return
    try:
        layers = managed_layer_specs(ctx)
    except UserError:
        if delegation == 'known':
            raise
        # It may not delegate at all, so refuse only if the unit does.
        layers = [_UNCARRIABLE]
    if layers:
        set_permission_layers(ctx, _CARRIED_LAYERS.dump_python(layers))


def _delegation(ctx: RunContext[Any], call: ToolCallPart) -> Literal['known', 'possible'] | None:
    """Whether the call starts a delegation: its toolset's own name for the tool, under any renaming wrapper.

    A tool a `DynamicToolset` provides is a possible one: its factory may build a delegation only inside the unit.
    """
    tool: Any = None if ctx.tool_manager is None else (ctx.tool_manager.tools or {}).get(call.tool_name)
    # A call being executed has its tool in the run's manager.
    if tool is None:  # pragma: no cover
        return None
    toolsets: list[object] = []
    tool.toolset.apply(toolsets.append)
    if any(isinstance(toolset, DynamicToolset) for toolset in toolsets):
        return 'possible'
    while (source := getattr(tool, 'source_tool', None)) is not None:
        tool = source
    name: str = getattr(tool, 'original_name', None) or tool.tool_def.name
    delegates = (
        isinstance(toolset, _Delegates) and toolset._delegates_tool(name)  # pyright: ignore[reportPrivateUsage]
        for toolset in toolsets
    )
    return 'known' if any(delegates) else None


def _rule_spec(rule: PermissionRule[Any]) -> PermissionRuleSpec:
    """`rule` as data that matches the same tools after a durable engine's JSON round trip."""
    tools = rule.tools
    selector: SerializableToolSelector | None
    if isinstance(tools, str):
        selector = tools if tools == 'all' else [tools]
    elif callable(tools):
        selector = None
    elif isinstance(tools, Sequence):
        selector = list(tools)
    else:
        selector = tools if json.loads(json.dumps(tools, default=repr)) == tools else None
    if selector is None:
        raise UserError(_UNCARRIABLE_RULE)
    spec = PermissionRuleSpec(verdict=rule.verdict, tools=selector, args=dict(rule.args))
    if rule.command is not None:
        spec['command'] = rule.command
    if rule.reason is not None:
        spec['reason'] = rule.reason
    return spec


def inherited_managed_permissions(ctx: RunContext[AgentDepsT]) -> list[Permissions[AgentDepsT]]:
    """The managed layer of each `Permissions` on `ctx`'s run, for a `SubAgents` delegate to inherit.

    Each is a `Permissions` holding only the `max_mode` it has for `ctx`'s run, its `managed_rules`, and the
    `ask_commands` an `'auto'` `max_mode` asks about, so the person's own `mode` and `rules` reach a delegate only
    through `shared_capabilities`. A `PermissionRule.tools` predicate in `managed_rules` is called with the
    delegate's run context.

    Inside a durable unit, whose context carries the agent but not the run's capabilities, the layer the delegating
    call carried in its arguments is added to the agent's own, each its own `Permissions`, so what was carried can
    only narrow the agent's current limits. A `max_mode` function the unit's context can't answer reads as
    `'read-only'`.
    """
    capabilities, in_unit = _run_capabilities(ctx)
    own = [
        layer
        for permissions in _permissions(capabilities)
        if (layer := _managed_layer(permissions, ctx, in_unit=in_unit)) is not None
    ]
    carried = _carried.get() if in_unit else None
    if carried is not None and ctx.agent is None:
        raise UserError(
            "A managed permission layer can't be applied here: under the deprecated `TemporalAgent` with a custom "
            "`temporalize_toolset_func`, the tool's unit has no agent to check it against. Use `TemporalDurability` "
            'on the agent instead, or no managed permissions for that tool.'
        )
    if carried is not None and any(layer.get('uncarriable') for layer in carried):
        raise UserError(_UNCARRIABLE_RULE)
    inherited = [
        _InheritedPermissions[AgentDepsT].from_spec(
            max_mode=layer['max_mode'], managed_rules=layer['managed_rules'], ask_commands=layer['ask_commands']
        )
        for layer in carried or ()
    ]
    return [*inherited, *own]


def _permissions(capabilities: Iterable[AbstractCapability[AgentDepsT]]) -> Iterator[Permissions[AgentDepsT]]:
    """Each `Permissions` among `capabilities`, wrapped or not."""
    for capability in capabilities:
        for candidate in wrapper_chain(capability):
            if isinstance(candidate, Permissions):
                yield candidate


def _run_capabilities(ctx: RunContext[AgentDepsT]) -> tuple[Iterable[AbstractCapability[AgentDepsT]], bool]:
    """The run's capabilities, or inside a durable unit, the agent's own; and which.

    A rebuilt `DurableRunContext` is a unit even when an engine subclass gives it a `capabilities` mapping.
    """
    if not isinstance(ctx, DurableRunContext):
        try:
            return ctx.capabilities.values(), False
        except UserError:
            pass
    # Every durable engine's unit carries the live context or one rebuilt with its agent, except the deprecated
    # `TemporalAgent` with a custom six-argument `temporalize_toolset_func`, where a carried layer is refused.
    return (() if ctx.agent is None else leaf_capabilities(ctx.agent.root_capability)), True


def _managed_layer(
    permissions: Permissions[AgentDepsT], ctx: RunContext[AgentDepsT], *, in_unit: bool = False
) -> _InheritedPermissions[AgentDepsT] | None:
    """The managed layer of `permissions`, with its `max_mode` read for `ctx`'s run, or `None` when it has none.

    In a durable unit, a `max_mode` function that reads a field the unit's context doesn't carry reads as `'read-only'`.
    """
    try:
        max_mode = _read(permissions.max_mode, ctx)
    except UserError:
        if not in_unit:
            # In process, the parent's own `Permissions` reads the same function first and fails the call there.
            raise  # pragma: no cover
        max_mode = 'read-only'
    if max_mode == 'full' and not permissions.managed_rules:
        return None
    return _InheritedPermissions[AgentDepsT](
        max_mode=max_mode, managed_rules=permissions.managed_rules, ask_commands=permissions.ask_commands
    )
