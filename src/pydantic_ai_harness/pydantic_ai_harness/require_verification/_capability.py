"""Send an agent that edited code back to verify it before the run ends."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from fnmatch import fnmatch
from typing import Any, ClassVar

from pydantic_ai import CallToolsNode, DeferredToolRequests, PendingModelResponse, RunContext
from pydantic_ai._capability_parts import check_operator_text
from pydantic_ai.capabilities import AbstractCapability, AgentNode, CapabilityOrdering, CapabilityState, NodeResult
from pydantic_ai.capabilities.abstract import ValidatedToolArgs
from pydantic_ai.messages import (
    InstructionCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    OperatorSource,
    OperatorText,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.tools import AgentDepsT, ToolDefinition
from pydantic_ai_harness._output import TRUNCATED_METADATA_KEY, TRUNCATION_MARKER_START
from pydantic_ai_harness._shell_command import (
    shell_command,
    shell_command_arg,
    starts_background_command,
)
from pydantic_ai_harness._typeguards import is_mapping, is_tool_return
from pydantic_ai_harness._warn import warn_deferred_control
from pydantic_ai_harness.file_system._tool_kinds import EDIT_FILE_KIND, WRITE_FILE_KIND
from pydantic_ai_harness.permissions._capability import _GIT_GLOBAL_OPTIONS, _command_readings  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_harness.require_verification._events import CompletionUnverifiedEvent
from pydantic_ai_harness.shell._jobs import EXIT_CODE_METADATA_KEY, metadata_exit_code
from pydantic_ai_harness.tool_output_limits import ToolOutputLimits
from pydantic_ai_harness.wrap_up_at_limits import WrapUpPart
from pydantic_graph import End

DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS = (
    'You edited code, but no verification has passed since your last edit. Run the relevant tests, lint, '
    'type checks, or build now, each as its own foreground command whose output is not piped or followed by '
    'another command, so its exit status shows whether it passed. If verification cannot run, explain the '
    'concrete blocker instead of claiming the work is verified.'
)
"""What `RequireVerification` tells the agent each time it sends the run back, unless `instructions` is set."""

DEFAULT_VERIFICATION_COMMANDS: tuple[str, ...] = (
    # `ruff format`, `black` and `isort` count only with `--check` or `--diff` later in the step. `_verifies` matches
    # only steps without `;`, `&`, `|` or a newline, so the first place one of them appears decides, and the atomic
    # group commits to it, so the lookahead runs once per match attempt. Folded into one alternative with the other
    # tools, the lookahead would re-read the rest of the step for each way `(?:\S*/)?` and `(?:\s+-\S+)*` can split
    # it at a `/` or a flag, which takes quadratic time on a long step such as `black/black/.../black x`.
    r'\A(?<!\S)(?:'
    r'(?:(?:uv|poetry|pipenv|hatch|pdm)\s+run(?:\s+-\S+)*\s+)?(?:(?<!\S)(?:\S*/)?python3?\s+-m\s+)?(?<!\S)(?:\S*/)?'
    r'(?:pytest|py\.test|unittest|tox|nox|mypy|pyright|basedpyright|ty\s+check|ruff\s+check)\b'
    r'|(?>(?:(?:uv|poetry|pipenv|hatch|pdm)\s+run(?:\s+-\S+)*?\s+)??(?:(?<!\S)(?:\S*?/)??python3?\s+-m\s+)??'
    r'(?<!\S)(?:\S*?/)??(?:ruff\s+format|black|isort)\b)'
    r'(?=[^;&|\n]*\s--(?:check|diff)))',
    r'(?:npm|pnpm|yarn|bun)'
    r'(?:\s+(?>workspace\s+\S+|-\S+(?:\s+(?!(?:run|test|lint|typecheck|check|build|workspace)\b)[^-\s]\S*)?))*'
    r'\s+(?:run\s+)?(?:test|lint|typecheck|check|build)\b',
    r'(?<!\S)(?:npx\s+)?(?<!\S)(?:\S*/)?(?:tsc|eslint|vitest|jest)\b',
    r'(?:cargo(?:\s+\+\S+)?|go|dotnet)\s+(?:test|build|check|clippy|vet)\b',
    r'(?:make|just)\s+(?:\S+\s+)*?(?:test|lint|typecheck|check|build)\w*\b',
    r'(?:mvn|gradle|\./mvnw|\./gradlew)\s+(?:\S+\s+)*?(?:test|verify|check|build)\b',
)
"""Regular expressions for the commands that count as verification, matched at the start of a command's steps."""

DEFAULT_EDIT_COMMANDS: tuple[str, ...] = (
    r'(?:^|(?<=[;&|(\n]))(?<![ \t])[ \t]*+(?:(?:uv|poetry|pipenv|hatch|pdm)\s+run\s+)?(?:ruff\s+format|black|isort|cargo\s+fmt|gofmt\s+-w)\b'
    r'(?![^;&|\n]*\s--(?:check|diff))',
    r'--(?:fix|write)\b',
    r'(?<![\w-])(?:sed|perl)(?:\s+-\w+)*\s+-\w*i',
    r'\bgit\s+(?:apply|am|checkout|cherry-pick|merge|mv|pull|rebase|reset|restore|revert|rm|stash|switch)\b',
    r'(?<![\w-])(?:patch|mv|cp|rm|tee)\s',
    r'(?<![\w-])(?:ba|z|da)?sh\s+-\w*c\b',
    r'(?<![\w-])(?:python3?\s+(?:-c|-)(?=\s|$)|(?:node|ruby|perl)\s+-e\b)',
    r'(?<![\d&>-])>>?(?!&|\s*/dev/null)',
)
"""Regular expressions for the commands that count as edits, searched for anywhere outside quoted strings, and
again in the command with the options `git` takes before its subcommand removed, quoted values read first, so
`git -C "sub dir" reset --hard` counts like `git reset --hard`."""

_ASSIGNMENTS = re.compile(r'^(?:env\s+)?(?:\w+=\S*\s+)*')
_MASKING = re.compile(r'[|&]')
_STATEMENT_SEPARATOR = re.compile(r'[;\n]')
_PROBE = re.compile(r'(?<!\S)(?:--version|--help|-h|--collect-only|--co|--exit-zero)(?!\S)')
_RUN_TOOLS = frozenset({'uv', 'poetry', 'pipenv', 'hatch', 'pdm'})
_PYTHON_PROGRAM = re.compile(r'(?:\S*/)?python3?')
_PYTEST_PROGRAM = re.compile(r'(?:\S*/)?(?:pytest|py\.test)')
_SHORT_FLAGS = re.compile(r'-[A-Za-z]+')
_SHORT_CIRCUIT = re.compile(r'(?<![\w/.-])(?:exit|exec|return)\b')
_FD_DUPLICATION = re.compile(r'(?<!\d)\d*[<>]&(?:\d+|-)')
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_FAILED = (
    '[exit code:',
    '[Command timed out',
    '[File-size limit exceeded',
    '[Command failed with max_file_bytes',
    '[exited with code',
    '[terminated by signal',
)
"""The last line of a failed command's result from `Shell`'s tools and ACP's `run_command`."""
_CUT_TAIL = re.compile(re.escape(TRUNCATION_MARKER_START) + r', showing last (\d+) chars')
_TRAILER_ROOM = 200
"""Characters a failure trailer needs at the end of a result: a tail cut shorter than this may have lost one."""
_FILE_EDIT_KINDS = (WRITE_FILE_KIND.id, EDIT_FILE_KIND.id)
_SUPERVISOR = re.compile(r'PID: \d+ \(supervisor\b')
"""The handles header of the `shell` tool's result, before its output, log, and status lines."""


@dataclass(kw_only=True)
class VerificationRequiredPart(
    InstructionCapabilityPart, namespace='require_verification', name='verification_required'
):
    """The instruction `RequireVerification` adds to the conversation when it sends the run back to verify.

    Its `content` is the capability's `instructions`, in the application's voice. Find redirects in history by this
    type.
    """

    attempt: int
    """Which of the run's redirects it is, from 1. Never sent to the model."""


@dataclass
class _Ledger:
    """What a run has edited and verified, and how often it was sent back."""

    edits: int = 0
    started: dict[str, int] = field(default_factory=dict[str, int])
    """The edits that preceded each running verification command, by tool call id."""
    results: dict[str, bool] = field(default_factory=dict[str, bool])
    """Whether each verification command since the last edit passed, by command."""
    attempts: int = 0
    reported: bool = False
    calls: int = 0
    calls_at_redirect: int = 0
    command_args: dict[str, str] = field(default_factory=dict[str, str])
    """The argument that holds the command, by the name of each tool that takes a shell command."""


@dataclass(kw_only=True)
class RequireVerification(AbstractCapability[AgentDepsT]):
    """Send the agent back to verify its code edits before the run ends.

    A successful `FileSystem` `write_file` or `edit_file` call, an ACP editor `write_file` call, or a shell
    command matching `edit_commands`, is an edit and makes earlier verification results stale. A shell command matching
    `verification_commands` records whether it passed. When the run would end after an edit and the
    latest run of every verification command since then did not pass, a
    [`VerificationRequiredPart`][pydantic_ai_harness.require_verification.VerificationRequiredPart] carrying
    `instructions` is added and the model answers again, up to `max_attempts` times per run. A run that
    still ends unverified emits a `CompletionUnverifiedEvent`.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness import FileSystem, RequireVerification, Shell

    agent = Agent('anthropic:claude-opus-5-5', capabilities=[FileSystem(), Shell(), RequireVerification()])
    ```
    """

    telemetry_namespace = 'require_verification'

    max_attempts: int = 2
    """How many times per run the agent is sent back to verify."""

    instructions: str = DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS
    """What the agent is told each time it is sent back."""

    verification_commands: Sequence[str] = DEFAULT_VERIFICATION_COMMANDS
    """Regular expressions for the commands that count as verification."""

    edit_commands: Sequence[str] = DEFAULT_EDIT_COMMANDS
    """Regular expressions for the commands that count as edits."""

    exempt_paths: Sequence[str] = ('*.md', '*.mdx', '*.rst')
    """Glob patterns for the files whose edits need no verification."""

    _verification: tuple[re.Pattern[str], ...] = field(init=False, repr=False, compare=False)
    _edit: tuple[re.Pattern[str], ...] = field(init=False, repr=False, compare=False)
    # Only hooks read and change it, in the run's own code, which a durable engine replays, so the default
    # `tool_access='refuse'` keeps it out of every durable unit's payload.
    _ledger: ClassVar[CapabilityState[_Ledger]] = CapabilityState(_Ledger)

    def __post_init__(self) -> None:
        warn_deferred_control('RequireVerification', self.defer_loading)
        if self.max_attempts < 0:
            raise ValueError(f'`max_attempts` must be at least 0, got {self.max_attempts}.')
        try:
            self._verification = tuple(re.compile(pattern) for pattern in self.verification_commands)
            self._edit = tuple(re.compile(pattern) for pattern in self.edit_commands)
        except re.error as error:
            raise ValueError(f'RequireVerification has an invalid command pattern: {error}') from error
        check_operator_text(self.instructions, what='`RequireVerification.instructions`')

    def get_ordering(self) -> CapabilityOrdering:
        """Run inside `ToolOutputLimits`, so results are read before it truncates, spills, or summarizes them."""
        return CapabilityOrdering(wrapped_by=(ToolOutputLimits,))

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        """Note which tools take a shell command, to read edits from the history of a resumed run."""
        command_args = self._ledger(ctx).command_args
        for tool_def in tool_defs:
            if (name := shell_command_arg(tool_def)) is not None:
                command_args[tool_def.name] = name
        return tool_defs

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> RequireVerification[AgentDepsT]:
        """Return a fresh instance, so an instance registered more than once keeps a ledger for each registration.

        The edits, results, and attempts themselves are per-run capability state, kept for each `for_run` copy apart
        from the others.
        """
        return replace(self)

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        """Note how many edits preceded a verification command, as calls in one response run in parallel."""
        # A command started in the background is not a check, even if it finished before the tool returned.
        if (
            (command := shell_command(tool_def, args)) is not None
            and args.get('mode') != 'background'
            and self._verifies(command)
        ):
            ledger = self._ledger(ctx)
            ledger.started[call.tool_call_id] = ledger.edits
        return args

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        """Record a successful edit or verification command."""
        ledger = self._ledger(ctx)
        ledger.calls += 1
        edits_before = ledger.started.pop(call.tool_call_id, None)
        if tool_def.tool_kind in _FILE_EDIT_KINDS:
            if not self._exempt(args.get('path')):
                _mark_edit(ledger)
        elif (command := shell_command(tool_def, args)) is not None:
            self._record_command(ledger, command, edits_before, result, background=starts_background_command(tool_def))
        return result

    def _exempt(self, path: object) -> bool:
        return isinstance(path, str) and any(fnmatch(path, pattern) for pattern in self.exempt_paths)

    def _edited_before_resume(
        self, messages: Sequence[ModelMessage], run_id: str | None, command_args: dict[str, str]
    ) -> bool:
        """Whether an earlier run in this turn, which paused for its caller, made an edit."""
        returned = {
            part.tool_call_id
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.outcome == 'success'
        }
        turn_start = max(
            (
                index
                for index, message in enumerate(messages)
                if isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart) for part in message.parts)
            ),
            default=0,
        )
        return any(
            isinstance(part, ToolCallPart) and part.tool_call_id in returned and self._is_edit(part, command_args)
            for message in messages[turn_start:]
            if isinstance(message, ModelResponse) and message.run_id != run_id
            for part in message.parts
        )

    def _is_edit(self, call: ToolCallPart, command_args: dict[str, str]) -> bool:
        """Whether a call from history was an edit: a `FileSystem` or ACP editor write, or a shell command matching `edit_commands`."""
        args = call.args_as_dict()
        if call.tool_kind in _FILE_EDIT_KINDS:
            return not self._exempt(args.get('path'))
        name = command_args.get(call.tool_name)
        command = None if name is None else args.get(name)
        return isinstance(command, str) and self._is_edit_command(command)

    def _is_edit_command(self, command: str) -> bool:
        # `git -C sub reset --hard` runs `git reset`, so the edit patterns also see the command without git's
        # options. Readings come first, quoted strings removed after, so a quoted option value keeps the
        # subcommand from being read as that value, as in `git -C "sub dir" reset --hard`.
        readings = _command_readings(command, (('git', _GIT_GLOBAL_OPTIONS),))
        return any(pattern.search(_QUOTED.sub('', reading)) for reading in readings for pattern in self._edit)

    def _record_command(
        self, ledger: _Ledger, command: str, edits_before: int | None, result: object, *, background: bool
    ) -> None:
        if self._is_edit_command(command):
            _mark_edit(ledger)
            return
        # A verification that an edit in a parallel call may have raced, or no verification at all, records nothing.
        if edits_before != ledger.edits:
            return
        # A tool that only starts its command has no result to read, whatever its text says.
        if (passed := None if background else _passed(result)) is None:
            ledger.results.pop(command, None)
        else:
            ledger.results[command] = passed

    async def after_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        result: NodeResult[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        """Send an unverified run back to the model, or report that it ended unverified."""
        # As in `RefineOutput`: a run paused for its caller, `Agent.run_stream()`'s own end node, and an
        # output that came from no model request cannot take another turn.
        ledger = self._ledger(ctx)
        if not (
            isinstance(node, CallToolsNode)
            and node.model_response.model_name is not None
            and isinstance(result, End)
            and not isinstance(result.data.output, DeferredToolRequests | PendingModelResponse)
            and (ledger.edits or self._edited_before_resume(ctx.messages, ctx.run_id, ledger.command_args))
            and not (ledger.results and all(ledger.results.values()))
        ):
            return result
        # A model that answers a redirect without calling a tool has explained a blocker: asking again repeats it.
        # A response to a `WrapUpAtLimits` request cannot take another turn or call tools.
        if (
            ledger.attempts < self.max_attempts
            and (not ledger.attempts or ledger.calls > ledger.calls_at_redirect)
            and not _wrapped_up(ctx.messages)
        ):
            ledger.attempts += 1
            ledger.calls_at_redirect = ledger.calls
            ctx.instrumentation.record_decision(
                'verification required', attributes={'pydantic_ai.require_verification.attempt': ledger.attempts}
            )
            redirect = VerificationRequiredPart(
                content=OperatorText(self.instructions), source=OperatorSource(), attempt=ledger.attempts
            )
            ctx.enqueue(redirect, priority='when_idle')
        elif not ledger.reported:
            # Something else, like `RefineOutput`, can still continue the run: report its first unverified end once.
            ledger.reported = True
            ctx.instrumentation.record_decision(
                'completion unverified', attributes={'pydantic_ai.require_verification.attempts': ledger.attempts}
            )
            failed = [command for command, passed in ledger.results.items() if not passed]
            await ctx.emit(CompletionUnverifiedEvent(attempts=ledger.attempts, failed_commands=failed))
        return result

    def _verifies(self, command: str) -> bool:
        """Whether `command` runs a verification whose exit status no other part of it can hide.

        The exit status is the last `;`- or newline-separated statement's, so the check must be in it,
        joined only by `&&` to the rest of that statement.
        """
        if '$(' in command or '`' in command:
            return False
        # Separators, pipes, and words inside quotes are literal text, not shell syntax.
        text = _FD_DUPLICATION.sub('', _QUOTED.sub("''", command.replace('\\\n', ' ')))
        statements = [statement for statement in _STATEMENT_SEPARATOR.split(text) if statement.strip()]
        if not statements or _SHORT_CIRCUIT.search(text):
            return False
        steps = [_ASSIGNMENTS.sub('', step.strip(), count=1) for step in statements[-1].split('&&')]
        if any(_MASKING.search(step) for step in steps):
            return False
        return any(
            not _PROBE.search(step) and not _version_only(step) and pattern.match(step)
            for step in steps
            for pattern in self._verification
        )


def _mark_edit(ledger: _Ledger) -> None:
    # Any edit makes every earlier result stale. Narrowing that to the edits a check depends on would need
    # its full dependency closure (fixtures, config, imports), and a wrong guess there passes unverified work.
    ledger.edits += 1
    ledger.results.clear()


def _after_runner(words: Sequence[str]) -> Sequence[str]:
    """`words` without a leading `<tool> run [options]`, then `npx` or `python -m`."""
    start = 0
    if len(words) > 1 and words[0] in _RUN_TOOLS and words[1] == 'run':
        start = 2
        while start < len(words) and words[start].startswith('-'):
            start += 1
    if words[start : start + 1] == ['npx']:
        return words[start + 1 :]
    if len(words) > start + 1 and _PYTHON_PROGRAM.fullmatch(words[start]) and words[start + 1] == '-m':
        return words[start + 2 :]
    return words[start:]


def _version_only(step: str) -> bool:
    """Whether `step` only asks a program for its version, so it runs nothing: `pytest -V`, not `mvn -V verify`.

    pytest prints its version, before it collects anything, when exactly one argument is `-V` or `--version`, or when
    the `V`s in its short flags (`-qVV`) plus its `--version` arguments number two or more. `pytest -qV tests` runs the
    tests. This is a heuristic nudge: a probe that is quoted, escaped or set through the environment is not recognized.
    """
    words = _after_runner(step.split())
    if not words:
        return False
    program, args = words[0], words[1:]
    if '-V' in args and all(_SHORT_FLAGS.fullmatch(arg) for arg in args):
        return True
    if not _PYTEST_PROGRAM.fullmatch(program):
        return False
    flags = [arg for arg in args if arg in ('-V', '--version')]
    versions = args.count('--version') + sum(arg.count('V') for arg in args if _SHORT_FLAGS.fullmatch(arg))
    return len(flags) == 1 or versions >= 2


def _wrapped_up(messages: Sequence[ModelMessage]) -> bool:
    """Whether the request answered by the latest model response carried a `WrapUpPart`."""
    responses = [index for index, message in enumerate(messages) if isinstance(message, ModelResponse)]
    start = responses[-2] + 1 if len(responses) >= 2 else 0
    end = responses[-1] if responses else 0
    return any(isinstance(part, WrapUpPart) for message in messages[start:end] for part in message.parts)


def _tail_too_short_for_a_trailer(result: str) -> bool:
    """Whether `max_output_chars` cut the start of `result` and kept too little for a failure trailer to survive."""
    cut = _CUT_TAIL.match(result)
    return cut is not None and int(cut[1]) < _TRAILER_ROOM


def _passed_from_text(result: str, *, cut: bool = False) -> bool | None:
    """Whether plain shell output reports a command that passed; `None` while it is still running."""
    # The last four lines, each one whole: the command's own output comes before the `shell` tool's handles.
    lines = result.rstrip().rsplit('\n', 4)[-4:]
    if len(lines) == 4 and _SUPERVISOR.match(lines[0]):
        try:
            status: object = json.loads(lines[3])
        except ValueError:
            return None
        exit_code = metadata_exit_code(status)
        return exit_code == 0 if exit_code is not None else None
    if len(lines) >= 3 and _SUPERVISOR.match(lines[-3]) or result.startswith('Started background command:'):
        return None
    if lines[-1].startswith(_FAILED):
        return False
    # A cut can take the failure trailer with it, so the rest is no evidence of a pass.
    return None if cut or _tail_too_short_for_a_trailer(result) else True


def _passed(result: object) -> bool | None:
    """Whether a shell tool's result reports a command that passed; `None` while it is still running.

    A `ToolReturn` carrying an `exit_code` key in its `metadata` (as the `shell` tool returns) is
    decided from that value without parsing text. Otherwise a `ToolReturn` unwraps to its
    `return_value` and falls back to `_passed_from_text`.
    """
    if is_tool_return(result):
        metadata: object = result.metadata
        if is_mapping(metadata) and EXIT_CODE_METADATA_KEY in metadata:
            exit_code = metadata_exit_code(metadata)
            return exit_code == 0 if exit_code is not None else None
        cut = is_mapping(metadata) and metadata.get(TRUNCATED_METADATA_KEY) is True
        result = result.return_value
    else:
        cut = False
    return _passed_from_text(result, cut=cut) if isinstance(result, str) else None
