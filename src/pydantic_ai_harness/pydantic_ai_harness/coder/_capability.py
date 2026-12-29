"""Complete coding-agent harness assembled from regular capabilities."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, get_args

from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    CompactionRequest,
    CompactionResult,
    ValidatedToolArgs,
    WrapperCapability,
)
from pydantic_ai.capabilities.abstract import (
    _serves_compaction_for,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.capabilities.combined import (
    _ctx_for_active_cap,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.exceptions import ModelRetry, ToolFailed, UnexpectedModelBehavior
from pydantic_ai.messages import Authority, InstructionPart, ToolCallPart
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness._coding_helpers import _DefaultCaching, _SetToolStrict
from pydantic_ai_harness._from_spec import use_default_from_spec
from pydantic_ai_harness._workspace import RequireWorkspace, WorkingDirWorkspace
from pydantic_ai_harness.coder._instructions import (
    BENCHMARK_INSTRUCTIONS,
    Autonomy,
    coder_instructions,
    model_specific_instructions,
    repo_context_notes,
)
from pydantic_ai_harness.compaction import ClearToolResults
from pydantic_ai_harness.compaction._fallback_window import (
    _FallbackWindowThreshold,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_harness.detect_loops import DetectLoops
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.repair_tool_arguments import RepairToolArguments
from pydantic_ai_harness.repo_context import RepoContext
from pydantic_ai_harness.shell import MAX_FOREGROUND_WAIT, Shell
from pydantic_ai_harness.skills import Skills
from pydantic_ai_harness.skills._loader import DiscoveryBudget
from pydantic_ai_harness.sub_agents import SubAgents, TaskControl
from pydantic_ai_harness.sub_agents._tasks import ASK_PARENT_TOOL_NAME
from pydantic_ai_harness.sub_agents._toolset import CONTROL_TOOL_NAMES, CREATE_AGENT_TOOL_NAME, delegation_depth
from pydantic_ai_harness.tool_output_limits import Band, Spill, ToolOutputLimits, Truncate
from pydantic_ai_harness.wrap_up_at_limits import WrapUpAtLimits

if TYPE_CHECKING:
    from pydantic_ai._instructions import AgentInstructions

FILE_TOOL_NAMES: tuple[str, ...] = ('read_file', 'write_file', 'edit_file', 'list_files', 'grep')
"""The `FileSystem` tools `Coder` registers; `shell` covers directory creation, file metadata, and the rest."""


class _BoundToolOutputs(ToolOutputLimits[AgentDepsT]):
    # Unsets only the class-level default id, which is what the combine policy reads: two instances
    # sharing an id raise instead of merging as one configuration stated twice, so the `Anonymous`
    # `combine` of its test case holds. Instances still default to `id='tool_output_limits'` through the
    # inherited `__init__`; `Coder` passes `id='coder_tool_output_limits'`, which keeps its bound
    # limits separate from a standalone `ToolOutputLimits`.
    id: str | None = None

    def get_toolset(self) -> None:
        """No spill-query tools: spills are files in the run's workspace, which `Coder`'s `read_file` and `grep` read."""
        return None


class _CoderClearToolResults(ClearToolResults[AgentDepsT]):
    """`ClearToolResults` that leaves the requests any capability may serve to the other strategies in the run.

    Core gives a request any capability may serve, like another `CompactionThreshold`'s, a `/compact` command's or
    one the model asked for, to the first `compact_history` hook in capability order. Answering those while another
    strategy is bound after `Coder` would make it run only when there's nothing left to clear, so it leaves them to
    that strategy. A strategy listed before `Coder` was already asked and declined, so with only those, or none, it
    answers them as a plain `ClearToolResults` does. A request scoped to it, like `Coder`'s own threshold's, and one
    after the model rejected a request as too long, it always answers. A request scoped to other capabilities only
    reaches it on their `fallback`, after they declined, and then it steps aside only for a strategy outside that scope.
    """

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        if request.reason != 'context_overflow':
            # A scoped request is matched by core's own rule: one for this capability, a wrapper around it, or the
            # `Coder` that bundles it. One scoped elsewhere is a fallback whose scoped capabilities already declined.
            scope = request.capabilities
            if (scope is None or not _serves_compaction_for(self, scope)) and self._another_strategy(ctx, scope or ()):
                return None
        return await super().compact_history(ctx, request)

    def _another_strategy(self, ctx: RunContext[AgentDepsT], declined: Sequence[AbstractCapability[Any]]) -> bool:
        """Whether core would still ask a strategy of the run, besides this one and `declined`, to compact.

        Core asks the capabilities in dispatch order and stops at the first that compacts, so the strategies before
        this one already declined: only the ones after it count. It walks the run's root capability the way core's
        dispatch does, so a deferred strategy counts once it's loaded, including one in a deferred group or behind a
        deferred wrapper, whose hook core skips until the group or wrapper is loaded.
        """
        root = ctx.root_capability
        if root is None:  # pragma: lax no cover
            return False
        return self._serving_after_self(root, ctx, declined)

    def _serving_after_self(
        self,
        capability: AbstractCapability[AgentDepsT],
        ctx: RunContext[AgentDepsT],
        declined: Sequence[AbstractCapability[Any]],
    ) -> bool:
        """Whether a strategy after this one in `capability`, which holds it, would be asked to compact."""
        if capability is self or (cap_ctx := _ctx_for_active_cap(capability, ctx)) is None:
            return False
        # It holds this one, like the run's root, a group or a wrapper around `Coder`: look at what it holds, in
        # dispatch order. A `ClearToolResults` holds nothing, so only a wrapper or a combined capability gets here.
        if isinstance(capability, WrapperCapability):
            return self._serving_after_self(capability.wrapped, cap_ctx, declined)
        assert isinstance(capability, CombinedCapability)
        children: Sequence[AbstractCapability[AgentDepsT]] = capability._dispatch  # pyright: ignore[reportPrivateUsage]
        for index, child in enumerate(children):
            if _serves_compaction_for(child, (self,)):
                return self._serving_after_self(child, cap_ctx, declined) or any(
                    self._would_compact(later, cap_ctx, declined) for later in children[index + 1 :]
                )
        return False  # pragma: lax no cover

    @staticmethod
    def _would_compact(
        capability: AbstractCapability[AgentDepsT],
        ctx: RunContext[AgentDepsT],
        declined: Sequence[AbstractCapability[Any]],
    ) -> bool:
        """Whether core would ask `capability`, unless it's in `declined`, to compact, by its own dispatch rule."""
        return (
            capability._has_compact_history
            and not _serves_compaction_for(capability, declined)
            and (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None
            and capability._handles_compact_history(cap_ctx)
        )


@dataclass
class _ReportExhaustedRetries(AbstractCapability[AgentDepsT]):
    """Returns a tool's last error to the model once its retry budget is spent, instead of ending the run.

    A tool that keeps asking for a retry (a stale `edit_file` match, a denied path) would otherwise
    raise `UnexpectedModelBehavior` and discard the whole run. The model gets the error as a failed
    tool result and can change approach; run-level usage limits still bound a model that never does.
    """

    async def on_tool_execute_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> Any:
        cause = error.__cause__
        if not isinstance(error, UnexpectedModelBehavior) or not isinstance(cause, ModelRetry):
            raise error
        raise ToolFailed(
            f'{cause.message}\n\n`{call.tool_name}` has failed several times in a row. Do not repeat the same '
            'call: check the current state and try a different approach.'
        ) from error


MAX_READ_CHARS = 50_000
"""Characters of complete lines per `read_file`, below the output cap."""

MAX_IMAGE_SIDE = 1024
"""Longest side, in pixels, of an image `read_file` returns; a larger one is downscaled to it.

Providers reject images over their own size limits, or downscale them themselves
after the full-size upload.
"""

MAX_OUTPUT_CHARS = 64000
"""Characters of a tool result over which it is spilled to the workspace, and kept if the spill can't be written."""

MAX_FILE_TOOL_RETRIES = 5
"""Consecutive retries each file tool allows before its execution errors come back as plain failures.

A denied path or a stale edit is corrected from the error message. With the agent's default
budget of one, a second consecutive mistake with the same tool ends a long autonomous run
and discards its work.
"""


@dataclass
class _CoderGuidance(AbstractCapability[AgentDepsT]):
    """Literal coding guidance, with the delegate text chosen when this run is a delegate.

    `Coder` is flattened into the agent's capability list, so this leaf is what `for_run` reaches.
    The texts are strings: a function would be dynamic, and the static prompt-cache prefix ends at
    the first dynamic part. It contributes no toolset. `id` is set on the instance, not as a class
    default, so two copies are rejected rather than merged. A delegate's text comes from
    `delegation_depth()`, which the delegating run sets before the child run is awaited, and which
    a recorded delegation sets again on the worker. The text only some models get, such as the rule against
    unrequested delegation for models whose profile sets `delegates_unprompted`, is in blocks of its own: see
    `model_specific_instructions`.
    """

    guidance: str
    delegated_guidance: str
    model_specific: tuple[Callable[[RunContext[AgentDepsT]], InstructionPart], ...] = ()
    """The blocks from `model_specific_instructions`, resolved against the model handling each request.

    When there are any, they can differ between models, so running on a `FallbackModel` gets a warning.
    """
    instruction_file_notes: tuple[str, str] | None = None
    """The notes from `repo_context_notes`, or `None` when the texts say nothing about instruction files.

    The texts keep their instruction-file sentences at every authority, so the cached prefix doesn't depend on the
    workspace. The note that applies to a run goes in a block of its own,
    `capability:coder_instructions:instruction_files`, with `on_change='append'`: it's empty when every instruction
    file can be loaded, and a change of authority between runs of a conversation, such as Pax's `/trust`, appends the
    new note, or its withdrawal, to the history instead of rewriting the instructions.
    """
    instruction_file_note: str = ''
    """The note from `repo_context_notes` that applies to this run, set by `for_run`."""
    delegate: bool = False

    def __post_init__(self) -> None:
        self.id = 'coder_instructions'

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        return [
            self.delegated_guidance if self.delegate else self.guidance,
            *(
                [
                    InstructionPart(
                        self.instruction_file_note, dynamic=True, name='instruction_files', on_change='append'
                    )
                ]
                if self.instruction_file_notes is not None
                else []
            ),
            *self.model_specific,
        ]

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        if self.model_specific and isinstance(ctx.model, FallbackModel):
            # Python's default warning filter shows this once per process: it's raised from one line.
            warnings.warn(_FALLBACK_MODEL_WARNING, UserWarning, stacklevel=1)
        note = ''
        if self.instruction_file_notes is not None:
            not_loaded, some_loaded = self.instruction_file_notes
            zones = self._zone_authorities(ctx.workspace)
            if ctx.workspace.authority == 'operator':
                note = some_loaded if zones - {'operator'} else ''
            else:
                # A zone raised to `'operator'` can hold an instruction file `RepoContext` loads as instructions.
                note = some_loaded if 'operator' in zones else not_loaded
        delegate = delegation_depth() > 1
        if not note and not delegate:
            return self
        return replace(self, instruction_file_note=note, delegate=delegate)

    def _zone_authorities(self, workspace: Workspace) -> set[Authority]:
        """The levels the entries of the workspace's `authority` mapping set.

        Decided from configuration alone: no file is looked up and no workspace method is called, since `for_run`
        runs before the run is authorized and a call could provision a sandbox. A zone at another level than the
        workspace's may or may not cover an instruction file, so the note then only says the files may be kept out,
        which is true either way. The configured zones are read from the workspace's private layers: the public
        `lowest_authority_under` is async and resolves paths in the workspace, which is the call this avoids.
        """
        return {
            level
            for _, path_authority in workspace._authority_layers()  # pyright: ignore[reportPrivateUsage]
            for level in path_authority.values()
        }


_FALLBACK_MODEL_WARNING = (
    "`Coder` can't read model-specific instructions from `FallbackModel`, so every model gets the default ones; "
    "use the `ModelFallback` capability so each attempt gets its model's instructions."
)


@dataclass
class BenchmarkInstructions(AbstractCapability[AgentDepsT]):
    """Benchmark-only guidance, bound next to `Coder` for runs a verifier grades.

    It says deliverables are checked in a clean directory with only the requested files, and that
    every field of the provided data matters. Neither holds for everyday work in a project, so
    `Coder` leaves both out. `delegate_task`'s `self` delegate re-runs the same agent, so it gets it too.
    """

    _: KW_ONLY
    id: str | None = 'benchmark_instructions'

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        return BENCHMARK_INSTRUCTIONS


def _file_system(*, unrestricted: bool, max_image_side: int | None) -> FileSystem[AgentDepsT]:
    file_system = FileSystem[AgentDepsT](
        content_hashes=False,
        max_read_chars=MAX_READ_CHARS,
        tools=FILE_TOOL_NAMES,
        max_retries=MAX_FILE_TOOL_RETRIES,
        max_image_side=max_image_side,
    )
    if unrestricted:
        # `/` is the filesystem root, or on Windows the working directory's drive.
        return replace(file_system, root_dir='/', read_only_patterns=[])
    return file_system


SKILL_FOLDERS: tuple[str, ...] = ('.agents/skills', '.claude/skills')
"""The project folders `Coder` loads Agent Skills from, relative to the workspace's working directory.

The first skill with a name wins, so `.agents` precedes `.claude`.
"""


_BUNDLED_SKILLS_BUDGET = DiscoveryBudget(
    skill_directories=100, total_bytes=8 * 1024 * 1024, skill_bytes=1024 * 1024, frontmatter_bytes=64 * 1024
)
"""What `Coder`'s bundled `Skills` reads from a workspace in one load."""


def _workspace_skills() -> Skills[AgentDepsT]:
    return Skills[AgentDepsT]._bundled(SKILL_FOLDERS, budget=_BUNDLED_SKILLS_BUDGET)  # pyright: ignore[reportPrivateUsage]


_CapabilityT = TypeVar('_CapabilityT', bound=AbstractCapability[Any])


def _bundled(option: bool | _CapabilityT, default: Callable[[], _CapabilityT]) -> list[_CapabilityT]:
    """The capability a `Coder` option selects: the bundled `default()` for `True`, the one given, or none for `False`."""
    if isinstance(option, bool):
        return [default()] if option else []
    return [option]


def _delegation(
    *,
    sub_agents: bool | SubAgents[AgentDepsT],
    agent_folders: str | Sequence[str | Path] | None,
    task_control: TaskControl | None,
) -> SubAgents[AgentDepsT] | None:
    if isinstance(sub_agents, SubAgents):
        if agent_folders is not None or task_control is not None:
            raise ValueError('Pass `agent_folders` and `task_control` on the `SubAgents` instance instead of `Coder`.')
        return sub_agents
    if task_control is not None and not sub_agents:
        raise ValueError('`task_control` requires `sub_agents=True`.')
    if not sub_agents:
        return None
    return SubAgents[AgentDepsT](include_self=True, agent_folders=agent_folders, task_control=task_control)


@dataclass(init=False)
class Coder(CombinedCapability[AgentDepsT]):
    """Autonomous coding with six tools, delegation, and context management, in the run's workspace.

    Files and commands go through `ctx.workspace`, and the project directory is
    its working directory: pass `working_dir` for a local checkout, or attach a
    sandbox provider's capability for untrusted work alongside `Coder()`. A run without a workspace fails at its
    start. Only the file tools stay inside the workspace root (unless
    `unrestricted_filesystem=True`); `shell` commands are unrestricted, not
    confined to the workspace root, and can outlive runs. When you need
    confinement, use a sandbox workspace for isolation, `Permissions` to gate
    `shell` calls, or `FileSystem` without `Shell`.

    Args:
        working_dir: A directory on this machine to work in, through a `LocalWorkspace` (`WindowsWorkspace`
            on Windows) of its own. For when the agent has no other workspace: a run that also has one fails
            at its start.
        instructions: Appended to the default instructions.
        autonomy: How far the agent works on its own. This is guidance to the model, not a
            limit on its tools: nothing stops it from editing if it ignores the sentence.
            To require approval before writes or commands, add `Permissions`. `'low'` proposes
            a plan and waits for approval before editing. `'medium'` works until done but asks when a
            choice really matters. `'high'` asks only for credentials, approvals, or
            real ambiguity, and measures results against any numeric target the task
            states. `'max'` never asks, chooses sensible defaults, also deletes its
            scratch files, and treats an unmet stated criterion as a misreading rather
            than settling for a partial answer, for runs nobody can answer. A delegate run is told to choose
            sensible defaults and finish, and measures numeric targets, whatever the level.
        unrestricted_filesystem: Let the file tools reach the whole workspace
            filesystem rather than only the working directory.
        repo_context: Include `RepoContext`. Pass `False` when the agent binds its
            own, so the instruction files are not loaded twice. Pass a
            `RepoContext` to use it in place of the bundled
            `RepoContext(walk_up='repo_root')`; e.g. `RepoContext(walk_up=None)` loads only the working directory's instruction files.
        skills: Include `Skills` over the workspace's project folders, `.agents/skills` then `.claude/skills`
            in its working directory, so the agent offers the Agent Skills the project ships. A missing
            folder is skipped, and when two folders define the same skill name the earlier one wins, unless
            only one of them is at `'operator'` authority, which then wins.
            Each skill's authority comes from its `SKILL.md` in the workspace: a skill below `'operator'`
            is offered as data through `list_skills` and `load_skill`, not in the catalog the model reads
            as the operator's instructions. A skill at `'user'` is also listed in the conversation, and its
            instructions arrive as framed data. Personal folders such as `~/.agents/skills` are not read; pass
            a `Skills` naming them by absolute path (`~` is not expanded), e.g. `str(Path.home() / '.agents/skills')`
            for a local workspace, to use it in place of the bundled one, or `False` to leave skills out.
            An explicit `Skills` with the same capability ID, on the agent or the run, takes precedence over
            automatic discovery.
        sub_agents: Add `delegate_task`, which hands a self-contained sub-task to a
            fresh run of the same agent `Coder` is bound to, including capabilities
            bound next to `Coder`. This requires binding `Coder` with
            `Agent(capabilities=[...])` rather than passing it to `run()`. Pass a
            `SubAgents` instance to use it in place of the bundled one while keeping
            `Coder`'s delegation guidance and tool settings.
        agent_folders: Also load disk-defined delegates, from `SubAgents` folder
            names or explicit workspace paths. `None` skips disk discovery. Pass on
            the `SubAgents` instance instead when supplying `sub_agents=SubAgents(...)`.
        task_control: Passed to `SubAgents(task_control=...)`, so the agent can run
            delegations in the background, steer, answer, and cancel them.
            Requires `sub_agents=True`; pass on the `SubAgents` instance instead when
            supplying `sub_agents=SubAgents(...)`.
        caching: Turn on prompt caching through the unified `cache` model setting,
            unless the model, the agent, or a capability listed before `Coder`
            already sets `cache`. A capability listed after it and the run's own
            `model_settings` take precedence as usual.
        strict: The `strict` value for the tools `Coder` contributes. The default
            `False` turns off [strict mode](https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#strict-mode),
            which OpenAI and Gemini 2.5+ would otherwise turn on, and relies on the
            bundled `RepairToolArguments` instead. `None` leaves the choice to the
            provider. Tools bound next to `Coder` keep their own value.
        max_image_side: Longest side, in pixels, of an image `read_file` returns; a larger
            one is downscaled to it first. Needs Pillow, which the `coder` extra installs.
            `None` sends images at full size and drops the Pillow requirement.
        detect_loops: Include `DetectLoops(repeated_call_threshold=None)`, which asks the model to change
            its approach when it repeats the same calls with unchanged results or repeats text without
            progress. `repeated_call_threshold` is off so edit-then-rerun test cycles don't false-positive
            while `repeated_result` still catches stalled calls. It adds nothing to a request until it
            detects a loop. Pass a `DetectLoops` to use it in place of the bundled one, for example
            `DetectLoops(action='error')`, or `False` to leave it out, such as when the agent binds its own.
        wrap_up_at_limits: Include `WrapUpAtLimits()`, which makes the run's last allowed request give a
            final answer instead of raising `UsageLimitExceeded`. It adds nothing to a request until a
            usage limit or the run's `timeout=` is about to stop the run. A `delegate_task` child shares
            the parent's budget and can still spend the last request on its own answer, causing the
            parent to raise. Pass a `WrapUpAtLimits` to use it in place of the bundled one, or `False`
            to leave it out, such as when the agent binds its own.
    """

    def __init__(
        self,
        *,
        working_dir: str | Path | None = None,
        instructions: str | None = None,
        autonomy: Autonomy = 'high',
        unrestricted_filesystem: bool = False,
        repo_context: bool | RepoContext[AgentDepsT] = True,
        skills: bool | Skills[AgentDepsT] = True,
        sub_agents: bool | SubAgents[AgentDepsT] = True,
        agent_folders: str | Sequence[str | Path] | None = None,
        task_control: TaskControl | None = None,
        caching: bool = True,
        strict: bool | None = False,
        max_image_side: int | None = MAX_IMAGE_SIDE,
        detect_loops: bool | DetectLoops[AgentDepsT] = True,
        wrap_up_at_limits: bool | WrapUpAtLimits[AgentDepsT] = True,
    ) -> None:
        if autonomy not in get_args(Autonomy):
            raise ValueError(f'`autonomy` must be one of {", ".join(map(repr, get_args(Autonomy)))}, not {autonomy!r}.')
        delegation = _delegation(sub_agents=sub_agents, agent_folders=agent_folders, task_control=task_control)
        bundled_repo_context = (
            repo_context
            if isinstance(repo_context, RepoContext)
            else RepoContext[AgentDepsT](walk_up='repo_root')
            if repo_context
            else None
        )
        guidance, delegated_guidance = coder_instructions(
            autonomy=autonomy,
            extra=instructions,
            repo_context=bundled_repo_context,
        )
        capabilities: list[AbstractCapability[AgentDepsT]] = [
            RequireWorkspace[AgentDepsT]('Coder')
            if working_dir is None
            else WorkingDirWorkspace[AgentDepsT]('Coder', working_dir),
            _CoderGuidance[AgentDepsT](
                guidance,
                delegated_guidance,
                tuple(
                    model_specific_instructions(
                        autonomy=autonomy, delegate_tool=delegation.tool_name if delegation is not None else None
                    )
                ),
                repo_context_notes(bundled_repo_context),
            ),
            _file_system(unrestricted=unrestricted_filesystem, max_image_side=max_image_side),
            Shell[AgentDepsT](
                denied_commands=[],
                default_timeout=MAX_FOREGROUND_WAIT,
                allow_interactive=True,
                # No env patterns: the workspace, not the host process, supplies the command environment.
                tools=['shell'],
            ),
        ]
        if bundled_repo_context is not None:
            capabilities.append(bundled_repo_context)
        capabilities.extend(_bundled(skills, _workspace_skills))
        tool_names = {*FILE_TOOL_NAMES, 'shell'}
        if delegation is not None:
            capabilities.append(delegation)
            tool_names.add(delegation.tool_name)
            if delegation.task_control is not None:
                # The task-control tools, and the `ask_parent` tool each delegated run gets.
                tool_names |= {*CONTROL_TOOL_NAMES, ASK_PARENT_TOOL_NAME}
            if delegation.dynamic_agents is not None:
                tool_names.add(CREATE_AGENT_TOOL_NAME)
        # Clearing a few results rewrites the cached prompt only to cross the threshold again soon. Wait until
        # clearing frees a quarter of the history: at Anthropic's 1h cache-write price, reading a quarter less from
        # cache repays a whole-prompt rewrite in about 76 requests. Past 90% of the window, clear whatever we can.
        # The id keeps it in traces, which leave out a private piece without one, and apart from a standalone
        # `ClearToolResults`.
        clear_tool_results = _CoderClearToolResults[AgentDepsT](id='coder_clear_tool_results', min_clear_fraction=0.25)
        capabilities += [
            # 200k stands in for the window of a model that doesn't know its own, so Coder still compacts there.
            # Only its own `ClearToolResults` compacts at 70%: a summarizer next to `Coder` keeps its own threshold,
            # and the other requests go to the strategies next to `Coder`, if any, wherever they're listed.
            _FallbackWindowThreshold(fraction=0.7, capability=clear_tool_results),
            clear_tool_results,
            _BoundToolOutputs[AgentDepsT](
                id='coder_tool_output_limits',
                bands=[
                    Band(over=MAX_OUTPUT_CHARS, action=Spill(then=Truncate(max_chars=MAX_OUTPUT_CHARS))),
                ],
            ),
            RepairToolArguments[AgentDepsT](),
            _ReportExhaustedRetries[AgentDepsT](),
        ]
        capabilities += [
            *_bundled(detect_loops, lambda: DetectLoops[AgentDepsT](repeated_call_threshold=None)),
            *_bundled(wrap_up_at_limits, WrapUpAtLimits[AgentDepsT]),
        ]
        if caching:
            capabilities.append(_DefaultCaching[AgentDepsT]())
        if strict is not None:
            capabilities.append(_SetToolStrict[AgentDepsT](strict=strict, tool_names=frozenset(tool_names)))
        super().__init__(capabilities)

    # Core reads this signature for the spec's JSON schema: a spec can turn the bundled parts on or off, but has no
    # form for a configured part or a `TaskControl`, whose transport is a live object. `**kwargs`, which the schema
    # leaves out, still passes a Python spec's `task_control` on. A configured part passed here from Python still
    # loads, but is typed only on the constructor, so build `Coder(...)` for that.
    # A subclass loads through the default `from_spec`.
    @classmethod
    def from_spec(
        cls,
        *,
        working_dir: str | None = None,
        instructions: str | None = None,
        autonomy: Autonomy = 'high',
        unrestricted_filesystem: bool = False,
        repo_context: bool = True,
        skills: bool = True,
        sub_agents: bool = True,
        agent_folders: str | Sequence[str] | None = None,
        caching: bool = True,
        strict: bool | None = False,
        max_image_side: int | None = MAX_IMAGE_SIDE,
        detect_loops: bool = True,
        wrap_up_at_limits: bool = True,
        **kwargs: Any,
    ) -> Coder[Any]:
        """Build from an agent spec, which can turn `Coder`'s bundled parts on or off but not configure them."""
        return cls(
            working_dir=working_dir,
            instructions=instructions,
            autonomy=autonomy,
            unrestricted_filesystem=unrestricted_filesystem,
            repo_context=repo_context,
            skills=skills,
            sub_agents=sub_agents,
            agent_folders=agent_folders,
            caching=caching,
            strict=strict,
            max_image_side=max_image_side,
            detect_loops=detect_loops,
            wrap_up_at_limits=wrap_up_at_limits,
            **kwargs,
        )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        use_default_from_spec(cls, Coder)
