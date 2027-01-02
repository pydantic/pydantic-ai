"""One case per Pydantic AI Harness capability: how the suites build it, and what two of it on one agent mean.

See `tests/capability_cases.py` for the case types and the core capabilities. Every capability class in
`pydantic_ai_harness`, public or not, has an entry in `CASES`, and `test_every_capability_has_a_case` fails
when one is missing. Adding a capability is therefore one entry, and a decision about what two of it mean,
taken once, here, as the case's `combine`. The answers, and what picks between them:

- `Combines` -- the class declares a default `id`, so two are one configuration stated twice and
  Pydantic AI merges them field by field. This is what lets two packaged harnesses that each carry
  a `ToolOutputLimits` compose instead of colliding.
- `Narrows` -- a default `id` and a `combine` method that narrows rather than unions, so two that
  disagree raise: the configuration is an access boundary.
- `Anonymous` -- no default `id`, and two really do coexist.
- `Collides` -- no default `id`, and two never coexist anyway, because the toolset registers fixed
  tool names. A fact rather than a preference, and pinned by
  `test_two_of_a_colliding_capability_still_raise` so it cannot drift back into an `Anonymous`
  reason describing a configuration ("one per rooted directory") that is unreachable.
- `Rejected` -- no default `id`, and something else rejects a second one, as a durable engine does.

Declaring a default `id` is the whole policy: there is no `combine` method to override unless the
merge needs something the field-by-field default cannot express, such as a budget that should take the
*smaller* value.
"""

from __future__ import annotations

import ast
import importlib.util
import tempfile
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import pydantic_ai_harness
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, RawToolArgs
from pydantic_ai.capabilities.conformance import Calls, CapabilityBuilder
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness import (
    AdaptiveReasoning,
    Advisor,
    AnnounceCurrentTime,
    AnnounceWorkingDirectory,
    ApprovalReviewer,
    AskUser,
    BackgroundTools,
    BenchmarkInstructions,
    BubblewrappedWorkspace,
    ClampOversizedMessages,
    ClearToolResults,
    Coder,
    CompactOnRequest,
    ComputerUse,
    DayAI,
    DenyUnanswered,
    FallbackCompaction,
    FileSystem,
    FirecrawlSearch,
    Freehand,
    Goal,
    Grain,
    InContextCompaction,
    InputGuardrail,
    KeenableSearch,
    LabelCrossModelHistory,
    LocalStack,
    Macroscope,
    ManagedPrompt,
    ModelChoice,
    ModelRouter,
    Ordinal,
    OutputGuardrail,
    Planning,
    PostHog,
    PruneToolResults,
    Pylon,
    RelevanceCompaction,
    RepairToolArguments,
    RepoContext,
    ReportRemainingBudget,
    ReportStaleFiles,
    RequireVerification,
    Researcher,
    ResetCompaction,
    RestateChangedInstructions,
    Shell,
    SlidingWindowCompaction,
    SmartSearch,
    SpendLimits,
    SSHWorkspace,
    StackOne,
    StepPersistence,
    StreamGuardrail,
    SubAgent,
    SubAgents,
    SummarizingCompaction,
    SystemReminders,
    TieredCompaction,
    ToolBridge,
    ToolCallJudge,
    ToolOutputLimits,
    TrajectoryJudge,
    WarnNearLimits,
    WorkLog,
    WrapUpAtLimits,
)
from pydantic_ai_harness.ask_user import AskUserRequest, AskUserResponse
from pydantic_ai_harness.conformance import CALLS
from pydantic_ai_harness.conversation_search import ConversationSearch, SnapshotHistorySource
from pydantic_ai_harness.github import GitHub
from pydantic_ai_harness.linear import Linear
from pydantic_ai_harness.logfire_mcp import LogfireMCP
from pydantic_ai_harness.notion import Notion
from pydantic_ai_harness.peers import InMemoryPeerNetwork
from pydantic_ai_harness.plan_mode import PlanModeGuard
from pydantic_ai_harness.schedules import InMemoryScheduleBackend
from pydantic_ai_harness.shell import ShellJobWatcher
from pydantic_ai_harness.skills import Skills
from pydantic_ai_harness.slack import Slack
from pydantic_ai_harness.spend_limits import Budget
from pydantic_ai_harness.step_persistence import InMemoryStepStore
from pydantic_ai_harness.sub_agents import DelegatedTask, DelegationReports, DelegationTasks
from pydantic_ai_harness.system_reminders import Reminder
from pydantic_ai_harness.work_log import InMemoryWorkLogStore

from ..append_only import CLOCK, Fixture, discover_capabilities
from ..capability_cases import (
    ECHO_STEPS,
    Anonymous,
    CapabilityCase,
    Collides,
    Combines,
    Contract,
    DurableSteps,
    Narrows,
    Rejected,
    Stream,
    Unbuildable,
)
from ..function_model_prefix import COMPACTION_REWRITES_HISTORY, REQUEST_SCOPED_PROMPT_DROPPED
from ._counting_clients import (
    ExaAgentRuns,
    ExaClient,
    FirecrawlClient,
    KeenableClient,
    YouClient,
    counting_aws_cli,
    counting_model,
    judge_relevant,
)
from ._mcp_server import MCPServer
from .computer_use.display_fakes import ScreenProvider

if TYPE_CHECKING:
    from pydantic_ai_harness.convert_files import ConvertFiles
    from pydantic_ai_harness.kubernetes_sandbox import KubernetesSandbox


HARNESS_CAPABILITY_PACKAGES = ('pydantic_ai_harness',)
"""The package whose capability classes `CASES` covers."""


def hosted_server() -> MCPServer:
    """An in-process stand-in for a hosted MCP service, with server instructions and one tool."""
    server = MCPServer('hosted', instructions='Hosted service instructions.')

    @server.tool()
    def search() -> str:
        return 'found'

    return server


def _hosted(cls: Callable[..., AbstractCapability[None]]) -> Fixture:
    """A hosted MCP integration, run against an in-process server through its `client` field."""
    return lambda _: cls(client=hosted_server())


def _mcp_steps(toolset_id: str, *, instructions: bool = True) -> DurableSteps:
    """What one call to the `search` tool of the MCP server `toolset_id` records: its tools, listed once per run and
    cached, the call, and, when the server's instructions are included, a read of them for each of the run's two
    requests."""
    reads = ('get_instructions',) if instructions else ()
    operations = ('get_tools', *reads, 'call_tool', *reads)
    prefect_reads = (f'Get MCP Instructions: {toolset_id}',) if instructions else ()
    # Durable Task activity names escape each `-` in an ID as `--`.
    azure_id = toolset_id.replace('-', '--')
    return DurableSteps(
        prefect=(
            f'Get MCP Tools: {toolset_id}',
            *prefect_reads,
            'Call MCP Tool: search',
            *prefect_reads,
        ),
        dbos=tuple(f'mcp_server__{toolset_id}.{operation}' for operation in operations),
        temporal=tuple(f'mcp_server__{toolset_id}__{operation}' for operation in operations),
        aws_lambda=tuple(f'mcp_server__{toolset_id}.{operation}' for operation in operations),
        absurd=tuple(f'mcp_server__{toolset_id}.{operation}' for operation in operations),
        pgtask=tuple(f'mcp_server__{toolset_id}.{operation}' for operation in operations),
        azure_durable_task=tuple(f'mcp_server__{azure_id}.{operation}' for operation in operations),
    )


def _hosted_calls(cls: Callable[..., AbstractCapability[None]], tool: str) -> Calls:
    """A call to the hosted stand-in's one tool, under the name `cls` gives it."""
    return Calls(((tool, {}),), build=lambda _: [cls(client=hosted_server())])


_LOAD_ONCE_PATCH_STEP = 'DBOS.patch-pydantic_ai_harness:repo_context_load_once'
"""The DBOS patch step that gates `RepoContext` looking up each path once as it loads a run's files, asked before its
other patches. On a same-machine workspace, DBOS isn't asked `_LOOK_AHEAD_PATCH_UNIT`'s patch."""

_LOOK_AHEAD_PATCH_UNIT = 'pydantic_ai:patch:pydantic_ai_harness:repo_context_look_ahead'
"""The step AWS Lambda, Absurd and pgtask record the patch as that gates `RepoContext` making independent workspace calls
side by side, asked in place of the one for looking up each path once."""

_NESTED_AUTHORITY_PATCH_STEP = 'DBOS.patch-pydantic_ai_harness:repo_context_nested_file_authority'
"""The DBOS patch step that gates `RepoContext`'s nested-file authority, which a durable run records."""

_NESTED_AUTHORITY_PATCH_UNIT = 'pydantic_ai:patch:pydantic_ai_harness:repo_context_nested_file_authority'
"""The step AWS Lambda, Absurd and pgtask record the same patch as."""

_GITMODULES_PATCH_STEP = 'DBOS.patch-pydantic_ai_harness:repo_context_gitmodules_submodules'
"""The DBOS patch step that gates `RepoContext`'s read of the working directory's `.gitmodules`, asked right after
the nested-file authority patch."""

_GITMODULES_PATCH_UNIT = 'pydantic_ai:patch:pydantic_ai_harness:repo_context_gitmodules_submodules'
"""The step AWS Lambda, Absurd and pgtask record the same patch as."""

_STATE_PATCH_STEP = 'DBOS.patch-pydantic_ai_harness:repo_context_nested_file_state'
"""The DBOS patch step that gates the workspace calls `RepoContext` makes to state nested files as keyed state, asked
right after the `.gitmodules` patch, before `.gitmodules` is read."""

_STATE_PATCH_UNIT = 'pydantic_ai:patch:pydantic_ai_harness:repo_context_nested_file_state'
"""The step AWS Lambda, Absurd and pgtask record the same patch as."""


COMPACTED_SIZE_STEP = 'DBOS.patch-pydantic_ai:compacted_size'
"""The marker DBOS records the first time a run compacts into a request: see `COMPACTED_SIZE_PATCH`."""
SKILLS_NAME_CLASH_STEP = 'DBOS.patch-pydantic_ai_harness.skills.operator_wins_name_clash'
"""Every `Skills` asks its name clash rule's replay patch, which DBOS records as a step, before its workspace calls."""

LAMBDA_COMPACTED_SIZE_STEP = 'pydantic_ai:patch:pydantic_ai:compacted_size'
"""The same marker as AWS Lambda and Absurd record it, as a step."""
LAMBDA_SKILLS_NAME_CLASH_STEP = 'pydantic_ai:patch:pydantic_ai_harness.skills.operator_wins_name_clash'
"""`SKILLS_NAME_CLASH_STEP` as AWS Lambda, Absurd and pgtask record it."""


def _workspace_steps(calls: int) -> tuple[str, ...]:
    """The DBOS steps of `calls` workspace calls, the run's `ensure` included."""
    return ('capability__workspace.call',) * calls


def _capabilities_of(build: CapabilityBuilder) -> Fixture:
    """A public `Calls.build`, as a case's `build`: the calls of a case run against capabilities only."""

    def fixture(tmp_path: Path) -> list[AbstractCapability[None]]:
        built = build(tmp_path)
        capabilities = [part for part in built if isinstance(part, AbstractCapability)]
        assert len(capabilities) == len(built), 'a case builds only capabilities'
        return capabilities

    return fixture


def _convert_files_pair() -> tuple[AbstractCapability[None], AbstractCapability[None]]:
    from pydantic_ai_harness.convert_files import ConvertFiles

    return ConvertFiles[None](max_cached=1), ConvertFiles[None](max_cached=2)


def _check_convert_files(merged: ConvertFiles[None]) -> None:
    assert merged.max_cached == 2


def _skills(tmp_path: Path) -> list[AbstractCapability[None]]:
    skill = tmp_path / 'skills' / 'weather'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('---\ndescription: Report the weather.\n---\n\nSay sunny.\n')
    return [Skills(tmp_path / 'skills'), LocalWorkspace(tmp_path)]


def _repo_context(tmp_path: Path) -> list[AbstractCapability[None]]:
    (tmp_path / 'AGENTS.md').write_text('Keep answers short.\n')
    return [RepoContext(), FileSystem(), LocalWorkspace(tmp_path)]


def _ipython_code_mode() -> AbstractCapability[None]:
    # Imported here, so collecting the suites never imports `jupyter_client`. The test has already skipped
    # when it isn't installed (the case's `requires`).
    from pydantic_ai_harness.ipython_code_mode import IPythonCodeMode

    return IPythonCodeMode(tools=())


def _workspace(build: Callable[[], AbstractCapability[None]]) -> Fixture:
    """The capability plus a local workspace in the test's directory, for capabilities that need one."""
    return lambda tmp_path: [build(), LocalWorkspace(tmp_path)]


def _smart_search(tmp_path: Path) -> list[AbstractCapability[None]]:
    (tmp_path / 'config.py').write_text('def load(path):\n    # parse the config file\n    return path\n')
    return [SmartSearch(counting_model('smart_search.judge', judge_relevant), guidance=''), LocalWorkspace(tmp_path)]


class _PruneLatestReturn(AbstractCapability[None]):
    """Points a scripted `prune_tool_result` call at the previous step's result, whose ID differs by provider."""

    async def before_tool_validate(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
    ) -> RawToolArgs:
        if call.tool_name != 'prune_tool_result':
            return args
        [latest] = [part.tool_call_id for part in ctx.messages[-2].parts if isinstance(part, ToolReturnPart)]
        return {**call.args_as_dict(), 'tool_call_id': latest}


def _modal_sandbox() -> AbstractCapability[None]:
    # Imported here, not at module level, so collecting the suites never imports the Modal SDK. The test has
    # already skipped when `modal` isn't installed (the case's `requires`).
    from pydantic_ai_harness.modal_sandbox import ModalSandbox

    return ModalSandbox(warn_if_no_tools=False)


def _kubernetes_sandbox() -> KubernetesSandbox:
    # Imported here, so collecting the suites never imports the agent-sandbox SDK. The test has already
    # skipped when it isn't installed (the case's `requires`).
    from pydantic_ai_harness.kubernetes_sandbox import KubernetesSandbox

    return KubernetesSandbox(warm_pool='python-pool')


def _browser_use(_: Path) -> list[AbstractCapability[None]]:
    # Imported here, so collecting the suites never imports browser-use, which only the `harness browser-use` CI job
    # installs. The test has already skipped when it isn't installed (the case's `requires`).
    from .browser_use._offline_browser import offline_browser_use

    return [offline_browser_use()]


def _time_reminder(ctx: RunContext[None]) -> str:
    return f'It is now {CLOCK.now:%H:%M} UTC.'


async def _goal_met(ctx: RunContext[None], output: object) -> None:
    return None


async def _decline(request: AskUserRequest) -> AskUserResponse:
    """Only here to construct `AskUser`; the combine tests never call a tool."""
    return AskUserResponse(cancelled=True)  # pragma: no cover


COMBINE_ROOT_A = Path(tempfile.mkdtemp(prefix='combine-a-'))
COMBINE_ROOT_B = Path(tempfile.mkdtemp(prefix='combine-b-'))
"""Two distinct roots, so a `Collides` pair differs in the way its `Anonymous` reason once claimed
mattered -- and still collides."""


def _check_skills(merged: Skills[None]) -> None:
    sources = merged._sources  # pyright: ignore[reportPrivateUsage]
    assert [source.directories for source in sources] == [('first',), ('second',)]


def _check_model_router(merged: ModelRouter[object]) -> None:
    assert (list(merged.choices), merged.default) == (['fast', 'capable'], 'capable')


def _check_planning(merged: Planning[None]) -> None:
    assert merged.inject is False


def _check_spend_limits(merged: SpendLimits[None]) -> None:
    assert tuple(merged.tools) == ('get_spend',)


def _spend_steps(*operations: str, separator: str) -> tuple[str, ...]:
    """The names of `SpendLimits`' durable operations, as an engine that joins them with `separator` records them."""
    return tuple(f'capability__spend_limits{separator}{operation}' for operation in operations)


_SPEND_REQUEST = ('now', 'read', 'now', 'accrue')
"""What `SpendLimits` records around each model request: the clock and counter read that checks the budget, then the
clock read and accrual that record the response."""


def _check_step_persistence(merged: StepPersistence[None]) -> None:
    assert merged.agent_name == 'second'


def _check_wrap_up_at_limits(merged: WrapUpAtLimits[None]) -> None:
    assert (merged.prompt, merged.timeout_margin) == ('second', 30.0)
    assert merged._authority_ceiling == 'none'  # pyright: ignore[reportPrivateUsage]


def _check_summarizing(merged: SummarizingCompaction[None]) -> None:
    assert merged.keep_messages == 7


def _check_in_context(merged: InContextCompaction[None]) -> None:
    assert merged.max_quotes == 5


def _check_relevance(merged: RelevanceCompaction[None]) -> None:
    assert merged.keep_tokens == 7


def _check_system_reminders(merged: SystemReminders[None]) -> None:
    # Additive sequences union, so every reminder either side declared still fires.
    assert [r.content for r in merged.reminders] == ['first', 'second']


def _check_compact_on_request(merged: CompactOnRequest[None]) -> None:
    assert merged.max_per_run == 2


def _check_prune_tool_results(merged: PruneToolResults[None]) -> None:
    assert merged.placeholder == '[second]'


def _check_reset(merged: ResetCompaction[None]) -> None:
    assert merged.keep_messages == 7


def _report_remaining_budget(_: Path) -> list[AbstractCapability[None]]:
    # A daily budget gives it a figure to report, as it reports nothing while there is no limit to count down.
    spend = SpendLimits[None](budgets=[Budget(tokens=100_000, window='day')])
    return [spend, ReportRemainingBudget[None](spend_limits=spend)]


def _reset_compaction(_: Path) -> list[AbstractCapability[None]]:
    # The reset requires the `WorkLog` it points the model at to be registered on the agent.
    work_log = WorkLog[None](InMemoryWorkLogStore())
    return [work_log, ResetCompaction[None](work_log, keep_messages=2)]


def _check_tool_output_limits(merged: ToolOutputLimits[None]) -> None:
    assert merged.strip_ansi is True


def _check_tool_bridge(merged: ToolBridge[None]) -> None:
    assert merged.max_results == 5


def _check_adaptive_reasoning(merged: AdaptiveReasoning[None]) -> None:
    assert (merged.deliberate, merged.routine) == ('high', 'low')


def _check_advisor(merged: Advisor[None]) -> None:
    assert merged.max_tokens == 4096


def _check_background_tools(merged: BackgroundTools[None]) -> None:
    assert callable(merged.tools)


def _check_benchmark_instructions(merged: BenchmarkInstructions[None]) -> None:
    assert merged.id == 'benchmark_instructions'


def _check_working_directory(merged: AnnounceWorkingDirectory[None]) -> None:
    assert merged.id == 'announce_working_directory'


def _check_current_time(merged: AnnounceCurrentTime[None]) -> None:
    assert (merged.timezone, merged.precision) == ('Asia/Tokyo', 'hour')


def _check_label_cross_model_history(merged: LabelCrossModelHistory[None]) -> None:
    assert (merged.id, merged.notice) == ('label_cross_model_history', 'second')


def _check_repo_context(merged: RepoContext[None]) -> None:
    assert (merged.id, tuple(merged.filenames), merged.nested_inject) == (
        'repo_context',
        ('AGENTS.md', 'CLAUDE.md'),
        'pointer',
    )


def _check_report_stale_files(merged: ReportStaleFiles[None]) -> None:
    # Every option is an `int` with a default, so the later instance states `max_tracked_files=100` too and wins it;
    # the earlier instance's lower authority ceiling is what only it states, and it survives.
    assert (merged.id, merged.max_tracked_files, merged.max_reported_files) == ('report_stale_files', 100, 5)
    assert merged._authority_ceiling == 'none'  # pyright: ignore[reportPrivateUsage]


def _check_repair_tool_arguments(merged: RepairToolArguments[None]) -> None:
    assert merged.id == 'repair_tool_arguments'


def _check_deny_unanswered(merged: DenyUnanswered[None]) -> None:
    # A custom message survives a later plain one; the default is kept only when no instance changed it.
    assert (merged.id, merged.message, merged.question_message) == ('deny_unanswered', 'first', 'second')


def _check_report_remaining_budget(merged: ReportRemainingBudget[None]) -> None:
    # The `SpendLimits` only the first names survives the second, which names none.
    assert merged.id == 'report_remaining_budget'
    assert merged.spend_limits is not None


def _check_restate_changed_instructions(merged: RestateChangedInstructions[None]) -> None:
    # `names=None` restates every instruction, so it wins over a list rather than reading as unset.
    assert (merged.id, merged.names) == ('restate_changed_instructions', None)


def _check_plan_mode_guard(merged: PlanModeGuard[None]) -> None:
    assert (merged.id, merged.instructions) == ('plan_mode', 'second')


def _check_sub_agents(merged: SubAgents[None]) -> None:
    # Rosters union: an agent either side could reach stays reachable through one delegate tool.
    assert [entry.agent.name for entry in merged.agents] == ['alpha', 'beta']


def _computer_use(_: Path) -> list[AbstractCapability[None]]:
    """`ComputerUse` on a fake screen, which never changes, so settling after an action would only wait it out."""
    return [ScreenProvider().capability(), ComputerUse(settle_seconds=0)]


def _check_computer_use(merged: ComputerUse[None]) -> None:
    # One display: the later configuration wins, defaults included.
    assert (merged.settle_seconds, merged.native) == (2, False)


def _check_ssh_workspace(merged: SSHWorkspace[None]) -> None:
    assert (merged.destination, merged.env, merged.read_only) == ('second', None, False)


_SANDBOX = 'two coexist; the first supplies the run workspace, as core picks the first supplier'
_DURABILITY = (
    'a durability engine is one per agent; `from_agent` rejects a second when the engine looks '
    'itself up, before any id is consulted'
)
_EXA_KEY = {'EXA_API_KEY': 'test-key'}
_YOU_KEY = {'YDC_API_KEY': 'test-key'}


_SHELL_JOB_WATCHER_FIRST = ShellJobWatcher(
    conversation_id=lambda: 'c1', can_wake=lambda: True, wake=lambda: _SHELL_JOB_WATCHER_WAKES.append('first')
)
_SHELL_JOB_WATCHER_SECOND = ShellJobWatcher(
    conversation_id=lambda: 'c1', can_wake=lambda: True, wake=lambda: _SHELL_JOB_WATCHER_WAKES.append('second')
)
_SHELL_JOB_WATCHER_WAKES: list[str] = []


CASES: dict[str, CapabilityCase] = {
    # -- One per agent: a default `id`, and `combine` says what two of them mean. --
    'Skills': CapabilityCase(
        Combines(
            'one catalog; every library either names stays reachable',
            # `skip`: the contracts run the pair, in a workspace that holds neither library.
            lambda: (
                Skills[None]('first', missing_directories='skip'),
                Skills[None]('second', missing_directories='skip'),
            ),
            _check_skills,
        ),
        build=_skills,
        calls=CALLS['Skills'],
        durable_steps=DurableSteps(
            dbos=(SKILLS_NAME_CLASH_STEP, *_workspace_steps(22)),
            # Under Temporal, the tools' own workspace reads run inside their `call_tool` activities.
            temporal=(*('capability__workspace__call',) * 8, *('toolset__skills_lowered__call_tool',) * 2),
            prefect=(*('Capability: workspace.call',) * 8, 'Call Tool: list_skills', 'Call Tool: load_skill'),
            aws_lambda=(
                LAMBDA_SKILLS_NAME_CLASH_STEP,
                *('capability__workspace.call',) * 8,
                'function_toolset__skills_lowered.call_tool:list_skills',
                'function_toolset__skills_lowered.call_tool:load_skill',
            ),
            absurd=(
                LAMBDA_SKILLS_NAME_CLASH_STEP,
                *('capability__workspace.call',) * 8,
                'function_toolset__skills_lowered.call_tool:list_skills',
                'function_toolset__skills_lowered.call_tool:load_skill',
            ),
            pgtask=(
                LAMBDA_SKILLS_NAME_CLASH_STEP,
                *('capability__workspace.call',) * 8,
                'function_toolset__skills_lowered.call_tool:list_skills',
                'function_toolset__skills_lowered.call_tool:load_skill',
            ),
            azure_durable_task=(
                *('capability__workspace.call',) * 8,
                'function_toolset__skills_lowered.call_tool',
                'function_toolset__skills_lowered.call_tool',
            ),
        ),
    ),
    'Memory': CapabilityCase(
        Narrows(
            'one notebook per id, and its store and namespace are a tenant boundary; two that differ need their own ids',
            lambda cls: (cls(namespace='first'), cls(namespace='second')),
        ),
        calls=CALLS['Memory'],
        durable_steps=DurableSteps(
            requests=('memory.write',),
            # `Memory` asks its snapshot load's replay patch as the run starts, which engines that record a patch
            # answer as a step list first.
            dbos=(
                'DBOS.patch-pydantic_ai_harness:memory_state_load',
                'capability__memory.load_snapshot',
                'capability__memory.write_memory',
                'capability__memory.read_memory',
                'capability__memory.search_memory',
                'capability__memory.delete_memory',
            ),
            temporal=('capability__memory__load_snapshot', *('toolset__memory__call_tool',) * 4),
            prefect=(
                'Capability: memory.load_snapshot',
                'Call Tool: write_memory',
                'Call Tool: read_memory',
                'Call Tool: search_memory',
                'Call Tool: delete_memory',
            ),
            aws_lambda=(
                'pydantic_ai:patch:pydantic_ai_harness:memory_state_load',
                'capability__memory.load_snapshot',
                'function_toolset__memory.call_tool:write_memory',
                'function_toolset__memory.call_tool:read_memory',
                'function_toolset__memory.call_tool:search_memory',
                'function_toolset__memory.call_tool:delete_memory',
            ),
            absurd=(
                'pydantic_ai:patch:pydantic_ai_harness:memory_state_load',
                'capability__memory.load_snapshot',
                'function_toolset__memory.call_tool:write_memory',
                'function_toolset__memory.call_tool:read_memory',
                'function_toolset__memory.call_tool:search_memory',
                'function_toolset__memory.call_tool:delete_memory',
            ),
            pgtask=(
                'pydantic_ai:patch:pydantic_ai_harness:memory_state_load',
                'capability__memory.load_snapshot',
                'function_toolset__memory.call_tool:write_memory',
                'function_toolset__memory.call_tool:read_memory',
                'function_toolset__memory.call_tool:search_memory',
                'function_toolset__memory.call_tool:delete_memory',
            ),
            azure_durable_task=(
                'capability__memory.load_snapshot',
                'function_toolset__memory.call_tool',
                'function_toolset__memory.call_tool',
                'function_toolset__memory.call_tool',
                'function_toolset__memory.call_tool',
            ),
        ),
        streams=(
            Stream('instructions', 'operator', 'operator', None),
            Stream('tool_definitions', 'operator', 'operator', None),
            Stream('tool_returns', 'tool-result', 'none', None),
            # The snapshot of what an earlier run wrote, enqueued at the start of a run.
            Stream(
                'capability_parts',
                'model',
                'none',
                None,
                unsent="the public calls' store starts empty, and an empty store's snapshot is skipped",
            ),
            # The same snapshot from a `FileMemoryStore` whose `MEMORY.md` is below 'operator' authority in its
            # workspace, attributed to that file's author.
            Stream(
                'capability_parts',
                'workspace',
                'none',
                None,
                unsent="the calls' store is in memory, so only a `FileMemoryStore` in a workspace below 'operator' sends it",
            ),
        ),
    ),
    'ModelRouter': CapabilityCase(
        Combines(
            'only the last model contribution selects, so two routers become one whose menu has both sets of choices',
            lambda: (
                ModelRouter[object](
                    choices={'fast': ModelChoice('test', 'Use for lookups.')},
                    router_model='test',
                    default='fast',
                    mode='per_step',
                ),
                ModelRouter[object](
                    choices={'capable': ModelChoice('test', 'Use for hard work.')},
                    router_model='test',
                    default='capable',
                ),
            ),
            _check_model_router,
        ),
        build=Unbuildable(
            "Replaces the run's model with one from its menu, so the scenario's provider model is never requested."
        ),
    ),
    'Planning': CapabilityCase(
        Combines(
            'one plan per agent; `PlanningToolset` registers fixed tool names',
            lambda: (Planning[None](), Planning[None](inject=False)),
            _check_planning,
        ),
        calls=CALLS['Planning'],
        durable_steps=DurableSteps(
            requests=('plan.set_items', 'plan.add_item'),
            dbos=(
                'capability__planning.read_plan',
                'capability__planning.read_plan',
                'capability__planning.set_items',
                'capability__planning.read_plan',
                'capability__planning.read_plan',
                'capability__planning.read_plan',
                'capability__planning.add_item',
                'capability__planning.read_plan',
                'capability__planning.read_plan',
            ),
            temporal=(
                'capability__planning__read_plan',
                'toolset__planning__call_tool',
                'capability__planning__read_plan',
                'toolset__planning__call_tool',
                'capability__planning__read_plan',
            ),
            prefect=(
                'Capability: planning.read_plan',
                'Call Tool: write_plan',
                'Capability: planning.read_plan',
                'Call Tool: add_task',
                'Capability: planning.read_plan',
            ),
            aws_lambda=(
                'capability__planning.read_plan',
                'function_toolset__planning.call_tool:write_plan',
                'capability__planning.read_plan',
                'function_toolset__planning.call_tool:add_task',
                'capability__planning.read_plan',
            ),
            absurd=(
                'capability__planning.read_plan',
                'function_toolset__planning.call_tool:write_plan',
                'capability__planning.read_plan',
                'function_toolset__planning.call_tool:add_task',
                'capability__planning.read_plan',
            ),
            pgtask=(
                'capability__planning.read_plan',
                'function_toolset__planning.call_tool:write_plan',
                'capability__planning.read_plan',
                'function_toolset__planning.call_tool:add_task',
                'capability__planning.read_plan',
            ),
            azure_durable_task=(
                'capability__planning.read_plan',
                'function_toolset__planning.call_tool',
                'capability__planning.read_plan',
                'function_toolset__planning.call_tool',
                'capability__planning.read_plan',
            ),
        ),
        streams=(
            Stream('instructions', 'operator', 'operator', None),
            Stream('tool_definitions', 'operator', 'operator', None),
            Stream('tool_returns', 'tool-result', 'none', None),
            # The plan the model wrote, put back in front of it.
            Stream(
                'capability_parts',
                'model',
                'none',
                None,
                unsent='the plan tools return the plan, so the reminder is only sent once compaction or an outside write hides it',
            ),
        ),
    ),
    'SpendLimits': CapabilityCase(
        Combines(
            'one spend authority per agent',
            lambda: (SpendLimits[None](), SpendLimits[None](tools=['get_spend'])),
            _check_spend_limits,
        ),
        calls=CALLS['SpendLimits'],
        # Each request reads the clock and the counter before it's sent, and accrues its response after.
        durable_steps=DurableSteps(
            # Under DBOS, `get_spend` reads the clock and the counter in workflow code too.
            dbos=_spend_steps(*_SPEND_REQUEST, 'now', 'read', *_SPEND_REQUEST, separator='.'),
            temporal=(
                *_spend_steps(*_SPEND_REQUEST, separator='__'),
                'toolset__spend__call_tool',
                *_spend_steps(*_SPEND_REQUEST, separator='__'),
            ),
            prefect=(
                *(f'Capability: spend_limits.{operation}' for operation in _SPEND_REQUEST),
                'Call Tool: get_spend',
                *(f'Capability: spend_limits.{operation}' for operation in _SPEND_REQUEST),
            ),
            aws_lambda=(
                *(f'capability__spend_limits.{operation}' for operation in _SPEND_REQUEST),
                'function_toolset__spend.call_tool:get_spend',
                *(f'capability__spend_limits.{operation}' for operation in _SPEND_REQUEST),
            ),
            absurd=(
                *(f'capability__spend_limits.{operation}' for operation in _SPEND_REQUEST),
                'function_toolset__spend.call_tool:get_spend',
                *(f'capability__spend_limits.{operation}' for operation in _SPEND_REQUEST),
            ),
            pgtask=(
                *(f'capability__spend_limits.{operation}' for operation in _SPEND_REQUEST),
                'function_toolset__spend.call_tool:get_spend',
                *(f'capability__spend_limits.{operation}' for operation in _SPEND_REQUEST),
            ),
            azure_durable_task=(
                *(f'capability__spend_limits.{operation}' for operation in _SPEND_REQUEST),
                'function_toolset__spend.call_tool',
                *(f'capability__spend_limits.{operation}' for operation in _SPEND_REQUEST),
            ),
            requests=('spend.accrue',) * 2,
        ),
    ),
    'WrapUpAtLimits': CapabilityCase(
        Combines(
            'one wrap-up prompt per final request; two would each add their own',
            lambda: (
                WrapUpAtLimits[None](prompt='first', timeout_margin=30.0).with_authority('none'),
                WrapUpAtLimits[None](prompt='second', timeout_margin=10.0),
            ),
            _check_wrap_up_at_limits,
        ),
    ),
    'StepPersistence': CapabilityCase(
        Combines(
            'one run identity per agent',
            lambda: (StepPersistence[None](agent_name='first'), StepPersistence[None](agent_name='second')),
            _check_step_persistence,
        ),
        calls=CALLS['StepPersistence'],
        # Every hook that records the run is a `durable_operation` that workflow code calls.
        durable_steps=DurableSteps(
            dbos=(
                'capability__step_persistence.registration_id',
                'capability__step_persistence.register_run',
                'capability__step_persistence.append_event',
                'capability__step_persistence.append_event',
                'capability__step_persistence.append_event',
                'capability__step_persistence.record_tool_effect',
                'capability__step_persistence.append_event',
                'capability__step_persistence.finish_tool_effect',
                'capability__step_persistence.append_event',
                'capability__step_persistence.save_snapshot',
                'capability__step_persistence.append_event',
                'capability__step_persistence.append_event',
                'capability__step_persistence.save_snapshot',
                'capability__step_persistence.append_event',
            ),
            temporal=(
                'capability__step_persistence__registration_id',
                'capability__step_persistence__register_run',
                'capability__step_persistence__append_event',
                'capability__step_persistence__append_event',
                'capability__step_persistence__append_event',
                'capability__step_persistence__record_tool_effect',
                'capability__step_persistence__append_event',
                'toolset__echo__call_tool',
                'capability__step_persistence__finish_tool_effect',
                'capability__step_persistence__append_event',
                'capability__step_persistence__save_snapshot',
                'capability__step_persistence__append_event',
                'capability__step_persistence__append_event',
                'capability__step_persistence__save_snapshot',
                'capability__step_persistence__append_event',
            ),
            prefect=(
                'Capability: step_persistence.registration_id',
                'Capability: step_persistence.register_run',
                *('Capability: step_persistence.append_event',) * 3,
                'Capability: step_persistence.record_tool_effect',
                'Capability: step_persistence.append_event',
                'Call Tool: echo',
                'Capability: step_persistence.finish_tool_effect',
                'Capability: step_persistence.append_event',
                'Capability: step_persistence.save_snapshot',
                'Capability: step_persistence.append_event',
                'Capability: step_persistence.append_event',
                'Capability: step_persistence.save_snapshot',
                'Capability: step_persistence.append_event',
            ),
            aws_lambda=(
                'capability__step_persistence.registration_id',
                'capability__step_persistence.register_run',
                *('capability__step_persistence.append_event',) * 3,
                'capability__step_persistence.record_tool_effect',
                'capability__step_persistence.append_event',
                'function_toolset__echo.call_tool:echo',
                'capability__step_persistence.finish_tool_effect',
                'capability__step_persistence.append_event',
                'capability__step_persistence.save_snapshot',
                'capability__step_persistence.append_event',
                'capability__step_persistence.append_event',
                'capability__step_persistence.save_snapshot',
                'capability__step_persistence.append_event',
            ),
            absurd=(
                'capability__step_persistence.registration_id',
                'capability__step_persistence.register_run',
                *('capability__step_persistence.append_event',) * 3,
                'capability__step_persistence.record_tool_effect',
                'capability__step_persistence.append_event',
                'function_toolset__echo.call_tool:echo',
                'capability__step_persistence.finish_tool_effect',
                'capability__step_persistence.append_event',
                'capability__step_persistence.save_snapshot',
                'capability__step_persistence.append_event',
                'capability__step_persistence.append_event',
                'capability__step_persistence.save_snapshot',
                'capability__step_persistence.append_event',
            ),
            pgtask=(
                'capability__step_persistence.registration_id',
                'capability__step_persistence.register_run',
                *('capability__step_persistence.append_event',) * 3,
                'capability__step_persistence.record_tool_effect',
                'capability__step_persistence.append_event',
                'function_toolset__echo.call_tool:echo',
                'capability__step_persistence.finish_tool_effect',
                'capability__step_persistence.append_event',
                'capability__step_persistence.save_snapshot',
                'capability__step_persistence.append_event',
                'capability__step_persistence.append_event',
                'capability__step_persistence.save_snapshot',
                'capability__step_persistence.append_event',
            ),
            azure_durable_task=(
                'capability__step_persistence.registration_id',
                'capability__step_persistence.register_run',
                *('capability__step_persistence.append_event',) * 3,
                'capability__step_persistence.record_tool_effect',
                'capability__step_persistence.append_event',
                'function_toolset__echo.call_tool',
                'capability__step_persistence.finish_tool_effect',
                'capability__step_persistence.append_event',
                'capability__step_persistence.save_snapshot',
                'capability__step_persistence.append_event',
                'capability__step_persistence.append_event',
                'capability__step_persistence.save_snapshot',
                'capability__step_persistence.append_event',
            ),
        ),
    ),
    'RelevanceCompaction': CapabilityCase(
        Combines(
            'two would each judge every step, the second judging what the first already compacted',
            lambda: (
                RelevanceCompaction[None](TestModel(), keep_tokens=3),
                RelevanceCompaction[None](TestModel(), keep_tokens=7),
            ),
            _check_relevance,
        ),
        build=lambda _: RelevanceCompaction(TestModel(), keep_tokens=1),
    ),
    'SummarizingCompaction': CapabilityCase(
        Combines(
            'two would each make a model call, the second summarizing the first summary',
            lambda: (
                SummarizingCompaction[None](keep_messages=3),
                SummarizingCompaction[None](keep_messages=7),
            ),
            _check_summarizing,
        ),
        build=lambda _: SummarizingCompaction(TestModel(), keep_messages=2),
        calls=CALLS['SummarizingCompaction'],
        moves_cache_prefix=COMPACTION_REWRITES_HISTORY,
        durable_steps=DurableSteps(
            dbos=('capability__summarizing_compaction.summarize',),
            temporal=('toolset__echo__call_tool', 'capability__summarizing_compaction__summarize'),
            requests=('model.unprompted_request',),
            prefect=('Call Tool: echo', 'Capability: summarizing_compaction.summarize'),
            aws_lambda=('function_toolset__echo.call_tool:echo', 'capability__summarizing_compaction.summarize'),
            absurd=('function_toolset__echo.call_tool:echo', 'capability__summarizing_compaction.summarize'),
            pgtask=('function_toolset__echo.call_tool:echo', 'capability__summarizing_compaction.summarize'),
            azure_durable_task=(
                'function_toolset__echo.call_tool',
                'capability__summarizing_compaction.summarize',
            ),
        ),
    ),
    'InContextCompaction': CapabilityCase(
        Combines(
            'two would each make a record request, the second compacting the first record',
            lambda: (InContextCompaction[None](max_quotes=3), InContextCompaction[None](max_quotes=5)),
            _check_in_context,
        ),
    ),
    'ComputerUse': CapabilityCase(
        Combines(
            'an agent has one display: the later configuration wins',
            # Both without the native tool, which reads the display's size, so each runs with no display.
            lambda: (ComputerUse[None](native=False, settle_seconds=1), ComputerUse[None](native=False)),
            _check_computer_use,
        ),
        build=_computer_use,
        calls=Calls(
            (('computer', {'actions': [{'type': 'click', 'x': 3, 'y': 4}]}),),
            build=_computer_use,
        ),
        # The screen is a provider workspace, which DBOS creates under a replay-stable token, from workflow code.
        durable_steps=DurableSteps(
            dbos=(
                'DBOS.patch-pydantic_ai:replay_stable_workspace_token',
                'ComputerUse_agent.workspace_create_token',
                'capability__workspace.call',
                'capability__computer_use.display_size',
                'capability__computer_use.call',
            ),
            temporal=(
                'capability__workspace__call',
                'capability__computer_use__display_size',
                'capability__computer_use__call',
            ),
            prefect=(
                'workspace_create_token',
                'Capability: workspace.call',
                'Capability: computer_use.display_size',
                'Capability: computer_use.call',
            ),
            aws_lambda=(
                'capability__workspace.call',
                'capability__computer_use.display_size',
                'capability__computer_use.call',
            ),
            absurd=(
                'capability__workspace.call',
                'capability__computer_use.display_size',
                'capability__computer_use.call',
            ),
            pgtask=(
                'capability__workspace.call',
                'capability__computer_use.display_size',
                'capability__computer_use.call',
            ),
            azure_durable_task=(
                'capability__workspace.call',
                'capability__computer_use.display_size',
                'capability__computer_use.call',
            ),
            requests=('display.act',),
        ),
    ),
    'SystemReminders': CapabilityCase(
        Combines(
            'reminders are additive, so both sides keep firing',
            lambda: (
                SystemReminders[None](reminders=[Reminder('first', tag=None)]),
                SystemReminders[None](reminders=[Reminder('second', tag=None)]),
            ),
            _check_system_reminders,
        ),
        build=lambda _: SystemReminders(dynamic_reminders=[_time_reminder]),
        streams=(
            Stream('capability_parts', 'operator', 'operator', None),
            # An `LLMReminder`'s text, which a model wrote.
            Stream(
                'capability_parts',
                'model',
                'none',
                None,
                unsent='the public calls build a plain `Reminder`, and nothing here builds an `LLMReminder` yet',
            ),
        ),
        calls=CALLS['SystemReminders'],
        durable_steps=ECHO_STEPS,
        # A route that makes a request past the reminder's drops it from that request.
        moves_cache_prefix=REQUEST_SCOPED_PROMPT_DROPPED,
    ),
    'CompactOnRequest': CapabilityCase(
        Combines(
            'one `compact_context` tool per agent, which requests compaction once per call',
            lambda: (CompactOnRequest[None](max_per_run=1), CompactOnRequest[None](max_per_run=2)),
            _check_compact_on_request,
        ),
        build=lambda _: CompactOnRequest(),
        calls=CALLS['CompactOnRequest'],
        moves_cache_prefix=COMPACTION_REWRITES_HISTORY,
        durable_steps=DurableSteps(
            dbos=('capability__summarizing_compaction.summarize',),
            temporal=('toolset__compact_on_request__call_tool', 'capability__summarizing_compaction__summarize'),
            prefect=('Call Tool: compact_context', 'Capability: summarizing_compaction.summarize'),
            aws_lambda=(
                'function_toolset__compact_on_request.call_tool:compact_context',
                'capability__summarizing_compaction.summarize',
            ),
            absurd=(
                'function_toolset__compact_on_request.call_tool:compact_context',
                'capability__summarizing_compaction.summarize',
            ),
            pgtask=(
                'function_toolset__compact_on_request.call_tool:compact_context',
                'capability__summarizing_compaction.summarize',
            ),
            azure_durable_task=(
                'function_toolset__compact_on_request.call_tool',
                'capability__summarizing_compaction.summarize',
            ),
        ),
    ),
    'PruneToolResults': CapabilityCase(
        Combines(
            'one `prune_tool_result` tool per agent',
            lambda: (PruneToolResults[None](placeholder='[first]'), PruneToolResults[None](placeholder='[second]')),
            _check_prune_tool_results,
        ),
        build=lambda _: [PruneToolResults(), _PruneLatestReturn()],
        calls=CALLS['PruneToolResults'],
        moves_cache_prefix=COMPACTION_REWRITES_HISTORY,
        durable_steps=DurableSteps(
            temporal=('toolset__prune_tool_results__call_tool',) * 2,
            prefect=('Call Tool: prune_tool_result',) * 2,
            aws_lambda=(
                'function_toolset__prune_tool_results.call_tool:prune_tool_result',
                'function_toolset__prune_tool_results.call_tool:prune_tool_result',
            ),
            absurd=(
                'function_toolset__prune_tool_results.call_tool:prune_tool_result',
                'function_toolset__prune_tool_results.call_tool:prune_tool_result',
            ),
            pgtask=(
                'function_toolset__prune_tool_results.call_tool:prune_tool_result',
                'function_toolset__prune_tool_results.call_tool:prune_tool_result',
            ),
            azure_durable_task=(
                'function_toolset__prune_tool_results.call_tool',
                'function_toolset__prune_tool_results.call_tool',
            ),
        ),
    ),
    'ToolOutputLimits': CapabilityCase(
        Combines(
            'one output-limit policy; `tools`/`per_tool` are how one instance varies by tool',
            lambda: (ToolOutputLimits[None](), ToolOutputLimits[None](strip_ansi=True)),
            _check_tool_output_limits,
        ),
        build=_workspace(ToolOutputLimits),
    ),
    'ToolBridge': CapabilityCase(
        Combines(
            'one set of dispatcher tools per agent; `tools` is how one instance picks what it bridges',
            lambda: (ToolBridge[None](max_results=3), ToolBridge[None](max_results=5)),
            _check_tool_bridge,
        ),
        calls=CALLS['ToolBridge'],
        durable_steps=ECHO_STEPS,
    ),
    'SubAgents': CapabilityCase(
        Combines(
            'one delegate tool per agent, so two rosters become one',
            lambda: (
                SubAgents[None](agents=[SubAgent(Agent(TestModel(), name='alpha'))]),
                SubAgents[None](agents=[SubAgent(Agent(TestModel(), name='beta'))]),
            ),
            _check_sub_agents,
        ),
        calls=CALLS['SubAgents'],
        durable_steps=DurableSteps(
            temporal=('toolset__sub_agents__call_tool',),
            dbos=(
                'DBOS.patch-pydantic_ai_harness.sub_agents.plain_delegation_in_unit',
                'capability__sub_agents.delegate',
            ),
            prefect=('Call Tool: delegate_task',),
            aws_lambda=('function_toolset__sub_agents.call_tool:delegate_task',),
            absurd=('function_toolset__sub_agents.call_tool:delegate_task',),
            pgtask=('function_toolset__sub_agents.call_tool:delegate_task',),
            azure_durable_task=('function_toolset__sub_agents.call_tool',),
            requests=('sub_agents.helper',),
        ),
    ),
    'AdaptiveReasoning': CapabilityCase(
        Combines(
            'one effort policy per agent; each sets the same `thinking` setting',
            lambda: (AdaptiveReasoning[None](deliberate='xhigh'), AdaptiveReasoning[None](routine='low')),
            _check_adaptive_reasoning,
        ),
        # Only a `thinking` model setting.
        streams=(),
    ),
    'Advisor': CapabilityCase(
        Combines(
            'one advisor per agent; its tool name is fixed',
            lambda: (
                Advisor[None]('anthropic:claude-fable-5', max_tokens=2048),
                Advisor[None]('anthropic:claude-fable-5', max_tokens=4096),
            ),
            _check_advisor,
        ),
        build=lambda _: Advisor(TestModel()),
        calls=Calls(
            (('advisor', {'prompt': 'q'}),),
            build=lambda _: [
                # `max_uses` wraps the tool in a per-run count, which must keep the registered `advisor` tool.
                Advisor(
                    counting_model('advisor.model', lambda _: ModelResponse(parts=[TextPart('advice')])),
                    native=False,
                    max_uses=1,
                )
            ],
        ),
        durable_steps=DurableSteps(
            requests=('advisor.model',),
            dbos=('capability__advisor.consult',),
            temporal=('toolset__advisor__call_tool',),
            prefect=('Call Tool: advisor',),
            aws_lambda=('function_toolset__advisor.call_tool:advisor',),
            absurd=('function_toolset__advisor.call_tool:advisor',),
            pgtask=('function_toolset__advisor.call_tool:advisor',),
            azure_durable_task=('function_toolset__advisor.call_tool',),
        ),
    ),
    'SSHWorkspace': CapabilityCase(
        Combines(
            'the later configuration replaces the earlier one whole, so an `env` (and its secrets) never carries over',
            lambda: (
                SSHWorkspace[None]('first', env={'FIRST_SECRET': 'x'}, read_only=True),
                SSHWorkspace[None]('second'),
            ),
            _check_ssh_workspace,
        ),
        build=Unbuildable('Needs an SSH host to attach a workspace to.'),
    ),
    'BackgroundTools': CapabilityCase(
        Combines(
            'one background scheduler per agent; selectors combine without wrapping a tool twice',
            lambda: (BackgroundTools[None](tools=['first']), BackgroundTools[None](tools=['second'])),
            _check_background_tools,
        ),
        calls=CALLS['BackgroundTools'],
        durable_steps=ECHO_STEPS,
    ),
    'BenchmarkInstructions': CapabilityCase(
        Combines(
            'one fixed text; two would state it twice',
            lambda: (BenchmarkInstructions[None](), BenchmarkInstructions[None]()),
            _check_benchmark_instructions,
        )
    ),
    'AnnounceWorkingDirectory': CapabilityCase(
        Combines(
            'one fixed line; `Shell` and `FileSystem` each bring a copy, which must state it once',
            lambda: (AnnounceWorkingDirectory[None](), AnnounceWorkingDirectory[None]()),
            _check_working_directory,
        )
    ),
    'AnnounceCurrentTime': CapabilityCase(
        Combines(
            'one statement of the time per id; the later configuration wins',
            lambda: (
                AnnounceCurrentTime[None](timezone='Europe/Amsterdam'),
                AnnounceCurrentTime[None](timezone='Asia/Tokyo', precision='hour'),
            ),
            _check_current_time,
        )
    ),
    'LabelCrossModelHistory': CapabilityCase(
        Combines(
            'one `notice` instruction block per agent; two would state it twice',
            lambda: (LabelCrossModelHistory[None](notice='first'), LabelCrossModelHistory[None](notice='second')),
            _check_label_cross_model_history,
        )
    ),
    'ConvertFiles': CapabilityCase(
        Combines(
            'one conversion policy per agent; two would convert the same image twice',
            _convert_files_pair,
            _check_convert_files,
        ),
        requires='pillow_heif',
        calls=CALLS['ConvertFiles'],
        durable_steps=DurableSteps(
            dbos=('capability__convert_files.convert',),
            temporal=('toolset__snapshot__call_tool', 'capability__convert_files__convert'),
            prefect=('Call Tool: snapshot', 'Capability: convert_files.convert'),
            aws_lambda=('function_toolset__snapshot.call_tool:snapshot', 'capability__convert_files.convert'),
            absurd=('function_toolset__snapshot.call_tool:snapshot', 'capability__convert_files.convert'),
            pgtask=('function_toolset__snapshot.call_tool:snapshot', 'capability__convert_files.convert'),
            azure_durable_task=('function_toolset__snapshot.call_tool', 'capability__convert_files.convert'),
        ),
    ),
    'RepairToolArguments': CapabilityCase(
        Combines(
            'one repair policy per agent; `Coder` brings a copy, which must repair once',
            lambda: (RepairToolArguments[None](), RepairToolArguments[None]()),
            _check_repair_tool_arguments,
        ),
        calls=CALLS['RepairToolArguments'],
        durable_steps=ECHO_STEPS,
    ),
    'DenyUnanswered': CapabilityCase(
        Combines(
            'one backstop per agent; the first to run denies every call it can, so a second only repeats it',
            lambda: (DenyUnanswered[None](message='first'), DenyUnanswered[None](question_message='second')),
            _check_deny_unanswered,
        )
    ),
    'RestateChangedInstructions': CapabilityCase(
        Combines(
            'one restatement per request; two would each enqueue the same text',
            lambda: (RestateChangedInstructions[None](names=['plan']), RestateChangedInstructions[None]()),
            _check_restate_changed_instructions,
        ),
        # The operator's own agent and run instructions, repeated as a request-scoped reminder.
        streams=(
            Stream(
                'capability_parts',
                'operator',
                'operator',
                None,
                unsent='it repeats an instruction only once the history shows it changed, which a plain run never does',
            ),
        ),
    ),
    'ReportStaleFiles': CapabilityCase(
        Combines(
            'one stale-files statement per run; two would each state the same key',
            lambda: (
                ReportStaleFiles[None](max_tracked_files=50).with_authority('none'),
                ReportStaleFiles[None](max_reported_files=5),
            ),
            _check_report_stale_files,
        )
    ),
    'RepoContext': CapabilityCase(
        Combines(
            'one set of instruction files per run workspace, and its inventory tool name is fixed',
            lambda: (
                RepoContext[None](filenames=('AGENTS.md',)),
                RepoContext[None](filenames=('CLAUDE.md',), nested_inject='pointer'),
            ),
            _check_repo_context,
        ),
        build=_repo_context,
        calls=CALLS['RepoContext'],
        # Not a measure of #14492 (capability instruction ids under Temporal): the calls only read files. The run
        # asks about each path once as it loads `AGENTS.md`, reads the working directory's `.gitmodules` once, and the
        # nested file costs a `realpath` of itself, the authority of the file it resolves to, and a `stat` of
        # `src/.git` to tell a submodule or clone apart.
        durable_steps=DurableSteps(
            streams=True,
            dbos=(
                'capability__workspace.call',
                _LOAD_ONCE_PATCH_STEP,
                _NESTED_AUTHORITY_PATCH_STEP,
                _GITMODULES_PATCH_STEP,
                _STATE_PATCH_STEP,
                *_workspace_steps(25),
            ),
            temporal=(
                *('capability__workspace__call',) * 12,
                'toolset__file_system__call_tool',
                *('capability__workspace__call',) * 10,
            ),
            prefect=(
                *('Capability: workspace.call',) * 12,
                'Call Tool: read_file',
                *('Capability: workspace.call',) * 10,
            ),
            aws_lambda=(
                'capability__workspace.call',
                _LOOK_AHEAD_PATCH_UNIT,
                _NESTED_AUTHORITY_PATCH_UNIT,
                _GITMODULES_PATCH_UNIT,
                _STATE_PATCH_UNIT,
                *('capability__workspace.call',) * 11,
                'function_toolset__file_system.call_tool:read_file',
                *('capability__workspace.call',) * 10,
            ),
            absurd=(
                'capability__workspace.call',
                _LOOK_AHEAD_PATCH_UNIT,
                _NESTED_AUTHORITY_PATCH_UNIT,
                _GITMODULES_PATCH_UNIT,
                _STATE_PATCH_UNIT,
                *('capability__workspace.call.unit',) * 5,
                *('capability__workspace.call',) * 6,
                'function_toolset__file_system.call_tool:read_file',
                *('capability__workspace.call',) * 10,
            ),
            pgtask=(
                'capability__workspace.call',
                _LOOK_AHEAD_PATCH_UNIT,
                _NESTED_AUTHORITY_PATCH_UNIT,
                _GITMODULES_PATCH_UNIT,
                _STATE_PATCH_UNIT,
                *('capability__workspace.call.unit',) * 5,
                *('capability__workspace.call',) * 6,
                'function_toolset__file_system.call_tool:read_file',
                *('capability__workspace.call',) * 10,
            ),
            azure_durable_task=(
                *('capability__workspace.call',) * 12,
                'function_toolset__file_system.call_tool',
                *('capability__workspace.call',) * 10,
            ),
        ),
    ),
    'ReportRemainingBudget': CapabilityCase(
        Combines(
            'one budget report per request; two would each report the run limits',
            lambda: (
                ReportRemainingBudget[None](
                    spend_limits=SpendLimits[None](budgets=[Budget(tokens=100_000, window='day')])
                ),
                ReportRemainingBudget[None](),
            ),
            _check_report_remaining_budget,
            # The report reads the `SpendLimits` it names, which the agent registers beside it.
            companions=lambda report: (
                [report.spend_limits]
                if isinstance(report, ReportRemainingBudget) and report.spend_limits is not None
                else []
            ),
        ),
        build=_report_remaining_budget,
        streams=(Stream('capability_parts', 'operator', 'operator', None),),
    ),
    'BrowserUse': CapabilityCase(
        Narrows(
            'one browser per id, and its egress settings are an access boundary',
            lambda cls: (cls(), cls(allowed_domains=['example.com'])),
        ),
        requires='browser_use',
        # Only the browser-use CI job installs `browser_use`, so only that job runs the durable suites for this case.
        # Under DBOS its first run must make the `requests` below, and recovering it makes both again (its DBOS cell
        # is `broken`, matching the repeat). Temporal refuses it without `llm` (its cell is `refused`), so it records
        # nothing there. Prefect runs `browse_web` in its task, whose cached result a retry returns, and AWS Lambda
        # and Absurd in their step, whose checkpoint a recovery returns.
        calls=Calls((('browse_web', {'task': 'Find the price of the Pro plan.'}),), build=_browser_use),
        # Its stand-in browser agent's two requests, one per step: the suite counts a capability's own run on the
        # run's model as `model.unprompted_request`, numbering each one after the first.
        durable_steps=DurableSteps(
            prefect=('Call Tool: browse_web',),
            aws_lambda=('function_toolset__browser_use.call_tool:browse_web',),
            absurd=('function_toolset__browser_use.call_tool:browse_web',),
            pgtask=('function_toolset__browser_use.call_tool:browse_web',),
            azure_durable_task=('function_toolset__browser_use.call_tool',),
            requests=('model.unprompted_request', 'model.unprompted_request.2'),
        ),
    ),
    'IPythonCodeMode': CapabilityCase(
        Narrows(
            'one `run_code` tool per id; two that differ need their own ids and PrefixTools',
            lambda cls: (cls(), cls(max_retries=1)),
        ),
        # Keeps the scenario's tools native, so the conversation checks the `run_code` declaration without
        # launching a kernel process for every provider.
        build=lambda _: _ipython_code_mode(),
        requires='jupyter_client',
        # Each run of the calls launches its own kernel: a suite builds them from this factory, which no fixture
        # reaches, and a contract checks a fresh run, which a kernel kept across tests isn't. The voice-wire matrix
        # runs them once per worker, and the durable cells refuse before any launch. The `ipython_code_mode` route
        # test, which runs every case through code, shares one kernel instead.
        calls=CALLS['IPythonCodeMode'],
        launches_python='its program runs in the IPython kernel process it launches',
    ),
    # -- Several of these is the normal case, so they stay anonymous. --
    'ServingModelRecorder': CapabilityCase(Anonymous('one per sub-agent run, added by the delegating toolset')),
    '_ReadOnlyOwnWorkspace': CapabilityCase(
        Anonymous('one per read-only sub-agent run without a parent workspace, added by the delegating toolset')
    ),
    '_ParentLimits': CapabilityCase(
        Anonymous('one per sub-agent run with its own budget, added by the delegating toolset')
    ),
    'DelegatedTask': CapabilityCase(
        Rejected(
            "one per sub-agent run, added by the delegating toolset with that run's task; its `delegated_task` id "
            'is set in `__init__`, so a second copy raises rather than coexisting'
        ),
        build=lambda _: DelegatedTask('Summarize the report.', task_authority='none'),
    ),
    '_Skill': CapabilityCase(
        Anonymous('one per skill, with the skill name as its id; `Skills` rejects two with one name')
    ),
    'RequireWorkspace': CapabilityCase(Anonymous('the same run-start check; two check the same thing twice')),
    'WorkingDirWorkspace': CapabilityCase(
        Anonymous('one per capability given `working_dir`; the same directory is shared, another fails the run')
    ),
    '_BoundToolOutputs': CapabilityCase(Anonymous('Coder-local truncation composes with standalone output policies')),
    '_CoderClearToolResults': CapabilityCase(
        Anonymous("Coder-local clearing for Coder's own threshold; it coexists with a standalone `ClearToolResults`")
    ),
    '_CoderGuidance': CapabilityCase(
        Rejected(
            'Coder-local guidance; its `coder_instructions` id is set per instance, so a second copy raises rather '
            'than merging'
        )
    ),
    '_DefaultCaching': CapabilityCase(
        Anonymous('Coding-harness caching default; it yields to any `cache` already set')
    ),
    '_SetToolStrict': CapabilityCase(
        Anonymous('Coding-harness strict default; it only fills a `strict` still unset, so the first wins')
    ),
    '_ReportExhaustedRetries': CapabilityCase(
        Anonymous(
            'Coder-local retry reporting; whichever sees the exhausted retry turns it into a tool failure, and the '
            'other passes that on'
        )
    ),
    'Coder': CapabilityCase(
        Anonymous('a packaged harness; composing two is composing their members'),
        build=_workspace(Coder),
        calls=CALLS['Coder'],
        durable_steps=DurableSteps(
            streams=True,
            # The bundled `Skills` asks its replay patches, which DBOS records as steps, before its workspace calls,
            # and `RepoContext` asks its own four (how it makes a load's calls, nested-file authority, `.gitmodules` and
            # keyed state) after the first three workspace calls, then reads `.gitmodules`.
            # `shell` runs in the workflow, so it emits its output once the command ends rather than polling it beside
            # the launcher, which would record a timing-dependent number of steps (#18452).
            dbos=(
                'DBOS.patch-pydantic_ai_harness.coder.bundled_skills',
                SKILLS_NAME_CLASH_STEP,
                *_workspace_steps(3),
                _LOAD_ONCE_PATCH_STEP,
                _NESTED_AUTHORITY_PATCH_STEP,
                _GITMODULES_PATCH_STEP,
                _STATE_PATCH_STEP,
                *_workspace_steps(51),
            ),
            # `write_file` and `edit_file` run in the workflow, so their workspace calls are activities.
            temporal=(
                *('capability__workspace__call',) * 31,
                'toolset__file_system__call_tool',
                *('capability__workspace__call',) * 4,
                'toolset__shell__call_tool',
            ),
            prefect=(
                *('Capability: workspace.call',) * 10,
                'Call Tool: write_file',
                *('Capability: workspace.call',) * 4,
                'Call Tool: edit_file',
                *('Capability: workspace.call',) * 4,
                'Call Tool: read_file',
                *('Capability: workspace.call',) * 4,
                'Call Tool: shell',
            ),
            aws_lambda=(
                'pydantic_ai:patch:pydantic_ai_harness.coder.bundled_skills',
                LAMBDA_SKILLS_NAME_CLASH_STEP,
                *('capability__workspace.call',) * 3,
                _LOOK_AHEAD_PATCH_UNIT,
                _NESTED_AUTHORITY_PATCH_UNIT,
                _GITMODULES_PATCH_UNIT,
                _STATE_PATCH_UNIT,
                *('capability__workspace.call',) * 5,
                'function_toolset__file_system.call_tool:write_file',
                *('capability__workspace.call',) * 4,
                'function_toolset__file_system.call_tool:edit_file',
                *('capability__workspace.call',) * 4,
                'function_toolset__file_system.call_tool:read_file',
                *('capability__workspace.call',) * 4,
                'function_toolset__shell.call_tool:shell',
            ),
            absurd=(
                'pydantic_ai:patch:pydantic_ai_harness.coder.bundled_skills',
                LAMBDA_SKILLS_NAME_CLASH_STEP,
                *('capability__workspace.call',) * 3,
                _LOOK_AHEAD_PATCH_UNIT,
                _NESTED_AUTHORITY_PATCH_UNIT,
                _GITMODULES_PATCH_UNIT,
                _STATE_PATCH_UNIT,
                *('capability__workspace.call.unit',) * 7,
                'function_toolset__file_system.call_tool:write_file',
                *('capability__workspace.call',) * 4,
                'function_toolset__file_system.call_tool:edit_file',
                *('capability__workspace.call',) * 4,
                'function_toolset__file_system.call_tool:read_file',
                *('capability__workspace.call',) * 4,
                'function_toolset__shell.call_tool:shell',
            ),
            pgtask=(
                'pydantic_ai:patch:pydantic_ai_harness.coder.bundled_skills',
                LAMBDA_SKILLS_NAME_CLASH_STEP,
                *('capability__workspace.call',) * 3,
                _LOOK_AHEAD_PATCH_UNIT,
                _NESTED_AUTHORITY_PATCH_UNIT,
                _GITMODULES_PATCH_UNIT,
                _STATE_PATCH_UNIT,
                *('capability__workspace.call.unit',) * 7,
                'function_toolset__file_system.call_tool:write_file',
                *('capability__workspace.call',) * 4,
                'function_toolset__file_system.call_tool:edit_file',
                *('capability__workspace.call',) * 4,
                'function_toolset__file_system.call_tool:read_file',
                *('capability__workspace.call',) * 4,
                'function_toolset__shell.call_tool:shell',
            ),
            azure_durable_task=(
                *('capability__workspace.call',) * 31,
                'function_toolset__file_system.call_tool',
                *('capability__workspace.call',) * 4,
                'function_toolset__shell.call_tool',
            ),
        ),
    ),
    '_FreehandToolOutputs': CapabilityCase(
        Anonymous('Freehand-local spill policy composes with standalone output policies')
    ),
    '_FreehandGuidance': CapabilityCase(
        Rejected(
            'Freehand-local guidance; its `freehand_instructions` id is set per instance, so a second copy raises '
            'rather than merging'
        )
    ),
    '_EditableTranscript': CapabilityCase(
        Anonymous('Freehand-local workspace transcript sync; each Freehand instance manages its own path')
    ),
    '_TurnMeter': CapabilityCase(Anonymous('Freehand-local per-turn status meter; a hook that composes')),
    'Freehand': CapabilityCase(
        Anonymous('a packaged harness; composing two is composing their members'),
        build=_workspace(Freehand),
        calls=CALLS['Freehand'],
        moves_cache_prefix=REQUEST_SCOPED_PROMPT_DROPPED,
        streams=(
            Stream('instructions', 'operator', 'operator', None),
            Stream('tool_definitions', 'operator', 'operator', None),
            Stream('tool_returns', 'tool-result', 'none', None),
            # Per-turn `FreehandMeterPart` and `FreehandTranscriptNotePart` status notices.
            Stream('capability_parts', 'operator', 'operator', None),
            # New or modified user-turn entries adopted from a workspace-edited `transcript.json`.
            Stream(
                'capability_parts',
                'model',
                'none',
                None,
                unsent='the public calls run a shell command without editing `transcript.json`',
            ),
        ),
        durable_steps=DurableSteps(
            dbos=(
                'capability__workspace.call',
                'capability__freehand_transcript.write_transcript',
                *_workspace_steps(16),
                'capability__freehand_transcript.read_transcript',
                'capability__freehand_transcript.write_transcript',
                'capability__freehand_transcript.read_transcript',
                'capability__freehand_transcript.write_transcript',
            ),
            temporal=(
                'capability__workspace__call',
                'capability__freehand_transcript__write_transcript',
                'toolset__shell__call_tool',
                'capability__freehand_transcript__read_transcript',
                'capability__freehand_transcript__write_transcript',
                'capability__freehand_transcript__read_transcript',
                'capability__freehand_transcript__write_transcript',
            ),
            prefect=(
                'Capability: workspace.call',
                'Capability: freehand_transcript.write_transcript',
                'Call Tool: shell',
                'Capability: freehand_transcript.read_transcript',
                'Capability: freehand_transcript.write_transcript',
                'Capability: freehand_transcript.read_transcript',
                'Capability: freehand_transcript.write_transcript',
            ),
            aws_lambda=(
                'capability__workspace.call',
                'capability__freehand_transcript.write_transcript',
                'function_toolset__shell.call_tool:shell',
                'capability__freehand_transcript.read_transcript',
                'capability__freehand_transcript.write_transcript',
                'capability__freehand_transcript.read_transcript',
                'capability__freehand_transcript.write_transcript',
            ),
            absurd=(
                'capability__workspace.call',
                'capability__freehand_transcript.write_transcript',
                'function_toolset__shell.call_tool:shell',
                'capability__freehand_transcript.read_transcript',
                'capability__freehand_transcript.write_transcript',
                'capability__freehand_transcript.read_transcript',
                'capability__freehand_transcript.write_transcript',
            ),
            pgtask=(
                'capability__workspace.call',
                'capability__freehand_transcript.write_transcript',
                'function_toolset__shell.call_tool:shell',
                'capability__freehand_transcript.read_transcript',
                'capability__freehand_transcript.write_transcript',
                'capability__freehand_transcript.read_transcript',
                'capability__freehand_transcript.write_transcript',
            ),
            azure_durable_task=(
                'capability__workspace.call',
                'capability__freehand_transcript.write_transcript',
                'function_toolset__shell.call_tool',
                'capability__freehand_transcript.read_transcript',
                'capability__freehand_transcript.write_transcript',
                'capability__freehand_transcript.read_transcript',
                'capability__freehand_transcript.write_transcript',
            ),
        ),
    ),
    'OpenSandbox': CapabilityCase(Anonymous(_SANDBOX), requires='opensandbox'),
    'DockerContainer': CapabilityCase(Anonymous(_SANDBOX)),
    'Agent37Sandbox': CapabilityCase(Anonymous(_SANDBOX), streams=()),
    'E2BSandbox': CapabilityCase(Anonymous(_SANDBOX), requires='e2b'),
    'KubernetesSandbox': CapabilityCase(
        Anonymous(_SANDBOX),
        build=lambda _: _kubernetes_sandbox(),
        requires='k8s_agent_sandbox',
    ),
    'RenderSandbox': CapabilityCase(Anonymous(_SANDBOX)),
    'SpritesSandbox': CapabilityCase(Anonymous(_SANDBOX), requires='sprites'),
    'DaytonaSandbox': CapabilityCase(Anonymous(_SANDBOX), requires='daytona'),
    'BoxdSandbox': CapabilityCase(Anonymous(_SANDBOX), requires='boxd'),
    # Supplies the run's workspace backend; the tools and instructions over it come from the capabilities that use it.
    'BedrockAgentCoreSandbox': CapabilityCase(Anonymous(_SANDBOX), requires='boto3', streams=()),
    'AzureContainerAppsSandbox': CapabilityCase(
        Anonymous(_SANDBOX), requires='azure.containerapps.sandbox', streams=()
    ),
    'SmolSandbox': CapabilityCase(Anonymous(_SANDBOX), requires='smol'),
    'BoxLiteSandbox': CapabilityCase(Anonymous(_SANDBOX), requires='boxlite'),
    'BubblewrappedWorkspace': CapabilityCase(
        Anonymous('a structural wrapper, applied once per wrapped workspace capability'),
        build=lambda tmp_path: BubblewrappedWorkspace(LocalWorkspace(tmp_path)),
    ),
    'ModalSandbox': CapabilityCase(
        Anonymous(_SANDBOX),
        build=lambda _: _modal_sandbox(),
        requires='modal',
    ),
    'Researcher': CapabilityCase(
        Anonymous('a packaged harness; composing two is composing their members'),
        build=_workspace(Researcher),
    ),
    'ClampOversizedMessages': CapabilityCase(
        Anonymous('clamping twice is a no-op; several thresholds compose'),
        build=lambda _: ClampOversizedMessages(max_part_chars=100_000),
    ),
    'DelegationReports': CapabilityCase(
        Anonymous('one per task owner and conversation; each delivers only its own reports'),
        build=lambda tmp_path: DelegationReports(
            owner=DelegationTasks(directory=tmp_path / 'tasks'), conversation_id='c'
        ),
    ),
    'ShellJobReports': CapabilityCase(
        Narrows(
            'one watcher per id; two different watchers disagree, so each needs its own id',
            lambda cls: (_SHELL_JOB_WATCHER_FIRST.reports(), _SHELL_JOB_WATCHER_SECOND.reports()),
        ),
        build=lambda _: ShellJobWatcher(
            conversation_id=lambda: 'c', can_wake=lambda: False, wake=lambda: None
        ).reports(),
    ),
    'TaskLink': CapabilityCase(Anonymous('the abstract base of the links below; never attached itself')),
    'LocalTaskLink': CapabilityCase(
        Anonymous('`SubAgents(task_control=TaskControl())` attaches one to each task run it starts')
    ),
    '_WorkerLink': CapabilityCase(Anonymous('`SubAgentWorker` attaches one to each task run it serves')),
    '_UserDefinition': CapabilityCase(
        Anonymous('`SubAgents` attaches one to the agent it builds from a disk definition at `user` authority')
    ),
    '_ForwardingWorkerLink': CapabilityCase(
        Anonymous('`SubAgentWorker` attaches one to each task run that forwards its events')
    ),
    '_StandaloneSubAgents': CapabilityCase(
        Anonymous(
            'the hookless stand-in a directly registered `SubAgentToolset` records its spans for; never configured'
        )
    ),
    '_StandaloneCDPBrowser': CapabilityCase(
        Anonymous(
            'the hookless stand-in a directly registered `CDPBrowserToolset` records its drive span for; never configured'
        )
    ),
    '_StandaloneSmartSearch': CapabilityCase(
        Anonymous(
            'the hookless stand-in a directly registered `SmartSearchToolset` records its span for; never configured'
        )
    ),
    '_CompleteSummary': CapabilityCase(
        Anonymous('`SummarizingCompaction` adds one to each summary run; a second rejects the same truncated summary')
    ),
    'ClearToolResults': CapabilityCase(
        Anonymous('several form an escalation ladder, like `TieredCompaction` tiers'),
        build=lambda _: ClearToolResults(keep_pairs=1),
        calls=CALLS['ClearToolResults'],
        moves_cache_prefix=COMPACTION_REWRITES_HISTORY,
        durable_steps=replace(
            ECHO_STEPS,
            dbos=(COMPACTED_SIZE_STEP,),
            aws_lambda=(*ECHO_STEPS.aws_lambda, LAMBDA_COMPACTED_SIZE_STEP),
            absurd=(*ECHO_STEPS.absurd, LAMBDA_COMPACTED_SIZE_STEP),
            pgtask=(*ECHO_STEPS.pgtask, LAMBDA_COMPACTED_SIZE_STEP),
            azure_durable_task=('function_toolset__echo.call_tool',),
        ),
    ),
    'DeduplicateFileReads': CapabilityCase(
        Anonymous('file-read identification is agent-specific; one per `file_key`'),
        build=_capabilities_of(CALLS['DeduplicateFileReads'].build),
        calls=CALLS['DeduplicateFileReads'],
        moves_cache_prefix=COMPACTION_REWRITES_HISTORY,
        durable_steps=DurableSteps(
            dbos=(*_workspace_steps(8), COMPACTED_SIZE_STEP),
            temporal=('capability__workspace__call', *('toolset__file_system__call_tool',) * 2),
            prefect=('Capability: workspace.call', 'Call Tool: read_file', 'Call Tool: read_file'),
            aws_lambda=(
                'capability__workspace.call',
                'function_toolset__file_system.call_tool:read_file',
                'function_toolset__file_system.call_tool:read_file',
                LAMBDA_COMPACTED_SIZE_STEP,
            ),
            absurd=(
                'capability__workspace.call',
                'function_toolset__file_system.call_tool:read_file',
                'function_toolset__file_system.call_tool:read_file',
                LAMBDA_COMPACTED_SIZE_STEP,
            ),
            pgtask=(
                'capability__workspace.call',
                'function_toolset__file_system.call_tool:read_file',
                'function_toolset__file_system.call_tool:read_file',
                LAMBDA_COMPACTED_SIZE_STEP,
            ),
            azure_durable_task=(
                'capability__workspace.call',
                'function_toolset__file_system.call_tool',
                'function_toolset__file_system.call_tool',
            ),
        ),
    ),
    'DynamicWorkflow': CapabilityCase(
        Anonymous('one per workflow definition'),
        build=Unbuildable('Runs sub-agents a caller supplies, whose requests are their own conversations.'),
    ),
    '_FallbackWindowThreshold': CapabilityCase(
        Anonymous(
            'Coder and Pax add one; no default `id`, so each next to a `CompactionThreshold` requests past its own '
            'threshold and core merges the requests'
        )
    ),
    '_OnTracer': CapabilityCase(
        Anonymous('`compact_now` wraps the strategy it is given in one for that call; never registered on an agent')
    ),
    'FallbackCompaction': CapabilityCase(
        Anonymous('drives a fallback chain; several independent chains compose'),
        build=lambda _: FallbackCompaction(fallback_chain=[SlidingWindowCompaction(keep_messages=2)]),
    ),
    'InputGuardrail': CapabilityCase(
        Anonymous('several guards is the design'),
        build=lambda _: InputGuardrail(guard=lambda text: True),
    ),
    'OutputGuardrail': CapabilityCase(
        Anonymous('several guards is the design'),
        build=lambda _: OutputGuardrail(guard=lambda output: True),
    ),
    'PromptInjectionDefender': CapabilityCase(
        Anonymous('one per `tools`; several scopes compose'),
        requires='stackone_defender',
        calls=CALLS['PromptInjectionDefender'],
        durable_steps=ECHO_STEPS,
    ),
    'StreamGuardrail': CapabilityCase(
        Anonymous('several guards is the design'),
        build=lambda _: StreamGuardrail(guard=lambda part: True),
    ),
    'ToolGuardrail': CapabilityCase(
        Anonymous('several guards is the design'),
        calls=CALLS['ToolGuardrail'],
        durable_steps=ECHO_STEPS,
    ),
    'ToolCallJudge': CapabilityCase(
        Anonymous('one per risk question; stacked judges must all allow a call'),
        build=lambda _: ToolCallJudge(TestModel(), question='Is this call safe?'),
    ),
    'ApprovalReviewer': CapabilityCase(
        Anonymous('one per risk question; each answers the approval requests the ones before it left'),
        build=lambda _: ApprovalReviewer(TestModel(), question='Is this safe?'),
    ),
    'Permissions': CapabilityCase(
        Anonymous('each mode holds the calls it asks about, so stacked ones ask when any of them would'),
        calls=CALLS['Permissions'],
        # `write_file` runs in the workflow, and the denied push never reaches its activity.
        durable_steps=DurableSteps(
            dbos=_workspace_steps(9),
            temporal=(*('capability__workspace__call',) * 8, 'toolset__shell__call_tool'),
            prefect=('Capability: workspace.call', 'Call Tool: write_file', 'Call Tool: run_command'),
            aws_lambda=(
                'capability__workspace.call',
                'function_toolset__file_system.call_tool:write_file',
                'function_toolset__shell.call_tool:run_command',
            ),
            absurd=(
                'capability__workspace.call',
                'function_toolset__file_system.call_tool:write_file',
                'function_toolset__shell.call_tool:run_command',
            ),
            pgtask=(
                'capability__workspace.call',
                'function_toolset__file_system.call_tool:write_file',
                'function_toolset__shell.call_tool:run_command',
            ),
            azure_durable_task=(
                *('capability__workspace.call',) * 8,
                'function_toolset__shell.call_tool',
            ),
        ),
    ),
    'PlanModeGuard': CapabilityCase(
        Combines(
            'one plan-mode guard and `exit_plan_mode` tool per agent; the later configuration wins',
            lambda: (PlanModeGuard[None](instructions='first'), PlanModeGuard[None](instructions='second')),
            _check_plan_mode_guard,
        ),
        calls=CALLS['PlanModeGuard'],
        durable_steps=DurableSteps(
            dbos=(),
            temporal=('toolset__plan_mode__call_tool',),
            prefect=('Call Tool: exit_plan_mode',),
            aws_lambda=('function_toolset__plan_mode.call_tool:exit_plan_mode',),
            absurd=('function_toolset__plan_mode.call_tool:exit_plan_mode',),
            pgtask=('function_toolset__plan_mode.call_tool:exit_plan_mode',),
            azure_durable_task=('function_toolset__plan_mode.call_tool',),
        ),
    ),
    'PlanMode': CapabilityCase(
        Anonymous('a packaged harness; composing two is composing their members'),
        calls=CALLS['PlanMode'],
        durable_steps=DurableSteps(
            dbos=(),
            temporal=('toolset__plan_mode__call_tool',),
            prefect=('Call Tool: exit_plan_mode',),
            aws_lambda=('function_toolset__plan_mode.call_tool:exit_plan_mode',),
            absurd=('function_toolset__plan_mode.call_tool:exit_plan_mode',),
            pgtask=('function_toolset__plan_mode.call_tool:exit_plan_mode',),
            azure_durable_task=('function_toolset__plan_mode.call_tool',),
        ),
    ),
    '_InheritedPermissions': CapabilityCase(
        Anonymous(
            '`SubAgents` adds one per managed parent `Permissions` to a delegate; each holds what its own limits do'
        )
    ),
    'ManagedPrompt': CapabilityCase(
        Anonymous(
            'one per prompt name; the name derives its `id`, so two of one prompt are rejected when the agent is built'
        ),
        build=lambda _: ManagedPrompt('assistant', default='You answer questions about the news.'),
    ),
    'LogfireMCP': CapabilityCase(
        Narrows(
            'one Logfire connection per id; two that differ need their own ids and tool prefixes',
            lambda cls: (cls(auth='first-key'), cls(auth='second-key')),
        ),
        build=_hosted(LogfireMCP),
        calls=_hosted_calls(LogfireMCP, 'logfire_search'),
        durable_steps=_mcp_steps('logfire-mcp'),
    ),
    'ReportContextUsage': CapabilityCase(Anonymous('a passive observer; several callbacks compose')),
    'ResetCompaction': CapabilityCase(
        Combines(
            'two would each clear the history, the second clearing what the first just kept',
            lambda: (
                ResetCompaction[None](WorkLog[None](InMemoryWorkLogStore()), keep_messages=3),
                ResetCompaction[None](WorkLog[None](InMemoryWorkLogStore()), keep_messages=7),
            ),
            _check_reset,
            # The reset requires the `WorkLog` it names to be registered beside it.
            companions=lambda reset: [reset.work_log] if isinstance(reset, ResetCompaction) else [],
        ),
        build=_reset_compaction,
    ),
    'SlidingWindowCompaction': CapabilityCase(
        Anonymous('composes as a tier under `TieredCompaction`'),
        build=lambda _: SlidingWindowCompaction(keep_messages=2),
    ),
    'GoogleWorkspace': CapabilityCase(
        Anonymous('one per set of products, and `services` is what names it'),
        build=Unbuildable('Needs Google OAuth credentials to list its tools.'),
    ),
    'StackOne': CapabilityCase(
        Anonymous('one per linked account, and `account_id` is what names it'),
        build=lambda _: StackOne('account', client=hosted_server()),
        calls=Calls((('search', {}),), build=lambda _: [StackOne('account', client=hosted_server())]),
        durable_steps=_mcp_steps('stackone-account', instructions=False),
    ),
    'TieredCompaction': CapabilityCase(
        Anonymous('drives other strategies; one per tier list'),
        build=lambda _: TieredCompaction(tiers=[ClearToolResults(keep_pairs=1)], target_tokens=10),
    ),
    'WarnNearLimits': CapabilityCase(
        Anonymous('a passive observer; several thresholds compose'),
        build=lambda _: WarnNearLimits(max_iterations=2),
    ),
    'WarnOnCacheBusts': CapabilityCase(Anonymous('a passive observer; several thresholds compose')),
    'TrajectoryJudge': CapabilityCase(
        Anonymous('each judge independently evaluates and steers the run'),
        build=lambda _: TrajectoryJudge(model=TestModel()),
        calls=CALLS['TrajectoryJudge'],
        durable_steps=DurableSteps(
            dbos=('capability__trajectory_judge.evaluate',),
            temporal=('toolset__echo__call_tool', 'capability__trajectory_judge__evaluate'),
            requests=('trajectory_judge.evaluate',),
            prefect=('Call Tool: echo', 'Capability: trajectory_judge.evaluate'),
            aws_lambda=('function_toolset__echo.call_tool:echo', 'capability__trajectory_judge.evaluate'),
            absurd=('function_toolset__echo.call_tool:echo', 'capability__trajectory_judge.evaluate'),
            pgtask=('function_toolset__echo.call_tool:echo', 'capability__trajectory_judge.evaluate'),
            azure_durable_task=('function_toolset__echo.call_tool', 'capability__trajectory_judge.evaluate'),
        ),
    ),
    'DetectLoops': CapabilityCase(
        Anonymous('only hooks; several detectors with their own thresholds and actions compose')
    ),
    'ReportToolErrors': CapabilityCase(
        Anonymous('a wrapper toolset; the innermost (last listed) formats the error and outer ones see a ToolFailed'),
        calls=CALLS['ReportToolErrors'],
        durable_steps=ECHO_STEPS,
    ),
    'ToolBudgets': CapabilityCase(
        Anonymous('only a hook; each counts the calls it lets run, so stacked budgets all apply'),
        calls=CALLS['ToolBudgets'],
        durable_steps=ECHO_STEPS,
    ),
    'RefineOutput': CapabilityCase(
        Anonymous('only a hook; each counts its own rounds and adds its instructions to a round'),
        streams=(Stream('capability_parts', 'operator', 'operator', None),),
    ),
    'RequireVerification': CapabilityCase(
        Anonymous('only hooks; each keeps its own record of edits, checks, and attempts'),
        build=lambda tmp_path: [
            RequireVerification(verification_commands=[r'true\b']),
            FileSystem(),
            Shell(denied_commands=[]),
            LocalWorkspace(tmp_path),
        ],
    ),
    'RenderWorkflows': CapabilityCase(
        Rejected('Only one durability capability can be attached to an agent.'),
        build=Unbuildable('Durable engine: needs a Render Workflows app.'),
    ),
    'AWSLambdaDurability': CapabilityCase(
        Rejected(_DURABILITY),
        build=Unbuildable('Durable engine: needs the AWS Lambda durable functions runtime.'),
    ),
    'AbsurdDurability': CapabilityCase(
        Rejected(_DURABILITY),
        build=Unbuildable('Durable engine: needs a Postgres-backed Absurd queue.'),
    ),
    'AzureDurableTaskDurability': CapabilityCase(
        Rejected('an agent accepts only one durable execution engine; core rejects a second before binding'),
        requires='durabletask',
    ),
    'PGTaskDurability': CapabilityCase(
        Rejected(_DURABILITY),
        build=Unbuildable('Durable engine: needs Postgres.'),
    ),
    # -- No default `id`, but two never coexist anyway: their tool names collide. --
    'FileSystem': CapabilityCase(
        Collides(
            'its toolset registers `read_file` and friends under fixed names',
            lambda cls: (cls(str(COMBINE_ROOT_A)), cls(str(COMBINE_ROOT_A.parent))),
        ),
        build=_workspace(FileSystem),
        calls=CALLS['FileSystem'],
        durable_steps=DurableSteps(
            dbos=_workspace_steps(17),
            # `write_file` and `edit_file` run in the workflow, so their workspace calls are activities.
            temporal=(*('capability__workspace__call',) * 14, 'toolset__file_system__call_tool'),
            prefect=(
                'Capability: workspace.call',
                'Call Tool: write_file',
                'Call Tool: edit_file',
                'Call Tool: read_file',
            ),
            aws_lambda=(
                'capability__workspace.call',
                'function_toolset__file_system.call_tool:write_file',
                'function_toolset__file_system.call_tool:edit_file',
                'function_toolset__file_system.call_tool:read_file',
            ),
            absurd=(
                'capability__workspace.call',
                'function_toolset__file_system.call_tool:write_file',
                'function_toolset__file_system.call_tool:edit_file',
                'function_toolset__file_system.call_tool:read_file',
            ),
            pgtask=(
                'capability__workspace.call',
                'function_toolset__file_system.call_tool:write_file',
                'function_toolset__file_system.call_tool:edit_file',
                'function_toolset__file_system.call_tool:read_file',
            ),
            azure_durable_task=(
                *('capability__workspace.call',) * 14,
                'function_toolset__file_system.call_tool',
            ),
        ),
    ),
    'Goal': CapabilityCase(
        Narrows(
            'one goal per id; several goals each need their own id, and every completion check must accept',
            lambda cls: (cls(goal='Finish'), cls(goal='Also finish')),
        ),
        build=lambda _: Goal(goal='Report the weather.', verify=_goal_met),
    ),
    'AskUser': CapabilityCase(
        Narrows(
            'one `ask_user_question` tool per id, and two answerers is a conflict, not one configuration stated twice',
            lambda cls: (cls(answerer=_decline), cls(answerer=None)),
        ),
        build=lambda _: AskUser(answerer=None),
        calls=CALLS['AskUser'],
        # The answer is an external event the run waits for, which the answerer sends from the `ask` operation.
        durable_steps=DurableSteps(
            dbos=('external_event.ask_user_question', 'external_event.ask_user_question.ask'),
            temporal=('toolset__ask_user__call_tool', 'capability__ask_user__ask'),
            prefect=(
                'Call Tool: ask_user_question',
                'external_event.ask_user_question',
                'external_event.ask_user_question.ask',
            ),
            aws_lambda=(
                'function_toolset__ask_user.call_tool:ask_user_question',
                'external_event.ask_user_question.ask',
            ),
            absurd=(
                'function_toolset__ask_user.call_tool:ask_user_question',
                'external_event.ask_user_question',
                'external_event.ask_user_question.ask',
            ),
            pgtask=(
                'function_toolset__ask_user.call_tool:ask_user_question',
                'external_event.ask_user_question',
                'external_event.ask_user_question.ask',
            ),
            azure_durable_task=(
                'function_toolset__ask_user.call_tool',
                'capability__ask_user.ask',
            ),
            requests=('ask_user.answer',),
        ),
    ),
    'Peers': CapabilityCase(
        Narrows(
            'one peer network per id; merging two networks would widen who receives messages',
            lambda cls: (
                cls(network=InMemoryPeerNetwork(), address='a'),
                cls(network=InMemoryPeerNetwork(), address='b'),
            ),
        ),
        build=_capabilities_of(CALLS['Peers'].build),
        calls=CALLS['Peers'],
        durable_steps=DurableSteps(
            streams=True,
            requests=(*('peers.take',) * 4, 'peers.send'),
            dbos=(
                'capability__peers.take',
                'capability__peers.acknowledge',
                'capability__peers.list_peers',
                'capability__peers.take',
                'capability__peers.list_peers',
                'capability__peers.send',
                'capability__peers.take',
                'capability__peers.take',
                'capability__peers.release',
            ),
            temporal=(
                'capability__peers__take',
                'capability__peers__acknowledge',
                'toolset__peers__call_tool',
                'capability__peers__take',
                'toolset__peers__call_tool',
                'capability__peers__take',
                'capability__peers__take',
                'capability__peers__release',
            ),
            prefect=(
                'Capability: peers.take',
                'Capability: peers.acknowledge',
                'Call Tool: list_peers',
                'Capability: peers.take',
                'Call Tool: send_message',
                'Capability: peers.take',
                'Capability: peers.take',
                'Capability: peers.release',
            ),
            aws_lambda=(
                'capability__peers.take',
                'capability__peers.acknowledge',
                'function_toolset__peers.call_tool:list_peers',
                'capability__peers.take',
                'function_toolset__peers.call_tool:send_message',
                'capability__peers.take',
                'capability__peers.take',
                'capability__peers.release',
            ),
            absurd=(
                'capability__peers.take',
                'capability__peers.acknowledge',
                'function_toolset__peers.call_tool:list_peers',
                'capability__peers.take',
                'function_toolset__peers.call_tool:send_message',
                'capability__peers.take',
                'capability__peers.take',
                'capability__peers.release',
            ),
            pgtask=(
                'capability__peers.take',
                'capability__peers.acknowledge',
                'function_toolset__peers.call_tool:list_peers',
                'capability__peers.take',
                'function_toolset__peers.call_tool:send_message',
                'capability__peers.take',
                'capability__peers.take',
                'capability__peers.release',
            ),
            azure_durable_task=(
                'capability__peers.take',
                'capability__peers.acknowledge',
                'function_toolset__peers.call_tool',
                'capability__peers.take',
                'function_toolset__peers.call_tool',
                'capability__peers.take',
                'capability__peers.take',
                'capability__peers.release',
            ),
        ),
    ),
    'Timers': CapabilityCase(
        Narrows(
            'one timer registry and limit policy per id; two that disagree need their own ids and PrefixTools',
            lambda cls: (cls(max_timers=5), cls(max_timers=10)),
        ),
        build=_capabilities_of(CALLS['Timers'].build),
        calls=CALLS['Timers'],
    ),
    'Schedules': CapabilityCase(
        Narrows(
            'one schedule backend and scope per id; merging two scopes would widen access',
            lambda cls: (
                cls(backend=InMemoryScheduleBackend(), scope='first'),
                cls(backend=InMemoryScheduleBackend(), scope='second'),
            ),
        ),
        build=_capabilities_of(CALLS['Schedules'].build),
        calls=CALLS['Schedules'],
        streams=(
            Stream('instructions', 'operator', 'operator', None),
            Stream('tool_definitions', 'operator', 'operator', None),
            Stream('tool_returns', 'tool-result', 'none', None),
        ),
        durable_steps=DurableSteps(
            requests=('schedules.create', 'schedules.list', 'schedules.update', 'schedules.delete'),
            dbos=(
                'capability__schedules.create',
                'capability__schedules.list',
                'capability__schedules.update',
                'capability__schedules.delete',
            ),
            temporal=(
                'toolset__schedules__validate_args',
                'toolset__schedules__call_tool',
                'toolset__schedules__call_tool',
                'toolset__schedules__validate_args',
                'toolset__schedules__call_tool',
                'toolset__schedules__call_tool',
            ),
            prefect=(
                'Validate Tool Args: create_schedule',
                'Call Tool: create_schedule',
                'Call Tool: list_schedules',
                'Validate Tool Args: update_schedule',
                'Call Tool: update_schedule',
                'Call Tool: delete_schedule',
            ),
            aws_lambda=(
                'function_toolset__schedules.validate_args',
                'function_toolset__schedules.call_tool:create_schedule',
                'function_toolset__schedules.call_tool:list_schedules',
                'function_toolset__schedules.validate_args',
                'function_toolset__schedules.call_tool:update_schedule',
                'function_toolset__schedules.call_tool:delete_schedule',
            ),
            absurd=(
                'function_toolset__schedules.validate_args',
                'function_toolset__schedules.call_tool:create_schedule',
                'function_toolset__schedules.call_tool:list_schedules',
                'function_toolset__schedules.validate_args',
                'function_toolset__schedules.call_tool:update_schedule',
                'function_toolset__schedules.call_tool:delete_schedule',
            ),
            pgtask=(
                'function_toolset__schedules.validate_args',
                'function_toolset__schedules.call_tool:create_schedule',
                'function_toolset__schedules.call_tool:list_schedules',
                'function_toolset__schedules.validate_args',
                'function_toolset__schedules.call_tool:update_schedule',
                'function_toolset__schedules.call_tool:delete_schedule',
            ),
            azure_durable_task=(
                'function_toolset__schedules.validate_args',
                'function_toolset__schedules.call_tool',
                'function_toolset__schedules.call_tool',
                'function_toolset__schedules.validate_args',
                'function_toolset__schedules.call_tool',
                'function_toolset__schedules.call_tool',
            ),
        ),
    ),
    'Shell': CapabilityCase(
        Collides(
            'its toolset registers `run_command` and friends under fixed names',
            lambda cls: (cls(default_timeout=10.0), cls(default_timeout=20.0)),
        ),
        build=_workspace(Shell),
        calls=CALLS['Shell'],
        durable_steps=DurableSteps(
            dbos=_workspace_steps(2),
            temporal=('capability__workspace__call', 'toolset__shell__call_tool'),
            prefect=('Capability: workspace.call', 'Call Tool: run_command'),
            aws_lambda=('capability__workspace.call', 'function_toolset__shell.call_tool:run_command'),
            absurd=('capability__workspace.call', 'function_toolset__shell.call_tool:run_command'),
            pgtask=('capability__workspace.call', 'function_toolset__shell.call_tool:run_command'),
            azure_durable_task=('capability__workspace.call', 'function_toolset__shell.call_tool'),
        ),
    ),
    'CapabilityCreation': CapabilityCase(
        Narrows(
            'one store directory per id; two that differ need their own ids and PrefixTools',
            lambda cls: (cls(str(COMBINE_ROOT_A)), cls(str(COMBINE_ROOT_B))),
        ),
        build=_capabilities_of(CALLS['CapabilityCreation'].build),
        calls=CALLS['CapabilityCreation'],
        durable_steps=DurableSteps(
            requests=('store.write', 'store.list_all', 'store.disable'),
            dbos=(
                'capability__workspace.call',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__capability_creation.write',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__capability_creation.list_all',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__capability_creation.disable',
            ),
            # Its tools resolve the store directory and check it through the workspace in workflow code first.
            temporal=(
                'capability__workspace__call',
                'capability__capability_creation__absolute_directory',
                'capability__workspace__call',
                'capability__workspace__call',
                'capability__capability_creation__absolute_directory',
                'capability__workspace__call',
                'capability__workspace__call',
                'toolset__capability_creation__call_tool',
                'capability__capability_creation__absolute_directory',
                'capability__workspace__call',
                'capability__workspace__call',
                'toolset__capability_creation__call_tool',
                'capability__capability_creation__absolute_directory',
                'capability__workspace__call',
                'capability__workspace__call',
                'toolset__capability_creation__call_tool',
            ),
            prefect=(
                'Capability: workspace.call',
                'Capability: capability_creation.absolute_directory',
                'Capability: workspace.call',
                'Capability: workspace.call',
                'Capability: capability_creation.absolute_directory',
                'Capability: workspace.call',
                'Capability: workspace.call',
                'Call Tool: author_capability',
                'Capability: capability_creation.absolute_directory',
                'Capability: workspace.call',
                'Capability: workspace.call',
                'Call Tool: list_authored_capabilities',
                'Capability: capability_creation.absolute_directory',
                'Capability: workspace.call',
                'Capability: workspace.call',
                'Call Tool: disable_authored_capability',
            ),
            aws_lambda=(
                'capability__workspace.call',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool:author_capability',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool:list_authored_capabilities',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool:disable_authored_capability',
            ),
            absurd=(
                'capability__workspace.call',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool:author_capability',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool:list_authored_capabilities',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool:disable_authored_capability',
            ),
            pgtask=(
                'capability__workspace.call',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool:author_capability',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool:list_authored_capabilities',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool:disable_authored_capability',
            ),
            azure_durable_task=(
                'capability__workspace.call',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool',
                'capability__capability_creation.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__capability_creation.call_tool',
            ),
        ),
    ),
    'DynamicOutput': CapabilityCase(
        Narrows(
            'one store directory and output slot per id; two that differ need their own ids and PrefixTools',
            lambda cls: (cls(COMBINE_ROOT_A), cls(COMBINE_ROOT_B)),
        ),
        requires='datamodel_code_generator',
        build=_capabilities_of(CALLS['DynamicOutput'].build),
        calls=CALLS['DynamicOutput'],
        durable_steps=DurableSteps(
            dbos=(
                'capability__workspace.call',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__dynamic_output.active_record',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__dynamic_output.author',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__dynamic_output.list_all',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__dynamic_output.deactivate',
            ),
            temporal=(
                'capability__workspace__call',
                'capability__dynamic_output__absolute_directory',
                'capability__workspace__call',
                'capability__workspace__call',
                'capability__dynamic_output__active_record',
                'capability__dynamic_output__absolute_directory',
                'capability__workspace__call',
                'capability__workspace__call',
                'toolset__dynamic_output__call_tool',
                'capability__dynamic_output__absolute_directory',
                'capability__workspace__call',
                'capability__workspace__call',
                'toolset__dynamic_output__call_tool',
                'capability__dynamic_output__absolute_directory',
                'capability__workspace__call',
                'capability__workspace__call',
                'toolset__dynamic_output__call_tool',
                'capability__dynamic_output__deactivate',
            ),
            prefect=(
                'Capability: workspace.call',
                'Capability: dynamic_output.absolute_directory',
                'Capability: workspace.call',
                'Capability: workspace.call',
                'Capability: dynamic_output.active_record',
                'Capability: dynamic_output.absolute_directory',
                'Capability: workspace.call',
                'Capability: workspace.call',
                'Call Tool: author_output_schema',
                'Capability: dynamic_output.absolute_directory',
                'Capability: workspace.call',
                'Capability: workspace.call',
                'Call Tool: list_output_schemas',
                'Capability: dynamic_output.absolute_directory',
                'Capability: workspace.call',
                'Capability: workspace.call',
                'Call Tool: deactivate_output_schema',
                'Capability: dynamic_output.deactivate',
            ),
            aws_lambda=(
                'capability__workspace.call',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__dynamic_output.active_record',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool:author_output_schema',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool:list_output_schemas',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool:deactivate_output_schema',
                'capability__dynamic_output.deactivate',
            ),
            absurd=(
                'capability__workspace.call',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__dynamic_output.active_record',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool:author_output_schema',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool:list_output_schemas',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool:deactivate_output_schema',
                'capability__dynamic_output.deactivate',
            ),
            pgtask=(
                'capability__workspace.call',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__dynamic_output.active_record',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool:author_output_schema',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool:list_output_schemas',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool:deactivate_output_schema',
                'capability__dynamic_output.deactivate',
            ),
            azure_durable_task=(
                'capability__workspace.call',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'capability__dynamic_output.active_record',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool',
                'capability__dynamic_output.absolute_directory',
                'capability__workspace.call',
                'capability__workspace.call',
                'function_toolset__dynamic_output.call_tool',
                'capability__dynamic_output.deactivate',
            ),
            requests=('output_store.author', 'output_store.list_all', 'output_store.deactivate'),
        ),
    ),
    'PydanticAIDocs': CapabilityCase(
        Narrows(
            'one `read_pyai_docs` tool per id; two that differ need their own ids and PrefixTools',
            lambda cls: (cls(), cls(cache=False)),
        ),
        calls=CALLS['PydanticAIDocs'],
        durable_steps=DurableSteps(
            # The run asks the patch for confined reads as it starts, which engines that record a patch answer as a step
            # list first. DBOS then records the run's `ensure`, three `realpath`s and the read.
            dbos=('DBOS.patch-pydantic_ai_harness.pydantic_ai_docs.confined_reads', *_workspace_steps(5)),
            temporal=('capability__workspace__call', 'toolset__pydantic_ai_docs__call_tool'),
            prefect=('Capability: workspace.call', 'Call Tool: read_pyai_docs'),
            aws_lambda=(
                'pydantic_ai:patch:pydantic_ai_harness.pydantic_ai_docs.confined_reads',
                'capability__workspace.call',
                'function_toolset__pydantic_ai_docs.call_tool:read_pyai_docs',
            ),
            absurd=(
                'pydantic_ai:patch:pydantic_ai_harness.pydantic_ai_docs.confined_reads',
                'capability__workspace.call',
                'function_toolset__pydantic_ai_docs.call_tool:read_pyai_docs',
            ),
            pgtask=(
                'pydantic_ai:patch:pydantic_ai_harness.pydantic_ai_docs.confined_reads',
                'capability__workspace.call',
                'function_toolset__pydantic_ai_docs.call_tool:read_pyai_docs',
            ),
            azure_durable_task=(
                'capability__workspace.call',
                'function_toolset__pydantic_ai_docs.call_tool',
            ),
        ),
    ),
    'Notion': CapabilityCase(
        Narrows(
            'one Notion connection per id; two that differ need their own ids and tool prefixes',
            lambda cls: (cls(auth='first-key'), cls(auth='second-key')),
        ),
        build=_hosted(Notion),
        calls=_hosted_calls(Notion, 'search'),
        durable_steps=_mcp_steps('notion'),
    ),
    'Macroscope': CapabilityCase(
        Narrows(
            'one `run_macroscope_review` tool per id; two that differ need their own ids and PrefixTools',
            lambda cls: (cls(timeout=10.0), cls(timeout=20.0)),
        ),
        build=_workspace(Macroscope),
        calls=CALLS['Macroscope'],
        durable_steps=DurableSteps(
            dbos=_workspace_steps(2),
            temporal=('capability__workspace__call', 'toolset__macroscope__call_tool'),
            prefect=('Capability: workspace.call', 'Call Tool: run_macroscope_review'),
            aws_lambda=('capability__workspace.call', 'function_toolset__macroscope.call_tool:run_macroscope_review'),
            absurd=('capability__workspace.call', 'function_toolset__macroscope.call_tool:run_macroscope_review'),
            pgtask=('capability__workspace.call', 'function_toolset__macroscope.call_tool:run_macroscope_review'),
            azure_durable_task=(
                'capability__workspace.call',
                'function_toolset__macroscope.call_tool',
            ),
        ),
    ),
    'LocalStack': CapabilityCase(
        Narrows(
            'one LocalStack environment per id, and its service lists are an access boundary',
            lambda cls: (cls(allowed_services=['s3']), cls(allowed_services=['sqs'])),
        ),
        calls=Calls(
            (('aws_cli', {'command': 's3 ls'}),),
            build=lambda tmp_path: [LocalStack(aws_cli_path=counting_aws_cli(tmp_path), include_instructions=False)],
        ),
        durable_steps=DurableSteps(
            requests=('aws_cli',),
            dbos=('capability__localstack.aws_cli',),
            temporal=('toolset__localstack__call_tool',),
            prefect=('Call Tool: aws_cli',),
            aws_lambda=('function_toolset__localstack.call_tool:aws_cli',),
            absurd=('function_toolset__localstack.call_tool:aws_cli',),
            pgtask=('function_toolset__localstack.call_tool:aws_cli',),
            azure_durable_task=('function_toolset__localstack.call_tool',),
        ),
    ),
    'Linear': CapabilityCase(
        Narrows(
            'one Linear connection per id; two that differ need their own ids and tool prefixes',
            lambda cls: (cls(auth='first-key'), cls(auth='second-key')),
        ),
        build=_hosted(Linear),
        calls=_hosted_calls(Linear, 'linear_search'),
        durable_steps=_mcp_steps('linear'),
    ),
    'Ordinal': CapabilityCase(
        Narrows(
            'one Ordinal connection per id; two that differ need their own ids and tool prefixes',
            lambda cls: (cls(auth='first-key'), cls(auth='second-key')),
        ),
        build=_hosted(Ordinal),
        calls=_hosted_calls(Ordinal, 'search'),
        durable_steps=_mcp_steps('ordinal'),
    ),
    'Grain': CapabilityCase(
        Narrows(
            'one Grain connection per id; two that differ need their own ids and tool prefixes',
            lambda cls: (cls(auth='first-key'), cls(auth='second-key')),
        ),
        build=_hosted(Grain),
        calls=_hosted_calls(Grain, 'grain_search'),
        durable_steps=_mcp_steps('grain'),
    ),
    'DayAI': CapabilityCase(
        Narrows(
            'one DayAI connection per id; two that differ need their own ids and tool prefixes',
            lambda cls: (cls(auth='first-key'), cls(auth='second-key')),
        ),
        build=_hosted(DayAI),
        calls=_hosted_calls(DayAI, 'day_ai_search'),
        durable_steps=_mcp_steps('day_ai'),
    ),
    'PostHog': CapabilityCase(
        Narrows(
            'one PostHog connection per id; two that differ need their own ids and tool prefixes',
            lambda cls: (cls(auth='first-key'), cls(auth='second-key')),
        ),
        build=_hosted(PostHog),
        calls=_hosted_calls(PostHog, 'posthog_search'),
        durable_steps=_mcp_steps('posthog'),
    ),
    'Pylon': CapabilityCase(
        Narrows(
            'one Pylon connection per id; two that differ need their own ids and tool prefixes',
            lambda cls: (cls(auth='first-key'), cls(auth='second-key')),
        ),
        build=_hosted(Pylon),
        calls=_hosted_calls(Pylon, 'pylon_search'),
        durable_steps=_mcp_steps('pylon'),
    ),
    'CodeMode': CapabilityCase(
        Narrows(
            'one `run_code` tool per id; two that differ need their own ids and PrefixTools',
            lambda cls: (cls(max_retries=1), cls(max_retries=2)),
        ),
        calls=CALLS['CodeMode'],
        # Runs non-eager, as every durable engine turns eager execution off, so #14498 isn't measured here.
        # CodeMode asks its `tool_as_value` patch at the first catalog render, so engines that record a
        # patch answer as a step list that marker first.
        durable_steps=DurableSteps(
            dbos=('DBOS.patch-pydantic_ai_harness.code_mode.tool_as_value',),
            temporal=('toolset__echo__call_tool',),
            prefect=('Call Tool: echo',),
            aws_lambda=(
                'pydantic_ai:patch:pydantic_ai_harness.code_mode.tool_as_value',
                'function_toolset__echo.call_tool:echo',
            ),
            absurd=(
                'pydantic_ai:patch:pydantic_ai_harness.code_mode.tool_as_value',
                'function_toolset__echo.call_tool:echo',
            ),
            pgtask=(
                'pydantic_ai:patch:pydantic_ai_harness.code_mode.tool_as_value',
                'function_toolset__echo.call_tool:echo',
            ),
            azure_durable_task=('function_toolset__echo.call_tool',),
        ),
    ),
    'SmartSearch': CapabilityCase(
        Narrows(
            'one `smart_search` tool per id, and its judge `model` decides which provider receives the source',
            lambda cls: (cls('test'), cls('other')),
        ),
        build=_workspace(lambda: SmartSearch(model=TestModel())),
        calls=Calls((('smart_search', {'query': 'parse the config'}),), build=_smart_search),
        durable_steps=DurableSteps(
            requests=('smart_search.judge',),
            dbos=(*_workspace_steps(6), 'capability__smart_search.judge'),
            temporal=('capability__workspace__call', 'toolset__smart_search__call_tool'),
            prefect=('Capability: workspace.call', 'Call Tool: smart_search'),
            aws_lambda=('capability__workspace.call', 'function_toolset__smart_search.call_tool:smart_search'),
            absurd=('capability__workspace.call', 'function_toolset__smart_search.call_tool:smart_search'),
            pgtask=('capability__workspace.call', 'function_toolset__smart_search.call_tool:smart_search'),
            azure_durable_task=('capability__workspace.call', 'function_toolset__smart_search.call_tool'),
        ),
    ),
    'PlaywrightBrowser': CapabilityCase(
        Narrows(
            'one browser per id, and its egress settings are an access boundary',
            lambda cls: (cls(), cls(allowed_domains=['example.com'])),
        ),
        requires='playwright',
    ),
    'CDPBrowser': CapabilityCase(
        Narrows(
            'one browser per id, and its commands and egress settings are an access boundary',
            lambda cls: (cls(), cls(allowed_methods=['Runtime.evaluate'])),
        ),
        build=Unbuildable('Launches Chrome when a run starts, which the offline suites have no binary for.'),
        requires='websockets',
    ),
    'WorkLog': CapabilityCase(
        Narrows(
            'one log per id under fixed tool names, and its store decides where raw tool results are kept',
            lambda cls: (cls(InMemoryWorkLogStore()), cls(InMemoryWorkLogStore(), record_thinking=True)),
        ),
        build=lambda _: WorkLog[None](InMemoryWorkLogStore()),
        calls=CALLS['WorkLog'],
        # The answer's text is recorded after the last request, from workflow code.
        durable_steps=DurableSteps(
            dbos=('capability__work_log.search', 'capability__work_log.read', 'capability__work_log.append'),
            temporal=(*('toolset__work_log__call_tool',) * 2, 'capability__work_log__append'),
            requests=('work_log.read[1:]', 'work_log.read[1:2]'),
            prefect=('Call Tool: search_work_log', 'Call Tool: read_work_log', 'Capability: work_log.append'),
            aws_lambda=(
                'function_toolset__work_log.call_tool:search_work_log',
                'function_toolset__work_log.call_tool:read_work_log',
                'capability__work_log.append',
            ),
            absurd=(
                'function_toolset__work_log.call_tool:search_work_log',
                'function_toolset__work_log.call_tool:read_work_log',
                'capability__work_log.append',
            ),
            pgtask=(
                'function_toolset__work_log.call_tool:search_work_log',
                'function_toolset__work_log.call_tool:read_work_log',
                'capability__work_log.append',
            ),
            azure_durable_task=(
                'function_toolset__work_log.call_tool',
                'function_toolset__work_log.call_tool',
                'capability__work_log.append',
            ),
        ),
    ),
    'ConversationSearch': CapabilityCase(
        Narrows(
            'one `search_conversation_history` tool per id, and its source and scope bound what it can read',
            lambda cls: (
                cls(SnapshotHistorySource(InMemoryStepStore()), scope='conversation'),
                cls(SnapshotHistorySource(InMemoryStepStore()), scope='all'),
            ),
        ),
        build=lambda _: ConversationSearch(SnapshotHistorySource(InMemoryStepStore()), scope='conversation'),
        calls=CALLS['ConversationSearch'],
        durable_steps=DurableSteps(
            requests=('history.list_runs',),
            dbos=('capability__conversation_search.search',),
            temporal=('toolset__conversation-search__call_tool',),
            prefect=('Call Tool: search_conversation_history',),
            aws_lambda=('function_toolset__conversation-search.call_tool:search_conversation_history',),
            absurd=('function_toolset__conversation-search.call_tool:search_conversation_history',),
            pgtask=('function_toolset__conversation-search.call_tool:search_conversation_history',),
            azure_durable_task=('function_toolset__conversation--search.call_tool',),
        ),
    ),
    'ExaAgent': CapabilityCase(
        Narrows(
            'one Exa agent configuration per id; two that differ need their own ids and PrefixTools',
            lambda cls: (cls(effort=None), cls(system_prompt='Be thorough.')),
        ),
        requires='exa_py',
        env=_EXA_KEY,
        calls=Calls(
            (('exa_agent', {'query': 'q'}),), build=lambda _: [pydantic_ai_harness.ExaAgent(runs=ExaAgentRuns())]
        ),
        durable_steps=DurableSteps(
            requests=('exa_agent.create', 'exa_agent.poll'),
            dbos=('capability__exa_agent.create_run', 'capability__exa_agent.resolve_run'),
            temporal=('toolset__exa_agent__call_tool', 'capability__exa_agent__resolve_run'),
            prefect=('Call Tool: exa_agent', 'Capability: exa_agent.resolve_run'),
            aws_lambda=('function_toolset__exa_agent.call_tool:exa_agent', 'capability__exa_agent.resolve_run'),
            absurd=('function_toolset__exa_agent.call_tool:exa_agent', 'capability__exa_agent.resolve_run'),
            pgtask=('function_toolset__exa_agent.call_tool:exa_agent', 'capability__exa_agent.resolve_run'),
            azure_durable_task=('function_toolset__exa_agent.call_tool', 'capability__exa_agent.resolve_run'),
        ),
    ),
    'Pixeltable': CapabilityCase(
        Narrows(
            'one Pixeltable catalog configuration per id, and its table allowlist is an access boundary',
            lambda cls: (cls(tables=['app']), cls(tables=['app.docs'])),
        ),
        build=lambda _: pydantic_ai_harness.Pixeltable(tables=['*']),
        requires='pixeltable',
    ),
    'ExaSearch': CapabilityCase(
        Narrows(
            'one Exa search configuration per id, and its domain lists are an access boundary',
            lambda cls: (cls(include_domains=['a.dev']), cls(include_domains=['b.dev'])),
        ),
        requires='exa_py',
        env=_EXA_KEY,
        calls=Calls(
            (
                ('web_search', {'query': 'q'}),
                ('get_page', {'url': 'https://a.dev'}),
                ('deep_search', {'question': 'q'}),
            ),
            build=lambda _: [
                pydantic_ai_harness.ExaSearch(client=ExaClient(), tools=['web_search', 'get_page', 'deep_search'])
            ],
        ),
        durable_steps=DurableSteps(
            requests=('exa.search.None', 'exa.get_contents', 'exa.search.deep'),
            dbos=(
                'capability__exa_search.web_search',
                'capability__exa_search.get_page',
                'capability__exa_search.deep_search',
            ),
            temporal=('toolset__exa_search__call_tool',) * 3,
            prefect=('Call Tool: web_search', 'Call Tool: get_page', 'Call Tool: deep_search'),
            aws_lambda=(
                'function_toolset__exa_search.call_tool:web_search',
                'function_toolset__exa_search.call_tool:get_page',
                'function_toolset__exa_search.call_tool:deep_search',
            ),
            absurd=(
                'function_toolset__exa_search.call_tool:web_search',
                'function_toolset__exa_search.call_tool:get_page',
                'function_toolset__exa_search.call_tool:deep_search',
            ),
            pgtask=(
                'function_toolset__exa_search.call_tool:web_search',
                'function_toolset__exa_search.call_tool:get_page',
                'function_toolset__exa_search.call_tool:deep_search',
            ),
            azure_durable_task=(
                'function_toolset__exa_search.call_tool',
                'function_toolset__exa_search.call_tool',
                'function_toolset__exa_search.call_tool',
            ),
        ),
    ),
    'GitHub': CapabilityCase(
        Narrows(
            'one GitHub connection per id; two that differ need their own ids and tool prefixes',
            lambda cls: (cls(auth='first-key'), cls(auth='second-key')),
        ),
        build=_hosted(GitHub),
        calls=_hosted_calls(GitHub, 'github_search'),
        durable_steps=_mcp_steps('github'),
    ),
    'YouResearch': CapabilityCase(
        Narrows(
            'one You.com research configuration per id, and its domain lists are an access boundary',
            lambda cls: (cls(include_domains=['a.dev']), cls(include_domains=['b.dev'])),
        ),
        requires='youdotcom',
        env=_YOU_KEY,
        calls=Calls(
            (('answer', {'query': 'q'}), ('research', {'input': 'q'}), ('finance_research', {'input': 'q'})),
            build=lambda _: [pydantic_ai_harness.YouResearch(client=YouClient())],
        ),
        durable_steps=DurableSteps(
            requests=('you.answer', 'you.research', 'you.finance_research'),
            dbos=(
                'capability__you_research.answer',
                'capability__you_research.research',
                'capability__you_research.finance_research',
            ),
            temporal=('toolset__you_research__call_tool',) * 3,
            prefect=('Call Tool: answer', 'Call Tool: research', 'Call Tool: finance_research'),
            aws_lambda=(
                'function_toolset__you_research.call_tool:answer',
                'function_toolset__you_research.call_tool:research',
                'function_toolset__you_research.call_tool:finance_research',
            ),
            absurd=(
                'function_toolset__you_research.call_tool:answer',
                'function_toolset__you_research.call_tool:research',
                'function_toolset__you_research.call_tool:finance_research',
            ),
            pgtask=(
                'function_toolset__you_research.call_tool:answer',
                'function_toolset__you_research.call_tool:research',
                'function_toolset__you_research.call_tool:finance_research',
            ),
            azure_durable_task=(
                'function_toolset__you_research.call_tool',
                'function_toolset__you_research.call_tool',
                'function_toolset__you_research.call_tool',
            ),
        ),
    ),
    'YouSearch': CapabilityCase(
        Narrows(
            'one You.com search configuration per id, and its domain lists are an access boundary',
            lambda cls: (cls(include_domains=['a.dev']), cls(include_domains=['b.dev'])),
        ),
        requires='youdotcom',
        env=_YOU_KEY,
        calls=Calls(
            (('web_search', {'query': 'q'}), ('get_page', {'url': 'https://a.dev'})),
            build=lambda _: [pydantic_ai_harness.YouSearch(client=YouClient())],
        ),
        durable_steps=DurableSteps(
            requests=('you.search', 'you.contents'),
            dbos=('capability__you_search.web_search', 'capability__you_search.get_page'),
            temporal=('toolset__you_search__call_tool',) * 2,
            prefect=('Call Tool: web_search', 'Call Tool: get_page'),
            aws_lambda=(
                'function_toolset__you_search.call_tool:web_search',
                'function_toolset__you_search.call_tool:get_page',
            ),
            absurd=(
                'function_toolset__you_search.call_tool:web_search',
                'function_toolset__you_search.call_tool:get_page',
            ),
            pgtask=(
                'function_toolset__you_search.call_tool:web_search',
                'function_toolset__you_search.call_tool:get_page',
            ),
            azure_durable_task=(
                'function_toolset__you_search.call_tool',
                'function_toolset__you_search.call_tool',
            ),
        ),
    ),
    'FirecrawlSearch': CapabilityCase(
        Narrows(
            'one Firecrawl search configuration per id, and its domain lists are an access boundary',
            lambda cls: (cls(include_domains=['a.dev']), cls(include_domains=['b.dev'])),
        ),
        calls=Calls(
            (('web_search', {'query': 'q'}), ('get_page', {'url': 'https://a.dev'})),
            build=lambda _: [FirecrawlSearch(client=FirecrawlClient())],
        ),
        durable_steps=DurableSteps(
            dbos=('capability__firecrawl_search.web_search', 'capability__firecrawl_search.get_page'),
            temporal=('toolset__firecrawl_search__call_tool',) * 2,
            prefect=('Call Tool: web_search', 'Call Tool: get_page'),
            aws_lambda=(
                'function_toolset__firecrawl_search.call_tool:web_search',
                'function_toolset__firecrawl_search.call_tool:get_page',
            ),
            absurd=(
                'function_toolset__firecrawl_search.call_tool:web_search',
                'function_toolset__firecrawl_search.call_tool:get_page',
            ),
            pgtask=(
                'function_toolset__firecrawl_search.call_tool:web_search',
                'function_toolset__firecrawl_search.call_tool:get_page',
            ),
            azure_durable_task=(
                'function_toolset__firecrawl_search.call_tool',
                'function_toolset__firecrawl_search.call_tool',
            ),
            requests=('firecrawl.search', 'firecrawl.scrape'),
        ),
        streams=(
            Stream('instructions', 'operator', 'operator', None),
            Stream('tool_definitions', 'operator', 'operator', None),
            # Pages and search results from the web.
            Stream('tool_returns', 'tool-result', 'none', None),
        ),
    ),
    'KeenableSearch': CapabilityCase(
        Narrows(
            'one Keenable search configuration per id; two that differ need their own ids and PrefixTools',
            lambda cls: (cls(), cls(max_results=3)),
        ),
        calls=Calls(
            (('web_search', {'query': 'q'}), ('get_page', {'url': 'https://a.dev'})),
            build=lambda _: [KeenableSearch(client=KeenableClient())],
        ),
        durable_steps=DurableSteps(
            requests=('keenable.search', 'keenable.fetch'),
            dbos=('capability__keenable_search.web_search', 'capability__keenable_search.get_page'),
            temporal=('toolset__keenable_search__call_tool',) * 2,
            prefect=('Call Tool: web_search', 'Call Tool: get_page'),
            aws_lambda=(
                'function_toolset__keenable_search.call_tool:web_search',
                'function_toolset__keenable_search.call_tool:get_page',
            ),
            absurd=(
                'function_toolset__keenable_search.call_tool:web_search',
                'function_toolset__keenable_search.call_tool:get_page',
            ),
            pgtask=(
                'function_toolset__keenable_search.call_tool:web_search',
                'function_toolset__keenable_search.call_tool:get_page',
            ),
            azure_durable_task=(
                'function_toolset__keenable_search.call_tool',
                'function_toolset__keenable_search.call_tool',
            ),
        ),
    ),
    'Slack': CapabilityCase(
        Narrows(
            'one Slack connection per id; two that differ need their own ids and tool prefixes',
            lambda cls: (cls(auth='first-key'), cls(auth='second-key')),
        ),
        build=_hosted(Slack),
        calls=_hosted_calls(Slack, 'search'),
        durable_steps=_mcp_steps('slack'),
    ),
}
"""Every Pydantic AI Harness capability, public or not, keyed by class name."""


@cache
def _hosted_mcp_capabilities() -> frozenset[str]:
    """The capabilities whose module connects through `hosted_toolset`, found by reading the source.

    Reads each module's file from the package root rather than importing it, so a module whose optional
    dependency group isn't installed is still read.
    """
    spec = importlib.util.find_spec('pydantic_ai_harness')
    assert spec is not None and spec.submodule_search_locations is not None
    root = Path(next(iter(spec.submodule_search_locations)))
    found: set[str] = set()
    for name, ref in discover_capabilities(HARNESS_CAPABILITY_PACKAGES).items():
        path = root.joinpath(*ref.module.split('.')[1:])
        source = (path / '__init__.py' if path.is_dir() else path.with_suffix('.py')).read_text(encoding='utf-8')
        # Only a module that mentions it is parsed, to keep collection cheap.
        if 'hosted_toolset' in source and any(
            isinstance(node, ast.Name) and node.id == 'hosted_toolset' for node in ast.walk(ast.parse(source))
        ):
            found.add(name)
    return frozenset(found)


HOSTED_MCP_CONNECTION = Contract('hosted_mcp_connection', applies=lambda name, _: name in _hosted_mcp_capabilities())
"""A hosted MCP integration connects through either `client` or `auth`, and names the connection by its own id.

`client` owns the connection, so passing `auth` with it raises, and `auth=''`, documented as unset, doesn't. It
applies to every capability whose module calls `hosted_toolset`, so a new integration is covered without a case
saying so.
"""

CONTRACTS = (HOSTED_MCP_CONNECTION,)
"""The contracts only Pydantic AI Harness capabilities are subject to."""
