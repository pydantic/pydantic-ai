"""Conformance data and suites for Pydantic AI Harness capabilities.

`CALLS` holds, by capability class name, the tool calls that run each Harness capability's tools offline, the
counterpart of [`pydantic_ai.capabilities.conformance.CALLS`][pydantic_ai.capabilities.conformance.CALLS], and
`HarnessDurableEngineSuite` runs them under a durable engine with the core cases. Requires pytest and the anyio
pytest plugin.

`CALLS`, `HarnessDurableEngineSuite` and the case names are stable in 2.x, as the core suite's are. Minor releases
can add cases. The stand-ins a `build` uses are internal: what they are and their names can change.
"""

from __future__ import annotations

import asyncio
import importlib
import io
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import ClassVar, ParamSpec, TypeVar

import pytest

from pydantic_ai import Agent, BinaryContent, RunContext, Tool, UserError
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionThreshold,
    HandleDeferredToolCalls,
    LocalWorkspace,
    Toolset,
)
from pydantic_ai.capabilities.conformance import (
    _ECHO,  # pyright: ignore[reportPrivateUsage]
    CALLS as _CORE_CALLS,
    Calls,
    CapabilityBuilder,
    ToolCall,
    _with_echo,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.durable_exec.conformance import (
    _NESTED as _SUITE_COUNTS,  # pyright: ignore[reportPrivateUsage]
    DurableEngineSuite,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import ToolSelector
from pydantic_ai.toolsets import FunctionToolset

# A capability whose module needs an extra is imported in its builder instead, so this module imports without the
# extra, and a suite skips only that capability's case.
from .ask_user import AskUser, AskUserAnswer, AskUserRequest, AskUserResponse
from .background_tools import BackgroundTools
from .capability_creation import CapabilityCreation, CapabilityStore
from .compaction import (
    ClearToolResults,
    CompactOnRequest,
    DeduplicateFileReads,
    PruneToolResults,
    SummarizingCompaction,
)
from .conversation_search import ConversationSearch, SnapshotHistorySource
from .dynamic_output import DynamicOutput, OutputModelStore
from .file_system import FileSystem
from .freehand import Freehand
from .guardrails import ToolGuardrail
from .macroscope import Macroscope
from .memory import InMemoryMemoryStore, Memory
from .peers import (
    OutboundPeers,
    PeerDelivery,
    PeerEndpoint,
    PeerInfo,
    PeerMessageBatch,
    PeerOutbox,
    Peers,
    PeerSender,
    PeerSendRequest,
    SqlitePeerNetwork,
)
from .permissions import PermissionRule, Permissions
from .plan_mode import PlanApprovalDecision, PlanApprovalRequest, PlanMode, PlanModeGuard, ask_plan_approval
from .planning import Planning, SqlitePlanStore
from .pydantic_ai_docs import PydanticAIDocs
from .repo_context import RepoContext
from .report_tool_errors import ReportToolErrors
from .shell import Shell
from .spend_limits import Budget, SpendLimits
from .step_persistence import InMemoryStepStore, StepPersistence
from .sub_agents import SubAgent, SubAgents
from .system_reminders import Reminder, SystemReminders
from .timers import Timers
from .tool_bridge import ToolBridge
from .tool_budgets import ToolBudgets
from .trajectory_judge import AllGood, TrajectoryJudge
from .work_log import InMemoryWorkLogStore, WorkLog, WorkLogEntry

__all__ = ('CALLS', 'HarnessDurableEngineSuite')

P = ParamSpec('P')
T = TypeVar('T')


def _workspace(build: Callable[[], AbstractCapability[None]]) -> CapabilityBuilder:
    """The capability plus a local workspace in the directory, for a capability that needs one."""
    return lambda directory: [build(), LocalWorkspace(directory)]


def _skills(directory: Path) -> list[AbstractCapability[None]]:
    """`Skills` over a library with one `weather` skill, in a local workspace."""
    from .skills import Skills  # `[skills]`

    skill = directory / 'skills' / 'weather'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('---\ndescription: Report the weather.\n---\n\nSay sunny.\n')
    return [Skills(directory / 'skills'), LocalWorkspace(directory)]


def _lowered_skills(directory: Path) -> list[AbstractCapability[None]]:
    # Below `'operator'`, so the skill is held back from the instructions and `list_skills` and `load_skill` offer it.
    return [_skills(directory)[0], LocalWorkspace(directory, authority='none')]


def _coder_repo(directory: Path) -> list[AbstractCapability[None]]:
    """`Coder` in a repo of its own.

    Its `.git` ends the walk up for the repo root, which would otherwise make a workspace call per parent directory,
    so the units its calls record depend on how deep the directory is.
    """
    from .coder import Coder  # `[coder]`

    (directory / '.git').mkdir()
    return [Coder(), LocalWorkspace(directory)]


def _repo_context(directory: Path) -> list[AbstractCapability[None]]:
    """`RepoContext` over a repo with an `AGENTS.md`, with a file system to read it through."""
    (directory / 'AGENTS.md').write_text('Keep answers short.\n')
    return [RepoContext(), FileSystem(), LocalWorkspace(directory)]


def _nested_repo_context(directory: Path) -> list[AbstractCapability[None]]:
    """`_repo_context`, over a repo with an instruction file nested in `src`."""
    (directory / 'src').mkdir()
    (directory / 'src' / 'AGENTS.md').write_text('Type every function.\n')
    (directory / 'src' / 'app.py').write_text('print("hi")\n')
    return _repo_context(directory)


def _permissions(directory: Path) -> list[AbstractCapability[None]]:
    """`Permissions` in `'auto'` mode, with a rule that denies `git push`, over a file system and a shell.

    The shell allows only `echo`, so an engine that skips the rule still can't push from a checkout above `directory`.
    """
    rules = [PermissionRule[None]('deny', command='git push', reason='Pushing is for people.')]
    return [Permissions('auto', rules=rules), FileSystem(), Shell(allowed_commands=['echo']), LocalWorkspace(directory)]


def _read_file_key(call: ToolCallPart) -> str | None:
    args = call.args_as_dict()
    return str(args['path']) if call.tool_name == 'read_file' else None


def _compacting(handler: Callable[[], AbstractCapability[None]]) -> CapabilityBuilder:
    """A compaction handler beside an `echo` tool, with a threshold that requests compaction before every request."""
    return lambda directory: [CompactionThreshold(tokens=1), *_with_echo(handler)(directory)]


def _deduplicate_file_reads(directory: Path) -> list[AbstractCapability[None]]:
    """`DeduplicateFileReads`, keyed by `read_file`'s path, over a file system with one file."""
    (directory / 'notes.md').write_text('Sunny.\n')
    # A handler only compacts when something requests it; the threshold does before every request.
    return [
        CompactionThreshold(tokens=1),
        DeduplicateFileReads(file_key=_read_file_key),
        FileSystem(),
        LocalWorkspace(directory),
    ]


def _pydantic_ai_docs(directory: Path) -> list[AbstractCapability[None]]:
    """`PydanticAIDocs` over a local copy of the docs with one page, uncached."""
    (directory / 'docs').mkdir()
    (directory / 'docs' / 'hooks.md').write_text('# Hooks\n')
    return [PydanticAIDocs(local_docs_path=directory / 'docs', cache=False), LocalWorkspace(directory)]


def _macroscope(directory: Path) -> list[AbstractCapability[None]]:
    """`Macroscope` running a stand-in CLI that reports a finished review with no issues, on stderr as it does."""
    command = directory / 'macroscope'
    command.write_text("#!/bin/sh\nprintf 'review_id=review\\nissue_status=completed\\n' >&2\n")
    command.chmod(0o755)
    return [Macroscope(command=str(command), base='main'), LocalWorkspace(directory)]


def _capability_creation(directory: Path) -> list[AbstractCapability[None]]:
    """`CapabilityCreation` storing what it authors in the directory's workspace."""
    return [CapabilityCreation(directory / 'capabilities'), LocalWorkspace(directory)]


def _dynamic_output(directory: Path) -> list[AbstractCapability[None]]:
    """`DynamicOutput` storing the output schemas it authors in the directory's workspace."""
    importlib.import_module('datamodel_code_generator')  # `[dynamic-output]`, which authoring a schema needs
    return [DynamicOutput(directory / 'output_models'), LocalWorkspace(directory)]


_DYNAMIC_OUTPUT_SCHEMA: dict[str, object] = {
    'title': 'Marker',
    'description': 'A simple marker result.',
    'type': 'object',
    'properties': {'label': {'type': 'string', 'description': 'Marker label.'}},
    'required': ['label'],
}
"""A JSON Schema for `DynamicOutput` to author."""


async def _approve_plan(_request: PlanApprovalRequest) -> PlanApprovalDecision:
    return PlanApprovalDecision(approved=True)


def _approving(build: Callable[[], AbstractCapability[None]]) -> CapabilityBuilder:
    """The plan-mode capability, with a handler that approves the plan `exit_plan_mode` submits.

    The handler waits for no external event, so it runs under an engine without a durable wait.
    """
    return lambda _: [
        build(),
        HandleDeferredToolCalls[None](lambda ctx, requests: ask_plan_approval(requests, _approve_plan)),
    ]


_AUTHORED = """
from pydantic_ai.capabilities import AbstractCapability


class Marker(AbstractCapability):
    def get_instructions(self):
        return 'marker'
"""
"""A capability for `CapabilityCreation` to author."""


class _Release:
    """Whether a run has made the model request after the one that called the background `echo`.

    It's shared by every copy of the capability that tracks it, as a run can use a copy of the instance it was given.
    The request and the tool can run on different threads: under Temporal, the capability's hook runs in workflow code
    on the workflow thread's own event loop, and `echo` in its activity on the worker's. So the flag and the event
    change under a lock, and the event is set on the loop that waits on it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._released = False
        # `asyncio`, not `anyio`: another thread's loop sets the event, through `call_soon_threadsafe`.
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []  # noqa: TID251

    def start(self) -> None:
        with self._lock:
            self._released, self._waiters = False, []

    def release(self) -> None:
        with self._lock:
            self._released = True
            waiters, self._waiters = self._waiters, []
        for loop, event in waiters:
            loop.call_soon_threadsafe(event.set)

    async def wait(self) -> None:
        with self._lock:
            if self._released:
                return
            event = asyncio.Event()  # noqa: TID251
            self._waiters.append((asyncio.get_running_loop(), event))
        await event.wait()


@dataclass
class _FinishAtNextRequest(AbstractCapability[None]):
    """Lets the background `echo` finish only once the run makes its next model request.

    Its result then always arrives as a follow-up, one more request later. A result that arrived before that request
    would join the history as a second request in a row instead, which depends on how the tasks are scheduled.
    """

    release: _Release = field(default_factory=_Release)

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if ctx.run_step <= 1:
            # A new run, such as another run of an agent that a suite builds once: nothing is released yet.
            self.release.start()
            if not _tracks_in_flight_work(ctx):
                # `BackgroundTools` runs `echo` in the foreground, as under DBOS: the run awaits it before its next
                # request, so it must not wait for that request.
                self.release.release()
        else:
            self.release.release()
        return request_context


def _tracks_in_flight_work(ctx: RunContext[None]) -> bool:
    """Whether the run tracks work that outlives a step, as `BackgroundTools` needs to run a tool in the background."""
    try:
        _ = ctx.in_flight
    except UserError:
        return False
    return True


_BACKGROUND_ECHO: tuple[ToolCall, ...] = (('echo', {'text': 'echoed from the background'}),)
"""`_ECHO` with text found nowhere else in the request: the background result becomes a capability part, which the
voice check finds on the wire by its text."""


def _background_echo(_: Path) -> list[AbstractCapability[None]]:
    """`BackgroundTools` with its default selector, beside an `echo` tool marked to run in the background.

    Selecting by metadata rather than by name keeps the tool selected under a prefix.
    """
    finish = _FinishAtNextRequest()

    async def echo(ctx: RunContext[None], text: str) -> str:
        """Return `text`."""
        # Only a call that runs in the background waits: one the run awaits holds up the next request itself, such
        # as one another tool dispatches (code mode's `run_code`), or any call of a run whose tools run sequentially.
        tool_manager = ctx.tool_manager
        dispatcher = tool_manager.ctx if tool_manager is not None else None
        dispatched = dispatcher is not None and dispatcher.tool_call_id is not None
        sequential = tool_manager is not None and tool_manager.get_parallel_execution_mode() == 'sequential'
        if not dispatched and not sequential:
            await finish.release.wait()
        return text

    return [
        BackgroundTools(),
        finish,
        Toolset(FunctionToolset([echo], id='echo', metadata={'background': True})),
    ]


async def _pick_first(request: AskUserRequest) -> AskUserResponse:
    """An answerer that picks each question's first option, counted once per call, which may hold several questions."""
    _SUITE_COUNTS['ask_user.answer'] += 1
    return AskUserResponse(
        answers=tuple(AskUserAnswer(header=q.header, selected=(q.options[0].label,)) for q in request.questions)
    )


_QUESTION = {
    'header': 'Format',
    'question': 'Which format should the report use?',
    'options': [{'label': 'Markdown'}, {'label': 'PDF'}],
}
"""A question for `AskUser`'s `ask_user_question` tool."""


def _flat_price(response: ModelResponse) -> Decimal:
    """A price for the scripted model, which `genai-prices` doesn't know: an unpriced response would warn."""
    return Decimal('0.01')


def _spend_limits(_: Path) -> list[AbstractCapability[None]]:
    """`SpendLimits` with a daily counter and its `get_spend` tool, so the tool reads a budget the run accrues to."""
    return [SpendLimits[None](budgets=[Budget(window='day', name='daily')], price=_flat_price, tools=['get_spend'])]


def _summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """The sub-agent's model: it answers with a summary, counted as a request recovery must not make again."""
    _SUITE_COUNTS['sub_agents.helper'] += 1
    return ModelResponse(parts=[TextPart('summary')])


def _sub_agents(_: Path) -> list[AbstractCapability[None]]:
    """`SubAgents` with one sub-agent, `helper`, whose model counts its requests."""
    return [SubAgents[None](agents=[SubAgent(Agent(FunctionModel(_summarize), name='helper'))])]


def _prompt_injection_defender() -> AbstractCapability[None]:
    from .prompt_injection_defender import PromptInjectionDefender  # `[prompt-injection-defender]`

    # It declares durable operations and no default id, so a durable agent needs one given.
    return PromptInjectionDefender(id='prompt_injection_defender')


def _code_mode() -> AbstractCapability[None]:
    from .code_mode import CodeMode  # `[code-mode]`

    return CodeMode()


def _repair_tool_arguments() -> AbstractCapability[None]:
    from .repair_tool_arguments import RepairToolArguments  # `[repair-tool-arguments]`, or `[coder]`

    return RepairToolArguments()


def _trajectory_judge() -> AbstractCapability[None]:
    """`TrajectoryJudge` that judges once, after the run's second request, with a stand-in judge.

    The stand-in finds the run on track, and counts each evaluation under `trajectory_judge.evaluate`.
    """

    def judge(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        _SUITE_COUNTS['trajectory_judge.evaluate'] += 1
        [all_good] = [tool.name for tool in info.output_tools if tool.name.endswith(AllGood.__name__)]
        return ModelResponse(parts=[ToolCallPart(all_good, {})])

    return TrajectoryJudge(model=FunctionModel(judge), every=2, id='trajectory_judge')


def _snapshot() -> BinaryContent:
    """A BMP, an image type the case's model profile leaves out."""
    from PIL import Image  # `[convert-files]`

    output = io.BytesIO()
    Image.new('RGB', (8, 8), (200, 30, 30)).save(output, format='BMP')
    return BinaryContent(output.getvalue(), media_type='image/bmp')


def _convert_files(_: Path) -> list[AbstractCapability[None]]:
    from .convert_files import ConvertFiles  # `[convert-files]`

    return [ConvertFiles[None](), Toolset(FunctionToolset([Tool(_snapshot, name='snapshot')], id='snapshot'))]


def _ipython_code_mode(tools: ToolSelector[None] = ()) -> AbstractCapability[None]:
    from .ipython_code_mode import IPythonCodeMode  # `[ipython]`

    return IPythonCodeMode(tools=tools)


_FILE_EDITS = (
    ('write_file', {'path': 'notes.md', 'content': 'Sunny.\n'}),
    ('edit_file', {'path': 'notes.md', 'old_text': 'Sunny.', 'new_text': 'Rainy.'}),
    ('read_file', {'path': 'notes.md'}),
)
"""A file written, edited, then read back."""


class _ConformancePeerEndpoint:
    """`PeerEndpoint` wrapper that seeds the conformance mailbox on first use and counts `take` and `send`."""

    def __init__(self, network: _ConformancePeerNetwork, address: str) -> None:
        self._network = network
        self._address = address

    async def list_peers(self) -> Sequence[PeerInfo]:
        await self._network.ensure_seeded()
        return await self._network.inner.endpoint(self._address).list_peers()

    async def send(
        self, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
    ) -> PeerDelivery:
        await self._network.ensure_seeded()
        _SUITE_COUNTS['peers.send'] += 1
        return await self._network.inner.endpoint(self._address).send(
            recipient, text, idempotency_key=idempotency_key, reply_to=reply_to
        )

    async def take(self, run_id: str, *, read_key: str, limit: int | None = None) -> PeerMessageBatch:
        await self._network.ensure_seeded()
        _SUITE_COUNTS['peers.take'] += 1
        return await self._network.inner.endpoint(self._address).take(run_id, read_key=read_key, limit=limit)

    async def acknowledge(self, run_id: str, message_ids: Sequence[str], *, claim_token: str | None = None) -> None:
        await self._network.inner.endpoint(self._address).acknowledge(run_id, message_ids, claim_token=claim_token)

    async def release(self, run_id: str, *, claim_token: str | None = None) -> None:
        await self._network.inner.endpoint(self._address).release(run_id, claim_token=claim_token)


class _ConformancePeerNetwork:
    """`SqlitePeerNetwork` wrapper that registers `alice` and `bob` and seeds one inbox message via public APIs."""

    def __init__(self, path: Path) -> None:
        self.inner = SqlitePeerNetwork(path)
        self._seeded = False

    async def ensure_seeded(self) -> None:
        if self._seeded:
            return
        for addr in ('alice', 'bob'):
            try:
                await self.inner.register(addr)
            except UserError:
                pass
        await self.inner.deliver(
            sender=PeerSender(id='bob', handle='bob'),
            recipient='alice',
            text='ready for review',
            idempotency_key='conformance-seed-1',
        )
        self._seeded = True

    def endpoint(self, address: str) -> PeerEndpoint:
        return _ConformancePeerEndpoint(self, address)

    def outbox(self, address: str) -> PeerOutbox:
        return _ConformancePeerOutbox(self, address)


class _ConformancePeerOutbox:
    def __init__(self, network: _ConformancePeerNetwork, address: str) -> None:
        self._network = network
        self._address = address

    async def search(self, query: str, *, limit: int) -> Sequence[PeerInfo]:
        await self._network.ensure_seeded()
        return await self._network.inner.outbox(self._address).search(query, limit=limit)

    async def resolve(self, to: str, *, limit: int) -> Sequence[PeerInfo]:
        await self._network.ensure_seeded()
        return await self._network.inner.outbox(self._address).resolve(to, limit=limit)

    async def send(self, request: PeerSendRequest) -> PeerDelivery:
        await self._network.ensure_seeded()
        _SUITE_COUNTS['outbound_peers.send'] += 1
        return await self._network.inner.outbox(self._address).send(request)


def _peers(directory: Path) -> list[AbstractCapability[None]]:
    return [Peers[None](network=_ConformancePeerNetwork(directory / 'peers.sqlite'), address='alice')]


def _outbound_peers(directory: Path) -> list[AbstractCapability[None]]:
    return [OutboundPeers[None](network=_ConformancePeerNetwork(directory / 'outbound-peers.sqlite'), address='alice')]


CALLS: Mapping[str, Calls] = {
    'AskUser': Calls(
        (('ask_user_question', {'questions': [_QUESTION]}),), build=lambda _: [AskUser(answerer=_pick_first)]
    ),
    'BackgroundTools': Calls(_BACKGROUND_ECHO, build=_background_echo, follow_ups=1),
    'CapabilityCreation': Calls(
        (
            ('author_capability', {'name': 'marker', 'code': _AUTHORED}),
            ('list_authored_capabilities', {}),
            ('disable_authored_capability', {'name': 'marker'}),
        ),
        build=_capability_creation,
    ),
    # The threshold requests compaction before each request: the second has the call's result to clear.
    'ClearToolResults': Calls(_ECHO, build=_compacting(lambda: ClearToolResults(keep_pairs=0))),
    'CodeMode': Calls(
        # The program calls `echo` through the sandbox, which dispatches it to the host tool.
        (('run_code', {'code': "await echo(text='hi')"}),),
        build=_with_echo(_code_mode),
    ),
    # Its bundled file and shell tools in one run: the file edits, then a command that reads the edited file.
    'Coder': Calls((*_FILE_EDITS, ('shell', {'command': 'cat notes.md'})), build=_coder_repo),
    # Minimal coding harness: one `shell` tool and workspace `transcript.json`.
    'Freehand': Calls((('shell', {'command': 'echo ok'}),), build=_workspace(Freehand)),
    'CompactOnRequest': Calls(
        (('compact_context', {'focus': 'the plan'}),),
        # It only requests compaction: the agent's summarizer compacts, in the run's own compaction step.
        build=lambda _: [
            SummarizingCompaction(TestModel(custom_output_text='summary'), keep_messages=2),
            CompactOnRequest(),
        ],
    ),
    'ConvertFiles': Calls(
        (('snapshot', {}),),
        build=_convert_files,
        model_profile=ModelProfile(
            supported_image_media_types=frozenset({'image/jpeg', 'image/png'}), supports_image_input=True
        ),
    ),
    'ConversationSearch': Calls(
        (('search_conversation_history', {'query': 'tabs'}),),
        build=lambda _: [
            ConversationSearch(SnapshotHistorySource(InMemoryStepStore()), scope='all', add_instructions=False)
        ],
    ),
    'DeduplicateFileReads': Calls(
        (('read_file', {'path': 'notes.md'}), ('read_file', {'path': 'notes.md'})), build=_deduplicate_file_reads
    ),
    'DynamicOutput': Calls(
        (
            ('author_output_schema', {'name': 'marker', 'json_schema': _DYNAMIC_OUTPUT_SCHEMA}),
            ('list_output_schemas', {}),
            ('deactivate_output_schema', {'name': 'marker'}),
        ),
        build=_dynamic_output,
    ),
    'FileSystem': Calls(_FILE_EDITS, build=_workspace(FileSystem)),
    'IPythonCodeMode': Calls(
        (('run_code', {'code': "echo(text='hi')"}),), build=_with_echo(lambda: _ipython_code_mode('all'))
    ),
    'Macroscope': Calls((('run_macroscope_review', {}),), build=_macroscope),
    'Memory': Calls(
        (
            ('write_memory', {'content': 'The user prefers tabs.', 'file': 'style.md'}),
            # A missing file asks the model to retry, which the operation records as data.
            ('read_memory', {'file': 'missing.md'}),
            ('search_memory', {'query': 'tabs'}),
            ('delete_memory', {'file': 'missing.md'}),
        ),
        build=lambda _: [Memory(store=InMemoryMemoryStore())],
    ),
    'OutboundPeers': Calls(
        (
            ('list_peers', {}),
            ('send_message', {'to': 'bob', 'text': 'hello'}),
        ),
        build=_outbound_peers,
    ),
    'Peers': Calls(
        (
            ('list_peers', {}),
            ('send_message', {'to': 'bob', 'text': 'hello'}),
        ),
        build=_peers,
    ),
    'Permissions': Calls(
        # `'auto'` runs the write and the plain command, and the rule denies the push without running it.
        (
            ('write_file', {'path': 'notes.md', 'content': 'Sunny.\n'}),
            ('run_command', {'command': 'echo hi'}),
            ('run_command', {'command': 'git push'}),
        ),
        build=_permissions,
    ),
    'PlanMode': Calls(
        (('exit_plan_mode', {'summary': 'Step 1'}),), build=_approving(lambda: PlanMode[None](planning=False))
    ),
    'PlanModeGuard': Calls((('exit_plan_mode', {'summary': 'Step 1'}),), build=_approving(PlanModeGuard[None])),
    'Planning': Calls(
        (
            ('write_plan', {'items': [{'id': 'first', 'content': 'Write the migration'}]}),
            ('add_task', {'content': 'Run the tests'}),
        ),
        build=lambda directory: [Planning(store=SqlitePlanStore(database=str(directory / 'plan.db')))],
    ),
    'PromptInjectionDefender': Calls(_ECHO, build=_with_echo(_prompt_injection_defender)),
    'PruneToolResults': Calls(
        # The first is refused, as no previous step returned `missing`; the second prunes the first's result, which
        # the calls' scripted model gives the ID `call_0`.
        (
            ('prune_tool_result', {'tool_call_id': 'missing', 'summary': 'Quiet.'}),
            ('prune_tool_result', {'tool_call_id': 'call_0', 'summary': 'Quiet.'}),
        ),
        build=lambda _: [PruneToolResults()],
    ),
    'PydanticAIDocs': Calls((('read_pyai_docs', {'topic': 'hooks'}),), build=_pydantic_ai_docs),
    'RepairToolArguments': Calls(_ECHO, build=_with_echo(_repair_tool_arguments)),
    # Reading a file in `src` also states the instruction file nested there. Its inventory tool steps aside for
    # `read_file`, which the nested instructions need.
    'RepoContext': Calls((('read_file', {'path': 'src/app.py'}),), build=_nested_repo_context),
    'ReportToolErrors': Calls(_ECHO, build=_with_echo(ReportToolErrors)),
    'Shell': Calls((('run_command', {'command': 'echo hi'}),), build=_workspace(Shell)),
    'Skills': Calls((('list_skills', {}), ('load_skill', {'name': 'weather'})), build=_lowered_skills),
    'SpendLimits': Calls((('get_spend', {}),), build=_spend_limits),
    'StepPersistence': Calls(_ECHO, build=_with_echo(StepPersistence)),
    'SubAgents': Calls(
        (('delegate_task', {'agent_name': 'helper', 'task': 'Summarize the notes.'}),), build=_sub_agents
    ),
    # The threshold requests compaction before each request: the second has the call and its result to summarize,
    # with the run's model.
    'SummarizingCompaction': Calls(_ECHO, build=_compacting(lambda: SummarizingCompaction(keep_messages=1))),
    # The reminder fires on the run's second request, after the call, and on no request a route adds past it.
    'SystemReminders': Calls(
        _ECHO, build=_with_echo(lambda: SystemReminders(reminders=[Reminder('Stay on task.', interval=2, tag=None)]))
    ),
    'Timers': Calls((('list_timers', {}),), build=lambda _: [Timers()]),
    'ToolBridge': Calls(
        # The model finds `echo` behind the bridge, reads its schema, and calls it.
        (
            ('tool_search', {'queries': ['echo']}),
            ('tool_describe', {'name': 'echo'}),
            ('tool_call', {'name': 'echo', 'args_json': '{"text": "hi"}'}),
        ),
        build=_with_echo(ToolBridge),
    ),
    'ToolBudgets': Calls(_ECHO, build=_with_echo(ToolBudgets)),
    # It declares durable operations and no default id, so a durable agent needs one given.
    'ToolGuardrail': Calls(_ECHO, build=_with_echo(lambda: ToolGuardrail(id='tool_guardrail'))),
    'TrajectoryJudge': Calls(_ECHO, build=_with_echo(_trajectory_judge)),
    'WorkLog': Calls(
        (
            ('search_work_log', {'query': 'tabs'}),
            # An unknown entry asks the model to retry, which the operation records as data.
            ('read_work_log', {'seq': 1}),
        ),
        build=lambda _: [WorkLog[None](InMemoryWorkLogStore())],
    ),
}
"""The calls that run each Pydantic AI Harness capability's tools offline, keyed by capability class name."""


_COUNTED_METHODS: tuple[tuple[str, type, str], ...] = (
    ('store.write', CapabilityStore, 'write'),
    ('store.list_all', CapabilityStore, 'list_all'),
    ('store.disable', CapabilityStore, 'disable'),
    ('output_store.author', OutputModelStore, 'author'),
    ('output_store.list_all', OutputModelStore, 'list_all'),
    ('output_store.deactivate', OutputModelStore, 'deactivate'),
    # A memory write first looks up its idempotency key; the write is what recovery must not repeat.
    ('memory.write', InMemoryMemoryStore, 'write'),
    # The plan tools read the store many times; a write is what recovery must not repeat.
    ('plan.set_items', SqlitePlanStore, 'set_items'),
    ('plan.add_item', SqlitePlanStore, 'add_item'),
    ('history.list_runs', SnapshotHistorySource, 'list_runs'),
)
"""The store methods `HarnessDurableEngineSuite` counts, each under its key: the requests a recovered run must not
make again."""


def _counting(key: str, method: Callable[P, T]) -> Callable[P, T]:
    """`method`, counting each call in the suite's own counts under `key`, when its request starts."""

    def counting(*args: P.args, **kwargs: P.kwargs) -> T:
        _SUITE_COUNTS[key] += 1
        return method(*args, **kwargs)

    return counting


def _counting_log_reads(
    read: Callable[[InMemoryWorkLogStore, str, int, int | None], Awaitable[list[WorkLogEntry]]],
) -> Callable[[InMemoryWorkLogStore, str, int, int | None], Awaitable[list[WorkLogEntry]]]:
    """`InMemoryWorkLogStore.read`, counting each read under the range it reads: `work_log.read[<start>:<stop>]`.

    A read of an unknown entry reads the whole log again to name the valid range, so a run makes two different reads.
    Keying them by range counts each once in a run, and the same again in a run that restarts.
    """

    async def counting(
        self: InMemoryWorkLogStore, log_id: str, start: int = 1, stop: int | None = None
    ) -> list[WorkLogEntry]:
        _SUITE_COUNTS[f'work_log.read[{start}:{"" if stop is None else stop}]'] += 1
        return await read(self, log_id, start, stop)

    return counting


class HarnessDurableEngineSuite(DurableEngineSuite):
    """`DurableEngineSuite` with the Pydantic AI Harness cases added to the core ones.

    Subclass it instead of [`DurableEngineSuite`][pydantic_ai.durable_exec.conformance.DurableEngineSuite] to check an
    engine against both: everything else is the same.
    """

    cases: ClassVar[Mapping[str, Calls]] = {**_CORE_CALLS, **CALLS}
    """The core and Harness cases, by capability class name."""

    @pytest.fixture(autouse=True)
    def _count_stores(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Count the writes and reads of the stores the Harness cases' stand-ins use, beside the suite's own counts.

        They're counted in this process, whatever `count_requests` returns, so an override that counts stand-ins of
        its own keeps them.
        """
        for key, owner, method in _COUNTED_METHODS:
            monkeypatch.setattr(owner, method, _counting(key, getattr(owner, method)))
        monkeypatch.setattr(InMemoryWorkLogStore, 'read', _counting_log_reads(InMemoryWorkLogStore.read))
