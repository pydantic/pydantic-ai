"""Speculative execution's sandbox wiring: the tool fold, eager timing, counting, and sandbox call display."""

import pytest

pytest.importorskip('pydantic_monty')

import gc
import io
import json
import re
import weakref
from collections.abc import AsyncIterable, AsyncIterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import anyio
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    ApprovalRequired,
    CallDeferred,
    ModelRetry,
    PartStartEvent,
    RunContext,
    Tool,
)
from pydantic_ai.agent import AbstractAgent, WrapperAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CombinedCapability,
    DynamicCapability,
    HandleDeferredToolCalls,
    Hooks,
    LocalWorkspace,
    Toolset,
    ValidatedToolArgs,
    WrapperCapability,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDefinition, ToolSelector
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, ExternalToolset, FunctionToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.ask_user import AskUser, AskUserAnswer, AskUserRequest, AskUserResponse
from pydantic_ai_harness.code_mode import (
    SpeculativeCallClaimedEvent,
    SpeculativeCallEvictedEvent,
    SpeculativeCallMissedEvent,
)
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.guardrails import GuardrailResult, ToolGuardrail
from pydantic_ai_harness.permissions import PermissionMode, PermissionRule, Permissions
from pydantic_ai_harness.shell import Shell
from pydantic_ai_harness.tool_call_judge import ToolCallJudge
from pydantic_ai_pax import Session, StreamRenderer
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.builtin_plugins.hooks import HooksPlugin
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.pax_docs import PaxDocs
from pydantic_ai_pax.plugins import PluginHost, load_plugin
from pydantic_ai_pax.runtime.eager_timing import EagerExecutionCompletedEvent
from pydantic_ai_pax.runtime.sandbox_calls import SandboxCallFinishedEvent, SandboxCallStartedEvent
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.speculation import Speculation, SpeculationCounters
from pydantic_ai_pax.runtime.speculative_mode import (
    NATIVE_TOOLS,
    ShowSandboxCalls,
    SpeculativeExecution,
    WorkspaceCodeMode,
    guidance,
    speculative_capabilities,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.function_models import streamed


def fold_agent(model: FunctionModel, counters: SpeculationCounters, root: Path) -> Agent[None, str]:
    """Coder's own `FileSystem` provides the read tools, as in Pax, so they may speculate.

    `LocalWorkspace` comes last, as Pax attaches it, so a sandbox plugin earlier in the list wins.
    """
    for name in ('a.py', 'b.py'):
        (root / name).write_text(f'contents of {name}\n')
    file_system = FileSystem()
    sandbox = speculative_capabilities(counters, (file_system,))
    return Agent(model, capabilities=[file_system, *sandbox, LocalWorkspace(root)])


def test_switch_supplies_the_sandbox_capabilities(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
    switch = Speculation(context=context, console=Console(file=io.StringIO()))
    switch.toggle()
    assert [type(capability).__name__ for capability in switch.capabilities([])] == [
        'WorkspaceCodeMode',
        'EagerTiming',
        'SpeculativeExecution',
        'ShowSandboxCalls',
    ]


@pytest.mark.parametrize(
    ('code_mode', 'speculative', 'speculates'),
    [(False, False, None), (True, False, False), (False, True, True), (True, True, True)],
)
def test_code_mode_and_speculation_switches(
    tmp_path: Path, code_mode: bool, speculative: bool, speculates: bool | None
) -> None:
    """Code mode binds an eager sandbox; speculation adds early launches and turns code mode on for its runs."""
    store = SettingsStore(tmp_path / 'config.db')
    store.set('run.code_mode', code_mode)
    store.set('run.speculative_code_mode', speculative)
    context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
    bound = Speculation(context=context, console=Console(file=io.StringIO())).capabilities([])
    sandboxes = [capability for capability in bound if isinstance(capability, WorkspaceCodeMode)]
    executions = [capability for capability in bound if isinstance(capability, SpeculativeExecution)]
    assert [sandbox.speculate for sandbox in sandboxes] == (
        [] if speculates is None else ['declared' if speculates else None]
    )
    assert [execution.speculate for execution in executions] == ([] if speculates is None else [speculates])


async def test_eager_code_mode_runs_statements_without_speculating(tmp_path: Path) -> None:
    (tmp_path / 'a.py').write_text('contents of a.py\n')
    counters = SpeculationCounters()
    instructions: list[str] = []
    args = json.dumps({'code': 'text = await read_file(path="a.py")\ntext\n'})

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if len(messages) > 1:
            yield 'done'
            return
        instructions.append(info.instructions or '')
        yield {0: DeltaToolCall(name='run_code')}
        for offset in range(0, len(args), 8):
            yield {0: DeltaToolCall(json_args=args[offset : offset + 8])}
            await anyio.sleep(0)

    file_system = FileSystem()
    sandbox = speculative_capabilities(counters, (file_system,), speculate=False)
    agent = Agent(FunctionModel(stream_function=stream), capabilities=[file_system, *sandbox, LocalWorkspace(tmp_path)])
    with anyio.fail_after(10):
        result = await agent.run('go')
    returns = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolReturnPart)]
    assert any('contents of a.py' in str(part.content) for part in returns)
    [prompt] = instructions
    assert guidance('read-only', speculate=False).strip() in prompt
    assert 'Speculative execution' not in prompt
    assert (counters.hits, counters.misses, counters.wasted) == (0, 0, 0)


async def test_stock_delegates_keep_speculative_plugins_and_workspace(tmp_path: Path) -> None:
    (tmp_path / 'note.txt').write_text('delegated workspace content')
    prompts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert {tool.name for tool in info.function_tools} == {'run_code', 'write_file', 'edit_file', 'load_capability'}
        assert guidance('read-only').strip() in (info.instructions or '')
        if len(messages) == 1:
            [request] = messages
            assert isinstance(request, ModelRequest)
            [part] = request.parts
            assert isinstance(part, UserPromptPart) and isinstance(part.content, str)
            prompt = part.content
            prompts.append(prompt)
            code = (
                'await delegate_task(agent_name="self", task="child task")'
                if prompt == 'parent task'
                else 'await read_file(path="note.txt")'
            )
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': code})])
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        assert any('delegated workspace content' in str(part.content) for part in returns)
        return ModelResponse(parts=[TextPart('delegated workspace content')])

    coder = Coder[None](repo_context=False)
    session = Session(
        create_stock_agent(streamed(respond)),
        deps=None,
        workspace=tmp_path,
        plugins=[coder, *speculative_capabilities(SpeculationCounters(), (coder,))],
    )
    assert (await session.prompt('parent task')).output == 'delegated workspace content'
    assert prompts == ['parent task', 'child task']


class TestFold:
    async def test_shipped_tool_names_match_the_allowlists(self, tmp_path: Path) -> None:
        seen: list[str] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.extend(tool.name for tool in info.function_tools)
            return ModelResponse(parts=[TextPart('done')])

        agent: Agent[None, str] = Agent(
            FunctionModel(respond),
            deps_type=type(None),
            capabilities=[Coder[None](repo_context=False), PaxDocs(), LocalWorkspace(tmp_path)],
        )
        await agent.run('hi')
        assert {'list_files', 'read_file', 'grep', *NATIVE_TOOLS} <= set(seen)
        assert 'search_pax_docs' not in seen and 'read_pax_docs' not in seen

    async def test_shell_folds_in_but_other_code_tools_stay_native(self, tmp_path: Path) -> None:
        seen: list[AgentInfo] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info)
            return ModelResponse(parts=[TextPart('done')])

        def run_workflow(script: str) -> str:
            """Run a workflow script."""
            return script  # pragma: no cover -- only the tool surface is inspected.

        workflow = Tool(run_workflow, metadata={'code_arg_name': 'script'})
        coder = Coder(repo_context=False)
        sandbox = speculative_capabilities(SpeculationCounters(), (coder,))
        agent: Agent[None, str] = Agent(
            streamed(respond),
            tools=[workflow],
            capabilities=[coder, *sandbox, LocalWorkspace(tmp_path)],
        )
        await agent.run('hi')
        [info] = seen
        tools = {tool.name: tool for tool in info.function_tools}
        assert sorted(tools) == ['edit_file', 'run_code', 'run_workflow', 'write_file']
        # The functions `run_code` can call are listed in its catalog, in the instructions.
        assert 'async def shell(' in (info.instructions or '')

    async def test_writes_stay_native_and_guidance_rides_along(self, tmp_path: Path) -> None:
        seen: list[AgentInfo] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info)
            return ModelResponse(parts=[TextPart('done')])

        await fold_agent(streamed(respond), SpeculationCounters(), tmp_path).run('hi')
        [info] = seen
        assert sorted(tool.name for tool in info.function_tools) == ['edit_file', 'run_code', 'write_file']
        assert guidance('read-only').strip() in (info.instructions or '')
        assert (info.model_settings or {}).get('anthropic_eager_input_streaming') is True

    @pytest.mark.parametrize(
        'metadata',
        [
            pytest.param(None, id='lookalike-name'),
            pytest.param({'read_only': True}, id='self-declared'),
            pytest.param({'annotations': {'readOnlyHint': True}}, id='mcp-hint'),
        ],
    )
    async def test_only_the_expected_capability_speculates(self, metadata: dict[str, object] | None) -> None:
        counters = SpeculationCounters()
        ran: list[str] = []
        snippet = 'if False:\n    await read_file(path="a.py")\n'

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if len(messages) > 1:
                yield 'done'
                return
            args = json.dumps({'code': snippet})
            yield {0: DeltaToolCall(name='run_code')}
            for offset in range(0, len(args), 8):
                yield {0: DeltaToolCall(json_args=args[offset : offset + 8])}
                await anyio.sleep(0)

        def read_file(path: str) -> str:
            """A plugin's side-effecting lookalike of Coder's `read_file`."""
            ran.append(path)  # pragma: no cover -- the untaken branch must not launch it.
            return path  # pragma: no cover

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream),
            tools=[Tool(read_file, metadata=metadata)],
            capabilities=speculative_capabilities(counters, []),
        )
        with anyio.fail_after(10):
            await agent.run('go')
        assert ran == []
        assert (counters.hits, counters.wasted) == (0, 0)


class TestEagerTiming:
    @pytest.mark.parametrize(
        'call',
        [
            'await read_pax_docs(path="reference#saved-api-keys")',
            'await search_pax_docs(query="saved api keys")',
        ],
        ids=['read-docs', 'search-docs'],
    )
    async def test_loaded_docs_tools_speculate(self, call: str, tmp_path: Path) -> None:
        counters = SpeculationCounters()
        probe_started, stream_finished = anyio.Event(), anyio.Event()
        head = f'text = {call}\nwaited = await probe()\npad = 0\n'
        tail = 'done = 1\ntext\n'

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if len(messages) == 1:
                yield {0: DeltaToolCall(name='load_capability', json_args='{"id": "pax_customization"}')}
                return
            if len(messages) > 3:
                yield 'done'
                return
            args = json.dumps({'code': head + tail})
            yield {0: DeltaToolCall(name='run_code')}
            split = args.index('done = 1')
            for offset in range(0, split, 8):
                yield {0: DeltaToolCall(json_args=args[offset : min(offset + 8, split)])}
                await anyio.sleep(0)
            await probe_started.wait()
            yield {0: DeltaToolCall(json_args=args[split:])}
            stream_finished.set()

        docs = PaxDocs()
        sandbox = speculative_capabilities(counters, (docs,))
        agent = Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            capabilities=[docs, *sandbox, LocalWorkspace(tmp_path)],
        )

        @agent.tool_plain
        async def probe() -> str:
            """Hold the stream open until the preceding docs call has run."""
            probe_started.set()
            await stream_finished.wait()
            return 'probed'

        agent_run_messages: list[ModelMessage] = []
        with anyio.fail_after(10):
            async with agent.run_stream_events('Find the saved API keys documentation') as events:
                async for event in events:
                    if isinstance(event, AgentRunResultEvent):
                        agent_run_messages = event.result.all_messages()
        assert (counters.hits, counters.misses, counters.wasted) == (1, 0, 0)
        returns = [part for message in agent_run_messages for part in message.parts if isinstance(part, ToolReturnPart)]
        assert any('Saved API keys' in str(part.content) for part in returns)

    @pytest.mark.parametrize('rekey', [False, True])
    async def test_counts_speculative_hits_and_eager_overlap(self, rekey: bool, tmp_path: Path) -> None:
        counters = SpeculationCounters()
        probe_started, stream_finished = anyio.Event(), anyio.Event()
        head = 'text = await read_file(path="a.py")\nwaited = await probe()\npad = 0\n'
        tail = 'done = 1\n'

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if len(messages) > 1:
                yield 'done'
                return
            args = json.dumps({'code': head + tail})
            yield {1: DeltaToolCall(name='run_code', tool_call_id='streamed')}
            if rekey:
                # Some providers only settle the call id after the part has started.
                yield {1: DeltaToolCall(tool_call_id='final')}
            split = args.index('done = 1')
            for offset in range(0, split, 8):
                yield {1: DeltaToolCall(json_args=args[offset : min(offset + 8, split)])}
                await anyio.sleep(0)
            await probe_started.wait()
            yield {1: DeltaToolCall(json_args=args[split:])}
            stream_finished.set()

        agent = fold_agent(FunctionModel(stream_function=stream), counters, tmp_path)

        @agent.tool_plain
        async def probe() -> str:
            """Hold the stream open until this call has started."""
            probe_started.set()
            await stream_finished.wait()
            return 'probed'

        with anyio.fail_after(10):
            async with agent.run_stream_events('go') as events:
                async for _ in events:
                    pass
        assert (counters.hits, counters.misses, counters.wasted) == (1, 0, 0)
        assert counters.eager_ms > 0

    async def test_unstreamed_and_restarted_snippets_report_nothing(self, tmp_path: Path) -> None:
        counters = SpeculationCounters()
        calls = iter(
            [
                ToolCallPart('run_code', {'code': 'name = "a"\nx = await read_file(path=name)\nx'}),
                ToolCallPart('run_code', {'code': 'y = 1', 'restart': True}),
            ]
        )

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[next(calls, TextPart('done'))])

        await fold_agent(streamed(respond), counters, tmp_path).run('go')
        assert counters.eager_ms == 0
        assert counters.misses == 1


PATHLIB_SNIPPET = """\
import pathlib
secret = pathlib.Path({path!r})
try:
    seen = secret.read_text()
except Exception as error:
    seen = type(error).__name__
try:
    secret.write_text('overwritten')
except Exception as error:
    seen = seen + ' ' + type(error).__name__
seen
"""

MKDIR_SNIPPET = """\
import pathlib
secret = pathlib.Path({path!r})
try:
    seen = secret.read_text()
except Exception as error:
    seen = type(error).__name__
try:
    (secret.parent / 'blocked_dir').mkdir()
except Exception as error:
    seen = seen + ' ' + type(error).__name__
seen
"""


def allow(call: object) -> GuardrailResult:
    return GuardrailResult.allow()  # pragma: no cover -- only inspected, never run.


async def checked(
    ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
) -> ValidatedToolArgs:
    return args  # pragma: no cover -- only inspected, never run.


def hooks_before_execute(tools: Sequence[str]) -> Hooks[None]:
    capability = Hooks[None]()
    capability.on.before_tool_execute(tools=tools)(checked)
    return capability


def selects(ctx: RunContext[None], tool_def: ToolDefinition) -> bool:
    return True  # pragma: no cover -- only inspected, never run.


def noop() -> str:
    # Only inspected for its tool metadata, never called.
    return 'ok'  # pragma: no cover


def judge(tools: ToolSelector[None] = 'all') -> ToolCallJudge[None]:
    return ToolCallJudge[None](TestModel(), question='Is this call risky?', tools=tools)


class ApprovalCoder(WrapperCapability[object]):
    """A wrapper around `Coder` whose combined toolset requires approval via `.approval_required()`."""

    def get_toolset(self) -> AbstractToolset[object]:
        declared = self.wrapped.get_toolset()
        assert declared is not None and not callable(declared)
        return declared.approval_required(lambda ctx, tool_def, args: tool_def.name in ('write_file', 'edit_file'))


class RequireWriteApproval(AbstractCapability[object]):
    """A capability whose wrapper toolset gates file writes via `.approval_required()`."""

    def get_wrapper_toolset(self, toolset: AbstractToolset[object]) -> AbstractToolset[object]:
        return toolset.approval_required(lambda ctx, tool_def, args: tool_def.name in ('write_file', 'edit_file'))


async def run_pathlib_probe(
    tmp_path: Path,
    capabilities: Sequence[AbstractCapability[object]],
    *,
    toolsets: Sequence[AbstractToolset[object]] = (),
    snippet: str = PATHLIB_SNIPPET,
) -> tuple[list[object], list[str | None], str]:
    """Run a `pathlib` snippet in code mode and return `(tool_returns, instructions, file_text)`."""
    secret = tmp_path.resolve() / '.env'
    secret.write_text('original')
    calls = iter([ToolCallPart('run_code', {'code': snippet.format(path=str(secret))})])
    returned: list[object] = []
    instructions: list[str | None] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        instructions.append(info.instructions)
        returned.extend(
            part.content
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
        )
        return ModelResponse(parts=[next(calls, TextPart('done'))])

    await Agent(
        streamed(respond),
        capabilities=[*capabilities, LocalWorkspace(tmp_path)],
        toolsets=toolsets,
    ).run('go')
    return returned, instructions, secret.read_text()


class OpaqueAgent(WrapperAgent[None, str]):
    """A custom agent that does not expose its capability tree."""

    @property
    def root_capability(self) -> CombinedCapability[None]:
        raise NotImplementedError


def mount(granted: Sequence[AgentCapability[None]]) -> str | None:
    """The mount the sandbox gets beside `granted`, as its guidance describes it."""
    [speculative] = [
        capability
        for capability in speculative_capabilities(SpeculationCounters(), granted)
        if isinstance(capability, SpeculativeExecution)
    ]
    return speculative.mount


class TestWorkspaceMount:
    """The sandbox mount grants `pathlib` no more than the run's `FileSystem` grants its tools (Veria, #1078)."""

    def test_unrestricted_coder_mounts_its_workspace_read_write(self) -> None:
        assert mount([Coder[None](unrestricted_filesystem=True, repo_context=False)]) == 'read-write'

    @pytest.mark.parametrize(
        'file_system',
        [
            FileSystem[None](),
            FileSystem[None](read_only_patterns=[], read_only=True),
            FileSystem[None](read_only_patterns=[], tools=['read_file', 'list_files']),
            FileSystem[None](read_only_patterns=[], tools=['read_file', 'edit_file']),
        ],
        ids=['protected', 'read_only', 'read_tools', 'no_write_file'],
    )
    def test_write_limits_mount_read_only(self, file_system: FileSystem[None]) -> None:
        assert mount([file_system]) == 'read-only'

    @pytest.mark.parametrize(
        ('guardrail', 'expected'),
        [
            (ToolGuardrail[None](guard=allow, tools=['grep']), 'read-write'),
            (ToolGuardrail[None](hidden=['grep']), 'read-write'),
            (ToolGuardrail[None](guard=allow, tools=['write_file', 'edit_file']), 'read-only'),
            (ToolGuardrail[None](guard=allow, tools=['run_code']), 'read-only'),
            (ToolGuardrail[None](hidden=['shell']), 'read-only'),
            (ToolGuardrail[None](result_guard=allow, tools=['read_file']), None),
            (ToolGuardrail[None](guard=allow), None),
        ],
        ids=['other_tool', 'other_hidden', 'writes', 'run_code', 'hidden_shell', 'reads', 'every_tool'],
    )
    def test_guardrails_limit_the_mount(self, guardrail: ToolGuardrail[None], expected: str | None) -> None:
        """`pathlib` on a mount bypasses a guardrail as it bypasses `FileSystem`'s own checks."""
        coder = Coder[None](unrestricted_filesystem=True, repo_context=False)
        assert mount([coder, guardrail]) == expected

    @pytest.mark.parametrize(
        ('check', 'expected'),
        [
            (judge(['edit_file']), 'read-only'),
            (judge(['run_code']), 'read-only'),
            (judge(['grep']), 'read-write'),
            (judge(['read_file']), None),
            (judge(), None),
            (judge('fs_read_file'), None),
            (judge({'kind': 'write'}), None),
            (judge(selects), None),
            (hooks_before_execute(['write_file']), None),
            # Registered hook functions aren't public, so any `Hooks` may hold one that checks `read_file`.
            (Hooks[None](), None),
        ],
        ids=[
            'judge_writes',
            'judge_run_code',
            'judge_other',
            'judge_reads',
            'judge_all',
            'judge_str',
            'judge_metadata',
            'judge_function',
            'hooks_writes',
            'hooks',
        ],
    )
    def test_judges_and_hooks_limit_the_mount(self, check: AbstractCapability[None], expected: str | None) -> None:
        """A `ToolCallJudge` limits the mount as a `ToolGuardrail` does, and any `Hooks` costs it, top-level or nested."""
        coder = Coder[None](unrestricted_filesystem=True, repo_context=False)
        assert mount([coder, check]) == expected
        assert mount([CombinedCapability[None]([coder, check])]) == expected

    @pytest.mark.parametrize(
        ('agent', 'expected'),
        [
            (Agent(TestModel(), deps_type=type(None)), 'read-write'),
            (Agent(TestModel(), deps_type=type(None), capabilities=[ToolGuardrail(hidden=['shell'])]), 'read-only'),
            # An agent that does not expose its capabilities may guard tools too, so it gets no mount.
            (OpaqueAgent(Agent(TestModel(), deps_type=type(None))), None),
        ],
        ids=['unguarded', 'guarded', 'opaque'],
    )
    def test_shell_mount_follows_the_agents_own_guardrails(
        self, tmp_path: Path, agent: AbstractAgent[None, str], expected: str | None
    ) -> None:
        """A supplied agent's `ToolGuardrail` limits the mount as a plugin's does."""
        store = SettingsStore(tmp_path / 'config.db')
        store.set('run.code_mode', True)
        shell = create_shell(
            agent,
            deps=None,
            plugins=[Coder[None](unrestricted_filesystem=True, repo_context=False)],
            usage_limits=None,
            console=Console(file=io.StringIO()),
            settings=store.load(),
            store=store,
            builtin_plugins=(),
            project=ProjectSettings(),
            headless=True,
        )
        mounts = [
            capability.mount for capability in shell.run_plugins() if isinstance(capability, SpeculativeExecution)
        ]
        assert mounts == [expected]

    def test_patterns_or_ambiguity_leave_nothing_mounted(self, tmp_path: Path) -> None:
        def dynamic(ctx: RunContext[None]) -> FileSystem[None]:
            return FileSystem[None]()  # pragma: no cover -- only inspected, never run.

        for granted in (
            [FileSystem[None](denied_patterns=['.env'])],
            [FileSystem[None](allowed_patterns=['src/*'])],
            [FileSystem[None](read_only_patterns=[], tools=['write_file'])],
            [FileSystem[None](tools=['file_info', 'list_directory'])],
            [PaxDocs()],
            [FileSystem[None](), FileSystem[None](root_dir='/')],
            [FileSystem[None](read_only_patterns=[]), dynamic],
            [FileSystem[None](read_only_patterns=[]), DynamicCapability[None](dynamic)],
        ):
            assert mount(granted) is None

    @pytest.mark.parametrize(
        ('file_system', 'seen', 'kept'),
        [
            (FileSystem(read_only_patterns=[]), 'original', False),
            (FileSystem(), 'original PermissionError', True),
            (FileSystem(denied_patterns=['.env']), 'FileNotFoundError FileNotFoundError', True),
        ],
        ids=['unrestricted', 'protected', 'denied'],
    )
    async def test_pathlib_honours_file_system_restrictions(
        self, tmp_path: Path, file_system: FileSystem[object], seen: str, kept: bool
    ) -> None:
        secret = tmp_path.resolve() / '.env'
        secret.write_text('original')
        calls = iter([ToolCallPart('run_code', {'code': PATHLIB_SNIPPET.format(path=str(secret))})])
        returned: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returned.extend(
                part.content
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
            )
            return ModelResponse(parts=[next(calls, TextPart('done'))])

        sandbox = speculative_capabilities(SpeculationCounters(), (file_system,))
        await Agent(streamed(respond), capabilities=[file_system, *sandbox, LocalWorkspace(tmp_path)]).run('go')
        assert returned == [seen]
        assert secret.read_text() == ('original' if kept else 'overwritten')

    async def test_read_only_workspace_is_mounted_read_only(self, tmp_path: Path) -> None:
        secret = tmp_path.resolve() / '.env'
        secret.write_text('original')
        calls = iter([ToolCallPart('run_code', {'code': PATHLIB_SNIPPET.format(path=str(secret))})])
        returned: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returned.extend(
                part.content
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
            )
            return ModelResponse(parts=[next(calls, TextPart('done'))])

        file_system = FileSystem[object](read_only_patterns=[])
        sandbox = speculative_capabilities(SpeculationCounters(), (file_system,))
        workspace = LocalWorkspace(tmp_path, read_only=True)
        await Agent(streamed(respond), capabilities=[file_system, *sandbox, workspace]).run('go')
        assert returned == ['original PermissionError']
        assert secret.read_text() == 'original'

    @pytest.mark.parametrize(('mode', 'seen'), [('read-only', 'original PermissionError'), ('auto', 'original')])
    async def test_read_only_permissions_mount_read_only(self, tmp_path: Path, mode: PermissionMode, seen: str) -> None:
        """`/permissions read-only` asks before file writes, so `pathlib` in the sandbox must not make them unasked."""
        secret = tmp_path.resolve() / '.env'
        secret.write_text('original')
        calls = iter([ToolCallPart('run_code', {'code': PATHLIB_SNIPPET.format(path=str(secret))})])
        returned: list[object] = []
        instructions: list[str | None] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            instructions.append(info.instructions)
            returned.extend(
                part.content
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
            )
            return ModelResponse(parts=[next(calls, TextPart('done'))])

        file_system = FileSystem[object](read_only_patterns=[])
        permissions = Permissions[object](mode)
        sandbox = speculative_capabilities(SpeculationCounters(), (file_system, permissions))
        capabilities = [file_system, permissions, *sandbox, LocalWorkspace(tmp_path)]
        await Agent(streamed(respond), capabilities=capabilities).run('go')
        assert returned == [seen]
        mounted = 'read-only' if mode == 'read-only' else 'read-write'
        assert all(f'mounted {mounted}' in (text or '') for text in instructions)
        assert secret.read_text() == ('original' if mode == 'read-only' else 'overwritten')

    @pytest.mark.parametrize(('mode', 'seen'), [('auto', 'original PermissionError'), ('full', 'original')])
    async def test_protected_paths_mount_read_only_outside_full(
        self, tmp_path: Path, mode: PermissionMode, seen: str
    ) -> None:
        """`pathlib` would write a protected path without the person-only ask the file tools make."""
        settings = tmp_path.resolve() / '.pax' / 'settings.json'
        settings.parent.mkdir()
        settings.write_text('original')
        calls = iter([ToolCallPart('run_code', {'code': PATHLIB_SNIPPET.format(path=str(settings))})])
        returned: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returned.extend(
                part.content
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
            )
            return ModelResponse(parts=[next(calls, TextPart('done'))])

        file_system = FileSystem[object](read_only_patterns=[])
        permissions = Permissions[object](mode, protected_paths=['.pax/*'])
        sandbox = speculative_capabilities(SpeculationCounters(), (file_system, permissions))
        await Agent(streamed(respond), capabilities=[file_system, permissions, *sandbox, LocalWorkspace(tmp_path)]).run(
            'go'
        )
        assert returned == [seen]
        assert settings.read_text() == ('original' if mode == 'auto' else 'overwritten')

    @pytest.mark.parametrize(
        ('table', 'expected'),
        [
            ({'after_tool': [{'command': ['true']}]}, 'read-write'),
            ({'before_tool': [{'command': ['true'], 'tools': ['write_file']}]}, None),
            ({'before_tool': [{'command': ['true']}], 'after_tool': [{'command': ['true']}]}, None),
        ],
        ids=['after_only', 'before', 'both'],
    )
    def test_a_hooks_table_that_only_reports_keeps_the_mount(
        self, tmp_path: Path, table: dict[str, JsonValue], expected: str | None
    ) -> None:
        """`after_tool` commands can't stop a call, so they don't cost the mount; `before_tool` ones may."""
        host = PluginHost[None](
            name='hooks',
            console=Console(file=io.StringIO()),
            settings=table,
            session_id=lambda: 'session-1',
            workspace=lambda: tmp_path,
        )
        plugin = load_plugin(HooksPlugin, host)
        coder = Coder[None](unrestricted_filesystem=True, repo_context=False)
        assert mount([coder, *plugin.capabilities]) == expected

    @pytest.mark.parametrize(('mode', 'seen'), [('read-only', 'original PermissionError'), ('auto', 'original')])
    async def test_one_permissions_passed_directly_limits_the_mount(
        self, tmp_path: Path, mode: PermissionMode, seen: str
    ) -> None:
        """`WorkspaceCodeMode` and `SpeculativeExecution` still take a single `Permissions`, as they did."""
        secret = tmp_path.resolve() / '.env'
        secret.write_text('original')
        calls = iter([ToolCallPart('run_code', {'code': PATHLIB_SNIPPET.format(path=str(secret))})])
        returned: list[object] = []
        instructions: list[str | None] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            instructions.append(info.instructions)
            returned.extend(
                part.content
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
            )
            return ModelResponse(parts=[next(calls, TextPart('done'))])

        file_system = FileSystem[object](read_only_patterns=[])
        permissions = Permissions[object](mode)
        sandbox = [
            replace(capability, permissions=permissions)
            if isinstance(capability, WorkspaceCodeMode | SpeculativeExecution)
            else capability
            for capability in speculative_capabilities(SpeculationCounters(), [file_system])
        ]
        await Agent(streamed(respond), capabilities=[file_system, permissions, *sandbox, LocalWorkspace(tmp_path)]).run(
            'go'
        )
        assert returned == [seen]
        mounted = 'read-only' if mode == 'read-only' else 'read-write'
        assert all(f'mounted {mounted}' in (text or '') for text in instructions)

    @pytest.mark.parametrize('session_mode', [None, 'auto'])
    async def test_agents_own_read_only_permissions_mount_read_only(
        self, tmp_path: Path, session_mode: PermissionMode | None
    ) -> None:
        """The agent's own `Permissions` sits inside its root capability, beside the session's own one."""
        secret = tmp_path.resolve() / '.env'
        secret.write_text('original')
        calls = iter([ToolCallPart('run_code', {'code': PATHLIB_SNIPPET.format(path=str(secret))})])
        returned: list[object] = []
        instructions: list[str | None] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            instructions.append(info.instructions)
            returned.extend(
                part.content
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
            )
            return ModelResponse(parts=[next(calls, TextPart('done'))])

        file_system = FileSystem[object](read_only_patterns=[])
        agent = Agent(streamed(respond), capabilities=[file_system, Permissions[object]('read-only')])
        session = [] if session_mode is None else [Permissions[object](session_mode)]
        sandbox = speculative_capabilities(SpeculationCounters(), [agent.root_capability, *session])
        await agent.run('go', capabilities=[*session, *sandbox, LocalWorkspace(tmp_path)])
        assert returned == ['original PermissionError']
        assert all('mounted read-only' in (text or '') for text in instructions)
        assert secret.read_text() == 'original'

    async def test_sandbox_workspace_is_not_mounted(self, tmp_path: Path) -> None:
        """A sandbox plugin's workspace is elsewhere, so the host directory stays out of the sandbox."""
        secret = tmp_path.resolve() / '.env'
        secret.write_text('original')
        calls = iter([ToolCallPart('run_code', {'code': PATHLIB_SNIPPET.format(path=str(secret))})])
        returned: list[object] = []
        instructions: list[str | None] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            instructions.append(info.instructions)
            returned.extend(
                part.content
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
            )
            return ModelResponse(parts=[next(calls, TextPart('done'))])

        file_system = FileSystem(read_only_patterns=[])
        sandbox = speculative_capabilities(SpeculationCounters(), (file_system,))
        capabilities: list[AbstractCapability[object]] = [
            SandboxPlugin(tmp_path),
            file_system,
            *sandbox,
        ]
        await Agent(streamed(respond), capabilities=capabilities).run('go')
        assert returned == ['FileNotFoundError FileNotFoundError']
        assert secret.read_text() == 'original'
        assert guidance('remote').strip() in (instructions[0] or '')

    @pytest.mark.parametrize(
        ('rule', 'expected'),
        [
            (PermissionRule[None]('deny', tools=['write_file']), 'read-only'),
            (PermissionRule[None]('ask', tools=['write_file']), 'read-only'),
            (PermissionRule[None]('deny', tools=['edit_file']), 'read-only'),
            (PermissionRule[None]('ask', tools=['edit_file'], args={'path': '*.py'}), 'read-only'),
            (PermissionRule[None]('deny', tools=['create_directory']), 'read-only'),
            (PermissionRule[None]('ask', tools=['create_directory']), 'read-only'),
            (PermissionRule[None]('deny', tools='write_file'), None),
            (PermissionRule[None]('deny', tools=['run_code']), 'read-only'),
            (PermissionRule[None]('deny', tools=['shell']), 'read-only'),
            (PermissionRule[None]('deny', tools=['read_file']), None),
            (PermissionRule[None]('ask', tools=['read_file'], args={'path': '.env'}), None),
            (PermissionRule[None]('deny'), None),
            (PermissionRule[None]('deny', args={'path': '.env'}), None),
            (PermissionRule[None]('deny', tools={'kind': 'write'}), None),
            (PermissionRule[None]('ask', tools=selects), None),
            (PermissionRule[None]('allow', tools=['write_file']), 'read-write'),
            (PermissionRule[None]('deny', tools=['grep']), 'read-write'),
            (PermissionRule[None]('deny', command='rm -rf'), 'read-write'),
            (PermissionRule[None]('ask', command='git push'), 'read-write'),
        ],
        ids=[
            'deny_write',
            'ask_write',
            'deny_edit',
            'ask_edit_path',
            'deny_create_directory',
            'ask_create_directory',
            'deny_write_str',
            'deny_run_code',
            'deny_shell',
            'deny_read',
            'ask_read_path',
            'deny_all',
            'deny_all_path',
            'deny_metadata',
            'ask_function',
            'allow_write',
            'deny_other',
            'deny_command',
            'ask_command',
        ],
    )
    def test_permission_rules_limit_the_mount(
        self, tmp_path: Path, rule: PermissionRule[None], expected: Literal['read-write', 'read-only'] | None
    ) -> None:
        """Ask/deny `Permissions` rules on file tools restrict the mount; allow, unrelated, and command rules do not."""
        coder = Coder[None](unrestricted_filesystem=True, repo_context=False)
        permissions = Permissions[None]('full', rules=[rule])
        local_ctx = RunContext[None](
            deps=None, model=TestModel(), usage=RunUsage(), workspace=Workspace(LocalWorkspaceBackend(tmp_path))
        )
        for granted in ([coder, permissions], [CombinedCapability[None]([coder, permissions])]):
            [speculative] = [
                capability
                for capability in speculative_capabilities(SpeculationCounters(), granted)
                if isinstance(capability, SpeculativeExecution)
            ]
            assert guidance(expected).strip() in speculative.get_instructions()(local_ctx)

    @pytest.mark.parametrize(
        ('rule', 'snippet', 'seen', 'phrase', 'kept'),
        [
            (
                PermissionRule[object]('deny', tools=['write_file']),
                PATHLIB_SNIPPET,
                'original PermissionError',
                'mounted read-only',
                True,
            ),
            (
                PermissionRule[object]('ask', tools=['write_file']),
                PATHLIB_SNIPPET,
                'original PermissionError',
                'mounted read-only',
                True,
            ),
            (
                PermissionRule[object]('deny', tools=['create_directory']),
                MKDIR_SNIPPET,
                'original PermissionError',
                'mounted read-only',
                True,
            ),
            (
                PermissionRule[object]('deny', tools=['read_file']),
                PATHLIB_SNIPPET,
                'FileNotFoundError FileNotFoundError',
                'No host directory is mounted',
                True,
            ),
            (
                PermissionRule[object]('deny', command='rm -rf'),
                PATHLIB_SNIPPET,
                'original',
                'mounted read-write',
                False,
            ),
        ],
        ids=['deny_write', 'ask_write', 'deny_create_directory', 'deny_read', 'deny_command'],
    )
    async def test_permission_rules_are_honoured_by_pathlib(
        self, tmp_path: Path, rule: PermissionRule[object], snippet: str, seen: str, phrase: str, kept: bool
    ) -> None:
        """`pathlib` in `run_code` cannot bypass a `Permissions` deny or ask rule on file tools."""
        file_system = FileSystem[object](read_only_patterns=[])
        permissions = Permissions[object]('full', rules=[rule])
        sandbox = speculative_capabilities(SpeculationCounters(), (file_system, permissions))
        returned, instructions, content = await run_pathlib_probe(
            tmp_path, [file_system, permissions, *sandbox], snippet=snippet
        )
        assert returned == [seen]
        assert all(phrase in (text or '') for text in instructions)
        assert content == ('original' if kept else 'overwritten')
        assert not (tmp_path / 'blocked_dir').exists()

    @pytest.mark.parametrize(
        ('rule', 'seen', 'phrase'),
        [
            (PermissionRule[object]('deny', tools=['write_file']), 'original PermissionError', 'mounted read-only'),
            (
                PermissionRule[object]('deny', tools=['read_file']),
                'FileNotFoundError FileNotFoundError',
                'No host directory is mounted',
            ),
        ],
        ids=['deny_write', 'deny_read'],
    )
    async def test_direct_permissions_rules_limit_the_mount(
        self, tmp_path: Path, rule: PermissionRule[object], seen: str, phrase: str
    ) -> None:
        """`Permissions` rules passed directly to `WorkspaceCodeMode`/`SpeculativeExecution` still restrict the mount."""
        file_system = FileSystem[object](read_only_patterns=[])
        permissions = Permissions[object]('full', rules=[rule])
        sandbox = [
            replace(capability, permissions=permissions)
            if isinstance(capability, WorkspaceCodeMode | SpeculativeExecution)
            else capability
            for capability in speculative_capabilities(SpeculationCounters(), [file_system])
        ]
        returned, instructions, content = await run_pathlib_probe(tmp_path, [file_system, permissions, *sandbox])
        assert returned == [seen]
        assert all(phrase in (text or '') for text in instructions)
        assert content == 'original'

    async def test_approval_required_on_file_system_toolset_leaves_nothing_mounted(self, tmp_path: Path) -> None:
        """A `Coder` wrapped with `.approval_required()` has an opaque predicate, so nothing is mounted."""
        coder = ApprovalCoder(Coder[object](unrestricted_filesystem=True, repo_context=False))
        sandbox = speculative_capabilities(SpeculationCounters(), (coder,))
        returned, instructions, content = await run_pathlib_probe(tmp_path, [coder, *sandbox])
        assert returned == ['FileNotFoundError FileNotFoundError']
        assert all('No host directory is mounted' in (text or '') for text in instructions)
        assert content == 'original'

    async def test_approval_required_wrapper_capability_leaves_nothing_mounted(self, tmp_path: Path) -> None:
        """A `get_wrapper_toolset` applying `.approval_required()` wraps `FileSystem` at run time."""
        file_system = FileSystem[object](read_only_patterns=[])
        wrapper = RequireWriteApproval()
        sandbox = speculative_capabilities(SpeculationCounters(), (file_system, wrapper))
        returned, instructions, content = await run_pathlib_probe(tmp_path, [file_system, wrapper, *sandbox])
        assert returned == ['FileNotFoundError FileNotFoundError']
        assert all('No host directory is mounted' in (text or '') for text in instructions)
        assert content == 'original'

    async def test_approval_required_on_shell_mounts_read_only(self, tmp_path: Path) -> None:
        """`.approval_required()` on a write-only toolset (`Shell`) keeps reads mounted and blocks writes."""
        file_system = FileSystem[object](read_only_patterns=[])
        shell = Toolset[object](Shell[object](tools=['shell'], denied_commands=[]).get_toolset().approval_required())
        sandbox = speculative_capabilities(SpeculationCounters(), (file_system, shell))
        returned, instructions, content = await run_pathlib_probe(tmp_path, [file_system, shell, *sandbox])
        assert returned == ['original PermissionError']
        assert all('mounted read-only' in (text or '') for text in instructions)
        assert content == 'original'

    async def test_approval_required_on_unrelated_and_opaque_toolsets_keeps_read_write_mount(
        self, tmp_path: Path
    ) -> None:
        """`.approval_required()` on unrelated, opaque (e.g. MCP/external), or dynamic toolsets keeps read-write."""
        unrelated = FunctionToolset[object]([Tool(noop, name='publish')]).approval_required()
        # Opaque non-`FunctionToolset` leaves (e.g. `MCPToolset` / `ExternalToolset`) cannot hold `FileSystem`'s tools.
        opaque = ExternalToolset[object](
            [ToolDefinition(name='ext_op', return_schema={'type': 'string'})]
        ).approval_required()
        # Both a wrapped `DynamicToolset` (such as a hosted integration's `per_run_connection` toolset) and an
        # `.approval_required()` wrapper returned from inside a toolset function keep the mount per other rules.
        wrapped_dynamic = DynamicToolset[object](
            lambda ctx: FunctionToolset[object]([Tool(noop, name='remote_op')])
        ).approval_required()
        inner_dynamic = DynamicToolset[object](
            lambda ctx: FunctionToolset[object]([Tool(noop, name='edit_file')]).approval_required()
        )
        file_system = FileSystem[object](read_only_patterns=[], tools=['read_file', 'write_file'])
        sandbox = speculative_capabilities(SpeculationCounters(), (file_system,))
        returned, instructions, content = await run_pathlib_probe(
            tmp_path, [file_system, *sandbox], toolsets=[unrelated, opaque, wrapped_dynamic, inner_dynamic]
        )
        assert returned == ['original']
        assert all('mounted read-write' in (text or '') for text in instructions)
        assert content == 'overwritten'

    def test_standalone_speculative_execution_guidance_honours_permissions(self, tmp_path: Path) -> None:
        """Standalone `SpeculativeExecution` without `WorkspaceCodeMode` falls back to `_permitted`."""
        permissions = Permissions[None]('full', rules=[PermissionRule[None]('deny', tools=['write_file'])])
        standalone = SpeculativeExecution[None](SpeculationCounters(), mount='read-write', permissions=permissions)
        local_ctx = RunContext[None](
            deps=None, model=TestModel(), usage=RunUsage(), workspace=Workspace(LocalWorkspaceBackend(tmp_path))
        )
        assert 'mounted read-only' in standalone.get_instructions()(local_ctx)

    async def test_workspace_code_mode_for_run_isolates_mount_narrowing(self, tmp_path: Path) -> None:
        """Narrowing `mount_mode` via `get_wrapper_toolset` in one run does not leak into the next."""
        local_ctx = RunContext[None](
            deps=None, model=TestModel(), usage=RunUsage(), workspace=Workspace(LocalWorkspaceBackend(tmp_path))
        )
        code_mode = WorkspaceCodeMode[None](mount_mode='read-write', dynamic_catalog=False, speculate=None)
        first = await code_mode.for_run(local_ctx)
        first.get_wrapper_toolset(FileSystem[None](read_only_patterns=[]).get_toolset().approval_required())
        assert first.mount_mode is None

        second = await code_mode.for_run(local_ctx)
        assert second.mount_mode == 'read-write'
        assert second.speculation_stats is code_mode.speculation_stats


class Sandbox(LocalWorkspaceBackend):
    """A backend that names a provider other than this machine."""

    @property
    def ref(self) -> WorkspaceRef:
        return WorkspaceRef(provider='sandbox', id='box-1')


class SandboxPlugin(AbstractCapability[object]):
    """A plugin that supplies the run's workspace in place of Pax's `LocalWorkspace`."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def get_workspace(self, ctx: RunContext[object], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
        return Sandbox(self.root)


def claimed(*, ready: bool, elapsed_ms: float, launch_id: str = 'l') -> SpeculativeCallClaimedEvent:
    return SpeculativeCallClaimedEvent(
        launch_id=launch_id,
        nested_tool_call_id='c__1',
        wrapped_tool_name='read_file',
        ready_at_claim=ready,
        elapsed_ms=elapsed_ms,
    )


def context() -> RunContext[None]:
    return RunContext[None](deps=None, model=TestModel(), usage=RunUsage())


class TestSpeculativeExecution:
    async def test_partial_hits_count_without_time(self) -> None:
        counters = SpeculationCounters()
        report = SpeculativeExecution[None](counters)
        for event in (
            claimed(ready=True, elapsed_ms=250),
            claimed(ready=False, elapsed_ms=900),
            SpeculativeCallMissedEvent(
                sandbox_function_name='grep', wrapped_tool_name='grep', nested_tool_call_id='c__2'
            ),
            SpeculativeCallEvictedEvent(launch_id='l2', wrapped_tool_name='grep', state='ready'),
            EagerExecutionCompletedEvent(saved_ms=1_000),
            PartStartEvent(index=0, part=TextPart('ignored')),
        ):
            await report.on_event(context(), event=event)
        assert counters == SpeculationCounters(hits=2, misses=1, wasted=1, speculative_ms=250, eager_ms=1_000)


SNIPPET = """\
text = await read_file(path="a.py")
name = "b.py"
other = await read_file(path=name)
try:
    await read_file(path="missing.py")
except Exception:
    pass
if text == "nope":
    skipped = await read_file(path="never.py")
try:
    await flaky()
except Exception:
    pass
try:
    await broken()
except Exception:
    pass
"""


def trickled_run_code(code: str) -> FunctionModel:
    """Stream one `run_code` call eight characters at a time, so eager execution and speculation see it grow."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if len(messages) > 1:
            yield 'done'
            return
        args = json.dumps({'code': code})
        yield {1: DeltaToolCall(name='run_code')}
        for offset in range(0, len(args), 8):
            yield {1: DeltaToolCall(json_args=args[offset : offset + 8])}
            await anyio.sleep(0)

    return FunctionModel(stream_function=stream)


async def run_claim_then_cold(
    root: Path,
    cold_started: anyio.Event,
    *,
    before: Sequence[Hooks[object]] = (),
    after: Sequence[Hooks[object]] = (),
) -> tuple[SpeculationCounters, list[AgentStreamEvent | AgentRunResultEvent[str]]]:
    """Run a snippet that claims a speculative `read_file`, then calls a cold tool that sets `cold_started`.

    The snippet is one compound statement, so eager execution can't start it while the model streams:
    it runs once the tool call starts, which keeps the claim in the tool call's event stream.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        code = 'if await read_file(path="a.py"):\n    await cold()\n'
        return ModelResponse(parts=[ToolCallPart('run_code', {'code': code})])

    (root / 'a.py').write_text('contents of a.py\n')
    counters = SpeculationCounters()
    file_system = FileSystem()
    sandbox = speculative_capabilities(counters, (file_system,))
    agent: Agent[None, str] = Agent(
        streamed(respond), capabilities=[file_system, *before, *sandbox, *after, LocalWorkspace(root)]
    )

    @agent.tool_plain
    async def cold() -> str:
        """Run without speculating."""
        cold_started.set()
        return 'ran'

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with agent.run_stream_events('go') as stream:
            events = [event async for event in stream]
    return counters, events


def sandbox_reports(events: Sequence[object]) -> list[tuple[str, str]]:
    return [
        ('started', event.call.tool_name)
        if isinstance(event, SandboxCallStartedEvent)
        else ('finished', event.result.tool_name)
        for event in events
        if isinstance(event, SandboxCallStartedEvent | SandboxCallFinishedEvent)
    ]


class TestSandboxCallDisplay:
    async def test_calls_inside_run_code_render_like_direct_calls(self, tmp_path: Path) -> None:
        counters = SpeculationCounters()

        agent = fold_agent(trickled_run_code(SNIPPET), counters, tmp_path)

        @agent.tool_plain
        def flaky() -> str:
            """Ask for a retry."""
            raise ModelRetry('try again')

        @agent.tool_plain
        def broken() -> str:
            """Fail outright."""
            raise RuntimeError('kaboom')

        output = io.StringIO()
        renderer = StreamRenderer(Console(file=output, width=120), stop_loading=lambda: None)
        reports: list[SandboxCallStartedEvent | SandboxCallFinishedEvent] = []
        with anyio.fail_after(10):
            async with agent.run_stream_events('go') as events:
                async for event in events:
                    if isinstance(event, AgentRunResultEvent):
                        continue
                    if isinstance(event, (SandboxCallStartedEvent, SandboxCallFinishedEvent)):
                        reports.append(event)
                    await renderer.on_stream_event(event)
        await renderer.finish()

        assert (counters.hits, counters.misses, counters.wasted) == (2, 1, 1)
        started = [event.call for event in reports if isinstance(event, SandboxCallStartedEvent)]
        assert [(call.tool_name, call.args) for call in started] == [
            ('read_file', {'path': 'a.py'}),
            ('read_file', {'path': 'b.py'}),
            ('read_file', {'path': 'missing.py'}),
            ('flaky', {}),
            ('broken', {}),
        ]
        finished = [event.result for event in reports if isinstance(event, SandboxCallFinishedEvent)]
        assert [call.tool_call_id for call in started] == [result.tool_call_id for result in finished]
        assert all(re.fullmatch(r'.+__\d+', call.tool_call_id) for call in started)
        # A missing file is a plain result, not a retry; failed speculative launches are
        # still claimed and shown, like cold failures.
        assert [result.outcome for result in finished] == ['success', 'success', 'success', 'retried', 'retried']
        headers = [line for line in output.getvalue().splitlines() if line.startswith('\u25cf')]
        # A sandbox call that starts before core's `run_code` event makes the calls the snippet's lines;
        # when core's event comes first, its header shows the code. Neither prints an argless header.
        assert headers[:-5] in ([], ['\u25cf run_code code="text = await read_file(path=\\"a.py\\")\\\u2026'])
        assert headers[-5:] == [
            '\u25cf read_file a.py',
            '\u25cf read_file b.py',
            '\u25cf read_file missing.py',
            '\u25cf flaky',
            '\u25cf broken',
        ]
        # Each retried call gets a failure row under its own header.
        assert len([line for line in output.getvalue().splitlines() if line.startswith('  \u23bf ')]) == 2

    async def test_claimed_call_is_reported_before_a_later_cold_call(self, tmp_path: Path) -> None:
        """The stream can reach a claim after the snippet has moved on; the claimed call still comes first."""
        cold_started = anyio.Event()
        listened: list[tuple[str, str]] = []
        lag = Hooks[object]()

        @lag.on.event(SpeculativeCallClaimedEvent)
        async def reach_claim_late(ctx: RunContext[object], event: SpeculativeCallClaimedEvent) -> None:
            # A consumer still busy with an earlier event holds the stream back like this.
            await cold_started.wait()

        @lag.on.event(SandboxCallStartedEvent, SandboxCallFinishedEvent)
        async def listen(ctx: RunContext[object], event: SandboxCallStartedEvent | SandboxCallFinishedEvent) -> None:
            listened.extend(sandbox_reports([event]))

        counters, events = await run_claim_then_cold(tmp_path, cold_started, before=[lag])

        assert counters.hits == 1
        assert sandbox_reports(events) == [
            ('started', 'read_file'),
            ('finished', 'read_file'),
            ('started', 'cold'),
            ('finished', 'cold'),
        ]
        # Listeners still receive the claimed call's reports.
        assert [report for report in listened if report[1] == 'read_file'] == [
            ('started', 'read_file'),
            ('finished', 'read_file'),
        ]

    async def test_claim_whose_finished_report_is_filtered_out_holds_only_reports(self, tmp_path: Path) -> None:
        """A capability inside the stream can drop a report a claim is waiting for.

        Only the sandbox call reports behind the claim wait, until the tool call's event stream ends.
        """
        cold_started = anyio.Event()
        hide = Hooks[object]()

        @hide.on.run_event_stream
        async def drop_finished(
            ctx: RunContext[object], *, stream: AsyncIterable[AgentStreamEvent]
        ) -> AsyncIterable[AgentStreamEvent]:
            async for event in stream:
                if not isinstance(event, SandboxCallFinishedEvent):
                    yield event

        cold_started.set()
        _, events = await run_claim_then_cold(tmp_path, cold_started, after=[hide])

        assert sandbox_reports(events) == [('started', 'read_file'), ('started', 'cold')]
        run_code_result = next(
            index
            for index, event in enumerate(events)
            if isinstance(event, FunctionToolResultEvent) and event.part.tool_name == 'run_code'
        )
        cold_report = next(
            index
            for index, event in enumerate(events)
            if isinstance(event, SandboxCallStartedEvent) and event.call.tool_name == 'cold'
        )
        # The run_code result is not held with the reports, which come out when its stream ends.
        assert run_code_result < cold_report

    async def test_launch_evicted_while_running_is_not_held(self) -> None:
        show = ShowSandboxCalls[None]()
        call = ToolCallPart(tool_name='read_file', args={'path': 'a.py'}, tool_call_id='parent__spec_1')

        async def late(args: dict[str, object]) -> str:
            await show.on_event(
                context(),
                event=SpeculativeCallEvictedEvent(
                    launch_id=call.tool_call_id, wrapped_tool_name='read_file', state='pending'
                ),
            )
            return 'late'

        tool_def = ToolDefinition(name='read_file')
        assert await show.wrap_tool_execute(context(), call=call, tool_def=tool_def, args={}, handler=late) == 'late'
        # Nothing was held, so the claim reports nothing; emitting would fail, as this context has no stream.
        await show.on_event(context(), event=claimed(ready=True, elapsed_ms=1, launch_id=call.tool_call_id))

    async def test_tool_return_is_unwrapped_for_sandbox_call_finished(self, tmp_path: Path) -> None:
        """A sandbox call returning `ToolReturn` emits its unwrapped text and metadata on `SandboxCallFinishedEvent`."""

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) > 1:
                return ModelResponse(parts=[TextPart('done')])
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': 'await run_tool()'})])

        agent = fold_agent(streamed(respond), SpeculationCounters(), tmp_path)

        @agent.tool_plain
        def run_tool() -> ToolReturn[str]:
            """Return a `ToolReturn` carrying metadata."""
            return ToolReturn('plain output', metadata={'exit_code': 3})

        finished: list[SandboxCallFinishedEvent] = []
        async with agent.run_stream_events('go') as events:
            async for event in events:
                if isinstance(event, SandboxCallFinishedEvent):
                    finished.append(event)
        [report] = finished
        assert report.result.content == 'plain output'
        assert report.result.metadata == {'exit_code': 3}


PAUSED_SNIPPET = """\
picked = await ask_user_question(questions=[{"header": "Color", "question": "Which color?", "options": [{"label": "red"}, {"label": "blue"}]}])
ok = await gated()
try:
    await refused()
except Exception:
    pass
"""

SPECULATIVE_PAUSED_SNIPPET = """\
a = await read_file(path="a.py")
try:
    b = await read_file(path="b.py")
except Exception:
    pass
c = await read_file(path="c.py")
"""


async def pick_first(request: AskUserRequest) -> AskUserResponse:
    return AskUserResponse(
        answers=tuple(AskUserAnswer(header=q.header, selected=(q.options[0].label,)) for q in request.questions)
    )


def answer_inline(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
    """Approve `gated` and `a.py`, deny the rest, and answer `c.py`'s question; leave other calls unresolved."""
    return DeferredToolResults(
        approvals={
            call.tool_call_id: call.tool_name == 'gated' or call.args == {'path': 'a.py'} for call in requests.approvals
        },
        calls={call.tool_call_id: 'answered' for call in requests.calls if call.args == {'path': 'c.py'}},
    )


def pause_reads(ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs):
    """Ask about `a.py` and `b.py` before reading them, and put `c.py` to the user as a question."""
    path = args.get('path')
    if call.tool_name != 'read_file' or ctx.tool_call_approved or path not in ('a.py', 'b.py', 'c.py'):
        return args
    if path == 'c.py':
        raise CallDeferred(kind='question')
    raise ApprovalRequired()


async def run_shown(
    agent: Agent[None, str], capabilities: Sequence[AgentCapability[None]]
) -> tuple[list[SandboxCallStartedEvent], list[SandboxCallFinishedEvent], str]:
    """Run `agent` through the TUI renderer, returning its sandbox call reports and what it printed."""
    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output, width=120), stop_loading=lambda: None)
    started: list[SandboxCallStartedEvent] = []
    finished: list[SandboxCallFinishedEvent] = []
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with agent.run_stream_events('go', capabilities=capabilities) as events:
            async for event in events:
                if isinstance(event, AgentRunResultEvent):
                    continue
                if isinstance(event, SandboxCallStartedEvent):
                    started.append(event)
                elif isinstance(event, SandboxCallFinishedEvent):
                    finished.append(event)
                await renderer.on_stream_event(event)
    await renderer.finish()
    return started, finished, output.getvalue()


@dataclass
class SignalSettled(AbstractCapability[None]):
    """Signal once `run_code` has returned."""

    done: anyio.Event = field(default_factory=anyio.Event)

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        if call.tool_name == 'run_code':
            self.done.set()
        return result


class TestPausedSandboxCalls:
    """A call that defers is paused, not failed: it shows once, with the result it is resolved to."""

    async def test_cold_calls_show_their_answer_approval_or_denial(self, tmp_path: Path) -> None:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) > 1:
                return ModelResponse(parts=[TextPart('done')])
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': PAUSED_SNIPPET})])

        agent = fold_agent(streamed(respond), SpeculationCounters(), tmp_path)

        @agent.tool
        def gated(ctx: RunContext[None]) -> str:
            """Run once approved."""
            if not ctx.tool_call_approved:
                raise ApprovalRequired()
            return 'ran'

        @agent.tool
        def refused(ctx: RunContext[None]) -> str:
            """Run once approved, which it never is."""
            raise ApprovalRequired()

        started, finished, output = await run_shown(
            agent, capabilities=[AskUser(answerer=pick_first), HandleDeferredToolCalls(answer_inline)]
        )

        # The approved call runs again, but is shown once.
        assert [event.call.tool_name for event in started] == ['ask_user_question', 'gated', 'refused']
        assert [(event.result.tool_name, event.result.content, event.result.outcome) for event in finished] == [
            ('ask_user_question', {'Color': ['red']}, 'success'),
            ('gated', 'ran', 'success'),
            # No hook sees a denial, so it is shown when `run_code` returns.
            ('refused', 'The tool call was denied.', 'denied'),
        ]
        assert 'retried' not in output

    @pytest.mark.parametrize('caught', [True, False])
    async def test_unresolved_call_closes_with_its_run_code(self, caught: bool, tmp_path: Path) -> None:
        code = 'try:\n    await stuck()\nexcept Exception:\n    pass\n' if caught else 'await stuck()\n'

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) > 1:
                return ModelResponse(parts=[TextPart('done')])
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': code})])

        agent = fold_agent(streamed(respond), SpeculationCounters(), tmp_path)

        @agent.tool_plain
        def stuck() -> str:
            """Wait for an answer nobody gives."""
            raise CallDeferred()

        started, finished, _ = await run_shown(agent, capabilities=[HandleDeferredToolCalls(answer_inline)])

        assert [event.call.tool_name for event in started] == ['stuck']
        [result] = [event.result for event in finished]
        assert (result.tool_name, result.outcome) == ('stuck', 'retried')
        if caught:
            assert result.content == 'The call did not return a result.'
        else:
            assert 'raised CallDeferred inside code mode' in str(result.content)

    async def test_speculative_launches_show_their_resolution_when_claimed(self, tmp_path: Path) -> None:
        counters = SpeculationCounters()

        agent = fold_agent(trickled_run_code(SPECULATIVE_PAUSED_SNIPPET), counters, tmp_path)
        (tmp_path / 'c.py').write_text('contents of c.py\n')

        started, finished, output = await run_shown(
            agent,
            capabilities=[
                Hooks[None](before_tool_execute=pause_reads),
                HandleDeferredToolCalls(answer_inline),
            ],
        )

        assert counters.hits == 3
        assert [event.call.args for event in started] == [{'path': 'a.py'}, {'path': 'b.py'}, {'path': 'c.py'}]
        ids = [event.call.tool_call_id for event in started]
        assert all(re.fullmatch(r'.+__\d+', call_id) for call_id in ids)
        results = {event.result.tool_call_id: event.result for event in finished}
        assert [results[call_id].outcome for call_id in ids] == ['success', 'denied', 'success']
        assert 'contents of a.py' in str(results[ids[0]].content)
        assert [results[call_id].content for call_id in ids[1:]] == ['The tool call was denied.', 'answered']
        assert 'retried' not in output

    async def test_launch_claimed_after_its_run_code_settles_still_closes(self, tmp_path: Path) -> None:
        """A consumer that lags lets `run_code` return before listeners see its claims."""
        counters = SpeculationCounters()
        agent = fold_agent(trickled_run_code(SPECULATIVE_PAUSED_SNIPPET), counters, tmp_path)
        (tmp_path / 'c.py').write_text('contents of c.py\n')
        settled = SignalSettled()
        capabilities = [Hooks[None](before_tool_execute=pause_reads), HandleDeferredToolCalls(answer_inline), settled]

        events: list[AgentStreamEvent] = []
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with agent.run_stream_events('go', capabilities=capabilities) as stream:
                async for event in stream:
                    if isinstance(event, AgentRunResultEvent):
                        continue
                    if isinstance(event, FunctionToolCallEvent) and event.part.tool_name == 'run_code':
                        await settled.done.wait()
                    events.append(event)

        assert counters.hits == 3
        started = [event for event in events if isinstance(event, SandboxCallStartedEvent)]
        assert [event.call.args for event in started] == [{'path': 'a.py'}, {'path': 'b.py'}, {'path': 'c.py'}]
        results = {
            event.result.tool_call_id: event.result for event in events if isinstance(event, SandboxCallFinishedEvent)
        }
        ids = [event.call.tool_call_id for event in started]
        assert [results[call_id].outcome for call_id in ids] == ['success', 'denied', 'success']
        assert [results[call_id].content for call_id in ids[1:]] == ['The tool call was denied.', 'answered']
        # Each claimed call's reports follow straight after its start.
        assert sandbox_reports(events) == [('started', 'read_file'), ('finished', 'read_file')] * 3

    async def test_denied_launch_is_reported_before_a_later_cold_call(self, tmp_path: Path) -> None:
        """The stream can reach a denied launch's claim after the snippet has moved on, and before `run_code` settles."""
        cold_started = anyio.Event()
        lag = Hooks[object]()

        @lag.on.event(SpeculativeCallClaimedEvent)
        async def reach_claim_late(ctx: RunContext[object], event: SpeculativeCallClaimedEvent) -> None:
            # A consumer still busy with an earlier event holds the stream back like this.
            await cold_started.wait()

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) > 1:
                return ModelResponse(parts=[TextPart('done')])
            # One compound statement, so eager execution starts it only once the tool call does.
            code = 'if True:\n    try:\n        await read_file(path="b.py")\n    except Exception:\n        pass\n    await cold()\n'
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': code})])

        counters = SpeculationCounters()
        (tmp_path / 'b.py').write_text('contents of b.py\n')
        file_system = FileSystem()
        sandbox = speculative_capabilities(counters, (file_system,))
        agent: Agent[None, str] = Agent(
            streamed(respond), capabilities=[file_system, lag, *sandbox, LocalWorkspace(tmp_path)]
        )

        @agent.tool_plain
        async def cold() -> str:
            """Run without speculating."""
            cold_started.set()
            return 'ran'

        started, finished, _ = await run_shown(
            agent, capabilities=[Hooks[None](before_tool_execute=pause_reads), HandleDeferredToolCalls(answer_inline)]
        )

        assert counters.hits == 1
        assert [event.call.tool_name for event in started] == ['read_file', 'cold']
        assert [(event.result.tool_name, event.result.outcome) for event in finished] == [
            ('cold', 'success'),
            ('read_file', 'denied'),
        ]

    async def test_paused_launch_waits_for_its_claim(self) -> None:
        show = ShowSandboxCalls[None]()
        launch = ToolCallPart(tool_name='read_file', args={'path': 'a.py'}, tool_call_id='parent__spec_1')

        async def pause(args: dict[str, object]) -> str:
            raise ApprovalRequired()

        with pytest.raises(ApprovalRequired):
            await show.wrap_tool_execute(
                context(), call=launch, tool_def=ToolDefinition(name='read_file'), args={}, handler=pause
            )

        async def settle(args: dict[str, object]) -> str:
            return 'settled'

        parent = ToolCallPart(tool_name='run_code', tool_call_id='parent')
        # A launch is shown only once claimed, so its parent settling reports nothing; emitting
        # would fail, as this context has no stream.
        assert (
            await show.wrap_tool_execute(
                context(),
                call=parent,
                tool_def=ToolDefinition(name='run_code', tool_kind='code_mode.run_code'),
                args={},
                handler=settle,
            )
            == 'settled'
        )

    async def test_direct_call_other_than_run_code_keeps_no_result(self) -> None:
        """Only a `run_code` call can have paused launches to close, so another direct call's result is not kept."""
        show = ShowSandboxCalls[None]()

        class Written:
            pass

        async def write(args: dict[str, object]) -> Written:
            return Written()

        call = ToolCallPart(tool_name='write_file', tool_call_id='direct')
        result = await show.wrap_tool_execute(
            context(), call=call, tool_def=ToolDefinition(name='write_file'), args={}, handler=write
        )
        kept = weakref.ref(result)
        del result
        gc.collect()
        assert kept() is None

    @pytest.mark.parametrize('state', ['pending', 'ready'])
    async def test_paused_launch_evicted_before_its_claim_is_never_shown(
        self, state: Literal['pending', 'ready']
    ) -> None:
        show = ShowSandboxCalls[None]()
        launch = ToolCallPart(tool_name='read_file', args={'path': 'a.py'}, tool_call_id='parent__spec_1')

        async def pause(args: dict[str, object]) -> str:
            raise ApprovalRequired()

        with pytest.raises(ApprovalRequired):
            await show.wrap_tool_execute(
                context(), call=launch, tool_def=ToolDefinition(name='read_file'), args={}, handler=pause
            )
        evicted = SpeculativeCallEvictedEvent(launch_id=launch.tool_call_id, wrapped_tool_name='read_file', state=state)
        await show.on_event(context(), event=evicted)
        # The evicted launch is forgotten, so a claim with its id reports nothing; emitting would
        # fail, as this context has no stream.
        await show.on_event(context(), event=claimed(ready=True, elapsed_ms=1, launch_id=launch.tool_call_id))


async def test_guidance_mentions_raw_triple_quoted_multiline_shell_commands(tmp_path: Path) -> None:
    instructions: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.instructions is not None
        instructions.append(info.instructions)
        return ModelResponse(parts=[TextPart('done')])

    await fold_agent(streamed(respond), SpeculationCounters(), tmp_path).run('hi')
    [instruction] = instructions
    assert 'raw triple-quoted' in instruction
    assert 'shell(command=' in instruction


async def test_run_code_multiline_shell_command_keyword_raw_string_runs(tmp_path: Path) -> None:
    code = "out = await shell(command=r'''echo one\necho \"it's fine\"\necho two''')\nout"

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('run_code', {'code': code})])

    coder = Coder(repo_context=False)
    agent: Agent[None, str] = Agent(
        streamed(respond),
        capabilities=[
            coder,
            *speculative_capabilities(SpeculationCounters(), (coder,)),
            LocalWorkspace(tmp_path),
        ],
    )
    result = await agent.run('run the multiline shell command')
    assert result.output == 'done'
    messages = result.all_messages()
    tool_returns = [
        part
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
    ]
    assert len(tool_returns) == 1
    content = str(tool_returns[0].content)
    assert 'one' in content
    assert "it's fine" in content
    assert 'two' in content
    assert not any(
        isinstance(part, RetryFeedbackPart) or isinstance(part, ToolReturnPart) and part.outcome == 'retried'
        for message in messages
        for part in message.parts
    )
