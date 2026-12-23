"""Exercise repository policy through the agent and Pax's headless entry point."""

import asyncio
import json
import sys
import time
import warnings
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterator
from contextvars import Context
from functools import partial
from pathlib import Path

import pytest
from fastmcp.exceptions import McpError
from logfire.testing import CaptureLogfire
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pydantic_ai import Agent, ModelRetry, PydanticAIDeprecationWarning, RunContext, ToolRetriesExceeded
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelResolutionContext
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.deepseek import DeepSeekProvider
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_pax.cli.headless import run_headless
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore

sys.path.insert(0, str(Path(__file__).parent))

import agentic_workflow_guard as guard
from pydantic_ai_gh_aw_shim import agent as workflow, cli


def streaming_model(respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse]) -> FunctionModel:
    """Supply streamed responses for Coder's argument-repair capability."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        for part in respond(messages, info).parts:
            if isinstance(part, TextPart):
                yield part.content
            elif isinstance(part, ToolCallPart):
                yield {0: DeltaToolCall(name=part.tool_name, json_args=json.dumps(part.args_as_dict()))}

    return FunctionModel(respond, stream_function=stream)


@pytest.fixture
def anyio_backend() -> str:
    """The existing workflow runtime uses asyncio deadlines and delegate tasks."""
    return 'asyncio'


@pytest.fixture(autouse=True)
def isolated_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep workflow identity and repository context local to each test."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('GITHUB_WORKSPACE', str(tmp_path))
    monkeypatch.setenv('GITHUB_WORKFLOW', 'Pydantic AI Bug Hunter')
    monkeypatch.setenv('PYDANTIC_AI_TASK_ID', 'Pydantic AI Bug Hunter:workflow_dispatch:branch:head:run')
    monkeypatch.setenv('PYDANTIC_AI_TRIGGER_EVENT', 'workflow_dispatch')
    monkeypatch.setenv('PYDANTIC_AI_RUN_ATTEMPT', '2')
    sink = tmp_path / 'published-output.jsonl'
    sink.write_text('{"type":"noop"}\n')
    monkeypatch.setenv('GH_AW_SAFE_OUTPUTS', str(sink))


async def test_clai2_headless_keeps_coder_tools_and_read_only_task(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real headless path retains Coder tools, Task and health metadata."""
    agent = workflow.build_agent()
    tools: set[str] = set()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages
        tools.update(tool.name for tool in info.function_tools)
        yield 'Review completed'

    with agent.override(model=FunctionModel(stream_function=respond)):
        result = await run_headless(
            text='Review the checkout',
            settings=Settings(request_limit=400, code_mode=False),
            store=SettingsStore(tmp_path / 'clai2.db'),
            project=ProjectSettings(),
            agent=agent,
        )
    assert result == 0
    assert tools == {'read_file', 'write_file', 'edit_file', 'list_files', 'grep', 'shell', 'Task'}
    output = capsys.readouterr()
    assert 'Review completed' in output.out
    result_lines = [json.loads(line) for line in output.err.splitlines() if line.startswith('{')]
    expected_health = {
        'workflow': 'Pydantic AI Bug Hunter',
        'task_key': 'Pydantic AI Bug Hunter:workflow_dispatch:branch:head:run',
        'trigger_event': 'workflow_dispatch',
        'run_attempt': 2,
    }
    assert result_lines == [{'type': 'result', 'provider_health': expected_health}]
    assert workflow.result_metadata == {'provider_health': expected_health}


WORKFLOW_SOURCES = sorted((Path(__file__).parents[1] / 'workflows').glob('pydantic-ai-*.md'))


@pytest.mark.parametrize('source', WORKFLOW_SOURCES, ids=lambda source: source.stem)
async def test_shell_exposure_follows_the_workflow_source(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source marked for `NO_SHELL_WORKFLOWS` gets no shell, and only those sources lose it.

    gh-aw rejects `bash: []` for this engine, so the source comment naming the set is the declaration.
    A renamed workflow would otherwise silently regain its shell.
    """
    frontmatter = guard.parse_frontmatter(source)
    (tmp_path / 'attention-candidates.json').write_text('{"candidates": []}')
    monkeypatch.setenv('GITHUB_WORKFLOW', frontmatter['name'])
    offered: list[set[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        offered.append({tool.name for tool in info.function_tools})
        if len(offered) == 1 and 'shell' not in offered[0]:
            return ModelResponse(parts=[ToolCallPart('shell', {'command': 'true'})])
        return ModelResponse(parts=[TextPart('done')])

    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        result = await agent.run('Report the tools you were given')
    granted = 'NO_SHELL_WORKFLOWS' not in source.read_text(encoding='utf-8')
    assert ('shell' in offered[0]) == granted
    assert (frontmatter['name'] in workflow.NO_SHELL_WORKFLOWS) == (not granted)
    if not granted:
        refused = [
            part
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'shell'
        ]
        assert [part.outcome for part in refused] == ['retried']
        assert 'Unknown tool name' in str(refused[0].content)


async def test_safe_output_must_be_emitted_before_clai2_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A premature text answer retries until the safe-output sink is populated."""
    sink = tmp_path / 'safeoutputs.jsonl'
    monkeypatch.setenv('GH_AW_SAFE_OUTPUTS', str(sink))
    requests = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        nonlocal requests
        requests += 1
        if requests == 1:
            return ModelResponse(parts=[TextPart('About to publish')])
        if requests == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'shell',
                        {'command': 'printf \'{"type":"submit_pull_request_review"}\\n\' > "$GH_AW_SAFE_OUTPUTS"'},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart('Published')])

    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        result = await agent.run('Publish a safe output', usage_limits=UsageLimits(request_limit=400))
    assert result.output == 'Published'
    assert requests == 3
    assert json.loads(sink.read_text()) == {'type': 'submit_pull_request_review'}


async def test_only_safe_output_tools_remain_inside_the_time_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside the time reserve, the engine offers only gh-aw's `safeoutputs` MCP tools."""
    sink = tmp_path / 'safeoutputs.jsonl'
    monkeypatch.setenv('GH_AW_SAFE_OUTPUTS', str(sink))
    monkeypatch.setattr(cli, 'run_timeout_secs', lambda: cli.RUN_TIME_RESERVE_SECS + 60)
    offered: list[set[str]] = []

    def submit_pull_request_review(message: str) -> str:
        sink.write_text(json.dumps({'type': 'submit_pull_request_review', 'message': message}) + '\n')
        return 'posted'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        offered.append({tool_def.name for tool_def in info.function_tools})
        if len(offered) == 1:
            # The reserve starts while this request is in flight. Not `monkeypatch`: it would restore
            # the run's deadline after `WorkflowPolicy` clears it, leaking it into later tests.
            cli.run_deadline = time.monotonic() + cli.RUN_TIME_RESERVE_SECS - 1
            return ModelResponse(parts=[ToolCallPart('safeoutputs_submit_pull_request_review', {'message': 'posted'})])
        return ModelResponse(parts=[TextPart('done')])

    # `load_mcp_toolsets` prefixes each gh-aw MCP server's tools with its name.
    safe_outputs = FunctionToolset([submit_pull_request_review]).prefixed('safeoutputs')
    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        result = await agent.run('Review', toolsets=[safe_outputs], usage_limits=UsageLimits(request_limit=400))
    assert result.output == 'done'
    assert {'Task', 'safeoutputs_submit_pull_request_review'} < offered[0]
    assert offered[1:] == [{'safeoutputs_submit_pull_request_review'}]


async def test_only_safe_output_tools_remain_in_the_last_tenth_of_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In its last tenth of requests, the engine offers only gh-aw's `safeoutputs` MCP tools, as in the time reserve."""
    sink = tmp_path / 'safeoutputs.jsonl'
    monkeypatch.setenv('GH_AW_SAFE_OUTPUTS', str(sink))
    offered: list[set[str]] = []

    def probe() -> str:
        return 'nothing new'

    def submit_pull_request_review(message: str) -> str:
        sink.write_text(json.dumps({'type': 'submit_pull_request_review', 'message': message}) + '\n')
        return 'posted'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        offered.append({tool_def.name for tool_def in info.function_tools})
        if len(offered) == 1:
            return ModelResponse(parts=[ToolCallPart('safeoutputs_probe', {})])
        if len(offered) == 2:
            return ModelResponse(parts=[ToolCallPart('safeoutputs_submit_pull_request_review', {'message': 'posted'})])
        return ModelResponse(parts=[TextPart('done')])

    # `load_mcp_toolsets` prefixes each gh-aw MCP server's tools with its name.
    safe_outputs = FunctionToolset([probe, submit_pull_request_review]).prefixed('safeoutputs')
    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        # With a limit of 20 and 17 requests spent, this run's first request is the 18th, outside the last tenth.
        result = await agent.run(
            'Review',
            toolsets=[safe_outputs],
            usage_limits=UsageLimits(request_limit=20),
            usage=RunUsage(requests=17),
        )
    assert result.output == 'done'
    assert {'Task', 'safeoutputs_probe', 'safeoutputs_submit_pull_request_review'} < offered[0]
    assert offered[1:] == [{'safeoutputs_probe', 'safeoutputs_submit_pull_request_review'}] * 2


@pytest.mark.parametrize('safe_output_emitted', [False, True])
async def test_withdrawn_calls_in_the_last_tenth_end_the_run_at_its_request_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, safe_output_emitted: bool
) -> None:
    """A model that keeps calling a withdrawn tool runs out of retries inside the reserve: that is its request limit."""
    sink = tmp_path / 'safeoutputs.jsonl'
    monkeypatch.setenv('GH_AW_SAFE_OUTPUTS', str(sink))
    offered: list[set[str]] = []

    def probe() -> str:
        return 'nothing new'

    def submit_pull_request_review(message: str) -> str:
        sink.write_text(json.dumps({'type': 'submit_pull_request_review', 'message': message}) + '\n')
        return 'posted'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        offered.append({tool_def.name for tool_def in info.function_tools})
        if len(offered) == 1:
            name = 'safeoutputs_submit_pull_request_review' if safe_output_emitted else 'safeoutputs_probe'
            return ModelResponse(parts=[ToolCallPart(name, {'message': 'posted'} if safe_output_emitted else {})])
        # `Task` was offered before the reserve, and is refused without running inside it.
        return ModelResponse(parts=[ToolCallPart('Task', {'description': 'dig', 'prompt': 'dig deeper'})])

    safe_outputs = FunctionToolset([probe, submit_pull_request_review]).prefixed('safeoutputs')
    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        # With a limit of 100 and 89 requests spent, the first request is the 90th, outside the last tenth.
        run = agent.run(
            'Review',
            toolsets=[safe_outputs],
            usage_limits=UsageLimits(request_limit=100),
            usage=RunUsage(requests=89),
        )
        if safe_output_emitted:
            assert (await run).output == 'Request limit reached after the safe output was emitted'
        else:
            # `wrap_run` can replace a failure only with a result, so the run fails with the original error.
            with pytest.raises(ToolRetriesExceeded):
                await run
    assert 'Task' in offered[0]
    # The refused calls ran out of retries before the 100th request.
    assert 2 < len(offered) < 11
    failure: dict[str, object] = {} if safe_output_emitted else {'failure': {'kind': 'request_limit'}}
    assert workflow.result_metadata['provider_health'] == {**cli.provider_health(), **failure}


@pytest.mark.parametrize('safe_output_emitted', [False, True])
async def test_withdrawn_calls_in_the_time_reserve_end_the_run_at_its_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, safe_output_emitted: bool
) -> None:
    """A model that keeps calling a withdrawn tool runs out of retries inside the time reserve: that is its time limit."""
    sink = tmp_path / 'safeoutputs.jsonl'
    monkeypatch.setenv('GH_AW_SAFE_OUTPUTS', str(sink))
    monkeypatch.setattr(cli, 'run_timeout_secs', lambda: cli.RUN_TIME_RESERVE_SECS + 60)
    offered: list[set[str]] = []

    def probe() -> str:
        return 'nothing new'

    def submit_pull_request_review(message: str) -> str:
        sink.write_text(json.dumps({'type': 'submit_pull_request_review', 'message': message}) + '\n')
        return 'posted'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        offered.append({tool_def.name for tool_def in info.function_tools})
        if len(offered) == 1:
            # The reserve starts while this request is in flight. Not `monkeypatch`: it would restore
            # the run's deadline after `WorkflowPolicy` clears it, leaking it into later tests.
            cli.run_deadline = time.monotonic() + cli.RUN_TIME_RESERVE_SECS - 1
            name = 'safeoutputs_submit_pull_request_review' if safe_output_emitted else 'safeoutputs_probe'
            return ModelResponse(parts=[ToolCallPart(name, {'message': 'posted'} if safe_output_emitted else {})])
        # `Task` was offered before the reserve, and is refused without running inside it.
        return ModelResponse(parts=[ToolCallPart('Task', {'description': 'dig', 'prompt': 'dig deeper'})])

    safe_outputs = FunctionToolset([probe, submit_pull_request_review]).prefixed('safeoutputs')
    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        run = agent.run('Review', toolsets=[safe_outputs], usage_limits=UsageLimits(request_limit=400))
        if safe_output_emitted:
            assert (await run).output == 'Time limit reached after the safe output was emitted'
        else:
            # `wrap_run` can replace a failure only with a result, so the run fails with the original error.
            with pytest.raises(ToolRetriesExceeded):
                await run
    assert 'Task' in offered[0]
    assert offered[1] == {'safeoutputs_probe', 'safeoutputs_submit_pull_request_review'}
    # The refused calls ran out of retries well before any deadline or request limit.
    assert 2 < len(offered) < 11
    failure: dict[str, object] = {} if safe_output_emitted else {'failure': {'kind': 'time_limit'}}
    assert workflow.result_metadata['provider_health'] == {**cli.provider_health(), **failure}


async def test_safe_output_past_its_limit_is_answered_and_no_longer_offered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gh-aw rejects a `noop` past its per-run limit; with one tool retry, the second rejection ended the run.

    UI Security Review's model kept calling `noop` past its limit while it stayed offered, until the run's deadline.
    """
    monkeypatch.setenv('GITHUB_WORKFLOW', 'Pydantic AI Streaming Resilience Sweep')
    sink = tmp_path / 'safeoutputs.jsonl'
    monkeypatch.setenv('GH_AW_SAFE_OUTPUTS', str(sink))
    noop_returns: list[str] = []
    noop_offered: list[bool] = []

    def noop(message: str) -> str:
        if sink.exists():
            error = McpError(code=-32602, message='calling "tools/call": E002: noop limit reached')
            raise ModelRetry(str(error)) from error
        sink.write_text(json.dumps({'type': 'noop', 'message': message}) + '\n')
        return 'ok'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        noop_offered.append(any(tool_def.name == 'safeoutputs_noop' for tool_def in info.function_tools))
        noop_returns.extend(
            str(part.content)
            for part in messages[-1].parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'safeoutputs_noop'
        )
        if len(noop_returns) == 3:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('safeoutputs_noop', {'message': 'progress note'})])

    safe_outputs = FunctionToolset([noop]).prefixed('safeoutputs')
    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        result = await agent.run('Sweep', toolsets=[safe_outputs], usage_limits=UsageLimits(request_limit=400))
    assert result.output == 'done'
    assert noop_returns[0] == 'ok'
    assert noop_returns[1:] == [
        'error: calling "tools/call": E002: noop limit reached. '
        'The earlier calls are already recorded, so do not call this tool again.',
        # Once the first rejection stops offering the tool, a call from memory is refused as withdrawn.
        "Tool 'safeoutputs_noop' is no longer available, so it wasn't run.",
    ]
    assert noop_offered == [True, True, False, False]


@pytest.mark.parametrize(
    ('noop_in_reserve', 'offered_last', 'probe_return'),
    [
        (True, set[str](), "Tool 'safeoutputs_probe' is no longer available, so it wasn't run."),
        (False, {'safeoutputs_probe'}, 'nothing new'),
    ],
)
async def test_noop_in_the_time_reserve_leaves_the_model_no_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    noop_in_reserve: bool,
    offered_last: set[str],
    probe_return: str,
) -> None:
    """After a `noop` posted in the time reserve, no tool is offered and a call from memory is answered.

    A `noop` before the reserve leaves the reserve's safe outputs offered, also after gh-aw rejects a second
    `noop` inside the reserve.
    """
    monkeypatch.setenv('GITHUB_WORKFLOW', 'Pydantic AI Streaming Resilience Sweep')
    sink = tmp_path / 'safeoutputs.jsonl'
    monkeypatch.setenv('GH_AW_SAFE_OUTPUTS', str(sink))
    seconds_left = cli.RUN_TIME_RESERVE_SECS + (-1 if noop_in_reserve else 60)
    monkeypatch.setattr(cli, '_run_seconds_left', lambda: seconds_left)
    offered: list[set[str]] = []
    probe_returns: list[str] = []

    def noop(message: str) -> str:
        if sink.exists():
            error = McpError(code=-32602, message='calling "tools/call": E002: noop limit reached')
            raise ModelRetry(str(error)) from error
        sink.write_text(json.dumps({'type': 'noop', 'message': message}) + '\n')
        return 'ok'

    def probe() -> str:
        return 'nothing new'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal seconds_left
        offered.append({tool_def.name for tool_def in info.function_tools})
        probe_returns.extend(
            str(part.content)
            for part in messages[-1].parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'safeoutputs_probe'
        )
        if len(offered) == 1:
            return ModelResponse(parts=[ToolCallPart('safeoutputs_noop', {'message': 'nothing to report'})])
        seconds_left = cli.RUN_TIME_RESERVE_SECS - 1
        if len(offered) == 2:
            return ModelResponse(parts=[ToolCallPart('safeoutputs_noop', {'message': 'still nothing'})])
        if not probe_returns:
            return ModelResponse(parts=[ToolCallPart('safeoutputs_probe', {})])
        return ModelResponse(parts=[TextPart('done')])

    safe_outputs = FunctionToolset([noop, probe]).prefixed('safeoutputs')
    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        result = await agent.run('Sweep', toolsets=[safe_outputs], usage_limits=UsageLimits(request_limit=400))
    assert result.output == 'done'
    assert probe_returns == [probe_return]
    assert len(offered) == 4
    assert offered[-1] == offered_last


async def test_attention_request_limit_is_enforced_and_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Attention keeps read-only tools and reports its smaller request budget."""
    monkeypatch.setenv('GITHUB_WORKFLOW', cli.ATTENTION_WORKFLOW)
    monkeypatch.setenv('GH_AW_SAFE_OUTPUTS', str(tmp_path / 'safeoutputs.jsonl'))
    offered: list[set[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        offered.append({tool.name for tool in info.function_tools})
        # Called from memory in the last tenth too, where it is refused without running.
        return ModelResponse(parts=[ToolCallPart('list_files', {'path': '.'})])

    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        exit_code = await run_headless(
            text='Keep investigating',
            settings=Settings(request_limit=cli.run_request_limit(), code_mode=False),
            store=SettingsStore(tmp_path / 'clai2.db'),
            project=ProjectSettings(),
            agent=agent,
        )
    assert exit_code == 1
    # The last tenth of the 50 requests offers only safe-output tools, and this run has none. Its refused calls
    # run out of retries on the last request, which reports the request limit all the same.
    assert offered == [{'read_file', 'list_files', 'grep'}] * 45 + [set()] * 5
    result_lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith('{')]
    assert len(result_lines) == 1
    assert result_lines[0]['provider_health']['failure'] == {'kind': 'request_limit'}
    assert workflow.result_metadata['provider_health'] == result_lines[0]['provider_health']


async def test_request_limit_after_safe_output_preserves_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last allowed request can publish the output without a further model call."""
    sink = tmp_path / 'safeoutputs.jsonl'
    sink.write_text('{"type":"submit_pull_request_review"}\n')
    monkeypatch.setenv('GH_AW_SAFE_OUTPUTS', str(sink))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=[ToolCallPart('list_files', {'path': '.'})])

    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        result = await agent.run('Finish after publication', usage_limits=UsageLimits(request_limit=1))
    assert result.output == 'Request limit reached after the safe output was emitted'
    assert result.usage.requests == 1


async def test_checkout_guidance_stays_out_of_system_instructions(tmp_path: Path) -> None:
    """File traversal supplies checkout guidance without promoting its trust."""
    guidance = 'Checkout-specific convention with a unique marker'
    (tmp_path / 'AGENTS.md').write_text(guidance)
    (tmp_path / 'source.py').write_text('value = 1\n')
    requests = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal requests
        requests += 1
        assert guidance not in (info.instructions or '')
        if requests == 1:
            return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'source.py'})])
        assert any(
            isinstance(message, ModelRequest)
            and any(isinstance(part, UserPromptPart) and guidance in str(part.content) for part in message.parts)
            for message in messages
        )
        return ModelResponse(parts=[TextPart('Reviewed using the checkout convention')])

    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        result = await agent.run('Review the checkout')
    assert result.output == 'Reviewed using the checkout convention'
    assert requests == 2


async def test_attention_snapshot_read_does_not_load_checkout_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attention reads its candidate snapshot without importing repository guidance."""
    monkeypatch.setenv('GITHUB_WORKFLOW', cli.ATTENTION_WORKFLOW)
    guidance = 'Repository guidance outside the Attention candidate snapshot'
    (tmp_path / 'AGENTS.md').write_text(guidance)
    (tmp_path / 'attention-candidates.json').write_text('{"candidates": []}')
    sink = tmp_path / 'safeoutputs.jsonl'
    sink.write_text('{"type":"noop"}\n')
    monkeypatch.setenv('GH_AW_SAFE_OUTPUTS', str(sink))
    requests = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal requests
        requests += 1
        assert guidance not in (info.instructions or '')
        assert guidance not in str(messages)
        if requests == 1:
            return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'attention-candidates.json'})])
        return ModelResponse(parts=[TextPart('No candidates to triage')])

    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        result = await agent.run('Read the Attention candidate snapshot')
    assert result.output == 'No candidates to triage'
    assert requests == 2


async def test_deadline_reports_time_limit_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A positive deadline cancels an active headless stream and reports its cause."""
    budget = 1234
    monkeypatch.setattr(cli, 'run_timeout_secs', lambda: budget)
    loop = asyncio.get_running_loop()
    original_call_later = loop.call_later
    callbacks: list[Callable[[], object]] = []
    stream_stopped = False

    def schedule(
        delay: float, callback: Callable[..., object], *args: object, context: Context | None = None
    ) -> asyncio.TimerHandle:
        if delay == budget:
            callbacks.append(partial(callback, *args))
            return loop.call_at(loop.time() + budget, callback, *args, context=context)
        return original_call_later(delay, callback, *args, context=context)

    monkeypatch.setattr(loop, 'call_later', schedule)

    async def pending_response(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        nonlocal stream_stopped
        assert len(callbacks) == 1
        callbacks[0]()
        try:
            await asyncio.Future()
        finally:
            stream_stopped = True
        yield 'Unreachable'

    agent = workflow.build_agent()
    with agent.override(model=FunctionModel(stream_function=pending_response)):
        result = await run_headless(
            text='Investigate',
            settings=Settings(request_limit=400, code_mode=False),
            store=SettingsStore(tmp_path / 'clai2.db'),
            project=ProjectSettings(),
            agent=agent,
        )
    assert result == 1
    assert stream_stopped
    result_lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith('{')]
    assert len(result_lines) == 1
    assert result_lines[0]['provider_health']['failure'] == {'kind': 'time_limit'}
    assert workflow.result_metadata['provider_health'] == result_lines[0]['provider_health']


async def test_workflow_finished_names_the_provider_failure(capfire: CaptureLogfire) -> None:
    """A provider budget limit ends the run with its failure kind, HTTP status and error code in `Workflow finished`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        raise ModelHTTPError(
            402,
            'deepseek-v4.1-flash-fast',
            # `AsyncOpenAI._make_status_error` unwraps `{"error": {...}}` before attaching `body` to `ModelHTTPError`.
            {'code': 'key_budget_exceeded', 'message': 'Key budget exceeded', 'type': 'api_error'},
        )

    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)), pytest.raises(ModelHTTPError):
        await agent.run('Review', usage_limits=UsageLimits(request_limit=400))
    [finished] = [span for span in capfire.exporter.exported_spans_as_dict() if span['name'] == 'Workflow finished']
    fields = ('outcome', 'failure_kind', 'http_status', 'provider_error_code')
    assert {field: finished['attributes'][field] for field in fields} == {
        'outcome': 'error',
        'failure_kind': 'plan_limit',
        'http_status': 402,
        'provider_error_code': 'key_budget_exceeded',
    }


@pytest.fixture
def agent_spans() -> Iterator[InMemorySpanExporter]:
    """Every agent's spans, instrumented as `cli.configure_observability` instruments a workflow run."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))
    yield exporter
    Agent.instrument_all(False)


@pytest.mark.parametrize('chunks_before_cutoff', [0, 1])
async def test_run_budget_marks_the_spans_it_cuts_off(
    chunks_before_cutoff: int, agent_spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run budget's cancellation marks the run and its cut-off request as timed out."""
    budget = 1234
    monkeypatch.setattr(cli, 'run_timeout_secs', lambda: budget)
    loop = asyncio.get_running_loop()
    original_call_later = loop.call_later
    expire: list[Callable[[], object]] = []

    def schedule(
        delay: float, callback: Callable[..., object], *args: object, context: Context | None = None
    ) -> asyncio.TimerHandle:
        if delay == budget:
            expire.append(partial(callback, *args))
        return original_call_later(delay, callback, *args, context=context)

    monkeypatch.setattr(loop, 'call_later', schedule)

    async def cut_off(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        for _ in range(chunks_before_cutoff):
            yield 'partial'
        expire[0]()
        await asyncio.Future[None]()
        yield 'Unreachable'

    async def drain(ctx: RunContext[None], events: AsyncIterable[object]) -> None:
        async for _ in events:
            pass

    agent = workflow.build_agent()
    with agent.override(model=FunctionModel(stream_function=cut_off)), pytest.raises(cli.RunTimeLimitExceeded):
        await agent.run('Investigate', event_stream_handler=drain)
    outcomes = [
        (
            (span.attributes or {}).get('gen_ai.operation.name'),
            span.status.status_code.name,
            (span.attributes or {}).get('error.type'),
        )
        for span in agent_spans.get_finished_spans()
        if 'gen_ai.operation.name' in (span.attributes or {})
    ]
    assert sorted(outcomes, key=repr) == [('chat', 'ERROR', 'timeout'), ('invoke_agent', 'ERROR', 'timeout')]


async def test_root_run_span_records_the_whole_runs_usage(agent_spans: InMemorySpanExporter) -> None:
    """The root span totals the delegate's requests, which `gen_ai.aggregated_usage.*` leaves out."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if cli.SUBAGENT_INSTRUCTIONS in (info.instructions or ''):
            return ModelResponse(parts=[TextPart('found')])
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('Task', {'description': 'probe', 'prompt': 'look'})])

    agent = workflow.build_agent()
    with agent.override(model=streaming_model(respond)):
        await agent.run('Review', usage_limits=UsageLimits(request_limit=400))
    spans = agent_spans.get_finished_spans()
    [root] = [span for span in spans if span.parent is None]
    chats = [span.attributes or {} for span in spans if span.name.startswith('chat')]
    root_attributes = root.attributes or {}
    # Two root requests and the delegate's one.
    assert root_attributes['gh_aw.total_usage.requests'] == len(chats) == 3
    assert root_attributes['gh_aw.total_usage.input_tokens'] == sum(
        int(str(chat['gen_ai.usage.input_tokens'])) for chat in chats
    )
    assert root_attributes['gh_aw.total_usage.output_tokens'] == sum(
        int(str(chat['gen_ai.usage.output_tokens'])) for chat in chats
    )


async def test_tool_retry_is_reported_as_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    """The pinned runtime reports a tool retry as a `RetryPromptPart`, which gh-aw must not read as success."""
    with warnings.catch_warnings():
        # `main` deprecates the part the pinned runtime still emits.
        warnings.simplefilter('ignore', PydanticAIDeprecationWarning)
        retry = RetryPromptPart(content='Validation failed', tool_name='Bash', tool_call_id='c1')  # pyright: ignore[reportDeprecated]

    async def events() -> AsyncIterator[FunctionToolResultEvent]:
        # The pinned runtime types `part` as `ToolReturnPart | RetryPromptPart`; `main` dropped the latter.
        yield FunctionToolResultEvent(part=retry)  # pyright: ignore[reportArgumentType]

    ctx: RunContext[object] = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    await cli._stream_events(ctx, events())  # pyright: ignore[reportPrivateUsage]
    [line] = capsys.readouterr().out.splitlines()
    assert json.loads(line)['message']['content'][0]['is_error'] is True


async def test_cancelled_delegate_preserves_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Usage already reported by a cancelled delegate reaches its parent."""

    async def cancelled_run(*args: object, usage: RunUsage, **kwargs: object) -> None:
        del args, kwargs
        usage.incr(RunUsage(requests=3, input_tokens=23, output_tokens=9, cache_read_tokens=4, cache_write_tokens=2))
        raise asyncio.CancelledError

    monkeypatch.setattr(cli.Agent, 'run', cancelled_run)
    usage = RunUsage()
    ctx: RunContext[object] = RunContext(deps=None, model=TestModel(), usage=usage)
    with pytest.raises(asyncio.CancelledError):
        await cli.task(ctx, 'Read source', 'Investigate a focused question')
    assert usage == RunUsage(requests=3, input_tokens=23, output_tokens=9, cache_read_tokens=4, cache_write_tokens=2)


@pytest.mark.parametrize('summary_fails', [False, True])
async def test_compaction_retains_the_exact_workflow_task(monkeypatch: pytest.MonkeyPatch, summary_fails: bool) -> None:
    """Neither a summary nor its failure can erase Pax's original task."""
    monkeypatch.setattr(cli, 'COMPACTION_TRIGGER_CHARS', 1)
    task = ModelRequest(parts=[UserPromptPart('Required verdict, target and safe-output constraints')])
    messages: list[ModelMessage] = [task, *[ModelResponse(parts=[TextPart('Evidence ' * 100)]) for _ in range(20)]]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        if summary_fails:
            raise RuntimeError('Summary unavailable')
        return ModelResponse(parts=[TextPart('Condensed evidence')])

    usage = RunUsage()
    ctx: RunContext[object] = RunContext(deps=None, model=FunctionModel(respond), usage=usage)
    compacted = await cli.compact_history(ctx, messages, preserve_prompt=True)
    assert compacted[0] is task
    assert len(compacted) < len(messages)
    assert compacted[-cli.COMPACTION_KEEP_RECENT :] == messages[-cli.COMPACTION_KEEP_RECENT :]


async def test_compaction_fallback_resumes_at_the_tail_after_the_task(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed summary keeps the task, then the tail; the response after the task would precede another response."""
    monkeypatch.setattr(cli, 'COMPACTION_TRIGGER_CHARS', 1)
    task = ModelRequest(parts=[UserPromptPart('Review the pull request')])
    messages: list[ModelMessage] = [task]
    for i in range(12):
        messages += [
            ModelResponse(parts=[TextPart(f'Evidence {i}')]),
            ModelRequest(parts=[UserPromptPart(f'Next {i}')]),
        ]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        raise RuntimeError('Summary unavailable')

    ctx: RunContext[object] = RunContext(deps=None, model=FunctionModel(respond), usage=RunUsage())
    compacted = await cli.compact_history(ctx, messages, preserve_prompt=True)
    assert compacted == [task, *messages[-cli.COMPACTION_KEEP_RECENT :]]
    assert isinstance(compacted[1], ModelResponse)


def test_workflow_model_resolves_openai_chat_deepseek(monkeypatch: pytest.MonkeyPatch) -> None:
    """`openai-chat:deepseek-*` resolves to `OpenAIChatModel` with `DeepSeekProvider` and the AWF proxy base URL."""
    monkeypatch.setenv('OPENAI_BASE_URL', 'http://host.docker.internal:10000/v1')
    monkeypatch.setenv('OPENAI_API_KEY', 'awf-copilot-proxy')
    monkeypatch.setattr(workflow, '_model', None)
    monkeypatch.setattr(workflow, '_model_id', None)
    context: ModelResolutionContext[object] = ModelResolutionContext(agent=Agent(), deps=None)

    model = workflow.workflow_model(context, 'openai-chat:deepseek-v4.1-flash-fast')

    assert isinstance(model, OpenAIChatModel)
    assert isinstance(model._provider, DeepSeekProvider)  # pyright: ignore[reportPrivateUsage]
    assert model.model_name == 'deepseek-v4.1-flash-fast'
    assert model.base_url == 'http://host.docker.internal:10000/v1/'
    assert model.profile.get('supports_thinking') is True
    assert model.profile.get('thinking_enabled_by_default') is True
    assert model.profile.get('openai_chat_thinking_field') == 'reasoning_content'
    assert workflow.workflow_model(context, 'openai-chat:deepseek-v4.1-flash-fast') is model
    with pytest.raises(ValueError, match='cannot change its configured model'):
        workflow.workflow_model(context, 'openai-chat:other-model')
    with pytest.raises(ValueError, match='cannot change its configured model'):
        workflow.workflow_model(context, 'anthropic:deepseek-v4.1-flash-fast')


def test_workflow_model_resolves_non_deepseek_openai_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-DeepSeek `openai-chat:` models use `OpenAICompatibleProvider`."""
    monkeypatch.setenv('OPENAI_BASE_URL', 'http://host.docker.internal:10000/v1')
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setattr(workflow, '_model', None)
    monkeypatch.setattr(workflow, '_model_id', None)
    context: ModelResolutionContext[object] = ModelResolutionContext(agent=Agent(), deps=None)

    model = workflow.workflow_model(context, 'openai-chat:qwen/qwen3-coder')

    assert isinstance(model, OpenAIChatModel)
    assert isinstance(model._provider, OpenAICompatibleProvider)  # pyright: ignore[reportPrivateUsage]
    assert model.model_name == 'qwen/qwen3-coder'
    assert model.base_url == 'http://host.docker.internal:10000/v1/'


def test_workflow_model_still_accepts_anthropic_and_rejects_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """`anthropic:` remains supported and unrecognized providers raise `ValueError`."""
    monkeypatch.setenv('ANTHROPIC_BASE_URL', 'http://host.docker.internal:10001')
    monkeypatch.setattr(workflow, '_model', None)
    monkeypatch.setattr(workflow, '_model_id', None)
    context: ModelResolutionContext[object] = ModelResolutionContext(agent=Agent(), deps=None)

    model = workflow.workflow_model(context, 'anthropic:claude-sonnet-4-6')
    assert isinstance(model, AnthropicModel)
    assert model.model_name == 'claude-sonnet-4-6'

    monkeypatch.setattr(workflow, '_model', None)
    monkeypatch.setattr(workflow, '_model_id', None)
    with pytest.raises(ValueError, match='expects an `openai-chat:` or `anthropic:` model ID'):
        workflow.workflow_model(context, 'google-gla:gemini-2.5-pro')
