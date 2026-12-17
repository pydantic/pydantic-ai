"""Tests for the AWS Lambda durability capability."""

from __future__ import annotations

import asyncio
import gc
import re
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace
from typing import Any, assert_type

import pytest
from aws_durable_execution_sdk_python import (
    DurableContext,
    durable_execution,  # pyright: ignore[reportUnknownVariableType]
)
from aws_durable_execution_sdk_python.config import Duration, StepConfig, StepSemantics
from aws_durable_execution_sdk_python.exceptions import (
    DurableExecutionsError,
    ExecutionError,
    NonDeterministicExecutionError,
    SerDesError,
    SuspendExecution,
)
from aws_durable_execution_sdk_python.retries import RetryDecision, RetryPresets
from aws_durable_execution_sdk_python.serdes import DEFAULT_JSON_SERDES
from inline_snapshot import snapshot
from logfire.testing import CaptureLogfire
from opentelemetry.sdk.metrics.export import ExponentialHistogramDataPoint, HistogramDataPoint
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext, RunUsage
from pydantic_ai._run_context import get_current_run_context
from pydantic_ai.capabilities import (
    AbstractCapability,
    BatchModelRequests,
    Instrumentation,
    ModelFallback,
    NativeCompaction,
    durable_operation,
)
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelAPIError,
    ModelEmptyResponseError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelRetry,
    UserError,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    BinaryContent,
    FunctionToolCallEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseOrigin,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    ToolReturn,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import DeferredToolRequests, ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.toolsets.external import ExternalToolset
from pydantic_ai_harness import CodeMode
from pydantic_ai_harness.aws_lambda import (
    AWSLambdaDurability,
    _bridge,  # pyright: ignore[reportPrivateUsage]
    _operation_backend,
    durable_agent_handler,
    run_durable,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ...batch_utils import FAST_BATCH_SETTINGS, SlowBatchTestModel
from .._background_job import BackgroundJobModel
from .conftest import FakeDurableContext
from .test_aws_lambda_mcp import FakeMCPToolset


def tool_then_text(tool_name: str = 'act', args: dict[str, Any] | None = None) -> FunctionModel:
    """A model that calls `tool_name` once, then answers."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name, args or {})])
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(model_fn)


def build_agent(tool: Any, *, output_type: Any = None, **kwargs: Any) -> Agent[Any, Any]:
    extra = {'output_type': output_type} if output_type is not None else {}
    agent = Agent(tool_then_text(), name='a', capabilities=[AWSLambdaDurability(**kwargs)], **extra)
    tool.__name__ = 'act'
    agent.tool_plain(tool)
    return agent


def user_prompts(messages: list[ModelMessage]) -> list[str]:
    """The text of every user prompt in `messages`, in order."""
    return [
        part.content
        for message in messages
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


class TestDurableRun:
    def test_checkpoints_model_and_tool_steps(self) -> None:
        agent = build_agent(lambda: 'sunny')
        ctx = FakeDurableContext()

        result = run_durable(lambda: agent.run('go'), context=ctx)

        assert result.output == 'done'
        assert ctx.step_names == [
            'a__model.request',
            'a__function_toolset__<agent>.call_tool:act',
            'a__model.request',
        ]
        assert ctx.failed == []

    def test_resume_serves_completed_steps_from_checkpoints(self) -> None:
        calls: list[str] = []

        def tool() -> str:
            calls.append('tool')
            return 'sunny'

        agent = build_agent(tool)
        first = FakeDurableContext()
        run_durable(lambda: agent.run('go'), context=first)
        assert calls == ['tool']

        resumed = FakeDurableContext(journal=first.operations)
        result = run_durable(lambda: agent.run('go'), context=resumed)

        assert result.output == 'done'
        # No step body ran again: the model was not called and the tool did not re-execute.
        assert resumed.invoked == []
        assert calls == ['tool']

    def test_transparent_outside_a_durable_handler(self) -> None:
        agent = build_agent(lambda: 'sunny')

        result = agent.run_sync('go')

        assert result.output == 'done'

    def test_steps_run_on_the_handler_thread(self) -> None:
        agent = build_agent(lambda: 'sunny')
        ctx = FakeDurableContext()
        handler_thread = threading.get_ident()

        run_durable(lambda: agent.run('go'), context=ctx)

        assert {op.thread_id for op in ctx.operations} == {handler_thread}

    def test_agent_error_propagates_to_the_handler(self) -> None:
        def tool() -> str:
            raise RuntimeError('boom')

        agent = build_agent(tool)
        ctx = FakeDurableContext()

        with pytest.raises(RuntimeError, match='boom'):
            run_durable(lambda: agent.run('go'), context=ctx)

        assert [op.status for op in ctx.failed] == ['failed']

    def test_in_flight_is_refused_in_handler_level_code(self) -> None:
        """Lambda identifies each step by the order it starts in, so no work can run alongside the run."""
        errors: list[str] = []

        class StartsWork(AbstractCapability[None]):
            async def before_run(self, ctx: RunContext[None]) -> None:
                with pytest.raises(UserError) as exc_info:
                    _ = ctx.in_flight
                errors.append(str(exc_info.value))

        agent = Agent(TestModel(), name='a', deps_type=type(None), capabilities=[StartsWork(), AWSLambdaDurability()])

        run_durable(lambda: agent.run('go'), context=FakeDurableContext())

        assert errors == snapshot(
            [
                '`ctx.in_flight` is not supported in AWS Lambda runs yet: AWS Lambda identifies each recorded step by the order it starts in, so on recovery work running alongside the run could start its steps in a different order and read the recorded result of another step (see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work in the tool call itself instead.'
            ]
        )


class TestDurableAgentHandler:
    def test_runs_async_handler(self) -> None:
        agent = Agent(TestModel(custom_output_text='done'), name='a', capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        @durable_agent_handler
        async def handler(event: dict[str, str], context: _bridge.DurableStepContext) -> str:
            result = await agent.run(event['prompt'])
            return result.output

        assert handler({'prompt': 'go'}, ctx) == 'done'
        assert ctx.step_names == ['a__model.request']

    def test_keeps_the_handler_context_type(self) -> None:
        """The documented handler annotates `context: DurableContext`, which a decorator typed for the
        structural `DurableStepContext` alone would reject under a type checker."""

        @durable_agent_handler
        async def handler(event: dict[str, Any], context: DurableContext) -> str:
            raise NotImplementedError

        @durable_agent_handler(cancel_timeout=30)
        async def parameterized(event: dict[str, Any], context: DurableContext) -> str:
            raise NotImplementedError

        assert_type(handler, Callable[[Any, DurableContext], str])
        assert_type(parameterized, Callable[[Any, DurableContext], str])

    def test_parameterized_form_passes_cancel_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        received: list[float] = []

        def fake_run_durable(agent_run: Any, *, context: _bridge.DurableStepContext, cancel_timeout: float) -> str:
            del context
            received.append(cancel_timeout)
            return asyncio.run(agent_run())

        monkeypatch.setattr(_bridge, 'run_durable', fake_run_durable)

        @durable_agent_handler(cancel_timeout=30)
        async def handler(event: object, context: _bridge.DurableStepContext) -> str:
            del event, context
            return 'handler result'

        assert handler({}, FakeDurableContext()) == 'handler result'
        assert received == [30]

    def test_wrong_decorator_order_is_rejected(self) -> None:
        async def handler(event: object, context: object) -> None:
            """Stub used only to verify decorator composition."""

        sdk_wrapped = durable_execution(handler)
        with pytest.raises(
            UserError,
            match=r'`@durable_execution` must be the outermost decorator.*synchronous handler should call `run_durable`',
        ):
            durable_agent_handler(sdk_wrapped)  # pyright: ignore[reportCallIssue, reportArgumentType]

    def test_multiple_agent_runs_share_one_handler_invocation(self) -> None:
        first = Agent(TestModel(custom_output_text='one'), name='first', capabilities=[AWSLambdaDurability()])
        second = Agent(TestModel(custom_output_text='two'), name='second', capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        @durable_agent_handler
        async def handler(event: object, context: _bridge.DurableStepContext) -> tuple[str, str]:
            del event, context
            first_result = await first.run('go')
            second_result = await second.run('go')
            return first_result.output, second_result.output

        assert handler({}, ctx) == ('one', 'two')
        assert ctx.step_names == ['first__model.request', 'second__model.request']


class TestCapabilityOperation:
    def test_per_run_operation_the_agent_did_not_bind_is_refused(self) -> None:
        class Recorder(AbstractCapability[object]):
            id = 'recorder'

            @durable_operation('record')
            async def record(self, ctx: RunContext[object]) -> None:  # pragma: no cover
                pass

        agent = Agent(TestModel(), name='a', capabilities=[AWSLambdaDurability()])

        with pytest.raises(UserError, match=r'not supported when .* not bind: Recorder'):
            run_durable(lambda: agent.run('go', capabilities=[Recorder()]), context=FakeDurableContext())

    def test_operation_is_journaled_and_replayed_without_rerunning_handler(self) -> None:
        class Contributor(AbstractCapability[Any]):
            id = 'contributor'

            def __init__(self) -> None:
                self.calls = 0

            async def before_run(self, ctx: RunContext[Any]) -> None:
                await self.record(ctx, 'value')

            @durable_operation('record')
            async def record(self, ctx: RunContext[Any], value: str) -> str:
                self.calls += 1
                return value

        contributor = Contributor()
        agent = Agent(
            TestModel(custom_output_text='done'),
            name='a',
            capabilities=[contributor, AWSLambdaDurability()],
        )

        first = FakeDurableContext()
        run_durable(lambda: agent.run('go'), context=first)

        assert first.step_names[0] == 'a__capability__contributor.record'
        assert contributor.calls == 1

        resumed = FakeDurableContext(journal=first.operations)
        result = run_durable(lambda: agent.run('go'), context=resumed)

        assert result.output == 'done'
        assert resumed.invoked == []
        assert contributor.calls == 1

    def test_operation_called_from_a_tool_runs_inside_the_tool_step(self) -> None:
        class Contributor(AbstractCapability[Any]):
            id = 'contributor'

            def __init__(self) -> None:
                self.calls = 0

            @durable_operation('fetch')
            async def fetch(self, ctx: RunContext[Any]) -> str:
                self.calls += 1
                return 'fetched'

            def get_toolset(self) -> FunctionToolset[Any]:
                toolset = FunctionToolset[Any](id=self.id)

                @toolset.tool
                async def act(ctx: RunContext[Any]) -> str:
                    return await self.fetch(ctx)

                return toolset

        contributor = Contributor()
        agent = Agent(tool_then_text(), name='a', capabilities=[contributor, AWSLambdaDurability()])

        first = FakeDurableContext()
        result = run_durable(lambda: agent.run('go'), context=first)

        assert result.output == 'done'
        assert not [name for name in first.step_names if name is not None and '__capability__' in name]
        assert contributor.calls == 1

        resumed = FakeDurableContext(journal=first.operations)
        result = run_durable(lambda: agent.run('go'), context=resumed)

        assert result.output == 'done'
        assert resumed.invoked == []
        assert contributor.calls == 1

    def test_operation_receives_base_step_config(self) -> None:
        class Contributor(AbstractCapability[Any]):
            id = 'contributor'

            async def before_run(self, ctx: RunContext[Any]) -> None:
                await self.record(ctx)

            @durable_operation('record')
            async def record(self, ctx: RunContext[Any]) -> None:
                pass

        agent = Agent(
            TestModel(custom_output_text='done'),
            name='a',
            capabilities=[
                Contributor(),
                AWSLambdaDurability(step_config={'step_semantics': StepSemantics.AT_MOST_ONCE_PER_RETRY}),
            ],
        )
        ctx = FakeDurableContext()

        run_durable(lambda: agent.run('go'), context=ctx)

        operation = next(op for op in ctx.operations if op.name == 'a__capability__contributor.record')
        assert operation.config is not None
        assert operation.config.step_semantics is StepSemantics.AT_MOST_ONCE_PER_RETRY


class TestControlFlowSignals:
    """Control-flow signals must cross a step as values, not as step failures.

    A step body that raises is recorded as failed and retried, so an approval request or a
    deferred call would be retried and then fail the execution instead of pausing the run.
    """

    def test_approval_required_pauses_the_run(self) -> None:
        def tool() -> str:
            raise ApprovalRequired

        agent = build_agent(tool, output_type=[str, DeferredToolRequests])
        ctx = FakeDurableContext()

        result = run_durable(lambda: agent.run('go'), context=ctx)

        assert isinstance(result.output, DeferredToolRequests)
        assert len(result.output.approvals) == 1
        assert ctx.failed == []

    def test_call_deferred_pauses_the_run(self) -> None:
        def tool() -> str:
            raise CallDeferred

        agent = build_agent(tool, output_type=[str, DeferredToolRequests])
        ctx = FakeDurableContext()

        result = run_durable(lambda: agent.run('go'), context=ctx)

        assert isinstance(result.output, DeferredToolRequests)
        assert len(result.output.calls) == 1
        assert ctx.failed == []

    def test_model_retry_is_not_a_step_failure(self) -> None:
        def tool() -> str:
            raise ModelRetry('try again')

        agent = build_agent(tool)
        ctx = FakeDurableContext()

        result = run_durable(lambda: agent.run('go'), context=ctx)

        assert result.output == 'done'
        assert ctx.failed == []


class TestToolResultSerialization:
    """A tool result is checkpointed through the SDK serializer, so it must round-trip."""

    def test_tool_return_object(self) -> None:
        agent = build_agent(lambda: ToolReturn(return_value='ok', content='extra'))
        ctx = FakeDurableContext()

        result = run_durable(lambda: agent.run('go'), context=ctx)

        assert result.output == 'done'
        assert ctx.failed == []

    def test_binary_content(self) -> None:
        agent = build_agent(lambda: BinaryContent(data=b'\x89PNG', media_type='image/png'))
        ctx = FakeDurableContext()

        result = run_durable(lambda: agent.run('go'), context=ctx)

        assert result.output == 'done'
        assert ctx.failed == []

    def test_non_serializable_tool_result_fails_without_retry(self) -> None:
        agent = build_agent(lambda: object())
        ctx = FakeDurableContext()

        with pytest.raises(ExecutionError, match='Unable to serialize unknown type'):
            run_durable(lambda: agent.run('go'), context=ctx)

        assert len(ctx.failed) == 1

    def test_fake_records_result_serialization_failure(self) -> None:
        ctx = FakeDurableContext()

        # SDK 1.x wraps the failure in `ExecutionError`; SDK 2.0+ raises `SerDesError`.
        with pytest.raises(
            (ExecutionError, SerDesError), match=r'Serialization failed for id: operation|Unsupported type'
        ):
            ctx.step(lambda _: object(), name='non-serializable')

        assert len(ctx.failed) == 1
        assert ctx.failed[0].name == 'non-serializable'


class TestCrashMidRunRetry:
    def test_run_identity_is_stable_across_resume(self) -> None:
        seen: list[tuple[str | None, str | None]] = []
        agent = Agent(tool_then_text(), name='a', capabilities=[AWSLambdaDurability()])

        @agent.tool
        def act(ctx: RunContext[object]) -> str:
            seen.append((ctx.run_id, ctx.conversation_id))
            return 'sunny'

        def invoke(context: FakeDurableContext) -> list[tuple[str, str]]:
            # Two `run_durable` calls in one invocation, as a synchronous handler makes them.
            results = [run_durable(lambda: agent.run('go'), context=context) for _ in range(2)]
            return [(result.run_id, result.conversation_id) for result in results]

        first = FakeDurableContext()
        before = invoke(first)
        # Resume after the first run's tool step: it replays, so only the steps after it run again.
        resumed = FakeDurableContext(journal=first.operations[:2])
        after = invoke(resumed)

        assert after == before
        assert seen == [before[0], before[1], after[1]]
        assert before[0] != before[1]

    def test_completed_model_step_is_reused_while_the_failed_tool_reruns(self) -> None:
        tool_calls: list[int] = []

        def tool() -> str:
            tool_calls.append(1)
            if len(tool_calls) == 1:
                raise RuntimeError('transient')
            return 'sunny'

        agent = build_agent(tool)

        first = FakeDurableContext()
        with pytest.raises(RuntimeError, match='transient'):
            run_durable(lambda: agent.run('go'), context=first)
        assert first.step_names == ['a__model.request', 'a__function_toolset__<agent>.call_tool:act']

        # Resume from the completed prefix: the model step replays, the failed tool runs again.
        resumed = FakeDurableContext(journal=first.operations[:1])
        result = run_durable(lambda: agent.run('go'), context=resumed)

        assert result.output == 'done'
        # The first model request came from the checkpoint; only the second one ran.
        assert resumed.invoked == ['a__function_toolset__<agent>.call_tool:act', 'a__model.request']
        assert len(tool_calls) == 2


class TestStepConfig:
    def test_base_config_is_applied_to_every_step(self) -> None:
        agent = build_agent(lambda: 'sunny', step_config={'step_semantics': StepSemantics.AT_MOST_ONCE_PER_RETRY})
        ctx = FakeDurableContext()

        run_durable(lambda: agent.run('go'), context=ctx)

        configs = [op.config for op in ctx.operations]
        assert all(c is not None and c.step_semantics is StepSemantics.AT_MOST_ONCE_PER_RETRY for c in configs)

    def test_base_config_accepts_valid_retry_strategy_and_serdes(self) -> None:
        capability = AWSLambdaDurability(
            step_config={'retry_strategy': RetryPresets.none(), 'serdes': DEFAULT_JSON_SERDES}
        )

        assert capability is not None

    def test_per_tool_metadata_overrides_the_base_config_key_by_key(self) -> None:
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain(metadata={'aws_lambda': {'step_semantics': StepSemantics.AT_MOST_ONCE_PER_RETRY}})
        def act() -> str:
            return 'sunny'

        agent = Agent(tool_then_text(), name='a', toolsets=[toolset], capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        run_durable(lambda: agent.run('go'), context=ctx)

        tool_op = next(op for op in ctx.operations if op.name == 'a__function_toolset__tools.call_tool:act')
        assert tool_op.config is not None
        assert tool_op.config.step_semantics is StepSemantics.AT_MOST_ONCE_PER_RETRY

    def test_metadata_false_runs_the_tool_inline(self) -> None:
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain(metadata={'aws_lambda': False})
        def act() -> str:
            return 'sunny'

        agent = Agent(tool_then_text(), name='a', toolsets=[toolset], capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        run_durable(lambda: agent.run('go'), context=ctx)

        assert ctx.step_names == ['a__model.request', 'a__model.request']

    def test_unknown_config_key_is_rejected_at_construction(self) -> None:
        with pytest.raises(UserError, match="Unknown 'aws_lambda' step config key 'retries'"):
            AWSLambdaDurability(step_config={'retries': 3})

    @pytest.mark.parametrize(
        ('key', 'value', 'expected'),
        [
            ('retry_strategy', 3, 'a callable or None'),
            ('step_semantics', 'at-least-once', 'StepSemantics'),
            ('serdes', 3, 'SerDes or None'),
        ],
    )
    def test_wrong_base_config_value_type_is_rejected_at_construction(
        self, key: str, value: object, expected: str
    ) -> None:
        with pytest.raises(
            UserError,
            match=rf"Invalid 'aws_lambda' step config value for '{key}': expected {expected}, got",
        ):
            AWSLambdaDurability(step_config={key: value})

    def test_new_sdk_step_config_field_passes_through_unvalidated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def future_step_config(**config: Any) -> object:
            config.pop('timeout')
            return StepConfig(**config)

        monkeypatch.setattr(
            _operation_backend,
            '_STEP_CONFIG_FIELDS',
            _operation_backend._STEP_CONFIG_FIELDS | {'timeout'},  # pyright: ignore[reportPrivateUsage]
        )
        monkeypatch.setattr(_operation_backend, 'StepConfig', future_step_config)

        capability = AWSLambdaDurability(step_config={'timeout': 30.0})

        assert capability is not None

    def test_unknown_per_tool_config_key_is_rejected(self) -> None:
        toolset = FunctionToolset[object](id='tools')
        toolset.add_function(act, metadata={'aws_lambda': {'retries': 3}})

        agent = Agent(tool_then_text(), name='a', toolsets=[toolset], capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        with pytest.raises(UserError, match="Unknown 'aws_lambda' step config key 'retries'"):
            run_durable(lambda: agent.run('go'), context=ctx)

    def test_wrong_per_tool_config_value_type_is_rejected(self) -> None:
        toolset = FunctionToolset[object](id='tools')
        toolset.add_function(act, metadata={'aws_lambda': {'step_semantics': 'at-least-once'}})

        agent = Agent(tool_then_text(), name='a', toolsets=[toolset], capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        with pytest.raises(
            UserError,
            match="Invalid 'aws_lambda' step config value for 'step_semantics': expected StepSemantics, got str",
        ):
            run_durable(lambda: agent.run('go'), context=ctx)

    def test_non_mapping_per_tool_config_is_rejected(self) -> None:
        toolset = FunctionToolset[object](id='tools')
        toolset.add_function(act, metadata={'aws_lambda': 'invalid'})

        agent = Agent(tool_then_text(), name='a', toolsets=[toolset], capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        with pytest.raises(UserError, match=r'expected a dict .* or `False`, got str'):
            run_durable(lambda: agent.run('go'), context=ctx)

    def test_non_string_per_tool_config_key_is_rejected(self) -> None:
        """A pydantic `ValidationError` from a tool call is treated as invalid arguments and sent to
        the model, so a malformed config must surface as a `UserError` instead."""
        toolset = FunctionToolset[object](id='tools')
        toolset.add_function(act, metadata={'aws_lambda': {1: 2}})

        agent = Agent(tool_then_text(), name='a', toolsets=[toolset], capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        with pytest.raises(
            UserError, match="Tool 'act' has invalid 'aws_lambda' metadata: step config keys must be strings"
        ):
            run_durable(lambda: agent.run('go'), context=ctx)


def _rate_limited(retry_after: float | None) -> ModelHTTPError:
    return ModelHTTPError.for_category(
        ModelRateLimitError, status_code=429, model_name='test-model', retry_after=retry_after
    )


def _failed_model_step(
    error: Exception, *, step_config: Mapping[str, object] | None = None
) -> tuple[Callable[[Exception, int], RetryDecision], Exception]:
    """The retry strategy the model step that failed with `error` was given, and the error the SDK hands it."""

    def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise error

    agent = Agent(FunctionModel(fail), name='a', capabilities=[AWSLambdaDurability(step_config=step_config)])
    ctx = FakeDurableContext()
    with pytest.raises(ModelAPIError):
        run_durable(lambda: agent.run('go'), context=ctx)
    [operation] = ctx.failed
    assert operation.name == 'a__model.request'
    assert operation.config is not None and operation.config.retry_strategy is not None
    assert isinstance(operation.error, Exception)
    return operation.config.retry_strategy, operation.error


class TestRetryAfter:
    """A model step's retry waits the `retry_after` a model error asked for, as the SDK's timed suspension."""

    @pytest.mark.parametrize(
        ('retry_after', 'step_config', 'delay'),
        [
            pytest.param(30.0, None, 30, id='retry-after'),
            pytest.param(0.5, None, 1, id='rounded-up-to-whole-seconds'),
            # A wait that asks for none still waits the SDK's minimum of a second.
            pytest.param(0.0, None, 1, id='at-least-a-second'),
            # The SDK's default strategy waits at most a minute, so the wait is capped at a minute.
            pytest.param(1000.0, None, 60, id='capped-at-a-minute'),
            # A strategy that waits longer than a minute raises the cap to its own delay.
            pytest.param(
                1000.0,
                {'retry_strategy': RetryPresets.fixed(Duration.from_minutes(2))},
                120,
                id='capped-at-the-strategys-delay',
            ),
        ],
    )
    def test_retry_waits_the_model_errors_retry_after(
        self, retry_after: float, step_config: Mapping[str, object] | None, delay: int
    ) -> None:
        strategy, error = _failed_model_step(_rate_limited(retry_after), step_config=step_config)

        assert strategy(error, 1) == RetryDecision.retry(Duration(seconds=delay))

    def test_strategy_still_decides_whether_to_retry(self) -> None:
        strategy, error = _failed_model_step(_rate_limited(30.0), step_config={'retry_strategy': RetryPresets.none()})

        assert strategy(error, 1) == RetryDecision.no_retry()

    def test_error_without_retry_after_keeps_the_strategys_delay(self) -> None:
        strategy, error = _failed_model_step(
            _rate_limited(None), step_config={'retry_strategy': RetryPresets.fixed(Duration(seconds=7))}
        )

        assert strategy(error, 1) == RetryDecision.retry(Duration(seconds=7))

    def test_tool_steps_keep_their_strategy_delay(self) -> None:
        agent = build_agent(lambda: 'sunny', step_config={'retry_strategy': RetryPresets.fixed(Duration(seconds=7))})
        ctx = FakeDurableContext()

        run_durable(lambda: agent.run('go'), context=ctx)

        configs = {operation.name: operation.config for operation in ctx.operations}
        tool_config = configs['a__function_toolset__<agent>.call_tool:act']
        assert tool_config is not None and tool_config.retry_strategy is not None
        assert tool_config.retry_strategy(_rate_limited(30.0), 1) == RetryDecision.retry(Duration(seconds=7))
        model_config = configs['a__model.request']
        assert model_config is not None and model_config.retry_strategy is not None
        assert model_config.retry_strategy(_rate_limited(30.0), 1) == RetryDecision.retry(Duration(seconds=30))


class _ApplicationModelError(ModelHTTPError):
    """A model error class an application defines, which only Pydantic AI's own classes are rebuilt as."""


class _Out(BaseModel):
    x: int


def _answer_out(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'x': 1})])


def _falling_back_agent(primary: FunctionModel) -> Agent[None, _Out]:
    """An agent whose model request falls back to `backup` on the error `primary` fails with."""
    return Agent(
        primary,
        name='a',
        output_type=_Out,
        capabilities=[ModelFallback('backup'), AWSLambdaDurability(models={'backup': FunctionModel(_answer_out)})],
    )


class TestModelErrorsAcrossSteps:
    """A model step's error reaches workflow code with its own class, though the SDK fails the step with its own
    error that keeps only the message; and a request a retry can't fix isn't retried (#13318)."""

    def test_unsupported_feature_falls_back_without_a_retry(self) -> None:
        """A model whose profile can't serve Tool Output raises `ModelFeatureUnsupportedError` in its step, which
        fails once and reaches `ModelFallback` as itself."""
        agent = _falling_back_agent(
            FunctionModel(_answer_out, model_name='primary', profile=ModelProfile(supports_tools=False))
        )
        ctx = FakeDurableContext(sdk_failures=True)

        result = run_durable(lambda: agent.run('go'), context=ctx)

        assert result.output == _Out(x=1)
        assert ctx.retry_decisions == [('a__model.request', 1, False)]
        [failed] = ctx.failed
        assert not isinstance(failed.error, ModelAPIError)

    def test_rejected_request_fails_once_and_replays_as_itself(self) -> None:
        def reject(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError.for_category(
                ModelRequestRejectedError, status_code=400, model_name='primary', body={'error': 'bad request'}
            )

        agent = Agent(FunctionModel(reject), name='a', capabilities=[AWSLambdaDurability()])
        first = FakeDurableContext(sdk_failures=True)
        with pytest.raises(ModelRequestRejectedError) as raised:
            run_durable(lambda: agent.run('go'), context=first)
        assert first.retry_decisions == [('a__model.request', 1, False)]
        assert isinstance(raised.value, ModelHTTPError)
        assert (raised.value.status_code, raised.value.body) == (400, {'error': 'bad request'})

        # A replay serves the failed step from its checkpoint and raises the same error.
        resumed = FakeDurableContext(journal=first.operations, sdk_failures=True)
        with pytest.raises(ModelRequestRejectedError):
            run_durable(lambda: agent.run('go'), context=resumed)
        assert resumed.invoked == []

    def test_retried_server_error_falls_back_once_retries_run_out(self) -> None:
        def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError(500, 'primary')

        ctx = FakeDurableContext(sdk_failures=True)

        result = run_durable(lambda: _falling_back_agent(FunctionModel(unavailable)).run('go'), context=ctx)

        assert result.output == _Out(x=1)
        # The SDK's default strategy retries five times, and then the step fails with the server error.
        assert ctx.retry_decisions == [('a__model.request', attempt, attempt < 6) for attempt in range(1, 7)]

    @pytest.mark.parametrize(
        'error',
        [
            pytest.param(ModelHTTPError(500, 'primary', body=b'\xff'), id='unencodable-body'),
            pytest.param(_ApplicationModelError(500, 'primary'), id='application-defined-class'),
        ],
    )
    def test_error_that_cant_cross_fails_as_the_sdks_error(self, error: ModelHTTPError) -> None:
        def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise error

        agent = Agent(
            FunctionModel(fail),
            name='a',
            capabilities=[AWSLambdaDurability(step_config={'retry_strategy': RetryPresets.none()})],
        )
        with pytest.raises(DurableExecutionsError) as raised:
            run_durable(lambda: agent.run('go'), context=FakeDurableContext(sdk_failures=True))
        assert str(raised.value) == str(error)

    def test_unusable_response_crosses_without_its_body(self) -> None:
        def empty(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelEmptyResponseError('primary', 'The model returned an empty response.', body={'completion': 'x'})

        agent = Agent(FunctionModel(empty), name='a', capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext(sdk_failures=True)
        with pytest.raises(ModelEmptyResponseError) as raised:
            run_durable(lambda: agent.run('go'), context=ctx)
        # The SDK records and shows the failed step's message, which leaves the response body out, as `str()` does.
        assert raised.value.body is None
        [failed] = ctx.failed
        assert 'completion' not in str(failed.error)
        assert ctx.retry_decisions == [('a__model.request', 1, False)]

    def test_compaction_error_crosses_as_itself(self) -> None:
        """A model error from a compaction step, which isn't timed like a request's, crosses as itself too."""

        class RejectingCompaction(FunctionModel):
            async def compact_messages(
                self, request_context: ModelRequestContext, *, instructions: str | None = None
            ) -> ModelResponse:
                raise ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary')

        model = RejectingCompaction(_answer_out, profile=ModelProfile(supports_compaction_on_demand=True))
        agent = Agent(model, name='a', capabilities=[NativeCompaction(), AWSLambdaDurability()])
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('Hello')]),
            ModelResponse(parts=[TextPart('Hello!')]),
        ]
        ctx = FakeDurableContext(sdk_failures=True)

        with pytest.raises(ModelRequestRejectedError):
            run_durable(lambda: agent.run('go', message_history=history, compact=True), context=ctx)
        assert ctx.retry_decisions == [('a__model.compact_messages', 1, False)]

    def test_stream_through_a_fallback_model_fails_as_itself(self) -> None:
        """A stream a `FallbackModel` candidate failed after output reaches the run as the model error, still marked as
        having streamed, so `ModelFallback` doesn't fall back from it and its usage counts, even through the SDK's
        step error."""
        answered: list[str] = []

        async def backup(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            answered.append('backup')  # pragma: no cover - a stream that produced output isn't fallen back from
            yield 'from backup'  # pragma: no cover

        async def primary(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
            yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args='{"x": ')}
            raise ModelHTTPError(500, 'primary')

        async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
            async for _ in stream:
                pass

        agent = Agent(
            FallbackModel(FunctionModel(stream_function=primary, model_name='primary')),
            name='a',
            deps_type=type(None),
            output_type=_Out,
            capabilities=[
                ModelFallback('backup'),
                AWSLambdaDurability(
                    models={'backup': FunctionModel(stream_function=backup, model_name='backup')},
                    event_stream_handler=handler,
                    step_config={'retry_strategy': RetryPresets.none()},
                ),
            ],
        )
        usage = RunUsage()

        with pytest.raises(ModelHTTPError):
            run_durable(lambda: agent.run('go', usage=usage), context=FakeDurableContext(sdk_failures=True))
        assert answered == []
        assert usage.requests == 1

    def test_user_retry_strategy_sees_the_model_error(self) -> None:
        seen: list[type[Exception]] = []

        def strategy(error: Exception, attempts_made: int) -> RetryDecision:
            seen.append(type(error))
            return RetryDecision.no_retry()

        def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError(500, 'primary')

        agent = Agent(
            FunctionModel(unavailable),
            name='a',
            capabilities=[AWSLambdaDurability(step_config={'retry_strategy': strategy})],
        )
        with pytest.raises(ModelHTTPError):
            run_durable(lambda: agent.run('go'), context=FakeDurableContext(sdk_failures=True))
        assert seen == [ModelHTTPError]


class TestNesting:
    """A nested durable run cannot make progress: the handler thread is blocked servicing the
    outer step, so it cannot service the inner one. Both entry points reject it rather than hang.
    """

    def test_nested_agent_run_is_rejected_instead_of_deadlocking(self) -> None:
        inner = Agent(TestModel(), name='inner', capabilities=[AWSLambdaDurability()])

        async def act() -> str:
            return str((await inner.run('nested')).output)

        agent = Agent(tool_then_text(), name='a', capabilities=[AWSLambdaDurability()])
        agent.tool_plain(act)
        ctx = FakeDurableContext()

        with pytest.raises(UserError, match='from inside another AWS Lambda durable step'):
            run_durable(lambda: agent.run('go'), context=ctx)

    def test_run_durable_inside_a_running_loop_is_rejected(self) -> None:
        inner = Agent(TestModel(), name='inner', capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        async def act() -> str:
            return str(run_durable(lambda: inner.run('nested'), context=ctx).output)

        agent = Agent(tool_then_text(), name='a', capabilities=[AWSLambdaDurability()])
        agent.tool_plain(act)

        with pytest.raises(UserError, match='cannot be called from a running event loop'):
            run_durable(lambda: agent.run('go'), context=ctx)


def act() -> str:
    return 'sunny'


class TestBinding:
    def test_engine_spec_declares_how_handler_code_runs(self) -> None:
        """Handler code replays against its checkpoints on an ordinary loop.

        Not a VCR test: the spec is a static declaration that involves no provider request for a cassette to cover.
        """
        spec = AWSLambdaDurability.engine_spec
        assert (spec.replays_orchestrator_code, spec.thread_wakeable_loop) == (True, True)
        assert spec._records_unit_failures is True  # pyright: ignore[reportPrivateUsage]

    def test_binding_does_not_mutate_the_template_capability(self) -> None:
        capability = AWSLambdaDurability()

        agent = Agent('test', name='a', capabilities=[capability])
        bound = AWSLambdaDurability.from_agent(agent)

        assert capability.agent is None
        assert capability.default_model_id is None
        assert bound is not None
        assert bound.agent is agent
        assert bound.default_model_id == 'test'

    def test_agent_without_a_name_is_rejected(self) -> None:
        with pytest.raises(UserError, match='unique `name`'):
            Agent(TestModel(), capabilities=[AWSLambdaDurability()])

    def test_capability_name_overrides_the_agent_name(self) -> None:
        agent = Agent(tool_then_text(), name='a', capabilities=[AWSLambdaDurability(name='custom')])
        agent.tool_plain(act)
        ctx = FakeDurableContext()

        run_durable(lambda: agent.run('go'), context=ctx)

        assert ctx.step_names[0] == 'custom__model.request'

    def test_model_id_is_folded_into_the_step_name(self) -> None:
        extra = TestModel(custom_output_text='from extra')
        agent = Agent(tool_then_text(), name='a', capabilities=[AWSLambdaDurability(models={'extra': extra})])
        agent.tool_plain(act)
        ctx = FakeDurableContext()

        run_durable(lambda: agent.run('go', model='extra'), context=ctx)

        assert ctx.step_names[0] == 'a__model.request.extra'


class TestEventStreamHandler:
    def test_agent_events_are_checkpointed(self) -> None:
        seen: list[AgentStreamEvent] = []

        async def handler(ctx: RunContext[object], stream: Any) -> None:
            async for event in stream:
                seen.append(event)

        # An event stream handler makes the run stream, so use a model that supports streaming.
        agent = Agent(TestModel(), name='a', capabilities=[AWSLambdaDurability(event_stream_handler=handler)])
        agent.tool_plain(act)
        ctx = FakeDurableContext()

        run_durable(lambda: agent.run('go'), context=ctx)

        assert 'a__model.request_stream' in ctx.step_names
        assert 'a__event_stream_handler' in ctx.step_names
        assert seen

    def test_retried_model_step_supersedes_the_partial_response(self) -> None:
        class RetryingContext(FakeDurableContext):
            def step(
                self, func: Callable[[Any], Any], name: str | None = None, config: StepConfig | None = None
            ) -> Any:
                def run(step_context: object) -> Any:
                    try:
                        return func(step_context)
                    except ConnectionError:
                        return func(SimpleNamespace(attempt=2))

                return super().step(run, name, config)

        origins: list[ModelResponseOrigin] = []

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            if not origins:
                yield 'Hel'
                raise ConnectionError('stream interrupted')
            yield 'Hello'

        async def collect(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
            async for event in events:
                if isinstance(event, PartStartEvent):
                    assert event.origin is not None
                    origins.append(event.origin)

        agent = Agent(
            FunctionModel(stream_function=stream),
            name='retried_stream',
            deps_type=type(None),
            capabilities=[AWSLambdaDurability(event_stream_handler=collect)],
        )
        assert run_durable(lambda: agent.run('hi'), context=RetryingContext()).output == 'Hello'
        first, second = origins
        assert (first.execution_attempt, second.execution_attempt) == (1, 2)
        assert first.response_id == second.response_id
        assert second.supersedes(first)

    @staticmethod
    def _fallback_agent(*, fail_after_output: bool, answered: list[str]) -> Agent[object, str]:
        async def primary(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            if fail_after_output:
                yield 'partial'
            raise ModelAPIError('primary', 'stream broke')

        async def backup(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            answered.append('backup')
            yield 'from backup'

        async def handler(ctx: RunContext[object], stream: Any) -> None:
            async for _event in stream:
                pass

        return Agent(
            FunctionModel(stream_function=primary, model_name='primary'),
            deps_type=object,
            name='a',
            capabilities=[
                ModelFallback('backup'),
                AWSLambdaDurability(
                    models={'backup': FunctionModel(stream_function=backup, model_name='backup')},
                    event_stream_handler=handler,
                ),
            ],
        )

    def test_stream_failing_after_output_does_not_fall_back(self) -> None:
        """A stream that fails after producing output in its step is raised, not fallen back from, and its usage counts.

        The step delivers the output to the event handler before the run sees the stream, as outside durable
        execution, where only a stream that fails before its first event falls back.
        """
        answered: list[str] = []
        agent = self._fallback_agent(fail_after_output=True, answered=answered)
        usage = RunUsage()

        with pytest.raises(ModelAPIError, match='stream broke'):
            run_durable(lambda: agent.run('go', usage=usage), context=FakeDurableContext())

        assert answered == []
        assert usage == RunUsage(input_tokens=50, output_tokens=1, requests=1)

    def test_stream_failing_before_output_falls_back(self) -> None:
        """A stream that fails before producing any output still falls back to the next model."""
        answered: list[str] = []
        agent = self._fallback_agent(fail_after_output=False, answered=answered)

        result = run_durable(lambda: agent.run('go'), context=FakeDurableContext())

        assert result.output == 'from backup'
        assert answered == ['backup']


class TestCoverageOfRemainingPaths:
    def test_sync_tool_calling_run_durable_is_rejected(self) -> None:
        """A sync tool runs on a worker thread with the handler's context copied, so there is no
        running loop but the bridge is still active."""
        inner = Agent(TestModel(), name='inner', capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        def act() -> str:
            return str(run_durable(lambda: inner.run('nested'), context=ctx).output)

        agent = Agent(tool_then_text(), name='a', capabilities=[AWSLambdaDurability()])
        agent.tool_plain(act)

        with pytest.raises(UserError, match='already active on this thread'):
            run_durable(lambda: agent.run('go'), context=ctx)

    def test_concurrent_run_durable_calls_from_different_threads_are_rejected(self) -> None:
        start = threading.Barrier(2)
        run_started = threading.Event()
        rejected = threading.Event()
        release = threading.Event()
        results: list[str] = []
        errors: list[BaseException] = []

        async def hold_run() -> str:
            run_started.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
            return 'done'

        def invoke() -> None:
            start.wait(timeout=5)
            try:
                results.append(run_durable(hold_run, context=FakeDurableContext()))
            except BaseException as exc:
                errors.append(exc)
                rejected.set()

        threads = [threading.Thread(target=invoke) for _ in range(2)]
        for thread in threads:
            thread.start()
        assert run_started.wait(timeout=5)
        assert rejected.wait(timeout=5)
        release.set()
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive()

        assert results == ['done']
        assert len(errors) == 1
        assert isinstance(errors[0], UserError)
        assert 'another thread' in str(errors[0])

    def test_process_guard_is_released_after_a_failed_run(self) -> None:
        async def fail() -> None:
            raise RuntimeError('boom')

        with pytest.raises(RuntimeError, match='boom'):
            run_durable(fail, context=FakeDurableContext())

        assert run_durable(lambda: asyncio.sleep(0, result='recovered'), context=FakeDurableContext()) == 'recovered'

    def test_toolsets_without_a_durable_wrapper_pass_through(self) -> None:
        external = ExternalToolset[object]([ToolDefinition(name='remote')], id='ext')
        agent = Agent(tool_then_text(), name='a', toolsets=[external], capabilities=[AWSLambdaDurability()])
        agent.tool_plain(act)
        ctx = FakeDurableContext()

        run_durable(lambda: agent.run('go'), context=ctx)

        assert 'a__function_toolset__<agent>.call_tool:act' in ctx.step_names

    def test_a_string_model_default_keeps_one_step_name(self) -> None:
        """The default model carries its own name as provenance; the suffix is suppressed so the
        default keeps a single step name."""
        agent = Agent('test', name='a', capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        run_durable(lambda: agent.run('go'), context=ctx)

        assert ctx.step_names == ['a__model.request']

    def test_a_model_instance_default_keeps_one_step_name(self) -> None:
        """The twin of the string case, by a different route. An agent built from a `Model`
        instance leaves `ModelRequestContext.model_id` unset, so there is no provenance string to
        compare against and the base resolves the id through its model registry -- which already
        answers `None` for the agent's own model. The name is short because nothing named it, not
        because the suffix was suppressed."""
        model = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')]))
        agent = Agent(model, name='a', capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        run_durable(lambda: agent.run('go'), context=ctx)

        assert ctx.step_names == ['a__model.request']

    def test_cancel_suspended_response_is_checkpointed(self) -> None:
        # The model returns a suspended response, the agent re-issues it as a continuation, the
        # continuation fails, and the graph tears the suspended job down via
        # `cancel_suspended_response`, which is itself checkpointed.
        cancelled: list[ModelResponse] = []

        class CancellableModel(FunctionModel):
            async def cancel_suspended_response(self, response: ModelResponse) -> None:
                cancelled.append(response)

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not any(m.parts and getattr(m, 'state', None) == 'suspended' for m in messages):
                return ModelResponse(parts=[TextPart(content='partial')], state='suspended')
            raise RuntimeError('continuation failed')

        agent = Agent(CancellableModel(fn, model_name='fn'), name='a', capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()

        with pytest.raises(RuntimeError, match='continuation failed'):
            run_durable(lambda: agent.run('go'), context=ctx)

        assert len(cancelled) == 1
        assert 'a__model.cancel_suspended_response' in ctx.step_names


def shutdown(loop: asyncio.AbstractEventLoop, owner: threading.Thread | None = None) -> None:
    """Stop a bridge loop and wait for its owning thread to finish closing it.

    Bridge loops close themselves on their owning thread after `run_forever()` exits, so pass
    `owner` for those: the helper stops the loop and joins it, because closing from the test
    thread would race the thread's own close and double-close the loop. Foreign loops have no
    owning thread, so the helper closes those directly.
    """
    if not loop.is_closed() and loop.is_running():
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            assert loop.is_closed()
    if owner is not None:
        owner.join(timeout=READINESS_WAIT_TIMEOUT)
        assert not owner.is_alive()
    if not loop.is_closed():
        loop.close()


def hold_cancel_until_unwinding(
    loop: asyncio.AbstractEventLoop, unwinding: threading.Event, monkeypatch: pytest.MonkeyPatch
) -> threading.Event:
    """Send the handler's cancel of an abandoned run only once the run has started unwinding.

    The handler thread replies to the suspended step and then sends the cancel, which can reach
    the loop before or after the run resumes. Holding it, as a handler thread that lags the loop on
    a busy runner does, means it always finds the run still unwinding instead of interrupting it
    before its cleanup starts. The returned event says the hold happened: a renamed cancel callback
    would slip past it and bring the race back.
    """
    schedule = loop.call_soon_threadsafe
    held = threading.Event()

    def hold(callback: Callable[..., object], *args: Any) -> asyncio.Handle:
        if callback.__name__ == 'cancel_and_notify':
            assert unwinding.wait(timeout=READINESS_WAIT_TIMEOUT)
            held.set()
        return schedule(callback, *args)

    monkeypatch.setattr(loop, 'call_soon_threadsafe', hold)
    return held


class TestBridgeFailureModes:
    """Regressions for ways the bridge could strand the handler thread or swallow SDK control flow."""

    @pytest.mark.parametrize('close_first', [False, True], ids=['closing', 'closed'])
    def test_shutdown_waits_for_the_thread_that_closes_the_loop(
        self, monkeypatch: pytest.MonkeyPatch, close_first: bool
    ) -> None:
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        loop = loops.get()
        thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert thread is not None
        closing = threading.Event()
        release_close = threading.Event()
        close = loop.close
        join = thread.join

        def close_on_owner() -> None:
            assert threading.current_thread() is thread, 'Only the owning thread may close the loop'
            if close_first:
                close()
            closing.set()
            assert release_close.wait(timeout=READINESS_WAIT_TIMEOUT)
            if not close_first:
                close()

        def join_after_close_starts(timeout: float | None = None) -> None:
            assert closing.wait(timeout=READINESS_WAIT_TIMEOUT)
            release_close.set()
            join(timeout=timeout)

        monkeypatch.setattr(loop, 'close', close_on_owner)
        monkeypatch.setattr(thread, 'join', join_after_close_starts)
        try:
            loop.call_soon_threadsafe(loop.stop)
            assert closing.wait(timeout=READINESS_WAIT_TIMEOUT)
            shutdown(loop, owner=thread)
            assert not thread.is_alive()
            assert loop.is_closed()
        finally:
            release_close.set()
            join(timeout=READINESS_WAIT_TIMEOUT)

    def test_shutdown_handles_the_owner_closing_before_the_stop_request(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        loop = loops.get()
        thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert thread is not None
        request_stop = loop.call_soon_threadsafe

        def request_stop_after_close(callback: Callable[[], None]) -> asyncio.Handle:
            request_stop(loop.stop)
            thread.join(timeout=READINESS_WAIT_TIMEOUT)
            assert not thread.is_alive()
            assert loop.is_closed()
            return request_stop(callback)

        monkeypatch.setattr(loop, 'call_soon_threadsafe', request_stop_after_close)
        try:
            shutdown(loop, owner=thread)
            assert not thread.is_alive()
            assert loop.is_closed()
        finally:
            shutdown(loop, owner=thread)

    def test_a_cancelled_step_operation_fails_the_step(self) -> None:
        """`Task.exception()` raises for a cancelled task, so a naive done-callback would strand the
        handler thread inside `context.step(...)` until the function timed out. The cancellation also
        has to reach the SDK as an ordinary `Exception`: a `BaseException` skips its step failure
        handling and crashes the invocation."""

        def act() -> str:
            raise asyncio.CancelledError('inner cancel')

        agent = build_agent(act)
        ctx = FakeDurableContext()

        step = 'a__function_toolset__<agent>.call_tool:act'
        with pytest.raises(RuntimeError, match=re.escape(f'Durable step {step!r} was cancelled')):
            run_durable(lambda: agent.run('go'), context=ctx)

        assert [op.name for op in ctx.failed] == [step]

    def test_sdk_control_flow_propagates_out_of_the_handler(self) -> None:
        """`SuspendExecution` and friends are `BaseException`s the SDK raises so user code cannot
        catch them. Routing one into the agent loop would turn a suspension into a failure."""

        class Suspend(BaseException):
            pass

        class SuspendingContext(FakeDurableContext):
            def step(self, func, name=None, config=None):  # type: ignore[no-untyped-def]
                if name is not None and 'call_tool' in name:
                    raise Suspend('retry scheduled')
                return super().step(func, name=name, config=config)

        agent = build_agent(act)
        ctx = SuspendingContext()

        with pytest.raises(Suspend):
            run_durable(lambda: agent.run('go'), context=ctx)

    def test_a_dead_agent_loop_fails_the_step_instead_of_blocking_forever(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A step body blocks the handler thread on a result only the agent loop can deliver. If
        that loop stops, nothing will ever resolve it, and an unconditional wait would hang until
        Lambda timed the function out with an opaque error. Steps can legitimately run for minutes,
        so the wait polls for the loop's liveness rather than imposing a deadline of its own."""
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(_bridge, '_agent_loop', loops)
        monkeypatch.setattr(_bridge, '_LOOP_LIVENESS_POLL_SECONDS', 0.05)

        step_tasks: list[asyncio.Task[Any]] = []

        async def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            # Stop the loop from inside the step body, then let the step finish: the done-callback that
            # would resolve the handler thread's future is queued for an iteration that never runs. A
            # step left pending would be destroyed by a garbage collection, possibly on another thread,
            # and unwinding it there raises in whichever test is running by then.
            task = asyncio.current_task()
            assert task is not None
            step_tasks.append(task)
            asyncio.get_running_loop().stop()
            return ModelResponse(parts=[TextPart('never delivered')])

        agent = Agent(FunctionModel(model_fn), name='a', capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext()
        dead = loops.get()

        with pytest.raises(_bridge.AgentLoopGone, match='agent event loop stopped'):
            run_durable(lambda: agent.run('go'), context=ctx, cancel_timeout=0.05)

        assert dead.is_closed()
        (step_task,) = step_tasks
        assert step_task.done()

    @pytest.mark.filterwarnings('ignore::pytest.PytestUnraisableExceptionWarning')
    def test_an_agent_loop_closed_before_step_scheduling_fails_instead_of_blocking(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(_bridge, '_agent_loop', loops)

        class CloseBeforeBodyContext(FakeDurableContext):
            def step(self, func, name=None, config=None):  # type: ignore[no-untyped-def]
                loop = loops.get()
                thread = loops._thread  # pyright: ignore[reportPrivateUsage]
                assert thread is not None
                loop.call_soon_threadsafe(loop.stop)
                thread.join(timeout=5)
                assert loop.is_closed()
                return super().step(func, name=name, config=config)

        with pytest.raises(_bridge.AgentLoopGone, match='agent event loop stopped'):
            run_durable(lambda: build_agent(act).run('go'), context=CloseBeforeBodyContext(), cancel_timeout=0.05)

        gc.collect()

    def test_a_step_that_outlasts_the_liveness_poll_keeps_waiting(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The poll interval is not a deadline. A step that runs longer than it simply keeps
        waiting, because the loop that owes it a result is still there to deliver one."""
        monkeypatch.setattr(_bridge, '_LOOP_LIVENESS_POLL_SECONDS', 0.01)

        async def act() -> str:
            await asyncio.sleep(0.05)
            return 'sunny'

        agent = build_agent(act)
        ctx = FakeDurableContext()

        result = run_durable(lambda: agent.run('go'), context=ctx)

        assert result.output == 'done'

    def test_a_scheduled_run_that_never_starts_fails_and_closes_its_loop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(_bridge, '_agent_loop', loops)
        monkeypatch.setattr(_bridge, '_LOOP_START_TIMEOUT_SECONDS', 0.05)
        loop = loops.get()
        loop_thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert loop_thread is not None
        blocking = threading.Event()
        blocker_started = threading.Event()

        def block_loop() -> None:
            blocker_started.set()
            blocking.wait(timeout=5)

        loop.call_soon_threadsafe(block_loop)
        assert blocker_started.wait(timeout=5)

        with pytest.raises(_bridge.AgentLoopGone, match='did not start the scheduled run'):
            run_durable(lambda: build_agent(act).run('go'), context=FakeDurableContext())

        blocking.set()
        loop_thread.join(timeout=5)
        assert loop.is_closed()
        assert not loop_thread.is_alive()

    @pytest.mark.filterwarnings('ignore::pytest.PytestUnraisableExceptionWarning')
    def test_an_unwind_that_outlives_the_cancel_timeout_closes_the_retired_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The loop is shared across warm invocations, so a run abandoned by a suspension is
        cancelled before the handler returns. When that unwind does not finish in time, the loop is
        given up rather than reused, so the next invocation cannot inherit its loop-bound state."""
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(_bridge, '_agent_loop', loops)
        monkeypatch.setattr(_bridge, '_RETIRED_LOOP_GRACE_SECONDS', 0.05)

        class Suspend(BaseException):
            pass

        class SuspendingContext(FakeDurableContext):
            def step(self, func, name=None, config=None):  # type: ignore[no-untyped-def]
                raise Suspend('retry scheduled')

        cleanup_reached = threading.Event()
        abandoned_runs: list[asyncio.Task[Any]] = []

        async def run_with_slow_cleanup() -> str:
            try:
                return await agent.run('go')  # type: ignore[return-value]
            finally:
                task = asyncio.current_task()
                assert task is not None
                abandoned_runs.append(task)
                cleanup_reached.set()
                # Refuse cancellation past the retirement deadline. The loop must still stop at
                # the grace deadline rather than letting this abandoned run continue indefinitely.
                while True:
                    try:
                        await asyncio.sleep(10)
                    except asyncio.CancelledError:
                        continue

        agent = build_agent(act)
        abandoned = loops.get()
        abandoned_thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert abandoned_thread is not None
        retire = loops.retire

        def retire_once_cleaning_up(loop: asyncio.AbstractEventLoop, task: asyncio.Task[Any] | None) -> None:
            # The 0.05s grace bounds a cleanup that refuses to finish, not the unwind that reaches
            # it: a loop thread descheduled for longer than the grace would stop the loop before the
            # run's `finally` starts. Retire once the cleanup is running, as a handler thread that
            # lags the loop does.
            assert cleanup_reached.wait(timeout=READINESS_WAIT_TIMEOUT)
            retire(loop, task)

        monkeypatch.setattr(loops, 'retire', retire_once_cleaning_up)

        with pytest.raises(Suspend):
            run_durable(run_with_slow_cleanup, context=SuspendingContext(), cancel_timeout=0.01)

        # The handler returned while the abandoned run still holds `abandoned`, so the next
        # invocation must not be handed that loop.
        replacement = loops.get()
        replacement_thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert replacement_thread is not None
        assert replacement is not abandoned

        # The thread closes the loop and then exits, so wait for the exit rather than the close.
        abandoned_thread.join(timeout=READINESS_WAIT_TIMEOUT)
        assert not abandoned_thread.is_alive()
        assert abandoned.is_closed()
        # The cleanup was still refusing to finish, so the grace deadline is what stopped the loop.
        (abandoned_run,) = abandoned_runs
        assert not abandoned_run.done()
        # Drop this test's references to the pending run so the `gc.collect()` below destroys it here, rather
        # than logging `Task was destroyed but it is pending!` into whichever test collects it next.
        abandoned_runs.clear()
        del abandoned_run
        shutdown(replacement, owner=replacement_thread)
        gc.collect()

    def test_a_cleanup_still_running_at_the_grace_deadline_finishes_on_the_retired_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """At the grace deadline the retirement cancels a cleanup that is still running, and the
        retired loop keeps running until that cancellation has been delivered. A cleanup that
        honours it finishes on the loop's own thread instead of being left pending on a closed loop."""
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(_bridge, '_agent_loop', loops)
        monkeypatch.setattr(_bridge, '_RETIRED_LOOP_GRACE_SECONDS', 0.05)

        class Suspend(BaseException):
            pass

        class SuspendingContext(FakeDurableContext):
            def step(self, func, name=None, config=None):  # type: ignore[no-untyped-def]
                raise Suspend('retry scheduled')

        unwinding = threading.Event()
        abandoned_runs: list[asyncio.Task[Any]] = []
        cleanup_threads: list[threading.Thread] = []

        agent = build_agent(act)

        async def run_with_slow_cleanup() -> str:
            try:
                return await agent.run('go')  # type: ignore[return-value]
            finally:
                task = asyncio.current_task()
                assert task is not None
                abandoned_runs.append(task)
                unwinding.set()
                # Outlive the handler's cancel and the grace period: only the retirement's cancel
                # at the grace deadline ends this cleanup.
                with suppress(asyncio.CancelledError):
                    await asyncio.Event().wait()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleanup_threads.append(threading.current_thread())

        retired = loops.get()
        thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert thread is not None
        cancel_held = hold_cancel_until_unwinding(retired, unwinding, monkeypatch)

        with pytest.raises(Suspend):
            run_durable(run_with_slow_cleanup, context=SuspendingContext(), cancel_timeout=0.01)

        assert cancel_held.is_set()
        thread.join(timeout=READINESS_WAIT_TIMEOUT)
        assert not thread.is_alive()
        assert retired.is_closed()
        assert cleanup_threads == [thread]
        assert [run.done() for run in abandoned_runs] == [True]

    def test_an_unwind_that_finishes_within_the_cancel_timeout_keeps_the_loop_warm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The budget is for the unwind; a cleanup that finishes in time does not cost the next
        invocation its warm loop, unlike one that runs past it."""
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(_bridge, '_agent_loop', loops)

        class Suspend(BaseException):
            pass

        class SuspendingContext(FakeDurableContext):
            def step(self, func, name=None, config=None):  # type: ignore[no-untyped-def]
                raise Suspend('retry scheduled')

        unwinding = threading.Event()
        cleanup_finished = threading.Event()

        agent = build_agent(act)

        async def run_with_quick_cleanup() -> str:
            try:
                return await agent.run('go')  # type: ignore[return-value]
            finally:
                unwinding.set()
                # The cleanup finishes as soon as the handler's cancel reaches it.
                with suppress(asyncio.CancelledError):
                    await asyncio.Event().wait()
                cleanup_finished.set()

        warm = loops.get()
        thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert thread is not None
        cancel_held = hold_cancel_until_unwinding(warm, unwinding, monkeypatch)

        with pytest.raises(Suspend):
            run_durable(run_with_quick_cleanup, context=SuspendingContext(), cancel_timeout=READINESS_WAIT_TIMEOUT)

        assert cancel_held.is_set()
        assert cleanup_finished.wait(timeout=READINESS_WAIT_TIMEOUT)
        # The unwind beat the budget, so the loop is still the one the next invocation gets.
        assert loops.get() is warm
        assert not warm.is_closed()
        assert thread.is_alive()
        shutdown(warm, owner=thread)
        gc.collect()

    def test_retirement_drains_cleanup_scheduled_when_the_main_task_finishes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(_bridge, '_agent_loop', loops)
        unwinding = threading.Event()
        retiring = asyncio.Event()
        cleanup_finished = threading.Event()

        class Suspend(BaseException):
            pass

        class SuspendingContext(FakeDurableContext):
            def step(self, func, name=None, config=None):  # type: ignore[no-untyped-def]
                raise Suspend('retry scheduled')

        async def delayed_cleanup() -> None:
            await asyncio.sleep(0.02)
            cleanup_finished.set()

        agent = build_agent(act)

        async def abandoned_run() -> str:
            try:
                return await agent.run('go')  # type: ignore[return-value]
            finally:
                unwinding.set()
                # Outlive the cancel budget: finish only once the retirement is waiting on this run.
                with suppress(asyncio.CancelledError):
                    await asyncio.Event().wait()
                await retiring.wait()
                asyncio.create_task(delayed_cleanup())

        retired = loops.get()
        thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert thread is not None
        cancel_held = hold_cancel_until_unwinding(retired, unwinding, monkeypatch)
        retire = loops.retire

        def retire_and_release(loop: asyncio.AbstractEventLoop, task: asyncio.Task[Any] | None) -> None:
            # Release the run after the retirement's cleanup is queued, so that cleanup is already
            # waiting on the run when it finishes and schedules its follow-up task.
            retire(loop, task)
            loop.call_soon_threadsafe(retiring.set)

        monkeypatch.setattr(loops, 'retire', retire_and_release)

        with pytest.raises(Suspend):
            run_durable(abandoned_run, context=SuspendingContext(), cancel_timeout=0.01)

        assert cancel_held.is_set()
        assert cleanup_finished.wait(timeout=READINESS_WAIT_TIMEOUT)
        thread.join(timeout=READINESS_WAIT_TIMEOUT)
        assert retired.is_closed()
        assert not thread.is_alive()

    def test_retirement_cancels_and_drains_pending_tasks_without_a_main_task(self) -> None:
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        loop = loops.get()
        thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert thread is not None
        task_started = threading.Event()
        task_cancelled = threading.Event()
        tasks: list[asyncio.Task[None]] = []

        async def pending_work() -> None:
            task_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                task_cancelled.set()

        # Keep the task: a loop holds its tasks only weakly, so a dropped task waiting on an event
        # nothing else references can be garbage-collected, running its `finally`, before the
        # retirement gets to cancel it.
        loop.call_soon_threadsafe(lambda: tasks.append(loop.create_task(pending_work())))
        assert task_started.wait(timeout=READINESS_WAIT_TIMEOUT)

        loops.retire(loop, None)

        thread.join(timeout=READINESS_WAIT_TIMEOUT)
        assert task_cancelled.is_set()
        assert tasks[0].cancelled()
        assert loop.is_closed()
        assert not thread.is_alive()

    def test_retirement_closes_a_live_loop_with_no_pending_tasks(self) -> None:
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        loop = loops.get()
        thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert thread is not None

        loops.retire(loop, None)

        thread.join(timeout=5)
        assert loop.is_closed()
        assert not thread.is_alive()

    def test_retirement_drains_default_executor_before_closing_loop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(_bridge, '_RETIRED_LOOP_GRACE_SECONDS', 1)
        loop = loops.get()
        thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert thread is not None
        worker_started = threading.Event()
        release_worker = threading.Event()
        worker_finished = threading.Event()

        def executor_work() -> None:
            worker_started.set()
            release_worker.wait(timeout=5)
            worker_finished.set()

        loop.call_soon_threadsafe(loop.run_in_executor, None, executor_work)
        assert worker_started.wait(timeout=5)

        loops.retire(loop, None)

        assert thread.is_alive()
        assert not loop.is_closed()
        assert not worker_finished.is_set()
        release_worker.set()
        thread.join(timeout=5)
        assert worker_finished.is_set()
        assert loop.is_closed()
        assert not thread.is_alive()

    def test_retirement_cancels_a_waiter_when_the_cleanup_budget_expires(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(_bridge, '_RETIRED_LOOP_GRACE_SECONDS', 0)
        loop = loops.get()
        thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert thread is not None
        task_started = threading.Event()
        task_cancelled = threading.Event()
        task_holder: list[asyncio.Task[None]] = []

        async def pending_work() -> None:
            task_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                task_cancelled.set()

        def start_task() -> None:
            task_holder.append(loop.create_task(pending_work()))

        loop.call_soon_threadsafe(start_task)
        assert task_started.wait(timeout=5)
        assert task_holder

        loops.retire(loop, task_holder[0])

        thread.join(timeout=5)
        assert task_cancelled.is_set()
        assert loop.is_closed()
        assert not thread.is_alive()

    def test_retirement_stops_the_loop_at_the_grace_deadline_when_its_cleanup_is_cancelled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An abandoned task's cleanup that cancels every other task on its loop also cancels the
        retirement's own cleanup, which would otherwise be what stops the loop."""
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(_bridge, '_RETIRED_LOOP_GRACE_SECONDS', 0.05)
        loop = loops.get()
        thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert thread is not None
        task_started = threading.Event()
        retiring = asyncio.Event()
        cancelled_others: list[int] = []
        task_holder: list[asyncio.Task[None]] = []

        async def cancel_every_other_task() -> None:
            task_started.set()
            await retiring.wait()
            current = asyncio.current_task()
            others = [other for other in asyncio.all_tasks() if other is not current]
            for other in others:
                other.cancel()
            cancelled_others.append(len(others))

        loop.call_soon_threadsafe(lambda: task_holder.append(loop.create_task(cancel_every_other_task())))
        assert task_started.wait(timeout=READINESS_WAIT_TIMEOUT)
        schedule = loop.call_soon_threadsafe

        def release_after(callback: Callable[..., object], *args: Any) -> asyncio.Handle:
            # Queue the release right behind the retirement's shutdown callback, so the retirement's
            # cleanup task already exists, well before the grace deadline, when this one runs.
            handle = schedule(callback, *args)
            schedule(retiring.set)
            return handle

        monkeypatch.setattr(loop, 'call_soon_threadsafe', release_after)

        loops.retire(loop, task_holder[0])

        thread.join(timeout=READINESS_WAIT_TIMEOUT)
        assert cancelled_others == [1]
        assert task_holder[0].done()
        assert loop.is_closed()
        assert not thread.is_alive()

    def test_a_stopped_loop_is_not_handed_to_the_next_invocation(self) -> None:
        """`is_closed()` answers `False` for a stopped-but-open loop, so deciding reuse on that
        alone would hand the next invocation a loop that never runs a callback: `schedule_run`
        would sit in its queue, `bridge.finish()` would never be called, and the handler would
        block in `consume()` until Lambda timed the function out."""
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        stopped = loops.get()
        stopped_thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert stopped_thread is not None
        stopped.call_soon_threadsafe(stopped.stop)
        deadline = time.monotonic() + 5
        while stopped.is_running() and time.monotonic() < deadline:  # pragma: no branch - stops promptly
            time.sleep(0.01)  # pragma: lax no cover

        replacement = loops.get()
        replacement_thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert replacement_thread is not None

        assert replacement is not stopped
        assert replacement.is_running()
        shutdown(replacement, owner=replacement_thread)
        shutdown(stopped, owner=stopped_thread)

    def test_retiring_an_unexpectedly_stopped_loop_finds_it_closed(self) -> None:
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        stopped = loops.get()
        thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert thread is not None

        stopped.call_soon_threadsafe(stopped.stop)
        thread.join(timeout=5)
        loops.retire(stopped, None)

        assert stopped.is_closed()
        assert not thread.is_alive()

    def test_retiring_a_loop_that_was_already_replaced_leaves_the_current_one_alone(self) -> None:
        loops = _bridge._AgentLoop()  # pyright: ignore[reportPrivateUsage]
        live = loops.get()
        live_thread = loops._thread  # pyright: ignore[reportPrivateUsage]
        assert live_thread is not None
        foreign = asyncio.new_event_loop()

        loops.retire(foreign, None)

        assert loops.get() is live
        shutdown(foreign)
        shutdown(live, owner=live_thread)


class TestRuntimeToolsets:
    @pytest.mark.parametrize('kind', ['function', 'mcp', 'dynamic'])
    def test_executing_toolsets_added_per_run_are_rejected(self, kind: str) -> None:
        toolset: object
        if kind == 'function':
            toolset = FunctionToolset[object](id='late')
        elif kind == 'dynamic':
            toolset = DynamicToolset[object](lambda ctx: FunctionToolset[object](), id='late')
        else:
            pytest.importorskip('pydantic_ai.mcp')
            toolset = FakeMCPToolset(id='late')

        agent = build_agent(act)
        ctx = FakeDurableContext()

        with pytest.raises(UserError, match=re.escape('cannot be added at runtime with AWS Lambda')):
            run_durable(lambda: agent.run('go', toolsets=[toolset]), context=ctx)

    def test_non_executing_runtime_toolsets_pass_through(self) -> None:
        agent = build_agent(act)
        ctx = FakeDurableContext()

        result = run_durable(
            lambda: agent.run('go', toolsets=[ExternalToolset[object]([ToolDefinition(name='remote')], id='ext')]),
            context=ctx,
        )

        assert result.output == 'done'


class TestRealtime:
    def test_session_rejected_in_handler(self) -> None:
        # Refused before the realtime model is resolved, so the provider is never contacted.
        agent = build_agent(act)

        async def open_session() -> None:
            async with agent.realtime('openai:gpt-realtime').session():
                pass  # pragma: no cover

        with pytest.raises(UserError, match='Realtime sessions cannot run in AWS Lambda handler code'):
            run_durable(open_session, context=FakeDurableContext())


class TestEnqueueGuard:
    def test_enqueue_inside_a_checkpointed_tool_is_carried_by_its_checkpoint(self) -> None:
        """The tool step's checkpoint carries the message, so a replay, where the tool doesn't run
        again, still delivers it to the run."""
        calls: list[str] = []

        def act(ctx: RunContext[object]) -> None:
            calls.append('tool')
            ctx.enqueue('later')

        agent = Agent(tool_then_text(), name='a', capabilities=[AWSLambdaDurability()])
        agent.tool(act)
        first = FakeDurableContext()

        result = run_durable(lambda: agent.run('go'), context=first)

        assert user_prompts(result.all_messages()) == ['go', 'later']

        resumed = FakeDurableContext(journal=first.operations)
        replayed = run_durable(lambda: agent.run('go'), context=resumed)

        assert resumed.invoked == []
        assert calls == ['tool']
        assert user_prompts(replayed.all_messages()) == ['go', 'later']

    def test_enqueue_via_the_ambient_run_context_inside_a_step_is_carried(self) -> None:
        """The ambient getter returns the same guarded context as the one handed to user code, so a
        message enqueued through it is carried by the step's checkpoint too, and a replay delivers it."""
        calls: list[str] = []

        def act() -> None:
            calls.append('tool')
            ambient = get_current_run_context()
            assert ambient is not None
            ambient.enqueue('later')

        agent = Agent(tool_then_text(), name='a', capabilities=[AWSLambdaDurability()])
        agent.tool_plain(act)
        first = FakeDurableContext()

        result = run_durable(lambda: agent.run('go'), context=first)

        assert user_prompts(result.all_messages()) == ['go', 'later']

        resumed = FakeDurableContext(journal=first.operations)
        replayed = run_durable(lambda: agent.run('go'), context=resumed)

        assert resumed.invoked == []
        assert calls == ['tool']
        assert user_prompts(replayed.all_messages()) == ['go', 'later']

    def test_enqueue_from_a_streaming_model_body_raises(self) -> None:
        """The model body runs inside the model step too, so a custom streaming model that enqueues
        would have its messages dropped on replay -- the stream is served from the checkpoint and
        the body never runs again."""

        class EnqueueingModel(FunctionModel):
            @asynccontextmanager
            async def request_stream(
                self,
                messages: list[ModelMessage],
                model_settings: Any,
                model_request_parameters: Any,
                run_context: RunContext[Any] | None = None,
            ) -> AsyncGenerator[Any]:
                assert run_context is not None
                run_context.enqueue('later')
                yield  # pragma: no cover - the enqueue above always raises

        async def handler(ctx: RunContext[object], stream: Any) -> None:  # pragma: no cover - never reached
            async for _event in stream:
                pass

        model = EnqueueingModel(lambda messages, info: ModelResponse(parts=[TextPart('done')]))
        agent = Agent(model, name='a', capabilities=[AWSLambdaDurability(event_stream_handler=handler)])
        ctx = FakeDurableContext()

        with pytest.raises(UserError, match='enqueue'):
            run_durable(lambda: agent.run('go'), context=ctx)

    def test_enqueue_from_an_event_handler_on_a_model_event_raises(self) -> None:
        """Model events reach the handler inside the model step (`consume_event_stream`); a replay
        serves the recorded step, so an enqueue there would be dropped. The first handler call is
        the model-request capture, so enqueuing after draining the stream raises on that path."""

        async def handler(ctx: RunContext[object], stream: Any) -> None:
            async for _event in stream:
                pass
            ctx.enqueue('later')

        agent = Agent(TestModel(), name='a', capabilities=[AWSLambdaDurability(event_stream_handler=handler)])
        agent.tool_plain(act)
        ctx = FakeDurableContext()

        with pytest.raises(UserError, match='enqueue'):
            run_durable(lambda: agent.run('go'), context=ctx)

    def test_enqueue_from_an_event_handler_on_an_agent_event_raises(self) -> None:
        """Agent-level events reach the handler in their own step (`_dispatch_event_stream_event`);
        that step is replayed too, so an enqueue there would be dropped. Enqueuing only once a
        `FunctionToolCallEvent` is seen skips the model-capture call and hits the dispatch path."""

        async def handler(ctx: RunContext[object], stream: Any) -> None:
            saw_tool_call = False
            async for event in stream:
                if isinstance(event, FunctionToolCallEvent):
                    saw_tool_call = True
            if saw_tool_call:
                ctx.enqueue('later')

        agent = Agent(TestModel(), name='a', capabilities=[AWSLambdaDurability(event_stream_handler=handler)])
        agent.tool_plain(act)
        ctx = FakeDurableContext()

        with pytest.raises(UserError, match='enqueue'):
            run_durable(lambda: agent.run('go'), context=ctx)


class TestReplayFidelity:
    """The fake models what the service does on resume; these pin that behaviour."""

    def test_a_diverging_step_sequence_is_detected(self) -> None:
        agent = build_agent(act)
        first = FakeDurableContext()
        run_durable(lambda: agent.run('go'), context=first)

        # Resume an execution whose recorded operations belong to a different agent shape.
        other = Agent(tool_then_text(), name='b', capabilities=[AWSLambdaDurability()])
        other.tool_plain(act)
        resumed = FakeDurableContext(journal=first.operations)

        with pytest.raises(NonDeterministicExecutionError, match='replay divergence'):
            run_durable(lambda: other.run('go'), context=resumed)

    def test_a_diverging_step_inside_run_code_fails_the_execution(self) -> None:
        """A snippet's `try/except` must not hide the divergence, as for a direct tool call (#12539)."""
        picks = iter(['first', 'second'])

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) > 1:
                return ModelResponse(parts=[TextPart('done')])
            code = "try:\n    r = await first() if await pick() == 'first' else await second()\nexcept Exception:\n    r = 'caught'\nr"
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': code})])

        def pick() -> str:
            return next(picks)

        def first() -> str:
            return 'first'

        # The replay fails before running this step.
        def second() -> str:  # pragma: no cover
            return 'second'

        toolset = FunctionToolset(id='lookups')
        toolset.add_function(pick, metadata={'aws_lambda': False})
        toolset.add_function(first)
        toolset.add_function(second)
        agent = Agent(
            FunctionModel(model_fn), name='a', toolsets=[toolset], capabilities=[CodeMode(), AWSLambdaDurability()]
        )
        first_run = FakeDurableContext()
        run_durable(lambda: agent.run('go'), context=first_run)

        with pytest.raises(NonDeterministicExecutionError, match='replay divergence'):
            run_durable(lambda: agent.run('go'), context=FakeDurableContext(journal=first_run.operations))

    def test_a_recorded_step_failure_is_raised_again_on_resume(self) -> None:
        # Once a step's retries are exhausted the failure is checkpointed, and resuming the
        # execution re-raises it rather than re-attempting the step.
        def failing() -> str:
            raise RuntimeError('permanent')

        agent = build_agent(failing)
        first = FakeDurableContext()
        with pytest.raises(RuntimeError, match='permanent'):
            run_durable(lambda: agent.run('go'), context=first)

        resumed = FakeDurableContext(journal=first.operations)
        with pytest.raises(RuntimeError, match='permanent'):
            run_durable(lambda: agent.run('go'), context=resumed)
        assert resumed.invoked == []


def _span_names(capfire: CaptureLogfire) -> list[str]:
    return [span['name'] for span in capfire.exporter.exported_spans_as_dict()]


def _token_usage_points(capfire: CaptureLogfire) -> int:
    """How many requests recorded `gen_ai.client.token.usage` since the last collection."""
    data = capfire.metrics_reader.get_metrics_data()
    if data is None:
        return 0  # Nothing was recorded at all.
    points = [
        point
        for resource_metrics in data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
        if metric.name == 'gen_ai.client.token.usage'
        for point in metric.data.data_points
        if isinstance(point, HistogramDataPoint | ExponentialHistogramDataPoint)
    ]
    return sum(point.count for point in points) // 2  # One input and one output point each.


def _instrumented_agent(tool: Any) -> Agent[Any, Any]:
    agent = Agent(tool_then_text(), name='a', capabilities=[AWSLambdaDurability(), Instrumentation()])
    tool.__name__ = 'act'
    agent.tool_plain(tool)
    return agent


class TestReplayTelemetry:
    """A resumed execution replays completed steps; their telemetry was recorded when they ran."""

    def test_a_fully_replayed_run_emits_no_spans_or_metrics(self, capfire: CaptureLogfire) -> None:
        agent = _instrumented_agent(act)
        first = FakeDurableContext()
        run_durable(lambda: agent.run('go'), context=first)
        assert _span_names(capfire) == snapshot(
            ['chat function:model_fn:', 'execute_tool act', 'chat function:model_fn:', 'invoke_agent a']
        )
        assert _token_usage_points(capfire) == 2
        capfire.exporter.clear()

        resumed = FakeDurableContext(journal=first.operations)
        result = run_durable(lambda: agent.run('go'), context=resumed)

        assert result.output == 'done'
        assert _span_names(capfire) == []
        assert _token_usage_points(capfire) == 0

    def test_a_partly_replayed_run_emits_only_the_work_that_ran(self, capfire: CaptureLogfire) -> None:
        agent = _instrumented_agent(act)
        first = FakeDurableContext()
        run_durable(lambda: agent.run('go'), context=first)
        _token_usage_points(capfire)
        capfire.exporter.clear()

        # Only the first model request completed before the interruption.
        resumed = FakeDurableContext(journal=first.operations[:1])
        run_durable(lambda: agent.run('go'), context=resumed)

        assert resumed.invoked == ['a__function_toolset__<agent>.call_tool:act', 'a__model.request']
        assert _span_names(capfire) == snapshot(['execute_tool act', 'chat function:model_fn:', 'invoke_agent a'])
        assert _token_usage_points(capfire) == 1

    def test_a_step_that_ran_before_a_suspension_is_live_work(self, capfire: CaptureLogfire) -> None:
        """A failed attempt that ends the invocation to wait for its retry still ran."""

        class Suspend(BaseException):
            pass

        class RetryLaterContext(FakeDurableContext):
            def step(self, func, name=None, config=None):  # type: ignore[no-untyped-def]
                if name is not None and 'call_tool' in name:
                    with suppress(RuntimeError):
                        func(None)
                    raise Suspend('retry scheduled')
                return super().step(func, name=name, config=config)

        def flaky() -> str:
            raise RuntimeError('503')

        agent = _instrumented_agent(flaky)
        first = FakeDurableContext()
        with pytest.raises(RuntimeError):
            run_durable(lambda: agent.run('go'), context=first)
        capfire.exporter.clear()

        resumed = RetryLaterContext(journal=first.operations[:1])
        with pytest.raises(Suspend):
            run_durable(lambda: agent.run('go'), context=resumed)

        # The model request was replayed; the attempt ran, so it and its run are reported.
        assert _span_names(capfire) == snapshot(['execute_tool act', 'invoke_agent a'])

    def test_a_replayed_fallback_emits_no_attempt_spans(self, capfire: CaptureLogfire) -> None:
        """The failed attempt before a fallback was recorded when it ran."""

        def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelAPIError('primary', 'unavailable')

        agent = Agent(
            FunctionModel(primary, model_name='primary'),
            name='a',
            capabilities=[
                ModelFallback('backup'),
                AWSLambdaDurability(
                    models={'backup': FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')]))}
                ),
                Instrumentation(),
            ],
        )
        first = FakeDurableContext()
        run_durable(lambda: agent.run('go'), context=first)
        assert any(name.startswith('model request attempt') for name in _span_names(capfire))
        capfire.exporter.clear()

        result = run_durable(lambda: agent.run('go'), context=FakeDurableContext(journal=first.operations))

        assert result.output == 'ok'
        assert _span_names(capfire) == []

    def test_parallel_tools_are_told_apart(self, capfire: CaptureLogfire) -> None:
        """A tool that runs on every invocation keeps its span while a replayed sibling's is dropped."""

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('durable', {}), ToolCallPart('live', {})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(model_fn), name='a', capabilities=[AWSLambdaDurability(), Instrumentation()])

        @agent.tool_plain
        async def durable() -> str:
            return 'checkpointed'

        @agent.tool_plain(metadata={'aws_lambda': False})
        async def live() -> str:
            await asyncio.sleep(0)
            return 'runs every time'

        first = FakeDurableContext()
        run_durable(lambda: agent.run('go'), context=first)
        capfire.exporter.clear()

        run_durable(lambda: agent.run('go'), context=FakeDurableContext(journal=first.operations))

        assert _span_names(capfire) == snapshot(['execute_tool live', 'invoke_agent a'])


def _run_until_done(agent: Agent[None, str]) -> tuple[str, list[FakeDurableContext]]:
    """Invoke the handler again after every suspension, with the waits it suspended on over, as Lambda does."""
    contexts = [FakeDurableContext()]
    while True:
        try:
            return run_durable(lambda: agent.run('go'), context=contexts[-1]).output, contexts
        except SuspendExecution:
            contexts[-1].elapse_waits()
            contexts.append(FakeDurableContext(journal=contexts[-1].operations))


class TestDurableSleep:
    def test_batch_waits_suspend_the_invocation(self) -> None:
        """Each wait between checks of a batch is a Lambda wait: the invocation ends, and the next one continues the batch.

        The wait is rounded up to Lambda's one-second minimum, the batch is neither cancelled nor submitted again, and
        no step a suspended invocation completed runs again.
        """
        model = SlowBatchTestModel(pending_checks=1)
        agent = Agent(
            model, name='batch', capabilities=[BatchModelRequests(**FAST_BATCH_SETTINGS), AWSLambdaDurability()]
        )

        output, contexts = _run_until_done(agent)

        assert output == 'success (no tool calls)'
        assert (len(model.created), model.status_checks, model.canceled) == (1, 2, [])
        assert [ctx.invoked for ctx in contexts] == [['batch__model.request']] * 3
        assert [(operation.name, operation.wait_seconds) for operation in contexts[-1].operations] == [
            ('batch__model.request', None),
            ('batch__sleep', 1),
            ('batch__model.request', None),
            ('batch__sleep', 1),
            ('batch__model.request', None),
        ]

    @pytest.mark.parametrize('checkpointed', [True, False])
    def test_nested_run_in_a_tool_waits_in_process(self, checkpointed: bool) -> None:
        """A nested run in a tool waits in process: no Lambda wait, so the invocation isn't suspended.

        A checkpointed tool runs in a step, during which no other durable operation can be made. A tool opted out of
        checkpointing runs again on every invocation, and so would the nested run's requests if a wait suspended it.
        """
        agent = Agent(tool_then_text(), name='a', capabilities=[AWSLambdaDurability()])

        @agent.tool_plain(metadata=None if checkpointed else {'aws_lambda': False})
        async def act() -> str:
            return (await Agent(BackgroundJobModel(delay=0.01, checks=1)).run('go')).output

        output, contexts = _run_until_done(agent)

        assert output == 'done'
        assert len(contexts) == 1
        tool_steps = ['a__function_toolset__<agent>.call_tool:act'] if checkpointed else []
        assert contexts[0].step_names == ['a__model.request', *tool_steps, 'a__model.request']


class TestExecutionAttempt:
    """A model step the SDK runs again reports the SDK's attempt as its events' `execution_attempt`.

    The fake context stands in for the SDK, so there is no provider traffic to record: a `FunctionModel` fails its
    stream on purpose, the one thing that makes the SDK run the step again.
    """

    @staticmethod
    def _run(step_attempts: list[int | None], *, retry: bool) -> list[ModelResponseOrigin | None]:
        calls = 0

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            nonlocal calls
            calls += 1
            if calls == 1 and retry:
                yield 'Hel'
                raise RuntimeError('connection lost')
            yield 'Hello'

        origins: list[ModelResponseOrigin | None] = []

        async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
            async for event in events:
                if isinstance(event, PartStartEvent):
                    origins.append(event.origin)

        agent = Agent(
            FunctionModel(stream_function=stream),
            name='a',
            capabilities=[AWSLambdaDurability(event_stream_handler=handler)],
        )

        class RetryingContext(FakeDurableContext):
            """Runs a failed model step again as the SDK's retry does, with the next attempt."""

            def step(self, func, name=None, config=None):  # type: ignore[no-untyped-def]
                self.step_attempt = step_attempts[0]
                try:
                    return super().step(func, name=name, config=config)
                except RuntimeError:
                    self.step_attempt = step_attempts[1]
                    return super().step(func, name=name, config=config)

        run_durable(lambda: agent.run('go'), context=RetryingContext())
        return origins

    def test_retried_step_streams_a_later_execution(self) -> None:
        first, second = self._run([1, 2], retry=True)

        assert first is not None and second is not None
        assert (first.execution_attempt, second.execution_attempt) == (1, 2)
        assert first.response_id == second.response_id
        assert second.supersedes(first)

    def test_step_context_without_an_attempt_is_the_first_execution(self) -> None:
        """An SDK whose step context has no `attempt` can't report one."""
        [origin] = self._run([None, None], retry=False)

        assert origin is not None
        assert origin.execution_attempt == 1
