from __future__ import annotations

import asyncio
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import pytest
from inline_snapshot import snapshot

from pydantic_ai import AdvisorTool, Agent, DeferredToolRequests, RunContext, Tool, ToolDefinition
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import (
    AbstractCapability,
    Egress,
    EgressProxy,
    Instrumentation,
    ModelFallback,
    NativeTool,
    PrefixTools,
    PrepareTools,
    ValidatedToolArgs,
)
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelAPIError,
    ModelRetry,
    SkipToolExecution,
    ToolFailed,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import AbstractModel, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionDef, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import CacheSetting, ModelSettings
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from pydantic_ai_harness import HarnessDeprecationWarning
from pydantic_ai_harness.advisor import Advisor
from tests._egress_proxy import current_run_proxy
from tests.conftest import try_import
from tests.harness.conftest import (
    CountingModel,
    agent_run_names,
    enclosing_agent_runs,
    openai_imports_successful,
    openai_without_token_counting,
)

with try_import() as anthropic_imports_successful:
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

if TYPE_CHECKING:
    from logfire.testing import CaptureLogfire


class _ProviderFunctionModel(FunctionModel):
    def __init__(
        self,
        provider: str,
        function: FunctionDef,
        *,
        supports_advisor: bool = False,
    ) -> None:
        profile = ModelProfile(supported_native_tools=frozenset({AdvisorTool}) if supports_advisor else frozenset())
        super().__init__(function, profile=profile)
        self._system_name = provider

    @property
    def system(self) -> str:
        return self._system_name


def _has_tool_return(messages: Sequence[ModelMessage]) -> bool:
    return any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)


_RESOLVES_DUPLICATE_IDS = hasattr(AbstractCapability, 'combine')
"""Whether the installed `pydantic-ai` resolves two capabilities sharing an `id` rather than raising.

Keyed on the hook itself rather than a version number: the release that introduces
`AbstractCapability.combine` (pydantic/pydantic-ai#7248) is not cut yet, so there is no number to
compare against, and asking whether the behaviour is present needs no bookkeeping once there is.
"""


def _merge_warning(warned: pytest.WarningsRecorder) -> warnings.WarningMessage:
    """The merge warning, which must be a plain `UserWarning`, not its `HarnessDeprecationWarning` subclass."""
    [warning] = [w for w in warned if 'is ignored' in str(w.message)]
    assert type(warning.message) is UserWarning
    return warning


class TestAdvisor:
    async def test_uses_native_advisor_for_matching_provider(self) -> None:
        seen: list[ModelRequestParameters] = []

        def executor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart('done')])

        model = _ProviderFunctionModel('anthropic', executor, supports_advisor=True)
        agent = Agent(
            model,
            capabilities=[
                Advisor(
                    'anthropic:claude-opus-4-8',
                    local=False,
                    max_uses=3,
                    max_tokens=2048,
                    caching='5m',
                    forward_history=True,
                )
            ],
        )

        await agent.run('Review this plan.')

        assert seen[0].function_tools == []
        tool = seen[0].native_tools[0]
        assert isinstance(tool, AdvisorTool)
        assert tool == AdvisorTool(
            model='claude-opus-4-8', max_uses=3, max_tokens=2048, provider_settings={'anthropic': {'caching': '5m'}}
        )

    @pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
    @pytest.mark.parametrize('local', [None, False])
    async def test_uses_native_advisor_for_a_renamed_provider_of_the_same_service(
        self, local: Literal[False] | None
    ) -> None:
        """An `AnthropicProvider` subclass named `claude-code` still reaches the Anthropic service and its model IDs."""

        class ClaudeCodeProvider(AnthropicProvider):
            @property
            def name(self) -> str:
                return 'claude-code'

        model = AnthropicModel('claude-sonnet-4-5', provider=ClaudeCodeProvider(api_key='x'))
        assert model.system == 'claude-code'
        [factory] = Advisor('anthropic:claude-opus-4-8', local=local).get_native_tools()
        assert callable(factory)
        assert factory(RunContext(deps=None, model=model, usage=RunUsage())) == AdvisorTool(model='claude-opus-4-8')

    async def test_a_model_without_a_provider_is_matched_by_its_system(self) -> None:
        """A realtime model has no `Model.provider`, so its `system` names the API it reaches."""

        class _RealtimeLikeModel(AbstractModel):
            @property
            def model_name(self) -> str:
                return 'voice'

            @property
            def system(self) -> str:
                return 'anthropic'

        [factory] = Advisor('anthropic:claude-opus-4-8').get_native_tools()
        assert callable(factory)
        ctx = RunContext(deps=None, model=_RealtimeLikeModel(), usage=RunUsage())
        assert ctx.model.model_id == 'anthropic:voice'
        assert factory(ctx) == AdvisorTool(model='claude-opus-4-8')

    async def test_fallback_model_gets_the_advisor_for_its_own_provider(self) -> None:
        """A `ModelFallback` model is offered the advisor as it would be on its own, not as the failed model was.

        The native advisor names an Anthropic model, which an OpenRouter model can't consult, so it gets the
        local advisor tool instead.
        """
        seen: list[tuple[str, list[AdvisorTool], list[str]]] = []

        def respond(name: str, *, fail: bool) -> FunctionDef:
            def executor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                parameters = info.model_request_parameters
                native = [tool for tool in parameters.native_tools if isinstance(tool, AdvisorTool)]
                seen.append((name, native, [tool.name for tool in parameters.function_tools]))
                if fail:
                    raise ModelAPIError(model_name=name, message='boom')
                return ModelResponse(parts=[TextPart('done')])

            return executor

        primary = _ProviderFunctionModel('anthropic', respond('primary', fail=True), supports_advisor=True)
        backup = _ProviderFunctionModel('openrouter', respond('backup', fail=False), supports_advisor=True)

        await Agent(primary, capabilities=[Advisor('anthropic:claude-opus-4-8'), ModelFallback(backup)]).run('Go.')
        await Agent(backup, capabilities=[Advisor('anthropic:claude-opus-4-8')]).run('Go.')

        assert seen == [
            ('primary', [AdvisorTool(model='claude-opus-4-8')], []),
            ('backup', [], ['advisor']),
            ('backup', [], ['advisor']),
        ]

    async def test_local_advisor_run_belongs_to_the_executor_conversation(self) -> None:
        advisor_conversations: set[str | None] = set()

        def advisor_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            advisor_conversations.update(m.conversation_id for m in messages)
            return ModelResponse(parts=[TextPart('Use a staged rollout.')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
                return ModelResponse(parts=[ToolCallPart('advisor', {'prompt': 'Is this safe?'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(executor),
            capabilities=[Advisor(FunctionModel(advisor_model), native=False, forward_history=False)],
        )

        await agent.run('Review this plan.', conversation_id='conversation-1')

        assert advisor_conversations == {'conversation-1'}

    async def test_local_advisor_run_takes_the_executor_runs_egress_route(self) -> None:
        proxies: list[EgressProxy | None] = []

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            proxies.append(current_run_proxy())
            return ModelResponse(parts=[TextPart('Use a staged rollout.')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(parts=[ToolCallPart('advisor', {'prompt': 'Is this safe?'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(executor),
            capabilities=[Egress('http://127.0.0.1:4750'), Advisor(FunctionModel(advisor_model), native=False)],
        )

        await agent.run('Review this plan.')

        assert proxies == [EgressProxy('http://127.0.0.1:4750')]

    async def test_model_instance_uses_local_advisor_and_preserves_identity(self) -> None:
        advisor_prompts: list[str] = []
        advisor_settings: list[ModelSettings | None] = []

        def advisor_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            advisor_settings.append(info.model_settings)
            prompt = messages[-1].parts[-1]
            assert isinstance(prompt, UserPromptPart)
            assert isinstance(prompt.content, str)
            advisor_prompts.append(prompt.content)
            return ModelResponse(parts=[TextPart('Use a staged rollout.')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(
                    parts=[ToolCallPart('advisor', {'prompt': 'How should I deploy this?'}, tool_call_id='advisor-1')]
                )
            return ModelResponse(parts=[TextPart('I will use a staged rollout.')])

        advisor = _ProviderFunctionModel('anthropic', advisor_model)
        executor_model = _ProviderFunctionModel('anthropic', executor, supports_advisor=True)
        agent = Agent(executor_model, capabilities=[Advisor(advisor, max_tokens=2048)])

        await agent.run('Plan the deployment.')

        assert advisor_prompts == ['How should I deploy this?']
        assert advisor_settings == [ModelSettings(max_tokens=2048)]

    @pytest.mark.usefixtures('instrument_all_agents')
    async def test_local_advisor_run_is_named_after_the_capability(self, capfire: CaptureLogfire) -> None:
        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('Use a staged rollout.')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(parts=[ToolCallPart('advisor', {'prompt': 'How?'}, tool_call_id='advisor-1')])
            return ModelResponse(parts=[TextPart('done')])

        advisor = _ProviderFunctionModel('anthropic', advisor_model)
        agent = Agent(
            _ProviderFunctionModel('anthropic', executor, supports_advisor=True),
            name='outer',
            capabilities=[Advisor(advisor)],
        )

        await agent.run('Plan the deployment.')

        assert 'advisor' in agent_run_names(capfire)

    async def test_local_advisor_run_is_traced_under_the_executor_run(self, capfire: CaptureLogfire) -> None:
        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('Use a staged rollout.')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(parts=[ToolCallPart('advisor', {'prompt': 'How?'}, tool_call_id='advisor-1')])
            return ModelResponse(parts=[TextPart('done')])

        advisor = _ProviderFunctionModel('anthropic', advisor_model)
        agent = Agent(
            _ProviderFunctionModel('anthropic', executor, supports_advisor=True),
            name='outer',
            capabilities=[Advisor(advisor), Instrumentation()],
        )

        await agent.run('Plan the deployment.')

        assert agent_run_names(capfire) == ['advisor', 'outer']
        assert enclosing_agent_runs(capfire, 'advisor') == ['outer']

    async def test_unsupported_native_profile_exposes_local_tool(self) -> None:
        seen: list[ModelRequestParameters] = []

        def executor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart('done')])

        model = _ProviderFunctionModel('anthropic', executor)
        agent = Agent(model, capabilities=[Advisor('anthropic:claude-opus-4-8')])

        await agent.run('Review this plan.')

        assert seen[0].native_tools == []
        assert [tool.name for tool in seen[0].function_tools] == ['advisor']

    async def test_unsupported_native_profile_rejects_native_only_advisor(self) -> None:
        model = _ProviderFunctionModel(
            'anthropic',
            lambda _messages, _info: ModelResponse(parts=[TextPart('done')]),
        )
        agent = Agent(model, capabilities=[Advisor('anthropic:claude-opus-4-8', local=False)])

        with pytest.raises(UserError, match=r'Native tool\(s\).*not supported'):
            await agent.run('Review this plan.')

    @pytest.mark.parametrize(
        ('forward_history', 'expected_prompts'),
        [
            (False, ['What should I do?']),
            (True, ['Original request.', 'What should I do?']),
        ],
    )
    async def test_local_advisor_optionally_forwards_history(
        self,
        forward_history: bool,
        expected_prompts: list[str],
    ) -> None:
        advisor_prompts: list[str] = []

        def advisor_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            advisor_prompts.extend(
                part.content
                for message in messages
                for part in message.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            )
            return ModelResponse(parts=[TextPart('advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(parts=[ToolCallPart('advisor', {'prompt': 'What should I do?'})])
            return ModelResponse(parts=[TextPart('done')])

        advisor = FunctionModel(advisor_model)
        agent = Agent(
            FunctionModel(executor),
            capabilities=[Advisor(advisor, forward_history=forward_history)],
        )

        await agent.run('Original request.')

        assert advisor_prompts == expected_prompts

    @pytest.mark.parametrize('prefix', [None, 'consult'])
    async def test_max_uses_is_deterministic_for_parallel_calls(self, prefix: str | None) -> None:
        advisor_calls = 0
        tool_returns: list[str] = []
        tool_name = f'{prefix}_advisor' if prefix is not None else 'advisor'

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal advisor_calls
            advisor_calls += 1
            return ModelResponse(parts=[TextPart('first advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal tool_returns
            if not _has_tool_return(messages):
                return ModelResponse(
                    parts=[
                        ToolCallPart(tool_name, {'prompt': 'first'}, tool_call_id='advisor-1'),
                        ToolCallPart(tool_name, {'prompt': 'second'}, tool_call_id='advisor-2'),
                    ]
                )
            tool_returns = [
                part.content
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart) and isinstance(part.content, str)
            ]
            return ModelResponse(parts=[TextPart('done')])

        advisor = _ProviderFunctionModel('anthropic', advisor_model)
        capability: AbstractCapability[object] = Advisor(advisor, max_uses=1)
        if prefix is not None:
            capability = PrefixTools(capability, prefix=prefix)
        agent = Agent(FunctionModel(executor), capabilities=[capability])

        await agent.run('Ask twice.')

        assert advisor_calls == 1
        assert tool_returns == snapshot(
            [
                'first advice',
                'Advisor consultation limit reached for this model request. Continue without further advice.',
            ]
        )

    @pytest.mark.parametrize('hook_before_advisor', [True, False], ids=['ordered before', 'ordered after'])
    async def test_a_call_over_max_uses_is_an_ordinary_tool_result(self, hook_before_advisor: bool) -> None:
        """The limit reply is the call's result, as when the tool returned it.

        The run's usage counts the refused call, and every capability's `after_tool_execute` sees the reply, wherever
        it's ordered.
        """

        @dataclass
        class SeeResults(AbstractCapability[object]):
            seen: list[tuple[object, int]] = field(default_factory=list[tuple[object, int]])

            async def after_tool_execute(
                self,
                ctx: RunContext[object],
                *,
                call: ToolCallPart,
                tool_def: ToolDefinition,
                args: ValidatedToolArgs,
                result: object,
            ) -> object:
                self.seen.append((result, ctx.usage.tool_calls))
                return result

        advisor_calls = 0

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal advisor_calls
            advisor_calls += 1
            return ModelResponse(parts=[TextPart('first advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(
                    parts=[
                        ToolCallPart('advisor', {'prompt': 'first'}, tool_call_id='advisor-1'),
                        ToolCallPart('advisor', {'prompt': 'second'}, tool_call_id='advisor-2'),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        hook = SeeResults()
        advisor = Advisor(_ProviderFunctionModel('anthropic', advisor_model), max_uses=1)
        agent = Agent(FunctionModel(executor), capabilities=[hook, advisor] if hook_before_advisor else [advisor, hook])

        result = await agent.run('Ask twice.')

        assert advisor_calls == 1
        assert result.usage.tool_calls == 2
        # The two calls run in parallel, so the hook may see them in either order.
        assert sorted(str(result) for result, _ in hook.seen) == [
            'Advisor consultation limit reached for this model request. Continue without further advice.',
            'first advice',
        ]
        assert sorted(tool_calls for _, tool_calls in hook.seen) == [1, 2]

    async def test_a_prepare_callback_that_drops_tool_metadata_keeps_the_max_uses_limit(self) -> None:
        advisor_calls = 0
        tool_returns: list[str] = []

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal advisor_calls
            advisor_calls += 1
            return ModelResponse(parts=[TextPart('first advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(
                    parts=[
                        ToolCallPart('advisor', {'prompt': 'first'}, tool_call_id='advisor-1'),
                        ToolCallPart('advisor', {'prompt': 'second'}, tool_call_id='advisor-2'),
                    ]
                )
            tool_returns.extend(
                str(part.content) for message in messages for part in message.parts if isinstance(part, ToolReturnPart)
            )
            return ModelResponse(parts=[TextPart('done')])

        async def drop_metadata(ctx: RunContext[object], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
            return [replace(tool_def, metadata=None) for tool_def in tool_defs]

        advisor = _ProviderFunctionModel('anthropic', advisor_model)
        agent = Agent(FunctionModel(executor), capabilities=[Advisor(advisor, max_uses=1), PrepareTools(drop_metadata)])

        await agent.run('Ask twice.')

        assert advisor_calls == 1
        assert tool_returns == [
            'first advice',
            'Advisor consultation limit reached for this model request. Continue without further advice.',
        ]

    async def test_invalid_call_does_not_consume_max_uses(self) -> None:
        advisor_calls = 0
        executor_calls = 0

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal advisor_calls
            advisor_calls += 1
            return ModelResponse(parts=[TextPart('valid advice')])

        def executor(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal executor_calls
            executor_calls += 1
            if executor_calls == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('advisor', {}, tool_call_id='invalid'),
                        ToolCallPart('advisor', {'prompt': 'valid'}, tool_call_id='valid'),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        advisor = _ProviderFunctionModel('anthropic', advisor_model)
        agent = Agent(FunctionModel(executor), capabilities=[Advisor(advisor, max_uses=1)])

        await agent.run('Ask twice.')

        assert advisor_calls == 1

    async def test_a_call_another_capability_skips_does_not_consume_max_uses(self) -> None:
        @dataclass
        class SkipFirst(AbstractCapability[object]):
            async def before_tool_execute(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                if call.tool_call_id == 'skipped':
                    raise SkipToolExecution('skipped')
                return args

        tool_returns: list[str] = []

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal tool_returns
            if not _has_tool_return(messages):
                return ModelResponse(
                    parts=[
                        ToolCallPart('advisor', {'prompt': 'first'}, tool_call_id='skipped'),
                        ToolCallPart('advisor', {'prompt': 'second'}, tool_call_id='consulted'),
                    ]
                )
            tool_returns = [
                str(part.content) for message in messages for part in message.parts if isinstance(part, ToolReturnPart)
            ]
            return ModelResponse(parts=[TextPart('done')])

        advisor = _ProviderFunctionModel('anthropic', advisor_model)
        agent = Agent(FunctionModel(executor), capabilities=[Advisor(advisor, max_uses=1), SkipFirst()])

        await agent.run('Ask twice.')

        assert tool_returns == ['skipped', 'advice']

    async def test_a_call_another_capability_holds_for_approval_does_not_consume_max_uses(self) -> None:
        @dataclass
        class HoldFirst(AbstractCapability[object]):
            async def before_tool_execute(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                if call.tool_call_id == 'held':
                    raise ApprovalRequired()
                return args

        async def one_at_a_time(ctx: RunContext[object], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
            return [replace(tool_def, sequential=True) for tool_def in tool_defs]

        consultations = 0

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal consultations
            consultations += 1
            return ModelResponse(parts=[TextPart('advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart('advisor', {'prompt': 'first'}, tool_call_id='held'),
                    ToolCallPart('advisor', {'prompt': 'second'}, tool_call_id='consulted'),
                ]
            )

        advisor = _ProviderFunctionModel('anthropic', advisor_model)
        agent = Agent(
            FunctionModel(executor),
            output_type=[str, DeferredToolRequests],
            capabilities=[Advisor(advisor, max_uses=1), HoldFirst(), PrepareTools(one_at_a_time)],
        )

        result = await agent.run('Ask twice.')

        assert isinstance(result.output, DeferredToolRequests)
        assert [call.tool_call_id for call in result.output.approvals] == ['held']
        assert consultations == 1

    @pytest.mark.parametrize('stop', [ModelRetry, ToolFailed])
    @pytest.mark.parametrize('stopper_before_advisor', [True, False], ids=['ordered before', 'ordered after'])
    async def test_a_call_another_capability_stops_does_not_consume_max_uses(
        self, stop: type[ModelRetry | ToolFailed], stopper_before_advisor: bool
    ) -> None:
        """A call another capability's `before_tool_execute` stops never consulted, wherever that capability is ordered."""

        @dataclass
        class StopFirst(AbstractCapability[object]):
            async def before_tool_execute(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                if call.tool_call_id == 'stopped':
                    raise stop('say it differently')
                return args

        async def one_at_a_time(ctx: RunContext[object], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
            return [replace(tool_def, sequential=True) for tool_def in tool_defs]

        consultations = 0
        executor_calls = 0

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal consultations
            consultations += 1
            return ModelResponse(parts=[TextPart('advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal executor_calls
            executor_calls += 1
            if executor_calls == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('advisor', {'prompt': 'first'}, tool_call_id='stopped'),
                        ToolCallPart('advisor', {'prompt': 'second'}, tool_call_id='consulted'),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        advisor = Advisor(_ProviderFunctionModel('anthropic', advisor_model), max_uses=1)
        stopper = StopFirst()
        agent = Agent(
            FunctionModel(executor),
            capabilities=[
                *([stopper, advisor] if stopper_before_advisor else [advisor, stopper]),
                PrepareTools(one_at_a_time),
            ],
        )

        result = await agent.run('Ask twice.')

        consulted = [
            part.content
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_call_id == 'consulted'
        ]
        assert consultations == 1
        assert consulted == ['advice']

    async def test_a_call_another_capability_defers_does_not_consume_max_uses(self) -> None:
        @dataclass
        class DeferFirst(AbstractCapability[object]):
            async def before_tool_execute(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                if call.tool_call_id == 'deferred':
                    raise CallDeferred()
                return args

        async def one_at_a_time(ctx: RunContext[object], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
            return [replace(tool_def, sequential=True) for tool_def in tool_defs]

        consultations = 0

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal consultations
            consultations += 1
            return ModelResponse(parts=[TextPart('advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart('advisor', {'prompt': 'first'}, tool_call_id='deferred'),
                    ToolCallPart('advisor', {'prompt': 'second'}, tool_call_id='consulted'),
                ]
            )

        advisor = _ProviderFunctionModel('anthropic', advisor_model)
        agent = Agent(
            FunctionModel(executor),
            output_type=[str, DeferredToolRequests],
            capabilities=[Advisor(advisor, max_uses=1), DeferFirst(), PrepareTools(one_at_a_time)],
        )

        result = await agent.run('Ask twice.')

        assert isinstance(result.output, DeferredToolRequests)
        assert [call.tool_call_id for call in result.output.calls] == ['deferred']
        assert consultations == 1

    async def test_max_uses_resets_for_each_executor_request(self) -> None:
        advisor_calls = 0
        executor_calls = 0

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal advisor_calls
            advisor_calls += 1
            return ModelResponse(parts=[TextPart(f'advice {advisor_calls}')])

        def executor(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal executor_calls
            executor_calls += 1
            if executor_calls <= 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            'advisor',
                            {'prompt': f'question {executor_calls}'},
                            tool_call_id=f'advisor-{executor_calls}',
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        advisor = _ProviderFunctionModel('anthropic', advisor_model)
        agent = Agent(FunctionModel(executor), capabilities=[Advisor(advisor, max_uses=1)])

        await agent.run('Ask on consecutive requests.')

        assert advisor_calls == 2

    async def test_a_callable_max_uses_returning_none_leaves_local_consultations_unlimited(self) -> None:
        advisor_calls = 0

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal advisor_calls
            advisor_calls += 1
            return ModelResponse(parts=[TextPart('advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts) < 2:
                return ModelResponse(parts=[ToolCallPart('advisor', {'prompt': 'question'})])
            return ModelResponse(parts=[TextPart('done')])

        # Typed to return an `int`, but a callable that returns `None` at runtime leaves consultations unlimited.
        advisor = Advisor(
            _ProviderFunctionModel('anthropic', advisor_model),
            max_uses=lambda _ctx: None,  # pyright: ignore[reportArgumentType]
        )
        agent = Agent(FunctionModel(executor), capabilities=[advisor])

        await agent.run('Ask twice.')

        assert advisor_calls == 2

    async def test_concurrent_runs_have_independent_max_uses(self) -> None:
        advisor_calls = 0

        async def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal advisor_calls
            advisor_calls += 1
            await asyncio.sleep(0)
            return ModelResponse(parts=[TextPart('advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(parts=[ToolCallPart('advisor', {'prompt': 'question'})])
            return ModelResponse(parts=[TextPart('done')])

        advisor = _ProviderFunctionModel('anthropic', advisor_model)
        agent = Agent(FunctionModel(executor), capabilities=[Advisor(advisor, max_uses=1)])

        await asyncio.gather(agent.run('first'), agent.run('second'))

        assert advisor_calls == 2

    @pytest.mark.parametrize('local', [True, False])
    async def test_callable_max_uses_sends_the_native_advisor_what_is_left(self, local: bool) -> None:
        seen: list[ModelRequestParameters] = []

        def executor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            _ProviderFunctionModel('anthropic', executor, supports_advisor=True),
            deps_type=int,
            capabilities=[Advisor('anthropic:claude-opus-4-8', local=local, max_uses=lambda ctx: 3 - ctx.deps)],
        )

        for used in range(4):
            await agent.run('Review this plan.', deps=used)

        assert [request.native_tools for request in seen] == [
            [AdvisorTool(model='claude-opus-4-8', max_uses=3)],
            [AdvisorTool(model='claude-opus-4-8', max_uses=2)],
            [AdvisorTool(model='claude-opus-4-8', max_uses=1)],
            [],
        ]
        assert [tool.name for tool in seen[-1].function_tools] == (['advisor'] if local else [])

    async def test_callable_max_uses_bounds_local_consultations_across_runs(self) -> None:
        @dataclass
        class Budget:
            used: int = 0

        budget = Budget(used=1)
        tool_returns: list[object] = []

        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            budget.used += 1
            return ModelResponse(parts=[TextPart('advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(
                    parts=[ToolCallPart('advisor', {'prompt': f'q{i}'}, tool_call_id=f'advisor-{i}') for i in range(3)]
                )
            tool_returns.extend(part.content for part in messages[-1].parts if isinstance(part, ToolReturnPart))
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(executor),
            deps_type=Budget,
            capabilities=[
                Advisor(_ProviderFunctionModel('anthropic', advisor_model), max_uses=lambda ctx: 3 - ctx.deps.used)
            ],
        )

        with agent.parallel_tool_call_execution_mode('sequential'):
            await agent.run('Ask three times.', deps=budget)
        await agent.run('Ask again.', deps=budget)

        assert budget.used == 3
        assert tool_returns == snapshot(
            [
                'advice',
                'advice',
                'Advisor consultation limit reached for this model request. Continue without further advice.',
                'Advisor consultation limit reached for this model request. Continue without further advice.',
                'Advisor consultation limit reached for this model request. Continue without further advice.',
                'Advisor consultation limit reached for this model request. Continue without further advice.',
            ]
        )

    async def test_openrouter_max_uses_selects_local_fallback(self) -> None:
        seen: list[ModelRequestParameters] = []

        def executor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart('done')])

        model = _ProviderFunctionModel('openrouter', executor, supports_advisor=True)
        agent = Agent(
            model,
            capabilities=[Advisor('openrouter:anthropic/claude-opus-4.8', max_uses=1)],
        )

        await agent.run('Review this plan.')

        assert seen[0].native_tools == []
        assert [tool.name for tool in seen[0].function_tools] == ['advisor']

    async def test_openrouter_without_max_uses_uses_native_advisor(self) -> None:
        seen: list[ModelRequestParameters] = []

        def executor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart('done')])

        model = _ProviderFunctionModel('openrouter', executor, supports_advisor=True)
        agent = Agent(
            model,
            capabilities=[Advisor('openrouter:anthropic/claude-opus-4.8')],
        )

        await agent.run('Review this plan.')

        assert seen[0].function_tools == []
        assert seen[0].native_tools == [AdvisorTool(model='anthropic/claude-opus-4.8')]

    async def test_local_advisor_shares_parent_usage_and_limits(self) -> None:
        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(parts=[ToolCallPart('advisor', {'prompt': 'Review this.'})])
            return ModelResponse(parts=[TextPart('done')])

        advisor = FunctionModel(lambda _messages, _info: ModelResponse(parts=[TextPart('advice')]))
        agent = Agent(FunctionModel(executor), capabilities=[Advisor(advisor)])

        result = await agent.run('Ask for advice.')

        assert result.usage.requests == 3

        with pytest.raises(UsageLimitExceeded, match='request_limit'):
            await agent.run('Ask for advice.', usage_limits=UsageLimits(request_limit=1))

    async def test_local_advisor_drops_token_counting_its_model_cannot_do(self) -> None:
        advisor = TestModel(custom_output_text='advice')
        agent = Agent(CountingModel(TestModel(custom_output_text='done')), capabilities=[Advisor(advisor)])

        result = await agent.run('Ask for advice.', usage_limits=UsageLimits(count_tokens_before_request=True))

        assert result.output == 'done'
        assert advisor.last_model_request_parameters is not None
        assert result.usage.requests == 3

    @pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
    @pytest.mark.parametrize('provider', ['openai-codex', 'openai-chatgpt'])
    async def test_local_advisor_drops_token_counting_on_openai_codex_and_chatgpt(
        self, allow_model_requests: None, provider: Literal['openai-codex', 'openai-chatgpt']
    ) -> None:
        """These providers serve no token counting, so the consultation runs again without the up-front count."""
        agent = Agent(
            CountingModel(TestModel(custom_output_text='done')),
            capabilities=[Advisor(openai_without_token_counting(provider, 'advice'))],
        )

        result = await agent.run('Ask for advice.', usage_limits=UsageLimits(count_tokens_before_request=True))

        assert result.output == 'done'
        assert [
            part.content
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ] == snapshot(['advice'])
        assert result.usage.requests == 3

    async def test_local_advisor_counts_tokens_before_its_request_when_its_model_can(self) -> None:
        advisor = TestModel(custom_output_text='advice')
        agent = Agent(
            CountingModel(TestModel(custom_output_text='done')),
            capabilities=[Advisor(CountingModel(advisor, input_tokens=5_000))],
        )

        with pytest.raises(UsageLimitExceeded, match='per_request_input_tokens_limit'):
            await agent.run(
                'Ask for advice.',
                usage_limits=UsageLimits(count_tokens_before_request=True, per_request_input_tokens_limit=1_000),
            )

        assert advisor.last_model_request_parameters is None

    async def test_local_advisor_is_not_rerun_after_a_request_is_counted_when_it_raises_not_implemented(self) -> None:
        advisor = TestModel(custom_output_text='advice')
        usage = RunUsage()

        @dataclass(init=False)
        class ConcurrentRequestBeforeFailModel(CountingModel):
            async def count_tokens(
                self,
                messages: list[ModelMessage],
                model_settings: ModelSettings | None,
                model_request_parameters: ModelRequestParameters,
            ) -> RequestUsage:
                usage.requests += 1
                raise NotImplementedError('no token counting after sibling request')

        agent = Agent(
            CountingModel(TestModel(custom_output_text='done')),
            capabilities=[Advisor(ConcurrentRequestBeforeFailModel(advisor))],
        )

        with pytest.raises(NotImplementedError, match='no token counting after sibling request'):
            await agent.run(
                'Ask for advice.',
                usage=usage,
                usage_limits=UsageLimits(count_tokens_before_request=True),
            )

        assert advisor.last_model_request_parameters is None

    async def test_local_unexpected_model_behavior_retries_executor(self) -> None:
        def advisor_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            raise UnexpectedModelBehavior('advisor did not return advice')

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if any(
                isinstance(part, ToolReturnPart) and part.outcome == 'retried'
                for message in messages
                for part in message.parts
            ):
                return ModelResponse(parts=[TextPart('continued without advice')])
            return ModelResponse(parts=[ToolCallPart('advisor', {'prompt': 'Review this.'})])

        agent = Agent(FunctionModel(executor), capabilities=[Advisor(FunctionModel(advisor_model))])

        result = await agent.run('Ask for advice.')

        assert result.output == 'continued without advice'

    @pytest.mark.parametrize(
        ('executor_provider', 'advisor_model', 'required_provider'),
        [
            ('openrouter', 'anthropic:claude-opus-4-8', 'anthropic'),
            ('anthropic', 'openrouter:anthropic/claude-opus-4.8', 'openrouter'),
        ],
    )
    async def test_native_mode_rejects_cross_provider_model_id(
        self,
        executor_provider: str,
        advisor_model: str,
        required_provider: str,
    ) -> None:
        executor = _ProviderFunctionModel(
            executor_provider,
            lambda _messages, _info: ModelResponse(parts=[TextPart('done')]),
            supports_advisor=True,
        )
        agent = Agent(executor, capabilities=[Advisor(advisor_model, local=False)])

        with pytest.raises(UserError, match=f'requires a {required_provider} executor'):
            await agent.run('Review this.')

    async def test_composes_duplicates_and_rejects_a_conflicting_tool_name(self) -> None:
        model = FunctionModel(lambda _messages, _info: ModelResponse(parts=[TextPart('done')]))

        # This branch pins the composing behaviour; `_RESOLVES_DUPLICATE_IDS` keeps the file
        # runnable against a released core that still raises (see its docstring).
        if _RESOLVES_DUPLICATE_IDS:  # pragma: lax no cover - depends on the installed core
            # An agent has one advisor, so two resolve to one rather than colliding -- which is
            # what lets two packaged harnesses that each carry an `Advisor` compose. The later
            # configuration wins where both state one.
            agent = Agent(model, capabilities=[Advisor(model, max_tokens=2048), Advisor(model, max_tokens=4096)])
            await agent.run('Review this.')
            merged = next(c for c in agent._root_capability.capabilities if isinstance(c, Advisor))  # pyright: ignore[reportPrivateUsage]
            assert merged.max_tokens == 4096
        else:  # pragma: no cover - depends on the installed core
            with pytest.raises(UserError, match="Capability id 'advisor' is used by multiple capabilities"):
                Agent(model, capabilities=[Advisor(model), Advisor(model)])

        def advisor(prompt: str) -> str:  # pragma: no cover
            return prompt

        agent = Agent(model, capabilities=[Advisor(model)], tools=[advisor])
        with pytest.raises(UserError, match='tool whose name conflicts'):
            await agent.run('Review this.')

    async def test_merged_native_advisor_sends_settings_only_one_instance_states(self) -> None:
        seen: list[ModelRequestParameters] = []

        def executor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            _ProviderFunctionModel('anthropic', executor, supports_advisor=True),
            capabilities=[
                Advisor('anthropic:claude-opus-4-8', max_tokens=2048, caching='1h'),
                Advisor('anthropic:claude-opus-4-8'),
            ],
        )

        await agent.run('Review this plan.')

        tool = seen[0].native_tools[0]
        assert isinstance(tool, AdvisorTool)
        assert tool == AdvisorTool(
            model='claude-opus-4-8', max_tokens=2048, provider_settings={'anthropic': {'caching': '1h'}}
        )

    async def test_native_advisor_with_caching_false_sends_no_provider_settings(self) -> None:
        seen: list[ModelRequestParameters] = []

        def executor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart('done')])

        model = _ProviderFunctionModel('anthropic', executor, supports_advisor=True)
        agent = Agent(model, capabilities=[Advisor('anthropic:claude-opus-4-8', local=False, caching=False)])
        await agent.run('Review this plan.')

        assert seen[0].native_tools == [AdvisorTool(model='claude-opus-4-8')]

    async def test_merged_local_advisor_uses_settings_only_one_instance_states(self) -> None:
        advisor_settings: list[ModelSettings | None] = []

        def advisor_model(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            advisor_settings.append(info.model_settings)
            return ModelResponse(parts=[TextPart('advice')])

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(parts=[ToolCallPart('advisor', {'prompt': 'How?'})])
            return ModelResponse(parts=[TextPart('done')])

        advisor = FunctionModel(advisor_model)
        agent = Agent(FunctionModel(executor), capabilities=[Advisor(advisor, max_tokens=2048), Advisor(advisor)])

        await agent.run('Plan the deployment.')

        assert advisor_settings == [ModelSettings(max_tokens=2048)]

    async def test_combined_advisor_keeps_the_subclass(self) -> None:
        @dataclass(init=False)
        class _CustomAdvisor(Advisor[None]):
            tag: str

            def __init__(self, tag: str, *, max_tokens: int | None = None, max_uses: int | None = None) -> None:
                super().__init__('test', max_tokens=max_tokens, max_uses=max_uses)
                self.tag = tag

        merged = _CustomAdvisor.combine([_CustomAdvisor('team', max_tokens=2048), _CustomAdvisor('team', max_uses=2)])
        assert isinstance(merged, _CustomAdvisor)
        per_run = await merged.for_run(RunContext(deps=None, model=TestModel(), usage=RunUsage()))

        for advisor in (merged, per_run):
            assert isinstance(advisor, _CustomAdvisor)
            assert (advisor.tag, advisor.max_tokens, advisor.max_uses) == ('team', 2048, 2)

    async def test_merged_openrouter_native_advisor_ignores_max_uses_with_a_warning(self) -> None:
        seen: list[ModelRequestParameters] = []

        def executor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart('done')])

        with pytest.warns(
            UserWarning, match=r'`max_uses=2`, .* is ignored\. Remove `max_uses` or `local=False`'
        ) as warned:
            agent = Agent(
                _ProviderFunctionModel('openrouter', executor, supports_advisor=True),
                capabilities=[
                    Advisor('openrouter:anthropic/claude-opus-4.8', max_uses=2),
                    Advisor('openrouter:anthropic/claude-opus-4.8', local=False),
                ],
            )

        await agent.run('Review this plan.')

        assert _merge_warning(warned).filename == __file__
        assert seen[0].native_tools == [AdvisorTool(model='anthropic/claude-opus-4.8')]

    def test_merged_openrouter_native_replacement_keeps_max_uses(self) -> None:
        native = AdvisorTool(model='anthropic/claude-opus-4.8')
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            merged = Advisor[None].combine(
                [
                    Advisor('openrouter:anthropic/claude-opus-4.8', native=native, local=False, max_uses=2),
                    Advisor('openrouter:anthropic/claude-opus-4.8', native=native, local=False),
                ]
            )
        assert isinstance(merged, Advisor)
        assert merged.max_uses == 2

    def test_merge_warning_points_at_the_run_call(self) -> None:
        def executor(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(_ProviderFunctionModel('openrouter', executor, supports_advisor=True))
        with pytest.warns(UserWarning, match=r'`max_uses=2`, .* is ignored') as warned:
            agent.run_sync(
                'Review this plan.',
                capabilities=[
                    Advisor('openrouter:anthropic/claude-opus-4.8', max_uses=2),
                    Advisor('openrouter:anthropic/claude-opus-4.8', local=False),
                ],
            )
        assert _merge_warning(warned).filename == __file__

    def test_merge_warning_points_at_a_direct_combine_call(self) -> None:
        with pytest.warns(UserWarning, match=r'`max_uses=2`, .* is ignored') as warned:
            Advisor[None].combine(
                [
                    Advisor('openrouter:anthropic/claude-opus-4.8', max_uses=2),
                    Advisor('openrouter:anthropic/claude-opus-4.8', local=False),
                ]
            )
        assert _merge_warning(warned).filename == __file__

    async def test_rebuilt_advisor_keeps_fields_set_after_construction(self) -> None:
        earlier = Advisor[None]('test', max_uses=2)
        earlier.description = 'Ask the senior engineer.'
        later = Advisor[None]('test')
        later.defer_loading = True

        merged = Advisor[None].combine([earlier, later])
        assert isinstance(merged, Advisor)
        per_run = await merged.for_run(RunContext(deps=None, model=TestModel(), usage=RunUsage()))

        assert per_run is merged
        assert (merged.id, merged.description, merged.defer_loading, merged.max_uses) == (
            'advisor',
            'Ask the senior engineer.',
            True,
            2,
        )

    def test_rejects_invalid_options(self) -> None:
        model = FunctionModel(lambda _messages, _info: ModelResponse(parts=[TextPart('done')]))
        with pytest.raises(ValueError, match=r'Advisor.max_uses must be at least 1'):
            Advisor(model, max_uses=0)
        with pytest.raises(ValueError, match=r'Advisor.max_tokens must be at least 1024'):
            Advisor(model, max_tokens=1023)
        with pytest.raises(ValueError, match=r'local=False.*model name'):
            Advisor(model, local=False)
        with pytest.raises(ValueError, match=r'local=False.*model name'):
            Advisor('test', local=False)
        with pytest.raises(ValueError, match=r'local=False.*model name'):
            Advisor('openai:gpt-5.4', local=False)
        with pytest.raises(ValueError, match=r'local=False.*model name'):
            Advisor('anthropic:', local=False)
        with pytest.raises(ValueError, match='not supported by OpenRouter'):
            Advisor('openrouter:anthropic/claude-opus-4.8', local=False, max_uses=1)

    def test_agent_spec_schema_publishes_its_fields(self) -> None:
        definitions = AgentSpec.model_json_schema_with_capabilities([Advisor])['$defs']

        assert set(definitions['spec_params_Advisor']['properties']) == {
            'model',
            'native',
            'local',
            'mode',  # TODO(harness 1.0, #12997): remove with the deprecated `Advisor.mode`.
            'max_uses',
            'max_tokens',
            'caching',
            'forward_history',
            'id',
            'defer_loading',
            'description',
        }
        assert definitions['short_spec_Advisor']['properties']['Advisor']['anyOf'][-1] == {'type': 'string'}

    @pytest.mark.parametrize(
        ('caching', 'ttl'),
        [
            (None, None),
            (False, False),
            (True, '5m'),
            ({}, '5m'),
            ('30m', '5m'),
            ('1h', '1h'),
            ({'retention': '12h'}, '1h'),
        ],
    )
    def test_caching_takes_a_cache_setting(self, caching: CacheSetting | None, ttl: str | bool | None) -> None:
        """Not a VCR test: constructor normalization sends no model request."""
        assert Advisor[None]('test', caching=caching).caching == ttl
        assert Advisor[None].from_spec('test', caching=caching).caching == ttl

    @pytest.mark.parametrize(
        ('caching', 'match'),
        [
            ('2h', 'Unknown `caching` retention'),
            ({'ttl': '1h'}, 'Unknown `caching` option'),
            ({'retention': '1h', 'messages': False}, 'would cache nothing'),
            ({'retention': '1h', 'messages': 'false'}, 'takes a bool for `messages`'),
        ],
    )
    def test_caching_rejects_what_it_cannot_honor(self, caching: object, match: str) -> None:
        """Not a VCR test: constructor validation sends no model request."""
        with pytest.raises(UserError, match=match):
            Advisor[None]('test', caching=caching)  # pyright: ignore[reportArgumentType]

    def test_caching_false_survives_a_merge(self) -> None:
        """Not a VCR test: `combine` sends no model request."""
        merged = Advisor[None].combine([Advisor[None]('test', caching='1h'), Advisor[None]('test', caching=False)])
        assert isinstance(merged, Advisor) and merged.caching is False

    def test_from_spec_forwards_its_fields(self) -> None:
        advisor = Advisor[None].from_spec(
            'test', native=False, id='team', description='The team.', defer_loading=True, max_uses=2
        )
        assert (advisor.id, advisor.description, advisor.defer_loading, advisor.max_uses) == (
            'team',
            'The team.',
            True,
            2,
        )
        assert (advisor.get_native_tools(), advisor.get_toolset() is not None) == ([], True)

        native_only = Advisor[None].from_spec('anthropic:claude-opus-4-8', local=False)
        assert (bool(native_only.get_native_tools()), native_only.get_toolset()) == (True, None)

    def test_agent_spec_passes_output_type_through(self) -> None:
        agent = Agent.from_spec(
            {'model': 'test', 'capabilities': [{'Advisor': {'model': 'test', 'native': False, 'output_type': int}}]},
            custom_capability_types=[Advisor],
        )

        [advisor] = [c for c in agent.root_capability.capabilities if isinstance(c, Advisor)]
        assert advisor.output_type is int

    async def test_loads_string_model_from_agent_spec(self) -> None:
        agent = Agent.from_spec(
            {
                'model': 'test',
                'capabilities': [
                    {
                        'Advisor': {
                            'model': 'test',
                            'native': False,
                        }
                    }
                ],
            },
            custom_capability_types=[Advisor],
        )

        result = await agent.run('Consult the advisor.')

        assert result.usage.requests == 3


class TestAdvisorNativeOrLocal:
    """`native` and `local` follow the `NativeOrLocalTool` contract, and the deprecated `mode` maps onto them.

    Unit tests: they pin which halves a configuration builds, which no provider recording shows.
    """

    # TODO(harness 1.0, #12997): remove this deprecated `mode` test.
    @pytest.mark.parametrize(
        ('mode', 'replacement', 'halves'),
        [
            ('auto', 'omit `mode`', (True, True)),
            ('native', 'pass `local=False`', (True, False)),
            ('local', 'pass `native=False`', (False, True)),
        ],
    )
    def test_deprecated_mode_builds_what_native_and_local_build(
        self, mode: Literal['auto', 'native', 'local'], replacement: str, halves: tuple[bool, bool]
    ) -> None:
        with pytest.warns(
            HarnessDeprecationWarning, match=rf'`Advisor\(mode={mode!r}\)` is deprecated: {re.escape(replacement)}'
        ) as warned:
            deprecated = Advisor[None]('anthropic:claude-opus-4-8', mode=mode)
        assert warned[0].filename == __file__
        current = {
            'auto': lambda: Advisor[None]('anthropic:claude-opus-4-8'),
            'native': lambda: Advisor[None]('anthropic:claude-opus-4-8', local=False),
            'local': lambda: Advisor[None]('anthropic:claude-opus-4-8', native=False),
        }[mode]()

        for advisor in (deprecated, current):
            assert (bool(advisor.get_native_tools()), advisor.get_toolset() is not None) == halves
            with pytest.warns(HarnessDeprecationWarning, match=r'`Advisor.mode` is deprecated'):
                assert advisor.mode == mode  # pyright: ignore[reportDeprecated]

    # TODO(harness 1.0, #12997): remove this deprecated `mode` test.
    def test_deprecated_mode_rejects_an_unknown_value_or_native_and_local(self) -> None:
        with pytest.raises(ValueError, match=r"Advisor.mode must be 'auto', 'native', or 'local'"):
            Advisor('test', mode='invalid')  # pyright: ignore[reportArgumentType]
        with pytest.raises(UserError, match=r'either the deprecated `mode` or `native`/`local`'):
            Advisor('anthropic:claude-opus-4-8', mode='native', local=False)

    # TODO(harness 1.0, #12997): remove this deprecated `mode` test.
    @pytest.mark.parametrize(('earlier', 'later'), [('native', 'auto'), ('auto', 'native'), ('local', 'native')])
    def test_merging_deprecated_modes_keeps_the_later_one(
        self, earlier: Literal['auto', 'native', 'local'], later: Literal['auto', 'native', 'local']
    ) -> None:
        """Each `mode` states both halves, so the later one wins outright, as merging the `mode` field did."""
        with pytest.warns(HarnessDeprecationWarning):
            capabilities = [Advisor[None]('anthropic:claude-opus-4-8', mode=m) for m in (earlier, later)]

        merged = Advisor[None].combine(capabilities)

        assert isinstance(merged, Advisor)
        with pytest.warns(HarnessDeprecationWarning):
            assert merged.mode == later  # pyright: ignore[reportDeprecated]

    @pytest.mark.parametrize('later_local', [True, None])
    @pytest.mark.parametrize('later_model', ['anthropic:claude-opus-4-8', 'openai:gpt-5.4'])
    def test_a_later_default_advisor_turns_the_local_fallback_back_on(
        self, later_model: str, later_local: Literal[True] | None
    ) -> None:
        """A default `Advisor` states `local=True`, as the default `mode='auto'` did, so it wins a merge.

        Keeping the earlier `local=False` instead would pair it with a model the native advisor can't use.
        """
        merged = Advisor[None].combine(
            [Advisor('anthropic:claude-opus-4-8', local=False), Advisor(later_model, local=later_local)]
        )

        assert isinstance(merged, Advisor)
        assert merged.get_toolset() is not None
        # TODO(harness 1.0, #12997): drop this deprecated `mode` check.
        with pytest.warns(HarnessDeprecationWarning):
            assert merged.mode == 'auto'  # pyright: ignore[reportDeprecated]

    # TODO(harness 1.0, #12997): remove this deprecated `mode` test.
    def test_setting_the_deprecated_mode_rebuilds_the_halves(self) -> None:
        advisor = Advisor[None]('anthropic:claude-opus-4-8')

        with pytest.warns(
            HarnessDeprecationWarning, match=r'`Advisor.mode` is deprecated: pass `native=False`'
        ) as warned:
            advisor.mode = 'local'  # pyright: ignore[reportDeprecated]

        assert warned[0].filename == __file__
        assert advisor.get_native_tools() == []
        assert advisor.get_toolset() is not None

    # TODO(harness 1.0, #12997): remove this deprecated `mode` test.
    def test_setting_an_invalid_deprecated_mode_leaves_the_advisor_unchanged(self) -> None:
        advisor = Advisor[None]('openrouter:anthropic/claude-opus-4.8', max_uses=2)

        with pytest.raises(ValueError, match=r"Advisor.mode must be 'auto', 'native', or 'local'"):
            advisor.mode = 'invalid'  # pyright: ignore[reportAttributeAccessIssue]
        with pytest.warns(HarnessDeprecationWarning), pytest.raises(ValueError, match='not supported by OpenRouter'):
            advisor.mode = 'native'  # pyright: ignore[reportDeprecated]

        assert advisor.get_toolset() is not None
        assert advisor.get_native_tools()

    def test_accepts_the_shared_capability_options(self) -> None:
        advisor = Advisor[None](
            'test', native=False, id='team_advisor', defer_loading=True, description='Ask the senior engineer.'
        )

        assert (advisor.id, advisor.defer_loading, advisor.description) == (
            'team_advisor',
            True,
            'Ask the senior engineer.',
        )
        toolset = advisor.get_toolset()
        assert toolset is not None
        assert toolset.id == 'team_advisor'

    # TODO(harness 1.0, #12997): remove this deprecated `mode` test.
    def test_agent_spec_accepts_the_deprecated_mode(self) -> None:
        with pytest.warns(HarnessDeprecationWarning, match=r"`Advisor\(mode='local'\)` is deprecated"):
            agent = Agent.from_spec(
                {'model': 'test', 'capabilities': [{'Advisor': {'model': 'test', 'mode': 'local'}}]},
                custom_capability_types=[Advisor],
            )

        [advisor] = [c for c in agent.root_capability.capabilities if isinstance(c, Advisor)]
        assert advisor.get_native_tools() == []

    def test_local_true_builds_the_advisor_tool(self) -> None:
        for advisor in (Advisor[None]('test', local=True), Advisor[None]('test')):
            assert isinstance(advisor.local, Tool)
            assert advisor.local.name == 'advisor'  # pyright: ignore[reportUnknownMemberType]

    async def test_a_custom_local_tool_replaces_the_advisor_tool(self) -> None:
        def ask_the_team(prompt: str) -> str:
            return f'Team says: {prompt}'

        def executor(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if not _has_tool_return(messages):
                return ModelResponse(parts=[ToolCallPart('ask_the_team', {'prompt': 'ship it?'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(executor), capabilities=[Advisor('anthropic:claude-opus-4-8', local=Tool(ask_the_team))]
        )
        result = await agent.run('Plan the deployment.')

        returns = [part.content for m in result.all_messages() for part in m.parts if isinstance(part, ToolReturnPart)]
        assert returns == ['Team says: ship it?']

    async def test_a_custom_local_tool_is_left_out_where_the_native_advisor_applies(self) -> None:
        seen: list[ModelRequestParameters] = []

        def executor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart('done')])

        def ask_the_team(prompt: str) -> str:
            return prompt  # pragma: no cover

        model = _ProviderFunctionModel('anthropic', executor, supports_advisor=True)
        agent = Agent(model, capabilities=[Advisor('anthropic:claude-opus-4-8', local=Tool(ask_the_team))])

        await agent.run('Plan the deployment.')

        assert seen[0].function_tools == []
        assert seen[0].native_tools == [AdvisorTool(model='claude-opus-4-8')]

    def test_a_local_replacement_rejects_options_only_the_built_tool_applies(self) -> None:
        def ask_the_team(prompt: str) -> str:
            return prompt  # pragma: no cover

        with pytest.raises(UserError, match=r'apply only to the built `advisor` tool'):
            Advisor('anthropic:claude-opus-4-8', local=ask_the_team, output_type=bool)
        with pytest.raises(UserError, match=r'apply only to the built `advisor` tool'):
            Advisor('anthropic:claude-opus-4-8', local=ask_the_team, forward_history=True)
        with pytest.raises(UserError, match=r'`local=` replacement is not supported on OpenRouter'):
            Advisor('openrouter:anthropic/claude-opus-4.8', local=ask_the_team, max_uses=1)

    async def test_typed_output_keeps_the_local_tool_beside_another_native_advisor(self) -> None:
        """A typed advisor never uses the native advisor, so another `AdvisorTool` doesn't displace its local tool."""
        seen: list[ModelRequestParameters] = []

        def executor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart('done')])

        model = _ProviderFunctionModel('anthropic', executor, supports_advisor=True)
        agent = Agent(
            model,
            capabilities=[
                NativeTool(AdvisorTool(model='claude-other')),
                Advisor('anthropic:claude-opus-4-8', output_type=int),
            ],
        )

        await agent.run('Plan the deployment.')

        assert [tool.name for tool in seen[0].function_tools] == ['advisor']
        assert seen[0].native_tools == [AdvisorTool(model='claude-other')]

    @pytest.mark.parametrize('local', [True, False])
    async def test_for_run_reuses_the_advisor(self, local: bool) -> None:
        """The local consultation count lives on the run, so a run needs no copy of the advisor to keep it."""
        ctx = RunContext(
            deps=None,
            model=_ProviderFunctionModel('anthropic', lambda _m, _i: ModelResponse(parts=[])),
            usage=RunUsage(),
        )
        advisor = Advisor[None]('anthropic:claude-opus-4-8', local=local, max_uses=1)

        assert await advisor.for_run(ctx) is advisor

    async def test_a_subclass_keeps_its_own_id(self) -> None:
        """A subclass's class-level `id` survives construction, as it did before `id` was a parameter."""

        class ResearchAdvisor(Advisor[object]):
            id = 'research_advisor'

        class ReviewAdvisor(Advisor[object]):
            id = 'review_advisor'

        def executor(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('done')])

        research = ResearchAdvisor('test', native=False)
        toolset = research.get_toolset()
        assert toolset is not None
        assert (research.id, toolset.id) == ('research_advisor', 'research_advisor')
        assert ResearchAdvisor('test', id='custom').id == 'custom'
        assert ResearchAdvisor('test', id='advisor').id == 'advisor'
        assert ResearchAdvisor.from_spec('test').id == 'research_advisor'

        agent = Agent(
            FunctionModel(executor),
            capabilities=[
                PrefixTools(research, prefix='research'),
                PrefixTools(ReviewAdvisor('test', native=False), prefix='review'),
            ],
        )
        assert (await agent.run('Plan the deployment.')).output == 'done'

    def test_rejects_unsupported_native_and_local_combinations(self) -> None:
        with pytest.raises(UserError, match=r'both `native` and `local` cannot be False'):
            Advisor('test', native=False, local=False)
        with pytest.raises(UserError, match=r'both `native` and `local` cannot be False'):
            Advisor('test', native=False, local=False, output_type=bool)
        with pytest.raises(UserError, match=r'`local=.duckduckgo.` is not supported'):
            Advisor('test', local='duckduckgo')  # pyright: ignore[reportArgumentType]
        with pytest.raises(UserError, match=r'native advisor tool, which returns text'):
            Advisor('test', native=AdvisorTool(model='claude-opus-4-8'), output_type=bool)

    def test_custom_output_never_builds_the_native_advisor(self) -> None:
        advisor = Advisor[None]('anthropic:claude-opus-4-8', output_type=bool)

        assert advisor.get_native_tools() == []
        with pytest.warns(HarnessDeprecationWarning):
            # TODO(harness 1.0, #12997): drop this deprecated `mode` check.
            assert advisor.mode == 'auto'  # pyright: ignore[reportDeprecated]
