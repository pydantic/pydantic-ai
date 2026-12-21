"""A lead run whose tool delegates, in a child workflow, to an agent that adds to the lead's usage.

Shared by the engine suites, which each add their durability capability, child-workflow metadata and way to fail
a child.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from typing import Any

from pydantic_ai import Agent, FunctionToolset, ModelMessage, ModelResponse, RunContext, TextPart, ToolCallPart
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits

ROLL_UP_CASES: list[tuple[int | None, Decimal | None, str]] = [
    (None, None, 'usage.requests=3 usage.input_tokens=110 usage.output_tokens=12 usage.tool_calls=1'),
    # Raised at the parent's next request, which checks the child's merged usage first (before the patch, at the merge).
    (
        50,
        None,
        'The next request would exceed the total_tokens_limit of 50 (total_tokens=116). Consider raising the limit, '
        'or see the docs on usage limits for budget-aware patterns: https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits',
    ),
    (
        None,
        Decimal('0.25'),
        "The next request would exceed the `cost_limit` of 0.25 (`cost`=Decimal('0.51')). Consider raising the limit, or "
        'see the docs on usage limits for budget-aware patterns: https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits',
    ),
]
"""`(total_tokens_limit, cost_limit, outcome)` of the `'delegate once'` prompt."""

PARALLEL_OUTCOME = (
    'child saw requests=2 input_tokens=105; child saw requests=2 input_tokens=105; '
    'usage.requests=4 usage.input_tokens=210 usage.output_tokens=22 usage.tool_calls=2'
)
"""Outcome of the `'delegate twice'` prompt: neither child saw the other's usage, and the lead got both."""


def _delegate_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart('delegated')], usage=RequestUsage(input_tokens=100, output_tokens=10, cost=Decimal('0.5'))
    )


def _lead_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    parts = [part for message in messages for part in message.parts]
    prompt = next(part.content for part in parts if isinstance(part, UserPromptPart))
    assert isinstance(prompt, str)
    if any(isinstance(part, ToolReturnPart) for part in parts):
        response = [TextPart('done')]
    elif prompt == 'delegate twice':
        response = [ToolCallPart('delegate_usage', {}), ToolCallPart('delegate_usage', {})]
    else:
        # `'delegate once'`, or `'fail <n>'` to fail the child's first `n` attempts after it delegated.
        failing_attempts = int(prompt.removeprefix('fail ')) if prompt.startswith('fail ') else 0
        response = [ToolCallPart('delegate_usage', {'failing_attempts': failing_attempts})]
    return ModelResponse(parts=response, usage=RequestUsage(input_tokens=5, output_tokens=1, cost=Decimal('0.01')))


def usage_agents(
    *,
    delegate_name: str,
    lead_name: str,
    durability: Callable[[], AbstractCapability[None]],
    child_workflow: dict[str, Any],
    fail_attempt: Callable[[int], None],
) -> tuple[Agent[None, str], Agent[None, str]]:
    """The delegate and lead agents. `child_workflow` is the delegating tool's metadata."""
    delegate = Agent(
        FunctionModel(_delegate_model), name=delegate_name, deps_type=type(None), capabilities=[durability()]
    )
    toolset = FunctionToolset[None](id=f'{lead_name}_tools')

    @toolset.tool(metadata=child_workflow)
    async def delegate_usage(ctx: RunContext[None], failing_attempts: int = 0) -> str:
        await delegate.run('delegate this', usage=ctx.usage)
        fail_attempt(failing_attempts)
        return f'child saw requests={ctx.usage.requests} input_tokens={ctx.usage.input_tokens}'

    lead = Agent(
        FunctionModel(_lead_model),
        name=lead_name,
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[durability()],
    )
    return delegate, lead


async def run_lead(
    lead: Agent[None, str], prompt: str, total_tokens_limit: int | None, cost_limit: Decimal | None = None
) -> str:
    """Run the lead and describe how it ended, with what the children saw for `'delegate twice'`."""
    usage = RunUsage()
    try:
        limits = UsageLimits(total_tokens_limit=total_tokens_limit, cost_limit=cost_limit)
        result = await lead.run(prompt, usage=usage, usage_limits=limits)
    except UsageLimitExceeded as e:
        return str(e)
    except Exception as e:
        return f'{type(e).__name__}: {_describe(usage)}'
    seen = ''
    if prompt == 'delegate twice':
        seen = ''.join(
            f'{part.content}; '
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        )
    return seen + _describe(result.usage)


def _describe(usage: RunUsage) -> str:
    return f'{usage.requests=} {usage.input_tokens=} {usage.output_tokens=} {usage.tool_calls=}'
