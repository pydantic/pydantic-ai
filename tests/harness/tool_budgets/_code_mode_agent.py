"""A `CodeMode` agent whose one `run_code` call makes a nested tool call, shared by the durable-engine repros."""

from __future__ import annotations

from collections.abc import Callable

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai_harness import ToolBudgets

additions: list[tuple[int, int]] = []


def code_mode_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code':
                    return ModelResponse(parts=[TextPart(f'done: {part.content}')])
    return ModelResponse(
        parts=[ToolCallPart('run_code', {'code': 'await add(a=3, b=4)\nawait add(a=5, b=6)'}, tool_call_id='code')]
    )


def add(a: int, b: int) -> int:
    """Add two numbers."""
    additions.append((a, b))
    return a + b


def _guardrail() -> AbstractCapability[None]:
    from pydantic_ai_harness import ToolGuardrail

    return ToolGuardrail(guard=lambda call: True, result_guard=lambda result: True, id='guard')


def _output_limits() -> AbstractCapability[None]:
    from pydantic_ai_harness import ToolOutputLimits
    from pydantic_ai_harness.tool_output_limits import LocalFileOverflowStore

    return ToolOutputLimits(store=LocalFileOverflowStore())


CAPABILITIES: dict[str, Callable[[], AbstractCapability[None]]] = {
    'tool_budgets': lambda: ToolBudgets(per_tool={'add': 2}),
    # A budget of one refuses the second nested call, which shows the hook really ran for it.
    'tool_budgets_refusing': lambda: ToolBudgets(per_tool={'add': 1}),
    'tool_guardrail': _guardrail,
    'tool_output_limits': _output_limits,
}


EXPECTED_ADDITIONS: dict[str, list[tuple[int, int]]] = {name: [(3, 4), (5, 6)] for name in CAPABILITIES} | {
    'tool_budgets_refusing': [(3, 4)]
}
