"""A `CodeMode` agent whose one `run_code` call makes nested tool calls, shared by the durable-engine tests."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai_harness import ToolBudgets, ToolGuardrail, ToolOutputLimits
from pydantic_ai_harness.tool_output_limits import Band, LocalFileOverflowStore, Spill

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


def spilled(output: str, spill_dir: Path) -> tuple[int, list[str]]:
    """How many payloads were spilled to `spill_dir`, and the spill handles the run's output names."""
    files = [path for path in spill_dir.rglob('*') if path.is_file()]
    return len(files), re.findall(r"stored to handle '[^']*/([^'/]+)'", output)


CAPABILITIES: dict[str, Callable[[Path], AbstractCapability[None]]] = {
    'tool_budgets': lambda spill_dir: ToolBudgets(per_tool={'add': 2}),
    # A budget of one refuses the second nested call, which shows the hook really ran for it.
    'tool_budgets_refusing': lambda spill_dir: ToolBudgets(per_tool={'add': 1}),
    'tool_guardrail': lambda spill_dir: ToolGuardrail(
        guard=lambda call: True, result_guard=lambda result: True, id='guard'
    ),
    # Spilling every `add` result makes each nested call name its spill, which reads the run's spill names.
    'tool_output_limits': lambda spill_dir: ToolOutputLimits(
        per_tool={'add': [Band(over=1, action=Spill())]}, store=LocalFileOverflowStore(base_dir=spill_dir)
    ),
}


EXPECTED_ADDITIONS: dict[str, list[tuple[int, int]]] = {name: [(3, 4), (5, 6)] for name in CAPABILITIES} | {
    'tool_budgets_refusing': [(3, 4)]
}
