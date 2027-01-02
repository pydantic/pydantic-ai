"""Repair malformed JSON before tool schema validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

try:
    import json_repair
except ImportError as _import_error:
    raise ImportError(
        '`json-repair` is required for `RepairToolArguments`. Install `pydantic-ai-harness[coder]` to use `Coder`, '
        'or `pydantic-ai-harness[repair-tool-arguments]` to use `RepairToolArguments` on its own.'
    ) from _import_error

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, RawToolArgs
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import AgentDepsT, ToolDefinition


@dataclass
class RepairToolArguments(AbstractCapability[AgentDepsT]):
    """Repair malformed JSON tool arguments with `json-repair`.

    Valid JSON and parsed arguments pass through unchanged. Repairs are heuristic;
    normal schema validation and retries still apply after a repair attempt.
    """

    telemetry_namespace = 'repair_tool_arguments'

    id: str | None = field(default='repair_tool_arguments', kw_only=True)
    """Fixed, so two `RepairToolArguments` on one agent, such as one of your own beside `Coder`'s, combine into one.

    A run-level instance replaces the agent's. Pass a distinct `id` to keep them apart.
    """

    async def before_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
    ) -> RawToolArgs:
        """Repair malformed JSON arguments before normal tool schema validation.

        A repair is also written back to `call`, the part in the run's message history, so later
        requests replay the arguments that ran rather than the malformed ones. The model's original
        arguments and provider item ID are kept in `call.provider_details` when the call has a
        `provider_name`.
        """
        if not isinstance(args, str):
            return args
        try:
            json.loads(args)
        except (ValueError, RecursionError):  # also integers past the digit limit
            attributes = {'gen_ai.tool.name': call.tool_name, 'gen_ai.tool.call.id': call.tool_call_id}
            with ctx.instrumentation.open_span('repair_tool_arguments', attributes=attributes) as span:
                try:
                    repaired = json_repair.repair_json(args, skip_json_loads=True, ensure_ascii=False)
                except (ValueError, RecursionError):
                    span.set_attribute('pydantic_ai.repair_tool_arguments.outcome', 'failed')
                    return args
                span.set_attribute('pydantic_ai.repair_tool_arguments.outcome', 'repaired')
            _write_back(call, original=args, repaired=repaired)
            return repaired
        return args


def _write_back(call: ToolCallPart, *, original: str, repaired: str) -> None:
    """Record *repaired* as the arguments of *call* in history, keeping the original where possible.

    The provider item ID is dropped too: OpenAI Responses replays its own stored copy of a call
    that keeps its item ID, so the repaired arguments would never reach the model.
    """
    if call.provider_name is not None:
        details = {'original_args': original}
        if call.id is not None:
            details['original_id'] = call.id
        call.provider_details = {**(call.provider_details or {}), **details}
    call.args = repaired
    call.id = None
