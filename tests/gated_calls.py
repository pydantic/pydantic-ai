"""Calls a scripted model makes to a tool whose definition is below `'operator'`, through the tool's gate tool.

A capability lowered with `with_authority()` offers its tools through one gate tool named for its `id` (see
`DefinitionGate`), so a test model that calls such a tool calls the gate tool, naming the tool and its arguments.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from pydantic_ai.messages import ToolCallPart
from pydantic_ai.toolsets._definition_authority import GateWording
from pydantic_ai.toolsets._definition_gate import gate_tool_name


def gate_tool(namespace: str) -> str:
    """The name of the gate tool of the capability or toolset whose `id` is `namespace`."""
    return gate_tool_name(namespace, GateWording())


def gated_call(namespace: str, tool_name: str, args: Mapping[str, object], *, tool_call_id: str) -> ToolCallPart:
    """A call to `tool_name` through the gate tool of the capability or toolset whose `id` is `namespace`."""
    return ToolCallPart(
        gate_tool(namespace), {'tool_name': tool_name, 'args_json': json.dumps(args)}, tool_call_id=tool_call_id
    )
