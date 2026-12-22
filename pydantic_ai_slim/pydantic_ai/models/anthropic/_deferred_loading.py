"""Tools a request sends with `defer_loading`: their order in `tools`, and the guard against all of them deferred."""

from __future__ import annotations as _annotations

from anthropic.types.beta import BetaToolParam, BetaToolUnionParam

from ...exceptions import UserError
from ...messages import ModelMessage
from ...native_tools._tool_search import ToolSearchTool
from ...toolsets._deferred_capability_loader import DEFERRED_TOOLS_PLACEHOLDER_NAME
from ...toolsets._tool_search import discovered_tool_names_in_order
from .. import ModelRequestParameters


def revealed_deferred_tool_order(
    messages: list[ModelMessage], model_request_parameters: ModelRequestParameters
) -> list[str]:
    """Order revealed non-corpus deferred entries at the tail by their first reveal in history.

    Deferred entries are outside Anthropic's cache key, so this is a determinism rule, not a cache rule.
    A mid-run newcomer (`introduced_tool_names`) is declared deferred for the same reason and joins them.

    Without a tool-search surface, `resolve_request_tools` declares a deferred tool from the first request, so its
    reveal leaves it where earlier requests sent it: moving it would reorder entries already sent. A tool gated on a
    deferred capability isn't listed until the capability loads, so it is first declared where it is revealed.
    """
    tool_defs = model_request_parameters.tool_defs
    tool_search_on_wire = any(isinstance(tool, ToolSearchTool) for tool in model_request_parameters.native_tools)
    return [
        name
        for name in discovered_tool_names_in_order(messages)
        if name in tool_defs
        and (
            name in model_request_parameters.introduced_tool_names
            or (
                tool_defs[name].defer_loading
                and (
                    tool_search_on_wire
                    or tool_defs[name].capability_id in model_request_parameters.deferred_capability_ids
                )
            )
        )
        and tool_defs[name].with_native is None
        and model_request_parameters.visibility_of(name) == 'deferred'
    ]


def validate_wire_tools_not_all_deferred(tools: list[BetaToolUnionParam]) -> None:
    """Raise before sending a `tools` list in which every tool has `defer_loading=True`, which Anthropic rejects."""
    if tools and all(tool.get('defer_loading') is True for tool in tools):
        raise UserError(
            'Anthropic rejects a request whose wire tools all have `defer_loading=True`. '
            'Make at least one tool visible, or add a tool-search surface or capability catalog.'
        )


def append_revealed_tool_params(tools: list[BetaToolUnionParam], revealed_tool_order: list[str]) -> None:
    """Move revealed deferred definitions behind the request's stable tool segments."""
    by_name = {tool.get('name'): tool for tool in tools}
    revealed_names = [name for name in revealed_tool_order if name in by_name]
    if revealed_names:
        revealed_name_set = set(revealed_names)
        tools[:] = [tool for tool in tools if tool.get('name') not in revealed_name_set] + [
            by_name[name] for name in revealed_names
        ]


def declare_deferred_tools_placeholder(
    tools: list[BetaToolUnionParam], model_request_parameters: ModelRequestParameters, *, standalone: bool
) -> None:
    """Declare a placeholder deferred tool, so the first real deferred tool of the conversation isn't its first one.

    The first deferred declaration of a request adds a one-time preamble to the prompt on some models, which moves
    the cached prefix on the request where it appears. A run that may reveal deferred tools later declares the
    placeholder from its first request instead. The model never sees a deferred entry's name or schema, so it
    can't name or call it. It is wire-only: it is in no tool list or history, and `count_tokens` sends it too.

    It is left out where a native tool-search tool is declared (the tool-search corpus already declares deferred
    entries), where the model doesn't take standalone `defer_loading`, and where every other entry is deferred,
    since Anthropic rejects a request whose tools all are (`validate_wire_tools_not_all_deferred` judges that).
    """
    if (
        not standalone
        or not model_request_parameters.may_add_deferred_tools
        or any(isinstance(tool, ToolSearchTool) for tool in model_request_parameters.native_tools)
        or all(tool.get('defer_loading') is True for tool in tools)
    ):
        return
    placeholder: BetaToolParam = {
        'name': DEFERRED_TOOLS_PLACEHOLDER_NAME,
        'description': 'Placeholder that lets deferred tools be added later; never callable.',
        'input_schema': {'type': 'object', 'properties': {}},
        'defer_loading': True,
    }
    # Ahead of every other deferred entry, so one declared later (a revealed tool, a newcomer) follows it and the
    # deferred entries of an earlier request stay a prefix of a later one's.
    first_deferred = next((i for i, tool in enumerate(tools) if tool.get('defer_loading') is True), len(tools))
    tools.insert(first_deferred, placeholder)
