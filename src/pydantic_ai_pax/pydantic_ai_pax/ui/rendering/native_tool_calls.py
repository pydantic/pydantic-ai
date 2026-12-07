"""Tool calls a provider runs itself, such as web search or an MCP server, as function tool events for display."""

from typing import cast
from urllib.parse import urlsplit

from pydantic_ai import AgentStreamEvent, FunctionToolCallEvent, FunctionToolResultEvent, PartEndEvent, PartStartEvent
from pydantic_ai.messages import (
    NativeToolCallPart,
    NativeToolReturnPart,
    ToolCallPart,
    ToolReturnPart,
)


class NativeToolCallEvent(FunctionToolCallEvent):
    """A provider's native tool call, shown like a function tool call."""


class NativeToolResultEvent(FunctionToolResultEvent):
    """A provider's native tool result, its content a short summary."""


def native_call(part: NativeToolCallPart) -> ToolCallPart:
    """`part` as a function tool call: an MCP call as `server/tool` with the tool's arguments."""
    args = part.args_as_dict()
    name = part.tool_name.removeprefix('mcp_server:')
    if args.get('action') == 'call_tool' and isinstance(tool := args.get('tool_name'), str):
        name, args = f'{name}/{tool}', args.get('tool_args', {})
    return ToolCallPart(_provider_marked(name, part.provider_name), args, part.tool_call_id)


def native_result(part: NativeToolReturnPart) -> ToolReturnPart:
    """`part` as a function tool return, its content a short summary."""
    fields = _fields(part.content)
    failed = fields.get('is_error') is True or fields.get('error') is not None
    name = _provider_marked(part.tool_name.removeprefix('mcp_server:'), part.provider_name)
    return ToolReturnPart(name, _summary(part), part.tool_call_id, outcome='failed' if failed else part.outcome)


def native_tool_event(part: NativeToolCallPart | NativeToolReturnPart) -> NativeToolCallEvent | NativeToolResultEvent:
    """`part` as a function tool event."""
    if isinstance(part, NativeToolCallPart):
        return NativeToolCallEvent(native_call(part))
    return NativeToolResultEvent(native_result(part))


def native_stream_event(event: AgentStreamEvent) -> NativeToolCallEvent | NativeToolResultEvent | None:
    """A native call once its arguments finished streaming, or its result as it arrives."""
    if isinstance(event, PartEndEvent) and isinstance(event.part, NativeToolCallPart):
        return native_tool_event(event.part)
    if isinstance(event, PartStartEvent) and isinstance(event.part, NativeToolReturnPart):
        return native_tool_event(event.part)
    return None


def _provider_marked(name: str, provider_name: str | None) -> str:
    return f'{name} ({provider_name or "provider"})'


def _summary(part: NativeToolReturnPart) -> str:
    """An MCP tool's text, the number of sources and their domains for a search, or the result as the model got it."""
    texts = [
        text
        for item in _items(_fields(part.content).get('content'))
        if isinstance(text := _fields(item).get('text'), str)
    ]
    if texts:
        return '\n'.join(texts)
    urls = list(dict.fromkeys(_urls(part.content)))
    if urls:
        domains = list(dict.fromkeys(_host(url) for url in urls))
        return f'{len(urls)} result{"s" if len(urls) != 1 else ""}: {", ".join(domains)}'
    return part.model_response_str(wrap_if_error=False)


def _host(url: str) -> str:
    try:
        host = urlsplit(url).hostname
    except ValueError:
        host = None
    return host or 'link'


def _fields(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _items(value: object) -> list[object]:
    return cast(list[object], value) if isinstance(value, list) else []


def _urls(content: object, depth: int = 6) -> list[str]:
    """Every `url` or `uri` in `content` down to `depth` levels, in order, one per object."""
    if depth == 0:
        return []
    fields = _fields(content)
    own = [value for key in ('url', 'uri') if isinstance(value := fields.get(key), str)]
    nested = [*_items(content), *fields.values()]
    return own[:1] + [url for value in nested for url in _urls(value, depth - 1)]
