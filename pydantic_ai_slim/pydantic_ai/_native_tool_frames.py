"""Another provider's native tool calls and results as text, for a model that can't send them back natively.

Every message in a history is represented to each model, so a conversation that moves between providers keeps one
account of what happened: a native tool call or result a model can't replay goes to it as a `<pyai:native_tool_call>`
or `<pyai:native_tool_result>` frame in the assistant turn it's in, rather than being left out
(https://github.com/pydantic/pydantic-ai/issues/14793). `Model.prepare_messages` decides which parts that is, and
moves the frames to a user turn ahead of the reply on a model that imitates assistant formatting.

The body is compact JSON of the part's readable fields, picked by native tool kind from the fields each provider's
adapter stores (`_CALL_FIELDS`, `_RESULT_SHAPES`), or, for a kind or shape these don't know, the part's `args` or
`content` without the fields only the provider can read (`_OPAQUE_KEYS`). `provider_details` is never rendered: it holds
signatures, encrypted results and raw wire items. The body is data from a tool, so every `<` and `>` in it is a JSON
escape: text in it can't open or close a tag, and it still decodes to what the provider returned. A body past
`NATIVE_TOOL_FRAME_BUDGET` characters is cut there. The frame is a function of the part alone, so a history renders to
the same bytes on every request.
"""

from __future__ import annotations as _annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Final, TypeAlias

from ._framing import NATIVE_TOOL_CALL_TAG, NATIVE_TOOL_RESULT_TAG, frame, neutralize_lookalike_frames
from ._utils import is_list, is_str_dict
from .messages import (
    BinaryContent,
    ModelMessage,
    ModelResponse,
    ModelResponsePart,
    NativeToolCallPart,
    NativeToolReturnPart,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    TextPart,
)
from .native_tools import (
    CodeExecutionTool,
    FileSearchTool,
    ImageGenerationTool,
    MCPServerTool,
    WebFetchTool,
    WebSearchTool,
    XSearchTool,
)

__all__ = (
    'CITATION_MARKER',
    'NATIVE_TOOL_FRAME_BUDGET',
    'NATIVE_TOOL_FRAME_TRUNCATED',
    'NativeToolPart',
    'frame_native_tool_parts',
    'native_tool_frame',
)

NativeToolPart: TypeAlias = NativeToolCallPart | NativeToolReturnPart

NATIVE_TOOL_FRAME_BUDGET: Final = 4096
"""The most characters of a native tool frame's body: a longer one is cut there and ends in
`NATIVE_TOOL_FRAME_TRUNCATED`.

Fixed, so the frame is a function of the part alone and a history renders to the same bytes on every request.
"""

NATIVE_TOOL_FRAME_TRUNCATED: Final = ' [truncated]'

CITATION_MARKER: Final = r'\ue200cite(?:\ue202\w+)+\ue201'
"""OpenAI's private citation syntax in web search results, which only the response that ran the search resolves."""

_CITATION_MARKER_RE = re.compile(CITATION_MARKER)

_OPAQUE_KEYS: Final = frozenset(
    {
        # Anthropic's encrypted web search page content, redacted advisor result and encrypted code output.
        'encrypted_content',
        'encrypted_index',
        'encrypted_stdout',
        # Signatures only the provider that made them verifies.
        'signature',
        'thought_signature',
        # Server-side IDs that mean nothing to another provider.
        'container_id',
        'file_id',
        'chunk_id',
        # OpenAI's ref to a web search result, which only the response that ran the search resolves.
        'ref_id',
    }
)
"""Keys left out at any depth of a body: data only the provider that produced the part can read or resolve."""

_KIND_ALIASES: Final[Mapping[str, str]] = {
    # The kind older Anthropic histories recorded web search results under.
    'web_search_tool_result': WebSearchTool.kind,
}

_CALL_FIELDS: Final[Mapping[str, Mapping[str, str]]] = {
    # Anthropic, OpenAI, xAI and Groq send `query`; Google, Google Interactions and DeepSeek `queries`; OpenAI's
    # `open_page` and `find_in_page` actions a `url` and a `pattern`.
    WebSearchTool.kind: {'query': 'query', 'queries': 'queries', 'url': 'url', 'pattern': 'pattern'},
    # Anthropic sends `url`, Google and Google Interactions `urls`.
    WebFetchTool.kind: {'url': 'url', 'urls': 'urls'},
    # `code` everywhere but Bedrock Nova (`snippet`) and Anthropic's bash and text editor variants (`command` and the
    # file it edits).
    CodeExecutionTool.kind: {
        'code': 'code',
        'snippet': 'code',
        'command': 'command',
        'path': 'path',
        'file_text': 'file_text',
        'old_str': 'old_str',
        'new_str': 'new_str',
    },
    FileSearchTool.kind: {'queries': 'queries', 'query': 'query'},
    MCPServerTool.kind: {'action': 'action', 'tool_name': 'tool_name', 'tool_args': 'tool_args'},
    XSearchTool.kind: {'query': 'query'},
}
"""Per native tool kind, the call `args` fields shown, and the name each is shown under."""


@dataclass(frozen=True)
class _ResultShape:
    """Where the readable fields of a native tool kind's results are, across the providers that run it."""

    fields: Mapping[str, str] = field(default_factory=dict[str, str])
    """The fields of a dict result shown, and the name each is shown under. A dotted key reads a nested dict."""

    items: Mapping[str, str] = field(default_factory=dict[str, str])
    """The fields of each item of a list result shown, and the name each is shown under."""

    item_lists: tuple[str, ...] = ()
    """The keys a dict result holds its list of items under, in order of preference."""


_RESULT_SHAPES: Final[Mapping[str, _ResultShape]] = {
    # Anthropic: a list of `web_search_result` blocks, or an error block. OpenAI: `results` or `sources`. Groq:
    # `results`. Google: a list of grounding chunks with a `uri`, or `sources`.
    WebSearchTool.kind: _ResultShape(
        fields={'error_code': 'error_code'},
        items={'title': 'title', 'url': 'url', 'uri': 'url', 'page_age': 'page_age'},
        item_lists=('results', 'sources'),
    ),
    # Anthropic: one `web_fetch_result` with the page as a document, or an error block. DeepSeek: a status and the
    # `page` read. Google and Google Interactions: a list of URLs with a retrieval status.
    WebFetchTool.kind: _ResultShape(
        fields={
            'content.title': 'title',
            'page.title': 'title',
            'url': 'url',
            'page.url': 'url',
            'status': 'status',
            'error_code': 'error_code',
        },
        items={
            'url': 'url',
            'retrieved_url': 'url',
            'status': 'status',
            'url_retrieval_status': 'status',
        },
    ),
    # Anthropic, xAI: `stdout`, `stderr` and a return code. Bedrock Nova the same in camel case. Google: `output` and
    # `outcome`. OpenAI: `logs`. Google Interactions returns the output as a string, shown as it is.
    CodeExecutionTool.kind: _ResultShape(
        fields={
            'stdout': 'stdout',
            'stdOut': 'stdout',
            'stderr': 'stderr',
            'stdErr': 'stderr',
            'return_code': 'return_code',
            'exitCode': 'return_code',
            'output': 'output',
            'outcome': 'outcome',
            'logs': 'logs',
            'error_code': 'error_code',
        },
    ),
    # OpenAI: `results` with a `filename`. Google: a list of retrieved contexts. xAI: `search_matches`.
    FileSearchTool.kind: _ResultShape(
        items={'filename': 'title', 'title': 'title', 'uri': 'url', 'text': 'text', 'chunk_content': 'text'},
        item_lists=('results', 'search_matches'),
    ),
    ImageGenerationTool.kind: _ResultShape(fields={'status': 'status', 'revised_prompt': 'revised_prompt'}),
    # Anthropic: `content` and `is_error`. OpenAI: `output` and `error`, or the `tools` a server lists.
    MCPServerTool.kind: _ResultShape(
        fields={'output': 'output', 'content': 'content', 'error': 'error', 'is_error': 'is_error', 'tools': 'tools'}
    ),
    XSearchTool.kind: _ResultShape(fields={'citations': 'citations'}),
}
"""Per native tool kind, where the readable fields of its results are."""


def frame_native_tool_parts(
    messages: list[ModelMessage], frames: Callable[[ModelResponse, NativeToolPart], bool]
) -> list[ModelMessage]:
    """`messages` with each native tool part that `frames` picks replaced by a `TextPart` holding its frame, in place.

    Tool search parts are left as they are: `prepare_messages` translates those into a local tool search exchange. A
    response without a picked part is kept as it is, and `messages` itself is returned when nothing is picked.
    """
    framed: list[ModelMessage] | None = None
    for index, message in enumerate(messages):
        if not isinstance(message, ModelResponse):
            continue
        parts = [_framed_part(message, part, frames) for part in message.parts]
        if any(new is not old for new, old in zip(parts, message.parts)):
            if framed is None:
                framed = list(messages)
            framed[index] = replace(message, parts=parts)
    return messages if framed is None else framed


def _framed_part(
    message: ModelResponse, part: ModelResponsePart, frames: Callable[[ModelResponse, NativeToolPart], bool]
) -> ModelResponsePart:
    """`part` as a `TextPart` holding its frame, where `frames` picks it, or `part` itself.

    A Gemini thought signature on `part` stays on the frame, with the part's `provider_name` to judge it by: Gemini
    rejects a later function call whose signature went missing, and the Google adapters send a text part's signature
    back where they accept it. It's never part of the frame's body.
    """
    if (
        not isinstance(part, NativeToolCallPart | NativeToolReturnPart)
        or isinstance(part, NativeToolSearchCallPart | NativeToolSearchReturnPart)
        or not frames(message, part)
    ):
        return part
    signature = (part.provider_details or {}).get('thought_signature')
    if isinstance(signature, str):
        return TextPart(
            content=native_tool_frame(part),
            provider_name=part.provider_name,
            provider_details={'thought_signature': signature},
        )
    return TextPart(content=native_tool_frame(part))


def native_tool_frame(part: NativeToolPart) -> str:
    """`part` as a `<pyai:native_tool_call>` or `<pyai:native_tool_result>` frame naming its provider, tool and call."""
    tag = NATIVE_TOOL_CALL_TAG if isinstance(part, NativeToolCallPart) else NATIVE_TOOL_RESULT_TAG
    return frame(
        tag,
        native_tool_frame_body(part),
        provider=part.provider_name,
        tool=part.tool_name,
        id=part.tool_call_id or None,
    )


def native_tool_frame_body(part: NativeToolPart) -> str:
    """The body of `part`'s frame (`native_tool_frame`): compact JSON of its readable fields, with `<` and `>` escaped.

    A tag in another spelling the lookalike check reads as one, like full-width `＜system＞`, is escaped too
    (`neutralize_lookalike_frames`), on every path the frame takes: the same body comes out each time it's rendered.
    It's text the provider's tool returned, or the model wrote, so it's what a lookalike check reads, not the frame.
    """
    kind = part.tool_name.partition(':')[0]
    kind = _KIND_ALIASES.get(kind, kind)
    if isinstance(part, NativeToolCallPart):
        body = _call_body(kind, part.args_as_dict())
    else:
        body = _result_body(kind, part.content)
    text = json.dumps(body, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c').replace('>', r'\u003e')
    text = neutralize_lookalike_frames(text)
    if len(text) > NATIVE_TOOL_FRAME_BUDGET:
        text = text[:NATIVE_TOOL_FRAME_BUDGET] + NATIVE_TOOL_FRAME_TRUNCATED
    return text


def _call_body(kind: str, args: dict[str, Any]) -> object:
    """The readable fields of a call's `args`: the ones its kind shows, or all but the opaque ones."""
    return _picked(args, _CALL_FIELDS.get(kind, {})) or _readable(args)


def _result_body(kind: str, content: object) -> object:
    """The readable fields of a result's `content`: the ones its kind shows, or all but the opaque ones."""
    shape = _RESULT_SHAPES.get(kind)
    if shape is None:
        return _readable(content)
    items = content if is_list(content) else _item_list(content, shape.item_lists)
    if items is not None and shape.items:
        return [picked for item in items if is_str_dict(item) and (picked := _picked(item, shape.items))]
    if is_str_dict(content) and (picked := _picked(content, shape.fields)):
        return picked
    return _readable(content)


def _item_list(content: object, keys: tuple[str, ...]) -> list[Any] | None:
    """The first list a dict result holds under one of `keys`, or `None`."""
    if not is_str_dict(content):
        return None
    return next((items for key in keys if is_list(items := content.get(key))), None)


def _picked(value: dict[str, Any], fields: Mapping[str, str]) -> dict[str, object]:
    """The `fields` of `value` that are set, each under the name it's shown under, made readable."""
    picked: dict[str, object] = {}
    for key, name in fields.items():
        found = _lookup(value, key)
        if found is not None and name not in picked:
            picked[name] = _readable(found)
    return picked


def _lookup(value: dict[str, Any], key: str) -> object:
    """The value at `key` in `value`, where a dotted key reads a nested dict, or `None`."""
    found: object = value
    for name in key.split('.'):
        if not is_str_dict(found):
            return None
        found = found.get(name)
    return found


def _readable(value: object) -> object:
    """`value` as JSON data without the keys only its provider can read, `None` fields or citation markers."""
    if is_str_dict(value):
        return {key: _readable(item) for key, item in value.items() if key not in _OPAQUE_KEYS and item is not None}
    if is_list(value):
        return [_readable(item) for item in value]
    if isinstance(value, str):
        return _CITATION_MARKER_RE.sub('', value)
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, BinaryContent):
        # A file an MCP server returned, which a frame can't carry.
        return f'[{value.media_type} file]'
    return f'[{type(value).__name__}]'
