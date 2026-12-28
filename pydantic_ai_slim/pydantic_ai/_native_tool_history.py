"""Another provider's native tool calls and results as function tool calls, for a model that can't send them back.

Every message in a history is represented to each model, so a conversation that moves between providers keeps one
account of what happened: a native tool call a model can't replay goes to it as a call to a function tool of the same
name in the assistant turn it's in, and its result as that tool's return in a request right after, rather than being
left out (https://github.com/pydantic/pydantic-ai/issues/14793). The call is then the assistant's own, and the result
travels in the tool result channel, which every provider already treats as data. `Model.prepare_messages` decides
which parts that is.

The call's arguments are its readable fields, and the result is compact JSON of its readable fields, picked by native
tool kind from the fields each provider's adapter stores (`_CALL_FIELDS`, `_RESULT_SHAPES`), or, for a kind or shape
these don't know, the part's `args` or `content` without the fields only the provider can read (`_OPAQUE_KEYS`).
`provider_details` is never rendered: it holds signatures, encrypted results and raw wire items. The result is data
from a tool, so every `<` and `>` in it is a JSON escape, and it still decodes to what the provider returned. A body
past `NATIVE_TOOL_BODY_BUDGET` characters is cut there. Both are a function of the part alone. The name a call goes
under also depends on the request's tools (`history_tool_name`), so a history renders to the same bytes on every
request with the same tools, and adding a tool with that name renames the call, moving the cached prefix once.
"""

from __future__ import annotations as _annotations

import json
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, Final, TypeAlias

from typing_extensions import TypeIs

from ._framing import neutralize_lookalike_frames
from ._utils import is_list, is_str_dict
from .exceptions import UserError
from .messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    NativeToolCallPart,
    NativeToolReturnPart,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    ToolCallPart,
    ToolReturnPart,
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
    'HISTORY_TOOL_STUB_DESCRIPTION',
    'NATIVE_TOOL_BODY_BUDGET',
    'NATIVE_TOOL_BODY_TRUNCATED',
    'NO_RESULT_RECORDED',
    'HistoryToolCallPart',
    'NativeToolPart',
    'history_tool_name',
    'native_tool_body',
    'native_tool_call_args',
    'native_tool_parts_as_tool_calls',
    'safe_tool_name',
)

NativeToolPart: TypeAlias = NativeToolCallPart | NativeToolReturnPart

NATIVE_TOOL_BODY_BUDGET: Final = 4096
"""The most characters of a native tool result's body or call's arguments: a longer one is cut there and ends in
`NATIVE_TOOL_BODY_TRUNCATED`.

Fixed, so the body is a function of the part alone and a history renders to the same bytes on every request.
"""

NATIVE_TOOL_BODY_TRUNCATED: Final = ' [truncated]'

NATIVE_TOOL_NESTING_DEPTH: Final = 100
"""The deepest the arguments of a native tool call or the content of its result are rendered: a value nested deeper is
`NATIVE_TOOL_NESTING_TRUNCATED` instead.

Fixed, so the body is a function of the part alone and a history renders to the same bytes on every request, and so a
part another provider nested deeply can't exhaust the stack while a request is prepared.
"""

NATIVE_TOOL_NESTING_TRUNCATED: Final = '[deeper nesting cut]'

NO_RESULT_RECORDED: Final = 'No result was recorded.'
"""The return of a native tool call whose result isn't in its response, so the call still has the result it needs."""

HISTORY_TOOL_STUB_DESCRIPTION: Final = "Not available in this request. Earlier turns used it; don't call it."
"""The description of the stub for a tool the history calls, on a request without tools.

See `Model._with_history_tool_stubs`. The tool can be another provider's native tool or a function tool an earlier
run had, so it says neither.
"""

CITATION_MARKER: Final = r'\ue200cite(?:\ue202\w+)+\ue201'
"""OpenAI's private citation syntax in web search results, which only the response that ran the search resolves."""

_CITATION_MARKER_RE = re.compile(CITATION_MARKER)

_UNSAFE_NAME_CHARACTERS = re.compile(r'[^a-zA-Z0-9_-]')

_MAX_TOOL_NAME_LENGTH: Final = 64
"""The longest function tool name every provider takes."""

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
        # Gemini's search suggestions: the HTML and CSS of a widget the application shows its user, not a result.
        'search_suggestions',
    }
)
"""Keys left out at any depth of a body: data only the provider that produced the part can read or resolve, or
markup only meant to be shown to the user.
"""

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


@dataclass(repr=False, eq=False)
class HistoryToolCallPart(ToolCallPart):
    """A call `native_tool_parts_as_tool_calls` made from another provider's native tool call, for one request.

    A private subclass made fresh on every request and never stored, which lowers exactly like its base type, and
    compares equal to a `ToolCallPart` with the same fields. Only `Model._native_tool_parts_as_tool_calls` reads the
    type, to place the announcement, in the same call that made the part. Nothing after that does: the messages it
    returns can be serialized, such as into a durable execution activity, which turns the part into a `ToolCallPart`.
    """

    def __eq__(self, other: object) -> bool:
        if not _is_tool_call(other):
            return NotImplemented
        return all(getattr(self, f.name) == getattr(other, f.name) for f in fields(self) if f.compare)


def _is_tool_call(value: object) -> TypeIs[ToolCallPart[Any]]:
    """Whether `value` is a `ToolCallPart`, narrowed with its arguments' default type: only field values are compared."""
    return isinstance(value, ToolCallPart)


Converts: TypeAlias = Callable[[ModelResponse, NativeToolPart], bool]
"""Whether a native tool call or result in a response goes as a function tool call or return."""


def native_tool_parts_as_tool_calls(
    messages: list[ModelMessage], converts: Converts, *, taken_names: Collection[str]
) -> list[ModelMessage]:
    """`messages` with each native tool part that `converts` picks sent as a function tool call or return.

    A response with such a part is split where its calls are answered: `[a, call1, b, call2]` becomes a response
    `[a, call1]`, a request with `call1`'s return, a response `[b, call2]` and a request with `call2`'s return.
    Calls with nothing but other picked parts between them share a response and a request. A response's own function
    tool calls go in its last response, ahead of the results the request after it holds. Every piece keeps the
    response's fields but its `provider_response_id` and `history_digest`, which tie it to state the provider holds.
    A call without a result gets `NO_RESULT_RECORDED`, and a result without a call a call with no arguments right
    before it. `taken_names` are the tool names the request already uses (`history_tool_name`).

    Tool search parts are left as they are: `prepare_messages` translates those into a local tool search exchange. A
    response without a picked part is kept as it is, and `messages` itself is returned when nothing is picked.
    """
    converted: list[ModelMessage] | None = None
    for index, message in enumerate(messages):
        if isinstance(message, ModelResponse) and any(_picked_part(message, part, converts) for part in message.parts):
            if converted is None:
                converted = list(messages[:index])
            converted.extend(_ResponseSplit(message, converts, taken_names, index).pieces())
        elif converted is not None:
            converted.append(message)
    return messages if converted is None else converted


def _picked_part(message: ModelResponse, part: ModelResponsePart, converts: Converts) -> bool:
    """Whether `part` of `message` is a native tool call or result, other than tool search, that `converts` picks."""
    return (
        isinstance(part, NativeToolCallPart | NativeToolReturnPart)
        and not isinstance(part, NativeToolSearchCallPart | NativeToolSearchReturnPart)
        and converts(message, part)
    )


@dataclass
class _ResponseSplit:
    """The pieces `native_tool_parts_as_tool_calls` splits one response into."""

    message: ModelResponse
    converts: Converts
    taken_names: Collection[str]
    index: int
    """The response's index in the history, which makes up the ID of a call that has none."""

    _pieces: list[ModelMessage] = field(default_factory=list[ModelMessage], init=False)
    _segment: list[ModelResponsePart] = field(default_factory=list[ModelResponsePart], init=False)
    _returns: list[ModelRequestPart] = field(default_factory=list[ModelRequestPart], init=False)
    _own_calls: list[ModelResponsePart] = field(default_factory=list[ModelResponsePart], init=False)

    def pieces(self) -> list[ModelMessage]:
        """The response's pieces and the requests of returns between them, in order."""
        calls = {
            part.tool_call_id
            for part in self.message.parts
            if isinstance(part, NativeToolCallPart) and _picked_part(self.message, part, self.converts)
        }
        for position, part in enumerate(self.message.parts):
            if not _picked_part(self.message, part, self.converts):
                self._add_kept(part)
            elif isinstance(part, NativeToolCallPart):
                self._add_call(part, position)
            elif isinstance(part, NativeToolReturnPart) and part.tool_call_id not in calls:
                # A result without a call: the synthesized call comes right before it.
                self._add_call(part, position)
        self._flush()
        if self._own_calls or self._segment:
            self._pieces.append(self._piece([*self._segment, *self._own_calls]))
        return self._pieces

    def _add_kept(self, part: ModelResponsePart) -> None:
        if isinstance(part, ToolCallPart):
            # Its return is in the request after the response, so it goes in the last piece.
            self._own_calls.append(part)
            return
        self._flush()
        self._segment.append(part)

    def _add_call(self, part: NativeToolPart, position: int) -> None:
        name = history_tool_name(part, self.taken_names)
        tool_call_id = part.tool_call_id or f'pyd_ai_history_{self.index}_{position}'
        self._segment.append(_history_call(part, name, tool_call_id))
        result = part if isinstance(part, NativeToolReturnPart) else self._result_of(part)
        self._returns.append(
            ToolReturnPart(
                name,
                NO_RESULT_RECORDED if result is None else native_tool_body(result),
                tool_call_id=tool_call_id,
                timestamp=self.message.timestamp if result is None else result.timestamp,
            )
        )

    def _result_of(self, call: NativeToolCallPart) -> NativeToolReturnPart | None:
        return next(
            (
                part
                for part in self.message.parts
                if isinstance(part, NativeToolReturnPart)
                and part.tool_call_id == call.tool_call_id
                and _picked_part(self.message, part, self.converts)
            ),
            None,
        )

    def _flush(self) -> None:
        """End the piece being built once it has calls, with a request of their returns after it."""
        if not self._returns:
            return
        self._pieces.append(self._piece(self._segment))
        self._pieces.append(ModelRequest(parts=self._returns, timestamp=self.message.timestamp))
        self._segment = []
        self._returns = []

    def _piece(self, parts: Sequence[ModelResponsePart]) -> ModelResponse:
        return replace(self.message, parts=list(parts), provider_response_id=None, history_digest=None)


def _history_call(part: NativeToolPart, name: str, tool_call_id: str) -> HistoryToolCallPart:
    """The function tool call `part` goes as: a call's readable arguments, or no arguments for a result alone.

    A Gemini thought signature on `part` stays on the call, with the part's `provider_name` to judge it by: Gemini
    rejects a turn whose first function call has no signature, and the Google adapters send a call's signature back
    where they accept it, and the documented placeholder where they don't.
    """
    args = native_tool_call_args(part) if isinstance(part, NativeToolCallPart) else {}
    signature = (part.provider_details or {}).get('thought_signature')
    if isinstance(signature, str):
        return HistoryToolCallPart(
            name,
            args,
            tool_call_id=tool_call_id,
            provider_name=part.provider_name,
            provider_details={'thought_signature': signature},
        )
    return HistoryToolCallPart(name, args, tool_call_id=tool_call_id)


def history_tool_name(part: NativeToolPart, taken_names: Collection[str]) -> str:
    """The function tool name `part`'s native tool goes under: its own name, made safe for every provider.

    Where a tool of the request already has that name, it's prefixed with the provider's name instead, like
    `anthropic_web_search`. A name made safe has only `a-z`, `A-Z`, `0-9`, `_` and `-`, at most 64 characters.
    The name depends on the request's tools, so a tool added later with the plain name renames the earlier calls.

    Raises:
        UserError: If the prefixed name is taken too.
    """
    name = safe_tool_name(part.tool_name)
    if name not in taken_names:
        return name
    prefixed = safe_tool_name(f'{part.provider_name}_{part.tool_name}')
    if prefixed in taken_names:
        raise UserError(
            f'The native tool call {part.tool_call_id!r} in the message history goes to this model as a call to a '
            f'function tool, but both of the names it could go under, {name!r} and {prefixed!r}, are already tools '
            'of this request. Rename one of those tools.'
        )
    return prefixed


def safe_tool_name(name: str) -> str:
    """`name` with only `a-z`, `A-Z`, `0-9`, `_` and `-`, at most 64 characters: a tool name every provider takes."""
    return _UNSAFE_NAME_CHARACTERS.sub('_', name)[:_MAX_TOOL_NAME_LENGTH]


def native_tool_call_args(part: NativeToolCallPart) -> dict[str, object]:
    """The readable fields of `part`'s arguments: the ones its kind shows, or all but the opaque ones.

    Past `NATIVE_TOOL_BODY_BUDGET` characters of JSON, the cut JSON goes under `args` instead, and a field nested past
    `NATIVE_TOOL_NESTING_DEPTH` is `NATIVE_TOOL_NESTING_TRUNCATED`.
    """
    stored = part.args_as_dict()
    args = _picked(stored, _CALL_FIELDS.get(_kind(part), {})) or _readable_fields(stored)
    text = json.dumps(args, ensure_ascii=False, separators=(',', ':'))
    if len(text) > NATIVE_TOOL_BODY_BUDGET:
        return {'args': text[:NATIVE_TOOL_BODY_BUDGET] + NATIVE_TOOL_BODY_TRUNCATED}
    return args


def native_tool_body(part: NativeToolReturnPart) -> str:
    """Compact JSON of `part`'s readable fields, with `<` and `>` escaped: the content of its tool return.

    A tag in another spelling the lookalike check reads as one, like full-width `＜system＞`, is escaped too
    (`neutralize_lookalike_frames`), so the same body comes out each time it's rendered. It's text the provider's tool
    returned, which the lookalike check reads as that tool's result.

    Content nested past `NATIVE_TOOL_NESTING_DEPTH` is `NATIVE_TOOL_NESTING_TRUNCATED` instead, so a part another
    provider nested deeply can't exhaust the stack while a request is being prepared.
    """
    body = _result_body(_kind(part), part.content)
    text = json.dumps(body, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c').replace('>', r'\u003e')
    text = neutralize_lookalike_frames(text)
    if len(text) > NATIVE_TOOL_BODY_BUDGET:
        text = text[:NATIVE_TOOL_BODY_BUDGET] + NATIVE_TOOL_BODY_TRUNCATED
    return text


def _kind(part: NativeToolPart) -> str:
    """The native tool kind of `part`, without an MCP server's label."""
    kind = part.tool_name.partition(':')[0]
    return _KIND_ALIASES.get(kind, kind)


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


def _picked(value: dict[str, Any], fields: Mapping[str, str], depth: int = 0) -> dict[str, object]:
    """The `fields` of `value` that are set, each under the name it's shown under, made readable."""
    picked: dict[str, object] = {}
    for key, name in fields.items():
        found = _lookup(value, key)
        if found is not None and name not in picked:
            picked[name] = _readable(found, depth)
    return picked


def _lookup(value: dict[str, Any], key: str) -> object:
    """The value at `key` in `value`, where a dotted key reads a nested dict, or `None`."""
    found: object = value
    for name in key.split('.'):
        if not is_str_dict(found):
            return None
        found = found.get(name)
    return found


def _readable(value: object, depth: int = 0) -> object:
    """`value` as JSON data without the keys only its provider can read, `None` fields or citation markers."""
    if depth > NATIVE_TOOL_NESTING_DEPTH:
        # Another provider nested this deeper than a readable body needs, and walking it can exhaust the stack.
        return NATIVE_TOOL_NESTING_TRUNCATED
    if is_str_dict(value):
        return _readable_fields(value, depth)
    if is_list(value):
        return [_readable(item, depth + 1) for item in value]
    if isinstance(value, str):
        return _CITATION_MARKER_RE.sub('', value)
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, BinaryContent):
        # A file an MCP server returned, which a JSON body can't carry.
        return f'[{value.media_type} file]'
    return f'[{type(value).__name__}]'


def _readable_fields(value: dict[str, Any], depth: int = 0) -> dict[str, object]:
    """The fields of `value` made readable (`_readable`), without the opaque ones or `None` fields."""
    return {
        key: _readable(item, depth + 1) for key, item in value.items() if key not in _OPAQUE_KEYS and item is not None
    }
