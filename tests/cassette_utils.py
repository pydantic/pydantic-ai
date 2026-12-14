"""Cassette verification utilities for VCR and XAI proto cassettes.

This module provides a unified interface for verifying cassette contents across
different cassette formats (VCR HTTP cassettes and XAI protobuf cassettes).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard
from urllib.parse import urlparse

import pytest
import yaml
from pydantic import JsonValue

from pydantic_ai._utils import is_str_dict

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: no cover
    from yaml import SafeLoader

if TYPE_CHECKING:
    from cassetter import Cassette, RecordedRequest

PrefixBlock = tuple[str, str]

TESTS_DIR = Path(__file__).parent

# Cache-write order of the request sections; a lower value is matched earlier in the provider's prompt
# cache, so when two requests diverge on different sections the earlier one is where the prefix breaks.
_CACHE_ORDER = {'tools': 0, 'system': 1, 'messages': 2}


def _is_list(value: Any) -> TypeGuard[list[Any]]:
    return isinstance(value, list)


@dataclass(frozen=True)
class CassettePrefixViolation:
    """A consecutive request pair whose provider-cache wire prefix moved."""

    shape: str
    pair_index: int
    level: str
    block_index: int
    earlier_block: str
    later_block: str


def moves_cache_prefix(node: pytest.Item) -> bool:
    """Whether `node` is marked `moves_cache_prefix`, failing the test if the marker gives no reason."""
    if (marker := node.get_closest_marker('moves_cache_prefix')) is None:
        return False
    reason = marker.kwargs.get('reason')
    if not (isinstance(reason, str) and reason.strip()):
        pytest.fail(
            '@pytest.mark.moves_cache_prefix requires reason=... (a non-empty string) explaining why '
            'this test deliberately moves the cache prefix'
        )
    return True


def check_cache_prefix_stability(node: pytest.Item, cassette: Path | Cassette) -> None:
    """Fail when a cassette moves its provider-cache wire prefix without an exemption."""
    if moves_cache_prefix(node):
        return

    violations = list(iter_cassette_prefix_violations(cassette))
    if violations:
        cassette_path = cassette if isinstance(cassette, Path) else cassette.path
        details = '\n'.join(
            f'{cassette_path} [{violation.shape}] pair {violation.pair_index}, {violation.level} block '
            f'{violation.block_index}:\n  earlier: {violation.earlier_block}\n  later:   {violation.later_block}'
            for violation in violations
        )
        pytest.fail(
            f"{details}\nA moving wire prefix busts the provider prompt cache on every turn; if this test's behavior is "
            'deliberately prefix-moving (compaction, dynamic tool disclosure, history rewriting), add '
            '@pytest.mark.moves_cache_prefix(reason=...) to the test'
        )


def canonical_prefix_blocks(body: dict[str, Any], url: str) -> tuple[str, list[PrefixBlock]] | None:
    """Flatten a provider request into cache-ordered JSON blocks.

    The supported shapes cover the multi-request endpoints in the 2026-07-15 cassette corpus.
    Blocks deliberately use insertion-order `json.dumps` output because wire order is the invariant.
    """
    parsed_url = urlparse(url)
    host, path = parsed_url.hostname or '', parsed_url.path
    blocks: list[PrefixBlock] = []

    def add(level: str, items: Any) -> None:
        if items is None:
            return
        # Some fields hold a single block rather than a list: a plain-string system prompt
        # (Anthropic/Bedrock), or Google's `systemInstruction`, which is one Content *dict* --
        # iterating it would silently reduce it to its keys and blind the check to content changes.
        block_items: list[Any] = items if _is_list(items) else [items]
        for item in block_items:
            blocks.append((level, json.dumps(item)))

    if path.endswith('/v1/messages') or (host == 'api.anthropic.com' and '/messages' in path):
        tools = body.get('tools')
        # Anthropic excludes deferred tool declarations from its prompt-cache key: appending an
        # entry with `defer_loading: true` preserves the cached prefix (measured). They are
        # therefore outside this cache-key model — but their wire contract is still append-only
        # in first-reveal order, which `iter_cassette_prefix_violations` enforces separately via
        # `anthropic_deferred_tool_blocks`.
        if _is_list(tools):
            tools = [tool for tool in tools if not (is_str_dict(tool) and tool.get('defer_loading') is True)]
        add('tools', tools)
        add('system', body.get('system'))
        add('messages', body.get('messages'))
        return 'anthropic', blocks
    if path.endswith('/chat/completions'):
        add('tools', body.get('tools'))
        add('messages', body.get('messages'))
        return 'openai-chat', blocks
    if path.endswith('/responses'):
        # Only the create endpoint (`.../responses`) carries a cacheable prefix. Auxiliary sub-paths
        # (`/responses/compact`, `/responses/input_tokens`, `/responses/{id}`) have unrelated bodies and
        # must not be pooled with it, so match the endpoint exactly rather than as a substring. The
        # trailing segment keeps every host's create endpoint (`api.openai.com`, Azure, OpenRouter).
        # Imported here because the benchmarks load this module and must not depend on the OpenAI profile.
        from pydantic_ai.profiles.openai import (
            _INSTRUCTIONS_AFTER_INPUT_MODEL_PREFIXES,  # pyright: ignore[reportPrivateUsage]
        )

        # `gpt-6.2-sol`, `gpt-6.2-astra` and `gpt-6.3-astra` put the top-level `instructions` after `input`, outside the
        # cached prefix.
        if not str(body.get('model', '')).startswith(_INSTRUCTIONS_AFTER_INPUT_MODEL_PREFIXES):
            add('system', body.get('instructions'))
        add('tools', body.get('tools'))
        input_ = body.get('input')
        add('messages', input_ if isinstance(input_, list) else [input_] if input_ is not None else None)
        return 'openai-responses', blocks
    if path.endswith('/interactions'):
        add('tools', body.get('tools'))
        add('system', body.get('system_instruction'))
        add('messages', body.get('input'))
        return 'google-interactions', blocks
    if 'generativelanguage' in host or ':generateContent' in path or ':streamGenerateContent' in path:
        add('tools', body.get('tools'))
        add('system', body.get('systemInstruction') or body.get('system_instruction'))
        add('messages', body.get('contents'))
        return 'google', blocks
    if '/converse' in path:
        tool_config = body.get('toolConfig')
        add('tools', tool_config.get('tools') if is_str_dict(tool_config) else None)
        add('system', body.get('system'))
        add('messages', body.get('messages'))
        return 'bedrock', blocks
    return None


def anthropic_deferred_tool_blocks(body: dict[str, Any]) -> list[str]:
    """Serialized `defer_loading: true` tool entries, in wire order.

    Excluded from the cache-key model in `canonical_prefix_blocks` (Anthropic ignores them in
    its prompt-cache key), but the wire contract for them is append-only in first-reveal order:
    a reorder, edit, or removal is a behavior bug the cache-key exclusion alone cannot see.
    """
    tools = body.get('tools')
    if not _is_list(tools):
        return []
    return [json.dumps(tool) for tool in tools if is_str_dict(tool) and tool.get('defer_loading') is True]


def is_new_user_turn(block: str) -> bool:
    """True when a `messages` block is a fresh user prompt rather than a tool/function result.

    A new user turn beyond the previous request's history marks a new conversation turn or run (a
    fresh `agent.run()`), where a legitimately different toolset -- including none -- is expected.
    Within a single run the agent loop only appends assistant and tool-result messages, never a new
    user prompt, so a genuine user turn is the reliable boundary signal. Tool and function results are
    carried on user-role messages by several providers (Anthropic/Bedrock `tool_result`/`toolResult`
    content, Google `functionResponse` parts, OpenAI Responses `function_call_output`); those are part
    of the same turn, so they are not counted as a new one.
    """
    try:
        message = json.loads(block)
    except json.JSONDecodeError:
        return False
    if is_str_dict(message) and message.get('type') == 'user_input':
        return True
    if not is_str_dict(message) or message.get('role') != 'user':
        return False
    content = message.get('content')
    parts = content if _is_list(content) else message.get('parts')
    if _is_list(parts):
        return not any(
            is_str_dict(part)
            and (
                part.get('type') in ('tool_result', 'function_call_output')
                or 'toolResult' in part
                or 'functionResponse' in part
            )
            for part in parts
        )
    return True


def classify_prefix_pair(a: list[PrefixBlock], b: list[PrefixBlock]) -> tuple[str, int]:
    """Classify how the cache-ordered blocks change between consecutive requests."""
    if a == b:
        return 'identical', -1
    shared_length = min(len(a), len(b))
    divergent_index = next((i for i in range(shared_length) if a[i] != b[i]), shared_length)
    if divergent_index == len(a) and len(b) > len(a):
        return 'extension', -1
    if divergent_index == len(b) and len(a) > len(b):
        return 'shrunk', divergent_index

    # Both blocks exist here: a run of equal blocks that exhausts the shorter request is an `extension`
    # or `shrunk` above, so a divergence within the shared range is the only way to reach this point.
    a_level, b_level = a[divergent_index][0], b[divergent_index][0]
    # The prefix breaks at the earliest-ordered section that changed. When the requests diverge on
    # different sections -- e.g. one inserts a tools block where the other already had messages -- the
    # inserted tools block (earlier in cache order) is the real change, not the messages it shifted back.
    level = a_level if _CACHE_ORDER[a_level] <= _CACHE_ORDER[b_level] else b_level
    first_message_index = next((i for i, (block_level, _) in enumerate(a) if block_level == 'messages'), None)
    # A genuinely new conversation diverges within the message history itself (a different first user
    # message), not because a tools or system block was inserted ahead of an otherwise-unchanged history.
    if a_level == 'messages' and b_level == 'messages' and divergent_index == first_message_index:
        return 'new-conversation', divergent_index

    def conversation_identity(blocks: list[PrefixBlock]) -> str | None:
        for block_level, block in blocks:
            if block_level != 'messages':
                continue
            try:
                role = json.loads(block).get('role')
            except (AttributeError, TypeError, json.JSONDecodeError):
                role = None
            if role not in ('system', 'developer'):
                return block
        return None

    a_identity = conversation_identity(a)
    b_identity = conversation_identity(b)
    if a_identity is not None and b_identity is not None and a_identity != b_identity:
        return 'different-conversation', divergent_index

    # A request that drops the entire toolset as a new user turn begins is a new conversation turn or
    # run (a fresh agent reusing an earlier run's history, e.g. a tool-using generator followed by a
    # tool-free probe), not a moved prefix. This is only a boundary when a genuine new user turn is
    # appended: within a single run the toolset is constant and only assistant/tool-result messages
    # are appended, so a tools-drop *without* a new user turn -- a tool-search or deferred-loading bug
    # wrongly clearing the tools mid-run -- still falls through to `tools-divergent` and is flagged.
    if level == 'tools' and not any(block_level == 'tools' for block_level, _ in b):
        a_messages = [block for block_level, block in a if block_level == 'messages']
        b_messages = [block for block_level, block in b if block_level == 'messages']
        if b_messages[: len(a_messages)] == a_messages and any(
            is_new_user_turn(block) for block in b_messages[len(a_messages) :]
        ):
            return 'different-conversation', -1

    return f'{level}-divergent', divergent_index


def recorded_request_body(request: dict[str, Any]) -> Any:
    """The decoded body of a request mapping read straight from a cassette file.

    Cassettes recorded under vcrpy carry the parsed JSON as `parsed_body` (and the raw text as `body`);
    cassetter writes a typed `body: {type: json | text | binary | none, content: ...}` mapping.
    """
    if (parsed_body := request.get('parsed_body')) is not None:
        return parsed_body
    body = request.get('body')
    if is_str_dict(body) and 'type' in body:
        return body.get('content') if body['type'] in ('json', 'text') else None
    return body


def load_cassette_yaml(text: str) -> Any:
    """Parse a cassette file's YAML with libyaml's loader where available, ~30x faster than PyYAML's pure-Python one."""
    return yaml.load(text, Loader=SafeLoader)


def recorded_interactions(*markers: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield `('<path relative to tests/>#<index>', interaction)` for each interaction in `tests/`'s YAML cassettes.

    Only cassettes whose text contains all `markers` are parsed, which skips most of them cheaply; callers still filter
    the interactions themselves.
    """
    for path in sorted(TESTS_DIR.rglob('*.yaml')):
        text = path.read_text(encoding='utf-8')
        if all(marker in text for marker in markers):
            for index, interaction in enumerate(load_cassette_yaml(text)['interactions']):
                yield f'{path.relative_to(TESTS_DIR)}#{index}', interaction


def _yaml_cassette_requests(cassette_path: Path) -> Iterator[tuple[Any, Any, Any, Any]]:
    """Yield `(method, uri, body, response_body)` for each request in a cassette file on disk."""
    cassette = load_cassette_yaml(cassette_path.read_text(encoding='utf-8'))
    if not is_str_dict(cassette):
        return
    raw_interactions = cassette.get('interactions')
    if not _is_list(raw_interactions):
        return
    for interaction in raw_interactions:
        if is_str_dict(interaction) and is_str_dict(request := interaction.get('request')):
            response = interaction.get('response')
            # Responses share the request body layout of both cassette formats.
            response_body = recorded_request_body(response) if is_str_dict(response) else None
            yield request.get('method'), request.get('uri'), recorded_request_body(request), response_body


def _loaded_cassette_requests(cassette: Cassette) -> Iterator[tuple[Any, Any, Any, Any]]:
    """Yield `(method, uri, body, response_body)` for each request cassetter already parsed, so the file is not read again."""
    for interaction in cassette.interactions:
        request = interaction.request
        body = request.body.content if request.body.body_type == 'json' else None
        response_body = interaction.response.body
        yield (
            request.method,
            request.uri,
            body,
            response_body.content if response_body.body_type in ('json', 'text') else None,
        )


def iter_cassette_prefix_violations(cassette: Path | Cassette) -> Iterator[CassettePrefixViolation]:
    """Yield prompt-cache prefix violations from one cassette, either a file on disk or one cassetter loaded.

    Across 1,177 cassettes on 2026-07-15, this found 15 deliberately prefix-moving pairs in ten
    cassettes. Requests are grouped by host and provider shape so unrelated endpoints are not paired.
    """
    requests = _yaml_cassette_requests(cassette) if isinstance(cassette, Path) else _loaded_cassette_requests(cassette)
    # Group by (host, path, shape): only requests to the same endpoint share a provider cache, so the
    # path must be part of the key. Otherwise a token-count or compaction sub-endpoint, a different
    # model or deployment carried in the path, or any other sibling endpoint on the same host would be
    # pooled with generation requests and compared as if consecutive -- a spurious divergence.
    requests_by_endpoint: dict[tuple[str, str, str], list[tuple[list[PrefixBlock], list[str]]]] = defaultdict(list)
    response_inputs: dict[tuple[str, str], list[PrefixBlock]] = {}

    for method, uri, body, response_body in requests:
        if not (
            isinstance(method, str)
            and method.upper() == 'POST'
            and is_str_dict(body)
            and isinstance(uri, str)
            and (canonical := canonical_prefix_blocks(body, uri)) is not None
        ):
            continue
        shape, blocks = canonical
        if shape == 'openai-responses':
            # Continuations append to server-stored input. Compare the reconstructed input prefix,
            # while still checking the tools/instructions resent on this request. Server-generated
            # output is immutable under its response id, so only the input blocks need reconstruction.
            previous_id = body.get('previous_response_id')
            if isinstance(previous_id, str) and (uri, previous_id) in response_inputs:
                blocks = (
                    [block for block in blocks if block[0] != 'messages']
                    + response_inputs[(uri, previous_id)]
                    + [block for block in blocks if block[0] == 'messages']
                )
            if is_str_dict(response_body) and isinstance(raw_stream := response_body.get('string'), str):
                response_body = raw_stream
            if isinstance(response_body, str):
                events = [json.loads(line[6:]) for line in response_body.splitlines() if line.startswith('data: {')]
                response_body = next(
                    (
                        event.get('response')
                        for event in events
                        if is_str_dict(event) and event.get('type') == 'response.completed'
                    ),
                    None,
                )
            if is_str_dict(response_body) and isinstance(response_id := response_body.get('id'), str):
                response_inputs[(uri, response_id)] = [block for block in blocks if block[0] == 'messages']
        deferred_tools = anthropic_deferred_tool_blocks(body) if shape == 'anthropic' else []
        parsed_uri = urlparse(uri)
        requests_by_endpoint[(parsed_uri.hostname or '', parsed_uri.path, shape)].append((blocks, deferred_tools))

    for (_, _, shape), requests in requests_by_endpoint.items():
        for pair_index, ((earlier, earlier_deferred), (later, later_deferred)) in enumerate(
            zip(requests, requests[1:])
        ):
            classification, block_index = classify_prefix_pair(earlier, later)
            # Within a continuing conversation, Anthropic's deferred tail must be append-only in
            # first-reveal order: earlier entries an exact serialized prefix of later ones. Only
            # 'identical'/'extension' pairs are continuations — new/different-conversation pairs
            # legitimately reset the tail alongside everything else.
            if (
                classification in ('identical', 'extension')
                and earlier_deferred != later_deferred[: len(earlier_deferred)]
            ):
                deferred_index = next(
                    (i for i, (a, b) in enumerate(zip(earlier_deferred, later_deferred)) if a != b),
                    min(len(earlier_deferred), len(later_deferred)),
                )
                yield CassettePrefixViolation(
                    shape=shape,
                    pair_index=pair_index,
                    level='deferred-tools',
                    block_index=deferred_index,
                    earlier_block=(
                        earlier_deferred[deferred_index] if deferred_index < len(earlier_deferred) else '<missing>'
                    )[:200],
                    later_block=(
                        later_deferred[deferred_index] if deferred_index < len(later_deferred) else '<missing>'
                    )[:200],
                )
            if classification != 'shrunk' and not classification.endswith('-divergent'):
                continue
            level = classification.removesuffix('-divergent')
            earlier_block = earlier[block_index][1] if block_index < len(earlier) else '<missing>'
            later_block = later[block_index][1] if block_index < len(later) else '<missing>'
            yield CassettePrefixViolation(
                shape=shape,
                pair_index=pair_index,
                level=level,
                block_index=block_index,
                earlier_block=earlier_block[:200],
                later_block=later_block[:200],
            )


def get_first_post_body(cassette: Cassette) -> dict[str, Any]:
    """Return the first POST request body in a cassette, parsed as JSON."""
    for request in cassette.requests:
        if request.method != 'POST':
            continue
        body = request.body
        if not body:
            continue  # pragma: no cover
        parsed: dict[str, Any] = json.loads(body)
        return parsed
    return {}  # pragma: no cover


def request_json(request: RecordedRequest) -> Any:
    """Decode the JSON body of one recorded request."""
    assert request.body is not None, f'Expected the recorded {request.method} {request.uri} to carry a body'
    return json.loads(request.body)


def single_request_body(cassette: Cassette) -> dict[str, Any]:
    """Decode the JSON body of the single recorded request in `cassette`.

    Use this for cassette-backed tests that send exactly one request and want to
    assert directly on the wire body (e.g. that a specific field survived
    translation). Asserts the single-request invariant — tests with intentional
    multi-request cassettes should access `cassette.requests` directly.
    """
    requests = cassette.requests
    assert len(requests) == 1, f'Expected 1 request, got {len(requests)}'
    return request_json(requests[0])


# Provider-specific cassette extractors — group new ones under this header so the module
# doesn't grow into a flat bag of `get_<provider>_*` helpers.


def get_bedrock_tool_config_from_cassette(cassette: Cassette) -> dict[str, Any]:
    """Return the `toolConfig` from the first POST request body in a Bedrock VCR cassette."""
    return get_first_post_body(cassette).get('toolConfig', {})


def get_bedrock_tool_names_from_cassette(cassette: Cassette) -> list[str]:
    """Extract Bedrock tool definition names from the first recorded POST request body."""
    tools: list[dict[str, Any]] = get_bedrock_tool_config_from_cassette(cassette).get('tools', [])
    return [tool['toolSpec']['name'] for tool in tools if 'toolSpec' in tool]


def get_function_tool_names_from_cassette(cassette: Cassette) -> list[str]:
    """Extract `tools[].function.name` values (Cohere, Mistral) from the first recorded POST request body."""
    tools: list[dict[str, Any]] = get_first_post_body(cassette).get('tools', [])
    return [tool['function']['name'] for tool in tools if 'function' in tool]


def _get_cassette_request_bodies(cassette: Cassette) -> list[str]:
    """Get all request bodies from a cassette as strings."""
    bodies: list[str] = []
    for request in cassette.requests:
        raw_body = request.body
        if raw_body:
            bodies.append(raw_body.decode('utf-8', errors='ignore') if isinstance(raw_body, bytes) else raw_body)
    return bodies


def _get_cassette_bodies_from_yaml(path: Path) -> list[str]:
    """Read request bodies from a cassette YAML file on disk.

    Used as fallback when the cassette object is not available (e.g. CI playback).
    """
    data: dict[str, Any] = load_cassette_yaml(path.read_text(encoding='utf-8'))
    bodies: list[str] = []
    for interaction in data.get('interactions', []):
        body = recorded_request_body(interaction.get('request', {}))
        if isinstance(body, dict | list):
            bodies.append(json.dumps(body))
        elif isinstance(body, str) and body:
            bodies.append(body)
    return bodies


def _get_xai_cassette_request_bodies(cassette_path: Path) -> list[str]:
    """Get all request and response bodies from an XAI cassette as strings."""
    from tests.models.xai_proto_cassettes import (
        SampleInteraction,
        StreamInteraction,
        XaiProtoCassette,
        xai_sdk_available,
    )

    if not xai_sdk_available():
        return []

    bodies: list[str] = []
    cassette = XaiProtoCassette.load(cassette_path)

    for interaction in cassette.interactions:
        if interaction.request_json:
            bodies.append(json.dumps(interaction.request_json))

        if isinstance(interaction, SampleInteraction) and interaction.response_json:
            bodies.append(json.dumps(interaction.response_json))
        elif isinstance(interaction, StreamInteraction) and interaction.chunks_json:
            for chunk in interaction.chunks_json:
                bodies.append(json.dumps(chunk))

    return bodies


def _sanitize_cassette_filename(name: str, max_length: int = 240) -> str:
    """Sanitize filename to be filesystem-safe."""
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', name)
    return sanitized[:max_length]


def _pattern_in_bodies(pattern: str, bodies: list[str]) -> bool:
    """Check if pattern exists in any of the request bodies."""
    return any(pattern in body for body in bodies)


@dataclass
class CassetteContext:
    """Unified cassette verification context for HTTP and XAI cassettes.

    Encapsulates provider-specific cassette handling (cassetter vs XAI proto format)
    and provides a uniform verification interface.
    """

    provider: str
    vcr: Cassette | None
    test_name: str
    test_module: str
    test_dir: Path

    def _vcr_cassette_path(self) -> Path:
        return self.test_dir / 'cassettes' / self.test_module / f'{_sanitize_cassette_filename(self.test_name)}.yaml'

    def _xai_cassette_path(self) -> Path:
        return (
            self.test_dir / 'cassettes' / self.test_module / f'{_sanitize_cassette_filename(self.test_name)}.xai.yaml'
        )

    def _get_bodies(self) -> list[str]:
        """Get request/response bodies from the appropriate cassette format."""
        if self.provider == 'xai':
            path = self._xai_cassette_path()
            if path.exists():
                return _get_xai_cassette_request_bodies(path)
            return []
        if self.vcr is not None:
            bodies = _get_cassette_request_bodies(self.vcr)
            if bodies:  # pragma: no branch
                return bodies
        path = self._vcr_cassette_path()
        if path.exists():
            return _get_cassette_bodies_from_yaml(path)
        return []

    def verify_contains(self, *patterns: str | tuple[str, ...]) -> None:
        """Verify that all patterns appear in cassette request/response bodies.

        Args:
            patterns: Patterns to search for. Each pattern can be a string or a tuple
                (where any one of the tuple elements matching is sufficient).

        Raises:
            AssertionError: If a pattern is not found.
        """
        bodies = self._get_bodies()
        assert bodies, f'No recorded request bodies to verify for {self.test_name}'

        for pattern in patterns:
            if isinstance(pattern, tuple):
                assert any(_pattern_in_bodies(p, bodies) for p in pattern), (
                    f'Expected one of {pattern} in cassette but none found'
                )
            else:
                assert _pattern_in_bodies(pattern, bodies), f'Expected "{pattern}" in cassette but not found'

    def verify_ordering(self, *patterns: str | tuple[str, ...]) -> None:
        """Verify that patterns appear in cassette bodies in the given order.

        Args:
            patterns: Patterns that must appear in order. Each pattern can be a string
                or a tuple (where any one of the tuple elements is used for position checking).

        Raises:
            AssertionError: If ordering is violated or a pattern is not found.
        """
        bodies = self._get_bodies()
        assert bodies, f'No recorded request bodies to verify for {self.test_name}'

        content = ''.join(bodies)
        last_index = -1

        for pattern in patterns:
            if isinstance(pattern, tuple):
                indices = [content.find(p) for p in pattern]
                valid_indices = [i for i in indices if i != -1]
                assert valid_indices, f'Expected one of {pattern} in cassette but none found'
                current_index = min(valid_indices)
            else:
                current_index = content.find(pattern)
                assert current_index != -1, f'Expected "{pattern}" in cassette but not found'

            assert current_index > last_index, (
                f'Pattern "{pattern}" found at index {current_index}, '
                f'but expected after index {last_index} (ordering violation)'
            )
            last_index = current_index


def sse_event(event: str, data: dict[str, JsonValue]) -> str:
    """One server-sent event, as a mock transport streams it."""
    return f'event: {event}\ndata: {json.dumps(data)}\n\n'
