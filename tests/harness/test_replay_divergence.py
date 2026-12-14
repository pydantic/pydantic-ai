from collections.abc import Callable

from pydantic import BaseModel

from pydantic_ai import Tool
from pydantic_ai.durable_exec import ToolsetCallToolId
from pydantic_ai_harness._replay_divergence import tool_args_fingerprint


class QueryBefore(BaseModel):
    term: str


class QueryAfter(BaseModel):
    term: str
    limit: int = 10


def search_before(query: QueryBefore | None, flag: bool = False) -> None: ...  # pragma: no cover


def search_after(query: QueryAfter | None, flag: bool = False) -> None: ...  # pragma: no cover


def tag(tags: set[str], order: list[str]) -> None: ...  # pragma: no cover


def _fingerprint(function: Callable[..., None], args: dict[str, object]) -> str | None:
    cache_key = (function.__name__, args, None, Tool(function).tool_def)
    return tool_args_fingerprint(ToolsetCallToolId('function', toolset_id='tools'), cache_key)


def test_fields_at_their_default_are_left_out_at_any_depth() -> None:
    before = _fingerprint(search_before, {'query': QueryBefore(term='a'), 'flag': False})
    assert _fingerprint(search_after, {'query': QueryAfter(term='a'), 'flag': False}) == before
    assert _fingerprint(search_after, {'query': QueryAfter(term='a', limit=5), 'flag': False}) != before
    # JSON keeps `0` apart from the default `False`, which Python equality doesn't.
    assert _fingerprint(search_after, {'query': QueryAfter(term='a'), 'flag': 0}) != before


def test_a_sets_items_are_sorted_but_a_lists_are_not() -> None:
    fingerprint = _fingerprint(tag, {'tags': ['a', 'b'], 'order': ['a', 'b']})
    assert _fingerprint(tag, {'tags': ['b', 'a'], 'order': ['a', 'b']}) == fingerprint
    assert _fingerprint(tag, {'tags': ['a', 'b'], 'order': ['b', 'a']}) != fingerprint
