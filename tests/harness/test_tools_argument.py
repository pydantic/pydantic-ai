# pyright: reportUnknownLambdaType=false, reportUnknownArgumentType=false
"""`tools` is the one name for which tools a capability acts on, or which of its optional tools it registers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness import HarnessDeprecationWarning
from pydantic_ai_harness.code_mode import CodeModeToolset
from pydantic_ai_harness.exa import ExaSearch, ExaSearchToolset
from pydantic_ai_harness.repo_context import RepoContext
from pydantic_ai_harness.spend_limits import SpendLimits
from pydantic_ai_harness.tool_output_limits import ToolOutputLimits
from tests.conftest import try_import

with try_import() as defender_available:
    from pydantic_ai_harness.prompt_injection_defender import PromptInjectionDefender

_RENAMED: list[Any] = [
    (lambda **kw: ToolOutputLimits[None](**kw), 'ToolOutputLimits', 'tool_filter'),
    pytest.param(
        lambda **kw: PromptInjectionDefender[None](**kw),
        'PromptInjectionDefender',
        'tool_filter',
        marks=pytest.mark.skipif(not defender_available(), reason='stackone-defender not installed'),
    ),
    (lambda **kw: CodeModeToolset[None](wrapped=FunctionToolset(), **kw), 'CodeModeToolset', 'tool_selector'),
]


@pytest.mark.parametrize(('build', 'owner', 'old'), _RENAMED)
def test_a_renamed_selector_warns_and_sets_tools(build: Callable[..., Any], owner: str, old: str) -> None:
    with pytest.warns(
        HarnessDeprecationWarning, match=rf'`{owner}\({old}=\.\.\.\)` has been renamed to `{owner}\(tools=\.\.\.\)`'
    ):
        capability = build(**{old: ['a']})
    assert capability.tools == ['a']
    assert getattr(capability, old) is None
    with pytest.raises(TypeError, match=f'Pass `tools` only: `{old}` is its deprecated name'):
        build(**{old: ['a'], 'tools': ['b']})


_FLAGS: list[tuple[Callable[..., Any], str, str, str, tuple[str, ...]]] = [
    (lambda **kw: RepoContext[None](**kw), 'RepoContext', 'expose_inventory_tool', 'inventory_agent_context', ()),
    (lambda **kw: SpendLimits[None](**kw), 'SpendLimits', 'expose_tools', 'get_spend', ()),
    (lambda **kw: ExaSearch[None](**kw), 'ExaSearch', 'include_deep_search', 'deep_search', ('web_search', 'get_page')),
]


@pytest.mark.parametrize(('build', 'owner', 'flag', 'tool', 'default'), _FLAGS)
def test_a_tool_flag_warns_and_names_the_tool(
    build: Callable[..., Any], owner: str, flag: str, tool: str, default: tuple[str, ...]
) -> None:
    assert tuple(build().tools) == default
    with pytest.warns(HarnessDeprecationWarning, match=rf"`{owner}\({flag}=\.\.\.\)` is deprecated: name `'{tool}'`"):
        assert tuple(build(**{flag: True}).tools) == (*default, tool)
    with pytest.warns(HarnessDeprecationWarning):
        assert tuple(build(**{flag: False}).tools) == default
    with pytest.raises(TypeError, match=f'Pass `tools` only: `{flag}` is its deprecated form'):
        build(**{flag: True, 'tools': list(default)})
    with pytest.raises(ValueError, match=f'Unknown {owner} tools: nope. Available: '):
        build(tools=[*default, 'nope'])


def test_repo_context_names_the_inventory_tool_by_its_name() -> None:
    assert RepoContext[None](inventory_tool_name='list_assets', tools=['list_assets']).get_toolset() is not None
    with pytest.raises(ValueError, match='Unknown RepoContext tools: inventory_agent_context'):
        RepoContext[None](inventory_tool_name='list_assets', tools=['inventory_agent_context'])


def test_a_later_spend_limits_tools_replaces_an_earlier_one() -> None:
    merged = SpendLimits[None].combine([SpendLimits[None](tools=['get_spend']), SpendLimits[None](tools=[])])
    assert isinstance(merged, SpendLimits) and list(merged.tools) == []


def test_exa_tools_only_adds_deep_search() -> None:
    def toolset(**kwargs: Any) -> list[str]:
        return list(ExaSearchToolset[None](client=object(), max_text_chars=10, **kwargs).tools)  # pyright: ignore[reportArgumentType]

    with pytest.raises(ValueError, match='always registers `web_search` and `get_page`'):
        ExaSearch[None](tools=['get_page'])
    with pytest.warns(HarnessDeprecationWarning, match=r'`ExaSearchToolset\(include_deep_search=\.\.\.\)`'):
        assert toolset(include_deep_search=True) == ['web_search', 'get_page', 'deep_search']


def test_spec_takes_tools() -> None:
    assert SpendLimits[None].from_spec(tools=['get_spend']).tools == ['get_spend']
    assert ExaSearch[None].from_spec(tools=['web_search', 'get_page', 'deep_search']).tools == [
        'web_search',
        'get_page',
        'deep_search',
    ]
    with pytest.warns(HarnessDeprecationWarning):
        assert ExaSearch[None].from_spec(include_deep_search=True).tools == ('web_search', 'get_page', 'deep_search')
