"""`tools` is the one name for which tools a capability acts on, or which of its optional tools it registers."""

from __future__ import annotations

import re
from collections.abc import Sequence

import pytest

from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness import HarnessDeprecationWarning
from pydantic_ai_harness.code_mode import CodeModeToolset
from pydantic_ai_harness.repo_context import RepoContext, RepoContextToolset
from pydantic_ai_harness.spend_limits import SpendLimits
from pydantic_ai_harness.tool_output_limits import ToolOutputLimits
from tests.conftest import try_import

with try_import() as defender_available:
    from pydantic_ai_harness.prompt_injection_defender import PromptInjectionDefender

with try_import() as exa_available:
    from pydantic_ai_harness.exa import ExaSearch, ExaSearchToolset


def _renamed(owner: str, old: str) -> str:
    return rf'`{owner}\({old}=\.\.\.\)` has been renamed to `{owner}\(tools=\.\.\.\)`'


def _flag(owner: str, flag: str, *tools: str) -> str:
    return re.escape(
        f'`{owner}({flag}=...)` is deprecated: pass `{owner}(tools={tools!r})` instead. '
        'Update the call; this deprecated argument will be removed in a future release.'
    )


def test_tool_output_limits_tool_filter_is_renamed() -> None:
    with pytest.warns(HarnessDeprecationWarning, match=_renamed('ToolOutputLimits', 'tool_filter')):
        limits = ToolOutputLimits[None](tool_filter=['a'])
    assert (limits.tools, limits.tool_filter) == (['a'], None)
    with pytest.raises(TypeError, match='Pass `tools` only: `tool_filter` is its deprecated name'):
        ToolOutputLimits[None](tool_filter=['a'], tools=['b'])


@pytest.mark.skipif(not defender_available(), reason='stackone-defender not installed')
def test_prompt_injection_defender_tool_filter_is_renamed() -> None:
    with pytest.warns(HarnessDeprecationWarning, match=_renamed('PromptInjectionDefender', 'tool_filter')):
        defender = PromptInjectionDefender[None](tool_filter=['a'])
    assert (defender.tools, defender.tool_filter) == (['a'], None)
    with pytest.raises(TypeError, match='Pass `tools` only: `tool_filter` is its deprecated name'):
        PromptInjectionDefender[None](tool_filter=['a'], tools=['b'])


def test_code_mode_toolset_tool_selector_is_renamed() -> None:
    with pytest.warns(HarnessDeprecationWarning, match=_renamed('CodeModeToolset', 'tool_selector')):
        toolset = CodeModeToolset[None](wrapped=FunctionToolset(), tool_selector=['a'])
    assert (toolset.tools, toolset.tool_selector) == (['a'], None)
    with pytest.raises(TypeError, match='Pass `tools` only: `tool_selector` is its deprecated name'):
        CodeModeToolset[None](wrapped=FunctionToolset(), tool_selector=['a'], tools=['b'])


@pytest.mark.parametrize('no_tools', [[], ()])
def test_repo_context_expose_inventory_tool_names_the_tool(no_tools: Sequence[str]) -> None:
    assert tuple(RepoContext[None]().tools) == ()
    with pytest.warns(
        HarnessDeprecationWarning, match=_flag('RepoContext', 'expose_inventory_tool', 'inventory_agent_context')
    ):
        assert tuple(RepoContext[None](expose_inventory_tool=True).tools) == ('inventory_agent_context',)
    with pytest.warns(HarnessDeprecationWarning):
        assert tuple(RepoContext[None](expose_inventory_tool=False).tools) == ()
    with pytest.raises(TypeError, match='Pass `tools` only: `expose_inventory_tool` is its deprecated form'):
        RepoContext[None](expose_inventory_tool=True, tools=no_tools)
    with pytest.raises(ValueError, match=r'Unknown RepoContext tools: nope. Available: inventory_agent_context'):
        RepoContext[None](tools=['nope'])


def test_repo_context_names_the_inventory_tool_by_its_name() -> None:
    toolset = RepoContext[None](inventory_tool_name='list_assets', tools=['list_assets']).get_toolset()
    assert isinstance(toolset, RepoContextToolset) and list(toolset.tools) == ['list_assets']
    with pytest.raises(ValueError, match='Unknown RepoContext tools: inventory_agent_context'):
        RepoContext[None](inventory_tool_name='list_assets', tools=['inventory_agent_context'])


def test_spend_limits_expose_tools_names_the_tool() -> None:
    assert tuple(SpendLimits[None]().tools) == ()
    with pytest.warns(HarnessDeprecationWarning, match=_flag('SpendLimits', 'expose_tools', 'get_spend')):
        assert tuple(SpendLimits[None](expose_tools=True).tools) == ('get_spend',)
    with pytest.warns(HarnessDeprecationWarning, match=_flag('SpendLimits', 'expose_tools')):
        assert tuple(SpendLimits[None](expose_tools=False).tools) == ()
    with pytest.raises(TypeError, match='Pass `tools` only: `expose_tools` is its deprecated form'):
        SpendLimits[None](expose_tools=True, tools=[])
    with pytest.raises(ValueError, match=r'Unknown SpendLimits tools: nope. Available: get_spend'):
        SpendLimits[None](tools=['nope'])
    with pytest.raises(TypeError, match=r'`SpendLimits.tools` must be a sequence of tool names, got dict'):
        SpendLimits[None](tools={'get_spend': False})  # pyright: ignore[reportArgumentType]
    tools = ['get_spend']
    capability = SpendLimits[None].from_spec(tools=tools)
    tools.clear()
    assert capability.tools == ('get_spend',)


@pytest.mark.skipif(not exa_available(), reason='exa-py not installed')
def test_exa_search_include_deep_search_names_the_tool() -> None:
    default = ('web_search', 'get_page')
    assert tuple(ExaSearch[None]().tools) == default
    with pytest.warns(
        HarnessDeprecationWarning,
        match=_flag('ExaSearch', 'include_deep_search', 'web_search', 'get_page', 'deep_search'),
    ):
        assert tuple(ExaSearch[None](include_deep_search=True).tools) == (*default, 'deep_search')
    with pytest.warns(HarnessDeprecationWarning):
        assert tuple(ExaSearch[None](include_deep_search=False).tools) == default
    with pytest.raises(TypeError, match='Pass `tools` only: `include_deep_search` is its deprecated form'):
        ExaSearch[None](include_deep_search=True, tools=list(default))
    with pytest.raises(ValueError, match=r'Unknown ExaSearch tools: nope. Available: '):
        ExaSearch[None](tools=[*default, 'nope'])
    with pytest.raises(ValueError, match='always registers `web_search` and `get_page`'):
        ExaSearch[None](tools=['get_page'])
    with pytest.warns(HarnessDeprecationWarning, match=r'`ExaSearchToolset\(include_deep_search=\.\.\.\)`'):
        toolset = ExaSearchToolset[None](client=object(), max_text_chars=10, include_deep_search=True)  # pyright: ignore[reportArgumentType]
    assert list(toolset.tools) == [*default, 'deep_search']
    assert ExaSearch[None].from_spec(tools=['deep_search', *default]).tools == (*default, 'deep_search')
    merged = ExaSearch[None].combine([ExaSearch[None](), ExaSearch[None](tools=['get_page', 'web_search'])])
    assert isinstance(merged, ExaSearch) and merged.tools == default
