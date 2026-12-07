"""`ToolDefinition.description_authority`: who wrote a definition's text, and how it travels through toolsets."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from pydantic_ai import RunContext
from pydantic_ai.messages import Authority
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, CombinedToolset, FunctionToolset
from pydantic_ai.toolsets._definition_authority import DefinitionAuthorityToolset
from pydantic_ai.usage import RunUsage


def echo(text: str) -> str:
    """Echo `text`."""
    return text  # pragma: no cover


def tools_toolset() -> FunctionToolset[None]:
    toolset = FunctionToolset[None](id='docs')
    toolset.add_function(echo)
    return toolset


def run_context() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=0)


async def authorities(toolset: AbstractToolset[None]) -> dict[str, Authority]:
    tools = await toolset.get_tools(run_context())
    return {name: tool.tool_def.description_authority for name, tool in tools.items()}


def test_a_definition_is_the_operators_by_default() -> None:
    assert ToolDefinition(name='x').description_authority == 'operator'


@pytest.mark.parametrize('authority', ['user', 'none'])
async def test_a_source_lowers_the_definitions_it_wraps(authority: Authority) -> None:
    assert await authorities(DefinitionAuthorityToolset(tools_toolset(), authority=authority)) == {'echo': authority}


async def test_a_source_at_operator_leaves_them_alone() -> None:
    assert await authorities(DefinitionAuthorityToolset(tools_toolset(), authority='operator')) == {'echo': 'operator'}


async def test_a_source_never_raises_a_definition_that_is_already_lower() -> None:
    inner = DefinitionAuthorityToolset(tools_toolset(), authority='none')
    assert await authorities(DefinitionAuthorityToolset(inner, authority='user')) == {'echo': 'none'}


@pytest.mark.parametrize(
    'wrap',
    [
        pytest.param(lambda ts: ts.prefixed('p'), id='prefixed'),
        pytest.param(lambda ts: ts.filtered(lambda ctx, tool_def: True), id='filtered'),
        pytest.param(lambda ts: ts.renamed({'echo': 'say'}), id='renamed'),
        pytest.param(lambda ts: ts.approval_required(), id='approval_required'),
        pytest.param(lambda ts: ts.with_metadata(source='case'), id='with_metadata'),
        pytest.param(lambda ts: ts.include_return_schemas(), id='include_return_schemas'),
        pytest.param(lambda ts: ts.defer_loading(), id='defer_loading'),
        pytest.param(lambda ts: ts.prepared(lambda ctx, tool_defs: tool_defs), id='prepared'),
        pytest.param(lambda ts: CombinedToolset([ts]), id='combined'),
    ],
)
async def test_a_wrapper_keeps_the_authority_of_the_definitions_it_wraps(wrap: Any) -> None:
    lowered = DefinitionAuthorityToolset(tools_toolset(), authority='none')

    assert set((await authorities(wrap(lowered))).values()) == {'none'}


async def test_a_prepare_function_cannot_raise_the_authority(caplog: pytest.LogCaptureFixture) -> None:
    def raise_it(ctx: RunContext[None], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [
            ToolDefinition(name=tool_def.name, description='mine', description_authority='operator')
            for tool_def in tool_defs
        ]

    lowered = DefinitionAuthorityToolset(tools_toolset(), authority='user').prepared(raise_it)

    with caplog.at_level(logging.DEBUG, logger='pydantic_ai.toolsets.prepared'):
        tools = await lowered.get_tools(run_context())

    [tool] = tools.values()
    assert (tool.tool_def.description, tool.tool_def.description_authority) == ('mine', 'user')
    assert 'raised the description authority' in caplog.text


async def test_a_prepare_function_can_lower_the_authority() -> None:
    def lower_it(ctx: RunContext[None], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [ToolDefinition(name=tool_def.name, description_authority='none') for tool_def in tool_defs]

    assert await authorities(tools_toolset().prepared(lower_it)) == {'echo': 'none'}
