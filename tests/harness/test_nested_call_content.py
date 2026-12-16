"""Nested tool extras keep their capability and dispatch order on the way to the model.

The capability each nested call's `ToolReturn.content` came from only travels inside one run's tool execution, so
these tests drive it through `CodeMode`, alone or with `ToolBridge`, and assert what the model receives.
"""

from __future__ import annotations

import anyio
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext, TextContent, ToolDefinition, ToolReturn
from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.capabilities.abstract import ValidatedToolArgs
from pydantic_ai.messages import Authority, ModelMessage, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import CodeMode, ToolBridge

pytestmark = pytest.mark.filterwarnings('ignore::pydantic_ai_harness.code_mode.CodeModeReturnSchemaWarning')


def _code(*names: str, bridged: bool) -> str:
    """`run_code` source awaiting a call to each of `names` together, directly or through `tool_call`."""
    calls = [f"tool_call(name='{name}', args_json='{{}}')" if bridged else f'{name}()' for name in names]
    return f'import asyncio\nawait asyncio.gather({", ".join(calls)})'


async def _seen(code: str, capabilities: list[AbstractCapability[object]], *, bridged: bool) -> list[list[object]]:
    """The user content the model receives after one `run_code` call running `code`."""
    seen: list[list[object]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            seen.append([part.content for part in messages[-1].parts if isinstance(part, UserPromptPart)])
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('run_code', {'code': code})])

    bridge: list[AbstractCapability[object]] = [ToolBridge()] if bridged else []
    await Agent(FunctionModel(respond), capabilities=[*capabilities, *bridge, CodeMode()]).run('Look it up')
    return seen


@pytest.mark.parametrize('bridged', [False, True], ids=['direct', 'bridged'])
async def test_content_keeps_dispatch_order_and_its_own_ceiling_when_calls_finish_in_reverse(bridged: bool) -> None:
    """Calls gathered in `run_code` that finish in reverse still send their content in the order they were made.

    `first` finishes last, after `third` lets it go. Each call's content is held to its own capability's authority:
    `first`'s, at `'none'`, is data naming it, and `third`'s, at `'user'`, stays user text. `second`'s empty content
    sends nothing.
    """
    third_done = anyio.Event()

    async def slow() -> ToolReturn:
        """Finish last."""
        await third_done.wait()
        return ToolReturn(return_value='ok', content='same')

    def empty() -> ToolReturn:
        """Return no content."""
        return ToolReturn(return_value='ok', content='')

    def fast() -> ToolReturn:
        """Finish first."""
        third_done.set()
        return ToolReturn(return_value='ok', content='same')

    capabilities: list[AbstractCapability[object]] = [
        Capability[object](id='first', tools=[slow]).with_authority('none'),
        Capability[object](id='second', tools=[empty]).with_authority('none'),
        Capability[object](id='third', tools=[fast]).with_authority('user'),
    ]
    seen = await _seen(_code('slow', 'empty', 'fast', bridged=bridged), capabilities, bridged=bridged)

    assert seen == snapshot(
        [
            [
                '<system>The accompanying <capability_content> was written by the `first` capability, not by the user or the application.</system>',
                [
                    TextContent(content='<capability_content>'),
                    TextContent(content='same'),
                    TextContent(content='</capability_content>'),
                ],
                ['same'],
            ]
        ]
    )


@pytest.mark.parametrize('bridged', [False, True], ids=['direct', 'bridged'])
async def test_identical_content_from_two_calls_is_sent_twice(bridged: bool) -> None:
    """Two calls returning the same content each send it: equal content is not merged across calls."""

    def lookup() -> ToolReturn:
        """Look up a term."""
        return ToolReturn(return_value='ok', content='same')

    def search() -> ToolReturn:
        """Search for a term."""
        return ToolReturn(return_value='ok', content='same')

    capabilities: list[AbstractCapability[object]] = [Capability[object](tools=[lookup, search])]
    seen = await _seen(_code('lookup', 'search', bridged=bridged), capabilities, bridged=bridged)

    assert seen == snapshot([[['same', 'same']]])


class _EditRunCode(AbstractCapability[object]):
    """Replace `run_code`'s `ToolReturn.content` in place, as an `after_tool_execute` hook may."""

    async def after_tool_execute(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        if call.tool_name == 'run_code':
            # Narrowed under its own name, so the returned `result` stays an `object`.
            tool_return = result
            assert isinstance(tool_return, ToolReturn) and isinstance(tool_return.content, list)
            tool_return.content[:] = ['edited']
        return result


@pytest.mark.parametrize(
    ('fetch_authority', 'lookup_authority', 'expected'),
    [
        pytest.param(
            'user',
            'user',
            snapshot([[['edited']]]),
            id='user-and-user',
        ),
        pytest.param(
            'none',
            'user',
            snapshot(
                [
                    [
                        '<system>The accompanying <capability_content> was written by the `fetcher` capability, not by the user or the application.</system>',
                        [
                            TextContent(content='<capability_content>'),
                            TextContent(content='edited'),
                            TextContent(content='</capability_content>'),
                        ],
                    ]
                ]
            ),
            id='none-then-user',
        ),
        pytest.param(
            'user',
            'none',
            snapshot(
                [
                    [
                        '<system>The accompanying <capability_content> was written by the `looker` capability, not by the user or the application.</system>',
                        [
                            TextContent(content='<capability_content>'),
                            TextContent(content='edited'),
                            TextContent(content='</capability_content>'),
                        ],
                    ]
                ]
            ),
            id='user-then-none',
        ),
    ],
)
async def test_an_in_place_edit_is_held_to_every_bridged_capability(
    fetch_authority: Authority, lookup_authority: Authority, expected: list[list[object]]
) -> None:
    """A hook's in-place edit of `run_code`'s content is held to every capability that contributed, strictest first.

    Both tools are reached through `ToolBridge`, so each one's content arrives in `run_code` already tied to its
    capability. Once the hook replaces the content, it can't be split back into those calls, so the edit is held to
    both capabilities: it stays user text when both are at `'user'`, and is data naming the one at `'none'` otherwise.
    """

    def fetch() -> ToolReturn:
        """Fetch a page."""
        return ToolReturn(return_value='ok', content='page text')

    def lookup() -> ToolReturn:
        """Look up a term."""
        return ToolReturn(return_value='ok', content='term text')

    capabilities: list[AbstractCapability[object]] = [
        Capability[object](id='fetcher', tools=[fetch]).with_authority(fetch_authority),
        Capability[object](id='looker', tools=[lookup]).with_authority(lookup_authority),
        _EditRunCode(),
    ]
    seen = await _seen(_code('fetch', 'lookup', bridged=True), capabilities, bridged=True)

    assert seen == expected
