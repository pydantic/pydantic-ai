"""`ClearToolResults` targeting: a `tools` allowlist, `keep_turns`, and a callable `placeholder`."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from datetime import UTC, datetime

import pytest
from inline_snapshot import snapshot
from pydantic_core import to_jsonable_python

from pydantic_ai import Agent, ToolOutput, ToolReturn
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import AbstractCapability, CompactionThreshold
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    ToolSearchReturnContent,
    ToolSearchReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import CodeMode
from pydantic_ai_harness.compaction import ClearToolResults, DeduplicateFileReads, pin
from tests.conftest import conversation_view
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY
from tests.harness.compaction._compact import compacted

CLEARED = '[tool result cleared]'
SUPERSEDED = '[superseded file read]'
_BLOBS_CODE = 'total = 0\nfor i in range(2):\n    total += len(await read_blob(i=i))\nprint(total)'


def _call_id_placeholder(part: ToolReturnPart) -> str:
    return f'[{part.tool_call_id}]'


def _first_line(part: ToolReturnPart) -> str:
    return str(part.content).partition('\n')[0]


def _call(tool_name: str, tool_call_id: str, args: str = '{}') -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name, args, tool_call_id=tool_call_id)])


def _return(tool_name: str, tool_call_id: str, content: str = 'result', metadata: object = None) -> ModelRequest:
    return ModelRequest(parts=[ToolReturnPart(tool_name, content, tool_call_id=tool_call_id, metadata=metadata)])


def _user(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(text)])


def _turn(prompt: str, *tool_call_ids: str, tool_name: str = 'search') -> list[ModelMessage]:
    """A user turn in which the model calls `tool_name` once per id, then answers."""
    messages: list[ModelMessage] = [_user(prompt)]
    for tool_call_id in tool_call_ids:
        messages += [_call(tool_name, tool_call_id), _return(tool_name, tool_call_id, f'{tool_call_id} result')]
    return [*messages, ModelResponse(parts=[TextPart('answer')])]


def _returns(messages: list[ModelMessage]) -> dict[str, ToolReturnPart]:
    return {
        part.tool_call_id: part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }


def _contents(messages: list[ModelMessage]) -> dict[str, str]:
    return {tool_call_id: str(part.content) for tool_call_id, part in _returns(messages).items()}


def _recording_agent(capability: ClearToolResults[None]) -> tuple[Agent[None, str], list[list[ModelMessage]]]:
    """An agent that answers at once and records the history each request sent."""
    sent: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(list(messages))
        return ModelResponse(parts=[TextPart('done')])

    return Agent(
        FunctionModel(respond), deps_type=type(None), capabilities=[CompactionThreshold(tokens=1), capability]
    ), sent


class TestClearToolResultsTargeting:
    def test_tools_and_exclude_tools_are_exclusive(self):
        with pytest.raises(UserError, match='Set at most one of `tools` or `exclude_tools`'):
            ClearToolResults(tools=['search'], exclude_tools=frozenset({'fetch'}))

    def test_tools_rejects_a_bare_string(self):
        # A `str` is a `Sequence[str]`, so `tools='search'` typechecks but would test substrings.
        with pytest.raises(UserError, match='`tools` takes a sequence of tool names'):
            ClearToolResults(tools='search')

    def test_keep_pairs_and_keep_turns_are_exclusive(self):
        with pytest.raises(UserError, match='Set at most one of `keep_pairs` or `keep_turns`'):
            ClearToolResults(keep_pairs=2, keep_turns=1)

    async def test_keep_turns_replaces_the_default_pair_count(self):
        # An explicit `keep_pairs=3` can't be told apart from the default, so `keep_turns` wins.
        messages = [*_turn('one', 'a', 'b', 'c', 'd'), _user('two')]
        cap = ClearToolResults[None](keep_pairs=3, keep_turns=0)
        assert _contents(await compacted(cap, messages)) == dict.fromkeys('abcd', CLEARED)

    def test_negative_keep_turns(self):
        with pytest.raises(ValueError, match='`keep_turns` must be non-negative'):
            ClearToolResults(keep_turns=-1)

    async def test_default_keeps_three_pairs(self):
        messages = _turn('go', 'a', 'b', 'c', 'd')
        cleared = await compacted(ClearToolResults[None](), messages)
        assert _contents(cleared) == {'a': CLEARED, 'b': 'b result', 'c': 'c result', 'd': 'd result'}

    async def test_tools_clears_only_the_listed_tools(self):
        messages = [*_turn('go', 'a'), *_turn('more', 'b', tool_name='fetch')]
        cleared = await compacted(ClearToolResults[None](keep_pairs=0, tools=['search']), messages)
        assert _contents(cleared) == {'a': CLEARED, 'b': 'b result'}

    async def test_keep_pairs_counts_only_the_listed_tools_pairs(self):
        """Another tool's newer pair doesn't take a slot in the window, so the listed result is kept."""
        messages = [*_turn('go', 'a', 'b'), *_turn('more', 'c', tool_name='fetch')]
        cleared = await compacted(ClearToolResults[None](keep_pairs=1, tools=['search']), messages)
        assert _contents(cleared) == {'a': CLEARED, 'b': 'b result', 'c': 'c result'}

    async def test_tools_with_keep_pairs_clears_by_position_when_an_id_is_reused(self):
        """A later turn reusing a listed tool's id keeps its own result; only the older pair is cleared, once."""
        calls: list[str] = []

        def placeholder(part: ToolReturnPart) -> str:
            calls.append(str(part.content))
            return _first_line(part)

        messages: list[ModelMessage] = [
            _user('one'),
            _call('search', 'call_0'),
            _return('search', 'call_0', 'id=old\nbody'),
            _user('two'),
            _call('search', 'call_0'),
            _return('search', 'call_0', 'id=new\nbody'),
            _call('lookup', 'call_1'),
            _return('lookup', 'call_1', 'price\n19.90'),
            _call('lookup', 'call_2'),
            _return('lookup', 'call_2', 'price\n29.90'),
        ]
        cap = ClearToolResults[None](keep_pairs=1, tools=['search'], placeholder=placeholder)
        cleared = await compacted(cap, messages)
        contents = [
            (part.tool_call_id, str(part.content))
            for message in cleared
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert contents == [
            ('call_0', 'id=old'),
            ('call_0', 'id=new\nbody'),
            ('call_1', 'price\n19.90'),
            ('call_2', 'price\n29.90'),
        ]
        assert calls == ['id=old\nbody']
        assert await compacted(cap, cleared) == cleared
        assert calls == ['id=old\nbody']

    async def test_keep_pairs_window_is_shared_across_the_listed_tools(self):
        messages: list[ModelMessage] = [
            _user('go'),
            *(
                message
                for tool_name, tool_call_id in [('search', 's1'), ('fetch', 'f1'), ('lookup', 'l1'), ('search', 's2')]
                for message in (_call(tool_name, tool_call_id), _return(tool_name, tool_call_id, tool_call_id))
            ),
        ]
        cap = ClearToolResults[None](keep_pairs=2, tools=['search', 'fetch'])
        assert _contents(await compacted(cap, messages)) == {'s1': CLEARED, 'f1': 'f1', 'l1': 'l1', 's2': 's2'}

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_cheap_calls_after_a_retrieval_keep_its_result(self):
        """One retrieval, then three cheap lookups: the retrieval result stays, since only `retrieve` pairs count."""
        script = [('retrieve', {'query': 'grills'}), *(('lookup_price', {'sku': f'A{n}'}) for n in (1, 2, 3))]
        sent: list[list[ModelMessage]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sent.append(list(messages))
            step = len(sent) - 1
            if step < len(script):
                tool_name, args = script[step]
                return ModelResponse(parts=[ToolCallPart(tool_name, args, tool_call_id=f'call_{step}')])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[CompactionThreshold(tokens=1), ClearToolResults(keep_pairs=1, tools=['retrieve'])],
        )

        @agent.tool_plain
        def retrieve(query: str) -> str:
            return 'CHUNK ' * 200

        @agent.tool_plain
        def lookup_price(sku: str) -> str:
            return '19.90'

        await agent.run('Find grills and price the top three')
        contents = _contents(sent[-1])
        assert contents['call_0'] == 'CHUNK ' * 200
        assert [contents[f'call_{n}'] for n in (1, 2, 3)] == ['19.90'] * 3

        # A second retrieval pushes the first out of the one-pair window; the lookups are never cleared.
        script.append(('retrieve', {'query': 'smokers'}))
        sent.clear()
        await agent.run('Find grills and smokers')
        contents = _contents(sent[-1])
        assert contents['call_0'] == CLEARED
        assert contents['call_4'] == 'CHUNK ' * 200
        assert [contents[f'call_{n}'] for n in (1, 2, 3)] == ['19.90'] * 3

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_first_line_placeholder_on_earlier_turns(self):
        """The issue's case: earlier turns' search results shrink to their first line, so their ids survive."""
        sent: list[list[ModelMessage]] = []
        placeholder_calls: list[str] = []

        def placeholder(part: ToolReturnPart) -> str:
            placeholder_calls.append(part.tool_call_id)
            return _first_line(part)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sent.append(list(messages))
            last = messages[-1]
            assert isinstance(last, ModelRequest)
            if isinstance(last.parts[-1], UserPromptPart):
                turn = len(
                    [m for m in messages if isinstance(m, ModelRequest) and isinstance(m.parts[-1], UserPromptPart)]
                )
                return ModelResponse(
                    parts=[
                        ToolCallPart('search', {'query': f'q{turn}'}, tool_call_id=f'search_{turn}'),
                        ToolCallPart('profile', {}, tool_call_id=f'profile_{turn}'),
                    ]
                )
            return ModelResponse(parts=[TextPart('answer')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[
                CompactionThreshold(tokens=1),
                ClearToolResults(tools=['search'], keep_turns=0, placeholder=placeholder),
            ],
        )

        @agent.tool_plain
        def search(query: str) -> str:
            return f'id=doc-{query} title=Result for {query}\n' + 'body line\n' * 20

        @agent.tool_plain
        def profile() -> str:
            return 'name=Ada\nrole=admin'

        history = (await agent.run('first')).all_messages()
        # Nothing in the current turn is cleared, whatever the trigger says.
        assert placeholder_calls == []
        assert _first_line(_returns(sent[-1])['search_1']) == 'id=doc-q1 title=Result for q1'
        assert str(_returns(sent[-1])['search_1'].content).count('\n') == 21

        sent.clear()
        history = (await agent.run('second', message_history=history)).all_messages()
        assert _contents(sent[-1]) == snapshot(
            {
                'search_1': 'id=doc-q1 title=Result for q1',
                'profile_1': 'name=Ada\nrole=admin',
                'search_2': 'id=doc-q2 title=Result for q2\n' + 'body line\n' * 20,
                'profile_2': 'name=Ada\nrole=admin',
            }
        )
        # Cleared once, at the turn's first request: the turn's later request extends that history.
        assert sent[1][: len(sent[0])] == sent[0]
        assert placeholder_calls == ['search_1']

        sent.clear()
        await agent.run('third', message_history=history)
        # The already-cleared result isn't passed to the placeholder again.
        assert placeholder_calls == ['search_1', 'search_2']
        assert _contents(sent[-1])['search_1'] == 'id=doc-q1 title=Result for q1'

    async def test_callable_placeholder_runs_once_per_result(self):
        calls: list[str] = []

        def placeholder(part: ToolReturnPart) -> str:
            calls.append(part.tool_call_id)
            return f'[{part.tool_call_id} cleared]'

        cap = ClearToolResults[None](keep_pairs=0, placeholder=placeholder, clear_tool_inputs=True)
        messages = _turn('go', 'a', 'b')
        once = await compacted(cap, messages)
        twice = await compacted(cap, once)
        assert calls == ['a', 'b']
        assert twice == once
        assert _contents(twice) == {'a': '[a cleared]', 'b': '[b cleared]'}

    async def test_callable_placeholder_with_min_clear_tokens_drops_a_small_clear(self):
        """A clear that reclaims too little is dropped, so the function runs again for the same results later."""
        calls: list[str] = []

        def placeholder(part: ToolReturnPart) -> str:
            calls.append(part.tool_call_id)
            return _first_line(part)

        cap = ClearToolResults[None](keep_pairs=0, placeholder=placeholder, min_clear_tokens=1_000)
        messages = [_user('go'), _call('search', 'a'), _return('search', 'a', 'id=1\nbody')]
        assert await compacted(cap, messages) is messages
        assert calls == ['a']

        messages += [_call('search', 'b'), _return('search', 'b', 'id=2\n' + 'body ' * 2_000)]
        cleared = await compacted(cap, messages)
        assert calls == ['a', 'a', 'b']
        assert _contents(cleared) == {'a': 'id=1', 'b': 'id=2'}

    async def test_callable_placeholder_skips_results_that_cannot_be_marked(self):
        """A result whose metadata can't hold the clear mark would be cleared again from its own placeholder."""
        calls: list[str] = []

        def placeholder(part: ToolReturnPart) -> str:
            calls.append(part.tool_call_id)
            return 'cleared'

        search_content: ToolSearchReturnContent = {'discovered_tools': [{'name': 'alpha'}]}
        messages: list[ModelMessage] = [
            _user('go'),
            _call('fetch', 'opaque'),
            _return('fetch', 'opaque', metadata='opaque metadata'),
            _call('fetch', 'tagged'),
            _return('fetch', 'tagged', metadata={'source': 'cache'}),
            _call('search_tools', 'found'),
            ModelRequest(parts=[ToolSearchReturnPart(content=search_content, tool_call_id='found')]),
        ]
        cleared = await compacted(ClearToolResults[None](keep_pairs=0, placeholder=placeholder), messages)
        returns = _returns(cleared)
        assert calls == ['tagged']
        assert returns['opaque'].content == 'result'
        assert returns['found'].content == search_content
        assert returns['tagged'].content == 'cleared'
        assert returns['tagged'].metadata == {
            'source': 'cache',
            'pydantic-ai-harness.compaction.cleared-tool-result.v1': True,
            'pydantic-ai-harness.compaction.cleared-by-placeholder-function.v1': True,
        }

        # A string placeholder clears the opaque one, as it always has.
        cleared = await compacted(ClearToolResults[None](keep_pairs=0), messages)
        assert _returns(cleared)['opaque'].content == CLEARED

    async def test_keep_turns_keeps_the_last_completed_turns_and_the_current_one(self):
        messages = [*_turn('one', 'a'), *_turn('two', 'b'), *_turn('three', 'c'), _user('four')]
        cleared = await compacted(ClearToolResults[None](keep_turns=1), messages)
        assert _contents(cleared) == {'a': CLEARED, 'b': CLEARED, 'c': 'c result'}

    async def test_keep_turns_never_clears_the_current_turn(self):
        messages = [*_turn('one', 'a'), _user('two'), _call('search', 'b'), _return('search', 'b', 'b result')]
        cleared = await compacted(ClearToolResults[None](keep_turns=0), messages)
        assert _contents(cleared) == {'a': CLEARED, 'b': 'b result'}

    async def test_keep_turns_with_fewer_turns_or_none_clears_nothing(self):
        cap = ClearToolResults[None](keep_turns=2)
        messages = [*_turn('one', 'a'), *_turn('two', 'b')]
        assert await compacted(cap, messages) is messages
        # Without a user prompt the whole history is the current turn.
        no_prompt: list[ModelMessage] = [_call('search', 'a'), _return('search', 'a')]
        assert await compacted(ClearToolResults[None](keep_turns=0), no_prompt) is no_prompt

    async def test_keep_turns_ignores_harness_prompts_between_turns(self):
        """A pinned message is user-role content a harness capability added: it doesn't start a turn."""
        messages = [*_turn('one', 'a'), *_turn('two', 'b'), ModelRequest(parts=[pin('Remember this.')]), _user('three')]
        cleared = await compacted(ClearToolResults[None](keep_turns=1), messages)
        assert _contents(cleared) == {'a': CLEARED, 'b': 'b result'}

    async def test_keep_turns_does_not_reach_a_reused_tool_call_id_in_a_kept_turn(self):
        messages = [
            _user('one'),
            _call('search', 'same', '{"query": "old"}'),
            _return('search', 'same', 'old'),
            ModelResponse(parts=[TextPart('answer')]),
            _user('two'),
            _call('search', 'same', '{"query": "new"}'),
            _return('search', 'same', 'new'),
        ]
        cleared = await compacted(ClearToolResults[None](keep_turns=0, clear_tool_inputs=True), messages)
        returns = [
            str(part.content)
            for message in cleared
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert returns == [CLEARED, 'new']
        # Only the older call's arguments are blanked; the kept call keeps its own.
        args = [
            part.args
            for message in cleared
            if isinstance(message, ModelResponse)
            for part in message.parts
            if isinstance(part, ToolCallPart)
        ]
        assert args == ['{}', '{"query": "new"}']

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_keep_turns_ignores_user_content_a_tool_returns(self):
        """A `ToolReturn` with `content` sends it as a user prompt next to the result, inside the current turn."""
        sent: list[list[ModelMessage]] = []
        script = iter(['search', 'screenshot', 'search', None])

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sent.append(list(messages))
            tool_name = next(script)
            if tool_name is None:
                return ModelResponse(parts=[TextPart('answer')])
            return ModelResponse(parts=[ToolCallPart(tool_name, {}, tool_call_id=f'{tool_name}_{len(sent)}')])

        agent = Agent(
            FunctionModel(respond), capabilities=[CompactionThreshold(tokens=1), ClearToolResults(keep_turns=0)]
        )

        @agent.tool_plain
        def search() -> str:
            return 'found'

        @agent.tool_plain
        def screenshot() -> ToolReturn:
            return ToolReturn('captured', content=['what the screen shows'])

        await agent.run('two', message_history=_turn('one', 'earlier'))
        assert _contents(sent[-1]) == {
            'earlier': CLEARED,
            'search_1': 'found',
            'screenshot_2': 'captured',
            'search_3': 'found',
        }

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_keep_turns_counts_turns_after_runs_that_end_on_an_output_tool(self):
        """Core merges a run's trailing output-tool return into the next run's prompt request: that request starts a turn."""
        sent: list[list[ModelMessage]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sent.append(list(messages))
            last = messages[-1]
            assert isinstance(last, ModelRequest)
            if any(isinstance(part, UserPromptPart) for part in last.parts):
                return ModelResponse(parts=[ToolCallPart('search', {}, tool_call_id=f'search_{len(sent)}')])
            return ModelResponse(
                parts=[ToolCallPart('final_result', {'response': 'ok'}, tool_call_id=f'out_{len(sent)}')]
            )

        agent = Agent(
            FunctionModel(respond),
            output_type=ToolOutput(str),
            capabilities=[CompactionThreshold(tokens=1), ClearToolResults(keep_turns=1)],
        )

        @agent.tool_plain
        def search() -> str:
            return 'found'

        history: list[ModelMessage] = []
        for prompt in ['one', 'two', 'three', 'four']:
            history = (await agent.run(prompt, message_history=history)).all_messages()

        # Each run clears at its first request, so its second request extends the first.
        assert len(sent) == 8
        for first, second in zip(sent[::2], sent[1::2]):
            assert second[: len(first)] == first

        # The fourth run keeps the third turn and its own; the first two turns' results are cleared.
        assert _contents(sent[-1]) == snapshot(
            {
                'search_1': CLEARED,
                'out_2': CLEARED,
                'search_3': CLEARED,
                'out_4': 'Final result processed.',
                'search_5': 'found',
                'out_6': 'Final result processed.',
                'search_7': 'found',
            }
        )

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_keep_turns_on_a_resumed_history_counts_its_last_turn_as_current(self):
        """A run resumed without a new prompt answers the history's last turn, so that turn is kept."""
        agent, sent = _recording_agent(ClearToolResults(keep_turns=0))
        history = [*_turn('one', 'a'), _user('two'), _call('search', 'b'), _return('search', 'b', 'b result')]
        await agent.run(message_history=history)
        assert _contents(sent[0]) == {'a': CLEARED, 'b': 'b result'}

    @pytest.mark.parametrize(
        ('kwargs', 'expected'),
        [
            pytest.param({'keep_turns': 0}, {'a': CLEARED, 'b': 'b result'}, id='keep_turns'),
            pytest.param({'tools': ['fetch'], 'keep_pairs': 0}, {'a': 'a result', 'b': CLEARED}, id='tools'),
        ],
    )
    async def test_loads_from_an_agent_spec(self, kwargs: dict[str, object], expected: dict[str, str]):
        agent = Agent.from_spec(
            {'model': 'test', 'capabilities': [{'ClearToolResults': kwargs}]},
            custom_capability_types=[ClearToolResults],
        )
        [cap] = [c for c in agent.root_capability.capabilities if isinstance(c, ClearToolResults)]
        messages = [*_turn('one', 'a'), *_turn('two', 'b', tool_name='fetch')]
        assert _contents(await compacted(cap, messages)) == expected

    def test_agent_spec_accepts_only_a_string_placeholder(self):
        params = AgentSpec.model_json_schema_with_capabilities([ClearToolResults])['$defs'][
            'spec_params_ClearToolResults'
        ]['properties']
        assert params['placeholder'] == snapshot({'title': 'Placeholder', 'type': 'string'})
        assert {'tools', 'keep_turns', 'keep_pairs', 'exclude_tools'} <= set(params)


def _file_key(call: ToolCallPart) -> str | None:
    return call.args_as_dict().get('path') if call.tool_name == 'read_file' else None


def _read(tool_call_id: str, path: str) -> list[ModelMessage]:
    return [_call('read_file', tool_call_id, f'{{"path": "{path}"}}'), _return('read_file', tool_call_id, path)]


async def test_leaves_results_deduplicate_file_reads_cleared_and_the_other_way_round():
    """Neither strategy clears a result the other cleared again, so a pass with nothing new to clear declines."""
    clear = ClearToolResults[None](keep_pairs=2)
    dedupe = DeduplicateFileReads[None](file_key=_file_key)
    messages: list[ModelMessage] = [_user('go'), *_read('r1', 'a.py'), *_read('r2', 'b.py'), *_read('r3', 'a.py')]

    cleared = await compacted(clear, messages)
    assert _contents(cleared) == {'r1': CLEARED, 'r2': 'b.py', 'r3': 'a.py'}
    # `r1` is superseded by `r3`, but `ClearToolResults` already cleared it.
    assert await compacted(dedupe, cleared) is cleared

    deduped = await compacted(dedupe, [*cleared, *_read('r4', 'b.py')])
    assert _contents(deduped) == {'r1': CLEARED, 'r2': SUPERSEDED, 'r3': 'a.py', 'r4': 'b.py'}
    # `r1` and `r2` fall outside the two kept pairs, and both are already cleared.
    assert await compacted(clear, deduped) is deduped


async def test_deduplicate_file_reads_leaves_a_result_cleared_with_a_placeholder_function():
    messages: list[ModelMessage] = [_user('go'), *_read('r1', 'a.py'), *_read('r2', 'a.py')]

    cleared = await compacted(ClearToolResults[None](keep_pairs=1, placeholder=_call_id_placeholder), messages)
    assert _contents(cleared) == {'r1': '[r1]', 'r2': 'a.py'}
    # `r1` is superseded by `r2`, but `ClearToolResults` already cleared it with its function.
    assert await compacted(DeduplicateFileReads[None](file_key=_file_key), cleared) is cleared


async def test_clear_tool_inputs_blanks_the_call_of_a_result_deduplicate_file_reads_cleared():
    """The result keeps its placeholder and isn't counted again, but its call's arguments are still blanked."""
    messages: list[ModelMessage] = [_user('go'), *_read('r1', 'a.py'), *_read('r2', 'a.py')]
    deduped = await compacted(DeduplicateFileReads[None](file_key=_file_key), messages)
    assert _contents(deduped) == {'r1': SUPERSEDED, 'r2': 'a.py'}

    cleared = await compacted(ClearToolResults[None](keep_pairs=1, clear_tool_inputs=True), deduped)

    assert _contents(cleared) == {'r1': SUPERSEDED, 'r2': 'a.py'}
    calls = {
        part.tool_call_id: part.args
        for message in cleared
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    }
    assert calls == {'r1': '{}', 'r2': '{"path": "a.py"}'}
    [note] = [
        part.content
        for message in cleared
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, CompactionPart)
    ]
    assert note == '1 earlier tool result was cleared to save context. Call the tool again if you need its result.'


async def test_clear_tool_inputs_alone_adds_no_note():
    """A pass that would only blank call arguments, with no note to keep, declines rather than note zero results."""
    marked = {
        'pydantic-ai-harness.compaction.cleared-tool-result.v1': True,
        'pydantic-ai-harness.compaction.cleared-by-placeholder.v1': True,
    }
    messages: list[ModelMessage] = [
        _user('go'),
        _call('read_file', 'r1', '{"path": "a.py"}'),
        _return('read_file', 'r1', SUPERSEDED, metadata=marked),
        *_read('r2', 'a.py'),
    ]

    cleared = await compacted(ClearToolResults[None](keep_pairs=1, clear_tool_inputs=True), messages)

    assert cleared is messages
    assert not any(isinstance(part, CompactionPart) for message in cleared for part in message.parts)


@pytest.mark.parametrize(
    'content',
    [
        pytest.param('[tool result pruned] grep matched build fingerprints only', id='pruned'),
        pytest.param(
            'id=doc-1 title=First result\n'
            '[2500 characters of this tool result were removed by compaction. Call the tool again if you need them.]',
            id='truncated',
        ),
    ],
)
async def test_clears_a_pruned_summary_or_a_truncated_head(content: str):
    """`PruneToolResults` and `RelevanceCompaction` mark what they leave as cleared, but it's still cleared later."""
    marked = {'pydantic-ai-harness.compaction.cleared-tool-result.v1': True}
    messages: list[ModelMessage] = [
        _user('go'),
        _call('grep', 'g1'),
        _return('grep', 'g1', content, metadata=marked),
        _call('grep', 'g2'),
        _return('grep', 'g2', 'g2 result'),
    ]

    cleared = await compacted(ClearToolResults[None](keep_pairs=1), messages)

    assert _contents(cleared) == {'g1': CLEARED, 'g2': 'g2 result'}
    assert _returns(cleared)['g1'].metadata == {
        'pydantic-ai-harness.compaction.cleared-tool-result.v1': True,
        'pydantic-ai-harness.compaction.cleared-by-placeholder.v1': True,
    }


async def test_a_note_added_to_a_summary_keeps_who_wrote_the_summary():
    """The cleared note joins a summary the conversation's own model wrote, which stays marked as its."""
    messages: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart('Earlier, the user asked for a grep.', own_model=True)]),
        _call('grep', 'g1'),
        _return('grep', 'g1', 'g1 result'),
        _call('grep', 'g2'),
        _return('grep', 'g2', 'g2 result'),
    ]

    cleared = await compacted(ClearToolResults[None](keep_pairs=1), messages)

    [summary] = [part for message in cleared for part in message.parts if isinstance(part, CompactionPart)]
    assert summary.content is not None and summary.content.startswith('Earlier, the user asked for a grep.')
    assert summary.own_model


@pytest.mark.parametrize('placeholder', [CLEARED, _call_id_placeholder])
async def test_clearing_again_clears_nested_returns_an_older_clear_left(
    placeholder: str | Callable[[ToolReturnPart], str],
):
    """A `run_code` result cleared before #16758 keeps its outer content, but its nested returns get cleared."""
    marks = {'pydantic-ai-harness.compaction.cleared-tool-result.v1': True}
    if not isinstance(placeholder, str):
        marks['pydantic-ai-harness.compaction.cleared-by-placeholder-function.v1'] = True
    nested = ToolReturnPart('read_blob', 'A' * 2_000, tool_call_id='n')
    content = '[legacy]' if callable(placeholder) else placeholder
    metadata = {'code_mode': True, 'tool_returns': {'n': nested}, **marks}
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Run it')]),
        ModelResponse(parts=[ToolCallPart('run_code', {'code': 'x'}, tool_call_id='rc')]),
        ModelRequest(parts=[ToolReturnPart('run_code', content, tool_call_id='rc', metadata=metadata)]),
        ModelResponse(parts=[TextPart('Done')]),
        ModelRequest(parts=[UserPromptPart('Again')]),
    ]
    clear = ClearToolResults[None](keep_pairs=0, placeholder=placeholder)

    cleared = _returns(await compacted(clear, history))['rc']
    assert cleared.content == content
    assert cleared.metadata['tool_returns']['n'].content == '[cleared with the enclosing result]'


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize(
    ('code', 'placeholder', 'expected'),
    [
        pytest.param(_BLOBS_CODE, CLEARED, CLEARED, id='string'),
        pytest.param(_BLOBS_CODE, _call_id_placeholder, '[rc]', id='function'),
        # Code returning the placeholder itself doesn't count as an earlier clear.
        pytest.param(
            f'await read_blob(i=0)\nawait read_blob(i=1)\n{CLEARED!r}', CLEARED, CLEARED, id='placeholder-output'
        ),
    ],
)
async def test_clearing_a_run_code_result_clears_its_nested_returns(
    code: str, placeholder: str | Callable[[ToolReturnPart], str], expected: str
):
    """`CodeMode` keeps each nested call's full result in `metadata['tool_returns']`, unseen by the model (#16758)."""
    responses = [
        ModelResponse(parts=[ToolCallPart('run_code', {'code': code}, tool_call_id='rc')]),
        ModelResponse(parts=[TextPart('done')]),
        ModelResponse(parts=[TextPart('again')]),
    ]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return responses.pop(0)

    def read_blob(i: int) -> str:
        """Return a large blob."""
        return 'A' * 2_000

    def agent(*capabilities: AbstractCapability[None]) -> Agent[None, str]:
        return Agent(
            FunctionModel(respond), deps_type=type(None), tools=[read_blob], capabilities=[CodeMode(), *capabilities]
        )

    history = (await agent().run('Read the blobs')).all_messages()
    clear = ClearToolResults[None](keep_pairs=0, placeholder=placeholder)
    result = await agent(CompactionThreshold(tokens=1), clear).run('Again', message_history=history)

    cleared = _returns(result.all_messages())['rc']
    assert cleared.content == expected
    assert cleared.metadata['pydantic-ai-harness.compaction.cleared-tool-result.v1'] is True
    nested = to_jsonable_python(cleared.metadata['tool_returns'])
    assert [value['content'] for value in nested.values()] == ['[cleared with the enclosing result]'] * 2


async def _stored_returns(
    capability: AbstractCapability[None], history: list[ModelMessage]
) -> tuple[list[str], list[str]]:
    """The tool returns a store holds, and the ones the model was sent, after a run continues `history` from it."""
    sent: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.extend(line for line in conversation_view(messages) if line.startswith('return '))
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(respond), deps_type=type(None), capabilities=[CompactionThreshold(tokens=1), capability]
    )
    store = InMemoryConversationStore()
    await store.save(Conversation(conversation_id='c', messages=history))
    result = await agent.run('go on', conversation=await store.load('c'))
    await store.save(result)
    loaded = await store.load('c')
    assert loaded is not None
    return [line for line in conversation_view(loaded.messages) if line.startswith('return ')], sent


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize('timestamp', [None, datetime(2026, 1, 1, tzinfo=UTC)])
async def test_a_cleared_loaded_return_is_stored_once(timestamp: datetime | None):
    """https://github.com/pydantic/pydantic-ai/issues/18545"""
    history: list[ModelMessage] = [
        _user('look'),
        _call('search', 'a'),
        ModelRequest(parts=[ToolReturnPart('search', 'a result', tool_call_id='a')], timestamp=timestamp),
    ]

    stored, sent = await _stored_returns(ClearToolResults[None](keep_pairs=0), history)

    assert sent == [f'return a: {CLEARED}']
    assert stored == ['return a: a result']


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_a_superseded_loaded_file_read_is_stored_once():
    history: list[ModelMessage] = [
        _user('read it twice'),
        _call('read_file', 'a', '{"path": "notes.txt"}'),
        _return('read_file', 'a', 'old contents'),
        _call('read_file', 'b', '{"path": "notes.txt"}'),
        _return('read_file', 'b', 'new contents'),
    ]

    stored, sent = await _stored_returns(DeduplicateFileReads[None](file_key=_file_key), history)

    assert sent == [f'return a: {SUPERSEDED}', 'return b: new contents']
    assert stored == ['return a: old contents', 'return b: new contents']


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_a_cleared_repair_synthesized_return_is_not_stored():
    """The store keeps the history it has, without the return a run synthesizes to send it, cleared or not."""
    history: list[ModelMessage] = [
        _user('look'),
        _call('search', 'a'),
        ModelResponse(parts=[TextPart('moving on')]),
    ]

    stored, sent = await _stored_returns(ClearToolResults[None](keep_pairs=0), history)

    assert sent == [f'return a: {CLEARED}']
    assert stored == []


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize(
    'keep_pairs,expected_sent',
    [(1, [f'return X: {CLEARED}', 'return X: B']), (0, [f'return X: {CLEARED}', f'return X: {CLEARED}'])],
)
async def test_untimestamped_returns_reusing_a_tool_call_id_stay_apart(keep_pairs: int, expected_sent: list[str]):
    """Some providers repeat tool call ids across turns."""
    results = iter(['A', 'B'])

    def call_then_answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if isinstance(messages[-1].parts[-1], ToolReturnPart):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('search', tool_call_id='X')])

    agent = Agent(FunctionModel(call_then_answer))

    @agent.tool_plain
    def search() -> str:
        return next(results)

    first = await agent.run('one')
    second = await agent.run('two', conversation=first.conversation)
    # As a history stored before requests had a timestamp or a run id holds them.
    history = [
        dataclasses.replace(message, timestamp=None, run_id=None) if isinstance(message, ModelRequest) else message
        for message in second.conversation.messages
    ]

    stored, sent = await _stored_returns(ClearToolResults[None](keep_pairs=keep_pairs), history)

    assert sent == expected_sent
    assert stored == ['return X: A', 'return X: B']
