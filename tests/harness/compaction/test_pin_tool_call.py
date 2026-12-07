"""Behavior and regression tests for pinning a tool call together with its result."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import (
    CompactionPart,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    ToolSearchCallPart,
    ToolSearchReturnPart,
    UserPromptPart,
    post_compaction_window,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.compaction import (
    ClampOversizedMessages,
    ClearToolResults,
    CompactOnRequest,
    DeduplicateFileReads,
    FallbackCompaction,
    PruneToolResults,
    RelevanceCompaction,
    ResetCompaction,
    ResetNoticePart,
    SlidingWindowCompaction,
    SummarizingCompaction,
    TieredCompaction,
    compact_now,
    is_pinned,
    pin,
    pin_tool_call,
    reinject_pinned,
)
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLog
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY

_PIN_KEY = 'pydantic-ai-harness.compaction.pin.v1'
_T1 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
_T2 = datetime(2026, 1, 1, 12, 1, 0, tzinfo=UTC)


def _user(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(content=text, timestamp=_T1)])


def _assistant(text: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=text)], timestamp=_T1)


def _pair(
    name: str,
    call_id: str,
    result: str,
    *,
    args: dict[str, object] | None = None,
    pinned: bool = False,
    timestamp: datetime = _T1,
) -> list[ModelMessage]:
    call = ToolCallPart(name, args if args is not None else {'q': call_id}, tool_call_id=call_id)
    ret = ToolReturnPart(name, result, tool_call_id=call_id)
    if pinned:
        call, ret = pin_tool_call(call, ret)
    return [ModelResponse(parts=[call], timestamp=timestamp), ModelRequest(parts=[ret])]


def _all_calls(messages: list[ModelMessage]) -> list[ToolCallPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]


def _all_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def _assert_valid_tool_pairing(messages: list[ModelMessage]) -> None:
    """Every `ToolCallPart` is immediately answered by its `ToolReturnPart` in the next request, with no orphans."""
    open_ids: list[str] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            assert not open_ids, f'Unanswered tool calls before next response: {open_ids}'
            open_ids = [part.tool_call_id for part in message.parts if isinstance(part, ToolCallPart)]
        else:
            return_ids = [part.tool_call_id for part in message.parts if isinstance(part, ToolReturnPart)]
            if return_ids:
                assert open_ids, f'Orphaned tool returns with no preceding call: {return_ids}'
                for call_id in return_ids:
                    assert call_id in open_ids, f'Return {call_id!r} has no matching open call in {open_ids}'
                    open_ids.remove(call_id)
    assert not open_ids, f'Dangling tool calls at end of history: {open_ids}'


class TestPinToolCall:
    """Behavior and unit tests for pinning tool call/return pairs.

    Unit tests in this class are not VCR tests because the pin marker lives in model-invisible
    `metadata` and `reinject_pinned`'s placement is internal history state that no provider
    recording can assert.
    """

    def test_pin_tool_call_marks_both_parts_and_preserves_metadata(self) -> None:
        call = ToolCallPart('load_schema', {'table': 'orders'}, tool_call_id='c1', metadata={'trace': 'abc'})
        ret = ToolReturnPart('load_schema', 'CREATE TABLE orders', tool_call_id='c1', metadata={'source': 'db'})

        pinned_call, pinned_ret = pin_tool_call(call, ret)

        assert is_pinned(pinned_call)
        assert is_pinned(pinned_ret)
        assert pinned_call.metadata == {'trace': 'abc', _PIN_KEY: True}
        assert pinned_ret.metadata == {'source': 'db', _PIN_KEY: True}
        # Originals and their metadata dicts are never mutated.
        assert call.metadata == {'trace': 'abc'}
        assert ret.metadata == {'source': 'db'}
        assert not is_pinned(call)
        assert not is_pinned(ret)
        # Idempotent.
        assert pin_tool_call(pinned_call, pinned_ret) == (pinned_call, pinned_ret)

    def test_pin_tool_call_preserves_typed_subclasses_and_non_retried_outcomes(self) -> None:
        search_call = ToolSearchCallPart(args={'queries': ['orders']}, tool_call_id='s1')
        search_ret = ToolSearchReturnPart(content={'discovered_tools': [{'name': 'query_orders'}]}, tool_call_id='s1')
        pinned_call, pinned_ret = pin_tool_call(search_call, search_ret)
        assert isinstance(pinned_call, ToolSearchCallPart)
        assert isinstance(pinned_ret, ToolSearchReturnPart)
        assert is_pinned(pinned_call) and is_pinned(pinned_ret)

        failed_call = ToolCallPart('deploy', {'env': 'prod'}, tool_call_id='f1')
        failed_ret = ToolReturnPart('deploy', 'permission denied', tool_call_id='f1', outcome='failed')
        p_call, p_ret = pin_tool_call(failed_call, failed_ret)
        assert p_ret.outcome == 'failed'
        assert is_pinned(p_call) and is_pinned(p_ret)

    def test_is_pinned_false_cases_for_tool_parts(self) -> None:
        assert not is_pinned(ToolCallPart('fn', {}, tool_call_id='c1'))
        assert not is_pinned(ToolCallPart('fn', {}, tool_call_id='c1', metadata={_PIN_KEY: False}))
        assert not is_pinned(ToolReturnPart('fn', 'ok', tool_call_id='c1'))
        assert not is_pinned(ToolReturnPart('fn', 'ok', tool_call_id='c1', metadata='not-a-dict'))
        assert not is_pinned(NativeToolCallPart('web_search', {}, tool_call_id='n1', metadata={_PIN_KEY: True}))
        assert not is_pinned(NativeToolReturnPart('web_search', 'ok', tool_call_id='n1', metadata={_PIN_KEY: True}))

    def test_pin_tool_call_validation_errors(self) -> None:
        call = ToolCallPart('load', {}, tool_call_id='c1')
        ret = ToolReturnPart('load', 'data', tool_call_id='c1')

        with pytest.raises(ValueError, match='tool_call_id'):
            pin_tool_call(call, replace(ret, tool_call_id='c2'))
        with pytest.raises(ValueError, match='tool_call_id'):
            pin_tool_call(replace(call, tool_call_id=''), replace(ret, tool_call_id=''))
        with pytest.raises(ValueError, match='tool_name'):
            pin_tool_call(call, replace(ret, tool_name='other'))
        with pytest.raises(ValueError, match="outcome='retried'"):
            pin_tool_call(call, replace(ret, outcome='retried'))
        with pytest.raises(TypeError, match='ToolReturnPart'):
            pin_tool_call(call, replace(ret, metadata='raw-string'))

    def test_capability_loads_are_never_pinned(self) -> None:
        load = LoadCapabilityCallPart(args={'id': 'weather'}, tool_call_id='load')
        loaded = LoadCapabilityReturnPart(content={'message': 'loaded'}, tool_call_id='load')
        with pytest.raises(ValueError, match='capability load'):
            pin_tool_call(load, loaded)

        forged: list[ModelMessage] = [
            _user('start'),
            ModelResponse(parts=[replace(load, metadata={_PIN_KEY: True})]),
            ModelRequest(parts=[replace(loaded, metadata={_PIN_KEY: True})]),
            _user('latest'),
        ]
        assert reinject_pinned(forged, [_user('latest')]) == [_user('latest')]

    async def test_incomplete_half_marked_and_retried_pairs_are_not_pinned(self) -> None:
        # Only call marked: not protected from clearing, not reinjected when dropped.
        call_only_pinned = ToolCallPart('fn', {'a': 1}, tool_call_id='c1', metadata={_PIN_KEY: True})
        ret_unmarked = ToolReturnPart('fn', 'res1', tool_call_id='c1')
        # Only return marked: not protected, never reinjected as a bare ModelRequest.
        call_unmarked = ToolCallPart('fn', {'a': 2}, tool_call_id='c2')
        ret_only_pinned = ToolReturnPart('fn', 'res2', tool_call_id='c2', metadata={_PIN_KEY: True})
        # Retried return with both manually marked: excluded by pair matching.
        retried_call = ToolCallPart('fn', {'a': 3}, tool_call_id='c3', metadata={_PIN_KEY: True})
        retried_ret = ToolReturnPart('fn', 'fix args', tool_call_id='c3', outcome='retried', metadata={_PIN_KEY: True})
        # Orphaned pinned return and pending pinned call: never reinjected alone.
        orphan_ret = ToolReturnPart('fn', 'orphan', tool_call_id='orphan', metadata={_PIN_KEY: True})
        pending_call = ToolCallPart('fn', {'a': 4}, tool_call_id='pending', metadata={_PIN_KEY: True})

        clear = ClearToolResults(keep_pairs=0, clear_tool_inputs=True)
        pair_history: list[ModelMessage] = [
            _user('start'),
            ModelResponse(parts=[call_only_pinned]),
            ModelRequest(parts=[ret_unmarked]),
            ModelResponse(parts=[call_unmarked]),
            ModelRequest(parts=[ret_only_pinned]),
        ]
        cleared = await compact_now(clear, pair_history, model=TestModel())
        assert [r.content for r in _all_returns(cleared)] == ['[tool result cleared]', '[tool result cleared]']
        assert [c.args for c in _all_calls(cleared)] == ['{}', '{}']

        original: list[ModelMessage] = [
            *pair_history,
            ModelResponse(parts=[retried_call]),
            ModelRequest(parts=[retried_ret]),
            ModelRequest(parts=[orphan_ret]),
            ModelResponse(parts=[pending_call]),
            _user('latest'),
        ]
        reinjected = reinject_pinned(original, [_user('latest')])
        assert reinjected == [_user('latest')]

    async def test_concurrent_calls_only_one_pinned(self) -> None:
        pinned_call, pinned_ret = pin_tool_call(
            ToolCallPart('read_schema', {'table': 'users'}, tool_call_id='c_keep'),
            ToolReturnPart('read_schema', 'CREATE TABLE users (id INT)', tool_call_id='c_keep'),
        )
        other_call = ToolCallPart('list_logs', {'limit': 10}, tool_call_id='c_drop')
        other_ret = ToolReturnPart('list_logs', 'noisy logs', tool_call_id='c_drop')
        history: list[ModelMessage] = [
            _user('initial task'),
            ModelResponse(parts=[TextPart('fetching both'), pinned_call, other_call], timestamp=_T1),
            ModelRequest(parts=[pinned_ret, other_ret]),
            _assistant('working'),
            _user('follow up'),
        ]

        # ClearToolResults leaves only the pinned call/return intact and clears the unpinned sibling.
        cleared = await compact_now(ClearToolResults(keep_pairs=0, clear_tool_inputs=True), history, model=TestModel())
        calls = {c.tool_call_id: c for c in _all_calls(cleared)}
        returns = {r.tool_call_id: r for r in _all_returns(cleared)}
        assert calls['c_keep'] == pinned_call
        assert returns['c_keep'] == pinned_ret
        assert calls['c_drop'].args == '{}'
        assert returns['c_drop'].content == '[tool result cleared]'

        # SlidingWindowCompaction drops the response+request and reinjects ONLY the pinned pair cleanly.
        trimmed = await compact_now(
            SlidingWindowCompaction(keep_messages=1, preserve_first_user_message=True), history, model=TestModel()
        )
        _assert_valid_tool_pairing(trimmed)
        assert _all_calls(trimmed) == [pinned_call]
        assert _all_returns(trimmed) == [pinned_ret]
        assert trimmed[0] == _user('initial task')
        assert isinstance(trimmed[1], ModelResponse) and trimmed[1].parts == [pinned_call]
        assert isinstance(trimmed[2], ModelRequest) and trimmed[2].parts == [pinned_ret]
        assert trimmed[3] == _user('follow up')

    def test_reinjected_pair_keeps_the_original_messages_fields(self) -> None:
        call, ret = pin_tool_call(
            ToolCallPart('read', {}, tool_call_id='c1', id='fc_1'),
            ToolReturnPart('read', 'body', tool_call_id='c1'),
        )
        response = ModelResponse(
            parts=[TextPart('reading'), call],
            model_name='gpt-5',
            timestamp=_T1,
            provider_name='openai',
            provider_url='https://api.openai.com/v1',
            provider_response_id='resp_1',
            provider_details={'conversation_id': 'conv_1', 'container_id': 'cntr_1'},
            history_digest='digest',
            metadata={'cached': 'state'},
            run_id='run-1',
        )
        request = ModelRequest(
            parts=[ret], timestamp=_T2, run_id='run-1', instructions='old policy', metadata={'cached': 'file text'}
        )
        restored = reinject_pinned([_user('start'), response, request, _user('latest')], [_user('latest')])
        assert restored == [
            replace(
                response, parts=[call], usage=RequestUsage(), provider_details=None, metadata=None, history_digest=None
            ),
            ModelRequest(parts=[ret], timestamp=_T2, run_id='run-1'),
            _user('latest'),
        ]

    def test_reinjected_pair_keeps_the_thinking_before_its_calls(self) -> None:
        call, ret = pin_tool_call(
            ToolCallPart('read', {}, tool_call_id='c1', id='fc_1'), ToolReturnPart('read', 'body', tool_call_id='c1')
        )
        thinking = ThinkingPart('need the file', id='rs_1', signature='sig')
        other = ToolCallPart('list', {}, tool_call_id='c2')
        response = ModelResponse(
            parts=[thinking, TextPart('reading'), call, ThinkingPart('after'), other], timestamp=_T1
        )
        request = ModelRequest(parts=[ret, ToolReturnPart('list', 'x', tool_call_id='c2')], timestamp=_T1)
        restored = reinject_pinned([_user('start'), response, request, _user('latest')], [_user('latest')])
        assert isinstance(restored[0], ModelResponse)
        assert restored[0].parts == [thinking, call]

        boundary = replace(
            response, parts=[ThinkingPart('before'), CompactionPart('', provider_name='openai'), thinking, call]
        )
        restored = reinject_pinned([_user('start'), boundary, request, _user('latest')], [_user('latest')])
        assert isinstance(restored[0], ModelResponse)
        assert restored[0].parts == [thinking, call]

    def test_reinjected_pair_follows_the_standing_system_prompt(self) -> None:
        call, ret = pin_tool_call(
            ToolCallPart('read', {}, tool_call_id='c1'), ToolReturnPart('read', 'body', tool_call_id='c1')
        )
        response = ModelResponse(parts=[call], timestamp=_T1)
        request = ModelRequest(parts=[ret], timestamp=_T1)
        system = SystemPromptPart('Be terse.', timestamp=_T1)
        latest = UserPromptPart('latest', timestamp=_T1)
        restored = reinject_pinned(
            [_user('start'), response, request, ModelRequest(parts=[system, latest])],
            [ModelRequest(parts=[system, latest])],
        )
        assert restored == [
            ModelRequest(parts=[system]),
            replace(response, usage=RequestUsage()),
            request,
            ModelRequest(parts=[latest]),
        ]

        guard = SystemPromptPart('Answer in French.', scope='request', timestamp=_T1)
        kept = ModelRequest(parts=[system, guard, latest])
        restored = reinject_pinned([_user('start'), response, request, kept], [kept])
        assert restored[0] == ModelRequest(parts=[system])
        assert restored[-1] == ModelRequest(parts=[guard, latest])

    async def test_concurrent_calls_both_pinned_stay_grouped_in_call_order(self) -> None:
        call_a, ret_a = pin_tool_call(
            ToolCallPart('read_a', {'p': 'a'}, tool_call_id='ca'),
            ToolReturnPart('read_a', 'body-a', tool_call_id='ca'),
        )
        call_b, ret_b = pin_tool_call(
            ToolCallPart('read_b', {'p': 'b'}, tool_call_id='cb'),
            ToolReturnPart('read_b', 'body-b', tool_call_id='cb'),
        )
        history: list[ModelMessage] = [
            _user('start'),
            ModelResponse(parts=[call_a, call_b], timestamp=_T1),
            # Returns arrived in reverse order; reinjection restores call order.
            ModelRequest(parts=[ret_b, ret_a]),
            _assistant('done'),
            _user('next'),
        ]
        result = await compact_now(
            SlidingWindowCompaction(keep_messages=1, preserve_first_user_message=True), history, model=TestModel()
        )
        _assert_valid_tool_pairing(result)
        assert isinstance(result[1], ModelResponse)
        assert result[1].parts == [call_a, call_b]
        assert result[1].timestamp == _T1
        assert isinstance(result[2], ModelRequest)
        assert result[2].parts == [ret_a, ret_b]

    async def test_reused_tool_call_id_chained_strategies_and_serialization_roundtrip(self) -> None:
        """Two turns reuse the same provider tool_call_id, only the earlier pair is pinned."""
        pinned_call, pinned_ret = pin_tool_call(
            ToolCallPart('fetch_spec', {'version': 1}, tool_call_id='call_0'),
            ToolReturnPart('fetch_spec', 'SPEC V1 IMMUTABLE ' + ('S' * 60), tool_call_id='call_0'),
        )
        later_call = ToolCallPart('fetch_spec', {'version': 2}, tool_call_id='call_0')
        later_ret = ToolReturnPart('fetch_spec', 'SPEC V2 EPHEMERAL ' + ('E' * 200), tool_call_id='call_0')
        history: list[ModelMessage] = [
            _user('start'),
            ModelResponse(parts=[pinned_call], timestamp=_T1),
            ModelRequest(parts=[pinned_ret]),
            _assistant('acknowledged v1'),
            ModelResponse(parts=[later_call], timestamp=_T2),
            ModelRequest(parts=[later_ret]),
            _assistant('acknowledged v2'),
            _user('continue'),
        ]

        # Tier 1 clears tool inputs & results; only the later unmarked occurrence is cleared.
        cleared = await compact_now(ClearToolResults(keep_pairs=0, clear_tool_inputs=True), history, model=TestModel())
        _assert_valid_tool_pairing(cleared)
        assert _all_calls(cleared) == [pinned_call, replace(later_call, args='{}', id=None)]
        assert _all_returns(cleared)[0] == pinned_ret
        assert _all_returns(cleared)[1].content == '[tool result cleared]'

        # Chained TieredCompaction: clear -> summarize, then JSON round-trip, then compact a second time.
        tiered: TieredCompaction[None] = TieredCompaction(
            tiers=[
                ClearToolResults(keep_pairs=0, clear_tool_inputs=True),
                SummarizingCompaction(
                    model=TestModel(custom_output_text='summary of work'),
                    keep_messages=1,
                    bridge_prefix=False,
                ),
            ],
            target_tokens=1,
        )
        first_pass = await compact_now(tiered, history, model=TestModel())
        _assert_valid_tool_pairing(first_pass)
        assert _all_calls(first_pass) == [pinned_call]
        assert _all_returns(first_pass) == [pinned_ret]

        # Round-trip through JSON persistence and run a second compaction with new chatter.
        restored = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(first_pass))
        grown: list[ModelMessage] = [
            *restored,
            _assistant('more work ' * 40),
            ModelResponse(parts=[later_call], timestamp=_T2),
            ModelRequest(parts=[later_ret]),
            _user('final question'),
        ]
        second_pass = await compact_now(tiered, grown, model=TestModel())
        _assert_valid_tool_pairing(second_pass)
        assert _all_calls(second_pass) == [pinned_call]
        assert _all_returns(second_pass) == [pinned_ret]
        assert post_compaction_window(second_pass) == second_pass

    async def test_reused_tool_call_id_earlier_pinned_dropped_while_later_unmarked_survives(self) -> None:
        pinned_call, pinned_ret = pin_tool_call(
            ToolCallPart('lookup', {'step': 1}, tool_call_id='call_0'),
            ToolReturnPart('lookup', 'original pinned result', tool_call_id='call_0'),
        )
        later_call = ToolCallPart('lookup', {'step': 2}, tool_call_id='call_0')
        later_ret = ToolReturnPart('lookup', 'later unmarked result', tool_call_id='call_0')
        history: list[ModelMessage] = [
            _user('start'),
            ModelResponse(parts=[pinned_call], timestamp=_T1),
            ModelRequest(parts=[pinned_ret]),
            _assistant('mid'),
            ModelResponse(parts=[later_call], timestamp=_T2),
            ModelRequest(parts=[later_ret]),
        ]

        trimmed = await compact_now(
            SlidingWindowCompaction(keep_messages=2, preserve_first_user_message=True), history, model=TestModel()
        )
        _assert_valid_tool_pairing(trimmed)
        assert _all_calls(trimmed) == [pinned_call, later_call]
        assert _all_returns(trimmed) == [pinned_ret, later_ret]

    async def test_clear_tool_results_keep_turns_and_tools_filter(self) -> None:
        history: list[ModelMessage] = [
            _user('turn 1'),
            *_pair('read_schema', 'c1', 'pinned schema', pinned=True),
            *_pair('read_schema', 'c2', 'old schema'),
            _assistant('done 1'),
            _user('turn 2'),
        ]
        by_turns = await compact_now(ClearToolResults(keep_turns=0, clear_tool_inputs=True), history, model=TestModel())
        assert [r.content for r in _all_returns(by_turns)] == ['pinned schema', '[tool result cleared]']
        assert _all_calls(by_turns)[0].args == {'q': 'c1'}
        assert _all_calls(by_turns)[1].args == '{}'

        by_tools = await compact_now(
            ClearToolResults(tools=['read_schema'], keep_pairs=0, clear_tool_inputs=True), history, model=TestModel()
        )
        assert [r.content for r in _all_returns(by_tools)] == ['pinned schema', '[tool result cleared]']

    async def test_deduplicate_file_reads_leaves_pinned_read_verbatim(self) -> None:
        history: list[ModelMessage] = [
            _user('read schema'),
            *_pair('read_file', 'r1', 'original schema v1', args={'path': 'schema.sql'}, pinned=True),
            *_pair('read_file', 'r2', 'intermediate schema v2', args={'path': 'schema.sql'}),
            *_pair('read_file', 'r3', 'latest schema v3', args={'path': 'schema.sql'}),
        ]
        dedup = DeduplicateFileReads(
            file_key=lambda call: str(call.args_as_dict().get('path')) if call.tool_name == 'read_file' else None
        )
        result = await compact_now(dedup, history, model=TestModel())
        assert [r.content for r in _all_returns(result)] == [
            'original schema v1',
            '[superseded file read]',
            'latest schema v3',
        ]

    async def test_clamp_oversized_messages_leaves_pinned_tool_call_args_verbatim(self) -> None:
        big_pinned = 'P' * 500
        big_unpinned = 'U' * 500
        history: list[ModelMessage] = [
            _user('run'),
            *_pair('write_doc', 'c1', 'ok', args={'body': big_pinned}, pinned=True),
            *_pair('write_doc', 'c2', 'ok', args={'body': big_unpinned}),
        ]
        clamp = ClampOversizedMessages(max_part_chars=100, keep_head_chars=10, keep_tail_chars=10)
        result = await compact_now(clamp, history, model=TestModel())
        calls = _all_calls(result)
        assert calls[0].args == {'body': big_pinned}
        assert isinstance(calls[1].args, dict) and '_clamped' in calls[1].args

        # With clamp_tool_call_args=False, neither tool call is clamped.
        clamp_text_only = ClampOversizedMessages(
            max_part_chars=100, keep_head_chars=10, keep_tail_chars=10, clamp_tool_call_args=False
        )
        unchanged = await compact_now(clamp_text_only, history, model=TestModel())
        assert _all_calls(unchanged) == _all_calls(history)

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_prune_tool_results_refuses_pinned_result_and_prunes_unpinned_sibling(self) -> None:
        pinned_call, pinned_ret = pin_tool_call(
            ToolCallPart('read_spec', {'id': '1'}, tool_call_id='p1'),
            ToolReturnPart('read_spec', 'CRITICAL SPEC ' * 30, tool_call_id='p1'),
        )
        unpinned_call = ToolCallPart('read_log', {'id': '2'}, tool_call_id='u1')
        unpinned_ret = ToolReturnPart('read_log', 'VERBOSE LOG ' * 30, tool_call_id='u1')
        history: list[ModelMessage] = [
            _user('inspect'),
            ModelResponse(parts=[pinned_call, unpinned_call]),
            ModelRequest(parts=[pinned_ret, unpinned_ret]),
        ]

        turn = 0
        seen_prune_returns: list[str] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal turn
            turn += 1
            if turn == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            'prune_tool_result', {'tool_call_id': 'p1', 'summary': 'short'}, tool_call_id='pr1'
                        ),
                        ToolCallPart(
                            'prune_tool_result', {'tool_call_id': 'u1', 'summary': 'short'}, tool_call_id='pr2'
                        ),
                    ]
                )
            seen_prune_returns.extend(
                str(part.content)
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, ToolReturnPart) and part.tool_call_id in ('pr1', 'pr2')
            )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(respond), capabilities=[PruneToolResults()])
        run = await agent.run(message_history=history)
        assert seen_prune_returns == [
            "Not pruned: the result of 'p1' is pinned and cannot be replaced.",
            'Pruned: the result was replaced with your summary.',
        ]
        returns = {r.tool_call_id: r for r in _all_returns(run.all_messages())}
        assert returns['p1'] == pinned_ret
        assert str(returns['u1'].content) == '[tool result pruned] short'

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_sliding_window_preserves_pinned_pair_across_modes(self) -> None:
        history: list[ModelMessage] = [
            _user('initial request'),
            *_pair('load_plan', 'p1', 'STEP 1: migrate db', pinned=True),
            _assistant('step a'),
            _user('mid turn'),
            _assistant('step b'),
            _user('latest question'),
        ]

        # 1. With keep_messages + receipts + full Agent.run.
        sent: list[ModelMessage] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sent[:] = messages
            return ModelResponse(parts=[TextPart('ok')])

        sw = SlidingWindowCompaction(max_messages=4, keep_messages=2, receipts=True)
        await Agent(FunctionModel(respond), capabilities=[sw]).run('final', message_history=history)
        _assert_valid_tool_pairing(sent)
        assert [c.tool_call_id for c in _all_calls(sent)] == ['p1']
        assert [r.content for r in _all_returns(sent)] == ['STEP 1: migrate db']

        # 2. With preserve_first_user_message=False and keep_messages=1: sole recent user prompt stays last.
        no_first = await compact_now(
            SlidingWindowCompaction(keep_messages=1, preserve_first_user_message=False), history, model=TestModel()
        )
        _assert_valid_tool_pairing(no_first)
        assert isinstance(no_first[0], ModelResponse)
        assert isinstance(no_first[1], ModelRequest)
        assert no_first[-1] == _user('latest question')

        # 3. With keep_tokens: protected tail stays untouched at the end.
        token_trimmed = await compact_now(
            SlidingWindowCompaction(keep_tokens=10, tokenizer=len, preserve_first_user_message=True),
            history,
            model=TestModel(),
        )
        _assert_valid_tool_pairing(token_trimmed)
        assert token_trimmed[-1] == _user('latest question')
        assert [r.content for r in _all_returns(token_trimmed)] == ['STEP 1: migrate db']

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_summarizing_compaction_preserves_pinned_pair_and_skips_redundant_resummary(self) -> None:
        pinned_call, pinned_ret = pin_tool_call(
            ToolCallPart('load_plan', {'id': 'p1'}, tool_call_id='p1'),
            ToolReturnPart('load_plan', 'PLAN: ' + ('A' * 60), tool_call_id='p1'),
        )
        history: list[ModelMessage] = [
            ModelRequest(parts=[SystemPromptPart('Be concise.')]),
            _user('initial request'),
            ModelResponse(parts=[pinned_call], timestamp=_T1),
            ModelRequest(parts=[pinned_ret]),
            _assistant('chatter ' * 30),
            _user('latest prompt'),
        ]

        # 1. With preserve_first_user_message=True and receipts=True: pinned pair lands after summary in window.
        summary_calls = 0

        def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal summary_calls
            summary_calls += 1
            return ModelResponse(parts=[TextPart('condensed summary')])

        comp = SummarizingCompaction(
            model=FunctionModel(summarize),
            keep_messages=1,
            preserve_first_user_message=True,
            receipts=True,
            bridge_prefix=False,
        )
        compacted = await compact_now(comp, history, model=TestModel())
        assert summary_calls == 1
        _assert_valid_tool_pairing(compacted)
        assert _all_calls(compacted) == [pinned_call]
        assert _all_returns(compacted) == [pinned_ret]
        window = post_compaction_window(compacted)
        assert _all_calls(window) == [pinned_call]
        assert _all_returns(window) == [pinned_ret]

        # 2. With keep_user_messages=True: pinned pair survives alongside retained user turns.
        keep_user_comp = SummarizingCompaction(
            model=FunctionModel(summarize),
            keep_messages=2,
            keep_user_messages=True,
            bridge_prefix=False,
        )
        kept_users = await compact_now(keep_user_comp, history, model=TestModel())
        _assert_valid_tool_pairing(kept_users)
        assert _all_calls(kept_users) == [pinned_call]
        assert _all_returns(kept_users) == [pinned_ret]

        # 3. With keep_tokens: second compaction whose prefix holds only summary + pinned pair does not re-summarize.
        summary_calls = 0
        token_comp = SummarizingCompaction(
            model=FunctionModel(summarize),
            max_tokens=100,
            keep_tokens=80,
            tokenizer=len,
            preserve_first_user_message=True,
            bridge_prefix=False,
        )
        long_tail_history: list[ModelMessage] = [
            _user('o' * 50),
            ModelResponse(parts=[pinned_call], timestamp=_T1),
            ModelRequest(parts=[pinned_ret]),
            _assistant('older answer'),
            _assistant('x' * 60),
            _user('y' * 30),
        ]
        first = await compact_now(token_comp, long_tail_history, model=TestModel())
        assert summary_calls == 1
        second = await compact_now(token_comp, [*first, _assistant('z' * 5)], model=TestModel())
        assert summary_calls == 1
        assert _all_calls(second) == [pinned_call]
        assert _all_returns(second) == [pinned_ret]

        # 4. Huge pinned pair that cannot shrink is left intact rather than truncated.
        huge_call, huge_ret = pin_tool_call(
            ToolCallPart('load_big', {}, tool_call_id='big1'),
            ToolReturnPart('load_big', 'B' * 500, tool_call_id='big1'),
        )
        huge_history: list[ModelMessage] = [
            _user('go'),
            ModelResponse(parts=[huge_call], timestamp=_T1),
            ModelRequest(parts=[huge_ret]),
            _assistant('short'),
        ]
        sent: list[ModelMessage] = []

        def main_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sent[:] = messages
            return ModelResponse(parts=[TextPart('ok')])

        no_shrink_comp = SummarizingCompaction(
            model=TestModel(custom_output_text='verbose summary ' * 50),
            max_tokens=100,
            keep_messages=1,
            tokenizer=len,
            bridge_prefix=False,
        )
        await Agent(FunctionModel(main_respond), capabilities=[no_shrink_comp]).run(
            'next', message_history=huge_history
        )
        assert _all_calls(sent) == [huge_call]
        assert _all_returns(sent) == [huge_ret]

    @pytest.mark.parametrize('with_system', [True, False])
    async def test_summarizing_compaction_preserves_legacy_text_pin_position(self, with_system: bool) -> None:
        """Plain text pins keep their pre-pair placement under `preserve_first_user_message=True`,
        while pinned tool pairs land after the summary request so they stay inside `post_compaction_window`.
        """
        text_pin = pin('durable note')
        pinned_call, pinned_ret = pin_tool_call(
            ToolCallPart('load_plan', {'id': 'p1'}, tool_call_id='p1'),
            ToolReturnPart('load_plan', 'PLAN VERBATIM', tool_call_id='p1'),
        )
        prefix: list[ModelMessage] = [ModelRequest(parts=[SystemPromptPart('Be concise.')])] if with_system else []
        history: list[ModelMessage] = [
            *prefix,
            _user('initial request'),
            ModelRequest(parts=[text_pin]),
            ModelResponse(parts=[pinned_call], timestamp=_T1),
            ModelRequest(parts=[pinned_ret]),
            _assistant('chatter'),
            _user('latest prompt'),
        ]
        comp = SummarizingCompaction(
            model=TestModel(custom_output_text='summary'),
            keep_messages=1,
            preserve_first_user_message=True,
            bridge_prefix=False,
        )

        # Text pin alone lands at index 1 (after system) or 0 (without system), ahead of first_user + summary.
        text_only_history = [m for m in history if not _all_calls([m]) and not _all_returns([m])]
        text_only_result = await compact_now(comp, text_only_history, model=TestModel())
        expected_pin_index = 1 if with_system else 0
        pin_msg = text_only_result[expected_pin_index]
        assert isinstance(pin_msg, ModelRequest) and pin_msg.parts == [text_pin]
        assert text_only_result[expected_pin_index + 1] == _user('initial request')

        # With both a text pin and a pinned tool pair, the text pin keeps its original position and the pair
        # lands after the summary request (inside post_compaction_window).
        both_result = await compact_now(comp, history, model=TestModel())
        _assert_valid_tool_pairing(both_result)
        both_pin_msg = both_result[expected_pin_index]
        assert isinstance(both_pin_msg, ModelRequest) and both_pin_msg.parts == [text_pin]
        assert both_result[expected_pin_index + 1] == _user('initial request')
        summary_msg = both_result[expected_pin_index + 2]
        assert isinstance(summary_msg, ModelRequest) and any(isinstance(p, CompactionPart) for p in summary_msg.parts)
        assert isinstance(both_result[expected_pin_index + 3], ModelResponse)
        assert both_result[expected_pin_index + 3].parts == [pinned_call]
        assert isinstance(both_result[expected_pin_index + 4], ModelRequest)
        assert both_result[expected_pin_index + 4].parts == [pinned_ret]
        window = post_compaction_window(both_result)
        assert _all_calls(window) == [pinned_call]
        assert _all_returns(window) == [pinned_ret]

    async def test_relevance_compaction_truncation_and_summarizer_modes(self) -> None:
        pinned_call, pinned_ret = pin_tool_call(
            ToolCallPart('fetch_plan', {'id': '1'}, tool_call_id='p1'),
            ToolReturnPart('fetch_plan', 'PLAN BODY ' * 80, tool_call_id='p1'),
        )
        sibling_call = ToolCallPart('fetch_noise', {'id': '2'}, tool_call_id='u1')
        sibling_ret = ToolReturnPart('fetch_noise', 'NOISE BODY ' * 80, tool_call_id='u1')

        # Judge returns low needed_verbatim and high still_matters so the step is REDUCED (not kept).
        reduce_judge = TestModel(custom_output_args={'needed_verbatim': 0.1, 'still_matters': 0.9})
        history: list[ModelMessage] = [
            _user('start task'),
            ModelResponse(parts=[pinned_call, sibling_call], timestamp=_T1),
            ModelRequest(parts=[pinned_ret, sibling_ret]),
            _assistant('recent work'),
            _user('continue'),
        ]

        # 1. Without summarizer: full step (~1700 chars) exceeds target (1200), but with unpinned sibling truncated
        # and pinned return kept verbatim (~1000 chars) it fits as a reduced step without duplicating the pinned pair.
        trunc_rel: RelevanceCompaction[None] = RelevanceCompaction(
            reduce_judge,
            max_tokens=1_500,
            target_tokens=1_200,
            keep_tokens=10,
            truncated_result_chars=20,
            tokenizer=len,
        )
        truncated = await compact_now(trunc_rel, history, model=TestModel())
        _assert_valid_tool_pairing(truncated)
        returns = {r.tool_call_id: r for r in _all_returns(truncated)}
        assert len(_all_calls(truncated)) == 2
        assert returns['p1'] == pinned_ret
        assert 'removed by compaction' in str(returns['u1'].content)

        # 2. With summarizer: reduced step is summarized away, pinned pair is reinjected cleanly.
        drop_judge = TestModel(custom_output_args={'needed_verbatim': 0.0, 'still_matters': 0.9})
        sum_rel: RelevanceCompaction[None] = RelevanceCompaction(
            drop_judge,
            summarizer=SummarizingCompaction(model=TestModel(custom_output_text='summary'), bridge_prefix=False),
            max_tokens=500,
            target_tokens=10,
            keep_tokens=10,
            tokenizer=len,
        )
        summarized = await compact_now(sum_rel, history, model=TestModel())
        _assert_valid_tool_pairing(summarized)
        assert _all_calls(summarized) == [pinned_call]
        assert _all_returns(summarized) == [pinned_ret]

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_reset_compaction_reinjects_pinned_pair_without_reset_loop_or_incomplete_flag(self) -> None:
        work_log = WorkLog(InMemoryWorkLogStore())
        reset = ResetCompaction(work_log, max_messages=3, keep_messages=1)
        pinned_call, pinned_ret = pin_tool_call(
            ToolCallPart('fetch_plan', {'id': '1'}, tool_call_id='p1'),
            ToolReturnPart('fetch_plan', 'PLAN VERBATIM', tool_call_id='p1'),
        )
        history: list[ModelMessage] = [
            _user('start task'),
            ModelResponse(parts=[pinned_call], timestamp=_T1),
            ModelRequest(parts=[pinned_ret]),
            _assistant('working'),
            _user('turn 2'),
            _assistant('more work'),
        ]

        seen_requests: list[list[ModelMessage]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_requests.append(list(messages))
            return ModelResponse(parts=[TextPart('ok')])

        agent = Agent(FunctionModel(respond), capabilities=[work_log, reset])
        run = await agent.run('next', message_history=history, conversation_id='conv-1')
        _assert_valid_tool_pairing(seen_requests[0])
        assert _all_calls(seen_requests[0]) == [pinned_call]
        assert _all_returns(seen_requests[0]) == [pinned_ret]
        # The pinned pair stayed in the conversation, so it does not mark the work log incomplete.
        notice_parts = [
            part
            for msg in run.all_messages()
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ResetNoticePart)
        ]
        assert len(notice_parts) == 1
        assert not notice_parts[0].work_log_incomplete

        # Immediately running again with no new model response after the reset must not trigger a second reset.
        compacted_only = run.all_messages()[:-1]
        second_requests: list[list[ModelMessage]] = []

        def respond_second(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            second_requests.append(list(messages))
            return ModelResponse(parts=[TextPart('done')])

        agent2 = Agent(
            FunctionModel(respond_second),
            capabilities=[work_log, ResetCompaction(work_log, max_messages=1, keep_messages=1)],
        )
        run2 = await agent2.run(message_history=compacted_only, conversation_id='conv-1')
        second_notices = [
            part
            for msg in run2.all_messages()
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ResetNoticePart)
        ]
        assert len(second_notices) == 1
        assert second_notices[0].number == 1
        assert run.output == 'ok'

    async def test_tiered_fallback_and_compact_on_request_preserve_pinned_pairs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        pinned_call, pinned_ret = pin_tool_call(
            ToolCallPart('read_file', {'path': 'plan.md', 'extra': 'X' * 200}, tool_call_id='p1'),
            ToolReturnPart('read_file', 'PINNED PLAN ' + ('P' * 200), tool_call_id='p1'),
        )
        history: list[ModelMessage] = [
            _user('build'),
            ModelResponse(parts=[pinned_call], timestamp=_T1),
            ModelRequest(parts=[pinned_ret]),
            *_pair('read_file', 'u1', 'superseded ' * 20, args={'path': 'plan.md'}),
            _assistant('step'),
            _user('continue'),
        ]

        # 1. TieredCompaction with huge pinned pair logs target_unreached and keeps pinned pair verbatim.
        tiered: TieredCompaction[None] = TieredCompaction(
            tiers=[
                ClampOversizedMessages(max_part_chars=50, keep_head_chars=5, keep_tail_chars=5),
                ClearToolResults(keep_pairs=0, clear_tool_inputs=True),
                DeduplicateFileReads(
                    file_key=lambda c: str(c.args_as_dict().get('path')) if c.tool_name == 'read_file' else None
                ),
                SlidingWindowCompaction(keep_messages=1),
            ],
            target_tokens=50,
            tokenizer=len,
        )
        with caplog.at_level(logging.WARNING):
            tiered_out = await compact_now(tiered, history, model=TestModel())
        _assert_valid_tool_pairing(tiered_out)
        assert _all_calls(tiered_out) == [pinned_call]
        assert _all_returns(tiered_out) == [pinned_ret]
        assert 'above its target' in caplog.text

        # 2. FallbackCompaction: primary raises ModelAPIError, fallback preserves pinned pair.
        class _FailingStrategy:
            async def compact(self, messages: list[ModelMessage], ctx: object) -> list[ModelMessage]:
                raise ModelAPIError(model_name='broken', message='boom')

        fb = FallbackCompaction(
            fallback_chain=[_FailingStrategy(), SlidingWindowCompaction(keep_messages=1)],
            max_tokens=1,
            tokenizer=len,
        )
        fb_out = await compact_now(fb, history, model=TestModel())
        _assert_valid_tool_pairing(fb_out)
        assert _all_calls(fb_out) == [pinned_call]
        assert _all_returns(fb_out) == [pinned_ret]

        # 3. CompactOnRequest: model requests compaction, pinned pair survives.
        turn = 0
        seen_after_compact: list[ModelMessage] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal turn
            turn += 1
            if turn == 1:
                return ModelResponse(parts=[ToolCallPart('compact_context', {}, tool_call_id='cc1')])
            seen_after_compact[:] = messages
            return ModelResponse(parts=[TextPart('done')])

        cor = CompactOnRequest(SlidingWindowCompaction(keep_messages=2))
        await Agent(FunctionModel(respond), capabilities=[cor]).run('compact now', message_history=history)
        _assert_valid_tool_pairing(seen_after_compact)
        assert pinned_call in _all_calls(seen_after_compact)
        assert pinned_ret in _all_returns(seen_after_compact)

    def test_reinject_pinned_edge_cases_and_determinism(self) -> None:
        user_pin = pin('durable user note')
        call1, ret1 = pin_tool_call(
            ToolCallPart('fn', {'k': 1}, tool_call_id='c1'),
            ToolReturnPart('fn', 'v1', tool_call_id='c1'),
        )
        original: list[ModelMessage] = [
            ModelRequest(parts=[user_pin]),
            ModelResponse(parts=[call1], timestamp=_T1),
            ModelRequest(parts=[ret1]),
            _assistant('chatter'),
            _user('latest'),
        ]

        # 1. Both user pin and tool pair missing -> user pin request followed by call/return exchange; deterministic.
        compacted_a = reinject_pinned(original, [_user('latest')])
        compacted_b = reinject_pinned(original, [_user('latest')])
        assert compacted_a == compacted_b
        assert isinstance(compacted_a[0], ModelRequest) and compacted_a[0].parts == [user_pin]
        assert isinstance(compacted_a[1], ModelResponse) and compacted_a[1].parts == [call1]
        assert compacted_a[1].timestamp == _T1
        assert isinstance(compacted_a[2], ModelRequest) and compacted_a[2].parts == [ret1]
        assert compacted_a[3] == _user('latest')

        # 2. Surviving pinned pair is not duplicated (returns compacted unchanged).
        surviving: list[ModelMessage] = [
            ModelRequest(parts=[user_pin]),
            ModelResponse(parts=[call1], timestamp=_T1),
            ModelRequest(parts=[ret1]),
            _user('latest'),
        ]
        assert reinject_pinned(original, surviving) is surviving

        # 3. Duplicate identical pinned pairs where only one survived -> missing one is restored.
        dup_original: list[ModelMessage] = [
            ModelResponse(parts=[call1], timestamp=_T1),
            ModelRequest(parts=[ret1]),
            ModelResponse(parts=[call1], timestamp=_T2),
            ModelRequest(parts=[ret1]),
        ]
        dup_surviving: list[ModelMessage] = [ModelResponse(parts=[call1], timestamp=_T2), ModelRequest(parts=[ret1])]
        dup_out = reinject_pinned(dup_original, dup_surviving)
        assert _all_calls(dup_out) == [call1, call1]
        assert _all_returns(dup_out) == [ret1, ret1]

        # 4. Empty compacted list.
        only_pair_orig: list[ModelMessage] = [ModelResponse(parts=[call1], timestamp=_T1), ModelRequest(parts=[ret1])]
        assert len(reinject_pinned(only_pair_orig, [])) == 2

        # 5. Placement with leading system prompts + preserved user message, summary, and protected_tail.
        sys_req = ModelRequest(parts=[SystemPromptPart('sys')])
        with_sys_and_first = reinject_pinned(only_pair_orig, [sys_req, _user('first'), _assistant('resp')])
        assert with_sys_and_first[:2] == [sys_req, _user('first')]
        assert isinstance(with_sys_and_first[2], ModelResponse)
        assert isinstance(with_sys_and_first[3], ModelRequest)

        with_sys_only = reinject_pinned(only_pair_orig, [sys_req])
        assert with_sys_only[0] == sys_req
        assert isinstance(with_sys_only[1], ModelResponse)

        with_protected = reinject_pinned(only_pair_orig, [sys_req, _user('tail')], protected_tail=1)
        assert with_protected[0] == sys_req
        assert isinstance(with_protected[1], ModelResponse)
        assert with_protected[-1] == _user('tail')

        # Summary after leading first user message with insert_at=None (e.g. TieredCompaction wrapper).
        real_summary = ModelRequest(
            parts=[CompactionPart('summary', metadata={'pydantic-ai-harness.compaction.summary.v1': True})]
        )
        after_summary = reinject_pinned(only_pair_orig, [_user('first'), real_summary, _assistant('resp')])
        assert after_summary[:2] == [_user('first'), real_summary]
        assert isinstance(after_summary[2], ModelResponse)
        assert isinstance(after_summary[3], ModelRequest)

        # Non-JSON-serializable values in metadata fall back to equality matching cleanly.
        sentinel_a, sentinel_b = object(), object()
        non_json_call_a, non_json_ret_a = pin_tool_call(
            ToolCallPart('fn', {'k': 1}, tool_call_id='nj1', metadata={'opaque': sentinel_a}),
            ToolReturnPart('fn', 'v1', tool_call_id='nj1', metadata={'opaque': sentinel_a}),
        )
        non_json_call_b, non_json_ret_b = pin_tool_call(
            ToolCallPart('fn', {'k': 2}, tool_call_id='nj2', metadata={'opaque': sentinel_b}),
            ToolReturnPart('fn', 'v2', tool_call_id='nj2', metadata={'opaque': sentinel_b}),
        )
        non_json_orig: list[ModelMessage] = [
            ModelResponse(parts=[non_json_call_a], timestamp=_T1),
            ModelRequest(parts=[non_json_ret_a]),
            ModelResponse(parts=[non_json_call_b], timestamp=_T2),
            ModelRequest(parts=[non_json_ret_b]),
        ]
        assert reinject_pinned(non_json_orig, non_json_orig) is non_json_orig
        restored_nj = reinject_pinned(
            non_json_orig, [ModelResponse(parts=[non_json_call_b], timestamp=_T2), ModelRequest(parts=[non_json_ret_b])]
        )
        assert _all_calls(restored_nj) == [non_json_call_a, non_json_call_b]
        assert _all_returns(restored_nj) == [non_json_ret_a, non_json_ret_b]

        # Unserializable (circular) metadata and same-type opaque values that differ share a bucket.
        loop: dict[str, object] = {}
        loop['self'] = loop
        loop_call, loop_ret = pin_tool_call(
            ToolCallPart('fn', {}, tool_call_id='nj3', metadata={'loop': loop}),
            ToolReturnPart('fn', 'v3', tool_call_id='nj3', metadata={'loop': loop}),
        )
        loop_orig: list[ModelMessage] = [
            ModelResponse(parts=[loop_call], timestamp=_T1),
            ModelRequest(parts=[loop_ret]),
            *non_json_orig[2:],
        ]
        restored_loop = reinject_pinned(loop_orig, loop_orig[2:])
        assert _all_calls(restored_loop) == [loop_call, non_json_call_b]
        same_key_a, same_key_b = (
            replace(non_json_call_a, tool_call_id='nj', args={}),
            replace(non_json_call_b, tool_call_id='nj', args={}),
        )
        same_ret_a, same_ret_b = (
            replace(ret, tool_call_id='nj', content='v', timestamp=_T1) for ret in (non_json_ret_a, non_json_ret_b)
        )
        same_orig: list[ModelMessage] = [
            ModelResponse(parts=[same_key_a], timestamp=_T1),
            ModelRequest(parts=[same_ret_a]),
            ModelResponse(parts=[same_key_b], timestamp=_T2),
            ModelRequest(parts=[same_ret_b]),
        ]
        assert _all_calls(reinject_pinned(same_orig, same_orig[2:])) == [same_key_a, same_key_b]
