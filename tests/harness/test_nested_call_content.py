"""Nested tool extras keep their capability and dispatch order only inside the execution machinery."""

from unittest.mock import Mock

from pydantic_ai._tool_execution import NestedCallContent, NestedCallSegment
from pydantic_ai.messages import ToolCallPart
from pydantic_ai_harness._code_tools import NestedCallOutcome, segment_content
from pydantic_ai_harness.code_mode._toolset import RunCodeExecution
from pydantic_ai_harness.ipython_code_mode._kernel import CellResult
from pydantic_ai_harness.ipython_code_mode._toolset import _Cell  # pyright: ignore[reportPrivateUsage]


def test_extras_keep_dispatch_order_when_calls_finish_in_reverse() -> None:
    execution = RunCodeExecution('root')
    first, empty, last = [execution.next_tool_call_id(max_tool_calls=3) for _ in range(3)]
    for call_id, capability_id in ((last, 'third'), (empty, 'second'), (first, 'first')):
        outcome = NestedCallOutcome(capability_id=capability_id, user_content=None if call_id == empty else 'same')
        execution.finish(ToolCallPart('lookup', {}, call_id), outcome)

    cell = _Cell('root', Mock(), Mock(), 3, user_content=execution.user_content)
    for result in (execution.make_tool_return(None), cell.tool_return(CellResult())):
        content = result.content
        assert isinstance(content, NestedCallContent)
        assert content == ['same', 'same']
        assert list(content.owned_segments()) == [(('first',), ['same']), (('third',), ['same'])]


def test_edit_drops_the_segments_but_not_the_capability_ceilings() -> None:
    inner = NestedCallSegment(capability_id='source', content='original')
    outer = NestedCallSegment(capability_id='wrapper', content=NestedCallContent([inner]))
    content = segment_content(NestedCallContent([outer]))
    assert isinstance(content, NestedCallContent)
    nested = content.segments[0].content
    assert isinstance(nested, NestedCallContent)
    assert nested.segments == (NestedCallSegment(capability_id='source', content=['original']),)
    assert list(content.owned_segments()) == [(('source', 'wrapper'), ['original'])]
    content[0] = 'edited'
    assert content.segments == ()
    assert segment_content(content) is content
    assert list(content.owned_segments()) == [(('source', 'wrapper'), ['edited'])]
