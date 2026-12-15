"""The token estimate `CompactionThreshold` decides with, pinned to exact values.

Under durable execution, `CompactionThreshold` decides in workflow code whether to compact, from the history's
recorded usage and this estimate, so a workflow recorded by one release and replayed by another must get the same
numbers. These values are that contract: a change that moves one of them changes what a replayed workflow decides.
Ship such a change behind a patch ID in `pydantic_ai/durable_exec/_base.py` that each engine with a patch primitive
checks (Temporal's `workflow.patched`, DBOS's `DBOS.patch_async`), so a history recorded before it replays with the
estimate it was recorded with, then update the values here. See the replay contract in
`docs/capabilities/compaction.md#compacting-past-a-size-threshold`.
"""

from __future__ import annotations

from pydantic_ai import (
    BinaryContent,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultAttachment,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai._context_size import mark_compacted_size, unmark_compacted_size
from pydantic_ai._token_estimate import (
    estimate_context_tokens,
    estimate_message_tokens,
    estimate_text_tokens,
    estimate_token_count,
)
from pydantic_ai.messages import ToolAvailabilityDeltaPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage

from ._inline_snapshot import snapshot

TEXTS = {
    'prose': 'The quick brown fox jumps over the lazy dog, and then it naps in the warm afternoon sun.',
    'accented': 'Él está aquí, déjà vu à la française, über schön und sehr gemütlich, naïve café façade.',
    'cyrillic': 'Привет, как дела? Сегодня хорошая погода для прогулки по парку и чтения книг.',
    'cjk': '今日はとても良い天気ですね。散歩に行きましょう。東京の桜はもう咲いていますか。',
    'emoji': 'Launch 🚀 day 🎉 with friends 👩‍💻 and coffee ☕ and more 🚀🚀🚀 rockets.',
    'base64': 'payload: aGVsbG8gd29ybGQgdGhpcyBpcyBiYXNlNjQgZW5jb2RlZCBkYXRhIQ== end',
    'json': '{"a":1,"b":[2,3,4],"c":{"d":"e","f":[5,6]},"g":7,"h":[8,9,10],"i":{"j":11}}',
    'digits': 'Order 1234567890 shipped 2026-11-30 at 12:34:56 with 9876543210 units, ref 1122334455.',
    'short': 'See file 1a2b3c.',
}


def test_text_estimates_are_pinned():
    assert {name: estimate_text_tokens(text) for name, text in TEXTS.items()} == snapshot(
        {
            'prose': 22,
            'accented': 27,
            'cyrillic': 45,
            'cjk': 39,
            'emoji': 37,
            'base64': 48,
            'json': 63,
            'digits': 30,
            'short': 4,
        }
    )


def _history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(TEXTS['prose'])], instructions='Be brief.'),
        ModelResponse(
            parts=[ThinkingPart(TEXTS['accented']), ToolCallPart('lookup', {'query': TEXTS['cyrillic']}, 'call_1')],
            usage=RequestUsage(input_tokens=1200, output_tokens=80),
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('lookup', TEXTS['json'], tool_call_id='call_1'),
                ToolAvailabilityDeltaPart(tools_added=['search']),
            ],
            instructions='Be brief.',
        ),
        ModelResponse(parts=[TextPart(TEXTS['cjk'])], usage=RequestUsage(input_tokens=1500, output_tokens=40)),
        ModelRequest(parts=[UserPromptPart(TEXTS['emoji']), UserPromptPart(TEXTS['base64'])], instructions='Be kind.'),
    ]


_PARAMETERS = ModelRequestParameters(
    function_tools=[
        ToolDefinition(
            name='search',
            description='Search the web.',
            parameters_json_schema={'type': 'object', 'properties': {'q': {'type': 'string'}}},
        )
    ]
)


def test_history_estimates_are_pinned():
    history = _history()
    assert {
        'count': estimate_token_count(history),
        'context': estimate_context_tokens(history),
        'context_with_revealed_schema': estimate_context_tokens(history[:3], model_request_parameters=_PARAMETERS),
        'unanchored': estimate_context_tokens([history[0], history[2], history[4]]),
        'per_message': estimate_message_tokens(history),
    } == snapshot(
        {
            'count': 288,
            'context': 1625,
            'context_with_revealed_schema': 1376,
            'unanchored': 172,
            'per_message': [22, 168, 132, 40, 85],
        }
    )


def test_compaction_anchoring_is_pinned():
    history = _history()
    compacted: list[ModelMessage] = [
        *history[:2],
        ModelRequest(
            parts=[CompactionPart(content=TEXTS['prose'])],
            metadata={'__pydantic_ai__': {'compaction_kept_responses': 1}},
        ),
        *history[3:],
    ]
    # Every response measured the history before the compaction: the one before its part, and the one it kept.
    assert {
        'compacted': estimate_context_tokens(compacted),
        'without_kept_mark': estimate_context_tokens(
            [*compacted[:2], ModelRequest(parts=[CompactionPart(content=TEXTS['prose'])]), *compacted[3:]]
        ),
    } == snapshot({'compacted': 247, 'without_kept_mark': 1625})


def test_tool_return_attachment_text_counts_toward_the_estimate():
    """A tool's `ToolReturn.content` reaches the model next to its result, so a short return value with a large attachment is large."""

    def estimate(*attachments: ToolResultAttachment) -> int:
        part = ToolReturnPart('fetch', 'ok', tool_call_id='c', attachments=attachments)
        return estimate_token_count([ModelRequest(parts=[part])])

    page = 'x' * 4000
    attached = estimate(
        ToolResultAttachment(content=page, tool_call_id='c', tool_name='fetch'),
        ToolResultAttachment(content=TextContent(page), tool_call_id='c', tool_name='fetch'),
        ToolResultAttachment(
            content=BinaryContent(b'\x00' * 4000, media_type='image/png'), tool_call_id='c', tool_name='fetch'
        ),
    )
    assert attached - estimate() == 2000


def test_a_reloaded_compaction_counts_what_its_run_never_sent():
    """The compacting run's responses measured the compacted history; a later run's measured what it reloaded.

    Synthetic, not VCR: it pins the replay-contract values for histories no provider recording produces.
    """
    holder = ModelRequest(parts=[CompactionPart(content=TEXTS['short'])], run_id='2')
    last = ModelRequest(parts=[UserPromptPart(TEXTS['json'])], run_id='2')
    compacted: list[ModelMessage] = [holder, last]
    mark_compacted_size(last, estimate_token_count(compacted))
    reloaded: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(TEXTS['prose'])], run_id='1'),
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=30), run_id='1'),
        *compacted,
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=40), run_id='2'),
        ModelRequest(parts=[UserPromptPart(TEXTS['digits'])], run_id='3'),
    ]
    measured_by_a_later_run = [
        *reloaded,
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=100), run_id='3'),
        ModelRequest(parts=[UserPromptPart(TEXTS['short'])], run_id='4'),
    ]
    assert {
        'reloaded': estimate_context_tokens(reloaded),
        'measured_by_a_later_run': estimate_context_tokens(measured_by_a_later_run),
        'reloaded_counted_in_characters': estimate_context_tokens(reloaded, len),
    } == snapshot({'reloaded': 93, 'measured_by_a_later_run': 104, 'reloaded_counted_in_characters': 172})


def test_a_discarded_compaction_leaves_the_request_metadata_as_it_was():
    """Unmarking removes only the record, keeping the request's other metadata. Not VCR: no request is made."""
    plain = ModelRequest(parts=[UserPromptPart('hi')])
    mark_compacted_size(plain, 1)
    unmark_compacted_size(plain)
    tagged = ModelRequest(parts=[UserPromptPart('hi')], metadata={'mine': 1, '__pydantic_ai__': {'other': 2}})
    mark_compacted_size(tagged, 2)
    unmark_compacted_size(tagged)
    replaced = ModelRequest(parts=[UserPromptPart('hi')])
    mark_compacted_size(replaced, 1)
    replaced.metadata = {'__pydantic_ai__': {'other': 3}}  # As a hook could, before the attempt is discarded.
    unmark_compacted_size(replaced)
    assert (plain.metadata, tagged.metadata, replaced.metadata) == (
        None,
        {'mine': 1, '__pydantic_ai__': {'other': 2}},
        {'__pydantic_ai__': {'other': 3}},
    )
