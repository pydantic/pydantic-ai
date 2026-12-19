"""`ModelResponsePartsManager` turns streamed deltas into parts, so these tests feed it deltas directly.

They are unit tests rather than recorded requests because no provider can be made to split a thinking tag at a chosen
delta boundary on demand, so the splits are synthesized here. The OpenAI chat stream that feeds the manager is covered
with synthetic chunks in `tests/models/test_openai_stream_part_boundaries.py`.
"""

from __future__ import annotations as _annotations

import random
import re
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

import pytest
from pytest_mock import MockerFixture

from pydantic_ai import (
    NativeToolCallPart,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    UnexpectedModelBehavior,
)
from pydantic_ai._deferred_capabilities import LoadCapabilityCallPart
from pydantic_ai._parts_manager import ModelResponsePartsManager
from pydantic_ai.messages import Citation, ModelResponsePart, ModelResponseStreamEvent, WebCitationSource
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.tools import ToolDefinition

from ._inline_snapshot import snapshot
from .conftest import IsStr


@pytest.mark.parametrize('vendor_part_id', [None, 'content'])
def test_handle_text_deltas(vendor_part_id: str | None):
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    assert manager.get_parts() == []

    event = next(manager.handle_text_delta(vendor_part_id=vendor_part_id, content='hello '))
    assert event == snapshot(
        PartStartEvent(index=0, part=TextPart(content='hello ', part_kind='text'), event_kind='part_start')
    )
    assert manager.get_parts() == snapshot([TextPart(content='hello ', part_kind='text')])

    event = next(manager.handle_text_delta(vendor_part_id=vendor_part_id, content='world'))
    assert event == snapshot(
        PartDeltaEvent(
            index=0, delta=TextPartDelta(content_delta='world', part_delta_kind='text'), event_kind='part_delta'
        )
    )
    assert manager.get_parts() == snapshot([TextPart(content='hello world', part_kind='text')])


def test_handle_dovetailed_text_deltas():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    event = next(manager.handle_text_delta(vendor_part_id='first', content='hello '))
    assert event == snapshot(
        PartStartEvent(index=0, part=TextPart(content='hello ', part_kind='text'), event_kind='part_start')
    )
    assert manager.get_parts() == snapshot([TextPart(content='hello ', part_kind='text')])

    event = next(manager.handle_text_delta(vendor_part_id='second', content='goodbye '))
    assert event == snapshot(
        PartStartEvent(index=1, part=TextPart(content='goodbye ', part_kind='text'), event_kind='part_start')
    )
    assert manager.get_parts() == snapshot(
        [TextPart(content='hello ', part_kind='text'), TextPart(content='goodbye ', part_kind='text')]
    )

    event = next(manager.handle_text_delta(vendor_part_id='first', content='world'))
    assert event == snapshot(
        PartDeltaEvent(
            index=0, delta=TextPartDelta(content_delta='world', part_delta_kind='text'), event_kind='part_delta'
        )
    )
    assert manager.get_parts() == snapshot(
        [TextPart(content='hello world', part_kind='text'), TextPart(content='goodbye ', part_kind='text')]
    )

    event = next(manager.handle_text_delta(vendor_part_id='second', content='Samuel'))
    assert event == snapshot(
        PartDeltaEvent(
            index=1, delta=TextPartDelta(content_delta='Samuel', part_delta_kind='text'), event_kind='part_delta'
        )
    )
    assert manager.get_parts() == snapshot(
        [TextPart(content='hello world', part_kind='text'), TextPart(content='goodbye Samuel', part_kind='text')]
    )


def test_string_deltas_materialize_on_reads_and_replacement():
    """Internal buffer lifecycle and replacement are not observable in provider cassettes."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    next(
        manager.handle_text_delta(
            vendor_part_id='text', content='text', provider_name='provider', provider_details={'first': 1}
        )
    )
    next(manager.handle_thinking_delta(vendor_part_id='thinking', content='thinking'))
    manager.handle_tool_call_delta(vendor_part_id='tool', tool_name='tool', args='{"value":', tool_call_id='call')

    for suffix in ('-one', '-two', '-three'):
        next(
            manager.handle_text_delta(
                vendor_part_id='text',
                content=suffix,
                provider_name='provider',
                provider_details={suffix: True},
            )
        )
        next(manager.handle_thinking_delta(vendor_part_id='thinking', content=suffix))
        manager.handle_tool_call_delta(vendor_part_id='tool', args=suffix)

    assert manager.get_part_by_vendor_id('text') == TextPart(
        'text-one-two-three',
        provider_name='provider',
        provider_details={'first': 1, '-one': True, '-two': True, '-three': True},
    )
    snapshot_parts = manager.get_parts()
    assert snapshot_parts == [
        TextPart(
            'text-one-two-three',
            provider_name='provider',
            provider_details={'first': 1, '-one': True, '-two': True, '-three': True},
        ),
        ThinkingPart('thinking-one-two-three'),
        ToolCallPart('tool', '{"value":-one-two-three', 'call'),
    ]

    next(manager.handle_text_delta(vendor_part_id='text', content='-discarded'))
    assert snapshot_parts[0] == TextPart(
        'text-one-two-three',
        provider_name='provider',
        provider_details={'first': 1, '-one': True, '-two': True, '-three': True},
    )
    replacement = TextPart('replacement')
    assert manager.handle_part(vendor_part_id='text', part=replacement) == PartStartEvent(index=0, part=replacement)
    assert manager.get_parts() == [
        replacement,
        ThinkingPart('thinking-one-two-three'),
        ToolCallPart('tool', '{"value":-one-two-three', 'call'),
    ]


def _emit_string_part_delta(
    manager: ModelResponsePartsManager, part_kind: str, content: str, **kwargs: Any
) -> ModelResponseStreamEvent:
    if part_kind == 'text':
        return next(manager.handle_text_delta(vendor_part_id='part', content=content, **kwargs))
    if part_kind == 'thinking':
        return next(manager.handle_thinking_delta(vendor_part_id='part', content=content, **kwargs))
    return next(
        manager.handle_text_delta(
            vendor_part_id='part', content=content, thinking_tags=('<think>', '</think>'), **kwargs
        )
    )


@pytest.mark.parametrize('part_kind', ['text', 'thinking', 'embedded-thinking'])
def test_content_only_delta_matches_provider_details_normalization(part_kind: str):
    """Empty metadata normalization is not observable in provider cassettes."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    embedded = part_kind == 'embedded-thinking'
    initial_content = '<think>' if embedded else 'a'
    initial_part: TextPart | ThinkingPart = (
        TextPart('a', provider_details={})
        if part_kind == 'text'
        else ThinkingPart('' if embedded else 'a', provider_details={})
    )
    delta_type = TextPartDelta if part_kind == 'text' else ThinkingPartDelta
    start_event = _emit_string_part_delta(manager, part_kind, initial_content, provider_details={})
    if embedded:
        assert _emit_string_part_delta(manager, part_kind, '') == PartDeltaEvent(
            index=0, delta=ThinkingPartDelta(content_delta='')
        )

    normalized_delta = delta_type(content_delta='b')
    pure_content_delta = delta_type(content_delta='c')
    metadata_delta = delta_type(content_delta='d', provider_name='provider', provider_details={'metadata': True})
    expected_part = normalized_delta.apply(initial_part)
    expected_final_part = metadata_delta.apply(pure_content_delta.apply(expected_part))

    assert start_event == PartStartEvent(index=0, part=initial_part)
    assert _emit_string_part_delta(manager, part_kind, 'b') == PartDeltaEvent(index=0, delta=normalized_delta)
    assert expected_part.provider_details is None
    assert manager.get_parts() == [expected_part]
    assert manager.get_part_by_vendor_id('part') == expected_part
    assert _emit_string_part_delta(manager, part_kind, 'c') == PartDeltaEvent(index=0, delta=pure_content_delta)
    assert _emit_string_part_delta(
        manager, part_kind, 'd', provider_name='provider', provider_details={'metadata': True}
    ) == PartDeltaEvent(index=0, delta=metadata_delta)
    assert manager.get_parts() == [expected_final_part]


@pytest.mark.parametrize('part_kind', ['text', 'thinking', 'embedded-thinking'])
def test_content_delta_keeps_previous_provider_details_snapshot_isolated(part_kind: str):
    """Mutable provider metadata aliasing is not observable in provider cassettes."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    initial_content = '<think>' if part_kind == 'embedded-thinking' else 'a'
    start_event = _emit_string_part_delta(manager, part_kind, initial_content, provider_details={'stable': 1})
    _emit_string_part_delta(manager, part_kind, 'b')

    assert isinstance(start_event, PartStartEvent)
    assert start_event.part.provider_details is not None
    start_event.part.provider_details['stable'] = 99
    assert manager.get_parts()[0].provider_details == {'stable': 1}


def test_thinking_content_with_callable_metadata_stays_buffered():
    """The combined callable/content path is not produced by current provider cassettes."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    next(manager.handle_thinking_delta(vendor_part_id='part', content='a', provider_details={'count': 0}))

    def increment(details: dict[str, Any] | None) -> dict[str, Any]:
        return {'count': (details or {}).get('count', 0) + 1}

    for _ in range(2_048):
        next(manager.handle_thinking_delta(vendor_part_id='part', content='b', provider_details=increment))

    assert manager.get_parts() == [ThinkingPart('a' + 'b' * 2_048, provider_details={'count': 2_048})]


@pytest.mark.parametrize('size', [8_192, 16_384])
def test_incomplete_tool_call_string_arguments_are_buffered(size: int):
    """Cover buffered argument assembly that provider cassettes cannot express."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    for _ in range(size):
        assert manager.handle_tool_call_delta(vendor_part_id='tool', args='x') is None
        assert manager.get_parts() == []

    assert (
        manager.handle_tool_call_delta(
            vendor_part_id='tool',
            tool_call_id='call',
            provider_name='provider',
            provider_details={'first': True},
        )
        is None
    )

    event = manager.handle_tool_call_delta(
        vendor_part_id='tool', tool_name='tool', provider_name='provider', provider_details={'second': True}
    )
    assert isinstance(event, PartStartEvent)
    assert event.part == ToolCallPart(
        'tool',
        'x' * size,
        'call',
        provider_name='provider',
        provider_details={'first': True, 'second': True},
    )
    assert manager.get_parts() == [event.part]


def test_tool_call_provider_details_snapshot_isolated_from_buffered_arguments():
    """Ensure a prior public event snapshot cannot mutate buffered manager state."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    start_event = manager.handle_tool_call_delta(
        vendor_part_id='tool',
        tool_name='tool',
        args='{"value":',
        tool_call_id='call',
        provider_name='provider',
        provider_details={'stable': 1},
    )
    assert isinstance(start_event, PartStartEvent)

    manager.handle_tool_call_delta(vendor_part_id='tool', args='true}')
    assert start_event.part.provider_details is not None
    start_event.part.provider_details['stable'] = 99
    assert manager.get_parts()[0].provider_details == {'stable': 1}


def test_incomplete_tool_call_buffered_updates_preserve_state():
    """Cover incomplete buffered state transitions that provider cassettes cannot isolate."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(vendor_part_id='tool', args='{"value":', provider_details={'stable': 1})
    previous_part = manager.get_part_by_vendor_id('tool')
    assert isinstance(previous_part, ToolCallPartDelta)

    manager.handle_tool_call_delta(vendor_part_id='tool', args='true')
    manager.handle_tool_call_delta(vendor_part_id='tool', args='}', tool_call_id='call', provider_name='provider')
    assert previous_part.provider_details is not None
    previous_part.provider_details['stable'] = 99

    event = manager.handle_tool_call_delta(vendor_part_id='tool', tool_name='tool', args='')
    assert event == PartStartEvent(
        index=0,
        part=ToolCallPart(
            'tool',
            '{"value":true}',
            'call',
            provider_name='provider',
            provider_details={'stable': 1},
        ),
    )

    empty_manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    empty_manager.handle_tool_call_delta(vendor_part_id='tool', tool_call_id='call')
    empty_manager.handle_tool_call_delta(vendor_part_id='tool', args='')
    assert empty_manager.get_part_by_vendor_id('tool') == ToolCallPartDelta(args_delta='', tool_call_id='call')


def test_tool_call_promotes_after_buffered_arguments_are_materialized():
    """Cover typed promotion once buffered arguments become complete across fragments.

    The promotion happens during read-time materialization of the internal string buffer, which
    provider cassettes cannot isolate.
    """
    manager = ModelResponsePartsManager(
        model_request_parameters=ModelRequestParameters(
            function_tools=[ToolDefinition(name='load_capability', tool_kind='capability-load')]
        )
    )
    start_event = manager.handle_tool_call_delta(
        vendor_part_id='tool',
        tool_name='load_capability',
        args='{"id":',
        tool_call_id='call',
    )
    assert isinstance(start_event, PartStartEvent)
    assert isinstance(start_event.part, LoadCapabilityCallPart)
    assert start_event.part.typed_args is None

    event = manager.handle_tool_call_delta(vendor_part_id='tool', args='"capability"}')
    assert isinstance(event, PartDeltaEvent)

    part = manager.get_part_by_vendor_id('tool')
    assert isinstance(part, LoadCapabilityCallPart)
    assert part.capability_id == 'capability'


def test_tool_call_buffer_changes_are_atomic_when_typed_promotion_fails(mocker: MockerFixture):
    """Injected internal promotion failures cannot be produced by a provider cassette."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(vendor_part_id='tool', tool_name='tool', args='initial', tool_call_id='call')
    manager.handle_tool_call_delta(vendor_part_id='tool', args=' buffered')

    promotion = mocker.patch.object(manager, '_stamp_and_type', side_effect=RuntimeError('typed promotion failed'))
    with pytest.raises(RuntimeError, match='typed promotion failed'):
        manager.handle_tool_call_delta(vendor_part_id='tool', args=' discarded')
    mocker.stop(promotion)

    assert manager.get_parts() == [ToolCallPart('tool', 'initial buffered', 'call')]
    event = manager.handle_tool_call_delta(vendor_part_id='tool', args=' accepted')
    assert isinstance(event, PartDeltaEvent)
    assert manager.get_parts() == [ToolCallPart('tool', 'initial buffered accepted', 'call')]


@pytest.mark.parametrize('complete', [False, True])
def test_tool_call_buffer_restored_when_materialized_update_fails(complete: bool):
    """Mixed string/dict argument failures cannot be produced reliably by provider cassettes."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(
        vendor_part_id='tool',
        tool_name='tool' if complete else None,
        args='initial',
        tool_call_id='call',
    )
    manager.handle_tool_call_delta(vendor_part_id='tool', args=' buffered')

    with pytest.raises(UnexpectedModelBehavior, match='Cannot apply dict deltas to non-dict tool arguments'):
        manager.handle_tool_call_delta(vendor_part_id='tool', args={'discarded': True})

    expected_part = (
        ToolCallPart('tool', 'initial buffered', 'call')
        if complete
        else ToolCallPartDelta(args_delta='initial buffered', tool_call_id='call')
    )
    assert manager.get_part_by_vendor_id('tool') == expected_part

    manager.handle_tool_call_delta(vendor_part_id='tool', args=' accepted')
    if not complete:
        manager.handle_tool_call_delta(vendor_part_id='tool', tool_name='tool')
    assert manager.get_parts() == [ToolCallPart('tool', 'initial buffered accepted', 'call')]


def test_equality_and_repr_materialize_string_buffers():
    """Manager equality and repr are internal state contracts outside provider responses."""

    def build_manager(*, buffered: bool) -> ModelResponsePartsManager:
        manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
        next(manager.handle_text_delta(vendor_part_id='text', content='a' if buffered else 'ab'))
        manager.handle_tool_call_delta(vendor_part_id='tool', args='{' if buffered else '{"value": true}')
        if buffered:
            next(manager.handle_text_delta(vendor_part_id='text', content='b'))
            manager.handle_tool_call_delta(vendor_part_id='tool', args='"value": true}')
        return manager

    assert repr(build_manager(buffered=True)) == repr(build_manager(buffered=False))
    assert build_manager(buffered=True) == build_manager(buffered=False)
    assert build_manager(buffered=True) != object()


def test_thinking_delta_callback_failure_is_atomic():
    """Injected provider-details callback failures are not representable in a cassette."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    next(
        manager.handle_thinking_delta(
            vendor_part_id='thinking',
            content='initial',
            provider_details={'keep': True},
        )
    )
    next(manager.handle_thinking_delta(vendor_part_id='thinking', content=' pending'))

    def fail_provider_details(_details: dict[str, Any] | None) -> dict[str, Any]:
        raise RuntimeError('provider details failed')

    with pytest.raises(RuntimeError, match='provider details failed'):
        next(
            manager.handle_thinking_delta(
                vendor_part_id='thinking',
                content=' leaked',
                provider_details=fail_provider_details,
            )
        )

    assert manager.get_parts() == [ThinkingPart('initial pending', provider_details={'keep': True})]
    next(manager.handle_thinking_delta(vendor_part_id='thinking', content=' accepted'))
    assert manager.get_parts() == [ThinkingPart('initial pending accepted', provider_details={'keep': True})]


@pytest.mark.parametrize('read_method', ['get_parts', 'repr'])
def test_thinking_delta_callback_can_read_materialized_parts(read_method: str):
    """Reentrant reads inside a private callback cannot be exercised by provider cassettes."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    next(
        manager.handle_thinking_delta(
            vendor_part_id='thinking',
            content='initial',
            provider_details={'count': 1},
        )
    )
    next(manager.handle_thinking_delta(vendor_part_id='thinking', content=' pending'))

    observed_reprs: list[str] = []

    def update_provider_details(details: dict[str, Any] | None) -> dict[str, Any]:
        if read_method == 'get_parts':
            observed_reprs.append(repr(manager.get_parts()))
        else:
            observed_reprs.append(repr(manager))
        return {**(details or {}), 'count': (details or {}).get('count', 0) + 1}

    next(
        manager.handle_thinking_delta(
            vendor_part_id='thinking',
            content=' current',
            provider_details=update_provider_details,
        )
    )

    assert len(observed_reprs) == 1
    assert "ThinkingPart(content='initial pending', provider_details={'count': 1})" in observed_reprs[0]
    assert manager.get_parts() == [ThinkingPart('initial pending current', provider_details={'count': 2})]


@pytest.mark.parametrize(
    ('mutation', 'initial_chunks', 'nested_part', 'expected_content'),
    [
        pytest.param(
            'append',
            ('a', 'b'),
            ThinkingPart('abd', provider_details={'count': 1}),
            'abc',
            id='append',
        ),
        pytest.param('replacement', ('a',), ThinkingPart('replacement'), 'ac', id='replacement'),
    ],
)
def test_thinking_delta_nested_callback_mutation_matches_unbuffered_apply(
    mutation: str,
    initial_chunks: tuple[str, ...],
    nested_part: ThinkingPart,
    expected_content: str,
):
    """Nested callback writes are an internal ordering contract outside provider cassettes."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    next(
        manager.handle_thinking_delta(
            vendor_part_id='thinking', content=initial_chunks[0], provider_details={'count': 1}
        )
    )
    for chunk in initial_chunks[1:]:
        next(manager.handle_thinking_delta(vendor_part_id='thinking', content=chunk))

    def update_provider_details(details: dict[str, Any] | None) -> dict[str, Any]:
        if mutation == 'append':
            assert next(manager.handle_thinking_delta(vendor_part_id='thinking', content='d')) == PartDeltaEvent(
                index=0, delta=ThinkingPartDelta(content_delta='d')
            )
        else:
            assert manager.handle_part(vendor_part_id='thinking', part=nested_part) == PartStartEvent(
                index=0, part=nested_part
            )
        assert manager.get_parts() == [nested_part]
        assert repr(nested_part) in repr(manager)
        return {**(details or {}), 'count': 2}

    event = next(
        manager.handle_thinking_delta(vendor_part_id='thinking', content='c', provider_details=update_provider_details)
    )
    assert event == PartDeltaEvent(
        index=0, delta=ThinkingPartDelta(content_delta='c', provider_details=update_provider_details)
    )

    original_part = ThinkingPart(''.join(initial_chunks), provider_details={'count': 1})
    expected_part = ThinkingPartDelta(content_delta='c', provider_details={'count': 2}).apply(original_part)
    assert expected_part == ThinkingPart(expected_content, provider_details={'count': 2})
    assert manager.get_parts() == [expected_part]


def test_handle_text_deltas_with_think_tags():
    """A thinking tag only counts at the start of a text part, so one after text is plain text.

    https://github.com/pydantic/pydantic-ai/pull/3206: "What if the model outputs `<think>` in the middle of its
    text, inside a code block with XML? We shouldn't treat that as thinking then, just text."
    """
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    thinking_tags = ('<think>', '</think>')

    event = next(manager.handle_text_delta(vendor_part_id='content', content='pre-', thinking_tags=thinking_tags))
    assert event == snapshot(
        PartStartEvent(index=0, part=TextPart(content='pre-', part_kind='text'), event_kind='part_start')
    )

    for content in ['<think>', 'thinking', '</think>', 'post-']:
        event = next(manager.handle_text_delta(vendor_part_id='content', content=content, thinking_tags=thinking_tags))
        assert event == PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=content))
    assert manager.get_parts() == snapshot([TextPart(content='pre-<think>thinking</think>post-', part_kind='text')])


@pytest.mark.parametrize(
    'deltas',
    [
        pytest.param(['foo<think>bar</think>'], id='mid-text'),
        pytest.param(['foo', '<think>', 'bar', '</think>'], id='mid-text-whole-deltas'),
        pytest.param(['foo<th', 'ink>bar</thi', 'nk>'], id='mid-text-split'),
    ],
)
def test_thinking_tag_after_text_is_text(deltas: list[str]):
    manager, _ = _feed_thinking_deltas(deltas)
    assert manager.get_parts() == [TextPart(''.join(deltas))]


def test_text_after_text_is_never_held_back_as_a_possible_thinking_tag():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    first, *rest = manager.handle_text_delta(vendor_part_id='content', content='a', thinking_tags=THINK_TAGS)
    assert first == PartStartEvent(index=0, part=TextPart('a'))
    assert rest == []
    events = list(manager.handle_text_delta(vendor_part_id='content', content=' <', thinking_tags=THINK_TAGS))
    assert events == [PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' <'))]


def test_thinking_tag_starts_each_text_part_after_a_thinking_part():
    manager, _ = _feed_thinking_deltas(['\n<think>a</think>\n<th', 'ink>b</think>c<think>d</think>'])
    assert manager.get_parts() == [
        TextPart('\n'),
        ThinkingPart('a'),
        TextPart('\n'),
        ThinkingPart('b'),
        TextPart('c<think>d</think>'),
    ]


THINK_TAGS = ('<think>', '</think>')


def _feed_thinking_deltas(
    deltas: list[str],
    *,
    thinking_tags: tuple[str, str] = THINK_TAGS,
    vendor_part_id: str | None = 'content',
    provider_name: str | None = None,
    provider_details: dict[str, Any] | None = None,
    citations: list[Citation] | None = None,
    ignore_leading_whitespace: bool = False,
) -> tuple[ModelResponsePartsManager, list[ModelResponseStreamEvent]]:
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    events: list[ModelResponseStreamEvent] = []
    for delta in deltas:
        events.extend(
            manager.handle_text_delta(
                vendor_part_id=vendor_part_id,
                content=delta,
                provider_name=provider_name,
                provider_details=provider_details,
                citations=citations,
                thinking_tags=thinking_tags,
                ignore_leading_whitespace=ignore_leading_whitespace,
            )
        )
    events.extend(manager.flush_text_tags())
    return manager, events


@pytest.mark.parametrize('vendor_part_id', [None, 'content'])
@pytest.mark.parametrize(
    'deltas',
    [
        pytest.param(['<thi', 'nk>', 'reasoning', '</thi', 'nk>', 'answer'], id='tags-split-across-deltas'),
        pytest.param(['<', 'think', '>reasoning<', '/think', '>', 'ans', 'wer'], id='tags-split-at-every-boundary'),
        pytest.param(['<think>reasoning</think>answer'], id='tags-share-a-delta-with-text'),
        pytest.param(['<think>reas', 'oning</think>ans', 'wer'], id='tags-end-a-delta'),
        pytest.param(list('<think>reasoning</think>answer'), id='one-character-at-a-time'),
    ],
)
def test_thinking_tags_split_across_deltas_or_sharing_a_delta(deltas: list[str], vendor_part_id: str | None):
    """Thinking tags are found however the stream is chunked (https://github.com/pydantic/pydantic-ai/issues/3007)."""
    manager, events = _feed_thinking_deltas(deltas, vendor_part_id=vendor_part_id)
    assert manager.get_parts() == [ThinkingPart('reasoning'), TextPart('answer')]
    assert [(event.index, event.part.part_kind) for event in events if isinstance(event, PartStartEvent)] == [
        (0, 'thinking'),
        (1, 'text'),
    ]


def test_thinking_tag_events_when_split():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    def feed(content: str) -> list[ModelResponseStreamEvent]:
        return list(manager.handle_text_delta(vendor_part_id='content', content=content, thinking_tags=THINK_TAGS))

    assert feed(' <thi') == [PartStartEvent(index=0, part=TextPart(' '))]
    assert feed('nk>a') == [
        PartStartEvent(index=1, part=ThinkingPart('')),
        PartDeltaEvent(index=1, delta=ThinkingPartDelta(content_delta='a')),
    ]
    assert feed('b</th') == [PartDeltaEvent(index=1, delta=ThinkingPartDelta(content_delta='b'))]
    assert feed('ink>post') == [PartStartEvent(index=2, part=TextPart('post'))]
    assert list(manager.flush_text_tags()) == []


def test_text_that_is_not_a_thinking_tag_is_released():
    manager, events = _feed_thinking_deltas(['<', ' 2 and <thi', 'ng> and </', 'think>'])
    assert manager.get_parts() == [TextPart('< 2 and <thing> and </think>')]
    assert [e for e in events if isinstance(e, PartStartEvent)] == [
        PartStartEvent(index=0, part=TextPart('< 2 and <thi'))
    ]


def test_thinking_tag_held_back_at_the_end_of_the_stream_is_flushed():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    assert list(manager.handle_text_delta(vendor_part_id='content', content='<thi', thinking_tags=THINK_TAGS)) == []
    assert manager.get_parts() == []
    assert list(manager.flush_text_tags()) == [PartStartEvent(index=0, part=TextPart('<thi'))]
    assert manager.get_parts() == [TextPart('<thi')]
    assert list(manager.flush_text_tags()) == []


def test_unclosed_thinking_part_ends_at_the_end_of_the_stream():
    manager, _ = _feed_thinking_deltas(['<think>reasoning</thi'])
    assert manager.get_parts() == [ThinkingPart('reasoning</thi')]
    assert manager.get_part_by_vendor_id('content') is None


def test_held_back_text_is_released_when_another_part_starts():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    # Nothing is held back yet, so another part starting has nothing to release.
    assert list(manager.handle_text_delta(vendor_part_id='other', content='b', thinking_tags=THINK_TAGS)) == [
        PartStartEvent(index=0, part=TextPart('b'))
    ]
    assert list(manager.handle_text_delta(vendor_part_id='content', content=' <thi', thinking_tags=THINK_TAGS)) == [
        PartStartEvent(index=1, part=TextPart(' '))
    ]
    assert list(manager.handle_thinking_delta(vendor_part_id='reasoning', content='r')) == [
        PartDeltaEvent(index=1, delta=TextPartDelta(content_delta='<thi')),
        PartStartEvent(index=2, part=ThinkingPart('r')),
    ]
    assert list(manager.handle_text_delta(vendor_part_id='second', content='<', thinking_tags=THINK_TAGS)) == []
    assert list(manager.handle_tool_call_delta_events(vendor_part_id='tool', tool_name='t', args='{}')) == [
        PartStartEvent(index=3, part=TextPart('<')),
        PartStartEvent(index=4, part=ToolCallPart('t', '{}', tool_call_id=IsStr())),
    ]
    assert manager.get_parts() == [
        TextPart('b'),
        TextPart(' <thi'),
        ThinkingPart('r'),
        TextPart('<'),
        ToolCallPart('t', '{}', IsStr()),
    ]


def test_open_thinking_part_stays_open_when_another_part_starts():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    list(manager.handle_text_delta(vendor_part_id='content', content='<think>a</th', thinking_tags=THINK_TAGS))
    events = list(manager.handle_tool_call_delta_events(vendor_part_id='tool', tool_name='t', args='{}'))
    assert events == [
        PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta='</th')),
        PartStartEvent(index=1, part=ToolCallPart('t', '{}', tool_call_id=IsStr())),
    ]
    list(manager.handle_text_delta(vendor_part_id='content', content='b</think>c', thinking_tags=THINK_TAGS))
    assert manager.get_parts() == [ThinkingPart('a</thb'), ToolCallPart('t', '{}', IsStr()), TextPart('c')]


def test_thinking_tag_delta_without_text_keeps_the_provider_details():
    manager, _ = _feed_thinking_deltas(
        ['<th', 'ink>a', '', '</think>', ''], provider_name='p', provider_details={'k': 1}
    )
    assert manager.get_parts() == [
        ThinkingPart('a', provider_name='p', provider_details={'k': 1}),
        TextPart('', provider_name='p', provider_details={'k': 1}),
    ]


def test_ignore_leading_whitespace_with_thinking_tags():
    manager, _ = _feed_thinking_deltas(['\n<think>', 'a</think>', '\n\n', 'text'], ignore_leading_whitespace=True)
    assert manager.get_parts() == [ThinkingPart('a'), TextPart('text')]
    manager, _ = _feed_thinking_deltas(['\n', '<thi'], ignore_leading_whitespace=True)
    assert manager.get_parts() == [TextPart('<thi')]


def test_citations_go_on_the_text_of_a_delta_that_has_thinking():
    citation = Citation(sources=[WebCitationSource(url='https://example.com')])
    manager, _ = _feed_thinking_deltas(['<think>b</think>c'], citations=[citation])
    assert manager.get_parts() == [ThinkingPart('b'), TextPart('c', citations=[citation])]


def test_flushed_text_keeps_the_metadata_of_the_delta():
    citation = Citation(sources=[WebCitationSource(url='https://example.com')])
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    assert not list(
        manager.handle_text_delta(
            vendor_part_id='content',
            content='<thi',
            id='msg_1',
            provider_details={'k': 'v'},
            citations=[citation],
            thinking_tags=THINK_TAGS,
        )
    )
    list(manager.flush_text_tags())
    assert manager.get_parts() == [TextPart('<thi', id='msg_1', provider_details={'k': 'v'}, citations=[citation])]


def test_empty_delta_after_a_partial_opening_tag_does_not_start_a_text_part():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    events = list(manager.handle_text_delta(vendor_part_id='content', content='<thi', thinking_tags=THINK_TAGS))
    events += manager.handle_text_delta(
        vendor_part_id='content', content='', provider_details={'k': 'v'}, thinking_tags=THINK_TAGS
    )
    assert not events
    assert not manager.get_parts()
    list(manager.handle_text_delta(vendor_part_id='content', content='nk>b</think>', thinking_tags=THINK_TAGS))
    assert manager.get_parts() == [ThinkingPart('b')]


def test_held_back_text_of_one_vendor_id_comes_before_the_text_of_another():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    list(manager.handle_text_delta(vendor_part_id='a', content='<thi', thinking_tags=THINK_TAGS))
    list(manager.handle_text_delta(vendor_part_id='b', content='b', thinking_tags=THINK_TAGS))
    list(manager.handle_text_delta(vendor_part_id='a', content='ng', thinking_tags=THINK_TAGS))
    list(manager.flush_text_tags())
    assert manager.get_parts() == [TextPart('<thing'), TextPart('b')]


@pytest.mark.parametrize('vendor_part_id', [None, 'content'])
def test_thinking_tag_starts_a_text_part_that_follows_a_tool_call(vendor_part_id: str | None):
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    list(manager.handle_text_delta(vendor_part_id=vendor_part_id, content='Hello', thinking_tags=THINK_TAGS))
    list(manager.handle_tool_call_delta_events(vendor_part_id='tool', tool_name='t', args='{}'))
    list(
        manager.handle_text_delta(
            vendor_part_id=vendor_part_id, content='<think>reason</think>answer', thinking_tags=THINK_TAGS
        )
    )
    list(manager.flush_text_tags())
    if vendor_part_id is None:
        # Without a vendor ID, text after another part starts a new text part, where thinking tags are recognized.
        assert manager.get_parts() == [
            TextPart('Hello'),
            ToolCallPart('t', '{}', IsStr()),
            ThinkingPart('reason'),
            TextPart('answer'),
        ]
    else:
        # With one, the text continues the vendor ID's text part, past its start.
        assert manager.get_parts() == [
            TextPart('Hello<think>reason</think>answer'),
            ToolCallPart('t', '{}', IsStr()),
        ]


def test_text_delta_on_a_non_text_part_still_raises_with_thinking_tags():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    list(manager.handle_thinking_delta(vendor_part_id='content', content='a'))
    with pytest.raises(UnexpectedModelBehavior, match='Cannot apply a text delta to existing_part='):
        list(manager.handle_text_delta(vendor_part_id='content', content='b', thinking_tags=THINK_TAGS))


def test_every_chunking_of_thinking_text_gives_the_same_parts():
    fragments = ['<', '>', '/', ' ', '\n', 'a', 'b c', 'think', '<think>', '</think>', '</thi', 'nk>', '<thinking>']
    rng = random.Random(3007)
    for _ in range(500):
        text = ''.join(rng.choices(fragments, k=rng.randint(1, 12)))
        expected = _feed_thinking_deltas([text])[0].get_parts()
        for _ in range(4):
            cuts = sorted(rng.sample(range(len(text) + 1), k=rng.randint(0, min(len(text), 6)))) if text else []
            bounds = [0, *cuts, len(text)]
            chunks = [text[a:b] for a, b in zip(bounds, bounds[1:]) if text[a:b]]
            assert _feed_thinking_deltas(chunks)[0].get_parts() == expected, (text, chunks)
        assert _feed_thinking_deltas(list(text))[0].get_parts() == expected, text


EMPTY_START_THINK_TAGS = ('', '</think>')


@pytest.mark.parametrize('vendor_part_id', [None, 'content'])
@pytest.mark.parametrize(
    'deltas, expected_parts',
    [
        pytest.param(
            ['thinking', '</think>', 'answer'],
            [ThinkingPart('thinking'), TextPart('answer')],
            id='without-initial-empty-delta',
        ),
        pytest.param(
            ['', 'thinking', '</think>', 'answer'],
            [ThinkingPart('thinking'), TextPart('answer')],
            id='with-initial-empty-delta',
        ),
        pytest.param(
            ['think</th', 'ink>', 'ans', 'wer'],
            [ThinkingPart('think'), TextPart('answer')],
            id='close-tag-split-across-deltas',
        ),
        pytest.param(
            ['</think>', 'answer'],
            [ThinkingPart(''), TextPart('answer')],
            id='empty-thinking-body',
        ),
        pytest.param(
            ['', '</th', 'ink>', 'answer'],
            [ThinkingPart(''), TextPart('answer')],
            id='empty-thinking-body-with-initial-empty-delta-and-split-close',
        ),
        pytest.param(
            ['think', '</think>', 'a</think>b'],
            [ThinkingPart('think'), TextPart('a</think>b')],
            id='later-close-tag-stays-text',
        ),
        pytest.param(
            ['only ', 'thinking</thi'],
            [ThinkingPart('only thinking</thi')],
            id='missing-close-tag-stays-thinking',
        ),
        pytest.param([''], [], id='only-empty-delta'),
    ],
)
def test_empty_start_thinking_tag_streaming(
    vendor_part_id: str | None, deltas: list[str], expected_parts: list[ModelResponsePart]
):
    manager, _ = _feed_thinking_deltas(deltas, thinking_tags=EMPTY_START_THINK_TAGS, vendor_part_id=vendor_part_id)
    assert manager.get_parts() == expected_parts


def test_empty_start_thinking_tag_with_ignore_leading_whitespace_and_empty_delta():
    manager, _ = _feed_thinking_deltas(
        ['', '  \nthinking', '</think>', '\n\n', 'answer'],
        thinking_tags=EMPTY_START_THINK_TAGS,
        ignore_leading_whitespace=True,
    )
    assert manager.get_parts() == [ThinkingPart('  \nthinking'), TextPart('answer')]


def test_empty_start_thinking_tag_delta_without_text_keeps_metadata_inside_and_after_thinking():
    manager, _ = _feed_thinking_deltas(
        ['think', '', '</think>', ''],
        thinking_tags=EMPTY_START_THINK_TAGS,
        provider_name='p',
        provider_details={'k': 1},
    )
    assert manager.get_parts() == [
        ThinkingPart('think', provider_name='p', provider_details={'k': 1}),
        TextPart('', provider_name='p', provider_details={'k': 1}),
    ]


@pytest.mark.parametrize('vendor_part_id', [None, 'content'])
def test_empty_start_thinking_tag_does_not_reenter_after_tool_call(vendor_part_id: str | None):
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    list(
        manager.handle_text_delta(
            vendor_part_id=vendor_part_id, content='think</think>Hello', thinking_tags=EMPTY_START_THINK_TAGS
        )
    )
    list(manager.handle_tool_call_delta_events(vendor_part_id='tool', tool_name='t', args='{}'))
    list(
        manager.handle_text_delta(
            vendor_part_id=vendor_part_id, content='world</think>', thinking_tags=EMPTY_START_THINK_TAGS
        )
    )
    list(manager.flush_text_tags())
    if vendor_part_id is None:
        assert manager.get_parts() == [
            ThinkingPart('think'),
            TextPart('Hello'),
            ToolCallPart('t', '{}', IsStr()),
            TextPart('world</think>'),
        ]
    else:
        assert manager.get_parts() == [
            ThinkingPart('think'),
            TextPart('Helloworld</think>'),
            ToolCallPart('t', '{}', IsStr()),
        ]


def test_empty_start_thinking_tag_does_not_reenter_on_new_vendor_part_id():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    list(
        manager.handle_text_delta(
            vendor_part_id=('content', 0), content='think</think>Hello', thinking_tags=EMPTY_START_THINK_TAGS
        )
    )
    list(manager.handle_tool_call_delta_events(vendor_part_id='tool', tool_name='t', args='{}'))
    list(
        manager.handle_text_delta(
            vendor_part_id=('content', 1), content='world</think>', thinking_tags=EMPTY_START_THINK_TAGS
        )
    )
    list(manager.flush_text_tags())
    assert manager.get_parts() == [
        ThinkingPart('think'),
        TextPart('Hello'),
        ToolCallPart('t', '{}', IsStr()),
        TextPart('world</think>'),
    ]


def test_every_chunking_of_empty_start_thinking_text_gives_the_same_parts():
    fragments = ['<', '>', '/', ' ', '\n', 'a', 'b c', 'think', '</think>', '</thi', 'nk>']
    rng = random.Random(4740)
    for _ in range(300):
        text = ''.join(rng.choices(fragments, k=rng.randint(1, 12)))
        expected = _feed_thinking_deltas([text], thinking_tags=EMPTY_START_THINK_TAGS)[0].get_parts()
        for _ in range(4):
            cuts = sorted(rng.sample(range(len(text) + 1), k=rng.randint(0, min(len(text), 6)))) if text else []
            bounds = [0, *cuts, len(text)]
            chunks = [text[a:b] for a, b in zip(bounds, bounds[1:]) if text[a:b]]
            assert _feed_thinking_deltas(chunks, thinking_tags=EMPTY_START_THINK_TAGS)[0].get_parts() == expected, (
                text,
                chunks,
            )
        assert _feed_thinking_deltas(list(text), thinking_tags=EMPTY_START_THINK_TAGS)[0].get_parts() == expected, text


@pytest.mark.parametrize('thinking_tags', [('', ''), ('<think>', '')])
def test_handle_text_delta_rejects_empty_close_tag(thinking_tags: tuple[str, str]):
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    with pytest.raises(ValueError, match='`close_tag` must not be empty'):
        list(manager.handle_text_delta(vendor_part_id='content', content='hello', thinking_tags=thinking_tags))


def test_handle_tool_call_deltas():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    event = manager.handle_tool_call_delta(vendor_part_id='first', tool_name=None, args='{"arg1":', tool_call_id=None)
    # Not enough information to produce a part, so no event and no part
    assert event == snapshot(None)
    assert manager.get_parts() == snapshot([])

    # Now that we have a tool name, we can produce a part:
    event = manager.handle_tool_call_delta(
        vendor_part_id='first',
        tool_name='tool',
        args=None,
        tool_call_id='call',
        provider_name='test_provider',
        provider_details={'foo': 'bar'},
    )
    assert event == snapshot(
        PartStartEvent(
            index=0,
            part=ToolCallPart(
                tool_name='tool',
                args='{"arg1":',
                tool_call_id='call',
                provider_name='test_provider',
                part_kind='tool-call',
                provider_details={'foo': 'bar'},
            ),
            event_kind='part_start',
        )
    )
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(
                tool_name='tool',
                args='{"arg1":',
                tool_call_id='call',
                provider_name='test_provider',
                part_kind='tool-call',
                provider_details={'foo': 'bar'},
            ),
        ]
    )

    event = manager.handle_tool_call_delta(
        vendor_part_id='first',
        tool_name='1',
        args=None,
        tool_call_id=None,
        provider_name='updated_provider',
        provider_details={'baz': 'qux'},
    )
    assert event == snapshot(
        PartDeltaEvent(
            index=0,
            delta=ToolCallPartDelta(
                tool_name_delta='1',
                args_delta=None,
                provider_name='updated_provider',
                tool_call_id='call',
                part_delta_kind='tool_call',
                provider_details={'baz': 'qux'},
            ),
            event_kind='part_delta',
        )
    )
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(
                tool_name='tool1',
                args='{"arg1":',
                tool_call_id='call',
                provider_name='updated_provider',
                part_kind='tool-call',
                provider_details={'foo': 'bar', 'baz': 'qux'},
            ),
        ]
    )

    event = manager.handle_tool_call_delta(vendor_part_id='first', tool_name=None, args='"value1"}', tool_call_id=None)
    assert event == snapshot(
        PartDeltaEvent(
            index=0,
            delta=ToolCallPartDelta(
                tool_name_delta=None, args_delta='"value1"}', tool_call_id='call', part_delta_kind='tool_call'
            ),
            event_kind='part_delta',
        )
    )
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(
                tool_name='tool1',
                args='{"arg1":"value1"}',
                tool_call_id='call',
                provider_name='updated_provider',
                provider_details={'foo': 'bar', 'baz': 'qux'},
                part_kind='tool-call',
            )
        ]
    )


def test_handle_tool_call_deltas_without_args():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    # Test None args followed by a string
    event = manager.handle_tool_call_delta(vendor_part_id='first', tool_name='tool', args=None, tool_call_id=None)
    assert event == snapshot(
        PartStartEvent(index=0, part=ToolCallPart(tool_name='tool', args=None, tool_call_id=IsStr()))
    )
    assert manager.get_parts() == snapshot([ToolCallPart(tool_name='tool', tool_call_id=IsStr())])

    event = manager.handle_tool_call_delta(vendor_part_id='first', tool_name=None, args='{"arg1":', tool_call_id=None)
    assert event == snapshot(
        PartDeltaEvent(
            index=0,
            delta=ToolCallPartDelta(args_delta='{"arg1":', tool_call_id=IsStr()),
        )
    )
    assert manager.get_parts() == snapshot([ToolCallPart(tool_name='tool', args='{"arg1":', tool_call_id=IsStr())])

    # Test None args followed by a dict
    event = manager.handle_tool_call_delta(vendor_part_id='second', tool_name='tool', args=None, tool_call_id=None)
    assert event == snapshot(
        PartStartEvent(index=1, part=ToolCallPart(tool_name='tool', args=None, tool_call_id=IsStr()))
    )
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(tool_name='tool', args='{"arg1":', tool_call_id=IsStr()),
            ToolCallPart(tool_name='tool', args=None, tool_call_id=IsStr()),
        ]
    )

    event = manager.handle_tool_call_delta(
        vendor_part_id='second', tool_name=None, args={'arg1': 'value1'}, tool_call_id=None
    )
    assert event == snapshot(
        PartDeltaEvent(
            index=1,
            delta=ToolCallPartDelta(args_delta={'arg1': 'value1'}, tool_call_id=IsStr()),
        )
    )
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(tool_name='tool', args='{"arg1":', tool_call_id=IsStr()),
            ToolCallPart(tool_name='tool', args={'arg1': 'value1'}, tool_call_id=IsStr()),
        ]
    )


def test_handle_tool_call_delta_events():
    """`handle_tool_call_delta_events` yields what `handle_tool_call_delta` returns, and nothing for `None`.

    Provider stream tests reach it through recordings; this pins the `None` case, which few recordings produce.
    """
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    assert list(manager.handle_tool_call_delta_events(vendor_part_id='tool', args='{"value":')) == []
    assert list(manager.handle_tool_call_delta_events(vendor_part_id='tool', tool_name='tool')) == snapshot(
        [PartStartEvent(index=0, part=ToolCallPart(tool_name='tool', args='{"value":', tool_call_id=IsStr()))]
    )
    assert list(manager.handle_tool_call_delta_events(vendor_part_id='tool', args=' true}')) == snapshot(
        [PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta=' true}', tool_call_id=IsStr()))]
    )
    assert manager.get_parts() == snapshot(
        [ToolCallPart(tool_name='tool', args='{"value": true}', tool_call_id=IsStr())]
    )


def test_handle_tool_call_deltas_without_vendor_id():
    # Note, tool_name should not be specified in subsequent deltas when the vendor_part_id is None
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(vendor_part_id=None, tool_name='tool1', args='{"arg1":', tool_call_id=None)
    manager.handle_tool_call_delta(vendor_part_id=None, tool_name=None, args='"value1"}', tool_call_id=None)
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(
                tool_name='tool1',
                args='{"arg1":"value1"}',
                tool_call_id=IsStr(),
                part_kind='tool-call',
            )
        ]
    )

    # This test is included just to document/demonstrate what happens if you do repeat the tool name
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(vendor_part_id=None, tool_name='tool2', args='{"arg1":', tool_call_id=None)
    manager.handle_tool_call_delta(vendor_part_id=None, tool_name='tool2', args='"value1"}', tool_call_id=None)
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(tool_name='tool2', args='{"arg1":', tool_call_id=IsStr(), part_kind='tool-call'),
            ToolCallPart(tool_name='tool2', args='"value1"}', tool_call_id=IsStr(), part_kind='tool-call'),
        ]
    )


def test_handle_tool_call_part():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    # Basic use of this API
    event = manager.handle_tool_call_part(vendor_part_id='first', tool_name='tool1', args='{"arg1":', tool_call_id=None)
    assert event == snapshot(
        PartStartEvent(
            index=0,
            part=ToolCallPart(tool_name='tool1', args='{"arg1":', tool_call_id=IsStr(), part_kind='tool-call'),
            event_kind='part_start',
        )
    )

    # Add a delta
    manager.handle_tool_call_delta(vendor_part_id='second', tool_name='tool1', args=None, tool_call_id=None)
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(tool_name='tool1', args='{"arg1":', tool_call_id=IsStr(), part_kind='tool-call'),
            ToolCallPart(tool_name='tool1', tool_call_id=IsStr()),
        ]
    )

    # Override it with handle_tool_call_part
    manager.handle_tool_call_part(vendor_part_id='second', tool_name='tool1', args='{}', tool_call_id=None)
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(tool_name='tool1', args='{"arg1":', tool_call_id=IsStr(), part_kind='tool-call'),
            ToolCallPart(tool_name='tool1', args='{}', tool_call_id=IsStr(), part_kind='tool-call'),
        ]
    )

    event = manager.handle_tool_call_delta(vendor_part_id='first', tool_name=None, args='"value1"}', tool_call_id=None)
    assert event == snapshot(
        PartDeltaEvent(
            index=0,
            delta=ToolCallPartDelta(
                tool_name_delta=None, args_delta='"value1"}', tool_call_id=IsStr(), part_delta_kind='tool_call'
            ),
            event_kind='part_delta',
        )
    )
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(
                tool_name='tool1',
                args='{"arg1":"value1"}',
                tool_call_id=IsStr(),
                part_kind='tool-call',
            ),
            ToolCallPart(tool_name='tool1', args='{}', tool_call_id=IsStr(), part_kind='tool-call'),
        ]
    )

    # Finally, demonstrate behavior when no vendor_part_id is provided:
    event = manager.handle_tool_call_part(vendor_part_id=None, tool_name='tool1', args='{}', tool_call_id=None)
    assert event == snapshot(
        PartStartEvent(
            index=2,
            part=ToolCallPart(tool_name='tool1', args='{}', tool_call_id=IsStr(), part_kind='tool-call'),
            event_kind='part_start',
        )
    )
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(
                tool_name='tool1',
                args='{"arg1":"value1"}',
                tool_call_id=IsStr(),
                part_kind='tool-call',
            ),
            ToolCallPart(tool_name='tool1', args='{}', tool_call_id=IsStr(), part_kind='tool-call'),
            ToolCallPart(tool_name='tool1', args='{}', tool_call_id=IsStr(), part_kind='tool-call'),
        ]
    )


@pytest.mark.parametrize('text_vendor_part_id', [None, 'content'])
@pytest.mark.parametrize('tool_vendor_part_id', [None, 'tool'])
def test_handle_mixed_deltas_without_text_part_id(text_vendor_part_id: str | None, tool_vendor_part_id: str | None):
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    event = next(manager.handle_text_delta(vendor_part_id=text_vendor_part_id, content='hello '))
    assert event == snapshot(
        PartStartEvent(index=0, part=TextPart(content='hello ', part_kind='text'), event_kind='part_start')
    )
    assert manager.get_parts() == snapshot([TextPart(content='hello ', part_kind='text')])

    event = manager.handle_tool_call_delta(
        vendor_part_id=tool_vendor_part_id, tool_name='tool1', args='{"arg1":', tool_call_id='abc'
    )
    assert event == snapshot(
        PartStartEvent(
            index=1,
            part=ToolCallPart(tool_name='tool1', args='{"arg1":', tool_call_id='abc', part_kind='tool-call'),
            event_kind='part_start',
        )
    )

    event = next(manager.handle_text_delta(vendor_part_id=text_vendor_part_id, content='world'))
    if text_vendor_part_id is None:
        assert event == snapshot(
            PartStartEvent(
                index=2,
                part=TextPart(content='world', part_kind='text'),
                event_kind='part_start',
            )
        )
        assert manager.get_parts() == snapshot(
            [
                TextPart(content='hello ', part_kind='text'),
                ToolCallPart(tool_name='tool1', args='{"arg1":', tool_call_id='abc', part_kind='tool-call'),
                TextPart(content='world', part_kind='text'),
            ]
        )
    else:
        assert event == snapshot(
            PartDeltaEvent(
                index=0, delta=TextPartDelta(content_delta='world', part_delta_kind='text'), event_kind='part_delta'
            )
        )
        assert manager.get_parts() == snapshot(
            [
                TextPart(content='hello world', part_kind='text'),
                ToolCallPart(tool_name='tool1', args='{"arg1":', tool_call_id='abc', part_kind='tool-call'),
            ]
        )


def test_cannot_convert_from_text_to_tool_call():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    list(manager.handle_text_delta(vendor_part_id=1, content='hello'))
    with pytest.raises(
        UnexpectedModelBehavior, match=re.escape('Cannot apply a tool call delta to existing_part=TextPart(')
    ):
        manager.handle_tool_call_delta(vendor_part_id=1, tool_name='tool1', args='{"arg1":', tool_call_id=None)


def test_cannot_convert_from_tool_call_to_text():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(vendor_part_id=1, tool_name='tool1', args='{"arg1":', tool_call_id=None)
    with pytest.raises(
        UnexpectedModelBehavior, match=re.escape('Cannot apply a text delta to existing_part=ToolCallPart(')
    ):
        list(manager.handle_text_delta(vendor_part_id=1, content='hello'))


def test_tool_call_id_delta():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(vendor_part_id=1, tool_name='tool1', args='{"arg1":', tool_call_id=None)
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(
                tool_name='tool1',
                args='{"arg1":',
                tool_call_id=IsStr(),
                part_kind='tool-call',
            )
        ]
    )

    manager.handle_tool_call_delta(vendor_part_id=1, tool_name=None, args='"value1"}', tool_call_id='id2')
    assert manager.get_parts() == snapshot(
        [
            ToolCallPart(
                tool_name='tool1',
                args='{"arg1":"value1"}',
                tool_call_id='id2',
                part_kind='tool-call',
            )
        ]
    )


@pytest.mark.parametrize('apply_to_delta', [True, False])
def test_tool_call_id_delta_failure(apply_to_delta: bool):
    tool_name = 'tool1'
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(
        vendor_part_id=1, tool_name=None if apply_to_delta else tool_name, args='{"arg1":', tool_call_id='id1'
    )
    assert (
        manager.get_parts() == []
        if apply_to_delta
        else [
            ToolCallPart(
                tool_name='tool1',
                args='{"arg1":',
                tool_call_id='id1',
                part_kind='tool-call',
            )
        ]
    )


@pytest.mark.parametrize(
    'args1,args2,result',
    [
        ('{"arg1":', '"value1"}', '{"arg1":"value1"}'),
        ('{"a":1}', {}, UnexpectedModelBehavior('Cannot apply dict deltas to non-dict tool arguments ')),
        ({}, '{"b":2}', UnexpectedModelBehavior('Cannot apply JSON deltas to non-JSON tool arguments ')),
        ({'a': 1}, {'b': 2}, {'a': 1, 'b': 2}),
    ],
)
@pytest.mark.parametrize('apply_to_delta', [False, True])
def test_apply_tool_delta_variants(
    args1: str | dict[str, Any],
    args2: str | dict[str, Any],
    result: str | dict[str, Any] | UnexpectedModelBehavior,
    apply_to_delta: bool,
):
    tool_name = 'tool1'

    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(
        vendor_part_id=1, tool_name=None if apply_to_delta else tool_name, args=args1, tool_call_id=None
    )

    if isinstance(result, UnexpectedModelBehavior):
        with pytest.raises(UnexpectedModelBehavior, match=re.escape(str(result))):
            manager.handle_tool_call_delta(vendor_part_id=1, tool_name=None, args=args2, tool_call_id=None)
    else:
        manager.handle_tool_call_delta(vendor_part_id=1, tool_name=None, args=args2, tool_call_id=None)
        if apply_to_delta:
            assert len(manager.get_parts()) == 0  # Ensure there are only deltas being managed
            manager.handle_tool_call_delta(vendor_part_id=1, tool_name=tool_name, args=None, tool_call_id=None)
        tool_call_part = manager.get_parts()[0]
        assert isinstance(tool_call_part, ToolCallPart)
        assert tool_call_part.args == result


def test_handle_thinking_delta_no_vendor_id_with_existing_thinking_part():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    # Add a thinking part first
    event = next(manager.handle_thinking_delta(vendor_part_id='first', content='initial thought', signature=None))
    assert isinstance(event, PartStartEvent)
    assert event.index == 0

    # Now add another thinking delta with no vendor_part_id - should update the latest thinking part
    event = next(manager.handle_thinking_delta(vendor_part_id=None, content=' more', signature=None))
    assert isinstance(event, PartDeltaEvent)
    assert event.index == 0

    parts = manager.get_parts()
    assert parts == snapshot([ThinkingPart(content='initial thought more')])


def test_handle_thinking_delta_wrong_part_type():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    # Add a text part first
    list(manager.handle_text_delta(vendor_part_id='text', content='hello'))

    # Try to apply thinking delta to the text part - should raise error
    with pytest.raises(UnexpectedModelBehavior, match=r'Cannot apply a thinking delta to existing_part='):
        list(manager.handle_thinking_delta(vendor_part_id='text', content='thinking', signature=None))


def test_handle_thinking_delta_new_part_with_vendor_id():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    event = next(manager.handle_thinking_delta(vendor_part_id='thinking', content='new thought', signature=None))
    assert isinstance(event, PartStartEvent)
    assert event.index == 0

    parts = manager.get_parts()
    assert parts == snapshot([ThinkingPart(content='new thought')])


def test_handle_thinking_delta_no_content():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    with pytest.raises(UnexpectedModelBehavior, match='Cannot create a ThinkingPart with no content'):
        list(manager.handle_thinking_delta(vendor_part_id=None, content=None, signature=None))


def test_handle_thinking_delta_no_content_or_signature():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    # Add a thinking part first
    list(manager.handle_thinking_delta(vendor_part_id='thinking', content='initial', signature=None))

    # Updating with no content, signature, or provider_details emits no event
    events = list(manager.handle_thinking_delta(vendor_part_id='thinking', content=None, signature=None))
    assert events == []


def test_handle_thinking_delta_provider_details_callback():
    """Test that provider_details can be a callback function."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    # Create initial part with provider_details
    list(manager.handle_thinking_delta(vendor_part_id='t', content='initial', provider_details={'count': 1}))

    # Update using callback to modify provider_details
    def update_details(existing: dict[str, Any] | None) -> dict[str, Any]:
        details = dict(existing or {})
        details['count'] = details.get('count', 0) + 1
        return details

    list(manager.handle_thinking_delta(vendor_part_id='t', content=' more', provider_details=update_details))

    assert manager.get_parts() == snapshot([ThinkingPart(content='initial more', provider_details={'count': 2})])


def test_handle_thinking_delta_provider_details_callback_from_none():
    """Test callback when existing provider_details is None."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    # Create initial part without provider_details
    list(manager.handle_thinking_delta(vendor_part_id='t', content='initial'))

    # Update using callback that handles None
    def add_details(existing: dict[str, Any] | None) -> dict[str, Any]:
        details = dict(existing or {})
        details['new_key'] = 'new_value'
        return details

    list(manager.handle_thinking_delta(vendor_part_id='t', content=' more', provider_details=add_details))

    assert manager.get_parts() == snapshot(
        [ThinkingPart(content='initial more', provider_details={'new_key': 'new_value'})]
    )


def test_handle_part():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    part = NativeToolCallPart(tool_name='tool1', args='{"arg1": ')

    event = manager.handle_part(vendor_part_id='builtin', part=part)
    assert event == snapshot(PartStartEvent(index=0, part=part))
    assert manager.get_parts() == snapshot([part])

    # Add a delta
    event = manager.handle_tool_call_delta(vendor_part_id='builtin', args='"value1"}')
    assert event == snapshot(
        PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta='"value1"}', tool_call_id=part.tool_call_id))
    )
    assert manager.get_parts() == snapshot(
        [NativeToolCallPart(tool_name='tool1', args='{"arg1": "value1"}', tool_call_id=part.tool_call_id)]
    )

    # Override it with handle_part
    part2 = NativeToolCallPart(tool_name='tool1', args='{"arg2": ')
    event = manager.handle_part(vendor_part_id='builtin', part=part2)
    assert event == snapshot(PartStartEvent(index=0, part=part2))
    assert manager.get_parts() == snapshot([part2])

    # Finally, demonstrate behavior when no vendor_part_id is provided:
    part3 = NativeToolCallPart(tool_name='tool1', args='{"arg3": ')
    event = manager.handle_part(vendor_part_id=None, part=part3)
    assert event == snapshot(PartStartEvent(index=1, part=part3))
    assert manager.get_parts() == snapshot([part2, part3])


def test_get_part_by_vendor_id():
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    event = next(manager.handle_text_delta(vendor_part_id='content', content='hello'))
    assert isinstance(event, PartStartEvent)

    part = manager.get_part_by_vendor_id('content')
    assert part == snapshot(TextPart(content='hello', part_kind='text'))

    assert manager.get_part_by_vendor_id('missing') is None


def test_apply_event_preserves_stream_part_indexes():
    """Incomplete tool calls do not emit events, but still occupy a stream-part index."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    assert manager.handle_tool_call_delta(vendor_part_id='tool', args='{"value":') is None

    first_start_event = next(manager.handle_text_delta(vendor_part_id='first', content='hello '))
    second_start_event = next(manager.handle_text_delta(vendor_part_id='second', content='goodbye '))
    first_delta_event = next(manager.handle_text_delta(vendor_part_id='first', content='world'))
    second_delta_event = next(manager.handle_text_delta(vendor_part_id='second', content='everyone'))
    assert isinstance(first_start_event, PartStartEvent)
    assert isinstance(second_start_event, PartStartEvent)
    assert isinstance(first_delta_event, PartDeltaEvent)
    assert isinstance(second_delta_event, PartDeltaEvent)

    replay_manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    replay_manager.apply_event(first_start_event)
    replay_manager.apply_event(second_start_event)
    replay_manager.apply_event(first_delta_event)
    replay_manager.apply_event(second_delta_event)

    assert replay_manager.get_parts() == snapshot(
        [TextPart(content='hello world'), TextPart(content='goodbye everyone')]
    )


def test_tool_call_args_delta_with_unmapped_vendor_id_attaches_by_tool_call_id():
    """Args deltas that arrive on a different vendor index must not be dropped.

    Chat Completions providers normally keep one `index` per tool call, but a delta can carry
    args for a call that was introduced under a different index (or by a second choice entry).
    The manager has no part for that index, so without a `tool_call_id` fallback the delta becomes
    an orphan `ToolCallPartDelta` that `get_parts()` excludes, and the call silently keeps `{}`.
    No recorded stream re-indexes a call mid-stream (the shape is hardening, see #14620), so this
    pins the manager's fallback directly rather than through a cassette.
    """
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())

    event = manager.handle_tool_call_delta(vendor_part_id=0, tool_name='get_weather', args=None, tool_call_id='call_1')
    assert isinstance(event, PartStartEvent)
    assert event.part == ToolCallPart(tool_name='get_weather', tool_call_id='call_1')
    event = manager.handle_tool_call_delta(vendor_part_id=1, tool_name='get_time', args=None, tool_call_id='call_2')
    assert isinstance(event, PartStartEvent)

    events = [
        manager.handle_tool_call_delta(vendor_part_id=7, args=args, tool_call_id='call_1')
        for args in ('{"city":', '"Paris"}')
    ]

    # Both deltas land on `call_1` (part 0), not on the latest call, and the events point at that part.
    assert events == snapshot(
        [
            PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta='{"city":', tool_call_id='call_1')),
            PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta='"Paris"}', tool_call_id='call_1')),
        ]
    )
    # A delta for the later call skips past `call_1` to its own part.
    assert manager.handle_tool_call_delta(vendor_part_id=8, args='{}', tool_call_id='call_2') == snapshot(
        PartDeltaEvent(index=1, delta=ToolCallPartDelta(args_delta='{}', tool_call_id='call_2'))
    )
    # A delta that names a tool starts a new call even when its ID is known: it never falls back onto `call_1`.
    event = manager.handle_tool_call_delta(
        vendor_part_id=9, tool_name='get_time', args='{"x":1}', tool_call_id='call_1'
    )
    assert event == snapshot(
        PartStartEvent(index=2, part=ToolCallPart(tool_name='get_time', args='{"x":1}', tool_call_id='call_1'))
    )
    assert manager.get_parts() == [
        ToolCallPart(tool_name='get_weather', args='{"city":"Paris"}', tool_call_id='call_1'),
        ToolCallPart(tool_name='get_time', args='{}', tool_call_id='call_2'),
        ToolCallPart(tool_name='get_time', args='{"x":1}', tool_call_id='call_1'),
    ]


def test_tool_call_args_delta_does_not_attach_to_a_replaced_call():
    """A fallback delta whose call was since replaced at the same vendor index starts its own part.

    Like the test above, no recorded stream re-indexes a call mid-stream, so this pins the fallback directly.
    """
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_part(vendor_part_id=0, tool_name='get_weather', args=None, tool_call_id='call_1')
    manager.handle_tool_call_part(vendor_part_id=0, tool_name='get_time', args=None, tool_call_id='call_2')

    assert manager.handle_tool_call_delta(vendor_part_id=7, args='{}', tool_call_id='call_1') is None
    assert manager.get_parts() == [ToolCallPart(tool_name='get_time', tool_call_id='call_2')]
    # The new (still nameless) part now owns `call_1`, so a later delta for it on yet another index lands there.
    assert manager.handle_tool_call_delta(vendor_part_id=8, args='{}', tool_call_id='call_1') is None
    assert manager.get_part_by_vendor_id(7) == ToolCallPartDelta(args_delta='{}{}', tool_call_id='call_1')


def test_tool_call_args_delta_does_not_attach_by_a_call_id_a_delta_changed():
    """After a delta changes a call's `tool_call_id`, the old ID no longer finds that call.

    Not VCR-backed for the same reason as the tests above: no recorded stream re-indexes a call mid-stream.
    """
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(vendor_part_id=0, tool_name='get_weather', args=None, tool_call_id='call_1')
    manager.handle_tool_call_delta(vendor_part_id=0, args='{"city":"Paris"}', tool_call_id='call_2')

    # A delta for the old ID on an unmapped index starts its own part rather than appending to `call_2`.
    assert manager.handle_tool_call_delta(vendor_part_id=7, args='{"x":', tool_call_id='call_1') is None
    assert manager.get_parts() == [
        ToolCallPart(tool_name='get_weather', args='{"city":"Paris"}', tool_call_id='call_2')
    ]
    # The new ID still finds it.
    assert manager.handle_tool_call_delta(vendor_part_id=8, args='', tool_call_id='call_2') is not None


def test_tool_call_fallback_alias_is_dropped_when_its_part_is_replaced():
    """An index the fallback aliased to a call stops resolving once that call's part is replaced by another call.

    Not VCR-backed for the same reason as the tests above: no recorded stream re-indexes a call mid-stream.
    """
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_part(vendor_part_id=0, tool_name='get_weather', args=None, tool_call_id='call_1')
    # Index 7 is aliased to `call_1` by the fallback.
    assert manager.handle_tool_call_delta(vendor_part_id=7, args='{"city":', tool_call_id='call_1') is not None
    manager.handle_tool_call_part(vendor_part_id=0, tool_name='get_time', args='{}', tool_call_id='call_2')

    # A later chunk on index 7 doesn't land on `call_2`, which now holds the aliased part's slot.
    assert manager.handle_tool_call_delta(vendor_part_id=7, args='"Paris"}') is None
    assert manager.get_parts() == [ToolCallPart(tool_name='get_time', args='{}', tool_call_id='call_2')]


def test_tool_call_fallback_alias_is_not_followed_for_another_call():
    """A call that starts, or a chunk that names another call, on an aliased index isn't merged into the aliased call.

    A call can be `'private'` to a UI while the aliased one isn't, so merging would stream its arguments under the
    other call's visibility. Not VCR-backed, as above.
    """
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(vendor_part_id=0, tool_name='get_weather', args=None, tool_call_id='call_1')
    assert manager.handle_tool_call_delta(vendor_part_id=7, args='{}', tool_call_id='call_1') is not None

    event = manager.handle_tool_call_delta(vendor_part_id=7, tool_name='get_time', args='{}', tool_call_id='call_2')
    assert event == snapshot(
        PartStartEvent(index=1, part=ToolCallPart(tool_name='get_time', args='{}', tool_call_id='call_2'))
    )
    assert manager.handle_tool_call_delta(vendor_part_id=8, args='{}', tool_call_id='call_1') is not None
    assert manager.handle_tool_call_delta(vendor_part_id=8, args='{"x":1}', tool_call_id='call_3') is None
    assert manager.get_parts() == [
        ToolCallPart(tool_name='get_weather', args='{}{}', tool_call_id='call_1'),
        ToolCallPart(tool_name='get_time', args='{}', tool_call_id='call_2'),
    ]


def test_tool_call_fallback_skips_an_id_two_calls_share():
    """A `tool_call_id` two parts carry doesn't resolve by the fallback, since it can't say which call a chunk is for.

    Not VCR-backed, as above.
    """
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(vendor_part_id=0, tool_name='get_weather', args=None, tool_call_id='call_1')
    manager.handle_tool_call_delta(vendor_part_id=1, tool_name='get_secret', args=None, tool_call_id='call_1')

    assert manager.handle_tool_call_delta(vendor_part_id=7, args='{"key":"x"}', tool_call_id='call_1') is None
    assert manager.get_parts() == [
        ToolCallPart(tool_name='get_weather', tool_call_id='call_1'),
        ToolCallPart(tool_name='get_secret', tool_call_id='call_1'),
    ]


def test_tool_call_fallback_alias_is_dropped_once_its_id_is_shared():
    """An alias made while an ID was unique stops resolving once a second call carries that ID.

    Not VCR-backed, as above.
    """
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_tool_call_delta(vendor_part_id=0, tool_name='get_weather', args=None, tool_call_id='call_1')
    assert manager.handle_tool_call_delta(vendor_part_id=7, args='{}', tool_call_id='call_1') is not None
    manager.handle_tool_call_delta(vendor_part_id=1, tool_name='get_secret', args=None, tool_call_id='call_1')

    # A nameless chunk on the alias no longer lands on the first call.
    assert manager.handle_tool_call_delta(vendor_part_id=7, args='{"key":"x"}') is None
    assert manager.get_parts() == [
        ToolCallPart(tool_name='get_weather', args='{}', tool_call_id='call_1'),
        ToolCallPart(tool_name='get_secret', tool_call_id='call_1'),
    ]


async def test_stream_end_releases_held_back_text():
    """A `StreamedResponse` flushes the parts manager, so a provider's iterator needn't."""

    class HoldingStream(StreamedResponse):
        async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
            for event in self._parts_manager.handle_text_delta(
                vendor_part_id='content', content=' <thi', thinking_tags=THINK_TAGS
            ):
                yield event

        @property
        def model_name(self) -> str:
            return 'test'

        @property
        def provider_name(self) -> str | None:
            return 'test'

        @property
        def provider_url(self) -> str | None:
            return None

        @property
        def timestamp(self) -> datetime:
            return datetime(2022, 1, 1)

    stream = HoldingStream(model_request_parameters=ModelRequestParameters())
    events = [event async for event in stream]
    assert [e for e in events if isinstance(e, PartStartEvent)] == [PartStartEvent(index=0, part=TextPart(' '))]
    assert stream.get().parts == [TextPart(' <thi')]
