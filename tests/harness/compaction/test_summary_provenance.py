"""Pin the summary provenance used by Pax's conservative rewind boundary check."""

from collections.abc import Mapping
from datetime import UTC, datetime

import pytest
from inline_snapshot import snapshot

from pydantic_ai.messages import CompactionPart, ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.compaction import SummarizingCompaction, compact_now
from pydantic_ai_harness.compaction._summary import SUMMARY_METADATA_KEY, SUMMARY_TIME_METADATA_KEY, summary_time


class TestSummarizingCompaction:
    async def test_summary_is_unowned_context_newer_than_preserved_prompts(self) -> None:
        first_prompt = UserPromptPart('first prompt')
        later_prompt = UserPromptPart('later instructions')
        messages: list[ModelMessage] = [
            ModelRequest(parts=[first_prompt], run_id='first'),
            ModelResponse(parts=[TextPart('first answer')], run_id='first'),
            ModelRequest(parts=[later_prompt], run_id='later'),
            ModelResponse(parts=[TextPart('last answer')], run_id='later'),
        ]
        result = await compact_now(
            SummarizingCompaction(keep_tokens=0),
            messages,
            model=TestModel(custom_output_text='summary of both prompts'),
        )

        # Only the standing system prompt goes ahead of a summary: it summarizes both prompts and the first answer.
        # Compacting between turns keeps the last response, as the run that continues the history would.
        summary, kept = result
        assert isinstance(kept, ModelResponse) and kept.parts == [TextPart('last answer')]
        assert isinstance(summary, ModelRequest) and summary.run_id is None
        assert summary.timestamp is not None
        assert summary.parts == [
            CompactionPart(
                content='summary of both prompts',
                metadata={
                    SUMMARY_METADATA_KEY: True,
                    SUMMARY_TIME_METADATA_KEY: summary.timestamp.isoformat(),
                    '__pydantic_ai__': snapshot(
                        {
                            'pydantic-ai-harness.compaction.summary.replay.v1': {
                                'given': [
                                    '7a8086b94895981714b761f6ac20e67a',
                                    'da402a45071babc228a202cead757d26',
                                    '110461d146501919816c34119088e8b4',
                                    '3eacbe4085258fc5a045bf24abb9f8ec',
                                ],
                                'size': 4,
                                'left': [
                                    {'kind': 'summary'},
                                    {'kind': 'given', 'index': 3, 'digest': '3eacbe4085258fc5a045bf24abb9f8ec'},
                                ],
                            }
                        }
                    ),
                },
            )
        ]
        assert summary.timestamp > max(first_prompt.timestamp, later_prompt.timestamp)


WRITTEN = datetime(2026, 10, 21, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ('part', 'expected'),
    [
        pytest.param(
            CompactionPart(
                content='S', metadata={SUMMARY_METADATA_KEY: True, SUMMARY_TIME_METADATA_KEY: WRITTEN.isoformat()}
            ),
            WRITTEN,
            id='summary',
        ),
        pytest.param(CompactionPart(content='S', metadata={SUMMARY_METADATA_KEY: True}), None, id='saved-before-times'),
        pytest.param(
            CompactionPart(content='S', metadata={SUMMARY_METADATA_KEY: True, SUMMARY_TIME_METADATA_KEY: 'soon'}),
            None,
            id='unreadable',
        ),
        pytest.param(
            CompactionPart(content='S', metadata={SUMMARY_TIME_METADATA_KEY: WRITTEN.isoformat()}),
            None,
            id='not-a-summary',
        ),
    ],
)
def test_summary_time_reads_only_a_summarys_own_time(part: CompactionPart, expected: datetime | None) -> None:
    assert summary_time(part) == expected


class _RecordedBeforeTheTimeWasKept(SummarizingCompaction[None]):
    """Stands in for a durable replay of a summary an earlier version recorded as a bare `str`."""

    async def _summarize(
        self,
        messages: list[ModelMessage],
        ctx: RunContext[None],
        *,
        previous_summary: str | None = None,
        inherited_settings: Mapping[str, object] | None = None,
        focus: str | None = None,
    ) -> str:
        return 'recorded summary'


async def test_a_summary_recorded_without_its_time_still_replays() -> None:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('first prompt')]),
        ModelResponse(parts=[TextPart('first answer')]),
        ModelRequest(parts=[UserPromptPart('later prompt')]),
        ModelResponse(parts=[TextPart('later answer')]),
    ]
    result = await compact_now(
        _RecordedBeforeTheTimeWasKept(keep_messages=1),
        messages,
        model=TestModel(),
    )

    summary = result[0]
    assert isinstance(summary, ModelRequest)
    assert summary.parts == [
        CompactionPart(
            content='recorded summary',
            metadata={
                SUMMARY_METADATA_KEY: True,
                '__pydantic_ai__': snapshot(
                    {
                        'pydantic-ai-harness.compaction.summary.replay.v1': {
                            'given': [
                                '7a8086b94895981714b761f6ac20e67a',
                                'da402a45071babc228a202cead757d26',
                                '14f925a7452abaf7d624bd48a74d6708',
                                '077ff115195f8d81e8cf8d60f37b5282',
                            ],
                            'size': 4,
                            'left': [
                                {'kind': 'summary'},
                                {'kind': 'given', 'index': 3, 'digest': '077ff115195f8d81e8cf8d60f37b5282'},
                            ],
                        }
                    }
                ),
            },
        )
    ]
