"""Unit tests for deterministic `## Requirements` carryover on incremental summary updates."""

from pydantic_ai.messages import CompactionPart, ModelRequest, UserPromptPart
from pydantic_ai_harness.compaction._summarizing_compaction import _preserve_requirements


def test_appends_missing_requirements_bullet_verbatim() -> None:
    previous = (
        '## Intent\nShip feature X.\n\n'
        '## Requirements\n'
        '- Always check CI every 10 minutes.\n'
        '- Never use a long timer.\n\n'
        '## Current state\nIn progress.\n'
    )
    updated = (
        '## Intent\nShip feature X.\n\n'
        '## Requirements\n'
        '- Always check CI every 10 minutes.\n\n'
        '## Current state\nAlmost done.\n'
    )
    result = _preserve_requirements(previous, updated, [])
    assert '- Always check CI every 10 minutes.' in result
    assert '- Never use a long timer.' in result
    assert result.index('## Requirements') < result.index('- Never use a long timer.') < result.index('## Current state')


def test_recreates_requirements_section_when_dropped() -> None:
    previous = '## Requirements\n- Keep standing rules verbatim.\n'
    updated = '## Current state\nUpdated state only.\n'
    result = _preserve_requirements(previous, updated, [])
    assert '## Requirements\n- Keep standing rules verbatim.' in result


def test_does_not_duplicate_existing_bullet_with_different_marker_or_case() -> None:
    previous = '## Requirements\n- Never end a turn idle.\n'
    updated = '## Requirements\n* never end a turn idle.\n'
    result = _preserve_requirements(previous, updated, [])
    assert result == updated


def test_skips_bullet_mentioned_in_later_user_message() -> None:
    previous = '## Requirements\n- Never use a long timer.\n'
    updated = '## Current state\nDone.\n'
    messages = [
        ModelRequest(parts=[CompactionPart(content=previous)]),
        ModelRequest(parts=[UserPromptPart(content='Update: never use a long timer. is no longer needed.')]),
    ]
    result = _preserve_requirements(previous, updated, messages)
    assert result == updated


def test_returns_new_summary_unchanged_without_previous_requirements() -> None:
    previous = '## Intent\nDo work.\n'
    updated = '## Current state\nDone.\n'
    assert _preserve_requirements(previous, updated, []) == updated
