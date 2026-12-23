"""Validate OpenCode review completion and output before publication."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).parent))

from douwebot_opencode_result import main, rejection_reason, review_result

_RESULT = '{"verdict":"APPROVE","comments":[],"discussion":""}'
_STOP: dict[str, object] = {'type': 'step_finish', 'part': {'messageID': 'msg_final', 'reason': 'stop'}}


def _write_events(tmp_path: Path, events: list[dict[str, object]]) -> Path:
    """Write an OpenCode event stream the way `opencode run --format json` does: one event per LF-ended line."""
    stream = tmp_path / 'review.ndjson'
    stream.write_text(''.join(json.dumps(event, ensure_ascii=False) + '\n' for event in events), encoding='utf-8')
    return stream


def _final_text(text: str) -> dict[str, object]:
    return {'type': 'text', 'part': {'messageID': 'msg_final', 'text': text}}


def _stream(tmp_path: Path, text: str) -> Path:
    """A normally completed stream whose final assistant text is `text`."""
    return _write_events(tmp_path, [_final_text(text), _STOP])


def test_completed_review_result(tmp_path: Path) -> None:
    """Accept the final JSON only when the stream stopped normally."""
    stream = _write_events(tmp_path, [_final_text('intermediate analysis'), _final_text(_RESULT), _STOP])
    assert review_result(stream).verdict == 'APPROVE'


def test_line_separator_in_model_text_stays_in_its_event(tmp_path: Path) -> None:
    """OpenCode's `JSON.stringify` leaves U+2028 raw, and only LF ends an event."""
    discussion = 'First point.\u2028Second point.'
    result = json.dumps({'verdict': 'APPROVE', 'comments': [], 'discussion': discussion}, ensure_ascii=False)
    assert review_result(_stream(tmp_path, result)).discussion == discussion


@pytest.mark.parametrize(
    'text',
    [
        f'```json\n{_RESULT}\n```',
        f'```\n{_RESULT}\n```',
        f'\n  ```json\n{json.dumps(json.loads(_RESULT), indent=2)}\n```\n',
        '```json\n{"verdict":"APPROVE","comments":[],"discussion":"Use:\\n```py\\nx = 1\\n```"}\n```',
        f'Here is the review:\n```json\n{_RESULT}\n```',
    ],
)
def test_code_fence_that_ends_the_answer_is_unwrapped(tmp_path: Path, text: str) -> None:
    """Accept a final JSON object in the Markdown code fence that ends the answer."""
    assert review_result(_stream(tmp_path, text)).verdict == 'APPROVE'


@pytest.mark.parametrize(
    'text',
    [
        f'```json\n{_RESULT}\n```\nLet me know if you need more.',
        f'{_RESULT}\nLet me know if you need more.',
        f'```json\n```json\n{_RESULT}\n```\n```',
        f'```json {_RESULT} ```',
    ],
)
def test_fence_with_other_text_still_fails(tmp_path: Path, text: str) -> None:
    """Text after the fence or the object, and nested fences, stay invalid."""
    with pytest.raises(ValidationError):
        review_result(_stream(tmp_path, text))


# glm-5.3-flash answers with prose, then a bare JSON object in `json.dumps`'s default separators.
_PROSE = "I've completed a thorough review of the changed files."
_FINDINGS = json.dumps(
    {
        'verdict': 'REQUEST_CHANGES',
        'comments': [{'path': 'a.py', 'line': 1, 'side': 'RIGHT', 'body': 'Handle the empty case.'}],
        'discussion': '',
    }
)
# Braces and escaped quotes inside JSON strings, and a string that ends with an escaped backslash.
_STRINGS_WITH_BRACES = json.dumps(
    {
        'verdict': 'REQUEST_CHANGES',
        'comments': [{'path': 'a.py', 'line': 1, 'side': 'RIGHT', 'body': 'Write `f"{x}"`, not `"}"`.'}],
        'discussion': 'Ends with a backslash: \\',
    }
)


@pytest.mark.parametrize(
    'text',
    [
        pytest.param(f'{_PROSE}\n\n{_FINDINGS}', id='paragraph-before'),
        pytest.param(f'{_PROSE} {_FINDINGS}', id='same-line'),
        pytest.param(f'```json\n{_FINDINGS}', id='unterminated-fence'),
        pytest.param(
            f'The workflow reads `${{{{ github.sha }}}}`, not `{{}}`.\n\n{_FINDINGS}', id='prose-holding-braces'
        ),
        pytest.param(f'Checked `{{`.\n\n{_STRINGS_WITH_BRACES}', id='braces-and-escapes-in-strings'),
    ],
)
def test_prose_before_bare_json_is_dropped(tmp_path: Path, text: str) -> None:
    """Accept the JSON object that ends the answer, bare or fenced, after prose, even prose that holds a `{`."""
    result = review_result(_stream(tmp_path, text))
    assert result.verdict == 'REQUEST_CHANGES'


@pytest.mark.parametrize(
    'text',
    [
        pytest.param('```\n' * 250_000 + 'x', id='fences'),
        pytest.param('"' * 1_000_000 + '}', id='quotes'),
        pytest.param('{' * 500_000 + '}' * 500_000, id='braces'),
    ],
)
def test_adversarial_answer_is_rejected_in_linear_time(tmp_path: Path, text: str) -> None:
    """A model-controlled answer of a million fence, quote or brace characters cannot stall validation."""
    with pytest.raises(ValidationError):
        review_result(_stream(tmp_path, text))


@pytest.mark.parametrize(
    'events',
    [
        [],
        [_final_text(_RESULT)],
        [{'type': 'error'}, _STOP],
        [{'type': 'text', 'part': {'messageID': 'msg_old', 'text': _RESULT}}, _STOP],
        [{'type': 'step_finish', 'part': {'messageID': 'msg_final', 'reason': 'error'}}],
        [_final_text('not json'), _STOP],
        [_final_text('{"verdict":"APPROVE"}'), _STOP],
    ],
)
def test_incomplete_or_invalid_review_fails(tmp_path: Path, events: list[dict[str, object]]) -> None:
    """Never pass a partial stream, error, or invalid review to the publisher."""
    with pytest.raises((ValueError, ValidationError)):
        review_result(_write_events(tmp_path, events))


def test_rejected_review_exits_with_its_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The job log says why the answer was rejected without repeating it, and no result reaches the publisher."""
    output = tmp_path / 'result' / 'result.json'
    monkeypatch.setattr(
        sys, 'argv', ['douwebot_opencode_result.py', str(_stream(tmp_path, 'Private finding.')), str(output)]
    )
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == (
        'OpenCode returned an invalid review: validation failed: json_invalid (expected value at line 1 column 1)'
    )
    assert not output.exists()


def test_valid_review_is_written_to_the_result_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The result goes to a file the workflow uploads as an artifact, not to a job output GitHub may drop."""
    output = tmp_path / 'result' / 'result.json'
    monkeypatch.setattr(sys, 'argv', ['douwebot_opencode_result.py', str(_stream(tmp_path, _RESULT)), str(output)])
    main()
    assert output.read_text(encoding='utf-8') == _RESULT


@pytest.mark.parametrize(
    ('parsed', 'reason'),
    [
        pytest.param(
            'EOF while parsing a string at line 3 column 12',
            'validation failed: json_invalid (EOF while parsing a string at line 3 column 12)',
            id='position',
        ),
        pytest.param('unexpected "Private finding" at line 1 column 1', 'validation failed: json_invalid', id='quoted'),
        pytest.param('Private finding', 'validation failed: json_invalid', id='no-position'),
    ],
)
def test_json_parser_message_names_only_a_position(parsed: str, reason: str) -> None:
    """The parser's message reaches the job log only when it is shaped like fixed text and a position."""
    error = ValidationError.from_exception_data(
        'ReviewResult', [{'type': 'json_invalid', 'loc': (), 'input': 'Private finding', 'ctx': {'error': parsed}}]
    )
    assert rejection_reason(error) == reason


def test_legacy_workflow_still_gets_a_job_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A PR whose `bots.yml` predates the artifact passes no result path and reads the job output."""
    output = tmp_path / 'github-output'
    output.touch()
    monkeypatch.setenv('GITHUB_OUTPUT', str(output))
    monkeypatch.setattr(sys, 'argv', ['douwebot_opencode_result.py', str(_stream(tmp_path, _RESULT))])
    main()
    assert output.read_text(encoding='utf-8') == f'result={_RESULT}\n'
