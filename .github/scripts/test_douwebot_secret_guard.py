"""A douwebot review result holding a guarded secret's value is never published."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from douwebot_secret_guard import leaked_secrets, main

_SECRET = 'sk-test-0123456789'
_RESULT = '{"verdict":"APPROVE","comments":[],"discussion":"Looks good."}'


@pytest.fixture(autouse=True)
def no_guarded_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start each test without `GUARD_` variables from the runner's environment."""
    for name in list(os.environ):
        if name.startswith('GUARD_'):
            monkeypatch.delenv(name)


def _result_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / 'result.json'
    path.write_text(text, encoding='utf-8')
    return path


def test_names_every_leaked_secret_in_order() -> None:
    env = {'GUARD_B_TOKEN': _SECRET, 'GUARD_A_TOKEN': 'another-secret-value', 'GUARD_UNUSED': 'not-in-the-text'}
    assert leaked_secrets(f'{_SECRET} and another-secret-value', env) == ['A_TOKEN', 'B_TOKEN']


def test_ignores_unguarded_empty_and_short_values() -> None:
    env = {'OTHER_TOKEN': _SECRET, 'GUARD_EMPTY': '', 'GUARD_SHORT': 'abcdefg', 'GUARD_EIGHT': 'abcdefgh'}
    assert leaked_secrets(f'{_SECRET} abcdefg abcdefgh', env) == ['EIGHT']


def test_clean_result_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('GUARD_CLAUDE_CODE_OAUTH_TOKEN', _SECRET)
    monkeypatch.setattr(sys, 'argv', ['douwebot_secret_guard.py', str(_result_file(tmp_path, _RESULT))])
    main()


def test_empty_result_passes_the_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty result holds no secret; the publisher reports it as empty."""
    monkeypatch.setenv('GUARD_CLAUDE_CODE_OAUTH_TOKEN', _SECRET)
    monkeypatch.setattr(sys, 'argv', ['douwebot_secret_guard.py', str(_result_file(tmp_path, ''))])
    main()


def test_leaked_secret_is_refused_without_its_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('GUARD_OPENCODE_API_KEY', _SECRET)
    monkeypatch.setenv('GUARD_LOGFIRE_TOKEN', 'logfire-token-value')
    result = _result_file(tmp_path, _RESULT.replace('Looks good.', f'Found {_SECRET} and logfire-token-value'))
    monkeypatch.setattr(sys, 'argv', ['douwebot_secret_guard.py', str(result)])
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == (
        '::error::The review result contains the value of LOGFIRE_TOKEN and OPENCODE_API_KEY; not publishing it.'
    )
    captured = capsys.readouterr()
    assert _SECRET not in captured.out + captured.err
    assert 'logfire-token-value' not in captured.out + captured.err


def test_missing_result_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / 'missing.json'
    monkeypatch.setattr(sys, 'argv', ['douwebot_secret_guard.py', str(missing)])
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == (
        f'::error::Cannot read the review result at {missing} to check it for secrets: FileNotFoundError.'
    )


def test_undecodable_result_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = tmp_path / 'result.json'
    result.write_bytes(b'\xff\xfe\xfa')
    monkeypatch.setattr(sys, 'argv', ['douwebot_secret_guard.py', str(result)])
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == (
        f'::error::Cannot read the review result at {result} to check it for secrets: UnicodeDecodeError.'
    )


@pytest.mark.parametrize('argv', [['douwebot_secret_guard.py'], ['douwebot_secret_guard.py', 'a', 'b']])
def test_wrong_arguments_fail_closed(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == '::error::Usage: douwebot_secret_guard.py <result-file>'


def test_finds_a_value_the_json_escapes() -> None:
    secret = 'pa"ss\\word-12345'
    escaped = json.dumps({'discussion': f'leaked {secret} here'})
    assert secret not in escaped
    assert leaked_secrets(escaped, {'GUARD_TOKEN': secret}) == ['TOKEN']


def test_finds_a_value_spelled_with_unicode_escapes() -> None:
    spelled = ''.join(f'\\u{ord(c):04x}' for c in _SECRET)
    text = '{"verdict":"APPROVE","comments":[],"discussion":"' + spelled + '"}'
    assert _SECRET not in text
    assert leaked_secrets(text, {'GUARD_TOKEN': _SECRET}) == ['TOKEN']


def test_checks_text_that_is_not_json_raw() -> None:
    assert leaked_secrets(f'not json {_SECRET}', {'GUARD_TOKEN': _SECRET}) == ['TOKEN']
    assert leaked_secrets('not json', {'GUARD_TOKEN': _SECRET}) == []
