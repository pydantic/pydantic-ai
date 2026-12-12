"""The diagnostic names, and only names, each review-job secret whose masked forms occur in a review result."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from urllib.parse import quote

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from douwebot_result_diagnostic import GUARDED_VARIABLES, leaked_names, main

# Made-up values; the tests never print one.
SECRETS = {
    'GITHUB_TOKEN': 'ghs_' + 'Ab3' * 12,
    'CLAUDE_CODE_OAUTH_TOKEN': 'sk-ant-oat01-' + 'Zq9_' * 10,
    'LOGFIRE_TOKEN': 'pylf_v1_us_' + 'Kd7' * 10,
}


def _b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


def _result(*text: str) -> str:
    return json.dumps({'verdict': 'REQUEST_CHANGES', 'comments': [], 'discussion': ' '.join(text)})


@pytest.mark.parametrize('name', GUARDED_VARIABLES)
def test_whole_value_names_its_secret(name: str) -> None:
    assert leaked_names(_result('see', SECRETS[name], 'here'), SECRETS) == [name]


@pytest.mark.parametrize('prefix_length', range(6))
@pytest.mark.parametrize('name', GUARDED_VARIABLES)
def test_base64_at_every_offset_names_its_secret(name: str, prefix_length: int) -> None:
    credential = _b64('u' * prefix_length + SECRETS[name])
    assert leaked_names(_result('Basic', credential), SECRETS) == [name]


@pytest.mark.parametrize('name', GUARDED_VARIABLES)
@pytest.mark.parametrize('shape', ['{secret}\n', 'user:{secret}:extra', '{secret}\r\n'])
def test_base64_of_a_value_followed_by_other_bytes_is_named(name: str, shape: str) -> None:
    credential = _b64(shape.format(secret=SECRETS[name]))
    assert leaked_names(_result('Basic', credential), SECRETS) == [name]


def test_github_token_in_an_extraheader_is_named() -> None:
    header = _b64(f'x-access-token:{SECRETS["GITHUB_TOKEN"]}')
    assert leaked_names(_result('AUTHORIZATION: basic', header), SECRETS) == ['GITHUB_TOKEN']


def test_any_line_of_a_multi_line_secret_is_named() -> None:
    secrets = {'LOGFIRE_TOKEN': 'first-line\n  second-line-value  \n'}
    assert leaked_names(_result('quoted second-line-value'), secrets) == ['LOGFIRE_TOKEN']


def test_uri_and_json_encodings_are_named() -> None:
    secrets = {'LOGFIRE_TOKEN': 'a b/c"d\\e'}
    assert leaked_names(_result(quote(secrets['LOGFIRE_TOKEN'], safe='-_.~')), secrets) == ['LOGFIRE_TOKEN']
    assert leaked_names(json.dumps({'discussion': secrets['LOGFIRE_TOKEN']}), secrets) == ['LOGFIRE_TOKEN']


def test_a_json_escape_cannot_hide_a_value() -> None:
    value = SECRETS['LOGFIRE_TOKEN']
    escaped = ''.join(f'\\u{ord(char):04x}' for char in value)
    raw = '{"verdict": "INCOMPLETE", "comments": [], "discussion": "' + escaped + '"}'
    assert leaked_names(raw, SECRETS) == ['LOGFIRE_TOKEN']


def test_a_result_that_is_not_json_is_still_checked() -> None:
    assert leaked_names('not json ' + SECRETS['GITHUB_TOKEN'], SECRETS) == ['GITHUB_TOKEN']


def test_text_that_only_looks_like_a_secret_passes() -> None:
    fixture = _result('Bearer sk-SECRET', "Illegal header value b'Bearer malformedVALUE9f3a2b'", 'ghs_' + 'x' * 36)
    assert leaked_names(fixture, SECRETS) == []


def test_unset_secrets_match_nothing() -> None:
    assert leaked_names(_result('x-access-token:'), {name: '' for name in GUARDED_VARIABLES}) == []


def _environment(monkeypatch: pytest.MonkeyPatch, result: str) -> None:
    for name, secret in SECRETS.items():
        monkeypatch.setenv(name, secret)
    monkeypatch.setenv('REVIEW_RESULT', result)


def test_a_match_is_reported_by_name_only(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _environment(monkeypatch, _result(SECRETS['CLAUDE_CODE_OAUTH_TOKEN']))
    main()
    output = capsys.readouterr()
    assert 'CLAUDE_CODE_OAUTH_TOKEN' in output.out
    assert leaked_names(output.out + output.err, SECRETS) == []


def test_no_match_is_reported(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _environment(monkeypatch, _result('No blocking findings.'))
    main()
    assert 'holds no value of the secrets' in capsys.readouterr().out
