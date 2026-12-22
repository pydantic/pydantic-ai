"""Verify the threat detector runs on `PR_REVIEW_MODEL_CHAIN` and records verdicts `threat-detect conclude` accepts."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import TextIO

import pytest
from pydantic import TypeAdapter

sys.path.insert(0, str(Path(__file__).parent))

import douwebot_opencode_run
import gh_aw_opencode_detect
from douwebot_opencode_run import MISTRAL, OPENCODE_GO, Usage
from test_douwebot_opencode_run import vibe_export

CLEAN: dict[str, object] = {'prompt_injection': False, 'secret_leak': False, 'malicious_patch': False, 'reasons': []}


@pytest.fixture
def detection_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stage gh-aw's detection inputs, a rendered prompt, and a stale verdict from an earlier run."""
    directory = tmp_path / 'threat-detection'
    (directory / 'aw-prompts').mkdir(parents=True)
    (directory / 'agent_output.json').write_text('{"items":[]}')
    (directory / 'detection.log').touch()
    (directory / 'detection_result.json').write_text(json.dumps(CLEAN))
    (directory / 'detection_result_full.json').write_text(json.dumps(CLEAN))
    prompt = tmp_path / 'prompt.txt'
    prompt.write_text('# Threat Detection Analysis\nOutput format: THREAT_DETECTION_RESULT:{...}')
    runner_temp = tmp_path / 'runner-temp'
    runner_temp.mkdir()
    (tmp_path / 'github-output').touch()
    monkeypatch.setattr(gh_aw_opencode_detect, 'DETECTION_DIR', directory)
    monkeypatch.setenv('GH_AW_PROMPT', str(prompt))
    monkeypatch.setenv('RUNNER_TEMP', str(runner_temp))
    monkeypatch.setenv('OPENCODE_API_KEY', 'fake-key')
    # Detection stays on Go unless a test configures a Refuseless key or `PR_REVIEW_MODEL_CHAIN`.
    monkeypatch.delenv('REFUSELESS_API_KEY', raising=False)
    monkeypatch.delenv('MISTRAL_API_KEY', raising=False)
    monkeypatch.delenv('PR_REVIEW_MODEL_CHAIN', raising=False)
    monkeypatch.setenv('GITHUB_RUN_NUMBER', '3188')
    monkeypatch.setenv('GH_AW_HARNESS_MAX_RETRIES', '3')
    monkeypatch.setenv('GH_TOKEN', 'fake-github-token')
    monkeypatch.setenv('GITHUB_OUTPUT', str(tmp_path / 'github-output'))
    monkeypatch.delenv('LOGFIRE_TOKEN', raising=False)
    return directory


def answer(
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    *,
    incomplete_runs: int = 0,
    refused_runs: int = 0,
    clock: list[float] | None = None,
) -> list[dict[str, object]]:
    """Make OpenCode stop normally with `text` as its final message, recording each launch.

    The first `refused_runs` launches fail as OpenCode Go's usage limit refusing the first request does, each
    advancing `clock` by a minute. The next `incomplete_runs` exit without writing a stream, as an interrupted run
    does.
    """
    invoked: list[dict[str, object]] = []

    def fake_opencode(
        command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float
    ) -> Usage:
        invoked.append({'args': command, 'input': prompt, 'cwd': cwd, 'env': env, 'timeout': seconds})
        if len(invoked) <= refused_runs:
            error = {'type': 'provider.go-limit', 'message': 'OpenCode Go weekly usage limit reached.', 'status': 429}
            log.write(
                json.dumps({'type': 'step_start', 'part': {}})
                + '\n'
                + json.dumps({'type': 'error', 'error': error})
                + '\n'
            )
            if clock is not None:
                clock[0] += 60
            raise subprocess.CalledProcessError(1, command)
        if len(invoked) <= refused_runs + incomplete_runs:
            return Usage()
        tokens = {'input': 120, 'output': 30, 'reasoning': 5, 'cache': {'read': 40, 'write': 0}}
        events = [
            {'type': 'text', 'part': {'messageID': 'msg_final', 'text': text}},
            {'type': 'step_finish', 'part': {'messageID': 'msg_final', 'reason': 'stop', 'tokens': tokens}},
        ]
        log.write('\n'.join(json.dumps(event) for event in events) + '\n')
        return Usage(
            steps=1, tokens=195, tokens_by_kind=Counter({'input': 120, 'output': 30, 'reasoning': 5, 'cache.read': 40})
        )

    monkeypatch.setattr(douwebot_opencode_run, 'run_opencode', fake_opencode)
    return invoked


def status(directory: Path) -> str:
    """Return the last status line the detector appended to `detection.log`."""
    return (directory / 'detection.log').read_text().splitlines()[-1]


def outputs(directory: Path) -> str:
    """Return the step outputs the detector wrote, which name the plan of its last run."""
    return (directory.parent / 'github-output').read_text()


def usage_summary(directory: Path) -> dict[str, int]:
    """Return the aggregated usage summary written for `Report detector usage and outcome`."""
    return json.loads((directory.parent / 'runner-temp' / gh_aw_opencode_detect.USAGE_FILENAME).read_text())


GO_OUTPUTS = 'provider=opencode-go\nplan=OpenCode Go\n'
REFUSELESS_OUTPUTS = 'provider=refuseless\nplan=Refuseless\n'
MISTRAL_OUTPUTS = 'provider=mistral\nplan=Mistral Vibe\n'
GO_THEN_REFUSELESS_CHAIN = json.dumps(
    [
        {'model': 'opencode-go/deepseek-v4.1-flash', 'secret': 'OPENCODE_API_KEY'},
        {'model': 'refuseless/deepseek-v4.1-flash-fast', 'secret': 'REFUSELESS_API_KEY'},
    ]
)


def test_verdict_splits_reasons_into_the_full_result(detection_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The uploaded result carries no model text; `conclude` recovers reasons from the full result."""
    verdict = {**CLEAN, 'secret_leak': True, 'reasons': ['  A token is printed in the comment body.  ']}
    invoked = answer(monkeypatch, 'Analysis done.\nTHREAT_DETECTION_RESULT:' + json.dumps(verdict))

    gh_aw_opencode_detect.main()

    assert json.loads((detection_dir / 'detection_result.json').read_text()) == {**verdict, 'reasons': []}
    assert json.loads((detection_dir / 'detection_result_full.json').read_text()) == {
        **verdict,
        'reasons': ['A token is printed in the comment body.'],
    }
    assert status(detection_dir) == 'THREAT_DETECTION_STATUS: reason=result_recorded exit=0'
    assert outputs(detection_dir) == GO_OUTPUTS
    assert usage_summary(detection_dir) == {
        'attempts': 1,
        'requests': 1,
        'input_tokens': 120,
        'output_tokens': 30,
        'reasoning_tokens': 5,
        'cache_read_tokens': 40,
        'cache_write_tokens': 0,
    }
    [call] = invoked
    assert call['args'] == [
        'opencode',
        'run',
        '--standalone',
        '--model',
        'opencode-go/deepseek-v4.1-flash',
        '--agent',
        'detector',
        '--format',
        'json',
    ]
    assert call['cwd'] == detection_dir
    assert isinstance(call['timeout'], float)
    assert 0 < call['timeout'] <= gh_aw_opencode_detect.DEADLINE_SECONDS
    assert isinstance(call['input'], str)
    assert call['input'].startswith('# Threat Detection Analysis\n')
    assert 'repository workspace are unavailable' in call['input']
    env = TypeAdapter(dict[str, str]).validate_python(call['env'])
    assert env['OPENCODE_API_KEY'] == 'fake-key'
    assert 'GH_TOKEN' not in env


def test_configured_chain_runs_vibe_and_writes_usage_summary(
    detection_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `PR_REVIEW_MODEL_CHAIN` selects a Mistral link, Vibe runs with non-review guidance and reports usage."""
    monkeypatch.setenv('MISTRAL_API_KEY', 'mistral-key')
    monkeypatch.setenv(
        'PR_REVIEW_MODEL_CHAIN',
        json.dumps(
            [
                {'model': MISTRAL.model, 'secret': 'MISTRAL_API_KEY'},
                {'model': OPENCODE_GO.model, 'secret': 'OPENCODE_API_KEY'},
            ]
        ),
    )
    seen_prompts: list[str] = []

    def fake_vibe(
        command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float
    ) -> Usage:
        del command, seconds
        assert cwd == detection_dir
        assert 'You have `read_file` only' in prompt
        seen_prompts.append(prompt)
        vibe_home = Path(env['VIBE_HOME'])
        assert 'review pull requests' not in (vibe_home / 'system-prompt.md').read_text(encoding='utf-8').lower()
        (vibe_home / 'run').mkdir(exist_ok=True)
        (vibe_home / 'run' / 'export.json').write_text(json.dumps(vibe_export(2)))
        entry = {
            'type': 'message',
            'role': 'assistant',
            'generationStatus': 'completed',
            'content': [{'type': 'text', 'text': 'THREAT_DETECTION_RESULT:' + json.dumps(CLEAN)}],
        }
        log.write(json.dumps(entry) + '\n')
        return Usage(
            steps=2, tokens=35, tokens_by_kind=Counter({'input': 10, 'output': 5, 'cache.read': 20}), cli='vibe'
        )

    monkeypatch.setattr(douwebot_opencode_run, 'run_vibe', fake_vibe)

    gh_aw_opencode_detect.main()

    assert len(seen_prompts) == 1
    assert json.loads((detection_dir / 'detection_result.json').read_text()) == CLEAN
    assert status(detection_dir) == 'THREAT_DETECTION_STATUS: reason=result_recorded exit=0'
    assert outputs(detection_dir) == MISTRAL_OUTPUTS
    assert usage_summary(detection_dir) == {
        'attempts': 1,
        'requests': 2,
        'input_tokens': 10,
        'output_tokens': 5,
        'reasoning_tokens': 0,
        'cache_read_tokens': 20,
        'cache_write_tokens': 0,
    }


@pytest.mark.parametrize(
    'text',
    [
        json.dumps(CLEAN),
        'THREAT_DETECTION_RESULT:not json',
        'THREAT_DETECTION_RESULT:' + json.dumps({**CLEAN, 'prompt_injection': 'false'}),
        'THREAT_DETECTION_RESULT:' + json.dumps({**CLEAN, 'confidence': 'high'}),
        'THREAT_DETECTION_RESULT:' + json.dumps({key: value for key, value in CLEAN.items() if key != 'reasons'}),
        'THREAT_DETECTION_RESULT:' + json.dumps({**CLEAN, 'reasons': [' \n']}),
        'THREAT_DETECTION_RESULT:' + json.dumps({**CLEAN, 'reasons': ['x' * 2001]}),
        'THREAT_DETECTION_RESULT:' + json.dumps({**CLEAN, 'reasons': ['reason'] * 21}),
    ],
)
def test_invalid_report_concludes_as_parse_error(
    detection_dir: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """No verdict is written, and the status line maps the missing result to `parse_error`."""
    invoked = answer(monkeypatch, text.replace('"reasons": []', '"reasons": ["::error::injected"]', 1))

    with pytest.raises(SystemExit) as exc_info:
        gh_aw_opencode_detect.main()

    assert len(invoked) == 1
    assert not (detection_dir / 'detection_result.json').exists()
    assert not (detection_dir / 'detection_result_full.json').exists()
    assert status(detection_dir) == 'THREAT_DETECTION_STATUS: reason=invalid_report_exhausted exit=1'
    assert 'injected' not in str(exc_info.value.code)


def test_engine_failure_concludes_as_agent_failure(detection_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An OpenCode failure that outlasts the retries leaves no verdict and reports an engine error."""
    attempts: list[list[str]] = []

    def failed_run(
        command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float
    ) -> Usage:
        del prompt, cwd, env, log, seconds
        attempts.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(douwebot_opencode_run, 'run_opencode', failed_run)

    with pytest.raises(SystemExit):
        gh_aw_opencode_detect.main()

    assert len(attempts) == 4
    assert not (detection_dir / 'detection_result.json').exists()
    assert status(detection_dir) == 'THREAT_DETECTION_STATUS: reason=engine_error exit=2'


def test_retry_recovers_from_an_incomplete_stream(
    detection_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run that stops without a final message is retried, and the job log says why; an invalid verdict is not."""
    invoked = answer(monkeypatch, 'THREAT_DETECTION_RESULT:' + json.dumps(CLEAN), incomplete_runs=1)

    gh_aw_opencode_detect.main()

    assert len(invoked) == 2
    assert 'OpenCode threat detection attempt 1 failed: OpenCode review did not complete' in (
        capsys.readouterr().out.splitlines()
    )
    streams = (detection_dir.parent / 'runner-temp').glob('gh-aw-opencode-detector-*.ndjson')
    assert sorted(stream.name for stream in streams) == [
        'gh-aw-opencode-detector-1.ndjson',
        'gh-aw-opencode-detector-2.ndjson',
    ]
    assert json.loads((detection_dir / 'detection_result.json').read_text()) == CLEAN


def test_default_chain_starts_detection_on_refuseless(detection_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the Refuseless key and no configured chain, detection starts on Refuseless."""
    monkeypatch.setenv('REFUSELESS_API_KEY', 'refuseless-key')
    invoked = answer(monkeypatch, 'THREAT_DETECTION_RESULT:' + json.dumps(CLEAN))

    gh_aw_opencode_detect.main()

    (refuseless,) = invoked
    assert isinstance(refuseless['args'], list)
    assert refuseless['args'][4] == 'refuseless/deepseek-v4.1-flash-fast'
    assert json.loads((detection_dir / 'detection_result.json').read_text()) == CLEAN


def test_go_refusal_runs_detection_on_refuseless(detection_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Detection that Go refused before its first step runs on Refuseless within the same attempt and deadline."""
    monkeypatch.setenv('REFUSELESS_API_KEY', 'refuseless-key')
    monkeypatch.setenv('PR_REVIEW_MODEL_CHAIN', GO_THEN_REFUSELESS_CHAIN)
    clock = [1000.0]
    invoked = answer(monkeypatch, 'THREAT_DETECTION_RESULT:' + json.dumps(CLEAN), refused_runs=1, clock=clock)
    stub = SimpleNamespace(monotonic=lambda: clock[0], time_ns=douwebot_opencode_run.time.time_ns)
    monkeypatch.setattr(gh_aw_opencode_detect, 'time', stub)
    monkeypatch.setattr(douwebot_opencode_run, 'time', stub)

    gh_aw_opencode_detect.main()

    go, refuseless = invoked
    assert isinstance(go['args'], list) and isinstance(refuseless['args'], list)
    assert (go['args'][4], refuseless['args'][4]) == (
        'opencode-go/deepseek-v4.1-flash',
        'refuseless/deepseek-v4.1-flash-fast',
    )
    env = TypeAdapter(dict[str, str]).validate_python(refuseless['env'])
    assert env['REFUSELESS_API_KEY'] == 'refuseless-key'
    assert 'OPENCODE_API_KEY' not in env
    assert isinstance(go['timeout'], float) and isinstance(refuseless['timeout'], float)
    assert refuseless['timeout'] == pytest.approx(go['timeout'] - 60)
    streams = (detection_dir.parent / 'runner-temp').glob('gh-aw-opencode-detector-*.ndjson')
    assert [stream.name for stream in streams] == ['gh-aw-opencode-detector-1.ndjson']
    assert json.loads((detection_dir / 'detection_result.json').read_text()) == CLEAN
    assert status(detection_dir) == 'THREAT_DETECTION_STATUS: reason=result_recorded exit=0'
    assert outputs(detection_dir) == REFUSELESS_OUTPUTS


def test_refuseless_failure_names_its_error_type(
    detection_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Detection that Refuseless fails names its error type in the job log, then concludes as an engine error."""
    monkeypatch.setenv('REFUSELESS_API_KEY', 'refuseless-key')
    monkeypatch.setenv('PR_REVIEW_MODEL_CHAIN', GO_THEN_REFUSELESS_CHAIN)
    monkeypatch.setenv('GH_AW_HARNESS_MAX_RETRIES', '0')

    def failed_run(
        command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float
    ) -> Usage:
        del prompt, cwd, env, seconds
        go = command[4].startswith('opencode-go/')
        error = {
            'type': 'provider.go-limit' if go else 'provider.auth',
            'message': 'Refused',
            'status': 429 if go else 401,
        }
        log.write(json.dumps({'type': 'error', 'error': error}) + '\n')
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(douwebot_opencode_run, 'run_opencode', failed_run)

    with pytest.raises(SystemExit):
        gh_aw_opencode_detect.main()

    assert capsys.readouterr().out.splitlines()[-3:] == [
        'OpenCode run on refuseless/deepseek-v4.1-flash-fast on Refuseless failed with error type provider.auth, status 401.',
        'OpenCode threat detection attempt 1 failed: CalledProcessError',
        'THREAT_DETECTION_STATUS: reason=engine_error exit=2',
    ]
    assert outputs(detection_dir) == REFUSELESS_OUTPUTS


@pytest.mark.parametrize('deadline_seconds', [gh_aw_opencode_detect.DEADLINE_SECONDS, 0])
def test_deadline_stops_retries_and_reports_a_timeout(
    detection_dir: Path, monkeypatch: pytest.MonkeyPatch, deadline_seconds: int
) -> None:
    """A run that reaches the deadline is not retried, and a spent deadline starts no run at all."""
    monkeypatch.setattr(gh_aw_opencode_detect, 'DEADLINE_SECONDS', deadline_seconds)
    attempts: list[list[str]] = []

    def slow_run(
        command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float
    ) -> Usage:
        del prompt, cwd, env, log, seconds
        attempts.append(command)
        return Usage(stopped=True)

    monkeypatch.setattr(douwebot_opencode_run, 'run_opencode', slow_run)

    with pytest.raises(SystemExit):
        gh_aw_opencode_detect.main()

    assert len(attempts) == (1 if deadline_seconds else 0)
    assert status(detection_dir) == 'THREAT_DETECTION_STATUS: reason=engine_timeout exit=2'
    assert outputs(detection_dir) == (GO_OUTPUTS if deadline_seconds else '')


def test_escaping_symlink_stops_before_opencode_runs(detection_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenCode checks paths lexically, so a link out of the inputs directory would widen its reads."""
    invoked = answer(monkeypatch, 'THREAT_DETECTION_RESULT:' + json.dumps(CLEAN))
    (detection_dir / 'comment-memory').mkdir()
    (detection_dir / 'comment-memory' / 'link.md').symlink_to(detection_dir.parent / 'prompt.txt')

    with pytest.raises(SystemExit):
        gh_aw_opencode_detect.main()

    assert invoked == []
    assert status(detection_dir) == 'THREAT_DETECTION_STATUS: reason=engine_error exit=2'
