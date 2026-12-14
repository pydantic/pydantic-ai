"""Verify read-only triage classifiers on `PR_REVIEW_MODEL_CHAIN`, isolation, failover, and telemetry."""

from __future__ import annotations

import io
import json
import re
import signal
import sys
import urllib.request
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

import pytest
import yaml
from pydantic import TypeAdapter
from typing_extensions import TypedDict

sys.path.insert(0, str(Path(__file__).parent))

import douwebot_opencode_run
import run_triage_chain
from douwebot_opencode_run import CHAIN_LINKS, MISTRAL, OPENCODE_GO, AnswerInvalid, Usage
from test_douwebot_opencode_run import span_attributes, vibe_export

WORKFLOWS = Path(__file__).parent.parent / 'workflows'


class _ScopeSpan(TypedDict):
    spans: list[dict[str, object]]


class _ResourceSpan(TypedDict):
    scopeSpans: list[_ScopeSpan]


class _OtlpBody(TypedDict):
    resourceSpans: list[_ResourceSpan]


_OTLP_BODY = TypeAdapter(_OtlpBody)


@pytest.fixture(autouse=True)
def restore_signal_handlers() -> Iterator[None]:
    """`run_task` makes SIGINT and SIGTERM raise `KeyboardInterrupt`; restore the test runner's handlers."""
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}
    yield
    for signum, handler in handlers.items():
        if handler is not None:
            signal.signal(signum, handler)


@pytest.fixture
def triage_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Configure minimal workflow environment variables and return `$RUNNER_TEMP`."""
    runner_temp = tmp_path / 'runner-temp'
    runner_temp.mkdir()
    monkeypatch.setenv('RUNNER_TEMP', str(runner_temp))
    monkeypatch.setenv('GITHUB_REPOSITORY', 'pydantic/pydantic-ai')
    monkeypatch.setenv('GITHUB_RUN_ID', '12345')
    monkeypatch.setenv('GITHUB_RUN_ATTEMPT', '1')
    monkeypatch.setenv('GITHUB_RUN_NUMBER', '42')
    monkeypatch.setenv('GITHUB_JOB', 'classify')
    monkeypatch.setenv('OPENCODE_API_KEY', 'go-key')
    monkeypatch.setenv('MISTRAL_API_KEY', 'mistral-key')
    monkeypatch.delenv('REFUSELESS_API_KEY', raising=False)
    monkeypatch.delenv('PR_REVIEW_MODEL_CHAIN', raising=False)
    monkeypatch.delenv('LOGFIRE_TOKEN', raising=False)
    return runner_temp


def _write_snapshot(path: Path, numbers: list[int]) -> Path:
    payload = {
        'generated_at': '2026-12-09T00:00:00+00:00',
        'model_requests_last_week': 1,
        'candidates': [{'number': n, 'updated_at': '2026-12-01T00:00:00Z', 'title': f'Issue {n}'} for n in numbers],
    }
    path.write_text(json.dumps(payload), encoding='utf-8')
    return path


def _opencode_stream(text: str, *, session: str = 'ses_triage') -> str:
    events = [
        {'type': 'text', 'sessionID': session, 'part': {'messageID': 'msg_1', 'text': text}},
        {
            'type': 'step_finish',
            'sessionID': session,
            'part': {
                'messageID': 'msg_1',
                'reason': 'stop',
                'tokens': {'input': 10, 'output': 4, 'reasoning': 2, 'cache': {'read': 6, 'write': 0}},
            },
        },
    ]
    return '\n'.join(json.dumps(event) for event in events) + '\n'


def _vibe_stream(text: str) -> str:
    entry = {
        'type': 'message',
        'role': 'assistant',
        'generationStatus': 'completed',
        'content': [{'type': 'text', 'text': text}],
    }
    return json.dumps(entry) + '\n'


def test_empty_snapshot_skips_model_run(triage_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty snapshot writes an empty items payload without invoking any CLI."""
    del triage_env
    snapshot = _write_snapshot(tmp_path / 'community-candidates.json', [])
    output = tmp_path / 'verdicts.json'
    called = False

    def fail_if_called(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError('should not invoke CLI on empty snapshot')

    monkeypatch.setattr(run_triage_chain, 'run_with_fallback', fail_if_called)
    items = run_triage_chain.run_task(
        run_triage_chain.TASKS['community-demand'], snapshot_path=snapshot, output_path=output
    )

    assert not called
    assert items == []
    assert json.loads(output.read_text(encoding='utf-8')) == {'items': []}


def test_community_demand_runs_in_isolated_dir_and_emits_apply_format(
    triage_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenCode sees only the snapshot file in `cwd`, writes `apply`-compatible JSON, and exports Logfire spans."""
    del triage_env
    snapshot = _write_snapshot(tmp_path / 'community-candidates.json', [7, 8])
    output = tmp_path / 'verdicts.json'
    monkeypatch.setenv('LOGFIRE_TOKEN', 'logfire-token')
    observed_cwd_files: list[list[str]] = []
    exported_spans: list[dict[str, object]] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float = 30) -> io.BytesIO:
        del timeout
        assert isinstance(request.data, bytes)
        body = _OTLP_BODY.validate_json(request.data)
        for resource_span in body['resourceSpans']:
            for scope_span in resource_span['scopeSpans']:
                exported_spans.extend(scope_span['spans'])
        return io.BytesIO(b'{}')

    answer = json.dumps(
        {
            'verdicts': [
                {'item_number': '7', 'verdict': 'genuine', 'confidence': 'high'},
                {'item_number': '8', 'verdict': 'artificial', 'confidence': 'medium'},
            ]
        }
    )

    def fake_opencode(
        command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float
    ) -> Usage:
        del command, env, seconds
        assert 'community-candidates.json' in prompt
        observed_cwd_files.append(sorted(p.name for p in cwd.iterdir()))
        log.write(_opencode_stream(answer))
        return Usage(
            steps=1,
            tokens=22,
            tokens_by_kind=Counter({'input': 10, 'output': 4, 'reasoning': 2, 'cache.read': 6}),
            seconds=3,
        )

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setattr(douwebot_opencode_run, 'run_opencode', fake_opencode)

    items = run_triage_chain.run_task(
        run_triage_chain.TASKS['community-demand'], snapshot_path=snapshot, output_path=output
    )

    assert observed_cwd_files == [['community-candidates.json']]
    assert items == [
        {'type': 'record_community_verdict', 'item_number': '7', 'verdict': 'genuine', 'confidence': 'high'},
        {'type': 'record_community_verdict', 'item_number': '8', 'verdict': 'artificial', 'confidence': 'medium'},
    ]
    assert json.loads(output.read_text(encoding='utf-8')) == {'items': items}
    assert [span['name'] for span in exported_spans] == ['OpenCode run', 'Community Demand']
    run_span, parent_span = exported_spans
    assert run_span['traceId'] == parent_span['traceId']
    assert run_span['parentSpanId'] == parent_span['spanId']
    parent_attrs = span_attributes(parent_span)
    assert parent_attrs['triage.outcome'] == 'COMPLETE'
    assert parent_attrs['triage.input_tokens'] == '10'
    assert parent_attrs['triage.output_tokens'] == '4'
    assert parent_attrs['triage.cache_read_tokens'] == '6'
    assert parent_attrs['triage.reasoning_tokens'] == '2'
    assert parent_attrs['triage.provider'] == OPENCODE_GO.name


def test_feature_digest_runs_on_vibe_and_uses_correction_turn(
    triage_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Mistral link runs on Vibe with a non-PR-review prompt, corrects invalid output once, and succeeds."""
    del triage_env
    snapshot = _write_snapshot(tmp_path / 'feature-candidates.json', [10, 11])
    output = tmp_path / 'picks.json'
    chain = json.dumps(
        [
            {'model': MISTRAL.model, 'secret': 'MISTRAL_API_KEY'},
            {'model': OPENCODE_GO.model, 'secret': 'OPENCODE_API_KEY'},
        ]
    )
    monkeypatch.setenv('PR_REVIEW_MODEL_CHAIN', chain)
    prompts_seen: list[str] = []

    def fake_vibe(
        command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float
    ) -> Usage:
        del cwd, seconds
        vibe_home = Path(env['VIBE_HOME'])
        system_prompt = (vibe_home / 'system-prompt.md').read_text(encoding='utf-8')
        assert 'review pull requests' not in system_prompt.lower()
        prompts_seen.append(prompt)
        (vibe_home / 'run').mkdir(exist_ok=True)
        (vibe_home / 'run' / 'export.json').write_text(json.dumps(vibe_export(1)))
        if '--resume' not in command:
            # First attempt hallucinates an unknown candidate number -> triggers one correction turn.
            log.write(_vibe_stream(json.dumps({'picks': [{'item_number': '999', 'reason': 'Not in snapshot'}]})))
        else:
            log.write(_vibe_stream(json.dumps({'picks': [{'item_number': '10', 'reason': 'Unlocks a new flow.'}]})))
        return Usage(
            steps=1,
            tokens=35,
            tokens_by_kind=Counter({'input': 10, 'output': 5, 'cache.read': 20}),
            seconds=2,
            cli='vibe',
        )

    monkeypatch.setattr(douwebot_opencode_run, 'run_vibe', fake_vibe)

    items = run_triage_chain.run_task(
        run_triage_chain.TASKS['feature-digest'], snapshot_path=snapshot, output_path=output
    )

    assert len(prompts_seen) == 2
    assert 'You have `read_file` only' in prompts_seen[0]
    assert 'outside the snapshot' in prompts_seen[1]
    assert items == [{'type': 'record_feature_pick', 'item_number': '10', 'reason': 'Unlocks a new flow.'}]


def test_community_demand_rejects_missing_candidate_without_echoing_text(
    triage_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing coverage fails the last link with `AnswerInvalid` and never echoes model text."""
    del triage_env
    snapshot = _write_snapshot(tmp_path / 'community-candidates.json', [7, 8])
    output = tmp_path / 'verdicts.json'
    monkeypatch.setenv(
        'PR_REVIEW_MODEL_CHAIN', json.dumps([{'model': OPENCODE_GO.model, 'secret': 'OPENCODE_API_KEY'}])
    )
    answer = json.dumps({'verdicts': [{'item_number': '7', 'verdict': 'genuine', 'confidence': 'high'}]})

    def fake_opencode(
        command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float
    ) -> Usage:
        del command, prompt, cwd, env, seconds
        log.write(_opencode_stream(f'SECRET_INJECTION\n{answer}'))
        return Usage(steps=1, tokens=22, seconds=1)

    monkeypatch.setattr(douwebot_opencode_run, 'run_opencode', fake_opencode)

    with pytest.raises(AnswerInvalid, match='every snapshot candidate exactly once') as exc_info:
        run_triage_chain.run_task(
            run_triage_chain.TASKS['community-demand'], snapshot_path=snapshot, output_path=output
        )
    assert 'SECRET_INJECTION' not in str(exc_info.value)
    assert not output.exists()


@pytest.mark.parametrize('task_name', ['community-demand', 'feature-digest'])
def test_build_prompt_schema_declares_item_number_as_decimal_string(task_name: run_triage_chain.TaskName) -> None:
    """Embedded JSON schemas must match `ItemNumber`'s validator (decimal string, never integer)."""
    task = run_triage_chain.TASKS[task_name]
    prompt = run_triage_chain.build_prompt(task, cli='opencode')
    schema = json.loads(prompt.splitlines()[-1])
    item_schema = next(iter(schema['$defs'].values()))['properties']['item_number']
    assert item_schema['type'] == 'string'
    assert item_schema['pattern'] == '^[1-9][0-9]*$'


def test_step_budget_exhausted_skips_correction_turn_and_hands_off(
    triage_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When the first link already spent `MAX_STEPS`, skip correction (`steps<=0`) and hand off cleanly."""
    del triage_env
    snapshot = _write_snapshot(tmp_path / 'community-candidates.json', [7])
    output = tmp_path / 'verdicts.json'
    chain = json.dumps(
        [
            {'model': OPENCODE_GO.model, 'secret': 'OPENCODE_API_KEY'},
            {'model': MISTRAL.model, 'secret': 'MISTRAL_API_KEY'},
        ]
    )
    monkeypatch.setenv('PR_REVIEW_MODEL_CHAIN', chain)
    opencode_calls: list[list[str]] = []

    def fake_opencode(
        command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float
    ) -> Usage:
        del prompt, cwd, env, seconds
        opencode_calls.append(command)
        # Emit `MAX_STEPS - 1` prior tool-call steps followed by a completed invalid answer (`attempt.steps == MAX_STEPS`).
        prior_step = json.dumps(
            {
                'type': 'step_finish',
                'sessionID': 'ses_1',
                'part': {'messageID': 'msg_0', 'reason': 'tool-calls', 'tokens': {'input': 1}},
            }
        )
        log.write('\n'.join([prior_step] * (run_triage_chain.MAX_STEPS - 1)) + '\n')
        log.write(_opencode_stream('{"verdicts":[]}', session='ses_1'))
        return Usage(steps=run_triage_chain.MAX_STEPS, tokens=run_triage_chain.MAX_STEPS, seconds=1)

    def fake_vibe(
        command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float
    ) -> Usage:
        del command, prompt, cwd, seconds
        vibe_home = Path(env['VIBE_HOME'])
        (vibe_home / 'run').mkdir(exist_ok=True)
        (vibe_home / 'run' / 'export.json').write_text(json.dumps(vibe_export(1)))
        answer = json.dumps({'verdicts': [{'item_number': '7', 'verdict': 'genuine', 'confidence': 'high'}]})
        log.write(_vibe_stream(answer))
        return Usage(steps=1, tokens=35, seconds=1, cli='vibe')

    monkeypatch.setattr(douwebot_opencode_run, 'run_opencode', fake_opencode)
    monkeypatch.setattr(douwebot_opencode_run, 'run_vibe', fake_vibe)

    items = run_triage_chain.run_task(
        run_triage_chain.TASKS['community-demand'], snapshot_path=snapshot, output_path=output
    )

    out = capsys.readouterr().out
    assert 'must classify every snapshot candidate exactly once' in out
    assert 'OpenCode review did not complete' not in out
    assert 'continuing its session once' not in out
    assert len(opencode_calls) == 1
    assert '--session' not in opencode_calls[0]
    assert items == [
        {'type': 'record_community_verdict', 'item_number': '7', 'verdict': 'genuine', 'confidence': 'high'}
    ]


@pytest.mark.parametrize(
    ('workflow_file', 'job_name', 'step_name'),
    [
        ('community-demand.yml', 'classify', 'Classify community demand with model chain'),
        ('feature-digest.yml', 'rank', 'Select weekly feature picks with model chain'),
    ],
)
def test_triage_workflows_bind_all_chain_secrets_by_fixed_expression(
    workflow_file: str, job_name: str, step_name: str
) -> None:
    """Each migrated workflow wires every `CHAIN_LINKS` secret by fixed expression and enables Vibe for Mistral."""
    workflow = yaml.safe_load((WORKFLOWS / workflow_file).read_text(encoding='utf-8'))
    steps = workflow['jobs'][job_name]['steps']
    setup = next(step for step in steps if step.get('uses') == './.github/actions/setup-douwebot-tools')
    assert setup['with']['vibe'] == "${{ contains(vars.PR_REVIEW_MODEL_CHAIN, '\"mistral/') }}"
    runner = next(step for step in steps if step.get('name') == step_name)
    env = runner['env']
    assert env['PR_REVIEW_MODEL_CHAIN'] == '${{ vars.PR_REVIEW_MODEL_CHAIN }}'
    expected_secrets = {secret for _, secret in CHAIN_LINKS if secret is not None}
    for name in expected_secrets:
        assert env[name] == f'${{{{ secrets.{name} }}}}'
    # Neither model-running job may receive a GitHub write token or the Slack webhook.
    assert not re.search(r'SLACK_WEBHOOK', yaml.safe_dump(workflow['jobs'][job_name]))
    assert 'GITHUB_TOKEN' not in env
    assert douwebot_opencode_run.CHAIN_LINKS  # keep import explicit
