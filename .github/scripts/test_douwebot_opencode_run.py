"""Verify the OpenCode fallback's checkout boundary."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tomllib
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

import pytest
import yaml
from pydantic import BaseModel, TypeAdapter

sys.path.insert(0, str(Path(__file__).parent))

import category_classify_opencode
import douwebot_opencode_run
from douwebot_opencode_run import (
    MISTRAL,
    MISTRAL_2,
    OPENCODE_GO,
    OPENCODE_GO_2,
    OPENCODE_ZEN_FREE,
    REFUSELESS,
    Provider,
    check_symlinks,
    read_only_config,
)

LIMIT = (
    'OpenCode Go 5 hour usage limit reached. Switch to a free model, '
    'or turn on Extra Usage on the Go page in OpenCode Console to keep going.'
)
WORKSPACE = 'wrk_go_limit'


def go_limit_error(metadata: object) -> dict[str, object]:
    """The `error` OpenCode 2.2.5 writes for an OpenCode Go 429 whose response body carries `metadata`.

    See https://github.com/anomalyco/opencode/blob/v2.2.5/packages/core/test/session-error.test.ts
    """
    body = {'type': 'error', 'error': {'type': 'GoUsageLimitError', 'message': 'Go usage limit exceeded'}}
    response = {'body': json.dumps({**body, 'metadata': metadata})}
    return {'type': 'provider.go-limit', 'message': LIMIT, 'status': 429, 'response': response, 'retryAfterMs': 120_000}


# What OpenCode 2.2.5 writes when OpenCode Go's usage limit refuses the first request: a step starts, none finishes.
REFUSED: list[dict[str, object]] = [
    {'type': 'step_start', 'part': {'messageID': 'msg_1', 'type': 'step-start'}},
    {'type': 'error', 'error': go_limit_error({'workspace': WORKSPACE, 'limitName': '5 hour'})},
]
FINISHED = [
    {'type': 'text', 'part': {'messageID': 'msg_1', 'text': '{}'}},
    {'type': 'step_finish', 'part': {'messageID': 'msg_1', 'reason': 'stop'}},
]
WORKFLOW = Path(__file__).parent.parent / 'workflows' / 'bots.yml'


def test_internal_symlinks_are_allowed(tmp_path: Path) -> None:
    """Existing links between files and directories in a checkout are safe."""
    root = tmp_path / 'checkout'
    (root / 'directory').mkdir(parents=True)
    (root / 'directory' / 'target').write_text('content')
    (root / 'file-link').symlink_to('directory/target')
    (root / 'directory-link').symlink_to('directory', target_is_directory=True)
    check_symlinks(root)


@pytest.mark.parametrize('kind', ['external', 'dangling', 'cycle', 'ancestor'])
def test_unsafe_symlink_fails_closed(tmp_path: Path, kind: str) -> None:
    """A review cannot start with links that escape or cannot resolve safely."""
    root = tmp_path / 'checkout'
    root.mkdir()
    if kind == 'external':
        (tmp_path / 'outside').write_text('secret')
        (root / 'link').symlink_to('../outside')
    elif kind == 'dangling':
        (root / 'link').symlink_to('missing')
    elif kind == 'cycle':
        (root / 'link').symlink_to('other')
        (root / 'other').symlink_to('link')
    else:
        (root / 'link').symlink_to('.', target_is_directory=True)
    with pytest.raises(ValueError, match=r'[Ss]ymlink'):
        check_symlinks(root)


def test_pr_checkout_is_checked_separately(tmp_path: Path) -> None:
    """An untrusted head cannot link into the surrounding base checkout."""
    root = tmp_path / 'base'
    head = root / 'pr-head'
    head.mkdir(parents=True)
    (root / 'trusted-file').write_text('base')
    (head / 'link').symlink_to('../trusted-file')
    check_symlinks(root, skip_pr_head=True)
    with pytest.raises(ValueError, match='escapes'):
        check_symlinks(head)


@pytest.fixture
def review_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stage the douwebot review layout and environment, and return the job's output file."""
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'pr-head').mkdir()
    runner_temp = tmp_path / 'runner-temp'
    runner_temp.mkdir()
    workflow = yaml.load(WORKFLOW.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    review_steps = workflow['jobs']['review']['steps']
    prompt = next(step['with']['prompt'] for step in review_steps if step.get('id') == 'review')
    github_output = tmp_path / 'github-output'
    github_output.touch()
    monkeypatch.setenv('GITHUB_WORKSPACE', str(workspace))
    monkeypatch.setenv('RUNNER_TEMP', str(runner_temp))
    monkeypatch.setenv('GITHUB_OUTPUT', str(github_output))
    monkeypatch.setenv('REVIEW_PROMPT', prompt)
    monkeypatch.setenv('OPENCODE_API_KEY', 'go-key')
    monkeypatch.setenv('REFUSELESS_API_KEY', 'refuseless-key')
    monkeypatch.setenv('MISTRAL_API_KEY', 'mistral-key')
    monkeypatch.setenv('GITHUB_RUN_NUMBER', '3188')
    monkeypatch.setenv('GH_TOKEN', 'fake-github-token')
    monkeypatch.delenv('LOGFIRE_TOKEN', raising=False)

    def urlopen(request: urllib.request.Request, timeout: int) -> contextlib.nullcontext[None]:
        raise AssertionError('The review exported spans without LOGFIRE_TOKEN')

    monkeypatch.setattr(douwebot_opencode_run.urllib.request, 'urlopen', urlopen)
    return github_output


@pytest.fixture
def exported(review_env: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Give the review a Logfire token and its workflow run; return the span each export sends."""
    environment = {
        'LOGFIRE_TOKEN': 'logfire-token',
        'LOGFIRE_URL': 'https://logfire-eu.pydantic.info/',
        'GITHUB_REPOSITORY': 'pydantic/pydantic-ai',
        'GITHUB_RUN_ID': '43168376242',
        'GITHUB_RUN_ATTEMPT': '2',
        'GITHUB_JOB': 'douwebot-opencode',
    }
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    exports: list[dict[str, object]] = []

    def urlopen(request: urllib.request.Request, timeout: int) -> contextlib.nullcontext[None]:
        assert (request.full_url, request.get_header('Authorization'), timeout) == (
            'https://logfire-eu.pydantic.info/v1/traces',
            'logfire-token',
            5,
        )
        assert isinstance(request.data, bytes)
        # Neither the provider's message nor its response body, Go's workspace id included, leaves the job.
        assert b'Rate limit reached' not in request.data and LIMIT.encode() not in request.data
        assert WORKSPACE.encode() not in request.data
        [resource] = json.loads(request.data)['resourceSpans']
        service = {'key': 'service.name', 'value': {'stringValue': 'opencode-fallback'}}
        assert resource['resource'] == {'attributes': [service]}
        [scope] = resource['scopeSpans']
        [span] = scope['spans']
        exports.append(span)
        return contextlib.nullcontext()

    monkeypatch.setattr(douwebot_opencode_run.urllib.request, 'urlopen', urlopen)
    return exports


def span_attributes(span: dict[str, object]) -> dict[str, object]:
    """The span's attributes as plain values."""
    values: dict[str, object] = {}
    for attribute in TypeAdapter(list[dict[str, object]]).validate_python(span['attributes']):
        [value] = TypeAdapter(dict[str, object]).validate_python(attribute['value']).values()
        values[str(attribute['key'])] = value
    return values


class OpenCodeConfig(BaseModel):
    """The parts of the generated OpenCode config these tests check."""

    agents: dict[str, dict[str, object]]
    policies: list[dict[str, str]]
    providers: dict[str, object] = {}


@dataclass
class Launch:
    """One OpenCode launch: its command, config, environment, prompt, timeout and working directory."""

    args: list[str]
    config: OpenCodeConfig
    env: dict[str, str]
    input: str
    timeout: float | None
    cwd: Path


@dataclass
class VibeLaunch:
    """One Vibe launch: its command, its parsed `config.toml`, its environment and its system prompt."""

    args: list[str]
    config: dict[str, object]
    env: dict[str, str]
    system_prompt: str


@dataclass
class VibeRun:
    """What one fake Vibe run writes: its stream entries, its `export.json`, the failed model call its journal records,
    and the error its process raises."""

    entries: Sequence[Mapping[str, object]]
    export: Mapping[str, object] | None
    failed: Mapping[str, object] | None = None
    error: BaseException | None = None


VIBE_SESSION = '9fddb4e6-f0b8-3529-e048-567f820b111a'
VIBE_ANSWER: dict[str, object] = {
    'type': 'message',
    'role': 'assistant',
    'generationStatus': 'completed',
    'outcome': {'type': 'committed'},
    'content': [{'type': 'text', 'text': '{}'}],
}
VIBE_READ: dict[str, object] = {'type': 'effect', 'detail': {'toolName': 'file_system.read_file'}}


def vibe_export(steps: int, outcome: str = 'finished') -> dict[str, object]:
    """The `export.json` of a Vibe 3.2.0 run that made `steps` model calls; 35 tokens, 20 of them cached input."""
    usage = {'input_tokens': 30, 'output_tokens': 5, 'cached_input_tokens': 20, 'total_tokens': 35}
    return {'outcome': outcome, 'session_id': VIBE_SESSION, 'steps': steps, 'usage': usage}


def vibe_failure(status: int | None, code: str | None) -> dict[str, object]:
    """The journal record of a model call Vibe 3.2.0 failed with HTTP `status` and Mistral's `code`.

    A 402 from https://api.mistral.ai/v1/chat/completions recorded `{"code": "model_billing_denied", "details":
    {"apiErrorCode": "2304", "exceptionType": "SDKError", "httpStatus": 402, "reason": "billing_vibe_budget_exhausted",
    ...}}`; a 429 and a 503 recorded `model_stream_failed` with their status and code.
    """
    details: dict[str, object] = {'exceptionType': 'SDKError' if status else 'ConnectError'}
    if status is not None:
        details['httpStatus'] = status
    if code is not None:
        details['apiErrorCode'] = code
    error = {'code': 'model_billing_denied' if status == 402 else 'model_stream_failed', 'details': details}
    return {'type': 'action_result', 'payload': {'result': {'type': 'completion_failed', 'error': error}}}


def _write_lines(stdout: object, lines: Sequence[Mapping[str, object] | str | bytes]) -> None:
    assert isinstance(stdout, io.TextIOBase)
    # OpenCode writes bytes to the stream's descriptor, so an event can be invalid UTF-8.
    encoded = [
        line if isinstance(line, bytes) else (line if isinstance(line, str) else json.dumps(line)).encode()
        for line in lines
    ]
    os.write(stdout.fileno(), b''.join(line + b'\n' for line in encoded))


def _fake_vibe(run: VibeRun, args: list[str], env: dict[str, str], stdout: object) -> subprocess.CompletedProcess[str]:
    home = Path(env['VIBE_HOME'])
    _write_lines(stdout, run.entries)
    if run.export is not None:
        (home / 'run').mkdir(exist_ok=True)
        (home / 'run' / 'export.json').write_text(json.dumps(run.export), encoding='utf-8')
    if run.failed is not None:
        journal = home / 'run' / 'session' / 'journal'
        journal.mkdir(parents=True, exist_ok=True)
        (journal / '0000000000000001.jsonl').write_text(json.dumps(run.failed) + '\n', encoding='utf-8')
    if run.error is not None:
        raise run.error
    return subprocess.CompletedProcess(args, 0)


def fake_opencode(
    monkeypatch: pytest.MonkeyPatch,
    *runs: tuple[Sequence[Mapping[str, object] | str | bytes], BaseException | None] | VibeRun,
    vibe: list[VibeLaunch] | None = None,
) -> list[Launch]:
    """Make each OpenCode launch write its event lines and then raise its error, recording each launch.

    A `VibeRun` is a Vibe launch's run instead, which `vibe` records.
    """
    invoked: list[Launch] = []
    vibe_invoked = [] if vibe is None else vibe

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        env = TypeAdapter(dict[str, str]).validate_python(kwargs['env'])
        run = runs[len(invoked) + len(vibe_invoked)]
        if isinstance(run, VibeRun):
            home = Path(env['VIBE_HOME'])
            config = tomllib.loads((home / 'config.toml').read_text(encoding='utf-8'))
            vibe_invoked.append(VibeLaunch(args, config, env, (home / 'system-prompt.md').read_text(encoding='utf-8')))
            return _fake_vibe(run, args, env, kwargs['stdout'])
        config = (Path(env['XDG_CONFIG_HOME']) / 'opencode' / 'opencode.json').read_text(encoding='utf-8')
        prompt, timeout = kwargs['input'], TypeAdapter(float | None).validate_python(kwargs['timeout'])
        assert isinstance(prompt, str)
        cwd = TypeAdapter(Path).validate_python(kwargs['cwd'])
        invoked.append(Launch(args, OpenCodeConfig.model_validate_json(config), env, prompt, timeout, cwd))
        events, error = run
        _write_lines(kwargs['stdout'], events)
        if error is not None:
            raise error
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, 'run', fake_run)
    return invoked


def assert_runs_on(launch: Launch, provider: Provider) -> None:
    """The run names `provider`'s model, declares it only for a configured link or a Refuseless run, allows only
    that provider, and holds only its key."""
    assert launch.args[launch.args.index('--model') + 1] == provider.model
    assert launch.config.agents['title']['model'] == provider.model
    assert launch.config.agents['compaction']['model'] == provider.model
    assert launch.config.agents['summary']['model'] == provider.model
    assert [policy for policy in launch.config.policies if policy['action'] == 'provider.use'] == [
        {'action': 'provider.use', 'resource': '*', 'effect': 'deny'},
        {'action': 'provider.use', 'resource': provider.name, 'effect': 'allow'},
    ]
    model = provider.model.partition('/')[2]
    declaration = douwebot_opencode_run.PROVIDER_DECLARATIONS.get(provider.name, {})
    if declaration:
        declaration = {**declaration, 'env': [provider.key_variable]}
    declared: dict[str, object] = {provider.name: {**declaration, 'models': {model: {}}}}
    assert launch.config.providers == (declared if provider.declares_model else {})
    secrets = {
        'OPENCODE_API_KEY': 'go-key',
        'OPENCODE_API_KEY_2': 'go-key-2',
        'MISTRAL_API_KEY': 'mistral-key',
        'MISTRAL_API_KEY_2': 'mistral-key-2',
        'REFUSELESS_API_KEY': 'refuseless-key',
        'REFUSELESS_API_KEY_2': 'refuseless-key-2',
    }
    names = {*secrets, OPENCODE_GO.key_variable}
    assert {name: value for name, value in launch.env.items() if name in names} == (
        {provider.key_variable: secrets[provider.secret_variable]} if provider.secret_variable else {}
    )
    assert 'GH_TOKEN' not in launch.env


def test_launcher_sends_shared_review_and_restricts_environment(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fallback keeps the review rubric and does not pass GitHub credentials to OpenCode."""
    invoked = fake_opencode(monkeypatch, (FINISHED, None))
    douwebot_opencode_run.main()
    [call] = invoked
    assert call.args == [
        'opencode',
        'run',
        '--standalone',
        '--model',
        'refuseless/deepseek-v4.1-flash-fast',
        '--agent',
        'reviewer',
        '--format',
        'json',
    ]
    assert_runs_on(call, REFUSELESS)
    assert 'What to look for' in call.input
    assert 'Live GitHub and Git commands are unavailable' in call.input
    assert 'Before returning the structured result, run `gh pr view' not in call.input
    assert 'Use the `gh` CLI only when' not in call.input
    assert review_env.read_text(encoding='utf-8') == 'engine=opencode-refuseless\n'
    assert capsys.readouterr().out == 'OpenCode run served by refuseless/deepseek-v4.1-flash-fast on Refuseless.\n'
    assert not [name for name in call.env if name.startswith('OTEL_')]


def test_logfire_token_tags_each_runs_telemetry_with_its_plan(
    exported: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `LOGFIRE_TOKEN`, each run exports OpenCode's telemetry, tagged with its workflow run, plan and place."""
    invoked = fake_opencode(
        monkeypatch, (QUOTA_REFUSED, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None)
    )
    douwebot_opencode_run.main()
    run = 'github.repository=pydantic/pydantic-ai,github.run_id=43168376242,github.run_attempt=2'
    assert [{name: value for name, value in launch.env.items() if name.startswith('OTEL_')} for launch in invoked] == [
        {
            'OTEL_EXPORTER_OTLP_ENDPOINT': 'https://logfire-eu.pydantic.info',
            'OTEL_EXPORTER_OTLP_HEADERS': 'Authorization=logfire-token',
            'OTEL_RESOURCE_ATTRIBUTES': f'{run},github.job=douwebot-opencode,'
            f'opencode_fallback.plan={quote(plan)},opencode_fallback.attempt={attempt}',
        }
        for attempt, plan in enumerate([REFUSELESS.plan, OPENCODE_GO.plan], start=1)
    ]


@pytest.mark.parametrize(
    ('job', 'step'), [('douwebot-opencode', 'opencode'), ('category-classify-opencode', 'classify')]
)
def test_fallback_steps_hand_opencode_the_logfire_token(job: str, step: str) -> None:
    """Both `bots.yml` OpenCode fallbacks export OpenCode's telemetry, and get the default chain's two keys."""
    workflow = yaml.load(WORKFLOW.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    env = next(entry['env'] for entry in workflow['jobs'][job]['steps'] if entry.get('id') == step)
    assert (env['LOGFIRE_TOKEN'], env['LOGFIRE_URL']) == ('${{ secrets.LOGFIRE_TOKEN }}', '${{ vars.LOGFIRE_URL }}')
    assert {name: env[name] for name in env if name.endswith('_API_KEY')} == {
        link.secret_variable: f'${{{{ secrets.{link.secret_variable} }}}}' for link in (OPENCODE_GO, REFUSELESS)
    }


GO_RUN_LOG = 'OpenCode run on opencode-go/deepseek-v4.1-flash on OpenCode Go'
GO_LIMIT_LOG = (
    f'{GO_RUN_LOG} failed with error type provider.go-limit, status 429, 5 hour limit, retry after 120000 ms.'
)
NO_TYPE_LOG = 'OpenCode run on opencode-go/deepseek-v4.1-flash on OpenCode Go failed with no error type.'
TO_GO_LOG = (
    'refuseless/deepseek-v4.1-flash-fast refused the run before its first step; '
    'retrying on opencode-go/deepseek-v4.1-flash on OpenCode Go.'
)
REFUSELESS_LOG = 'OpenCode run on refuseless/deepseek-v4.1-flash-fast on Refuseless'
QUOTA_LOG = f'{REFUSELESS_LOG} failed with error type provider.quota, status 429.'
# What OpenCode 2.2.5 writes when a provider's quota refuses the first request.
QUOTA_REFUSED: list[dict[str, object]] = [
    REFUSED[0],
    {'type': 'error', 'error': {'type': 'provider.quota', 'message': 'Usage limit reached for 5 hour.', 'status': 429}},
]


def api_error(kind: str, code: object) -> dict[str, object]:
    """The `error` OpenCode 2.2.5 writes for a 429 whose response body carries `error.code`."""
    message = 'Rate limit reached for requests'
    body = json.dumps({'error': {'code': code, 'message': message}})
    return {'type': kind, 'message': message, 'status': 429, 'response': {'body': body}}


@pytest.mark.parametrize('kind', ['provider.quota', 'provider.rate-limit'])
def test_refuseless_refusal_reruns_the_review_on_go(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    """A run Refuseless refused before its first step did no work, so Go reviews and the receipt says so."""
    refused: list[dict[str, object]] = [
        REFUSED[0],
        {'type': 'error', 'error': {'type': kind, 'message': LIMIT, 'status': 429}},
    ]
    invoked = fake_opencode(monkeypatch, (refused, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    douwebot_opencode_run.main()
    assert invoked[1].input == invoked[0].input
    assert_runs_on(invoked[0], REFUSELESS)
    assert_runs_on(invoked[1], OPENCODE_GO)
    assert review_env.read_text(encoding='utf-8') == 'engine=opencode\n'
    assert capsys.readouterr().out == (
        f'{REFUSELESS_LOG} failed with error type {kind}, status 429.\n'
        f'{TO_GO_LOG}\n'
        'OpenCode run served by opencode-go/deepseek-v4.1-flash on OpenCode Go.\n'
    )


@pytest.mark.parametrize(
    ('events', 'described'),
    [
        pytest.param(
            REFUSED,
            'error type provider.go-limit, status 429, 5 hour limit, retry after 120000 ms',
            id='go-limit',
        ),
        pytest.param(QUOTA_REFUSED, 'error type provider.quota, status 429', id='quota'),
        pytest.param([*FINISHED, QUOTA_REFUSED[1]], 'error type provider.quota, status 429', id='quota-after-a-step'),
        # OpenCode retried the 429 within the run before it failed.
        pytest.param(
            [*FINISHED, {'type': 'error', 'error': api_error('provider.rate-limit', '1305')}],
            'error type provider.rate-limit, status 429, code 1305',
            id='rate-limit-after-a-step',
        ),
    ],
)
def test_go_refusal_or_failure_after_refuseless_fails_the_job(
    review_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    events: list[dict[str, object]],
    described: str,
) -> None:
    """Go is the default chain's last link, so its refusal or failure fails the job, before a step or after."""
    refusal = subprocess.CalledProcessError(1, 'opencode')
    invoked = fake_opencode(monkeypatch, (QUOTA_REFUSED, refusal), (events, refusal))
    with pytest.raises(subprocess.CalledProcessError):
        douwebot_opencode_run.main()
    assert len(invoked) == 2
    assert review_env.read_text(encoding='utf-8') == ''
    assert capsys.readouterr().out == f'{QUOTA_LOG}\n{TO_GO_LOG}\n{GO_RUN_LOG} failed with {described}.\n'


RATE_LIMITED_AFTER_A_STEP: list[Mapping[str, object]] = [
    *FINISHED,
    {'type': 'error', 'error': api_error('provider.rate-limit', '1302')},
]


RUN = {
    'github.repository': 'pydantic/pydantic-ai',
    'github.run_id': '43168376242',
    'github.run_attempt': '2',
    'github.job': 'douwebot-opencode',
}


@pytest.mark.parametrize(
    ('last_run', 'raised', 'failure'),
    [
        pytest.param(FINISHED, None, {}, id='served'),
        pytest.param(
            RATE_LIMITED_AFTER_A_STEP,
            subprocess.CalledProcessError,
            {
                'opencode_fallback.error_type': 'provider.rate-limit',
                'opencode_fallback.error_status': '429',
                'opencode_fallback.error_code': '1302',
                'opencode_fallback.step_finish': True,
            },
            id='failed',
        ),
    ],
)
def test_logfire_token_exports_a_span_per_run(
    exported: list[dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
    last_run: list[Mapping[str, object]],
    raised: type[BaseException] | None,
    failure: dict[str, object],
) -> None:
    """Each run exports a span as it ends, with its plan, place, usage and how it failed, even when the chain raised."""
    refusal = subprocess.CalledProcessError(1, 'opencode')
    fake_opencode(monkeypatch, (QUOTA_REFUSED, refusal), (last_run, refusal if raised else None))
    with pytest.raises(raised) if raised else contextlib.nullcontext():
        douwebot_opencode_run.main()
    runs = exported
    assert [span['name'] for span in runs] == ['OpenCode run'] * 2
    assert len({span['traceId'] for span in runs}) == 1
    assert not [span for span in runs if 'parentSpanId' in span]
    assert [span.get('status') for span in runs] == [{'code': 2}, {'code': 2} if raised else None]
    assert [span_attributes(span) for span in runs] == [
        {
            **RUN,
            'opencode_fallback.plan': 'Refuseless',
            'opencode_fallback.attempt': '1',
            'opencode_fallback.provider': 'refuseless',
            'opencode_fallback.model': 'refuseless/deepseek-v4.1-flash-fast',
            'opencode_fallback.steps': '0',
            'opencode_fallback.tokens': '0',
            'opencode_fallback.input_tokens': '0',
            'opencode_fallback.output_tokens': '0',
            'opencode_fallback.cache_read_tokens': '0',
            'opencode_fallback.reasoning_tokens': '0',
            'opencode_fallback.error_type': 'provider.quota',
            'opencode_fallback.error_status': '429',
            'opencode_fallback.step_finish': False,
        },
        {
            **RUN,
            'opencode_fallback.plan': 'OpenCode Go',
            'opencode_fallback.attempt': '2',
            'opencode_fallback.provider': 'opencode-go',
            'opencode_fallback.model': 'opencode-go/deepseek-v4.1-flash',
            'opencode_fallback.steps': '1',
            'opencode_fallback.tokens': '0',
            'opencode_fallback.input_tokens': '0',
            'opencode_fallback.output_tokens': '0',
            'opencode_fallback.cache_read_tokens': '0',
            'opencode_fallback.reasoning_tokens': '0',
            **failure,
        },
    ]


def test_run_span_counts_steps_and_tokens_past_lines_that_are_not_events(
    exported: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run's span counts each valid `step_finish` event and every kind of token it reports, skipping other lines."""
    tokens = {'input': 30, 'output': 4, 'reasoning': 2, 'cache': {'read': 8, 'write': 1}}
    step = {'type': 'step_finish', 'part': {'messageID': 'msg_1', 'reason': 'stop', 'tokens': tokens}}
    stream = [b'\xff not an event', step, '{"type": "step_finish", "part": []}', step]
    fake_opencode(monkeypatch, (QUOTA_REFUSED, subprocess.CalledProcessError(1, 'opencode')), (stream, None))
    douwebot_opencode_run.main()
    _, served = exported
    usage = {
        key: value for key, value in span_attributes(served).items() if key.endswith(('.steps', '.tokens', '_tokens'))
    }
    assert usage == {
        'opencode_fallback.steps': '2',
        'opencode_fallback.tokens': '90',
        'opencode_fallback.input_tokens': '60',
        'opencode_fallback.output_tokens': '8',
        'opencode_fallback.cache_read_tokens': '16',
        'opencode_fallback.reasoning_tokens': '4',
    }


@pytest.mark.parametrize(
    ('events', 'error', 'log'),
    [
        pytest.param(
            [*FINISHED, QUOTA_REFUSED[1]],
            subprocess.CalledProcessError(1, 'opencode'),
            QUOTA_LOG,
            id='quota-after-a-step',
        ),
        # douwebot passes no `restart_errors`, so a transport failure after a step fails the job.
        pytest.param(
            [*FINISHED, {'type': 'error', 'error': {'type': 'provider.transport', 'status': 200}}],
            subprocess.CalledProcessError(1, 'opencode'),
            f'{REFUSELESS_LOG} failed with error type provider.transport, status 200.',
            id='transport-after-a-step',
        ),
        pytest.param(
            [],
            subprocess.CalledProcessError(1, 'opencode'),
            f'{REFUSELESS_LOG} failed with no error type.',
            id='no-error-event',
        ),
        pytest.param(
            [*FINISHED, {'type': 'error', 'error': {'type': 'provider.auth', 'status': 401}}],
            subprocess.CalledProcessError(1, 'opencode'),
            f'{REFUSELESS_LOG} failed with error type provider.auth, status 401.',
            id='rejected-key-after-a-step',
        ),
        pytest.param(
            [REFUSED[0], {'type': 'error', 'error': {'type': ['provider.quota'], 'status': 429}}],
            subprocess.CalledProcessError(1, 'opencode'),
            f'{REFUSELESS_LOG} failed with no error type, status 429.',
            id='error-type-not-a-string',
        ),
        pytest.param(
            [REFUSED[0], '{"type": "text", "part"'],
            subprocess.CalledProcessError(1, 'opencode'),
            f'{REFUSELESS_LOG} failed with no error type.',
            id='cut-off-event',
        ),
        pytest.param(
            [REFUSED[0], b'\xff'],
            subprocess.CalledProcessError(1, 'opencode'),
            f'{REFUSELESS_LOG} failed with no error type.',
            id='undecodable',
        ),
        pytest.param(REFUSED[:1], subprocess.TimeoutExpired('opencode', 1), None, id='timeout'),
    ],
)
def test_refuseless_failure_stays_on_refuseless(
    review_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    events: Sequence[Mapping[str, object] | str | bytes],
    error: BaseException,
    log: str | None,
) -> None:
    """A failure after a step, other than a rate limit, or one of no handed-over type stays on Refuseless.

    A failed process names its error type in the job log. A timeout is not a failed process.
    """
    invoked = fake_opencode(monkeypatch, (events, error))
    with pytest.raises(type(error)):
        douwebot_opencode_run.main()
    [call] = invoked
    assert_runs_on(call, REFUSELESS)
    assert review_env.read_text(encoding='utf-8') == ''
    assert capsys.readouterr().out == ('' if log is None else log + '\n')


@pytest.mark.parametrize(
    ('kind', 'status'),
    [
        pytest.param('provider.transport', None, id='refused-connection'),
        pytest.param('provider.internal', 502, id='502'),
        pytest.param('provider.internal', 503, id='503'),
        pytest.param('provider.auth', 401, id='401'),
        pytest.param('provider.auth', 403, id='403'),
    ],
)
def test_go_serves_a_run_refuseless_cannot_serve(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, kind: str, status: int | None
) -> None:
    """An outage or a rejected key before the first step hands the review to Go, without `restart_errors`."""
    failed = [REFUSED[0], {'type': 'error', 'error': {'type': kind, **({'status': status} if status else {})}}]
    invoked = fake_opencode(monkeypatch, (failed, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    douwebot_opencode_run.main()
    assert_runs_on(invoked[0], REFUSELESS)
    assert_runs_on(invoked[1], OPENCODE_GO)
    assert review_env.read_text(encoding='utf-8') == 'engine=opencode\n'


def test_rejected_refuseless_key_warns_in_the_job_log(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A key Refuseless rejects moves the run to Go and annotates the job, naming the plan and secret but no key."""
    failed = [REFUSED[0], {'type': 'error', 'error': {'type': 'provider.auth', 'message': 'bad key', 'status': 401}}]
    fake_opencode(monkeypatch, (failed, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    douwebot_opencode_run.main()
    out = capsys.readouterr().out
    assert ('::warning::Refuseless rejected its key, so the run moved to OpenCode Go.') in out
    assert 'bad key' not in out


def test_refuseless_quota_handover_does_not_warn(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A quota handover is routine and stays out of the job annotations."""
    fake_opencode(monkeypatch, (QUOTA_REFUSED, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    douwebot_opencode_run.main()
    assert '::warning::' not in capsys.readouterr().out


@pytest.mark.parametrize('refuseless_key', [None, ''])
def test_default_chain_without_a_refuseless_key_runs_go_alone(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, refuseless_key: str | None
) -> None:
    """A caller that passes no Refuseless key starts on Go."""
    if refuseless_key is None:
        monkeypatch.delenv('REFUSELESS_API_KEY')
    else:
        monkeypatch.setenv('REFUSELESS_API_KEY', refuseless_key)
    invoked = fake_opencode(monkeypatch, (FINISHED, None))
    douwebot_opencode_run.main()
    [call] = invoked
    assert_runs_on(call, OPENCODE_GO)
    assert review_env.read_text(encoding='utf-8') == 'engine=opencode\n'


@pytest.mark.parametrize(
    ('error', 'described'),
    [
        pytest.param(
            go_limit_error({'workspace': WORKSPACE, 'limitName': 'monthly'}),
            'error type provider.go-limit, status 429, monthly limit, retry after 120000 ms',
            id='monthly',
        ),
        pytest.param(
            go_limit_error({'limitName': 5}),
            'error type provider.go-limit, status 429, retry after 120000 ms',
            id='name-not-a-string',
        ),
        pytest.param(
            go_limit_error({'limitName': WORKSPACE}),
            'error type provider.go-limit, status 429, retry after 120000 ms',
            id='name-not-shaped-like-a-window',
        ),
        pytest.param(
            go_limit_error(None), 'error type provider.go-limit, status 429, retry after 120000 ms', id='no-metadata'
        ),
        pytest.param(
            {**go_limit_error({'limitName': 'weekly'}), 'retryAfterMs': '120000'},
            'error type provider.go-limit, status 429, weekly limit',
            id='retry-after-not-a-number',
        ),
        pytest.param(
            {**go_limit_error({'limitName': 'weekly'}), 'type': 'provider.quota'},
            'error type provider.quota, status 429',
            id='not-a-go-limit',
        ),
    ],
)
def test_go_limit_names_its_window_and_retry_after(
    review_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: dict[str, object],
    described: str,
) -> None:
    """A Go limit's job log names its window and retry-after only when each is shaped like one, never its workspace."""
    monkeypatch.delenv('REFUSELESS_API_KEY')
    fake_opencode(
        monkeypatch, ([REFUSED[0], {'type': 'error', 'error': error}], subprocess.CalledProcessError(1, 'opencode'))
    )
    with pytest.raises(subprocess.CalledProcessError):
        douwebot_opencode_run.main()
    assert capsys.readouterr().out == f'{GO_RUN_LOG} failed with {described}.\n'


@pytest.mark.parametrize(
    ('error', 'described'),
    [
        pytest.param(
            {'type': 'provider.auth', 'message': 'Invalid key', 'status': 401, 'response': {'body': 'Invalid key'}},
            'error type provider.auth, status 401',
            id='type-and-status',
        ),
        pytest.param({'type': 'unknown', 'message': 'Model not found'}, 'error type unknown', id='no-status'),
        pytest.param(
            {'type': 'provider.auth: Invalid key', 'status': 401},
            'no error type, status 401',
            id='type-not-shaped-like-opencodes',
        ),
        pytest.param(api_error('unknown', 1305), 'error type unknown, status 429, code 1305', id='numeric-code'),
        pytest.param(api_error('unknown', '1302: sk-key'), 'error type unknown, status 429', id='code-not-all-digits'),
        pytest.param(api_error('unknown', '1302130213'), 'error type unknown, status 429', id='code-too-long'),
        pytest.param(api_error('unknown', True), 'error type unknown, status 429', id='code-not-a-number'),
        pytest.param(
            {'type': 'unknown', 'status': 429, 'response': {'body': json.dumps({'message': 'x', 'code': '1300'})}},
            'error type unknown, status 429, code 1300',
            id='top-level-code',
        ),
        pytest.param(
            {'type': 'unknown', 'status': 429, 'response': {'body': json.dumps({'code': '1300: sk-key'})}},
            'error type unknown, status 429',
            id='top-level-code-not-all-digits',
        ),
        pytest.param(
            {'type': 'unknown', 'status': 429, 'response': {'body': json.dumps({'error': {}, 'code': '1300'})}},
            'error type unknown, status 429',
            id='error-object-without-code',
        ),
        pytest.param(
            {'type': 'unknown', 'status': 429, 'response': {'body': 'code 1302'}},
            'error type unknown, status 429',
            id='body-not-json',
        ),
    ],
)
def test_go_failure_after_refuseless_names_its_error_type(
    review_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: dict[str, object],
    described: str,
) -> None:
    """A failed second run fails the job and names its error type and status, never its message or body."""
    invoked = fake_opencode(
        monkeypatch,
        (QUOTA_REFUSED, subprocess.CalledProcessError(1, 'opencode')),
        ([REFUSED[0], {'type': 'error', 'error': error}], subprocess.CalledProcessError(1, 'opencode')),
    )
    with pytest.raises(subprocess.CalledProcessError):
        douwebot_opencode_run.main()
    assert_runs_on(invoked[1], OPENCODE_GO)
    assert review_env.read_text(encoding='utf-8') == ''
    assert capsys.readouterr().out == f'{QUOTA_LOG}\n{TO_GO_LOG}\n{GO_RUN_LOG} failed with {described}.\n'


# The example value `.github/workflows/AGENTS.md` gives for `PR_REVIEW_MODEL_CHAIN`, so the tests keep it valid.
HY4_CHAIN = (WORKFLOW.parent / 'AGENTS.md').read_text(encoding='utf-8').partition('```json\n')[2].partition('```')[0]
GO_DEEPSEEK = replace(OPENCODE_GO, declares_model=True)
GO_HY4 = replace(OPENCODE_GO, model='opencode-go/hy4-flash-free', declares_model=True)
ZEN_HY4 = replace(OPENCODE_ZEN_FREE, declares_model=True)


def review_on(
    review_env: Path,
    configured_chain: str,
    matrix_index: int = 0,
    attempts: list[douwebot_opencode_run.Attempt] | None = None,
    restart_errors: frozenset[str] = frozenset(),
) -> Provider:
    """Run the fallback chain with `configured_chain` and `matrix_index`, appending each run to `attempts`; return the
    provider that served."""
    _, provider = douwebot_opencode_run.run_with_fallback(
        lambda command, env, stream, _provider: subprocess.run(
            command, input='', text=True, cwd=review_env.parent, env=env, stdout=stream, check=True, timeout=None
        ),
        agent='reviewer',
        output=review_env.parent / 'review.ndjson',
        matrix_index=matrix_index,
        attempts=attempts,
        configured_chain=configured_chain,
        restart_errors=restart_errors,
    )
    return provider


def test_configured_chain_runs_each_link_in_order_and_zen_without_a_key(
    review_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exported: list[dict[str, object]],
) -> None:
    """Each configured link runs its entry's model, declared in its config, and Zen's free tier runs with no key.

    Each run's span names its model, so the two Go links tell apart.
    """
    refusal = subprocess.CalledProcessError(1, 'opencode')
    plan_refused = [REFUSED[0], {'type': 'error', 'error': {'type': 'provider.quota', 'status': 429}}]
    invoked = fake_opencode(
        monkeypatch,
        (REFUSED, refusal),
        (plan_refused, refusal),
        (REFUSED, refusal),
        (FINISHED, None),
    )
    assert review_on(review_env, HY4_CHAIN) == ZEN_HY4
    assert_runs_on(invoked[0], GO_DEEPSEEK)
    assert_runs_on(invoked[1], REFUSELESS)
    assert_runs_on(invoked[2], GO_HY4)
    assert_runs_on(invoked[3], ZEN_HY4)
    assert [span_attributes(span)['opencode_fallback.model'] for span in exported] == [
        link.model for link in (GO_DEEPSEEK, REFUSELESS, GO_HY4, ZEN_HY4)
    ]
    limit = 'failed with error type provider.go-limit, status 429, 5 hour limit, retry after 120000 ms.'
    go_hy4 = 'opencode-go/hy4-flash-free on OpenCode Go'
    zen = 'opencode/hy4-flash-free on the OpenCode Zen free tier'
    assert capsys.readouterr().out == (
        f'{GO_LIMIT_LOG}\n'
        f'opencode-go/deepseek-v4.1-flash refused the run before its first step; retrying on {REFUSELESS.model} on {REFUSELESS.plan}.\n'
        f'OpenCode run on {REFUSELESS.model} on {REFUSELESS.plan} failed with error type provider.quota, status 429.\n'
        f'{REFUSELESS.model} refused the run before its first step; retrying on {go_hy4}.\n'
        f'OpenCode run on {go_hy4} {limit}\n'
        f'opencode-go/hy4-flash-free refused the run before its first step; retrying on {zen}.\n'
        f'OpenCode run served by {zen}.\n'
    )


@pytest.mark.parametrize('kind', ['provider.free-limit', 'provider.quota', 'provider.rate-limit'])
def test_zen_free_tier_refusal_hands_the_run_on(review_env: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """A spent Zen free allowance, which OpenCode types `provider.free-limit`, a quota or a rate limit hands the run on."""
    zen_refused = [REFUSED[0], {'type': 'error', 'error': {'type': kind, 'status': 429}}]
    invoked = fake_opencode(monkeypatch, (zen_refused, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    chain = [
        {'model': 'opencode/hy4-flash-free', 'secret': None},
        {'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'},
    ]
    assert review_on(review_env, json.dumps(chain)) == REFUSELESS
    assert_runs_on(invoked[0], ZEN_HY4)
    assert_runs_on(invoked[1], REFUSELESS)


def test_zen_free_auth_refusal_hands_the_run_on(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Zen answers 403 `RegionError` for a model it does not serve here, which OpenCode types `provider.auth`.

    The free link sends no key of its own, so the refusal is about the model, not a key, and the next link serves.
    """
    region = [REFUSED[0], {'type': 'error', 'error': {'type': 'provider.auth', 'status': 403}}]
    invoked = fake_opencode(monkeypatch, (region, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    chain = [
        {'model': 'opencode/hy4-flash-free', 'secret': None},
        {'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'},
    ]
    assert review_on(review_env, json.dumps(chain)) == REFUSELESS
    assert_runs_on(invoked[0], ZEN_HY4)
    assert_runs_on(invoked[1], REFUSELESS)
    out = capsys.readouterr().out
    assert 'opencode/hy4-flash-free refused the run before its first step; retrying' in out
    assert '::warning::' not in out


@pytest.mark.parametrize(
    ('model', 'secret', 'events'),
    [
        pytest.param(GO_DEEPSEEK.model, 'OPENCODE_API_KEY', [REFUSED[0]], id='keyed-link'),
        pytest.param('opencode/hy4-flash-free', None, FINISHED, id='zen-after-a-step'),
    ],
)
def test_auth_error_stays_on_its_link(
    review_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    secret: str | None,
    events: list[dict[str, object]],
) -> None:
    """A keyed link's auth error means a wrong or missing key, and a Zen auth error after a step is not a refusal."""
    failed = [*events, {'type': 'error', 'error': {'type': 'provider.auth', 'status': 401}}]
    invoked = fake_opencode(monkeypatch, (failed, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    chain = [{'model': model, 'secret': secret}, {'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'}]
    with pytest.raises(subprocess.CalledProcessError):
        review_on(review_env, json.dumps(chain))
    assert len(invoked) == 1


def test_retired_model_hands_the_run_on(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A link whose model the provider has retired answers 410 before its first step, and the next link serves."""
    gone = [REFUSED[0], {'type': 'error', 'error': {'type': 'provider.invalid-request', 'status': 410}}]
    invoked = fake_opencode(monkeypatch, (gone, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    chain = [
        {'model': GO_HY4.model, 'secret': 'OPENCODE_API_KEY'},
        {'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'},
    ]
    assert review_on(review_env, json.dumps(chain)) == REFUSELESS
    assert_runs_on(invoked[0], GO_HY4)
    assert_runs_on(invoked[1], REFUSELESS)
    go_hy4 = f'{GO_HY4.model} on {GO_HY4.plan}'
    assert capsys.readouterr().out == (
        f'OpenCode run on {go_hy4} failed with error type provider.invalid-request, status 410.\n'
        f'{GO_HY4.model} is no longer served (status 410); retrying on {REFUSELESS.model} on {REFUSELESS.plan}.\n'
        f'OpenCode run served by {REFUSELESS.model} on {REFUSELESS.plan}.\n'
    )


def test_a_retired_model_after_a_step_ends_the_chain(review_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 410 after the run took steps is not a retired model refusing it, so the chain stops there."""
    gone_late = [*FINISHED, {'type': 'error', 'error': {'type': 'provider.invalid-request', 'status': 410}}]
    invoked = fake_opencode(monkeypatch, (gone_late, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    chain = [
        {'model': GO_HY4.model, 'secret': 'OPENCODE_API_KEY'},
        {'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'},
    ]
    with pytest.raises(subprocess.CalledProcessError):
        review_on(review_env, json.dumps(chain))
    assert len(invoked) == 1


REFUSELESS_THEN_GO = json.dumps(
    [
        {'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'},
        {'model': GO_DEEPSEEK.model, 'secret': 'OPENCODE_API_KEY'},
    ]
)


@pytest.mark.parametrize('status', [400, 404])
@pytest.mark.parametrize('before_step', [True, False], ids=['before-a-step', 'after-a-step'])
def test_refuseless_refusal_hands_the_run_on(
    review_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    before_step: bool,
    status: int,
) -> None:
    """Refuseless answering 400, or 404 for a model it no longer serves, restarts the run on the next link."""
    bad_request = {'type': 'error', 'error': {'type': 'provider.invalid-request', 'status': status}}
    failed = [REFUSED[0], bad_request] if before_step else [*FINISHED, bad_request]
    invoked = fake_opencode(monkeypatch, (failed, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    # `turn` picks the first link of a run, so pin it to Refuseless.
    monkeypatch.setenv('GITHUB_RUN_NUMBER', '0')
    assert review_on(review_env, REFUSELESS_THEN_GO) == GO_DEEPSEEK
    assert_runs_on(invoked[0], REFUSELESS)
    assert_runs_on(invoked[1], GO_DEEPSEEK)
    go = f'{GO_DEEPSEEK.model} on {GO_DEEPSEEK.plan}'
    assert capsys.readouterr().out == (
        f'{REFUSELESS_LOG} failed with error type provider.invalid-request, status {status}.\n'
        f'{REFUSELESS.model} refused the run with a {status}; restarting the run on {go}.\n'
        f'OpenCode run served by {go}.\n'
    )


def test_a_go_400_ends_the_chain(review_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only Refuseless's 400 reads as a refusal the next link may serve."""
    bad_request = [*FINISHED, {'type': 'error', 'error': {'type': 'provider.invalid-request', 'status': 400}}]
    invoked = fake_opencode(monkeypatch, (bad_request, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    chain = [
        {'model': GO_DEEPSEEK.model, 'secret': 'OPENCODE_API_KEY'},
        {'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'},
    ]
    monkeypatch.setenv('GITHUB_RUN_NUMBER', '0')
    with pytest.raises(subprocess.CalledProcessError):
        review_on(review_env, json.dumps(chain))
    assert len(invoked) == 1


def test_a_refuseless_400_of_another_type_ends_the_chain(review_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a 400 that OpenCode types `provider.invalid-request` restarts a Refuseless run."""
    other = [*FINISHED, {'type': 'error', 'error': {'type': 'unknown', 'status': 400}}]
    invoked = fake_opencode(monkeypatch, (other, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    monkeypatch.setenv('GITHUB_RUN_NUMBER', '0')
    with pytest.raises(subprocess.CalledProcessError):
        review_on(review_env, REFUSELESS_THEN_GO)
    assert len(invoked) == 1


def test_a_410_of_another_type_ends_the_chain(review_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a 410 that OpenCode types `provider.invalid-request` reads as a model the provider no longer serves."""
    other = [REFUSED[0], {'type': 'error', 'error': {'type': 'provider.internal', 'status': 410}}]
    invoked = fake_opencode(monkeypatch, (other, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    chain = [{'model': GO_HY4.model, 'secret': 'OPENCODE_API_KEY'}, {'model': ZEN_HY4.model, 'secret': None}]
    with pytest.raises(subprocess.CalledProcessError):
        review_on(review_env, json.dumps(chain))
    assert len(invoked) == 1


def test_refuseless_rate_limit_after_a_step_restarts_the_review_on_the_next_link(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Refuseless link that rate-limits the review after it took steps hands the review to the next link.

    The restart is its own attempt, and its log line tells it from a refusal before the first step.
    """
    invoked = fake_opencode(
        monkeypatch, (RATE_LIMITED_AFTER_A_STEP, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None)
    )
    attempts: list[douwebot_opencode_run.Attempt] = []
    chain = [{'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'}, {'model': ZEN_HY4.model, 'secret': None}]
    assert review_on(review_env, json.dumps(chain), attempts=attempts) == ZEN_HY4
    assert_runs_on(invoked[0], REFUSELESS)
    assert_runs_on(invoked[1], ZEN_HY4)
    assert [(attempt.provider, attempt.error_type, attempt.code, attempt.finished) for attempt in attempts] == [
        (REFUSELESS, 'provider.rate-limit', '1302', True),
        (ZEN_HY4, None, None, None),
    ]
    zen = f'{ZEN_HY4.model} on {ZEN_HY4.plan}'
    assert capsys.readouterr().out == (
        f'OpenCode run on {REFUSELESS.model} on {REFUSELESS.plan} failed with error type provider.rate-limit, status 429, code 1302.\n'
        f'{REFUSELESS.model} rate-limited the run after it took steps; restarting the run on {zen}.\n'
        f'OpenCode run served by {zen}.\n'
    )


MISTRAL_LOG = f'Vibe run on {MISTRAL.model} on {MISTRAL.plan}'
MISTRAL_THEN_REFUSELESS = json.dumps(
    [{'model': MISTRAL.model, 'secret': 'MISTRAL_API_KEY'}, {'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'}]
)


def assert_vibe_runs(launch: VibeLaunch, model: str, key: str = 'mistral-key') -> None:
    """The Vibe run names `model` in its own config, enables only `read_file`, approves nothing, loads nothing from the
    checkout, sends no telemetry, and holds only the Mistral key."""
    args = launch.args
    name = model.partition('/')[2]
    # DeepSeek V4.1 Flash on Mistral reasons only when asked to, so its runs ask for high effort.
    thinking = {'thinking': 'high'} if name == 'deepseek-v4-1-flash-1017' else {}
    assert args[: args.index('--enabled-tools')] == [
        'vibe',
        '--prompt',
        '--output',
        'streaming',
        '--output-dir',
        f'{launch.env["VIBE_HOME"]}/run',
        '--system-prompt-file',
        f'{launch.env["VIBE_HOME"]}/system-prompt.md',
    ]
    assert [args[index + 1] for index, arg in enumerate(args) if arg == '--enabled-tools'] == ['read_file']
    assert not {'--trust', '--add-dir', '--auto-approve', '--yolo', '--approval-policy', '--agent'} & set(args)
    assert args[args.index('--model') + 1] == 'review'
    assert launch.config == {
        'active_model': 'review',
        'enable_telemetry': False,
        'enable_update_checks': False,
        'enable_auto_update': False,
        'enable_model_catalog': False,
        'enable_builtin_models': False,
        'enable_connectors': False,
        'enable_mcp': False,
        'enable_subagents': False,
        'enable_background_processes': False,
        'enable_pr_monitoring': False,
        'enable_notifications': False,
        'outside_workdir': 'deny',
        'include_commit_signature': False,
        'include_project_context': False,
        'experiments': {'enable': False},
        'session_logging': {'generate_titles': False},
        'models': [{'name': name, 'provider': 'mistral', 'alias': 'review', **thinking}],
    }
    assert 'read_file' in launch.system_prompt
    assert launch.env == {
        'HOME': str(Path(launch.env['VIBE_HOME']).parent),
        'PATH': os.environ['PATH'],
        'VIBE_HOME': launch.env['VIBE_HOME'],
        'MISTRAL_API_KEY': key,
    }


def test_vibe_link_serves_a_configured_chain(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Mistral link runs on Vibe with the entry's model, and its usage comes from Vibe's export."""
    vibe: list[VibeLaunch] = []
    fake_opencode(monkeypatch, VibeRun([VIBE_READ, VIBE_ANSWER], vibe_export(2)), vibe=vibe)
    attempts: list[douwebot_opencode_run.Attempt] = []
    chain = json.dumps([{'model': 'mistral/devstral-3', 'secret': 'MISTRAL_API_KEY'}])
    assert review_on(review_env, chain, attempts=attempts) == replace(
        MISTRAL, model='mistral/devstral-3', declares_model=True
    )
    assert_vibe_runs(vibe[0], 'mistral/devstral-3')
    assert (attempts[0].steps, attempts[0].tokens) == (2, 35)
    assert capsys.readouterr().out == f'Vibe run served by mistral/devstral-3 on {MISTRAL.plan}.\n'


def test_configured_chain_runs_a_second_mistral_subscription_with_its_own_key(
    review_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vibe reads the second subscription's key as `MISTRAL_API_KEY`, in place of the first's."""
    monkeypatch.setenv('MISTRAL_API_KEY_2', 'mistral-key-2')
    vibe: list[VibeLaunch] = []
    fake_opencode(monkeypatch, VibeRun([VIBE_READ, VIBE_ANSWER], vibe_export(2)), vibe=vibe)
    chain = json.dumps([{'model': MISTRAL.model, 'secret': 'MISTRAL_API_KEY_2'}])
    assert review_on(review_env, chain) == replace(MISTRAL_2, declares_model=True)
    assert_vibe_runs(vibe[0], MISTRAL.model, 'mistral-key-2')


@pytest.mark.parametrize(
    ('status', 'code', 'kind'),
    [
        pytest.param(402, '2304', 'provider.quota', id='vibe-budget'),
        pytest.param(429, '1300', 'provider.rate-limit', id='rate-limit'),
        pytest.param(429, '3505', 'provider.rate-limit', id='capacity'),
    ],
)
def test_mistral_refusal_hands_the_run_on(
    review_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int,
    code: str,
    kind: str,
) -> None:
    """A spent Vibe budget, or a Mistral 429 that outlasted Vibe's retries, hands the run to the next link.

    The job log types the failure as OpenCode types the same status, and names Mistral's code from Vibe's journal.
    """
    vibe: list[VibeLaunch] = []
    refused = VibeRun(
        [],
        vibe_export(1, 'infrastructure_failure'),
        vibe_failure(status, code),
        subprocess.CalledProcessError(2, 'vibe'),
    )
    invoked = fake_opencode(monkeypatch, refused, (FINISHED, None), vibe=vibe)
    assert review_on(review_env, MISTRAL_THEN_REFUSELESS) == REFUSELESS
    assert_vibe_runs(vibe[0], MISTRAL.model)
    assert_runs_on(invoked[0], REFUSELESS)
    assert capsys.readouterr().out == (
        f'{MISTRAL_LOG} failed with error type {kind}, status {status}, code {code}.\n'
        f'{MISTRAL.model} refused the run before its first step; retrying on {REFUSELESS.model} on {REFUSELESS.plan}.\n'
        f'OpenCode run served by {REFUSELESS.model} on {REFUSELESS.plan}.\n'
    )


def test_mistral_rate_limit_after_a_step_restarts_the_review(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Mistral 429 that outlasted Vibe's retries after the run took steps restarts the run on the next link."""
    refusal = subprocess.CalledProcessError(2, 'vibe')
    capacity = VibeRun([VIBE_READ], vibe_export(2, 'infrastructure_failure'), vibe_failure(429, '3505'), refusal)
    fake_opencode(monkeypatch, capacity, (FINISHED, None), vibe=[])
    assert review_on(review_env, MISTRAL_THEN_REFUSELESS) == REFUSELESS
    assert capsys.readouterr().out == (
        f'{MISTRAL_LOG} failed with error type provider.rate-limit, status 429, code 3505.\n'
        f'{MISTRAL.model} rate-limited the run after it took steps; restarting the run on {REFUSELESS.model} on {REFUSELESS.plan}.\n'
        f'OpenCode run served by {REFUSELESS.model} on {REFUSELESS.plan}.\n'
    )


@pytest.mark.parametrize(
    ('status', 'code', 'described'),
    [
        pytest.param(401, '3001', 'no error type, status 401, code 3001', id='rejected-key'),
        pytest.param(503, '3000', 'error type provider.internal, status 503, code 3000', id='server-error'),
        pytest.param(None, None, 'error type provider.transport', id='transport'),
    ],
)
def test_other_mistral_failures_fail_the_review(
    review_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int | None,
    code: str | None,
    described: str,
) -> None:
    """A rejected key is no refusal another link can serve past, and only `PR Review Checks` restarts a run after a
    server or transport failure, so each fails the run on the Mistral link here."""
    failed = VibeRun([], vibe_export(1, 'infrastructure_failure'), vibe_failure(status, code))
    vibe: list[VibeLaunch] = []
    invoked = fake_opencode(monkeypatch, replace(failed, error=subprocess.CalledProcessError(2, 'vibe')), vibe=vibe)
    with pytest.raises(subprocess.CalledProcessError):
        review_on(review_env, MISTRAL_THEN_REFUSELESS)
    assert (len(vibe), len(invoked)) == (1, 0)
    assert capsys.readouterr().out == f'{MISTRAL_LOG} failed with {described}.\n'


SECOND_REFUSELESS = replace(REFUSELESS, secret_variable='REFUSELESS_API_KEY_2', plan='a second Refuseless')


@pytest.mark.parametrize(
    ('run_number', 'matrix_index', 'first'),
    [
        ('3188', 0, REFUSELESS),
        ('3188', 1, SECOND_REFUSELESS),
        ('3188', 2, REFUSELESS),
        ('3189', 0, SECOND_REFUSELESS),
        ('3189', 1, REFUSELESS),
    ],
)
def test_configured_chain_alternates_consecutive_links_on_one_model(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, run_number: str, matrix_index: int, first: Provider
) -> None:
    """Consecutive links on one model rotate with the run number plus the run's place in its job matrix."""
    monkeypatch.setitem(douwebot_opencode_run.CHAIN_LINKS, ('refuseless', 'REFUSELESS_API_KEY_2'), SECOND_REFUSELESS)
    monkeypatch.setenv('REFUSELESS_API_KEY_2', 'refuseless-key-2')
    monkeypatch.setenv('GITHUB_RUN_NUMBER', run_number)
    accounts = [
        {'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'},
        {'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY_2'},
    ]
    invoked = fake_opencode(monkeypatch, (FINISHED, None))
    assert review_on(review_env, json.dumps(accounts), matrix_index) == replace(first, declares_model=True)
    assert_runs_on(invoked[0], replace(first, declares_model=True))


def test_configured_chain_runs_a_second_go_subscription_with_its_own_key(
    review_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenCode reads the second subscription's key as `OPENCODE_API_KEY`, in place of the first's."""
    monkeypatch.setenv('OPENCODE_API_KEY_2', 'go-key-2')
    invoked = fake_opencode(monkeypatch, (FINISHED, None))
    second = replace(OPENCODE_GO_2, declares_model=True)
    chain = json.dumps([{'model': OPENCODE_GO.model, 'secret': 'OPENCODE_API_KEY_2'}])
    assert review_on(review_env, chain) == second
    assert_runs_on(invoked[0], second)


def test_only_the_refuseless_link_declares_its_provider() -> None:
    """Refuseless's run does not depend on the catalog OpenCode fetches; every other link declares only its model."""
    for link in douwebot_opencode_run.CHAIN_LINKS.values():
        config = read_only_config(agent='reviewer', provider=replace(link, declares_model=True))
        providers = TypeAdapter(dict[str, dict[str, object]]).validate_python(config['providers'])
        if link.name != 'refuseless':
            assert list(providers[link.name]) == ['models']
            continue
        assert providers == {
            'refuseless': {
                'package': '@opencode/ai/providers/openai-compatible',
                'env': ['REFUSELESS_API_KEY'],
                'settings': {'baseURL': 'https://api.refuseless.com/v1'},
                'models': {'deepseek-v4.1-flash-fast': {}},
            }
        }


def test_refuseless_declares_the_key_variable_its_link_reads() -> None:
    """The declared `env` follows the link's `key_variable`, the variable the run is given its key in."""
    link = replace(REFUSELESS, key_variable='REFUSELESS_KEY_2')
    config = read_only_config(agent='reviewer', provider=link)
    providers = TypeAdapter(dict[str, dict[str, object]]).validate_python(config['providers'])
    assert providers['refuseless']['env'] == ['REFUSELESS_KEY_2']


@pytest.mark.parametrize(
    ('events', 'kind', 'status'),
    [
        pytest.param([REFUSED[0]], 'provider.quota', 402, id='spent'),
        pytest.param([REFUSED[0]], 'provider.rate-limit', 429, id='rate-limited'),
        pytest.param(FINISHED, 'provider.quota', 402, id='spent-after-a-step'),
        pytest.param(FINISHED, 'provider.rate-limit', 429, id='rate-limited-after-a-step'),
    ],
)
def test_refuseless_link_hands_the_run_on_with_its_own_key(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, events: list[dict[str, object]], kind: str, status: int
) -> None:
    """A spent or rate-limited Refuseless link hands the run to the next link, before or after it took steps."""
    failed = [*events, {'type': 'error', 'error': {'type': kind, 'status': status}}]
    invoked = fake_opencode(monkeypatch, (failed, subprocess.CalledProcessError(1, 'opencode')), (FINISHED, None))
    chain = [{'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'}, {'model': ZEN_HY4.model, 'secret': None}]
    # Only a caller that passes `restart_errors` restarts a run after a quota spent mid-run.
    restart_errors = douwebot_opencode_run.RESTART_ERRORS
    assert review_on(review_env, json.dumps(chain), restart_errors=restart_errors) == ZEN_HY4
    assert_runs_on(invoked[0], REFUSELESS)
    assert_runs_on(invoked[1], ZEN_HY4)


INVALID_CHAIN_WARNING = (
    '::warning::The `PR_REVIEW_MODEL_CHAIN` variable is invalid or names no secret that is set, so this run uses the '
    'default chain; see `.github/workflows/AGENTS.md` for its format.'
)


def test_configured_chain_leaves_out_a_link_without_its_key(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A link whose secret is empty is left out, even Go's, and a chain with no link left runs the default chain."""
    monkeypatch.setenv('OPENCODE_API_KEY', '')
    monkeypatch.delenv('REFUSELESS_API_KEY')
    invoked = fake_opencode(monkeypatch, (FINISHED, None), (FINISHED, None))
    assert review_on(review_env, HY4_CHAIN) == ZEN_HY4
    assert_runs_on(invoked[0], ZEN_HY4)
    assert INVALID_CHAIN_WARNING not in capsys.readouterr().out
    monkeypatch.setenv('OPENCODE_API_KEY', 'go-key')
    assert (
        review_on(review_env, json.dumps([{'model': REFUSELESS.model, 'secret': 'REFUSELESS_API_KEY'}])) == OPENCODE_GO
    )
    assert_runs_on(invoked[1], OPENCODE_GO)
    assert capsys.readouterr().out.splitlines()[0] == INVALID_CHAIN_WARNING


@pytest.mark.parametrize(
    'entries',
    [
        pytest.param('sk-live-pasted-key', id='not-json'),
        pytest.param([], id='empty'),
        pytest.param({'model': 'opencode/hy4-flash-free', 'secret': None}, id='not-a-list'),
        pytest.param([{'model': 'opencode/hy4-flash-free'}], id='no-secret-field'),
        pytest.param([{'model': 'opencode/hy4-flash-free', 'secret': None, 'key': 'x'}], id='extra-field'),
        pytest.param([{'model': 'hy4-flash-free', 'secret': None}], id='no-provider'),
        pytest.param([{'model': 'opencode/Hy4 Flash', 'secret': None}], id='model-shape'),
        pytest.param([{'model': 'openrouter/hy4', 'secret': 'OPENCODE_API_KEY'}], id='unknown-provider'),
        pytest.param(
            [{'model': 'opencode-go/hy4-flash-free', 'secret': 'REFUSELESS_API_KEY'}], id='another-providers-key'
        ),
        pytest.param([{'model': REFUSELESS.model, 'secret': 'OPENCODE_API_KEY'}], id='go-key-to-refuseless'),
        pytest.param([{'model': 'opencode-go/hy4-flash-free', 'secret': 'GH_TOKEN'}], id='unlisted-secret'),
        pytest.param([{'model': 'opencode-go/hy4-flash-free', 'secret': None}], id='keyless-go'),
        pytest.param([{'model': REFUSELESS.model, 'secret': None}], id='keyless-refuseless'),
        pytest.param([{'model': 'opencode/hy4-flash-free', 'secret': 'OPENCODE_API_KEY'}], id='keyed-zen'),
        pytest.param([{'model': MISTRAL.model, 'secret': None}], id='keyless-mistral'),
        pytest.param([{'model': MISTRAL.model, 'secret': 'OPENCODE_API_KEY'}], id='go-key-to-mistral'),
        pytest.param([{'model': REFUSELESS.model, 'secret': 'MISTRAL_API_KEY'}], id='mistral-key-to-refuseless'),
    ],
)
def test_invalid_configured_chain_runs_the_default_chain(
    review_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], entries: object
) -> None:
    """An entry that is not a known provider with a secret it accepts warns, without the value, and changes nothing."""
    value = entries if isinstance(entries, str) else json.dumps(entries)
    invoked = fake_opencode(monkeypatch, (FINISHED, None))
    assert review_on(review_env, value) == REFUSELESS
    assert_runs_on(invoked[0], REFUSELESS)
    out = capsys.readouterr().out
    assert out.splitlines()[0] == INVALID_CHAIN_WARNING
    assert value not in out


def classifier_answer(text: str) -> list[dict[str, object]]:
    """The events of a completed OpenCode run whose final message is `text`."""
    return [
        {'type': 'text', 'part': {'messageID': 'msg_1', 'text': text}},
        {'type': 'step_finish', 'part': {'messageID': 'msg_1', 'reason': 'stop'}},
    ]


@pytest.fixture
def classify_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stage the prefetched context and the `Category Classify (OpenCode)` environment; return the job's output file."""
    runner_temp = tmp_path / 'runner-temp'
    (runner_temp / 'category-context').mkdir(parents=True)
    workflow = yaml.load(WORKFLOW.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    steps = workflow['jobs']['category-classify-opencode']['steps']
    github_output = tmp_path / 'github-output'
    github_output.touch()
    monkeypatch.setenv('RUNNER_TEMP', str(runner_temp))
    monkeypatch.setenv('GITHUB_OUTPUT', str(github_output))
    monkeypatch.setenv(
        'CLASSIFY_PROMPT', next(step['env']['CLASSIFY_PROMPT'] for step in steps if step.get('id') == 'classify')
    )
    monkeypatch.setenv('OPENCODE_API_KEY', 'go-key')
    monkeypatch.setenv('REFUSELESS_API_KEY', 'refuseless-key')
    monkeypatch.setenv('GITHUB_RUN_NUMBER', '3188')
    monkeypatch.setenv('GH_TOKEN', 'fake-github-token')
    monkeypatch.delenv('LOGFIRE_TOKEN', raising=False)
    return github_output


def test_classifier_reads_only_the_prefetched_context(
    classify_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenCode gets the Claude prompt, runs in the prefetched context without GitHub credentials, and sets the output."""
    invoked = fake_opencode(monkeypatch, (classifier_answer('{"category": "chore"}'), None))
    category_classify_opencode.main()
    [call] = invoked
    assert_runs_on(call, REFUSELESS)
    assert call.args[call.args.index('--agent') + 1] == 'classifier'
    assert call.cwd == tmp_path / 'runner-temp' / 'category-context'
    workflow = yaml.load(WORKFLOW.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    claude = next(step for step in workflow['jobs']['category-classify']['steps'] if step.get('id') == 'classify')
    assert call.input == claude['with']['prompt'] + category_classify_opencode.TOOL_GUIDANCE
    assert classify_env.read_text(encoding='utf-8') == 'category=chore\n'


@pytest.mark.parametrize(
    'text',
    [
        pytest.param('The PR fixes a crash.\n```json\n{"category": "bug"}\n```', id='fenced'),
        pytest.param('The PR fixes `f"{x}"`.\n\n{"category": "bug"}', id='prose-before-bare-json'),
    ],
)
def test_classifier_reads_an_answer_after_prose(classify_env: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    """Prose before the JSON object, bare or fenced, passes, as it does for `PR Review Checks`."""
    fake_opencode(monkeypatch, (classifier_answer(text), None))
    category_classify_opencode.main()
    assert classify_env.read_text(encoding='utf-8') == 'category=bug\n'


@pytest.mark.parametrize(
    ('events', 'reason'),
    [
        pytest.param(classifier_answer('{"category": "refactor"}'), 'validation failed: literal_error', id='unknown'),
        pytest.param(
            classifier_answer('{"category": "bug", "reason": "fixes a crash"}'),
            'validation failed: extra_forbidden',
            id='extra-field',
        ),
        pytest.param(
            classifier_answer('The category is bug.'),
            'validation failed: json_invalid (expected value at line 1 column 1)',
            id='prose',
        ),
        pytest.param(REFUSED[:1], 'OpenCode review did not complete', id='incomplete'),
    ],
)
def test_classifier_rejects_any_other_answer(
    classify_env: Path, monkeypatch: pytest.MonkeyPatch, events: list[dict[str, object]], reason: str
) -> None:
    """Only one allowed category and nothing else reaches `category-apply`; the job log names why, never the text."""
    fake_opencode(monkeypatch, (events, None))
    with pytest.raises(SystemExit) as raised:
        category_classify_opencode.main()
    assert raised.value.code == f'OpenCode returned an invalid category: {reason}'
    assert classify_env.read_text(encoding='utf-8') == ''
