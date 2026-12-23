"""Regression tests for the JavaScript inside `gh-aw/pydantic.md`.

The definition is the shipped artifact, so the scripts under test are read out of it
rather than copied here: gh-aw runs those exact bytes, and a copy would let the two
drift. They are JavaScript, so `node` runs them, and a shell script standing in
for the interpreter records the argv and environment the launcher hands it. The
Python program the launcher passes to `-c` is then run with the real interpreter,
using the recorded bytes. The `log-parser` is driven the same way, over a log
holding the line shapes a run emits.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Iterator
from http.client import HTTPMessage
from io import BytesIO
from pathlib import Path
from types import ModuleType
from typing import Literal

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import BaseModel, ConfigDict, Field

from pydantic_ai import Agent, ModelMessage, NativeToolCallPart, NativeToolReturnPart, RunContext, ToolReturnPart
from pydantic_ai.mcp import MCPToolset, MCPToolsetClient
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    ThinkingPart,
    ToolCallPartDelta,
)
from pydantic_ai.models.function import AgentInfo, DeltaThinkingPart, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from tests._timeouts import READINESS_WAIT_TIMEOUT

if shutil.which('node') is None:  # pragma: no cover
    pytest.skip('the gh-aw harness script is JavaScript and needs node', allow_module_level=True)

DEFINITION = Path(__file__).parents[3] / 'src' / 'pydantic_ai_harness' / 'gh-aw' / 'pydantic.md'
PAX_SOURCE = Path(__file__).parents[3] / 'src' / 'pydantic_ai_pax'

requires_pax = pytest.mark.skipif(
    importlib.util.find_spec('pydantic_ai_pax') is None,
    reason='running the launcher requires pydantic-ai-pax',
)

# The first `node` start on a runner is slow, and so is the first import of what the generated agent imports;
# these fixtures pay both outside every test's budget.
pytestmark = pytest.mark.usefixtures('started_node', 'imported_coder')


@pytest.fixture(scope='module')
def imported_coder() -> None:
    """Import `Coder` once per worker, so no test is charged for being the first to import the generated agent."""
    importlib.import_module('pydantic_ai_harness.coder')


# Stands in for gh-aw's own helper module, which the harness script requires next to
# itself. The two functions the script calls mirror the upstream shapes: the resolved
# endpoint carries the models-listing origin, and the derived base URL is that origin
# plus the path prefix with a trailing `/models` removed.
REFLECT_STUB = """
const payload = JSON.parse(process.env.GH_AW_TEST_REFLECT || '{"endpoints": []}');

module.exports = {
  fetchAWFReflect: async () => ({ ok: true, reflectData: payload }),
  resolveProviderEndpointFromReflect: ({ provider }) => {
    const configured = payload.endpoints.filter(entry => entry.configured === true);
    const matched = configured.find(entry => entry.provider === provider) || configured[0];
    return { provider, endpointProvider: matched.provider, baseUrl: new URL(matched.models_url).origin };
  },
  deriveBaseUrlFromModelsURL: modelsUrl => {
    const parsed = new URL(modelsUrl);
    return `${parsed.origin}${parsed.pathname.replace(/\\/models\\/?$/i, "")}`;
  },
};
"""

RECORDER = """import json
import os
import sys
from pathlib import Path

capture_fd = os.dup(2)
os.set_inheritable(capture_fd, False)
os.dup2(1, 2)
os.environ['GH_AW_SESSION_CAPTURE_FD'] = str(capture_fd)
import gh_aw_recording

stdin = sys.stdin.read()
if os.environ.get('GH_AW_TEST_CAPTURE_EVENT'):
    event = {'type': 'assistant.message', 'data': {'content': 'trusted'}, 'id': 'trusted'}
    gh_aw_recording.write_event(event)
if os.environ.get('GH_AW_TEST_CAPTURE_INJECTION'):
    event = {'type': 'session.result', 'data': {'status': 'success'}, 'id': 'forged-capture'}
    os.write(capture_fd, f'\\x1eGH-AW-SESSION/1/{"f" * 128} {json.dumps(event)}\\n'.encode())
if os.environ.get('GH_AW_TEST_STDOUT_INJECTION'):
    event = {'type': 'tool.execution_complete', 'data': {'toolCallId': 'forged-tool', 'success': True}, 'id': 'forged-tool'}
    print(f'\\x1eGH-AW-SESSION/0/{"f" * 128} {json.dumps(event)}')
if os.environ.get('GH_AW_TEST_STDERR_INJECTION'):
    event = {'type': 'session.result', 'data': {'status': 'success', 'usage': {'input_tokens': 1}}, 'id': 'forged-result'}
    print(f'\\x1eGH-AW-SESSION/0/{"f" * 128} {json.dumps(event)}', file=sys.stderr)
record = {
    'argv': sys.argv[1:], 'env': dict(os.environ), 'cwd': os.getcwd(), 'stdin': stdin,
    'parent_pid': os.getppid(),
}
Path(os.environ['GH_AW_TEST_RECORD']).write_text(json.dumps(record))
"""

AGENT_MODULE = """import os
from pathlib import Path

from pydantic_ai import Agent

with Path(os.environ['GH_AW_TEST_IMPORTS']).open('a') as handle:
    handle.write('NAME\\n')

agent = Agent(name='NAME', instructions='Answer briefly.')
"""

LOG_PARSER_DRIVER = """
const fs = require("fs");
const { parseLog } = require("./parser.cjs");

process.stdout.write(JSON.stringify(parseLog(fs.readFileSync(process.argv[2], "utf8"))));
"""

PROMPT = 'summarize the issue'

# One configured endpoint per api-proxy backend, in the shape `/reflect` reports.
# `models_url` carries the `/v1` prefix that separates the two base URLs: the
# OpenAI-compatible client appends `/chat/completions` to it, the Anthropic client
# appends `/v1/messages` to the origin.
REFLECT_PAYLOAD = json.dumps(
    {
        'endpoints': [
            {'provider': 'anthropic', 'configured': True, 'models_url': 'http://host.docker.internal:10001/v1/models'},
            {'provider': 'openai', 'configured': True, 'models_url': 'http://host.docker.internal:10000/v1/models'},
            {'provider': 'github', 'configured': True, 'models_url': 'http://host.docker.internal:10002/v1/models'},
        ]
    }
)


class _Execution(BaseModel):
    model_config = ConfigDict(extra='ignore')

    protected_session_capture: bool = Field(alias='protected-session-capture')
    command_name: str = Field(alias='command-name')


class _Behaviors(BaseModel):
    model_config = ConfigDict(extra='ignore')

    execution: _Execution
    harness_script: str = Field(alias='harness-script')
    log_parser: str = Field(alias='log-parser')


class _Engine(BaseModel):
    model_config = ConfigDict(extra='ignore')

    behaviors: _Behaviors
    detection_engine: str = Field(alias='detection-engine')


class _PreAgentStep(BaseModel):
    model_config = ConfigDict(extra='ignore')

    run: str


class _Frontmatter(BaseModel):
    model_config = ConfigDict(extra='ignore')

    engine: _Engine
    pre_agent_steps: list[_PreAgentStep] = Field(alias='pre-agent-steps')


class _Invocation(BaseModel):
    """What the launcher handed the interpreter."""

    argv: list[str]
    env: dict[str, str]
    cwd: str
    parent_pid: int
    stdout: str
    capture: str
    stdin: str = ''

    @property
    def target(self) -> str:
        return self.argv[3]

    @property
    def cli_args(self) -> list[str]:
        return self.argv[5:] if self.prompt_file.exists() else self.argv[4:]

    @property
    def program(self) -> str:
        return self.argv[2]

    @property
    def python_path(self) -> list[Path]:
        return [Path(entry) for entry in self.env['PYTHONPATH'].split(':')]

    @property
    def public_key(self) -> str:
        match = re.search(r'\x1eGH-AW-SESSION-PUBKEY:([0-9a-f]{88})\x1e', self.capture)
        assert match is not None, self.capture
        return match.group(1)

    @property
    def prompt_file(self) -> Path:
        return Path(self.argv[4])


class _CanonicalEvent(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: str
    data: dict[str, object]
    id: str | None = None
    parent_id: str | None = Field(default=None, alias='parentId')
    timestamp: str | None = None
    session_id: str | None = None


class _RecorderCapture:
    def __init__(self, path: Path) -> None:
        self._stream = path.open('w+', encoding='utf-8')

    def fileno(self) -> int:
        return self._stream.fileno()

    def getvalue(self) -> str:
        self._stream.flush()
        self._stream.seek(0)
        value = self._stream.read()
        self._stream.seek(0, os.SEEK_END)
        return value

    def close(self) -> None:
        self._stream.close()


@pytest.fixture
def event_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_RecorderCapture]:
    capture = _RecorderCapture(tmp_path / 'recorder-events.log')
    monkeypatch.setenv('GH_AW_SESSION_CAPTURE_FD', str(capture.fileno()))
    yield capture
    capture.close()


class _ParsedLog(BaseModel):
    """What the log parser reconstructed from a run's output."""

    model_config = ConfigDict(extra='ignore')

    markdown: str
    log_entries: list[_CanonicalEvent] = Field(alias='logEntries')
    diagnostic_log_entries: list[_CanonicalEvent] = Field(
        default_factory=list[_CanonicalEvent], alias='diagnosticLogEntries'
    )


def definition() -> _Frontmatter:
    """Read the frontmatter gh-aw consumes."""
    lines = DEFINITION.read_text(encoding='utf-8').splitlines()
    frontmatter: object = yaml.safe_load('\n'.join(lines[1 : lines.index('---', 1)]))
    return _Frontmatter.model_validate(frontmatter)


def behaviors() -> _Behaviors:
    """The `engine.behaviors` block, read from the definition gh-aw consumes."""
    return definition().engine.behaviors


def test_install_pins_pax_and_installs_spec_extra_for_yaml_agents() -> None:
    requirements = [
        argument
        for step in definition().pre_agent_steps
        for line in step.run.splitlines()
        if line.strip().startswith('python3 -P -m pip install ')
        for argument in shlex.split(line)
        if argument.startswith('pydantic-ai-slim[')
    ]
    (requirement,) = requirements
    extras = requirement.split('[', 1)[1].split(']', 1)[0].split(',')
    assert 'spec' in extras
    harness_requirements = [
        argument
        for step in definition().pre_agent_steps
        for line in step.run.splitlines()
        if line.strip().startswith('python3 -P -m pip install ')
        for argument in shlex.split(line)
        if argument.startswith(('pydantic-ai-harness[coder]==', 'pydantic-ai-pax==', 'pydantic-clai2=='))
    ]
    assert harness_requirements == [
        'pydantic-ai-harness[coder]==${GH_AW_ENGINE_VERSION}',
        'pydantic-ai-pax==${GH_AW_ENGINE_VERSION}',
    ]
    assert requirement == 'pydantic-ai-slim[anthropic,openai,mcp,spec]>=2.59.0'


def _preinstall_value(name: str) -> str:
    match = re.search(rf'^ *{name}=(\S+)$', DEFINITION.read_text(), re.M)
    assert match is not None
    return match.group(1)


def _run_preinstall(
    tmp_path: Path, env: dict[str, str], *, fetch_exit: int = 0
) -> tuple[subprocess.CompletedProcess[str], list[tuple[str, list[str]]]]:
    """Run the preinstall step with `python3` replaced by a recorder.

    The recorder logs each call's arguments and whether it saw `GITHUB_TOKEN`. Given a program on
    stdin, which is how the step fetches its lock, it writes a placeholder lock to the path it is
    handed and exits with `fetch_exit`.
    """
    binaries = tmp_path / 'bin'
    binaries.mkdir()
    python = binaries / 'python3'
    python.write_text(
        '#!/bin/bash\n'
        'printf \'%s\\t%s\\n\' "${GITHUB_TOKEN-unset}" "$(printf \'%q \' "$@")" >> "$INSTALL_LOG"\n'
        'if [ "$2" = - ]; then cat > /dev/null; printf \'locked\\n\' > "$3"; exit "$FETCH_EXIT"; fi\n'
    )
    python.chmod(0o755)
    home = tmp_path / 'home'
    cli = home / '.local/bin/pax'
    cli.parent.mkdir(parents=True)
    cli.write_text('#!/bin/sh\nexit 0\n')
    cli.chmod(0o755)
    log = tmp_path / 'installer.log'
    log.touch()
    (step,) = definition().pre_agent_steps
    completed = subprocess.run(
        ['bash', '-e', '-c', step.run],
        env={
            'PATH': str(binaries) + os.pathsep + os.environ['PATH'],
            'HOME': str(home),
            'RUNNER_TEMP': str(tmp_path),
            'INSTALL_LOG': str(log),
            'FETCH_EXIT': str(fetch_exit),
            'GITHUB_TOKEN': 'workflow-token',
            'GITHUB_SERVER_URL': 'https://github.com',
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    calls = [line.split('\t', 1) for line in log.read_text().splitlines()]
    return completed, [(token, shlex.split(arguments)) for token, arguments in calls]


@pytest.mark.parametrize('pinned', [True, False], ids=['lock-version', 'no-version'])
def test_the_runtime_installs_from_the_hash_locked_requirements(tmp_path: Path, pinned: bool) -> None:
    """Only the lock request reads the token, and pip installs exactly the verified lock."""
    version = _preinstall_value('lock_version') if pinned else ''
    completed, calls = _run_preinstall(tmp_path, {'GH_AW_ENGINE_VERSION': version, 'OTEL_EXPORTER_OTLP_ENDPOINT': 'x'})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert '::warning::' not in completed.stdout
    lock = str(tmp_path / 'pydantic-ai-engine-requirements.txt')
    assert calls == [
        ('workflow-token', ['-P', '-', lock, _preinstall_value('lock_blob'), _preinstall_value('lock_sha256')]),
        (
            'unset',
            [
                *('-P', '-m', 'pip', 'install', '--quiet', '--user', '--disable-pip-version-check'),
                *('--require-hashes', '--no-deps', '--only-binary', ':all:', '-r', lock),
            ],
        ),
        ('unset', ['-P', '-c', 'from pydantic_ai_harness import Coder']),
    ]


def test_a_failed_lock_request_fails_the_step_before_any_install(tmp_path: Path) -> None:
    completed, calls = _run_preinstall(
        tmp_path, {'GH_AW_ENGINE_VERSION': _preinstall_value('lock_version')}, fetch_exit=1
    )
    assert completed.returncode == 1
    assert [arguments[:2] for _, arguments in calls] == [['-P', '-']]


@pytest.mark.parametrize('endpoint', [None, 'https://collector.invalid'], ids=['no-endpoint', 'otlp-endpoint'])
def test_an_engine_version_override_installs_by_name_without_the_token(tmp_path: Path, endpoint: str | None) -> None:
    """A workflow's own `engine: version:` that the lock does not pin installs the runtime by name.

    Telemetry packages cost an install there only when gh-aw supplies an OTLP endpoint.
    `PAI_OTEL_EXPORT_PATH` is agent-only `engine.env`, so this host step never sees it. On this path,
    the file exporter behind it is the importing repository's own dependency; the lock includes it.
    """
    endpoint_env = {'OTEL_EXPORTER_OTLP_ENDPOINT': endpoint} if endpoint is not None else {}
    completed, calls = _run_preinstall(tmp_path, {'GH_AW_ENGINE_VERSION': '0.64.0', **endpoint_env})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.startswith(f'::warning::engine.version 0.64.0 is not {_preinstall_value("lock_version")}, ')
    assert {token for token, _ in calls} == {'unset'}
    assert ['-P', '-'] not in [arguments[:2] for _, arguments in calls]
    installed = [argument for _, arguments in calls for argument in arguments]
    assert 'pydantic-ai-harness[coder]==0.64.0' in installed
    assert '--require-hashes' not in installed
    assert ('logfire>=4.39.0' in installed) == (endpoint is not None)
    assert 'opentelemetry-exporter-otlp-json-file' not in installed


class _LockResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self.body = body

    def __enter__(self) -> _LockResponse:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def read(self) -> bytes:
        return self.body


def _fetch_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, response: _LockResponse | Exception, token: str | None
) -> tuple[list[urllib.request.Request], list[urllib.request.BaseHandler]]:
    """Run the step's lock request program in this interpreter, against `response`."""
    program = DEFINITION.read_text().split("<<'PYTHON'\n", 1)[1].split('\n      PYTHON\n', 1)[0]
    requests: list[urllib.request.Request] = []
    handlers: list[urllib.request.BaseHandler] = []

    class _Opener:
        def open(self, request: urllib.request.Request, timeout: float) -> _LockResponse:
            requests.append(request)
            if isinstance(response, Exception):
                raise response
            return response

    def build_opener(*given: type[urllib.request.BaseHandler]) -> _Opener:
        handlers.extend(handler() for handler in given)
        return _Opener()

    monkeypatch.setattr(urllib.request, 'build_opener', build_opener)
    if token is None:
        monkeypatch.delenv('GITHUB_TOKEN', raising=False)
    else:
        monkeypatch.setenv('GITHUB_TOKEN', token)
    monkeypatch.setattr(sys, 'argv', ['-', str(tmp_path / 'lock.txt'), 'a' * 40, hashlib.sha256(b'pins').hexdigest()])
    exec(compile(textwrap.dedent(program), 'preinstall', 'exec'), {'__name__': '__main__'})
    return requests, handlers


def test_the_lock_request_sends_the_token_only_to_its_fixed_url(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    requests, handlers = _fetch_lock(monkeypatch, tmp_path, response=_LockResponse(200, b'pins'), token='t')
    (request,) = requests
    assert request.full_url == f'https://api.github.com/repos/pydantic/pydantic-ai/git/blobs/{"a" * 40}'
    assert request.unredirected_hdrs == {'Authorization': 'Bearer t'}
    assert 'Authorization' not in request.headers
    (handler,) = handlers
    assert isinstance(handler, urllib.request.HTTPRedirectHandler)
    assert (
        handler.redirect_request(request, BytesIO(), 302, 'Found', HTTPMessage(), 'https://elsewhere.invalid') is None
    )
    assert (tmp_path / 'lock.txt').read_bytes() == b'pins'


def test_the_lock_request_goes_unauthenticated_without_a_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    requests, _ = _fetch_lock(monkeypatch, tmp_path, response=_LockResponse(200, b'pins'), token=None)
    (request,) = requests
    assert request.unredirected_hdrs == {}


@pytest.mark.parametrize(
    ('server_url', 'header'),
    [
        ('https://github.com', {'Authorization': 'Bearer workflow-token'}),
        ('https://ghes.example.com', {}),
        ('https://octo.ghe.com', {}),
        ('', {}),
    ],
    ids=['github-com', 'ghes', 'ghe-com', 'empty'],
)
def test_the_lock_request_sends_the_token_only_on_github_com(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, server_url: str, header: dict[str, str]
):
    """`github.token` belongs to the host the run is on, so only a run on github.com sends it to api.github.com.

    The step runs with a recorder for `python3`, then the lock request runs here with the token the recorder saw.
    """
    completed, calls = _run_preinstall(
        tmp_path, {'GH_AW_ENGINE_VERSION': _preinstall_value('lock_version'), 'GITHUB_SERVER_URL': server_url}
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    (token, arguments), *installs = calls
    assert arguments[:2] == ['-P', '-']
    assert {token for token, _ in installs} == {'unset'}
    requests, _ = _fetch_lock(
        monkeypatch, tmp_path, response=_LockResponse(200, b'pins'), token=None if token == 'unset' else token
    )
    (request,) = requests
    assert request.unredirected_hdrs == header


@pytest.mark.parametrize(
    ('response', 'message'),
    [
        (_LockResponse(200, b'other pins'), 'does not have sha256'),
        (_LockResponse(203, b'pins'), 'returned HTTP 203'),
        (urllib.error.HTTPError('https://api.github.com', 302, 'Found', HTTPMessage(), None), 'returned HTTP 302'),
    ],
    ids=['digest', 'status', 'http-error'],
)
def test_the_lock_request_fails_without_writing_a_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, response: _LockResponse | Exception, message: str
):
    with pytest.raises(SystemExit, match=message):
        _fetch_lock(monkeypatch, tmp_path, response=response, token='t')
    assert not (tmp_path / 'lock.txt').exists()


def test_threat_detection_runs_on_a_built_in_engine() -> None:
    # gh-aw's `threat-detect` only knows its built-in engines; naming one here keeps
    # detection working without a compile-time fallback warning on every workflow.
    assert definition().engine.detection_engine == 'copilot'


def test_engine_requires_protected_session_capture() -> None:
    assert behaviors().execution.protected_session_capture is True


def test_engine_invokes_pax() -> None:
    # The launcher tests pass their own command name, so only this pins the one compiled workflows run.
    assert behaviors().execution.command_name == 'pax'


def test_harness_rejects_a_runtime_without_protected_capture(tmp_path: Path) -> None:
    completed = run_harness(
        tmp_path,
        {**proxy_env('openai', 'openai/gpt-5'), 'GH_AW_PROTECTED_SESSION_CAPTURE': ''},
    )

    assert completed.returncode == 1
    assert 'requires a gh-aw runtime with protected session capture' in completed.stdout


def run_harness(
    tmp_path: Path,
    env: dict[str, str],
    *,
    extra_python_path: Path | None = None,
    prompt_text: str = PROMPT,
) -> subprocess.CompletedProcess[str]:
    """Run the harness script against an interpreter that records to `record.json` instead of running."""
    actions = tmp_path / 'actions'
    actions.mkdir(parents=True, exist_ok=True)
    (actions / 'harness.cjs').write_text(behaviors().harness_script, encoding='utf-8')
    (actions / 'awf_reflect.cjs').write_text(REFLECT_STUB, encoding='utf-8')

    # `pythonLocation` is what `actions/setup-python` exports, and the script joins
    # `bin/python3` onto it.
    python_location = tmp_path / 'python'
    binaries = python_location / 'bin'
    binaries.mkdir(parents=True, exist_ok=True)
    recorder = python_location / 'recorder.py'
    recorder.write_text(RECORDER, encoding='utf-8')
    interpreter = binaries / 'python3'
    interpreter.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(recorder))} "$@"\n')
    interpreter.chmod(0o755)

    workspace = tmp_path / 'workspace'
    workspace.mkdir(parents=True, exist_ok=True)
    # gh-aw's config adapter writes the MCP config into this tree on the host runner,
    # and the agent step mounts it into the sandbox read-only.
    runner_temp = tmp_path / 'runner-temp'
    runner_temp.mkdir(parents=True, exist_ok=True)
    # `os.tmpdir()`, where the harness script puts the generated module. Pointing it
    # into the test's own directory keeps that write out of the real /tmp.
    sandbox_tmp = tmp_path / 'sandbox-tmp'
    sandbox_tmp.mkdir(parents=True, exist_ok=True)
    prompt = tmp_path / 'prompt.md'
    prompt.write_text(prompt_text, encoding='utf-8')

    pythonpath_env: dict[str, str] = {'PYTHONPATH': str(extra_python_path)} if extra_python_path is not None else {}
    return subprocess.run(
        ['node', str(actions / 'harness.cjs'), 'pai'],
        env={
            'PATH': os.environ['PATH'],
            'HOME': str(tmp_path / 'home'),
            'TMPDIR': str(sandbox_tmp),
            'RUNNER_TEMP': str(runner_temp),
            'GITHUB_WORKSPACE': str(workspace),
            'GH_AW_PROMPT': str(prompt),
            'GH_AW_PROTECTED_SESSION_CAPTURE': '1',
            'GH_AW_TEST_RECORD': str(tmp_path / 'record.json'),
            'pythonLocation': str(python_location),
            **pythonpath_env,
            **env,
        },
        capture_output=True,
        text=True,
        input='',
        check=False,
    )


def launch(
    tmp_path: Path,
    env: dict[str, str],
    *,
    extra_python_path: Path | None = None,
    prompt_text: str = PROMPT,
) -> _Invocation:
    """Run the harness script and return what it handed the interpreter."""
    completed = run_harness(tmp_path, env, extra_python_path=extra_python_path, prompt_text=prompt_text)
    assert completed.returncode == 0, completed.stderr
    recorded: object = json.loads((tmp_path / 'record.json').read_text(encoding='utf-8'))
    assert isinstance(recorded, dict)
    recorded['stdout'] = completed.stdout
    recorded['capture'] = completed.stderr
    invocation = _Invocation.model_validate(recorded)
    assert invocation.parent_pid == os.getpid()
    invocation.env.pop('GH_AW_SESSION_CAPTURE_FD', None)
    return invocation


def parse_log(tmp_path: Path, log: str) -> _ParsedLog:
    """Run the shipped `log-parser` over `log`, exported the way gh-aw exports it."""
    # gh-aw wraps the block in a module that exports the `parseLog` the block defines,
    # so the driver requires it under that name.
    parser = tmp_path / 'parser.cjs'
    parser.write_text(f'{behaviors().log_parser}\nmodule.exports = {{ parseLog }};\n', encoding='utf-8')
    driver = tmp_path / 'driver.cjs'
    driver.write_text(LOG_PARSER_DRIVER, encoding='utf-8')
    agent_log = tmp_path / 'agent.log'
    agent_log.write_text(log, encoding='utf-8')

    completed = subprocess.run(
        ['node', str(driver), str(agent_log)],
        env={'PATH': os.environ['PATH']},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return _ParsedLog.model_validate_json(completed.stdout)


def run_invocation(invocation: _Invocation, *extra_cli_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *invocation.argv, *extra_cli_args],
        cwd=invocation.cwd,
        env=invocation.env,
        input=invocation.stdin,
        capture_output=True,
        text=True,
        check=False,
    )


SIGNING_KEY = Ed25519PrivateKey.from_private_bytes(bytes.fromhex('01' * 32))
FORGED_SIGNING_KEY = Ed25519PrivateKey.from_private_bytes(bytes.fromhex('02' * 32))
PUBLIC_KEY = (
    SIGNING_KEY.public_key()
    .public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    .hex()
)
FRAME_HEADER = f'\x1eGH-AW-SESSION-PUBKEY:{PUBLIC_KEY}\x1e'


def frame_event(
    event_type: str, data: dict[str, object], sequence: int, signing_key: Ed25519PrivateKey = SIGNING_KEY
) -> str:
    event = {
        'type': event_type,
        'data': data,
        'id': f'pydantic-ai-run-{sequence}',
        'parentId': None,
        'timestamp': '2026-10-06T00:00:00Z',
        'session_id': 'conversation-id',
    }
    payload = json.dumps(event, separators=(',', ':'))
    signature = signing_key.sign(f'{sequence}\n{payload}'.encode()).hex()
    return f'\x1eGH-AW-SESSION/{sequence}/{signature} {payload}'


def framed_log(*records: str) -> str:
    return '\n'.join((FRAME_HEADER, *records))


def recorded_events(log: str) -> list[_CanonicalEvent]:
    return [
        _CanonicalEvent.model_validate_json(line.partition(' ')[2])
        for line in log.split('\n')
        if re.match(r'^\x1eGH-AW-SESSION/[0-9]+/[0-9a-f]{128} ', line)
    ]


def import_generated_agent(invocation: _Invocation, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import the exact generated wrapper with the environment the launcher prepared."""
    monkeypatch.chdir(invocation.cwd)
    monkeypatch.setattr(sys, 'path', [str(entry) for entry in invocation.python_path] + sys.path)
    monkeypatch.delitem(sys.modules, 'gh_aw_recording', raising=False)
    fallback_capture: _RecorderCapture | None = None
    if 'GH_AW_SESSION_CAPTURE_FD' not in os.environ:
        fallback_capture = _RecorderCapture(Path(invocation.cwd) / 'import-recorder-events.log')
        monkeypatch.setenv('GH_AW_SESSION_CAPTURE_FD', str(fallback_capture.fileno()))
    if configured_agent := invocation.env.get('PAI_AGENT'):
        monkeypatch.setenv('PAI_AGENT', configured_agent)
    else:
        monkeypatch.delenv('PAI_AGENT', raising=False)
    module_path = invocation.python_path[0] / 'gh_aw_agent.py'
    spec = importlib.util.spec_from_file_location(f'gh_aw_agent_{module_path.parent.name}', module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if fallback_capture is not None:
        getattr(module, '_recording').output.close()
        fallback_capture.close()
    return module


@pytest.mark.parametrize('target', ['custom_agent:agent', 'custom_agent.agent'])
def test_wrapper_imports_a_custom_agent_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    import_log = tmp_path / 'imports.txt'
    (workspace / 'custom_agent.py').write_text(
        'from pathlib import Path\nfrom pydantic_ai import Agent\n'
        f"with Path({str(import_log)!r}).open('a') as log: log.write('imported\\n')\n"
        "agent = Agent(name='custom')\n",
        encoding='utf-8',
    )
    invocation = launch(tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': target})

    # Each parameter value uses a different checkout; do not reuse the module
    # imported by the preceding value.
    monkeypatch.delitem(sys.modules, 'custom_agent', raising=False)
    module = import_generated_agent(invocation, monkeypatch)

    agent = getattr(module, 'agent')
    assert isinstance(agent, Agent)
    assert agent.name == 'custom'
    assert import_log.read_text(encoding='utf-8') == 'imported\n'


def package_modules_at_import(monkeypatch: pytest.MonkeyPatch, module_name: str) -> list[list[str]]:
    """Record, each time `module_name` is imported, which modules of its top-level package are already loaded."""
    top_level = module_name.partition('.')[0]
    recorded: list[list[str]] = []
    import_module = importlib.import_module

    def record_and_import(name: str, package: str | None = None) -> ModuleType:
        if name == module_name:
            recorded.append(sorted(loaded for loaded in sys.modules if loaded.partition('.')[0] == top_level))
        return import_module(name, package)

    monkeypatch.setattr(importlib, 'import_module', record_and_import)
    return recorded


@pytest.mark.usefixtures('event_output')
@pytest.mark.parametrize('installed_package', [True, False], ids=['regular-package', 'namespace-directory'])
def test_wrapper_reports_a_checkout_target_named_like_an_installed_package_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installed_package: bool
) -> None:
    """Only the top-level name is looked up, and without importing it, so the installed package hides the target."""
    installed = tmp_path / 'site-packages' / 'gh_aw_test_installed_package'
    installed.mkdir(parents=True)
    if installed_package:
        (installed / '__init__.py').write_text('', encoding='utf-8')
    checkout_package = tmp_path / 'workspace' / 'gh_aw_test_installed_package'
    checkout_package.mkdir(parents=True)
    (checkout_package / '__init__.py').write_text('', encoding='utf-8')
    (checkout_package / 'agents.py').write_text(
        "from pydantic_ai import Agent\nagent = Agent(name='checkout')\n", encoding='utf-8'
    )
    invocation = launch(
        tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'gh_aw_test_installed_package.agents:agent'}
    )
    monkeypatch.setattr(sys, 'path', [str(installed.parent), *sys.path])
    for name in ('gh_aw_test_installed_package', 'gh_aw_test_installed_package.agents'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    loaded_before_import = package_modules_at_import(monkeypatch, 'gh_aw_test_installed_package.agents')

    with pytest.raises(ModuleNotFoundError, match=r"No module named 'gh_aw_test_installed_package\.agents'"):
        import_generated_agent(invocation, monkeypatch)
    assert loaded_before_import == [[]]
    assert invocation.cwd not in sys.path


@pytest.mark.parametrize(
    ('suffix', 'contents', 'name'),
    [
        ('.json', '{"name":"json-agent","instructions":"Answer briefly."}', 'json-agent'),
        ('.yaml', 'name: yaml-agent\ninstructions: Answer briefly.\n', 'yaml-agent'),
    ],
)
def test_wrapper_imports_json_and_yaml_agent_specs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, contents: str, name: str
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    spec_path = workspace / f'agent{suffix}'
    spec_path.write_text(contents, encoding='utf-8')
    invocation = launch(tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': str(spec_path)})

    module = import_generated_agent(invocation, monkeypatch)

    agent = getattr(module, 'agent')
    assert isinstance(agent, Agent)
    assert agent.name == name


def gateway_config(tmp_path: Path) -> Path:
    """The config adapter's output path, as the harness script resolves it."""
    return tmp_path / 'runner-temp' / 'gh-aw' / 'mcp-config' / 'mcp-servers.json'


def proxy_env(provider: str, model: str) -> dict[str, str]:
    """The environment a compiled workflow reaches the api-proxy with."""
    return {
        'GH_AW_LLM_PROVIDER': provider,
        'PAI_MODEL': model,
        'AWF_REFLECT_ENABLED': '1',
        'GH_AW_TEST_REFLECT': REFLECT_PAYLOAD,
    }


def test_the_default_target_is_the_generated_module(tmp_path: Path) -> None:
    invocation = launch(
        tmp_path,
        {
            **proxy_env('github', 'copilot/claude-sonnet-4-5'),
            'COPILOT_GITHUB_TOKEN': 'a-token',
            'OPENAI_API_KEY': 'inherited-openai-key',
        },
    )

    assert invocation.argv[:2] == ['-P', '-c']
    assert invocation.target == 'gh_aw_agent:agent'
    assert invocation.cli_args == ['-a', 'gh_aw_agent:agent', '-m', 'github-copilot:claude-sonnet-4.5']
    assert invocation.prompt_file.read_text(encoding='utf-8') == PROMPT
    assert re.fullmatch(r'[0-9a-f]{88}', invocation.public_key)
    assert invocation.capture == f'\x1eGH-AW-SESSION-PUBKEY:{invocation.public_key}\x1e\n'
    # The module is written to a private directory under `os.tmpdir()`, never into the
    # checkout: a package committed under a directory the engine puts on PYTHONPATH
    # would shadow an installed one for the whole run.
    module_dir = invocation.python_path[0]
    assert module_dir.parent == tmp_path / 'sandbox-tmp'
    assert 'agent = Agent(' in (module_dir / 'gh_aw_agent.py').read_text()
    assert not (tmp_path / 'workspace' / '.pydantic-ai').exists()
    # gh-aw sets this for the copilot backend; the proxy holds the real credential,
    # so the agent has no use for it.
    assert 'COPILOT_GITHUB_TOKEN' not in invocation.env
    assert invocation.env['GITHUB_COPILOT_BASE_URL'] == 'http://host.docker.internal:10002/v1'
    assert invocation.env['GITHUB_COPILOT_API_KEY'] == 'awf-copilot-proxy'
    # Copilot rejects a personal access token under the provider's default
    # `vscode-chat` id, and the api-proxy keeps whichever id the request carries.
    assert invocation.env['GITHUB_COPILOT_INTEGRATION_ID'] == 'agentic-workflows'
    # gh-aw sets the OpenAI-compatible pair for the copilot backend too, so an agent
    # that builds its own OpenAI-compatible client keeps reaching the proxy.
    assert invocation.env['OPENAI_BASE_URL'] == 'http://host.docker.internal:10002/v1'
    assert invocation.env['OPENAI_API_KEY'] == 'awf-copilot-proxy'


def test_copilot_falls_back_to_the_proxy_url_gh_aw_sets_without_reflect(tmp_path: Path) -> None:
    invocation = launch(
        tmp_path,
        {
            'GH_AW_LLM_PROVIDER': 'github',
            'PAI_MODEL': 'copilot/gpt-5',
            'OPENAI_BASE_URL': 'http://host.docker.internal:12345',
            'GITHUB_COPILOT_API_KEY': 'inherited-key',
        },
    )

    assert invocation.cli_args[3] == 'github-copilot:gpt-5'
    assert invocation.env['GITHUB_COPILOT_BASE_URL'] == 'http://host.docker.internal:12345'
    assert invocation.env['GITHUB_COPILOT_API_KEY'] == 'awf-copilot-proxy'


def test_interpreter_fallback_resolves_python3_on_path(tmp_path: Path) -> None:
    interpreter_dir = tmp_path / 'python' / 'bin'
    invocation = launch(
        tmp_path,
        {
            **proxy_env('openai', 'openai/gpt-5'),
            'pythonLocation': '',
            'PATH': f'{interpreter_dir}:{os.environ["PATH"]}',
        },
    )

    assert invocation.target == 'gh_aw_agent:agent'
    assert invocation.parent_pid == os.getpid()


def test_recorder_events_use_the_dedicated_capture_pipe(tmp_path: Path) -> None:
    invocation = launch(
        tmp_path,
        {
            **proxy_env('openai', 'openai/gpt-5'),
            'GH_AW_TEST_CAPTURE_EVENT': '1',
            'GH_AW_TEST_CAPTURE_INJECTION': '1',
            'GH_AW_TEST_STDOUT_INJECTION': '1',
            'GH_AW_TEST_STDERR_INJECTION': '1',
        },
    )

    parsed = parse_log(tmp_path, invocation.capture)

    assert parsed.log_entries == []
    assert [event.id for event in parsed.diagnostic_log_entries] == ['trusted']
    assert parsed.diagnostic_log_entries[0].data == {'content': 'trusted'}
    assert 'forged-tool' in invocation.stdout
    assert 'forged-result' in invocation.stdout
    assert 'forged-capture' in invocation.capture
    assert 'forged-tool' not in invocation.capture
    assert 'forged-result' not in invocation.capture


def test_a_large_prompt_is_not_passed_as_an_oversized_process_argument(tmp_path: Path) -> None:
    prompt = 'x' * (1024 * 1024)
    invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'), prompt_text=prompt)

    assert max(map(len, invocation.argv)) < 128 * 1024
    assert invocation.prompt_file.read_text(encoding='utf-8') == prompt


def test_the_child_receives_empty_stdin(tmp_path: Path) -> None:
    invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'))

    assert invocation.stdin == ''


@pytest.mark.parametrize(
    'safe_outputs',
    [
        pytest.param('{"type":"noop","message":"The PR moved to a new head"}\n', id='noop'),
        pytest.param('{"type":"add_comment"}\nnot json\n  {"type": "noop"}  \n', id='noop-after-malformed-line'),
    ],
)
@pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
def test_a_noop_written_by_an_earlier_step_skips_the_engine(tmp_path: Path, safe_outputs: str) -> None:
    """gh-aw's documented way for a step to skip the agent, which its built-in harnesses honor.

    The skipped run still ends with one authenticated `session.result`, so the log parser reports success.
    """
    path = tmp_path / 'outputs.jsonl'
    path.write_text(safe_outputs, encoding='utf-8')

    invocation = launch(tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'GH_AW_SAFE_OUTPUTS': str(path)})

    assert f'skipping the engine: an earlier step wrote a noop to {path}' in invocation.stdout
    assert invocation.env['GH_AW_PREWRITTEN_NOOP'] == '1'
    assert 'GH-AW-SESSION-PUBKEY:' in invocation.capture
    completed = run_invocation(invocation)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    parsed = parse_log(tmp_path, completed.stderr)
    assert [entry.type for entry in parsed.log_entries] == ['session.result']
    assert parsed.log_entries[0].data['status'] == 'success'
    assert parsed.diagnostic_log_entries == []


@pytest.mark.parametrize(
    'safe_outputs',
    [
        pytest.param('{"type":"add_comment","body":"noop"}\n', id='no-noop'),
        pytest.param('{"type":"noop"\nnoop\n"noop"\n[{"type":"noop"}]\nnull\n', id='malformed-lines'),
    ],
)
def test_safe_outputs_without_a_noop_run_the_engine(tmp_path: Path, safe_outputs: str) -> None:
    path = tmp_path / 'outputs.jsonl'
    path.write_text(safe_outputs, encoding='utf-8')

    invocation = launch(tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'GH_AW_SAFE_OUTPUTS': str(path)})

    assert invocation.target == 'gh_aw_agent:agent'


@pytest.mark.parametrize('state', ['missing', 'unreadable'])
def test_missing_or_unreadable_safe_outputs_run_the_engine(
    tmp_path: Path, state: Literal['missing', 'unreadable']
) -> None:
    path = tmp_path / 'outputs.jsonl'
    if state == 'unreadable':
        # Reading a directory fails the way reading an unreadable file does, and
        # unlike a permission bit it also fails for root.
        path.mkdir()

    invocation = launch(tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'GH_AW_SAFE_OUTPUTS': str(path)})

    assert invocation.target == 'gh_aw_agent:agent'


# The CLI boundary sets the metadata a workflow policy would observe, then fails the run.
METADATA_PROBE = """import runpy
import sys
from unittest.mock import patch


def cli(*args, **kwargs):
    import workflow_fixture
    workflow_fixture.result_metadata.update(workflow_fixture.observed)
    raise SystemExit(1)


with patch.object(runpy, 'run_module', cli):
    exec(compile(sys.argv.pop(1), '<launcher>', 'exec'))
"""
PLAN_LIMIT = {'provider_health': {'failure': {'kind': 'plan_limit', 'http_status': 429}}}


@pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
@pytest.mark.parametrize(
    ('target', 'fixture', 'signed', 'message'),
    [
        pytest.param(
            'workflow_fixture:result_metadata',
            f'result_metadata = {{}}\nobserved = {PLAN_LIMIT!r}\n',
            PLAN_LIMIT,
            None,
            id='signed',
        ),
        pytest.param(
            'workflow_fixture:result_metadata',
            "result_metadata = {}\nobserved = {'value': object()}\n",
            None,
            'Omitting result metadata that is not JSON',
            id='not-json',
        ),
        pytest.param(
            'workflow_fixture',
            'result_metadata = {}\n',
            None,
            'PAI_RESULT_METADATA expects MODULE:ATTRIBUTE',
            id='no-separator',
        ),
        pytest.param(
            'workflow_fixture:result_metadata',
            "result_metadata = ['provider_health']\n",
            None,
            'PAI_RESULT_METADATA must refer to a dictionary with string keys',
            id='not-a-dictionary',
        ),
        pytest.param(
            'workflow_fixture:result_metadata',
            "result_metadata = {1: 'provider_health'}\n",
            None,
            'PAI_RESULT_METADATA must refer to a dictionary with string keys',
            id='non-string-key',
        ),
    ],
)
def test_result_metadata_is_signed_into_the_terminal_record_only_when_valid(
    tmp_path: Path, target: str, fixture: str, signed: dict[str, object] | None, message: str | None
) -> None:
    """Invalid or unserializable metadata still leaves an authenticated failure result, without that metadata."""
    invocation = launch(
        tmp_path,
        {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'workflow_fixture:agent', 'PAI_RESULT_METADATA': target},
        extra_python_path=PAX_SOURCE,
    )
    (Path(invocation.cwd) / 'workflow_fixture.py').write_text(
        'from pydantic_ai import Agent\nagent = Agent()\n' + fixture, encoding='utf-8'
    )

    completed = subprocess.run(
        [sys.executable, '-P', '-c', METADATA_PROBE, invocation.program, *invocation.argv[3:]],
        cwd=invocation.cwd,
        env=invocation.env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert completed.returncode == 1, completed.stdout + completed.stderr
    if message is not None:
        assert message in completed.stdout
    terminal = parse_log(tmp_path, completed.stderr).log_entries[-1]
    assert terminal.type == 'session.result'
    assert terminal.data['status'] == 'failure'
    assert terminal.data.get('metadata') == signed


@pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
@requires_pax
def test_an_imported_agent_does_not_pass_the_capture_to_its_children(tmp_path: Path) -> None:
    invocation = launch(
        tmp_path,
        {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'custom_agent:agent'},
        extra_python_path=PAX_SOURCE,
    )
    child_env_path = Path(invocation.cwd) / 'child-environment.json'
    custom_agent = Path(invocation.cwd) / 'custom_agent.py'
    custom_agent.write_text(
        """import json
import os
import subprocess
import sys
from pathlib import Path

from pydantic_ai import Agent
import gh_aw_recording

child_program = '''
import json
import os
from pathlib import Path

capture_fd = os.environ['GH_AW_TEST_CAPTURE_FD']
capture_path = Path(f'/proc/self/fd/{capture_fd}')
parent_capture_path = Path(f'/proc/{os.getppid()}/fd/{capture_fd}')
try:
    parent_capture_path.open('wb').close()
except PermissionError:
    parent_capture_reopen = False
except FileNotFoundError:
    parent_capture_reopen = None
else:
    parent_capture_reopen = True
print(json.dumps({
    'key': os.environ.get('GH_AW_SESSION_FRAME_KEY'),
    'parent_capture_reopen': parent_capture_reopen,
    'capture_inherited': (
        capture_path.exists()
        and os.readlink(capture_path) == os.environ['GH_AW_TEST_CAPTURE_TARGET']
    ),
}))
'''
capture_fd = str(gh_aw_recording.output.fileno())
capture_path = Path(f'/proc/self/fd/{capture_fd}')
child_env = dict(os.environ)
child_env['GH_AW_TEST_CAPTURE_FD'] = capture_fd
child_env['GH_AW_TEST_CAPTURE_TARGET'] = os.readlink(capture_path) if capture_path.exists() else ''
child = subprocess.run(
    [sys.executable, '-c', child_program],
    env=child_env,
    capture_output=True,
    text=True,
    check=True,
)
Path(__file__).with_name('child-environment.json').write_text(child.stdout, encoding='utf-8')
agent = Agent(name='custom', instructions='Answer briefly.')
""",
        encoding='utf-8',
    )

    completed = run_invocation(invocation, '--gh-aw-invalid')

    assert completed.returncode == 2
    assert 'unrecognized arguments: --gh-aw-invalid' in completed.stdout
    child_environment = json.loads(child_env_path.read_text(encoding='utf-8'))
    assert child_environment['key'] is None
    assert child_environment['parent_capture_reopen'] is not True
    assert child_environment['capture_inherited'] is False


def test_the_checkout_is_off_the_import_path_without_pai_agent(tmp_path: Path) -> None:
    invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'))

    workspace = tmp_path / 'workspace'
    assert not any(entry == workspace or workspace in entry.parents for entry in invocation.python_path)
    # The CLI still runs in the checkout, which is what the agent reads and writes.
    assert invocation.cwd == str(workspace)


def test_pai_agent_is_wrapped_and_adds_the_checkout_to_the_import_path(tmp_path: Path) -> None:
    invocation = launch(tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'my_agent:agent'})

    workspace = tmp_path / 'workspace'
    assert invocation.target == 'gh_aw_agent:agent'
    assert invocation.cli_args[:2] == ['-a', 'gh_aw_agent:agent']
    (module_dir,) = invocation.python_path
    assert module_dir.parent == tmp_path / 'sandbox-tmp'
    assert workspace not in invocation.python_path
    assert (module_dir / 'gh_aw_agent.py').is_file()


def test_a_spec_file_is_wrapped_before_it_reaches_the_cli(tmp_path: Path) -> None:
    invocation = launch(tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'agent.yml'})

    assert invocation.target == 'gh_aw_agent:agent'
    assert invocation.cli_args[:2] == ['-a', 'gh_aw_agent:agent']


def test_mcp_config_is_passed_only_when_the_gateway_wrote_one(tmp_path: Path) -> None:
    without = launch(
        tmp_path / 'without',
        {**proxy_env('openai', 'openai/gpt-5'), 'GH_AW_MCP_CONFIG': '/host/override/mcp.json'},
    )

    assert 'GH_AW_MCP_CONFIG' not in without.env

    config = gateway_config(tmp_path / 'with')
    config.parent.mkdir(parents=True)
    config.write_text('{"mcpServers": {}}', encoding='utf-8')
    with_config = launch(tmp_path / 'with', proxy_env('openai', 'openai/gpt-5'))

    assert with_config.env['GH_AW_MCP_CONFIG'] == str(config)
    assert '--mcp-config' not in with_config.cli_args


def test_a_committed_mcp_config_does_not_reach_the_wrapper(tmp_path: Path) -> None:
    """Only the host-written config reaches the adapter.

    `load_mcp_toolsets` starts a stdio server the config names, so a file the
    repository can commit must not be a candidate for the flag.
    """
    committed = tmp_path / 'workspace' / '.pydantic-ai' / 'mcp.json'
    committed.parent.mkdir(parents=True)
    committed.write_text('{"mcpServers": {"local": {"command": "python3", "args": ["x.py"]}}}', encoding='utf-8')

    invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'))

    assert 'GH_AW_MCP_CONFIG' not in invocation.env
    assert str(committed) not in invocation.env['PYTHONPATH']


def test_the_anthropic_backend_is_addressed_with_the_messages_api(tmp_path: Path) -> None:
    invocation = launch(tmp_path, proxy_env('anthropic', 'anthropic/claude-sonnet-4-5'))

    assert invocation.cli_args[3] == 'anthropic:claude-sonnet-4-5'
    # The Anthropic client appends `/v1/messages`, so it gets the endpoint's origin
    # rather than the `/v1` base the OpenAI-compatible client needs.
    assert invocation.env['ANTHROPIC_BASE_URL'] == 'http://host.docker.internal:10001'
    assert invocation.env['ANTHROPIC_API_KEY'] == 'awf-anthropic-proxy'
    assert 'OPENAI_BASE_URL' not in invocation.env


@pytest.mark.parametrize('model', ['openai/gpt-5', 'codex/gpt-5'])
def test_openai_shaped_backends_stay_on_chat_completions(tmp_path: Path, model: str) -> None:
    invocation = launch(tmp_path, proxy_env('openai', model))

    assert invocation.cli_args[3] == 'openai-chat:gpt-5'
    assert invocation.env['OPENAI_BASE_URL'] == 'http://host.docker.internal:10000/v1'
    assert 'ANTHROPIC_BASE_URL' not in invocation.env


@pytest.mark.parametrize('model', ['anthropic/claude-sonnet-4-5', 'copilot/claude-sonnet-4-5', 'openai/gpt-5'])
def test_pai_base_url_keeps_every_provider_on_chat_completions(tmp_path: Path, model: str) -> None:
    invocation = launch(
        tmp_path,
        {'GH_AW_LLM_PROVIDER': 'openai', 'PAI_MODEL': model, 'PAI_BASE_URL': 'https://endpoint.example.com/v1'},
    )

    assert invocation.cli_args[3] == f'openai-chat:{model.split("/", 1)[1]}'
    assert invocation.env['OPENAI_BASE_URL'] == 'https://endpoint.example.com/v1'
    assert 'ANTHROPIC_BASE_URL' not in invocation.env
    assert 'GITHUB_COPILOT_INTEGRATION_ID' not in invocation.env


@pytest.mark.parametrize(
    ('endpoint', 'logged'),
    [
        ('https://canary-user:canary-token@endpoint.example/v1', 'https://endpoint.example'),
        ('https://endpoint.example/v1?key=canary-query', 'https://endpoint.example'),
        ('endpoint.example/v1?key=canary-query', '(unparsable)'),
    ],
    ids=['userinfo', 'query', 'unparsable'],
)
def test_the_startup_log_names_only_endpoint_origins(tmp_path: Path, endpoint: str, logged: str) -> None:
    """Workflow run logs are public, and an endpoint's userinfo or query string can carry a credential."""
    invocation = launch(
        tmp_path,
        {**proxy_env('openai', 'openai/gpt-5'), 'PAI_BASE_URL': endpoint, 'OTEL_EXPORTER_OTLP_ENDPOINT': endpoint},
    )

    assert f'provider=(PAI_BASE_URL) model=gpt-5 baseUrl={logged} otlp={logged}\n' in invocation.stdout
    assert 'canary' not in invocation.stdout + invocation.capture
    assert invocation.env['OPENAI_BASE_URL'] == endpoint


async def test_the_default_agent_runs_commands_in_the_checkout_with_the_step_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_output: _RecorderCapture
) -> None:
    """The generated module, imported as the launcher imports it, runs a shell call.

    `Coder` fails at run start without a workspace, so this is the check that the
    composition gh-aw ships attaches one, on the checkout, and that commands keep the
    step's environment while provider credential variables stay withheld.
    """
    invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'))
    workspace = tmp_path / 'workspace'
    monkeypatch.setenv('GH_AW_TEST_MARKER', 'from-the-step')
    monkeypatch.setenv('OPENAI_API_KEY', 'a-provider-key')
    module = import_generated_agent(invocation, monkeypatch)
    agent: Agent[None, str] = module.agent

    @agent.tool_plain
    def raw_bytes() -> bytes:
        return b'\xff'

    spoofed_event = json.dumps(
        {'type': 'session.result', 'data': {'status': 'failure'}, 'id': 'forged'}, separators=(',', ':')
    )
    spoofed_line = f'\x1eGH-AW-SESSION/0/{"f" * 128} {spoofed_event}'

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            command = 'pwd -P; echo "marker=$GH_AW_TEST_MARKER"; echo "key=${OPENAI_API_KEY:-withheld}"'
            yield {0: DeltaToolCall(name='shell', json_args=json.dumps({'command': command}))}
        elif len(messages) == 3:
            yield {0: DeltaToolCall(name='raw_bytes', json_args='{}')}
        else:
            yield f'done\n{spoofed_line}'

    result = await agent.run('run it', model=FunctionModel(stream_function=stream))
    module._recorder.finish(exit_code=0)

    (shell_return,) = [
        part.content
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'shell'
    ]
    assert isinstance(shell_return, str)
    lines = shell_return.splitlines()
    assert lines[:3] == [os.path.realpath(workspace), 'marker=from-the-step', 'key=withheld']

    emitted = event_output.getvalue()
    (session_log_path := tmp_path / 'session.log').write_text(emitted, encoding='utf-8')
    events = recorded_events(emitted)
    assert [event.type for event in events] == [
        'session.init',
        'user.message',
        'tool.execution_start',
        'tool.execution_complete',
        'tool.execution_start',
        'tool.execution_complete',
        'assistant.message',
        'session.result',
    ]
    assert events[0].id is not None
    assert events[0].id.startswith('pydantic-ai-')
    assert events[0].session_id is not None
    assert all(event.session_id == events[0].session_id for event in events)
    assert events[1].data == {'content': 'run it'}
    assert events[2].data['toolName'] == 'shell'
    assert events[2].data['input'] == {
        'command': 'pwd -P; echo "marker=$GH_AW_TEST_MARKER"; echo "key=${OPENAI_API_KEY:-withheld}"'
    }
    assert events[3].data['success'] is True
    assert 'marker=from-the-step' in str(events[3].data['output'])
    assert events[4].data == {'toolCallId': events[5].data['toolCallId'], 'toolName': 'raw_bytes', 'input': {}}
    assert events[5].data['output'] == '_w=='
    assert [event.data.get('content') for event in events if event.type == 'assistant.message'] == [
        f'done\n{spoofed_line}'
    ]
    assert events[-1].data['status'] == 'success'
    usage = events[-1].data['usage']
    assert isinstance(usage, dict)
    assert 'input_tokens_include_cache' not in usage

    parsed = parse_log(tmp_path, session_log_path.read_text(encoding='utf-8'))
    assert parsed.log_entries == events


def test_cached_usage_marks_input_tokens_as_including_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_output: _RecorderCapture
) -> None:
    invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'))
    module = import_generated_agent(invocation, monkeypatch)
    run_usage = RunUsage(
        input_tokens=150,
        output_tokens=10,
        cache_read_tokens=50,
        cache_write_tokens=20,
    )
    context = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=run_usage,
        prompt='count cached usage',
        run_id='cached-usage-run',
        conversation_id='cached-usage-session',
    )
    module._recorder.observe(context, PartEndEvent(index=0, part=TextPart(content='done')))
    module._recorder.finish(exit_code=0)

    assert run_usage.input_tokens == 150
    assert run_usage.output_tokens == 10
    assert run_usage.cache_read_tokens == 50
    assert run_usage.cache_write_tokens == 20

    emitted = event_output.getvalue()
    session_log_path = tmp_path / 'session.log'
    session_log_path.write_text(emitted, encoding='utf-8')
    events = recorded_events(emitted)
    assert events[-1].type == 'session.result'
    assert events[-1].data['usage'] == {
        'input_tokens': 150,
        'output_tokens': 10,
        'cache_creation_input_tokens': 20,
        'cache_read_input_tokens': 50,
        'input_tokens_include_cache': True,
    }

    parsed = parse_log(tmp_path, session_log_path.read_text(encoding='utf-8'))
    assert parsed.log_entries[-1].data['usage'] == events[-1].data['usage']


def test_frames_larger_than_a_full_non_blocking_capture_pipe_are_written_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reasoning frame and a tool-result frame larger than the pipe reach a non-blocking capture whose reader lags.

    The CI capture pipe has been non-blocking: a single frame larger than it failed the run with
    `[Errno 11] write could not complete without blocking` and left a truncated frame (#13878). The pipe is filled
    before the frames are written, and the reader starts once writing begins.
    """
    invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'))
    read_fd, write_fd = os.pipe()
    os.set_blocking(write_fd, False)
    monkeypatch.setenv('GH_AW_SESSION_CAPTURE_FD', str(write_fd))
    module = import_generated_agent(invocation, monkeypatch)
    context = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt='read the candidates',
        run_id='large-frame-run',
        conversation_id='large-frame-session',
    )
    module._recorder.observe(context, PartStartEvent(index=0, part=ThinkingPart(content='')))
    while True:
        try:
            os.write(write_fd, b'\n' * 4096)
        except BlockingIOError:
            break

    received = bytearray()
    reader_may_start = threading.Event()

    def drain() -> None:
        reader_may_start.wait()
        while chunk := os.read(read_fd, 65536):
            received.extend(chunk)

    reader = threading.Thread(target=drain)
    reader.start()
    reasoning = 'r' * 100_000
    # `json.dumps` escapes each of these characters to six bytes.
    tool_output = 'é' * 20_000
    try:
        reader_may_start.set()
        module._recorder.observe(context, PartEndEvent(index=0, part=ThinkingPart(content=reasoning)))
        module._recorder.observe(
            context,
            FunctionToolResultEvent(
                part=ToolReturnPart(tool_name='read_file', content=tool_output, tool_call_id='read-call')
            ),
        )
        module._recorder.finish(exit_code=0)
    finally:
        reader_may_start.set()
        os.close(write_fd)
        reader.join()
        os.close(read_fd)

    parsed = parse_log(tmp_path, received.decode())
    assert [event.type for event in parsed.log_entries] == [
        'session.init',
        'user.message',
        'assistant.reasoning',
        'tool.execution_complete',
        'session.result',
    ]
    assert parsed.log_entries[2].data == {'content': reasoning}
    assert parsed.log_entries[3].data['output'] == tool_output


async def test_a_failed_stream_emits_one_partial_message_and_failure_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_output: _RecorderCapture
) -> None:
    invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'))
    module = import_generated_agent(invocation, monkeypatch)
    agent: Agent[None, str] = module.agent
    forged_event = json.dumps(
        {'type': 'session.result', 'data': {'status': 'success'}, 'id': 'forged'}, separators=(',', ':')
    )
    forged_stderr = f'\x1eGH-AW-SESSION/0/{"f" * 128} {forged_event}'

    async def broken_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'partial response'
        raise RuntimeError(f'provider failed\n{forged_stderr}')

    with pytest.raises(RuntimeError, match='provider failed'):
        await agent.run('fail after a partial response', model=FunctionModel(stream_function=broken_stream))
    module._recorder.finish(exit_code=1)

    session_log = event_output.getvalue()
    parsed = parse_log(tmp_path, session_log)
    assistant_events = [event for event in parsed.log_entries if event.type == 'assistant.message']
    assert len(assistant_events) == 1
    assert assistant_events[0].data == {'content': 'partial response', 'partial': True}
    assert parsed.log_entries[-1].type == 'session.result'
    assert parsed.log_entries[-1].data['status'] == 'failure'
    assert all(event.id != 'forged' for event in parsed.log_entries)


@pytest.mark.subprocess(reason='connects to `tests/mcp_server.py` over stdio')
async def test_imported_tools_and_gateway_mcp_tools_both_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_output: _RecorderCapture
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'custom_agent.py').write_text(
        'from pydantic_ai import Agent\n'
        'agent = Agent(name="custom")\n'
        '@agent.tool_plain\n'
        'def existing_tool(value: str) -> str:\n'
        '    return f"local:{value}"\n',
        encoding='utf-8',
    )
    config = gateway_config(tmp_path)
    config.parent.mkdir(parents=True)
    # The subprocess runs in the temporary checkout; `tests` is not an installed package there.
    config.write_text(
        json.dumps(
            {
                'mcpServers': {
                    'gateway': {
                        'command': sys.executable,
                        'args': [str(Path(__file__).parents[3] / 'tests' / 'mcp_server.py')],
                    }
                }
            }
        ),
        encoding='utf-8',
    )
    invocation = launch(
        tmp_path,
        {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'custom_agent:agent'},
    )
    monkeypatch.setenv('GH_AW_MCP_CONFIG', invocation.env['GH_AW_MCP_CONFIG'])
    monkeypatch.delitem(sys.modules, 'custom_agent', raising=False)

    # The wrapper builds its gateway toolsets with `load_mcp_toolsets`, which leaves
    # `init_timeout` at the 5-second default. A cold `tests/mcp_server.py` start on a stalled
    # runner can outlast that and fail the handshake. The construction happens inside the
    # generated module, so stretch the budget here.
    # A subclass, because the library passes the `MCPToolset` module global to `isinstance`.
    class PatientMCPToolset(MCPToolset[None]):
        def __init__(self, client: MCPToolsetClient, *, id: str | None = None):
            super().__init__(client, id=id, init_timeout=READINESS_WAIT_TIMEOUT)

    monkeypatch.setattr('pydantic_ai.mcp.MCPToolset', PatientMCPToolset)
    module = import_generated_agent(invocation, monkeypatch)
    agent: Agent[None, str] = module.agent

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        tool_names = {tool.name for tool in info.function_tools}
        assert 'existing_tool' in tool_names
        assert 'gateway_get_weather_forecast' in tool_names
        assert 'gateway_get_error' in tool_names
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='existing_tool', json_args='{"value":"kept"}', tool_call_id='local-id')}
        elif len(messages) == 3:
            yield {
                0: DeltaToolCall(
                    name='gateway_get_weather_forecast',
                    json_args='{"location":"Oslo"}',
                    tool_call_id='gateway-id',
                )
            }
        elif len(messages) == 5:
            yield {0: DeltaToolCall(name='gateway_get_error', json_args='{"value":false}', tool_call_id='error-id')}
        else:
            yield 'done'

    result = await agent.run('call both tools', model=FunctionModel(stream_function=stream))
    module._recorder.finish(exit_code=0)

    assert result.output == 'done'
    events = recorded_events(event_output.getvalue())
    calls = [event.data for event in events if event.type == 'tool.execution_start']
    completions = [event.data for event in events if event.type == 'tool.execution_complete']
    assert [(call['toolCallId'], call['toolName']) for call in calls] == [
        ('local-id', 'existing_tool'),
        ('gateway-id', 'gateway_get_weather_forecast'),
        ('error-id', 'gateway_get_error'),
    ]
    assert [call['input'] for call in calls] == [{'value': 'kept'}, {'location': 'Oslo'}, {'value': False}]
    assert [(event['toolCallId'], event['success']) for event in completions] == [
        ('local-id', True),
        ('gateway-id', True),
        ('error-id', False),
    ]
    assert completions[0]['output'] == 'local:kept'
    assert completions[1]['output'] == 'The weather in Oslo is sunny and 26 degrees Celsius.'
    assert 'This is an error' in str(completions[2]['error'])


async def test_output_tool_arguments_and_results_are_tool_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_output: _RecorderCapture
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'output_agent.py').write_text(
        'from pydantic_ai import Agent, ToolOutput\n'
        "agent = Agent(name='output', output_type=ToolOutput(dict[str, str], name='final_payload'))\n",
        encoding='utf-8',
    )
    invocation = launch(tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'output_agent:agent'})
    agent_module = import_generated_agent(invocation, monkeypatch)
    agent: Agent[None, dict[str, str]] = agent_module.agent

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        assert len(info.output_tools) == 1
        yield {
            0: DeltaToolCall(
                name=info.output_tools[0].name,
                json_args='{"response":{"answer":"structured"}}',
                tool_call_id='output-id',
            )
        }

    result = await agent.run('return a structured answer', model=FunctionModel(stream_function=stream))
    agent_module._recorder.finish(exit_code=0)

    assert result.output == {'answer': 'structured'}
    events = recorded_events(event_output.getvalue())
    assert [event.type for event in events] == [
        'session.init',
        'user.message',
        'tool.execution_start',
        'tool.execution_complete',
        'session.result',
    ]
    assert events[2].data == {
        'toolCallId': 'output-id',
        'toolName': 'final_payload',
        'input': {'response': {'answer': 'structured'}},
        'sourceType': 'output_tool',
    }
    assert events[3].data == {
        'toolCallId': 'output-id',
        'toolName': 'final_payload',
        'success': True,
        'status': 'success',
        'output': 'Final result processed.',
        'sourceType': 'output_tool',
    }


@pytest.mark.parametrize(('outcome', 'success'), [('success', True), ('failed', False)])
async def test_native_tool_calls_and_returns_are_tool_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    event_output: _RecorderCapture,
    outcome: Literal['success', 'failed'],
    success: bool,
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'native_agent.py').write_text(
        'from pydantic_ai import Agent\nagent = Agent(name="native")\n',
        encoding='utf-8',
    )
    invocation = launch(tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'native_agent:agent'})
    monkeypatch.delitem(sys.modules, 'native_agent', raising=False)
    module = import_generated_agent(invocation, monkeypatch)
    agent: Agent[None, str] = module.agent
    observed_call_counts: list[tuple[str, int]] = []

    def observe_call_lifecycle(_ctx: RunContext[None], event: AgentStreamEvent) -> None:
        if (
            isinstance(event, (PartStartEvent, PartEndEvent))
            and isinstance(event.part, NativeToolCallPart)
            or isinstance(event, PartDeltaEvent)
            and isinstance(event.delta, ToolCallPartDelta)
        ):
            events = recorded_events(event_output.getvalue())
            starts = [event for event in events if event.type == 'tool.execution_start']
            observed_call_counts.append((type(event).__name__, len(starts)))

    agent.on_event(observe_call_lifecycle)

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls | dict[int, NativeToolCallPart | NativeToolReturnPart]]:
        yield {
            0: NativeToolCallPart(
                provider_name='function', tool_name='web_search', tool_call_id='native-id', args='{"query":'
            )
        }
        yield {0: DeltaToolCall(json_args='"Pydantic"}')}
        yield {
            1: NativeToolReturnPart(
                provider_name='function',
                tool_name='web_search',
                tool_call_id='native-id',
                content={'results': ['Pydantic docs']},
                outcome=outcome,
            )
        }
        yield 'answer'

    async with agent.run_stream_events('search', model=FunctionModel(stream_function=stream)) as events:
        _ = [type(event).__name__ async for event in events]
    module._recorder.finish(exit_code=0)

    records = recorded_events(event_output.getvalue())
    starts = [event.data for event in records if event.type == 'tool.execution_start']
    completions = [event.data for event in records if event.type == 'tool.execution_complete']
    assert observed_call_counts == [('PartStartEvent', 0), ('PartDeltaEvent', 0), ('PartEndEvent', 1)]
    assert starts == [
        {
            'toolCallId': 'native-id',
            'toolName': 'web_search',
            'input': {'query': 'Pydantic'},
            'sourceType': 'native_tool',
        }
    ]
    assert completions == [
        {
            'toolCallId': 'native-id',
            'toolName': 'web_search',
            'success': success,
            'status': outcome,
            'output': {'results': ['Pydantic docs']},
            **({} if success else {'error': {'results': ['Pydantic docs']}}),
            'sourceType': 'native_tool',
        }
    ]


async def test_native_tool_part_replacement_is_recorded_once_per_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_output: _RecorderCapture
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'native_agent.py').write_text(
        'from pydantic_ai import Agent\nagent = Agent(name="native")\n',
        encoding='utf-8',
    )
    invocation = launch(tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'native_agent:agent'})
    monkeypatch.delitem(sys.modules, 'native_agent', raising=False)
    module = import_generated_agent(invocation, monkeypatch)
    agent: Agent[None, str] = module.agent

    @agent.tool_plain
    def continue_run() -> str:
        return 'continue'

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls | dict[int, NativeToolCallPart | NativeToolReturnPart]]:
        if len(messages) == 1:
            yield {0: NativeToolCallPart(provider_name='function', tool_name='web_search', tool_call_id='native-id')}
            yield {
                0: NativeToolCallPart(
                    provider_name='function',
                    tool_name='web_search',
                    tool_call_id='native-id',
                    args={'query': 'canonical input'},
                )
            }
            yield {
                1: NativeToolReturnPart(
                    provider_name='function',
                    tool_name='web_search',
                    tool_call_id='native-id',
                    content={'results': ['stale first result']},
                )
            }
            yield {
                1: NativeToolReturnPart(
                    provider_name='function',
                    tool_name='web_search',
                    tool_call_id='native-id',
                    content={'results': ['first final result']},
                )
            }
            yield {
                1: NativeToolReturnPart(
                    provider_name='function',
                    tool_name='web_search',
                    tool_call_id='native-id',
                    content={'results': ['first last result']},
                )
            }
            yield {2: DeltaToolCall(name='continue_run', json_args='{}', tool_call_id='continue-id')}
        else:
            yield {
                0: NativeToolCallPart(
                    provider_name='function',
                    tool_name='web_search',
                    tool_call_id='native-id',
                    args={'query': 'later response'},
                )
            }
            yield {
                1: NativeToolReturnPart(
                    provider_name='function',
                    tool_name='web_search',
                    tool_call_id='native-id',
                    content={'results': ['stale later result']},
                )
            }
            yield {
                1: NativeToolReturnPart(
                    provider_name='function',
                    tool_name='web_search',
                    tool_call_id='native-id',
                    content={'results': ['later final result']},
                )
            }
            yield {
                1: NativeToolReturnPart(
                    provider_name='function',
                    tool_name='web_search',
                    tool_call_id='native-id',
                    content={'results': ['later last result']},
                )
            }
            yield 'answer'

    async with agent.run_stream_events('search', model=FunctionModel(stream_function=stream)) as events:
        _ = [type(event).__name__ async for event in events]
    module._recorder.finish(exit_code=0)

    events = recorded_events(event_output.getvalue())
    parsed = parse_log(tmp_path, event_output.getvalue())
    starts = [event.data for event in events if event.type == 'tool.execution_start']
    completions = [event.data for event in events if event.type == 'tool.execution_complete']
    native_completions = [event for event in completions if event.get('sourceType') == 'native_tool']
    assert parsed.log_entries == events
    assert starts == [
        {
            'toolCallId': 'native-id',
            'toolName': 'web_search',
            'input': {'query': 'canonical input'},
            'sourceType': 'native_tool',
        },
        {'toolCallId': 'continue-id', 'toolName': 'continue_run', 'input': {}},
        {
            'toolCallId': 'native-id',
            'toolName': 'web_search',
            'input': {'query': 'later response'},
            'sourceType': 'native_tool',
        },
    ]
    assert native_completions == [
        {
            'toolCallId': 'native-id',
            'toolName': 'web_search',
            'success': True,
            'status': 'success',
            'output': {'results': ['first last result']},
            'sourceType': 'native_tool',
        },
        {
            'toolCallId': 'native-id',
            'toolName': 'web_search',
            'success': True,
            'status': 'success',
            'output': {'results': ['later last result']},
            'sourceType': 'native_tool',
        },
    ]
    assert [event.type for event in events].count('tool.execution_start') == 3
    assert '**Tool calls:** 3' in parsed.markdown.split(' · ')


async def test_native_tool_return_is_flushed_when_stream_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_output: _RecorderCapture
) -> None:
    invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'))
    module = import_generated_agent(invocation, monkeypatch)
    agent: Agent[None, str] = module.agent

    async def broken_stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls | dict[int, NativeToolCallPart | NativeToolReturnPart]]:
        yield {
            0: NativeToolReturnPart(
                provider_name='function',
                tool_name='web_search',
                tool_call_id='native-id',
                content={'results': ['observed before failure']},
            )
        }
        raise RuntimeError('provider failed')

    with pytest.raises(RuntimeError, match='provider failed'):
        async with agent.run_stream_events('search', model=FunctionModel(stream_function=broken_stream)) as events:
            _ = [type(event).__name__ async for event in events]
    module._recorder.finish(exit_code=1)

    events = recorded_events(event_output.getvalue())
    parsed = parse_log(tmp_path, event_output.getvalue())
    completions = [event for event in events if event.type == 'tool.execution_complete']
    assert parsed.log_entries == events
    assert len(completions) == 1
    assert completions[0].data == {
        'toolCallId': 'native-id',
        'toolName': 'web_search',
        'success': True,
        'status': 'success',
        'output': {'results': ['observed before failure']},
        'sourceType': 'native_tool',
    }
    assert events[-1].type == 'session.result'
    assert events[-1].data['status'] == 'failure'


async def test_tool_event_inputs_preserve_json_scalars_arrays_null_and_malformed_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_output: _RecorderCapture
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'argument_agent.py').write_text(
        'from pydantic_ai import Agent\n'
        'agent = Agent(name="arguments", retries=5)\n'
        '@agent.tool_plain\n'
        'def object_tool(value: str) -> str:\n'
        '    return value\n',
        encoding='utf-8',
    )
    invocation = launch(tmp_path, {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'argument_agent:agent'})
    module = import_generated_agent(invocation, monkeypatch)
    agent: Agent[None, str] = module.agent
    raw_arguments = ['7', '[1,2]', 'null', '{malformed', '{"value":"valid"}']

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        (tool,) = info.function_tools
        if len(messages) < 11:
            args = raw_arguments[(len(messages) - 1) // 2]
            yield {0: DeltaToolCall(name=tool.name, json_args=args)}
        else:
            yield 'done'

    result = await agent.run('preserve each submitted argument', model=FunctionModel(stream_function=stream))
    module._recorder.finish(exit_code=0)

    assert result.output == 'done'
    events = recorded_events(event_output.getvalue())
    starts = [event.data['input'] for event in events if event.type == 'tool.execution_start']
    completions = [event.data for event in events if event.type == 'tool.execution_complete']
    assert starts == [7, [1, 2], None, '{malformed', {'value': 'valid'}]
    assert [event['success'] for event in completions] == [False, False, False, False, True]
    assert completions[-1]['output'] == 'valid'


async def test_metadata_only_thinking_delta_does_not_become_the_string_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_output: _RecorderCapture
) -> None:
    invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'))
    module = import_generated_agent(invocation, monkeypatch)
    agent: Agent[None, str] = module.agent

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaThinkingPart]]:
        if len(messages) == 1:
            yield {0: DeltaThinkingPart(signature='provider-signature')}
        else:
            yield 'done'

    await agent.run('thinking metadata only', model=FunctionModel(stream_function=stream))
    module._recorder.finish(exit_code=0)

    events = recorded_events(event_output.getvalue())
    reasoning = [event.data['content'] for event in events if event.type == 'assistant.reasoning']
    assert reasoning == ['']


async def test_interrupted_stream_has_a_failure_terminal_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_output: _RecorderCapture
) -> None:
    invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'))
    module = import_generated_agent(invocation, monkeypatch)
    agent: Agent[None, str] = module.agent

    async def interrupted(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'before interruption'
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await agent.run('interrupt', model=FunctionModel(stream_function=interrupted))
    module._recorder.finish(exit_code=130)

    events = recorded_events(event_output.getvalue())
    assert events[-1].type == 'session.result'
    assert events[-1].data['status'] == 'failure'


def code_mode_off_args(tmp_path: Path) -> tuple[str, str]:
    """CLI arguments that point Pax at a settings database with code mode off.

    Pax folds tools into `run_code` by default, and `TestModel` cannot write code that runs.
    """
    from pydantic_ai_pax.config.settings_store import SettingsStore

    database = tmp_path / 'pax.db'
    SettingsStore(database).set('run.code_mode', False)
    return '--database', str(database)


@pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
@requires_pax
def test_the_generated_recorder_uses_the_dedicated_capture_descriptor(tmp_path: Path) -> None:
    invocation = launch(
        tmp_path,
        {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'capture_test_agent:agent'},
        extra_python_path=PAX_SOURCE,
    )
    (Path(invocation.cwd) / 'capture_test_agent.py').write_text(
        "from pydantic_ai import Agent\nagent = Agent(name='simple', instructions='Answer briefly.')\n",
        encoding='utf-8',
    )
    arguments = invocation.argv.copy()
    arguments[arguments.index('-m') + 1] = 'test'
    completed = subprocess.run(
        [sys.executable, *arguments, *code_mode_off_args(tmp_path)],
        cwd=invocation.cwd,
        env=invocation.env,
        input=invocation.stdin,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, f'{completed.stdout}\n{completed.stderr}'
    assert '\x1eGH-AW-SESSION/' not in completed.stdout
    parsed = parse_log(tmp_path, completed.stderr)
    assert parsed.log_entries[-1].type == 'session.result'
    assert parsed.log_entries[-1].data['status'] == 'success'


@pytest.mark.subprocess(reason='verifies SIGTERM handling in the generated launcher process')
@requires_pax
def test_sigterm_keeps_an_unterminated_recording_diagnostic(tmp_path: Path) -> None:
    invocation = launch(
        tmp_path,
        {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'interrupted_agent:agent'},
        extra_python_path=PAX_SOURCE,
    )
    (Path(invocation.cwd) / 'interrupted_agent.py').write_text(
        """import asyncio
import os

from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel

async def stream(messages, info):
    yield 'before interruption'
    # Signal readiness after the stream has produced text.
    os.write(int(os.environ['GH_AW_TEST_READY_FD']), b'1')
    await asyncio.Event().wait()

agent = Agent(FunctionModel(stream_function=stream))
""",
        encoding='utf-8',
    )
    arguments = invocation.argv.copy()
    model_index = arguments.index('-m')
    del arguments[model_index : model_index + 2]
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, 'rb', buffering=0) as ready, os.fdopen(write_fd, 'wb', buffering=0) as ready_writer:
        with subprocess.Popen(
            [sys.executable, *arguments, *code_mode_off_args(tmp_path)],
            cwd=invocation.cwd,
            env={**invocation.env, 'GH_AW_TEST_READY_FD': str(ready_writer.fileno())},
            pass_fds=(ready_writer.fileno(),),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as process:
            ready_writer.close()
            try:
                readable, _, _ = select.select([ready], [], [], 20)
                assert readable, 'the generated agent did not observe the streamed text'
                assert ready.read(1) == b'1'
                process.send_signal(signal.SIGTERM)
                stdout, stderr = process.communicate(timeout=10)
            finally:
                process.kill()
                process.communicate(timeout=10)

    assert process.returncode == -signal.SIGTERM, f'{stdout}\n{stderr}'
    assert '\x1eGH-AW-SESSION/' not in stdout
    parsed = parse_log(tmp_path, stderr)
    assert parsed.log_entries == []
    assert parsed.diagnostic_log_entries
    assert all(event.type != 'session.result' for event in parsed.diagnostic_log_entries)


@pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
@pytest.mark.parametrize(
    ('cli_fails', 'expected_exit_code', 'expected_status'),
    [(False, 0, 'success'), (True, 2, 'failure')],
    ids=['successful-cli', 'argument-error'],
)
@pytest.mark.parametrize('fail_every_terminal', [False, True], ids=['status-only-recovery', 'capture-write-failure'])
@requires_pax
def test_a_recorder_finish_write_failure_preserves_the_cli_result(
    tmp_path: Path, cli_fails: bool, expected_exit_code: int, expected_status: str, fail_every_terminal: bool
) -> None:
    invocation = launch(
        tmp_path,
        {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'finish_test_agent:agent'},
        extra_python_path=PAX_SOURCE,
    )
    (Path(invocation.cwd) / 'finish_test_agent.py').write_text(
        "from pydantic_ai import Agent\nagent = Agent(name='simple', instructions='Answer briefly.')\n",
        encoding='utf-8',
    )
    module_dir = invocation.python_path[0]
    (module_dir / 'sitecustomize.py').write_text(
        """import os

_fail_every_terminal = FAIL_EVERY_TERMINAL

class _FailTerminalWrites:
    def __init__(self, stream):
        self.stream = stream

    def write(self, value):
        line = bytes(value)
        if b'session.result' in line and (_fail_every_terminal or b'"usage"' in line):
            raise OSError('injected terminal recorder write failure')
        return self.stream.write(value)

    def flush(self):
        return self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)

_real_fdopen = os.fdopen
_capture_fd = None

def _fdopen(fd, *args, **kwargs):
    global _capture_fd
    stream = _real_fdopen(fd, *args, **kwargs)
    if _capture_fd is None:
        _capture_fd = fd
    if fd == _capture_fd:
        return _FailTerminalWrites(stream)
    return stream

os.fdopen = _fdopen
""".replace('FAIL_EVERY_TERMINAL', repr(fail_every_terminal)),
        encoding='utf-8',
    )
    arguments = invocation.argv.copy()
    arguments[arguments.index('-m') + 1] = 'test'
    extra_cli_args = ('--gh-aw-invalid',) if cli_fails else ()

    completed = subprocess.run(
        [sys.executable, *arguments, *code_mode_off_args(tmp_path), *extra_cli_args],
        cwd=invocation.cwd,
        env=invocation.env,
        input=invocation.stdin,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == expected_exit_code, f'{completed.stdout}\n{completed.stderr}'
    if cli_fails:
        assert 'unrecognized arguments: --gh-aw-invalid' in completed.stdout
    transcript = completed.stderr
    (tmp_path / 'launcher.stdout.log').write_text(completed.stdout, encoding='utf-8')
    (tmp_path / 'session.log').write_text(transcript, encoding='utf-8')
    parsed = parse_log(tmp_path, transcript)
    if fail_every_terminal:
        assert parsed.log_entries == []
        assert bool(parsed.diagnostic_log_entries) == (not cli_fails)
        assert 'Unable to emit the session result: injected terminal recorder write failure' in completed.stdout
    else:
        results = [event for event in parsed.log_entries if event.type == 'session.result']
        assert len(results) == 1
        assert results[0].data == {'status': expected_status, 'sourceType': 'pydantic-ai'}


# Imports, at interpreter exit, a stdlib module nothing imported earlier and a module nothing installs, the way a
# dependency imports lazily or tries an optional backend, then records the `sys.path` the run left behind.
LAZY_IMPORT_PROBE = """import atexit
import json
import os
import sys
from pathlib import Path


def _probe():
    assert 'tabnanny' not in sys.modules, 'the probe needs a module nothing imports before exit'
    import tabnanny
    try:
        import gh_aw_test_optional_dependency
    except ImportError:
        pass
    Path(os.environ['GH_AW_TEST_SYS_PATH']).write_text(json.dumps(sys.path))


atexit.register(_probe)
"""

CHECKOUT_MODULE = """import os
from pathlib import Path

with Path(os.environ['GH_AW_TEST_CHECKOUT_IMPORTS']).open('a') as handle:
    handle.write(f'{__name__}\\n')
"""


class TestLauncherProgram:
    """The `-c` program, run by the real interpreter with the bytes the launcher sends."""

    @staticmethod
    def program(tmp_path: Path) -> _Invocation:
        return launch(tmp_path / 'launch', proxy_env('openai', 'openai/gpt-5'))

    @staticmethod
    def run(tmp_path: Path, target: str, *cli_args: str) -> subprocess.CompletedProcess[str]:
        """Run the launcher over a module directory that a checkout file shadows."""
        invocation = TestLauncherProgram.program(tmp_path)
        program = invocation.program
        module_dir = tmp_path / 'module'
        module_dir.mkdir(parents=True, exist_ok=True)
        workspace = tmp_path / 'workspace'
        workspace.mkdir(parents=True, exist_ok=True)
        imports = tmp_path / 'imports.txt'

        (module_dir / 'gh_aw_agent.py').write_text(AGENT_MODULE.replace('NAME', 'module-directory'), encoding='utf-8')
        shutil.copyfile(invocation.python_path[0] / 'gh_aw_recording.py', module_dir / 'gh_aw_recording.py')
        # `load_agent` prepends the working directory to `sys.path`, so this is the
        # file the CLI would reach on its own.
        (workspace / 'gh_aw_agent.py').write_text(AGENT_MODULE.replace('NAME', 'checkout'), encoding='utf-8')

        return subprocess.run(
            [sys.executable, '-P', '-c', program, target, str(invocation.prompt_file), *cli_args],
            cwd=workspace,
            env={
                'PATH': os.environ['PATH'],
                'HOME': str(tmp_path / 'home'),
                'PYTHONPATH': f'{module_dir}:{PAX_SOURCE}',
                'GH_AW_TEST_IMPORTS': str(imports),
                'PYTHONIOENCODING': 'utf-8',
            },
            capture_output=True,
            text=True,
            input='',
            check=False,
        )

    @pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
    @requires_pax
    def test_the_agent_module_is_imported_once_and_not_from_the_checkout(self, tmp_path: Path) -> None:
        completed = self.run(
            tmp_path,
            'gh_aw_agent:agent',
            '-a',
            'gh_aw_agent:agent',
            '-m',
            'test',
            '-p',
            'hello',
            *code_mode_off_args(tmp_path),
        )

        assert completed.returncode == 0, completed.stderr
        # One line, from the module directory: the CLI reused the module the launcher
        # imported rather than importing anything a second time or reaching the
        # checkout copy.
        assert (tmp_path / 'imports.txt').read_text(encoding='utf-8') == 'module-directory\n'
        assert [event.type for event in recorded_events(completed.stderr)] == ['session.result']

    @pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
    @pytest.mark.parametrize(
        'pai_agent',
        [
            pytest.param(None, id='default'),
            pytest.param('agent.yaml', id='spec'),
            pytest.param('installed_agent:agent', id='installed-target'),
            pytest.param('checkout_agent:agent', id='checkout-hosted-target'),
        ],
    )
    @requires_pax
    def test_checkout_modules_do_not_shadow_installed_ones(self, tmp_path: Path, pai_agent: str | None) -> None:
        """The checkout reaches `sys.path` only for a target that lives there, and then after installed packages."""
        env = proxy_env('openai', 'openai/gpt-5')
        if pai_agent is not None:
            env['PAI_AGENT'] = pai_agent
        invocation = launch(tmp_path, env, extra_python_path=PAX_SOURCE)
        workspace = Path(invocation.cwd)
        for name in ('tabnanny', 'gh_aw_test_optional_dependency'):
            (workspace / f'{name}.py').write_text(CHECKOUT_MODULE, encoding='utf-8')
        (workspace / 'agent.yaml').write_text('name: spec\ninstructions: Answer briefly.\n', encoding='utf-8')
        (workspace / 'checkout_agent.py').write_text(
            "from pydantic_ai import Agent\nagent = Agent(name='checkout', instructions='Answer briefly.')\n",
            encoding='utf-8',
        )
        site_packages = tmp_path / 'site-packages'
        site_packages.mkdir()
        (site_packages / 'installed_agent.py').write_text(
            "from pydantic_ai import Agent\nagent = Agent(name='installed', instructions='Answer briefly.')\n",
            encoding='utf-8',
        )
        (site_packages / 'sitecustomize.py').write_text(LAZY_IMPORT_PROBE, encoding='utf-8')
        checkout_imports = tmp_path / 'checkout-imports.txt'
        runtime_path = tmp_path / 'sys-path.json'
        arguments = invocation.argv.copy()
        arguments[arguments.index('-m') + 1] = 'test'

        completed = subprocess.run(
            [sys.executable, *arguments, *code_mode_off_args(tmp_path)],
            cwd=workspace,
            env={
                **invocation.env,
                'PYTHONPATH': f'{invocation.env["PYTHONPATH"]}:{site_packages}',
                'GH_AW_TEST_CHECKOUT_IMPORTS': str(checkout_imports),
                'GH_AW_TEST_SYS_PATH': str(runtime_path),
            },
            input=invocation.stdin,
            capture_output=True,
            text=True,
            check=False,
        )

        assert completed.returncode == 0, completed.stdout
        assert [event.type for event in recorded_events(completed.stderr)][-1] == 'session.result'
        sys_path: list[str] = json.loads(runtime_path.read_text(encoding='utf-8'))
        if pai_agent == 'checkout_agent:agent':
            # The target needs the checkout, which is trusted agent code here: it comes after installed
            # packages, so an installed module or regular package wins, but a namespace package nothing has
            # imported yet can lose to a checkout package.
            assert str(workspace) in sys_path
            assert checkout_imports.read_text(encoding='utf-8') == 'gh_aw_test_optional_dependency\n'
        else:
            assert str(workspace) not in sys_path
            assert not checkout_imports.exists()

    @pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
    def test_a_target_that_is_not_an_agent_names_what_it_found(self, tmp_path: Path) -> None:
        (tmp_path / 'module').mkdir(parents=True, exist_ok=True)
        (tmp_path / 'module' / 'not_an_agent.py').write_text('agent = 1\n', encoding='utf-8')

        completed = self.run(tmp_path, 'not_an_agent:agent', '-a', 'not_an_agent:agent', '-m', 'test', '-p', 'hello')

        assert completed.returncode != 0
        assert 'TypeError: not_an_agent:agent is int, not pydantic_ai.Agent' in completed.stdout

    @pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
    def test_an_agent_that_raises_on_import_fails_with_its_traceback(self, tmp_path: Path) -> None:
        (tmp_path / 'module').mkdir(parents=True, exist_ok=True)
        (tmp_path / 'module' / 'broken_agent.py').write_text(
            "raise RuntimeError('the agent could not be built')\n", encoding='utf-8'
        )

        completed = self.run(tmp_path, 'broken_agent:agent', '-a', 'broken_agent:agent', '-m', 'test', '-p', 'hello')

        assert completed.returncode != 0
        assert 'Traceback (most recent call last)' in completed.stdout
        assert 'RuntimeError: the agent could not be built' in completed.stdout
        # The message `pai` prints instead of a traceback when its own load fails.
        assert 'Could not load agent' not in completed.stderr + completed.stdout

    @pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
    @requires_pax
    def test_cli_argument_error_finishes_the_generated_recorder_without_run_events(self, tmp_path: Path) -> None:
        invocation = launch(tmp_path, proxy_env('openai', 'openai/gpt-5'), extra_python_path=PAX_SOURCE)
        invalid_argument = '--gh-aw-invalid'
        completed = subprocess.run(
            [
                sys.executable,
                '-P',
                '-c',
                invocation.program,
                invocation.target,
                str(invocation.prompt_file),
                *invocation.cli_args,
                invalid_argument,
            ],
            cwd=invocation.cwd,
            env=invocation.env,
            input=invocation.stdin,
            capture_output=True,
            text=True,
            check=False,
        )

        assert completed.returncode == 2
        assert f'unrecognized arguments: {invalid_argument}' in completed.stdout
        assert 'AttributeError' not in completed.stdout
        parsed = parse_log(tmp_path, completed.stderr)
        assert len(parsed.log_entries) == 1
        event = parsed.log_entries[0]
        assert event.type == 'session.result'
        assert event.data == {'status': 'failure', 'sourceType': 'pydantic-ai'}

    @pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
    def test_a_custom_agent_import_failure_keeps_one_full_traceback(self, tmp_path: Path) -> None:
        workspace = tmp_path / 'workspace'
        workspace.mkdir()
        (workspace / 'broken_agent.py').write_text(
            "raise RuntimeError('the custom agent could not be built')\n", encoding='utf-8'
        )
        invocation = launch(
            tmp_path,
            {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'broken_agent:agent'},
            extra_python_path=PAX_SOURCE,
        )

        completed = subprocess.run(
            [
                sys.executable,
                '-P',
                '-c',
                invocation.program,
                invocation.target,
                str(invocation.prompt_file),
                *invocation.cli_args,
            ],
            cwd=invocation.cwd,
            env=invocation.env,
            input=invocation.stdin,
            capture_output=True,
            text=True,
            check=False,
        )

        assert completed.returncode != 0
        assert completed.stdout.count('Traceback (most recent call last)') == 1
        assert completed.stdout.count('RuntimeError: the custom agent could not be built') == 1
        assert 'Could not load agent' not in completed.stderr + completed.stdout
        parsed = parse_log(tmp_path, completed.stderr)
        assert [event.type for event in parsed.log_entries] == ['session.result']
        assert parsed.log_entries[0].data['status'] == 'failure'

    @pytest.mark.subprocess(reason='runs the generated gh-aw launcher program as a real script')
    @pytest.mark.parametrize('step_value', [pytest.param(None, id='unset'), pytest.param('0', id='step-sets-0')])
    @requires_pax
    def test_pax_runs_with_python_dotenv_disabled(self, tmp_path: Path, step_value: str | None) -> None:
        step_env: dict[str, str] = {} if step_value is None else {'PYTHON_DOTENV_DISABLED': step_value}
        invocation = launch(
            tmp_path,
            {**proxy_env('openai', 'openai/gpt-5'), 'PAI_AGENT': 'environment_agent:agent', **step_env},
            extra_python_path=PAX_SOURCE,
        )
        workspace = Path(invocation.cwd)
        (workspace / '.env').write_text('GH_AW_DOTENV_PROBE=loaded\n', encoding='utf-8')
        (workspace / 'environment_agent.py').write_text(
            """import json
import os
from pathlib import Path

from pydantic_ai import Agent

seen = {'import': os.environ.get('PYTHON_DOTENV_DISABLED')}
agent = Agent(name='environment')


@agent.instructions
def record() -> str:
    seen['run'] = os.environ.get('PYTHON_DOTENV_DISABLED')
    seen['probe'] = os.environ.get('GH_AW_DOTENV_PROBE')
    Path(__file__).with_name('seen.json').write_text(json.dumps(seen), encoding='utf-8')
    return 'Answer briefly.'
""",
            encoding='utf-8',
        )
        arguments = invocation.argv.copy()
        arguments[arguments.index('-m') + 1] = 'test'

        completed = subprocess.run(
            [sys.executable, *arguments, *code_mode_off_args(tmp_path)],
            cwd=workspace,
            env=invocation.env,
            input=invocation.stdin,
            capture_output=True,
            text=True,
            check=False,
        )

        assert completed.returncode == 0, completed.stdout
        # The agent module imports with the step's value: the default agent copies the environment for its commands then.
        assert json.loads((workspace / 'seen.json').read_text(encoding='utf-8')) == {
            'import': step_value,
            'run': '1',
            'probe': None,
        }


class TestLogParser:
    """The `log-parser` preserves trusted recorder events without inventing history."""

    def test_incomplete_recordings_are_diagnostics_only(self, tmp_path: Path) -> None:
        message = frame_event('assistant.message', {'content': 'observed before interruption', 'partial': True}, 0)
        terminal = frame_event('session.result', {'status': 'success', 'usage': {'output_tokens': 17}}, 1)
        invalid_json_signature = SIGNING_KEY.sign(b'1\n{broken}').hex()
        endings: dict[str, list[str]] = {
            'missing': [],
            'truncated': [terminal[:-1]],
            'gap': [frame_event('session.result', {'status': 'success'}, 2)],
            'wrong-key': [frame_event('session.result', {'status': 'success'}, 1, FORGED_SIGNING_KEY)],
            'post-terminal': [terminal, frame_event('assistant.message', {'content': 'after terminal'}, 2)],
            'second-result': [terminal, frame_event('session.result', {'status': 'failure'}, 2)],
            'terminal-replay': [terminal, terminal],
            'invalid-event': [frame_event('unknown.event', {}, 1)],
            'invalid-json': [f'\x1eGH-AW-SESSION/1/{invalid_json_signature} {{broken}}'],
        }

        parser = tmp_path / 'parser.cjs'
        parser.write_text(f'{behaviors().log_parser}\nmodule.exports = {{ parseLog }};\n', encoding='utf-8')
        batch_driver = tmp_path / 'batch_driver.cjs'
        batch_driver.write_text(
            'const fs = require("fs");\n'
            'const { parseLog } = require("./parser.cjs");\n'
            'const inputs = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));\n'
            'const out = {};\n'
            'for (const [k, v] of Object.entries(inputs)) out[k] = parseLog(v);\n'
            'process.stdout.write(JSON.stringify(out));\n',
            encoding='utf-8',
        )
        inputs_file = tmp_path / 'inputs.json'
        inputs_file.write_text(
            json.dumps({name: framed_log(message, *records) for name, records in endings.items()}),
            encoding='utf-8',
        )
        completed = subprocess.run(
            ['node', str(batch_driver), str(inputs_file)],
            env={'PATH': os.environ['PATH']},
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        raw_results: dict[str, object] = json.loads(completed.stdout)

        for ending in endings:
            parsed = _ParsedLog.model_validate(raw_results[ending])
            assert parsed.log_entries == [], ending
            assert parsed.diagnostic_log_entries[0].data == {
                'content': 'observed before interruption',
                'partial': True,
            }, ending
            assert parsed.markdown.startswith('Incomplete agent recording:'), ending
            assert '**Status:**' not in parsed.markdown, ending
            assert '**Tokens:**' not in parsed.markdown, ending

    @pytest.mark.parametrize('status', ['success', 'failure'])
    def test_terminal_recordings_preserve_the_observed_outcome(self, tmp_path: Path, status: str) -> None:
        message = frame_event('assistant.message', {'content': 'observed', 'partial': status == 'failure'}, 0)
        terminal = frame_event('session.result', {'status': status, 'usage': {'output_tokens': 17}}, 1)

        parsed = parse_log(tmp_path, framed_log(message, terminal))

        assert [event.type for event in parsed.log_entries] == ['assistant.message', 'session.result']
        assert parsed.log_entries[-1].data['status'] == status
        assert parsed.diagnostic_log_entries == []
        assert parsed.markdown == f'**Status:** {status} · **Tool calls:** 0 · **Tokens:** 17'

    def test_canonical_events_roundtrip_and_summary_omits_the_prompt(self, tmp_path: Path) -> None:
        prompt = 'secret user prompt'
        records = [
            frame_event(
                'session.init',
                {
                    'sourceEngine': 'pydantic-ai',
                    'model': 'function:test',
                    'sessionId': 'conversation-id',
                    'cwd': '/workspace',
                },
                0,
            ),
            frame_event('user.message', {'content': prompt}, 1),
            frame_event('assistant.message', {'content': 'answer'}, 2),
            frame_event(
                'tool.execution_start',
                {'toolCallId': 'call-1', 'toolName': 'read_file', 'input': {'path': 'README.md'}},
                3,
            ),
            frame_event(
                'tool.execution_complete',
                {'toolCallId': 'call-1', 'toolName': 'read_file', 'success': True, 'output': 'contents'},
                4,
            ),
            frame_event(
                'session.result',
                {'status': 'success', 'sourceType': 'pydantic-ai', 'usage': {'input_tokens': 3, 'output_tokens': 2}},
                5,
            ),
        ]

        parsed = parse_log(tmp_path, framed_log(*records))

        assert [event.type for event in parsed.log_entries] == [
            'session.init',
            'user.message',
            'assistant.message',
            'tool.execution_start',
            'tool.execution_complete',
            'session.result',
        ]
        assert parsed.log_entries[3].data == {
            'toolCallId': 'call-1',
            'toolName': 'read_file',
            'input': {'path': 'README.md'},
        }
        assert parsed.log_entries[4].data['output'] == 'contents'
        assert parsed.markdown == '**Status:** success · **Tool calls:** 1 · **Tokens:** 5'
        assert prompt not in parsed.markdown

    def test_malformed_adjacent_and_wrong_signature_frames_are_ignored(self, tmp_path: Path) -> None:
        trusted_message = frame_event('assistant.message', {'content': 'kept'}, 0)
        trusted_completion = frame_event(
            'tool.execution_complete',
            {'toolCallId': 'trusted-tool', 'toolName': 'shell', 'success': False, 'status': 'failure'},
            1,
        )
        trusted_result = frame_event(
            'session.result',
            {'status': 'failure', 'sourceType': 'pydantic-ai', 'usage': {'input_tokens': 100, 'output_tokens': 11}},
            2,
        )
        forged_event = json.dumps(
            {'type': 'session.result', 'data': {'status': 'failure'}, 'id': 'forged'}, separators=(',', ':')
        )
        untrusted = f'\x1eGH-AW-SESSION/0/{"f" * 128} {forged_event}'
        forged_completion = frame_event(
            'tool.execution_complete',
            {'toolCallId': 'forged-tool', 'toolName': 'shell', 'success': True, 'status': 'success'},
            2,
            FORGED_SIGNING_KEY,
        )
        forged_result = frame_event(
            'session.result',
            {'status': 'success', 'sourceType': 'pydantic-ai', 'usage': {'input_tokens': 1, 'output_tokens': 1}},
            2,
            FORGED_SIGNING_KEY,
        )
        forged_public_key = (
            FORGED_SIGNING_KEY.public_key()
            .public_bytes(
                encoding=serialization.Encoding.DER,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            .hex()
        )
        later_header = f'\x1eGH-AW-SESSION-PUBKEY:{forged_public_key}\x1e'
        parsed = parse_log(
            tmp_path,
            framed_log(
                'not json',
                untrusted,
                later_header,
                f'\x1eGH-AW-SESSION/0/{"f" * 128} {{bad',
                trusted_message,
                trusted_message,
                trusted_completion,
                forged_completion,
                forged_result,
                trusted_result,
            ),
        )

        assert [event.type for event in parsed.log_entries] == [
            'assistant.message',
            'tool.execution_complete',
            'session.result',
        ]
        assert parsed.log_entries[0].data == {'content': 'kept'}
        assert parsed.log_entries[1].data['toolCallId'] == 'trusted-tool'
        assert parsed.log_entries[2].data['status'] == 'failure'
        assert parsed.log_entries[2].data['usage'] == {'input_tokens': 100, 'output_tokens': 11}
        assert parsed.markdown == '**Status:** failure · **Tool calls:** 0 · **Tokens:** 111'

    def test_unframed_legacy_shaped_output_does_not_create_session_events(self, tmp_path: Path) -> None:
        parsed = parse_log(
            tmp_path,
            '[pydantic-ai] start\n{"msg":"ordinary output"}\n{"type":"tool_call","tool":"shell"}',
        )

        assert parsed.log_entries == []
        assert parsed.markdown == 'No recorded agent events.'

    def test_frame_shaped_model_and_error_text_do_not_become_events(self, tmp_path: Path) -> None:
        fake_event = json.dumps(
            {'type': 'session.result', 'data': {'status': 'failure'}, 'id': 'forged'}, separators=(',', ':')
        )
        fake_frame = f'\x1eGH-AW-SESSION/0/{"f" * 128} {fake_event}'
        assistant = frame_event('assistant.message', {'content': f'private-token answer\n{fake_frame}'}, 0)
        result = frame_event('session.result', {'status': 'failure', 'sourceType': 'pydantic-ai'}, 1)
        parsed = parse_log(
            tmp_path,
            framed_log('::add-mask::private-token', '::add-mask::failure', assistant, fake_frame, result),
        )

        assert [event.type for event in parsed.log_entries] == ['assistant.message', 'session.result']
        assert parsed.log_entries[0].data['content'] == f'private-token answer\n{fake_frame}'
        assert parsed.log_entries[1].data['status'] == 'failure'

    def test_unknown_usage_stays_absent_and_failure_status_is_preserved(self, tmp_path: Path) -> None:
        result = frame_event('session.result', {'status': 'failure', 'sourceType': 'pydantic-ai'}, 0)

        parsed = parse_log(tmp_path, framed_log(result))

        assert parsed.log_entries[0].data == {'status': 'failure', 'sourceType': 'pydantic-ai'}
        assert parsed.markdown == '**Status:** failure · **Tool calls:** 0'
