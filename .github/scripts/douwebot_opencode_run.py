"""Run OpenCode or Vibe with read-only tools; `main` runs the douwebot fallback review on the pinned PR checkout."""

from __future__ import annotations

import http.client
import itertools
import json
import os
import re
import secrets
import signal
import subprocess
import tempfile
import threading
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import FrameType
from typing import Annotated, Literal, TextIO, TypeVar
from urllib.parse import quote

import mistral_vibe
from douwebot_opencode_result import final_text
from publish_douwebot_review import ReviewEngine, ReviewResult
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

T = TypeVar('T')
_EVENT = TypeAdapter(dict[str, object])
_TOKENS = TypeAdapter(dict[str, float | dict[str, float]])
# The shape of every error type OpenCode 2.2.5 sets, such as `provider.auth` or `unknown`.
ERROR_TYPE = re.compile(r'[a-z][a-z.-]*')
# The shape of a provider's own error code, such as Z.AI's `1302` request-rate limit or Mistral's `2304` Vibe budget.
PROVIDER_CODE = re.compile(r'[0-9]{1,6}')
# The shape of an OpenCode Go usage window's name, such as `5 hour`, `weekly` or `monthly`.
GO_LIMIT_NAME = re.compile(r'(?:[0-9]{1,3} )?[a-z]{1,10}')
# The shape of an OpenCode 2.2.5 session id, such as `ses_dd1f990caffeLsBQfyyXPP69Ly`.
SESSION_ID = re.compile(r'ses_[0-9A-Za-z]{1,64}')
LOGFIRE_URL = 'https://logfire-api.pydantic.dev'


@dataclass(frozen=True)
class Provider:
    """A provider of a review model, the CLI that runs it, its account key, and its douwebot receipt engine."""

    name: str
    model: str
    key_variable: str
    """The variable the CLI reads the provider's key from."""
    secret_variable: str | None
    """The workflow variable that holds this account's key, or `None` for a provider that serves without a key."""
    plan: str
    """The subscription the job log names for this account."""
    review_engine: ReviewEngine
    handover_errors: frozenset[str]
    """OpenCode error types that hand a run this provider refused to the next provider in the chain."""
    restart_on_rate_limit: bool = False
    """Whether a `provider.rate-limit` after the run finished a step hands the run to the next provider anew."""
    restart_on_failure: bool = False
    """Whether an error in the caller's `restart_errors` hands the run to the next provider anew, after steps or not."""
    declares_model: bool = False
    """Whether the run's config declares `model`, so OpenCode 2.2.5 runs a model its bundled catalog lacks."""
    cli: Literal['opencode', 'vibe'] = 'opencode'
    """The CLI that runs the model: OpenCode, or Mistral's Vibe for a Mistral link."""


# OpenCode 2.2.5 types a spent OpenCode Go usage window `provider.go-limit`, and a quota it cannot name
# `provider.quota`. It also types any 402, and a Z.AI 429 whose message names a plan, quota or balance limit, such as
# codes 1308, 1309 and 1310, `provider.quota`. It retries any other 429, such as 1302 rate limits and 1305 overload,
# and types one that outlasts its retries `provider.rate-limit`: `classify` in
# https://github.com/anomalyco/opencode/blob/v2.2.5/packages/ai/src/provider-error.ts
OPENCODE_GO = Provider(
    'opencode-go',
    'opencode-go/deepseek-v4.1-flash',
    'OPENCODE_API_KEY',
    'OPENCODE_API_KEY',
    'OpenCode Go',
    'opencode',
    frozenset({'provider.go-limit', 'provider.quota'}),
    restart_on_failure=True,
)
# A second OpenCode Go subscription, which only a configured chain runs.
OPENCODE_GO_2 = replace(OPENCODE_GO, secret_variable='OPENCODE_API_KEY_2', plan='OpenCode Go 2')
# The GLM Coding Plan, on its own coding endpoint. OpenCode 2.2.5 reads its key from `ZHIPU_API_KEY` only. A configured
# chain's next link takes a run the Coding Plan's quota or rate limit refused, and restarts a run it rate-limited after
# steps.
ZAI = Provider(
    'zai-coding-plan',
    'zai-coding-plan/glm-5.4',
    'ZHIPU_API_KEY',
    'ZAI_API_KEY',
    'the Coding Plan',
    'opencode-zai',
    frozenset({'provider.quota', 'provider.rate-limit'}),
    restart_on_rate_limit=True,
    declares_model=True,
)
# The entry a run's config declares for a model, when its provider declares the model. OpenCode 2.2.5's bundled catalog
# lacks GLM-5.4 and gives a declared model it lacks a 200,000-token context and a 32,000-token output limit, so this
# entry restores the limits https://models.dev/api.json lists for `zai-coding-plan/glm-5.4`. Its settings are the ones
# OpenCode 2.2.5 spells for the `low` variant of a Coding Plan model (`zaiChat` in packages/core/src/variant.ts), which
# send Z.AI `reasoning_effort: "low"`. Set on the model rather than chosen as a variant, they also reach the agents
# that title, compact and summarize the run.
MODEL_DECLARATIONS: dict[str, dict[str, object]] = {
    'zai-coding-plan/glm-5.4': {
        'limit': {'context': 1_000_000, 'output': 131_072},
        'settings': {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoningEffort': 'low'},
    },
}
# OpenCode Zen's free models, with no key: OpenCode 2.2.5 then sends Zen the key `public`. Zen reports a spent free
# allowance as `FreeUsageLimitError`, which OpenCode 2.2.5 types `provider.free-limit`: `toSessionError` in
# https://github.com/anomalyco/opencode/blob/v2.2.5/packages/core/src/session/to-session-error.ts
# Zen also answers 403 `RegionError` for a model it does not serve in the runner's country, which OpenCode types
# `provider.auth`. The link sends no key of its own, so that refusal is about the model, and the next link serves.
OPENCODE_ZEN_FREE = Provider(
    'opencode',
    'opencode/hy4-flash-free',
    'OPENCODE_API_KEY',
    None,
    'the OpenCode Zen free tier',
    'opencode',
    frozenset({'provider.auth', 'provider.free-limit', 'provider.quota', 'provider.rate-limit'}),
)
# Mistral's API through Mistral's own Vibe CLI, with the key the `MISTRAL_API_KEY` secret holds, the Mistral Pro
# subscription's. Vibe reads the key from `MISTRAL_API_KEY`. Usage through Vibe counts toward the subscription's Vibe
# allowance. Usage through any other client counts toward its API allowance, even with the same key: on 2026-12-01 a raw
# chat completion with the key answered 402 `2303`, a spent API allowance, while Vibe served the same request. A spent
# Vibe allowance answers 402 `2304`. `mistral_vibe.failure` types a 402 `provider.quota`, and a 429 that outlasts Vibe's
# retries, such as a `1300` rate limit or a `3505` lack of capacity, `provider.rate-limit`, as OpenCode 2.2.5 does. See
# https://docs.mistral.ai/admin/billing-usage/subscriptions and https://docs.mistral.ai/resources/error-glossary
MISTRAL = Provider(
    'mistral',
    'mistral/deepseek-v4-1-flash-1017',
    'MISTRAL_API_KEY',
    'MISTRAL_API_KEY',
    'Mistral Vibe',
    'opencode',
    frozenset({'provider.quota', 'provider.rate-limit'}),
    restart_on_rate_limit=True,
    restart_on_failure=True,
    cli='vibe',
)
# A second Mistral Pro subscription, which only a configured chain runs.
MISTRAL_2 = replace(MISTRAL, secret_variable='MISTRAL_API_KEY_2', plan='Mistral Vibe 2')
# Refuseless's OpenAI-compatible API, which only a configured chain runs. Its 402 codes `insufficient_credits`,
# `insufficient_credits_for_hold`, `key_budget_exceeded` and `key_daily_budget_exceeded` come out of OpenCode 2.2.5 as
# `provider.quota`. Its 429 codes `rate_limit_exceeded`, `model_busy` and `model_warming` come out as
# `provider.rate-limit` once they outlast OpenCode's retries. See https://docs.refuseless.com/guides/errors.md
REFUSELESS = Provider(
    'refuseless',
    'refuseless/deepseek-v4.1-flash-fast',
    'REFUSELESS_API_KEY',
    'REFUSELESS_API_KEY',
    'Refuseless',
    'opencode',
    frozenset({'provider.quota', 'provider.rate-limit'}),
    restart_on_rate_limit=True,
    restart_on_failure=True,
    declares_model=True,
)
# What a run's config declares about a provider, beside the model and the link's `key_variable` as `env`. OpenCode 2.2.5
# otherwise learns Refuseless's package, endpoint and key variable only from the catalog it fetches while it runs.
PROVIDER_DECLARATIONS: dict[str, dict[str, object]] = {
    'refuseless': {
        'package': '@opencode/ai/providers/openai-compatible',
        # https://docs.refuseless.com/quickstart.md
        'settings': {'baseURL': 'https://api.refuseless.com/v1'},
    },
}
# The links a `PR_REVIEW_MODEL_CHAIN` entry can name, by provider and the secret the entry names. An entry changes
# only the model, so it can hand a key only to the provider that key belongs to, and only Zen runs without a key.
# douwebot passes no configured chain, so no douwebot receipt names a link's `review_engine`. Give each served model
# its own `ReviewEngine` before douwebot runs a configured chain.
CHAIN_LINKS = {
    (provider.name, provider.secret_variable): provider
    for provider in (OPENCODE_GO, OPENCODE_GO_2, ZAI, OPENCODE_ZEN_FREE, MISTRAL, MISTRAL_2, REFUSELESS)
}


class ChainEntry(BaseModel):
    """One `PR_REVIEW_MODEL_CHAIN` entry: an OpenCode `provider/model` id and the name of the secret it runs with."""

    model_config = ConfigDict(extra='forbid')

    model: str = Field(pattern=r'^[a-z0-9-]+/[a-z0-9][a-z0-9.-]*$')
    secret: str | None


_CHAIN = TypeAdapter(Annotated[list[ChainEntry], Field(min_length=1)])


class AnswerRejected(ValueError):
    """A caller's `validate` rejected the answer a run served; its message names why without repeating the answer."""


class AnswerInvalid(AnswerRejected):
    """The answer's text failed the caller's schema, which a correction turn can ask the model to fix.

    Raise it only after reading every line of the run's stream as an event.
    """


@dataclass
class Attempt:
    """One run of the fallback chain. A run whose process failed also records its stream's last `error` event."""

    provider: Provider
    started: int = field(default_factory=time.time_ns)
    """When the run started, in nanoseconds since the epoch."""
    ended: int = 0
    """When the run's process exited or was interrupted, in nanoseconds since the epoch; 0 while it runs."""
    steps: int | None = None
    """The `step_finish` events in the run's stream; `None` until the run's process ends."""
    tokens: int | None = None
    """The tokens those events report, every kind summed; `None` until the run's process ends."""
    tokens_by_kind: Counter[str] = field(default_factory=Counter[str])
    """The tokens by kind, as `step_tokens` names them."""
    error_type: str | None = None
    status: int | None = None
    code: str | None = None
    """The provider's own error code from the response body, such as Z.AI's `1302` or Mistral's `1300`."""
    limit_name: str | None = None
    """The OpenCode Go usage window that refused the run with `provider.go-limit`, such as `5 hour`."""
    retry_after_ms: int | None = None
    """The milliseconds OpenCode Go's `Retry-After` asked a `provider.go-limit` refusal to wait, from `retryAfterMs`."""
    finished: bool | None = None
    """Whether the failed run's stream holds a `step_finish` event; `None` while the run has not failed."""
    rejected: bool = False
    """Whether the caller's `validate` rejected the answer the run served."""
    correction_turn: bool = False
    """Whether the run continued its session once to correct an answer that failed the caller's schema."""


def step_tokens(line: str) -> Counter[str] | None:
    """Return the tokens a `step_finish` event reports by kind, such as `input` or `cache.read`, or None otherwise."""
    try:
        event = _EVENT.validate_json(line)
        if event.get('type') != 'step_finish':
            return None
        part = _EVENT.validate_python(event.get('part'))
        tokens = _TOKENS.validate_python(part.get('tokens', {}))
    except ValidationError:
        # A validation error repeats its input, a stream line can hold model text, and job logs are public.
        raise ValueError('OpenCode wrote an invalid stream event') from None
    kinds: Counter[str] = Counter()
    for kind, value in tokens.items():
        if isinstance(value, dict):
            kinds.update({f'{kind}.{name}': int(count) for name, count in value.items()})
        else:
            kinds[kind] += int(value)
    return kinds


def logfire_endpoint() -> str:
    """The Logfire base URL from `LOGFIRE_URL`, or Logfire's default."""
    return (os.environ.get('LOGFIRE_URL') or LOGFIRE_URL).rstrip('/')


def otlp_span(
    name: str,
    attributes: Mapping[str, str | int | bool],
    started: int,
    ended: int,
    *,
    trace_id: str,
    span_id: str,
    parent_id: str | None = None,
    failed: bool,
) -> dict[str, object]:
    """Build one OTLP/JSON span; `failed` sets its status to error."""
    return {
        'traceId': trace_id,
        'spanId': span_id,
        **({'parentSpanId': parent_id} if parent_id else {}),
        'name': name,
        'kind': 1,
        'startTimeUnixNano': str(started),
        'endTimeUnixNano': str(ended),
        'attributes': [
            {
                'key': key,
                'value': {'boolValue': value}
                if isinstance(value, bool)
                else {'intValue': str(value)}
                if isinstance(value, int)
                else {'stringValue': value},
            }
            for key, value in attributes.items()
        ],
        # OTLP's `STATUS_CODE_ERROR`.
        **({'status': {'code': 2}} if failed else {}),
    }


def export_spans(token: str, service: str, spans: list[dict[str, object]], *, timeout: float = 30) -> None:
    """Send `spans` to Logfire over OTLP/HTTP as `service`; a failed export only warns."""
    resource = {'attributes': [{'key': 'service.name', 'value': {'stringValue': service}}]}
    body = {'resourceSpans': [{'resource': resource, 'scopeSpans': [{'scope': {'name': service}, 'spans': spans}]}]}
    request = urllib.request.Request(
        f'{logfire_endpoint()}/v1/traces',
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': token},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout):
            pass
    # Callers export while a failed run's own exception propagates, so a failed export must not replace it.
    except (OSError, ValueError, http.client.HTTPException) as error:
        print(f'::warning::Could not export spans to Logfire: {error}')


def interrupt(signum: int, frame: FrameType | None) -> None:
    """Raise `KeyboardInterrupt` once, then ignore cancellation's later signals while spans export."""
    del signum, frame
    for each in (signal.SIGINT, signal.SIGTERM):
        signal.signal(each, signal.SIG_IGN)
    raise KeyboardInterrupt


def attempt_span_fields(attempts: list[Attempt], prefix: str) -> dict[str, str | int | bool]:
    """Summarize the chain's attempts for a caller's parent workflow span."""
    if not attempts:
        return {}
    # The provider, model and plan of the last run, which served the task or failed it.
    last = attempts[-1]
    failure = {'error_type': last.error_type, 'error_status': last.status, 'error_code': last.code}
    return {
        f'{prefix}.provider': last.provider.name,
        f'{prefix}.model': last.provider.model,
        f'{prefix}.plan': last.provider.plan,
        f'{prefix}.attempts': len(attempts),
        **{f'{prefix}.{key}': value for key, value in failure.items() if value is not None},
        **({} if last.finished is None else {f'{prefix}.step_finish': last.finished}),
        # Only a restart moves the chain past a run that finished a step or served a rejected answer.
        **({f'{prefix}.restarted': True} if any(run.finished or run.rejected for run in attempts[:-1]) else {}),
    }


def cli_runner(
    prompts: Mapping[str, str] | Mapping[Literal['opencode', 'vibe'], str], *, cwd: Path, deadline: float
) -> Callable[[list[str], dict[str, str], TextIO, Provider], Usage]:
    """Return a `run_with_fallback` runner dispatching each provider to OpenCode or Vibe."""

    def launch(command: list[str], cli_env: dict[str, str], log: TextIO, provider: Provider) -> Usage:
        runner = run_vibe if provider.cli == 'vibe' else run_opencode
        return runner(
            command, prompts[provider.cli], cwd=cwd, env=cli_env, log=log, seconds=deadline - time.monotonic()
        )

    return launch


def correction_runner(
    template: str, *, cwd: Path, deadline: float
) -> Callable[[list[str], dict[str, str], TextIO, Usage, AnswerInvalid], Usage]:
    """Return a `run_with_fallback` correction callback continuing the session on the same CLI."""

    def correct(
        command: list[str], cli_env: dict[str, str], log: TextIO, served: Usage, rejection: AnswerInvalid
    ) -> Usage:
        runner = run_vibe if served.cli == 'vibe' else run_opencode
        return served + runner(
            command,
            template.format(rejection=rejection),
            cwd=cwd,
            env=cli_env,
            log=log,
            seconds=deadline - time.monotonic(),
        )

    return correct


def check_symlinks(root: Path, *, skip_pr_head: bool = False) -> None:
    """Reject links which escape their checkout, do not resolve, or form a cycle."""
    root = root.resolve(strict=True)
    for directory, directories, files in os.walk(root, followlinks=False):
        if skip_pr_head and Path(directory) == root and 'pr-head' in directories:
            directories.remove('pr-head')
        if '.git' in directories:
            directories.remove('.git')
        for name in directories + files:
            path = Path(directory) / name
            if not path.is_symlink():
                continue
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise ValueError(f'Invalid symlink in review checkout: {path.relative_to(root)}') from exc
            if not target.is_relative_to(root):
                raise ValueError(f'Symlink escapes review checkout: {path.relative_to(root)}')
            if target.is_dir() and path.parent.is_relative_to(target):
                raise ValueError(f'Symlink loops through an ancestor: {path.relative_to(root)}')


def read_only_config(*, agent: str, provider: Provider, steps: int | None = None) -> dict[str, object]:
    """Allow only the read, grep and glob tools, and only `provider`."""
    # The wildcard deny covers external_directory for direct outside reads. OpenCode checks paths
    # lexically, so callers run check_symlinks to reject links that could escape `cwd`.
    permissions: list[dict[str, str]] = [
        {'action': '*', 'resource': '*', 'effect': 'deny'},
        *({'action': action, 'resource': '*', 'effect': 'allow'} for action in ('read', 'grep', 'glob')),
    ]
    policies: list[dict[str, str]] = [
        {'action': 'provider.use', 'resource': '*', 'effect': 'deny'},
        {'action': 'provider.use', 'resource': provider.name, 'effect': 'allow'},
        {'action': 'plugin.use', 'resource': '*', 'effect': 'deny'},
        {'action': 'mcp.use', 'resource': '*', 'effect': 'deny'},
        {'action': 'tool.use', 'resource': '*', 'effect': 'deny'},
        *({'action': 'tool.use', 'resource': f'{action}:*', 'effect': 'allow'} for action in ('read', 'grep', 'glob')),
    ]
    agent_config: dict[str, object] = {'mode': 'primary', 'permissions': permissions}
    if steps is not None:
        agent_config['steps'] = steps
    config: dict[str, object] = {
        'plugins': ['-opencode.browser'],
        'snapshots': False,
        'default_agent': agent,
        'permissions': permissions,
        'agents': {
            agent: agent_config,
            'title': {'model': provider.model},
            'compaction': {'model': provider.model},
            'summary': {'model': provider.model},
        },
        'policies': policies,
    }
    if provider.declares_model:
        # An empty entry leaves a model the catalog already has as it is.
        declaration = MODEL_DECLARATIONS.get(provider.model, {})
        models = {provider.model.partition('/')[2]: declaration}
        provider_declaration = PROVIDER_DECLARATIONS.get(provider.name, {})
        if provider_declaration:
            provider_declaration = provider_declaration | {'env': [provider.key_variable]}
        config['providers'] = {provider.name: provider_declaration | {'models': models}}
    return config


# The tools each CLI gives a read-only caller: Vibe 3.2.0 has no search tool, and runs with only `read_file`.
TOOLS = {
    'opencode': 'You have read, grep and glob tools only.',
    'vibe': 'You have `read_file` only, which reads a file, or lists a directory when given one. You have no search tool.',
}
# Errors that hand a run on from an OpenCode Go, Mistral or Refuseless link of a configured chain, before or after
# steps. OpenCode 2.2.5 retries retryable errors up to 10 times and Vibe retries for up to 5 minutes, so an error here
# either outlasted those retries or is not retryable on that provider, and the next link can still serve.
RESTART_ERRORS = frozenset({'provider.transport', 'provider.internal', 'provider.invalid-output', 'provider.quota'})


@dataclass
class Usage:
    """Steps and tokens a CLI run reported, and whether the runner stopped it at its time budget."""

    steps: int = 0
    tokens: int = 0
    tokens_by_kind: Counter[str] = field(default_factory=Counter[str])
    """The tokens by kind, as `step_tokens` names them."""
    stopped: bool = False
    seconds: int = 0
    cli: Literal['opencode', 'vibe'] = 'opencode'
    """The CLI that ran the task, which decides the format of its stream."""

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.steps + other.steps,
            self.tokens + other.tokens,
            self.tokens_by_kind + other.tokens_by_kind,
            self.stopped or other.stopped,
            self.seconds + other.seconds,
            self.cli,
        )


def final_text_for(cli: Literal['opencode', 'vibe'], stream: Path) -> str:
    """Return the final assistant message from a completed OpenCode or Vibe stream."""
    return mistral_vibe.final_text(stream) if cli == 'vibe' else final_text(stream)


def run_opencode(
    command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float
) -> Usage:
    """Stream the event log to `log`, counting steps and tokens, and stop the run at its time budget."""
    usage = Usage()
    started = time.monotonic()
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=cwd, env=env, encoding='utf-8'
    ) as process:

        def stop() -> None:
            usage.stopped = True
            process.kill()

        timer = threading.Timer(seconds, stop)
        timer.start()
        try:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(prompt)
            process.stdin.close()
            for line in process.stdout:
                log.write(line)
                tokens = step_tokens(line) if line.strip() else None
                if tokens is None:
                    continue
                usage.steps += 1
                usage.tokens += tokens.total()
                usage.tokens_by_kind += tokens
            process.wait()
        finally:
            timer.cancel()
    usage.seconds = round(time.monotonic() - started)
    if not usage.stopped and process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return usage


def run_vibe(command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], log: TextIO, seconds: float) -> Usage:
    """Stream Vibe's entries to `log`, stop the run at its time budget, and read its usage from its export."""
    usage = Usage(cli='vibe')
    home = Path(env['VIBE_HOME'])
    # A correction turn shares its first turn's output directory, so a turn that exports nothing, such as one killed at
    # the time budget, would count the first turn's export again.
    (home / mistral_vibe.EXPORT).unlink(missing_ok=True)
    started = time.monotonic()
    # Vibe's stderr repeats the provider's error body, and job logs are public; the error is printed from its records.
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        cwd=cwd,
        env=env,
        encoding='utf-8',
    ) as process:

        def stop() -> None:
            usage.stopped = True
            # SIGTERM stops Vibe 3.2.0 as its own time limit does, so it still exports its usage.
            process.terminate()
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                process.kill()

        timer = threading.Timer(seconds, stop)
        timer.start()
        try:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(prompt)
            process.stdin.close()
            for line in process.stdout:
                log.write(line)
            process.wait()
        finally:
            timer.cancel()
    usage.seconds = round(time.monotonic() - started)
    usage.steps, usage.tokens_by_kind = mistral_vibe.usage(home)
    usage.tokens = usage.tokens_by_kind.total()
    if not usage.stopped:
        mistral_vibe.check_exit(home, process.returncode, command)
    return usage


def _stream_usage(output: Path) -> tuple[int, Counter[str]]:
    """Count a run's `step_finish` events and their tokens by kind, skipping every line that is not a valid event."""
    steps = 0
    tokens: Counter[str] = Counter()
    for line in output.read_bytes().decode(errors='replace').split('\n'):
        try:
            step = step_tokens(line)
        except ValueError:
            continue
        if step is not None:
            steps += 1
            tokens += step
    return steps, tokens


def _export_run(
    token: str, attempt: Attempt, resource: Mapping[str, str], *, trace_id: str, parent_id: str | None, served: bool
) -> None:
    """Export the `OpenCode run` span of one ended run, with its model, usage and how it failed, if `token` is set."""
    if not token:
        return
    token_kinds: dict[str, int] = (
        {
            'input_tokens': attempt.tokens_by_kind['input'],
            'output_tokens': attempt.tokens_by_kind['output'],
            'cache_read_tokens': attempt.tokens_by_kind['cache.read'],
            'reasoning_tokens': attempt.tokens_by_kind['reasoning'],
        }
        if attempt.tokens is not None
        else {}
    )
    fields = {
        'steps': attempt.steps,
        'tokens': attempt.tokens,
        **token_kinds,
        'error_type': attempt.error_type,
        'error_status': attempt.status,
        'error_code': attempt.code,
        'limit_name': attempt.limit_name,
        'retry_after_ms': attempt.retry_after_ms,
        'step_finish': attempt.finished,
        'rejected': attempt.rejected or None,
        'correction_turn': attempt.correction_turn or None,
    }
    values = {
        **resource,
        'opencode_fallback.provider': attempt.provider.name,
        'opencode_fallback.model': attempt.provider.model,
        **{f'opencode_fallback.{key}': value for key, value in fields.items() if value is not None},
    }
    span = otlp_span(
        'OpenCode run',
        values,
        attempt.started,
        attempt.ended,
        trace_id=trace_id,
        span_id=secrets.token_hex(8),
        parent_id=parent_id,
        failed=not served,
    )
    # The export waits between the runs of its chain, inside the time budget of the run after it.
    export_spans(token, 'opencode-fallback', [span], timeout=5)


# The name the job log gives each CLI.
CLI_NAMES = {'opencode': 'OpenCode', 'vibe': 'Vibe'}


def _opencode_failure(attempt: Attempt, output: Path) -> tuple[object, object, str]:
    """Read a failed OpenCode run's error type, status and provider code, and record its Go limit and finished step."""
    try:
        # Only LF ends an event, as in `douwebot_opencode_result.final_text`.
        events = [_EVENT.validate_json(line) for line in output.read_text(encoding='utf-8').split('\n') if line]
        errors = [_EVENT.validate_python(event.get('error')) for event in events if event.get('type') == 'error']
    except ValueError:
        # A malformed or undecodable stream names no error, and the caller re-raises the process failure.
        # A validation error would copy the stream into the public log.
        events, errors = [], []
    error = errors[-1] if errors else {}
    try:
        body = _EVENT.validate_json(str(_EVENT.validate_python(error.get('response')).get('body')))
    except ValidationError:
        body = {}
    try:
        # Z.AI's response body is `{"error": {"code": "1302", "message": ...}}`.
        code = str(_EVENT.validate_python(body.get('error')).get('code'))
    except ValidationError:
        # A flat body is `{"code": "1300", "message": ..., ...}`, as Mistral's API answers.
        code = str(body.get('code', ''))
    if error.get('type') == 'provider.go-limit':
        # OpenCode Go's response body is `{"metadata": {"workspace": ..., "limitName": "5 hour"}, ...}`, and OpenCode
        # sets `retryAfterMs` from the response's `Retry-After`. Read only the limit name: the workspace id stays out
        # of the public log.
        try:
            name = _EVENT.validate_python(body.get('metadata')).get('limitName')
        except ValidationError:
            name = None
        retry = error.get('retryAfterMs')
        attempt.limit_name = name if isinstance(name, str) and GO_LIMIT_NAME.fullmatch(name) else None
        attempt.retry_after_ms = retry if isinstance(retry, int) else None
    attempt.finished = any(event.get('type') == 'step_finish' for event in events)
    return error.get('type'), error.get('status'), code


def _report_failure(attempt: Attempt, output: Path, vibe_home: Path | None = None) -> None:
    """Print and record a failed run's error type, status, provider code and Go limit, and whether it took a step.

    `vibe_home` is the `VIBE_HOME` of a Vibe run, whose own records name its failure.
    """
    if vibe_home is None:
        kind, status, code = _opencode_failure(attempt, output)
    else:
        failure = mistral_vibe.failure(vibe_home, output)
        kind, status, code, attempt.finished = failure.error_type, failure.status, failure.code or '', failure.finished
    # Job logs are public, and the error's message and response body can repeat the provider's response.
    # OpenCode names its own error types; print only a value shaped like one, and only a code of one to six digits.
    attempt.error_type = kind if isinstance(kind, str) and ERROR_TYPE.fullmatch(kind) else None
    attempt.status = status if isinstance(status, int) else None
    attempt.code = code if PROVIDER_CODE.fullmatch(code) else None
    described = f'error type {attempt.error_type}' if attempt.error_type else 'no error type'
    if attempt.status is not None:
        described += f', status {attempt.status}'
    if attempt.code:
        described += f', code {attempt.code}'
    if attempt.limit_name:
        described += f', {attempt.limit_name} limit'
    if attempt.retry_after_ms is not None:
        described += f', retry after {attempt.retry_after_ms} ms'
    cli = CLI_NAMES[attempt.provider.cli]
    print(f'{cli} run on {attempt.provider.model} on {attempt.provider.plan} failed with {described}.')


def _session_id(output: Path) -> str | None:
    """The id of the session that wrote the stream's last event, when it is shaped like OpenCode's.

    `AnswerInvalid` comes only after every line of the stream read as an event.
    """
    session = _EVENT.validate_json(output.read_bytes().rstrip(b'\n').rpartition(b'\n')[2]).get('sessionID')
    return session if isinstance(session, str) and SESSION_ID.fullmatch(session) else None


def _has_key(provider: Provider) -> bool:
    """Whether the workflow passed `provider`'s key, or `provider` serves without one."""
    return provider.secret_variable is None or bool(os.environ.get(provider.secret_variable))


def _handover(attempt: Attempt, restart_errors: frozenset[str]) -> str | None:
    """Why the chain hands a run whose process failed to the next link, or `None` when the failure ends the chain."""
    provider = attempt.provider
    # OpenCode 2.2.5 does not retry a quota rejection. It writes `step_start`, then an `error` event whose type
    # `toSessionError` sets, and no `step_finish`:
    # https://github.com/anomalyco/opencode/blob/v2.2.5/packages/core/src/session/to-session-error.ts
    if not attempt.finished and attempt.error_type in provider.handover_errors:
        return f'{provider.model} refused the run before its first step; retrying'
    # A provider answers 410 Gone for a model it has retired, such as OpenCode Go's `hy4-flash-free` on 2026-11-30,
    # which OpenCode 2.2.5 types `provider.invalid-request`. Retrying it never succeeds, and the next link may serve.
    if not attempt.finished and attempt.error_type == 'provider.invalid-request' and attempt.status == 410:
        return f'{provider.model} is no longer served (status 410); retrying'
    if attempt.finished and provider.restart_on_rate_limit and attempt.error_type == 'provider.rate-limit':
        return f'{provider.model} rate-limited the run after it took steps; restarting the run'
    if provider.restart_on_failure and attempt.error_type in restart_errors:
        return f'{provider.model} failed the run with {attempt.error_type}; restarting the run'
    return None


def _keyed_links(configured_chain: str) -> list[Provider]:
    """The links a `PR_REVIEW_MODEL_CHAIN` value names whose key is set, or none, with a warning, when it is invalid."""
    try:
        configured = [
            replace(CHAIN_LINKS[entry.model.partition('/')[0], entry.secret], model=entry.model, declares_model=True)
            for entry in _CHAIN.validate_json(configured_chain)
        ]
    except (ValidationError, KeyError):
        configured = []
    # A link without its key is left out, so a run never waits on a provider it cannot reach.
    keyed = [link for link in configured if _has_key(link)]
    if not keyed:
        # A maintainer types the value, and it could hold a key by mistake, so the warning never repeats it.
        print(
            '::warning::The `PR_REVIEW_MODEL_CHAIN` variable is invalid or names no secret that is set, so this '
            'run uses the default chain; see `.github/workflows/AGENTS.md` for its format.'
        )
    return keyed


def _prepare_run(
    provider: Provider, *, agent: str, steps: int | None, temp_root: Path, token: str, resource: Mapping[str, str]
) -> tuple[list[str], dict[str, str], Path | None]:
    """Write one run's config into `temp_root`, and return its command, its environment and, for Vibe, `VIBE_HOME`."""
    key = {provider.key_variable: os.environ[provider.secret_variable]} if provider.secret_variable else {}
    env = {'HOME': str(temp_root), 'PATH': os.environ['PATH'], **key}
    if provider.cli == 'vibe':
        # Vibe gets no Logfire token; the run's own span records it.
        vibe_home = temp_root / 'vibe'
        mistral_vibe.configure(vibe_home, provider.model.partition('/')[2])
        return mistral_vibe.command(vibe_home, steps=steps), env | {'VIBE_HOME': str(vibe_home)}, vibe_home
    config = temp_root / 'config' / 'opencode' / 'opencode.json'
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps(read_only_config(agent=agent, provider=provider, steps=steps)), encoding='utf-8')
    env |= {
        'XDG_CONFIG_HOME': str(temp_root / 'config'),
        'XDG_DATA_HOME': str(temp_root / 'data'),
        'XDG_CACHE_HOME': str(temp_root / 'cache'),
    }
    if token:
        # OpenCode's spans and logs carry no prompt or completion text.
        env |= {
            'OTEL_EXPORTER_OTLP_ENDPOINT': logfire_endpoint(),
            'OTEL_EXPORTER_OTLP_HEADERS': f'Authorization={token}',
            'OTEL_RESOURCE_ATTRIBUTES': ','.join(f'{key}={quote(value)}' for key, value in resource.items()),
        }
    command = ['opencode', 'run', '--standalone', '--model', provider.model, '--agent', agent, '--format', 'json']
    return command, env, None


def _correction_command(
    command: list[str],
    session: str,
    *,
    provider: Provider,
    agent: str,
    steps: int | None,
    temp_root: Path,
    vibe_home: Path | None,
) -> list[str]:
    """The command that continues `session` within `steps`, rewriting an OpenCode run's config for them."""
    if vibe_home is not None:
        return mistral_vibe.command(vibe_home, steps=steps, session=session)
    config = temp_root / 'config' / 'opencode' / 'opencode.json'
    config.write_text(json.dumps(read_only_config(agent=agent, provider=provider, steps=steps)), encoding='utf-8')
    return [*command, '--session', session]


def _attempt_usage(output: Path, vibe_home: Path | None, earlier: tuple[int, Counter[str]]) -> tuple[int, Counter[str]]:
    """A run's steps and tokens by kind so far: its whole OpenCode stream, or its `earlier` Vibe turns plus the last."""
    if vibe_home is None:
        return _stream_usage(output)
    steps, tokens = mistral_vibe.usage(vibe_home)
    return earlier[0] + steps, earlier[1] + tokens


def run_with_fallback(
    launch: Callable[[list[str], dict[str, str], TextIO, Provider], T],
    *,
    agent: str,
    output: Path,
    steps: int | None = None,
    attributes: Mapping[str, str] | None = None,
    matrix_index: int = 0,
    attempts: list[Attempt] | None = None,
    trace_id: str | None = None,
    parent_id: str | None = None,
    configured_chain: str = '',
    restart_errors: frozenset[str] = frozenset(),
    validate: Callable[[T], object] = lambda result: None,
    correct: Callable[[list[str], dict[str, str], TextIO, T, AnswerInvalid], T] | None = None,
) -> tuple[T, Provider]:
    """Launch OpenCode on Go, then on the Z.AI Coding Plan, while Go refuses the run.

    `configured_chain`, a `PR_REVIEW_MODEL_CHAIN` value, replaces that chain with its own links, each one of
    `CHAIN_LINKS` running its entry's model. A link whose secret is empty is left out. A value that is invalid, or
    leaves no link, warns and leaves the chain as it is. A provider hands the run to the next link only when it refused
    the run with one of its `handover_errors`, or answered 410 Gone, before the run finished a step, or, with
    `restart_on_rate_limit`, rate-limited it after. A link with `restart_on_failure`, OpenCode Go's, Mistral's or
    Refuseless's, also hands it on after an error in `restart_errors`, whether or not the run finished a step. Every
    link but the last passes the result it served to `validate`, which raises `AnswerRejected` to hand the run on too;
    the caller checks the last link's result itself. When `validate` raises `AnswerInvalid` and `correct` is set, the
    link first continues the run's session once: `correct` runs the command it is given, which continues the session, in
    the same environment and stream, sends its own message, and returns the served result with its own added. That turn
    runs with what is left of `steps`, and `validate` checks its result. The next link runs the run from scratch, and
    each link runs it at most once. The workflow's run number plus `matrix_index`, the run's place in its job matrix,
    rotates each run of consecutive links on one model, so such links take turns being tried first. `launch` runs the
    command in the environment it is given and writes the event stream to the stream it is given, which `output` holds
    after each run. It also gets the run's provider, whose `cli` says whether the command runs OpenCode or, for a
    Mistral link, Vibe, and so which stream format `output` holds. Each run gets a config that allows only its provider,
    or for Vibe only its model and the `read_file` tool, and an environment whose only provider key is that account's. A
    run whose process fails prints its model, error type, status and provider code, and for a `provider.go-limit` the Go
    usage window and its retry-after; a Vibe run's error type is the one OpenCode 2.2.5 gives the same HTTP status. Each
    run appends an `Attempt` to `attempts`, so a caller can report a chain that raised. The returned result and `output`
    come from the run that served, so a run the chain moved past shows only as its `Attempt` and its span, which count
    that run's own steps and tokens.

    With `LOGFIRE_TOKEN` set, OpenCode exports its spans and logs to Logfire over OTLP/HTTP; Vibe exports none. Their
    resource attributes name the repository, the workflow run, its attempt and job, then `attributes`, then the run's
    plan and its place in `attempts`, counting from 1, as `opencode_fallback.plan` and `opencode_fallback.attempt`. As
    each run ends, the chain also exports an `OpenCode run` span with those attributes and the run's `Attempt`, in trace
    `trace_id`, or a new trace, under span `parent_id`.
    """
    token = os.environ.get('LOGFIRE_TOKEN', '')
    attempts = [] if attempts is None else attempts
    trace_id = trace_id or secrets.token_hex(16)

    def run_on(provider: Provider, check: Callable[[T], object]) -> tuple[T, Provider]:
        attempt = Attempt(provider)
        attempts.append(attempt)
        resource = (
            {
                'github.repository': os.environ['GITHUB_REPOSITORY'],
                'github.run_id': os.environ['GITHUB_RUN_ID'],
                'github.run_attempt': os.environ['GITHUB_RUN_ATTEMPT'],
                'github.job': os.environ['GITHUB_JOB'],
                **(attributes or {}),
                'opencode_fallback.plan': provider.plan,
                'opencode_fallback.attempt': str(len(attempts)),
            }
            if token
            else {}
        )
        served = False
        try:
            with (
                tempfile.TemporaryDirectory(dir=os.environ['RUNNER_TEMP'], prefix='opencode-') as temp,
                output.open('w', encoding='utf-8') as stream,
            ):
                temp_root = Path(temp)
                command, env, vibe_home = _prepare_run(
                    provider, agent=agent, steps=steps, temp_root=temp_root, token=token, resource=resource
                )
                try:
                    result = launch(command, env, stream, provider)
                except subprocess.CalledProcessError:
                    # A Vibe run's records of its failure go with the temporary directory.
                    stream.flush()
                    _report_failure(attempt, output, vibe_home)
                    raise
                finally:
                    # The next run overwrites the stream, and a failed run's usage is recorded nowhere else.
                    stream.flush()
                    attempt.steps, attempt.tokens_by_kind = _attempt_usage(output, vibe_home, (0, Counter()))
                    attempt.tokens = attempt.tokens_by_kind.total()
                try:
                    check(result)
                except AnswerInvalid as rejection:
                    session = _session_id(output) if vibe_home is None else mistral_vibe.session_id(vibe_home)
                    # OpenCode and Vibe count a new message's steps from 1, so the turn gets what is left of the run's.
                    first_steps, first_tokens = attempt.steps or 0, Counter(attempt.tokens_by_kind)
                    remaining_steps = None if steps is None else steps - first_steps
                    if correct is None or session is None or (remaining_steps is not None and remaining_steps <= 0):
                        raise
                    print(f'{rejection}, from {provider.model}; continuing its session once to correct the answer.')
                    attempt.correction_turn = True
                    correction = _correction_command(
                        command,
                        session,
                        provider=provider,
                        agent=agent,
                        steps=remaining_steps,
                        temp_root=temp_root,
                        vibe_home=vibe_home,
                    )
                    try:
                        result = correct(correction, env, stream, result, rejection)
                    except subprocess.CalledProcessError:
                        # The answer stays rejected, so a failed turn hands the run on as the rejection would have.
                        stream.flush()
                        _report_failure(attempt, output, vibe_home)
                        raise rejection from None
                    finally:
                        stream.flush()
                        attempt.steps, attempt.tokens_by_kind = _attempt_usage(
                            output, vibe_home, (first_steps, first_tokens)
                        )
                        attempt.tokens = attempt.tokens_by_kind.total()
                    check(result)
                served = True
        except AnswerRejected:
            attempt.rejected = True
            raise
        finally:
            attempt.ended = time.time_ns()
            # Each run exports its span as it ends, so neither a later run's failure nor a cancellation drops it.
            _export_run(token, attempt, resource, trace_id=trace_id, parent_id=parent_id, served=served)
        print(f'{CLI_NAMES[provider.cli]} run served by {provider.model} on {provider.plan}.')
        return result, provider

    keyed = _keyed_links(configured_chain) if configured_chain else []
    if not keyed:
        # Every workflow that runs the default chain passes Go's key, so an empty one is a broken secret binding.
        if not _has_key(OPENCODE_GO):
            raise ValueError(f'{OPENCODE_GO.secret_variable} is empty')
        keyed = [link for link in (OPENCODE_GO, ZAI) if _has_key(link)]
    # Run numbers count up within a workflow, so a burst of runs, and the checks of one matrix, take turns.
    turn = int(os.environ['GITHUB_RUN_NUMBER']) + matrix_index
    chain: list[Provider] = []
    for _, group in itertools.groupby(keyed, key=lambda link: link.model):
        pool = list(group)
        start = turn % len(pool)
        chain += pool[start:] + pool[:start]
    for provider, successor in zip(chain, chain[1:]):
        try:
            return run_on(provider, validate)
        except AnswerRejected as rejection:
            print(f'{rejection}, from {provider.model}; restarting the run on {successor.model} on {successor.plan}.')
        except subprocess.CalledProcessError:
            if (handover := _handover(attempts[-1], restart_errors)) is None:
                raise
            print(f'{handover} on {successor.model} on {successor.plan}.')
    return run_on(chain[-1], lambda result: None)


def run_read_only(
    prompt: str,
    *,
    cwd: Path,
    agent: str,
    output: Path,
    timeout: float | None = None,
    attempts: list[Attempt] | None = None,
) -> Provider:
    """Run OpenCode in `cwd` with read, grep, and glob tools only, saving its event stream to `output`.

    `timeout` bounds every run of the fallback chain together. Returns the provider that served the run, and appends
    each run to `attempts` as `run_with_fallback` does.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    _, provider = run_with_fallback(
        lambda command, env, stream, _provider: subprocess.run(
            command,
            input=prompt,
            text=True,
            cwd=cwd,
            env=env,
            stdout=stream,
            check=True,
            timeout=None if deadline is None else deadline - time.monotonic(),
        ),
        agent=agent,
        output=output,
        attempts=attempts,
    )
    return provider


def main() -> None:
    """Run the reviewer and save its event stream for validation."""
    workspace = Path(os.environ['GITHUB_WORKSPACE']).resolve(strict=True)
    check_symlinks(workspace, skip_pr_head=True)
    check_symlinks(workspace / 'pr-head')
    prompt = os.environ['REVIEW_PROMPT']
    before, marker, after = prompt.partition('Use the `gh` CLI only when you need additional information')
    if not marker:
        raise ValueError('Review prompt is missing the GitHub tool guidance')
    _, marker, after = after.partition('Be careful about loading large diffs')
    if not marker:
        raise ValueError('Review prompt is missing the diff guidance')
    prompt = before + 'Live GitHub and Git commands are unavailable; use the prefetched context.\n\n' + marker + after
    before, marker, after = prompt.partition('Before returning the structured result, run `gh pr view')
    if not marker or '\n' not in after:
        raise ValueError('Review prompt is missing the head-check guidance')
    prompt = before + 'The trusted publisher checks the live PR head before publication.' + after[after.index('\n') :]
    prompt += (
        '\n\nOpenCode has read, grep, and glob tools only. Shell is unavailable. '
        'If missing information prevents a complete review, return INCOMPLETE. '
        'Return only one JSON object matching this schema: '
        + json.dumps(ReviewResult.model_json_schema(), separators=(',', ':'))
    )
    provider = run_read_only(
        prompt,
        cwd=workspace,
        agent='reviewer',
        output=Path(os.environ['RUNNER_TEMP']) / 'douwebot-opencode.ndjson',
    )
    with Path(os.environ['GITHUB_OUTPUT']).open('a', encoding='utf-8') as github_output:
        github_output.write(f'engine={provider.review_engine}\n')


if __name__ == '__main__':
    main()
