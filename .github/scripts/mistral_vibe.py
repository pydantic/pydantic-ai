"""Run a review link on Mistral's Vibe CLI: its locked-down config, its command, and what its run left behind.

Mistral bills a key's usage through Vibe to the subscription's Vibe allowance, and the same key's raw API calls, such as
OpenCode's, to its API allowance: https://docs.mistral.ai/admin/billing-usage/subscriptions
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

_ENTRY = TypeAdapter(dict[str, object])
# The alias the config gives the link's model, which `--model` names.
MODEL_ALIAS = 'review'
# Vibe 3.2.0 writes its session id as a UUID.
SESSION_ID = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')
# Vibe 3.2.0 exits 3 when a run reaches a limit, such as `--max-turns`, or SIGTERM stops it.
LIMIT_EXIT = 3
# Telemetry, update checks, the remote model catalog, connectors, MCP servers, subagents and background processes are
# off, and every read outside the working directory is denied. Without `--trust`, Vibe loads no project config, hooks,
# skills or `AGENTS.md` from the working directory, and `include_project_context` keeps git out of the prompt. The
# managed config of the key's Mistral organization outranks this one and `--enabled-tools`; see
# `.github/workflows/AGENTS.md`.
CONFIG = """\
active_model = "{alias}"
enable_telemetry = false
enable_update_checks = false
enable_auto_update = false
enable_model_catalog = false
enable_builtin_models = false
enable_connectors = false
enable_mcp = false
enable_subagents = false
enable_background_processes = false
enable_pr_monitoring = false
enable_notifications = false
outside_workdir = "deny"
include_commit_signature = false
include_project_context = false

[experiments]
enable = false

[session_logging]
generate_titles = false

[[models]]
name = "{model}"
provider = "mistral"
alias = "{alias}"
"""
# The thinking level of each model that needs one. DeepSeek V4.1 Flash on Mistral reasons only when a request sets
# `reasoning_effort` (`docs/capabilities/thinking.md`), and Vibe 3.2.0 sends a model's `thinking` level as that effort.
# `high` is the lowest effort above `none` recorded as accepted for this model: the cassette of
# `test_reasoning_wire_contract[mistral-deepseek-v4-1-flash-thinking-true]` in `tests/test_thinking_wire_contract.py`.
THINKING = {'deepseek-v4-1-flash-1017': 'high'}
# Where a run's `--output-dir` gets its export, under `VIBE_HOME`.
EXPORT = Path('run', 'export.json')
# `--system-prompt-file` replaces Vibe's own coding-agent instructions.
SYSTEM_PROMPT = (
    'You review pull requests. Your only tool is `read_file`, which reads a file, or lists a directory when given one. '
    "You cannot run commands, search, or change files. Follow the user's instructions, and end with the answer they ask "
    'for.\n'
)


class Usage(BaseModel):
    """The token counts of a run's `export.json`."""

    model_config = ConfigDict(extra='ignore')

    input_tokens: int
    output_tokens: int
    cached_input_tokens: int


class Export(BaseModel):
    """The parts of the `export.json` Vibe 3.2.0 writes to `--output-dir` on every exit that the runner reads."""

    model_config = ConfigDict(extra='ignore')

    outcome: str
    session_id: str | None = None
    steps: int
    usage: Usage


def configure(home: Path, model: str) -> None:
    """Write the config and system prompt a run with `VIBE_HOME` set to `home` reads, for Mistral's `model`."""
    home.mkdir(parents=True)
    # `ChainEntry` limits a model id to `[a-z0-9.-]`, so it needs no TOML escaping.
    config = CONFIG.format(model=model, alias=MODEL_ALIAS)
    if model in THINKING:
        config += f'thinking = "{THINKING[model]}"\n'
    (home / 'config.toml').write_text(config, encoding='utf-8')
    (home / 'system-prompt.md').write_text(SYSTEM_PROMPT, encoding='utf-8')


def command(home: Path, *, steps: int | None, session: str | None = None) -> list[str]:
    """The headless Vibe command that reads its prompt from stdin, or continues `session` with it.

    Only `read_file` is enabled. Vibe still lists its other builtins to the model, but headless Vibe denies every call
    to them, and to any read outside the working directory, because nobody can approve one.
    """
    args = [
        'vibe',
        '--prompt',
        '--output',
        'streaming',
        '--output-dir',
        str(home / 'run'),
        '--system-prompt-file',
        str(home / 'system-prompt.md'),
        '--enabled-tools',
        'read_file',
    ]
    # A resumed session keeps its model, and Vibe 3.2.0 refuses `--model` with `--resume`.
    args += ['--resume', session] if session else ['--model', MODEL_ALIAS]
    if steps is not None:
        # One Vibe turn is one model call, as one OpenCode step is.
        args += ['--max-turns', str(steps)]
    return args


def export(home: Path) -> Export | None:
    """What the last run in `home` exported, or `None` when it exported nothing, as when it was killed."""
    try:
        return Export.model_validate_json((home / EXPORT).read_bytes())
    except (OSError, ValidationError):
        return None


def usage(home: Path) -> tuple[int, Counter[str]]:
    """The last run's model calls, and its tokens by kind as OpenCode's `step_finish` events name them."""
    exported = export(home)
    if exported is None:
        return 0, Counter()
    tokens = exported.usage
    # Vibe's input tokens include the cached ones, which OpenCode counts as `cache.read` instead.
    return exported.steps, Counter(
        {
            'input': tokens.input_tokens - tokens.cached_input_tokens,
            'output': tokens.output_tokens,
            'cache.read': tokens.cached_input_tokens,
        }
    )


def check_exit(home: Path, returncode: int, args: list[str]) -> None:
    """Raise `CalledProcessError` for a run that failed, rather than finished or reached its turn limit."""
    exported = export(home)
    if returncode and not (returncode == LIMIT_EXIT and exported is not None and exported.outcome == 'turn_limit'):
        raise subprocess.CalledProcessError(returncode, args)


class _Outcome(BaseModel):
    type: str


class _Part(BaseModel):
    type: str
    text: str = ''


class _Entry(BaseModel):
    """One entry of Vibe 3.2.0's `--output streaming`: a message, or an `effect` such as a tool call."""

    model_config = ConfigDict(extra='ignore')

    type: str
    role: str | None = None
    generation_status: str | None = Field(default=None, alias='generationStatus')
    outcome: _Outcome | None = None
    content: list[_Part] = []

    @property
    def answer(self) -> bool:
        """Whether the model completed this assistant message. A discarded one never reached the history."""
        discarded = self.outcome is not None and self.outcome.type == 'discarded'
        return (
            self.type == 'message'
            and self.role == 'assistant'
            and self.generation_status == 'completed'
            and not discarded
        )


def _entries(stream: Path) -> list[_Entry]:
    try:
        # Only LF ends an entry, as in `douwebot_opencode_result.final_text`.
        return [_Entry.model_validate_json(line) for line in stream.read_text(encoding='utf-8').split('\n') if line]
    except ValidationError:
        # A validation error repeats its input, a stream line can hold model text, and job logs are public.
        raise ValueError('Vibe wrote an invalid stream entry') from None


def final_text(stream: Path) -> str:
    """The text of the last assistant message in a Vibe stream.

    The `ValueError`s it raises carry fixed messages, which `rejection_reason` prints to public job logs.
    """
    answers = [entry for entry in _entries(stream) if entry.answer]
    text = ''.join(part.text for part in answers[-1].content if part.type == 'text') if answers else ''
    if not text:
        raise ValueError('Vibe review did not return text')
    return text


def session_id(home: Path) -> str | None:
    """The id of the last run's session, when it is shaped like Vibe's."""
    exported = export(home)
    session = None if exported is None else exported.session_id
    return session if session is not None and SESSION_ID.fullmatch(session) else None


@dataclass(frozen=True)
class Failure:
    """A failed run's error, typed as OpenCode 2.2.5 types the same HTTP status, and whether a model call finished."""

    error_type: str | None
    status: int | None
    code: str | None
    finished: bool


def failure(home: Path, stream: Path) -> Failure:
    """Read why a run failed from the last model call its journal records as failed.

    Vibe 3.2.0 records each failed model call as an `action_result` whose result is `completion_failed`, with the
    response's `httpStatus` and the provider's `apiErrorCode` in the error's details. Vibe retries a 408, 409, 425, 429,
    500, 502, 503, 504, 520 or 529, or a transport failure, for up to 5 minutes before it records one, and never
    retries a 402.
    """
    details: dict[str, object] = {}
    for journal in sorted((home / 'run' / 'session' / 'journal').glob('*.jsonl')):
        for line in journal.read_bytes().split(b'\n'):
            try:
                record = _ENTRY.validate_json(line)
                result = _ENTRY.validate_python(_ENTRY.validate_python(record.get('payload')).get('result'))
            except ValidationError:
                continue
            if record.get('type') == 'action_result' and result.get('type') == 'completion_failed':
                try:
                    details = _ENTRY.validate_python(_ENTRY.validate_python(result.get('error')).get('details'))
                except ValidationError:
                    details = {}
    status, code = details.get('httpStatus'), details.get('apiErrorCode')
    status = status if isinstance(status, int) else None
    if status == 402:
        kind = 'provider.quota'
    elif status == 429:
        kind = 'provider.rate-limit'
    elif status is not None and status >= 500:
        kind = 'provider.internal'
    elif details and status in (None, 408):
        kind = 'provider.transport'
    else:
        kind = None
    try:
        # A tool call or a completed assistant message means a model call finished, as OpenCode's `step_finish` does.
        entries = _entries(stream)
    except (OSError, ValueError):
        entries = []
    finished = any(entry.answer or entry.type == 'effect' for entry in entries)
    return Failure(kind, status, code if isinstance(code, str) else None, finished)
