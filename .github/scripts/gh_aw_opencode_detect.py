"""Run gh-aw threat detection on `PR_REVIEW_MODEL_CHAIN` and record the verdict `threat-detect conclude` reads."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated, Literal

from douwebot_opencode_result import rejection_reason
from douwebot_opencode_run import (
    RESTART_ERRORS,
    Attempt,
    check_symlinks,
    final_text_for,
    run_opencode,
    run_vibe,
    run_with_fallback,
)
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

DETECTION_DIR = Path('/tmp/gh-aw/threat-detection')
RESULT_PREFIX = 'THREAT_DETECTION_RESULT:'
USAGE_FILENAME = 'gh-aw-opencode-detector-usage.json'
# The detection step's timeout-minutes is 15. Stop retrying in time to record why no verdict exists.
DEADLINE_SECONDS = 13 * 60
# Appended to the detection prompt gh-aw renders, which assumes a shell and the repository checkout.
TOOL_GUIDANCE: dict[Literal['opencode', 'vibe'], str] = {
    'opencode': (
        '\n\nYou have read, grep, and glob tools only, inside /tmp/gh-aw/threat-detection. '
        'Shell, network, and the repository workspace are unavailable, so judge a patch from its own content.\n'
    ),
    'vibe': (
        '\n\nYou have `read_file` only (which reads a file, or lists a directory when given one), inside '
        '/tmp/gh-aw/threat-detection. You have no search tool. Shell, network, and the repository workspace '
        'are unavailable, so judge a patch from its own content.\n'
    ),
}


class Verdict(BaseModel):
    """The result schema `threat-detect conclude` v0.5.3 accepts: no other fields, booleans, bounded reasons."""

    model_config = ConfigDict(extra='forbid', strict=True)

    prompt_injection: bool
    secret_leak: bool
    malicious_patch: bool
    reasons: Annotated[
        list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]],
        Field(max_length=20),
    ]


def parse_verdict(text: str) -> Verdict:
    """Return the verdict on the last `THREAT_DETECTION_RESULT:` line of the final message."""
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith(RESULT_PREFIX)]
    if not lines:
        raise ValueError(f'Detector did not return a {RESULT_PREFIX} line')
    return Verdict.model_validate_json(lines[-1].removeprefix(RESULT_PREFIX))


def report_status(reason: str, code: int) -> None:
    """Append threat-detect's terminal status line, which `conclude` maps to a failure reason."""
    line = f'THREAT_DETECTION_STATUS: reason={reason} exit={code}'
    with (DETECTION_DIR / 'detection.log').open('a', encoding='utf-8') as log:
        log.write(line + '\n')
    print(line)


def _write_usage_summary(runner_temp: Path, attempts: list[Attempt]) -> None:
    """Persist aggregated usage across OpenCode and Vibe attempts for `Report detector usage and outcome`."""
    summary = {
        'attempts': len(attempts),
        'requests': sum(attempt.steps or 0 for attempt in attempts),
        'input_tokens': sum(attempt.tokens_by_kind['input'] for attempt in attempts),
        'output_tokens': sum(attempt.tokens_by_kind['output'] for attempt in attempts),
        'reasoning_tokens': sum(attempt.tokens_by_kind['reasoning'] for attempt in attempts),
        'cache_read_tokens': sum(attempt.tokens_by_kind['cache.read'] for attempt in attempts),
        'cache_write_tokens': sum(attempt.tokens_by_kind['cache.write'] for attempt in attempts),
    }
    (runner_temp / USAGE_FILENAME).write_text(json.dumps(summary), encoding='utf-8')


def main() -> None:
    """Record a verdict, or the status line that explains its absence, and the plan of the last run."""
    result_path = DETECTION_DIR / 'detection_result.json'
    full_path = DETECTION_DIR / 'detection_result_full.json'
    runner_temp = Path(os.environ['RUNNER_TEMP'])
    usage_path = runner_temp / USAGE_FILENAME
    for path in (result_path, full_path, usage_path):
        path.unlink(missing_ok=True)
    deadline = time.monotonic() + DEADLINE_SECONDS
    retries = int(os.environ['GH_AW_HARNESS_MAX_RETRIES'])
    configured_chain = os.environ.get('PR_REVIEW_MODEL_CHAIN', '')
    attempts: list[Attempt] = []
    try:
        check_symlinks(DETECTION_DIR)
        base_prompt = Path(os.environ['GH_AW_PROMPT']).read_text(encoding='utf-8')
        prompts: dict[Literal['opencode', 'vibe'], str] = {
            cli: base_prompt + guidance for cli, guidance in TOOL_GUIDANCE.items()
        }
        attempt = 1
        while True:
            # One stream per attempt, so OpenCode's stream cost accounting counts retried attempts too.
            stream = runner_temp / f'gh-aw-opencode-detector-{attempt}.ndjson'
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired('opencode', DEADLINE_SECONDS)
            try:
                usage, provider = run_with_fallback(
                    lambda command, cli_env, log, provider: (run_vibe if provider.cli == 'vibe' else run_opencode)(
                        command,
                        prompts[provider.cli],
                        cwd=DETECTION_DIR,
                        env=cli_env,
                        log=log,
                        seconds=max(0.0, deadline - time.monotonic()),
                    ),
                    agent='detector',
                    output=stream,
                    attempts=attempts,
                    configured_chain=configured_chain,
                    restart_errors=RESTART_ERRORS,
                )
                if usage.stopped:
                    raise subprocess.TimeoutExpired(provider.cli, DEADLINE_SECONDS)
                text = final_text_for(provider.cli, stream)
                break
            except (ValueError, subprocess.CalledProcessError) as exc:
                reason = rejection_reason(exc) if isinstance(exc, ValueError) else type(exc).__name__
                print(f'OpenCode threat detection attempt {attempt} failed: {reason}')
                if attempt > retries:
                    raise
                attempt += 1
    except subprocess.TimeoutExpired:
        report_status('engine_timeout', 2)
        sys.exit('OpenCode threat detection ran out of time')
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        report_status('engine_error', 2)
        sys.exit(f'OpenCode threat detection failed: {type(exc).__name__}')
    finally:
        # The detector's usage span reports the plan that served detection, or failed it last, and totals across CLIs.
        if attempts:
            _write_usage_summary(runner_temp, attempts)
            with Path(os.environ['GITHUB_OUTPUT']).open('a', encoding='utf-8') as output:
                output.write(f'provider={attempts[-1].provider.name}\nplan={attempts[-1].provider.plan}\n')
    try:
        verdict = parse_verdict(text)
    except ValueError as exc:
        report_status('invalid_report_exhausted', 1)
        sys.exit(f'OpenCode returned an invalid threat detection result: {rejection_reason(exc)}')
    # Only the uploaded result drops the model-authored reasons; `conclude` reads them from the full result.
    full_path.write_text(verdict.model_dump_json(indent=2), encoding='utf-8')
    result_path.write_text(verdict.model_copy(update={'reasons': []}).model_dump_json(indent=2), encoding='utf-8')
    report_status('result_recorded', 0)


if __name__ == '__main__':
    main()
