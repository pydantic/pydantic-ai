"""Run one PR review check with read-only OpenCode, or Vibe, tools inside its step and time budget."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import time
import urllib.request
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from douwebot_opencode_result import rejection_reason, unfenced
from douwebot_opencode_run import (
    RESTART_ERRORS,
    TOOLS,
    AnswerInvalid,
    AnswerRejected,
    Attempt,
    Usage,
    attempt_span_fields,
    check_symlinks,
    cli_runner,
    correction_runner,
    export_spans,
    final_text_for,
    interrupt,
    otlp_span,
    run_with_fallback,
)
from pr_review_checks import (
    AREA_LABELER,
    HUNK,
    INSTRUCTION_DIRECTORIES,
    ReviewCheck,
    changed_files,
    check_named,
    select_checks,
)
from publish_pr_review_checks import AreaClaim, CheckResult, ReviewFinding, Severity
from pydantic import BaseModel, Field, ValidationError
from review_areas import AREA_IDS, AREAS, prompt_table

PROMPTS = Path('.github/pr-review-checks/prompts')
REVIEW_CONTEXT = Path('.github/.review-context')
MAX_FINDINGS = 20
MAX_CLAIMS = 2 * len(AREAS)
# The instruction layer an agent could load from the head checkout. Their changes stay reviewable in the diffs.
INSTRUCTION_NAMES = frozenset({'AGENTS.md', 'CLAUDE.md', 'CLAUDE.local.md', 'THREAT_MODEL.md', '.mcp.json'})
_TSV_ESCAPES: dict[str, str] = {'\\': '\\', 't': '\t', 'n': '\n', 'r': '\r'}
# Slack reads `<url|label>`, `<!channel>` and entities in webhook text as formatting, so model text arrives escaped.
_SLACK_ESCAPES = str.maketrans({'&': '&amp;', '<': '&lt;', '>': '&gt;'})
PRIVATE_REPORT_LIMIT = 3000
# The correction turn's message. The rejection names only validation error types and a parse position, never answer
# text.
CORRECTION = (
    '{rejection}. Return the same review as only one JSON object that matches the schema in the first message. '
    'Write no other text.'
)


class ModelResult(BaseModel):
    """What the model returns."""

    outcome: Literal['COMPLETE', 'INCOMPLETE']
    findings: list[ReviewFinding] = Field(max_length=MAX_FINDINGS)
    # Unbounded here so a stray entry can't fail any check's answer; the labeler keeps at most MAX_CLAIMS known ids.
    areas: list[AreaClaim] = Field(default_factory=list[AreaClaim])
    coverage: str
    private_report: str


def strip_instructions(head: Path) -> None:
    """Delete files an agent could read as instructions, so the head checkout stays data."""
    for directory, directories, files in os.walk(head):
        if '.git' in directories:
            directories.remove('.git')
        for name in [name for name in directories if name in INSTRUCTION_DIRECTORIES]:
            path = Path(directory) / name
            # `os.walk` lists a symlinked directory here, and `rmtree` refuses one.
            if path.is_symlink():
                path.unlink()
            else:
                shutil.rmtree(path)
            directories.remove(name)
        for name in files:
            if name in INSTRUCTION_NAMES:
                (Path(directory) / name).unlink()


def write_context(check: str, files: list[str], workspace: Path, *, base: str, head: str) -> Path:
    """Copy only this check's diffs and file list next to the PR details."""
    context = workspace / '.github' / '.pr-review-checks' / check
    (context / 'diff' / 'git').mkdir(parents=True)
    shutil.copy(workspace / REVIEW_CONTEXT / 'pr-details.json', context / 'pr-details.json')
    unseen = set(files)
    rows: list[str] = []
    # Rows end only at LF, and jq's `@tsv` escapes a backslash, tab, newline or CR inside a path.
    shared = (workspace / REVIEW_CONTEXT / 'changed-files.txt').read_bytes().decode()
    listed = [row.split('\t') for row in shared.split('\n') if row]
    # Two rows naming one diff file would let one file's diff stand in for the other's.
    shared_names = Counter(fields[2] for fields in listed if len(fields) > 2)
    for listed_path, counts, *diff in listed:
        path = re.sub(r'\\([\\tnr])', lambda escape: _TSV_ESCAPES[escape[1]], listed_path)
        if path not in unseen:
            continue
        unseen.remove(path)
        if diff and shared_names[diff[0]] == 1:
            shutil.copy(workspace / REVIEW_CONTEXT / diff[0], context / diff[0])
        else:
            # The shared context also leaves out `uv.lock` and cassette diffs, which only some checks read. A
            # directory of their own and a reversible name keep two paths from writing one diff file.
            diff = ['diff/git/' + quote(path, safe='') + '.diff']
            (context / diff[0]).write_text(_annotated_diff(workspace / 'pr-head', base, head, path), encoding='utf-8')
        rows.append('\t'.join([listed_path, counts, diff[0]]))
    # The context lists files from the PR files API, which stops at 3,000; an unlisted file would go unreviewed.
    if unseen:
        raise ValueError(f'The review context has no diff for {sorted(unseen)}')
    (context / 'changed-files.txt').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    return context


def _annotated_diff(repository: Path, base: str, head: str, path: str) -> str:
    """Number the changed lines of one file's diff the way the shared context does, for inline comments."""
    patch = subprocess.run(
        ['git', '-C', str(repository), 'diff', '--no-ext-diff', '--no-textconv', '--no-color', '--text', '-U0']
        + [f'{base}...{head}', '--', path],
        check=True,
        capture_output=True,
    ).stdout.decode(errors='replace')
    lines: list[str] = []
    old = new = 0
    in_hunk = False
    # Git ends a line only at LF. Text mode and `splitlines` would also split at CR and Unicode separators inside a line.
    for line in patch.removesuffix('\n').split('\n'):
        if hunk := HUNK.match(line):
            old, new, in_hunk = int(hunk[1]), int(hunk[2]), True
            lines.append(line)
        elif in_hunk and line.startswith('+'):
            lines.append(f'NL:{new} {line}')
            new += 1
        elif in_hunk and line.startswith('-'):
            lines.append(f'OL:{old} {line}')
            old += 1
        else:
            lines.append(line)
    return '\n'.join(lines) + '\n'


def build_prompt(
    check: ReviewCheck, context: Path, workspace: Path, *, pr_number: int, repository: str, cli: str
) -> str:
    """Fill the shared prompt with this check's fragment and limits, and the tools `cli` gives the reviewer."""
    values = {
        '{tools}': TOOLS[cli],
        '{check_title}': check.title,
        '{check_scope}': check.scope,
        '{pr_number}': str(pr_number),
        '{repository}': repository,
        '{context_dir}': context.relative_to(workspace).as_posix(),
        '{max_steps}': str(check.max_steps),
        '{max_findings}': str(MAX_FINDINGS),
        '{check_fragment}': '\n\n'.join(
            (workspace / PROMPTS / f'{name}.md').read_text(encoding='utf-8').strip()
            for name in (['security'] if check.security_rubric else []) + [check.name]
        ),
        '{areas}': prompt_table(),
        '{schema}': json.dumps(ModelResult.model_json_schema(), separators=(',', ':')),
    }
    prompt = (workspace / PROMPTS / 'shared.md').read_text(encoding='utf-8')
    for placeholder, value in values.items():
        prompt = prompt.replace(placeholder, value)
    return prompt


# A finding that says a Python file doesn't parse. Models on the review chain have quoted text that isn't in the file,
# such as `mat'...'` for `match=f'...'`, and reported it as a syntax error.
SYNTAX_ERROR_CLAIM = re.compile(
    r'\bsyntax\s*error\b|\binvalid\s+(python\s+)?syntax\b|\bis\s+(not\s+valid|invalid)\s+python\b', re.I
)


def misquoted_match(finding: ReviewFinding, head: Path | None) -> bool:
    """Verify the specific `mat` misquote against the reported line, not just a mention of SyntaxError."""
    if (
        head is None
        or finding.side != 'RIGHT'
        or not finding.path.endswith('.py')
        or not SYNTAX_ERROR_CLAIM.search(finding.body)
    ):
        return False
    quote = re.search(r"""\bmat(['"])""", finding.body)
    if not quote:
        return False
    file = head / finding.path
    try:
        if not file.is_file() or file.resolve() != file.absolute():
            return False
        source = file.read_bytes()
        line = source.split(b'\n')[finding.line - 1].decode()
        if (
            not line.lstrip().startswith('with pytest.raises(')
            or f', match=f{quote[1]}' not in line
            or quote[0] in line
        ):
            return False
        # Compile without executing. Parsing alone accepts e.g. a repeated keyword argument.
        compile(source, finding.path, 'exec', dont_inherit=True)
    except (IndexError, OSError, RuntimeError, SyntaxError, ValueError):
        return False
    return True


def check_result(
    check: ReviewCheck,
    files: list[str],
    stream: Path,
    usage: Usage,
    *,
    changed: Mapping[str, frozenset[tuple[str, int]]],
    head: Path | None = None,
) -> tuple[CheckResult, str]:
    """Validate the model's result; a spent budget is an incomplete review, never a crash."""
    outcome: Literal['COMPLETE', 'INCOMPLETE'] = 'INCOMPLETE'
    findings: list[ReviewFinding] = []
    dropped: Counter[Severity] = Counter()
    private_report = ''
    areas: list[AreaClaim] = []
    at_step_budget = usage.steps >= check.max_steps
    if usage.stopped:
        coverage = f'Review stopped at its time budget of {check.max_minutes} minutes.'
    else:
        text: str | None = None
        try:
            text = final_text_for(usage.cli, stream)
            result = ModelResult.model_validate_json(unfenced(text))
        except (ValueError, ValidationError) as error:
            if not at_step_budget:
                # Only an answer read from a well-formed stream failed the schema; anything else rejects the stream.
                rejected = AnswerRejected if text is None else AnswerInvalid
                # The error would repeat the answer, private report included, into the public job log.
                raise rejected(f'The review answer was rejected: {rejection_reason(error)}') from None
            coverage = f'Review stopped at its step budget of {check.max_steps}.'
        else:
            # The result artifact is public, and a finding on a line the pull request did not change can describe a
            # weakness it did not add. A finding on a file outside this check is misplaced. Only the severity of
            # either leaves this job, so the publisher can fail a blocking one.
            # The labeler reports areas, never findings.
            for finding in [] if check.name == AREA_LABELER.name else result.findings:
                if finding.path not in files or (finding.side, finding.line) not in changed.get(
                    finding.path, frozenset()
                ):
                    dropped[finding.severity] += 1
                elif check.name != 'tests-and-dependencies' or not misquoted_match(finding, head):
                    findings.append(finding)
            coverage, private_report = result.coverage, result.private_report
            if check.name == AREA_LABELER.name:
                areas, private_report = [c for c in result.areas if c.area in AREA_IDS][:MAX_CLAIMS], ''
            # OpenCode withdraws the tools at the step budget, so a review that reached it may have stopped short.
            if at_step_budget:
                coverage = f'Review reached its step budget of {check.max_steps}. {coverage}'
            else:
                outcome = result.outcome
    return CheckResult(
        check=check.name,
        files=files,
        outcome=outcome,
        findings=findings,
        dropped=dict(dropped),
        coverage=coverage,
        steps=usage.steps,
        tokens=usage.tokens,
        seconds=usage.seconds,
        areas=areas,
    ), private_report


def report_privately(webhook: str, check: str, pr_number: int, repository: str, report: str) -> None:
    """Send a vulnerability that already exists on the default branch to the private triage channel.

    The report is model output that the pull request's author can steer, so it arrives escaped, capped and quoted.
    """
    quoted = report[:PRIVATE_REPORT_LIMIT].replace('```', "'''").translate(_SLACK_ESCAPES)
    text = f'PR Review Check ({check}) on {repository}#{pr_number} found a pre-existing issue:\n```\n{quoted}\n```'
    request = urllib.request.Request(
        webhook, data=json.dumps({'text': text}).encode(), headers={'Content-Type': 'application/json'}
    )
    with urllib.request.urlopen(request, timeout=30):
        pass


def main() -> None:
    """Review one check and write its publishable result for the publisher job."""
    env = os.environ
    check = check_named(env['CHECK'])
    pr_number = int(env['PR_NUMBER'])
    repository = env['GITHUB_REPOSITORY']
    runner_temp = Path(env['RUNNER_TEMP'])
    # These attributes tie OpenCode's own telemetry, and the runner's span, to this review.
    attributes = {
        'pr_review_checks.check': check.name,
        'github.repository': repository,
        'github.pr_number': str(pr_number),
        'github.head_sha': env['HEAD_SHA'],
        'github.run_id': env['GITHUB_RUN_ID'],
        'github.run_attempt': env['GITHUB_RUN_ATTEMPT'],
    }
    # Actions cancels a step with SIGINT to its entry process, which the Review step `exec`s into this script, then
    # SIGTERM 7.5 s later, and kills it 2.5 s after that. The first raises `KeyboardInterrupt`, so the `finally` below
    # exports the review's span, and the rest cannot cut that export short.
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, interrupt)
    started = time.time_ns()
    # The review's span, which each OpenCode run's span names as its parent.
    trace_id, span_id = secrets.token_hex(16), secrets.token_hex(8)
    attempts: list[Attempt] = []
    values: dict[str, str | int | bool] = {}
    try:
        workspace = Path(env['GITHUB_WORKSPACE']).resolve(strict=True)
        head = workspace / 'pr-head'
        changes = changed_files(head, env['BASE_SHA'], env['HEAD_SHA'])
        selected = select_checks(changes)
        files = selected[check.name]
        strip_instructions(head)
        check_symlinks(workspace, skip_pr_head=True)
        check_symlinks(head)
        context = write_context(check.name, files, workspace, base=env['BASE_SHA'], head=env['HEAD_SHA'])
        prompts = {
            cli: build_prompt(check, context, workspace, pr_number=pr_number, repository=repository, cli=cli)
            for cli in TOOLS
        }
        stream = runner_temp / f'pr-review-checks-{check.name}.ndjson'
        changed = {change.path: change.positions for change in changes}
        # A run on the fallback provider gets only what is left of the time budget.
        deadline = time.monotonic() + check.max_minutes * 60
        usage, _ = run_with_fallback(
            cli_runner(prompts, cwd=workspace, deadline=deadline),
            agent='reviewer',
            output=stream,
            steps=check.max_steps,
            attributes=attributes,
            # The `detect` job builds the matrix in `select_checks` order, area labeler first.
            matrix_index=list(selected).index(check.name),
            attempts=attempts,
            trace_id=trace_id,
            parent_id=span_id,
            configured_chain=env.get('PR_REVIEW_MODEL_CHAIN', ''),
            restart_errors=RESTART_ERRORS,
            # A rejected answer hands the review to the next link; the last link's answer fails it below.
            validate=lambda served: check_result(check, files, stream, served, changed=changed, head=head),
            # An answer that fails the schema first gets one correction turn on its own link, in the rest of the budget.
            correct=correction_runner(CORRECTION, cwd=workspace, deadline=deadline),
        )
        values = {
            'pr_review_checks.steps': usage.steps,
            'pr_review_checks.tokens': usage.tokens,
            'pr_review_checks.input_tokens': usage.tokens_by_kind['input'],
            'pr_review_checks.output_tokens': usage.tokens_by_kind['output'],
            'pr_review_checks.cache_read_tokens': usage.tokens_by_kind['cache.read'],
            'pr_review_checks.seconds': usage.seconds,
        }
        result, private_report = check_result(check, files, stream, usage, changed=changed, head=head)
        values |= {
            'pr_review_checks.outcome': result.outcome,
            'pr_review_checks.findings': len(result.findings),
            'pr_review_checks.dropped_findings': sum(result.dropped.values()),
        }
    # A failed, rejected or interrupted review is exported too, under the exception's class name: its message can
    # repeat model or provider text.
    except BaseException as error:
        values |= {'pr_review_checks.outcome': 'FAILED', 'pr_review_checks.exception': type(error).__name__}
        raise
    finally:
        values |= attempt_span_fields(attempts, 'pr_review_checks')
        if token := env.get('LOGFIRE_TOKEN', ''):
            # OpenCode's own spans carry no model, token or step counts.
            span = otlp_span(
                f'PR Review Check {check.name}',
                {**attributes, **values},
                started,
                time.time_ns(),
                trace_id=trace_id,
                span_id=span_id,
                failed='pr_review_checks.exception' in values,
            )
            export_spans(token, 'pr-review-checks', [span])
        else:
            print('::warning::LOGFIRE_TOKEN is empty, so this review exports no telemetry.')
    if private_report:
        if not (webhook := env.get('TRIAGE_WEBHOOK_URL', '')):
            raise ValueError('The review produced a private report, but TRIAGE_WEBHOOK_URL is empty')
        report_privately(webhook, check.name, pr_number, repository, private_report)
    output = runner_temp / 'pr-review-checks-result'
    output.mkdir(exist_ok=True)
    (output / f'{check.name}.json').write_text(result.model_dump_json(), encoding='utf-8')
    print(
        f'{check.name}: {result.outcome}, {len(result.findings)} findings, '
        f'{sum(result.dropped.values())} dropped outside its files or the changed lines, {usage.steps} steps, '
        f'{usage.tokens:,} tokens, {usage.seconds} s'
    )


if __name__ == '__main__':
    main()
