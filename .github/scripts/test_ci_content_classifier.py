from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter
from typing_extensions import TypedDict

WORKFLOW = Path(__file__).parents[1] / 'workflows' / 'ci.yml'
BENCHMARK_WORKFLOW = Path(__file__).parents[1] / 'workflows' / 'benchmark.yml'
CANARY_TAG_WORKFLOW = WORKFLOW.with_name('latest-versions-canary-tag.yml')


class Workflow(TypedDict):
    jobs: dict[str, object]


class ClassifierStep(TypedDict):
    run: str


class ClassifierJob(TypedDict):
    steps: list[ClassifierStep]


CheckWith = TypedDict('CheckWith', {'allowed-skips': str})


CheckStep = TypedDict('CheckStep', {'with': CheckWith})


class CheckJob(TypedDict):
    needs: list[str]
    steps: list[CheckStep]


class JobSteps(TypedDict):
    steps: list[dict[str, object]]


BenchmarkJob = TypedDict('BenchmarkJob', {'needs': str, 'if': str})
ConditionalJob = TypedDict('ConditionalJob', {'if': str})


class DependentJob(TypedDict, total=False):
    needs: str | list[str]


WORKFLOW_ADAPTER: TypeAdapter[Workflow] = TypeAdapter(Workflow)
CLASSIFIER_JOB_ADAPTER: TypeAdapter[ClassifierJob] = TypeAdapter(ClassifierJob)
CHECK_JOB_ADAPTER: TypeAdapter[CheckJob] = TypeAdapter(CheckJob)
JOB_STEPS_ADAPTER: TypeAdapter[JobSteps] = TypeAdapter(JobSteps)
BENCHMARK_JOB_ADAPTER: TypeAdapter[BenchmarkJob] = TypeAdapter(BenchmarkJob)
CONDITIONAL_JOB_ADAPTER: TypeAdapter[ConditionalJob] = TypeAdapter(ConditionalJob)
DEPENDENT_JOB_ADAPTER: TypeAdapter[DependentJob] = TypeAdapter(DependentJob)
JOB_ADAPTER: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])
SERVICES_ADAPTER: TypeAdapter[dict[str, dict[str, object]]] = TypeAdapter(dict[str, dict[str, object]])
STRING_ADAPTER: TypeAdapter[str] = TypeAdapter(str)


def _workflow(path: Path = WORKFLOW) -> Workflow:
    loaded: object = yaml.safe_load(path.read_text(encoding='utf-8'))
    return WORKFLOW_ADAPTER.validate_python(loaded)


def _classify(
    tmp_path: Path,
    changed_files: list[tuple[str, str]],
    *,
    workflow_path: Path = WORKFLOW,
    event_name: str = 'pull_request',
    total: int | str | None = None,
    count_api_failure: bool = False,
    files_api_failure: bool = False,
    status: str = 'modified',
) -> dict[str, str]:
    workflow = _workflow(workflow_path)
    classify_job = CLASSIFIER_JOB_ADAPTER.validate_python(workflow['jobs']['classify'])
    run = classify_job['steps'][0]['run']
    run = run.replace('${{ github.event_name }}', event_name)

    gh = tmp_path / 'gh'
    gh.write_text(
        """#!/usr/bin/env bash
if [[ "$*" == *"--jq .changed_files"* ]]; then
  [[ "${GH_COUNT_FAILURE:-false}" != true ]] || exit 1
  printf '%s\\n' "$GH_CHANGED_COUNT"
elif [[ "$*" == *"pulls/$PR_NUMBER/files"* ]]; then
  [[ "$*" == *"--paginate"* ]] || exit 3
  [[ "${GH_FILES_FAILURE:-false}" != true ]] || exit 1
  if [[ -n "$GH_CHANGED_FILES" ]]; then
    printf '%s\\n' "$GH_CHANGED_FILES"
  fi
else
  exit 2
fi
""",
        encoding='utf-8',
    )
    gh.chmod(0o755)
    runner_temp = tmp_path / 'runner-temp'
    runner_temp.mkdir()
    output = tmp_path / 'github-output'
    files = '\n'.join(
        f'{new}\t{old}\t{status}' if workflow_path == BENCHMARK_WORKFLOW else f'{new}\t{old}'
        for new, old in changed_files
    )
    env = {
        **os.environ,
        'PATH': f'{tmp_path}:{os.environ["PATH"]}',
        'GITHUB_OUTPUT': str(output),
        'RUNNER_TEMP': str(runner_temp),
        'GITHUB_REPOSITORY': 'pydantic/pydantic-ai',
        'PR_NUMBER': '123',
        'GH_TOKEN': 'test-token',
        'GH_CHANGED_COUNT': str(len(changed_files) if total is None else total),
        'GH_CHANGED_FILES': files,
        'GH_COUNT_FAILURE': str(count_api_failure).lower(),
        'GH_FILES_FAILURE': str(files_api_failure).lower(),
    }
    process = subprocess.run(['bash', '-e', '-c', run], env=env, text=True, capture_output=True, check=False)
    assert process.returncode == 0, process.stderr
    return dict(line.split('=', maxsplit=1) for line in output.read_text(encoding='utf-8').splitlines())


def _already_tested_step() -> dict[str, object]:
    steps = JOB_STEPS_ADAPTER.validate_python(_workflow()['jobs']['classify'])['steps']
    (step,) = [step for step in steps if step.get('id') == 'already-tested']
    return step


def test_only_the_scheduled_run_skips_a_tested_commit():
    """On a merge group, `already_tested` would let `check` skip every job in the merge queue."""
    assert _already_tested_step()['if'] == "github.event_name == 'schedule'"
    job = JOB_ADAPTER.validate_python(_workflow()['jobs']['classify'])
    # The lookup of earlier runs needs `actions: read`; without it every scheduled run tests the commit again.
    assert job['permissions'] == {'actions': 'read', 'contents': 'read', 'pull-requests': 'read'}


@pytest.mark.parametrize(
    ('runs', 'tested', 'passes'),
    [
        pytest.param([], False, True, id='new-commit'),
        pytest.param([(1, 'success')], True, True, id='passed'),
        pytest.param([(1, 'failure')], True, False, id='failed'),
        # Newest first, as the API lists them. The oldest run tested the commit; the newer ones repeat its result.
        pytest.param([(2, 'failure'), (1, 'success')], True, True, id='failed-then-rerun-green'),
        pytest.param([(1, 'cancelled')], False, True, id='cancelled'),
        pytest.param([(2, 'success'), (1, 'cancelled')], True, True, id='cancelled-then-passed'),
        # The oldest run is on the second page.
        pytest.param([(3, 'failure'), (2, 'failure'), (1, 'success')], True, True, id='oldest-on-a-later-page'),
        # A re-run of this run must not read its own earlier attempt.
        pytest.param([(99, 'failure')], False, True, id='itself'),
        # A re-run of the oldest run tests again: the newer runs only repeated its result.
        pytest.param([(101, 'failure'), (100, 'failure')], False, True, id='rerun-of-the-oldest'),
        pytest.param(None, False, True, id='lookup-fails'),
    ],
)
def test_scheduled_run_repeats_the_result_of_a_tested_commit(
    tmp_path: Path, runs: list[tuple[int, str]] | None, tested: bool, passes: bool
):
    gh = tmp_path / 'gh'
    gh.write_text(
        """#!/usr/bin/env bash
[[ "$2" == --paginate && "$3" == *"event=schedule&branch=main&head_sha=head&status=completed"* && "$4" == --jq ]] || exit 2
[[ -n "$GH_RUNS" ]] || exit 1
jq -r "$5" <<< "$GH_RUNS"
""",
        encoding='utf-8',
    )
    gh.chmod(0o755)
    output = tmp_path / 'github-output'
    output.touch()
    listed = [
        {'id': run_id, 'conclusion': result, 'html_url': f'https://runs/{run_id}'} for run_id, result in runs or []
    ]
    # Like `gh api --paginate --jq`, the fake applies the filter to each page in turn. A page holds two runs.
    pages = [json.dumps({'workflow_runs': listed[i : i + 2]}) for i in range(0, max(len(listed), 1), 2)]
    env = {
        **os.environ,
        'PATH': f'{tmp_path}:{os.environ["PATH"]}',
        'GITHUB_OUTPUT': str(output),
        'GITHUB_REPOSITORY': 'pydantic/pydantic-ai',
        'GITHUB_SHA': 'head',
        'GITHUB_RUN_ID': '99',
        'GH_RUNS': '' if runs is None else '\n'.join(pages),
    }
    run = STRING_ADAPTER.validate_python(_already_tested_step()['run'])
    process = subprocess.run(
        ['bash', '-e', '-o', 'pipefail', '-c', run], env=env, text=True, capture_output=True, check=False
    )
    assert (process.returncode == 0) is passes, process.stdout + process.stderr
    assert output.read_text(encoding='utf-8') == ('already_tested=true\n' if tested else '')


@pytest.mark.parametrize(
    ('result', 'open_issue', 'other_run', 'expected'),
    [
        pytest.param('failure', '', None, 'issue create', id='new-failure'),
        pytest.param('failure', '7', None, 'issue comment 7', id='still-failing'),
        pytest.param('success', '7', None, 'issue close 7', id='fixed'),
        pytest.param('success', '', None, '', id='green'),
        pytest.param('success', '7', (100, 'newer', 'failure'), '', id='rerun-green-on-an-older-commit'),
        pytest.param('failure', '', (100, 'newer', 'success'), '', id='rerun-red-on-an-older-commit'),
        pytest.param('success', '7', (100, 'newer', 'cancelled'), 'issue close 7', id='newer-run-cancelled'),
        # Newer runs on the same commit only repeated this run's earlier result.
        pytest.param('success', '7', (100, 'head', 'failure'), 'issue close 7', id='rerun-after-a-flake'),
        pytest.param('success', '7', (98, 'older', 'failure'), 'issue close 7', id='older-run'),
    ],
)
def test_scheduled_run_reports_to_one_issue(
    tmp_path: Path, result: str, open_issue: str, other_run: tuple[int, str, str] | None, expected: str
):
    job = JOB_ADAPTER.validate_python(_workflow()['jobs']['report-main-run'])
    assert "needs.classify.outputs.already_tested != 'true'" in STRING_ADAPTER.validate_python(job['if'])
    (step,) = JOB_STEPS_ADAPTER.validate_python(job)['steps']
    gh = tmp_path / 'gh'
    gh.write_text(
        """#!/usr/bin/env bash
case "$*" in
  api*"/issues?state=open"*) echo "$OPEN_ISSUE" ;;
  api*"/jobs?"*) echo '- [mypy](https://jobs/1)' ;;
  api*"status=success"*) echo green ;;
  api*"event=schedule&branch=main&status=completed"*) jq -r "$4" <<< "$OTHER_RUNS" ;;
  issue*) echo "$*" >> "$CALLS" ;;
  *) exit 2 ;;
esac
""",
        encoding='utf-8',
    )
    gh.chmod(0o755)
    calls = tmp_path / 'calls'
    calls.touch()
    other_runs: list[dict[str, object]] = []
    if other_run is not None:
        run_id, sha, conclusion = other_run
        other_runs.append(
            {'id': run_id, 'head_sha': sha, 'conclusion': conclusion, 'html_url': f'https://runs/{run_id}'}
        )
    env = {
        **os.environ,
        'PATH': f'{tmp_path}:{os.environ["PATH"]}',
        'CALLS': str(calls),
        'OPEN_ISSUE': open_issue,
        'OTHER_RUNS': json.dumps({'workflow_runs': other_runs}),
        'RESULT': result,
        'TITLE': 'title',
        'RUNNER_TEMP': str(tmp_path),
        'GITHUB_SERVER_URL': 'https://github.com',
        'GITHUB_REPOSITORY': 'pydantic/pydantic-ai',
        'GITHUB_RUN_ID': '99',
        'GITHUB_SHA': 'head',
    }
    run = STRING_ADAPTER.validate_python(step['run'])
    process = subprocess.run(
        ['bash', '-e', '-o', 'pipefail', '-c', run], env=env, text=True, capture_output=True, check=False
    )
    assert process.returncode == 0, process.stderr
    called = calls.read_text(encoding='utf-8')
    assert called.startswith(expected) and bool(called) is bool(expected)
    if result == 'failure' and expected:
        body = (tmp_path / 'body.md').read_text(encoding='utf-8')
        assert '- [mypy](https://jobs/1)' in body
        assert 'https://github.com/pydantic/pydantic-ai/compare/green...head' in body


def test_scheduled_run_issue_lookup_excludes_prs_and_avoids_sigpipe(tmp_path: Path):
    job = JOB_ADAPTER.validate_python(_workflow()['jobs']['report-main-run'])
    (step,) = JOB_STEPS_ADAPTER.validate_python(job)['steps']
    gh = tmp_path / 'gh'
    gh.write_text(
        """#!/usr/bin/env bash
case "$*" in
  api*"/issues?state=open"*) jq -r "$5" "$OPEN_ISSUES_FILE" ;;
  api*"event=schedule&branch=main&status=completed"*) ;;
  issue*) echo "$*" >> "$CALLS" ;;
  *) exit 2 ;;
esac
""",
        encoding='utf-8',
    )
    gh.chmod(0o755)
    calls = tmp_path / 'calls'
    calls.touch()
    # A matching PR comes first (must be skipped), followed by enough matching issues to exceed
    # the 64 KB pipe buffer so `head -n 1` would trigger SIGPIPE under `pipefail`.
    issues: list[dict[str, object]] = [
        {'number': 1, 'title': 'title', 'pull_request': {'url': 'https://api.github.com/pulls/1'}},
        {'number': 7, 'title': 'title'},
        *[{'number': number, 'title': 'title'} for number in range(100000, 120000)],
    ]
    issues_file = tmp_path / 'issues.json'
    issues_file.write_text(json.dumps(issues), encoding='utf-8')
    env = {
        **os.environ,
        'PATH': f'{tmp_path}:{os.environ["PATH"]}',
        'CALLS': str(calls),
        'OPEN_ISSUES_FILE': str(issues_file),
        'RESULT': 'success',
        'TITLE': 'title',
        'RUNNER_TEMP': str(tmp_path),
        'GITHUB_SERVER_URL': 'https://github.com',
        'GITHUB_REPOSITORY': 'pydantic/pydantic-ai',
        'GITHUB_RUN_ID': '99',
        'GITHUB_SHA': 'head',
    }
    run = STRING_ADAPTER.validate_python(step['run'])
    process = subprocess.run(
        ['bash', '-e', '-o', 'pipefail', '-c', run], env=env, text=True, capture_output=True, check=False
    )
    assert process.returncode == 0, process.stderr
    assert calls.read_text(encoding='utf-8').startswith('issue close 7')


@pytest.mark.parametrize(
    ('changed_files', 'expected'),
    [
        ([('README.md', '')], {'content_only': 'true', 'docs_changed': 'true'}),
        (
            [('docs/agents.md', ''), ('.agents/data/catalog.tsv', '')],
            {'content_only': 'true', 'docs_changed': 'true'},
        ),
        ([('docs/guides/agents.md', '')], {'content_only': 'true', 'docs_changed': 'true'}),
        ([('docs/AGENTS.md', '')], {'content_only': 'true', 'docs_changed': 'true'}),
        ([('docs/img/logo.svg', '')], {'content_only': 'true', 'docs_changed': 'true'}),
        ([('docs/navigation.yml', '')], {'content_only': 'false', 'docs_changed': 'false'}),
        ([('pydantic_ai_slim/README.md', '')], {'content_only': 'true', 'docs_changed': 'true'}),
        ([('src/pydantic_ai_harness/README.md', '')], {'content_only': 'true', 'docs_changed': 'true'}),
        ([('.agents/skills/review/SKILL.md', '')], {'content_only': 'true', 'docs_changed': 'false'}),
        (
            [('pydantic_ai_slim/pydantic_ai/.agents/skills/building-pydantic-ai-agents/references/TOOLS.md', '')],
            {'content_only': 'true', 'docs_changed': 'true'},
        ),
        ([('.macroscope/ignore.md', '')], {'content_only': 'false', 'docs_changed': 'false'}),
        ([('.macroscope/correctness/review-discipline.md', '')], {'content_only': 'false', 'docs_changed': 'false'}),
        ([('.macroscope/AGENTS.md', '')], {'content_only': 'false', 'docs_changed': 'false'}),
        ([('.agents/skills/review/references.md', '')], {'content_only': 'true', 'docs_changed': 'false'}),
        ([('.claude/skills/review/SKILL.md', '')], {'content_only': 'true', 'docs_changed': 'false'}),
        ([('agent_docs/index.md', '')], {'content_only': 'true', 'docs_changed': 'false'}),
        ([('CONTRIBUTING.md', '')], {'content_only': 'true', 'docs_changed': 'false'}),
        ([('.github/pull_request_template.md', '')], {'content_only': 'false', 'docs_changed': 'false'}),
        ([('.github/workflows/AGENTS.md', '')], {'content_only': 'false', 'docs_changed': 'false'}),
        ([('.github/ISSUE_TEMPLATE/bug.md', '')], {'content_only': 'false', 'docs_changed': 'false'}),
        ([('.github/ISSUE_TEMPLATE/bug.yaml', '')], {'content_only': 'false', 'docs_changed': 'false'}),
        ([('src/pydantic_ai_pax/AGENTS.md', '')], {'content_only': 'true', 'docs_changed': 'false'}),
        (
            [('docs/agents.md', ''), ('.agents/skills/review/SKILL.md', '')],
            {'content_only': 'true', 'docs_changed': 'true'},
        ),
        (
            [('.agents/skills/review/SKILL.md', 'docs/review.md')],
            {'content_only': 'true', 'docs_changed': 'true'},
        ),
        ([('.agents/skills/review/nested/SKILL.md', '')], {'content_only': 'true', 'docs_changed': 'false'}),
        ([('.agents/skills/SKILL.md', '')], {'content_only': 'true', 'docs_changed': 'false'}),
        ([('AGENTS.md', '')], {'content_only': 'true', 'docs_changed': 'false'}),
        (
            [('tests/harness/skills/temporal_workspace/skills/reviewer/SKILL.md', '')],
            {'content_only': 'false', 'docs_changed': 'false'},
        ),
        (
            [('tests/harness/repo_context/fixtures/AGENTS.md', '')],
            {'content_only': 'false', 'docs_changed': 'false'},
        ),
        ([('.github/workflows/pydantic-ai-pr-review.md', '')], {'content_only': 'false', 'docs_changed': 'false'}),
        ([('.github/workflows/ci.yml', '')], {'content_only': 'false', 'docs_changed': 'false'}),
        ([('pyproject.toml', '')], {'content_only': 'false', 'docs_changed': 'false'}),
        ([('src/code.py', 'docs/old.md')], {'content_only': 'false', 'docs_changed': 'true'}),
    ],
)
def test_classifies_content_without_python_test_impact(
    tmp_path: Path, changed_files: list[tuple[str, str]], expected: dict[str, str]
):
    outputs = _classify(tmp_path, changed_files)

    assert {key: outputs[key] for key in expected} == expected


@pytest.mark.parametrize(
    ('changed_files', 'docs_changed'),
    [
        ([('.github/workflows/benchmark.yml', '')], 'false'),
        ([('.github/workflows/example.yaml', '')], 'false'),
        ([('.github/workflows/pydantic-ai-pr-review.md', '')], 'false'),
        ([('.github/workflows/AGENTS.md', '')], 'false'),
        ([('.github/ISSUE_TEMPLATE/bug.yaml', '')], 'false'),
        ([('.github/ISSUE_TEMPLATE/bug.md', '')], 'false'),
        ([('.github/pull_request_template.md', '')], 'false'),
        ([('.github/dependabot.yml', '')], 'false'),
        ([('.github/CODEOWNERS', '')], 'false'),
        ([('docs/navigation.yml', '')], 'false'),
        ([('pyproject.toml', '')], 'false'),
        ([('docs/agent.md', ''), ('.github/workflows/benchmark.yml', '')], 'true'),
    ],
)
def test_workflow_and_config_changes_keep_full_ci(
    tmp_path: Path, changed_files: list[tuple[str, str]], docs_changed: str
):
    outputs = _classify(tmp_path, changed_files)

    assert outputs['content_only'] == 'false'
    assert outputs['docs_changed'] == docs_changed


@pytest.mark.parametrize(
    ('changed_files', 'total', 'count_api_failure', 'files_api_failure'),
    [
        ([('README.md', '')], 0, False, False),
        ([('README.md', '')], 3000, False, False),
        ([], 1, False, False),
        ([('README.md', '')], 2, False, False),
        ([('README.md', '')], 'not-a-number', False, False),
        ([('README.md', '')], 1, True, False),
        ([('README.md', '')], 1, False, True),
    ],
)
def test_incomplete_pr_file_list_defaults_to_full_ci(
    tmp_path: Path,
    changed_files: list[tuple[str, str]],
    total: int | str,
    count_api_failure: bool,
    files_api_failure: bool,
):
    outputs = _classify(
        tmp_path,
        changed_files,
        total=total,
        count_api_failure=count_api_failure,
        files_api_failure=files_api_failure,
    )

    assert outputs == {
        'content_only': 'false',
        'docs_changed': 'false',
        'clai2_only': 'false',
        'clai2_changed': 'true',
        'clai2_web_changed': 'true',
        'harness_only': 'false',
        'pyright_changed': 'true',
    }


def test_non_pr_events_keep_full_ci_defaults(tmp_path: Path):
    outputs = _classify(tmp_path, [], event_name='schedule')

    assert outputs == {
        'content_only': 'false',
        'docs_changed': 'false',
        'clai2_only': 'false',
        'clai2_changed': 'true',
        'clai2_web_changed': 'true',
        'harness_only': 'false',
        'pyright_changed': 'true',
    }


@pytest.mark.parametrize(
    ('changed_files', 'clai2_changed'),
    [
        ([('src/pydantic_ai_pax/pydantic_ai_pax/ui/prompt/image_input.py', '')], 'true'),
        ([('tests/pax/test_image_input.py', '')], 'true'),
        ([('.github/workflows/ci.yml', '')], 'true'),
        ([('.github/actions/setup-uv/action.yml', '')], 'true'),
        ([('.github/workflows/pax-web.yml', '')], 'false'),
        ([('.github/scripts/test_ci_content_classifier.py', '')], 'false'),
        ([('.github/scripts/test_agentic_workflow_guard.py', '')], 'false'),
        ([('src/pydantic_ai_harness/pydantic_ai_harness/media/__init__.py', '')], 'false'),
        ([('docs/agent.md', '')], 'false'),
        ([('src/code.py', 'src/pydantic_ai_pax/pydantic_ai_pax/code.py')], 'true'),
    ],
)
def test_clai2_clipboard_runs_only_for_clai2_changes(
    tmp_path: Path, changed_files: list[tuple[str, str]], clai2_changed: str
):
    outputs = _classify(tmp_path, changed_files)

    assert outputs['clai2_changed'] == clai2_changed


@pytest.mark.parametrize(
    ('changed_files', 'expected'),
    [
        ([('src/pydantic_ai_pax/web-ui/src/App.tsx', '')], 'true'),
        ([('tests/pax/browser/test_web_browser.py', '')], 'true'),
        ([('.github/workflows/ci.yml', '')], 'true'),
        ([('.github/workflows/pax-web.yml', '')], 'true'),
        ([('.github/actions/build-pax-web-ui/action.yml', '')], 'true'),
        ([('.github/actions/setup-uv/action.yml', '')], 'true'),
        ([('pyproject.toml', '')], 'true'),
        ([('uv.lock', '')], 'true'),
        ([('.github/scripts/test_ci_content_classifier.py', '')], 'false'),
        ([('docs/agent.md', '')], 'false'),
        ([('src/renamed.py', '.github/workflows/pax-web.yml')], 'true'),
    ],
)
def test_clai2_web_runs_for_its_workflow_and_dependencies(
    tmp_path: Path, changed_files: list[tuple[str, str]], expected: str
):
    outputs = _classify(tmp_path, changed_files)

    assert outputs['clai2_web_changed'] == expected


HARNESS_SOURCE = 'src/pydantic_ai_harness/pydantic_ai_harness/media/__init__.py'


@pytest.mark.parametrize(
    ('changed_files', 'expected'),
    [
        ([(HARNESS_SOURCE, '')], 'true'),
        ([('tests/harness/media/test_media.py', '')], 'true'),
        ([(HARNESS_SOURCE, ''), ('tests/pax/test_image_input.py', '')], 'true'),
        ([(HARNESS_SOURCE, ''), ('docs/harness/media.md', '')], 'true'),
        ([(HARNESS_SOURCE, ''), ('src/pydantic_ai_harness/README.md', '')], 'true'),
        ([(HARNESS_SOURCE, ''), ('docs/agent.md', ''), ('AGENTS.md', '')], 'true'),
        ([('src/pydantic_ai_pax/pydantic_ai_pax/code.py', ''), ('README.md', '')], 'true'),
        ([('src/pydantic_ai_harness/pydantic_ai_harness/new.py', HARNESS_SOURCE)], 'true'),
        # The narrower tiers win.
        ([('docs/harness/media.md', '')], 'false'),
        ([('src/pydantic_ai_pax/pydantic_ai_pax/code.py', '')], 'false'),
        # Anything outside the two packages and content reaches the rest of the workspace.
        ([(HARNESS_SOURCE, ''), ('pydantic_ai_slim/pydantic_ai/agent/__init__.py', '')], 'false'),
        ([(HARNESS_SOURCE, ''), ('uv.lock', '')], 'false'),
        ([(HARNESS_SOURCE, ''), ('pyproject.toml', '')], 'false'),
        ([('src/pydantic_ai_harness/pyproject.toml', '')], 'false'),
        ([(HARNESS_SOURCE, ''), ('tests/conftest.py', '')], 'false'),
        ([(HARNESS_SOURCE, ''), ('tests/cost_guards.py', '')], 'false'),
        ([(HARNESS_SOURCE, ''), ('tests/test_examples.py', '')], 'false'),
        ([(HARNESS_SOURCE, ''), ('docs/navigation.yml', '')], 'false'),
        ([(HARNESS_SOURCE, ''), ('.github/workflows/ci.yml', '')], 'false'),
        ([(HARNESS_SOURCE, 'pydantic_ai_slim/pydantic_ai/media.py')], 'false'),
    ],
)
def test_harness_only_tier(tmp_path: Path, changed_files: list[tuple[str, str]], expected: str):
    outputs = _classify(tmp_path, changed_files)

    assert outputs['harness_only'] == expected
    if expected == 'true':
        assert outputs['content_only'] == outputs['clai2_only'] == 'false'


def test_harness_only_tier_skips_only_jobs_outside_the_harness():
    jobs = _workflow()['jobs']
    harness_skip = "needs.classify.outputs.harness_only != 'true'"
    for name in ('mypy', 'test-render-local-runtime', 'test-temporal-latest', 'test-examples'):
        assert harness_skip in CONDITIONAL_JOB_ADAPTER.validate_python(jobs[name])['if']
    for name in (
        'quality',
        'workflow-checks',
        'complexity',
        'docs-assets',
        'test',
        'test-all-extras',
        'test-durable-exec',
        'test-lowest-versions',
        'test-fastmcp-3',
        'test-harness-browser-use',
        'coverage',
    ):
        assert 'harness_only' not in CONDITIONAL_JOB_ADAPTER.validate_python(jobs[name])['if']
    docs_only = CONDITIONAL_JOB_ADAPTER.validate_python(jobs['docs-only'])
    assert "needs.classify.outputs.harness_only == 'true'" in docs_only['if']


@pytest.mark.parametrize(
    ('changed_files', 'expected'),
    [
        ([('.agents/skills/pushing-commits-to-the-repo/labels.tsv', '')], 'true'),
        ([('.agents/data/catalog.tsv', ''), ('.agents/skills/review/SKILL.md', '')], 'true'),
        ([('.agents/data/catalog.tsv', ''), ('README.md', '')], 'true'),
        ([('.agents/data/renamed.tsv', '.agents/data/catalog.tsv')], 'true'),
        ([('.agents/data/catalog.tsv', 'tests/data/catalog.tsv')], 'false'),
        ([('tests/data/catalog.tsv', '.agents/data/catalog.tsv')], 'false'),
        ([('.agents/data/catalog.tsv', ''), ('src/code.py', '')], 'false'),
        ([('.agents/skills/pushing-commits-to-the-repo/label-catalog', '')], 'false'),
        ([('.agents/config/settings.yaml', '')], 'false'),
        ([('.agents/scripts/check.py', '')], 'false'),
    ],
)
def test_agent_data_uses_content_only_route(tmp_path: Path, changed_files: list[tuple[str, str]], expected: str):
    outputs = _classify(tmp_path, changed_files)

    assert outputs['content_only'] == expected


@pytest.mark.parametrize(
    ('filename', 'expected'),
    [
        ('pydantic_ai_slim/pydantic_ai/models/openai.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/models/anthropic.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/models/concurrency.py', 'true'),
        ('pydantic_ai_slim/pydantic_ai/providers/openai.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/providers/__init__.py', 'true'),
        ('pydantic_ai_slim/pydantic_ai/capabilities/tool_search.py', 'true'),
        ('pydantic_ai_slim/pydantic_ai/profiles/openai.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/profiles/decision.py', 'true'),
        ('pydantic_ai_slim/pydantic_ai/durable_exec/_operation.py', 'true'),
        ('pydantic_ai_slim/pydantic_ai/durable_exec/temporal/_agent.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/embeddings/test.py', 'true'),
        ('pydantic_ai_slim/pydantic_ai/embeddings/openai.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/images/test.py', 'true'),
        ('pydantic_ai_slim/pydantic_ai/images/openai.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/workspaces/conformance.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/workspaces/local.py', 'true'),
        ('pydantic_ai_slim/pydantic_ai/ui/__init__.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/realtime/__init__.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/common_tools/webfetch.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/_ssrf.py', 'true'),
        ('pydantic_ai_slim/pydantic_ai/retries.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/new_module.py', 'true'),
        ('pydantic_evals/pydantic_evals/evaluators/llm_as_a_judge.py', 'false'),
        ('pydantic_evals/pydantic_evals/generation.py', 'false'),
        ('pydantic_evals/pydantic_evals/online_capability.py', 'false'),
        ('pydantic_evals/pydantic_evals/_online.py', 'false'),
        ('pydantic_evals/pydantic_evals/_otel_emit.py', 'false'),
        ('pydantic_evals/pydantic_evals/online.py', 'false'),
        ('tests/models/conftest.py', 'false'),
        ('tests/cassette_utils.py', 'true'),
        ('tests/cassette_hooks.py', 'true'),
        ('tests/benchmarks/data/input.json', 'true'),
        ('examples/pydantic_ai_examples/weather_agent.py', 'false'),
        ('pydantic_ai_slim/pydantic_ai/agent/__init__.py', 'true'),
        ('pydantic_graph/pydantic_graph/graph.py', 'true'),
        ('pydantic_evals/pydantic_evals/evaluators/common.py', 'true'),
        ('tests/benchmarks/test_agent.py', 'true'),
        ('tests/benchmarks/conftest.py', 'true'),
        ('tests/conftest.py', 'true'),
        ('tests/__init__.py', 'true'),
        ('tests/cost_guards.py', 'true'),
        ('tests/_inline_snapshot.py', 'true'),
        ('tests/data/input.json', 'false'),
        ('tests/test_tools.py', 'false'),
        ('pyproject.toml', 'true'),
        ('pydantic_ai_slim/pyproject.toml', 'true'),
        ('src/pydantic_ai_harness/pyproject.toml', 'true'),
        ('src/pydantic_ai_pax/pyproject.toml', 'true'),
        ('clai/pyproject.toml', 'true'),
        ('uv.lock', 'true'),
        ('uv.toml', 'true'),
        ('.python-version', 'true'),
        ('requirements-dev.txt', 'true'),
        ('src/pydantic_ai_harness/requirements.in', 'true'),
        ('src/pydantic_ai_pax/web-ui/package-lock.json', 'false'),
        ('src/pydantic_ai_pax/web-ui/package.json', 'false'),
        ('src/pydantic_ai_harness/uv.lock', 'true'),
        ('src/pydantic_ai_harness/setup.cfg', 'true'),
        ('tests/harness/pytest.ini', 'true'),
        ('pytest.ini', 'true'),
        ('.github/workflows/benchmark.yml', 'true'),
        ('.github/scripts/test_ci_content_classifier.py', 'true'),
        ('Makefile', 'false'),
        ('codspeed.yml', 'true'),
        ('unknown/input.json', 'true'),
        ('src/new_package/module.py', 'true'),
        ('', 'true'),
        ('.agents/config/settings.yaml', 'true'),
        ('.agents/scripts/check.py', 'true'),
        ('.macroscope/correctness/review-discipline.md', 'true'),
        ('README.md', 'false'),
        ('THREAT_MODEL.md', 'false'),
        ('docs/harness/filesystem.md', 'false'),
        ('docs/navigation.yml', 'false'),
        ('docs/img/logo.svg', 'false'),
        ('examples/README.md', 'false'),
        ('examples/guide.mdc', 'false'),
        ('pydantic_ai_slim/README.md', 'false'),
        ('pydantic_ai_slim/pydantic_ai/README.md', 'false'),
        ('pydantic_evals/pydantic_evals/README.md', 'false'),
        ('pydantic_graph/README.md', 'false'),
        ('agent_docs/index.md', 'false'),
        ('.agents/skills/review/SKILL.md', 'false'),
        ('.agents/data/catalog.tsv', 'false'),
        ('.claude/skills/review/SKILL.md', 'false'),
        ('src/pydantic_ai_harness/pydantic_ai_harness/file_system/_capability.py', 'false'),
        ('tests/harness/repo_context/fixtures/AGENTS.md', 'false'),
        ('tests/harness/conftest.py', 'false'),
        ('src/pydantic_ai_pax/pydantic_ai_pax/app.py', 'false'),
        ('tests/pax/test_app.py', 'false'),
        ('clai/clai/__init__.py', 'false'),
        ('tests/clai/test_cli.py', 'false'),
    ],
)
def test_benchmark_classifier_uses_benchmark_inputs(tmp_path: Path, filename: str, expected: str):
    outputs = _classify(tmp_path, [(filename, '')], workflow_path=BENCHMARK_WORKFLOW)

    assert outputs == {'run_benchmarks': expected}


@pytest.mark.parametrize(
    ('changed_files', 'expected'),
    [
        ([('docs/new.md', 'pydantic_ai_slim/pydantic_ai/old.py')], 'true'),
        ([('pydantic_ai_slim/pydantic_ai/new.py', 'docs/old.md')], 'true'),
        ([('src/pydantic_ai_harness/new.py', 'pydantic_evals/pydantic_evals/old.py')], 'true'),
        ([('pydantic_graph/pydantic_graph/new.py', 'src/pydantic_ai_pax/old.py')], 'true'),
        ([('docs/new.md', 'pydantic_ai_slim/pydantic_ai/models/function.py')], 'true'),
        ([('docs/new.md', 'pydantic_ai_slim/pydantic_ai/providers/openai.py')], 'false'),
        ([('tests/new.py', 'tests/test_tools.py')], 'false'),
        ([('tests/new|name.py', 'tests/conftest.py')], 'true'),
        ([('docs/new.md', 'docs/old.md')], 'false'),
        ([('src/pydantic_ai_pax/new.py', 'src/pydantic_ai_harness/old.py')], 'false'),
        ([('docs/guide.md', ''), ('tests/conftest.py', '')], 'true'),
    ],
)
def test_benchmark_classifier_checks_both_rename_paths(
    tmp_path: Path, changed_files: list[tuple[str, str]], expected: str
):
    outputs = _classify(tmp_path, changed_files, workflow_path=BENCHMARK_WORKFLOW)

    assert outputs == {'run_benchmarks': expected}


def test_benchmark_classifier_skips_filesystem_documentation_pr(tmp_path: Path):
    changed_files = [
        ('THREAT_MODEL.md', ''),
        ('docs/harness/filesystem.md', ''),
        ('src/pydantic_ai_harness/pydantic_ai_harness/file_system/README.md', ''),
        ('src/pydantic_ai_harness/pydantic_ai_harness/file_system/_capability.py', ''),
    ]
    outputs = _classify(tmp_path, changed_files, workflow_path=BENCHMARK_WORKFLOW)

    assert outputs == {'run_benchmarks': 'false'}


@pytest.mark.parametrize(
    ('changed_files', 'total', 'count_api_failure', 'files_api_failure'),
    [
        ([], 0, False, False),
        ([], 1, False, False),
        ([('docs/guide.md', '')], 3000, False, False),
        ([('docs/guide.md', '')], 2, False, False),
        ([('docs/guide.md', '')], 'not-a-number', False, False),
        ([('docs/guide.md', '')], 1, True, False),
        ([('docs/guide.md', '')], 1, False, True),
    ],
)
def test_benchmark_classifier_runs_on_count_or_file_api_fallback(
    tmp_path: Path,
    changed_files: list[tuple[str, str]],
    total: int | str,
    count_api_failure: bool,
    files_api_failure: bool,
):
    outputs = _classify(
        tmp_path,
        changed_files,
        workflow_path=BENCHMARK_WORKFLOW,
        total=total,
        count_api_failure=count_api_failure,
        files_api_failure=files_api_failure,
    )

    assert outputs == {'run_benchmarks': 'true'}


@pytest.mark.parametrize('event_name', ['push', 'workflow_dispatch'])
def test_benchmark_non_pr_events_keep_full_run_defaults(tmp_path: Path, event_name: str):
    outputs = _classify(tmp_path, [], workflow_path=BENCHMARK_WORKFLOW, event_name=event_name)

    assert outputs == {'run_benchmarks': 'true'}


@pytest.mark.parametrize(
    ('status', 'expected'),
    [
        pytest.param('added', 'true', id='added'),
        pytest.param('copied', 'true', id='copied'),
        pytest.param('renamed', 'true', id='renamed'),
        pytest.param('', 'true', id='empty-status'),
        pytest.param('unexpected', 'true', id='unexpected-status'),
        pytest.param('removed', 'false', id='removed'),
    ],
)
def test_benchmark_classifier_keeps_new_source_and_unknown_status_conservative(
    tmp_path: Path, status: str, expected: str
):
    outputs = _classify(
        tmp_path,
        [('pydantic_ai_slim/pydantic_ai/providers/new.py', '')],
        workflow_path=BENCHMARK_WORKFLOW,
        status=status,
    )
    assert outputs == {'run_benchmarks': expected}


@pytest.mark.parametrize(
    ('filename', 'previous_filename', 'expected'),
    [
        ('tests/benchmarks/README.md', '', 'false'),
        ('tests/benchmarks/AGENTS.md', '', 'false'),
        ('tests/benchmarks/data/prompt.md', '', 'true'),
        ('tests/benchmarks/README.md', 'tests/benchmarks/data/prompt.md', 'true'),
        ('tests/benchmarks/data/prompt.md', 'tests/benchmarks/README.md', 'true'),
    ],
)
def test_benchmark_classifier_distinguishes_documentation_from_markdown_workloads(
    tmp_path: Path, filename: str, previous_filename: str, expected: str
):
    assert _classify(
        tmp_path,
        [(filename, previous_filename)],
        workflow_path=BENCHMARK_WORKFLOW,
        status='renamed' if previous_filename else 'modified',
    ) == {'run_benchmarks': expected}


def test_benchmark_job_is_gated_on_the_classifier_output():
    benchmark = BENCHMARK_JOB_ADAPTER.validate_python(_workflow(BENCHMARK_WORKFLOW)['jobs']['benchmarks'])

    assert benchmark['needs'] == 'classify'
    assert benchmark['if'] == "always() && !cancelled() && needs.classify.outputs.run_benchmarks != 'false'"


def test_benchmark_triggers_include_main_and_manual_runs():
    # BaseLoader preserves the `on` key instead of interpreting it as a YAML 1.1 boolean.
    workflow: object = yaml.load(BENCHMARK_WORKFLOW.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    assert isinstance(workflow, dict)
    assert workflow['on'] == {
        'push': {'branches': ['main']},
        'pull_request': {'branches': ['main']},
        'workflow_dispatch': '',
    }


def test_python_test_jobs_use_content_only_output():
    jobs = _workflow()['jobs']
    for name in (
        'mypy',
        'test',
        'test-all-extras',
        'test-python-3-13',
        'test-durable-exec',
        'test-render-local-runtime',
        'test-lowest-versions',
        'test-temporal-latest',
        'test-examples',
        'test-fastmcp-3',
        'test-harness-browser-use',
        'test-pax-clipboard',
        'coverage',
    ):
        job = CONDITIONAL_JOB_ADAPTER.validate_python(jobs[name])
        assert "needs.classify.outputs.content_only != 'true'" in job['if']

    for name in ('quality', 'workflow-checks', 'complexity'):
        job = CONDITIONAL_JOB_ADAPTER.validate_python(jobs[name])
        assert job['if'] == (
            "needs.classify.outputs.content_only != 'true' && needs.classify.outputs.already_tested != 'true'"
        )


def test_harness_integration_changes_skips_where_no_live_job_can_run():
    jobs = _workflow()['jobs']
    assert DEPENDENT_JOB_ADAPTER.validate_python(jobs['harness-integration-changes']).get('needs') == 'classify'
    job = CONDITIONAL_JOB_ADAPTER.validate_python(jobs['harness-integration-changes'])
    for output in ('content_only', 'clai2_only'):
        assert f"needs.classify.outputs.{output} != 'true'" in job['if']


def test_docs_only_job_runs_docs_and_skill_example_tests():
    docs_job = JOB_STEPS_ADAPTER.validate_python(_workflow()['jobs']['docs-only'])
    snippet_steps = [step for step in docs_job['steps'] if step.get('name') == 'Test documentation snippets']
    assert len(snippet_steps) == 1
    command = snippet_steps[0].get('run')
    assert isinstance(command, str)
    for test_path in (
        'tests/test_examples.py',
        'tests/harness/test_docs_installation.py',
        'tests/test_docs_parity.py',
        'tests/test_docs_navigation.py',
        # They read the docs pages, which a harness-only change can edit (#18929).
        'tests/test_docs_comparison_counts.py',
        'tests/test_docs_model_aliases.py',
        'tests/test_docs_skip_reasons.py',
        # It also checks the skills' links against the docs headings a docs-only change can rename.
        'tests/test_skill_references.py',
        'tests/harness/test_docs_parity.py',
        'tests/harness/test_doc_snippets.py',
        'tests/harness/test_workspace_quickstarts.py',
        # A change to only the core skill's Markdown runs this job, not `test`.
        'tests/test_skill_examples.py',
    ):
        assert test_path in command


def test_aggregate_requires_the_selected_lightweight_job():
    jobs = _workflow()['jobs']
    content_checks = CONDITIONAL_JOB_ADAPTER.validate_python(jobs['content-checks'])
    assert content_checks['if'] == (
        "needs.classify.outputs.content_only == 'true' && needs.classify.outputs.docs_changed != 'true'"
    )
    check = CHECK_JOB_ADAPTER.validate_python(jobs['check'])
    assert 'content-checks' in check['needs']
    allowed_skips = check['steps'][0]['with']['allowed-skips']

    branches = re.findall(r"(?:&&|\|\|)\s*'([^']+)'", allowed_skips)
    docs_skips = set(branches[0].split(','))
    content_skips = set(branches[1].split(','))
    clai2_skips = set(branches[2].split(','))
    harness_docs_skips = set(branches[3].split(','))
    harness_skips = set(branches[4].split(','))
    tag_skips = set(branches[5].split(','))
    # `branches[6]` is the scheduled run on a commit that already passed (see `test_ci_matrix.py`).
    default_skips = set(branches[7].split(','))
    assert len(branches) == 8

    assert 'content-checks' in docs_skips
    assert 'docs-only' not in docs_skips
    assert {'docs-only', 'docs-assets', 'test-pax-web'} <= content_skips
    assert 'content-checks' not in content_skips
    assert {'docs-only', 'content-checks'} <= clai2_skips
    assert {'docs-only', 'content-checks'} <= tag_skips
    assert {'docs-only', 'content-checks'} <= default_skips
    assert 'test-pax-web' in default_skips
    assert 'test-pax-clipboard' in check['needs']
    assert 'test-pax-web' in check['needs']
    assert 'test-pax-clipboard' not in clai2_skips
    assert 'test-pax-web' not in clai2_skips
    assert 'test-pax-clipboard' in tag_skips
    assert harness_skips - harness_docs_skips == {'docs-only'}
    assert harness_docs_skips <= harness_skips
    assert {'test-pax-web'} <= harness_skips
    for job in (
        'quality',
        'workflow-checks',
        'complexity',
        'docs-assets',
        'test',
        'test-all-extras',
        'test-durable-exec',
        'test-lowest-versions',
        'test-harness-browser-use',
        'coverage',
    ):
        assert job not in harness_skips
    assert harness_skips <= set(check['needs'])


def test_latest_versions_canary_runs_on_tags_in_its_own_workflow():
    jobs = _workflow()['jobs']
    # Not a job in `CI`: a canary failure, timeout or cancellation there would set the tag run's
    # conclusion, which the release judges by `publish to PyPI` alone.
    assert 'latest-versions-canary' not in jobs
    for name, job in jobs.items():
        needs = DEPENDENT_JOB_ADAPTER.validate_python(job).get('needs', [])
        assert 'latest-versions-canary' not in ([needs] if isinstance(needs, str) else needs), name

    # BaseLoader preserves the `on` key instead of interpreting it as a YAML 1.1 boolean.
    ci: object = yaml.load(WORKFLOW.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    tag: object = yaml.load(CANARY_TAG_WORKFLOW.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    assert isinstance(ci, dict) and isinstance(tag, dict)
    # The tag workflow runs on the same tag pushes as `CI`'s release path.
    assert tag['on']['push']['tags'] == ci['on']['push']['tags']
    assert tag['permissions'] == {'contents': 'read'}
    assert tag['jobs'] == {'canary': {'uses': './.github/workflows/latest-versions-canary.yml'}}


def test_only_tag_jobs_of_ci_run_setup_uv_without_the_retry():
    direct = {
        (path.name, name)
        for path in (WORKFLOW, WORKFLOW.with_name('pax-web.yml'))
        for name, job in _workflow(path)['jobs'].items()
        if 'astral-sh/setup-uv@' in json.dumps(job)
    }
    # `harness-localstack-integration` holds a secret, so it runs no local action from the PR checkout.
    assert direct == {
        ('ci.yml', 'release-build'),
        ('ci.yml', 'gh-aw-engine-pin'),
        ('ci.yml', 'harness-localstack-integration'),
    }


def _services(job: object) -> dict[str, dict[str, object]]:
    return SERVICES_ADAPTER.validate_python(JOB_ADAPTER.validate_python(job).get('services', {}))


def test_ci_service_images_are_pinned_by_digest():
    for name, job in _workflow()['jobs'].items():
        for service in _services(job).values():
            image = STRING_ADAPTER.validate_python(service['image'])
            assert re.fullmatch(r'[^\s@]+:[^\s@]+@sha256:[0-9a-f]{64}', image), name


def test_merge_group_cancels_the_run_once_a_job_check_needs_fails():
    """Each job `check` needs, directly or not, has a companion that cancels a merge group's run once it fails.

    `check` runs `if: always()`, so it then reports the failure at once instead of after the slowest job. A failed
    job's dependents end skipped, which their companions don't act on, so the jobs they need get one too.
    """
    jobs = _workflow()['jobs']
    needed: set[str] = set()
    pending = list(CHECK_JOB_ADAPTER.validate_python(jobs['check'])['needs'])
    while pending:
        name = pending.pop()
        if name not in needed:
            needed.add(name)
            needs = DEPENDENT_JOB_ADAPTER.validate_python(jobs[name]).get('needs', [])
            pending.extend([needs] if isinstance(needs, str) else needs)
    # `classify` gates every job, so its failure skips the rest at once.
    needed.discard('classify')
    companions = {name for name in jobs if name.startswith('cancel-after-')}
    assert companions == {f'cancel-after-{name}' for name in needed}
    for name in sorted(needed):
        companion = JOB_ADAPTER.validate_python(jobs[f'cancel-after-{name}'])
        assert companion['needs'] == name
        assert companion['if'] == (
            f"${{{{ !cancelled() && github.event_name == 'merge_group' && "
            f"(needs.{name}.result == 'failure' || needs.{name}.result == 'cancelled') }}}}"
        )
        # It runs no repository code, so it alone holds `actions: write`.
        assert companion['permissions'] == {'actions': 'write'}
        assert JOB_STEPS_ADAPTER.validate_python(companion)['steps'] == [
            {
                'name': 'Cancel the merge group run',
                'env': {'GH_TOKEN': '${{ github.token }}'},
                'run': 'gh run cancel "$GITHUB_RUN_ID" --repo "$GITHUB_REPOSITORY"',
            }
        ]


def test_live_service_images_daily_runs_the_ci_jobs_on_their_floating_tags():
    ci_jobs = _workflow()['jobs']
    daily_jobs = _workflow(WORKFLOW.with_name('live-service-images-daily.yml'))['jobs']
    tested = set(daily_jobs) - {'report'}
    assert tested == {name for name, job in ci_jobs.items() if _services(job)}

    for name in tested:
        ci = JOB_ADAPTER.validate_python(ci_jobs[name])
        daily = JOB_ADAPTER.validate_python(daily_jobs[name])
        # Every pinned reference to the image, the Redis cluster step's included, moves to the floating tag.
        expected = json.dumps({key: ci[key] for key in ('timeout-minutes', 'services', 'env', 'steps')})
        for service, config in _services(ci).items():
            pinned = STRING_ADAPTER.validate_python(config['image'])
            floating = STRING_ADAPTER.validate_python(_services(daily)[service]['image'])
            assert '@' not in floating, name
            assert pinned.startswith(floating.rpartition(':')[0] + ':'), name
            expected = expected.replace(pinned, floating)
        # The daily job's first step records the digest the floating tag resolved to.
        steps = TypeAdapter(list[object]).validate_python(daily['steps'])
        actual = {key: daily[key] for key in ('timeout-minutes', 'services', 'env')} | {'steps': steps[1:]}
        assert actual == json.loads(expected), name


def test_pax_clipboard_job_is_gated_on_the_classifier_output():
    job = CONDITIONAL_JOB_ADAPTER.validate_python(_workflow()['jobs']['test-pax-clipboard'])

    assert "needs.classify.outputs.clai2_changed == 'true'" in job['if']
    assert "github.ref_type != 'tag'" in job['if']


def test_pax_web_workflow_is_gated_on_the_classifier_output():
    job = CONDITIONAL_JOB_ADAPTER.validate_python(_workflow()['jobs']['test-pax-web'])

    assert job['if'] == (
        "needs.classify.outputs.content_only != 'true' && needs.classify.outputs.clai2_web_changed == 'true'"
        " && needs.classify.outputs.already_tested != 'true'"
    )


def test_pax_bleeding_validates_the_published_commit():
    bleeding = _workflow(WORKFLOW.with_name('pax-bleeding.yml'))
    jobs = bleeding['jobs']
    validate = TypeAdapter(dict[str, object]).validate_python(jobs['validate'])
    publish = TypeAdapter(dict[str, object]).validate_python(jobs['publish'])
    assert validate['uses'] == './.github/workflows/pax-web.yml'
    assert publish['needs'] == 'validate'
    for workflow, job in (
        (bleeding, 'publish'),
        (_workflow(WORKFLOW.with_name('pax-web.yml')), 'web-ui'),
    ):
        steps = JOB_STEPS_ADAPTER.validate_python(workflow['jobs'][job])['steps']
        checkout = steps[0]
        assert str(checkout['uses']).startswith('actions/checkout@')
        options = TypeAdapter(dict[str, object]).validate_python(checkout['with'])
        assert options['ref'] == '${{ github.sha }}'
