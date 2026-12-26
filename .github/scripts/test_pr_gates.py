"""Tests for the compatibility and trusted review gate workflows."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import compliance_lock
import pr_gates
import publish_douwebot_review
import pytest
import review_gates
import yaml
from pr_gates import ChangedFile, GateError, GhCli, compatibility_waiver, run
from publish_douwebot_review import Finding, ReviewResult, publication
from publish_pr_review_checks import CheckResult, review_payload as pr_review_checks_payload
from pydantic import BaseModel, Field

WORKFLOW = Path(__file__).parent.parent / 'workflows' / 'pr-gates.yml'
REVIEW_WORKFLOW = WORKFLOW.with_name('pr-review-gates.yml')
# What the pending step publishes for the cleanup step to read.
GATE_LIST = json.dumps(
    [
        'Gate: clean douwebot approval',
        'Gate: .github changes by a maintainer',
        'Gate: compliance lock',
        'Gate: review findings dispositioned',
        'Gate: dependency cooldown exemption approved',
    ],
    separators=(',', ':'),
)
PATH = f'.github/api-compatibility-waivers/{"a" * 64}.json'
OTHER_PATH = f'.github/api-compatibility-waivers/{"b" * 64}.json'
ALLOWLIST = '.github/api-compatibility-allowlist.json'
WAIVER = {
    'against': 'v2.59.0',
    'reason': 'Deprecated in v2.40, removed on schedule.',
    'pull_request': 'https://github.com/pydantic/pydantic-ai/pull/1',
}


def _waiver(**changes: str) -> str:
    return json.dumps(WAIVER | changes)


def _legacy_allowlist(against: str) -> str:
    """An allowlist that still lists the waiver for `PATH` under `allowed_breakages`."""
    return json.dumps({'allowed_breakages': [WAIVER | {'against': against, 'fingerprint': 'a' * 64}]})


@dataclass
class FakeGitHub:
    files: list[ChangedFile]
    current_labels: set[str] = field(default_factory=set[str])
    # The text of each file at each ref; a file missing from a ref doesn't exist there.
    texts: dict[tuple[str, str], str] = field(default_factory=dict[tuple[str, str], str])

    def changed_files(self) -> list[ChangedFile]:
        return self.files

    def labels(self) -> set[str]:
        return set(self.current_labels)

    def merge_base(self, base: str, head: str) -> str:
        return 'merge-base'

    def file_text(self, path: str, ref: str) -> str | None:
        return self.texts.get((path, ref))


@pytest.mark.parametrize(
    ('file', 'texts', 'labels', 'fails'),
    [
        pytest.param(ChangedFile(filename=PATH), {(PATH, 'head'): _waiver()}, set[str](), True, id='added-unlabeled'),
        pytest.param(
            ChangedFile(filename=PATH),
            {(PATH, 'head'): _waiver()},
            {'compatibility impact'},
            False,
            id='added-labeled',
        ),
        pytest.param(ChangedFile(filename=PATH), {(PATH, 'merge-base'): _waiver()}, set[str](), False, id='removed'),
        pytest.param(
            ChangedFile(filename=PATH),
            {(PATH, 'head'): _waiver(reason='Reworded.'), (PATH, 'merge-base'): _waiver()},
            set[str](),
            False,
            id='reworded',
        ),
        # Waiving the same finding against a newer release is a new waiver.
        pytest.param(
            ChangedFile(filename=PATH),
            {(PATH, 'head'): _waiver(against='v2.60.0'), (PATH, 'merge-base'): _waiver()},
            set[str](),
            True,
            id='rebased',
        ),
        pytest.param(
            ChangedFile(filename=OTHER_PATH, previous_filename=PATH),
            {(OTHER_PATH, 'head'): _waiver(), (PATH, 'merge-base'): _waiver()},
            set[str](),
            True,
            id='renamed',
        ),
        pytest.param(
            ChangedFile(filename=PATH),
            {(PATH, 'head'): _waiver(), (ALLOWLIST, 'merge-base'): _legacy_allowlist('v2.59.0')},
            set[str](),
            False,
            id='moved-from-legacy-list',
        ),
        pytest.param(
            ChangedFile(filename=PATH),
            {(PATH, 'head'): _waiver(), (ALLOWLIST, 'merge-base'): _legacy_allowlist('v2.58.0')},
            set[str](),
            True,
            id='moved-from-legacy-list-against-a-newer-release',
        ),
        pytest.param(
            ChangedFile(filename=PATH),
            {(PATH, 'head'): '{}'},
            {'compatibility impact'},
            True,
            id='invalid',
        ),
        pytest.param(
            ChangedFile(filename='.github/api-compatibility-waivers/bad.json'),
            {('.github/api-compatibility-waivers/bad.json', 'head'): _waiver()},
            {'compatibility impact'},
            True,
            id='misnamed',
        ),
    ],
)
def test_compatibility_waiver(file: ChangedFile, texts: dict[tuple[str, str], str], labels: set[str], fails: bool):
    github = FakeGitHub(files=[file], current_labels=labels, texts=texts)

    assert bool(compatibility_waiver(github, base_sha='base', head_sha='head').failures) is fails


def test_untouched_waivers_pass_without_reading_them():
    github = FakeGitHub(files=[ChangedFile(filename='.github/api-compatibility-allowlist.json')])

    assert compatibility_waiver(github, base_sha='base', head_sha='head').failures == []


def test_run_reports_failures_as_annotations_and_a_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    summary = tmp_path / 'summary.md'
    github = FakeGitHub(files=[ChangedFile(filename=PATH)], texts={(PATH, 'head'): _waiver()})

    status = run(
        'compatibility-waiver', github, {'BASE_SHA': 'base', 'HEAD_SHA': 'head', 'GITHUB_STEP_SUMMARY': str(summary)}
    )

    assert status == 1
    assert capsys.readouterr().out.startswith('::error title=Compatibility waiver labeled::Adds 1 API compatibility')
    assert summary.read_text().startswith('## Compatibility waiver labeled: failed')


def test_run_fails_closed_when_github_cannot_answer(capsys: pytest.CaptureFixture[str]):
    class Unreachable(FakeGitHub):
        def changed_files(self) -> list[ChangedFile]:
            raise GateError('Retrieved only 3000 of 3001 changed files')

    assert run('compatibility-waiver', Unreachable(files=[]), {'BASE_SHA': 'base', 'HEAD_SHA': 'head'}) == 1
    assert 'Retrieved only 3000 of 3001' in capsys.readouterr().out


def test_gh_cli_parses_github_responses(monkeypatch: pytest.MonkeyPatch):
    responses: dict[str, str | None] = {
        'repos/o/r/pulls/7': '{"changed_files": 2}',
        'repos/o/r/pulls/7/files?per_page=100': '[[{"filename": "a"}], [{"filename": "b", "previous_filename": "c"}]]',
        'repos/o/r/compare/x...y': '{"merge_base_commit": {"sha": "m"}}',
        'repos/o/r/issues/7/labels?per_page=100': '[[{"name": "compatibility impact"}]]',
        f'repos/o/r/contents/{PATH}?ref=y': '{}',
        f'repos/o/r/contents/{PATH}?ref=m': None,
    }

    def fake_run(args: list[str], **_: bool) -> subprocess.CompletedProcess[str]:
        output = responses[args[-1]]
        if output is None:
            return subprocess.CompletedProcess(args, 1, '', 'gh: Not Found (HTTP 404)')
        return subprocess.CompletedProcess(args, 0, output, '')

    monkeypatch.setattr(pr_gates.subprocess, 'run', fake_run)
    github = GhCli('o/r', 7)

    assert github.changed_files() == [ChangedFile(filename='a'), ChangedFile(filename='b', previous_filename='c')]
    assert github.merge_base('x', 'y') == 'm'
    assert github.labels() == {'compatibility impact'}
    assert github.file_text(PATH, 'y') == '{}'
    assert github.file_text(PATH, 'm') is None

    responses['repos/o/r/pulls/7'] = '{"changed_files": 3}'
    with pytest.raises(GateError, match='Retrieved only 2 of 3'):
        github.changed_files()
    responses['repos/o/r/pulls/7'] = '{"changed_files": 1}'
    assert len(github.changed_files()) == 2


class _Trigger(BaseModel):
    types: list[str] = Field(default_factory=list[str])
    workflows: list[str] = Field(default_factory=list[str])
    paths: list[str] | None = None


class _Step(BaseModel):
    id: str = ''
    name: str = ''
    condition: str = Field(default='', alias='if')
    continue_on_error: str = Field(default='', alias='continue-on-error')
    run: str = ''
    uses: str = ''
    settings: dict[str, str] = Field(default_factory=dict[str, str], alias='with')
    env: dict[str, str] = Field(default_factory=dict[str, str])


class _Environment(BaseModel):
    name: str
    deployment: str = ''


class _Job(BaseModel):
    name: str = ''
    condition: str = Field(default='', alias='if')
    environment: str | _Environment = ''
    needs: str | list[str] = ''
    permissions: dict[str, str] = Field(default_factory=dict[str, str])
    steps: list[_Step]


class _Workflow(BaseModel):
    run_name: str | None = Field(default=None, alias='run-name')
    on: dict[str, _Trigger]
    jobs: dict[str, _Job]


def test_compatibility_workflow_has_no_privileged_triggers_or_duplicate_check_producers():
    # `BaseLoader` keeps the `on` key a string; the default loader reads it as `True`.
    workflow = _Workflow.model_validate(yaml.load(WORKFLOW.read_text(encoding='utf-8'), Loader=yaml.BaseLoader))

    assert set(workflow.on) == {'pull_request', 'merge_group'}
    assert workflow.on['pull_request'].paths is None
    assert {'opened', 'synchronize', 'reopened', 'labeled', 'unlabeled', 'edited'} <= set(
        workflow.on['pull_request'].types
    )
    assert workflow.jobs['compatibility-waiver'].condition == "github.event_name == 'pull_request'"
    assert set(workflow.jobs) == {'compatibility-waiver'}
    trusted = _Workflow.model_validate(yaml.load(REVIEW_WORKFLOW.read_text(), Loader=yaml.BaseLoader))
    names = [job.name for item in (workflow, trusted) for job in item.jobs.values()]
    assert len(names) == len(set(names))
    assert not set(names) & set(review_gates.REVIEW_CONTEXTS.values())


def test_review_workflow_uses_only_trusted_code_and_pinned_status_targets():
    workflow = _Workflow.model_validate(yaml.load(REVIEW_WORKFLOW.read_text(), Loader=yaml.BaseLoader))
    assert set(workflow.on) == {'workflow_run'}
    assert workflow.on['workflow_run'].workflows == ['PR Bots', 'PR Review Gates Events', 'PR Review Checks']
    assert workflow.jobs['review-target'].condition == (
        "github.event.workflow_run.event == 'merge_group' || "
        "(github.event.workflow_run.conclusion != 'cancelled' && "
        "(github.event.workflow_run.path != '.github/workflows/pr-review-checks.yml' || "
        "github.event.workflow_run.conclusion != 'skipped'))"
    )
    publisher = workflow.jobs['review-statuses']
    # `GITHUB_TOKEN` only reads; every status goes out with the app's token.
    assert publisher.permissions == {
        'contents': 'read',
        'actions': 'read',
        'issues': 'read',
        'pull-requests': 'read',
    }
    assert publisher.environment == _Environment(name='review-gates', deployment='false')
    token, pending, *rest = publisher.steps
    assert re.fullmatch(r'actions/create-github-app-token@[0-9a-f]{40}', token.uses)
    assert token.settings == {
        'client-id': '${{ vars.REVIEW_GATES_APP_CLIENT_ID }}',
        'private-key': '${{ secrets.REVIEW_GATES_APP_PRIVATE_KEY }}',
        'permission-statuses': 'write',
    }
    # Only the token step reads the app's key.
    assert REVIEW_WORKFLOW.read_text().count('secrets.') == 1
    status_token = f'${{{{ steps.{token.id}.outputs.token }}}}'
    assert pending.id == 'pending'
    assert pending.settings['github-token'] == status_token
    *setup, download, wait, again, evaluate, _cleanup = rest
    assert all(step.condition == "steps.pending.outputs.active == 'true'" for step in [*setup, evaluate])
    # Only a merge group has a verification to download.
    assert download.condition == "steps.pending.outputs.active == 'true' && needs.review-target.outputs.group != ''"
    # One retry, only after the download ran and failed on a verification that succeeded.
    retry = "steps.download.outcome == 'failure' && needs.merge-group-verify.result == 'success'"
    assert (wait.condition, again.condition) == (retry, retry)
    assert wait.run == 'sleep 30'
    assert (again.uses, again.settings, again.continue_on_error) == (
        download.uses,
        download.settings,
        download.continue_on_error,
    )
    assert evaluate.env['GATE_STATUS_TOKEN'] == status_token
    for step in (pending, evaluate):
        assert step.env['GH_TOKEN'] == '${{ github.token }}'
        assert step.env['EXPECTED_HEAD_SHA'] == '${{ needs.review-target.outputs.head }}'
        assert step.env['EXPECTED_HEAD_REPOSITORY_ID'] == '${{ needs.review-target.outputs.repository }}'
    assert all(context in pending.settings['script'] for context in review_gates.REVIEW_CONTEXTS.values())
    assert 'Log the merge queue' not in REVIEW_WORKFLOW.read_text()
    checkout = next(step for step in publisher.steps if step.uses.startswith('actions/checkout@'))
    assert checkout.settings['ref'] == '${{ github.event.repository.default_branch }}'
    for job in workflow.jobs.values():
        for step in job.steps:
            assert '${{' not in step.run


class _EnvironmentJob(BaseModel):
    environment: str | _Environment = ''


class _EnvironmentWorkflow(BaseModel):
    jobs: dict[str, _EnvironmentJob]


def test_the_merge_verification_job_has_no_environment_no_secret_and_only_read_permissions():
    workflow = _Workflow.model_validate(yaml.load(REVIEW_WORKFLOW.read_text(), Loader=yaml.BaseLoader))
    verify = workflow.jobs['merge-group-verify']
    assert verify.environment == ''
    assert verify.permissions == {'contents': 'read', 'pull-requests': 'read'}
    assert verify.condition == "needs.review-target.outputs.group != ''"
    assert verify.needs == 'review-target'
    for step in verify.steps:
        assert 'secrets.' not in step.model_dump_json() and 'status-token' not in step.model_dump_json()
        assert 'GATE_STATUS_TOKEN' not in step.model_dump()['env']
    checkout = next(step for step in verify.steps if step.uses.startswith('actions/checkout@'))
    assert checkout.settings['ref'] == '${{ github.event.repository.default_branch }}'
    assert checkout.settings['persist-credentials'] == 'false'
    publisher = workflow.jobs['review-statuses']
    assert publisher.needs == ['review-target', 'merge-group-verify']
    assert publisher.condition == "${{ !cancelled() && needs.review-target.result == 'success' }}"
    # The last step is the cleanup after a failed run; the evaluation comes just before it.
    evaluate = publisher.steps[-2].model_dump()['env']
    (produce, upload), (download, _, again) = verify.steps[-2:], publisher.steps[-5:-2]
    assert upload.uses.startswith('actions/upload-artifact@')
    assert upload.settings['path'] == produce.model_dump()['env']['MERGE_VERIFICATION']
    assert upload.settings['if-no-files-found'] == 'error'
    # This run's artifact only, by id: no `run-id` or token, `none` rather than every artifact, and a flat layout.
    assert download.uses.startswith('actions/download-artifact@')
    assert download.settings == {
        'artifact-ids': "${{ needs.merge-group-verify.outputs.artifact-id || 'none' }}",
        'path': '${{ runner.temp }}/merge-verification',
        'merge-multiple': 'true',
    }
    filename = upload.settings['path'].rsplit('/', 1)[1]
    assert evaluate['MERGE_VERIFICATION'] == f'{download.settings["path"]}/{filename}'
    assert evaluate['VERIFY_RESULT'] == '${{ needs.merge-group-verify.result }}'
    # The outcome of whichever download ran last.
    assert evaluate['DOWNLOAD_OUTCOME'] == (
        f"${{{{ steps.{download.id}.outcome == 'success' && 'success' || steps.{again.id}.outcome }}}}"
    )


def test_the_review_gates_environment_has_one_user():
    github_dir = REVIEW_WORKFLOW.parents[1]
    users: list[tuple[str, str]] = []
    for path in github_dir.glob('workflows/*.y*ml'):
        document = yaml.load(path.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
        for job_id, job in _EnvironmentWorkflow.model_validate(document).jobs.items():
            environment = job.environment if isinstance(job.environment, str) else job.environment.name
            # GitHub ignores case in environment names, and an expression can resolve to any name.
            if environment.lower() == 'review-gates' or '${{' in environment:
                users.append((path.name, job_id))
    assert users == [(REVIEW_WORKFLOW.name, 'review-statuses')]
    actions = list(github_dir.glob('actions/*/action.y*ml'))
    assert actions
    named = re.compile(r'environment:.*review-gates', re.IGNORECASE)
    assert not [path for path in actions if named.search(path.read_text(encoding='utf-8'))]


def test_review_observer_is_read_only_and_schema_matches_the_trusted_publisher():
    observer = _Workflow.model_validate(
        yaml.load(WORKFLOW.with_name('pr-review-gates-events.yml').read_text(), Loader=yaml.BaseLoader)
    )
    assert set(observer.on) == {
        'pull_request',
        'pull_request_review',
        'pull_request_review_comment',
    }
    assert observer.on['pull_request'].paths is None
    assert set(observer.on['pull_request'].types) == {
        'opened',
        'synchronize',
        'reopened',
        'labeled',
        'unlabeled',
        'edited',
    }
    assert observer.on['pull_request_review'].types == ['submitted', 'edited', 'dismissed']
    assert observer.on['pull_request_review_comment'].types == ['created', 'edited', 'deleted']
    for job in observer.jobs.values():
        assert not job.permissions
        assert all(not step.uses for step in job.steps)
    # A burst of events on one PR wakes the gates once: each wake-up waits before it completes, so the next
    # event's run cancels it, and the gates skip a cancelled wake-up.
    raw = yaml.load(WORKFLOW.with_name('pr-review-gates-events.yml').read_text(), Loader=yaml.BaseLoader)
    assert raw['concurrency'] == {
        'group': 'pr-review-gates-events-${{ github.event.pull_request.number }}',
        'cancel-in-progress': 'true',
    }
    assert observer.jobs['wake'].steps[0].run == 'sleep 15'
    bots = _Workflow.model_validate(yaml.load(WORKFLOW.with_name('bots.yml').read_text(), Loader=yaml.BaseLoader))
    assert bots.run_name is None
    reviewer = bots.jobs['review']
    assert set(reviewer.permissions.values()) == {'read'}
    args = shlex.split(
        next(
            step.settings['claude_args']
            for step in reviewer.steps
            if step.uses.startswith('anthropics/claude-code-action@')
        )
    )
    assert json.loads(args[args.index('--json-schema') + 1]) == ReviewResult.model_json_schema()
    # The reviewer may fetch only listed hosts: a bare `WebFetch` would let a page a PR links to steer the review.
    tools = args[args.index('--allowedTools') + 1].split(',')
    fetches = [tool for tool in tools if tool.startswith('WebFetch')]
    assert fetches
    assert [tool for tool in fetches if not re.fullmatch(r'WebFetch\(domain:[a-z0-9.-]+\)', tool)] == []


def test_review_failure_reports_distinguish_cancellation_from_failure():
    workflow = _Workflow.model_validate(yaml.load(WORKFLOW.with_name('bots.yml').read_text(), Loader=yaml.BaseLoader))
    steps = workflow.jobs['publish-review'].steps
    report = next(step.condition for step in steps if step.name == 'Report review failure')
    config_report = next(step.condition for step in steps if step.name == 'Report approval request failure')
    cleanup = next(step.condition for step in steps if step.name == 'Remove douwebot label')
    publisher = next(
        step for step in steps if step.name == 'Publish structured review from trusted default-branch code'
    )
    assert report == (
        "always() && (needs.review.result == 'failure' || needs.douwebot-opencode.result == 'failure' || "
        "steps.publish.outcome == 'failure') && "
        "github.event.action == 'labeled' && github.event.label.name == 'douwebot'"
    )
    assert config_report == (
        "always() && (needs.review.result == 'failure' || needs.douwebot-opencode.result == 'failure' || "
        "steps.publish.outcome == 'failure') && "
        "github.event.action == 'labeled' && github.event.label.name == 'douwebot:review-agent-config'"
    )
    assert cleanup == "always() && github.event.action == 'labeled' && github.event.label.name == 'douwebot'"
    assert publisher.id == 'publish'


@pytest.mark.skipif(shutil.which('node') is None, reason='Node.js is required to execute the workflow JavaScript')
def test_observer_cannot_choose_the_status_target():
    scenarios: list[tuple[str, str]] = [
        ('forged-title', 'active'),
        ('review-comment', 'active'),
        ('empty-event-prs', 'active'),
        ('pull-request', 'active'),
        ('producer', 'active'),
        ('checks-producer', 'active'),
        ('checks-group', 'active'),
        ('foreign-pr', 'error'),
        ('wrong-sha', 'error'),
        ('wrong-repository', 'error'),
        ('shared-head', 'active'),
        ('crowded-branch', 'error'),
        ('closed-association', 'error'),
        ('wrong-source', 'error'),
        ('wrong-path', 'error'),
        ('foreign-workflow-repository', 'error'),
        ('native', 'error'),
        ('observer-bot-event', 'error'),
        ('producer-review-event', 'error'),
        ('checks-producer-review-event', 'error'),
        ('checks-group-branch', 'error'),
        ('checks-group-base', 'error'),
        ('checks-group-head', 'error'),
        ('checks-group-path', 'error'),
        ('checks-group-repository', 'error'),
        ('api-error', 'error'),
        ('moved-while-queued', 'stale'),
        ('repository-changed', 'stale'),
        ('closed-while-queued', 'stale'),
    ]
    workflow = _Workflow.model_validate(yaml.load(REVIEW_WORKFLOW.read_text(), Loader=yaml.BaseLoader))
    resolve = workflow.jobs['review-target'].steps[0].settings['script']
    pending = next(step for step in workflow.jobs['review-statuses'].steps if step.id == 'pending').settings['script']
    # Execute the actual JavaScript host steps; Python cannot run these in-process.
    harness = (
        """
async function runScenario(data) {
const outputs = {};
const writes = [];
const calls = [];
const core = {setOutput: (name, value) => {outputs[name] = value;}};
core.notice = () => {};
const source = {number: 8, state: 'open', head: {sha: data.head, repo: {id: 888}}};
const serverRun = {
  name: 'PR Review Gates Events #7 @ ' + data.otherHead, event: 'pull_request_review',
  path: '.github/workflows/pr-review-gates-events.yml',
  repository: {full_name: 'pydantic/pydantic-ai'},
  head_sha: data.head, head_branch: 'attacker-branch',
  head_repository: {id: 888, owner: {login: 'attacker'}},
  pull_requests: data.scenario === 'empty-event-prs' ? [] : [{number: 8}]
};
const associations = [structuredClone(source)];
const live = structuredClone(source);
if (data.scenario === 'foreign-pr') {
  associations[0] = {number: 7, state: 'open', head: {sha: data.otherHead, repo: {id: 777}}};
}
if (data.scenario === 'wrong-sha') associations[0].head.sha = data.otherHead;
if (data.scenario === 'wrong-repository') {
  associations[0].head.repo.id = 777;
  serverRun.event = 'pull_request';
}
if (data.scenario === 'closed-association') associations[0].state = 'closed';
if (data.scenario === 'shared-head') associations.push({...structuredClone(source), number: 9});
if (data.scenario === 'moved-while-queued') live.head.sha = data.otherHead;
if (data.scenario === 'repository-changed') live.head.repo.id = 777;
if (data.scenario === 'closed-while-queued') live.state = 'closed';
if (data.scenario === 'wrong-source') serverRun.event = 'workflow_dispatch';
if (data.scenario === 'review-comment') serverRun.event = 'pull_request_review_comment';
if (data.scenario === 'pull-request') serverRun.event = 'pull_request';
if (data.scenario === 'wrong-path') serverRun.path = '.github/workflows/untrusted.yml';
if (data.scenario === 'foreign-workflow-repository') serverRun.repository.full_name = 'attacker/pydantic-ai';
if (data.scenario === 'observer-bot-event') serverRun.event = 'pull_request_target';
if (['producer', 'producer-review-event'].includes(data.scenario)) {
  serverRun.name = 'PR Bots'; serverRun.path = '.github/workflows/bots.yml';
  serverRun.event = 'pull_request';
}
if (data.scenario === 'producer-review-event') serverRun.event = 'pull_request_review';
if (['checks-producer', 'checks-producer-review-event'].includes(data.scenario)) {
  serverRun.name = 'PR Review Checks'; serverRun.path = '.github/workflows/pr-review-checks.yml';
  serverRun.event = data.scenario === 'checks-producer' ? 'pull_request' : 'pull_request_review';
}
if (data.scenario.startsWith('checks-group')) {
  serverRun.name = 'PR Review Checks'; serverRun.path = '.github/workflows/pr-review-checks.yml';
  serverRun.event = 'merge_group'; serverRun.pull_requests = [];
  serverRun.head_branch = 'gh-readonly-queue/main/pr-8-' + data.otherHead;
  serverRun.head_repository = {id: 1, owner: {login: 'pydantic'}};
}
if (data.scenario === 'checks-group-branch') serverRun.head_branch = 'feature';
if (data.scenario === 'checks-group-base') {
  serverRun.head_branch = 'gh-readonly-queue/v1/pr-8-' + data.otherHead;
}
if (data.scenario === 'checks-group-head') serverRun.head_sha = 'main';
if (data.scenario === 'checks-group-path') serverRun.path = '.github/workflows/bots.yml';
if (data.scenario === 'checks-group-repository') serverRun.repository.full_name = 'other/pydantic-ai';
// GitHub reports the base repository as a review run's head repository, even for a fork PR.
if (['pull_request_review', 'pull_request_review_comment'].includes(serverRun.event)) {
  serverRun.head_repository = {id: 1, owner: {login: 'pydantic'}};
}
const context = {
  eventName: 'workflow_run', serverUrl: 'https://github.com', runId: 1,
  repo: {owner: 'pydantic', repo: 'pydantic-ai'},
  payload: {workflow_run: {
    ...serverRun, id: 900, display_title: 'PR Review Gates Events #7 @ ' + data.otherHead,
    pull_requests: [{number: 7}], head_sha: data.otherHead,
    head_repository: {id: 777, owner: {login: 'victim'}}
  }, pull_request: source}
};
if (data.scenario === 'native') context.eventName = 'pull_request_target';
const github = {
  rest: {
    actions: {getWorkflowRun: async args => {calls.push(['run', args]); return {data: serverRun};}},
    pulls: {list: 'pull-list'},
    repos: {createCommitStatus: async value => {writes.push(value);}}
  },
  paginate: async (method, args) => {
    if (method !== 'pull-list') throw new Error('Unexpected API');
    calls.push(['associations', args]);
    if (data.scenario === 'api-error') throw new Error('GitHub unavailable');
    return associations;
  },
  graphql: async (query, variables) => {
    calls.push(['branch', variables]);
    if (data.scenario === 'api-error') throw new Error('GitHub unavailable');
    const nodes = associations.map(pull => ({
      number: pull.number, state: pull.state.toUpperCase(), headRefOid: pull.head.sha,
      headRepository: {databaseId: pull.head.repo.id}
    }));
    return {repository: {pullRequests: {pageInfo: {hasNextPage: data.scenario === 'crowded-branch'}, nodes}}};
  }
};
// `github-token` gives the pending step's `github` the status token; it reads the PR with `GH_TOKEN`.
const getOctokit = token => ({rest: {pulls: {get: async args => {calls.push(['live', token, args]); return {data: live};}}}});
async function resolve() {
"""
        + resolve
        + """
}
async function pending() {
  process.env.PR_NUMBER = String(outputs.number || '');
  process.env.EXPECTED_HEAD_SHA = outputs.head || '';
  process.env.EXPECTED_HEAD_REPOSITORY_ID = String(outputs.repository || '');
  process.env.MERGE_GROUP_SHA = outputs.group || '';
  process.env.GH_TOKEN = 'github-token';
"""
        + pending
        + """
}
try {
  await resolve();
  await pending();
  return {outputs, writes, calls, returncode: 0};
} catch(error) {
  return {outputs, writes, calls, returncode: 1, error: error.message};
}
}
const results = [];
for (const data of JSON.parse(process.argv[1])) results.push(await runScenario(data));
console.log(JSON.stringify(results));
"""
    )
    data: list[dict[str, str]] = [
        {'scenario': scenario, 'head': OLD_HEAD, 'otherHead': HEAD} for scenario, _ in scenarios
    ]
    result = subprocess.run(
        ['node', '--input-type=module', '-e', harness, json.dumps(data)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    outputs = json.loads(result.stdout)
    for (scenario, outcome), output in zip(scenarios, outputs, strict=True):
        if outcome == 'error':
            assert output['returncode'] == 1
            assert output['writes'] == []
            assert output['outputs'] == {}
            continue
        assert output['returncode'] == 0
        if scenario == 'checks-group':
            assert output['outputs'] == {'group': OLD_HEAD, 'head': OLD_HEAD, 'gates': GATE_LIST, 'active': 'true'}
            assert output['calls'] == [['run', {'owner': 'pydantic', 'repo': 'pydantic-ai', 'run_id': 900}]]
        else:
            expected: dict[str, str | int] = {'number': 8, 'head': OLD_HEAD, 'repository': 888}
            if outcome == 'active':
                expected |= {'gates': GATE_LIST, 'active': 'true'}
            assert output['outputs'] == expected
            # A review run cannot name a fork's owner, so it looks the branch up across repositories.
            lookup = (
                [
                    'associations',
                    {
                        'owner': 'pydantic',
                        'repo': 'pydantic-ai',
                        'state': 'open',
                        'head': 'attacker:attacker-branch',
                        'per_page': 100,
                    },
                ]
                if scenario in {'pull-request', 'producer', 'checks-producer'}
                else ['branch', {'owner': 'pydantic', 'name': 'pydantic-ai', 'branch': 'attacker-branch'}]
            )
            assert output['calls'][:2] == [['run', {'owner': 'pydantic', 'repo': 'pydantic-ai', 'run_id': 900}], lookup]
            assert output['calls'][-1] == [
                'live',
                'github-token',
                {'owner': 'pydantic', 'repo': 'pydantic-ai', 'pull_number': 8},
            ]
        if outcome == 'active':
            assert [(write['sha'], write['context'], write['state']) for write in output['writes']] == [
                (OLD_HEAD, context, 'pending') for context in review_gates.REVIEW_CONTEXTS.values()
            ]
        else:
            assert output['writes'] == []


HEAD = 'a' * 40
OLD_HEAD = 'b' * 40
BOT = review_gates.ReviewUser(id=1, login='github-actions[bot]', type='Bot')
MAINTAINER = review_gates.ReviewUser(id=3, login='maintainer', type='User')
CONTRIBUTOR = review_gates.ReviewUser(id=5, login='contributor', type='User')
STRANGER = review_gates.ReviewUser(id=7, login='stranger', type='User')
POSTED = datetime(2026, 12, 1, tzinfo=UTC)


def review(
    number: int = 10,
    user: review_gates.ReviewUser = BOT,
    state: str = 'APPROVED',
    head: str = HEAD,
    body: str | None = None,
) -> review_gates.Review:
    return review_gates.Review.model_validate(
        {
            'id': number,
            'user': user,
            'state': state,
            'commit_id': head,
            'submitted_at': datetime(2026, 10, 27, 0, 0, number, tzinfo=UTC),
            'body': body
            if body is not None
            else f'No blocking findings.\n\n<!-- douwebot:review run=20 head={head} -->',
        }
    )


@dataclass
class ReviewGitHub:
    size_label: review_gates.Size = 'size: M'
    labels: list[str] | None = None
    current_reviews: list[review_gates.Review] = field(default_factory=lambda: [review()])
    comments: list[review_gates.ReviewComment] = field(default_factory=list[review_gates.ReviewComment])
    resolved: set[int] = field(default_factory=set[int])
    verified: bool = True
    commits: set[str] = field(default_factory=set[str])
    issues: dict[int, datetime] = field(default_factory=dict[int, datetime])
    writers: set[str] = field(default_factory=lambda: {MAINTAINER.login})
    head: str = HEAD
    repository: int = 888
    closed: bool = False
    merged: bool = False
    author: tuple[str, str] = (CONTRIBUTOR.login, 'User')
    author_permission: str = 'read'
    files: list[ChangedFile] = field(
        default_factory=lambda: [ChangedFile(filename='pydantic_ai_slim/pydantic_ai/agent.py')]
    )
    # `None`: the author created the branch at the head.
    pushes: list[review_gates.Push] | None = None
    compared: dict[tuple[str, str], set[str] | None] = field(default_factory=dict[tuple[str, str], set[str] | None])
    # The paths that git sees renamed between two commits, by `(base, head)`; the path they had at `base`, by their path at `head`.
    # `None`: git cannot compare the commits.
    renamed: dict[tuple[str, str], dict[str, str] | None] = field(
        default_factory=dict[tuple[str, str], dict[str, str] | None]
    )
    trees: dict[str, dict[str, str]] = field(default_factory=dict[str, dict[str, str]])
    # The text of each file at each commit, by `(path, commit)`; a file missing from a commit doesn't exist there.
    texts: dict[tuple[str, str], str] = field(default_factory=dict[tuple[str, str], str])
    on_base: set[str] = field(default_factory=lambda: {OLD_HEAD})
    symlinks: set[tuple[str, str]] = field(default_factory=set[tuple[str, str]])
    statuses: list[tuple[str, review_gates.ReviewGate, review_gates.CommitStatus]] = field(
        default_factory=list[tuple[str, review_gates.ReviewGate, review_gates.CommitStatus]]
    )
    events: list[review_gates.IssueEvent] = field(default_factory=list[review_gates.IssueEvent])
    pushed: datetime | None = datetime(2026, 10, 26, tzinfo=UTC)
    """When the default activity log's only push, the one that created the branch at the head, happened."""
    permissions: dict[str, str] = field(default_factory=dict[str, str])
    """The permission of each user other than the author."""
    # The other open PRs at the head.
    shared: list[int] = field(default_factory=list[int])
    # `None`: the queue cannot be read.
    queue: review_gates.MergeQueue | None = None
    queued: dict[int, ReviewGitHub] = field(default_factory=dict[int, 'ReviewGitHub'])
    # The head merged onto the commit before the group's; `None`: the head's own tree. `merge_failure`: git fails.
    expected: dict[str, str] | None = None
    merge_failure: bool = False
    # The commits that `main` holds; `None`: the comparison cannot be read.
    ancestors: set[str] | None = field(default_factory=set[str])

    def pull_request(self) -> review_gates.ReviewPullRequest:
        return review_gates.ReviewPullRequest.model_validate(
            {
                'state': 'closed' if self.closed or self.merged else 'open',
                'merged': self.merged,
                'number': 7,
                'html_url': 'https://github.com/o/r/pull/7',
                'user': {'id': 5, 'login': self.author[0], 'type': self.author[1]},
                'head': {'sha': self.head, 'ref': 'feature', 'repo': {'id': self.repository, 'full_name': 'head/r'}},
                'base': {'sha': OLD_HEAD, 'ref': 'main', 'repo': {'id': 888, 'full_name': 'o/r'}},
                'changed_files': 1,
                'labels': [{'name': label} for label in self.labels if label]
                if self.labels is not None
                else [{'name': self.size_label}],
            }
        )

    def for_pull(self, number: int) -> ReviewGitHub:
        if number not in self.queued:
            raise GateError(f'#{number} cannot be read')
        return self.queued[number]

    def merge_queue(self, branch: str) -> review_gates.MergeQueue:
        assert branch == 'main'
        if self.queue is None:
            raise GateError('The merge queue cannot be read')
        return self.queue

    def expected_protected_files(
        self, pull: review_gates.ReviewPullRequest, before: str, merge_base: str
    ) -> dict[str, str]:
        if self.merge_failure:
            raise GateError('`git merge-tree` failed: conflict')
        return self.trees[pull.head.sha] if self.expected is None else self.expected

    def is_ancestor(self, commit: str, descendant: str) -> bool:
        if self.ancestors is None:
            raise GateError('The comparison cannot be read')
        return commit in self.ancestors

    def changed_files(self) -> list[ChangedFile]:
        return self.files.copy()

    def issue_events(self) -> list[review_gates.IssueEvent]:
        return self.events.copy()

    def pulls_sharing_head(self, pull: review_gates.ReviewPullRequest) -> list[int]:
        return self.shared.copy()

    def size(self, pull: review_gates.ReviewPullRequest) -> review_gates.Size:
        return self.size_label

    def reviews(self) -> list[review_gates.Review]:
        return self.current_reviews.copy()

    def review_comments(self) -> list[review_gates.ReviewComment]:
        return self.comments.copy()

    def resolved_comment_ids(self) -> set[int]:
        return self.resolved.copy()

    def verified_review_run(self, run_id: int, head: str) -> bool:
        assert (run_id, head) == (20, HEAD)
        return self.verified

    def own_commits(self, base: str, head: str, shas: set[str]) -> set[str]:
        return {sha for sha in shas if any(commit.startswith(sha) for commit in self.commits)}

    def merge_base(self, base: str, head: str) -> str:
        return head if head in self.on_base else base

    def is_symlink(self, path: str, ref: str) -> bool:
        return (path, ref) in self.symlinks

    def changed_between(self, base: str, head: str) -> set[str] | None:
        return self.compared.get((base, head))

    def renames_between(self, base: str, head: str) -> dict[str, str] | None:
        return self.renamed.get((base, head), {})

    def head_pushes(self, repo: str, ref: str) -> list[review_gates.Push]:
        assert (repo, ref) == ('head/r', 'feature')
        if self.pushes is None:
            if self.pushed is None:
                return []
            author = review_gates.ReviewUser(id=5, login=self.author[0], type=self.author[1])
            return [push(review_gates.NO_COMMIT, self.head, author, self.pushed)]
        return self.pushes.copy()

    def protected_files(self, sha: str) -> dict[str, str]:
        return self.trees[sha]

    def file_text(self, path: str, ref: str) -> str | None:
        return self.texts.get((path, ref))

    def issue_created_at(self, number: int) -> datetime | None:
        return self.issues.get(number)

    def permission(self, login: str) -> str:
        if login == self.author[0]:
            return self.author_permission
        if login in self.permissions:
            return self.permissions[login]
        return 'write' if login in self.writers else 'read'

    def status(
        self, head: str, gate: review_gates.ReviewGate, state: review_gates.CommitStatus, description: str, url: str
    ) -> None:
        self.statuses.append((head, gate, state))


def push(
    before: str, after: str, actor: review_gates.ReviewUser | None, at: datetime = datetime(2026, 10, 26, tzinfo=UTC)
) -> review_gates.Push:
    return review_gates.Push(before=before, after=after, actor=actor, timestamp=at)


def verdicts(github: ReviewGitHub) -> dict[review_gates.ReviewGate, pr_gates.Verdict]:
    snapshot = (
        github,
        github.pull_request(),
        github.reviews(),
        github.review_comments(),
        github.resolved_comment_ids(),
    )
    return {
        **review_gates.review_verdicts(*snapshot),
        'dispositions': review_gates.finding_dispositions(*snapshot),
        'cooldown': review_gates.cooldown_exemption(github, snapshot[1], snapshot[2]),
    }


@pytest.mark.parametrize('size', ['size: S', 'size: M', 'size: L', 'size: XL'])
def test_review_bar_by_size(size: review_gates.Size):
    github = ReviewGitHub(size_label=size, current_reviews=[])
    result = verdicts(github)
    assert bool(result['douwebot'].failures) is (size != 'size: S')
    assert set(result) == {'douwebot', 'github-dir', 'compliance', 'dispositions', 'cooldown'}
    github.current_reviews = [review()]
    assert all(not item.failures for item in verdicts(github).values())


def test_a_missing_size_label_names_the_activation_label():
    """PR Bots labels only a trusted PR, so an app PR waiting for `trusted:ci-run` has no size label."""
    failures = verdicts(ReviewGitHub(labels=[]))['douwebot'].failures
    assert failures == [
        'No size label (computed `size: M`): PR Bots labels a PR whose author has write access, or with `trusted:ci-run`.'
    ]


@pytest.mark.parametrize('size', ['size: M', 'size: XL'])
def test_a_fork_pr_without_a_size_label_is_recreated(size: review_gates.Size):
    """PR Bots never labels a fork PR, and `trusted:ci-run` cannot change that."""
    failures = verdicts(ReviewGitHub(size_label=size, labels=[], repository=999))['douwebot'].failures
    assert failures == [
        f'No size label (computed `{size}`): PR Bots skips fork PRs. A maintainer recreates the change as a same-repository PR.'
    ]
    assert len(failures[0]) <= 140


@pytest.mark.parametrize('labels', [[], ['size: S'], ['size: M', 'size: L']])
def test_size_must_match_exactly_one_recomputed_label(labels: list[str]):
    result = verdicts(ReviewGitHub(labels=labels))
    assert result['douwebot'].failures
    # The `.github/` gate applies at every size, so a size label cannot fail it.
    assert not result['github-dir'].failures
    assert not result['dispositions'].failures


@pytest.mark.parametrize(
    'candidate',
    [
        review(head=OLD_HEAD),
        review(body='No blocking findings.'),
        review(state='CHANGES_REQUESTED'),
        review(state='COMMENTED'),
        review(state='DISMISSED'),
        review(state='PENDING'),
        review(body=f'No blocking findings.\n\nOptional discussion\n\n<!-- douwebot:review run=20 head={HEAD} -->'),
        review(body=f'Reviewed at {HEAD}\n\nNo findings.'),
    ],
)
@pytest.mark.parametrize('size', ['size: M', 'size: L', 'size: XL'])
def test_unqualified_bot_reviews_do_not_pass(candidate: review_gates.Review, size: review_gates.Size):
    assert verdicts(ReviewGitHub(size_label=size, current_reviews=[candidate]))['douwebot'].failures


@pytest.mark.parametrize('size', ['size: M', 'size: L', 'size: XL'])
def test_run_marker_must_have_successful_trusted_workflow_provenance(size: review_gates.Size):
    assert verdicts(ReviewGitHub(size_label=size, verified=False))['douwebot'].failures


@pytest.mark.parametrize('latest_incomplete', [False, True])
def test_latest_douwebot_verdict_allows_a_retry_after_an_empty_incomplete_review(latest_incomplete: bool):
    result = ReviewResult(verdict='INCOMPLETE', comments=[], discussion='')
    body = json.loads(publication(result, HEAD, 20, engine=None))['body']
    incomplete = review(11 if latest_incomplete else 9, state='COMMENTED', body=body)
    assert (
        bool(verdicts(ReviewGitHub(current_reviews=[incomplete, review()]))['douwebot'].failures) is latest_incomplete
    )


@pytest.mark.parametrize('state', ['COMMENTED', 'CHANGES_REQUESTED'])
@pytest.mark.parametrize('location', ['inline', 'body'])
def test_findings_before_a_clean_retry_still_make_the_head_unclean(state: str, location: str):
    finding = Finding(path='a.py', line=3, side='RIGHT', body='Finding to address')
    result = ReviewResult(
        verdict='INCOMPLETE' if state == 'COMMENTED' else 'REQUEST_CHANGES',
        comments=[finding] if location == 'inline' else [],
        discussion='Finding to address' if location == 'body' else '',
    )
    parent = review(9, state=state, body=json.loads(publication(result, HEAD, 20, engine=None))['body'])
    comments = (
        [
            review_gates.ReviewComment(
                created_at=POSTED,
                id=30,
                pull_request_review_id=parent.id,
                user=BOT,
                original_commit_id=HEAD,
                body=finding.body,
            )
        ]
        if location == 'inline'
        else []
    )
    assert verdicts(ReviewGitHub(current_reviews=[parent, review()], comments=comments))['douwebot'].failures


@pytest.mark.parametrize(
    'body',
    [
        pytest.param(
            json.loads(
                publication(
                    ReviewResult(verdict='REQUEST_CHANGES', comments=[], discussion='Finding to address'),
                    HEAD,
                    20,
                    engine=None,
                )
            )['body'],
            id='findings',
        ),
        pytest.param(
            f'No blocking findings.\n\nOptional: mention this in the release notes\n\n<!-- douwebot:review run=20 head={HEAD} -->',
            id='approval-with-remark',
        ),
    ],
)
def test_a_dismissed_review_sets_its_body_findings_aside(body: str):
    """A maintainer's dismissal clears a review's body findings; a later clean approval then passes the head."""
    findings = review(9, state='APPROVED', body=body)
    assert verdicts(ReviewGitHub(current_reviews=[findings, review()]))['douwebot'].failures
    dismissed = findings.model_copy(update={'state': 'DISMISSED'})
    assert not verdicts(ReviewGitHub(current_reviews=[dismissed, review()]))['douwebot'].failures
    # A dismissed review is not an approval either, so the head still needs a clean one of its own.
    assert verdicts(ReviewGitHub(current_reviews=[dismissed]))['douwebot'].failures


@pytest.mark.parametrize(
    ('state', 'body', 'discussion', 'resolved', 'fails'),
    [
        pytest.param('APPROVED', 'Optional: consider this', '', True, False, id='resolved-optional'),
        pytest.param('APPROVED', 'Optional, consider this', '', True, False, id='resolved-optional-comma'),
        pytest.param('UNVERIFIED', 'Optional: consider this', '', True, True, id='unverified-approval'),
        pytest.param('APPROVED', 'Optional: consider this', '', False, True, id='unresolved-optional'),
        pytest.param('APPROVED', 'Fix this', '', True, True, id='resolved-blocking'),
        pytest.param('APPROVED', 'Note: Optional: consider this', '', True, True, id='prefix-not-leading'),
        pytest.param('APPROVED', 'Optional: consider this', 'Discussion', True, True, id='body-discussion'),
        pytest.param('CHANGES_REQUESTED', 'Optional: consider this', '', True, True, id='changes-requested-parent'),
        # A dismissed approval is no longer an approval, so its resolved optional finding blocks again.
        pytest.param('DISMISSED', 'Optional: consider this', '', True, True, id='dismissed-approval'),
    ],
)
def test_only_resolved_optional_findings_on_an_approval_stay_clean(
    state: str, body: str, discussion: str, resolved: bool, fails: bool
):
    class OnlyRun20(ReviewGitHub):
        def verified_review_run(self, run_id: int, head: str) -> bool:
            return run_id == 20

    verdict = 'REQUEST_CHANGES' if state == 'CHANGES_REQUESTED' else 'APPROVE'
    finding = Finding(path='a.py', line=3, side='RIGHT', body=body)
    result = ReviewResult(verdict=verdict, comments=[finding], discussion=discussion)
    # An unverified review carries a marker for a run that is not a successful PR Bots publication.
    run = 21 if state == 'UNVERIFIED' else 20
    payload = json.loads(publication(result, HEAD, run, engine='claude'))
    parent = review(9, state='APPROVED' if state == 'UNVERIFIED' else state, body=payload['body'])
    comment = review_gates.ReviewComment(
        created_at=POSTED,
        id=30,
        pull_request_review_id=parent.id,
        user=BOT,
        original_commit_id=HEAD,
        body=payload['comments'][0]['body'],
    )
    # Other parents are followed by a clean verified approval, so only their finding can fail the head.
    reviews = [parent] if state == 'APPROVED' else [parent, review()]
    github = OnlyRun20(current_reviews=reviews, comments=[comment], resolved={30} if resolved else set[int]())
    assert bool(verdicts(github)['douwebot'].failures) is fails


def test_failed_douwebot_publication_cannot_hide_a_finding_behind_another_receipt():
    class FailedRun(ReviewGitHub):
        def verified_review_run(self, run_id: int, head: str) -> bool:
            return run_id == 20

    parent = review(9, body=f'No blocking findings.\n\n<!-- douwebot:review run=21 head={HEAD} -->')
    comment = review_gates.ReviewComment(
        created_at=POSTED,
        id=30,
        pull_request_review_id=9,
        user=BOT,
        original_commit_id=HEAD,
        body='Quote: <!-- gh-aw-workflow-call-id: pydantic/pydantic-ai/pydantic-ai-pr-review -->',
    )
    assert verdicts(FailedRun(current_reviews=[parent, review()], comments=[comment]))['douwebot'].failures


@pytest.mark.parametrize('current', [False, True])
def test_relocated_comment_uses_its_parent_review_head(current: bool):
    # GitHub forwards commit_id for the review and its non-outdated comments, as on #12375.
    # Only the parent's marker still says this comment was posted on the older head.
    parent = review(9, head=HEAD if current else OLD_HEAD).model_copy(update={'commit_id': HEAD})
    comment = review_gates.ReviewComment.model_validate(
        {
            'id': 30,
            'pull_request_review_id': parent.id,
            'user': BOT,
            'body': 'Optional: finding',
            'commit_id': HEAD,
            'original_commit_id': OLD_HEAD,
            'created_at': POSTED,
        }
    )
    github = ReviewGitHub(current_reviews=[parent, review()], comments=[comment])
    assert bool(verdicts(github)['douwebot'].failures) is current


@pytest.mark.parametrize('current', [False, True])
def test_relocated_comment_under_an_unmarked_review_uses_its_original_head(current: bool):
    parent = review(9, body='Unidentified review')
    comment = review_gates.ReviewComment(
        created_at=POSTED,
        id=30,
        pull_request_review_id=parent.id,
        user=BOT,
        original_commit_id=HEAD if current else OLD_HEAD,
        body='finding',
    )
    github = ReviewGitHub(current_reviews=[parent, review()], comments=[comment])
    assert bool(verdicts(github)['douwebot'].failures) is current


@pytest.mark.parametrize('workflow', ['pydantic-ai-pr-review', 'pydantic-ai-ui-security-review'])
def test_other_review_receipt_does_not_count_as_douwebot_finding(workflow: str):
    parent = review(8, body=f'Reviewed at head\n<!-- gh-aw-workflow-call-id: pydantic/pydantic-ai/{workflow} -->')
    comment = review_gates.ReviewComment(
        created_at=POSTED, id=30, pull_request_review_id=8, user=BOT, original_commit_id=HEAD, body='CI finding'
    )
    github = ReviewGitHub(current_reviews=[parent, review()], comments=[comment])
    assert not verdicts(github)['douwebot'].failures
    github.current_reviews = [review(8, body='Unidentified review'), review()]
    assert verdicts(github)['douwebot'].failures
    github.current_reviews = [review()]
    assert verdicts(github)['douwebot'].failures
    github.comments[0] = comment.model_copy(update={'original_commit_id': OLD_HEAD})
    assert not verdicts(github)['douwebot'].failures


def test_pr_review_checks_receipt_does_not_count_as_douwebot_finding():
    result = CheckResult(
        check='general',
        files=['a.py'],
        outcome='COMPLETE',
        findings=[],
        dropped={},
        coverage='Reviewed a.py.',
        steps=1,
        tokens=1,
        seconds=1,
    )
    parent = review(8, body=json.loads(pr_review_checks_payload([result], HEAD, 30, inline=True, lines={}))['body'])
    comment = review_gates.ReviewComment(
        created_at=POSTED, id=30, pull_request_review_id=8, user=BOT, original_commit_id=HEAD, body='Security finding'
    )
    github = ReviewGitHub(current_reviews=[parent, review()], comments=[comment])
    assert not verdicts(github)['douwebot'].failures
    github.current_reviews = [review(8, body='Unidentified review'), review()]
    assert verdicts(github)['douwebot'].failures


ENV = {
    'HEAD_SHA': HEAD,
    'EXPECTED_HEAD_SHA': HEAD,
    'EXPECTED_HEAD_REPOSITORY_ID': '888',
    'GITHUB_SERVER_URL': 'https://github.com',
    'GITHUB_REPOSITORY': 'o/r',
    'GITHUB_RUN_ID': '100',
    'REVIEW_ENGINE': 'claude',
}


def test_reevaluation_replaces_a_failure_with_success_on_the_live_head():
    github = ReviewGitHub(current_reviews=[])
    assert review_gates.reconcile_reviews(github, ENV) == 0
    assert github.statuses == [
        (HEAD, 'douwebot', 'failure'),
        (HEAD, 'github-dir', 'success'),
        (HEAD, 'compliance', 'success'),
        (HEAD, 'dispositions', 'success'),
        (HEAD, 'cooldown', 'success'),
    ]
    github.current_reviews = [review()]
    assert review_gates.reconcile_reviews(github, ENV) == 0
    assert github.statuses[5:] == [
        (HEAD, 'douwebot', 'success'),
        (HEAD, 'github-dir', 'success'),
        (HEAD, 'compliance', 'success'),
        (HEAD, 'dispositions', 'success'),
        (HEAD, 'cooldown', 'success'),
    ]


def test_a_failed_disposition_lookup_leaves_the_douwebot_status_its_own():
    class IssuesDown(ReviewGitHub):
        def issue_created_at(self, number: int) -> datetime | None:
            raise GateError('Server Error (HTTP 502)')

    github = IssuesDown(comments=[finding(), reply('Tracked in #12')])
    assert review_gates.reconcile_reviews(github, ENV) == 1
    assert github.statuses == [
        (HEAD, 'douwebot', 'success'),
        (HEAD, 'github-dir', 'success'),
        (HEAD, 'compliance', 'success'),
        (HEAD, 'dispositions', 'failure'),
        (HEAD, 'cooldown', 'success'),
    ]


@pytest.mark.parametrize(
    'error',
    [GateError('API unavailable'), review_gates.ValidationError('ReviewComment', []), OSError('Cannot read metadata')],
)
def test_errors_and_changing_snapshots_fail_closed(error: Exception):
    class Unreachable(ReviewGitHub):
        def review_comments(self) -> list[review_gates.ReviewComment]:
            raise error

    github = Unreachable()
    assert review_gates.reconcile_reviews(github, ENV) == 1
    assert github.statuses == [
        (HEAD, 'douwebot', 'failure'),
        (HEAD, 'github-dir', 'failure'),
        (HEAD, 'compliance', 'failure'),
        (HEAD, 'dispositions', 'failure'),
        (HEAD, 'cooldown', 'failure'),
    ]

    class Moving(ReviewGitHub):
        def pull_request(self) -> review_gates.ReviewPullRequest:
            self.labels = ['size: M', 'chore'] if self.labels is None else None
            return super().pull_request()

    moving = Moving(current_reviews=[])
    assert review_gates.reconcile_reviews(moving, ENV) == 1
    assert moving.statuses == [
        (HEAD, 'douwebot', 'failure'),
        (HEAD, 'github-dir', 'failure'),
        (HEAD, 'compliance', 'failure'),
        (HEAD, 'dispositions', 'failure'),
        (HEAD, 'cooldown', 'failure'),
    ]


def test_review_status_publication_errors_propagate():
    class Unwritable(ReviewGitHub):
        def status(
            self, head: str, gate: review_gates.ReviewGate, state: review_gates.CommitStatus, description: str, url: str
        ) -> None:
            raise GateError('Cannot publish status')

    with pytest.raises(GateError, match='Cannot publish status'):
        review_gates.reconcile_reviews(Unwritable(current_reviews=[]), ENV)


@pytest.mark.parametrize('change', ['head', 'repository', 'closed'])
def test_reevaluation_does_not_follow_an_observer_to_a_different_head(change: str):
    class Superseded(ReviewGitHub):
        def review_comments(self) -> list[review_gates.ReviewComment]:
            if change == 'head':
                self.head = OLD_HEAD
            elif change == 'repository':
                self.repository = 777
            else:
                self.closed = True
            return super().review_comments()

    github = Superseded()
    assert review_gates.reconcile_reviews(github, ENV) == 0
    assert github.statuses == []


def test_no_snapshot_cannot_write_to_an_unverified_environment_head():
    class NoSnapshot(ReviewGitHub):
        def pull_request(self) -> review_gates.ReviewPullRequest:
            raise GateError('PR does not exist or cannot be read')

    github = NoSnapshot()
    assert review_gates.reconcile_reviews(github, {**ENV, 'HEAD_SHA': OLD_HEAD}) == 1
    assert github.statuses == []


SCRIPT = '.github/scripts/pr_gates.py'
BRANCHED = 'c' * 40
APP = review_gates.ReviewUser(id=9, login='helper[bot]', type='Bot')
NO_COMMIT = review_gates.NO_COMMIT
GROUP = '1' * 40
AHEAD_GROUP = '2' * 40


def queue_entry(group: str, base: str, number: int) -> review_gates.QueueEntry:
    return review_gates.QueueEntry.model_validate(
        {'headCommit': {'oid': group}, 'baseCommit': {'oid': base}, 'pullRequest': {'number': number}}
    )


def queued_pull(
    *,
    author: tuple[str, str] = (MAINTAINER.login, 'User'),
    author_permission: str = 'write',
    pushes: list[review_gates.Push] | None = None,
    trees: dict[str, dict[str, str]] | None = None,
    files: list[str] | None = None,
    closed: bool = False,
    merged: bool = False,
    expected: dict[str, str] | None = None,
    merge_failure: bool = False,
    comments: list[review_gates.ReviewComment] | None = None,
    current_reviews: list[review_gates.Review] | None = None,
) -> ReviewGitHub:
    return ReviewGitHub(
        author=author,
        author_permission=author_permission,
        files=[ChangedFile(filename=name) for name in files or [SCRIPT]],
        pushes=pushes,
        trees={OLD_HEAD: {}, AHEAD_GROUP: {}, GROUP: {}, HEAD: {}} | (trees or {}),
        closed=closed,
        merged=merged,
        expected=expected,
        merge_failure=merge_failure,
        comments=comments or [],
        current_reviews=[review()] if current_reviews is None else current_reviews,
    )


def merge_group_statuses(github: ReviewGitHub) -> dict[review_gates.ReviewGate, review_gates.CommitStatus]:
    assert {head for head, _, _ in github.statuses} == {GROUP}
    return {gate: state for _, gate, state in github.statuses}


def test_merge_group_judges_the_github_dir_gate_for_the_pull_request_it_carries():
    github = ReviewGitHub(
        queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, OLD_HEAD, 7)]),
        queued={7: queued_pull()},
    )
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github) == {
        'douwebot': 'success',
        'compliance': 'success',
        'dispositions': 'success',
        'github-dir': 'success',
        'cooldown': 'success',
    }


def merge_group_with(carried: ReviewGitHub) -> ReviewGitHub:
    return ReviewGitHub(
        queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, OLD_HEAD, 7)]),
        queued={7: carried},
    )


@pytest.mark.parametrize(
    'carried',
    [
        queued_pull(author=(CONTRIBUTOR.login, 'User'), author_permission='read'),
        queued_pull(
            pushes=[push(BRANCHED, HEAD, APP), push(NO_COMMIT, BRANCHED, MAINTAINER)],
            trees={BRANCHED: {SCRIPT: 'v1'}, HEAD: {SCRIPT: 'v2'}, OLD_HEAD: {}, GROUP: {}},
        ),
        queued_pull(closed=True),
    ],
    ids=['author', 'pusher', 'closed'],
)
def test_merge_group_fails_the_github_dir_gate_for_a_carried_pull_request_that_fails(carried: ReviewGitHub):
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github) == {
        'douwebot': 'success',
        'compliance': 'success',
        'dispositions': 'success',
        'github-dir': 'failure',
        'cooldown': 'success',
    }


@pytest.mark.parametrize('failing', [7, 8])
def test_merge_group_judges_every_pull_request_in_the_chain(failing: int):
    failed = queued_pull(author=(CONTRIBUTOR.login, 'User'), author_permission='read')
    github = ReviewGitHub(
        queue=review_gates.MergeQueue(
            base_head=OLD_HEAD, entries=[queue_entry(GROUP, AHEAD_GROUP, 7), queue_entry(AHEAD_GROUP, OLD_HEAD, 8)]
        ),
        queued={7: failed if failing == 7 else queued_pull(), 8: failed if failing == 8 else queued_pull()},
    )
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['github-dir'] == 'failure'


def test_merge_group_counts_a_carried_pull_request_that_merged_as_judged(tmp_path: Path):
    github = ReviewGitHub(
        queue=review_gates.MergeQueue(
            base_head=OLD_HEAD, entries=[queue_entry(GROUP, AHEAD_GROUP, 7), queue_entry(AHEAD_GROUP, OLD_HEAD, 8)]
        ),
        queued={7: queued_pull(), 8: queued_pull(merged=True)},
        ancestors={AHEAD_GROUP},
    )
    summary = tmp_path / 'summary.md'
    env = {**ENV, 'MERGE_GROUP_SHA': GROUP, 'GITHUB_STEP_SUMMARY': str(summary)}
    assert review_gates.reconcile_reviews(github, env) == 0
    assert merge_group_statuses(github)['github-dir'] == 'success'
    assert '#8: already merged.' in summary.read_text()


@pytest.mark.parametrize('base_head', [GROUP, AHEAD_GROUP], ids=['is-base-head', 'ancestor-of-base-head'])
def test_merge_group_that_main_already_holds_reports_success_without_evaluation(base_head: str):
    descriptions: list[str] = []

    class Recorded(ReviewGitHub):
        def status(
            self,
            head: str,
            gate: review_gates.ReviewGate,
            state: review_gates.CommitStatus,
            description: str,
            url: str,
        ) -> None:
            super().status(head, gate, state, description, url)
            descriptions.append(description)

    github = Recorded(queue=review_gates.MergeQueue(base_head=base_head, entries=[]), ancestors={GROUP})
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert github.statuses == [
        (GROUP, 'douwebot', 'success'),
        (GROUP, 'github-dir', 'success'),
        (GROUP, 'compliance', 'success'),
        (GROUP, 'dispositions', 'success'),
        (GROUP, 'cooldown', 'success'),
    ]
    assert descriptions == ['Already in `main`; merge-group evaluation skipped.'] * 5


def test_merge_group_fails_closed_when_the_comparison_cannot_be_read():
    github = ReviewGitHub(queue=review_gates.MergeQueue(base_head=AHEAD_GROUP, entries=[]), ancestors=None)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 1
    # Nothing was read, so no judged gate reports a pass.
    assert merge_group_statuses(github) == {
        'douwebot': 'failure',
        'compliance': 'failure',
        'dispositions': 'failure',
        'github-dir': 'failure',
        'cooldown': 'failure',
    }


def test_merge_group_still_judges_a_group_the_queue_lists_when_main_would_contain_it():
    github = ReviewGitHub(
        queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, OLD_HEAD, 7)]),
        queued={7: queued_pull(author=(CONTRIBUTOR.login, 'User'), author_permission='read')},
        ancestors={GROUP},
    )
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['github-dir'] == 'failure'


MOVED = '.github/workflows/moved.yml'


@pytest.mark.parametrize(
    ('files', 'trees', 'state', 'expected'),
    [
        (['scripts/moved.yml'], {OLD_HEAD: {}, GROUP: {MOVED: '100644 1'}}, 'failure', None),
        (['scripts/moved.yml'], {OLD_HEAD: {MOVED: '100644 1'}, GROUP: {}}, 'failure', None),
        (['scripts/moved.yml'], {OLD_HEAD: {MOVED: '100644 1'}, GROUP: {MOVED: '100755 1'}}, 'failure', None),
        (
            [MOVED],
            {OLD_HEAD: {}, GROUP: {MOVED: '100644 1'}, HEAD: {MOVED: '100644 1'}},
            'success',
            None,
        ),
        (['scripts/moved.yml'], {OLD_HEAD: {MOVED: '100644 1'}, GROUP: {MOVED: '100644 1'}}, 'success', None),
        (
            [MOVED],
            {OLD_HEAD: {}, GROUP: {MOVED: '100644 1'}, HEAD: {MOVED: '100644 2'}},
            'failure',
            {MOVED: '100644 2'},
        ),
        (
            [MOVED],
            {OLD_HEAD: {MOVED: '100644 0'}, GROUP: {MOVED: '100644 3'}, HEAD: {MOVED: '100644 2'}},
            'success',
            {MOVED: '100644 3'},
        ),
        (
            [MOVED],
            {OLD_HEAD: {MOVED: '100644 0'}, GROUP: {MOVED: '100644 3'}, HEAD: {MOVED: '100644 1'}},
            'success',
            {MOVED: '100644 3'},
        ),
    ],
    ids=[
        'carried-in',
        'carried-out',
        'carried-mode',
        'own-diff',
        'unchanged',
        'stale-revision',
        'chained-edits-in-other-hunks',
        'main-changed-since-merge-base',
    ],
)
def test_merge_group_fails_a_protected_change_the_pull_request_does_not_make(
    files: list[str], trees: dict[str, dict[str, str]], state: str, expected: dict[str, str] | None
):
    github = ReviewGitHub(
        queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, OLD_HEAD, 7)]),
        queued={7: queued_pull(files=files, trees=trees, expected=expected)},
    )
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['github-dir'] == state


def test_merge_group_reads_the_changed_files_of_a_carried_pull_request_once():
    class Counting(ReviewGitHub):
        reads = 0

        def changed_files(self) -> list[ChangedFile]:
            self.reads += 1
            return super().changed_files()

    carried = Counting(
        author=(MAINTAINER.login, 'User'),
        author_permission='write',
        files=[ChangedFile(filename=SCRIPT)],
        trees={OLD_HEAD: {}, GROUP: {}, HEAD: {}},
    )
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['github-dir'] == 'success'
    assert carried.reads == 1


def test_a_failed_disposition_lookup_in_a_merge_group_fails_only_the_dispositions_gate(
    monkeypatch: pytest.MonkeyPatch,
):
    def issues_down(number: int) -> datetime | None:
        raise GateError('Server Error (HTTP 502)')

    carried = queued_pull(comments=[finding(), reply('Tracked in #12')])
    monkeypatch.setattr(carried, 'issue_created_at', issues_down)
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 1
    assert merge_group_statuses(github) == {
        'douwebot': 'success',
        'compliance': 'success',
        'dispositions': 'failure',
        'github-dir': 'success',
        'cooldown': 'success',
    }


def test_a_review_landing_while_the_merge_group_reads_is_judged_before_the_group_passes(
    monkeypatch: pytest.MonkeyPatch,
):
    carried = queued_pull()
    reads = 0

    def reviews() -> list[review_gates.Review]:
        nonlocal reads
        reads += 1
        # A blocking douwebot review arrives right after the first read.
        return [review()] if reads == 1 else [review(), review(11, state='CHANGES_REQUESTED')]

    monkeypatch.setattr(carried, 'reviews', reviews)
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github) == {
        'douwebot': 'failure',
        'compliance': 'success',
        'dispositions': 'success',
        'github-dir': 'success',
        'cooldown': 'success',
    }


def test_a_merge_group_whose_pull_request_keeps_changing_fails_closed(monkeypatch: pytest.MonkeyPatch):
    carried = queued_pull()
    reads = 0

    def reviews() -> list[review_gates.Review]:
        nonlocal reads
        reads += 1
        return [review(reads)]

    monkeypatch.setattr(carried, 'reviews', reviews)
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 1
    assert merge_group_statuses(github) == {
        'douwebot': 'failure',
        'compliance': 'failure',
        'dispositions': 'failure',
        'github-dir': 'failure',
        'cooldown': 'failure',
    }


def carried_statuses(carried: ReviewGitHub) -> dict[review_gates.ReviewGate, review_gates.CommitStatus]:
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    return merge_group_statuses(github)


def test_merge_group_fails_the_dispositions_gate_for_a_carried_pull_request_with_an_unanswered_finding():
    statuses = carried_statuses(queued_pull(comments=[finding()]))
    assert statuses == {
        'douwebot': 'success',
        'compliance': 'success',
        'dispositions': 'failure',
        'github-dir': 'success',
        'cooldown': 'success',
    }


def test_merge_group_fails_the_douwebot_gate_for_a_carried_pull_request_without_a_clean_approval():
    statuses = carried_statuses(queued_pull(current_reviews=[]))
    assert statuses == {
        'douwebot': 'failure',
        'compliance': 'success',
        'dispositions': 'success',
        'github-dir': 'success',
        'cooldown': 'success',
    }


def test_merge_group_passes_the_review_gates_for_a_clean_carried_pull_request():
    statuses = carried_statuses(
        queued_pull(comments=[finding(), reply('Declined: covered by the type checker.', MAINTAINER)])
    )
    assert statuses == {
        'douwebot': 'success',
        'compliance': 'success',
        'dispositions': 'success',
        'github-dir': 'success',
        'cooldown': 'success',
    }


@pytest.mark.parametrize(
    ('ancestors', 'returned', 'state'),
    [(None, 1, 'failure'), (set[str](), 0, 'failure')],
    ids=['unreadable-comparison', 'not-in-main'],
)
def test_merge_group_fails_a_merged_pull_request_whose_group_commit_is_not_in_main(
    ancestors: set[str] | None, returned: int, state: str
):
    github = ReviewGitHub(
        queue=review_gates.MergeQueue(
            base_head=OLD_HEAD, entries=[queue_entry(GROUP, AHEAD_GROUP, 7), queue_entry(AHEAD_GROUP, OLD_HEAD, 8)]
        ),
        queued={7: queued_pull(), 8: queued_pull(merged=True)},
        ancestors=ancestors,
    )
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == returned
    assert merge_group_statuses(github)['github-dir'] == state


def test_merge_group_passes_a_path_the_pull_request_renamed_away():
    renamed = ReviewGitHub(
        author=(MAINTAINER.login, 'User'),
        author_permission='write',
        files=[ChangedFile(filename='scripts/moved.yml', previous_filename=MOVED)],
        trees={OLD_HEAD: {MOVED: '100644 1'}, GROUP: {}, HEAD: {}},
    )
    github = ReviewGitHub(
        queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, OLD_HEAD, 7)]),
        queued={7: renamed},
    )
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['github-dir'] == 'success'


def test_the_report_prints_inside_a_command_stopping_wrapper(capsys: pytest.CaptureFixture[str]):
    github = ReviewGitHub()
    hostile = review_gates.Verdict(failures=['::warning::forged', '##[warning]forged'])
    review_gates.publish_verdicts(github, GROUP, {'github-dir': hostile}, ENV, 'url')
    review_gates.publish_verdicts(github, GROUP, {'github-dir': hostile}, ENV, 'url')
    lines = capsys.readouterr().out.splitlines()
    starts = [line for line in lines if line.startswith('::stop-commands::')]
    tokens = [line.removeprefix('::stop-commands::') for line in starts]
    assert len(tokens) == 2 and tokens[0] != tokens[1] and all(re.fullmatch(r'[0-9a-f]{32}', t) for t in tokens)
    wrapped: list[str] = []
    for token in tokens:
        wrapped += lines[lines.index(f'::stop-commands::{token}') : lines.index(f'::{token}::')]
    forged = [line for line in lines if line in {'::warning::forged', '##[warning]forged'}]
    assert forged and all(line in wrapped for line in forged)
    assert len([line for line in wrapped if line in forged]) == len(forged)


@pytest.mark.parametrize(
    ('previous', 'group_blob', 'state'),
    [
        ('scripts/task.py', '100644 9', 'failure'),
        ('scripts/task.py', '100644 1', 'success'),
        (None, '100644 1', 'success'),
        (None, '100644 9', 'failure'),
    ],
    ids=['rename-carrying-an-earlier-change', 'plain-rename', 'added-file', 'add-that-git-pairs-as-a-rename'],
)
def test_merge_group_holds_a_path_the_merge_base_lacks_to_the_pull_request_head(
    previous: str | None, group_blob: str, state: str
):
    # The merge reproduces the group commit, so only the head itself shows a carried change.
    trees = {OLD_HEAD: {}, GROUP: {MOVED: group_blob}, HEAD: {MOVED: '100644 1'}}
    carried = ReviewGitHub(
        author=(MAINTAINER.login, 'User'),
        author_permission='write',
        files=[ChangedFile(filename=MOVED, previous_filename=previous)],
        trees=trees,
        expected={MOVED: group_blob},
    )
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['github-dir'] == state


def test_merge_group_fails_closed_when_the_merge_cannot_be_computed():
    github = ReviewGitHub(
        queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, OLD_HEAD, 7)]),
        queued={7: queued_pull(files=[MOVED], merge_failure=True)},
    )
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 1
    assert merge_group_statuses(github)['github-dir'] == 'failure'


def _git(directory: Path, *args: str) -> str:
    environment = {
        **os.environ,
        'GIT_AUTHOR_NAME': 'a',
        'GIT_AUTHOR_EMAIL': 'a@example.com',
        'GIT_COMMITTER_NAME': 'a',
        'GIT_COMMITTER_EMAIL': 'a@example.com',
        'GIT_CONFIG_GLOBAL': os.devnull,
    }
    result = subprocess.run(['git', *args], cwd=directory, env=environment, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _commit_lines(directory: Path, lines: list[str], message: str) -> str:
    (directory / '.github').mkdir(exist_ok=True)
    (directory / '.github' / 'f.yml').write_text('\n'.join(lines) + '\n')
    _git(directory, 'add', '-A')
    _git(directory, 'commit', '-q', '-m', message)
    return _git(directory, 'rev-parse', 'HEAD')


@pytest.mark.parametrize('edit', ['other-hunk', 'same-hunk'])
def test_merging_the_head_onto_the_commit_before_the_group_uses_git(
    tmp_path: Path, edit: str, monkeypatch: pytest.MonkeyPatch
):
    remote = tmp_path / 'remote'
    remote.mkdir()
    _git(remote, 'init', '-q', '-b', 'main')
    _git(remote, 'config', 'uploadpack.allowAnySHA1InWant', 'true')
    # With the filter honoured, the fetch brings no blob, so `merge-tree` has to fetch them itself.
    _git(remote, 'config', 'uploadpack.allowFilter', 'true')
    lines = [f'line {number}' for number in range(20)]
    merge_base = _commit_lines(remote, lines, 'base')
    # The commit before the group edits the first line; the pull request's head branches from the merge base.
    before = _commit_lines(remote, ['changed ahead', *lines[1:]], 'ahead')
    _git(remote, 'checkout', '-q', '-b', 'topic', merge_base)
    head_lines = ['changed in head', *lines[1:]] if edit == 'same-hunk' else [*lines[:-1], 'changed in head']
    head = _commit_lines(remote, head_lines, 'head')
    _git(remote, 'update-ref', 'refs/pull/7/head', head)
    if edit == 'same-hunk':
        with pytest.raises(GateError, match='merge-tree'):
            review_gates.merge_protected_files(str(remote), 7, head, before, merge_base)
        return
    local_objects: list[str] = []
    real_run = subprocess.run

    def recording_run(
        command: list[str], *, cwd: str, env: dict[str, str], capture_output: bool, text: bool, check: bool
    ) -> subprocess.CompletedProcess[str]:
        if 'merge-tree' in command:
            listing = ['git', 'cat-file', '--batch-all-objects', '--batch-check']
            local_objects.extend(real_run(listing, cwd=cwd, env=env, capture_output=True, text=True).stdout.split())
        return real_run(command, cwd=cwd, env=env, capture_output=capture_output, text=text, check=check)

    monkeypatch.setattr(review_gates.subprocess, 'run', recording_run)
    merged = [*'changed ahead'.splitlines(), *lines[1:-1], 'changed in head']
    (remote / '.github' / 'f.yml').write_text('\n'.join(merged) + '\n')
    blob = _git(remote, 'hash-object', '.github/f.yml')
    assert review_gates.merge_protected_files(str(remote), 7, head, before, merge_base) == {
        '.github/f.yml': f'100644 {blob}'
    }
    assert 'commit' in local_objects and 'blob' not in local_objects
    with pytest.raises(GateError, match='head moved'):
        review_gates.merge_protected_files(str(remote), 7, before, before, merge_base)


def test_git_gets_no_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in ('GH_TOKEN', 'GITHUB_TOKEN', 'GATE_STATUS_TOKEN', 'GITHUB_OUTPUT', 'GITHUB_ENV', 'GITHUB_PATH'):
        monkeypatch.setenv(name, 'placeholder')
    environments: list[dict[str, str]] = []
    real_run = subprocess.run

    def recording_run(
        command: list[str], *, cwd: str, env: dict[str, str], capture_output: bool, text: bool, check: bool
    ) -> subprocess.CompletedProcess[str]:
        environments.append(env)
        return real_run(command, cwd=cwd, env=env, capture_output=capture_output, text=text, check=check)

    monkeypatch.setattr(review_gates.subprocess, 'run', recording_run)
    with pytest.raises(GateError):
        review_gates.merge_protected_files(str(tmp_path / 'missing'), 7, HEAD, OLD_HEAD, 'b' * 40)
    assert environments
    for environment in environments:
        assert not {'GH_TOKEN', 'GITHUB_TOKEN', 'GATE_STATUS_TOKEN'} & environment.keys()
        assert environment['GIT_TERMINAL_PROMPT'] == '0'
        assert not [name for name in environment if name.startswith('GITHUB_')]
        assert set(environment) <= {'PATH', 'HOME', 'GIT_CONFIG_NOSYSTEM', 'GIT_CONFIG_GLOBAL', 'GIT_TERMINAL_PROMPT'}


def test_merging_fails_closed_when_the_objects_cannot_be_fetched(tmp_path: Path):
    with pytest.raises(GateError, match='git fetch'):
        review_gates.merge_protected_files(str(tmp_path / 'missing'), 7, HEAD, OLD_HEAD, 'b' * 40)


def verified_merge(**fields: str | dict[str, str]) -> review_gates.VerifiedMerge:
    return review_gates.VerifiedMerge.model_validate(
        {'base': OLD_HEAD, 'head_sha': HEAD, 'merge_base': AHEAD_GROUP, 'files': {MOVED: '100644 1'}} | fields
    )


@pytest.mark.parametrize(
    ('verified', 'problem'),
    [
        (None, 'did not succeed'),
        ({}, 'has no merge'),
        ({7: verified_merge(error='conflict')}, 'could not merge'),
        ({7: verified_merge(base=GROUP)}, 'changed since'),
        ({7: verified_merge(head_sha=GROUP)}, 'changed since'),
        ({7: verified_merge(merge_base=GROUP)}, 'changed since'),
    ],
    ids=['verification-failed', 'missing-entry', 'merge-error', 'other-base', 'other-head', 'other-merge-base'],
)
def test_the_publisher_uses_the_verification_only_for_the_revisions_it_reads(
    verified: dict[int, review_gates.VerifiedMerge] | None, problem: str
):
    github = review_gates.ReviewGhCli('o/r', 7, 'status-token', verified)
    pull = ReviewGitHub().pull_request()
    with pytest.raises(GateError, match=problem):
        github.expected_protected_files(pull, OLD_HEAD, AHEAD_GROUP)


def test_the_publisher_returns_the_verified_merge_when_every_revision_matches():
    github = review_gates.ReviewGhCli('o/r', 7, 'status-token', {7: verified_merge()})
    pull = ReviewGitHub().pull_request()
    assert github.expected_protected_files(pull, OLD_HEAD, AHEAD_GROUP) == {MOVED: '100644 1'}
    assert github.for_pull(7).expected_protected_files(pull, OLD_HEAD, AHEAD_GROUP) == {MOVED: '100644 1'}


def test_the_verification_merges_each_open_unmerged_carried_pull_request_that_changes_a_protected_path():
    calls: list[tuple[int, str, str, str]] = []

    def merge(number: int, head: str, before: str, merge_base: str) -> dict[str, str]:
        calls.append((number, head, before, merge_base))
        if number == 8:
            raise GateError('conflict')
        return {MOVED: '100644 1'}

    github = ReviewGitHub(
        queue=review_gates.MergeQueue(
            base_head=OLD_HEAD,
            entries=[
                queue_entry(GROUP, AHEAD_GROUP, 7),
                queue_entry(AHEAD_GROUP, BRANCHED, 8),
                queue_entry(BRANCHED, PUSHED, 9),
                queue_entry(PUSHED, OLD_HEAD, 10),
            ],
        ),
        queued={
            7: queued_pull(),
            8: queued_pull(),
            9: queued_pull(merged=True),
            10: queued_pull(files=['docs/unrelated.md']),
        },
    )
    verified = review_gates.verify_merge_group(github, GROUP, merge)
    assert sorted(verified) == [7, 8]
    assert verified[7].files == {MOVED: '100644 1'} and not verified[7].error
    assert verified[8].error == 'conflict' and not verified[8].files
    assert [call[0] for call in calls] == [7, 8]


def test_the_verification_is_empty_for_a_group_the_queue_does_not_list():
    github = ReviewGitHub(queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[]))
    assert review_gates.verify_merge_group(github, GROUP, lambda number, head, before, base: {}) == {}


@pytest.mark.parametrize(
    ('files', 'state', 'merges'),
    [(['docs/unrelated.md'], 'success', 0), ([SCRIPT], 'failure', 1)],
    ids=['no-protected-change', 'protected-change'],
)
def test_a_missing_verification_fails_only_a_group_that_needs_a_merge(files: list[str], state: str, merges: int):
    calls: list[int] = []

    class Unverified(ReviewGitHub):
        def expected_protected_files(
            self, pull: review_gates.ReviewPullRequest, before: str, merge_base: str
        ) -> dict[str, str]:
            calls.append(pull.number)
            return review_gates.ReviewGhCli('o/r', 7, 'status-token', None).expected_protected_files(
                pull, before, merge_base
            )

    carried = Unverified(
        author=(MAINTAINER.login, 'User'),
        author_permission='write',
        files=[ChangedFile(filename=name) for name in files],
        trees={OLD_HEAD: {}, GROUP: {}, HEAD: {}},
    )
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == (1 if merges else 0)
    assert merge_group_statuses(github)['github-dir'] == state
    assert len(calls) == merges


def test_a_verification_that_leaves_out_a_pull_request_that_needs_a_merge_fails_closed():
    class Selected(ReviewGitHub):
        def expected_protected_files(
            self, pull: review_gates.ReviewPullRequest, before: str, merge_base: str
        ) -> dict[str, str]:
            return review_gates.ReviewGhCli('o/r', 7, 'status-token', {}).expected_protected_files(
                pull, before, merge_base
            )

    carried = Selected(
        author=(MAINTAINER.login, 'User'),
        author_permission='write',
        files=[ChangedFile(filename=SCRIPT)],
        trees={OLD_HEAD: {}, GROUP: {}, HEAD: {}},
    )
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 1
    assert merge_group_statuses(github)['github-dir'] == 'failure'


def test_a_carried_pull_request_with_no_protected_change_makes_no_merge_call():
    class Counting(ReviewGitHub):
        merges = 0

        def expected_protected_files(
            self, pull: review_gates.ReviewPullRequest, before: str, merge_base: str
        ) -> dict[str, str]:
            self.merges += 1
            return {}

    carried = Counting(
        author=(MAINTAINER.login, 'User'),
        author_permission='write',
        files=[ChangedFile(filename='docs/unrelated.md')],
        trees={OLD_HEAD: {}, GROUP: {}, HEAD: {}},
    )
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['github-dir'] == 'success'
    assert carried.merges == 0


def test_a_transient_status_failure_is_retried_until_the_post_succeeds(monkeypatch: pytest.MonkeyPatch):
    sleeps: list[float] = []
    monkeypatch.setattr(review_gates, '_sleep', sleeps.append)
    errors = ['`gh api x` failed: unexpected end of JSON input', '`gh api x` failed: HTTP 502: Bad Gateway']
    calls: list[str] = []

    def api(*args: str, input: str | None = None, token: str | None = None) -> str:
        calls.append(args[-1])
        if len(calls) <= len(errors):
            raise GateError(errors[len(calls) - 1])
        return ''

    github = review_gates.ReviewGhCli('o/r', 7, 'status-token')
    monkeypatch.setattr(github, '_api', api)
    github.status(HEAD, 'douwebot', 'success', 'ok', 'https://example.com')
    assert len(calls) == 3
    assert sleeps == [2.0, 5.0]


@pytest.mark.parametrize(
    ('error', 'attempts'),
    [
        ('`gh api x` failed: unexpected end of JSON input', 3),
        ('`gh api x` failed: HTTP 503: Service Unavailable', 3),
        ('`gh api x` failed: Post "https://api.github.com/x": unexpected EOF', 3),
        ('`gh api x` failed: Post "https://api.github.com/x": net/http: Client.Timeout exceeded', 3),
        ('`gh api x` failed: HTTP 403: rate limit exceeded', 1),
        ('`gh api x` failed: HTTP 422: Validation Failed', 1),
    ],
)
def test_a_status_failure_is_raised_after_the_retries_it_deserves(
    monkeypatch: pytest.MonkeyPatch, error: str, attempts: int
):
    sleeps: list[float] = []
    monkeypatch.setattr(review_gates, '_sleep', sleeps.append)
    calls: list[int] = []

    def api(*args: str, input: str | None = None, token: str | None = None) -> str:
        calls.append(1)
        raise GateError(error)

    github = review_gates.ReviewGhCli('o/r', 7, 'status-token')
    monkeypatch.setattr(github, '_api', api)
    with pytest.raises(GateError, match=re.escape(error)):
        github.status(HEAD, 'douwebot', 'success', 'ok', 'https://example.com')
    assert len(calls) == attempts
    assert len(sleeps) == attempts - 1


@pytest.mark.skipif(shutil.which('node') is None, reason='Node.js is required to execute the workflow JavaScript')
def test_the_cleanup_marks_only_this_runs_still_pending_gates_as_error():
    workflow = _Workflow.model_validate(yaml.load(REVIEW_WORKFLOW.read_text(), Loader=yaml.BaseLoader))
    script = workflow.jobs['review-statuses'].steps[-1].settings['script']
    ours, theirs = (f'https://github.com/pydantic/pydantic-ai/actions/runs/{run}' for run in (1, 2))
    # Newest first, over two pages, as `listCommitStatusesForRef` returns them.
    pages = [
        [
            {'context': 'Gate: clean douwebot approval', 'state': 'pending', 'target_url': ours},
            {'context': 'Gate: .github changes by a maintainer', 'state': 'success', 'target_url': ours},
            {'context': 'Gate: review findings dispositioned', 'state': 'pending', 'target_url': theirs},
        ],
        [
            {'context': 'Gate: .github changes by a maintainer', 'state': 'pending', 'target_url': ours},
            {'context': 'Gate: review findings dispositioned', 'state': 'pending', 'target_url': ours},
            {'context': 'check', 'state': 'pending', 'target_url': ours},
        ],
    ]
    harness = (
        """
const [pages, gateList] = JSON.parse(process.argv[1]);
process.env.HEAD_SHA = 'head-sha';
process.env.GATES = JSON.stringify(gateList);
const context = {serverUrl: 'https://github.com', runId: 1, repo: {owner: 'pydantic', repo: 'pydantic-ai'}};
const writes = [];
const github = {
  rest: {repos: {listCommitStatusesForRef: 'list', createCommitStatus: async value => {writes.push(value);}}},
  paginate: {iterator: async function* (method, args) {
    if (method !== 'list' || args.ref !== 'head-sha') throw new Error('Unexpected API');
    for (const data of pages) yield {data};
  }}
};
"""
        + script
        + """
console.log(JSON.stringify(writes));
"""
    )
    gates = json.loads(GATE_LIST)
    result = subprocess.run(
        ['node', '--input-type=module', '-e', harness, json.dumps([pages, gates])], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    # Only the gate whose newest status is still this run's `pending`: not a final verdict, not another run's.
    assert json.loads(result.stdout) == [
        {
            'owner': 'pydantic',
            'repo': 'pydantic-ai',
            'sha': 'head-sha',
            'context': 'Gate: clean douwebot approval',
            'state': 'error',
            'description': 'The gate run failed before its verdict; re-run PR Review Gates.',
            'target_url': ours,
        }
    ]


def test_the_publisher_marks_the_gates_it_left_pending_as_error_when_the_job_fails():
    workflow = _Workflow.model_validate(yaml.load(REVIEW_WORKFLOW.read_text(), Loader=yaml.BaseLoader))
    steps = workflow.jobs['review-statuses'].steps
    pending = next(step for step in steps if step.id == 'pending')
    cleanup = steps[-1]
    assert "core.setOutput('head', head);" in pending.settings['script']
    assert "core.setOutput('gates', JSON.stringify(gates));" in pending.settings['script']
    # A POST that fails partway through must still leave `active` set, or the cleanup never runs.
    assert pending.settings['script'].index("core.setOutput('active'") < pending.settings['script'].index(
        'createCommitStatus'
    )
    assert cleanup.condition == "(failure() || cancelled()) && steps.pending.outputs.active == 'true'"
    assert cleanup.uses == pending.uses
    assert (
        cleanup.settings['github-token']
        == pending.settings['github-token']
        == '${{ steps.status-token.outputs.token }}'
    )
    assert cleanup.env == {
        'HEAD_SHA': '${{ steps.pending.outputs.head }}',
        'GATES': '${{ steps.pending.outputs.gates }}',
    }
    script = cleanup.settings['script']
    assert '${{' not in script
    assert "state: 'error'" in script
    assert "status.state !== 'pending' || status.target_url !== url" in script
    # The pending step's list is the only one, so the cleanup can't miss a gate it marks pending.
    assert 'JSON.parse(process.env.GATES)' in script
    assert not re.findall(r"'Gate: [^']+'", script)


def stub_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, merged_files: dict[str, str]) -> ReviewGitHub:
    """Point `main()` at a queue of one pull request whose own diff changes a protected path."""
    real = review_gates.ReviewGhCli
    verifications: list[dict[int, review_gates.VerifiedMerge] | None] = []

    class Carried(ReviewGitHub):
        def expected_protected_files(
            self, pull: review_gates.ReviewPullRequest, before: str, merge_base: str
        ) -> dict[str, str]:
            return real('o/r', 7, 'status-token', verifications[-1]).expected_protected_files(pull, before, merge_base)

    carried = Carried(
        author=(MAINTAINER.login, 'User'),
        author_permission='write',
        files=[ChangedFile(filename=SCRIPT)],
        trees={OLD_HEAD: {SCRIPT: '100644 0'}, GROUP: {SCRIPT: '100644 1'}, HEAD: {SCRIPT: '100644 1'}},
    )
    github = merge_group_with(carried)

    def build(
        repo: str, number: int, status_token: str, verified: dict[int, review_gates.VerifiedMerge] | None = None
    ) -> ReviewGitHub:
        verifications.append(verified)
        return github

    def merge(remote: str, number: int, head: str, before: str, merge_base: str) -> dict[str, str]:
        return merged_files

    monkeypatch.setattr(review_gates, 'ReviewGhCli', build)
    monkeypatch.setattr(review_gates, 'merge_protected_files', merge)
    for name, value in {**ENV, 'MERGE_GROUP_SHA': GROUP, 'GATE_STATUS_TOKEN': 'placeholder'}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('MERGE_VERIFICATION', str(tmp_path / 'merge-verification.json'))
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    return github


def run_verify_job(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(sys, 'argv', ['review_gates.py', 'verify'])
    return review_gates.main()


def run_publisher_job(monkeypatch: pytest.MonkeyPatch, result: str, download: str = 'success') -> int:
    monkeypatch.setattr(sys, 'argv', ['review_gates.py'])
    monkeypatch.setenv('VERIFY_RESULT', result)
    monkeypatch.setenv('DOWNLOAD_OUTCOME', download)
    return review_gates.main()


@pytest.mark.parametrize('files', [1, 2000], ids=['small', 'over-the-env-limit'])
def test_the_verify_job_file_feeds_the_publisher(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, files: int):
    merged = {SCRIPT: '100644 1'} | {f'.github/{index:0100}': '100644 1' for index in range(files - 1)}
    github = stub_main(monkeypatch, tmp_path, merged)
    assert run_verify_job(monkeypatch) == 0
    # Linux caps one environment string at 128 KB.
    assert ((tmp_path / 'merge-verification.json').stat().st_size > 128 * 1024) == (files > 1)
    assert run_publisher_job(monkeypatch, 'success') == 0
    assert merge_group_statuses(github)['github-dir'] == 'success'


@pytest.mark.parametrize(
    ('content', 'result'),
    [
        ('kept', 'failure'),
        ('kept', 'skipped'),
        (None, 'success'),
        ('directory', 'success'),
        (b'not json', 'success'),
        (b'\xff', 'success'),
    ],
    ids=['failed-job', 'skipped-job', 'missing-file', 'unreadable-file', 'invalid-json', 'invalid-utf8'],
)
def test_the_publisher_fails_closed_on_a_verification_it_cannot_use(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: str | bytes | None, result: str
):
    github = stub_main(monkeypatch, tmp_path, {SCRIPT: '100644 1'})
    assert run_verify_job(monkeypatch) == 0
    path = tmp_path / 'merge-verification.json'
    if content != 'kept':
        path.unlink()
        if content == 'directory':
            path.mkdir()
        elif isinstance(content, bytes):
            path.write_bytes(content)
    assert run_publisher_job(monkeypatch, result) == 1
    assert merge_group_statuses(github)['github-dir'] == 'failure'


@pytest.mark.parametrize(
    ('first', 'again', 'expected'),
    [
        ('success', 'skipped', 'success'),
        ('failure', 'success', 'success'),
        ('failure', 'failure', 'failure'),
        ('failure', 'skipped', 'failure'),
    ],
    ids=['first-download', 'retry-succeeds', 'retry-fails', 'no-retry'],
)
def test_the_publisher_reads_the_file_only_after_a_successful_download(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    first: str,
    again: str,
    expected: review_gates.CommitStatus,
):
    workflow = _Workflow.model_validate(yaml.load(REVIEW_WORKFLOW.read_text(), Loader=yaml.BaseLoader))
    expression = workflow.jobs['review-statuses'].steps[-2].env['DOWNLOAD_OUTCOME']
    # Actions' `&&` and `||` return an operand, as Python's `and` and `or` do.
    for source, value in {
        'steps.download.outcome': repr(first),
        'steps.download-again.outcome': repr(again),
        '&&': 'and',
        '||': 'or',
    }.items():
        expression = expression.replace(source, value)
    outcome = str(eval(expression.removeprefix('${{ ').removesuffix(' }}')))

    github = stub_main(monkeypatch, tmp_path, {SCRIPT: '100644 1'})
    assert run_verify_job(monkeypatch) == 0
    # The file is there in every case: a failed download can leave one behind.
    assert run_publisher_job(monkeypatch, 'success', download=outcome) == (expected == 'failure')
    assert merge_group_statuses(github)['github-dir'] == expected


def test_the_publisher_reads_no_verification_outside_a_merge_group(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    stub_main(monkeypatch, tmp_path, {})
    monkeypatch.delenv('MERGE_GROUP_SHA')
    monkeypatch.delenv('MERGE_VERIFICATION')

    def reconcile(github: ReviewGitHub, env: object) -> int:
        return 0

    monkeypatch.setattr(review_gates, 'reconcile_reviews', reconcile)
    assert run_publisher_job(monkeypatch, 'skipped') == 0


def test_merge_group_ignores_an_entry_the_queue_has_not_built():
    unbuilt = review_gates.QueueEntry.model_validate({'headCommit': None, 'baseCommit': None, 'pullRequest': None})
    github = ReviewGitHub(
        queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, OLD_HEAD, 7), unbuilt]),
        queued={7: queued_pull()},
    )
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['github-dir'] == 'success'


@pytest.mark.parametrize(
    'github',
    [
        ReviewGitHub(queue=None),
        ReviewGitHub(queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[])),
        ReviewGitHub(
            queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(AHEAD_GROUP, OLD_HEAD, 8)])
        ),
        ReviewGitHub(queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, AHEAD_GROUP, 7)])),
        ReviewGitHub(queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, GROUP, 7)])),
        ReviewGitHub(
            queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, OLD_HEAD, 7)]), queued={}
        ),
        ReviewGitHub(
            queue=review_gates.MergeQueue(
                base_head=OLD_HEAD,
                entries=[
                    review_gates.QueueEntry.model_validate(
                        {'headCommit': {'oid': GROUP}, 'baseCommit': None, 'pullRequest': None}
                    )
                ],
            )
        ),
        ReviewGitHub(
            queue=review_gates.MergeQueue(base_head=BRANCHED, entries=[queue_entry(GROUP, OLD_HEAD, 7)]),
            queued={7: queued_pull()},
        ),
    ],
    ids=[
        'unreadable',
        'empty',
        'no-entry-for-group',
        'broken-chain',
        'loop',
        'unreadable-pull',
        'half-built-entry',
        'stale-base',
    ],
)
def test_merge_group_fails_closed(github: ReviewGitHub):
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 1
    assert merge_group_statuses(github) == {
        'douwebot': 'failure',
        'compliance': 'failure',
        'dispositions': 'failure',
        'github-dir': 'failure',
        'cooldown': 'failure',
    }


def test_gh_cli_reads_the_merge_queue_in_one_query():
    calls: list[tuple[str, ...]] = []
    responses = {
        'one page': {
            'data': {
                'repository': {
                    'ref': {'target': {'oid': OLD_HEAD}},
                    'mergeQueue': {
                        'entries': {
                            'pageInfo': {'hasNextPage': False},
                            'nodes': [queue_entry(GROUP, OLD_HEAD, 7).model_dump()],
                        }
                    },
                }
            }
        }
    }
    responses['more'] = json.loads(json.dumps(responses['one page']))
    responses['more']['data']['repository']['mergeQueue']['entries']['pageInfo']['hasNextPage'] = True

    class Queue(review_gates.ReviewGhCli):
        response = 'one page'

        def _api(self, *args: str, input: str | None = None, token: str | None = None) -> str:
            calls.append(args)
            return json.dumps(responses[self.response])

    github = Queue('o/r', 7, 'status-token')
    assert github.merge_queue('main') == review_gates.MergeQueue(
        base_head=OLD_HEAD, entries=[queue_entry(GROUP, OLD_HEAD, 7)]
    )
    assert calls[0][-1] == 'graphql'
    assert 'ref=refs/heads/main' in calls[0]
    github.response = 'more'
    with pytest.raises(GateError, match='more entries'):
        github.merge_queue('main')
    assert github.for_pull(9)._number == 9  # pyright: ignore[reportPrivateUsage]

    class Compare(review_gates.ReviewGhCli):
        answer = 'ahead'

        def _api(self, *args: str, input: str | None = None, token: str | None = None) -> str:
            assert args == (f'repos/o/r/compare/{GROUP}...{OLD_HEAD}',)
            return json.dumps({'status': self.answer})

    compare = Compare('o/r', 7, 'status-token')
    for status, contained in [('identical', True), ('ahead', True), ('behind', False), ('diverged', False)]:
        compare.answer = status
        assert compare.is_ancestor(GROUP, OLD_HEAD) is contained


@pytest.mark.parametrize('opened', ['before', 'during'])
def test_every_gate_fails_on_a_head_that_several_open_prs_share(opened: str):
    class Shared(ReviewGitHub):
        def review_comments(self) -> list[review_gates.ReviewComment]:
            self.shared = [9, 11]
            return super().review_comments()

    github = ReviewGitHub(shared=[9, 11]) if opened == 'before' else Shared()
    assert review_gates.reconcile_reviews(github, ENV) == 0
    assert github.statuses == [
        (HEAD, 'douwebot', 'failure'),
        (HEAD, 'github-dir', 'failure'),
        (HEAD, 'compliance', 'failure'),
        (HEAD, 'dispositions', 'failure'),
        (HEAD, 'cooldown', 'failure'),
    ]


def test_the_shared_head_status_keeps_its_next_step_with_many_pull_requests():
    descriptions: list[str] = []

    class Recorded(ReviewGitHub):
        def status(
            self,
            head: str,
            gate: review_gates.ReviewGate,
            state: review_gates.CommitStatus,
            description: str,
            url: str,
        ) -> None:
            descriptions.append(description)

    assert review_gates.reconcile_reviews(Recorded(shared=list(range(16000, 16040))), ENV) == 0
    next_step = (
        'Several open PRs share this head commit. Close all but one and rerun PR Review Gates, or push a new commit.'
    )
    assert len(descriptions) == len(review_gates.REVIEW_CONTEXTS)
    assert all(len(description) == 140 and description.startswith(next_step) for description in descriptions)


def test_gh_cli_reads_with_the_github_token_and_writes_statuses_with_the_status_token(
    monkeypatch: pytest.MonkeyPatch,
):
    pull = ReviewGitHub().pull_request()
    heads = {7: HEAD, 9: HEAD, 11: HEAD, 12: OLD_HEAD, 13: HEAD}
    # #11 closed at the head; #13 moved off it after the ref listing.
    pulls = {
        'repos/o/r/pulls/7': pull.model_dump_json(),
        'repos/o/r/pulls/9': json.dumps({'state': 'open', 'head': {'sha': HEAD}}),
        'repos/o/r/pulls/11': json.dumps({'state': 'closed', 'head': {'sha': HEAD}}),
        'repos/o/r/pulls/13': json.dumps({'state': 'open', 'head': {'sha': OLD_HEAD}}),
        f'repos/o/r/statuses/{HEAD}': '{}',
    }
    calls: list[tuple[str, str | None]] = []

    def fake_run(
        args: list[str], *, env: dict[str, str] | None = None, **_: object
    ) -> subprocess.CompletedProcess[str]:
        calls.append((args[-1], None if env is None else env['GH_TOKEN']))
        if args[:2] == ['git', 'ls-remote']:
            refs = ''.join(f'{sha}\trefs/pull/{number}/head\n' for number, sha in heads.items())
            return subprocess.CompletedProcess(args, 0, refs, '')
        return subprocess.CompletedProcess(args, 0, pulls[args[-1]], '')

    monkeypatch.setattr(pr_gates.subprocess, 'run', fake_run)
    github = review_gates.ReviewGhCli('o/r', 7, 'status-token')

    assert github.pull_request() == pull
    assert github.pulls_sharing_head(pull) == [9]
    github.status(HEAD, 'github-dir', 'success', 'Review requirement satisfied.', 'url')
    assert calls == [
        ('repos/o/r/pulls/7', None),
        ('refs/pull/*/head', None),
        ('repos/o/r/pulls/9', None),
        ('repos/o/r/pulls/11', None),
        ('repos/o/r/pulls/13', None),
        (f'repos/o/r/statuses/{HEAD}', 'status-token'),
    ]


def test_an_unlisted_head_fails_closed(monkeypatch: pytest.MonkeyPatch):
    def fake_run(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 128, '', 'fatal: unable to access')

    monkeypatch.setattr(pr_gates.subprocess, 'run', fake_run)
    with pytest.raises(GateError, match='Cannot list pull request heads: fatal: unable to access'):
        review_gates.ReviewGhCli('o/r', 7, 'status-token').pulls_sharing_head(ReviewGitHub().pull_request())


VERIA = review_gates.ReviewUser(id=4, login='veria-ai[bot]', type='Bot')
RECORDINGS = Path(__file__).parent / 'fixtures' / 'review_dispositions'


class _Recording(BaseModel):
    """A merged pull request's review metadata, read from the REST and GraphQL endpoints on 2026-11-19."""

    pull: review_gates.ReviewPullRequest
    reviews: list[review_gates.Review]
    comments: list[review_gates.ReviewComment]
    commits: list[str]
    resolved: set[int]


def finding(
    user: review_gates.ReviewUser = VERIA,
    body: str = 'Low: this branch is unreachable',
    parent: int = 50,
    posted: datetime = POSTED,
) -> review_gates.ReviewComment:
    return review_gates.ReviewComment(
        id=40, pull_request_review_id=parent, user=user, original_commit_id=OLD_HEAD, created_at=posted, body=body
    )


def reply(body: str, user: review_gates.ReviewUser = CONTRIBUTOR, id: int = 41) -> review_gates.ReviewComment:
    return review_gates.ReviewComment(
        id=id,
        pull_request_review_id=id + 10,
        in_reply_to_id=40,
        user=user,
        original_commit_id=HEAD,
        created_at=POSTED,
        body=body,
    )


@pytest.mark.parametrize(
    ('number', 'reviewers', 'stacked', 'opened'),
    [
        (13615, ['Veria', 'PR Review Checks'], 13630, datetime(2026, 11, 16, 20, 29, 41, tzinfo=UTC)),
        (13617, ['PR Review Checks'], 13659, datetime(2026, 11, 16, 21, 3, 5, tzinfo=UTC)),
    ],
)
def test_merged_prs_with_unanswered_findings_fail(number: int, reviewers: list[str], stacked: int, opened: datetime):
    """Both PRs merged at size S with bot findings answered only by a pointer to a later stacked PR."""
    recording = _Recording.model_validate_json((RECORDINGS / f'{number}.json').read_text(encoding='utf-8'))
    github = ReviewGitHub(
        size_label='size: S',
        head=recording.pull.head.sha,
        commits=set(recording.commits),
        issues={stacked: opened},
        writers={'mpfaffenberger'},
    )

    def evaluate(comments: list[review_gates.ReviewComment]) -> dict[review_gates.ReviewGate, pr_gates.Verdict]:
        snapshot = (github, recording.pull, recording.reviews, comments, recording.resolved)
        return {
            **review_gates.review_verdicts(*snapshot),
            'dispositions': review_gates.finding_dispositions(*snapshot),
        }

    result = evaluate(recording.comments)
    assert result['douwebot'] == pr_gates.Verdict(
        summary=['Size S: automated review enforcement is skipped; the manual merge bar still applies.']
    )
    assert (
        result['dispositions']
        .failures[0]
        .startswith(f'{len(reviewers)} of {len(reviewers)} review bot findings need a reply')
    )
    assert [failure.split(': the ')[1] for failure in result['dispositions'].failures[1:]] == [
        f'{reviewer} finding has no disposition reply.' for reviewer in reviewers
    ]
    answered = [
        comment.model_copy(update={'body': f'Tracked in #{stacked}\n\n{comment.body}'})
        if comment.in_reply_to_id
        else comment
        for comment in recording.comments
    ]
    assert not evaluate(answered)['dispositions'].failures


@pytest.mark.parametrize(
    ('body', 'user', 'passes'),
    [
        pytest.param('Fixed in 1234abc: the branch now returns early.', CONTRIBUTOR, True, id='fixed'),
        pytest.param('> Posted by an agent.\n\nFixed in 1234abc', CONTRIBUTOR, True, id='after-attribution'),
        pytest.param('Fixed in 7777777', CONTRIBUTOR, False, id='fixed-outside-this-pr'),
        pytest.param('Agreed, fixed in 1234abc', CONTRIBUTOR, False, id='not-line-start'),
        pytest.param('Fixed in 123abc', CONTRIBUTOR, False, id='sha-too-short'),
        pytest.param('Fixed in 1234abc', VERIA, False, id='bot-reply'),
        pytest.param('Tracked in #12', CONTRIBUTOR, True, id='tracked'),
        pytest.param('Tracked in #13', CONTRIBUTOR, False, id='tracked-missing'),
        pytest.param('Tracked in #7', CONTRIBUTOR, False, id='tracked-this-pr'),
        pytest.param('Tracked in #13\nTracked in #12', CONTRIBUTOR, False, id='first-line-decides'),
        pytest.param('Tracked in #' + '9' * 5000, CONTRIBUTOR, False, id='tracked-number-too-long'),
        pytest.param('Tracked in #11', CONTRIBUTOR, False, id='tracked-older-issue'),
        pytest.param('Tracked in #11', MAINTAINER, True, id='tracked-older-issue-writer'),
        pytest.param('Fixed in 1234abc', STRANGER, False, id='fixed-third-party'),
        pytest.param('Tracked in #12', STRANGER, False, id='tracked-third-party'),
        pytest.param('Declined: only reachable from a test double.', MAINTAINER, True, id='declined-writer'),
        pytest.param('Declined: only reachable from a test double.', CONTRIBUTOR, False, id='declined-reader'),
        pytest.param('Declined:', MAINTAINER, False, id='declined-without-reason'),
        pytest.param('Addressed in stacked #12.', MAINTAINER, False, id='prose'),
    ],
)
def test_a_finding_needs_a_disposition_reply(body: str, user: review_gates.ReviewUser, passes: bool):
    github = ReviewGitHub(
        comments=[finding(), reply(body, user)],
        commits={'1234abc' + 'f' * 33},
        issues={12: POSTED, 7: POSTED, 11: POSTED.replace(day=1, month=11)},
    )
    assert not verdicts(github)['douwebot'].failures
    assert bool(verdicts(github)['dispositions'].failures) is not passes


@pytest.mark.parametrize(
    ('body', 'user', 'reason'),
    [
        pytest.param('Fixed in 7777777', CONTRIBUTOR, '`7777777` is not a commit of this PR', id='rewritten-history'),
        pytest.param('Tracked in #13', CONTRIBUTOR, '#13 is not another issue or PR', id='tracked-missing'),
        pytest.param('Tracked in #11', CONTRIBUTOR, '#11 was opened before the finding', id='tracked-older-issue'),
        pytest.param('Declined: noise.', CONTRIBUTOR, '`Declined:` needs write access', id='declined-reader'),
        pytest.param(
            'Fixed in 1234abc',
            STRANGER,
            '`stranger` is neither the PR author nor a user with write access',
            id='third-party',
        ),
    ],
)
def test_a_rejected_reply_names_its_reason(body: str, user: review_gates.ReviewUser, reason: str):
    """A rebase drops the commits earlier `Fixed in` replies name, so the status says why a reply does not count."""
    github = ReviewGitHub(
        comments=[finding(), reply(body, user)],
        commits={'1234abc' + 'f' * 33},
        issues={11: POSTED.replace(day=1, month=11)},
    )
    assert verdicts(github)['dispositions'].failures[1:] == [
        f'https://github.com/o/r/pull/7#discussion_r40: the Veria finding has no accepted disposition reply: {reason}.'
    ]


@pytest.mark.parametrize('size', ['size: S', 'size: M', 'size: L', 'size: XL'])
def test_findings_on_every_head_and_size_need_an_answer(size: review_gates.Size):
    github = ReviewGitHub(size_label=size, comments=[finding()])
    failures = verdicts(github)['dispositions'].failures
    assert failures == [
        '1 of 1 review bot findings need a reply: `Fixed in <sha>`, `Tracked in #N` or `Declined: <reason>`.',
        'https://github.com/o/r/pull/7#discussion_r40: the Veria finding has no disposition reply.',
    ]
    github.comments.append(reply('Declined: covered by the type checker.', MAINTAINER))
    assert not verdicts(github)['dispositions'].failures


@pytest.mark.parametrize(
    ('posted', 'resolved', 'passes'),
    [
        (review_gates.RESOLVED_THREADS_STARTED_BEFORE + timedelta(hours=1), True, False),
        (review_gates.RESOLVED_THREADS_STARTED_BEFORE - timedelta(days=1), True, True),
        (review_gates.RESOLVED_THREADS_STARTED_BEFORE - timedelta(days=1), False, False),
    ],
)
def test_only_threads_resolved_before_the_cutoff_need_no_answer(posted: datetime, resolved: bool, passes: bool):
    github = ReviewGitHub(comments=[finding(posted=posted)], resolved={40} if resolved else set[int]())
    assert bool(verdicts(github)['dispositions'].failures) is not passes


def test_only_write_access_answers_an_unregistered_bot_thread():
    """A maintainer can always clear a thread the gate cannot attribute, and the run still names it."""
    stranger = review_gates.ReviewUser(id=6, login='new-reviewer[bot]', type='Bot')
    github = ReviewGitHub(
        comments=[finding(stranger), reply('Fixed in 1234abc', CONTRIBUTOR)], commits={'1234abc' + 'f' * 33}
    )
    unregistered = [
        '1 review bot threads have no registered reviewer, so only a reply from write access answers them. '
        'Register the bot in `REVIEWER_LOGINS`, or see #14014 for a `github-actions[bot]` thread without a receipt.',
        'https://github.com/o/r/pull/7#discussion_r40: no registered reviewer started this `new-reviewer[bot]` thread.',
    ]
    assert verdicts(github)['dispositions'] == pr_gates.Verdict(
        summary=['1 review bot findings.', *unregistered],
        failures=[
            '1 of 1 review bot findings need a reply: `Fixed in <sha>`, `Tracked in #N` or `Declined: <reason>`.',
            'https://github.com/o/r/pull/7#discussion_r40: the `new-reviewer[bot]` thread has no accepted disposition '
            'reply: only write access answers a thread no registered reviewer started, and `contributor` has none.',
        ],
    )
    github.comments.append(reply('Declined: noise.', MAINTAINER, id=42))
    assert verdicts(github)['dispositions'] == pr_gates.Verdict(summary=['1 review bot findings.', *unregistered])
    github.comments = [finding(stranger, posted=review_gates.RESOLVED_THREADS_STARTED_BEFORE - timedelta(days=1))]
    github.resolved = {40}
    assert not verdicts(github)['dispositions'].failures


def test_at_claude_threads_need_a_disposition():
    """The `@claude` workflow can start inline threads as `claude[bot]`."""
    claude = review_gates.ReviewUser(id=8, login='claude[bot]', type='Bot')
    github = ReviewGitHub(comments=[finding(claude)])
    assert verdicts(github)['dispositions'].failures[1:] == [
        'https://github.com/o/r/pull/7#discussion_r40: the Claude finding has no disposition reply.'
    ]
    github.comments.append(reply('Declined: outside this change.', MAINTAINER))
    assert not verdicts(github)['dispositions'].failures


def test_threads_a_person_starts_are_not_findings():
    assert not verdicts(ReviewGitHub(comments=[finding(MAINTAINER)]))['dispositions'].failures


def _douwebot_finding(body: str) -> tuple[review_gates.Review, review_gates.ReviewComment]:
    result = ReviewResult(
        verdict='APPROVE', comments=[Finding(path='a.py', line=3, side='RIGHT', body=body)], discussion=''
    )
    payload = json.loads(publication(result, HEAD, 20, engine=None))
    return review(9, body=payload['body']), finding(BOT, payload['comments'][0]['body'], parent=9)


@pytest.mark.parametrize(
    ('body', 'user', 'passes'),
    [
        ('Optional: rename this', CONTRIBUTOR, True),
        ('Fix this', CONTRIBUTOR, False),
        ('Optional: rename', STRANGER, False),
    ],
)
def test_the_author_may_decline_an_optional_douwebot_finding(body: str, user: review_gates.ReviewUser, passes: bool):
    parent, comment = _douwebot_finding(body)
    github = ReviewGitHub(
        current_reviews=[parent], comments=[comment, reply('Declined: the name matches the API.', user)]
    )
    assert bool(verdicts(github)['dispositions'].failures) is not passes


@pytest.mark.parametrize(
    ('parent_body', 'reviewer'),
    [
        (f'<!-- douwebot:review run=20 head={HEAD} -->', 'douwebot'),
        (f'<!-- pr-review-checks run=30 head={HEAD} -->', 'PR Review Checks'),
        ('<!-- gh-aw-workflow-call-id: pydantic/pydantic-ai/pydantic-ai-pr-review -->', 'CI Review'),
        ('Unidentified review', None),
    ],
)
def test_github_actions_findings_are_told_apart_by_receipt(parent_body: str, reviewer: str | None):
    parent = review(9, body=f'Findings\n\n{parent_body}')
    assert review_gates.finding_reviewer(finding(BOT, parent=9), parent) == reviewer


@pytest.mark.parametrize('listed', [1, 250])
def test_gh_cli_answers_disposition_lookups(listed: int):
    """The PR commits endpoint stops at 250; only then does an unmatched SHA cost comparisons."""
    own = '1234abc' + 'f' * 33
    later = 'abcdef0' + '0' * 33
    calls: list[str] = []

    class Metadata(review_gates.ReviewGhCli):
        def _api(self, *args: str, input: str | None = None, token: str | None = None) -> str:
            calls.append(args[-1])
            match args[-1]:
                case 'repos/o/r/pulls/7/commits?per_page=100':
                    commits = [own, *(f'{index:040x}' for index in range(listed - 1))]
                    return json.dumps(
                        [[{'sha': sha} for sha in commits[start : start + 100]] for start in (0, 100, 200)]
                    )
                case 'repos/o/r/commits/abcdef0':
                    return json.dumps({'sha': later})
                case 'repos/o/r/commits/baseba5':
                    return json.dumps({'sha': 'baseba5' + '0' * 33})
                case 'repos/o/r/commits/7777777':
                    raise GateError('No commit found for SHA: 7777777 (HTTP 422)')
                case path if path == f'repos/o/r/compare/{OLD_HEAD}...{later}?per_page=1':
                    return '{"status": "ahead"}'
                case path if path == f'repos/o/r/compare/{later}...{HEAD}?per_page=1':
                    return '{"status": "ahead"}'
                case path if path == f'repos/o/r/compare/{OLD_HEAD}...baseba5{"0" * 33}?per_page=1':
                    return '{"status": "behind"}'
                case path if path == f'repos/o/r/compare/baseba5{"0" * 33}...{HEAD}?per_page=1':
                    return '{"status": "ahead"}'
                case 'repos/o/r/issues/12':
                    return '{"created_at": "2026-11-19T04:57:52Z"}'
                case 'repos/o/r/issues/13' | 'repos/o/r/collaborators/stranger/permission':
                    raise GateError('Not Found (HTTP 404)')
                case 'repos/o/r/issues/15':
                    raise GateError('Gone (HTTP 410)')
                case 'repos/o/r/collaborators/maintainer/permission':
                    return '{"permission": "write"}'
                case _:
                    raise GateError(f'Unexpected {args[-1]} (HTTP 500)')

    github = Metadata('o/r', 7, 'status-token')
    assert github.own_commits(OLD_HEAD, HEAD, set()) == set()
    assert calls == []
    found = github.own_commits(OLD_HEAD, HEAD, {'1234abc', 'abcdef0', 'baseba5', '7777777'})
    assert found == ({'1234abc', 'abcdef0'} if listed == 250 else {'1234abc'})
    assert len(calls) == (1 if listed == 1 else 8)
    assert github.issue_created_at(12) == datetime(2026, 11, 19, 4, 57, 52, tzinfo=UTC)
    assert github.issue_created_at(13) is None
    # A deleted issue answers 410 and names no issue, as a missing one does.
    assert github.issue_created_at(15) is None
    with pytest.raises(GateError):
        github.issue_created_at(14)
    assert github.permission('maintainer') == 'write'
    assert github.permission('stranger') == 'none'
    # Fail closed: a permission that cannot be read never grants write access.
    assert github.permission('unreachable') == 'none'


@pytest.mark.parametrize(
    ('author', 'permission', 'files', 'allowed'),
    [
        (('maintainer', 'User'), 'write', ['.github/workflows/ci.yml'], True),
        (('owner', 'User'), 'admin', ['.github/scripts/pr_gates.py'], True),
        (('contributor', 'User'), 'read', ['.github/workflows/ci.yml'], False),
        (('contributor', 'User'), 'none', ['.github/workflows/ci.yml'], False),
        (('pydanty[bot]', 'Bot'), 'write', ['.github/scripts/pr_gates.py'], False),
        (('dependabot[bot]', 'Bot'), 'none', ['.github/workflows/ci.yml'], True),
        (('contributor', 'User'), 'read', ['docs/agents.md', 'pydantic_ai_slim/pydantic_ai/agent.py'], True),
        (('contributor', 'User'), 'read', ['THREAT_MODEL.md'], False),
        (('contributor', 'User'), 'read', ['SECURITY.md'], False),
        (('maintainer', 'User'), 'write', ['THREAT_MODEL.md', 'SECURITY.md'], True),
        (('pydanty[bot]', 'Bot'), 'write', ['THREAT_MODEL.md'], False),
        # Only the repository-root files define the security boundary.
        (('contributor', 'User'), 'read', ['docs/THREAT_MODEL.md'], True),
    ],
    ids=[
        'write',
        'admin',
        'read',
        'none',
        'app',
        'dependabot',
        'nothing-protected',
        'threat-model',
        'security-policy',
        'security-docs-by-maintainer',
        'security-docs-by-app',
        'nested-namesake',
    ],
)
def test_only_a_maintainer_may_change_the_github_directory_or_security_docs(
    author: tuple[str, str], permission: str, files: list[str], allowed: bool
) -> None:
    """A fork can edit its own copy of `protect-github-dir.yml`, so the default-branch gate decides."""
    github = ReviewGitHub(
        author=author, author_permission=permission, files=[ChangedFile(filename=name) for name in files]
    )
    assert (not verdicts(github)['github-dir'].failures) is allowed


def test_a_rename_out_of_the_github_directory_needs_a_maintainer() -> None:
    github = ReviewGitHub(
        author=('contributor', 'User'),
        author_permission='read',
        files=[ChangedFile(filename='tools/ci.yml', previous_filename='.github/workflows/ci.yml')],
    )
    assert verdicts(github)['github-dir'].failures == [
        'Only a maintainer may change `.github/`, `SECURITY.md` or `THREAT_MODEL.md`; this PR changes .github/workflows/ci.yml.'
    ]


CI = '.github/workflows/ci.yml'
PUSHED = 'd' * 40
NEWER = 'e' * 40
DEPENDABOT = review_gates.ReviewUser(id=11, login='dependabot[bot]', type='Bot')
WRITER = review_gates.ReviewUser(id=13, login='writer', type='User')
APP_PUSHED = 'Only a maintainer may change `.github/`, `SECURITY.md` or `THREAT_MODEL.md`; @helper[bot] pushed .github/scripts/pr_gates.py.'


@pytest.mark.parametrize(
    ('pushes', 'trees', 'failure'),
    [
        (
            [push(BRANCHED, HEAD, APP), push(NO_COMMIT, BRANCHED, MAINTAINER)],
            {BRANCHED: {SCRIPT: 'v1'}, HEAD: {SCRIPT: 'v2'}},
            APP_PUSHED,
        ),
        ([push(BRANCHED, HEAD, DEPENDABOT), push(NO_COMMIT, BRANCHED, MAINTAINER)], {}, None),
        (
            [push(BRANCHED, HEAD, APP), push(NO_COMMIT, BRANCHED, MAINTAINER)],
            {BRANCHED: {SCRIPT: 'v1', CI: 'ci0'}, HEAD: {SCRIPT: 'v1', CI: 'ci1'}},
            None,
        ),
        (
            [push(BRANCHED, HEAD, APP), push(NO_COMMIT, BRANCHED, MAINTAINER)],
            {BRANCHED: {SCRIPT: 'v1', CI: 'ci0'}, HEAD: {SCRIPT: 'v1 and the base change', CI: 'ci1'}},
            APP_PUSHED,
        ),
        (
            [push(PUSHED, HEAD, WRITER), push(BRANCHED, PUSHED, APP), push(NO_COMMIT, BRANCHED, MAINTAINER)],
            {BRANCHED: {SCRIPT: 'v1'}, PUSHED: {SCRIPT: 'v2'}, HEAD: {SCRIPT: 'v1'}},
            None,
        ),
        ([push(PUSHED, HEAD, WRITER), push(NO_COMMIT, PUSHED, MAINTAINER)], {}, None),
        ([push(NO_COMMIT, HEAD, APP)], {OLD_HEAD: {SCRIPT: 'v0'}, HEAD: {SCRIPT: 'v1'}}, APP_PUSHED),
        (
            [push(BRANCHED, HEAD, None), push(NO_COMMIT, BRANCHED, MAINTAINER)],
            {BRANCHED: {}, HEAD: {SCRIPT: 'v1'}},
            'Only a maintainer may change `.github/`, `SECURITY.md` or `THREAT_MODEL.md`; @ghost pushed .github/scripts/pr_gates.py.',
        ),
        (
            [push(BRANCHED, HEAD, MAINTAINER)],
            {},
            'The repository activity log does not trace this branch back to its base, so its pushers are unknown.',
        ),
        ([push(OLD_HEAD, HEAD, MAINTAINER)], {}, None),
        (
            [
                push(HEAD, NEWER, APP),
                push(NO_COMMIT, HEAD, MAINTAINER),
                push(BRANCHED, PUSHED, APP),
                push(NO_COMMIT, BRANCHED, MAINTAINER),
            ],
            {},
            None,
        ),
    ],
    ids=[
        'app-push',
        'allowlisted-app',
        'app-merges-base-into-other-files',
        'app-merges-base-into-a-changed-file',
        'app-push-reverted',
        'maintainers',
        'app-creates-branch',
        'deleted-account',
        'untraced',
        'from-base',
        'other-heads',
    ],
)
def test_every_account_that_pushed_a_github_dir_change_needs_write_access(
    pushes: list[review_gates.Push], trees: dict[str, dict[str, str]], failure: str | None
) -> None:
    """The activity log names who moved the branch; a commit's author and committer name whoever wrote it."""
    github = ReviewGitHub(
        author=(MAINTAINER.login, 'User'),
        author_permission='write',
        writers={MAINTAINER.login, WRITER.login},
        files=[ChangedFile(filename=SCRIPT)],
        pushes=pushes,
        trees=trees,
    )
    assert verdicts(github)['github-dir'].failures == ([failure] if failure else [])


def test_an_app_push_to_the_threat_model_needs_write_access() -> None:
    """A maintainer's own PR still fails when another account pushed the security-doc change it carries."""
    github = ReviewGitHub(
        author=(MAINTAINER.login, 'User'),
        author_permission='write',
        writers={MAINTAINER.login},
        files=[ChangedFile(filename='THREAT_MODEL.md')],
        pushes=[push(BRANCHED, HEAD, APP), push(NO_COMMIT, BRANCHED, MAINTAINER)],
        trees={BRANCHED: {'THREAT_MODEL.md': 'v1'}, HEAD: {'THREAT_MODEL.md': 'v2'}},
    )
    assert verdicts(github)['github-dir'].failures == [
        'Only a maintainer may change `.github/`, `SECURITY.md` or `THREAT_MODEL.md`; @helper[bot] pushed THREAT_MODEL.md.'
    ]


def test_gh_cli_reads_the_head_branch_activity_and_github_dir_tree():
    """A fork keeps its own activity log; GitHub serves the fork's commit trees from this repository."""
    tree = 'f' * 40
    truncated = '5' * 40
    calls: list[tuple[str, ...]] = []

    class Metadata(review_gates.ReviewGhCli):
        def _api(self, *args: str, input: str | None = None, token: str | None = None) -> str:
            calls.append(args)
            match args[-1]:
                case 'repos/fork/r/activity?ref=refs%2Fheads%2Ffix%2Fa%26b&per_page=100':
                    activity = {
                        'id': 1,
                        'ref': 'refs/heads/fix/a&b',
                        'activity_type': 'push',
                        'timestamp': '2026-10-26T00:00:00Z',
                    }
                    return json.dumps(
                        [
                            [activity | {'before': BRANCHED, 'after': HEAD, 'actor': APP.model_dump()}],
                            [activity | {'before': NO_COMMIT, 'after': BRANCHED, 'actor': None}],
                        ]
                    )
                case path if path == f'repos/o/r/git/trees/{HEAD}':
                    entries = [
                        {'path': 'docs', 'mode': '040000', 'type': 'tree', 'sha': '1' * 40},
                        {'path': 'THREAT_MODEL.md', 'mode': '100644', 'type': 'blob', 'sha': '6' * 40},
                        {'path': 'README.md', 'mode': '100644', 'type': 'blob', 'sha': '7' * 40},
                        {'path': '.github', 'mode': '040000', 'type': 'tree', 'sha': tree},
                    ]
                    return json.dumps({'tree': entries, 'truncated': False})
                case path if path == f'repos/o/r/git/trees/{tree}?recursive=1':
                    entries = [
                        {'path': 'scripts', 'mode': '040000', 'type': 'tree', 'sha': '2' * 40},
                        {'path': 'scripts/pr_gates.py', 'mode': '100644', 'type': 'blob', 'sha': '3' * 40},
                        {'path': 'scripts/pr_size.sh', 'mode': '100755', 'type': 'blob', 'sha': '4' * 40},
                    ]
                    return json.dumps({'tree': entries, 'truncated': False})
                case path if path == f'repos/o/r/git/trees/{BRANCHED}':
                    return json.dumps({'tree': [], 'truncated': False})
                case path if path == f'repos/o/r/git/trees/{OLD_HEAD}':
                    entries = [{'path': '.github', 'mode': '040000', 'type': 'tree', 'sha': truncated}]
                    return json.dumps({'tree': entries, 'truncated': False})
                case path if path == f'repos/o/r/git/trees/{truncated}?recursive=1':
                    return json.dumps({'tree': [], 'truncated': True})
                case _:
                    raise GateError(f'Unexpected {args[-1]} (HTTP 500)')

    github = Metadata('o/r', 7, 'status-token')
    assert github.head_pushes('fork/r', 'fix/a&b') == [push(BRANCHED, HEAD, APP), push(NO_COMMIT, BRANCHED, None)]
    assert calls[0][:2] == ('--paginate', '--slurp')
    assert github.protected_files(HEAD) == {
        'THREAT_MODEL.md': f'100644 {"6" * 40}',
        SCRIPT: f'100644 {"3" * 40}',
        '.github/scripts/pr_size.sh': f'100755 {"4" * 40}',
    }
    assert github.protected_files(BRANCHED) == {}
    with pytest.raises(GateError, match='truncated'):
        github.protected_files(OLD_HEAD)


def test_publisher_binds_inline_comments_to_one_marked_review():
    result = ReviewResult(
        verdict='APPROVE', comments=[Finding(path='a.py', line=3, side='RIGHT', body='Optional: fix')], discussion=''
    )
    payload = json.loads(publication(result, HEAD, 20, engine=None))
    parent = review(body=payload['body'])
    comment = review_gates.ReviewComment(
        created_at=POSTED,
        id=30,
        pull_request_review_id=parent.id,
        user=BOT,
        original_commit_id=HEAD,
        body=payload['comments'][0]['body'],
    )
    assert payload['commit_id'] == HEAD
    assert payload['event'] == 'APPROVE'
    assert verdicts(ReviewGitHub(current_reviews=[parent], comments=[comment]))['douwebot'].failures
    assert not verdicts(ReviewGitHub(current_reviews=[parent], comments=[comment], resolved={30}))['douwebot'].failures
    assert (
        json.loads(publication(result.model_copy(update={'verdict': 'INCOMPLETE'}), HEAD, 20, engine=None))['event']
        == 'COMMENT'
    )


def test_publisher_body_fallback_writes_the_optional_prefix():
    finding = Finding(path='a.py', line=3, side='RIGHT', body='Optional, rename this')
    result = ReviewResult(verdict='APPROVE', comments=[finding], discussion='')
    body = json.loads(publication(result, HEAD, 20, inline=False, engine=None))['body']
    assert '\n\n### `a.py:3` (`RIGHT`)\n\nOptional: rename this\n\n' in body


@pytest.mark.parametrize('engine', ['claude', 'opencode', 'opencode-zai', 'opencode-deepinfra', 'opencode-refuseless'])
def test_publisher_engine_attribution_preserves_the_gate(engine: publish_douwebot_review.ReviewEngine):
    result = ReviewResult(verdict='APPROVE', comments=[], discussion='')
    body = json.loads(publication(result, HEAD, 20, engine=engine))['body']
    assert f'engine={engine}' in body
    assert not verdicts(ReviewGitHub(current_reviews=[review(body=body)]))['douwebot'].failures
    finding = result.model_copy(update={'discussion': 'Extra discussion'})
    body = json.loads(publication(finding, HEAD, 20, engine=engine))['body']
    assert verdicts(ReviewGitHub(current_reviews=[review(body=body)]))['douwebot'].failures
    duplicated = result.model_copy(update={'discussion': publish_douwebot_review.REVIEW_ENGINES[engine]})
    body = json.loads(publication(duplicated, HEAD, 20, engine=engine))['body']
    assert verdicts(ReviewGitHub(current_reviews=[review(body=body)]))['douwebot'].failures
    body = body.replace('\n\n' + publish_douwebot_review.REVIEW_ENGINES[engine], '')
    assert verdicts(ReviewGitHub(current_reviews=[review(body=body)]))['douwebot'].failures
    legacy = publication(
        result.model_copy(update={'discussion': publish_douwebot_review.REVIEW_ENGINES[engine]}), HEAD, 20, engine=None
    )
    assert verdicts(ReviewGitHub(current_reviews=[review(body=json.loads(legacy)['body'])]))['douwebot'].failures


@pytest.mark.parametrize(
    ('engine', 'attribution'),
    [(engine, text) for engine, texts in publish_douwebot_review.EARLIER_REVIEW_ATTRIBUTIONS.items() for text in texts],
)
def test_gate_reads_the_attribution_of_an_engine_earlier_model(
    engine: publish_douwebot_review.ReviewEngine, attribution: str
):
    """A clean approval an engine published on its earlier model stays clean on its head."""
    result = ReviewResult(verdict='APPROVE', comments=[], discussion='')
    current = json.loads(publication(result, HEAD, 20, engine=engine))['body']
    earlier = current.replace(publish_douwebot_review.REVIEW_ENGINES[engine], attribution)
    assert earlier != current
    assert not verdicts(ReviewGitHub(current_reviews=[review(body=earlier)]))['douwebot'].failures


@pytest.mark.parametrize('state', ['open', 'moved', 'closed'])
def test_publisher_checks_live_head_before_publication(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, state: str):
    # A closed or moved PR needs no result, so the publisher must not read the missing file.
    result_file = tmp_path / 'result.json'
    if state == 'open':
        result_file.write_text('{"verdict":"APPROVE","comments":[],"discussion":""}', encoding='utf-8')
    for key, value in {
        **ENV,
        'GH_TOKEN': 'token',
        'PR_NUMBER': '7',
        'REVIEW_ENGINE': 'claude',
        'REVIEW_RESULT_FILE': str(result_file),
    }.items():
        monkeypatch.setenv(key, value)
    calls: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[-1].startswith('"'):
            live = f'closed at {HEAD}' if state == 'closed' else f'open at {OLD_HEAD if state == "moved" else HEAD}'
            return subprocess.CompletedProcess(args, 0, live, '')
        assert args[-1] == 'repos/o/r/pulls/7/reviews'
        assert '--input' in args
        assert kwargs['input'] == publication(
            ReviewResult(verdict='APPROVE', comments=[], discussion=''), HEAD, 100, engine='claude'
        )
        return subprocess.CompletedProcess(args, 0, '', '')

    monkeypatch.setattr(publish_douwebot_review.subprocess, 'run', fake_run)
    if state != 'open':
        publish_douwebot_review.main()
        assert len(calls) == 1
    else:
        publish_douwebot_review.main()
        assert len(calls) == 2


@pytest.mark.parametrize(
    ('content', 'message'), [(None, 'No douwebot review result at'), ('', 'is empty'), (' \n', 'is empty')]
)
def test_publisher_fails_loudly_without_a_review_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: str | None, message: str
):
    """A missing or empty artifact names the cause instead of failing JSON validation of an empty string."""
    result_file = tmp_path / 'result.json'
    if content is not None:
        result_file.write_text(content, encoding='utf-8')
    for key, value in {
        **ENV,
        'PR_NUMBER': '7',
        'REVIEW_ENGINE': 'claude',
        'REVIEW_RESULT_FILE': str(result_file),
    }.items():
        monkeypatch.setenv(key, value)
    posts: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[-1].startswith('"'):
            return subprocess.CompletedProcess(args, 0, f'open at {HEAD}', '')
        posts.append(args)
        return subprocess.CompletedProcess(args, 0, '', '')

    monkeypatch.setattr(publish_douwebot_review.subprocess, 'run', fake_run)
    with pytest.raises(SystemExit) as raised:
        publish_douwebot_review.main()
    assert isinstance(raised.value.code, str)
    assert message in raised.value.code
    assert posts == []


@pytest.mark.parametrize('legacy', ['', '{"verdict":"APPROVE","comments":[],"discussion":""}'])
def test_publisher_still_reads_a_legacy_job_output(monkeypatch: pytest.MonkeyPatch, legacy: str):
    """A PR whose `bots.yml` predates the artifact passes `REVIEW_RESULT`; an empty one fails with its cause."""
    monkeypatch.delenv('REVIEW_RESULT_FILE', raising=False)
    for key, value in {**ENV, 'PR_NUMBER': '7', 'REVIEW_ENGINE': 'claude', 'REVIEW_RESULT': legacy}.items():
        monkeypatch.setenv(key, value)
    posts: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[-1].startswith('"'):
            return subprocess.CompletedProcess(args, 0, f'open at {HEAD}', '')
        posts.append(args)
        return subprocess.CompletedProcess(args, 0, '', '')

    monkeypatch.setattr(publish_douwebot_review.subprocess, 'run', fake_run)
    if legacy:
        publish_douwebot_review.main()
        assert len(posts) == 1
    else:
        with pytest.raises(SystemExit, match='dropped the job output because it matched a secret'):
            publish_douwebot_review.main()
        assert posts == []


@pytest.mark.parametrize(
    ('verdict', 'moved'), [('APPROVE', False), ('REQUEST_CHANGES', False), ('REQUEST_CHANGES', True)]
)
def test_rejected_inline_positions_preserve_the_review(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, verdict: str, moved: bool
):
    result = ReviewResult.model_validate(
        {
            'verdict': verdict,
            'comments': [{'path': 'a.py', 'line': 999, 'side': 'RIGHT', 'body': 'Finding details'}],
            'discussion': 'Existing discussion',
        }
    )
    result_file = tmp_path / 'result.json'
    result_file.write_text(result.model_dump_json(), encoding='utf-8')
    for key, value in {
        **ENV,
        'GITHUB_RUN_ID': '20',
        'PR_NUMBER': '7',
        'REVIEW_RESULT_FILE': str(result_file),
    }.items():
        monkeypatch.setenv(key, value)
    posted: list[str] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[-1].startswith('"'):
            return subprocess.CompletedProcess(args, 0, f'open at {OLD_HEAD if moved and posted else HEAD}', '')
        assert args[-1] == 'repos/o/r/pulls/7/reviews'
        payload = kwargs['input']
        assert isinstance(payload, str)
        posted.append(payload)
        response = (
            subprocess.CompletedProcess(args, 1, '', 'gh: Validation Failed (HTTP 422)')
            if len(posted) == 1
            else subprocess.CompletedProcess(args, 0, '', '')
        )
        if kwargs.get('check'):
            response.check_returncode()
        return response

    monkeypatch.setattr(publish_douwebot_review.subprocess, 'run', fake_run)
    publish_douwebot_review.main()
    if moved:
        assert len(posted) == 1
    else:
        assert len(posted) == 2
        fallback = json.loads(posted[-1])
        assert fallback['comments'] == []
        assert fallback['commit_id'] == HEAD
        assert fallback['event'] == verdict
        assert all(text in fallback['body'] for text in ['a.py:999', 'Finding details', 'Existing discussion'])
        parent = review(body=fallback['body'], state='APPROVED' if verdict == 'APPROVE' else 'CHANGES_REQUESTED')
        assert verdicts(ReviewGitHub(current_reviews=[parent]))['douwebot'].failures


@pytest.mark.parametrize(
    ('status', 'comments', 'attempts'), [(403, True, 1), (500, True, 1), (422, False, 1), (422, True, 2)]
)
def test_review_publication_errors_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: int, comments: bool, attempts: int
):
    result = ReviewResult(
        verdict='APPROVE',
        discussion='',
        comments=[Finding(path='a.py', line=999, side='RIGHT', body='Finding')] if comments else [],
    )
    result_file = tmp_path / 'result.json'
    result_file.write_text(result.model_dump_json(), encoding='utf-8')
    for key, value in {**ENV, 'PR_NUMBER': '7', 'REVIEW_RESULT_FILE': str(result_file)}.items():
        monkeypatch.setenv(key, value)
    posts: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[-1].startswith('"'):
            return subprocess.CompletedProcess(args, 0, f'open at {HEAD}', '')
        posts.append(args)
        response = subprocess.CompletedProcess(args, 1, '', f'gh: Error (HTTP {status})')
        if kwargs.get('check'):
            response.check_returncode()
        return response

    monkeypatch.setattr(publish_douwebot_review.subprocess, 'run', fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        publish_douwebot_review.main()
    assert len(posts) == attempts


@pytest.mark.parametrize(
    ('path', 'event', 'run_head', 'conclusion', 'job_conclusion', 'valid'),
    [
        ('.github/workflows/bots.yml', 'pull_request', HEAD, 'success', 'success', True),
        ('.github/workflows/other.yml', 'pull_request', HEAD, 'success', 'success', False),
        ('.github/workflows/bots.yml', 'pull_request_target', HEAD, 'success', 'success', True),
        ('.github/workflows/bots.yml', 'workflow_dispatch', HEAD, 'success', 'success', False),
        ('.github/workflows/bots.yml', 'pull_request', OLD_HEAD, 'success', 'success', False),
        ('.github/workflows/bots.yml', 'pull_request', HEAD, 'failure', 'success', False),
        ('.github/workflows/bots.yml', 'pull_request', HEAD, 'success', 'failure', False),
    ],
)
def test_gh_cli_verifies_both_jobs_and_originating_run(
    path: str, event: str, run_head: str, conclusion: str, job_conclusion: str, valid: bool
):
    class Metadata(review_gates.ReviewGhCli):
        def _api(self, *args: str, input: str | None = None, token: str | None = None) -> str:
            if args[-1].endswith('/jobs?per_page=100'):
                assert args[:2] == ('--paginate', '--slurp')
                return json.dumps(
                    [
                        {'jobs': [{'name': 'douwebot', 'conclusion': 'success'}]},
                        {'jobs': [{'name': 'Publish douwebot review', 'conclusion': job_conclusion}]},
                    ]
                )
            assert args[-1] == 'repos/o/r/actions/runs/20'
            return json.dumps(
                {
                    'name': 'PR Bots',
                    'path': path,
                    'event': event,
                    'head_sha': run_head,
                    'display_title': f'Untrusted title at {OLD_HEAD}',
                    'conclusion': conclusion,
                }
            )

    assert Metadata('o/r', 7, 'status-token').verified_review_run(20, HEAD) is valid


def test_gh_cli_reads_all_review_pages_and_posts_exact_context():
    class Metadata(review_gates.ReviewGhCli):
        def _api(self, *args: str, input: str | None = None, token: str | None = None) -> str:
            if args[-1].endswith('/reviews?per_page=100'):
                assert args[:2] == ('--paginate', '--slurp')
                return json.dumps(
                    [[review().model_dump(mode='json')], [review(11, MAINTAINER).model_dump(mode='json')]]
                )
            if args[-1].endswith('/comments?per_page=100'):
                assert args[:2] == ('--paginate', '--slurp')
                return '[[{"id":30,"pull_request_review_id":10,"user":{"id":1,"login":"github-actions[bot]","type":"Bot"},"original_commit_id":"old","created_at":"2026-12-01T00:00:00Z","body":"finding"}]]'
            if args[-1] == 'graphql':
                assert args[:2] == ('--paginate', '--slurp')
                assert (
                    ('-f', 'owner=o') == args[2:4] and ('-f', 'name=r') == args[4:6] and ('-F', 'number=7') == args[6:8]
                )

                def page(resolved: bool, comment: int) -> object:
                    thread = {'isResolved': resolved, 'comments': {'nodes': [{'databaseId': comment}]}}
                    return {'data': {'repository': {'pullRequest': {'reviewThreads': {'nodes': [thread]}}}}}

                return json.dumps([page(True, 30), page(False, 31)])
            assert args == ('--method', 'POST', '--input', '-', f'repos/o/r/statuses/{HEAD}')
            assert token == 'status-token'
            assert input is not None
            assert json.loads(input) == {
                'context': 'Gate: clean douwebot approval',
                'state': 'success',
                'description': 'Clean',
                'target_url': 'https://run',
            }
            return '{}'

    github = Metadata('o/r', 7, 'status-token')
    assert len(github.reviews()) == 2
    assert github.review_comments()[0].pull_request_review_id == 10
    assert github.resolved_comment_ids() == {30}
    github.status(HEAD, 'douwebot', 'success', 'Clean', 'https://run')


@pytest.mark.parametrize(
    ('total', 'git_available', 'calculation', 'fails'),
    [
        (1, True, '{"size":"size: M","score":101}', False),
        (2, True, '{"size":"size: M","score":101}', True),
        (1, False, '{"size":"size: M","score":101}', True),
        (1, True, '{"size":"unknown","score":101}', True),
    ],
)
def test_gate_uses_shared_calculator_with_base_attributes(
    monkeypatch: pytest.MonkeyPatch, total: int, git_available: bool, calculation: str, fails: bool
):
    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[0] == 'gh':
            assert args[2:4] == ['--paginate', '--slurp']
            assert args[-1].endswith('/files?per_page=100')
            return subprocess.CompletedProcess(args, 0, '[[{"filename":"x.py","additions":101,"deletions":0}]]', '')
        if args[:2] == ['git', 'cat-file']:
            assert args[-1] == f'{OLD_HEAD}^{{commit}}'
            return subprocess.CompletedProcess(args, 0 if git_available else 1, '', '')
        if args[:2] == ['git', 'fetch']:
            assert args[-1] == OLD_HEAD
            return subprocess.CompletedProcess(args, 1, '', '')
        assert args == ['bash', str(Path(review_gates.__file__).with_name('pr_size.sh')), OLD_HEAD]
        assert isinstance(kwargs['input'], str)
        assert json.loads(kwargs['input'])[0]['filename'] == 'x.py'
        return subprocess.CompletedProcess(args, 0, calculation, '')

    monkeypatch.setattr(review_gates.subprocess, 'run', fake_run)
    pull = ReviewGitHub().pull_request().model_copy(update={'changed_files': total})
    if fails:
        with pytest.raises((GateError, review_gates.ValidationError)):
            review_gates.ReviewGhCli('o/r', 7, 'status-token').size(pull)
    else:
        assert review_gates.ReviewGhCli('o/r', 7, 'status-token').size(pull) == 'size: M'


LOCKED = ChangedFile(filename='tests/models/test_claude_agent_compliance.py')
# The default head push of the fake `ReviewGitHub`, before the reviews `review()` makes.
COMPLIANCE_PUSHED_AT = datetime(2026, 10, 26, tzinfo=UTC)


def approval(
    at: datetime | None = COMPLIANCE_PUSHED_AT + timedelta(minutes=5),
    user: review_gates.ReviewUser = MAINTAINER,
    head: str = HEAD,
    state: str = 'APPROVED',
) -> review_gates.Review:
    return review_gates.Review.model_validate(
        {'id': 30, 'user': user, 'state': state, 'commit_id': head, 'body': '', 'submitted_at': at}
    )


def compliance(github: ReviewGitHub) -> pr_gates.Verdict:
    return verdicts(github)['compliance']


def locked_pr(*approvals: review_gates.Review, **kwargs: object) -> ReviewGitHub:
    github = ReviewGitHub(files=[LOCKED], current_reviews=[review(), *approvals])
    for name, value in kwargs.items():
        setattr(github, name, value)
    return github


NEEDS_APPROVAL = (
    'Changes compliance-locked tests/models/test_claude_agent_compliance.py: '
    'a maintainer other than its author approves this head in a review.'
)


def test_a_pr_that_changes_no_locked_file_passes_the_compliance_lock():
    assert compliance(ReviewGitHub()) == pr_gates.Verdict(summary=['No compliance-locked file changed.'])


@pytest.mark.parametrize(
    'file',
    [
        LOCKED,
        ChangedFile(filename='.github/scripts/compliance_lock.py'),
        ChangedFile(
            filename='tests/models/test_other.py', previous_filename='tests/models/test_claude_agent_compliance.py'
        ),
    ],
)
def test_changing_a_locked_file_needs_an_approving_review(file: ChangedFile):
    """An edit, a deletion, a rename out of the list and a change to the list itself are all locked."""
    failures = compliance(ReviewGitHub(files=[file]))
    assert failures.failures == [
        f'Changes compliance-locked {file.previous_filename or file.filename}: '
        'a maintainer other than its author approves this head in a review.'
    ]


def test_a_maintainers_approval_of_the_head_after_the_push_approves_it():
    assert compliance(locked_pr(approval())) == pr_gates.Verdict(
        summary=['@maintainer approved the compliance-locked changes on this head.']
    )


@pytest.mark.parametrize(
    ('approvals', 'author_permission'),
    [
        pytest.param([], 'read', id='no review'),
        pytest.param([approval(head=OLD_HEAD)], 'read', id='an approval of another commit'),
        pytest.param([approval(state='COMMENTED')], 'read', id='a comment'),
        pytest.param([approval(None)], 'read', id='an approval GitHub has no submission time for'),
        pytest.param([approval(state='DISMISSED')], 'read', id='a dismissed approval'),
        pytest.param([approval(user=STRANGER)], 'read', id='no write access'),
        pytest.param([approval(user=BOT)], 'read', id='an app'),
        pytest.param([approval(user=CONTRIBUTOR)], 'write', id='the author'),
    ],
)
def test_only_a_maintainers_approval_of_the_head_counts(approvals: list[review_gates.Review], author_permission: str):
    github = locked_pr(*approvals, author_permission=author_permission)
    assert compliance(github).failures == [NEEDS_APPROVAL]


def test_a_maintainers_later_request_for_changes_withdraws_their_approval():
    github = locked_pr(approval(), approval(COMPLIANCE_PUSHED_AT + timedelta(minutes=10), state='CHANGES_REQUESTED'))
    assert compliance(github).failures == [NEEDS_APPROVAL]


def test_dismissing_a_maintainers_latest_approval_withdraws_their_earlier_one():
    github = locked_pr(approval(), approval(COMPLIANCE_PUSHED_AT + timedelta(minutes=10), state='DISMISSED'))
    assert compliance(github).failures == [NEEDS_APPROVAL]


@pytest.mark.parametrize(
    ('at', 'events'),
    [
        pytest.param(COMPLIANCE_PUSHED_AT - timedelta(minutes=5), [], id='approved before the push'),
        pytest.param(
            COMPLIANCE_PUSHED_AT + timedelta(minutes=5),
            [
                review_gates.IssueEvent(
                    event='head_ref_force_pushed', created_at=COMPLIANCE_PUSHED_AT + timedelta(minutes=10)
                )
            ],
            id='a force push after the approval',
        ),
    ],
)
def test_an_approval_from_before_the_head_doesnt_count(at: datetime, events: list[review_gates.IssueEvent]):
    """GitHub can move an earlier review's `commit_id` to the head on a push, so the approval must postdate the head."""
    failures = compliance(locked_pr(approval(at), events=events)).failures
    assert failures == [
        'Changes compliance-locked tests/models/test_claude_agent_compliance.py: '
        "its approval predates the head's last push; a maintainer approves the head again."
    ]


def test_a_head_the_activity_log_shows_no_push_of_fails_closed():
    failures = compliance(locked_pr(approval(), pushed=None)).failures
    assert failures == [
        'Changes compliance-locked tests/models/test_claude_agent_compliance.py: '
        "the repository activity log shows no push of this PR's head."
    ]


def test_an_approval_from_before_the_branch_returned_to_the_head_doesnt_count():
    """The newest push of the head dates it, so leaving the head and fast-forwarding back needs a new approval."""
    maintainer = review_gates.ReviewUser(id=5, login='contributor', type='User')
    pushes = [
        push(OLD_HEAD, HEAD, maintainer, COMPLIANCE_PUSHED_AT + timedelta(minutes=10)),
        push(HEAD, OLD_HEAD, maintainer, COMPLIANCE_PUSHED_AT + timedelta(minutes=8)),
        push(review_gates.NO_COMMIT, HEAD, maintainer, COMPLIANCE_PUSHED_AT),
    ]
    failures = compliance(locked_pr(approval(), pushes=pushes)).failures
    assert failures == [
        'Changes compliance-locked tests/models/test_claude_agent_compliance.py: '
        "its approval predates the head's last push; a maintainer approves the head again."
    ]


def locked_carried_pull(*approvals: review_gates.Review) -> ReviewGitHub:
    return queued_pull(
        author=(CONTRIBUTOR.login, 'User'),
        author_permission='read',
        files=[LOCKED.filename],
        current_reviews=[review(), *approvals],
    )


def test_merge_group_passes_the_compliance_lock_for_a_carried_pull_request_a_maintainer_approved():
    assert carried_statuses(locked_carried_pull(approval())) == {
        'douwebot': 'success',
        'compliance': 'success',
        'dispositions': 'success',
        'github-dir': 'success',
        'cooldown': 'success',
    }


def test_merge_group_fails_the_compliance_lock_for_a_carried_pull_request_whose_approval_was_dismissed():
    """The admission status can predate the dismissal, so the merge group judges the approval live."""
    dismissed = approval(COMPLIANCE_PUSHED_AT + timedelta(minutes=10), state='DISMISSED')
    assert carried_statuses(locked_carried_pull(approval(), dismissed)) == {
        'douwebot': 'success',
        'compliance': 'failure',
        'dispositions': 'success',
        'github-dir': 'success',
        'cooldown': 'success',
    }


def test_merge_group_judges_the_compliance_lock_on_the_files_of_a_head_pushed_while_it_reads(
    monkeypatch: pytest.MonkeyPatch,
):
    """A push during the reads can add a locked file, so the files are read again for the new head."""
    carried = queued_pull()
    new_head = 'c' * 40
    reads = 0
    read_reviews = carried.reviews

    def reviews() -> list[review_gates.Review]:
        nonlocal reads
        reads += 1
        if reads == 1:
            carried.head = new_head
            carried.files = [LOCKED]
            carried.trees[new_head] = {}
        return read_reviews()

    monkeypatch.setattr(carried, 'reviews', reviews)
    github = merge_group_with(carried)
    review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP})
    assert merge_group_statuses(github)['compliance'] == 'failure'


def test_the_lock_covers_the_compliance_tests_and_itself():
    assert compliance_lock.LOCKED_PATHS == {
        'tests/models/test_claude_agent_compliance.py',
        'tests/models/claude_code_fake.py',
        '.github/scripts/compliance_lock.py',
    }
    owners = (Path(__file__).parents[1] / 'CODEOWNERS').read_text()
    for path in compliance_lock.LOCKED_PATHS:
        assert f'/{path} ' in owners, path
    for path in compliance_lock.LOCKED_PATHS:
        assert (Path(__file__).parents[2] / path).is_file(), path


def test_the_gh_client_reads_the_prs_history(monkeypatch: pytest.MonkeyPatch):
    responses = {
        'repos/o/r/issues/7/events?per_page=100': [
            [
                {'event': 'labeled', 'actor': None, 'created_at': '2026-11-26T12:00:00Z', 'label': {'name': 'x'}},
                {'event': 'head_ref_force_pushed', 'actor': None, 'created_at': '2026-11-26T12:01:00Z'},
            ]
        ],
    }

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert args[:4] == ['gh', 'api', '--paginate', '--slurp']
        return subprocess.CompletedProcess(args, 0, json.dumps(responses[args[-1]]), '')

    monkeypatch.setattr(pr_gates.subprocess, 'run', fake_run)
    client = review_gates.ReviewGhCli('o/r', 7, 'status-token')
    assert [event.event for event in client.issue_events()] == ['labeled', 'head_ref_force_pushed']


PYPROJECT = 'pyproject.toml'
EARLIER = '2026-12-02T00:00:00Z'
LATER = '2026-12-09T00:00:00Z'


def pyproject(exclude_newer: str | None = '7 days', **packages: str | bool) -> str:
    """A `pyproject.toml` with uv's cooldown keys; `__` in a keyword stands for a hyphen in a package name."""
    lines = ['[project]', 'name = "x"', '[tool.uv]']
    if exclude_newer is not None:
        lines.append(f'exclude-newer = {json.dumps(exclude_newer)}')
    if packages:
        lines.append('[tool.uv.exclude-newer-package]')
        lines += [f'{name.replace("__", "-")} = {json.dumps(cutoff)}' for name, cutoff in packages.items()]
    return '\n'.join(lines)


def cooldown_github(
    base: str | None,
    head: str | None,
    *,
    path: str = PYPROJECT,
    status: str | None = None,
    reviews: list[review_gates.Review] | None = None,
    author: review_gates.ReviewUser = WRITER,
    pushes: list[review_gates.Push] | None = None,
    pushed: dict[str, str | None] | None = None,
    extra: dict[tuple[str, str], str] | None = None,
    patch: str | None = None,
) -> ReviewGitHub:
    """A pull request by a maintainer that changes `path` from `base` to `head` text, at the base and at the head."""
    texts = {(path, commit): text for commit, text in {OLD_HEAD: base, HEAD: head, **(pushed or {})}.items() if text}
    texts |= extra or {}
    return ReviewGitHub(
        author=(author.login, 'User'),
        author_permission='write',
        writers={MAINTAINER.login, WRITER.login, author.login},
        files=[ChangedFile(filename=path, status=status, patch=patch)],
        texts=texts,
        pushes=pushes,
        current_reviews=[review(user=MAINTAINER)] if reviews is None else reviews,
    )


@pytest.mark.parametrize(
    ('base', 'head', 'triggers'),
    [
        (pyproject(), pyproject(termflow__md=LATER), True),
        (pyproject(termflow__md=EARLIER), pyproject(termflow__md=LATER), True),
        (pyproject(termflow__md=LATER), pyproject(termflow__md=EARLIER), False),
        (pyproject(termflow__md=EARLIER), pyproject(termflow__md=False), True),
        (pyproject(termflow__md=False), pyproject(termflow__md=EARLIER), False),
        (pyproject(termflow__md=EARLIER), pyproject(), False),
        (pyproject(termflow__md=EARLIER), pyproject(termflow__md=EARLIER, logfire=False), True),
        (pyproject(termflow__md=EARLIER), pyproject(termflow__md=EARLIER), False),
        (pyproject('7 days'), pyproject('1 day'), True),
        (pyproject('7 days'), pyproject('P1D'), True),
        (pyproject('7 days'), pyproject('2 weeks'), False),
        (pyproject('7 days'), pyproject('7 days 1 hour'), False),
        (pyproject('7 days'), pyproject(None), True),
        (pyproject(None), pyproject('7 days'), False),
        (pyproject('7 days'), pyproject(EARLIER), True),
        (pyproject('2026-12-02'), pyproject(EARLIER), False),
        (pyproject('2026-12-02'), pyproject(LATER), True),
        (pyproject('7 days'), pyproject('a while'), True),
        # A numeric value is a type uv rejects, so it drops the table and lifts the cooldown: it must never
        # parse as `false` (or as a datetime), whatever the old cutoff was.
        ('[tool.uv]\nexclude-newer = false\n', '[tool.uv]\nexclude-newer = 0\n', True),
        ('[tool.uv]\nexclude-newer = false\n', '[tool.uv]\nexclude-newer = 0.0\n', True),
        ('[tool.uv]\nexclude-newer = false\n', '[tool.uv]\nexclude-newer = 1\n', True),
        ('[tool.uv]\nexclude-newer = false\n', '[tool.uv]\nexclude-newer = 2\n', True),
        (pyproject('7 days'), '[tool.uv]\nexclude-newer = 0\n', True),
        ('[tool.uv]\nexclude-newer = 0\n', '[tool.uv]\nexclude-newer = 0\n', False),
        (
            '[tool.uv]\nexclude-newer-package = { foo = false }\n',
            '[tool.uv]\nexclude-newer-package = { foo = 0 }\n',
            True,
        ),
        (
            '[tool.uv.pip]\nexclude-newer = false\n',
            '[tool.uv.pip]\nexclude-newer = 0.0\n',
            True,
        ),
        ('[tool.uv]\nexclude-newer = false\n', '[tool.uv]\nexclude-newer = ["7 days"]\n', True),
        ('[tool.uv]\nexclude-newer = false\n', '[tool.uv]\nexclude-newer = { days = 7 }\n', True),
        # uv rejects these spellings and then ignores the whole `[tool.uv]` table, which lifts the cooldown.
        (pyproject('7 days'), pyproject('7 Days'), True),
        (pyproject('7 days'), pyproject(' 7 days'), True),
        (pyproject('7 days'), pyproject('2 days 1 week'), True),
        (pyproject('7 days'), pyproject('P'), True),
        (pyproject('7 days'), pyproject('1 day 1 day'), True),
        (pyproject('7 days'), pyproject('P1W'), False),
        (pyproject('7 days'), pyproject('1 wk 1 day'), False),
        # A bare date is read in the machine's time zone, so the old one counts from its earliest instant.
        (pyproject('2025-01-01'), pyproject('2025-01-02T11:59:00Z'), True),
        (pyproject('2025-01-02'), pyproject('2025-01-01T23:00:00Z'), False),
        # Python orders an ISO week date, but uv rejects it and then ignores the whole `[tool.uv]` table.
        (pyproject('2026-12-30'), pyproject('2026-W48-1'), True),
        (pyproject('2026-12-30T00:00:00Z'), pyproject('2026-W48-1T00:00:00Z'), True),
        # A table that uv rejects is caught by the lock comparison, not here: another key's change is no widening.
        (pyproject(), pyproject() + '\nfoo = 1', False),
        (pyproject() + '\nfoo = 1', pyproject() + '\nfoo = 2', False),
        (pyproject() + '\ncompile-bytecode = true', pyproject() + '\ncompile-bytecode = "yes"', False),
        (pyproject(), pyproject() + '\nexclude_newer = "1 second"', False),
        (pyproject(), pyproject() + '\nexclude_newer_package = 1', False),
        (pyproject(), pyproject() + '\n[tool.uv.pip]\nexclude_newer = 1', False),
        (pyproject('2026-12-30T00:00:00Z'), pyproject('2026-11-23T00:00:00.1234567890Z'), True),
        (pyproject('2026-12-30T00:00:00Z'), pyproject('2026-11-23T00:00:00.123456789Z'), False),
        (pyproject() + '\nfoo = 1', pyproject(), False),
        (pyproject() + '\nfoo = 1', pyproject() + '\nfoo = 1', False),
        (
            pyproject() + '\n[tool.uv.pip]\nexclude-newer = "7 days"',
            pyproject() + '\n[tool.uv.pip]\nindex-url = "x"',
            False,
        ),
        (pyproject() + '\n[tool.uv.pip]\nexclude-newer = "7 days"', pyproject(), False),
        # The keys decide, not the text: a reordered table, a comment and an unrelated edit leave the gate alone.
        (
            pyproject(a=EARLIER, b=EARLIER),
            pyproject(b=EARLIER, a=EARLIER) + '\n# exclude-newer-package = { c = false }\n',
            False,
        ),
        # An inline table is the same key under another spelling.
        (pyproject(), pyproject() + '\nexclude-newer-package = { termflow-md = false }', True),
        (pyproject(), '[project]\nname = "x"\n[tool.uv]\nexclude-newer-package = { termflow-md = false }', True),
        (None, pyproject(termflow__md=EARLIER), True),
        (None, '[project]\nname = "x"\n', False),
    ],
    ids=[
        'new-entry',
        'cutoff-later',
        'cutoff-earlier',
        'entry-lifted',
        'entry-restored',
        'entry-removed',
        'entry-added-next-to-existing',
        'entry-unchanged',
        'global-shorter-window',
        'global-iso-shorter-window',
        'global-longer-window',
        'global-longer-sum',
        'global-removed',
        'global-added',
        'global-relative-to-absolute',
        'date-to-earlier-timestamp',
        'date-to-later-timestamp',
        'global-unreadable',
        'global-false-to-zero',
        'global-false-to-zero-float',
        'global-false-to-one',
        'global-false-to-two',
        'global-to-zero',
        'global-zero-unchanged',
        'package-false-to-zero',
        'pip-false-to-zero-float',
        'global-false-to-list',
        'global-false-to-table',
        'global-capitalized-unit',
        'global-leading-space',
        'global-units-out-of-order',
        'global-empty-iso',
        'global-repeated-unit',
        'global-iso-weeks-longer',
        'global-abbreviated-weeks',
        'date-to-timestamp-inside-its-span',
        'date-to-earlier-timestamp-outside-its-span',
        'week-date',
        'week-date-timestamp',
        'unknown-key-added',
        'unknown-key-changed',
        'bad-value',
        'underscore-global',
        'underscore-package-table',
        'underscore-pip',
        'ten-fractional-digits',
        'nine-fractional-digits',
        'unknown-key-removed',
        'unknown-key-unchanged',
        'pip-other-key-added',
        'pip-cutoff-removed',
        'reordered-and-commented',
        'inline-table-added',
        'inline-table-replaces-global-table',
        'new-file-with-entry',
        'new-file-without-entry',
    ],
)
def test_the_cooldown_gate_triggers_on_a_parsed_exemption_that_is_added_or_widened(
    base: str | None, head: str, triggers: bool
) -> None:
    result = verdicts(cooldown_github(base, head, reviews=[]))['cooldown']
    assert bool(result.failures) is triggers
    if not triggers:
        assert result.summary and len(result.summary[0]) <= 140


@pytest.mark.parametrize(
    ('nested', 'triggers'),
    [
        ('[project]\nname = "n"\n[tool.uv]\n', True),
        ('[project]\nname = "n"\n[tool.uv.sources]\n', True),
        ('[project]\nname = "n"\n[tool.ruff]\n', False),
        ('[project]\nname = "n"\n[tool.uv]\nexclude-newer = "30 days"\n', False),
        ('[project]\nname = "n"\n[tool.uv]\nexclude-newer = "1 day"\n', True),
    ],
    ids=['empty-table', 'other-keys-only', 'no-table', 'longer-own-window', 'shorter-own-window'],
)
def test_a_nested_project_that_sets_its_own_uv_table_stops_inheriting_the_cutoffs(nested: str, triggers: bool) -> None:
    """uv skips a `pyproject.toml` with no `[tool.uv]` and reads the nearest parent's, so a table of its own drops that."""
    path = 'sub/pyproject.toml'
    github = cooldown_github(
        '[project]\nname = "n"\n',
        nested,
        path=path,
        reviews=[],
        extra={(PYPROJECT, OLD_HEAD): pyproject(), (PYPROJECT, HEAD): pyproject()},
    )
    assert bool(verdicts(github)['cooldown'].failures) is triggers


@pytest.mark.parametrize(
    ('members', 'exclude', 'triggers'),
    [
        ('["packages/*"]', '[]', False),
        ('["packages/x"]', '[]', False),
        ('["packages/*"]', '["packages/x"]', True),
        ('["other/*"]', '[]', True),
        ('["packages/**"]', '[]', True),
    ],
    ids=['glob', 'named', 'excluded', 'not-listed', 'recursive-glob-unread'],
)
def test_a_workspace_member_uses_the_cutoffs_of_the_workspace_root(members: str, exclude: str, triggers: bool) -> None:
    """uv ignores a member's own `[tool.uv]`, so its later cutoff widens nothing; a directory outside the workspace does."""
    root = pyproject() + f'\n[tool.uv.workspace]\nmembers = {members}\nexclude = {exclude}\n'
    github = cooldown_github(
        '[project]\nname = "n"\n',
        '[project]\nname = "n"\n[tool.uv]\nexclude-newer = "1 day"\n',
        path='packages/x/pyproject.toml',
        reviews=[],
        extra={(PYPROJECT, OLD_HEAD): root, (PYPROJECT, HEAD): root},
    )
    assert bool(verdicts(github)['cooldown'].failures) is triggers


def test_a_long_enclosing_line_costs_nothing_per_matching_line() -> None:
    text = 'x' * 500_000 + ':\n' + ''.join('  a: --exclude-newer\n' for _ in range(20_000))
    github = cooldown_github(text, text + '  b: 1\n', path=COOLDOWN_WORKFLOW, reviews=[])
    started = time.perf_counter()
    assert not verdicts(github)['cooldown'].failures
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize(
    ('before', 'after', 'triggers'),
    [
        ('', '[tool.uv.sources]\nx = { git = "https://example.com/x" }', True),
        ('', '[tool.uv.sources]\nx = { url = "https://example.com/x.whl" }', True),
        ('', '[tool.uv.sources]\nx = { path = "../x" }', True),
        ('', '[tool.uv.sources]\nx = [{ git = "https://example.com/x", marker = "sys_platform == \'linux\'" }]', True),
        (
            '[tool.uv.sources]\nx = { git = "https://example.com/x", rev = "a" }',
            '[tool.uv.sources]\nx = { git = "https://example.com/x", rev = "b" }',
            True,
        ),
        ('', '[tool.uv.sources]\nx = { workspace = true }', False),
        ('', '[tool.uv.sources]\nx = { path = "libs/x" }', False),
        ('', '[tool.uv.sources]\nx = { index = "pytorch" }', False),
        ('[tool.uv.sources]\nx = { git = "https://example.com/x" }', '', False),
        (
            '[tool.uv.sources]\nx = { git = "https://example.com/x" }',
            '[tool.uv.sources]\nx = { git = "https://example.com/x" }',
            False,
        ),
    ],
    ids=[
        'git',
        'url',
        'outside-path',
        'marker-list',
        'rev-changed',
        'workspace',
        'inside-path',
        'index',
        'removed',
        'same',
    ],
)
def test_the_cooldown_gate_judges_a_package_source_outside_the_registry(
    before: str, after: str, triggers: bool
) -> None:
    """A git, URL or out-of-repository source takes its package from where no cutoff applies."""
    github = cooldown_github(pyproject() + '\n' + before, pyproject() + '\n' + after, reviews=[])
    assert bool(verdicts(github)['cooldown'].failures) is triggers


def test_a_script_source_outside_the_registry_triggers() -> None:
    github = cooldown_github(
        script(),
        script('[tool.uv.sources]\nx = { git = "https://example.com/x" }'),
        path=INLINE_SCRIPT,
        reviews=[],
        extra={(PYPROJECT, OLD_HEAD): pyproject(), (PYPROJECT, HEAD): pyproject()},
    )
    assert verdicts(github)['cooldown'].failures


INLINE_SCRIPT = 'src/pydantic_ai_harness/scripts/gh_aw_engine_lock.py'


def script(inline: str = '') -> str:
    """A PEP 723 script whose inline metadata carries the lines of `inline` after its `dependencies`."""
    metadata = ['requires-python = ">=3.11"', 'dependencies = []', *inline.splitlines()]
    return '\n'.join(['# /// script', *(f'# {line}'.rstrip() for line in metadata), '# ///', 'print(1)', ''])


@pytest.mark.parametrize(
    ('base', 'head', 'triggers'),
    [
        (script(), script('[tool.uv]\nexclude-newer-package = { pyyaml = false }'), True),
        (script(), script('[tool.uv]\nexclude-newer = "2099-01-01"'), True),
        (script(), script('[tool.uv]\nexclude-newer = false'), True),
        (script(), script('[tool.uv]\nexclude-newer = "30 days"'), False),
        (script('[tool.uv]\nexclude-newer = false'), script('[tool.uv]\nexclude-newer = "30 days"'), False),
        (script(), script() + 'print(2)\n', False),
        (script(), 'print(1)\n', False),
        ('print(1)\n', script('[tool.uv]\nexclude-newer-package = { pyyaml = false }'), True),
        (script(), script('[tool.uv]\nfoo = 1'), False),
        (script(), '# /// other\n' + script('[tool.uv]\nexclude-newer = "2099-01-01"'), True),
        (
            script().replace('\n', '\r\n'),
            script('[tool.uv]\nexclude-newer-package = { pyyaml = false }').replace('\n', '\r\n'),
            True,
        ),
    ],
    ids=[
        'package-lifted',
        'later-global',
        'global-disabled',
        'longer-global',
        'restored',
        'body-only',
        'block-removed',
        'block-added',
        'unknown-key',
        'after-another-block-type',
        'crlf',
    ],
)
def test_the_cooldown_gate_judges_the_inline_metadata_of_a_script_that_ci_runs(
    base: str, head: str, triggers: bool
) -> None:
    """An inline `[tool.uv]` overrides the root's cutoffs key by key for `uv run --script`."""
    github = cooldown_github(
        base,
        head,
        path=INLINE_SCRIPT,
        reviews=[],
        extra={(PYPROJECT, OLD_HEAD): pyproject(), (PYPROJECT, HEAD): pyproject()},
    )
    assert bool(verdicts(github)['cooldown'].failures) is triggers


def test_a_script_with_two_metadata_blocks_is_unreadable() -> None:
    github = cooldown_github(script(), script() + script(), path=INLINE_SCRIPT, reviews=[])
    with pytest.raises(GateError, match='Cannot read the dependency cooldown keys'):
        verdicts(github)


def test_repeated_script_headers_are_read_in_linear_time() -> None:
    text = '# /// script\n# x\n' * 200_000
    github = cooldown_github(text, text + 'print(2)\n', path=INLINE_SCRIPT, reviews=[])
    started = time.perf_counter()
    assert not verdicts(github)['cooldown'].failures
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize('cutoff', ['"not-a-cutoff"', 'true'])
def test_an_exempt_package_given_a_value_uv_rejects_triggers(cutoff: str) -> None:
    """uv drops the whole `[tool.uv]` table for the bad value, which lifts the global cutoff."""
    base = '[exclude-newer-package]\nxx = false'
    head = f'[exclude-newer-package]\nxx = {cutoff}'
    assert verdicts(cooldown_github(base, head, path='uv.toml', reviews=[]))['cooldown'].failures


COOLDOWN_WORKFLOW = '.github/workflows/ci.yml'


@pytest.mark.parametrize(
    ('patch', 'triggers'),
    [
        ('@@ -1,2 +1,3 @@\n run: uv lock\n+run: uv lock --exclude-newer-package foo=2026-12-01', True),
        ('@@ -1,2 +1,3 @@\n env:\n+  UV_EXCLUDE_NEWER: "2026-12-01"', True),
        ('@@ -1,2 +1,3 @@\n-  UV_EXCLUDE_NEWER_PACKAGE: foo=2026-12-01', True),
        ("@@ -1 +1 @@\n-sed -i '/exclude-newer/d' pyproject.toml\n+sed -i '/Exclude_Newer/d' pyproject.toml", True),
        ("@@ -1,2 +1,3 @@\n+import re; text = re.sub(r'exclude-newer.*', '', text)", True),
        ('@@ -3,3 +3,4 @@\n # exclude-newer stays\n+run: uv lock', False),
        ('@@ -1 +1 @@\n-run: uv sync\n+run: uv sync --locked', False),
        ('@@ -1 +1 @@\n+run: uv lock --no-config', True),
        ('@@ -1,2 +1,3 @@\n env:\n+  UV_NO_CONFIG: 1', True),
        ('@@ -1 +1 @@\n+run: uv sync --config-file /tmp/uv.toml', True),
        ('@@ -1,2 +1,3 @@\n env:\n+  UV_CONFIG_FILE: /tmp/uv.toml', True),
        ('@@ -1 +1 @@\n+run: uvx ruff check', False),
    ],
    ids=[
        'flag',
        'env',
        'removed-env',
        'canary-rewrite',
        'script-rewrite',
        'context-line',
        'unrelated',
        'no-config-flag',
        'no-config-env',
        'config-file-flag',
        'config-file-env',
        'uvx',
    ],
)
def test_the_cooldown_gate_triggers_on_a_changed_line_that_mentions_the_settings_under_dot_github(
    patch: str, triggers: bool
) -> None:
    github = cooldown_github('run: uv lock', 'run: uv lock', path=COOLDOWN_WORKFLOW, patch=patch, reviews=[])
    result = verdicts(github)['cooldown']
    assert bool(result.failures) is triggers
    if triggers:
        assert result.failures[0].startswith(
            f'Adds or widens a cooldown exemption ({COOLDOWN_WORKFLOW}: a line that mentions the cooldown settings)'
        )


@pytest.mark.parametrize(
    ('base', 'head', 'triggers'),
    [
        ('run: uv lock', 'run: uv lock --exclude-newer 0', True),
        ('run: uv lock --exclude-newer 0', 'run: uv lock', True),
        ('run: uv lock --exclude-newer 0', 'run: uv lock --exclude-newer 0', False),
        ('run: uv lock', 'run: uv sync', False),
    ],
)
def test_without_a_diff_the_cooldown_gate_compares_the_lines_that_mention_the_settings(
    base: str, head: str, triggers: bool
) -> None:
    github = cooldown_github(base, head, path=COOLDOWN_WORKFLOW, reviews=[])
    assert bool(verdicts(github)['cooldown'].failures) is triggers


def test_the_cooldown_gate_matches_the_text_of_the_makefile_that_ci_runs() -> None:
    patch = '@@ -1 +1 @@\n+\tUV_NO_CONFIG=1 uv sync'
    assert verdicts(cooldown_github('x', 'y', path='Makefile', patch=patch, reviews=[]))['cooldown'].failures
    other = cooldown_github('x', 'y', path='docs/Makefile', patch=patch, reviews=[])
    assert not verdicts(other)['cooldown'].failures


def jobs_text(line_in: str, line: str = 'UV_NO_CONFIG: 1') -> str:
    """A workflow with the same environment in two jobs, `line` in the one named `line_in`."""
    body = ''.join(f'  {job}:\n    env:\n      {line if job == line_in else "OTHER: 1"}\n' for job in ('a', 'b'))
    return 'jobs:\n' + body


def test_a_line_moved_to_another_job_counts_as_a_change_without_a_diff() -> None:
    assert verdicts(cooldown_github(jobs_text('a'), jobs_text('b'), path=COOLDOWN_WORKFLOW, reviews=[]))[
        'cooldown'
    ].failures
    unchanged = cooldown_github(jobs_text('a'), jobs_text('a'), path=COOLDOWN_WORKFLOW, reviews=[])
    assert not verdicts(unchanged)['cooldown'].failures


def test_the_pusher_who_moved_a_line_to_another_job_cannot_approve_it() -> None:
    pushes = [push(BRANCHED, HEAD, MAINTAINER), push(NO_COMMIT, BRANCHED, WRITER)]
    github = cooldown_github(
        jobs_text('a'),
        jobs_text('b'),
        path=COOLDOWN_WORKFLOW,
        pushes=pushes,
        pushed={BRANCHED: jobs_text('a')},
        patch='@@ -1 +1 @@\n-      UV_NO_CONFIG: 1\n+      UV_NO_CONFIG: 1',
    )
    assert 'must not be @maintainer' in verdicts(github)['cooldown'].failures[1]


@pytest.mark.parametrize(('line', 'triggers'), [('UV_NO_CONFIG: 1', True), ('OTHER: 1', False)])
def test_a_pure_rename_of_a_file_holding_a_matched_line_triggers_the_cooldown_gate(line: str, triggers: bool) -> None:
    github = cooldown_github(None, jobs_text('a', line), path=COOLDOWN_WORKFLOW, reviews=[])
    github.files = [ChangedFile(filename=COOLDOWN_WORKFLOW, previous_filename='docs/ci.yml', status='renamed')]
    github.texts[('docs/ci.yml', OLD_HEAD)] = jobs_text('a', line)
    assert bool(verdicts(github)['cooldown'].failures) is triggers


def test_a_push_to_a_workflow_that_a_later_push_renamed_still_excludes_its_pusher() -> None:
    pushed_line = jobs_text('a')
    pushes = [push(BRANCHED, HEAD, WRITER), push(PUSHED, BRANCHED, MAINTAINER), push(NO_COMMIT, PUSHED, WRITER)]
    github = cooldown_github(
        None, pushed_line, path=COOLDOWN_WORKFLOW, pushes=pushes, reviews=[review(user=MAINTAINER)]
    )
    github.files = [
        ChangedFile(
            filename=COOLDOWN_WORKFLOW,
            previous_filename='docs/ci.yml',
            status='renamed',
            patch='@@ -1 +1 @@\n+      UV_NO_CONFIG: 1',
        )
    ]
    github.texts |= {
        ('docs/ci.yml', OLD_HEAD): jobs_text('a', 'OTHER: 1'),
        ('docs/ci.yml', PUSHED): jobs_text('a', 'OTHER: 1'),
        ('docs/ci.yml', BRANCHED): pushed_line,
    }
    assert 'must not be @maintainer' in verdicts(github)['cooldown'].failures[1]


STEPS_BEFORE = 'steps:\n  - uses: x\n    env:\n      UV_NO_CONFIG: 1\n'
STEPS_AFTER = 'steps:\n  - name: release\n    run: echo hi\n    env:\n      UV_NO_CONFIG: 1\n'


@pytest.mark.parametrize(
    ('base', 'head', 'patch'),
    [
        # Inserted lines re-parent an unchanged line into another step.
        (
            STEPS_BEFORE,
            STEPS_AFTER,
            '@@ -1,4 +1,5 @@\n steps:\n-  - uses: x\n+  - name: release\n+    run: echo hi\n     env:\n',
        ),
        # A diff that keeps the moved line as context and moves its neighbours instead.
        (jobs_text('a'), jobs_text('b'), '@@ -1,3 +1,3 @@\n-      OTHER: 1\n+      OTHER: 2\n       UV_NO_CONFIG: 1\n'),
    ],
    ids=['re-parented', 'context-move'],
)
def test_a_matched_line_that_a_diff_leaves_as_context_but_moves_triggers_the_cooldown_gate(
    base: str, head: str, patch: str
) -> None:
    github = cooldown_github(base, head, path=COOLDOWN_WORKFLOW, patch=patch, reviews=[])
    assert verdicts(github)['cooldown'].failures


def test_a_push_to_a_workflow_that_a_later_push_renamed_from_a_path_the_head_never_had_excludes_its_pusher() -> None:
    """One pusher created `tmp.yml`, another renamed it: only the head's renames name the intermediate path."""
    pushes = [push(BRANCHED, HEAD, WRITER), push(NO_COMMIT, BRANCHED, MAINTAINER)]
    github = cooldown_github(
        None,
        jobs_text('a'),
        path=COOLDOWN_WORKFLOW,
        pushes=pushes,
        reviews=[review(user=MAINTAINER)],
        patch='@@ -0,0 +1 @@\n+      UV_NO_CONFIG: 1',
    )
    github.texts[('.github/workflows/tmp.yml', BRANCHED)] = jobs_text('a')
    github.renamed[BRANCHED, HEAD] = {COOLDOWN_WORKFLOW: '.github/workflows/tmp.yml'}
    assert 'must not be @maintainer' in verdicts(github)['cooldown'].failures[1]


def test_a_push_that_git_cannot_compare_with_the_head_counts_as_a_change_to_the_keys() -> None:
    """A merge that brought 100 files or more hides the rename that followed the push of `tmp.yml`."""
    pushes = [push(BRANCHED, HEAD, WRITER), push(NO_COMMIT, BRANCHED, MAINTAINER)]
    github = cooldown_github(
        None,
        jobs_text('a'),
        path=COOLDOWN_WORKFLOW,
        pushes=pushes,
        reviews=[review(user=MAINTAINER)],
        patch='@@ -0,0 +1 @@\n+      UV_NO_CONFIG: 1',
    )
    github.renamed[BRANCHED, HEAD] = None
    assert 'must not be @maintainer' in verdicts(github)['cooldown'].failures[1]


def test_a_force_pushed_history_still_passes_with_an_approval_from_an_account_that_did_not_push() -> None:
    pushes = [push(BRANCHED, HEAD, WRITER), push(NO_COMMIT, BRANCHED, WRITER)]
    github = cooldown_github(
        None, jobs_text('a'), path=COOLDOWN_WORKFLOW, pushes=pushes, patch='@@ -0,0 +1 @@\n+      UV_NO_CONFIG: 1'
    )
    github.renamed[BRANCHED, HEAD] = None
    assert not verdicts(github)['cooldown'].failures


def test_a_push_to_a_pyproject_that_a_later_push_moved_to_another_directory_excludes_its_pusher() -> None:
    pushes = [push(BRANCHED, HEAD, WRITER), push(NO_COMMIT, BRANCHED, MAINTAINER)]
    github = cooldown_github(None, WIDENED, path='new/pyproject.toml', pushes=pushes, reviews=[review(user=MAINTAINER)])
    github.texts[('tmp/pyproject.toml', BRANCHED)] = WIDENED
    github.renamed[BRANCHED, HEAD] = {'new/pyproject.toml': 'tmp/pyproject.toml'}
    assert 'must not be @maintainer' in verdicts(github)['cooldown'].failures[1]


@pytest.mark.parametrize('path', sorted(review_gates.GATE_FILES))
def test_the_cooldown_gate_does_not_judge_its_own_code_tests_or_documentation(path: str) -> None:
    github = cooldown_github('', '', path=path, patch='@@ -1 +1 @@\n+exclude-newer = 1', reviews=[])
    assert not verdicts(github)['cooldown'].failures


def test_a_second_maintainer_approves_a_line_that_mentions_the_settings() -> None:
    github = cooldown_github(
        'x', 'uv lock --exclude-newer 0', path=COOLDOWN_WORKFLOW, patch='@@ -1 +1 @@\n+--exclude-newer 0'
    )
    assert verdicts(github)['cooldown'].summary == [
        f'Adds or widens a cooldown exemption ({COOLDOWN_WORKFLOW}: a line that mentions the cooldown settings); approved by @maintainer.'
    ]


RUNNER_LOCK_TEXT = """version = 1

[options]
exclude-newer = "0001-01-01T00:00:00Z"
exclude-newer-span = "{span}"

[options.exclude-newer-package]
{packages}
"""


def runner_lock(span: str = 'P7D', **packages: str | bool) -> str:
    entries = '\n'.join(f'{name} = {json.dumps(cutoff)}' for name, cutoff in packages.items())
    return RUNNER_LOCK_TEXT.format(span=span, packages=entries)


@pytest.mark.parametrize(
    ('base', 'head', 'triggers'),
    [
        (runner_lock(), runner_lock(boxd=LATER), True),
        (runner_lock(boxd=EARLIER), runner_lock(boxd=False), True),
        (runner_lock(boxd=EARLIER), runner_lock(boxd=LATER), True),
        (runner_lock('P7D'), runner_lock('P1D'), True),
        (runner_lock(boxd=LATER), runner_lock(boxd=EARLIER), False),
        (runner_lock(boxd=EARLIER), runner_lock(), False),
        (runner_lock(boxd=EARLIER), runner_lock(boxd=EARLIER), False),
    ],
)
def test_the_cooldown_gate_judges_the_options_of_the_runner_lockfile(base: str, head: str, triggers: bool) -> None:
    github = cooldown_github(base, head, path=review_gates.RUNNER_LOCK, patch='@@ -1 +1 @@\n+exclude-newer', reviews=[])
    assert bool(verdicts(github)['cooldown'].failures) is triggers


def test_every_script_with_inline_metadata_is_judged_by_the_cooldown_gate() -> None:
    root = Path(__file__).resolve().parents[2]
    found = subprocess.run(
        ['git', 'grep', '-l', '-z', '-e', '^# /// script[[:space:]]*$'],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    # `git grep` exits 1 when nothing matches; any other status is a failed run, not an empty result.
    assert found.returncode in {0, 1}, found.stderr
    with_metadata = {path for path in found.stdout.split('\0') if path and not path.endswith('.md')}
    assert with_metadata == review_gates.COOLDOWN_SCRIPTS


def test_the_cooldown_gate_reads_a_pyproject_at_any_depth_and_passes_other_files() -> None:
    nested = 'packages/x/pyproject.toml'
    assert verdicts(cooldown_github(pyproject(), pyproject(a=False), path=nested, reviews=[]))['cooldown'].failures
    other = cooldown_github(pyproject(), pyproject(a=False), path='docs/pyproject.toml.md', reviews=[])
    assert verdicts(other)['cooldown'].summary == ['No file adds or widens a dependency cooldown exemption.']
    assert not verdicts(other)['cooldown'].failures


@pytest.mark.parametrize('commit', [OLD_HEAD, HEAD], ids=['base', 'head'])
def test_a_symlinked_cooldown_file_fails_the_cooldown_gate(commit: str) -> None:
    github = cooldown_github(pyproject(), pyproject(), reviews=[])
    github.symlinks.add((PYPROJECT, commit))
    with pytest.raises(GateError, match='is a symbolic link'):
        verdicts(github)


def test_gh_cli_is_symlink_reads_the_type_of_the_entry_in_its_directory_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listings = {
        'repos/o/r/contents/pkg%20x?ref=abc': [{'name': 'uv.toml', 'type': 'symlink'}, {'name': 'a', 'type': 'file'}],
        'repos/o/r/contents?ref=abc': [{'name': 'uv.toml', 'type': 'file'}],
        'repos/o/r/contents/big?ref=abc': [{'name': f'f{n}', 'type': 'file'} for n in range(1000)],
    }

    def fake_api(self: review_gates.ReviewGhCli, *args: str, **_: object) -> str:
        if args[-1] == 'repos/o/r/contents/bad?ref=abc':
            raise GateError('HTTP 404: No commit found for the ref abc')
        if args[-1] not in listings:
            raise GateError('HTTP 404')
        return json.dumps(listings[args[-1]])

    monkeypatch.setattr(review_gates.ReviewGhCli, '_api', fake_api)
    github = review_gates.ReviewGhCli('o/r', 1, 'status-token', None)
    assert github.is_symlink('pkg x/uv.toml', 'abc')
    assert not github.is_symlink('pkg x/a', 'abc')
    assert not github.is_symlink('uv.toml', 'abc')
    assert not github.is_symlink('gone/uv.toml', 'abc')
    with pytest.raises(GateError, match='No commit found'):
        github.is_symlink('bad/uv.toml', 'abc')
    with pytest.raises(GateError, match='lists 1000 entries or more'):
        github.is_symlink('big/uv.toml', 'abc')


def test_moving_a_file_away_removes_the_cutoffs_of_its_old_directory() -> None:
    github = cooldown_github(None, pyproject(a=False), path='new/pyproject.toml', reviews=[])
    github.files = [
        ChangedFile(filename='new/pyproject.toml', previous_filename='old/pyproject.toml', status='renamed')
    ]
    github.texts[('old/pyproject.toml', OLD_HEAD)] = pyproject(a=False)
    result = verdicts(github)['cooldown']
    assert result.failures[0].startswith('Adds or widens a cooldown exemption (old/: `global exclude-newer`)')


def test_the_cooldown_gate_passes_a_deleted_pyproject_and_fails_closed_on_a_missing_or_unreadable_head() -> None:
    assert not verdicts(cooldown_github(pyproject(None, a=False), None, status='removed', reviews=[]))[
        'cooldown'
    ].failures
    # Deleting a file that sets the global cutoff removes it.
    assert verdicts(cooldown_github(pyproject(), None, status='removed', reviews=[]))['cooldown'].failures
    with pytest.raises(GateError, match=re.escape('Cannot read pyproject.toml at the head')):
        verdicts(cooldown_github(pyproject(), None, reviews=[]))
    with pytest.raises(
        GateError, match=re.escape('Cannot read the dependency cooldown keys of pyproject.toml: TOMLDecodeError')
    ):
        verdicts(cooldown_github(pyproject(), 'not = [toml', reviews=[]))
    with pytest.raises(GateError, match='ValidationError'):
        verdicts(cooldown_github(pyproject(), '[tool.uv]\nexclude-newer-package = 3', reviews=[]))


WIDENED = pyproject(termflow__md=LATER)


def test_a_second_maintainer_approval_on_the_current_head_passes_the_cooldown_gate() -> None:
    result = verdicts(cooldown_github(pyproject(), WIDENED))['cooldown']
    assert not result.failures
    assert result.summary == ['Adds or widens a cooldown exemption (./: `termflow-md`); approved by @maintainer.']


def test_a_widened_exemption_without_an_approval_fails_the_cooldown_gate() -> None:
    failures = verdicts(cooldown_github(pyproject(), WIDENED, reviews=[]))['cooldown'].failures
    assert failures == [
        "Adds or widens a cooldown exemption (./: `termflow-md`): needs another maintainer's approval of this head.",
        'The approver needs write access and must not be @writer, the author or an account that pushed a change to these keys.',
    ]


@pytest.mark.parametrize(
    'reviews',
    [
        [review(user=WRITER)],
        [review(user=MAINTAINER, head=OLD_HEAD)],
        [review(user=STRANGER)],
        [review(user=APP)],
        [review(user=MAINTAINER, state='COMMENTED')],
        [review(1, user=MAINTAINER), review(2, user=MAINTAINER, state='CHANGES_REQUESTED')],
        [review(1, user=MAINTAINER), review(2, user=MAINTAINER, state='DISMISSED')],
    ],
    ids=['author', 'older-head', 'non-maintainer', 'app', 'comment-only', 'changes-requested-later', 'dismissed'],
)
def test_no_other_review_passes_the_cooldown_gate(reviews: list[review_gates.Review]) -> None:
    assert verdicts(cooldown_github(pyproject(), WIDENED, reviews=reviews))['cooldown'].failures


def test_a_later_approval_replaces_the_same_reviewers_earlier_change_request() -> None:
    reviews = [review(1, user=MAINTAINER, state='CHANGES_REQUESTED'), review(2, user=MAINTAINER)]
    assert not verdicts(cooldown_github(pyproject(), WIDENED, reviews=reviews))['cooldown'].failures


def test_an_account_that_pushed_a_change_to_the_keys_cannot_approve_them() -> None:
    pushes = [push(BRANCHED, HEAD, MAINTAINER), push(NO_COMMIT, BRANCHED, WRITER)]
    kept = pyproject(termflow__md=EARLIER)
    github = cooldown_github(pyproject(), WIDENED, pushes=pushes, pushed={BRANCHED: kept})
    assert verdicts(github)['cooldown'].failures
    assert 'must not be @maintainer, @writer' in verdicts(github)['cooldown'].failures[1]
    # Another maintainer's approval still counts.
    github.current_reviews = [review(user=review_gates.ReviewUser(id=17, login='second', type='User'))]
    github.writers.add('second')
    assert not verdicts(github)['cooldown'].failures


def test_an_account_that_pushed_other_changes_may_approve_the_cooldown_gate() -> None:
    pushes = [push(BRANCHED, HEAD, MAINTAINER), push(NO_COMMIT, BRANCHED, WRITER)]
    github = cooldown_github(pyproject(), WIDENED, pushes=pushes, pushed={BRANCHED: WIDENED})
    assert not verdicts(github)['cooldown'].failures


def test_an_untraced_branch_fails_the_cooldown_gate() -> None:
    github = cooldown_github(pyproject(), WIDENED, pushes=[push(BRANCHED, HEAD, WRITER)])
    assert verdicts(github)['cooldown'].failures == [
        'The repository activity log does not trace this branch back to its base, so its pushers are unknown.'
    ]


def test_a_merge_group_judges_the_cooldown_gate_on_each_carried_pull_request() -> None:
    """A status from admission was judged against the base the pull request had then; the queue's base decides now."""
    carried = queued_pull(author=(WRITER.login, 'User'), current_reviews=[])
    carried.writers = {MAINTAINER.login, WRITER.login}
    carried.files = [ChangedFile(filename=PYPROJECT)]
    carried.texts = {(PYPROJECT, OLD_HEAD): pyproject(), (PYPROJECT, HEAD): WIDENED}
    github = ReviewGitHub(
        queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, OLD_HEAD, 7)]),
        queued={7: carried},
    )
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['cooldown'] == 'failure'
    carried.current_reviews = [review(user=MAINTAINER)]
    github = ReviewGitHub(
        queue=review_gates.MergeQueue(base_head=OLD_HEAD, entries=[queue_entry(GROUP, OLD_HEAD, 7)]),
        queued={7: carried},
    )
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['cooldown'] == 'success'


def test_a_merge_group_fails_the_cooldown_gate_of_a_pull_request_that_no_longer_targets_the_queue_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    carried = queued_pull(author=(WRITER.login, 'User'), current_reviews=[review(user=MAINTAINER)])
    carried.writers = {MAINTAINER.login, WRITER.login}
    carried.files = [ChangedFile(filename=PYPROJECT)]
    carried.texts = {(PYPROJECT, OLD_HEAD): pyproject(), (PYPROJECT, HEAD): pyproject()}
    original = carried.pull_request()
    retargeted = original.model_copy(update={'base': original.base.model_copy(update={'ref': 'release'})})
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['cooldown'] == 'success'
    monkeypatch.setattr(carried, 'pull_request', lambda: retargeted)
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['cooldown'] == 'failure'


def test_a_uv_toml_sets_the_same_cutoffs_as_a_pyproject() -> None:
    """uv reads `uv.toml` ahead of `pyproject.toml`, so an exemption there skips no review."""
    base, head = '[exclude-newer-package]\nxx = "2026-12-02T00:00:00Z"', '[exclude-newer-package]\nxx = false'
    assert verdicts(cooldown_github(base, head, path='uv.toml', reviews=[]))['cooldown'].failures
    assert not verdicts(cooldown_github(base, base, path='uv.toml', reviews=[]))['cooldown'].failures


def test_a_global_cutoff_of_false_disables_the_cooldown() -> None:
    github = cooldown_github('[tool.uv]\nexclude-newer = "7 days"', '[tool.uv]\nexclude-newer = false', reviews=[])
    assert verdicts(github)['cooldown'].failures


def test_an_unreadable_pushed_state_counts_as_a_change_and_excludes_its_pusher() -> None:
    """A commit with merge-conflict markers must not fail the other gates; its pusher cannot approve."""
    pushes = [push(BRANCHED, HEAD, WRITER), push(NO_COMMIT, BRANCHED, MAINTAINER)]
    github = cooldown_github(pyproject(), WIDENED, pushes=pushes, pushed={BRANCHED: '<<<<<<< HEAD\n[tool.uv'})
    assert verdicts(github)['cooldown'].failures
    github.current_reviews = [review(user=review_gates.ReviewUser(id=17, login='second', type='User'))]
    github.writers.add('second')
    assert not verdicts(github)['cooldown'].failures


def test_a_renamed_file_keeps_the_pusher_who_wrote_the_exemption_at_its_old_path() -> None:
    pushes = [push(BRANCHED, HEAD, WRITER), push(NO_COMMIT, BRANCHED, MAINTAINER)]
    github = cooldown_github(None, WIDENED, path='new/pyproject.toml', pushes=pushes, reviews=[review(user=MAINTAINER)])
    github.files = [
        ChangedFile(filename='new/pyproject.toml', previous_filename='old/pyproject.toml', status='renamed')
    ]
    github.texts[('old/pyproject.toml', OLD_HEAD)] = pyproject()
    github.texts[('old/pyproject.toml', BRANCHED)] = WIDENED
    assert verdicts(github)['cooldown'].failures


def test_a_respelled_package_name_keeps_the_pusher_who_wrote_the_exemption() -> None:
    """uv keys a package by its normalized name, so `termflow_md` and `termflow-md` are one entry."""
    pushes = [push(BRANCHED, HEAD, WRITER), push(NO_COMMIT, BRANCHED, MAINTAINER)]
    github = cooldown_github(
        pyproject(), pyproject(termflow__md=LATER), pushes=pushes, pushed={BRANCHED: pyproject(termflow_md=LATER)}
    )
    assert 'must not be @maintainer, @writer' in verdicts(github)['cooldown'].failures[1]


def test_a_push_that_changes_other_cutoffs_does_not_exclude_its_pusher() -> None:
    """An approver who merged `main` into the branch changed another entry, not the widened one."""
    head = pyproject(a=LATER, termflow__md=LATER)
    pushes = [push(PUSHED, HEAD, WRITER), push(BRANCHED, PUSHED, MAINTAINER), push(NO_COMMIT, BRANCHED, WRITER)]
    github = cooldown_github(
        pyproject(a=LATER), head, pushes=pushes, pushed={BRANCHED: pyproject(a=EARLIER), PUSHED: pyproject(a=LATER)}
    )
    assert not verdicts(github)['cooldown'].failures


def test_gh_cli_file_text_quotes_the_path_and_does_not_read_a_missing_commit_as_a_missing_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    answer = ['HTTP 404: Not Found']

    def fake_api(self: GhCli, *args: str, **_: object) -> str:
        calls.append(args[-1])
        raise GateError(answer[0])

    monkeypatch.setattr(GhCli, '_api', fake_api)
    github = GhCli('o/r', 1)
    assert github.file_text('a?ref=x&b=/pyproject.toml', 'f' * 40) is None
    assert calls == [f'repos/o/r/contents/a%3Fref%3Dx%26b%3D/pyproject.toml?ref={"f" * 40}']
    answer[0] = 'No commit found for the ref ffff (HTTP 404)'
    with pytest.raises(GateError, match='No commit found'):
        github.file_text('pyproject.toml', 'f' * 40)


def test_a_new_uv_toml_shadows_the_pyproject_cutoffs() -> None:
    """uv reads `uv.toml` and ignores `[tool.uv]` next to it, so a file without the global cutoff lifts it."""
    for shadow in ('[exclude-newer-package]\nxx = "2026-12-02T00:00:00Z"', 'exclude-newer = "1 day"'):
        github = cooldown_github(pyproject(), pyproject(), reviews=[])
        github.files = [ChangedFile(filename='uv.toml', status='added')]
        github.texts[('uv.toml', HEAD)] = shadow
        assert verdicts(github)['cooldown'].failures
    github.texts[('uv.toml', HEAD)] = 'exclude-newer = "2 weeks"'
    assert not verdicts(github)['cooldown'].failures


def test_a_uv_toml_renamed_away_lifts_the_global_cutoff() -> None:
    github = cooldown_github(pyproject(None), pyproject(None), reviews=[])
    github.files = [ChangedFile(filename='x.toml', previous_filename='uv.toml', status='renamed')]
    github.texts[('uv.toml', OLD_HEAD)] = 'exclude-newer = "7 days"'
    assert verdicts(github)['cooldown'].failures


def test_a_file_the_cooldown_gate_cannot_read_fails_only_its_own_status() -> None:
    github = cooldown_github(pyproject(), 'not = [toml', reviews=[review()])
    assert review_gates.reconcile_reviews(github, ENV) == 1
    assert {gate: state for _, gate, state in github.statuses} == {
        'douwebot': 'success',
        'github-dir': 'success',
        'compliance': 'success',
        'dispositions': 'success',
        'cooldown': 'failure',
    }


def test_a_move_between_directories_is_judged_in_both() -> None:
    """A `uv.toml` moved to the root shadows the root `[tool.uv]`; one moved away unshadows a weaker one."""
    into_root = cooldown_github(pyproject(), pyproject(), reviews=[])
    into_root.files = [ChangedFile(filename='uv.toml', previous_filename='clai/uv.toml', status='renamed')]
    into_root.texts[('clai/uv.toml', OLD_HEAD)] = into_root.texts[('uv.toml', HEAD)] = 'native-tls = true'
    assert verdicts(into_root)['cooldown'].failures
    out_of_root = cooldown_github(pyproject('1 day'), pyproject('1 day'), reviews=[])
    out_of_root.files = [ChangedFile(filename='clai/uv.toml', previous_filename='uv.toml', status='renamed')]
    out_of_root.texts[('uv.toml', OLD_HEAD)] = out_of_root.texts[('clai/uv.toml', HEAD)] = 'exclude-newer = "7 days"'
    assert verdicts(out_of_root)['cooldown'].failures


def test_two_different_unreadable_pushed_states_exclude_the_pusher_between_them() -> None:
    pushes = [push(PUSHED, HEAD, WRITER), push(BRANCHED, PUSHED, MAINTAINER), push(NO_COMMIT, BRANCHED, WRITER)]
    github = cooldown_github(
        pyproject(), WIDENED, pushes=pushes, pushed={BRANCHED: 'x = [1', PUSHED: 'x = [2\ntermflow-md = false'}
    )
    assert 'must not be @maintainer, @writer' in verdicts(github)['cooldown'].failures[1]


@pytest.mark.parametrize('cutoff', [f'{"9" * 30} days', f'P{"9" * 5000}D'])
def test_a_duration_no_timedelta_holds_counts_as_a_later_cutoff(cutoff: str) -> None:
    assert verdicts(cooldown_github(pyproject(), pyproject(cutoff), reviews=[]))['cooldown'].failures


@dataclass
class NonUtf8(ReviewGitHub):
    """A cooldown file whose bytes are not UTF-8 at the given commits."""

    broken: set[str] = field(default_factory=set[str])

    def file_text(self, path: str, ref: str) -> str | None:
        if path == PYPROJECT and ref in self.broken:
            raise UnicodeDecodeError('utf-8', ref.encode(), 0, 1, 'invalid start byte')
        return super().file_text(path, ref)


def non_utf8(
    *refs: str, reviews: list[review_gates.Review] | None = None, pushes: list[review_gates.Push] | None = None
) -> NonUtf8:
    github = cooldown_github(pyproject(), WIDENED, reviews=reviews, pushes=pushes)
    return NonUtf8(**vars(github), broken=set(refs))


def test_a_cooldown_file_that_is_not_utf8_fails_only_the_cooldown_status() -> None:
    github = non_utf8(HEAD, reviews=[review()])
    assert review_gates.reconcile_reviews(github, ENV) == 1
    assert {gate: state for _, gate, state in github.statuses} == {
        'douwebot': 'success',
        'github-dir': 'success',
        'compliance': 'success',
        'dispositions': 'success',
        'cooldown': 'failure',
    }


def test_a_pushed_commit_with_a_cooldown_file_that_is_not_utf8_excludes_its_pusher() -> None:
    pushes = [push(BRANCHED, HEAD, WRITER), push(NO_COMMIT, BRANCHED, MAINTAINER)]
    github = non_utf8(BRANCHED, pushes=pushes)
    assert 'must not be @maintainer, @writer' in verdicts(github)['cooldown'].failures[1]


def test_a_renamed_file_carries_over_only_cutoffs_it_set() -> None:
    """A file that did not set the source directory's cutoffs does not hand them to its new directory."""
    github = cooldown_github(pyproject(), pyproject(), reviews=[])
    github.files = [ChangedFile(filename='newproj/uv.toml', previous_filename='notes.toml', status='renamed')]
    github.texts[('newproj/uv.toml', HEAD)] = '[exclude-newer-package]\nlogfire = false'
    assert verdicts(github)['cooldown'].failures
    github.files = [ChangedFile(filename='newproj/uv.toml', previous_filename='uv.toml', status='copied')]
    assert verdicts(github)['cooldown'].failures


def test_a_package_named_like_the_global_cutoff_is_its_own_key() -> None:
    """The pusher who widened the package entry `exclude-newer` must not read as unchanged against the global key."""
    pushes = [push(BRANCHED, HEAD, WRITER), push(NO_COMMIT, BRANCHED, MAINTAINER)]
    widened = pyproject(exclude__newer=LATER)
    github = cooldown_github(pyproject(), widened, pushes=pushes, pushed={BRANCHED: pyproject(exclude__newer=EARLIER)})
    assert 'must not be @maintainer, @writer' in verdicts(github)['cooldown'].failures[1]


def test_an_approval_that_predates_the_last_push_to_the_keys_does_not_count() -> None:
    """GitHub can move an approval's `commit_id` to a later head; its `submitted_at` still names the earlier one."""
    pushes = [push(BRANCHED, HEAD, WRITER, datetime(2026, 10, 28, tzinfo=UTC)), push(NO_COMMIT, BRANCHED, WRITER)]
    github = cooldown_github(pyproject(), WIDENED, pushes=pushes, reviews=[review(user=MAINTAINER)])
    assert verdicts(github)['cooldown'].failures


LOCKFILE = 'uv' + '.lock'


def lockfile(span: str = 'P7D', packages: str = '', body: str = '') -> str:
    """A lockfile whose `[options]` records the cutoffs it resolved with; `body` stands for its resolved packages."""
    lines = ['version = 1', '[options]', 'exclude-newer = "0001-01-01T00:00:00Z"', f'exclude-newer-span = "{span}"']
    if packages:
        lines += ['[options.exclude-newer-package]', packages]
    return '\n'.join(lines) + f'\n{body}'


@pytest.mark.parametrize(
    ('base', 'head', 'triggers'),
    [
        (lockfile(), lockfile(packages='termflow-md = "2026-12-09T00:00:00Z"'), True),
        (lockfile(packages='a = "2026-12-02T00:00:00Z"'), lockfile(packages='a = "2026-12-09T00:00:00Z"'), True),
        (lockfile(packages='a = "2026-12-02T00:00:00Z"'), lockfile(packages='a = false'), True),
        (lockfile(span='P30D'), lockfile(), True),
        (lockfile(), lockfile(), False),
        (
            lockfile(body='[[package]]\nname = "a"\nversion = "1"'),
            lockfile(body='[[package]]\nname = "a"\nversion = "2"'),
            False,
        ),
        (lockfile(packages='a = false'), lockfile(), False),
        (lockfile(), lockfile(span='P30D'), False),
    ],
)
def test_the_cooldown_gate_reads_the_options_a_lockfile_resolved_with(base: str, head: str, triggers: bool) -> None:
    result = verdicts(cooldown_github(base, head, path=LOCKFILE, reviews=[]))['cooldown']
    assert bool(result.failures) is triggers


def test_a_lockfile_options_exemption_needs_approval_from_a_second_maintainer() -> None:
    head = lockfile(packages='termflow-md = "2026-12-09T00:00:00Z"')
    assert verdicts(cooldown_github(lockfile(), head, path=LOCKFILE))['cooldown'].summary == [
        f'Adds or widens a cooldown exemption ({LOCKFILE}: `termflow-md`); approved by @maintainer.'
    ]


def test_a_pull_request_that_changes_too_many_cooldown_files_is_refused() -> None:
    github = cooldown_github(pyproject(), pyproject())
    github.files = [ChangedFile(filename=f'm{n}/pyproject.toml') for n in range(review_gates.MAX_COOLDOWN_FILES + 1)]
    with pytest.raises(GateError, match='More than 50 changed files'):
        verdicts(github)


def test_a_pusher_of_files_past_the_compare_budget_cannot_approve_them() -> None:
    """Files that were never compared leave no known change, so every push counts: it excludes its pusher."""
    pushes = [push(BRANCHED, HEAD, MAINTAINER), push(NO_COMMIT, BRANCHED, WRITER)]
    github = cooldown_github(None, None, pushes=pushes)
    github.files = [
        ChangedFile(filename=f'.github/workflows/w{n}.yml', status='modified', patch=None)
        for n in range(review_gates.MAX_TEXT_COMPARES + 1)
    ]
    github.compared = {(BRANCHED, HEAD): set(), (NO_COMMIT, BRANCHED): set()}
    assert 'must not be @maintainer' in verdicts(github)['cooldown'].failures[1]


@pytest.mark.parametrize(
    ('count', 'triggers'),
    [(review_gates.MAX_TEXT_COMPARES, False), (review_gates.MAX_TEXT_COMPARES + 1, True), (150, True)],
)
def test_many_changed_workflow_files_need_the_approval_instead_of_failing_the_gate(count: int, triggers: bool) -> None:
    """Comparing both ends of a file costs two reads, so a pull request past the budget is counted, not refused."""
    github = cooldown_github(None, None, reviews=[])
    github.files = [
        ChangedFile(filename=f'.github/workflows/w{n}.yml', status='modified', patch='@@ -1 +1 @@\n-a: 1\n+a: 2')
        for n in range(count)
    ]
    verdict = verdicts(github)['cooldown']
    assert bool(verdict.failures) is triggers


@pytest.mark.parametrize(
    ('status', 'patch', 'triggers'),
    [
        pytest.param('added', '@@ -0,0 +1 @@\n+{"against": "v2.83.0"}', False, id='added'),
        pytest.param('removed', '@@ -1 +0,0 @@\n-{"against": "v2.83.0"}', False, id='removed'),
        pytest.param('added', '@@ -0,0 +1 @@\n+exclude-newer = false', True, id='added-mentioning'),
        # Git ends a line only at LF, so a setting after a CR or a Unicode line separator is still on the added line.
        pytest.param('added', '@@ -0,0 +1 @@\n+  true "\u2028"; uv sync --no-config', True, id='after-line-separator'),
        pytest.param('added', '@@ -0,0 +1 @@\n+  true "\r"; uv sync --no-config', True, id='after-carriage-return'),
        pytest.param('added', None, True, id='added-without-patch'),
    ],
)
def test_added_and_removed_files_past_the_compare_budget_are_judged_by_their_patch(
    status: str, patch: str | None, triggers: bool
) -> None:
    """An added or removed file's patch holds every line, so it needs no comparison and no share of the budget."""
    github = cooldown_github(None, None, reviews=[])
    github.files = [
        ChangedFile(filename=f'.github/waivers/w{n}.json', status=status, patch=patch)
        for n in range(review_gates.MAX_TEXT_COMPARES + 1)
    ]
    regular = {file.filename: '100644 blob' for file in github.files}
    github.trees |= {HEAD: regular, OLD_HEAD: regular}
    verdict = verdicts(github)['cooldown']
    assert bool(verdict.failures) is triggers


@pytest.mark.parametrize(
    ('status', 'patch'),
    [('added', '@@ -0,0 +1 @@\n+{}'), ('removed', '@@ -1 +0,0 @@\n-{}')],
    ids=['added', 'removed'],
)
def test_more_added_or_removed_files_than_the_read_budget_pass_without_the_approval(status: str, patch: str) -> None:
    """Whether each file is a link comes from one read of the tree at each end, not one read a file."""
    github = cooldown_github(None, None, reviews=[])
    github.files = [
        ChangedFile(filename=f'.github/waivers/w{n}.json', status=status, patch=patch)
        for n in range(review_gates.MAX_COOLDOWN_READS + 1)
    ]
    regular = {file.filename: '100644 blob' for file in github.files}
    github.trees |= {HEAD: regular, OLD_HEAD: regular}
    assert not verdicts(github)['cooldown'].failures


@pytest.mark.parametrize(
    ('status', 'patch', 'commit'),
    [
        pytest.param('added', '@@ -0,0 +1 @@\n+../../../scripts/setup.yml', HEAD, id='added'),
        pytest.param('removed', '@@ -1 +0,0 @@\n-../../../scripts/setup.yml', OLD_HEAD, id='removed'),
    ],
)
def test_an_added_or_removed_symlink_is_compared_instead_of_judged_by_its_patch(
    status: str, patch: str, commit: str
) -> None:
    """A symbolic link's patch holds only its target, while the runner reads the file the link points to."""
    path = '.github/actions/setup/action.yml'
    github = cooldown_github(None, None, reviews=[])
    github.files = [ChangedFile(filename=path, status=status, patch=patch)]
    github.trees |= {HEAD: {}, OLD_HEAD: {}, commit: {path: '120000 link'}}
    github.texts[path, commit] = 'runs:\n  env:\n    UV_EXCLUDE_NEWER: 2026-01-01\n'
    assert verdicts(github)['cooldown'].failures


def test_a_branch_with_too_many_files_to_read_is_refused() -> None:
    pushes: list[review_gates.Push] = []
    after = HEAD
    for number in range(1, review_gates.MAX_COOLDOWN_READS + 2):
        before = f'{number:040x}'
        pushes.append(push(before, after, WRITER))
        after = before
    pushes.append(push(NO_COMMIT, after, WRITER))
    with pytest.raises(GateError, match='more than 200 files'):
        verdicts(cooldown_github(pyproject(), WIDENED, pushes=pushes))


def test_the_cooldown_gate_reads_each_file_at_each_commit_once() -> None:
    github = cooldown_github(pyproject(), WIDENED)
    reads: list[tuple[str, str]] = []
    original = github.file_text
    github.file_text = lambda path, ref: (reads.append((path, ref)), original(path, ref))[1]
    verdicts(github)
    assert len(reads) == len(set(reads))


def test_a_retarget_while_the_merge_group_reads_a_pull_request_rereads_its_changed_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cooldown verdict must see the files of the base it is judged against, not those of the base before."""
    carried = queued_pull(author=(WRITER.login, 'User'), current_reviews=[])
    carried.writers = {MAINTAINER.login, WRITER.login}
    carried.texts = {(PYPROJECT, OLD_HEAD): pyproject(), (PYPROJECT, HEAD): WIDENED}
    original = carried.pull_request()
    pulls = iter([original])
    retargeted = original.model_copy(update={'base': original.base.model_copy(update={'sha': BRANCHED})})
    files = iter([[ChangedFile(filename=SCRIPT)], [ChangedFile(filename=PYPROJECT)]])
    monkeypatch.setattr(carried, 'pull_request', lambda: next(pulls, retargeted))
    monkeypatch.setattr(carried, 'changed_files', lambda: next(files, [ChangedFile(filename=PYPROJECT)]))
    github = merge_group_with(carried)
    assert review_gates.reconcile_reviews(github, {**ENV, 'MERGE_GROUP_SHA': GROUP}) == 0
    assert merge_group_statuses(github)['cooldown'] == 'failure'


def test_gh_cli_changed_between_names_renames_and_gives_up_on_a_full_page(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = {
        'few': {
            'status': 'ahead',
            'files': [{'filename': 'a.toml', 'previous_filename': 'b.toml'}, {'filename': 'c.py'}],
        },
        'diverged': {'status': 'diverged', 'files': [{'filename': 'a.toml'}]},
        'full': {'status': 'ahead', 'files': [{'filename': f'f{n}.py'} for n in range(100)]},
    }
    answer = ['few']
    calls: list[str] = []

    def fake_api(self: review_gates.ReviewGhCli, *args: str, **_: object) -> str:
        calls.append(args[-1])
        return json.dumps(pages[answer[0]])

    monkeypatch.setattr(review_gates.ReviewGhCli, '_api', fake_api)
    github = review_gates.ReviewGhCli('o/r', 1, 'status-token', None)
    assert github.changed_between('x', 'y') == {'a.toml', 'b.toml', 'c.py'}
    assert calls == ['repos/o/r/compare/x...y?per_page=100']
    answer[0] = 'full'
    assert github.changed_between('x', 'y') is None
    answer[0] = 'diverged'
    assert github.changed_between('x', 'y') is None


def test_a_long_branch_is_walked_without_reading_the_pushes_that_leave_the_cooldown_files_alone() -> None:
    """Only one push changes the key; the rest, more than the read caps allow, cost a comparison each."""
    third = review_gates.ReviewUser(id=99, login='third', type='User')
    shas = [f'{number:040x}' for number in range(1, review_gates.MAX_COOLDOWN_READS + 21)]
    changing = 10

    def judged(approver: review_gates.ReviewUser) -> review_gates.Verdict:
        pushes: list[review_gates.Push] = []
        after = HEAD
        for number, sha in enumerate(shas):
            pushes.append(push(sha, after, MAINTAINER if number == changing else WRITER))
            after = sha
        pushes.append(push(NO_COMMIT, after, WRITER))
        github = cooldown_github(pyproject(), WIDENED, pushes=pushes, reviews=[review(user=approver)])
        github.writers.add(third.login)
        github.compared = {(sha, later): set() for sha, later in zip(shas, [HEAD, *shas], strict=False)}
        github.compared[shas[changing], shas[changing - 1]] = {PYPROJECT}
        github.texts[PYPROJECT, shas[0]] = WIDENED
        github.texts[PYPROJECT, shas[changing]] = pyproject()
        return verdicts(github)['cooldown']

    assert not judged(third).failures
    assert 'must not be @maintainer, @writer' in judged(MAINTAINER).failures[1]


def test_a_push_to_a_lockfile_that_a_later_push_renamed_still_excludes_its_pusher() -> None:
    """The earlier push touched only the lockfile's old path, which the head no longer has."""
    widened = lockfile(packages='termflow-md = "2026-12-09T00:00:00Z"')
    pushes = [push(BRANCHED, HEAD, WRITER), push(PUSHED, BRANCHED, MAINTAINER), push(NO_COMMIT, PUSHED, WRITER)]
    github = cooldown_github(None, widened, path='new/uv.lock', pushes=pushes, reviews=[review(user=MAINTAINER)])
    github.files = [ChangedFile(filename='new/uv.lock', previous_filename='old/uv.lock', status='renamed')]
    github.texts |= {
        ('old/uv.lock', OLD_HEAD): lockfile(),
        ('old/uv.lock', PUSHED): lockfile(),
        ('old/uv.lock', BRANCHED): widened,
    }
    github.compared = {
        (BRANCHED, HEAD): {'old/uv.lock', 'new/uv.lock'},
        (PUSHED, BRANCHED): {'old/uv.lock'},
    }
    assert 'must not be @maintainer' in verdicts(github)['cooldown'].failures[1]


INDEX = '\n[[tool.uv.index]]\nname = "override"\nurl = "https://pypi.org/simple"\n'


@pytest.mark.parametrize(
    ('base', 'head', 'triggers'),
    [
        (pyproject(), pyproject() + INDEX + 'exclude-newer = false\n', True),
        (pyproject(), pyproject() + INDEX + 'exclude-newer = "30 days"\n', True),
        (
            pyproject() + INDEX + 'exclude-newer = "7 days"\n',
            pyproject() + INDEX + 'exclude-newer = "30 days"\n',
            False,
        ),
        (pyproject() + INDEX + 'exclude-newer = "30 days"\n', pyproject() + INDEX + 'exclude-newer = "7 days"\n', True),
        (pyproject() + INDEX + 'exclude-newer = "7 days"\n', pyproject(), False),
        (pyproject(), pyproject() + INDEX + 'exclude-newer-package = {xx = "2026-12-09T00:00:00Z"}\n', True),
        (pyproject(termflow__md='2026-12-16T00:00:00Z'), pyproject(termflow__md='2026-12-16'), True),
        (pyproject(termflow__md='2026-12-16'), pyproject(termflow__md='2026-12-16T00:00:00Z'), False),
        (pyproject(termflow__md='2026-12-16'), pyproject(termflow__md='9999-12-31'), True),
        (pyproject(), pyproject() + '\n[tool.uv.pip]\nexclude-newer = false\n', True),
        (pyproject(), pyproject() + '\n[tool.uv.pip.exclude-newer-package]\nxx = false\n', True),
        (
            pyproject() + '\n[tool.uv.pip]\nexclude-newer = "7 days"\n',
            pyproject() + '\n[tool.uv.pip]\nexclude-newer = "30 days"\n',
            False,
        ),
        (
            pyproject() + INDEX + 'exclude-newer = "7 days"\n',
            pyproject() + INDEX + 'exclude-newer = false\nexclude-newer-package = {exclude-newer = "7 days"}\n',
            True,
        ),
        (pyproject(termflow__md='2026-12-16T00:00:00Z'), pyproject(termflow__md='2026-12-16T00:00:00'), True),
        (pyproject(termflow__md='2026-12-16T00:00:00'), pyproject(termflow__md='2026-12-16T00:00:00Z'), True),
    ],
    ids=[
        'index-disabled',
        'index-new-cutoff',
        'index-tightened',
        'index-loosened',
        'index-removed',
        'index-package',
        'timestamp-to-date',
        'date-to-timestamp',
        'date-overflow',
        'pip-disabled',
        'pip-package',
        'pip-tightened',
        'index-package-named-like-the-index-cutoff',
        'timestamp-to-local-timestamp',
        'local-timestamp-to-timestamp',
    ],
)
def test_an_index_cutoff_or_a_bare_date_is_judged_like_any_other_cutoff(base: str, head: str, triggers: bool) -> None:
    github = cooldown_github(base, head, reviews=[])
    assert bool(verdicts(github)['cooldown'].failures) is triggers
