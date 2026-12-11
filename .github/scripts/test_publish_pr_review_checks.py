"""Gate each pull request event and publish the `PR Review Checks` status for the head it reviewed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from itertools import takewhile
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, TypeAdapter
from typing_extensions import TypedDict

sys.path.insert(0, str(Path(__file__).parent))

from pr_gates import Commit, GateError, Label
from publish_pr_review_checks import (
    ACCEPTED_LABEL,
    COVERAGE_LIMIT,
    EVIDENCE_LIMIT,
    FINDING_KEY,
    MARKER,
    RUN_LABEL,
    Actor,
    AreaClaim,
    CheckResult,
    CommitStatus,
    LivePullRequest,
    PullFile,
    ReviewFinding,
    gate,
    is_trusted,
    publish,
    review_payload,
    verdict,
)

HEAD = 'a' * 40
GROUP = 'b' * 40
MAINTAINER = Actor(login='maintainer', type='User')
CONTRIBUTOR = Actor(login='contributor', type='User')
ENV = {
    'GITHUB_SERVER_URL': 'https://github.com',
    'GITHUB_REPOSITORY': 'o/r',
    'GITHUB_RUN_ID': '100',
    'HEAD_SHA': HEAD,
    'EVENT_ACTION': 'opened',
    'EVENT_SENDER': 'contributor',
    'EVENT_SENDER_TYPE': 'User',
}


class PostedReview(BaseModel):
    """The review payload the publisher sent."""

    commit_id: str
    event: str
    body: str
    comments: list[dict[str, str | int]]


@dataclass
class FakeGitHub:
    """Live pull request state, permissions and the writes a gate or publisher made."""

    author: Actor = field(default_factory=lambda: MAINTAINER)
    labels: list[str] = field(default_factory=list[str])
    head: str = HEAD
    labeled_by: Actor | None = None
    permissions: dict[str, str] = field(default_factory=lambda: {'maintainer': 'write', 'contributor': 'read'})
    reject_inline: bool = False
    reject_all: bool = False
    post_error: bool = False
    files: list[PullFile] = field(
        default_factory=lambda: [PullFile(filename='a.py', patch='@@ -3 +3 @@\n-old = 1\n+fixed = 1')]
    )
    statuses: list[tuple[str, CommitStatus, str, str]] = field(default_factory=list[tuple[str, CommitStatus, str, str]])
    reviews: list[PostedReview] = field(default_factory=list[PostedReview])
    removed: list[str] = field(default_factory=list[str])
    added: list[str] = field(default_factory=list[str])
    removals: list[tuple[Actor, str]] = field(default_factory=list[tuple[Actor, str]])
    label_error: bool = False
    removal_reads: int = 0

    def add_labels(self, labels: list[str]) -> None:
        if self.label_error:
            raise GateError('`gh api labels` failed')
        self.added.extend(labels)

    def label_removals(self) -> list[tuple[Actor, str]]:
        self.removal_reads += 1
        return self.removals

    def pull_files(self) -> list[PullFile]:
        return self.files

    def pull_request(self) -> LivePullRequest:
        return LivePullRequest(
            state='open',
            head=Commit(sha=self.head),
            user=self.author,
            labels=[Label(name=name) for name in self.labels],
        )

    def permission(self, login: str) -> str:
        return self.permissions.get(login, 'none')

    def labeler(self, label: str) -> Actor | None:
        assert label == RUN_LABEL
        return self.labeled_by

    def remove_label(self, label: str) -> None:
        self.removed.append(label)

    def status(self, head: str, state: CommitStatus, description: str, url: str) -> None:
        self.statuses.append((head, state, description, url))

    def post_review(self, payload: str) -> str | None:
        if self.post_error:
            raise GateError('`gh api reviews` failed')
        review = PostedReview.model_validate_json(payload)
        if self.reject_all or (self.reject_inline and review.comments):
            return None
        self.reviews.append(review)
        return 'https://github.com/o/r/pull/1#pullrequestreview-1'

    def posted_finding_keys(self) -> set[str]:
        bodies = [review.body for review in self.reviews]
        bodies += [str(comment['body']) for review in self.reviews for comment in review.comments]
        return {key for body in bodies for key in FINDING_KEY.findall(body)}


def _states(github: FakeGitHub) -> list[tuple[str, CommitStatus]]:
    return [(head, state) for head, state, _, _ in github.statuses]


def test_merge_group_passes_without_a_review() -> None:
    """Each head was reviewed before admission, so the queue must not wait out its timeout."""
    github = FakeGitHub()
    assert not gate(github, {**ENV, 'MERGE_GROUP_SHA': GROUP})
    assert _states(github) == [(GROUP, 'success')]


def test_author_with_write_access_is_reviewed() -> None:
    """A maintainer's pull request is reviewed at once and shows pending until published."""
    github = FakeGitHub()
    assert gate(github, ENV)
    assert _states(github) == [(HEAD, 'pending')]


@pytest.mark.parametrize(
    'labeled_by',
    [None, CONTRIBUTOR, Actor(login='maintainer', type='Bot')],
    ids=['unlabeled', 'read-access-labeler', 'bot-labeler'],
)
def test_outside_author_waits_for_a_maintainer(labeled_by: Actor | None) -> None:
    """Without a write user's run label, the required status fails instead of passing unreviewed."""
    github = FakeGitHub(author=CONTRIBUTOR, labels=[RUN_LABEL] if labeled_by else [], labeled_by=labeled_by)
    assert not gate(github, ENV)
    assert [(state, description) for _, state, description, _ in github.statuses] == [
        ('failure', f'Awaiting maintainer: a user with write access adds `{RUN_LABEL}`.')
    ]


@pytest.mark.parametrize('author', [CONTRIBUTOR, Actor(login='maintainer', type='Bot')], ids=['user', 'app'])
def test_run_label_from_a_write_user_starts_the_review(author: Actor) -> None:
    """An app's branch needs the label too: its content can come from outside text."""
    github = FakeGitHub(author=author, labels=[RUN_LABEL], labeled_by=MAINTAINER)
    assert gate(github, {**ENV, 'EVENT_ACTION': 'labeled', 'EVENT_LABEL': RUN_LABEL})
    assert _states(github) == [(HEAD, 'pending')]


def test_run_label_changes_nothing_for_a_trusted_author() -> None:
    """The label does not buy a second review of a head that was already reviewed."""
    github = FakeGitHub(labels=[RUN_LABEL], labeled_by=MAINTAINER)
    assert not gate(github, {**ENV, 'EVENT_ACTION': 'labeled', 'EVENT_LABEL': RUN_LABEL})
    assert github.statuses == []


@pytest.mark.parametrize(
    ('author', 'labeled_by', 'expected'),
    [
        (MAINTAINER, None, True),
        (CONTRIBUTOR, None, False),
        (Actor(login='maintainer', type='Bot'), None, False),
        (CONTRIBUTOR, CONTRIBUTOR, False),
        (CONTRIBUTOR, Actor(login='maintainer', type='Bot'), False),
        (Actor(login='maintainer', type='Bot'), MAINTAINER, True),
    ],
    ids=['write-author', 'read-author', 'app-author', 'read-access-labeler', 'bot-labeler', 'write-labeler'],
)
def test_trusted_matches_the_review_gate(author: Actor, labeled_by: Actor | None, expected: bool) -> None:
    """The other workflows the run label activates trust exactly whom the review gate trusts, and write nothing."""
    github = FakeGitHub(author=author, labels=[RUN_LABEL] if labeled_by else [], labeled_by=labeled_by)
    assert is_trusted(github) is expected
    assert github.statuses == []


def test_acceptance_from_a_write_user_passes_this_head() -> None:
    """A maintainer can accept the findings on the current head, and nothing else."""
    github = FakeGitHub(labels=[ACCEPTED_LABEL])
    env = {**ENV, 'EVENT_ACTION': 'labeled', 'EVENT_LABEL': ACCEPTED_LABEL, 'EVENT_SENDER': 'maintainer'}
    assert not gate(github, env)
    assert [(head, state, description) for head, state, description, _ in github.statuses] == [
        (HEAD, 'success', 'Findings accepted by @maintainer for this head.')
    ]


@pytest.mark.parametrize(
    ('labels', 'sender', 'sender_type'),
    [([ACCEPTED_LABEL], 'contributor', 'User'), ([ACCEPTED_LABEL], 'maintainer', 'Bot'), ([], 'maintainer', 'User')],
    ids=['read-access', 'bot', 'label-removed'],
)
def test_acceptance_is_refused(labels: list[str], sender: str, sender_type: str) -> None:
    """Only a present label from a user with write access accepts findings."""
    github = FakeGitHub(labels=labels)
    env = {
        **ENV,
        'EVENT_ACTION': 'labeled',
        'EVENT_LABEL': ACCEPTED_LABEL,
        'EVENT_SENDER': sender,
        'EVENT_SENDER_TYPE': sender_type,
    }
    with pytest.raises(GateError):
        gate(github, env)
    assert github.statuses == []


@pytest.mark.parametrize('action', ['synchronize', 'edited', 'reopened'])
def test_a_new_review_removes_the_acceptance(action: str) -> None:
    """An acceptance covers only the status it replaced, so a push or a re-review of the same head ends it."""
    github = FakeGitHub(labels=[ACCEPTED_LABEL])
    assert gate(github, {**ENV, 'EVENT_ACTION': action})
    assert github.removed == [ACCEPTED_LABEL]


def test_moved_head_writes_nothing() -> None:
    """The event for the new head decides it."""
    github = FakeGitHub(head='c' * 40)
    assert not gate(github, ENV)
    assert github.statuses == []


def _result(check: str, *severities: str, outcome: str = 'COMPLETE') -> CheckResult:
    findings = [
        ReviewFinding.model_validate({'path': 'a.py', 'line': 3, 'side': 'RIGHT', 'severity': s, 'body': 'Fix.'})
        for s in severities
    ]
    return CheckResult.model_validate(
        {
            'check': check,
            'files': ['a.py'],
            'outcome': outcome,
            'findings': findings,
            'dropped': {},
            'coverage': 'Reviewed a.py.',
            'steps': 4,
            'tokens': 1000,
            'seconds': 60,
        }
    )


@pytest.mark.parametrize(
    ('results', 'expected'),
    [
        ([_result('general'), _result('ui')], ('success', 'Reviewed by general, ui.')),
        (
            [_result('general', 'medium'), _result('ui')],
            ('success', 'Reviewed by general, ui; 1 non-blocking findings.'),
        ),
        ([_result('general', 'high'), _result('ui', 'critical')], ('failure', 'Blocking findings: general, ui')),
        ([_result('general', outcome='INCOMPLETE'), _result('ui')], ('failure', 'Incomplete: general')),
        ([_result('general')], ('failure', 'No result: ui')),
    ],
    ids=['clean', 'medium', 'blocking', 'incomplete', 'missing'],
)
def test_verdict(results: list[CheckResult], expected: tuple[str, str]) -> None:
    """Critical, high, incomplete and missing checks fail; medium findings are reported but pass."""
    assert verdict(['general', 'ui'], {result.check: result for result in results}) == expected


def test_no_selected_check_passes() -> None:
    """A change no check covers, such as documentation, passes at once."""
    assert verdict([], {}) == ('success', 'No file this review covers changed.')


def _publish_env(tmp_path: Path, *results: CheckResult) -> dict[str, str]:
    for result in results:
        (tmp_path / f'{result.check}.json').write_text(result.model_dump_json())
    return {
        **ENV,
        'REVIEW_CHECKS': json.dumps([result.check for result in results]),
        'DETECT_RESULT': 'success',
        'RESULTS_DIR': str(tmp_path),
    }


def test_findings_are_one_review_bound_to_the_run_and_head(tmp_path: Path) -> None:
    """The receipt lets the douwebot gate tell these comments from douwebot's own."""
    github = FakeGitHub()
    publish(github, _publish_env(tmp_path, _result('general', 'high'), _result('ui')))
    [review] = github.reviews
    assert (review.commit_id, review.event) == (HEAD, 'COMMENT')
    marker = MARKER.search(review.body)
    assert marker is not None and (marker[1], marker[2]) == ('100', HEAD)
    assert [comment['path'] for comment in review.comments] == ['a.py']
    assert '| `general` | COMPLETE | 1 | 4 | 1,000 | 60 |' in review.body
    assert github.statuses == [
        (HEAD, 'failure', 'Blocking findings: general', 'https://github.com/o/r/pull/1#pullrequestreview-1')
    ]


def test_rejected_inline_review_moves_findings_into_the_body(tmp_path: Path) -> None:
    """GitHub rejects a line outside the diff; the findings still reach the pull request."""
    github = FakeGitHub(reject_inline=True)
    publish(github, _publish_env(tmp_path, _result('general', 'medium')))
    [review] = github.reviews
    assert review.comments == []
    assert '### `a.py:3` (`RIGHT`)' in review.body


def test_clean_review_posts_only_the_status(tmp_path: Path) -> None:
    """A clean head gets no review comment on every pull request."""
    github = FakeGitHub()
    publish(github, _publish_env(tmp_path, _result('general')))
    assert github.reviews == []
    assert _states(github) == [(HEAD, 'success')]


def test_finding_outside_the_checks_files_fails(tmp_path: Path) -> None:
    """The publisher checks every finding again before it posts."""
    result = _result('general', 'high')
    result.findings[0].path = 'b.py'
    with pytest.raises(GateError, match='outside its files'):
        publish(FakeGitHub(), _publish_env(tmp_path, result))


def test_failed_selection_fails_the_status(tmp_path: Path) -> None:
    """A head whose checks could not be selected is not reviewed, so it cannot pass."""
    github = FakeGitHub()
    publish(github, {**_publish_env(tmp_path), 'DETECT_RESULT': 'failure', 'REVIEW_CHECKS': ''})
    assert _states(github) == [(HEAD, 'failure')]


Step = TypedDict(
    'Step', {'name': str, 'id': str, 'if': str, 'uses': str, 'run': str, 'env': dict[str, str]}, total=False
)
PUBLISH_STEPS = TypeAdapter(list[Step]).validate_python(
    yaml.load(
        (Path(__file__).parents[1] / 'workflows' / 'pr-review-checks.yml').read_text(encoding='utf-8'),
        Loader=yaml.BaseLoader,
    )['jobs']['publish']['steps']
)


@pytest.mark.parametrize(
    ('review_result', 'listings', 'expected'),
    [
        ('success', ((), ('general',)), 'success'),
        ('success', ((), ()), 'failure'),
        ('failure', ((),), 'failure'),
    ],
    ids=['listed-late', 'never-listed', 'review-failed'],
)
def test_publish_job_downloads_again_before_a_result_counts_as_missing(
    tmp_path: Path, review_result: str, listings: tuple[tuple[str, ...], ...], expected: CommitStatus
) -> None:
    """The artifact service can list a finalized upload late, so a result every review job uploaded is fetched again.

    Each download step reads the next of `listings`: the checks the run's artifact list shows at that moment.
    """
    results = tmp_path / 'results'
    env = {**_publish_env(results), 'REVIEW_CHECKS': '["general"]'}
    output = tmp_path / 'output'
    output.touch()
    listed = iter(listings)
    for step in takewhile(lambda step: step.get('name') != 'Publish findings and the final status', PUBLISH_STEPS):
        runs = {
            '': True,
            "needs.review.result == 'success'": review_result == 'success',
            "steps.unlisted.outputs.missing == 'true'": 'missing=true' in output.read_text(),
        }[step.get('if', '')]
        if runs and step.get('uses', '').startswith('actions/download-artifact@'):
            results.mkdir(exist_ok=True)
            for check in next(listed):
                (results / f'{check}.json').write_text(_result(check).model_dump_json())
        elif runs and step.get('id') == 'unlisted':
            step_env = {name: env[name] for name in step.get('env', {})}
            script = 'sleep() { :; }\n' + step.get('run', '')
            run_env = {**step_env, 'GITHUB_OUTPUT': str(output), 'PATH': os.environ['PATH']}
            subprocess.run(['bash', '-c', script], env=run_env, check=True)
    github = FakeGitHub()
    publish(github, env)
    assert _states(github) == [(HEAD, expected)]
    # A download step past the last listing would have raised, and one short of it leaves a listing unread.
    assert next(listed, None) is None


def test_moved_head_publishes_nothing(tmp_path: Path) -> None:
    """A review of an old head must not replace the status of the new one."""
    github = FakeGitHub(head='c' * 40)
    publish(github, _publish_env(tmp_path, _result('general', 'high')))
    assert (github.reviews, github.statuses) == ([], [])


def test_review_payload_prefixes_each_finding_with_its_check() -> None:
    """A reader can tell which check raised a finding and how severe it is."""
    lines = {'a.py': {('RIGHT', 3): 'fixed = 1'}}
    payload = json.loads(review_payload([_result('url-fetch', 'critical')], HEAD, 5, inline=True, lines=lines))
    assert payload['comments'][0]['body'].startswith('**critical** · `url-fetch` check\n\nFix.\n\n<!-- ')


def test_only_findings_on_changed_lines_are_published(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A finding on a line the pull request did not change could disclose a weakness it did not add."""
    findings = [
        ReviewFinding.model_validate({'path': 'a.py', 'line': line, 'side': side, 'severity': 'high', 'body': body})
        for line, side, body in [(3, 'RIGHT', 'Added.'), (2, 'LEFT', 'Removed.'), (4, 'RIGHT', 'Context.')]
    ]
    result = _result('general').model_copy(update={'findings': findings})
    github = FakeGitHub(files=[PullFile(filename='a.py', patch='@@ -2,2 +3,2 @@\n-old = 1\n+new = 1\n context = 1')])
    publish(github, _publish_env(tmp_path, result))
    [review] = github.reviews
    assert [(comment['line'], comment['side']) for comment in review.comments] == [(3, 'RIGHT'), (2, 'LEFT')]
    assert 'Context.' not in review.body
    assert 'general: dropped 1 findings outside the changed lines.' in capsys.readouterr().out


def test_a_separator_inside_a_line_keeps_the_line_numbers(tmp_path: Path) -> None:
    """Git ends a line only at LF, so a CR or Unicode separator in an added line must not shift the next ones."""
    github = FakeGitHub(files=[PullFile(filename='a.py', patch='@@ -0,0 +1,3 @@\n+s = 1\n+t = "\u2028x\ry"\n+u = 3')])
    publish(github, _publish_env(tmp_path, _result('general', 'high')))
    [review] = github.reviews
    assert [(comment['line'], comment['side']) for comment in review.comments] == [(3, 'RIGHT')]


@pytest.mark.parametrize(
    'files',
    [[PullFile(filename='a.py', patch='@@ -9 +9 @@\n-old = 9\n+new = 9')], []],
    ids=['unchanged line', 'file unlisted'],
)
@pytest.mark.parametrize(
    ('severity', 'expected'),
    [('high', ('failure', 'Incomplete: general')), ('medium', ('success', 'Reviewed by general.'))],
)
def test_a_dropped_finding_fails_the_status_only_when_blocking(
    tmp_path: Path, files: list[PullFile], severity: str, expected: tuple[str, str]
) -> None:
    """A dropped finding stays unpublished, and a blocking one must not pass the head."""
    github = FakeGitHub(files=files)
    publish(github, _publish_env(tmp_path, _result('general', severity)))
    assert github.reviews == []
    assert [status[1:3] for status in github.statuses] == [expected]


@pytest.mark.parametrize(
    ('severity', 'expected'),
    [
        ('high', ('failure', 'Blocking findings: general')),
        ('medium', ('success', 'Reviewed by general; 1 non-blocking findings.')),
    ],
)
def test_a_finding_on_a_file_whose_patch_github_omitted_goes_in_the_review_body(
    tmp_path: Path, severity: str, expected: tuple[str, str]
) -> None:
    """GitHub omits the patch of some files, such as a diff too large to show; the author still reads the finding."""
    github = FakeGitHub(files=[PullFile(filename='a.py')])
    publish(github, _publish_env(tmp_path, _result('general', severity)))
    assert [status[1:3] for status in github.statuses] == [expected]
    [review] = github.reviews
    assert review.comments == []
    assert '### `a.py:3` (`RIGHT`)' in review.body


def test_a_finding_in_the_review_body_is_not_posted_again(tmp_path: Path) -> None:
    """A rerun finds the key in the earlier review's body, and the repeated finding still fails the status."""
    github = FakeGitHub(files=[PullFile(filename='a.py')])
    _publish_on(github, tmp_path, HEAD, _finding('Fix.'))
    _publish_on(github, tmp_path, HEAD, _finding('Fix.'))
    assert len(github.reviews) == 1
    assert [status[1:3] for status in github.statuses] == [('failure', 'Blocking findings: general')] * 2


@pytest.mark.parametrize(
    ('severity', 'expected'),
    [('high', ('failure', 'Incomplete: general')), ('medium', ('success', 'Reviewed by general.'))],
)
def test_a_finding_the_review_job_dropped_fails_the_status_only_when_blocking(
    tmp_path: Path, severity: str, expected: tuple[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    """The public artifact carries only the severity of a finding off the changed lines; a blocking one must not pass."""
    github = FakeGitHub()
    publish(github, _publish_env(tmp_path, _result('general').model_copy(update={'dropped': {severity: 1}})))
    assert github.reviews == []
    assert [status[1:3] for status in github.statuses] == [expected]
    assert 'general: dropped 1 findings outside the changed lines.' in capsys.readouterr().out


def _finding(body: str, line: int = 3) -> ReviewFinding:
    return ReviewFinding.model_validate(
        {'path': 'a.py', 'line': line, 'side': 'RIGHT', 'severity': 'high', 'body': body}
    )


def _publish_on(github: FakeGitHub, tmp_path: Path, head: str, *findings: ReviewFinding) -> None:
    github.head = head
    result = _result('general').model_copy(update={'findings': list(findings)})
    publish(github, {**_publish_env(tmp_path, result), 'HEAD_SHA': head})


def test_a_finding_posted_on_an_earlier_head_is_not_posted_again(tmp_path: Path) -> None:
    """A push that moves the flagged line keeps its key, and the repeated finding still fails the status."""
    github = FakeGitHub()
    _publish_on(github, tmp_path, HEAD, _finding('Fix.'))
    github.files = [PullFile(filename='a.py', patch='@@ -5 +5 @@\n-old = 1\n+fixed = 1')]
    _publish_on(github, tmp_path, 'c' * 40, _finding('Fix.', line=5))
    assert len(github.reviews) == 1
    assert github.statuses[-1][:3] == ('c' * 40, 'failure', 'Blocking findings: general')


def test_a_different_finding_on_the_same_line_is_still_posted(tmp_path: Path) -> None:
    """Only an identical finding counts as a repeat, and the new review says how many it left out."""
    github = FakeGitHub()
    _publish_on(github, tmp_path, HEAD, _finding('Fix.'))
    _publish_on(github, tmp_path, 'c' * 40, _finding('Fix.'), _finding('Another problem.'))
    first, second = github.reviews
    assert [str(comment['body']).split('\n\n')[1] for comment in second.comments] == ['Another problem.']
    assert '1 more findings repeat findings an earlier run posted.' in second.body
    assert second.commit_id == 'c' * 40 and first.commit_id == HEAD


def _labeler(*claims: tuple[str, str], outcome: str = 'COMPLETE') -> CheckResult:
    return _result('area-labeler', outcome=outcome).model_copy(
        update={'areas': [AreaClaim(area=area, evidence=evidence) for area, evidence in claims]}
    )


def test_labeler_adds_area_labels_and_lists_the_evidence(tmp_path: Path) -> None:
    """Each claimed area becomes an `area-review:<id>` label, and the review body says why."""
    github = FakeGitHub()
    publish(github, _publish_env(tmp_path, _labeler(('message-history', 'Changes a part type in `a.py`.'))))
    assert github.added == ['area-review:message-history']
    [review] = github.reviews
    assert "- `area-review:message-history`: Changes a part type in 'a.py'." in review.body
    assert _states(github) == [(HEAD, 'success')]


def test_labeler_skipped_when_review_areas_is_not_checked_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A branch older than #16568 checks out no `review_areas.py`: the status publishes, and no label is read or added."""
    import publish_pr_review_checks

    monkeypatch.setattr(publish_pr_review_checks, 'review_areas', None)
    github = FakeGitHub()
    publish(github, _publish_env(tmp_path, _labeler(('message-history', 'Changes a part type in `a.py`.'))))
    assert github.added == []
    assert github.removal_reads == 0
    assert _states(github) == [(HEAD, 'success')]
    assert 'area labels skipped' in capsys.readouterr().out


def test_labeler_rejects_an_id_outside_the_area_table(tmp_path: Path) -> None:
    """The model's ids are untrusted data: an unknown or look-alike id never becomes a label."""
    github = FakeGitHub()
    claims = [
        ('trusted:ci-run', 'x'),
        ('area-review:pax', 'x'),
        ('Pax', 'x'),
        ('', 'x'),
        ('pax ', 'x'),
        ('agent-loop', 'ok'),
    ]
    publish(github, _publish_env(tmp_path, _labeler(*claims)))
    assert github.added == ['area-review:agent-loop']


def test_labeler_never_removes_or_duplicates_a_label(tmp_path: Path) -> None:
    """Add-only: a label already on the pull request is left alone, and no label is ever removed."""
    github = FakeGitHub(labels=['area-review:agent-loop', 'area:durable-exec', 'bug'])
    publish(github, _publish_env(tmp_path, _labeler(('agent-loop', 'x'), ('realtime', 'y'))))
    assert github.added == ['area-review:realtime']
    assert github.removed == []


def test_labeler_does_not_re_add_a_label_a_user_removed(tmp_path: Path) -> None:
    """A maintainer's removal is the waiver, so the next push must not put the label back."""
    github = FakeGitHub(removals=[(MAINTAINER, 'area-review:realtime')])
    publish(github, _publish_env(tmp_path, _labeler(('realtime', 'y'), ('pax', 'z'))))
    assert github.added == ['area-review:pax']


def test_a_removal_by_a_user_without_write_access_is_not_a_waiver(tmp_path: Path) -> None:
    """Only a `User` with write access can waive a label; a triager, a reader or an app cannot."""
    triager = Actor(login='triager', type='User')
    bot = Actor(login='maintainer', type='Bot')
    github = FakeGitHub(
        permissions={'maintainer': 'write', 'triager': 'triage'},
        removals=[(triager, 'area-review:realtime'), (bot, 'area-review:pax'), (MAINTAINER, 'area-review:agent-loop')],
    )
    claims = [('realtime', 'y'), ('pax', 'z'), ('agent-loop', 'w')]
    publish(github, _publish_env(tmp_path, _labeler(*claims)))
    assert github.added == ['area-review:pax', 'area-review:realtime']


def test_path_floor_labels_come_from_the_changed_paths(tmp_path: Path) -> None:
    """The floor is deterministic, covers a renamed file's old path, and needs no labeler result."""
    github = FakeGitHub(
        files=[
            PullFile(filename='pydantic_ai_slim/pydantic_ai/models/openai.py', patch='@@ -1 +1 @@\n-a\n+b'),
            PullFile(filename='docs/x.md', previous_filename='pydantic_evals/old.md'),
        ]
    )
    publish(github, _publish_env(tmp_path))
    assert github.added == ['area-review:evals-graph', 'area-review:models-providers']
    [review] = github.reviews
    assert 'path floor' in review.body


def test_a_failed_labeler_leaves_the_floor_and_never_fails_the_status(tmp_path: Path) -> None:
    """A labeler run with no result adds only the floor, and its failure does not fail the head.

    An INCOMPLETE run's claims still count: over-claiming is preferred, and a maintainer's removal is the waiver.
    """
    files = [PullFile(filename='pydantic_ai_slim/pydantic_ai/realtime/x.py', patch='@@ -1 +1 @@\n-a\n+b')]
    missing = FakeGitHub(files=files)
    env = {**_publish_env(tmp_path), 'REVIEW_CHECKS': json.dumps(['area-labeler'])}
    publish(missing, env)
    assert missing.added == ['area-review:realtime']
    assert _states(missing) == [(HEAD, 'success')]
    incomplete = FakeGitHub(files=files)
    publish(incomplete, _publish_env(tmp_path, _labeler(outcome='INCOMPLETE')))
    assert incomplete.added == ['area-review:realtime']
    assert _states(incomplete) == [(HEAD, 'success')]


def test_an_incomplete_labeler_keeps_its_claims(tmp_path: Path) -> None:
    """Partial claims from an INCOMPLETE run are added with the floor, and the status still passes."""
    files = [PullFile(filename='pydantic_ai_slim/pydantic_ai/realtime/x.py', patch='@@ -1 +1 @@\n-a\n+b')]
    github = FakeGitHub(files=files)
    publish(github, _publish_env(tmp_path, _labeler(('pax', 'partial'), outcome='INCOMPLETE')))
    assert github.added == ['area-review:pax', 'area-review:realtime']
    assert _states(github) == [(HEAD, 'success')]


def test_an_over_long_evidence_line_is_truncated_not_rejected(tmp_path: Path) -> None:
    """One over-long evidence line keeps the answer valid; the review shows it cut to its limit."""
    result = _labeler(('pax', 'x'))
    payload = json.loads(result.model_dump_json())
    payload['areas'][0]['evidence'] = 'x' * 1000
    (tmp_path / 'area-labeler.json').write_text(json.dumps(payload))
    github = FakeGitHub()
    publish(github, {**_publish_env(tmp_path), 'REVIEW_CHECKS': json.dumps(['area-labeler'])})
    assert github.added == ['area-review:pax']
    assert 'x' * EVIDENCE_LIMIT in github.reviews[0].body
    assert 'x' * (EVIDENCE_LIMIT + 1) not in github.reviews[0].body


def test_labels_already_present_skip_the_event_history(tmp_path: Path) -> None:
    """When every wanted label is on the pull request, no removal history or permission is read."""
    github = FakeGitHub(labels=['area-review:pax'])
    publish(github, _publish_env(tmp_path, _labeler(('pax', 'x'))))
    assert github.removal_reads == 0
    assert github.added == []


def test_a_rejected_label_only_review_keeps_the_verdict(tmp_path: Path) -> None:
    """A review that only lists added labels is advisory: GitHub rejecting it leaves the computed status."""
    github = FakeGitHub(reject_all=True)
    publish(github, _publish_env(tmp_path, _labeler(('pax', 'x'))))
    assert github.added == ['area-review:pax']
    assert _states(github) == [(HEAD, 'success')]


def test_a_failed_label_only_review_post_keeps_the_verdict(tmp_path: Path) -> None:
    """An API error posting a review that only lists added labels still writes the computed status."""
    github = FakeGitHub(post_error=True)
    publish(github, _publish_env(tmp_path, _labeler(('pax', 'x'))))
    assert github.added == ['area-review:pax']
    assert _states(github) == [(HEAD, 'success')]


def test_a_label_failure_does_not_fail_the_publish(tmp_path: Path) -> None:
    """GitHub refusing a label leaves the status and the findings as they were."""
    github = FakeGitHub(label_error=True)
    publish(github, _publish_env(tmp_path, _labeler(('pax', 'x'))))
    assert github.added == []
    assert _states(github) == [(HEAD, 'success')]


def test_evidence_cannot_mention_or_open_markup() -> None:
    """Evidence is model text in a pull request comment."""
    payload = review_payload(
        [_labeler(('pax', 'x'))],
        HEAD,
        1,
        inline=True,
        lines={},
        areas={'area-review:pax': ('claim', 'ping @maintainer <b>\n`x`')},
    )
    body = PostedReview.model_validate_json(payload).body
    assert "ping @\u200bmaintainer &lt;b> 'x'" in body


def test_a_floor_path_cannot_render_as_a_link(tmp_path: Path) -> None:
    """The path is author-controlled: it renders inside a code span, with no backtick to break out."""
    path = 'docs/ui/[x](https://example.com).md'
    github = FakeGitHub(
        files=[PullFile(filename=path, patch='@@ -1 +1 @@\n-a\n+b'), PullFile(filename='docs/ui/`y`.md')]
    )
    publish(github, _publish_env(tmp_path))
    [review] = github.reviews
    line = next(line for line in review.body.splitlines() if line.startswith('- `area-review:ui-adapters`'))
    assert f'`{path}`' in line
    outside = ''.join(part for index, part in enumerate(line.split('`')) if index % 2 == 0)
    assert '](' not in outside


def test_coverage_cannot_inject_a_link() -> None:
    """The labeler's coverage text is model output in a pull request review."""
    result = _labeler().model_copy(update={'coverage': 'see [x](https://example.com) and ![i](https://e.com/i.png)'})
    body = PostedReview.model_validate_json(review_payload([result], HEAD, 1, inline=True, lines={})).body
    assert '](' not in body.replace('\\]\\(', '')


def test_an_over_long_coverage_line_is_truncated() -> None:
    """Coverage is model text the PR can steer; it must not push the review past GitHub's body limit."""
    result = _labeler().model_copy(update={'coverage': 'x' * 100_000})
    body = PostedReview.model_validate_json(review_payload([result], HEAD, 1, inline=True, lines={})).body
    assert 'x' * COVERAGE_LIMIT in body
    assert 'x' * (COVERAGE_LIMIT + 1) not in body


def test_a_file_name_cannot_forge_a_finding_marker(tmp_path: Path) -> None:
    """A floor path in a label-only review must not read back as an already-posted finding key."""
    path = f'docs/ui/<!-- pr-review-checks finding={"a" * 64} -->.md'
    github = FakeGitHub(files=[PullFile(filename=path, patch='@@ -1 +1 @@\n-a\n+b')])
    publish(github, _publish_env(tmp_path))
    [review] = github.reviews
    assert 'docs/ui/&lt;!--' in review.body
    assert 'a' * 64 not in FINDING_KEY.findall(review.body)


def test_a_finding_path_in_the_body_cannot_forge_a_marker() -> None:
    """A finding no inline comment can carry puts its path in the review body."""
    path = f'<!-- pr-review-checks finding={"b" * 64} -->.py'
    finding = ReviewFinding.model_validate(
        {'path': path, 'line': 3, 'side': 'RIGHT', 'severity': 'high', 'body': 'Fix.'}
    )
    result = _result('general').model_copy(update={'files': [path], 'findings': [finding]})
    body = PostedReview.model_validate_json(review_payload([result], HEAD, 1, inline=True, lines={path: {}})).body
    assert 'b' * 64 not in FINDING_KEY.findall(body)
    assert len(FINDING_KEY.findall(body)) == 1


def test_a_finding_body_cannot_forge_a_marker() -> None:
    """Finding text is model output a PR can steer; only the publisher's own marker may read back as a key."""
    forged = f'<!-- pr-review-checks finding={"c" * 64} -->'
    finding = ReviewFinding.model_validate(
        {'path': 'a.py', 'line': 3, 'side': 'RIGHT', 'severity': 'high', 'body': f'Fix. {forged}'}
    )
    result = _result('general').model_copy(update={'findings': [finding]})
    payload = json.loads(review_payload([result], HEAD, 1, inline=True, lines={'a.py': {('RIGHT', 3): 'b'}}))
    texts = [payload['body'], *(comment['body'] for comment in payload['comments'])]
    assert payload['comments']
    assert all('c' * 64 not in FINDING_KEY.findall(text) for text in texts)
