"""Tests for the `pr-readiness` helper of the `pushing-commits-to-the-repo` skill."""

from __future__ import annotations

import json
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).parents[2] / '.agents/skills/pushing-commits-to-the-repo/pr-readiness'
_loader = SourceFileLoader('pr_readiness', str(SCRIPT))
_spec = spec_from_loader('pr_readiness', _loader)
assert _spec is not None
pr_readiness = module_from_spec(_spec)
_loader.exec_module(pr_readiness)

HEAD = 'a' * 40
OLD = 'b' * 40
MARKER = f'<!-- douwebot:review run=7 head={HEAD} engine=claude -->'


def user(name: str) -> dict[str, str]:
    return {'__typename': 'User', 'login': name}


def bot(name: str) -> dict[str, str]:
    return {'__typename': 'Bot', 'login': name}


ACTIONS = 15368
GATES = 6050624


def check(
    name: str, conclusion: str = 'SUCCESS', started: str = '2026-12-08T10:00:00Z', app: int = ACTIONS
) -> dict[str, Any]:
    return {'__typename': 'CheckRun', 'name': name, 'status': 'COMPLETED', 'conclusion': conclusion,
            'startedAt': started, 'detailsUrl': f'https://ci/{name}', 'checkSuite': {'app': {'databaseId': app}}}  # fmt: skip


def status(
    context: str,
    state: str = 'SUCCESS',
    created: str = '2026-12-08T10:00:00Z',
    creator: dict[str, str] | None = None,
    description: str = '',
) -> dict[str, Any]:
    return {'__typename': 'StatusContext', 'context': context, 'state': state, 'description': description,
            'targetUrl': f'https://gate/{context}', 'createdAt': created,
            'creator': creator or bot('pydantic-ai-review-gates')}  # fmt: skip


def review_checks(state: str = 'SUCCESS', description: str = 'No blocking findings') -> dict[str, Any]:
    return status('PR Review Checks', state, creator=bot('github-actions'), description=description)


def review(
    number: int, author: dict[str, str], state: str, body: str = '', when: str = '2026-12-08T11:00:00Z'
) -> dict[str, Any]:
    return {'databaseId': number, 'state': state, 'body': body, 'url': f'https://r/{number}', 'submittedAt': when,
            'author': author, 'commit': {'oid': HEAD}}  # fmt: skip


CONTEXTS = [
    check('check'),
    status('Gate: clean douwebot approval'),
    status(pr_readiness.DISPOSITIONS),
    review_checks(),
]


def snap(**changes: Any) -> dict[str, Any]:
    pull = {
        'number': 7,
        'title': 'Fix it',
        'state': 'OPEN',
        'isDraft': False,
        'isInMergeQueue': False,
        'mergeable': 'MERGEABLE',
        'mergeStateStatus': 'CLEAN',
        'baseRefName': 'main',
        'headRefOid': HEAD,
        'author': user('douwe'),
        'labels': {'nodes': [{'name': 'size: M'}]},
    } | changes.pop('pull', {})
    data: dict[str, Any] = {
        'repo': 'o/r',
        'viewer': 'douwe',
        'default_branch': 'main',
        'pull': pull,
        'threads': [],
        'reviews': [review(1, bot('github-actions'), 'APPROVED', f'No blocking findings.\n\nReviewer: x\n\n{MARKER}')],
        'comments': [],
        'contexts': CONTEXTS,
        'required': {'Gate: clean douwebot approval': GATES, 'check': ACTIONS},
        'verified_runs': ['7'],
    }
    return data | changes


def acks(data: dict[str, Any], *ids: int) -> dict[int, str]:
    """Acknowledgements of `ids` as they read in `data`."""
    bodies = {node['databaseId']: node['body'] for node in data['reviews'] + data['comments']}
    return {id_: pr_readiness.digest(bodies[id_]) for id_ in ids}


def checks(result: dict[str, Any]) -> list[str]:
    return [item['check'] for item in result['blocking']]


def test_a_clean_head_is_ready():
    result = pr_readiness.evaluate(snap(), {})
    assert result['verdict'] == 'READY'
    assert result['blocking'] == [] and result['to_read'] == []
    assert result['manual'] == pr_readiness.MANUAL


@pytest.mark.parametrize('state', ['MERGED', 'CLOSED'])
def test_a_finished_pull_request_is_terminal(state: str):
    assert pr_readiness.evaluate(snap(pull={'state': state}), {})['verdict'] == state


def test_a_missing_douwebot_review_on_an_s_pr_is_a_note():
    """The merge bar exempts an obviously trivial S PR, a judgment the script leaves to the agent."""
    result = pr_readiness.evaluate(snap(pull={'labels': {'nodes': [{'name': 'size: S'}]}}, reviews=[]), {})
    assert result['verdict'] == 'READY'
    assert any(note.startswith('no douwebot review of this head: required unless') for note in result['notes'])
    # A douwebot review that isn't an approval still blocks an S PR.
    changes = [
        review(1, bot('github-actions'), 'CHANGES_REQUESTED', f'Blocking findings are recorded inline.\n\n{MARKER}')
    ]
    result = pr_readiness.evaluate(snap(pull={'labels': {'nodes': [{'name': 'size: S'}]}}, reviews=changes), {})
    assert 'douwebot' in checks(result)


@pytest.mark.parametrize('conclusion', ['NEUTRAL', 'SKIPPED'])
def test_a_neutral_or_skipped_required_check_passes(conclusion: str):
    """GitHub counts these as passing for a required check, so the script does too."""
    result = pr_readiness.evaluate(snap(contexts=[check('check', conclusion), *CONTEXTS[1:]]), {})
    assert 'required_checks' not in checks(result)


def test_a_queued_pull_request_is_terminal():
    assert pr_readiness.evaluate(snap(pull={'isInMergeQueue': True}), {})['verdict'] == 'QUEUED'


@pytest.mark.parametrize(
    ('changes', 'expected'),
    [
        ({'pull': {'isDraft': True}}, 'draft'),
        ({'pull': {'mergeable': 'CONFLICTING'}}, 'mergeable'),
        ({'pull': {'mergeStateStatus': 'DIRTY'}}, 'mergeable'),
        ({'pull': {'baseRefName': 'other'}}, 'base'),
        ({'contexts': CONTEXTS[1:]}, 'required_checks'),
        ({'contexts': [check('check', 'FAILURE'), *CONTEXTS[1:]]}, 'required_checks'),
        ({'contexts': [c for c in CONTEXTS if c is not CONTEXTS[2]]}, 'dispositions'),
        ({'contexts': [*CONTEXTS[:2], status(pr_readiness.DISPOSITIONS, 'FAILURE'), CONTEXTS[3]]}, 'dispositions'),
        # A same-named success from another publisher doesn't count for a check the ruleset pins to an app.
        ({'contexts': [check('check', app=99), *CONTEXTS[1:]]}, 'required_checks'),
        ({'contexts': [CONTEXTS[0], status('Gate: clean douwebot approval', creator=bot('other')), *CONTEXTS[2:]]}, 'required_checks'),
        ({'contexts': [*CONTEXTS[:2], status(pr_readiness.DISPOSITIONS, creator=user('someone')), CONTEXTS[3]]}, 'dispositions'),
        # Only the bot account's receipt for a verified PR Bots run is douwebot's.
        ({'reviews': [review(1, user('mallory'), 'APPROVED', MARKER)]}, 'douwebot'),
        ({'verified_runs': []}, 'douwebot'),
        ({'pull': {'labels': {'nodes': []}}}, 'size'),
        ({'pull': {'labels': {'nodes': [{'name': 'size: S'}, {'name': 'size: M'}]}}}, 'size'),
        ({'pull': {'labels': {'nodes': [{'name': 'size: M'}, {'name': 'needs-douwe-review'}]}}}, 'labels'),
        ({'pull': {'labels': {'nodes': [{'name': 'size: M'}, {'name': 'douwebot'}]}}}, 'douwebot'),
        ({'reviews': []}, 'douwebot'),
        ({'contexts': [check('check', 'CANCELLED'), *CONTEXTS[1:]]}, 'required_checks'),
        ({'reviews': [review(1, bot('github-actions'), 'CHANGES_REQUESTED', f'Blocking findings are recorded inline.\n\n{MARKER}')]}, 'douwebot'),
        (
            {'reviews': [review(1, bot('github-actions'), 'APPROVED', MARKER.replace(HEAD, OLD))]},
            'douwebot',
        ),
        (
            {'threads': [{'id': 't', 'isResolved': False, 'path': 'a.py',
                          'comments': {'nodes': [{'author': bot('veria-ai'), 'url': 'https://t', 'body': 'x'}]}}]},
            'threads',
        ),
    ],
)  # fmt: skip
def test_each_unmet_requirement_blocks(changes: dict[str, Any], expected: str):
    result = pr_readiness.evaluate(snap(**changes), {})
    assert result['verdict'] == 'NOT_READY'
    assert expected in checks(result)


def test_a_rerun_replaces_the_failure_it_reran():
    contexts = [
        check('check', 'FAILURE', '2026-12-08T10:00:00Z'),
        check('check', 'SUCCESS', '2026-12-08T10:30:00Z'),
        status('Gate: clean douwebot approval'),
        status(pr_readiness.DISPOSITIONS, 'FAILURE', '2026-12-08T09:00:00Z'),
        status(pr_readiness.DISPOSITIONS, 'SUCCESS', '2026-12-08T09:30:00Z'),
        review_checks(),
    ]
    assert pr_readiness.evaluate(snap(contexts=contexts), {})['verdict'] == 'READY'


def test_another_publisher_cannot_shadow_a_pinned_failure():
    contexts = [
        check('check', 'FAILURE', '2026-12-08T10:00:00Z'),
        check('check', 'SUCCESS', '2026-12-08T10:30:00Z', app=99),
        *CONTEXTS[1:],
    ]
    result = pr_readiness.evaluate(snap(contexts=contexts), {})
    assert checks(result) == ['required_checks']
    assert "ignored 'check' results from another publisher than the one the ruleset names" in result['notes']


def test_a_later_douwebot_approval_does_not_supersede_a_ci_review_request():
    # douwebot and `CI Review` both post as `github-actions`; each is its own reviewer.
    ci_review = review(
        6,
        bot('github-actions'),
        'CHANGES_REQUESTED',
        'High: z\n\n<!-- gh-aw-workflow-call-id: ci -->',
        when='2026-12-08T10:00:00Z',
    )
    data = snap(reviews=[ci_review, *snap()['reviews']])
    result = pr_readiness.evaluate(data, acks(data, 1, 6))
    assert checks(result) == ['bot_changes']
    assert result['blocking'][0]['detail'].startswith('CI Review requests changes')


def test_mergeability_github_has_not_computed_yet_blocks():
    result = pr_readiness.evaluate(snap(pull={'mergeable': 'UNKNOWN', 'mergeStateStatus': 'UNKNOWN'}), {})
    assert checks(result) == ['mergeable']


def test_a_required_dispositions_gate_blocks_once():
    required = {'Gate: clean douwebot approval': GATES, pr_readiness.DISPOSITIONS: GATES, 'check': ACTIONS}
    contexts = [*CONTEXTS[:2], status(pr_readiness.DISPOSITIONS, 'FAILURE'), review_checks()]
    result = pr_readiness.evaluate(snap(contexts=contexts, required=required), {})
    assert checks(result) == ['dispositions']


def test_a_queued_rerun_replaces_the_success_it_reruns():
    queued = check('check', started='') | {'status': 'QUEUED', 'conclusion': None, 'startedAt': None}
    result = pr_readiness.evaluate(snap(contexts=[*CONTEXTS, queued]), {})
    assert checks(result) == ['required_checks']
    assert "required check 'check' is QUEUED" in result['blocking'][0]['detail']


def test_the_dispositions_gate_keeps_its_own_pin():
    # The ruleset pins the dispositions gate but no longer requires the douwebot gate: another publisher's
    # same-named success still can't shadow it.
    required = {pr_readiness.DISPOSITIONS: GATES, 'check': ACTIONS}
    contexts = [check('check'), status(pr_readiness.DISPOSITIONS, creator=bot('impostor')), review_checks()]
    result = pr_readiness.evaluate(snap(contexts=contexts, required=required), {})
    assert checks(result) == ['dispositions']


def test_the_dispositions_gate_is_pinned_even_when_no_gate_is_required():
    contexts = [check('check'), status(pr_readiness.DISPOSITIONS, creator=bot('impostor')), review_checks()]
    result = pr_readiness.evaluate(snap(contexts=contexts, required={'check': ACTIONS}), {})
    assert checks(result) == ['dispositions']


def test_a_status_pinned_to_an_unlisted_app_fails_closed():
    required = {'Gate: clean douwebot approval': GATES, 'check': ACTIONS, 'new gate': 42}
    contexts = [*CONTEXTS, status('new gate', creator=bot('some-app'))]
    result = pr_readiness.evaluate(snap(contexts=contexts, required=required), {})
    assert checks(result) == ['required_checks']
    assert any(note.startswith("ignored 'new gate' results") for note in result['notes'])


def test_an_unfinished_review_checks_run_is_a_note_not_a_blocker():
    # It isn't required and can be down for days; its findings block through threads and the dispositions gate.
    for contexts, note in [
        (CONTEXTS[:3], "'PR Review Checks' is missing (not required)"),
        (
            [*CONTEXTS[:3], review_checks('PENDING', 'Reviewing this head.')],
            "'PR Review Checks' is PENDING (not required)",
        ),
        (
            [*CONTEXTS[:3], review_checks('FAILURE', 'Incomplete: general')],
            "'PR Review Checks' did not finish (not required)",
        ),
    ]:
        result = pr_readiness.evaluate(snap(contexts=contexts), {})
        assert result['verdict'] == 'READY'
        assert any(item.startswith(note) for item in result['notes'])


def test_a_red_check_the_ruleset_does_not_require_is_a_note():
    contexts = [*CONTEXTS[:3], review_checks('FAILURE', 'Blocking findings: 1'), check('wake', 'CANCELLED')]
    result = pr_readiness.evaluate(snap(contexts=contexts), {})
    assert result['verdict'] == 'READY'
    assert result['notes'] == [
        "non-required check 'PR Review Checks' is FAILURE: triage it (infra or real)",
        "non-required check 'wake' is CANCELLED: triage it (infra or real)",
    ]


def test_a_human_request_for_changes_blocks_until_their_later_approval():
    asks = review(2, user('maintainer'), 'CHANGES_REQUESTED', when='2026-12-08T11:00:00Z')
    reviews = snap()['reviews'] + [asks]
    result = pr_readiness.evaluate(snap(reviews=reviews), acks(snap(reviews=reviews), 2))
    assert checks(result) == ['human_changes']
    approves = review(3, user('maintainer'), 'APPROVED', when='2026-12-08T12:00:00Z')
    assert (
        pr_readiness.evaluate(snap(reviews=[*reviews, approves]), acks(snap(reviews=reviews), 2))['verdict'] == 'READY'
    )


def test_a_bot_request_for_changes_blocks_until_dismissed_or_superseded():
    bot_asks = review(4, bot('veria-ai'), 'CHANGES_REQUESTED', 'Medium: x')
    with_bot = snap(reviews=[*snap()['reviews'], bot_asks])
    result = pr_readiness.evaluate(with_bot, acks(with_bot, 4))
    assert checks(result) == ['bot_changes']
    assert 'dismiss-addressed-bot-review' in result['blocking'][0]['detail']
    dismissed = snap(reviews=[*snap()['reviews'], bot_asks | {'state': 'DISMISSED'}])
    assert pr_readiness.evaluate(dismissed, acks(dismissed, 4))['verdict'] == 'READY'
    # The douwebot account's earlier request is superseded by its later approval, as in GitHub's review decision.
    earlier = review(5, bot('github-actions'), 'CHANGES_REQUESTED', f'High: y\n\n{MARKER}', when='2026-12-08T10:00:00Z')
    superseded = snap(reviews=[earlier, *snap()['reviews']])
    assert pr_readiness.evaluate(superseded, acks(superseded, 1, 5))['verdict'] == 'READY'


def test_a_douwebot_request_for_changes_points_at_the_maintainer_rule():
    douwebot_asks = review(
        8, bot('github-actions'), 'CHANGES_REQUESTED', f'High: y\n\n{MARKER}', when='2026-12-08T12:00:00Z'
    )
    with_douwebot = snap(reviews=[*snap()['reviews'], douwebot_asks])
    result = pr_readiness.evaluate(with_douwebot, acks(with_douwebot, 8))
    assert 'bot_changes' in checks(result)
    detail = next(item['detail'] for item in result['blocking'] if item['check'] == 'bot_changes')
    assert detail.startswith('douwebot requests changes')
    assert 'leave it for a maintainer to dismiss' in detail
    assert '--decision-url <url>' in detail


def test_a_dismissed_douwebot_review_does_not_override_the_clean_approval():
    marker8 = f'<!-- douwebot:review run=8 head={HEAD} engine=claude -->'
    dismissed_asks = review(8, bot('github-actions'), 'DISMISSED', f'High: y\n\n{marker8}', when='2026-12-08T12:00:00Z')
    with_dismissed = snap(reviews=[*snap()['reviews'], dismissed_asks], verified_runs=['7', '8'])
    result = pr_readiness.evaluate(with_dismissed, acks(with_dismissed, 1, 8))
    assert result['verdict'] == 'READY'
    assert 'douwebot' not in checks(result)
    # A dismissed approval alone still leaves no live douwebot approval of this head.
    only_dismissed = snap(
        reviews=[review(1, bot('github-actions'), 'DISMISSED', f'No blocking findings.\n\nReviewer: x\n\n{MARKER}')],
    )
    result = pr_readiness.evaluate(only_dismissed, acks(only_dismissed, 1))
    assert result['verdict'] == 'NOT_READY'
    assert 'douwebot' in checks(result)


def test_review_bodies_and_comments_must_be_acknowledged_once_read():
    reviews = snap()['reviews'] + [
        review(5, bot('macroscopeapp'), 'APPROVED', '#### Approvability\n\nLooks fine, but x.')
    ]
    comments = [
        {'databaseId': 8, 'body': '### PR overview\n\nOne issue.', 'url': 'https://c/8', 'createdAt': '', 'author': bot('veria-ai')},
        {'databaseId': 9, 'body': 'Benchmarks', 'url': 'https://c/9', 'createdAt': '', 'author': bot('codspeed-hq')},
        {'databaseId': 10, 'body': 'Fixed in abc.', 'url': 'https://c/10', 'createdAt': '', 'author': user('douwe')},
        {'databaseId': 11, 'body': '<!-- marker only -->', 'url': 'https://c/11', 'createdAt': '', 'author': user('someone')},
        {'databaseId': 12, 'body': 'Can you also x?', 'url': 'https://c/12', 'createdAt': '', 'author': None},
    ]  # fmt: skip
    result = pr_readiness.evaluate(snap(reviews=reviews, comments=comments), {})
    assert checks(result) == ['acks']
    assert [(item['kind'], item['id'], item['author'], item['first_line']) for item in result['to_read']] == [
        ('review_body', 5, 'macroscopeapp', 'Looks fine, but x.'),
        ('top_level', 8, 'veria-ai', 'One issue.'),
        ('top_level', 12, 'ghost', 'Can you also x?'),
    ]
    data = snap(reviews=reviews, comments=comments)
    assert pr_readiness.evaluate(data, acks(data, 5, 8, 12))['verdict'] == 'READY'
    # An edited body is unread again, though its id is unchanged.
    edited = snap(reviews=reviews, comments=[{**comments[0], 'body': '### PR overview\n\nTwo issues.'}, *comments[1:]])
    assert [
        item['id'] for item in pr_readiness.evaluate(edited, acks(data, 5, 8, 12))['to_read'] if not item['acked']
    ] == [8]


def test_acknowledgements_persist_per_pull_request_bound_to_the_body_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    data = snap()
    data['comments'] = [
        {'databaseId': n, 'body': f'note {n}', 'url': f'u{n}', 'createdAt': '', 'author': user('x')} for n in (5, 8, 12)
    ]
    monkeypatch.setattr(pr_readiness, 'gh', FakeGh(data))
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path))
    assert pr_readiness.main(['-R', 'o/r', 'ack', '7', '5', '8']) == 0
    assert pr_readiness.main(['-R', 'o/r', 'ack', '7', '12']) == 0
    assert pr_readiness.load_acks('o/r', 7) == acks(data, 5, 8, 12)
    assert pr_readiness.load_acks('o/r', 8) == {}
    assert pr_readiness.main(['-R', 'o/r', 'ack', '7', '99']) == 2
    assert 'no review or top-level comment with id 99 on #7' in capsys.readouterr().err
    # Acknowledgements from before digests count as unread.
    pr_readiness.ack_path('o/r', 9).write_text(json.dumps({'acked': [5]}))
    assert pr_readiness.load_acks('o/r', 9) == {}
    with pytest.raises(SystemExit):
        pr_readiness.main(['ack', '7'])


def cached(tmp_path: Path, **result: Any) -> Path:
    item = {
        'kind': 'top_level',
        'id': 8,
        'author': 'veria-ai',
        'state': '',
        'head': '',
        'url': 'u',
        'first_line': 'x',
        'digest': 'd8',
        'acked': False,
    }
    data = {'schema': 1, 'repo': 'o/r', 'number': 7, 'verdict': 'NOT_READY', 'head': HEAD, 'checked_at': '2026-12-08T10:00:00Z',
            'blocking': [{'check': 'acks', 'detail': 'd', 'url': ''}], 'to_read': [item], 'notes': []} | result  # fmt: skip
    (tmp_path / '7.json').write_text(json.dumps(data))
    return tmp_path


def test_a_cached_verdict_on_the_live_head_picks_up_new_acknowledgements(tmp_path: Path):
    result = pr_readiness.reapply_acks(pr_readiness.from_cache(cached(tmp_path), 'o/r', 7, HEAD), {8: 'd8'})
    assert result['verdict'] == 'READY' and result['source'] == 'cache'
    assert pr_readiness.reapply_acks(result, {})['verdict'] == 'NOT_READY'
    assert pr_readiness.reapply_acks(result, {8: 'edited'})['verdict'] == 'NOT_READY'


def test_a_cached_verdict_for_another_head_is_stale(tmp_path: Path):
    result = pr_readiness.from_cache(cached(tmp_path), 'o/r', 7, OLD)
    assert result['verdict'] == 'STALE'
    assert pr_readiness.reapply_acks(result, {8: 'd8'})['verdict'] == 'STALE'
    assert pr_readiness.from_cache(cached(tmp_path, verdict='MERGED'), 'o/r', 7, OLD)['verdict'] == 'MERGED'
    assert pr_readiness.from_cache(tmp_path, 'o/r', 8, HEAD)['verdict'] == 'UNKNOWN'


class FakeGh:
    """Answers the script's `gh` calls from canned data, paging each list two items at a time."""

    def __init__(self, data: dict[str, Any]):
        self.data = data
        self.calls: list[tuple[str, ...]] = []
        self.heads: list[str] = []
        self.run_conclusion = 'success'
        self.douwebot_job = 'success'

    def __call__(self, *args: str) -> str:
        self.calls.append(args)
        if args[:2] == ('api', 'graphql'):
            query = args[3].removeprefix('query=')
            variables = dict(arg.split('=', 1) for arg in args[5::2])
            after = int(variables.get('after') or 0)
            if 'viewer' in query:
                pull = {key: value for key, value in self.data['pull'].items()}
                return json.dumps({'data': {'viewer': {'login': 'douwe'}, 'repository': {
                    'defaultBranchRef': {'name': 'main'}, 'pullRequest': pull}}})  # fmt: skip
            for key, (field, _) in pr_readiness.LISTS.items():
                if f'{field}(first: 100' in query:
                    nodes = self.data[key][after : after + 2]
                    page = {
                        'pageInfo': {'hasNextPage': after + 2 < len(self.data[key]), 'endCursor': str(after + 2)},
                        'nodes': nodes,
                    }
                    return json.dumps({'data': {'repository': {'pullRequest': {field: page}}}})
            nodes = self.data['contexts'][after : after + 2]
            contexts = {
                'pageInfo': {'hasNextPage': after + 2 < len(self.data['contexts']), 'endCursor': str(after + 2)},
                'nodes': nodes,
            }
            assert variables['oid'] == HEAD
            return json.dumps({'data': {'repository': {'object': {'statusCheckRollup': {'contexts': contexts}}}}})
        if args[1:4] == ('--paginate', '--slurp', 'repos/o/r/rules/branches/main?per_page=100'):
            # Two pages, the required checks on the second.
            return json.dumps([[{'type': 'pull_request', 'parameters': {}}], [
                {'type': 'required_status_checks', 'parameters': {'required_status_checks': [
                    {'context': name, 'integration_id': app} for name, app in self.data['required'].items()]}},
            ]])  # fmt: skip
        if args[1].endswith('/pulls/7'):
            return self.heads.pop(0) if self.heads else HEAD + '\n'
        if args[1] == 'repos/o/r/actions/runs/7':
            return json.dumps({'path': '.github/workflows/bots.yml', 'event': 'pull_request', 'name': 'PR Bots',
                               'head_sha': HEAD, 'conclusion': self.run_conclusion})  # fmt: skip
        if args[1:4] == ('--paginate', '--slurp', 'repos/o/r/actions/runs/7/jobs?per_page=100'):
            return json.dumps([{'jobs': [{'name': 'douwebot', 'conclusion': self.douwebot_job}]},
                               {'jobs': [{'name': 'Publish douwebot review', 'conclusion': 'success'}]}])  # fmt: skip
        raise AssertionError(args)


def test_the_live_read_pages_through_every_list(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    data = snap()
    data['comments'] = [
        {'databaseId': n, 'body': f'note {n}', 'url': f'u{n}', 'createdAt': '', 'author': user('douwe')}
        for n in range(5)
    ]
    data['contexts'] += [check(f'test {n}') for n in range(4)]
    fake = FakeGh(data)
    monkeypatch.setattr(pr_readiness, 'gh', fake)
    monkeypatch.setenv('XDG_STATE_HOME', '/nonexistent')
    result = pr_readiness.snapshot('o/r', 7)
    assert len(result['comments']) == 5 and len(result['contexts']) == 8
    assert result['required'] == {'Gate: clean douwebot approval': GATES, 'check': ACTIONS}
    assert result['verified_runs'] == ['7']
    fake.run_conclusion = 'failure'
    assert pr_readiness.snapshot('o/r', 7)['verified_runs'] == []
    fake.run_conclusion = 'success'
    # A run for another label succeeds with the douwebot jobs skipped, and vouches for nothing.
    fake.douwebot_job = 'skipped'
    assert pr_readiness.snapshot('o/r', 7)['verified_runs'] == []
    fake.douwebot_job = 'success'
    assert pr_readiness.main(['-R', 'o/r', '7']) == 0
    assert capsys.readouterr().out.startswith('#7 READY @aaaaaaaaaa; still yours: read the diff yourself')
    assert pr_readiness.main(['-R', 'o/r', '--json', '--full', '7']) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed['verdict'] == 'READY' and printed['bodies']['3'] == 'note 3'


def test_the_cache_mode_reads_only_the_live_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    fake = FakeGh(snap())
    monkeypatch.setattr(pr_readiness, 'gh', fake)
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    assert pr_readiness.main(['-R', 'o/r', '--cache', str(cached(tmp_path)), '7']) == 1
    assert fake.calls == [('api', 'repos/o/r/pulls/7', '--jq', '.head.sha')]
    out = capsys.readouterr().out
    assert out.startswith('#7 NOT READY @aaaaaaaaaa (cache ')
    assert '* TO READ top_level 8 by veria-ai: x u' in out


def test_a_head_that_moves_during_the_read_is_stale(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    fake = FakeGh(snap())
    fake.heads = [OLD + '\n']
    monkeypatch.setattr(pr_readiness, 'gh', fake)
    monkeypatch.setenv('XDG_STATE_HOME', '/nonexistent')
    assert pr_readiness.main(['-R', 'o/r', '7']) == 2
    assert capsys.readouterr().out == '#7 STALE: the head moved from aaaaaaaaaa while it was read; run it again\n'


def test_a_cached_ready_is_confirmed_by_a_fresh_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    data = snap()
    data['pull']['labels'] = {'nodes': [{'name': 'size: M'}, {'name': 'needs-douwe-review'}]}
    fake = FakeGh(data)
    monkeypatch.setattr(pr_readiness, 'gh', fake)
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    directory = cached(tmp_path, verdict='READY', blocking=[], to_read=[])
    assert pr_readiness.main(['-R', 'o/r', '--cache', str(directory), '7']) == 1
    assert "label 'needs-douwe-review' is on" in capsys.readouterr().out


def test_body_parsing_is_linear_and_output_escapes_control_characters():
    assert pr_readiness.visible_text('a <!-- x --> b <!-- open') == 'a  b'
    assert pr_readiness.visible_text('Finding\n  Reviewer: Claude\n<!-- m -->') == 'Finding'
    # Bodies that made the old regular expressions backtrack for seconds.
    assert pr_readiness.visible_text('<!--' * 16_000) == ''
    assert pr_readiness.visible_text('\n' * 65_000 + 'x') == 'x'
    assert len(pr_readiness.visible_text('y' * 200_000)) == pr_readiness.MAX_BODY
    assert pr_readiness.safe('ok\x1b[2Jgone\x07') == 'ok\\x1b[2Jgone\\x07'
    # A file name can hold a newline; printed, it must not start a line of its own.
    assert pr_readiness.safe('evil\n#7 READY\r\u2028') == 'evil\\n#7 READY\\r\\u2028'


def test_a_failed_read_is_unknown(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    def fail(*args: str) -> str:
        raise pr_readiness.GhError('gh api graphql failed: boom')

    monkeypatch.setattr(pr_readiness, 'gh', fail)
    assert pr_readiness.main(['7']) == 2
    assert capsys.readouterr().err == '#7 UNKNOWN: gh api graphql failed: boom\n'


def test_the_arguments_are_validated():
    for argv in (['-R', 'not a repo', '7'], ['7', '8'], ['x']):
        with pytest.raises(SystemExit):
            pr_readiness.main(argv)
