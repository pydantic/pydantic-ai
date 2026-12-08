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


def check(name: str, conclusion: str = 'SUCCESS', started: str = '2026-12-08T10:00:00Z') -> dict[str, Any]:
    return {'__typename': 'CheckRun', 'name': name, 'status': 'COMPLETED', 'conclusion': conclusion,
            'startedAt': started, 'detailsUrl': f'https://ci/{name}'}  # fmt: skip


def status(context: str, state: str = 'SUCCESS', created: str = '2026-12-08T10:00:00Z') -> dict[str, Any]:
    return {'__typename': 'StatusContext', 'context': context, 'state': state, 'description': '',
            'targetUrl': f'https://gate/{context}', 'createdAt': created}  # fmt: skip


def review(
    number: int, author: dict[str, str], state: str, body: str = '', when: str = '2026-12-08T11:00:00Z'
) -> dict[str, Any]:
    return {'databaseId': number, 'state': state, 'body': body, 'url': f'https://r/{number}', 'submittedAt': when,
            'author': author, 'commit': {'oid': HEAD}}  # fmt: skip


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
        'contexts': [check('check'), status('Gate: clean douwebot approval'), status(pr_readiness.DISPOSITIONS)],
        'required': ['Gate: clean douwebot approval', 'check'],
    }
    return data | changes


def checks(result: dict[str, Any]) -> list[str]:
    return [item['check'] for item in result['blocking']]


def test_a_clean_head_is_ready():
    result = pr_readiness.evaluate(snap(), set())
    assert result['verdict'] == 'READY'
    assert result['blocking'] == [] and result['to_read'] == []
    assert result['manual'] == pr_readiness.MANUAL


@pytest.mark.parametrize('state', ['MERGED', 'CLOSED'])
def test_a_finished_pull_request_is_terminal(state: str):
    assert pr_readiness.evaluate(snap(pull={'state': state}), set())['verdict'] == state


def test_a_queued_pull_request_is_terminal():
    assert pr_readiness.evaluate(snap(pull={'isInMergeQueue': True}), set())['verdict'] == 'QUEUED'


@pytest.mark.parametrize(
    ('changes', 'expected'),
    [
        ({'pull': {'isDraft': True}}, 'draft'),
        ({'pull': {'mergeable': 'CONFLICTING'}}, 'mergeable'),
        ({'pull': {'mergeStateStatus': 'DIRTY'}}, 'mergeable'),
        ({'pull': {'baseRefName': 'other'}}, 'base'),
        ({'contexts': [status('Gate: clean douwebot approval'), status(pr_readiness.DISPOSITIONS)]}, 'required_checks'),
        (
            {'contexts': [check('check', 'FAILURE'), status('Gate: clean douwebot approval'), status(pr_readiness.DISPOSITIONS)]},
            'required_checks',
        ),
        ({'contexts': [check('check'), status('Gate: clean douwebot approval')]}, 'dispositions'),
        (
            {'contexts': [check('check'), status('Gate: clean douwebot approval'), status(pr_readiness.DISPOSITIONS, 'FAILURE')]},
            'dispositions',
        ),
        ({'pull': {'labels': {'nodes': []}}}, 'size'),
        ({'pull': {'labels': {'nodes': [{'name': 'size: S'}, {'name': 'size: M'}]}}}, 'size'),
        ({'pull': {'labels': {'nodes': [{'name': 'size: M'}, {'name': 'needs-durable-exec-review'}]}}}, 'labels'),
        ({'pull': {'labels': {'nodes': [{'name': 'size: M'}, {'name': 'douwebot'}]}}}, 'douwebot'),
        ({'reviews': []}, 'douwebot'),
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
    result = pr_readiness.evaluate(snap(**changes), set())
    assert result['verdict'] == 'NOT_READY'
    assert expected in checks(result)


def test_a_rerun_replaces_the_failure_it_reran():
    contexts = [
        check('check', 'FAILURE', '2026-12-08T10:00:00Z'),
        check('check', 'SUCCESS', '2026-12-08T10:30:00Z'),
        status('Gate: clean douwebot approval'),
        status(pr_readiness.DISPOSITIONS, 'FAILURE', '2026-12-08T09:00:00Z'),
        status(pr_readiness.DISPOSITIONS, 'SUCCESS', '2026-12-08T09:30:00Z'),
    ]
    assert pr_readiness.evaluate(snap(contexts=contexts), set())['verdict'] == 'READY'


def test_a_red_check_the_ruleset_does_not_require_is_a_note():
    contexts = snap()['contexts'] + [status('PR Review Checks', 'FAILURE'), check('wake', 'CANCELLED')]
    result = pr_readiness.evaluate(snap(contexts=contexts), set())
    assert result['verdict'] == 'READY'
    assert result['notes'] == [
        "non-required check 'PR Review Checks' is FAILURE: triage it (infra or real)",
        "non-required check 'wake' is CANCELLED: triage it (infra or real)",
    ]


def test_a_human_request_for_changes_blocks_until_their_later_approval():
    asks = review(2, user('maintainer'), 'CHANGES_REQUESTED', when='2026-12-08T11:00:00Z')
    reviews = snap()['reviews'] + [asks]
    result = pr_readiness.evaluate(snap(reviews=reviews), {2})
    assert checks(result) == ['human_changes']
    approves = review(3, user('maintainer'), 'APPROVED', when='2026-12-08T12:00:00Z')
    assert pr_readiness.evaluate(snap(reviews=[*reviews, approves]), {2})['verdict'] == 'READY'
    # A bot asking for changes is douwebot's or a finding's business, not a human's.
    bot_asks = review(4, bot('veria-ai'), 'CHANGES_REQUESTED', 'Medium: x')
    assert 'human_changes' not in checks(pr_readiness.evaluate(snap(reviews=[*snap()['reviews'], bot_asks]), {4}))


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
    result = pr_readiness.evaluate(snap(reviews=reviews, comments=comments), set())
    assert checks(result) == ['acks']
    assert [(item['kind'], item['id'], item['author'], item['first_line']) for item in result['to_read']] == [
        ('review_body', 5, 'macroscopeapp', 'Looks fine, but x.'),
        ('top_level', 8, 'veria-ai', 'One issue.'),
        ('top_level', 12, 'ghost', 'Can you also x?'),
    ]
    assert pr_readiness.evaluate(snap(reviews=reviews, comments=comments), {5, 8, 12})['verdict'] == 'READY'


def test_acknowledgements_persist_per_pull_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path))
    assert pr_readiness.main(['-R', 'o/r', 'ack', '7', '5', '8']) == 0
    assert pr_readiness.main(['-R', 'o/r', 'ack', '7', '12']) == 0
    assert pr_readiness.load_acks('o/r', 7) == {5, 8, 12}
    assert pr_readiness.load_acks('o/r', 8) == set()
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
        'acked': False,
    }
    data = {'schema': 1, 'repo': 'o/r', 'number': 7, 'verdict': 'NOT_READY', 'head': HEAD, 'checked_at': '2026-12-08T10:00:00Z',
            'blocking': [{'check': 'acks', 'detail': 'd', 'url': ''}], 'to_read': [item], 'notes': []} | result  # fmt: skip
    (tmp_path / '7.json').write_text(json.dumps(data))
    return tmp_path


def test_a_cached_verdict_on_the_live_head_picks_up_new_acknowledgements(tmp_path: Path):
    result = pr_readiness.reapply_acks(pr_readiness.from_cache(cached(tmp_path), 'o/r', 7, HEAD), {8})
    assert result['verdict'] == 'READY' and result['source'] == 'cache'
    assert pr_readiness.reapply_acks(result, set())['verdict'] == 'NOT_READY'


def test_a_cached_verdict_for_another_head_is_stale(tmp_path: Path):
    result = pr_readiness.from_cache(cached(tmp_path), 'o/r', 7, OLD)
    assert result['verdict'] == 'STALE'
    assert pr_readiness.reapply_acks(result, {8})['verdict'] == 'STALE'
    assert pr_readiness.from_cache(cached(tmp_path, verdict='MERGED'), 'o/r', 7, OLD)['verdict'] == 'MERGED'
    assert pr_readiness.from_cache(tmp_path, 'o/r', 8, HEAD)['verdict'] == 'UNKNOWN'


class FakeGh:
    """Answers the script's `gh` calls from canned data, paging each list two items at a time."""

    def __init__(self, data: dict[str, Any]):
        self.data = data
        self.calls: list[tuple[str, ...]] = []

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
            commit = {'oid': HEAD, 'statusCheckRollup': {'contexts': contexts}}
            return json.dumps({'data': {'repository': {'pullRequest': {'commits': {'nodes': [{'commit': commit}]}}}}})
        if args[1].endswith('/rules/branches/main'):
            return json.dumps([
                {'type': 'pull_request', 'parameters': {}},
                {'type': 'required_status_checks', 'parameters': {'required_status_checks': [{'context': name} for name in self.data['required']]}},
            ])  # fmt: skip
        if args[1].endswith('/pulls/7'):
            return HEAD + '\n'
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
    assert len(result['comments']) == 5 and len(result['contexts']) == 7
    assert result['required'] == ['Gate: clean douwebot approval', 'check']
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
