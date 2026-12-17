"""Tests for the `review-threads` helper of the `pushing-commits-to-the-repo` skill."""

from __future__ import annotations

import json
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).parents[2] / '.agents/skills/pushing-commits-to-the-repo/review-threads'
_loader = SourceFileLoader('review_threads', str(SCRIPT))
_spec = spec_from_loader('review_threads', _loader)
assert _spec is not None
review_threads = module_from_spec(_spec)
_loader.exec_module(review_threads)


def thread(thread_id: str, resolved: bool = False, more_comments: bool = False) -> dict[str, Any]:
    return {
        'id': thread_id,
        'isResolved': resolved,
        'isOutdated': False,
        'path': 'a.py',
        'line': 3,
        'comments': {
            'pageInfo': {'hasNextPage': more_comments},
            'nodes': [
                {'databaseId': 11, 'author': {'login': 'bot'}, 'body': 'finding', 'url': 'https://c/11'},
                {'databaseId': 12, 'author': None, 'body': 'reply', 'url': 'https://c/12'},
            ],
        },
    }


def page(nodes: list[dict[str, Any]], cursor: str | None = None) -> dict[str, Any]:
    info = {'hasNextPage': cursor is not None, 'endCursor': cursor}
    return {'data': {'repository': {'pullRequest': {'reviewThreads': {'pageInfo': info, 'nodes': nodes}}}}}


class FakeGh:
    def __init__(self, *responses: dict[str, Any]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, ...]] = []
        self.stdins: list[str] = []

    def __call__(self, *args: str, stdin: str = '') -> str:
        self.calls.append(args)
        self.stdins.append(stdin)
        return json.dumps(self.responses.pop(0))


def run(monkeypatch: pytest.MonkeyPatch, fake: FakeGh, *argv: str) -> int:
    monkeypatch.setattr(review_threads, 'gh', fake)
    return review_threads.main(list(argv))


def test_list_pages_and_skips_resolved(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeGh(page([thread('PRRT_1'), thread('PRRT_2', resolved=True)], 'c1'), page([thread('PRRT_3')]))
    assert run(monkeypatch, fake, 'list', '7') == 0
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [t['id'] for t in printed] == ['PRRT_1', 'PRRT_3']
    assert printed[0]['comments'][1] == {'database_id': 12, 'author': None, 'body': 'reply', 'url': 'https://c/12'}
    assert 'after=c1' in fake.calls[1]
    assert 'owner=pydantic' in fake.calls[0] and 'name=pydantic-ai' in fake.calls[0]


def test_list_all_includes_resolved(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeGh(page([thread('PRRT_1'), thread('PRRT_2', resolved=True)]))
    assert run(monkeypatch, fake, 'list', '--all', '-R', 'octo/repo', '7') == 0
    assert len(capsys.readouterr().out.splitlines()) == 2
    assert 'owner=octo' in fake.calls[0]


def test_list_refuses_a_truncated_thread(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(monkeypatch, FakeGh(page([thread('PRRT_1', more_comments=True)])), 'list', '7') == 1
    captured = capsys.readouterr()
    assert captured.out == ''
    assert 'more than 100 comments' in captured.err


def test_reply_posts_the_file_through_rest_and_resolves(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    body = tmp_path / 'reply.md'
    body.write_text('Fixed in abc: `$(rm -rf ~)` stays literal\n')
    node = {'pullRequest': {'number': 7, 'repository': {'nameWithOwner': 'octo/repo'}}, 'comments': {'nodes': [{'databaseId': 11}]}}  # fmt: skip
    fake = FakeGh(
        {'data': {'node': node}},
        {'html_url': 'https://r/1'},
        {'data': {'resolveReviewThread': {'thread': {'id': 'PRRT_1', 'isResolved': True}}}},
    )
    assert run(monkeypatch, fake, 'reply', 'PRRT_1', '--body-file', str(body), '--resolve') == 0
    assert capsys.readouterr().out.splitlines() == ['https://r/1', 'PRRT_1']
    rest = fake.calls[1]
    assert rest[:4] == ('api', '--method', 'POST', 'repos/octo/repo/pulls/7/comments/11/replies')
    assert rest[4:] == ('--input', '-')
    assert json.loads(fake.stdins[1]) == {'body': 'Fixed in abc: `$(rm -rf ~)` stays literal\n'}


def test_reply_refuses_an_empty_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    body = tmp_path / 'reply.md'
    body.write_text(' \n')
    fake = FakeGh()
    with pytest.raises(SystemExit) as raised:
        run(monkeypatch, fake, 'reply', 'PRRT_1', '--body-file', str(body))
    assert raised.value.code == 2
    assert fake.calls == []


@pytest.mark.parametrize('content', [None, b'\xff\xfe not utf-8'])
def test_reply_refuses_an_unreadable_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes | None
) -> None:
    body = tmp_path / 'reply.md'
    if content is not None:
        body.write_bytes(content)
    fake = FakeGh()
    with pytest.raises(SystemExit) as raised:
        run(monkeypatch, fake, 'reply', 'PRRT_1', '--body-file', str(body))
    assert raised.value.code == 2
    assert fake.calls == []


def test_reply_refuses_a_node_that_is_not_a_thread(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    body = tmp_path / 'reply.md'
    body.write_text('text')
    assert run(monkeypatch, FakeGh({'data': {'node': None}}), 'reply', 'PRRT_1', '--body-file', str(body)) == 1


@pytest.mark.parametrize('argv', [('resolve', '12345'), ('resolve', 'PRRT_1', 'IC_2'), ('list', '-R', 'nope', '7')])
def test_usage_errors_make_no_call(monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...]) -> None:
    fake = FakeGh()
    with pytest.raises(SystemExit) as raised:
        run(monkeypatch, fake, *argv)
    assert raised.value.code == 2
    assert fake.calls == []


def test_resolve_fails_when_the_thread_stays_open(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeGh(
        {'data': {'resolveReviewThread': {'thread': {'id': 'PRRT_1', 'isResolved': True}}}},
        {'data': {'resolveReviewThread': {'thread': {'id': 'PRRT_2', 'isResolved': False}}}},
    )
    assert run(monkeypatch, fake, 'resolve', 'PRRT_1', 'PRRT_2') == 1
    captured = capsys.readouterr()
    assert captured.out.splitlines() == ['PRRT_1']
    assert 'PRRT_2 is still unresolved' in captured.err


def test_graphql_errors_fail(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(monkeypatch, FakeGh({'errors': [{'message': 'nope'}], 'data': None}), 'resolve', 'PRRT_1') == 1
    assert 'GraphQL error' in capsys.readouterr().err


def test_gh_that_cannot_start_is_a_gh_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError(2, 'No such file or directory', 'gh')

    monkeypatch.setattr(review_threads.subprocess, 'run', missing)
    assert review_threads.main(['resolve', 'PRRT_1']) == 1
    assert 'could not run gh' in capsys.readouterr().err
