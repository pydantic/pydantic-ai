from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from pathlib import Path

import check_api_compatibility
import pytest
from check_api_compatibility import (
    Finding,
    collection_entry_changes,
    emit_annotation,
    is_field_description_change,
    is_released,
    literal_member_changes,
    load_allowlist,
    load_waivers,
    parse_findings,
    release_version,
    run_griffe,
)

WAIVER = {
    'against': 'v2.32.1',
    'reason': 'The version policy permits this change.',
    'pull_request': 'https://github.com/pydantic/pydantic-ai/pull/123',
}


def _write_allowlist(tmp_path: Path, allowlist: object = None) -> Path:
    path = tmp_path / 'allowlist.json'
    path.write_text(json.dumps(allowlist or {}), encoding='utf-8')
    return path


def _write_waivers(tmp_path: Path, waivers: Mapping[str, object] | None = None) -> Path:
    """Write a directory with a file per named waiver."""
    directory = tmp_path / 'waivers'
    directory.mkdir()
    for name, waiver in (waivers or {}).items():
        (directory / name).write_text(json.dumps(waiver), encoding='utf-8')
    return directory


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            'git',
            '-C',
            str(repo),
            '-c',
            'user.name=t',
            '-c',
            'user.email=t@example.com',
            '-c',
            'commit.gpgsign=false',
            '-c',
            'tag.gpgSign=false',
            '-c',
            'core.hooksPath=/dev/null',
            *args,
        ],
        check=True,
    )


def _release(repo: Path, tag: str) -> None:
    """Commit everything in `repo` to a new Git repository there, and tag the commit `tag`."""
    _git(repo, 'init', '-q')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '-q', '-m', 'release')
    _git(repo, 'tag', tag)


def _config(tmp_path: Path, allowlist: object = None, waivers: Mapping[str, object] | None = None) -> list[str]:
    """Write an allowlist and waivers, and return the arguments naming them."""
    return [
        '--allowlist',
        str(_write_allowlist(tmp_path, allowlist)),
        '--waivers',
        str(_write_waivers(tmp_path, waivers)),
    ]


def test_fingerprint_identifies_the_exact_finding():
    first = Finding('pydantic_ai', 'old.py', 1, 'Thing.method(arg): Parameter was added as required')
    moved = Finding('pydantic_ai', 'new.py', first.line, first.message)
    shifted = Finding(first.package, first.path, 99, first.message)
    other_package = Finding('pydantic_graph', first.path, first.line, first.message)

    assert first.fingerprint != moved.fingerprint
    assert first.fingerprint == shifted.fingerprint
    assert first.fingerprint != other_package.fingerprint


def test_parse_findings():
    output = (
        'pydantic_ai/messages.py:12: RequestPart: Attribute value was changed: Old -> New\n'
        'pydantic_ai/tools.py:34: Tool.run(ctx): Parameter was added as required\n'
    )

    assert parse_findings('pydantic_ai', output) == [
        Finding('pydantic_ai', 'pydantic_ai/messages.py', 12, 'RequestPart: Attribute value was changed: Old -> New'),
        Finding('pydantic_ai', 'pydantic_ai/tools.py', 34, 'Tool.run(ctx): Parameter was added as required'),
    ]


def test_parse_findings_rejects_unknown_output():
    with pytest.raises(ValueError, match='Unexpected Griffe output'):
        parse_findings('pydantic_ai', 'not a finding')


@pytest.mark.subprocess(reason='parses the output stream and exit code of a real `griffecli` process')
def test_run_griffe_reports_real_griffe_findings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    module = tmp_path / 'fixture_pkg' / '__init__.py'
    module.parent.mkdir()
    module.write_text('from ._names import ModelNames as ModelNames\n\n\ndef greet(name): ...\n', encoding='utf-8')
    # Re-exported from a private module, so only `griffe-public-redundant-aliases` makes Griffe check it.
    names = module.parent / '_names.py'
    names.write_text("from typing import Literal\n\nModelNames = Literal['a']\n", encoding='utf-8')
    _release(tmp_path, 'v1')
    monkeypatch.chdir(tmp_path)

    assert run_griffe('fixture_pkg', '.', 'v1') == []

    module.write_text(
        'from ._names import ModelNames as ModelNames\n\n\ndef greet(name, greeting): ...\n', encoding='utf-8'
    )
    names.write_text("from typing import Literal\n\nModelNames = Literal['a', 'b']\n", encoding='utf-8')

    assert run_griffe('fixture_pkg', '.', 'v1') == [
        Finding(
            'fixture_pkg',
            'fixture_pkg/_names.py',
            3,
            "ModelNames: Attribute value was changed: Literal['a'] -> Literal['a', 'b']",
        ),
        Finding('fixture_pkg', 'fixture_pkg/__init__.py', 4, 'greet(greeting): Parameter was added as required'),
    ]

    with pytest.raises(SystemExit, match='griffecli check missing_pkg failed with exit code 1'):
        run_griffe('missing_pkg', '.', 'v1')

    # Added since the release, as `pydantic_ai_pax` was when `pydantic-clai2` was renamed: nothing to compare.
    (tmp_path / 'new_pkg').mkdir()
    (tmp_path / 'new_pkg' / '__init__.py').write_text('def greet(name): ...\n', encoding='utf-8')
    assert run_griffe('new_pkg', '.', 'v1') == []

    # A release Git can't read fails rather than reading as one without the package.
    with pytest.raises(SystemExit, match='`git ls-tree missing-tag` failed'):
        run_griffe('new_pkg', '.', 'missing-tag')


def test_is_released_reads_a_release_without_its_file_contents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'released.json').write_text('{}', encoding='utf-8')
    _release(source, 'v1')
    _git(source, 'config', 'uploadpack.allowFilter', 'true')
    clone = tmp_path / 'clone'
    _git(tmp_path, 'clone', '-q', '--filter=blob:none', '--no-checkout', source.as_uri(), str(clone))
    monkeypatch.chdir(clone)
    # The clone holds the release's trees but not its blobs, and may not fetch them.
    monkeypatch.setenv('GIT_NO_LAZY_FETCH', '1')

    assert is_released('v1', Path('released.json'))
    assert not is_released('v1', Path('missing.json'))


def test_is_released_resolves_an_absolute_path_inside_the_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'released.json').write_text('{}', encoding='utf-8')
    _release(source, 'v1')
    monkeypatch.chdir(source)

    assert is_released('v1', source / 'released.json')
    assert not is_released('v1', source / 'missing.json')

    with pytest.raises(SystemExit, match='outside the current repository'):
        is_released('v1', tmp_path / 'outside.json')


def test_release_version_only_accepts_release_tags():
    assert release_version('v2.32.1') == (2, 32, 1)
    # An unvalidated `--against` must fail closed, not crash on `int()` conversion.
    assert release_version('main') is None
    assert release_version('v2.32.1rc1') is None
    assert release_version('2.32.1') is None


def test_load_waivers_treats_a_missing_directory_as_empty(tmp_path: Path):
    assert load_waivers(tmp_path / 'waivers') == {}


def test_load_allowlist_and_waivers(tmp_path: Path):
    finding = Finding('pydantic_ai', 'messages.py', 12, 'RequestPart: Attribute value was changed: Old -> New')
    allowlist = _write_allowlist(
        tmp_path,
        {
            'model_name_literals': [{'path': 'models/foo.py', 'symbol': 'LatestFooModelNames'}],
            'growing_collections': [{'path': 'config.py', 'symbol': 'SETTINGS'}],
        },
    )
    waivers = _write_waivers(tmp_path, {f'{finding.fingerprint}.json': WAIVER})

    assert {fingerprint: waiver.against for fingerprint, waiver in load_waivers(waivers).items()} == {
        finding.fingerprint: 'v2.32.1'
    }
    model_name_literals, growing_collections = load_allowlist(allowlist)
    assert model_name_literals == {('models/foo.py', 'LatestFooModelNames')}
    assert growing_collections == {('config.py', 'SETTINGS')}


_LITERAL_MEMBER_CHANGES: list[tuple[str, tuple[set[str], set[str]] | None]] = [
    ("Literal['a'] -> Literal['a', 'b']", ({'b'}, set())),
    ("str | Literal['a'] -> str | Literal['a', 'b']", ({'b'}, set())),
    ("TypeAliasType('Names', Literal['p:a']) -> TypeAliasType('Names', Literal['p:a', 'p:b'])", ({'p:b'}, set())),
    ("str | AllModels -> str | AllModels | Literal['x']", ({'x'}, set())),
    ("Literal['a', 'b'] -> Literal['a']", (set(), {'b'})),
    ("Literal['a', 'b'] -> Literal['b', 'a']", (set(), set())),
    ("Literal['a -> b'] -> Literal['a -> b', 'c']", ({'c'}, set())),
    # A new side of nothing but string `Literal`s passes whatever the old side was; a dropped arm counts as removed.
    ("str | Literal['a'] -> Literal['a']", (set(), {'str'})),
    ("ModelParam -> Literal['a', 'b']", ({'a', 'b'}, {'ModelParam'})),
    ("TypeAliasType('Names', ModelParam) -> TypeAliasType('Names', Literal['a'])", ({'a'}, {'ModelParam'})),
    ("Literal['a', 1] -> Literal['a']", (set(), {"Literal['a', 1]"})),
    ("ModelParam -> str | Literal['a']", None),
    ('LatestNames -> str | LatestNames', None),
    ("ModelParam -> TypeAliasType('Names', Literal['a'])", ({'a'}, {'ModelParam'})),
    ("TypeAliasType('Old', ModelParam) -> TypeAliasType('Names', Literal['a'])", ({'a'}, {'ModelParam'})),
    ("TypeAliasType('Old', Literal['a']) -> TypeAliasType('New', Literal['a'])", (set(), set())),
    (
        "TypeAliasType('Names', Literal['a'], type_params=()) -> TypeAliasType('Names', Literal['a', 'b'])",
        ({'b'}, set()),
    ),
    ("str | Literal['a'] -> unset", None),
    ("str | Literal['a'] -> str | Literal['a'] | int", None),
    ("Literal['a'] -> Literal['a', 1]", None),
    ("TypeAliasType('Old', str | Literal['a']) -> TypeAliasType('New', str | Literal['a', 'b'])", None),
    ("Literal['a' -> Literal['a', 'b']", None),
]


@pytest.mark.parametrize('values, changes', _LITERAL_MEMBER_CHANGES)
def test_literal_member_changes(values: str, changes: tuple[set[str], set[str]] | None):
    assert literal_member_changes(f'Names: Attribute value was changed: {values}') == changes


def test_literal_member_changes_ignores_other_findings():
    assert literal_member_changes('Names: Public object was removed') is None


@pytest.mark.parametrize(
    'message, listed, annotation',
    [
        (
            "Names: Attribute value was changed: Literal['a'] -> Literal['a', 'b']",
            True,
            "::notice file=models.py,line=12::Names: model names added: ['b'], removed: []. "
            'Model-name alias changes need no waiver.\n',
        ),
        (
            "Names: Attribute value was changed: Literal['a', 'b'] -> Literal['a']",
            True,
            "::warning file=models.py,line=12::Names: model names added: [], removed: ['b']. "
            'Model-name alias changes need no waiver. Removing a name from an alias without a `str |` arm is a '
            'permitted compatibility impact: add the `compatibility impact` label and a release note.\n',
        ),
        (
            "Names: Attribute value was changed: ModelParam -> Literal['a']",
            True,
            "::warning file=models.py,line=12::Names: model names added: ['a'], removed: ['ModelParam']. "
            'Model-name alias changes need no waiver. Removing a name from an alias without a `str |` arm is a '
            'permitted compatibility impact: add the `compatibility impact` label and a release note.\n',
        ),
        ("Names: Attribute value was changed: Literal['a'] -> Literal['a', 'b']", False, '::error'),
        ("Names: Attribute value was changed: ModelParam -> str | Literal['a']", True, '::error'),
        ('Names: Public object was removed', True, '::error'),
    ],
)
def test_main_allows_listed_model_name_literal_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    message: str,
    listed: bool,
    annotation: str,
):
    finding = Finding('pydantic_ai', 'models.py', 12, message)
    config = _config(tmp_path, {'model_name_literals': [{'path': 'models.py', 'symbol': 'Names'}] if listed else []})

    def run_griffe(package: str, search_path: str, against: str) -> list[Finding]:
        return [finding]

    monkeypatch.setattr(check_api_compatibility, 'PACKAGES', {'pydantic_ai': 'pydantic_ai_slim'})
    monkeypatch.setattr(check_api_compatibility, 'run_griffe', run_griffe)
    monkeypatch.setattr('sys.argv', ['check_api_compatibility.py', '--against', 'v2.32.1', *config])

    if annotation == '::error':
        with pytest.raises(SystemExit, match='1'):
            check_api_compatibility.main()
    else:
        check_api_compatibility.main()

    assert annotation in capsys.readouterr().out


_COLLECTION_ENTRY_CHANGES: list[tuple[str, tuple[list[str], list[str]] | None]] = [
    ("{'a': 'x'} -> {'a': 'x', 'b': 'y'}", (["'b': 'y'"], [])),
    ("{'a': 'x', 'b': 'y'} -> {'b': 'y', 'a': 'x'}", ([], [])),
    ("{'a': 'x', 'b': 'y'} -> {'a': 'x'}", ([], ["'b': 'y'"])),
    ("{'a': 'x'} -> {'a': 'z'}", (["'a': 'z'"], ["'a': 'x'"])),
    ("{'a -> b': 'x'} -> {'a -> b': 'x', 'c': 'y'}", (["'c': 'y'"], [])),
    ("frozenset({'a'}) -> frozenset({'a', 'b'})", (["'b'"], [])),
    ("{'a'} -> {'b'}", (["'b'"], ["'a'"])),
    ("{'a': 'x'} -> frozenset({'a'})", None),
    ("{'a': Name} -> {'a': Name, 'b': Other}", None),
    ("['a'] -> ['a', 'b']", None),
    ("frozenset({'a'}, key=1) -> frozenset({'a', 'b'})", None),
    ("{'a': 'x' -> {'a': 'x', 'b': 'y'}", None),
    ('{c.name: c for c in (A, B)} -> {c.name: c for c in (A, C, B)}', (['C'], [])),
    ('{c.name: c for c in (A, B)} -> {c.name: c for c in (A,)}', ([], ['B'])),
    ('{c for c in [A]} -> {c for c in [A, B]}', (['B'], [])),
    ('{c.name: c for c in (A, B)} -> {c.id: c for c in (A, B, C)}', None),
    ('{c.name: c for c in (A, B) if c.ok} -> {c.name: c for c in (A, B, C)}', None),
    ('{c.name: c for c in (A, B)} -> {c for c in (A, B, C)}', None),
    ('{c.name: c for c in TYPES} -> {c.name: c for c in TYPES}', None),
    ("tuple(f'p:{m}' for m in ('a', 'b')) -> tuple(f'p:{m}' for m in ('c', 'a', 'b'))", (["'c'"], [])),
    ("tuple(f'p:{m}' for m in ('a', 'b')) -> tuple(f'p:{m}' for m in ('a',))", ([], ["'b'"])),
    ("tuple(f'p:{m}' for m in ('a',)) -> tuple(f'q:{m}' for m in ('a', 'b'))", None),
    ("tuple(f'p:{m}' for m in ('a',)) -> list(f'p:{m}' for m in ('a', 'b'))", None),
    ("(f'p:{m}' for m in ('a',)) -> (f'p:{m}' for m in ('a', 'b'))", None),
]


@pytest.mark.parametrize('values, changes', _COLLECTION_ENTRY_CHANGES)
def test_collection_entry_changes(values: str, changes: tuple[list[str], list[str]] | None):
    assert collection_entry_changes(f'SETTINGS: Attribute value was changed: {values}') == changes


@pytest.mark.parametrize(
    'message, listed, annotation',
    [
        (
            "SETTINGS: Attribute value was changed: {'a': 'x'} -> {'a': 'x', 'b': 'y'}",
            True,
            "::notice file=config.py,line=12::SETTINGS: entries added: [\"'b': 'y'\"]. "
            'Additions to a growing collection need no waiver.\n',
        ),
        ("SETTINGS: Attribute value was changed: {'a': 'x'} -> {'a': 'x', 'b': 'y'}", False, '::error'),
        ("SETTINGS: Attribute value was changed: {'a': 'x', 'b': 'y'} -> {'a': 'x'}", True, '::error'),
        ("SETTINGS: Attribute value was changed: {'a': 'x'} -> {'a': 'z'}", True, '::error'),
        ('SETTINGS: Public object was removed', True, '::error'),
    ],
)
def test_main_allows_additions_to_listed_growing_collections(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    message: str,
    listed: bool,
    annotation: str,
):
    finding = Finding('pydantic_ai', 'config.py', 12, message)
    config = _config(tmp_path, {'growing_collections': [{'path': 'config.py', 'symbol': 'SETTINGS'}] if listed else []})

    def run_griffe(package: str, search_path: str, against: str) -> list[Finding]:
        return [finding]

    monkeypatch.setattr(check_api_compatibility, 'PACKAGES', {'pydantic_ai': 'pydantic_ai_slim'})
    monkeypatch.setattr(check_api_compatibility, 'run_griffe', run_griffe)
    monkeypatch.setattr('sys.argv', ['check_api_compatibility.py', '--against', 'v2.32.1', *config])

    if annotation == '::error':
        with pytest.raises(SystemExit, match='1'):
            check_api_compatibility.main()
    else:
        check_api_compatibility.main()

    assert annotation in capsys.readouterr().out


_FIELD_DESCRIPTION_CHANGES: list[tuple[str, bool]] = [
    ("Field(default=False, description=\"A dir's file.\") -> Field(default=False, description='Every file.')", True),
    ("Field(1, gt=0, description='a -> b') -> Field(1, gt=0, description='c')", True),
    ("Field(default=1, description='Old.') -> Field(default=1)", True),
    ("Field(default=1, description='Old.') -> Field(default=2, description='New.')", False),
    ("Field(1, description='Old.') -> Field(2, description='Old.')", False),
    ("Field(default=1, title='Old', description='Old.') -> Field(default=1, title='New', description='New.')", False),
    ("Field(default=1, description='Old.') -> pydantic.Field(default=1, description='New.')", False),
    ("Field(default=1, description='Old.') -> field(default=1, description='New.')", False),
    ("Field(default=1, description='Old.') -> unset", False),
    ("Field(default=1, description='Old.' -> Field(default=1, description='New.')", False),
]


@pytest.mark.parametrize('values, suppressed', _FIELD_DESCRIPTION_CHANGES)
def test_is_field_description_change(values: str, suppressed: bool):
    assert is_field_description_change(f'Settings.flag: Attribute value was changed: {values}') is suppressed


def test_is_field_description_change_ignores_other_findings():
    assert is_field_description_change('Settings.flag: Public object was removed') is False


@pytest.mark.parametrize(
    'message, annotation',
    [
        (
            "Settings.flag: Attribute value was changed: Field(default=1, description='Old.') -> "
            "Field(default=1, description='New.')",
            '::notice file=settings.py,line=12::Settings.flag: `Field` description changed. '
            'Description changes need no waiver.\n',
        ),
        (
            "Settings.flag: Attribute value was changed: Field(default=1, description='Old.') -> "
            "Field(default=2, description='New.')",
            '::error',
        ),
    ],
)
def test_main_allows_field_description_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], message: str, annotation: str
):
    finding = Finding('pydantic_ai', 'settings.py', 12, message)
    config = _config(tmp_path)

    def run_griffe(package: str, search_path: str, against: str) -> list[Finding]:
        return [finding]

    monkeypatch.setattr(check_api_compatibility, 'PACKAGES', {'pydantic_ai': 'pydantic_ai_slim'})
    monkeypatch.setattr(check_api_compatibility, 'run_griffe', run_griffe)
    monkeypatch.setattr('sys.argv', ['check_api_compatibility.py', '--against', 'v2.32.1', *config])

    if annotation == '::error':
        with pytest.raises(SystemExit, match='1'):
            check_api_compatibility.main()
    else:
        check_api_compatibility.main()

    assert annotation in capsys.readouterr().out


def test_main_rejects_waiver_for_listed_model_name_literal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    finding = Finding(
        'pydantic_ai', 'models.py', 12, "Names: Attribute value was changed: Literal['a'] -> Literal['a', 'b']"
    )
    config = _config(
        tmp_path,
        {'model_name_literals': [{'path': 'models.py', 'symbol': 'Names'}]},
        {f'{finding.fingerprint}.json': WAIVER},
    )

    def run_griffe(package: str, search_path: str, against: str) -> list[Finding]:
        return [finding]

    monkeypatch.setattr(check_api_compatibility, 'PACKAGES', {'pydantic_ai': 'pydantic_ai_slim'})
    monkeypatch.setattr(check_api_compatibility, 'run_griffe', run_griffe)
    monkeypatch.setattr('sys.argv', ['check_api_compatibility.py', '--against', 'v2.32.1', *config])

    with pytest.raises(SystemExit, match='1'):
        check_api_compatibility.main()

    assert f'::error::Unused API compatibility waiver for v2.32.1: {finding.fingerprint}' in capsys.readouterr().out


@pytest.mark.parametrize(
    'waived_against, released, allowed',
    [
        (None, False, False),
        ('v2.32.1', False, True),
        # Written against the baseline of its time, and its PR waited in the merge queue while `v2.32.1` shipped.
        ('v2.31.0', False, True),
        ('v2.4.0', False, True),
        # Shipped with its change, so the finding firing again is a new change.
        ('v2.31.0', True, False),
        ('v2.100.0', False, False),
    ],
)
@pytest.mark.parametrize('absolute', [False, True])
def test_main_checks_the_waiver_against_the_baseline_release(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    waived_against: str | None,
    released: bool,
    allowed: bool,
    absolute: bool,
):
    finding = Finding('pydantic_ai', 'messages.py', 12, 'RequestPart: Attribute value was changed: Old -> New')
    waivers = {} if waived_against is None else {f'{finding.fingerprint}.json': {**WAIVER, 'against': waived_against}}
    allowlist = _write_allowlist(tmp_path)
    if released:
        _write_waivers(tmp_path, waivers)
    _release(tmp_path, 'v2.32.1')
    if not released:
        _write_waivers(tmp_path, waivers)
    monkeypatch.chdir(tmp_path)
    directory = str(tmp_path / 'waivers') if absolute else 'waivers'

    def run_griffe(package: str, search_path: str, against: str) -> list[Finding]:
        assert (package, search_path, against) == ('pydantic_ai', 'pydantic_ai_slim', 'v2.32.1')
        return [finding]

    monkeypatch.setattr(check_api_compatibility, 'PACKAGES', {'pydantic_ai': 'pydantic_ai_slim'})
    monkeypatch.setattr(check_api_compatibility, 'run_griffe', run_griffe)
    monkeypatch.setattr(
        'sys.argv',
        ['check_api_compatibility.py', '--against', 'v2.32.1', '--allowlist', str(allowlist), '--waivers', directory],
    )

    if allowed:
        check_api_compatibility.main()
    else:
        with pytest.raises(SystemExit, match='1'):
            check_api_compatibility.main()

    output = capsys.readouterr().out
    if allowed:
        assert '::warning file=messages.py,line=12::' in output
        assert 'Allowed by https://github.com/pydantic/pydantic-ai/pull/123' in output
        # A waiver accepted only because its change is unreleased gets a notice suggesting the re-pin.
        assert ('consider re-pinning it against v2.32.1' in output) is (
            waived_against is not None and waived_against != 'v2.32.1'
        )
    else:
        assert '::error file=messages.py,line=12::' in output
        assert f'with a waiver in `{directory}/{finding.fingerprint}.json`' in output
        stale = f'waives it against {waived_against}; replace its contents with a waiver against v2.32.1.'
        assert (stale in output) is (waived_against is not None)


def test_main_fails_when_it_cannot_read_the_release_tree(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    finding = Finding('pydantic_ai', 'messages.py', 12, 'RequestPart: Attribute value was changed: Old -> New')
    allowlist = _write_allowlist(tmp_path)
    _write_waivers(tmp_path, {f'{finding.fingerprint}.json': {**WAIVER, 'against': 'v2.31.0'}})
    # The repository has no `v2.32.1` tag to read.
    _release(tmp_path, 'v2.31.0')
    monkeypatch.chdir(tmp_path)

    def run_griffe(package: str, search_path: str, against: str) -> list[Finding]:
        return [finding]

    monkeypatch.setattr(check_api_compatibility, 'PACKAGES', {'pydantic_ai': 'pydantic_ai_slim'})
    monkeypatch.setattr(check_api_compatibility, 'run_griffe', run_griffe)
    monkeypatch.setattr(
        'sys.argv',
        ['check_api_compatibility.py', '--against', 'v2.32.1', '--allowlist', str(allowlist), '--waivers', 'waivers'],
    )

    with pytest.raises(SystemExit, match=r'`git ls-tree v2\.32\.1` failed'):
        check_api_compatibility.main()


def test_main_scopes_pax_to_public_plugin_and_app_modules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    pax = 'src/pydantic_ai_pax/pydantic_ai_pax'
    skipped = [
        Finding('pydantic_ai_pax', f'{pax}/builtin_plugins/web/__init__.py', 1, 'WebPlugin: Public object was removed'),
        Finding('pydantic_ai_pax', f'{pax}/builtin_plugins/web_search.py', 2, 'WebSearch: Public object was removed'),
        Finding('pydantic_ai_pax', f'{pax}/plugins/loader.py', 3, 'SessionPlugins: Public object was removed'),
        Finding('pydantic_ai_pax', f'{pax}/ui/prompt/live_prompt.py', 4, 'LivePrompt: Public object was removed'),
    ]
    reported = [
        Finding('pydantic_ai_pax', f'{pax}/app.py', 5, 'chat: Public object was removed'),
        Finding('pydantic_ai_pax', f'{pax}/config/builtins.py', 6, 'DEFAULT_PLUGINS: Public object was removed'),
        Finding('pydantic_ai_pax', f'{pax}/plugins/__init__.py', 7, 'Plugin: Public object was removed'),
        Finding('pydantic_ai_pax', f'{pax}/plugins/sign_in.py', 8, 'sign_in_now: Public object was removed'),
        Finding('pydantic_ai_pax', f'{pax}/ui/rendering/status.py', 9, 'StatusSegment: Public object was removed'),
    ]
    config = _config(tmp_path)

    def run_griffe(package: str, search_path: str, against: str) -> list[Finding]:
        return [*skipped, *reported]

    monkeypatch.setattr(check_api_compatibility, 'PACKAGES', {'pydantic_ai_pax': 'src/pydantic_ai_pax'})
    monkeypatch.setattr(check_api_compatibility, 'run_griffe', run_griffe)
    monkeypatch.setattr('sys.argv', ['check_api_compatibility.py', '--against', 'v2.32.1', *config])

    with pytest.raises(SystemExit, match='1'):
        check_api_compatibility.main()

    output = capsys.readouterr().out
    assert [line.split('::')[1] for line in output.splitlines()] == [
        f'error file={finding.path},line={finding.line}' for finding in reported
    ]


def test_main_rejects_unused_waiver_for_current_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Both waivers were written after the release, so neither is in its tree: the current-baseline waiver is
    # unused, and the older-against waiver counts as unreleased and is checked the same way. An older waiver the
    # baseline release already holds shipped with its change and is kept without being required.
    _write_allowlist(tmp_path)
    _release(tmp_path, 'v2.32.1')
    config = _config(
        tmp_path, waivers={f'{"0" * 64}.json': WAIVER, f'{"1" * 64}.json': {**WAIVER, 'against': 'v2.31.0'}}
    )
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(check_api_compatibility, 'PACKAGES', {})
    monkeypatch.setattr('sys.argv', ['check_api_compatibility.py', '--against', 'v2.32.1', *config])

    with pytest.raises(SystemExit, match='1'):
        check_api_compatibility.main()

    output = capsys.readouterr().out
    assert f'::error::Unused API compatibility waiver for v2.32.1: {"0" * 64}' in output
    assert f'::error::Unused API compatibility waiver for v2.32.1: {"1" * 64}' in output


_FINGERPRINT = 'a' * 64

_INVALID_ALLOWLISTS: list[tuple[object, str]] = [
    # An entry under the old layout, from a PR opened before waivers moved to their own files.
    ({'allowed_breakages': []}, 'extra_forbidden'),
    ({'model_name_literals': {}}, 'list_type'),
    ({'growing_collections': [{'path': 'config.py'}]}, 'symbol'),
]


@pytest.mark.parametrize('allowlist, error', _INVALID_ALLOWLISTS)
def test_load_allowlist_rejects_invalid_entries(tmp_path: Path, allowlist: object, error: str):
    path = _write_allowlist(tmp_path, allowlist)

    with pytest.raises(ValueError, match=error):
        load_allowlist(path)


_INVALID_WAIVERS: list[tuple[str, object, str]] = [
    (f'{_FINGERPRINT}.json', {}, 'against'),
    (f'{_FINGERPRINT}.json', {**WAIVER, 'against': 'latest'}, 'string_pattern_mismatch'),
    ('bad.json', WAIVER, 'must be named'),
    (_FINGERPRINT, WAIVER, 'must be named'),
    (f'{_FINGERPRINT.upper()}.json', WAIVER, 'must be named'),
    (f'{_FINGERPRINT}.json', {**WAIVER, 'fingerprint': _FINGERPRINT}, 'extra_forbidden'),
    (f'{_FINGERPRINT}.json', {**WAIVER, 'reason': ''}, 'string_too_short'),
    (f'{_FINGERPRINT}.json', {**WAIVER, 'pull_request': 'not-a-pr'}, 'string_pattern_mismatch'),
]


@pytest.mark.parametrize('name, waiver, error', _INVALID_WAIVERS)
def test_load_waivers_rejects_invalid_files(tmp_path: Path, name: str, waiver: object, error: str):
    directory = _write_waivers(tmp_path, {name: waiver})

    with pytest.raises(ValueError, match=error):
        load_waivers(directory)


def test_emit_annotation_escapes_workflow_commands(capsys: pytest.CaptureFixture[str]):
    finding = Finding('pydantic_ai', 'messages.py', 12, 'message')

    emit_annotation('error', finding, '100%\nfailed')

    assert capsys.readouterr().out == '::error file=messages.py,line=12::100%25%0Afailed\n'
