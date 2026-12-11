"""Each live harness integration job in `ci.yml` runs only when a change touches a path on its `detect` line.

A pull request that changes only a module the suite imports, and that the line leaves out, skips the live job. These
tests read the suite each job runs through its `make integration-*` target, and fail when the job's `detect` line misses
the suite itself, a `pydantic_ai_harness` package or module the suite imports, or a helper under `tests/` it imports.
A name the suite imports from the package root, such as `from pydantic_ai_harness import Memory`, requires the package
that defines it: the suite runs that package's code.
They read the imports of the suite's own files and of the `tests/` helpers it imports, not those of the harness modules
it reaches. So the line lists by hand the harness modules a store or backend imports, such as
`_mongo_driver_info.py` for the MongoDB stores, and the `pydantic_ai_slim` code a suite runs.
"""

from __future__ import annotations

import ast
import re
import shlex
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, Field, TypeAdapter

ROOT = Path(__file__).parents[2]
WORKFLOW = ROOT / '.github' / 'workflows' / 'ci.yml'
MAKEFILE = ROOT / 'Makefile'
HARNESS = ROOT / 'src' / 'pydantic_ai_harness' / 'pydantic_ai_harness'
CHANGES_JOB = 'harness-integration-changes'
MAKE_TARGET = re.compile(r'make (integration-[\w-]+)')
DETECT_OUTPUT = re.compile(rf'needs\.{CHANGES_JOB}\.outputs\.(\w+)')

# Harness plumbing and shared test infrastructure: a change to them changes nothing a live service sees, so no
# `detect` line lists them, and this test reads no further than them.
EXEMPT = {
    'src/pydantic_ai_harness/pydantic_ai_harness/_typeguards.py',
    'src/pydantic_ai_harness/pydantic_ai_harness/_version.py',
    'src/pydantic_ai_harness/pydantic_ai_harness/_warn.py',
    'tests/_timeouts.py',
    'tests/conftest.py',
}

# pytest options whose value follows as its own word in a `make integration-*` recipe.
VALUE_OPTIONS = {'-k', '-m', '-n', '-p'}


class _Step(BaseModel):
    id: str = ''
    run: str = ''
    inputs: dict[str, object] = Field(default_factory=dict[str, object], alias='with')


class _Job(BaseModel):
    condition: str = Field('', alias='if')
    steps: list[_Step] = []


class _Workflow(BaseModel):
    jobs: dict[str, _Job]


@cache
def _jobs() -> dict[str, _Job]:
    return _Workflow.model_validate(yaml.safe_load(WORKFLOW.read_text(encoding='utf-8'))).jobs


def _detect_lines() -> dict[str, list[str]]:
    """The paths of each `detect <output> <path>...` line, with `$H` expanded."""
    steps = [step for step in _jobs()[CHANGES_JOB].steps if step.id == 'detect']
    assert len(steps) == 1, f'expected one `detect` step in `{CHANGES_JOB}`'
    script = steps[0].run.replace('\\\n', ' ')
    (h,) = re.findall(r'^H=(\S+)$', script, re.MULTILINE)
    lines: dict[str, list[str]] = {}
    for line in script.splitlines():
        if not line.lstrip().startswith('detect '):
            continue
        output, *paths = (word.replace('$H', h) for word in shlex.split(line)[1:])
        unparsed = [path for path in paths if '$' in path]
        assert not unparsed, f'`detect {output}` has paths this test cannot expand: {unparsed}'
        lines[output] = paths
    assert lines, f'no `detect` lines in `{CHANGES_JOB}`'
    return lines


def _live_jobs() -> list[tuple[str, str, str]]:
    """`(job, detect output, make target)` for each job that runs a `make integration-*` target."""
    jobs: list[tuple[str, str, str]] = []
    for name, job in _jobs().items():
        targets = [m.group(1) for step in job.steps if (m := MAKE_TARGET.fullmatch(step.run.strip()))]
        if not targets:
            continue
        outputs = DETECT_OUTPUT.findall(job.condition)
        assert len(targets) == 1 and len(outputs) == 1, (
            f'`{name}` must run one `make integration-*` target and read one `{CHANGES_JOB}` output'
        )
        jobs.append((name, outputs[0], targets[0]))
    assert jobs, 'no job runs a `make integration-*` target'
    return jobs


LIVE_JOBS = _live_jobs()


def _suite_paths(target: str) -> list[Path]:
    """The paths a `make integration-*` target passes to pytest."""
    recipe = re.search(rf'^{re.escape(target)}:.*\n((?:\t.*\n)+)', MAKEFILE.read_text(encoding='utf-8'), re.MULTILINE)
    assert recipe, f'`Makefile` has no recipe for `{target}`'
    words = shlex.split(recipe.group(1))
    assert words.count('pytest') == 1, f'`{target}` must run pytest once'
    paths: list[Path] = []
    after = iter(words[words.index('pytest') + 1 :])
    for word in after:
        if word in VALUE_OPTIONS:
            next(after)
        elif not word.startswith('-'):
            assert (ROOT / word).exists(), f'`{target}` passes pytest `{word}`, which does not exist'
            paths.append(ROOT / word)
    assert paths, f'`{target}` passes pytest no path'
    return paths


def _module_file(name: str) -> Path | None:
    """The file of a `tests` or `pydantic_ai_harness` module, or `None` for any other module."""
    top, *rest = name.split('.')
    if top == 'tests':
        base = ROOT.joinpath('tests', *rest)
    elif top == 'pydantic_ai_harness':
        base = HARNESS.joinpath(*rest)
    else:
        return None
    if (base / '__init__.py').exists():
        return base / '__init__.py'
    if base.with_suffix('.py').exists():
        return base.with_suffix('.py')
    return None


@cache
def _root_exports() -> dict[str, str]:
    """The submodule each name `pydantic_ai_harness` exports comes from, lazily or not."""
    exports: dict[str, str] = {}
    for node in ast.parse((HARNESS / '__init__.py').read_text(encoding='utf-8')).body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            exports.update((alias.name, node.module) for alias in node.names)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == '_LAZY_EXPORTS' for target in node.targets
        ):
            exports.update(TypeAdapter(dict[str, str]).validate_python(ast.literal_eval(node.value)))
    return exports


def _imports(file: Path) -> Iterator[str]:
    """Every module `file` imports, with relative and root-package imports resolved."""
    for node in ast.walk(ast.parse(file.read_text(encoding='utf-8'), filename=str(file))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                # Only a file of the `tests` package has a package to resolve a relative import against.
                assert file.is_relative_to(ROOT / 'tests'), f'cannot resolve a relative import in {file}'
                package = file.relative_to(ROOT).parent.parts
                base = '.'.join([*package[: len(package) - node.level + 1], *([base] if base else [])])
            yield base
            for alias in node.names:
                if _module_file(f'{base}.{alias.name}'):
                    yield f'{base}.{alias.name}'
                elif base == 'pydantic_ai_harness':
                    assert alias.name in _root_exports(), f'cannot find where `pydantic_ai_harness.{alias.name}` is'
                    yield f'pydantic_ai_harness.{_root_exports()[alias.name]}'


def _required_path(name: str) -> str | None:
    """The path a `detect` line must cover for an imported module, or `None` when it needs none."""
    top, *rest = name.split('.')
    if top == 'tests':
        file = _module_file(name)
        assert file, f'cannot find `{name}`'
        return None if file.name == '__init__.py' else str(file.relative_to(ROOT))
    if top != 'pydantic_ai_harness' or not rest:
        return None
    path = HARNESS / rest[0]
    if not path.is_dir():
        path = path.with_suffix('.py')
    assert path.exists(), f'cannot find `{name}`'
    return str(path.relative_to(ROOT))


def _suite_requirements(paths: list[Path]) -> dict[str, Path]:
    """Each path a suite's `detect` line must cover, with a file that needs it."""
    required = {str(path.relative_to(ROOT)): path for path in paths}
    files = [file for path in paths for file in (sorted(path.rglob('*.py')) if path.is_dir() else [path])]
    assert files, f'{[str(path) for path in paths]} hold no Python files'
    seen: set[Path] = set()
    while files:
        file = files.pop()
        if file in seen:
            continue
        seen.add(file)
        for name in _imports(file):
            if name.startswith('tests.') or name == 'tests':
                # Importing a `tests` module also runs the `__init__.py` of each package above it: read them all.
                parts = name.split('.')
                files.extend(
                    found
                    for i in range(1, len(parts) + 1)
                    if (found := _module_file('.'.join(parts[:i]))) and str(found.relative_to(ROOT)) not in EXEMPT
                )
            path = _required_path(name)
            if path is not None and path not in EXEMPT:
                required.setdefault(path, file)
    return required


@pytest.mark.parametrize(('job', 'output', 'target'), LIVE_JOBS, ids=[output for _, output, _ in LIVE_JOBS])
def test_detect_line_covers_what_the_suite_imports(job: str, output: str, target: str) -> None:
    """The job's `detect` line covers its suite, and each harness module and `tests/` helper the suite imports."""
    lines = _detect_lines()
    assert output in lines, f'`{job}` reads `{output}`, which no `detect` line sets'
    missing = {
        path: str(file.relative_to(ROOT))
        for path, file in _suite_requirements(_suite_paths(target)).items()
        if not any(path == entry or path.startswith(f'{entry.rstrip("/")}/') for entry in lines[output])
    }
    assert not missing, f'add these paths to `detect {output}` in `ci.yml`, path: importer: {missing}'


def test_detect_needs_no_file_contents() -> None:
    """The checkout omits file contents, so `detect` compares tree entries with `diff-tree`."""
    checkout, detect = _jobs()[CHANGES_JOB].steps
    assert checkout.inputs.get('filter') == 'blob:none'
    assert 'git diff-tree -r --quiet' in detect.run


def test_exempt_paths_exist() -> None:
    """Every `EXEMPT` path still exists, so a renamed module does not leave a stale entry behind."""
    assert not [path for path in EXEMPT if not (ROOT / path).exists()]
