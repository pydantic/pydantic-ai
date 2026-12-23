"""Static validation of the code snippets shown in the docs.

Every Python snippet in a capability `README.md` (GitHub/PyPI) and in the flat
`docs/<capability>.md` pages (the unified docs site) is checked for the two
failure modes a reader hits immediately:

- **it does not parse** -- a syntax error means the snippet cannot run at all;
- **it imports a harness symbol that does not exist** -- a stale module path or a
  renamed/removed name (e.g. a snippet still importing from
  `pydantic_ai_harness.experimental.<graduated>`).

This is the *static* half of doc-snippet testing. It deliberately does not
execute the snippets -- most build an `Agent` and call `.run()`, which needs a
model -- so it stays fast and needs no mocking. Running snippets against a mocked
model is a separate concern (see `test_readme_quick_start.py` for that shape).

Illustrative signature blocks (API-reference pseudo-code with type annotations or
a bare `*`, which is not runnable Python) opt out with a `{test="skip"}` fence
directive.

A fence marked `{names="defined"}` opts in to a third check: it must not use a
name it never binds. That is the failure a reader hits when they copy the block
into a file of their own, and it is invisible to the two checks above. The mark
is per fence because standing alone is a property of the block -- a page may
deliberately continue an earlier block's namespace.

The check reads names only. A snippet calling a method that has since been
renamed is an attribute access, which neither this nor `_snippet_problem` sees,
and nothing in this repo type-checks a snippet's annotations. A star import
blanks it out entirely: ruff downgrades `F821` to `F405` while one is in scope.
"""

from __future__ import annotations as _annotations

import ast
import importlib
import os
import re
import subprocess
import warnings
from collections.abc import Iterable, Sequence
from functools import cache
from pathlib import Path

import pytest
from pytest_examples import CodeExample, find_examples
from ruff.__main__ import find_ruff_bin

_ROOT = Path(__file__).parents[2]
_HARNESS = 'pydantic_ai_harness'


def test_coder_mentions_post_run_backend_close() -> None:
    for path in ('docs/harness/coder.md', 'src/pydantic_ai_harness/pydantic_ai_harness/coder/README.md'):
        assert 'result.workspace.backend.aclose()' in (_ROOT / path).read_text(encoding='utf-8')


def test_coder_explains_sandbox_creation_timing() -> None:
    for path in (
        'docs/harness/coder.md',
        'src/pydantic_ai_harness/pydantic_ai_harness/coder/README.md',
        'docs/harness/index.md',
    ):
        text = (_ROOT / path).read_text(encoding='utf-8')
        assert "creates the sandbox before the model's first request" in text


def test_durable_guidance_lives_in_the_workspace_guide() -> None:
    guide = (_ROOT / 'docs/workspace.md').read_text()
    assert 'FileChangeRequestedEvent' in guide
    assert '.pydantic-ai-harness/shell/run-state/' in guide
    temporal = (_ROOT / 'docs/harness/temporal.md').read_text()
    assert 'leave `agent_folders` unset' in temporal and 'start_to_close_timeout=timedelta(minutes=30)' in temporal
    for name, module in (('coder', 'coder'), ('filesystem', 'file_system'), ('shell', 'shell')):
        for page, link in (
            (f'docs/harness/{name}.md', '(../workspace.md#durable-execution)'),
            (
                f'src/pydantic_ai_harness/pydantic_ai_harness/{module}/README.md',
                '/core-concepts/workspace/#durable-execution)',
            ),
        ):
            text = (_ROOT / page).read_text()
            section = text.split('## Durable execution\n', 1)[1].split('\n## ', 1)[0]
            assert link in section
            assert 'cannot refuse a change' not in text
            assert 'fails under Prefect' not in text


def test_remote_search_and_shell_output_guidance() -> None:
    for name, module in (('coder', 'coder'), ('filesystem', 'file_system')):
        for page in (f'docs/harness/{name}.md', f'src/pydantic_ai_harness/pydantic_ai_harness/{module}/README.md'):
            text = (_ROOT / page).read_text()
            assert 'cat' in text and 'rg' in text and 'filesystem-only' in text
    for page in ('docs/harness/shell.md', 'src/pydantic_ai_harness/pydantic_ai_harness/shell/README.md'):
        text = (_ROOT / page).read_text()
        assert 'capped preview' in text and 'redirect' in text and 'tail' in text


def test_remote_workspace_store_locations_are_documented() -> None:
    for page in ('docs/harness/repo-context.md', 'src/pydantic_ai_harness/pydantic_ai_harness/repo_context/README.md'):
        assert "home_dir='/home/user'" in (_ROOT / page).read_text()
    for page in ('docs/harness/planning.md', 'src/pydantic_ai_harness/pydantic_ai_harness/planning/README.md'):
        assert 'machine running the agent' in (_ROOT / page).read_text()


def _harness_import_targets(tree: ast.AST) -> Iterable[tuple[str, str | None]]:
    """`(module, name)` for every `pydantic_ai_harness` symbol a snippet imports.

    `name` is `None` for a plain `import pydantic_ai_harness.x` or a star import,
    where only the module's existence can be checked.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ''
            if module == _HARNESS or module.startswith(f'{_HARNESS}.'):
                for alias in node.names:
                    yield module, None if alias.name == '*' else alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == _HARNESS or alias.name.startswith(f'{_HARNESS}.'):
                    yield alias.name, None


def _is_missing_harness_module(exc_name: str | None) -> bool:
    """True when an ImportError is a genuinely absent harness module, not a missing extra.

    A missing optional dependency (e.g. `acp` in the `slim` CI job) raises
    `ModuleNotFoundError` naming the third-party package, not the harness module --
    the harness module exists, its extra just isn't installed.
    """
    return exc_name is not None and exc_name.startswith(_HARNESS)


def _snippet_problem(source: str) -> str | None:
    """Return why a snippet is invalid, or `None` if it parses and its harness imports resolve."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f'does not parse: {exc.msg} (line {exc.lineno})'

    for module, name in _harness_import_targets(tree):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')  # a deprecated shim path still resolves; existence is what we check
                imported = importlib.import_module(module)
        except ImportError as exc:
            if _is_missing_harness_module(exc.name):
                return f'imports `{module}`, which does not exist: {exc}'
            continue  # missing optional extra in this environment; the harness module exists
        if name is not None:
            try:
                exists = hasattr(imported, name)
            except ImportError:
                # a lazy top-level export whose optional extra isn't installed in this environment;
                # the name resolving far enough to demand the extra proves it exists
                continue
            if not exists:
                return f'imports `{name}` from `{module}`, but that name does not exist'
    return None


@cache
def _doc_snippets() -> tuple[CodeExample, ...]:
    # `find_examples` yields only Python fenced blocks and wants paths relative to
    # the cwd, so pin it to the repo root (matches `test_skill_examples.py`).
    os.chdir(_ROOT)
    readmes = sorted(str(p.relative_to(_ROOT)) for p in _ROOT.glob(f'src/{_HARNESS}/{_HARNESS}/**/README.md'))
    return tuple(find_examples(*readmes, 'docs/harness'))


def _doc_snippets_by_path() -> list[tuple[Path, tuple[CodeExample, ...]]]:
    by_path: dict[Path, list[CodeExample]] = {}
    for example in _doc_snippets():
        by_path.setdefault(example.path, []).append(example)
    return [(path, tuple(examples)) for path, examples in by_path.items()]


@pytest.mark.parametrize('path,examples', _doc_snippets_by_path(), ids=lambda v: str(v) if isinstance(v, Path) else '')
def test_doc_snippets_valid(path: Path, examples: tuple[CodeExample, ...]) -> None:
    failures: list[str] = []
    for example in examples:
        if example.prefix_settings().get('test', '').startswith('skip'):
            continue
        if problem := _snippet_problem(example.source):  # pragma: no cover
            failures.append(
                f'{path}:{example.start_line} {problem}. '
                'Fix the snippet, or mark the fence `{test="skip"}` if it is illustrative signature pseudo-code.'
            )
    assert not failures, '\n'.join(failures)


def test_doc_snippets_discovered() -> None:
    # Guard against a discovery break silently making the check vacuous.
    assert len(_doc_snippets()) >= 100


_F821 = re.compile(r'^-:(\d+):(\d+): (F821 .+)$', re.MULTILINE)
_F821_FILE = re.compile(r'^(.+?):(\d+):(\d+): (F821 .+)$', re.MULTILINE)


def _undefined_names(example: CodeExample) -> list[str]:
    """`path:line:column` and ruff's message for every name the snippet uses but never binds.

    Ruff rather than `exec`, because an `exec` sees neither shape of this bug.
    Annotations: a plain `exec` inherits this module's `from __future__ import
    annotations`, so they stay strings, and compiling with `dont_inherit=True`
    only moves the blind spot to 3.14, where PEP 649 defers them anyway. Bodies:
    defining a function does not run it, on any version. `--isolated` keeps the
    repo's own ruff config out of the verdict, so a snippet is judged the way a
    reader's fresh file would be.
    """
    result = subprocess.run(
        [
            find_ruff_bin(),
            'check',
            '--isolated',
            '--no-cache',
            '--select',
            'F821',
            '--target-version',
            'py311',
            '--output-format',
            'concise',
            '-',
        ],
        input=example.source,
        capture_output=True,
        text=True,
        # A snippet measures ~12ms, so this cannot flake; it bounds a wedged ruff well
        # under the CI job's own timeout.
        timeout=60,
    )
    if result.returncode > 1:  # pragma: no cover - ruff itself failed, not the snippet
        raise RuntimeError(f'ruff failed on {example.path}:{example.start_line}: {result.stderr or result.stdout}')
    # ruff numbers the snippet from 1; the fence line is `start_line`, so its first
    # line of code is the next one. `indent` is what `find_examples` dedented away.
    problems = [
        f'{example.path}:{example.start_line + int(row)}:{int(column) + example.indent} {message}'
        for row, column, message in _F821.findall(result.stdout)
    ]
    if result.returncode == 1 and not problems:
        raise RuntimeError(f'ruff reported a violation this cannot read: {result.stdout}')
    return problems


def _undefined_names_batch(examples: Sequence[CodeExample], tmp_path: Path) -> list[str]:
    """Check `F821` across all `examples` in one ruff invocation."""
    if not examples:  # pragma: no cover
        return []
    by_name: dict[str, CodeExample] = {}
    files: list[str] = []
    for idx, example in enumerate(examples):
        file_path = tmp_path / f'snippet_{idx:04d}.py'
        file_path.write_text(example.source, encoding='utf-8')
        by_name[file_path.name] = example
        files.append(str(file_path))
    result = subprocess.run(
        [
            find_ruff_bin(),
            'check',
            '--isolated',
            '--no-cache',
            '--select',
            'F821',
            '--target-version',
            'py311',
            '--output-format',
            'concise',
            *files,
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode > 1:  # pragma: no cover - ruff itself failed, not the snippet
        raise RuntimeError(f'ruff failed on doc snippets: {result.stderr or result.stdout}')
    if result.returncode == 1:  # pragma: no cover
        problems: list[str] = []
        for raw_path, row, column, message in _F821_FILE.findall(result.stdout):
            example = by_name[Path(raw_path).name]
            problems.append(f'{example.path}:{example.start_line + int(row)}:{int(column) + example.indent} {message}')
        if not problems:
            raise RuntimeError(f'ruff reported a violation this cannot read: {result.stdout}')
        return problems
    return []


def _name_checked_snippets() -> list[CodeExample]:
    return [example for example in _doc_snippets() if example.prefix_settings().get('names') == 'defined']


def test_name_checked_snippets_discovered() -> None:
    """Every block annotating with `SpendLimits[None]` carries the fence directive.

    A count floor does not guard this. Eight blocks are marked and only four were ever
    broken, so a floor of four is met by the four that were always fine, and #690's own
    bug ships green. `prefix_settings()` is a free-form `key="value"` parse with no key
    validation, so a misspelled directive reads as no directive at all.
    """
    marked = {f'{example.path}:{example.start_line}' for example in _name_checked_snippets()}
    annotating = {
        f'{example.path}:{example.start_line}' for example in _doc_snippets() if 'SpendLimits[None]' in example.source
    }
    assert annotating, 'discovery found no `SpendLimits[None]` blocks at all; the check has gone vacuous'
    assert annotating <= marked, (
        f'`SpendLimits[None]` blocks with no `{{names="defined"}}` fence directive: {sorted(annotating - marked)}'
    )


def test_name_checked_snippets_bind_every_name(tmp_path: Path) -> None:
    problems = _undefined_names_batch(_name_checked_snippets(), tmp_path)
    assert not problems, (
        '\n'.join(problems) + '\nImport or define the name in the snippet, '
        'or drop the `{names="defined"}` fence directive if the block continues an earlier one.'
    )


def test_undefined_names_detects_both_shapes() -> None:
    annotated = CodeExample.create('def report(limits: SpendLimits[None]) -> None: ...\n', start_line=40)
    assert _undefined_names(annotated) == ['testing.md:41:20 F821 Undefined name `SpendLimits`']
    in_body = CodeExample.create('async def start() -> None:\n    await workflow_handle.execute()\n', start_line=40)
    assert _undefined_names(in_body) == ['testing.md:42:11 F821 Undefined name `workflow_handle`']
    assert _undefined_names(CodeExample.create('x = 1\nprint(x)\n')) == []
    # `find_examples` dedents an indented fence, so the column has to be shifted back onto it.
    indented = CodeExample.create('print(undefined_here)\n', start_line=40, indent=2)
    assert _undefined_names(indented) == ['testing.md:41:9 F821 Undefined name `undefined_here`']


def test_undefined_names_refuses_a_verdict_it_cannot_read() -> None:
    # ruff exits 1 on a snippet it cannot parse and emits no `F821` at all, because it
    # cannot resolve names in a file it cannot parse. Returning `[]` would report that
    # snippet clean -- and so would an output format that has moved.
    with pytest.raises(RuntimeError, match='cannot read'):
        _undefined_names(CodeExample.create('x: Foo = 1\ndef (:\n'))


def test_snippet_problem_detects_each_failure_mode() -> None:
    # Valid: harness imports that resolve, star imports, plain imports, and non-harness imports.
    assert _snippet_problem('from pydantic_ai_harness import CodeMode') is None
    assert _snippet_problem('import pydantic_ai_harness.code_mode') is None
    assert _snippet_problem('from pydantic_ai_harness.tool_output_limits import *') is None
    assert _snippet_problem('from os import path\nimport sys') is None
    # Invalid: syntax, a module that does not exist, and a name that does not exist.
    assert 'does not parse' in (_snippet_problem('def (:') or '')
    assert 'does not exist' in (_snippet_problem('from pydantic_ai_harness.nope import X') or '')
    assert 'does not exist' in (_snippet_problem('from pydantic_ai_harness import NoSuchCapability') or '')


def test_missing_harness_module_classification() -> None:
    assert _is_missing_harness_module('pydantic_ai_harness.experimental.nope') is True
    assert _is_missing_harness_module('acp') is False  # a missing extra, not a harness module
    assert _is_missing_harness_module(None) is False


def test_missing_optional_extra_is_not_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate the `slim` environment: the harness module exists, but importing it
    # fails because its third-party extra is absent. That is not a broken snippet.
    def _extra_missing(module: str) -> object:
        raise ModuleNotFoundError("No module named 'acp'", name='acp')

    monkeypatch.setattr(importlib, 'import_module', _extra_missing)
    assert _snippet_problem('from pydantic_ai_harness.experimental.acp import run_acp_stdio') is None
