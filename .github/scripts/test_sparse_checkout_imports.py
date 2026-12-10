"""Sparse checkouts must include the local modules their scripts import.

#16568 added `review_areas.py` as an import of `publish_pr_review_checks.py`. Pull requests whose branch predates it run
their own copy of the workflow, whose sparse checkout of the default branch lacked the new module, and every one of them
failed with `ModuleNotFoundError`. `publish_pr_review_checks.materialize_sibling` recovers at run time; this guard keeps
the workflows on the default branch complete.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest
import yaml
from publish_pr_review_checks import materialize_sibling

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / '.github' / 'scripts'
WORKFLOWS = sorted((ROOT / '.github' / 'workflows').glob('*.yml'))


def _modules(nodes: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for node in (n for stmt in nodes for n in ast.walk(stmt)):
        if isinstance(node, ast.Import):
            names.update(a.name.split('.')[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split('.')[0])
    return names


def _optional(tree: ast.Module) -> set[str]:
    """Imports in a `try` whose `ImportError` handler falls back without importing them again: optional by design."""
    optional: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            for handler in node.handlers:
                if 'ImportError' in ast.unparse(handler.type or ast.Name('')) or 'ModuleNotFoundError' in ast.unparse(
                    handler.type or ast.Name('')
                ):
                    optional |= _modules(node.body) - _modules(handler.body)
    return optional


def local_imports(script: Path) -> set[str]:
    """Top-level modules `script` needs that live next to it in `.github/scripts` (optional imports excluded)."""
    tree = ast.parse(script.read_text(encoding='utf-8'))
    names = _modules(tree.body) - _optional(tree)
    return {n for n in names if (SCRIPTS / f'{n}.py').exists()}


def sparse_checkouts() -> list[tuple[str, str, set[str]]]:
    """(workflow, step name, sparse paths) for every checkout step with a sparse list."""
    found = []
    for wf in WORKFLOWS:
        doc = yaml.safe_load(wf.read_text()) or {}
        for job_id, job in (doc.get('jobs') or {}).items():
            for step in (job or {}).get('steps') or []:
                sparse = ((step or {}).get('with') or {}).get('sparse-checkout')
                if 'actions/checkout' in str(step.get('uses', '')) and sparse:
                    paths = {p.strip() for p in str(sparse).splitlines() if p.strip()}
                    found.append((wf.name, f'{job_id}: {step.get("name", "checkout")}', paths))
    return found


@pytest.mark.parametrize(('workflow', 'step', 'paths'), sparse_checkouts(), ids=lambda v: str(v)[:60])
def test_sparse_checkout_includes_local_imports(workflow: str, step: str, paths: set[str]):
    """Each listed script's required local imports are listed too."""
    for path in sorted(p for p in paths if p.startswith('.github/scripts/') and p.endswith('.py')):
        script = ROOT / path
        if not script.exists():
            continue
        missing = {f'.github/scripts/{m}.py' for m in local_imports(script)} - paths
        assert not missing, f'{workflow} ({step}) checks out {path} but not its imports {sorted(missing)}'


def test_publish_script_imports_are_covered_where_it_is_checked_out():
    """The case that broke: every sparse checkout of the publish script lists `review_areas.py`."""
    hits = [paths for _, _, paths in sparse_checkouts() if '.github/scripts/publish_pr_review_checks.py' in paths]
    assert hits
    assert all('.github/scripts/review_areas.py' in paths for paths in hits)


def git(*args: str, cwd: Path) -> None:
    """Run git quietly in `cwd`."""
    subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True)


def test_materialize_sibling_reads_the_file_from_the_checked_out_commit(tmp_path: Path):
    """A sparse clone missing the sibling gets it from the checked-out commit."""
    src = tmp_path / 'src'
    scripts = src / '.github' / 'scripts'
    scripts.mkdir(parents=True)
    (scripts / 'main_script.py').write_text('print(1)\n')
    (scripts / 'sibling.py').write_text('VALUE = 42\n')
    git('init', '-q', '-b', 'main', cwd=src)
    git('-c', 'user.name=t', '-c', 'user.email=t@t', 'add', '.', cwd=src)
    git('-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'init', cwd=src)
    dst = tmp_path / 'dst'
    git('clone', '-q', '--no-checkout', str(src), str(dst), cwd=tmp_path)
    git('sparse-checkout', 'set', '--no-cone', '.github/scripts/main_script.py', cwd=dst)
    git('checkout', '-q', 'main', cwd=dst)
    dst_scripts = dst / '.github' / 'scripts'
    assert not (dst_scripts / 'sibling.py').exists()

    materialize_sibling('sibling', dst_scripts)

    assert (dst_scripts / 'sibling.py').read_text() == 'VALUE = 42\n'
    assert (dst_scripts / 'main_script.py').exists()
