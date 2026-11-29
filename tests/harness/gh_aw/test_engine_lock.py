from __future__ import annotations

import hashlib
import importlib.util
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

import pytest

ROOT = Path(__file__).parents[3]
ENGINE = ROOT / 'src' / 'pydantic_ai_harness' / 'gh-aw'


@runtime_checkable
class _EngineLockModule(Protocol):
    blob_id: Callable[[bytes], str]
    problems: Callable[[str, str, bytes], list[str]]
    exclude_newer_arguments: Callable[[str], list[str]]
    outside_root_requirements: Callable[[str, bytes], list[str]]
    pinned: Callable[[str, str, bytes], str]
    main: Callable[[], int]


@pytest.fixture
def engine_lock(monkeypatch: pytest.MonkeyPatch) -> _EngineLockModule:
    script = ROOT / 'src' / 'pydantic_ai_harness' / 'scripts' / 'gh_aw_engine_lock.py'
    spec = importlib.util.spec_from_file_location('gh_aw_engine_lock', script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Pydantic resolves the script's postponed annotations through `sys.modules`.
    monkeypatch.setitem(sys.modules, 'gh_aw_engine_lock', module)
    spec.loader.exec_module(module)
    assert isinstance(module, _EngineLockModule)
    return module


def test_blob_id_is_the_git_object_id(engine_lock: _EngineLockModule) -> None:
    # `git hash-object` of an empty file.
    assert engine_lock.blob_id(b'') == 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'


def test_check_accepts_the_committed_lock(engine_lock: _EngineLockModule, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'argv', ['gh_aw_engine_lock.py', 'check'])
    assert engine_lock.main() == 0


def test_problems_names_each_disagreement(engine_lock: _EngineLockModule) -> None:
    definition = (ENGINE / 'pydantic.md').read_text()
    requirements_in = (ENGINE / 'requirements.in').read_text()
    requirements = (ENGINE / 'requirements.txt').read_bytes()
    version = re.search(r'^ *lock_version=(\S+)$', definition, re.M)
    assert version is not None
    stale = requirements.replace(f'pydantic-ai-pax=={version.group(1)}'.encode(), b'pydantic-ai-pax==0.1.0')

    found = engine_lock.problems(definition, requirements_in, stale)

    assert found == [
        f"requirements.txt pins pydantic-ai-pax at ['0.1.0'], not at engine.version {version.group(1)}.",
        f"The preinstall step sets lock_blob to ['{engine_lock.blob_id(requirements)}'], "
        f'but the committed lock needs {engine_lock.blob_id(stale)}.',
        f"The preinstall step sets lock_sha256 to ['{hashlib.sha256(requirements).hexdigest()}'], "
        f'but the committed lock needs {hashlib.sha256(stale).hexdigest()}.',
    ]


def test_pinned_points_the_definition_at_a_new_lock(engine_lock: _EngineLockModule) -> None:
    definition = (ENGINE / 'pydantic.md').read_text()
    requirements = b'pydantic-ai-harness==9.9.9\npydantic-ai-pax==9.9.9\n'

    bumped = engine_lock.pinned(definition, '9.9.9', requirements)

    assert (
        engine_lock.problems(bumped, 'pydantic-ai-harness[coder]==9.9.9\npydantic-ai-pax==9.9.9\n', requirements) == []
    )
    # Only `engine.version` moves; `runtimes.python.version` and the body's examples keep theirs.
    changed = [line for old, line in zip(definition.splitlines(), bumped.splitlines(), strict=True) if old != line]
    assert changed == [
        '      lock_version=9.9.9',
        f'      lock_blob={engine_lock.blob_id(requirements)}',
        f'      lock_sha256={hashlib.sha256(requirements).hexdigest()}',
        '  version: "9.9.9"',
    ]


def test_the_compile_applies_the_root_projects_exclude_newer_window(engine_lock: _EngineLockModule) -> None:
    arguments = engine_lock.exclude_newer_arguments((ROOT / 'pyproject.toml').read_text())

    assert arguments[:2] == ['--exclude-newer', '7 days']
    assert set(arguments[2::2]) == {'--exclude-newer-package'}
    exempt = set(arguments[3::2])
    # The root table's own entries, then the workspace packages the root project builds from source.
    assert {'pydantic-ai-harness=false', 'pydantic-monty=false', 'logfire=false'} <= exempt
    assert {'pydantic-ai-slim=false', 'pydantic-ai-pax=false', 'pydantic-graph=false'} <= exempt


def test_compile_pins_the_runtime_and_points_the_definition_at_the_new_lock(
    engine_lock: _EngineLockModule, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`uv` stands in as a recorder: the compile itself resolves against PyPI."""
    for name in ('pydantic.md', 'requirements.in'):
        shutil.copy(ENGINE / name, tmp_path / name)
    calls: list[list[str]] = []

    def run(arguments: list[str], *, cwd: Path, check: bool) -> None:
        assert cwd == tmp_path and check
        calls.append(arguments)
        (tmp_path / 'requirements.txt').write_bytes(b'pydantic-ai-harness==9.9.9\npydantic-ai-pax==9.9.9\n')

    monkeypatch.setattr(engine_lock, 'ENGINE', tmp_path)
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['gh_aw_engine_lock.py', 'compile', '9.9.9'])

    assert engine_lock.main() == 0

    (arguments,) = calls
    assert arguments[:13] == [
        *('uv', 'pip', 'compile', '--no-config', '--quiet', '--upgrade', '--universal'),
        *('--python-version', '3.12', '--only-binary', ':all:', '--generate-hashes', '--exclude-newer'),
    ]
    assert arguments[-5:] == [
        '--custom-compile-command',
        'uv run --script src/pydantic_ai_harness/scripts/gh_aw_engine_lock.py compile <version>',
        *('requirements.in', '-o', 'requirements.txt'),
    ]
    requirements_in = (tmp_path / 'requirements.in').read_text()
    assert 'pydantic-ai-harness[coder]==9.9.9\npydantic-ai-pax==9.9.9\n' in requirements_in
    assert (
        engine_lock.problems(
            (tmp_path / 'pydantic.md').read_text(), requirements_in, (tmp_path / 'requirements.txt').read_bytes()
        )
        == []
    )


def test_check_names_a_pin_outside_the_root_projects_requirements(engine_lock: _EngineLockModule) -> None:
    """The compile applies only the exclude-newer window, so `check` holds the pins to the root's specifiers."""
    root_project = """
[tool.uv]
exclude-newer = "7 days"
exclude-newer-package = {}
constraint-dependencies = ["cryptography>=50.0.0", "pillow>=13.0.0", "idna>=3.15"]
override-dependencies = ["pillow>=13.0.0"]

[tool.uv.workspace]
members = []
"""
    requirements = b'cryptography==49.0.0 \\\n    --hash=sha256:00\npillow==12.3.0\nidna==3.20\n'

    assert engine_lock.outside_root_requirements(root_project, requirements) == [
        "requirements.txt pins cryptography==49.0.0, outside the root project's `cryptography>=50.0.0`.",
        "requirements.txt pins pillow==12.3.0, outside the root project's `pillow>=13.0.0`.",
    ]


def test_the_committed_lock_meets_the_root_projects_requirements(engine_lock: _EngineLockModule) -> None:
    root_project = (ROOT / 'pyproject.toml').read_text()
    assert engine_lock.outside_root_requirements(root_project, (ENGINE / 'requirements.txt').read_bytes()) == []
