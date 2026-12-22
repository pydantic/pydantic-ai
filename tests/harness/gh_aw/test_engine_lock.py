from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Protocol, runtime_checkable

import pytest
import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).parents[3]
ENGINE = ROOT / 'src' / 'pydantic_ai_harness' / 'gh-aw'


@cache
def _committed_root_pyproject() -> str:
    # Read from git, not the working tree: the latest-versions canary deletes the root `exclude-newer` cutoffs before
    # pytest runs, and the engine lock's root project model requires them.
    try:
        return subprocess.run(
            ['git', 'show', 'HEAD:pyproject.toml'], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover
        pytest.skip('reading the committed `pyproject.toml` needs `git` and a git checkout')


@runtime_checkable
class _EngineLockModule(Protocol):
    blob_id: Callable[[bytes], str]
    problems: Callable[[str, str, bytes], list[str]]
    exclude_newer_arguments: Callable[[str], list[str]]
    outside_root_requirements: Callable[[str, bytes], list[str]]
    pinned: Callable[[str, str, bytes], str]
    main: Callable[[], int]


@pytest.fixture
def engine_lock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _EngineLockModule:
    root_project = _committed_root_pyproject()
    project_root = tmp_path / 'project'
    project_root.mkdir()
    (project_root / 'pyproject.toml').write_text(root_project)
    members = tomllib.loads(root_project)['tool']['uv']['workspace']['members']
    for member in members:
        member_pyproject = project_root / member / 'pyproject.toml'
        member_pyproject.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / member / 'pyproject.toml', member_pyproject)

    script = ROOT / 'src' / 'pydantic_ai_harness' / 'scripts' / 'gh_aw_engine_lock.py'
    spec = importlib.util.spec_from_file_location('gh_aw_engine_lock', script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Pydantic resolves the script's postponed annotations through `sys.modules`.
    monkeypatch.setitem(sys.modules, 'gh_aw_engine_lock', module)
    spec.loader.exec_module(module)
    assert isinstance(module, _EngineLockModule)
    monkeypatch.setattr(module, 'ROOT', project_root)
    return module


# A compiled lock's shape: each pin ends in a continuation and its hashes follow.
_BUMPED_LOCK = (
    f'pydantic-ai-harness==9.9.9 \\\n    --hash=sha256:{"a" * 64}\n'
    f'pydantic-ai-pax==9.9.9 \\\n    --hash=sha256:{"b" * 64}\n'
).encode()


def test_blob_id_is_the_git_object_id(engine_lock: _EngineLockModule) -> None:
    # `git hash-object` of an empty file.
    assert engine_lock.blob_id(b'') == 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'


def test_check_accepts_the_committed_lock(engine_lock: _EngineLockModule, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'argv', ['gh_aw_engine_lock.py', 'check'])
    assert engine_lock.main() == 0


_IDNA_FLOOR_ROOT_PROJECT = """
[tool.uv]
exclude-newer = "7 days"
exclude-newer-package = {}
constraint-dependencies = ["idna>=99"]
override-dependencies = []

[tool.uv.workspace]
members = []
"""


@pytest.mark.parametrize(
    ('lock', 'root_project', 'first', 'hint'),
    [
        (
            _BUMPED_LOCK,
            None,  # the committed root project, read when the test runs
            "requirements.txt pins pydantic-ai-harness at ['9.9.9'], not at engine.version ",
            'Regenerate the lock with '
            '`uv run --script src/pydantic_ai_harness/scripts/gh_aw_engine_lock.py compile <version>`.',
        ),
        (
            (ENGINE / 'requirements.txt').read_bytes(),
            _IDNA_FLOOR_ROOT_PROJECT,
            'requirements.txt pins idna==',
            'A package in the closure keeps the pin outside the root specifier: raise that package, '
            'or add an exclude-newer-package entry for the release the specifier needs, then recompile.',
        ),
    ],
    ids=['stale-lock', 'outside-root-specifier'],
)
def test_check_fails_and_says_how_to_clear_the_problem(
    engine_lock: _EngineLockModule,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    lock: bytes,
    root_project: str | None,
    first: str,
    hint: str,
) -> None:
    engine = tmp_path / 'gh-aw'
    engine.mkdir()
    for name in ('pydantic.md', 'requirements.in'):
        shutil.copy(ENGINE / name, engine / name)
    (engine / 'requirements.txt').write_bytes(lock)
    (tmp_path / 'pyproject.toml').write_text(root_project or _committed_root_pyproject())
    monkeypatch.setattr(engine_lock, 'ENGINE', engine)
    monkeypatch.setattr(engine_lock, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['gh_aw_engine_lock.py', 'check'])

    assert engine_lock.main() == 1

    errors = capsys.readouterr().err.splitlines()
    assert errors[0].startswith(first)
    assert errors[-1] == hint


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


def test_problems_names_a_stale_requirements_in_pin(engine_lock: _EngineLockModule) -> None:
    definition = (ENGINE / 'pydantic.md').read_text()
    version = re.search(r'^ *lock_version=(\S+)$', definition, re.M)
    assert version is not None
    requirements_in = (ENGINE / 'requirements.in').read_text()
    stale = requirements_in.replace(f'pydantic-ai-pax=={version.group(1)}\n', 'pydantic-ai-pax==0.1.0\n')

    found = engine_lock.problems(definition, stale, (ENGINE / 'requirements.txt').read_bytes())

    assert found == [f"requirements.in pins pydantic-ai-pax at ['0.1.0'], not at engine.version {version.group(1)}."]


@pytest.mark.parametrize(
    'line',
    [
        '--index-url https://packages.example.com/simple',
        '--extra-index-url https://packages.example.com/simple',
        '--find-links https://packages.example.com/wheels',
        'example @ https://packages.example.com/example-1.0-py3-none-any.whl \\',
        '-r other-requirements.txt',
        "example==1.0 ; sys_platform == 'linux' --config-settings x=y \\",
        "example==1.0 ; sys_platform == '${PLATFORM}' \\",
        '',
    ],
    ids=[
        *('index-url', 'extra-index-url', 'find-links', 'direct-reference', 'nested-requirements'),
        *('option-after-marker', 'variable-in-marker', 'blank'),
    ],
)
def test_problems_names_a_lock_line_the_compile_does_not_write(engine_lock: _EngineLockModule, line: str) -> None:
    """The compile writes only comments, pins and hashes; pip can read any other line as an option."""
    definition = (ENGINE / 'pydantic.md').read_text()
    requirements = (ENGINE / 'requirements.txt').read_bytes()
    edited = requirements + line.encode() + b'\n'

    found = engine_lock.problems(definition, (ENGINE / 'requirements.in').read_text(), edited)

    number = len(requirements.splitlines()) + 1
    assert found[-1] == f'requirements.txt line {number} is not a comment, a pin or a hash: {line!r}.'


@pytest.mark.parametrize(
    ('prefix', 'suffix', 'message'),
    [
        (b'', b'# \xe9\n', 'requirements.txt is not ASCII.'),
        (
            b'# -*- coding: latin-1 -*-\n',
            b'',
            "requirements.txt line 1 declares an encoding: '# -*- coding: latin-1 -*-'.",
        ),
    ],
    ids=['non-ascii', 'coding-comment'],
)
def test_problems_names_a_lock_pip_decodes_by_its_own_rules(
    engine_lock: _EngineLockModule, prefix: bytes, suffix: bytes, message: str
) -> None:
    """pip picks the lock's encoding from a byte order mark or a coding comment, so the lock is ASCII without one."""
    definition = (ENGINE / 'pydantic.md').read_text()
    edited = prefix + (ENGINE / 'requirements.txt').read_bytes() + suffix

    found = engine_lock.problems(definition, (ENGINE / 'requirements.in').read_text(), edited)

    assert found[-1] == message


def test_pinned_points_the_definition_at_a_new_lock(engine_lock: _EngineLockModule) -> None:
    definition = (ENGINE / 'pydantic.md').read_text()
    requirements = _BUMPED_LOCK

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
    arguments = engine_lock.exclude_newer_arguments(_committed_root_pyproject())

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
        (tmp_path / 'requirements.txt').write_bytes(_BUMPED_LOCK)

    monkeypatch.setattr(engine_lock, 'ENGINE', tmp_path)
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['gh_aw_engine_lock.py', 'compile', '9.9.9'])

    assert engine_lock.main() == 0

    (arguments,) = calls
    assert arguments[:12] == [
        *('uv', 'pip', 'compile', '--no-config', '--quiet', '--upgrade', '--universal'),
        *('--python-version', '3.12', '--only-binary', ':all:', '--generate-hashes'),
    ]
    assert arguments[12:-5] == engine_lock.exclude_newer_arguments(_committed_root_pyproject())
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
    # `idna` is pinned twice, under two environment markers, as a universal lock can pin it.
    requirements = (
        b'cryptography==49.0.0 \\\n    --hash=sha256:00\npillow==12.3.0\n'
        b"idna==3.10 ; sys_platform == 'win32'\nidna==3.20 ; sys_platform != 'win32'\n"
    )

    assert engine_lock.outside_root_requirements(root_project, requirements) == [
        "requirements.txt pins cryptography==49.0.0, outside the root project's `cryptography>=50.0.0`.",
        "requirements.txt pins pillow==12.3.0, outside the root project's `pillow>=13.0.0`.",
        "requirements.txt pins idna==3.10, outside the root project's `idna>=3.15`.",
    ]


def test_the_committed_lock_meets_the_root_projects_requirements(engine_lock: _EngineLockModule) -> None:
    root_project = _committed_root_pyproject()
    assert engine_lock.outside_root_requirements(root_project, (ENGINE / 'requirements.txt').read_bytes()) == []


class _Behaviors(BaseModel):
    harness_script: str = Field(alias='harness-script')


class _Engine(BaseModel):
    behaviors: _Behaviors


class _Definition(BaseModel):
    engine: _Engine


def test_the_lock_pins_every_distribution_the_launcher_imports_for_telemetry() -> None:
    """A distribution the lock leaves out is not installed, so the launcher's import of it fails."""
    # Maps each module the launcher imports on its telemetry path to its distribution.
    distributions = {
        'logfire': 'logfire',
        'opentelemetry.context': 'opentelemetry-api',
        'opentelemetry.exporter.otlp.json.file': 'opentelemetry-exporter-otlp-json-file',
        'opentelemetry.propagate': 'opentelemetry-api',
        'opentelemetry.sdk.trace.export': 'opentelemetry-sdk',
    }
    _, frontmatter, _ = (ENGINE / 'pydantic.md').read_text().split('---\n', 2)
    harness_script = _Definition.model_validate(yaml.safe_load(frontmatter)).engine.behaviors.harness_script
    launcher = re.search(r'const LAUNCHER = `(.*?)`;', harness_script, re.S)
    assert launcher is not None
    telemetry = next(
        node
        for node in ast.walk(ast.parse(launcher[1]))
        if isinstance(node, ast.If)
        and 'telemetry_path' in {name.id for name in ast.walk(node.test) if isinstance(name, ast.Name)}
    )
    imported = {alias.name for node in ast.walk(telemetry) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in ast.walk(telemetry) if isinstance(node, ast.ImportFrom) and node.module}
    # A new import fails here until `distributions` names its distribution.
    assert {module for module in imported if module.partition('.')[0] not in sys.stdlib_module_names} == set(
        distributions
    )
    pinned = set(re.findall(r'^([a-z0-9][a-z0-9._-]*)==', (ENGINE / 'requirements.txt').read_text(), re.M))
    assert {module: name for module, name in distributions.items() if name not in pinned} == {}
