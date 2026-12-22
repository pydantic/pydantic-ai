# /// script
# requires-python = ">=3.11"
# dependencies = ["packaging>=24", "pydantic>=2", "pyyaml>=6.0.2"]
# ///
"""Check or regenerate the hash-locked runtime of `gh-aw/pydantic.md`.

`gh-aw/requirements.in` names the engine runtime, and `gh-aw/requirements.txt` pins and hashes its
whole closure. The definition's preinstall step names that lock by its git blob id and its sha256,
fetches it, and installs it with `--require-hashes`, so a workflow that imports a fixed revision of
the definition installs fixed bytes.

`check` fails when the lock does not pin `pydantic-ai-harness` and `pydantic-ai-pax` at
`engine.version`, when the step names anything but the committed lock, when the lock is not ASCII or
declares an encoding, when a lock line is anything but a comment, a pin or a hash, or when a pin falls
outside the root project's `constraint-dependencies` or `override-dependencies`. The lint job runs it.

`compile <version>` pins both packages at `<version>`, recompiles the lock, and rewrites
`engine.version` and the step's values. The release run calls it for a pin bump. It applies the root
project's exclude-newer window: the root `pyproject.toml`'s `exclude-newer`, its
`[tool.uv.exclude-newer-package]` table, and the workspace's own packages, which that table leaves out
because the root project builds them from source.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Literal

import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pydantic import BaseModel, ConfigDict, Field

ENGINE = Path(__file__).resolve().parent.parent / 'gh-aw'
ROOT = ENGINE.parents[2]
COMPILE_COMMAND = 'uv run --script src/pydantic_ai_harness/scripts/gh_aw_engine_lock.py compile <version>'
PINNED_PACKAGES = ('pydantic-ai-harness', 'pydantic-ai-pax')
# The shell assignments in the preinstall step that name the lock.
STEP_VALUES = {'lock_version': r'\S+', 'lock_blob': '[0-9a-f]{40}', 'lock_sha256': '[0-9a-f]{64}'}
# The lines `uv pip compile --generate-hashes` writes: a comment, a pin with an optional environment
# marker, or a hash. pip reads anything else in the file as an option or a direct reference.
LOCK_LINE = re.compile(
    r' *#.*'
    r"|[a-z0-9][a-z0-9._-]*==[0-9][0-9a-z.+!]*(?: ; [A-Za-z0-9_ '=!<>().]+)?(?: \\)?"
    r'|    --hash=sha256:[0-9a-f]{64}(?: \\)?'
)
# pip decodes a requirements file by a byte order mark, or by a PEP 263 coding comment in its first
# two lines, before it splits the lines (`_decode_req_file` in pip's `req/req_file.py`). An ASCII lock
# with no such comment decodes to the text `check` reads.
PIP_CODING = re.compile(r'coding[:=]\s*[-\w.]+')


class _Version(BaseModel):
    model_config = ConfigDict(extra='ignore')

    version: str


class _Runtimes(BaseModel):
    model_config = ConfigDict(extra='ignore')

    python: _Version


class _Frontmatter(BaseModel):
    model_config = ConfigDict(extra='ignore')

    engine: _Version
    runtimes: _Runtimes


class _Workspace(BaseModel):
    model_config = ConfigDict(extra='ignore')

    members: list[str]


class _Uv(BaseModel):
    model_config = ConfigDict(extra='ignore')

    exclude_newer: str = Field(alias='exclude-newer')
    exclude_newer_package: dict[str, Literal[False] | str] = Field(alias='exclude-newer-package')
    constraint_dependencies: list[str] = Field(alias='constraint-dependencies')
    override_dependencies: list[str] = Field(alias='override-dependencies')
    workspace: _Workspace


class _Tool(BaseModel):
    model_config = ConfigDict(extra='ignore')

    uv: _Uv


class _RootProject(BaseModel):
    model_config = ConfigDict(extra='ignore')

    tool: _Tool


class _Name(BaseModel):
    model_config = ConfigDict(extra='ignore')

    name: str


class _MemberProject(BaseModel):
    model_config = ConfigDict(extra='ignore')

    project: _Name


def blob_id(data: bytes) -> str:
    """Return the git blob id of `data`, which GitHub's blob API serves it under."""
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def _frontmatter(definition: str) -> _Frontmatter:
    _, frontmatter, _ = definition.split('---\n', 2)
    return _Frontmatter.model_validate(yaml.safe_load(frontmatter))


def _step_values(version: str, requirements: bytes) -> dict[str, str]:
    return {
        'lock_version': version,
        'lock_blob': blob_id(requirements),
        'lock_sha256': hashlib.sha256(requirements).hexdigest(),
    }


def problems(definition: str, requirements_in: str, requirements: bytes) -> list[str]:
    """Return how the definition, `requirements.in` and `requirements.txt` disagree."""
    version = _frontmatter(definition).engine.version
    lock = requirements.decode('ascii', errors='replace')
    found: list[str] = []
    for package in PINNED_PACKAGES:
        for name, text in (('requirements.in', requirements_in), ('requirements.txt', lock)):
            pins = re.findall(rf'^{package}(?:\[[a-z,]+\])?==(\S+)', text, re.M)
            if pins != [version]:
                found.append(f'{name} pins {package} at {pins}, not at engine.version {version}.')
    for name, value in _step_values(version, requirements).items():
        named = re.findall(rf'^ *{name}=({STEP_VALUES[name]})$', definition, re.M)
        if named != [value]:
            found.append(f'The preinstall step sets {name} to {named}, but the committed lock needs {value}.')
    if not requirements.isascii():
        found.append('requirements.txt is not ASCII.')
    for number, line in enumerate(lock.splitlines(), 1):
        if PIP_CODING.search(line):
            found.append(f'requirements.txt line {number} declares an encoding: {line!r}.')
        elif not LOCK_LINE.fullmatch(line):
            found.append(f'requirements.txt line {number} is not a comment, a pin or a hash: {line!r}.')
    return found


def outside_root_requirements(root_project: str, requirements: bytes) -> list[str]:
    """Return each pin outside the root project's `constraint-dependencies` or `override-dependencies`."""
    uv = _RootProject.model_validate(tomllib.loads(root_project)).tool.uv
    lock = requirements.decode('ascii', errors='replace')
    # A universal lock can pin one package more than once, under different environment markers.
    pins: dict[str, list[str]] = {}
    for match in re.finditer(r'^([a-z0-9][a-z0-9._-]*)==(\S+)', lock, re.M):
        pins.setdefault(match[1], []).append(match[2])
    found: list[str] = []
    for requirement in map(Requirement, dict.fromkeys([*uv.constraint_dependencies, *uv.override_dependencies])):
        for pin in pins.get(canonicalize_name(requirement.name), []):
            if not requirement.specifier.contains(pin, prereleases=True):
                found.append(
                    f"requirements.txt pins {requirement.name}=={pin}, outside the root project's `{requirement}`."
                )
    return found


def exclude_newer_arguments(root_project: str) -> list[str]:
    """Return the `uv pip compile` arguments for the root project's exclude-newer window."""
    uv = _RootProject.model_validate(tomllib.loads(root_project)).tool.uv
    packages = dict(uv.exclude_newer_package)
    for member in uv.workspace.members:
        project = tomllib.loads((ROOT / member / 'pyproject.toml').read_text(encoding='utf-8'))
        packages.setdefault(_MemberProject.model_validate(project).project.name, False)
    arguments = ['--exclude-newer', uv.exclude_newer]
    for name, cutoff in packages.items():
        arguments += ['--exclude-newer-package', f'{name}={"false" if cutoff is False else cutoff}']
    return arguments


def pinned(definition: str, version: str, requirements: bytes) -> str:
    """Return the definition with `engine.version` and the step's values naming `requirements` at `version`."""
    frontmatter, separator, body = definition.partition('\n---\n')
    # Only the engine's own key: `runtimes.python.version` is indented further.
    frontmatter, count = re.subn(r'^(  version: )"[^"]*"$', rf'\g<1>"{version}"', frontmatter, flags=re.M)
    assert count == 1, count
    text = frontmatter + separator + body
    for name, value in _step_values(version, requirements).items():
        text, count = re.subn(rf'^( *{name}=){STEP_VALUES[name]}$', rf'\g<1>{value}', text, flags=re.M)
        assert count == 1, (name, count)
    return text


def compile_lock(version: str) -> None:
    """Pin the runtime at `version`, recompile its lock, and point the definition at it."""
    definition = ENGINE / 'pydantic.md'
    requirements_in = ENGINE / 'requirements.in'
    text, count = re.subn(
        rf'^({"|".join(re.escape(package) for package in PINNED_PACKAGES)})(\[[a-z,]+\])?==\S+$',
        rf'\g<1>\g<2>=={version}',
        requirements_in.read_text(encoding='utf-8'),
        flags=re.M,
    )
    assert count == len(PINNED_PACKAGES), count
    requirements_in.write_text(text, encoding='utf-8')
    python = _frontmatter(definition.read_text(encoding='utf-8')).runtimes.python.version
    subprocess.run(
        [
            'uv', 'pip', 'compile', '--no-config', '--quiet', '--upgrade', '--universal',
            '--python-version', python, '--only-binary', ':all:', '--generate-hashes',
            *exclude_newer_arguments((ROOT / 'pyproject.toml').read_text(encoding='utf-8')),
            '--custom-compile-command', COMPILE_COMMAND,
            'requirements.in', '-o', 'requirements.txt',
        ],
        cwd=ENGINE,
        check=True,
    )  # fmt: skip
    definition.write_text(
        pinned(definition.read_text(encoding='utf-8'), version, (ENGINE / 'requirements.txt').read_bytes()),
        encoding='utf-8',
    )


def main() -> int:
    """Run `check` or `compile <version>`."""
    parser = argparse.ArgumentParser(description='Check or regenerate the gh-aw engine runtime lock.')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check', help='fail when the definition does not name the committed lock')
    commands.add_parser('compile', help='pin the runtime at a version and recompile its lock').add_argument('version')
    arguments = parser.parse_args()
    if arguments.command == 'compile':
        compile_lock(str(arguments.version))
        return 0
    requirements = (ENGINE / 'requirements.txt').read_bytes()
    stale = problems(
        (ENGINE / 'pydantic.md').read_text(encoding='utf-8'),
        (ENGINE / 'requirements.in').read_text(encoding='utf-8'),
        requirements,
    )
    outside = outside_root_requirements((ROOT / 'pyproject.toml').read_text(encoding='utf-8'), requirements)
    for problem in [*stale, *outside]:
        print(problem, file=sys.stderr)
    if stale:
        print(f'Regenerate the lock with `{COMPILE_COMMAND}`.', file=sys.stderr)
    if outside:
        # The compile does not apply these specifiers, so recompiling resolves the same pin until
        # the newer release leaves the exclude-newer window or the dependency that caps it moves.
        print(
            'A package in the closure keeps the pin outside the root specifier: raise that package, '
            'or add an exclude-newer-package entry for the release the specifier needs, then recompile.',
            file=sys.stderr,
        )
    return 1 if stale or outside else 0


if __name__ == '__main__':
    raise SystemExit(main())
