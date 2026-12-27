"""The `coder` extra requires `ripgrep` only where PyPI has a wheel for the pinned version.

Elsewhere an installer builds the Rust sdist, and a failed build aborts the whole install. A marker
only takes effect on the platform it describes, so this evaluates it instead of installing.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

PYPROJECT = Path(__file__).parents[3] / 'src/pydantic_ai_harness/pyproject.toml'


@pytest.mark.parametrize(
    'sys_platform,platform_machine,has_wheel',
    [
        ('linux', 'x86_64', True),
        ('linux', 'aarch64', True),
        ('linux', 'armv7l', True),
        ('linux', 'i686', True),
        ('linux', 'ppc64le', True),
        ('linux', 's390x', True),
        ('darwin', 'x86_64', True),
        ('darwin', 'arm64', True),
        ('win32', 'AMD64', True),
        ('win32', 'x86', True),
        ('linux', 'riscv64', False),
        ('win32', 'ARM64', False),
        ('android', 'aarch64', False),
        ('openbsd8', 'amd64', False),
        ('freebsd14', 'amd64', False),
        ('netbsd10', 'amd64', False),
        ('sunos5', 'i86pc', False),
    ],
)
def test_ripgrep_is_required_only_where_a_wheel_exists(
    sys_platform: str, platform_machine: str, has_wheel: bool
) -> None:
    extras: dict[str, list[str]] = tomllib.loads(PYPROJECT.read_text(encoding='utf-8'))['tool']['hatch']['metadata'][
        'hooks'
    ]['uv-dynamic-versioning']['optional-dependencies']
    [ripgrep] = [r for r in map(Requirement, extras['coder']) if r.name == 'ripgrep']
    assert ripgrep.marker is not None
    environment = {'sys_platform': sys_platform, 'platform_machine': platform_machine}
    assert ripgrep.marker.evaluate(environment) is has_wheel
