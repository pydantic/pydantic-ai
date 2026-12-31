"""The `coder` extra requires `ripgrep` everywhere except Android and OpenBSD.

On OpenBSD the installer builds the Rust sdist, which fails there and aborts the whole install. A marker
only takes effect on the platform it describes, so this evaluates it instead of installing.

The requirement has no `platform_machine` term on purpose: a marker reads the kernel's architecture,
while an installer picks wheels by the interpreter's, so a machine allowlist drops working installs.
"""

from __future__ import annotations

import itertools
import tomllib
from pathlib import Path

import pytest
from packaging.markers import Marker
from packaging.requirements import Requirement

PYPROJECT = Path(__file__).parents[3] / 'src/pydantic_ai_harness/pyproject.toml'
ANDROID_ONLY = Marker("sys_platform != 'android'")

SYS_PLATFORMS = ['linux', 'darwin', 'win32', 'android', 'openbsd8', 'freebsd14', 'netbsd10', 'sunos5', 'cygwin']
PLATFORM_MACHINES = ['x86_64', 'aarch64', 'armv7l', 'armv8l', 'riscv64', 'arm64', 'AMD64', 'ARM64', '', 'anything']
PLATFORM_SYSTEMS = ['Linux', 'Darwin', 'Windows', 'Android', 'OpenBSD', 'FreeBSD', 'NetBSD', 'SunOS', '']


def ripgrep_marker() -> Marker:
    extras: dict[str, list[str]] = tomllib.loads(PYPROJECT.read_text(encoding='utf-8'))['tool']['hatch']['metadata'][
        'hooks'
    ]['uv-dynamic-versioning']['optional-dependencies']
    [ripgrep] = [r for r in map(Requirement, extras['coder']) if r.name == 'ripgrep']
    assert ripgrep.marker is not None
    return ripgrep.marker


def test_ripgrep_marker_only_adds_an_openbsd_exclusion() -> None:
    marker = ripgrep_marker()
    for sys_platform, machine, system in itertools.product(SYS_PLATFORMS, PLATFORM_MACHINES, PLATFORM_SYSTEMS):
        environment = {'sys_platform': sys_platform, 'platform_machine': machine, 'platform_system': system}
        assert marker.evaluate(environment) is (ANDROID_ONLY.evaluate(environment) and system != 'OpenBSD'), environment


@pytest.mark.parametrize('sys_platform', ['openbsd7', 'openbsd8', 'openbsd9'])
def test_ripgrep_is_not_required_on_openbsd(sys_platform: str) -> None:
    environment = {'sys_platform': sys_platform, 'platform_machine': 'amd64', 'platform_system': 'OpenBSD'}
    assert ripgrep_marker().evaluate(environment) is False
