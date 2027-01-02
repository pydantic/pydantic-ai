"""Every Pydantic AI Harness capability has a case in `tests/harness/capability_cases.py`."""

from __future__ import annotations

import pytest

from .. import capability_cases as core
from ..append_only import discover_capabilities
from ..capability_cases import Unbuildable, shipped_capability_types
from ..manifests import assert_classified
from .capability_cases import CASES, HARNESS_CAPABILITY_PACKAGES


@pytest.fixture(scope='module')
def capability_names() -> tuple[set[str], bool]:
    """Every capability name the Harness packages declare or define, and whether every module imported.

    A module fixture, because finding them imports every Harness capability package: as setup shared beyond one
    test, that's paid once per worker outside the per-test budget, rather than by the test that asks for it (#20113).
    """
    found, skipped = shipped_capability_types(HARNESS_CAPABILITY_PACKAGES)
    return discover_capabilities(HARNESS_CAPABILITY_PACKAGES).keys() | found.keys(), not skipped


def test_every_capability_has_a_case(capability_names: tuple[set[str], bool]) -> None:
    """A new capability must say what two of it mean before it can ship, and how to build it if its defaults can't.

    Without a case the answer defaults to whatever `AbstractCapability` does, which is the one outcome nobody chose.
    The required set is every public capability the source declares, which reading source finds without any
    optional dependency, plus every class, public or not, that importing the package finds. An entry is reported
    stale only when every module imported: an optional group that is not installed makes its capabilities look
    deleted, and the slim CI lane installs none of them.
    """
    names, complete_walk = capability_names
    assert_classified(names, CASES, complete_walk=complete_walk, table_name='CASES')


def test_only_the_listed_cases_are_unbuildable() -> None:
    """An `Unbuildable` case runs in none of the suites that build capabilities, so each one is a reviewed choice."""
    unbuildable = sorted(name for name, case in CASES.items() if isinstance(case.build, Unbuildable))
    assert unbuildable == [
        'AWSLambdaDurability',
        'AbsurdDurability',
        'CDPBrowser',
        'DynamicWorkflow',
        'GoogleWorkspace',
        'ModelRouter',
        'PGTaskDurability',
        'RenderWorkflows',
        'SSHWorkspace',
    ]


def test_core_and_harness_cases_have_distinct_names() -> None:
    """Cases are keyed by class name, so a harness capability named like a core one could not be read beside it."""
    assert not (CASES.keys() & core.CASES.keys())
