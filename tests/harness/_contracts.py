"""What the suites that run the `CONTRACTS` share: every case, which ones a contract applies to, and how one holds.

`tests/harness/test_capability_contracts.py` runs most contracts; the durable ones run in
`tests/harness/test_durable_tool_io.py` (DBOS) and `tests/harness/test_durable_temporal_replay.py` (Temporal).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import pytest
from _pytest.mark import ParameterSet

from .. import capability_cases as core
from ..append_only import discover_capabilities
from ..capability_cases import CORE_CAPABILITY_PACKAGES, Calls, CapabilityCase, Contract, Engine, engine_support
from .capability_cases import CASES as HARNESS_CASES, HARNESS_CAPABILITY_PACKAGES

CASES: dict[str, CapabilityCase] = {**core.CASES, **HARNESS_CASES}
"""Every core and Harness case, keyed by class name."""

PUBLIC = {**discover_capabilities(CORE_CAPABILITY_PACKAGES), **discover_capabilities(HARNESS_CAPABILITY_PACKAGES)}
"""The public capabilities, which the suites build; a private class only has to say what two of it mean."""


def contract_cases(contract: Contract, *, runs_calls: bool = False) -> list[ParameterSet]:
    """The cases `contract` applies to, each whose calls rewrite history marked `moves_cache_prefix`.

    With `runs_calls`, for a contract whose test runs the case's calls, each whose calls launch a Python interpreter is
    also marked `subprocess`; a test that only builds the case launches none.
    """
    return [
        pytest.param(name, marks=case_marks(case, runs_calls=runs_calls))
        for name, case in sorted(CASES.items())
        if name in PUBLIC and contract.applies(name, case)
    ]


def case_marks(case: CapabilityCase, *, runs_calls: bool) -> list[pytest.MarkDecorator]:
    """The marks `contract_cases` gives `case`'s param, for a test that parametrizes the cases itself."""
    return [] if case.calls is None else calls_marks(case.calls, runs_calls=runs_calls)


def calls_marks(calls: Calls, *, runs_calls: bool) -> list[pytest.MarkDecorator]:
    """The marks a param that builds `calls` needs, and, with `runs_calls`, one that also runs them.

    Calls that rewrite history are marked `moves_cache_prefix`. Run calls that launch a Python interpreter are marked
    `subprocess`, conditionally, as a route or engine that refuses them may do so before the process starts.
    """
    marks: list[pytest.MarkDecorator] = []
    if reason := calls.moves_cache_prefix:
        marks.append(pytest.mark.moves_cache_prefix(reason=reason))
    if runs_calls and (reason := calls.launches_python):
        marks.append(pytest.mark.subprocess(reason=reason, conditional=True))
    return marks


def assert_holds(contract: Contract, name: str, breaks: Sequence[str]) -> None:
    """`breaks` says how the case breaks `contract`: it must say nothing, unless `contract` exempts the case."""
    if exempt := contract.exempt.get(name):
        assert breaks, f'{name} now passes: remove its `{contract.name}` exemption ({exempt.reason})'
    else:
        assert not breaks, '; '.join(breaks)


def assert_cell_holds(engine: Engine, contract: Contract, name: str, breaks: Sequence[str]) -> None:
    """`assert_holds` for a durable contract, which also checks a `refused` cell still raises what it names."""
    cell = engine_support(name, engine)
    if cell.raises is not None:
        assert any(re.search(cell.raises, line) for line in breaks), (
            f'{name} no longer raises {cell.raises!r} under {engine}: update its `ENGINE_SUPPORT` cell ({breaks})'
        )
    assert_holds(contract, name, breaks)
