"""The engine x case table, `ENGINE_SUPPORT`: every engine has a column, and every cell says what its level needs.

The durable suites check the cells themselves: `tests/harness/test_durable_tool_io.py` the DBOS column and
`tests/harness/test_durable_temporal_replay.py` the Temporal one. A `refused` cell must still raise what it names,
and a `broken` one must still break, through the contract exemptions `ENGINE_SUPPORT` derives.
"""

from __future__ import annotations

import ast
import importlib.util
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from .. import capability_cases
from .._inline_snapshot import snapshot
from ..append_only import discover_capabilities
from ..capability_cases import (
    ENGINE_CAPABILITIES,
    ENGINE_SUPPORT,
    ENGINES,
    SCENARIO_RUNS,
    SCENARIO_SUPPORT,
    SCENARIOS,
    Contract,
    Support,
    engine_support,
)
from ._contracts import CASES, PUBLIC, assert_cell_holds
from .capability_cases import HARNESS_CAPABILITY_PACKAGES

DURABILITY_PACKAGES = ('pydantic_ai.durable_exec', *HARNESS_CAPABILITY_PACKAGES)
"""The packages that define durability capabilities, one per engine."""


def _module_file(module: str) -> Path:
    """The source file of `module`, found without importing it, as its package may need an engine's SDK."""
    top, *rest = module.split('.')
    spec = importlib.util.find_spec(top)
    assert spec is not None and spec.submodule_search_locations is not None
    path = Path(next(iter(spec.submodule_search_locations))).joinpath(*rest)
    return path / '__init__.py' if path.is_dir() else path.with_suffix('.py')


def _is_durability(name: str, module: str) -> bool:
    """Whether the class `name` in `module` subclasses `BaseDurabilityCapability` directly, as every engine's does."""
    tree = ast.parse(_module_file(module).read_text())
    [cls] = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name]
    return _subclasses_durability(cls)


def _subclasses_durability(cls: ast.ClassDef) -> bool:
    """Whether `cls` lists `BaseDurabilityCapability` as a base, by name or through a module, subscripted or not."""
    bases = [base.value if isinstance(base, ast.Subscript) else base for base in cls.bases]
    return any(
        (isinstance(base, ast.Name) and base.id == 'BaseDurabilityCapability')
        or (isinstance(base, ast.Attribute) and base.attr == 'BaseDurabilityCapability')
        for base in bases
    )


def test_a_durability_capability_is_found_however_its_base_is_written() -> None:
    """A new engine's durability capability is found whether it names its base directly or through a module.

    It parses source, with no provider exchange to record, so it isn't a VCR test.
    """
    for base in (
        'BaseDurabilityCapability',
        'BaseDurabilityCapability[None]',
        'durable_exec.BaseDurabilityCapability[None]',
        'pydantic_ai.durable_exec.BaseDurabilityCapability',
    ):
        [cls] = ast.parse(f'class FooDurability({base}): ...').body
        assert isinstance(cls, ast.ClassDef)
        assert _subclasses_durability(cls), base
    [other] = ast.parse('class FooCapability(capabilities.AbstractCapability[None]): ...').body
    assert isinstance(other, ast.ClassDef)
    assert not _subclasses_durability(other)


def test_every_durability_capability_is_an_engine() -> None:
    """A new engine can't land without a column: its durability capability must be in `ENGINE_CAPABILITIES`.

    It reads test tables or source, with no provider exchange to record, so it isn't a VCR test.
    """
    found = {
        ref.name for ref in discover_capabilities(DURABILITY_PACKAGES).values() if _is_durability(ref.name, ref.module)
    }
    assert found == set(ENGINE_CAPABILITIES.values())


def test_every_cell_is_a_case_with_calls() -> None:
    """A cell only means something for a case whose calls a suite runs.

    It reads test tables or source, with no provider exchange to record, so it isn't a VCR test.
    """
    for name in ENGINE_SUPPORT:
        assert name in PUBLIC, f'`ENGINE_SUPPORT` names {name}, which is not a public capability'
        assert CASES[name].calls is not None, f'`ENGINE_SUPPORT` names {name}, which has no `calls` to run'


def test_measured_cells_only_go_up() -> None:
    """How many cases each engine's suites measure, i.e. the cells that aren't `untested`: raise a count, never lower it.

    The number of cases with calls is pinned too, so a new case that a suite doesn't measure changes a snapshot. It
    reads test tables or source, with no provider exchange to record, so it isn't a VCR test.
    """
    with_calls = [name for name, case in CASES.items() if name in PUBLIC and case.calls is not None]
    assert len(with_calls) == snapshot(51)
    measured = Counter(
        engine for name in with_calls for engine in ENGINES if engine_support(name, engine).level != 'untested'
    )
    assert {engine: measured[engine] for engine in ENGINES} == snapshot(
        {
            'dbos': 51,
            'temporal': 51,
            'prefect': 1,
            'aws_lambda': 1,
            'absurd': 1,
            'pgtask': 1,
            'azure_durable_task': 1,
            'render': 1,
            'hatchet': 1,
        }
    )


@pytest.mark.parametrize(
    ('make', 'error'),
    [
        (lambda: Support('limited'), 'a `limited` cell needs a `reason`'),
        (lambda: Support('refused', 'no id'), 'names what the engine raises'),
        (lambda: Support('supported', raises='boom'), 'names what the engine raises'),
        (lambda: Support('broken', 'wrong order'), 'a `broken` cell needs the `issue`'),
        (lambda: Support('untested', 'no suite'), 'a `untested` cell needs the `issue`'),
    ],
)
def test_a_cell_says_what_its_level_needs(make: Callable[[], Support], error: str) -> None:
    """A cell missing what its level needs is rejected when it's built.

    It checks a test-only type, with no provider exchange to record, so it isn't a VCR test.
    """
    with pytest.raises(ValueError, match=error):
        make()


def test_an_exempt_cell_links_its_issue() -> None:
    """A refused or broken cell's exemption names its issue's URL.

    It checks a test-only type, with no provider exchange to record, so it isn't a VCR test.
    """
    assert Support('refused', 'no id', raises='id').exempt.reason == 'no id'
    assert Support('broken', 'wrong order', issue=1).exempt.reason == (
        'wrong order: https://github.com/pydantic/pydantic-ai/issues/1'
    )


def test_every_scenario_has_a_cell_for_every_engine() -> None:
    """Every scenario says what every engine does with it, at a level its tests can check.

    A scenario's tests check what a `supported`, `limited` or `refused` cell says, but nothing reproduces the bug a
    `broken` cell names, so no scenario cell is `broken`. It reads test tables, with no provider exchange to record,
    so it isn't a VCR test.
    """
    assert set(SCENARIO_SUPPORT) == set(SCENARIOS)
    for scenario, cells in SCENARIO_SUPPORT.items():
        assert set(cells) == set(ENGINES), scenario
        broken = [engine for engine, cell in cells.items() if cell.level == 'broken']
        assert not broken, f'{scenario} is `broken` under {broken}: a scenario cell is never `broken`'


def test_every_scenario_names_its_owner() -> None:
    """A scenario is `<owner>.<scenario>`, and it is no case: D1's exemptions and `calls` never see it.

    It reads test tables, with no provider exchange to record, so it isn't a VCR test.
    """
    # What owns a scenario that no capability does: `RunContext`'s `emit` and `enqueue`.
    owners_besides_capabilities = ('RunContext',)
    for scenario in SCENARIOS:
        owner, _, name = scenario.partition('.')
        assert (owner in PUBLIC or owner in owners_besides_capabilities) and name, scenario
        assert scenario not in CASES and scenario not in ENGINE_SUPPORT, scenario


def test_the_d1_suites_run_every_run_context_scenario() -> None:
    """No capability's tests run a `RunContext` scenario, so the D1 suites must, through `SCENARIO_RUNS`.

    It reads test tables, with no provider exchange to record, so it isn't a VCR test.
    """
    run_context = {scenario for scenario in SCENARIOS if scenario.startswith('RunContext.')}
    assert run_context == set(SCENARIO_RUNS)


def test_a_refused_cell_must_still_raise_what_it_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `refused` cell passes while the case's breaks show what it names, and fails once they don't.

    It checks the suites' own judgement on a stand-in cell, with no provider exchange to record, so it isn't a VCR test.
    """
    cell = Support('refused', 'no id', raises='needs an `id`', issue=1)
    monkeypatch.setattr(capability_cases, 'ENGINE_SUPPORT', {'Planning': {'temporal': cell}})
    contract = Contract('durable_temporal', applies=lambda _name, _case: True, exempt={'Planning': cell.exempt})
    assert_cell_holds('temporal', contract, 'Planning', ['the workflow fails: UserError: toolsets needs an `id`'])
    with pytest.raises(AssertionError, match='Planning no longer raises'):
        assert_cell_holds('temporal', contract, 'Planning', ['the workflow fails: something else'])
