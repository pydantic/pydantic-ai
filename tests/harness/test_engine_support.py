"""The engines' support tables: every engine runs `DurableEngineSuite` or is pending, and every cell names a real one.

Each engine that runs the suite declares its cells in its own package (`ENGINE_SUPPORT_MODULES`), and its subclass,
which `SUITES` names, checks them. `scripts/durable_exec_support.py` renders them into the docs.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.conformance import CALLS as CORE_CALLS, SCENARIO_RUNS
from pydantic_ai.durable_exec._support import ran_in_foreground
from pydantic_ai.durable_exec.conformance import DurableEngineSuite, EngineRun, Recovery, Support
from pydantic_ai.exceptions import UserError
from pydantic_ai_harness.conformance import CALLS as HARNESS_CALLS, HarnessDurableEngineSuite

from .. import capability_cases as core
from .._inline_snapshot import snapshot
from ..append_only import discover_capabilities
from ..capability_cases import (
    DURABLE_ABSURD,
    DURABLE_AWS_LAMBDA,
    DURABLE_AZURE_DURABLE_TASK,
    DURABLE_DBOS,
    DURABLE_PGTASK,
    DURABLE_PREFECT,
    DURABLE_TEMPORAL,
    ENGINE_CAPABILITIES,
    ENGINE_SUPPORT_MODULES,
    ENGINES,
    PENDING_ENGINES,
    SCENARIOS,
    TEST_SCENARIO_RUNS,
    UNTESTED_ISSUE,
    Contract,
    Engine,
    EngineTable,
    engine_table,
)
from ._contracts import CASES, PUBLIC
from ._durable_cases import BuiltInEngineSuite, build_case, suite_cases
from ._recording_durability import RecordingDurability
from .capability_cases import CASES as HARNESS_CASES, HARNESS_CAPABILITY_PACKAGES

REPO_ROOT = Path(__file__).parents[2]


def _script(name: str) -> ModuleType:
    """The module of `scripts/<name>.py`, imported from its path: `scripts/` is no package."""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / 'scripts' / f'{name}.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # A dataclass resolves its module's annotations through `sys.modules`.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


durable_exec_contract = _script('durable_exec_contract')
durable_exec_support = _script('durable_exec_support')

DURABILITY_PACKAGES = ('pydantic_ai.durable_exec', *HARNESS_CAPABILITY_PACKAGES)
"""The packages that define durability capabilities, one per engine."""

SUITES: Mapping[Engine, tuple[str, str]] = {
    'dbos': ('tests/harness/test_durable_tool_io.py', 'TestDBOS'),
    'temporal': ('tests/harness/test_durable_temporal_replay.py', 'TestTemporal'),
    'prefect': ('tests/harness/test_durable_prefect.py', 'TestPrefect'),
    'aws_lambda': ('tests/harness/test_durable_aws_lambda.py', 'TestAWSLambda'),
    'absurd': ('tests/harness/test_durable_absurd.py', 'TestAbsurd'),
    'pgtask': ('tests/harness/test_durable_pgtask.py', 'TestPGTask'),
    'azure_durable_task': ('tests/harness/test_durable_azure_durable_task.py', 'TestAzureDurableTask'),
}
"""The `DurableEngineSuite` subclass of each engine that runs the suite: its module and class."""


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


def _table(engine: Engine) -> EngineTable:
    """The support table of `engine`, skipped when its SDK, which its package imports, isn't installed."""
    try:
        return engine_table(engine)
    except ImportError as error:  # pragma: lax no cover
        pytest.skip(f'the {engine} SDK is not installed: {error}')


def test_every_durability_capability_is_an_engine() -> None:
    """A new engine can't land unnamed: its durability capability must be in `ENGINE_CAPABILITIES`.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    found = {
        ref.name for ref in discover_capabilities(DURABILITY_PACKAGES).values() if _is_durability(ref.name, ref.module)
    }
    assert found == set(ENGINE_CAPABILITIES.values())


def test_every_durability_capability_has_a_suite() -> None:
    """Every engine runs `DurableEngineSuite` against a support table of its own, or is still pending.

    An engine's suite is a class of its own that subclasses `BuiltInEngineSuite`, so it inherits every suite test.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    assert set(SUITES).isdisjoint(PENDING_ENGINES)
    assert {*SUITES, *PENDING_ENGINES} == set(ENGINES) == set(ENGINE_CAPABILITIES)
    assert PENDING_ENGINES == snapshot(('render', 'hatchet'))
    assert set(ENGINE_SUPPORT_MODULES) == set(ENGINES)
    for path, class_name in SUITES.values():
        tree = ast.parse((REPO_ROOT / path).read_text())
        bases = [
            [ast.unparse(base) for base in node.bases]
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        ]
        assert bases == [['BuiltInEngineSuite']], path
    assert issubclass(BuiltInEngineSuite, DurableEngineSuite)


def test_measured_cells_only_go_up() -> None:
    """How many cases each engine's suite measures: an engine that joins the suite raises its count, and none lowers it.

    Every cell of an engine with a suite is measured, whatever its level. An engine still pending measures only the
    refusals its table lists, which `test_a_pending_engine_lists_only_refusals_every_engine_makes` checks.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    measured = sum(name in PUBLIC and case.calls is not None for name, case in CASES.items())
    counts = {
        engine: measured if engine in SUITES else sum(name not in SCENARIOS for name in _table(engine).support)
        for engine in ENGINES
    }
    assert counts == snapshot(
        {
            'dbos': 70,
            'temporal': 70,
            'prefect': 70,
            'aws_lambda': 70,
            'absurd': 70,
            'pgtask': 70,
            'azure_durable_task': 70,
            'render': 1,
            'hatchet': 1,
        }
    )


def test_pending_engines_keep_their_measured_scenarios() -> None:
    """The scenarios each pending engine's table lists, which are the ones a test measures under it.

    A scenario a pending engine's table doesn't list is untested, so its test skips: dropping a cell from the table
    must fail here rather than turn a measured scenario into a skipped one.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    listed = {
        engine: sorted(name for name in SCENARIOS if name in _table(engine).support) for engine in PENDING_ENGINES
    }
    every = [
        'BackgroundTools.reports_in_call_order',
        'BackgroundTools.runs_in_background',
        'BackgroundTools.survives_approval_wait',
        'FunctionToolset.returns_file_shaped_data',
    ]
    assert listed == snapshot(
        {
            'render': every,
            'hatchet': ['FunctionToolset.returns_file_shaped_data'],
        }
    )


def test_the_manifest_and_the_docs_name_every_engine() -> None:
    """Adding an engine touches the contract manifest's roots, the docs tables and the suites alike.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    assert set(durable_exec_contract.ENGINES) - {'durable_exec'} == set(ENGINES)
    assert {engine: module for engine, (_, module) in durable_exec_support.TABLES.items()} == ENGINE_SUPPORT_MODULES
    assert durable_exec_support.PENDING == set(PENDING_ENGINES)


@pytest.mark.parametrize('engine', ENGINES)
def test_every_cell_names_a_real_case_or_scenario(engine: Engine) -> None:
    """A cell only means something for a case whose calls the suite runs, or for a scenario.

    An engine with a suite lists only the cells that aren't `supported`. One still pending lists the scenarios a test
    measures, and only those case cells that need no suite: a refusal the capability makes under every engine.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    table = _table(engine)
    cells = table.support
    assert isinstance(table.recovery, Recovery)
    for name, cell in cells.items():
        assert isinstance(cell, Support)
        assert cell.level != 'untested', f'{name}: an unlisted cell is what is untested'
        assert engine in PENDING_ENGINES or cell.level != 'supported', f'{name}: an unlisted cell is `supported`'
        if name in SCENARIOS:
            continue
        assert engine not in PENDING_ENGINES or cell.level == 'refused', (
            f'{engine} names the case {name}, but no suite runs cases under it yet, so nothing checks the cell: list '
            f'only scenarios a test measures, and refusals every engine makes, until it runs `DurableEngineSuite` '
            f'(#{UNTESTED_ISSUE})'
        )
        assert name in PUBLIC, f'{engine} names {name}, which is neither a scenario nor a public capability'
        assert CASES[name].calls is not None, f'{engine} names {name}, which has no `calls` to run'


@pytest.mark.parametrize('engine', PENDING_ENGINES)
def test_a_pending_engine_lists_only_refusals_every_engine_makes(engine: Engine, tmp_path: Path) -> None:
    """A pending engine's case cell is checked without its suite: the capability refuses any durable engine.

    So an agent with the case's capabilities and a stand-in engine raises what the cell's `match` names. It builds
    agents, with no provider exchange to record, so it isn't a VCR test.
    """
    cells = {name: cell for name, cell in _table(engine).support.items() if name not in SCENARIOS}
    for name, cell in cells.items():
        assert cell.match is not None, f'{engine} refuses {name} without naming what it raises'
        capabilities: list[AbstractCapability[None]] = [*build_case(name, tmp_path / name), RecordingDurability()]
        with pytest.raises(UserError, match=cell.match):
            Agent('test', deps_type=type(None), capabilities=capabilities)


def test_the_d1_exemptions_are_the_cases_a_table_refuses_or_breaks() -> None:
    """D1's exemptions are the cases an engine's table refuses or breaks, and no others.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    contracts: dict[Engine, Contract] = {
        'dbos': DURABLE_DBOS,
        'temporal': DURABLE_TEMPORAL,
        'prefect': DURABLE_PREFECT,
        'aws_lambda': DURABLE_AWS_LAMBDA,
        'absurd': DURABLE_ABSURD,
        'pgtask': DURABLE_PGTASK,
        'azure_durable_task': DURABLE_AZURE_DURABLE_TASK,
    }
    for engine, contract in contracts.items():
        cells = _table(engine).support
        exempt = {name for name, cell in cells.items() if name in CASES and cell.level in ('refused', 'broken')}
        assert (set(contract.exempt), len(contract.exempt)) == (exempt, len(exempt))
    assert DURABLE_DBOS.exempt['Timers'].reason == 'in-process timers cannot survive replay or worker restart'


_check: Callable[[EngineRun], None] = lambda run: None  # noqa: E731


@pytest.mark.parametrize(
    ('make', 'error'),
    [
        (lambda: Support('limited', check=_check, issue=1), 'a `limited` cell needs a `reason`'),
        (lambda: Support('limited', 'foreground', issue=1), 'asserts its limit in `check`'),
        (lambda: Support('limited', 'foreground', check=_check), 'a `limited` cell needs the `issue`'),
        (lambda: Support('supported', check=_check), 'asserts its limit in `check`'),
        (lambda: Support('refused', 'no id'), 'names what it matches'),
        (lambda: Support('supported', match='boom'), 'names what it matches'),
        (lambda: Support('broken', 'wrong order', match='lost'), 'a `broken` cell needs the `issue`'),
        (lambda: Support('untested', 'no suite'), 'an? `untested` cell needs the `issue`'),
        (lambda: Recovery('restart', 'reruns every call'), 'a `restart` recovery needs'),
    ],
)
def test_a_declaration_says_what_it_needs(make: Callable[[], object], error: str) -> None:
    """A support declaration missing what its level or mode needs is rejected when built.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    with pytest.raises(ValueError, match=error):
        make()


def _assigns_true(node: ast.stmt, name: str) -> bool:
    """Whether `node` sets the class attribute `name` to `True`, annotated or not."""
    targets: Sequence[ast.expr]
    if isinstance(node, ast.Assign):
        targets = node.targets
        value = node.value
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        targets = [node.target]
        value = node.value
    else:
        return False
    named = any(isinstance(target, ast.Name) and target.id == name for target in targets)
    return named and isinstance(value, ast.Constant) and value.value is True


def test_a_suite_setting_is_found_however_it_is_assigned() -> None:
    """`background_in_foreground` is read from a plain or an annotated assignment, and only when it's `True`.

    It parses source, with no provider exchange to record, so it isn't a VCR test.
    """
    for source, expected in (
        ('background_in_foreground = True', True),
        ('background_in_foreground: ClassVar[bool] = True', True),
        ('background_in_foreground = False', False),
        ('background_in_foreground: bool', False),
        ('other = True', False),
        ('pass', False),
    ):
        [node] = ast.parse(source).body
        assert _assigns_true(node, 'background_in_foreground') is expected, source


@pytest.mark.parametrize('engine', tuple(SUITES))
def test_background_in_foreground_agrees_with_the_tables(engine: Engine) -> None:
    """An engine's suite sets `background_in_foreground` exactly when its table runs
    `BackgroundTools.runs_in_background` in the foreground: `limited`, checked by `ran_in_foreground`.

    The suite checks the same against the cells when it runs the `BackgroundTools` case. This reads the suite's
    class from its source, as importing its module imports the engine's SDK, so it holds even where the suite skips,
    such as without the database an engine needs.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    path, class_name = SUITES[engine]
    tree = ast.parse((REPO_ROOT / path).read_text())
    [suite] = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
    declared = any(_assigns_true(node, 'background_in_foreground') for node in suite.body)
    cell = _table(engine).support.get('BackgroundTools.runs_in_background', Support('supported'))
    foreground = cell.level == 'limited' and cell.check is ran_in_foreground
    assert declared == foreground, (
        f'{engine} runs `BackgroundTools` in the {"foreground" if foreground else "background"} by its table, '
        f'so its suite {"must" if foreground else "must not"} set `background_in_foreground = True`'
    )


def test_every_scenario_names_its_owner() -> None:
    """A scenario is `<owner>.<scenario>`, and it is no case: D1's exemptions and `calls` never see it.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    # What owns a scenario that no capability does: `RunContext`'s `emit` and `enqueue`, and a function tool's result.
    owners_besides_capabilities = ('RunContext', 'FunctionToolset')
    for scenario in SCENARIOS:
        owner, _, name = scenario.partition('.')
        assert (owner in PUBLIC or owner in owners_besides_capabilities) and name, scenario
        assert scenario not in CASES, scenario


def test_the_suites_run_every_scenario_no_capability_owns() -> None:
    """No capability's tests run a `RunContext` or `FunctionToolset` scenario, so the engine suites must, through
    `SCENARIO_RUNS` and `TEST_SCENARIO_RUNS`.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    scripted = {*SCENARIO_RUNS, *TEST_SCENARIO_RUNS}
    unowned = {scenario for scenario in SCENARIOS if scenario.partition('.')[0] not in PUBLIC}
    assert unowned == {scenario for scenario in scripted if scenario.partition('.')[0] not in PUBLIC}
    assert scripted <= set(SCENARIOS)
    assert not any(scenario.startswith('BackgroundTools.') for scenario in SCENARIO_RUNS), sorted(SCENARIO_RUNS)


def test_the_cases_refer_to_the_public_calls() -> None:
    """A public `Calls` is defined once, in its package's `conformance` module, and its case refers to it.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    for public, cases in ((CORE_CALLS, core.CASES), (HARNESS_CALLS, HARNESS_CASES)):
        for name, calls in public.items():
            case = cases[name].calls
            assert name in PUBLIC and case is not None, f'{name} has public calls but no case that refers to them'
            assert case is calls, f'{name} defines its calls again instead of referring to `CALLS[{name!r}]`'


def test_test_only_cases_only_shrink() -> None:
    """The cases whose calls need a stand-in from the tests, which only the built-in engines run.

    A third-party engine's `HarnessDurableEngineSuite` runs every other case the built-in ones do. A case leaves
    this list when its stand-in goes public and its calls move to `CALLS`; none joins it.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    built_in = suite_cases(DURABLE_DBOS)
    assert set(HarnessDurableEngineSuite.cases) <= set(built_in)
    assert sorted(set(built_in) - set(HarnessDurableEngineSuite.cases)) == snapshot(
        [
            'Advisor',
            'BrowserUse',
            'ComputerUse',
            'DayAI',
            'ExaAgent',
            'ExaSearch',
            'FirecrawlSearch',
            'GitHub',
            'Grain',
            'KeenableSearch',
            'Linear',
            'LocalStack',
            'LogfireMCP',
            'Notion',
            'Ordinal',
            'PostHog',
            'Pylon',
            'Slack',
            'SmartSearch',
            'StackOne',
            'YouResearch',
            'YouSearch',
        ]
    )


def test_the_compatibility_page_is_current(capsys: pytest.CaptureFixture[str]) -> None:
    """`docs/durable_execution/compatibility.md` shows the tables as the engines declare them.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    for engine in ENGINES:
        _table(engine)
    assert durable_exec_support.main([]) == 0, capsys.readouterr().err


def _harness_modules_needing(extra: str) -> set[str]:
    """The imported Harness modules that import `extra`, directly or through another Harness module."""
    harness = {name: module for name, module in sys.modules.items() if name.split('.')[0] == 'pydantic_ai_harness'}

    def references(module: ModuleType) -> set[str]:
        names = (
            value.__name__ if isinstance(value, ModuleType) else getattr(value, '__module__', None)
            for value in vars(module).values()
        )
        return {name for name in names if isinstance(name, str)}

    needing = {
        name for name, module in harness.items() if any(ref.split('.')[0] == extra for ref in references(module))
    }
    while added := {name for name, module in harness.items() if name not in needing and references(module) & needing}:
        needing |= added
    return needing


@pytest.mark.parametrize(
    'extra', ['pydantic_monty', 'yaml', 'json_repair', 'PIL', 'jupyter_client', 'stackone_defender']
)
def test_the_harness_conformance_module_imports_without_an_extra(extra: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing extra skips only the cases that need it, so `pydantic_ai_harness.conformance` imports without it.

    The module is imported again with the extra unavailable, and every Harness module that needs it forgotten, so a
    top-level import of one of them fails here. Nothing else is imported again, which would register its event types
    twice. It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    for name in {'pydantic_ai_harness.conformance', *_harness_modules_needing(extra)}:
        monkeypatch.delitem(sys.modules, name, raising=False)
    # `None` in `sys.modules` makes importing the module raise `ModuleNotFoundError`, as when it isn't installed.
    monkeypatch.setitem(sys.modules, extra, None)
    importlib.import_module('pydantic_ai_harness.conformance')


def test_the_docs_name_every_extra_a_public_harness_case_needs() -> None:
    """The extras table in "Checking an engine" names each extra a public Harness case's builder imports from.

    Each such import names its extra in a trailing comment, as `[coder]`. A third-party engine's CI job that sets
    `PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS` installs what the table lists, so a case the table misses fails there.

    It reads test tables, docs or source, with no provider exchange to record, so it isn't a VCR test.
    """
    builders = (REPO_ROOT / 'src/pydantic_ai_harness/pydantic_ai_harness/conformance.py').read_text()
    docs = (REPO_ROOT / 'docs/durable_execution/backends.md').read_text()
    table = docs[docs.index('The cases that need one are:') :].split('\n\n')[1]
    assert set(re.findall(r'`pydantic-ai-harness\[([a-z-]+)\]`', table)) == set(
        re.findall(r'# `\[([a-z-]+)\]`', builders)
    )
