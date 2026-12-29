"""What the built-in engines' `DurableEngineSuite` subclasses share: the cases and scenarios, and how requests count.

`tests/harness/test_durable_tool_io.py` runs the suite under DBOS, `tests/harness/test_durable_temporal_replay.py`
under Temporal, `tests/harness/test_durable_prefect.py` under Prefect, `tests/harness/test_durable_aws_lambda.py` under
AWS Lambda, `tests/harness/test_durable_absurd.py` under Absurd, `tests/harness/test_durable_pgtask.py` under pgtask,
and `tests/harness/test_durable_azure_durable_task.py` under Azure Durable Task. `BuiltInEngineSuite` feeds them every
case D1 applies to and every scenario the public `SCENARIO_RUNS` and `TEST_SCENARIO_RUNS` script, and pins the units
each case records to its `durable_steps`.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import ClassVar, Literal, ParamSpec, TypeVar
from unittest.mock import patch

import pytest

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.conformance import SCENARIO_RUNS, Calls, ScenarioRun
from pydantic_ai.durable_exec.conformance import DurableEngine
from pydantic_ai_harness.conformance import HarnessDurableEngineSuite
from pydantic_ai_harness.spend_limits import InMemorySpendStore

from ..append_only import skip_unless_installed
from ..capability_cases import TEST_SCENARIO_RUNS, Contract, refusing_file_downloads
from ..tool_choice_read_back import TOOL_CHOICE_SITES, tool_choice_agent
from ._contracts import CASES, PUBLIC, case_marks
from ._counting_clients import AWS_CLI_COUNT_VARIABLE, REQUESTS
from .computer_use.display_fakes import ScreenBackend

P = ParamSpec('P')
T = TypeVar('T')


def build_case(name: str, directory: Path) -> list[AbstractCapability[None]]:
    """What the calls of the case of `name` run against, built in `directory` with the credentials it checks.

    Only a scenario's calls run against a toolset of the agent's own, so a case's are all capabilities.
    """
    case = CASES[name]
    assert case.calls is not None
    with patch.dict(os.environ, case.env):
        built = case.calls.build(directory)
    capabilities = [part for part in built if isinstance(part, AbstractCapability)]
    assert len(capabilities) == len(built), f'the calls of {name} run against a toolset, which only a scenario may'
    return capabilities


def _suite_build(name: str, directory: Path) -> list[AbstractCapability[None]]:
    """`build_case`, skipped when the case's optional dependency isn't installed."""
    skip_unless_installed(name, CASES[name].requires)
    return build_case(name, directory)


def suite_cases(contract: Contract) -> dict[str, Calls]:
    """The public cases `contract` applies to, for the suite to run: the public `CALLS` and the test-only ones."""
    return {
        name: Calls(
            case.calls.made,
            build=partial(_suite_build, name),
            follow_ups=case.calls.follow_ups,
            model_profile=case.calls.model_profile,
        )
        for name, case in CASES.items()
        if name in PUBLIC and contract.applies(name, case) and case.calls is not None
    }


def _counted(key: str, method: Callable[P, T]) -> Callable[P, T]:
    """`method`, counting each call in `REQUESTS` under `key`: an async method's call, when its request starts."""

    def counted(*args: P.args, **kwargs: P.kwargs) -> T:
        REQUESTS[key] += 1
        return method(*args, **kwargs)

    return counted


def counting_requests(monkeypatch: pytest.MonkeyPatch, directory: Path) -> Callable[[], Counter[str]]:
    """Count every request the test-only cases' stand-ins and the `aws` stand-in make, from now on.

    `HarnessDurableEngineSuite` counts the public cases' stores itself; both built-in suites add these, so a request
    means the same thing in each. `directory` holds the `aws` count.
    """
    REQUESTS.clear()
    aws_count = directory / 'aws_cli_count'
    monkeypatch.setenv(AWS_CLI_COUNT_VARIABLE, str(aws_count))

    # An action on the fake screen is what recovery must not perform again.
    monkeypatch.setattr(ScreenBackend, 'act', _counted('display.act', ScreenBackend.act))
    # Each response's spend is accrued to the store once; recovery must not accrue it again.
    monkeypatch.setattr(InMemorySpendStore, 'add_many', _counted('spend.accrue', InMemorySpendStore.add_many))

    def snapshot() -> Counter[str]:
        counts = Counter(REQUESTS)
        if aws_count.exists():
            counts['aws_cli'] = len(aws_count.read_text().splitlines())
        return counts

    return snapshot


class BuiltInEngineSuite(HarnessDurableEngineSuite):
    """`HarnessDurableEngineSuite` with the test-only cases, the stand-ins' counts, and the case units pinned.

    Its `cases` are the public `CALLS`, core and Harness, plus the cases whose calls need a stand-in from the tests,
    each skipped when its optional dependency isn't installed. The cases' units are pinned by their `durable_steps`,
    and their model request unit by `durable_steps.streams`; a scenario's run streams for its recorder, so its units
    aren't pinned.
    """

    durable_steps: ClassVar[
        Literal['dbos', 'temporal', 'prefect', 'aws_lambda', 'absurd', 'pgtask', 'azure_durable_task']
    ]
    """The `DurableSteps` field that pins the units each case records under the engine."""
    model_request_units: ClassVar[tuple[str, str]]
    """The engine's unit for a model request, and for a streamed one."""
    background_in_foreground: ClassVar[bool] = False
    """What the `runs_background_in_foreground` fixture returns, which `marks` reads too."""
    scenarios: ClassVar[Mapping[str, ScenarioRun]] = {**SCENARIO_RUNS, **TEST_SCENARIO_RUNS}
    """The public scenarios, and the ones that check this repository's own tool-result handling."""

    async def test_tool_choice_is_read_back(self, engine: DurableEngine):
        """A `ToolOrOutput` in the settings reaches a durable hook and the model as one.

        Not a VCR test: what's under test is the type that crosses the engine's boundary, which no provider sees.
        """
        seen: list[tuple[str, object]] = []
        run = await engine.run(tool_choice_agent('tool_choice_read_back', engine.durability(), seen), 'go')
        assert run.output == 'done'
        assert seen == TOOL_CHOICE_SITES

    @pytest.fixture
    def runs_background_in_foreground(self) -> bool:
        return self.background_in_foreground

    @pytest.fixture
    def count_requests(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[], Mapping[str, int]]:
        return counting_requests(monkeypatch, tmp_path)

    @pytest.fixture(autouse=True)
    def no_file_downloads(self, request: pytest.FixtureRequest) -> Iterator[None]:
        """A scenario's run, and its recovery, download no file: an attempt fails the cell."""
        if 'scenario_name' not in request.fixturenames:
            yield
            return
        with refusing_file_downloads() as attempted:
            yield
        assert attempted == [], f'the run downloaded {attempted}'

    def expected_units(self, name: str) -> Sequence[str] | None:
        case = CASES.get(name)
        if case is None or case.calls is None:
            return None
        return case.durable_steps.for_engine(self.durable_steps)

    def expected_requests(self, name: str) -> Mapping[str, int] | None:
        case = CASES.get(name)
        return None if case is None or case.calls is None else Counter(case.durable_steps.requests)

    def model_request_unit(self, name: str) -> str | None:
        case = CASES.get(name)
        requested, streamed = self.model_request_units
        return None if case is None or case.calls is None else streamed if case.durable_steps.streams else requested

    def marks(self, name: str) -> Collection[pytest.MarkDecorator]:
        case = CASES.get(name)
        if case is None or case.calls is None:
            return ()
        marks = case_marks(case, runs_calls=True)
        if self.background_in_foreground and case.calls.follow_ups:
            # The backgrounded calls run in the foreground, and each run, the first and the recovered one, says so.
            marks.append(pytest.mark.filterwarnings(r'ignore:.* in the foreground:UserWarning'))
        return marks
