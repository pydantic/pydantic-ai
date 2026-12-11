"""What the built-in engines' `DurableEngineSuite` subclasses share: the cases and scenarios, and how requests count.

`tests/harness/test_durable_tool_io.py` runs the suite under DBOS, and `tests/harness/test_durable_temporal_replay.py`
under Temporal. `BuiltInEngineSuite` feeds them every case D1 applies to and every scenario `SCENARIO_RUNS` scripts,
and pins the units each case records to its `durable_steps`.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, ParamSpec, TypeVar
from unittest.mock import patch

import pytest

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec.conformance import DurableEngineSuite
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai_harness.capability_creation import CapabilityStore
from pydantic_ai_harness.conversation_search import SnapshotHistorySource
from pydantic_ai_harness.dynamic_output import OutputModelStore
from pydantic_ai_harness.memory import InMemoryMemoryStore
from pydantic_ai_harness.planning import SqlitePlanStore
from pydantic_ai_harness.spend_limits import InMemorySpendStore
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLogEntry

from ..append_only import ToolCall, skip_unless_installed
from ..capability_cases import SCENARIO_RUNS, Contract, Engine, Scenario, refusing_file_downloads
from ._contracts import CASES, PUBLIC, calls_marks
from ._counting_clients import AWS_CLI_COUNT_VARIABLE, REQUESTS
from .computer_use.display_fakes import ScreenBackend

P = ParamSpec('P')
T = TypeVar('T')


def build_case(name: str, directory: Path) -> list[AbstractCapability[None]]:
    """What the calls of the case of `name` run against, built in `directory` with the credentials it checks."""
    case = CASES[name]
    assert case.calls is not None
    with patch.dict(os.environ, case.env):
        built = case.calls.build(directory)
    return [built] if isinstance(built, AbstractCapability) else list(built)


@dataclass(frozen=True)
class SuiteCase:
    """A case's calls, as the suite runs them: skipped when its optional dependency isn't installed."""

    name: str
    made: tuple[ToolCall, ...]
    follow_ups: int = 0
    model_profile: ModelProfile | None = None

    def build(self, directory: Path, /) -> Sequence[AbstractCapability[None] | AbstractToolset[None]]:
        skip_unless_installed(self.name, CASES[self.name].requires)
        return build_case(self.name, directory)


@dataclass(frozen=True)
class SuiteScenario:
    """A scenario `SCENARIO_RUNS` scripts, as the suite runs it: one `work` call, then an answer."""

    name: Scenario
    made: tuple[ToolCall, ...] = (('work', {}),)
    follow_ups: int = 0
    model_profile: ModelProfile | None = None

    @property
    def observed(self) -> tuple[str, ...]:
        return SCENARIO_RUNS[self.name].observed

    def build(self, directory: Path, /) -> Sequence[AbstractCapability[None] | AbstractToolset[None]]:
        del directory
        return list(SCENARIO_RUNS[self.name].build())


def suite_cases(contract: Contract, engine: Engine) -> dict[str, SuiteCase]:
    """The public cases `contract` applies to, for the suite to run under `engine`."""
    return {
        name: SuiteCase(name, case.calls.made, case.calls.follow_ups_under(engine), case.calls.model_profile)
        for name, case in CASES.items()
        if name in PUBLIC and contract.applies(name, case) and case.calls is not None
    }


SUITE_SCENARIOS = {scenario: SuiteScenario(scenario) for scenario in SCENARIO_RUNS}
"""Every scenario `SCENARIO_RUNS` scripts, for the suite to run."""


def _counted(key: str, method: Callable[P, T]) -> Callable[P, T]:
    """`method`, counting each call in `REQUESTS` under `key`: an async method's call, when its request starts."""

    def counted(*args: P.args, **kwargs: P.kwargs) -> T:
        REQUESTS[key] += 1
        return method(*args, **kwargs)

    return counted


def counting_requests(monkeypatch: pytest.MonkeyPatch, directory: Path) -> Callable[[], Counter[str]]:
    """Count every request the cases' stand-ins, the `aws` stand-in, and the stores make, from now on.

    Both built-in suites count with it, so a request means the same thing in each. `directory` holds the `aws` count.
    """
    REQUESTS.clear()
    aws_count = directory / 'aws_cli_count'
    monkeypatch.setenv(AWS_CLI_COUNT_VARIABLE, str(aws_count))

    monkeypatch.setattr(CapabilityStore, 'write', _counted('store.write', CapabilityStore.write))
    monkeypatch.setattr(CapabilityStore, 'list_all', _counted('store.list_all', CapabilityStore.list_all))
    monkeypatch.setattr(CapabilityStore, 'disable', _counted('store.disable', CapabilityStore.disable))
    monkeypatch.setattr(OutputModelStore, 'author', _counted('output_store.author', OutputModelStore.author))
    monkeypatch.setattr(OutputModelStore, 'list_all', _counted('output_store.list_all', OutputModelStore.list_all))
    monkeypatch.setattr(
        OutputModelStore, 'deactivate', _counted('output_store.deactivate', OutputModelStore.deactivate)
    )
    # A memory write first looks up its idempotency key; the write is what recovery must not repeat.
    monkeypatch.setattr(InMemoryMemoryStore, 'write', _counted('memory.write', InMemoryMemoryStore.write))
    # The plan tools read the store many times; a write is what recovery must not repeat.
    monkeypatch.setattr(SqlitePlanStore, 'set_items', _counted('plan.set_items', SqlitePlanStore.set_items))
    monkeypatch.setattr(SqlitePlanStore, 'add_item', _counted('plan.add_item', SqlitePlanStore.add_item))
    monkeypatch.setattr(
        SnapshotHistorySource, 'list_runs', _counted('history.list_runs', SnapshotHistorySource.list_runs)
    )
    # An action on the fake screen is what recovery must not perform again.
    monkeypatch.setattr(ScreenBackend, 'act', _counted('display.act', ScreenBackend.act))
    # Each response's spend is accrued to the store once; recovery must not accrue it again.
    monkeypatch.setattr(InMemorySpendStore, 'add_many', _counted('spend.accrue', InMemorySpendStore.add_many))

    original_log_read = InMemoryWorkLogStore.read

    # Each read is its own request, numbered in order, so the case pins how many reads its calls make.
    log_reads = 0

    async def counted_log_read(
        self: InMemoryWorkLogStore, log_id: str, start: int = 1, stop: int | None = None
    ) -> list[WorkLogEntry]:
        nonlocal log_reads
        log_reads += 1
        REQUESTS[f'work_log.read.{log_reads}'] += 1
        return await original_log_read(self, log_id, start, stop)

    monkeypatch.setattr(InMemoryWorkLogStore, 'read', counted_log_read)

    def snapshot() -> Counter[str]:
        counts = Counter(REQUESTS)
        if aws_count.exists():
            counts['aws_cli'] = len(aws_count.read_text().splitlines())
        return counts

    return snapshot


class BuiltInEngineSuite(DurableEngineSuite):
    """`DurableEngineSuite` with the built-in cases and scenarios, the stand-ins' counts, and the case units pinned.

    The cases' units are pinned by their `durable_steps`, and their model request unit by `durable_steps.streams`; a
    scenario's run streams for its recorder, so its units aren't pinned.
    """

    durable_steps: ClassVar[Literal['dbos', 'temporal']]
    """The `DurableSteps` field that pins the units each case records under the engine."""
    model_request_units: ClassVar[tuple[str, str]]
    """The engine's unit for a model request, and for a streamed one."""
    scenarios = SUITE_SCENARIOS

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
        calls = CASES[name].calls if name in CASES else None
        steps = None if calls is None else calls.durable_steps
        return None if steps is None else steps.dbos if self.durable_steps == 'dbos' else steps.temporal

    def expected_requests(self, name: str) -> Mapping[str, int] | None:
        calls = CASES[name].calls if name in CASES else None
        return None if calls is None else Counter(calls.durable_steps.requests)

    def model_request_unit(self, name: str) -> str | None:
        calls = CASES[name].calls if name in CASES else None
        requested, streamed = self.model_request_units
        return None if calls is None else streamed if calls.durable_steps.streams else requested

    def marks(self, name: str) -> Collection[pytest.MarkDecorator]:
        calls = CASES[name].calls if name in CASES else None
        if calls is None:
            return ()
        marks = calls_marks(calls, runs_calls=True)
        if self.durable_steps in calls.foreground_under:
            # The calls run in the foreground, and each run, the first and the recovered one, says so.
            marks.append(pytest.mark.filterwarnings(r'ignore:.* in the foreground:UserWarning'))
        return marks
