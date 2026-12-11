"""What the D1 suites share: the model that makes a case's calls, how a case is built, and how a journal is read.

`tests/harness/test_durable_tool_io.py` runs every case with `calls` in a DBOS workflow, and
`tests/harness/test_durable_temporal_replay.py` in a Temporal one; each checks what the run journaled against the
case's `durable_steps`.
"""

from __future__ import annotations

import importlib.util
import os
from collections import Counter
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ParamSpec, TypeVar
from unittest.mock import patch

import pytest

from pydantic_ai import Agent, CapabilityEvent, CustomEvent, FunctionToolset, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    AgentStreamEvent,
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.capability_creation import CapabilityStore
from pydantic_ai_harness.conversation_search import SnapshotHistorySource
from pydantic_ai_harness.dynamic_output import OutputModelStore
from pydantic_ai_harness.memory import InMemoryMemoryStore
from pydantic_ai_harness.planning import SqlitePlanStore
from pydantic_ai_harness.spend_limits import InMemorySpendStore
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLogEntry

from ..append_only import ToolCall
from ..capability_cases import (
    SCENARIO_RUNS,
    SCENARIO_SUPPORT,
    Engine,
    Scenario,
    ScenarioCapabilityNote,
    ScenarioNote,
)
from ._contracts import CASES
from ._counting_clients import AWS_CLI_COUNT_VARIABLE, REQUESTS
from .computer_use.display_fakes import ScreenBackend

PROMPT = 'go'
"""The prompt a case's run starts with, which tells its requests apart from a nested run's."""

P = ParamSpec('P')
T = TypeVar('T')

UNPROMPTED_REQUEST = 'model.unprompted_request'
"""What `REQUESTS` counts a request without `PROMPT` under: a nested run's, or one after compaction dropped it.

The `n`th such request of a run, from the second on, is counted under `f'{UNPROMPTED_REQUEST}.{n}'`: a nested run's
requests can't be told apart by content (`BrowserUse`'s browser agent sends one identical request per step), so each
one a run makes gets a key of its own, and a recovery that makes them again counts keys the first run didn't.
"""


def one_call_per_response(made: tuple[ToolCall, ...], profile: ModelProfile | None = None) -> FunctionModel:
    """A model that makes the calls in order, one per response, then answers; call `i` gets the ID `call_{i}`.

    It doesn't stream, so a run makes one model request per call, one per follow-up its case's `follow_ups` counts,
    and one to answer: every request past the calls gets the answer. A request whose first message isn't the run's
    `PROMPT` gets the answer, and is counted in `REQUESTS`: it is a capability's own run on the run's model, such as
    `BrowserUse`'s browser agent, whose requests recovery must not make again. `profile` is the model's profile, for
    a case whose capability reads it.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        step = sum(isinstance(message, ModelResponse) for message in messages)
        if not any(isinstance(part, UserPromptPart) and part.content == PROMPT for part in messages[0].parts):
            made_before = sum(key.startswith(UNPROMPTED_REQUEST) for key in REQUESTS)
            REQUESTS[f'{UNPROMPTED_REQUEST}.{made_before + 1}' if made_before else UNPROMPTED_REQUEST] += 1
            return ModelResponse(parts=[TextPart('done')])
        if step >= len(made):
            return ModelResponse(parts=[TextPart('done')])
        name, args = made[step]
        return ModelResponse(parts=[ToolCallPart(name, args, tool_call_id=f'call_{step}')])

    return FunctionModel(respond, profile=profile)


def installed(name: str) -> bool:
    """Whether the optional dependency the case of `name` needs, if any, is installed: the test skips it if not."""
    requires = CASES[name].requires
    return requires is None or importlib.util.find_spec(requires) is not None


def build_case(name: str, directory: Path) -> list[AbstractCapability[None]]:
    """What the calls of the case of `name` run against, built in `directory` with the credentials it checks."""
    case = CASES[name]
    assert case.calls is not None
    with patch.dict(os.environ, case.env):
        built = case.calls.build(directory)
    return [built] if isinstance(built, AbstractCapability) else list(built)


def journal_breaks(
    recorded: Sequence[str],
    *,
    prefix: str,
    model_requests: tuple[str, ...],
    calls: int,
    follow_ups: int,
    expected: tuple[str, ...],
    engine: str,
) -> list[str]:
    """How the durable units a run recorded differ from what its case's `durable_steps` lists for `engine`.

    `recorded` holds the units' names, each starting with `prefix`. The run's own model requests, under any of the
    `model_requests` names, are left out of the comparison, but there must be one per call, one per follow-up its
    case's `follow_ups` counts, and one to answer: a case whose capability listens for events streams them, under the
    streamed request's name.
    """
    units = [unit.removeprefix(prefix) for unit in recorded]
    requests = sum(unit in model_requests for unit in units)
    journaled = tuple(unit for unit in units if unit not in model_requests)
    names = '/'.join(f'`{name}`' for name in model_requests)
    counted = (
        []
        if requests == calls + follow_ups + 1
        else [f'the run recorded {requests} {names} units, not one per call, one per follow-up and one to answer']
    )
    drifted = (
        []
        if journaled == expected
        else [
            f'the calls record `{engine}={journaled!r}`, not {expected!r}. A recorded name is what a workflow from an '
            'earlier release replays by: change the case only with a compatibility note '
            '(agent_docs/capability-conformance.md, "Durable execution")'
        ]
    )
    return counted + drifted


def _counted(key: str, method: Callable[P, T]) -> Callable[P, T]:
    """`method`, counting each call in `REQUESTS` under `key`: an async method's call, when its request starts."""

    def counted(*args: P.args, **kwargs: P.kwargs) -> T:
        REQUESTS[key] += 1
        return method(*args, **kwargs)

    return counted


def counting_requests(monkeypatch: pytest.MonkeyPatch, directory: Path) -> Callable[[], Counter[str]]:
    """Count every request the cases' stand-ins, the `aws` stand-in, and the stores make, from now on.

    Both D1 suites count with it, so a request means the same thing in each. `directory` holds the `aws` count.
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


def streaming_one_call_per_response(made: tuple[ToolCall, ...], profile: ModelProfile | None = None) -> FunctionModel:
    """`one_call_per_response` that also streams, which a run with an event listener needs."""
    respond = one_call_per_response(made, profile).function
    assert respond is not None

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        response = respond(messages, info)
        assert isinstance(response, ModelResponse)
        for part in response.parts:
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {0: DeltaToolCall(part.tool_name, part.args_as_json_str(), tool_call_id=part.tool_call_id)}

    return FunctionModel(respond, stream_function=stream, profile=profile)


_EVENTS: dict[str, list[str]] = {}
"""What each scenario agent's `ScenarioRecorder` has seen in its current run, by agent name."""


@dataclass
class ScenarioRecorder(AbstractCapability[None]):
    """Records the custom and capability events and enqueued messages a scenario's run observes, in workflow code.

    It keeps them by agent name rather than on itself, as an engine may run a copy of it.
    """

    agent_name: str

    async def on_event(self, ctx: RunContext[None], *, event: AgentStreamEvent) -> None:
        seen = _EVENTS.setdefault(self.agent_name, [])
        if isinstance(event, ScenarioNote | ScenarioCapabilityNote):
            seen.append(f'event:{event.text}')
        # Only a scenario that emits an event it shouldn't gets here, and that fails its test.
        elif isinstance(event, CustomEvent | CapabilityEvent):  # pragma: no cover
            seen.append(f'unexpected event: {event!r}')
        elif isinstance(event, EnqueuedMessagesEvent):
            seen.extend(f'enqueued:{content}' for content in _prompts(event.messages))


def _prompts(messages: Sequence[ModelMessage]) -> list[str]:
    """The user prompts in `messages` other than the run's own `PROMPT`: the enqueued ones."""
    return [
        str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, UserPromptPart) and part.content != PROMPT
    ]


def scenario_agent(scenario: Scenario, durability: AbstractCapability[None]) -> Agent[None, str]:
    """The agent that runs `scenario` under `durability`, with a `ScenarioRecorder` as its first capability."""
    built = list(SCENARIO_RUNS[scenario].build())
    name = f'scenario_{scenario.partition(".")[2]}'
    return Agent(
        streaming_one_call_per_response((('work', {}),)),
        name=name,
        deps_type=type(None),
        toolsets=[part for part in built if isinstance(part, FunctionToolset)],
        capabilities=[
            ScenarioRecorder(name),
            *(part for part in built if isinstance(part, AbstractCapability)),
            durability,
        ],
    )


OBSERVED: dict[str, list[str]] = {}
"""What the last run of each scenario agent observed, by agent name: a replay's run leaves its own here."""


async def observe_run(agent: Agent[None, str]) -> list[str]:
    """Run a `scenario_agent` from workflow code, and return what it observed: events, then enqueued messages."""
    assert agent.name is not None
    _EVENTS[agent.name] = []
    result = await agent.run(PROMPT)
    observed = [*_EVENTS[agent.name], *(f'message:{prompt}' for prompt in _prompts(result.all_messages()))]
    OBSERVED[agent.name] = observed
    return observed


def scenario_breaks(scenario: Scenario, first: Sequence[str], recovered: Sequence[str]) -> list[str]:
    """How the first run and its recovery or replay break `scenario`: each item once, and none lost or added."""
    expected = list(SCENARIO_RUNS[scenario].observed)
    breaks = [] if list(first) == expected else [f'the run observed {list(first)}, not {expected}']
    lost = sorted((Counter(first) - Counter(recovered)).elements())
    added = sorted((Counter(recovered) - Counter(first)).elements())
    breaks += [f'recovery lost {lost}'] if lost else []
    breaks += [f'recovery added {added}'] if added else []
    return breaks


def assert_scenario_cell(engine: Engine, scenario: Scenario, breaks: Sequence[str]) -> None:
    """The scenario's `SCENARIO_SUPPORT` cell for `engine` is `supported`, and the run broke none of it.

    The D1 suites check only a `supported` cell: a scenario DBOS or Temporal refuses or limits needs its own check
    designed (what ran before a refusal, what the limit is) before they run it.
    """
    cell = SCENARIO_SUPPORT[scenario][engine]
    assert cell.level == 'supported', f'{scenario} is {cell.level} under {engine}: design its check first'
    assert not breaks, '; '.join(breaks)
