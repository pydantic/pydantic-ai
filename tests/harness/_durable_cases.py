"""What the D1 suites share: the model that makes a case's calls, how a case is built, and how a journal is read.

`tests/harness/test_durable_tool_io.py` runs every case with `calls` in a DBOS workflow, and
`tests/harness/test_durable_temporal_replay.py` in a Temporal one; each checks what the run journaled against the
case's `durable_steps`.
"""

from __future__ import annotations

import importlib.util
import os
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import ParamSpec, TypeVar
from unittest.mock import patch

import pytest

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.capability_creation import CapabilityStore
from pydantic_ai_harness.conversation_search import SnapshotHistorySource
from pydantic_ai_harness.dynamic_output import OutputModelStore
from pydantic_ai_harness.memory import InMemoryMemoryStore
from pydantic_ai_harness.planning import SqlitePlanStore
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLogEntry

from ..append_only import ToolCall
from ._contracts import CASES
from ._counting_clients import AWS_CLI_COUNT_VARIABLE, REQUESTS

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

    It doesn't stream, so a run makes one model request per call and one to answer. A request whose first message
    isn't the run's `PROMPT` gets the answer, and is counted in `REQUESTS`: it is a capability's own run on the
    run's model, such as `BrowserUse`'s browser agent, whose requests recovery must not make again. `profile` is the
    model's profile, for a case whose capability reads it.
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
    recorded: Sequence[str], *, prefix: str, model_request: str, calls: int, expected: tuple[str, ...], engine: str
) -> list[str]:
    """How the durable units a run recorded differ from what its case's `durable_steps` lists for `engine`.

    `recorded` holds the units' names, each starting with `prefix`. The run's own model requests are left out of
    the comparison, but there must be one per call and one to answer.
    """
    units = [unit.removeprefix(prefix) for unit in recorded]
    requests = units.count(model_request)
    journaled = tuple(unit for unit in units if unit != model_request)
    counted = (
        []
        if requests == calls + 1
        else [f'the run recorded {requests} `{model_request}` units, not one per call and one to answer']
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
