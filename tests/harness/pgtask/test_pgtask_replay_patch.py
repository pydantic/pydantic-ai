"""Replay patches on pgtask: a marker step that records whether the task takes the patch.

pgtask finds a step by its name and occurrence, so a step the patch adds can take the place of a recorded step with
the same name. A task can only have been recorded past the patch point without the patch in an earlier attempt, so the
first attempt takes the patch and a later one that finds no answer recorded keeps the old path.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial

import pytest

pytest.importorskip('pgtask')

from pgtask import Task, get_current_task

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.pgtask import PGTaskDurability

from ._task import PGTaskDatabase, checkpoints, run_in_task

PATCH_ID = 'tests:replay_patch'
MARKER = ('pydantic_ai:patch:tests:replay_patch', 0)
MODEL_REQUEST = ('patched__model.request', 0)


@dataclass
class _AsksReplayPatch(AbstractCapability[None]):
    """Asks whether the run takes a patched path as it starts, as code that adds steps behind a patch would.

    `asks=False` stands in for the code before the patch, which never asked.
    """

    asks: bool = True
    concurrent_asks: int = 1
    answers: list[bool] = field(default_factory=list[bool])

    async def before_run(self, ctx: RunContext[None]) -> None:
        if self.asks:
            asked = [replay_patched(ctx, PATCH_ID) for _ in range(self.concurrent_asks)]
            self.answers.extend(await asyncio.gather(*asked))


@dataclass
class _AsksInUnit(AbstractCapability[None]):
    """Asks from inside a concurrent unit named `key`, as a sub-agent's or a concurrent tool call's code would."""

    key: str = 'first'
    answers: list[bool] = field(default_factory=list[bool])

    async def before_run(self, ctx: RunContext[None]) -> None:
        durability = PGTaskDurability.from_run_context(ctx)
        assert durability is not None
        run_in_unit = await durability.dispatch_concurrent_unit(ctx, self.key)
        assert run_in_unit is not None
        self.answers.append(await run_in_unit(partial(replay_patched, ctx, PATCH_ID)))


@dataclass
class _CountingModel:
    requests: int = 0

    def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests += 1
        return ModelResponse(parts=[TextPart('done')])


def _agent(capability: _AsksReplayPatch, model: _CountingModel | None = None) -> Agent[None, str]:
    model = model or _CountingModel()
    return Agent(
        FunctionModel(model.respond, model_name='fn'),
        name='patched',
        deps_type=type(None),
        capabilities=[capability, PGTaskDurability()],
    )


async def test_the_first_attempt_takes_the_patch_and_records_it(pgtask_db: PGTaskDatabase) -> None:
    """With nothing recorded, the first attempt takes the patch, and its retry replays the recorded answer.

    This is also the task enqueued before an upgrade but first started on the new code: its first attempt has
    nothing recorded, so the patch applies.
    """
    capability = _AsksReplayPatch()
    model = _CountingModel()
    agent = _agent(capability, model)

    async def body(attempt: int) -> None:
        assert (await agent.run('go')).output == 'done'

    task_id = await run_in_task(pgtask_db, body, attempts=2)

    assert capability.answers == [True, True]
    assert model.requests == 1
    stored = await checkpoints(pgtask_db, task_id)
    assert list(stored) == [MARKER, MODEL_REQUEST]
    assert stored[MARKER] is True


async def test_a_retry_after_old_code_passed_the_point_keeps_the_old_path(pgtask_db: PGTaskDatabase) -> None:
    """The first attempt ran the code before the patch, which never asked; the retry answers `False` and records it.

    The model request replays from its checkpoint, so no step moved.
    """
    capability = _AsksReplayPatch()
    model = _CountingModel()
    agent = _agent(capability, model)

    async def body(attempt: int) -> None:
        capability.asks = attempt > 1
        assert (await agent.run('go')).output == 'done'

    task_id = await run_in_task(pgtask_db, body, attempts=2)

    assert capability.answers == [False]
    assert model.requests == 1
    stored = await checkpoints(pgtask_db, task_id)
    assert list(stored) == [MODEL_REQUEST, MARKER]
    assert stored[MARKER] is False


async def test_a_retry_after_an_attempt_stopped_before_the_ask_keeps_the_old_path(pgtask_db: PGTaskDatabase) -> None:
    """An attempt with the patch that stopped before asking recorded no answer, so its retry can't tell it from old
    code and keeps the old path, which still works.
    """
    capability = _AsksReplayPatch()
    agent = _agent(capability)

    async def body(attempt: int) -> None:
        if attempt > 1:
            assert (await agent.run('go')).output == 'done'

    task_id = await run_in_task(pgtask_db, body, attempts=2)

    assert capability.answers == [False]
    assert (await checkpoints(pgtask_db, task_id))[MARKER] is False


async def test_a_resume_after_a_sleep_is_a_later_attempt(pgtask_db: PGTaskDatabase) -> None:
    """pgtask claims a suspended task again to resume it, which counts as a new attempt.

    So a task that suspended before reaching the patch point, as old code may have, keeps the old path when it resumes.
    """
    capability = _AsksReplayPatch()
    agent = _agent(capability)
    attempts: list[int] = []

    async def body(run: int) -> None:
        task = get_current_task()
        assert task is not None
        attempts.append(task.attempt)
        # pgtask suspends at any sleep that isn't recorded yet, however short.
        await task.sleep_for('nap', 0)
        assert (await agent.run('go')).output == 'done'

    task_id = await run_in_task(pgtask_db, body, attempts=2)

    assert attempts == [1, 2]
    assert capability.answers == [False]
    assert (await checkpoints(pgtask_db, task_id))[MARKER] is False


async def test_the_runs_of_an_attempt_share_one_marker(pgtask_db: PGTaskDatabase) -> None:
    """The first ask records the answer; later and concurrent asks in the same attempt get it without another step."""
    capability = _AsksReplayPatch(concurrent_asks=2)
    agent = _agent(capability)

    async def body(attempt: int) -> None:
        assert (await agent.run('go')).output == 'done'
        assert (await agent.run('go')).output == 'done'

    task_id = await run_in_task(pgtask_db, body)

    assert capability.answers == [True, True, True, True]
    assert [key for key in await checkpoints(pgtask_db, task_id) if key[0].startswith('pydantic_ai:patch:')] == [MARKER]


async def test_a_failed_recording_fails_later_asks_and_the_next_attempt_records_it(
    pgtask_db: PGTaskDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed recording took the marker's occurrence, so asking again in the attempt fails rather than recording
    the marker at the next occurrence, where no later attempt would find it. The next attempt records it in place.
    """
    real_step = Task.step

    async def step(task: Task, name: str, operation: Callable[[], Awaitable[object]], occurrence: int = 0) -> object:
        if name == MARKER[0] and task.attempt == 1:
            raise ValueError('checkpoint failed')
        return await real_step(task, name, operation, occurrence=occurrence)

    monkeypatch.setattr(Task, 'step', step)
    capability = _AsksReplayPatch()
    agent = _agent(capability)

    async def body(attempt: int) -> None:
        if attempt == 1:
            with pytest.raises(ValueError, match='checkpoint failed'):
                await agent.run('go')
            with pytest.raises(RuntimeError, match="replay patch 'tests:replay_patch' failed earlier in this attempt"):
                await agent.run('go')
        else:
            assert (await agent.run('go')).output == 'done'

    task_id = await run_in_task(pgtask_db, body, attempts=2)

    # The recording only reached pgtask in the second attempt, which keeps the old path.
    assert capability.answers == [False]
    assert (await checkpoints(pgtask_db, task_id))[MARKER] is False


async def test_the_patch_applies_outside_a_task() -> None:
    """Outside a task nothing replays the run, so the patch applies without a marker."""
    capability = _AsksReplayPatch()
    assert (await _agent(capability).run('go')).output == 'done'
    assert capability.answers == [True]


async def test_the_marker_is_recorded_outside_the_unit_that_asked(pgtask_db: PGTaskDatabase) -> None:
    """A concurrent unit that asks records the marker under the patch's own name, not its unit's.

    Each unit scopes its step names, so a marker named after the asking unit would be one only that unit finds. The
    retry asks from another unit, which would then record a second, contradicting answer.
    """
    capability = _AsksInUnit()
    agent = Agent(
        FunctionModel(_CountingModel().respond, model_name='fn'),
        name='patched',
        deps_type=type(None),
        capabilities=[capability, PGTaskDurability()],
    )

    async def body(attempt: int) -> None:
        capability.key = f'unit-{attempt}'
        assert (await agent.run('go')).output == 'done'

    task_id = await run_in_task(pgtask_db, body, attempts=2)

    assert capability.answers == [True, True]
    stored = await checkpoints(pgtask_db, task_id)
    assert [key for key in stored if key[0].startswith('pydantic_ai:patch:')] == [MARKER]
