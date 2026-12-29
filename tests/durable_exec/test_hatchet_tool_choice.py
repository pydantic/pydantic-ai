"""`ToolOrOutput` across Hatchet's task boundary."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest

from tests._timeouts import READINESS_WAIT_TIMEOUT

from ..conftest import try_import
from ..tool_choice_read_back import TOOL_CHOICE_SITES, tool_choice_agent

with try_import() as imports_successful:
    from hatchet_sdk import DurableContext, Hatchet, Standalone

    from pydantic_ai.durable_exec.hatchet import HatchetDurability

    from .hatchet_worker import Prompt, embedded_hatchet_worker, one_run_per_prompt, start

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='hatchet-sdk not installed'),
    pytest.mark.xdist_group(name='hatchet'),
]

_seen: list[tuple[str, object]] = []


def _build_app(hatchet: Hatchet) -> tuple[Standalone[Prompt, dict[str, str]], list[Any]]:
    durability = HatchetDurability(hatchet)
    agent = tool_choice_agent('hatchet_tool_choice', durability, _seen)

    @hatchet.durable_task(name='tool_choice_read_back', input_validator=Prompt, idempotency=one_run_per_prompt())
    async def task(input: Prompt, ctx: DurableContext) -> dict[str, str]:
        return {'output': (await agent.run(input.prompt)).output}

    return task, [*durability.workflows, task]


@pytest.fixture(scope='module')
def task(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Standalone[Prompt, dict[str, str]]]:
    with embedded_hatchet_worker(tmp_path_factory, _build_app) as task:
        yield task


async def test_tool_choice_is_read_back(task: Standalone[Prompt, dict[str, str]]):
    """A `ToolOrOutput` in the settings reaches a durable hook and the model as one.

    Not a VCR test: what's under test is the type that crosses the task boundary, which no provider sees.
    """
    ref = await start(task)
    assert await asyncio.wait_for(ref.aio_result(), READINESS_WAIT_TIMEOUT) == {'output': 'done'}
    assert _seen == TOOL_CHOICE_SITES
