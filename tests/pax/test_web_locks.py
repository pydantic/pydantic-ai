"""The web plugin's per-key locks, kept only while in use."""

from functools import partial

import anyio
import pytest
from anyio import wait_all_tasks_blocked

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.builtin_plugins.web.locks import KeyedLocks
from pydantic_ai_pax.builtin_plugins.web.workspaces import workspace_session
from tests.pax.test_web import MakeWeb, make_web as make_web
from tests.pax.test_web_orchestrator import WORKSPACES


async def test_a_key_has_one_lock_while_held_or_awaited_and_none_after() -> None:
    """A holder letting go while others wait hands them the same lock, so no newcomer gets a second one."""
    locks = KeyedLocks[str]()
    order: list[str] = []
    release = anyio.Event()

    async def use(name: str) -> None:
        async with locks.hold('workspace'):
            order.append(f'{name} in')
            await release.wait()
            order.append(f'{name} out')

    async with anyio.create_task_group() as group:
        for name in 'abc':
            group.start_soon(use, name)
            await wait_all_tasks_blocked()
        assert (order, len(locks)) == (['a in'], 1)
        release.set()
    assert order == ['a in', 'a out', 'b in', 'b out', 'c in', 'c out']
    assert not locks


def test_an_unknown_workspace_keeps_no_lock(make_web: MakeWeb) -> None:
    web_ = make_web(Agent(TestModel()), extra=[WORKSPACES])
    service = web_.plugin.service
    with pytest.raises(LookupError, match="No workspace 'nope'"):
        web_.portal.call(partial(workspace_session, service, 'nope', start=False))
    assert not service.workspace_locks
