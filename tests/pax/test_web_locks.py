"""The web plugin's per-key locks, kept only while in use."""

import anyio
from anyio import wait_all_tasks_blocked

from pydantic_ai_pax.builtin_plugins.web.locks import KeyedLocks


async def test_a_key_has_one_lock_while_held_or_awaited_and_none_after() -> None:
    """A holder letting go while others wait hands them the same lock, so a newcomer queues behind them.

    Not a VCR test: the locks are local concurrency state, with no provider request.
    """
    locks = KeyedLocks[str]()
    order: list[str] = []
    releases = {name: anyio.Event() for name in 'abcd'}

    async def use(name: str) -> None:
        async with locks.hold('workspace'):
            order.append(f'{name} in')
            await releases[name].wait()
            order.append(f'{name} out')

    async with anyio.create_task_group() as group:
        for name in 'abc':
            group.start_soon(use, name)
            await wait_all_tasks_blocked()
        releases['a'].set()
        await wait_all_tasks_blocked()
        assert order == ['a in', 'a out', 'b in']
        group.start_soon(use, 'd')
        await wait_all_tasks_blocked()
        assert (order[-1], len(locks)) == ('b in', 1)
        for name in 'bcd':
            releases[name].set()
            await wait_all_tasks_blocked()
    assert order == ['a in', 'a out', 'b in', 'b out', 'c in', 'c out', 'd in', 'd out']
    assert not locks
