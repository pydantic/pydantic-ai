"""Tests for graph execution internals and edge cases."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import anyio
import anyio.lowlevel
import pytest
from anyio import CancelScope, Event, create_task_group, fail_after

from pydantic_graph import GraphBuilder, StepContext
from pydantic_graph.graph_builder import EndMarker, GraphTask, _GraphIterator  # pyright: ignore[reportPrivateUsage]
from pydantic_graph.id_types import ForkID, JoinID, NodeRunID, TaskID
from pydantic_graph.join import ReduceFirstValue, reduce_list_append, reduce_list_extend
from pydantic_graph.node import Fork
from tests._timeouts import READINESS_WAIT_TIMEOUT


@dataclass
class ExecutionState:
    log: list[str] = field(default_factory=list[str])
    counter: int = 0


def test_run_sync_replaces_closed_event_loop(closed_event_loop: asyncio.AbstractEventLoop):
    """`Graph.run_sync` must replace a closed thread-current event loop."""
    builder = GraphBuilder(state_type=ExecutionState, output_type=int)

    @builder.step
    async def produce_result(ctx: StepContext[ExecutionState, None, None]) -> int:
        return 42

    builder.add(
        builder.edge_from(builder.start_node).to(produce_result),
        builder.edge_from(produce_result).to(builder.end_node),
    )
    graph = builder.build()

    assert graph.run_sync(state=ExecutionState()) == 42
    replacement_loop = asyncio.get_event_loop()
    assert replacement_loop is not closed_event_loop
    assert not replacement_loop.is_closed()

    assert graph.run_sync(state=ExecutionState()) == 42
    assert asyncio.get_event_loop() is replacement_loop
    assert not asyncio.all_tasks(replacement_loop)


@pytest.mark.parametrize('cancel_outer', [False, True], ids=['run-cancel', 'outer-cancel'])
async def test_map_to_end_node_cancels_pending(cancel_outer: bool):
    """Mapping directly to the end node ends the run with the first item to arrive, and cancels the items still running.

    Cancelling them does not cancel the caller's code inside `graph.iter()`, while a cancellation from an enclosing scope
    still propagates past the run.
    """
    g = GraphBuilder(state_type=ExecutionState, output_type=int)

    pending = [2, 3, 4, 5]
    waiting: list[int] = []
    cancelled: list[int] = []
    all_pending_waiting = Event()
    release = Event()

    @g.step
    async def generate(ctx: StepContext[ExecutionState, None, None]) -> list[int]:
        return [1, *pending]

    @g.step
    async def early_exit(ctx: StepContext[ExecutionState, None, int]) -> int:
        if ctx.inputs == 1:
            # Reach the end node only once every other item is waiting, so each one is still running then.
            with fail_after(READINESS_WAIT_TIMEOUT):
                await all_pending_waiting.wait()
            return ctx.inputs
        waiting.append(ctx.inputs)
        if len(waiting) == len(pending):
            all_pending_waiting.set()
        try:
            await release.wait()
        except anyio.get_cancelled_exc_class():
            cancelled.append(ctx.inputs)
            raise
        return ctx.inputs  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(generate),
        g.edge_from(generate).map().to(early_exit),
        g.edge_from(early_exit).to(g.end_node),
    )

    graph = g.build()
    resumed_after_end = False
    with CancelScope() as outer:
        async with graph.iter(state=ExecutionState()) as run:
            async for _ in run:
                pass
            # An item the end left running would wait for this forever, so leaving one running fails the asserts below
            # instead of hanging the run's exit.
            release.set()
            assert run.output == 1
            if cancel_outer:
                outer.cancel()
            # Only the enclosing scope's cancellation may interrupt the caller here. The flag is asserted after the exit,
            # so the test fails whether the end's cancellation escapes the run or the exit absorbs it.
            await anyio.lowlevel.checkpoint()
            resumed_after_end = True

    assert resumed_after_end is not cancel_outer
    assert outer.cancelled_caught == cancel_outer
    assert sorted(cancelled) == pending


async def test_end_sent_for_a_join_output_cancels_a_task_started_after_it():
    """Sending an `EndMarker` in place of a join's output ends the run and cancels the task an earlier join started.

    Both joins finalize in the same pass. The caller's code inside `graph.iter()` keeps running after the end.
    """
    g = GraphBuilder(output_type=str)
    release = Event()
    cancelled: list[list[int]] = []

    @g.step
    async def items(ctx: StepContext[None, None, None]) -> int:
        return 1

    @g.step
    async def left_branch(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs

    @g.step
    async def right_branch(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs

    # Both joins synchronize the same fork run, so the last branch to finish completes it for both.
    left = g.join(reduce_list_append, initial_factory=list[int], node_id='left', parent_fork_id='branches')
    right = g.join(reduce_list_append, initial_factory=list[int], node_id='right', parent_fork_id='branches')

    @g.step
    async def tail(ctx: StepContext[None, None, list[int]]) -> str:
        try:
            await release.wait()
        except anyio.get_cancelled_exc_class():
            cancelled.append(ctx.inputs)
            raise
        return 'tail'  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(items),
        g.edge_from(items).to(left_branch, right_branch, fork_id='branches'),
        g.edge_from(left_branch).to(left),
        g.edge_from(right_branch).to(right),
        g.edge_from(left, right).to(tail),
        g.edge_from(tail).to(g.end_node),
    )

    join_outputs = 0
    resumed_after_end = False
    with fail_after(READINESS_WAIT_TIMEOUT):
        async with g.build().iter() as run:
            async for batch in run:
                # The run ends on the `EndMarker` sent below, which `graph.iter()` doesn't yield back.
                assert not isinstance(batch, EndMarker)
                if any(task.node_id == tail.id for task in batch):
                    join_outputs += 1
                    if join_outputs == 2:
                        run.override_next(EndMarker('ended'))
            # A `tail` the end left running would finish once released, failing the asserts below.
            release.set()
            await anyio.lowlevel.checkpoint()
            resumed_after_end = True

    assert run.output == 'ended'
    assert resumed_after_end
    assert cancelled == [[1]]


async def test_task_started_after_the_run_ended_cancels_itself():
    """A task still scheduled when the run ends cancels itself once it starts, at its first checkpoint.

    Whether a task is scheduled or already running when the end arrives depends on scheduling, so this drives
    `_run_tracked_task` directly, as `test_tracked_task_send_after_sender_closed_is_swallowed` does.
    """
    g = GraphBuilder(output_type=int)
    ran = False

    @g.step
    async def produce(ctx: StepContext[None, None, None]) -> int:
        nonlocal ran
        await anyio.lowlevel.checkpoint()
        ran = True  # pragma: no cover
        return 42  # pragma: no cover

    g.add(g.edge_from(g.start_node).to(produce), g.edge_from(produce).to(g.end_node))
    graph = g.build()

    def next_task_id() -> TaskID:
        return TaskID('task:1')

    def next_node_run_id() -> NodeRunID:  # pragma: no cover
        return NodeRunID('node-run:0')

    async with create_task_group() as task_group:
        iterator = _GraphIterator(graph, None, None, task_group, next_node_run_id, next_task_id)
        iterator.ended = True
        task_group.start_soon(iterator._run_tracked_task, GraphTask(produce.id, None, (), next_task_id()))  # pyright: ignore[reportPrivateUsage]
        iterator.iter_stream_sender.close()
        iterator.iter_stream_receiver.close()

    assert not ran


async def test_map_non_iterable_raises_error():
    """Test that mapping a non-iterable raises RuntimeError."""
    g = GraphBuilder(state_type=ExecutionState, output_type=int)

    @g.step
    async def return_non_iterable(ctx: StepContext[ExecutionState, None, None]) -> int:
        return 42  # Not iterable!

    @g.step
    async def process_item(ctx: StepContext[ExecutionState, None, int]) -> int:
        return ctx.inputs  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(return_non_iterable),
        g.edge_from(return_non_iterable).map().to(process_item),  # pyright: ignore[reportAttributeAccessIssue, reportUnknownArgumentType, reportUnknownMemberType]  # purposely have a type error here
        g.edge_from(process_item).to(g.end_node),
    )

    graph = g.build()
    with pytest.raises(RuntimeError, match='Cannot map non-iterable value'):
        await graph.run(state=ExecutionState())


async def test_broadcast_marker_handling():
    """Test that BroadcastMarker is handled in paths"""
    g = GraphBuilder(state_type=ExecutionState, output_type=list[str])

    @g.step
    async def source(ctx: StepContext[ExecutionState, None, None]) -> str:
        return 'data'

    @g.step
    async def branch_a(ctx: StepContext[ExecutionState, None, str]) -> str:
        return f'{ctx.inputs}-A'

    @g.step
    async def branch_b(ctx: StepContext[ExecutionState, None, str]) -> str:
        return f'{ctx.inputs}-B'

    collect = g.join(reduce_list_append, initial_factory=list[str])

    g.add(
        g.edge_from(g.start_node).to(source),
        # Use multiple .to() destinations to create broadcast
        g.edge_from(source).to(branch_a, branch_b),
        g.edge_from(branch_a, branch_b).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=ExecutionState())
    assert sorted(result) == ['data-A', 'data-B']


async def test_nested_joins_with_different_fork_stacks():
    """Test nested joins with different fork stack depths"""
    g = GraphBuilder(state_type=ExecutionState, output_type=list[int])

    @g.step
    async def generate_outer(ctx: StepContext[ExecutionState, None, None]) -> list[int]:
        return [1, 2]

    @g.step
    async def generate_inner(ctx: StepContext[ExecutionState, None, int]) -> list[int]:
        return [ctx.inputs * 10, ctx.inputs * 20]

    @g.step
    async def process(ctx: StepContext[ExecutionState, None, int]) -> int:
        return ctx.inputs

    final_join = g.join(reduce_list_append, initial_factory=list[int])

    g.add(
        g.edge_from(g.start_node).to(generate_outer),
        g.edge_from(generate_outer).map().to(generate_inner),
        g.edge_from(generate_inner).map().to(process),
        g.edge_from(process).to(final_join),
        g.edge_from(final_join).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=ExecutionState())
    # Should have 4 total elements (2 outer * 2 inner each)
    assert len(result) == 4
    assert sorted(result) == [10, 20, 20, 40]


async def test_reduce_first_value_task_cancellation():
    """Test that ReduceFirstValue properly cancels sibling tasks"""
    import asyncio

    g = GraphBuilder(state_type=ExecutionState, output_type=str)

    @g.step
    async def generate(ctx: StepContext[ExecutionState, None, None]) -> list[int]:
        return [1, 2, 3, 4, 5]

    @g.step
    async def slow_process(ctx: StepContext[ExecutionState, None, int]) -> str:
        if ctx.inputs == 1:
            # First one completes quickly
            await asyncio.sleep(0.01)
        else:
            # Others take longer (should be cancelled)
            await asyncio.sleep(10)
        ctx.state.log.append(f'completed-{ctx.inputs}')
        return f'result-{ctx.inputs}'

    first_join = g.join(ReduceFirstValue[str](), initial='')

    g.add(
        g.edge_from(g.start_node).to(generate),
        g.edge_from(generate).map().to(slow_process),
        g.edge_from(slow_process).to(first_join),
        g.edge_from(first_join).to(g.end_node),
    )

    graph = g.build()
    state = ExecutionState()
    result = await graph.run(state=state)

    # Should get a result
    assert result is not None and result.startswith('result-')
    # Not all tasks should have completed due to cancellation
    assert len(state.log) < 5


async def test_empty_map_handling():
    """Test handling of mapping an empty iterable.

    Note: Empty maps with joins can be tricky and may need the downstream_join_id hint.
    This test documents expected behavior.
    """
    # Skipping this test as empty maps need special handling with downstream_join_id
    # The actual line coverage is achieved through other tests
    pass


async def test_complex_fork_stack_with_multiple_levels():
    """Test complex scenarios with multiple fork levels"""
    g = GraphBuilder(state_type=ExecutionState, output_type=list[int])

    @g.step
    async def level1(ctx: StepContext[ExecutionState, None, None]) -> list[int]:
        return [1, 2]

    @g.step
    async def level2(ctx: StepContext[ExecutionState, None, int]) -> list[int]:
        return [ctx.inputs * 10, ctx.inputs * 10 + 1]

    @g.step
    async def level3(ctx: StepContext[ExecutionState, None, int]) -> int:
        ctx.state.log.append(f'processing-{ctx.inputs}')
        return ctx.inputs

    collect = g.join(reduce_list_append, initial_factory=list[int])

    g.add(
        g.edge_from(g.start_node).to(level1),
        g.edge_from(level1).map().to(level2),
        g.edge_from(level2).map().to(level3),
        g.edge_from(level3).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    state = ExecutionState()
    result = await graph.run(state=state)

    # Should process 4 items total (2 from level1 * 2 from each level2)
    assert len(result) == 4
    assert sorted(result) == [10, 11, 20, 21]
    assert len(state.log) == 4


async def test_broadcast_with_immediate_join():
    """Test broadcast that immediately joins."""
    g = GraphBuilder(state_type=ExecutionState, output_type=list[int])

    @g.step
    async def source(ctx: StepContext[ExecutionState, None, None]) -> int:
        return 10

    @g.step
    async def path_a(ctx: StepContext[ExecutionState, None, int]) -> int:
        return ctx.inputs * 2

    @g.step
    async def path_b(ctx: StepContext[ExecutionState, None, int]) -> int:
        return ctx.inputs * 3

    @g.step
    async def path_c(ctx: StepContext[ExecutionState, None, int]) -> int:
        return ctx.inputs * 4

    collect = g.join(reduce_list_append, initial_factory=list[int])

    g.add(
        g.edge_from(g.start_node).to(source),
        # Multiple .to() destinations creates a broadcast
        g.edge_from(source).to(path_a, path_b, path_c),
        g.edge_from(path_a, path_b, path_c).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=ExecutionState())
    assert sorted(result) == [20, 30, 40]


async def test_implicit_broadcast_with_immediate_join():
    """Test broadcast that immediately joins by just manually adding multiple edges from a single node."""
    g = GraphBuilder(state_type=ExecutionState, output_type=list[int])

    @g.step
    async def source(ctx: StepContext[ExecutionState, None, None]) -> int:
        return 10

    @g.step
    async def path_a(ctx: StepContext[ExecutionState, None, int]) -> int:
        return ctx.inputs * 2

    @g.step
    async def path_b(ctx: StepContext[ExecutionState, None, int]) -> int:
        return ctx.inputs * 3

    @g.step
    async def path_c(ctx: StepContext[ExecutionState, None, int]) -> int:
        return ctx.inputs * 4

    collect = g.join(reduce_list_append, initial_factory=list[int])

    g.add(
        g.edge_from(g.start_node).to(source),
        # Multiple .to() destinations creates a broadcast
        g.edge_from(source).to(path_a),
        g.edge_from(source).to(path_b),
        g.edge_from(source).to(path_c),
        g.edge_from(path_a).to(collect),
        g.edge_from(path_b).to(collect),
        g.edge_from(path_c).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=ExecutionState())
    assert sorted(result) == [20, 30, 40]


async def test_mixed_sequential_and_parallel_execution():
    """Test graph with both sequential and parallel sections."""
    g = GraphBuilder(state_type=ExecutionState, output_type=str)

    @g.step
    async def step1(ctx: StepContext[ExecutionState, None, None]) -> int:
        ctx.state.log.append('step1')
        return 5

    @g.step
    async def step2(ctx: StepContext[ExecutionState, None, int]) -> list[int]:
        ctx.state.log.append('step2')
        return [ctx.inputs * 10, ctx.inputs * 20]

    @g.step
    async def parallel_step(ctx: StepContext[ExecutionState, None, int]) -> int:
        ctx.state.log.append(f'parallel-{ctx.inputs}')
        return ctx.inputs + 1

    @g.step
    async def step3(ctx: StepContext[ExecutionState, None, list[int]]) -> str:
        ctx.state.log.append('step3')
        return f'Result: {sum(ctx.inputs)}'

    collect = g.join(reduce_list_append, initial_factory=list[int])

    g.add(
        g.edge_from(g.start_node).to(step1),
        g.edge_from(step1).to(step2),
        g.edge_from(step2).map().to(parallel_step),
        g.edge_from(parallel_step).to(collect),
        g.edge_from(collect).to(step3),
        g.edge_from(step3).to(g.end_node),
    )

    graph = g.build()
    state = ExecutionState()
    result = await graph.run(state=state)

    assert 'step1' in state.log
    assert 'step2' in state.log
    assert 'parallel-50' in state.log
    assert 'parallel-100' in state.log
    assert 'step3' in state.log
    assert result == 'Result: 152'  # (50+1) + (100+1) = 152


async def test_multiple_sequential_joins():
    g = GraphBuilder(output_type=list[int])

    @g.step
    async def source(ctx: StepContext[None, None, None]) -> int:
        return 10

    @g.step
    async def add_one(ctx: StepContext[None, None, int]) -> list[int]:
        return [ctx.inputs + 1]

    @g.step
    async def add_two(ctx: StepContext[None, None, int]) -> list[int]:
        return [ctx.inputs + 2]

    @g.step
    async def add_three(ctx: StepContext[None, None, int]) -> list[int]:
        return [ctx.inputs + 3]

    collect = g.join(reduce_list_extend, initial_factory=list[int], parent_fork_id='source_fork', node_id='collect')
    mediator = g.join(reduce_list_extend, initial_factory=list[int], node_id='mediator')

    # Broadcasting: send the value from source to all three steps.
    # `add_three` goes first so `collect` has an active reducer before its intermediate join `mediator` does,
    # and `collect` must wait for `mediator` to be finalized first.
    g.add(
        g.edge_from(g.start_node).to(source),
        g.edge_from(source).to(add_three, add_one, add_two, fork_id='source_fork'),
        g.edge_from(add_one, add_two).to(mediator),
        g.edge_from(mediator).to(collect),
        g.edge_from(add_three).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run()
    assert sorted(result) == [11, 12, 13]


@pytest.mark.parametrize(
    'include_plain_producer, plain_result_first, skip_fan_result, expected',
    [
        pytest.param(False, False, False, [[10, 20, 30]], id='fan-only'),
        pytest.param(True, False, False, [[-1], [10, 20, 30]], id='mixed-producers'),
        pytest.param(True, False, True, [[-1]], id='discarded-fan-tail'),
        pytest.param(True, True, True, [[-1]], id='discarded-fan-tail-after-plain-result'),
    ],
)
async def test_join_with_fanned_producer(
    include_plain_producer: bool, plain_result_first: bool, skip_fan_result: bool, expected: list[list[int]]
):
    """A join waits for the fanned producer's tail, unless the caller discards it.

    With `plain_result_first`, the join receives the plain producer's result before the fan starts, so its
    reducer opens before the fan join's.
    """
    g = GraphBuilder(input_type=str, output_type=list[list[int]])
    fan_started = Event()
    merge_received = Event()
    execution_order: list[str] = []

    @g.step
    async def root(ctx: StepContext[None, None, str]) -> str:
        return ctx.inputs

    @g.step
    async def fan_prepare(ctx: StepContext[None, None, str]) -> list[int]:
        if plain_result_first:
            with fail_after(READINESS_WAIT_TIMEOUT):
                await merge_received.wait()
        fan_started.set()
        return [1, 2, 3]

    @g.step
    async def fan_unit(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs * 10

    fan_join = g.join(reduce_list_append, initial_factory=list[int], node_id='fan_join')

    @g.step
    async def fan_result(ctx: StepContext[None, None, list[int]]) -> list[int]:
        execution_order.append('fan_result')
        return sorted(ctx.inputs)

    def collect(current: list[list[int]], inputs: list[int]) -> list[list[int]]:
        merge_received.set()
        return reduce_list_append(current, inputs)

    merge = g.join(collect, initial_factory=list[list[int]], node_id='merge')

    @g.step
    async def downstream(ctx: StepContext[None, None, list[list[int]]]) -> list[list[int]]:
        execution_order.append('downstream')
        return ctx.inputs

    g.add_edge(g.start_node, root)
    g.add_edge(root, fan_prepare)
    if include_plain_producer:

        @g.step
        async def plain_producer(ctx: StepContext[None, None, str]) -> list[int]:
            if not plain_result_first:
                with fail_after(READINESS_WAIT_TIMEOUT):
                    await fan_started.wait()
            return [-1]

        g.add_edge(root, plain_producer)
        g.add_edge(plain_producer, merge)

    g.add_mapping_edge(fan_prepare, fan_unit, fork_id=ForkID('fan_fork'), downstream_join_id=JoinID('fan_join'))
    g.add_edge(fan_unit, fan_join)
    g.add_edge(fan_join, fan_result)
    g.add_edge(fan_result, merge)
    g.add_edge(merge, downstream)
    g.add_edge(downstream, g.end_node)

    with fail_after(READINESS_WAIT_TIMEOUT):
        async with g.build().iter(inputs='go') as run:
            async for batch in run:
                if (
                    skip_fan_result
                    and not isinstance(batch, EndMarker)
                    and any(task.node_id == fan_result.id for task in batch)
                ):
                    run.override_next([])

    result = run.output
    assert result is not None
    assert sorted(result) == expected
    assert execution_order == (['downstream'] if skip_fan_result else ['fan_result', 'downstream'])


@pytest.mark.parametrize('skip_step_3', [False, True])
async def test_join_dispatched_mid_run_feeds_downstream_join(skip_step_3: bool):
    """A join finalized while other steps are running hands its tasks to the caller before a downstream join is checked.

    Regression test for https://github.com/pydantic/pydantic-ai/issues/9629.
    """
    g = GraphBuilder(output_type=list[str])
    step_4_reduced = Event()
    step_5_started = Event()
    step_5_inputs: list[list[str]] = []

    def reduce_and_signal(current: list[str], inputs: str) -> list[str]:
        step_4_reduced.set()
        return reduce_list_append(current, inputs)

    @g.step
    async def step_1(ctx: StepContext[None, None, None]) -> str:
        await step_4_reduced.wait()
        return 'step_1'

    @g.step
    async def step_2(ctx: StepContext[None, None, None]) -> str:
        await step_4_reduced.wait()
        return 'step_2'

    @g.step
    async def step_4(ctx: StepContext[None, None, None]) -> str:
        return 'step_4'

    @g.step
    async def slow_unrelated_step(ctx: StepContext[None, None, None]) -> str:
        # Only finishes once `step_5` has started, so joins can't wait for this to complete.
        await step_5_started.wait()
        return 'slow_unrelated_step'

    @g.step
    async def step_3(ctx: StepContext[None, None, list[str]]) -> str:
        return 'step_3'

    @g.step
    async def step_5(ctx: StepContext[None, None, list[str]]) -> str:
        step_5_inputs.append(sorted(ctx.inputs))
        step_5_started.set()
        return 'step_5'

    join_1_2 = g.join(reduce_list_append, initial_factory=list[str])
    join_3_4 = g.join(reduce_and_signal, initial_factory=list[str])
    join_all = g.join(reduce_list_append, initial_factory=list[str])

    g.add(
        g.edge_from(g.start_node).to(step_1, step_2, step_4, slow_unrelated_step),
        g.edge_from(step_1, step_2).to(join_1_2),
        g.edge_from(join_1_2).to(step_3),
        g.edge_from(step_3, step_4).to(join_3_4),
        g.edge_from(join_3_4).to(step_5),
        g.edge_from(step_5, slow_unrelated_step).to(join_all),
        g.edge_from(join_all).to(g.end_node),
    )

    saw_step_3 = False
    with fail_after(READINESS_WAIT_TIMEOUT):
        async with g.build().iter() as run:
            async for batch in run:  # pragma: no branch
                if isinstance(batch, EndMarker):
                    break
                if any(task.node_id == step_3.id for task in batch):
                    saw_step_3 = True
                    if skip_step_3:
                        run.override_next([task for task in batch if task.node_id != step_3.id])

    assert saw_step_3
    assert step_5_inputs == ([['step_4']] if skip_step_3 else [['step_3', 'step_4']])
    assert run.output is not None
    assert sorted(run.output) == ['slow_unrelated_step', 'step_5']


@pytest.mark.parametrize('with_running_step', [False, True])
async def test_end_run_from_join_batch(with_running_step: bool):
    """The caller can end the run instead of executing the tasks of a join finalized mid-run."""
    g = GraphBuilder(output_type=list[str])
    never = Event()

    @g.step
    async def step_1(ctx: StepContext[None, None, None]) -> str:
        return 'step_1'

    @g.step
    async def step_2(ctx: StepContext[None, None, None]) -> str:
        return 'step_2'

    @g.step
    async def after_join(ctx: StepContext[None, None, list[str]]) -> str:
        raise AssertionError('should not run')  # pragma: no cover

    join = g.join(reduce_list_append, initial_factory=list[str])
    final_join = g.join(reduce_list_append, initial_factory=list[str])
    g.add(
        g.edge_from(step_1, step_2).to(join),
        g.edge_from(join).to(after_join),
    )
    if with_running_step:

        @g.step
        async def still_running(ctx: StepContext[None, None, None]) -> str:
            await never.wait()
            raise AssertionError('should be cancelled')  # pragma: no cover

        g.add(
            g.edge_from(g.start_node).to(step_1, step_2, still_running),
            g.edge_from(after_join, still_running).to(final_join),
        )
    else:
        g.add(
            g.edge_from(g.start_node).to(step_1, step_2),
            g.edge_from(after_join).to(final_join),
        )
    g.add(g.edge_from(final_join).to(g.end_node))

    with fail_after(READINESS_WAIT_TIMEOUT):
        async with g.build().iter() as run:
            async for batch in run:
                if not isinstance(batch, EndMarker) and any(task.node_id == after_join.id for task in batch):
                    run.override_next(EndMarker(['ended']))

    assert run.output == ['ended']


async def test_reduce_first_value_discards_cancelled_siblings_intermediate_joins():
    """When a join cancels its siblings, their partially reduced intermediate joins aren't finalized into it."""
    g = GraphBuilder(output_type=list[int])
    never = Event()

    @g.step
    async def outer(ctx: StepContext[None, None, None]) -> list[int]:
        return [1, 2]

    @g.step
    async def inner(ctx: StepContext[None, None, int]) -> list[int]:
        return [ctx.inputs * 10, ctx.inputs * 10 + 1]

    @g.step
    async def proc(ctx: StepContext[None, None, int]) -> int:
        if ctx.inputs == 21:
            await never.wait()
        return ctx.inputs

    inner_join = g.join(reduce_list_append, initial_factory=list[int], parent_fork_id='inner_map')
    first = g.join(ReduceFirstValue[list[int]](), initial_factory=list[int], parent_fork_id='outer_map')
    g.add(
        g.edge_from(g.start_node).to(outer),
        g.edge_from(outer).map(fork_id='outer_map').to(inner),
        g.edge_from(inner).map(fork_id='inner_map').to(proc),
        g.edge_from(proc).to(inner_join),
        g.edge_from(inner_join).to(first),
        g.edge_from(first).to(g.end_node),
    )

    with fail_after(READINESS_WAIT_TIMEOUT):
        result = await g.build().run()

    assert sorted(result) == [10, 11]


async def test_join_waits_for_async_iterable_map_to_finish_streaming():
    """A join whose parent fork is a map over an async iterable waits for every item, not just those streamed so far."""
    g = GraphBuilder(output_type=list[int])
    first_reduced = Event()

    def reduce_and_signal(current: list[int], inputs: int) -> list[int]:
        first_reduced.set()
        return reduce_list_append(current, inputs)

    @g.step
    async def generate(ctx: StepContext[None, None, None]) -> AsyncIterator[int]:
        async def items() -> AsyncIterator[int]:
            yield 1
            await first_reduced.wait()
            yield 2

        return items()

    @g.step
    async def process(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs

    collect = g.join(reduce_and_signal, initial_factory=list[int], parent_fork_id='items')
    g.add(
        g.edge_from(g.start_node).to(generate),
        g.edge_from(generate).map(fork_id='items').to(process),
        g.edge_from(process).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    with fail_after(READINESS_WAIT_TIMEOUT):
        result = await g.build().run()

    assert result == [1, 2]


@pytest.mark.parametrize('empty', [False, True])
async def test_join_finalizes_when_async_iterable_map_finishes_streaming(empty: bool):
    """A map's join fires as soon as its async iterable finishes streaming, even while an unrelated step is running."""
    g = GraphBuilder(output_type=list[str])
    reduced = Event()
    collected = Event()

    def reduce_and_signal(current: list[int], inputs: int) -> list[int]:
        reduced.set()
        return reduce_list_append(current, inputs)

    @g.step
    async def generate(ctx: StepContext[None, None, None]) -> AsyncIterator[int]:
        async def items() -> AsyncIterator[int]:
            if empty:
                return
            yield 1
            # Only finish streaming once the item has reached the join.
            await reduced.wait()

        return items()

    @g.step
    async def process(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs

    @g.step
    async def after_collect(ctx: StepContext[None, None, list[int]]) -> str:
        collected.set()
        return f'collected {ctx.inputs}'

    @g.step
    async def unrelated(ctx: StepContext[None, None, None]) -> str:
        # Only finishes once the join has fired, so the join can't wait for this to complete.
        await collected.wait()
        return 'unrelated'

    collect = g.join(reduce_and_signal, initial_factory=list[int], parent_fork_id='items')
    final = g.join(reduce_list_append, initial_factory=list[str])
    g.add(
        g.edge_from(g.start_node).to(generate, unrelated),
        g.edge_from(generate).map(fork_id='items', downstream_join_id=collect.id).to(process),
        g.edge_from(process).to(collect),
        g.edge_from(collect).to(after_collect),
        g.edge_from(after_collect, unrelated).to(final),
        g.edge_from(final).to(g.end_node),
    )

    with fail_after(READINESS_WAIT_TIMEOUT):
        result = await g.build().run()

    assert sorted(result) == ['collected []' if empty else 'collected [1]', 'unrelated']


@pytest.mark.parametrize('explicit_parent_fork', [False, True])
async def test_join_finalizes_when_map_over_empty_list_finishes(explicit_parent_fork: bool):
    """The join of a map over an empty list fires right away, even while an unrelated step is running."""
    g = GraphBuilder(output_type=list[str])
    collected = Event()

    @g.step
    async def generate(ctx: StepContext[None, None, None]) -> list[int]:
        return []

    @g.step
    async def process(ctx: StepContext[None, None, int]) -> int:
        raise AssertionError('an empty map dispatches no items')  # pragma: no cover

    @g.step
    async def after_collect(ctx: StepContext[None, None, list[int]]) -> str:
        collected.set()
        return f'collected {ctx.inputs}'

    @g.step
    async def unrelated(ctx: StepContext[None, None, None]) -> str:
        # Only finishes once the join has fired, so the join can't wait for this to complete.
        await collected.wait()
        return 'unrelated'

    collect = g.join(
        reduce_list_append, initial_factory=list[int], parent_fork_id='items' if explicit_parent_fork else None
    )
    final = g.join(reduce_list_append, initial_factory=list[str])
    g.add(
        g.edge_from(g.start_node).to(generate, unrelated),
        g.edge_from(generate).map(fork_id='items', downstream_join_id=collect.id).to(process),
        g.edge_from(process).to(collect),
        g.edge_from(collect).to(after_collect),
        g.edge_from(after_collect, unrelated).to(final),
        g.edge_from(final).to(g.end_node),
    )

    with fail_after(READINESS_WAIT_TIMEOUT):
        result = await g.build().run()

    assert sorted(result) == ['collected []', 'unrelated']


async def test_reduce_first_value_cancels_empty_map_before_its_join_fires():
    """A map over an empty list in a branch that `ReduceFirstValue` cancels doesn't fire its join mid-run."""
    g = GraphBuilder(output_type=str)

    @g.step
    async def first_branch(ctx: StepContext[None, None, None]) -> str:
        return 'first'

    @g.step
    async def generate(ctx: StepContext[None, None, None]) -> list[int]:
        return []

    @g.step
    async def process(ctx: StepContext[None, None, int]) -> int:
        raise AssertionError('an empty map dispatches no items')  # pragma: no cover

    @g.step
    async def after_collect(ctx: StepContext[None, None, list[int]]) -> str:
        raise AssertionError('the cancelled branch must not reach its join')  # pragma: no cover

    first = g.join(ReduceFirstValue[str](), initial='', parent_fork_id='branches')
    collect = g.join(reduce_list_append, initial_factory=list[int], parent_fork_id='items')
    g.add(
        g.edge_from(g.start_node).to(first_branch, generate, fork_id='branches'),
        g.edge_from(first_branch).to(first),
        g.edge_from(first).to(g.end_node),
        g.edge_from(generate).map(fork_id='items', downstream_join_id=collect.id).to(process),
        g.edge_from(process).to(collect),
        g.edge_from(collect).to(after_collect),
        g.edge_from(after_collect).to(g.end_node),
    )

    with fail_after(READINESS_WAIT_TIMEOUT):
        result = await g.build().run()

    assert result == 'first'


async def test_reduce_first_value_stops_async_iterable_map():
    """A join that cancels its siblings also stops the async-iterable map still streaming into its fork run."""
    g = GraphBuilder(output_type=int)
    never = Event()

    @g.step
    async def generate(ctx: StepContext[None, None, None]) -> AsyncIterator[int]:
        async def items() -> AsyncIterator[int]:
            yield 1
            await never.wait()
            raise AssertionError('should be cancelled')  # pragma: no cover

        return items()

    @g.step
    async def process(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs

    first = g.join(ReduceFirstValue[int](), initial=0, parent_fork_id='items')
    g.add(
        g.edge_from(g.start_node).to(generate),
        g.edge_from(generate).map(fork_id='items').to(process),
        g.edge_from(process).to(first),
        g.edge_from(first).to(g.end_node),
    )

    with fail_after(READINESS_WAIT_TIMEOUT):
        result = await g.build().run()

    assert result == 1


async def test_join_does_not_wait_for_other_async_iterable_map_runs():
    """A nested async-iterable map's join finalizes once its own run finishes streaming, not when sibling runs do."""
    g = GraphBuilder(output_type=list[list[int]])
    first_run_joined = Event()

    @g.step
    async def outer(ctx: StepContext[None, None, None]) -> list[int]:
        return [1, 2]

    @g.step
    async def generate(ctx: StepContext[None, None, int]) -> AsyncIterator[int]:
        n = ctx.inputs

        async def items() -> AsyncIterator[int]:
            yield n * 10
            if n == 2:
                # Keeps this run streaming until the other run's join has fired.
                await first_run_joined.wait()
            yield n * 10 + 1

        return items()

    @g.step
    async def process(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs

    @g.step
    async def after_inner_join(ctx: StepContext[None, None, list[int]]) -> list[int]:
        if 10 in ctx.inputs:
            first_run_joined.set()
        return sorted(ctx.inputs)

    inner_join = g.join(reduce_list_append, initial_factory=list[int], parent_fork_id='inner_map')
    outer_join = g.join(reduce_list_append, initial_factory=list[list[int]], parent_fork_id='outer_map')
    g.add(
        g.edge_from(g.start_node).to(outer),
        g.edge_from(outer).map(fork_id='outer_map').to(generate),
        g.edge_from(generate).map(fork_id='inner_map').to(process),
        g.edge_from(process).to(inner_join),
        g.edge_from(inner_join).to(after_inner_join),
        g.edge_from(after_inner_join).to(outer_join),
        g.edge_from(outer_join).to(g.end_node),
    )

    with fail_after(READINESS_WAIT_TIMEOUT):
        result = await g.build().run()

    assert sorted(result) == [[10, 11], [20, 21]]


async def test_nested_empty_map_join_feeds_outer_join():
    """The eagerly created join of an empty nested map still contributes its initial value to the outer join."""
    g = GraphBuilder(output_type=list[list[int]])

    @g.step
    async def outer(ctx: StepContext[None, None, None]) -> list[int]:
        return [1, 2]

    @g.step
    async def inner(ctx: StepContext[None, None, int]) -> list[int]:
        return [] if ctx.inputs == 2 else [ctx.inputs]

    @g.step
    async def process(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs

    inner_join = g.join(reduce_list_append, initial_factory=list[int], parent_fork_id='inner_map')
    outer_join = g.join(reduce_list_append, initial_factory=list[list[int]], parent_fork_id='outer_map')
    g.add(
        g.edge_from(g.start_node).to(outer),
        g.edge_from(outer).map(fork_id='outer_map').to(inner),
        g.edge_from(inner).map(fork_id='inner_map', downstream_join_id=inner_join.id).to(process),
        g.edge_from(process).to(inner_join),
        g.edge_from(inner_join).to(outer_join),
        g.edge_from(outer_join).to(g.end_node),
    )

    result = await g.build().run()

    assert sorted(result) == [[], [1]]


async def test_cancelled_child_fork_keeps_enclosing_run_intermediate_join():
    """A child fork cancelled by its join discards only the join states that fork run owns.

    `mid_join` is owned by the run of `outer_map`, so it also holds the results of the other items' child forks.
    """
    g = GraphBuilder(output_type=list[str])
    observed_mid: list[list[str]] = []
    left_reduced = {key: Event() for key in 'abc'}
    left_may_run = {key: Event() for key in 'abc'}
    left_may_run['a'].set()

    @g.step
    async def items(ctx: StepContext[None, None, None]) -> list[str]:
        return ['a', 'b', 'c']

    @g.step
    async def left(ctx: StepContext[None, None, str]) -> str:
        await left_may_run[ctx.inputs].wait()
        return f'left:{ctx.inputs}'

    @g.step
    async def right(ctx: StepContext[None, None, str]) -> str:
        await left_reduced[ctx.inputs].wait()
        if ctx.inputs != 'c':
            left_may_run[chr(ord(ctx.inputs) + 1)].set()
        return ('right:' if ctx.inputs == 'a' else 'skip:') + ctx.inputs

    def reduce_mid(current: list[str], inputs: str) -> list[str]:
        left_reduced[inputs[-1]].set()
        return [*current, inputs]

    @g.step
    async def mid(ctx: StepContext[None, None, list[str]]) -> str:
        observed_mid.append(sorted(ctx.inputs))
        return f'mid:{sorted(ctx.inputs)}'

    mid_join = g.join(reduce_mid, initial_factory=list[str], parent_fork_id='outer_map')
    first = g.join(ReduceFirstValue[str](), initial='', parent_fork_id='inner_bcast')
    final = g.join(reduce_list_append, initial_factory=list[str], parent_fork_id='outer_map')
    g.add(
        g.edge_from(g.start_node).to(items),
        g.edge_from(items).map(fork_id='outer_map').to(left, right, fork_id='inner_bcast'),
        g.edge_from(left).to(mid_join),
        g.edge_from(mid_join).to(mid),
        g.edge_from(mid, right).to(first),
        g.edge_from(first).to(final),
        g.edge_from(final).to(g.end_node),
    )

    with fail_after(READINESS_WAIT_TIMEOUT):
        result = await g.build().run()

    assert observed_mid == [['left:a', 'left:b', 'left:c']]
    assert sorted(result) == ["mid:['left:a', 'left:b', 'left:c']", 'right:a', 'skip:b', 'skip:c']


@pytest.mark.parametrize('second_map', [False, True])
async def test_join_finalizes_when_override_next_drops_every_map_item(second_map: bool):
    """Dropping every item task of a map completes its fork run, so its join finalizes with its initial value."""
    g = GraphBuilder(output_type=list[str])
    collected = Event()

    @g.step
    async def gen(ctx: StepContext[None, None, None]) -> list[int]:
        return [1]

    @g.step
    async def process(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs  # pragma: no cover

    @g.step
    async def after_collect(ctx: StepContext[None, None, list[int]]) -> str:
        collected.set()
        return f'collected {ctx.inputs}'

    collect = g.join(reduce_list_append, initial_factory=list[int], parent_fork_id='items')
    final = g.join(reduce_list_append, initial_factory=list[str])
    g.add(
        g.edge_from(g.start_node).to(gen),
        g.edge_from(gen).map(fork_id='items', downstream_join_id=collect.id).to(process),
        g.edge_from(process).to(collect),
        g.edge_from(collect).to(after_collect),
        g.edge_from(final).to(g.end_node),
    )
    if second_map:

        @g.step
        async def gen2(ctx: StepContext[None, None, None]) -> list[int]:
            return [7]

        @g.step
        async def process2(ctx: StepContext[None, None, int]) -> int:
            return ctx.inputs

        @g.step
        async def after_collect2(ctx: StepContext[None, None, list[int]]) -> str:
            await collected.wait()
            return f'collected2 {ctx.inputs}'

        collect2 = g.join(reduce_list_append, initial_factory=list[int], parent_fork_id='items2')
        g.add(
            g.edge_from(g.start_node).to(gen2),
            g.edge_from(gen2).map(fork_id='items2', downstream_join_id=collect2.id).to(process2),
            g.edge_from(process2).to(collect2),
            g.edge_from(collect2).to(after_collect2),
            g.edge_from(after_collect, after_collect2).to(final),
        )
        expected = ['collected []', 'collected2 [7]']
    else:

        @g.step
        async def waits_for_collect(ctx: StepContext[None, None, None]) -> str:
            await collected.wait()
            return 'done waiting'

        g.add(
            g.edge_from(g.start_node).to(waits_for_collect),
            g.edge_from(after_collect, waits_for_collect).to(final),
        )
        expected = ['collected []', 'done waiting']

    with fail_after(READINESS_WAIT_TIMEOUT):
        async with g.build().iter() as run:
            async for batch in run:
                if isinstance(batch, list) and any(task.node_id == 'process' for task in batch):
                    run.override_next([task for task in batch if task.node_id != 'process'])

    assert sorted(run.output or []) == expected


async def test_reduce_first_value_cancelled_map_does_not_fire_its_join():
    """A map cancelled by a sibling's `ReduceFirstValue` join discards its join instead of finalizing it."""
    g = GraphBuilder(output_type=list[str])
    never = Event()
    map_started = Event()

    @g.step
    async def a(ctx: StepContext[None, None, None]) -> str:
        await map_started.wait()
        return 'a'

    @g.step
    async def gen(ctx: StepContext[None, None, None]) -> list[int]:
        return [1, 2]

    @g.step
    async def process(ctx: StepContext[None, None, int]) -> int:
        map_started.set()
        await never.wait()
        return ctx.inputs  # pragma: no cover

    @g.step
    async def after_first(ctx: StepContext[None, None, str]) -> str:
        return f'first={ctx.inputs}'

    @g.step
    async def after_collect(ctx: StepContext[None, None, list[int]]) -> str:
        return f'collect={ctx.inputs}'  # pragma: no cover

    first = g.join(ReduceFirstValue[str](), initial='', parent_fork_id='race')
    collect = g.join(reduce_list_append, initial_factory=list[int], parent_fork_id='items')
    final = g.join(reduce_list_append, initial_factory=list[str])
    g.add(
        g.edge_from(g.start_node).to(a, gen, fork_id='race'),
        g.edge_from(a).to(first),
        g.edge_from(first).to(after_first),
        g.edge_from(gen).map(fork_id='items', downstream_join_id=collect.id).to(process),
        g.edge_from(process).to(collect),
        g.edge_from(collect).to(after_collect),
        g.edge_from(after_first, after_collect).to(final),
        g.edge_from(final).to(g.end_node),
    )

    with fail_after(READINESS_WAIT_TIMEOUT):
        result = await g.build().run()

    assert result == ['first=a']


async def test_independent_joins_finalize_while_other_tails_are_running():
    """Independent join tails can synchronize without blocking each other's finalization."""
    g = GraphBuilder(output_type=list[int])
    left_received = Event()
    right_received = Event()
    left_started = Event()
    right_started = Event()

    @g.step
    async def root(ctx: StepContext[None, None, None]) -> int:
        return 0

    @g.step
    async def producer(ctx: StepContext[None, None, int]) -> int:
        return 1

    @g.step
    async def gate(ctx: StepContext[None, None, int]) -> int:
        await left_received.wait()
        await right_received.wait()
        return 999

    def collect_left(current: list[int], inputs: int) -> list[int]:
        left_received.set()
        return reduce_list_append(current, inputs)

    def collect_right(current: list[int], inputs: int) -> list[int]:
        right_received.set()
        return reduce_list_append(current, inputs)

    left = g.join(collect_left, initial_factory=list[int], node_id='left')
    right = g.join(collect_right, initial_factory=list[int], node_id='right')

    @g.step
    async def tail_left(ctx: StepContext[None, None, list[int]]) -> int:
        left_started.set()
        await right_started.wait()
        return 10

    @g.step
    async def tail_right(ctx: StepContext[None, None, list[int]]) -> int:
        right_started.set()
        await left_started.wait()
        return 20

    merge = g.join(reduce_list_append, initial_factory=list[int], node_id='merge')
    g.add_edge(g.start_node, root)
    g.add_edge(root, producer)
    g.add_edge(root, gate)
    for source in (producer, gate):
        g.add_edge(source, left)
        g.add_edge(source, right)
    g.add_edge(left, tail_left)
    g.add_edge(right, tail_right)
    g.add_edge(tail_left, merge)
    g.add_edge(tail_right, merge)
    g.add_edge(merge, g.end_node)

    gate_discarded = False
    with fail_after(READINESS_WAIT_TIMEOUT):
        async with g.build().iter() as run:
            async for batch in run:
                if not isinstance(batch, EndMarker) and any(task.inputs == 999 for task in batch):
                    # Leave both joins ready in the same fallback pass, with no active tasks.
                    run.override_next([])
                    gate_discarded = True

    assert gate_discarded
    result = run.output
    assert result is not None
    assert sorted(result) == [10, 20]


async def test_early_termination_from_nested_generator():
    """Test that a generator wrapping an iteration can be terminated early."""
    g = GraphBuilder()
    g.add_edge(g.start_node, g.end_node)
    graph = g.build()

    async def stream_graph():
        async with graph.iter() as run:
            async for node in run:  # pragma: no branch
                yield node

    gen = stream_graph()
    async for _ in gen:  # pragma: no branch
        break
    await gen.aclose()


async def test_tracked_task_send_after_sender_closed_is_swallowed():
    """A node task whose `send` lands after the run's stream sender is closed must not crash the run.

    When a run is cancelled before reaching its end node, teardown closes
    `iter_stream_sender` while node tasks may still be in flight. An in-flight
    `send` to a closed sender raises `anyio.ClosedResourceError` (a closed
    *receiver* would instead raise `BrokenResourceError`); both are benign during
    teardown and must be swallowed rather than escape into the task group.

    The real-world trigger is a teardown race that can't be reproduced reliably
    through the public API, so this drives `_run_tracked_task` directly: closing
    the sender up front guarantees the deterministic equivalent of the race (the
    task finishing its `send` against an already-closed sender). Regression test
    for #6146; without the fix this leaks `ClosedResourceError` out of the group.
    """
    g = GraphBuilder(output_type=int)

    ran = False

    @g.step
    async def produce(ctx: StepContext[None, None, None]) -> int:
        nonlocal ran
        ran = True
        return 42

    g.add(
        g.edge_from(g.start_node).to(produce),
        g.edge_from(produce).to(g.end_node),
    )
    graph = g.build()

    next_task_id_counter = 0

    def next_task_id() -> TaskID:
        nonlocal next_task_id_counter
        next_task_id_counter += 1
        return TaskID(f'task:{next_task_id_counter}')

    def next_node_run_id() -> NodeRunID:  # pragma: no cover
        # Not reached for a single leaf step, but required to construct the iterator.
        return NodeRunID('node-run:0')

    async with create_task_group() as task_group:
        iterator = _GraphIterator(graph, None, None, task_group, next_node_run_id, next_task_id)
        # Simulate run teardown closing the streams while a node task is still in flight.
        # `send_nowait` checks the sender's own closed flag before the receiver's, so the
        # in-flight `send` raises `ClosedResourceError` (not `BrokenResourceError`) here.
        iterator.iter_stream_sender.close()
        iterator.iter_stream_receiver.close()
        task = GraphTask(produce.id, None, (), next_task_id())
        task_group.start_soon(iterator._run_tracked_task, task)  # pyright: ignore[reportPrivateUsage]

    # Reaching here means the task group exited cleanly; the `ClosedResourceError`
    # from the closed-sender `send` was swallowed instead of propagating.
    assert ran, 'the node task should have run and attempted to send its result'


def test_run_sync():
    """`Graph.run_sync` mirrors `Graph.run` from synchronous code."""
    g = GraphBuilder(input_type=int, output_type=int)

    @g.step
    async def increment(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs + 1

    @g.step
    async def double(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs * 2

    g.add(
        g.edge_from(g.start_node).to(increment),
        g.edge_from(increment).to(double),
        g.edge_from(double).to(g.end_node),
    )

    graph = g.build()
    # First call infers the name from the calling frame.
    assert graph.run_sync(inputs=3) == 8
    assert graph.name == 'graph'
    # Second call skips name inference because the name is already set.
    assert graph.run_sync(inputs=4) == 10
    assert graph.name == 'graph'


async def test_genuine_cancellation_preserves_cancelled_error():
    """Test that genuine cancellation with an in-flight stream node still surfaces CancelledError."""
    g = GraphBuilder(output_type=int)
    entered = anyio.Event()

    @g.stream()
    async def stream_never(ctx: StepContext[None, None, None]) -> AsyncIterator[int]:
        entered.set()
        await anyio.sleep_forever()
        yield 0  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(stream_never),
        # A stream node needs an outgoing edge for the graph runtime to wire up its
        # iterable; the generator below never yields, so no items ever flow through
        # this edge.
        g.edge_from(stream_never).map().to(g.end_node),
    )
    graph = g.build()

    async with create_task_group() as outer:

        async def run_graph():
            with pytest.raises(anyio.get_cancelled_exc_class()):
                async with graph.iter() as run:
                    async for _event in run:
                        pass

        outer.start_soon(run_graph)
        await entered.wait()
        outer.cancel_scope.cancel()


@pytest.mark.parametrize('close_sender', [False, True], ids=['closed-receiver', 'closed-sender'])
async def test_stream_error_during_teardown_is_swallowed(close_sender: bool):
    """Drive the task directly to deterministically reproduce the stream-closing teardown race."""
    entered = False

    async def failing_stream() -> AsyncIterator[int]:
        nonlocal entered
        entered = True
        raise ValueError('stream failed during teardown')
        yield 0  # pragma: no cover

    g = GraphBuilder(input_type=AsyncIterator[int], output_type=int)
    g.add(g.edge_from(g.start_node).map().to(g.end_node))
    graph = g.build()
    fork = next(node for node in graph.nodes.values() if isinstance(node, Fork))

    async with create_task_group() as task_group:
        iterator = _GraphIterator(graph, None, None, task_group, lambda: NodeRunID('run:1'), lambda: TaskID('task:1'))
        with iterator.iter_stream_sender:
            if close_sender:
                iterator.iter_stream_sender.close()
            iterator.iter_stream_receiver.close()
            task = GraphTask(fork.id, failing_stream(), (), TaskID('task:1'))
            await iterator._run_tracked_task(task)  # pyright: ignore[reportPrivateUsage]

    assert entered


@pytest.mark.parametrize('close_sender', [False, True], ids=['closed-receiver', 'closed-sender'])
async def test_stream_pulling_stops_when_send_fails_during_teardown(close_sender: bool):
    """A failed send during teardown stops the task pulling from the user's iterable."""
    pulls: list[int] = []

    async def recording_stream() -> AsyncIterator[int]:
        for item in (1, 2, 3):  # pragma: no branch
            pulls.append(item)
            yield item

    g = GraphBuilder(input_type=AsyncIterator[int], output_type=int)
    g.add(g.edge_from(g.start_node).map().to(g.end_node))
    graph = g.build()
    fork = next(node for node in graph.nodes.values() if isinstance(node, Fork))

    async with create_task_group() as task_group:
        iterator = _GraphIterator(graph, None, None, task_group, lambda: NodeRunID('run:1'), lambda: TaskID('task:1'))
        with iterator.iter_stream_sender:
            if close_sender:
                iterator.iter_stream_sender.close()
            iterator.iter_stream_receiver.close()
            task = GraphTask(fork.id, recording_stream(), (), TaskID('task:1'))
            await iterator._run_tracked_task(task)  # pyright: ignore[reportPrivateUsage]

    assert pulls == [1]
