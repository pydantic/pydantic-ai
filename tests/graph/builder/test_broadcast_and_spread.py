"""Tests for broadcast (parallel) and map (fan-out) operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
from typing import Literal

import anyio
import pytest

from pydantic_graph import GraphBuilder, StepContext, TypeExpression
from pydantic_graph.graph_builder import EndMarker
from pydantic_graph.join import reduce_list_append, reduce_sum

from ..._inline_snapshot import snapshot


@dataclass
class CounterState:
    values: list[int] = field(default_factory=list[int])


async def test_broadcast_to_multiple_steps():
    """Test broadcasting the same data to multiple parallel steps."""
    g = GraphBuilder(state_type=CounterState, output_type=list[int])

    @g.step
    async def source(ctx: StepContext[CounterState, None, None]) -> int:
        return 10

    @g.step
    async def add_one(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs + 1

    @g.step
    async def add_two(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs + 2

    @g.step
    async def add_three(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs + 3

    collect = g.join(reduce_list_append, initial_factory=list[int])

    g.add(
        g.edge_from(g.start_node).to(source),
        g.edge_from(source).to(add_one, add_two, add_three),
        g.edge_from(add_one, add_two, add_three).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=CounterState())
    # Results can be in any order due to parallel execution
    assert sorted(result) == [11, 12, 13]


@pytest.mark.parametrize('separate_edges', [False, True])
async def test_broadcast_starts_branches_in_edge_order(separate_edges: bool):
    """Broadcast branch tasks are started in the order their destinations were added, not reversed.

    This asserts the task list `graph.iter()` yields rather than the order the steps begin running, which is up to
    the async backend's scheduler.
    """
    g = GraphBuilder(output_type=list[str])

    @g.step
    async def c(ctx: StepContext[None, None, None]) -> str:
        return 'c'

    @g.step
    async def a(ctx: StepContext[None, None, None]) -> str:
        return 'a'

    @g.step
    async def b(ctx: StepContext[None, None, None]) -> str:
        return 'b'

    collect = g.join(reduce_list_append, initial_factory=list[str])

    if separate_edges:
        g.add_edge(g.start_node, c)
        g.add_edge(g.start_node, a)
        g.add_edge(g.start_node, b)
    else:
        g.add(g.edge_from(g.start_node).to(c, a, b))
    g.add(
        g.edge_from(c, a, b).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    task_batches: list[list[str]] = []
    async with g.build().iter() as run:
        async for event in run:
            if not isinstance(event, EndMarker):
                task_batches.append([task.node_id for task in event])
    # The first batch is the broadcast fork itself; the second is its branches.
    assert task_batches[1] == ['c', 'a', 'b']


async def test_map_over_list():
    """Test mapping a list to process items in parallel."""
    g = GraphBuilder(state_type=CounterState, output_type=list[int])

    @g.step
    async def generate_list(ctx: StepContext[CounterState, None, None]) -> list[int]:
        return [1, 2, 3, 4, 5]

    @g.step
    async def square(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs * ctx.inputs

    collect = g.join(reduce_list_append, initial_factory=list[int])

    g.add_mapping_edge(generate_list, square)
    g.add(
        g.edge_from(g.start_node).to(generate_list),
        g.edge_from(square).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=CounterState())
    assert sorted(result) == [1, 4, 9, 16, 25]


async def test_map_with_labels():
    """Test map operation with labeled edges."""
    g = GraphBuilder(state_type=CounterState, output_type=list[str])

    @g.step
    async def generate_numbers(ctx: StepContext[CounterState, None, None]) -> list[int]:
        return [10, 20, 30]

    @g.step
    async def stringify(ctx: StepContext[CounterState, None, int]) -> str:
        return f'Value: {ctx.inputs}'

    collect = g.join(reduce_list_append, initial_factory=list[str])

    g.add_mapping_edge(
        generate_numbers,
        stringify,
        pre_map_label='before map',
        post_map_label='after map',
    )
    g.add(
        g.edge_from(g.start_node).to(generate_numbers),
        g.edge_from(stringify).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=CounterState())
    assert sorted(result) == ['Value: 10', 'Value: 20', 'Value: 30']


async def test_map_empty_list():
    """Test mapping an empty list."""
    g = GraphBuilder(state_type=CounterState, output_type=list[int])

    @g.step
    async def generate_empty(ctx: StepContext[CounterState, None, None]) -> list[int]:
        return []

    @g.step
    async def double(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs * 2  # pragma: no cover

    collect = g.join(reduce_list_append, initial_factory=list[int])

    g.add_mapping_edge(generate_empty, double, downstream_join_id=collect.id)
    g.add(
        g.edge_from(g.start_node).to(generate_empty),
        g.edge_from(double).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=CounterState())
    assert result == []


async def test_map_non_empty_list_with_downstream_join_id():
    """A non-empty map with `downstream_join_id` must fire the join once with the fully reduced value."""
    g = GraphBuilder(state_type=CounterState, output_type=list[int])

    @g.step
    async def produce(ctx: StepContext[CounterState, None, None]) -> list[int]:
        return [1, 2, 3]

    @g.step
    async def identity(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs

    collect = g.join(reduce_list_append, initial_factory=list[int])

    @g.step
    async def after_join(ctx: StepContext[CounterState, None, list[int]]) -> list[int]:
        ctx.state.values.append(len(ctx.inputs))
        return ctx.inputs

    g.add(g.edge_from(g.start_node).to(produce))
    g.add_mapping_edge(produce, identity, downstream_join_id=collect.id)
    g.add(
        g.edge_from(identity).to(collect),
        g.edge_from(collect).to(after_join),
        g.edge_from(after_join).to(g.end_node),
    )

    graph = g.build()
    state = CounterState()
    result = await graph.run(state=state)
    assert sorted(result) == [1, 2, 3]
    # `after_join` fired exactly once, with the fully reduced list
    assert state.values == [3]


async def test_parallel_maps_with_downstream_join_id():
    """Two independent map-and-join pipelines running in parallel, each with its own `downstream_join_id`.

    Each join uses `preferred_parent_fork='closest'` so its reducer is keyed to its own map's fork run
    rather than to the shared upstream broadcast; the two reducers therefore have distinct fork run ids and
    can be active at the same time. When that happens, completing a task in one pipeline triggers a
    completion check that encounters the *other* pipeline's reducer, whose parent fork run is absent from
    the completing task's fork stack. That reducer must simply be skipped, and both pipelines must still
    reduce correctly.

    The two events force the completion order `a[0]` then `b` then `a[1]`, so pipeline A's reducer
    is still active (awaiting its second item) when pipeline B's item completes — the only situation in
    which the completion check sees a reducer keyed to a fork run outside the completing task's stack.
    """
    g = GraphBuilder(state_type=CounterState, output_type=list[list[int]])

    a_started = anyio.Event()
    b_done = anyio.Event()

    @g.step
    async def seed(ctx: StepContext[CounterState, None, None]) -> int:
        return 0

    @g.step
    async def produce_a(ctx: StepContext[CounterState, None, int]) -> list[int]:
        return [1, 2]

    @g.step
    async def produce_b(ctx: StepContext[CounterState, None, int]) -> list[int]:
        return [3]

    @g.step
    async def identity_a(ctx: StepContext[CounterState, None, int]) -> int:
        if ctx.inputs == 1:
            a_started.set()  # pipeline A's reducer is about to be created
        else:
            await b_done.wait()  # hold A's second item until pipeline B has completed
        return ctx.inputs

    @g.step
    async def identity_b(ctx: StepContext[CounterState, None, int]) -> int:
        await a_started.wait()  # let pipeline A's reducer come into existence first
        b_done.set()
        return ctx.inputs

    join_a = g.join(reduce_list_append, initial_factory=list[int], preferred_parent_fork='closest')
    join_b = g.join(reduce_list_append, initial_factory=list[int], preferred_parent_fork='closest')
    combine = g.join(reduce_list_append, initial_factory=list[list[int]])

    @g.step
    async def emit_a(ctx: StepContext[CounterState, None, list[int]]) -> list[int]:
        return sorted(ctx.inputs)

    @g.step
    async def emit_b(ctx: StepContext[CounterState, None, list[int]]) -> list[int]:
        return sorted(ctx.inputs)

    g.add(
        g.edge_from(g.start_node).to(seed),
        g.edge_from(seed).to(produce_a, produce_b),
    )
    g.add_mapping_edge(produce_a, identity_a, downstream_join_id=join_a.id)
    g.add_mapping_edge(produce_b, identity_b, downstream_join_id=join_b.id)
    g.add(
        g.edge_from(identity_a).to(join_a),
        g.edge_from(identity_b).to(join_b),
        g.edge_from(join_a).to(emit_a),
        g.edge_from(join_b).to(emit_b),
        g.edge_from(emit_a).to(combine),
        g.edge_from(emit_b).to(combine),
        g.edge_from(combine).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=CounterState())
    assert sorted(result) == [[1, 2], [3]]


async def test_nested_maps_initialize_downstream_join_once_per_run():
    """Nested maps feeding one join initialize its state once per run, so a stateful factory advances once.

    Each inner map used to build its own initial value before the reducer key was looked up, discarding every
    initial value after the first and leaving the factory advanced further than the join's state.
    """
    g = GraphBuilder(input_type=list[list[int]], output_type=int)
    seeds = count(100)
    total = g.join(reduce_sum, initial_factory=seeds.__next__, parent_fork_id='batches')
    fired: list[int] = []

    @g.step
    async def record(ctx: StepContext[None, None, int]) -> int:
        fired.append(ctx.inputs)
        return ctx.inputs

    g.add(
        g.edge_from(g.start_node).map(fork_id='batches').map(downstream_join_id=total.id).to(total),
        g.edge_from(total).to(record),
        g.edge_from(record).to(g.end_node),
    )
    graph = g.build()

    # Three inner maps run, but only one initial value is used: 100 + 1 + 2
    assert await graph.run(inputs=[[1], [], [2]]) == 103
    assert fired == [103]
    # The second run starts from the next initial value rather than one the first run discarded
    assert await graph.run(inputs=[[], []]) == 101
    assert fired == [103, 101]


@pytest.mark.parametrize(
    ('shape', 'inputs', 'message'),
    [
        pytest.param(
            'nested-map',
            'items',
            snapshot(
                "Join 'outer' has parent fork 'inner_map', but no run of 'inner_map' encloses this point of the run: the enclosing forks are ['__start__', 'outer_map']. Set the join's `parent_fork_id` to a fork whose run encloses every item that reaches the join. If a map sets `downstream_join_id='outer'`, that run must also enclose the map's items, or the map's `downstream_join_id` must name a join whose parent fork's run does."
            ),
            id='nested-map-items',
        ),
        pytest.param(
            'nested-map',
            'empty',
            snapshot(
                "Join 'outer' has parent fork 'inner_map', but no run of 'inner_map' encloses this point of the run: the enclosing forks are ['__start__', 'outer_map']. Set the join's `parent_fork_id` to a fork whose run encloses every item that reaches the join. If a map sets `downstream_join_id='outer'`, that run must also enclose the map's items, or the map's `downstream_join_id` must name a join whose parent fork's run does."
            ),
            id='nested-map-empty',
        ),
        pytest.param(
            'sibling-map',
            'items',
            snapshot(
                "Join 'join_b' has parent fork 'map_b', but no run of 'map_b' encloses this point of the run: the enclosing forks are ['__start__', 'broadcast', 'map_a']. Set the join's `parent_fork_id` to a fork whose run encloses every item that reaches the join. If a map sets `downstream_join_id='join_b'`, that run must also enclose the map's items, or the map's `downstream_join_id` must name a join whose parent fork's run does."
            ),
            id='sibling-map-items',
        ),
        pytest.param(
            'sibling-map',
            'empty',
            snapshot(
                "Join 'join_b' has parent fork 'map_b', but no run of 'map_b' encloses this point of the run: the enclosing forks are ['__start__', 'broadcast', 'map_a']. Set the join's `parent_fork_id` to a fork whose run encloses every item that reaches the join. If a map sets `downstream_join_id='join_b'`, that run must also enclose the map's items, or the map's `downstream_join_id` must name a join whose parent fork's run does."
            ),
            id='sibling-map-empty',
        ),
        pytest.param(
            'explicit-parent-fork',
            'items',
            snapshot(
                "Join 'join_b' has parent fork 'map_a', but no run of 'map_a' encloses this point of the run: the enclosing forks are ['__start__', 'broadcast', 'map_b']. Set the join's `parent_fork_id` to a fork whose run encloses every item that reaches the join. If a map sets `downstream_join_id='join_b'`, that run must also enclose the map's items, or the map's `downstream_join_id` must name a join whose parent fork's run does."
            ),
            id='explicit-parent-fork-items',
        ),
    ],
)
async def test_join_with_parent_fork_not_enclosing_raises(
    shape: Literal['nested-map', 'sibling-map', 'explicit-parent-fork'],
    inputs: Literal['items', 'empty'],
    message: str,
):
    """A run raises when it reaches a join state that no run of the join's parent fork encloses.

    A map with `downstream_join_id` creates the join's state under the run of the join's parent fork, before it
    handles any item. When that parent fork is a map nested below it (`nested-map`) or a map on a parallel branch
    (`sibling-map`), no run of it encloses the map, so the map raises whether or not the iterable is empty. A join
    whose `parent_fork_id` names a map on a parallel branch (`explicit-parent-fork`) raises the same way when an item
    reaches it; with an empty iterable no item does.
    """
    if shape == 'nested-map':
        g = GraphBuilder(input_type=list[list[int]], output_type=list[list[int]])

        @g.step
        async def leaf(ctx: StepContext[None, None, int]) -> int:
            return ctx.inputs  # pragma: no cover

        inner = g.join(reduce_list_append, initial_factory=list[int], node_id='inner', preferred_parent_fork='closest')
        outer = g.join(
            reduce_list_append, initial_factory=list[list[int]], node_id='outer', preferred_parent_fork='closest'
        )
        g.add(
            g.edge_from(g.start_node)
            .map(fork_id='outer_map', downstream_join_id=outer.id)
            .map(fork_id='inner_map')
            .to(leaf),
            g.edge_from(leaf).to(inner),
            g.edge_from(inner).to(outer),
            g.edge_from(outer).to(g.end_node),
        )
        run = g.build().run(inputs=[[1]] if inputs == 'items' else [])
    elif shape == 'sibling-map':
        g = GraphBuilder(input_type=list[int], output_type=list[list[int]])

        @g.step
        async def leaf_a(ctx: StepContext[None, None, int]) -> int:
            return ctx.inputs  # pragma: no cover

        @g.step
        async def leaf_b(ctx: StepContext[None, None, int]) -> int:
            return ctx.inputs  # pragma: no cover

        join_a = g.join(
            reduce_list_append, initial_factory=list[int], node_id='join_a', preferred_parent_fork='closest'
        )
        join_b = g.join(
            reduce_list_append, initial_factory=list[int], node_id='join_b', preferred_parent_fork='closest'
        )
        collect = g.join(reduce_list_append, initial_factory=list[list[int]])
        g.add(
            g.edge_from(g.start_node).broadcast(
                lambda b: [
                    b.map(fork_id='map_a', downstream_join_id=join_b.id).to(leaf_a),
                    b.map(fork_id='map_b').to(leaf_b),
                ],
                fork_id='broadcast',
            ),
            g.edge_from(leaf_a).to(join_a),
            g.edge_from(leaf_b).to(join_b),
            g.edge_from(join_a, join_b).to(collect),
            g.edge_from(collect).to(g.end_node),
        )
        run = g.build().run(inputs=[1] if inputs == 'items' else [])
    else:
        g = GraphBuilder(input_type=list[int], output_type=list[list[int]])
        join_a = g.join(
            reduce_list_append, initial_factory=list[int], node_id='join_a', preferred_parent_fork='closest'
        )
        join_b = g.join(reduce_list_append, initial_factory=list[int], node_id='join_b', parent_fork_id='map_a')
        collect = g.join(reduce_list_append, initial_factory=list[list[int]])
        g.add(
            g.edge_from(g.start_node).broadcast(
                lambda b: [b.map(fork_id='map_a').to(join_a), b.map(fork_id='map_b').to(join_b)],
                fork_id='broadcast',
            ),
            g.edge_from(join_a, join_b).to(collect),
            g.edge_from(collect).to(g.end_node),
        )
        run = g.build().run(inputs=[1, 2])

    with pytest.raises(RuntimeError) as exc_info:
        await run
    assert str(exc_info.value) == message


async def test_join_with_parent_fork_not_enclosing_on_skipped_branch():
    """A graph whose map's `downstream_join_id` join has a parent fork that does not enclose the map still builds.

    Only a run that reaches the map raises, so a run that takes another decision branch returns its output.
    """
    g = GraphBuilder(input_type=int, output_type=str)

    @g.step
    async def produce(ctx: StepContext[None, None, int]) -> list[list[int]]:
        return [[ctx.inputs]]  # pragma: no cover

    @g.step
    async def leaf(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs  # pragma: no cover

    @g.step
    async def summarize(ctx: StepContext[None, None, list[list[int]]]) -> str:
        return str(ctx.inputs)  # pragma: no cover

    @g.step
    async def skip(ctx: StepContext[None, None, int]) -> str:
        return f'skipped the map for {ctx.inputs}'

    inner = g.join(reduce_list_append, initial_factory=list[int], preferred_parent_fork='closest')
    outer = g.join(reduce_list_append, initial_factory=list[list[int]], preferred_parent_fork='closest')
    g.add(
        g.edge_from(g.start_node).to(
            g.decision()
            .branch(g.match(TypeExpression[int], matches=lambda x: x > 0).to(produce))
            .branch(g.match(TypeExpression[int]).to(skip))
        ),
        g.edge_from(produce).map(downstream_join_id=outer.id).map().to(leaf),
        g.edge_from(leaf).to(inner),
        g.edge_from(inner).to(outer),
        g.edge_from(outer).to(summarize),
        g.edge_from(summarize, skip).to(g.end_node),
    )

    assert await g.build().run(inputs=0) == 'skipped the map for 0'


async def test_nested_broadcasts():
    """Test nested broadcast operations."""
    g = GraphBuilder(state_type=CounterState, output_type=list[int])

    @g.step
    async def start_value(ctx: StepContext[CounterState, None, None]) -> int:
        return 5

    @g.step
    async def path_a1(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs + 1

    @g.step
    async def path_a2(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs + 10

    @g.step
    async def path_b1(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs * 2

    @g.step
    async def path_b2(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs * 3

    collect = g.join(reduce_list_append, initial_factory=list[int])

    g.add(
        g.edge_from(g.start_node).to(start_value),
        g.edge_from(start_value).to(path_a1, path_b1),
        g.edge_from(path_a1).to(path_a2),
        g.edge_from(path_b1).to(path_b2),
        g.edge_from(path_a2, path_b2).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=CounterState())
    # path_a: 5 + 1 + 10 = 16
    # path_b: 5 * 2 * 3 = 30
    assert sorted(result) == [16, 30]


@pytest.mark.parametrize(
    ('preferred_parent_fork', 'expected_groups'),
    [('farthest', [[11, 12, 21, 22]]), ('closest', [[11, 12], [21, 22]])],
)
async def test_map_then_broadcast(
    preferred_parent_fork: Literal['farthest', 'closest'], expected_groups: list[list[int]]
):
    """Test mapping followed by broadcasting from each map item.

    A join of the broadcast's branches that prefers its closest parent fork joins per map item: the broadcast under
    the map counts as a parent fork.
    """
    g = GraphBuilder(state_type=CounterState, output_type=list[list[int]])

    @g.step
    async def generate_list(ctx: StepContext[CounterState, None, None]) -> list[int]:
        return [10, 20]

    @g.step
    async def add_one(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs + 1

    @g.step
    async def add_two(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs + 2

    collect = g.join(reduce_list_append, initial_factory=list[int], preferred_parent_fork=preferred_parent_fork)
    regroup = g.join(reduce_list_append, initial_factory=list[list[int]])

    g.add(
        g.edge_from(g.start_node).to(generate_list),
        g.edge_from(generate_list).map().to(add_one, add_two),
        g.edge_from(add_one, add_two).to(collect),
        g.edge_from(collect).to(regroup),
        g.edge_from(regroup).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=CounterState())
    # From 10: 11, 12
    # From 20: 21, 22
    assert sorted(sorted(group) for group in result) == expected_groups


async def test_multiple_sequential_maps():
    """Test multiple sequential map operations."""
    g = GraphBuilder(state_type=CounterState, output_type=list[str])

    @g.step
    async def generate_pairs(ctx: StepContext[CounterState, None, None]) -> list[tuple[int, int]]:
        return [(1, 2), (3, 4)]

    @g.step
    async def unpack_pair(ctx: StepContext[CounterState, None, tuple[int, int]]) -> list[int]:
        return [ctx.inputs[0], ctx.inputs[1]]

    @g.step
    async def stringify(ctx: StepContext[CounterState, None, int]) -> str:
        return f'num:{ctx.inputs}'

    collect = g.join(reduce_list_append, initial_factory=list[str])

    g.add(
        g.edge_from(g.start_node).to(generate_pairs),
        g.edge_from(generate_pairs).map().to(unpack_pair),
        g.edge_from(unpack_pair).map().to(stringify),
        g.edge_from(stringify).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=CounterState())
    assert sorted(result) == ['num:1', 'num:2', 'num:3', 'num:4']


async def test_broadcast_with_different_outputs():
    """Test that broadcasts can produce different types of outputs."""
    g = GraphBuilder(state_type=CounterState, output_type=list[int | str])

    @g.step
    async def source(ctx: StepContext[CounterState, None, None]) -> int:
        return 42

    @g.step
    async def return_int(ctx: StepContext[CounterState, None, int]) -> int:
        return ctx.inputs

    @g.step
    async def return_str(ctx: StepContext[CounterState, None, int]) -> str:
        return str(ctx.inputs)

    collect = g.join(reduce_list_append, initial_factory=list[int | str])

    g.add(
        g.edge_from(g.start_node).to(source),
        g.edge_from(source).to(return_int, return_str),
        g.edge_from(return_int, return_str).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=CounterState())
    # Order may vary
    assert set(result) == {42, '42'}


@pytest.mark.parametrize('builder', ['edge', 'decision'])
async def test_steps_before_callback_broadcast_run_once(builder: Literal['edge', 'decision']):
    """Steps before a callback broadcast run once, before the fork, as with `.to(a, b)`.

    The transform changes the value's type, so running it again inside a branch would raise. The callback
    also nests a second broadcast, which must not repeat the transform either.

    Not a VCR test: `pydantic_graph` makes no provider requests.
    """
    g = GraphBuilder(input_type=int, output_type=list[str])
    calls: list[int] = []

    def shared(ctx: StepContext[None, None, int]) -> str:
        calls.append(ctx.inputs)
        return str(ctx.inputs + 1)

    @g.step
    async def left(ctx: StepContext[None, None, str]) -> str:
        return f'left {ctx.inputs}'

    @g.step
    async def right(ctx: StepContext[None, None, str]) -> str:
        return f'right {ctx.inputs}'

    @g.step
    async def other(ctx: StepContext[None, None, str]) -> str:
        return f'other {ctx.inputs}'

    collect = g.join(reduce_list_append, initial_factory=list[str])
    if builder == 'edge':
        entry = (
            g.edge_from(g.start_node)
            .transform(shared)
            .broadcast(
                lambda b: [
                    b.transform(lambda ctx: f'{ctx.inputs}!').to(left),
                    b.broadcast(lambda c: [c.to(right), c.to(other)]),
                ]
            )
        )
    else:
        entry = g.edge_from(g.start_node).to(
            g.decision().branch(
                g.match(int)
                .transform(shared)
                .broadcast(
                    lambda b: [
                        b.transform(lambda ctx: f'{ctx.inputs}!').to(left),
                        b.broadcast(lambda c: [c.to(right), c.to(other)]),
                    ]
                )
            )
        )
    g.add(entry, g.edge_from(left, right, other).to(collect), g.edge_from(collect).to(g.end_node))

    result = await g.build().run(inputs=10)

    assert sorted(result) == ['left 11!', 'other 11', 'right 11']
    assert calls == [10]


@pytest.mark.parametrize(
    'inputs,downstream_join,expected',
    [
        ([1, 2], False, ['left 1', 'left 2', 'right 1', 'right 2']),
        ([1, 2], True, ['left 1', 'left 2', 'right 1', 'right 2']),
        ([], True, []),
    ],
)
@pytest.mark.parametrize('builder', ['edge', 'decision'])
async def test_map_then_callback_broadcast(
    builder: Literal['edge', 'decision'], inputs: list[int], downstream_join: bool, expected: list[str]
):
    """`.map().broadcast(callback)` maps once and then forks each item, like `.map().to(a, b)`.

    Not a VCR test: `pydantic_graph` makes no provider requests.
    """
    results: list[list[str]] = []
    for use_callback in (True, False):
        g = GraphBuilder(input_type=list[int], output_type=list[str])

        @g.step
        async def left(ctx: StepContext[None, None, int]) -> str:
            return f'left {ctx.inputs}'

        @g.step
        async def right(ctx: StepContext[None, None, int]) -> str:
            return f'right {ctx.inputs}'

        collect = g.join(reduce_list_append, initial_factory=list[str])
        join_id = collect.id if downstream_join else None
        if builder == 'edge':
            mapped = g.edge_from(g.start_node).map(downstream_join_id=join_id)
            entry = mapped.broadcast(lambda b: [b.to(left), b.to(right)]) if use_callback else mapped.to(left, right)
        else:
            branch = g.match(TypeExpression[list[int]], matches=lambda _: True).map(downstream_join_id=join_id)
            entry = g.edge_from(g.start_node).to(
                g.decision().branch(
                    branch.broadcast(lambda b: [b.to(left), b.to(right)]) if use_callback else branch.to(left, right)
                )
            )
        g.add(entry, g.edge_from(left, right).to(collect), g.edge_from(collect).to(g.end_node))

        results.append(await g.build().run(inputs=inputs))

    assert results[0] == results[1]
    assert sorted(results[0]) == expected
