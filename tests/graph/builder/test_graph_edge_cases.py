"""Additional edge case tests for graph execution to improve coverage."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Annotated, Literal, TypeVar

import pytest
from typing_extensions import TypeAliasType

from pydantic_graph import GraphBuilder, StepContext, TypeExpression
from pydantic_graph.join import ReduceFirstValue, ReducerContext, reduce_sum

from ..._inline_snapshot import snapshot


@dataclass
class MyState:
    value: int = 0


async def test_graph_repr():
    """Test that Graph.__repr__ returns a mermaid diagram."""
    g = GraphBuilder(state_type=MyState, output_type=int)

    @g.step
    async def simple_step(ctx: StepContext[MyState, None, None]) -> int:
        return 42  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(simple_step),
        g.edge_from(simple_step).to(g.end_node),
    )

    graph = g.build()
    graph_repr = repr(graph)

    # Replace the non-constant graph object id with a constant string:
    normalized_graph_repr = re.sub(hex(id(graph)), '0xGraphObjectId', graph_repr)

    assert normalized_graph_repr == snapshot("""\
<pydantic_graph.graph_builder.Graph object at 0xGraphObjectId
stateDiagram-v2
  simple_step

  [*] --> simple_step
  simple_step --> [*]
>\
""")


async def test_graph_render_with_title():
    """Test Graph.render method with title parameter."""
    g = GraphBuilder(state_type=MyState, output_type=int)

    @g.step
    async def simple_step(ctx: StepContext[MyState, None, None]) -> int:
        return 42  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(simple_step),
        g.edge_from(simple_step).to(g.end_node),
    )

    graph = g.build()
    rendered = graph.render(title='My Graph')
    assert rendered == snapshot("""\
---
title: My Graph
---
stateDiagram-v2
  simple_step

  [*] --> simple_step
  simple_step --> [*]\
""")


async def test_get_parent_fork_missing():
    """Test that get_parent_fork raises RuntimeError when join has no parent fork."""
    from pydantic_graph.id_types import JoinID, NodeID

    g = GraphBuilder(state_type=MyState, output_type=int)

    @g.step
    async def simple_step(ctx: StepContext[MyState, None, None]) -> int:
        return 42  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(simple_step),
        g.edge_from(simple_step).to(g.end_node),
    )

    graph = g.build()

    # Try to get a parent fork for a non-existent join
    fake_join_id = JoinID(NodeID('fake_join'))
    with pytest.raises(RuntimeError, match='not a join node'):
        graph.get_parent_fork(fake_join_id)


async def test_decision_no_matching_branch():
    """Test that decision raises RuntimeError when no branch matches."""
    g = GraphBuilder(state_type=MyState, output_type=str)

    @g.step
    async def return_unexpected(ctx: StepContext[MyState, None, None]) -> int:
        return 999

    @g.step
    async def handle_str(ctx: StepContext[MyState, None, str]) -> str:
        return f'Got: {ctx.inputs}'  # pragma: no cover

    # the purpose of this test is to test runtime behavior when you have this type failure, which is why
    # we suppress the type checker on the next line
    g.add(
        g.edge_from(g.start_node).to(return_unexpected),
        g.edge_from(return_unexpected).to(g.decision().branch(g.match(str).to(handle_str))),  # pyright: ignore[reportArgumentType]
        g.edge_from(handle_str).to(g.end_node),
    )

    graph = g.build()

    with pytest.raises(RuntimeError, match='No branch matched'):
        await graph.run(state=MyState())


async def test_map_non_iterable():
    """Test that mapping a non-iterable value raises RuntimeError."""
    g = GraphBuilder(state_type=MyState, output_type=int)

    @g.step
    async def return_non_iterable(ctx: StepContext[MyState, None, None]) -> int:
        return 42  # Not iterable!

    @g.step
    async def process_item(ctx: StepContext[MyState, None, int]) -> int:
        return ctx.inputs  # pragma: no cover

    sum_items = g.join(reduce_sum, initial=0)

    # This will fail at runtime because we're trying to map over a non-iterable
    # We suppress the type checker on the next line because we are testing behavior when you ignore the type error
    g.add(
        g.edge_from(g.start_node).to(return_non_iterable),
        g.edge_from(return_non_iterable).map().to(process_item),  # pyright: ignore[reportAttributeAccessIssue, reportUnknownArgumentType, reportUnknownMemberType]
        g.edge_from(process_item).to(sum_items),
        g.edge_from(sum_items).to(g.end_node),
    )

    graph = g.build()

    with pytest.raises(RuntimeError, match='Cannot map non-iterable'):
        await graph.run(state=MyState())


async def test_reducer_stop_iteration():
    """Test reducer that raises StopIteration to cancel concurrent tasks."""

    @dataclass
    class EarlyStopState:
        stopped: bool = False

    g = GraphBuilder(state_type=EarlyStopState, output_type=int)

    @g.step
    async def generate_numbers(ctx: StepContext[EarlyStopState, None, None]) -> list[int]:
        return [1, 2, 3, 4, 5]

    @g.step
    async def slow_process(ctx: StepContext[EarlyStopState, None, int]) -> int:
        # Simulate some processing
        return ctx.inputs * 2

    def get_early_stopping_reducer():
        count = 0

        def reduce(ctx: ReducerContext[EarlyStopState, object], current: int, inputs: int) -> int:
            nonlocal count
            count += 1
            current += inputs
            if count >= 2:
                ctx.state.stopped = True  # update the state so we can assert on it later
                ctx.cancel_sibling_tasks()
            return current

        return reduce

    stop_early = g.join(get_early_stopping_reducer(), initial=0)

    g.add(
        g.edge_from(g.start_node).to(generate_numbers),
        g.edge_from(generate_numbers).map().to(slow_process),
        g.edge_from(slow_process).to(stop_early),
        g.edge_from(stop_early).to(g.end_node),
    )

    graph = g.build()
    state = EarlyStopState()
    result = await graph.run(state=state)

    # Should have stopped early
    assert state.stopped
    # Result should be less than the full sum (2+4+6+8+10=30)
    # Actually, it should be less than the maximum of any two terms, (8+10=18)
    assert result <= 18


async def test_parallel_reducer_stop_iteration_explicit_fork_ids():
    """Test reducer that raises StopIteration to cancel concurrent tasks."""

    g = GraphBuilder(output_type=int)

    @g.step
    async def generate_numbers(ctx: StepContext[None, None, None]) -> list[int]:
        return [1, 1, 1, 1, 1]

    stop_early_1 = g.join(ReduceFirstValue[int](), initial=0, parent_fork_id='map_1')
    stop_early_2 = g.join(ReduceFirstValue[int](), initial=0, parent_fork_id='map_2')
    collect = g.join(reduce_sum, initial=0)

    g.add(
        g.edge_from(g.start_node).to(generate_numbers),
        g.edge_from(generate_numbers).broadcast(
            lambda b: [
                b.map(fork_id='map_1').transform(lambda ctx: ctx.inputs * 10).to(stop_early_1),
                b.map(fork_id='map_2').to(stop_early_2),
            ]
        ),
        g.edge_from(stop_early_1, stop_early_2).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run()

    # Result should be 11 because it should have stopped early on one input in the first fork and the *10 fork
    assert result == 11


async def test_parallel_reducer_stop_iteration_implicit_fork_ids():
    """Test reducer that raises StopIteration to cancel concurrent tasks."""

    g = GraphBuilder(output_type=int)

    @g.step
    async def generate_numbers(ctx: StepContext[None, None, None]) -> list[int]:
        return [1, 1, 1, 1, 1]

    stop_early_1 = g.join(ReduceFirstValue[int](), initial=0, preferred_parent_fork='closest')
    stop_early_2 = g.join(ReduceFirstValue[int](), initial=0, preferred_parent_fork='closest')
    collect = g.join(reduce_sum, initial=0)

    g.add(
        g.edge_from(g.start_node).to(generate_numbers),
        g.edge_from(generate_numbers).broadcast(
            lambda b: [
                b.map().transform(lambda ctx: ctx.inputs * 10).to(stop_early_1),
                b.map().to(stop_early_2),
            ]
        ),
        g.edge_from(stop_early_1, stop_early_2).to(collect),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run()

    # Result should be 11 because it should have stopped early on one input in the first fork and the *10 fork
    assert result == 11


async def test_empty_path_handling():
    """Test handling of empty paths in graph execution."""
    g = GraphBuilder(state_type=MyState, output_type=int)

    @g.step
    async def return_value(ctx: StepContext[MyState, None, None]) -> int:
        return 42

    # Just connect start to step to end - this should work fine
    g.add(
        g.edge_from(g.start_node).to(return_value),
        g.edge_from(return_value).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=MyState())
    assert result == 42


async def test_literal_branch_matching():
    """Test decision branch matching with Literal types."""
    g = GraphBuilder(state_type=MyState, output_type=str)

    @g.step
    async def choose_option(ctx: StepContext[MyState, None, None]) -> Literal['a', 'b', 'c']:
        return 'b'

    @g.step
    async def handle_a(ctx: StepContext[MyState, None, object]) -> str:
        return 'Chose A'  # pragma: no cover

    @g.step
    async def handle_b(ctx: StepContext[MyState, None, object]) -> str:
        return 'Chose B'

    @g.step
    async def handle_c(ctx: StepContext[MyState, None, object]) -> str:
        return 'Chose C'  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(choose_option),
        g.edge_from(choose_option).to(
            g.decision()
            .branch(g.match(TypeExpression[Literal['a']]).to(handle_a))
            .branch(g.match(TypeExpression[Literal['b']]).to(handle_b))
            .branch(g.match(TypeExpression[Literal['c']]).to(handle_c))
        ),
        g.edge_from(handle_a, handle_b, handle_c).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=MyState())
    assert result == 'Chose B'


class Level(IntEnum):
    LOW = 0
    HIGH = 1


class Kind(StrEnum):
    A = 'a'
    B = 'b'


@pytest.mark.parametrize(
    ('value', 'first', 'second', 'expected'),
    [
        pytest.param(1, TypeExpression[Literal[1]], TypeExpression[Literal[True]], 'first', id='int'),
        pytest.param(True, TypeExpression[Literal[1]], TypeExpression[Literal[True]], 'second', id='bool'),
        pytest.param(1, TypeExpression[Literal[True]], TypeExpression[Literal[1]], 'second', id='int-bool-first'),
        pytest.param(False, TypeExpression[Literal[0]], TypeExpression[Literal[False]], 'second', id='false'),
        pytest.param(0, TypeExpression[Literal[False]], TypeExpression[Literal[0]], 'second', id='zero-bool-first'),
        pytest.param(Level.HIGH, TypeExpression[Literal[True]], TypeExpression[Literal[1]], 'second', id='int-enum'),
        pytest.param(Kind.A, TypeExpression[Literal['a']], TypeExpression[Literal['b']], 'first', id='str-enum'),
    ],
)
async def test_literal_branch_matching_distinguishes_bool_and_int(
    value: object,
    first: type[TypeExpression[object]],
    second: type[TypeExpression[object]],
    expected: Literal['first', 'second'],
):
    """Test that Literal branches distinguish bool and int values in either branch order.

    Other equal values of a different type, like enum members, still match.
    """
    g = GraphBuilder(state_type=MyState, output_type=str)

    @g.step
    async def choose_option(ctx: StepContext[MyState, None, None]) -> object:
        return value

    @g.step
    async def handle_first(ctx: StepContext[MyState, None, object]) -> str:
        return 'first'

    @g.step
    async def handle_second(ctx: StepContext[MyState, None, object]) -> str:
        return 'second'

    g.add(
        g.edge_from(g.start_node).to(choose_option),
        g.edge_from(choose_option).to(
            g.decision().branch(g.match(first).to(handle_first)).branch(g.match(second).to(handle_second))
        ),
        g.edge_from(handle_first, handle_second).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=MyState())
    assert result == expected


LiteralAB = TypeAliasType('LiteralAB', Literal['a', 'b'])
LiteralABAlias = TypeAliasType('LiteralABAlias', LiteralAB)
MaybeLiteralA = TypeAliasType('MaybeLiteralA', Literal['a'] | None)
AnnotatedMaybeLiteralA = TypeAliasType('AnnotatedMaybeLiteralA', Annotated[Literal['a'] | None, 'meta'])
Missing = TypeAliasType('Missing', None)
T = TypeVar('T')
GenericListAlias = TypeAliasType('GenericListAlias', list[T], type_params=(T,))


@pytest.mark.parametrize(
    ('value', 'source', 'expected'),
    [
        pytest.param('a', TypeExpression[Literal['a', 'b']], 'first', id='bare-literal'),
        pytest.param('a', TypeExpression[Literal['a', 'b'] | None], 'first', id='union-with-literal'),
        pytest.param(None, TypeExpression[Literal['a', 'b'] | None], 'first', id='union-none-member'),
        pytest.param('c', TypeExpression[Literal['a', 'b'] | None], 'other', id='outside-union'),
        pytest.param('b', TypeExpression[Literal['a'] | Literal['b']], 'first', id='union-of-literals'),
        pytest.param(True, TypeExpression[Literal[True] | None], 'first', id='bool-in-union'),
        pytest.param(True, TypeExpression[Literal[1] | None], 'other', id='bool-vs-int-in-union'),
        pytest.param(1, TypeExpression[Literal[True] | None], 'other', id='int-vs-bool-in-union'),
        pytest.param(1, TypeExpression[Literal[1] | None], 'first', id='int-in-union'),
        pytest.param('a', TypeExpression[Annotated[Literal['a'], 'meta']], 'first', id='annotated-top-level'),
        pytest.param('a', TypeExpression[Annotated[Literal['a'], 'meta'] | None], 'first', id='annotated-member'),
        pytest.param(
            None, TypeExpression[Annotated[Literal['a'] | None, 'meta']], 'first', id='annotated-union-top-level'
        ),
        pytest.param('b', TypeExpression[LiteralAB], 'first', id='alias-top-level'),
        pytest.param('a', TypeExpression[LiteralAB | None], 'first', id='alias-member'),
        pytest.param(None, TypeExpression[LiteralAB | None], 'first', id='alias-member-none'),
        pytest.param('a', TypeExpression[AnnotatedMaybeLiteralA], 'first', id='alias-over-annotated'),
        pytest.param(None, TypeExpression[AnnotatedMaybeLiteralA], 'first', id='alias-over-annotated-none'),
        pytest.param('a', TypeExpression[LiteralABAlias], 'first', id='alias-of-alias'),
        pytest.param('a', TypeExpression[MaybeLiteralA | Literal['b']], 'first', id='alias-of-union-member'),
        pytest.param(None, TypeExpression[Literal['a'] | Missing], 'first', id='none-valued-alias-member'),
        pytest.param('b', TypeExpression[Literal['a'] | Missing], 'other', id='none-valued-alias-fall-through'),
        pytest.param(None, TypeExpression[Missing], 'first', id='none-valued-alias-top-level'),
        pytest.param('b', TypeExpression[Missing], 'other', id='none-valued-alias-top-level-miss'),
        pytest.param('a', TypeExpression[Literal['a'] | list[int]], 'first', id='matching-before-invalid-member'),
    ],
)
async def test_union_source_branch_matching(
    value: object,
    source: type[TypeExpression[object]],
    expected: Literal['first', 'other'],
):
    """Test that a union branch source matches per member, unwrapping `Annotated` and type aliases."""
    g = GraphBuilder(state_type=MyState, output_type=str)

    @g.step
    async def choose_option(ctx: StepContext[MyState, None, None]) -> object:
        return value

    @g.step
    async def handle_first(ctx: StepContext[MyState, None, object]) -> str:
        return 'first'

    @g.step
    async def handle_other(ctx: StepContext[MyState, None, object]) -> str:
        return 'other'

    g.add(
        g.edge_from(g.start_node).to(choose_option),
        g.edge_from(choose_option).to(
            g.decision().branch(g.match(source).to(handle_first)).branch(g.match(object).to(handle_other))
        ),
        g.edge_from(handle_first, handle_other).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=MyState())
    assert result == expected


async def test_decision_branch_invalid_source_raises():
    """Test that a source `isinstance` rejects, like a subscripted generic alias, raises at run time."""
    g = GraphBuilder(state_type=MyState, output_type=str)

    @g.step
    async def choose_option(ctx: StepContext[MyState, None, None]) -> list[int]:
        return [1]

    @g.step
    async def handle_first(ctx: StepContext[MyState, None, object]) -> str:
        return 'first'  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(choose_option),
        g.edge_from(choose_option).to(
            g.decision().branch(g.match(TypeExpression[GenericListAlias[int]]).to(handle_first))
        ),
        g.edge_from(handle_first).to(g.end_node),
    )

    graph = g.build()
    with pytest.raises(RuntimeError, match='is not a valid type'):
        await graph.run(state=MyState())


async def test_decision_branch_invalid_union_member_raises():
    """Test that a value reaching a union member `isinstance` rejects raises, naming that member."""
    g = GraphBuilder(state_type=MyState, output_type=str)

    @g.step
    async def choose_option(ctx: StepContext[MyState, None, None]) -> object:
        return 'b'

    @g.step
    async def handle_first(ctx: StepContext[MyState, None, object]) -> str:
        return 'first'  # pragma: no cover

    # The purpose of this test is the runtime behavior for an invalid member, so suppress the type checker.
    g.add(
        g.edge_from(g.start_node).to(choose_option),
        g.edge_from(choose_option).to(
            g.decision().branch(g.match(TypeExpression[Literal['a'] | list[int]]).to(handle_first))  # pyright: ignore[reportArgumentType]
        ),
        g.edge_from(handle_first).to(g.end_node),
    )

    graph = g.build()
    with pytest.raises(RuntimeError, match=r'Decision branch source list\[int\] is not a valid type'):
        await graph.run(state=MyState())


async def test_path_with_label_marker():
    """Test that LabelMarker in paths doesn't affect execution."""
    g = GraphBuilder(state_type=MyState, output_type=int)

    @g.step
    async def step_a(ctx: StepContext[MyState, None, None]) -> int:
        return 10

    @g.step
    async def step_b(ctx: StepContext[MyState, None, int]) -> int:
        return ctx.inputs * 2

    # Add labels to the path
    g.add(
        g.edge_from(g.start_node).label('start').to(step_a),
        g.edge_from(step_a).label('middle').to(step_b),
        g.edge_from(step_b).label('end').to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=MyState())
    assert result == 20


async def test_nested_reducers_with_prefix():
    """Test multiple active reducers where one is a prefix of another."""
    g = GraphBuilder(state_type=MyState, output_type=int)

    @g.step
    async def outer_list(ctx: StepContext[MyState, None, None]) -> list[list[int]]:
        return [[1, 2], [3, 4]]

    @g.step
    async def inner_process(ctx: StepContext[MyState, None, int]) -> int:
        return ctx.inputs * 2

    # Note: we use  the _most_ ancestral fork as the parent fork by default, which means that this join
    # actually will join all forks from the initial outer_list, therefore summing everything, rather
    # than _only_ summing the inner loops. If/when we add more control over the parent fork calculation, we can
    # test that it's possible to use separate logic for the inside vs. the outside.
    sum_join = g.join(reduce_sum, initial=0)

    # Create nested map operations
    g.add(
        g.edge_from(g.start_node).to(outer_list),
        g.edge_from(outer_list).map().map().to(inner_process),
        g.edge_from(inner_process).to(sum_join),
        g.edge_from(sum_join).to(g.end_node),
    )

    graph = g.build()
    result = await graph.run(state=MyState())
    # (1+2+3+4) * 2 = 20
    assert result == 20
    assert str(graph) == snapshot("""\
stateDiagram-v2
  outer_list
  state map <<fork>>
  state map_2 <<fork>>
  inner_process
  state reduce_sum <<join>>

  [*] --> outer_list
  outer_list --> map
  map --> map_2
  map_2 --> inner_process
  inner_process --> reduce_sum
  reduce_sum --> [*]\
""")


def _add_one(ctx: StepContext[None, None, int]) -> int:
    return ctx.inputs + 1


async def test_transform_chain_longer_than_recursion_limit():
    """A path with more items than the recursion limit runs.

    Not a VCR test: the graph runner makes no provider requests.
    """
    g = GraphBuilder(input_type=int, output_type=int)
    path = g.edge_from(g.start_node)
    for _ in range(1_100):
        path = path.transform(_add_one)
    g.add(path.to(g.end_node))

    assert await g.build().run(inputs=0) == 1_100


async def test_iter_transform_chain_longer_than_recursion_limit():
    """The `graph.iter()` driver walks a path with more items than the recursion limit.

    Not a VCR test: the graph runner makes no provider requests.
    """
    g = GraphBuilder(input_type=int, output_type=int)
    path = g.edge_from(g.start_node)
    for _ in range(1_100):
        path = path.transform(_add_one)
    g.add(path.to(g.end_node))

    async with g.build().iter(inputs=0) as graph_run:
        async for _event in graph_run:
            pass

    assert graph_run.output == 1_100


async def test_long_chain_of_labelled_transforms():
    """Several thousand transforms with labels mixed in apply in order, once each.

    Not a VCR test: the graph runner makes no provider requests.
    """
    g = GraphBuilder(input_type=int, output_type=bool)

    @g.step
    async def start(ctx: StepContext[None, None, int]) -> list[int]:
        return []

    def append_next(ctx: StepContext[None, None, list[int]]) -> list[int]:
        ctx.inputs.append(len(ctx.inputs))
        return ctx.inputs

    def is_counting(ctx: StepContext[None, None, list[int]]) -> bool:
        return ctx.inputs == list(range(3_000))

    path = g.edge_from(start)
    for index in range(3_000):
        path = path.label(f'item {index}').transform(append_next)
    g.add(
        g.edge_from(g.start_node).to(start),
        path.transform(is_counting).to(g.end_node),
    )

    assert await g.build().run(inputs=0) is True
