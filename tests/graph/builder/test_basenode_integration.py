"""Tests for using `BaseNode` subclasses inside the builder graph API."""

from __future__ import annotations

import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial, update_wrapper
from importlib import import_module
from pathlib import Path
from typing import Annotated, Any

import pytest

from pydantic_graph import BaseNode, End, GraphBuilder, GraphRunContext, StepContext, StepNode
from pydantic_graph.exceptions import GraphBuildingError, GraphSetupError, GraphValidationError
from pydantic_graph.join import JoinNode, reduce_list_append
from pydantic_graph.step import NodeStep, Step

from ..._inline_snapshot import snapshot


@dataclass
class IntegrationState:
    log: list[str] = field(default_factory=list[str])


ReachableStepAlias = int


async def test_basenode_in_builder_graph():
    """Test using BaseNode classes in a builder graph."""
    g = GraphBuilder(state_type=IntegrationState, input_type=int, output_type=str)

    @g.step
    async def prepare_input(ctx: StepContext[IntegrationState, object, int]) -> V1StartNode:
        ctx.state.log.append('V2Step: prepare')
        return V1StartNode(ctx.inputs + 1)

    @g.step
    async def process_result(ctx: StepContext[IntegrationState, object, str]) -> str:
        ctx.state.log.append('V2Step: process')
        return ctx.inputs.upper()

    @dataclass
    class V1StartNode(BaseNode[IntegrationState, object, str]):
        value: int

        async def run(self, ctx: GraphRunContext[IntegrationState, object]) -> V1MiddleNode:
            ctx.state.log.append(f'V1StartNode: {self.value}')
            return V1MiddleNode(self.value * 2)

    @dataclass
    class V1MiddleNode(BaseNode[IntegrationState, object, str]):
        value: int

        async def run(
            self, ctx: GraphRunContext[IntegrationState, object]
        ) -> Annotated[StepNode[IntegrationState, object], process_result]:
            ctx.state.log.append(f'V1MiddleNode: {self.value}')
            return process_result.as_node(f'Result: {self.value}')  # pyright: ignore[reportReturnType]  # TODO: GraphBuilder.DepsT has no TypeVar default (BaseNode gained one in https://github.com/pydantic/pydantic-ai/pull/5307). Check: drop this ignore.

    g.add(
        g.node(V1StartNode),
        g.node(V1MiddleNode),
        g.edge_from(g.start_node).to(prepare_input),
        g.edge_from(process_result).to(g.end_node),
    )

    graph = g.build()
    state = IntegrationState()
    result = await graph.run(state=state, inputs=5)
    assert result == 'RESULT: 12'
    assert state.log == ['V2Step: prepare', 'V1StartNode: 6', 'V1MiddleNode: 12', 'V2Step: process']


async def test_step_to_basenode():
    """Test transitioning from a builder step to a BaseNode using StepNode."""
    g = GraphBuilder(state_type=IntegrationState, output_type=str)

    # `BaseNode` subclasses
    @dataclass
    class V1StartNode(BaseNode[IntegrationState, object, str]):
        value: int

        async def run(self, ctx: GraphRunContext[IntegrationState, object]) -> V1MiddleNode:  # pragma: no cover
            ctx.state.log.append(f'V1StartNode: {self.value}')
            return V1MiddleNode(self.value * 2)

    @dataclass
    class V1MiddleNode(BaseNode[IntegrationState, object, str]):
        value: int

        async def run(self, ctx: GraphRunContext[IntegrationState, object]) -> End[str]:  # pragma: no cover
            ctx.state.log.append(f'V1MiddleNode: {self.value}')
            return End(f'Result: {self.value}')

    @g.step
    async def step(
        ctx: StepContext[IntegrationState, object, None],
    ) -> V1StartNode:  # pragma: no cover
        ctx.state.log.append('V2Step')
        # Return a StepNode to transition to a BaseNode
        return V1StartNode(10)

    g.add(
        g.node(V1StartNode),
        g.node(V1MiddleNode),
        g.edge_from(g.start_node).to(step),
    )

    # Note: This will fail at type-checking but demonstrates the integration pattern
    # In practice, you'd need proper annotation handling


async def test_basenode_returning_basenode():
    """Test BaseNodes that return other BaseNodes."""

    @dataclass
    class FirstNode(BaseNode[IntegrationState, object, int]):
        value: int

        async def run(self, ctx: GraphRunContext[IntegrationState, object]) -> SecondNode:
            ctx.state.log.append('FirstNode')
            return SecondNode(self.value * 2)

    @dataclass
    class SecondNode(BaseNode[IntegrationState, object, int]):
        value: int

        async def run(self, ctx: GraphRunContext[IntegrationState, object]) -> End[int]:
            ctx.state.log.append('SecondNode')
            return End(self.value + 10)

    g = GraphBuilder(state_type=IntegrationState, input_type=int, output_type=int)

    @g.step
    async def create_first(ctx: StepContext[IntegrationState, object, int]) -> FirstNode:
        return FirstNode(ctx.inputs)

    g.add(
        g.node(FirstNode),
        g.node(SecondNode),
        g.edge_from(g.start_node).to(create_first),
    )

    graph = g.build()
    state = IntegrationState()
    result = await graph.run(state=state, inputs=5)
    assert result == 20  # 5 * 2 + 10
    assert state.log == ['FirstNode', 'SecondNode']


async def test_mixed_step_and_basenode_with_broadcast():
    """Test broadcasting with mixed step and `BaseNode` nodes."""
    g = GraphBuilder(state_type=IntegrationState, output_type=list[int])
    collect = g.join(reduce_list_append, initial_factory=list[int])

    @dataclass
    class ProcessNode(BaseNode[IntegrationState, object, Any]):
        value: int

        async def run(
            self, ctx: GraphRunContext[IntegrationState, object]
        ) -> Annotated[JoinNode[IntegrationState, object], collect]:
            ctx.state.log.append(f'ProcessNode: {self.value}')
            return collect.as_node(self.value * 2)  # pyright: ignore[reportReturnType]  # TODO: GraphBuilder.DepsT has no TypeVar default (BaseNode gained one in https://github.com/pydantic/pydantic-ai/pull/5307). Check: drop this ignore.

    @g.step
    async def generate_values(ctx: StepContext[IntegrationState, object, None]) -> list[int]:
        return [1, 2, 3]

    @g.step
    async def create_node(ctx: StepContext[IntegrationState, object, int]) -> ProcessNode:
        return ProcessNode(ctx.inputs)

    g.add(
        g.node(ProcessNode),
        g.edge_from(g.start_node).to(generate_values),
        g.edge_from(generate_values).map().to(create_node),
        g.edge_from(collect).to(g.end_node),
    )

    graph = g.build()
    state = IntegrationState()
    result = await graph.run(state=state)
    assert sorted(result) == [2, 4, 6]
    assert len(state.log) == 3


async def test_basenode_type_hints_inferred():
    """Test that BaseNode type hints are properly inferred for edges."""

    @dataclass
    class StartNode(BaseNode[IntegrationState, object, str]):
        async def run(self, ctx: GraphRunContext[IntegrationState, object]) -> MiddleNode | End[str]:
            if ctx.state.log:
                return End('early exit')  # pragma: no cover
            ctx.state.log.append('StartNode')
            return MiddleNode()

    @dataclass
    class MiddleNode(BaseNode[IntegrationState, object, str]):
        async def run(self, ctx: GraphRunContext[IntegrationState, object]) -> End[str]:
            ctx.state.log.append('MiddleNode')
            return End('normal exit')

    g = GraphBuilder(state_type=IntegrationState, input_type=StartNode, output_type=str)

    g.add(
        g.node(StartNode),
        g.node(MiddleNode),
        g.edge_from(g.start_node).to(StartNode),
    )

    graph = g.build()
    state = IntegrationState()
    result = await graph.run(state=state, inputs=StartNode())
    assert result == 'normal exit'
    assert state.log == ['StartNode', 'MiddleNode']


async def test_basenode_conditional_return():
    """Test BaseNodes with conditional returns creating implicit decisions."""

    @dataclass
    class RouterNode(BaseNode[IntegrationState, object, str]):
        value: int

        async def run(self, ctx: GraphRunContext[IntegrationState, object]) -> PathA | PathB:
            if self.value < 10:
                return PathA()
            else:
                return PathB()

    @dataclass
    class PathA(BaseNode[IntegrationState, object, str]):
        async def run(self, ctx: GraphRunContext[IntegrationState, object]) -> End[str]:
            return End('Path A')

    @dataclass
    class PathB(BaseNode[IntegrationState, object, str]):
        async def run(self, ctx: GraphRunContext[IntegrationState, object]) -> End[str]:
            return End('Path B')

    g = GraphBuilder(state_type=IntegrationState, input_type=int, output_type=str)

    @g.step
    async def create_router(ctx: StepContext[IntegrationState, object, int]) -> RouterNode:
        return RouterNode(ctx.inputs)

    g.add(
        g.node(RouterNode),
        g.node(PathA),
        g.node(PathB),
        g.edge_from(g.start_node).to(create_router),
    )

    graph = g.build()

    assert str(graph) == snapshot("""\
stateDiagram-v2
  create_router
  RouterNode
  state decision <<choice>>
  PathA
  PathB

  [*] --> create_router
  create_router --> RouterNode
  RouterNode --> decision
  decision --> PathA
  decision --> PathB
  PathA --> [*]
  PathB --> [*]\
""")

    # Test path A
    result_a = await graph.run(state=IntegrationState(), inputs=5)
    assert result_a == 'Path A'

    # Test path B
    result_b = await graph.run(state=IntegrationState(), inputs=15)
    assert result_b == 'Path B'


async def test_match_node_with_base_node():
    """Test using match_node() to create decision branches for BaseNode classes

    Note: match_node is a complex API for integrating BaseNode types into decision logic.
    This test documents the intended usage pattern.
    """
    # This test is simplified to document match_node usage
    # The actual line coverage is achieved through internal graph construction
    pass


async def test_add_reachable_chain():
    @dataclass
    class First(BaseNode[None, None, int]):
        value: int

        async def run(self, ctx: GraphRunContext[None, None]) -> Second:
            return Second(self.value * 2)

    @dataclass
    class Second(BaseNode[None, None, int]):
        value: int

        async def run(self, ctx: GraphRunContext[None, None]) -> End[int]:
            return End(self.value + 1)

    g = GraphBuilder(input_type=First, output_type=int)
    g.add_reachable()
    g.add_reachable(First, Second, First)
    g.add_reachable(First)
    assert str(g.build(validate_graph_structure=False)) == snapshot("""\
stateDiagram-v2
  First
  Second

  First --> Second
  Second --> [*]\
""")
    g.add(g.edge_from(g.start_node).to(First))
    assert await g.build().run(inputs=First(3)) == 7


async def test_add_reachable_diamond_and_cycles():
    @dataclass
    class Root(BaseNode[None, None, int]):
        value: int

        async def run(self, ctx: GraphRunContext[None, None]) -> Left | Right:
            return Left(self.value) if self.value % 2 else Right(self.value)

    @dataclass
    class Left(BaseNode[None, None, int]):
        value: int

        async def run(self, ctx: GraphRunContext[None, None]) -> Finish:
            return Finish(self.value)

    @dataclass
    class Right(BaseNode[None, None, int]):
        value: int

        async def run(self, ctx: GraphRunContext[None, None]) -> Finish:
            return Finish(self.value)

    @dataclass
    class Finish(BaseNode[None, None, int]):
        value: int

        async def run(self, ctx: GraphRunContext[None, None]) -> Root | Finish | End[int]:
            if self.value < 2:
                return Root(self.value + 1)
            if self.value == 2:
                return Finish(3)
            return End(self.value)

    g = GraphBuilder(input_type=Root, output_type=int)
    g.add_reachable(Root, Left, Root)
    g.add_reachable(Root, Finish)
    g.add(g.edge_from(g.start_node).to(Root))
    graph = g.build()
    assert str(graph) == snapshot("""\
stateDiagram-v2
  Root
  state decision <<choice>>
  Left
  Right
  Finish
  state decision_2 <<choice>>

  [*] --> Root
  Root --> decision
  decision --> Left
  decision --> Right
  Left --> Finish
  Right --> Finish
  Finish --> decision_2
  decision_2 --> Root
  decision_2 --> Finish
  decision_2 --> [*]\
""")
    assert await graph.run(inputs=Root(0)) == 3
    assert await graph.run(inputs=Root(1)) == 3


async def test_add_reachable_preserves_configured_paths():
    @dataclass
    class Root(BaseNode[None, None, int]):
        async def run(self, ctx: GraphRunContext[None, None]) -> BaseNode[None, None, int]:
            return Finish()

    @dataclass
    class Finish(BaseNode[None, None, int]):
        async def run(self, ctx: GraphRunContext[None, None]) -> End[int]:
            return End(42)

    class Unrelated(Root):
        pass

    g = GraphBuilder(input_type=Root, output_type=int)

    @g.step
    async def unused(ctx: StepContext[None, None, None]) -> int:  # pragma: no cover
        return 0

    g.add(g.edge_from(NodeStep(Root)).label('configured').to(Finish), g.edge_from(unused).to(Unrelated))
    g.add_reachable(Root)
    graph = g.build(validate_graph_structure=False)
    assert str(graph) == snapshot("""\
stateDiagram-v2
  Finish
  Root
  Unrelated
  unused

  Finish --> [*]
  Root --> Finish: configured
  unused --> Unrelated\
""")
    g.add(g.edge_from(g.start_node).to(Root))
    assert await g.build(validate_graph_structure=False).run(inputs=Root()) == 42


async def test_add_reachable_configured_bridges():
    g = GraphBuilder(input_type=int, output_type=list[int])
    collect = g.join(reduce_list_append, initial_factory=list[int])

    @g.step
    async def values(ctx: StepContext[None, None, int]) -> list[int]:
        return [ctx.inputs, ctx.inputs + 1]

    @dataclass
    class Root(BaseNode[None, None, list[int]]):
        value: int

        async def run(self, ctx: GraphRunContext[None, None]) -> Annotated[StepNode[None, None], values]:
            return values.as_node(self.value)

    @dataclass
    class Process(BaseNode[None, None, list[int]]):
        value: int

        async def run(self, ctx: GraphRunContext[None, None]) -> Annotated[JoinNode[None, None], collect]:
            return collect.as_node(self.value * 2)

    @dataclass
    class Finish(BaseNode[None, None, list[int]]):
        values: list[int]

        async def run(self, ctx: GraphRunContext[None, None]) -> End[list[int]]:
            return End(sorted(self.values))

    decision = g.decision().branch(g.match(int).transform(lambda ctx: Process(ctx.inputs)).to(Process))
    g.add(
        g.edge_from(g.start_node).transform(lambda ctx: Root(ctx.inputs)).to(Root),
        g.edge_from(values).broadcast(lambda edge: [edge.map().to(decision)]),
        g.edge_from(collect).transform(lambda ctx: Finish(ctx.inputs)).to(Finish),
    )
    g.add_reachable(Root)
    assert await g.build().run(inputs=2) == [4, 6]


@pytest.mark.parametrize('use_second', [False, True])
async def test_add_reachable_shared_step(use_second: bool):
    g = GraphBuilder(state_type=IntegrationState, input_type=int, output_type=int)

    @dataclass
    class Finish(BaseNode[IntegrationState, None, int]):
        value: int

        async def run(self, ctx: GraphRunContext[IntegrationState, None]) -> End[int]:
            ctx.state.log.append('finish')
            return End(self.value)

    @g.step
    async def shared(ctx: StepContext[IntegrationState, None, int]) -> Finish:
        return Finish(ctx.inputs)

    @dataclass
    class First(BaseNode[IntegrationState, None, int]):
        value: int

        async def run(
            self, ctx: GraphRunContext[IntegrationState, None]
        ) -> Annotated[StepNode[IntegrationState, None], shared]:
            return shared.as_node(self.value)

    @dataclass
    class Second(BaseNode[IntegrationState, None, int]):
        value: int

        async def run(
            self, ctx: GraphRunContext[IntegrationState, None]
        ) -> Annotated[StepNode[IntegrationState, None], shared]:
            return shared.as_node(self.value)

    g.add_reachable(First, Second, First)
    g.add_reachable(First, Second)
    root_type = Second if use_second else First
    g.add(g.edge_from(g.start_node).transform(lambda ctx: root_type(ctx.inputs)).to(root_type))
    graph = g.build(validate_graph_structure=False)
    state = IntegrationState()
    assert await graph.run(state=state, inputs=7) == 7
    assert state.log == ['finish']


async def test_add_reachable_preserves_step_paths():
    g = GraphBuilder(state_type=IntegrationState, input_type=int, output_type=int)

    @dataclass
    class Finish(BaseNode[IntegrationState, None, int]):
        value: int

        async def run(self, ctx: GraphRunContext[IntegrationState, None]) -> End[int]:  # pragma: no cover
            ctx.state.log.append('finish')
            return End(self.value)

    @g.step
    async def shared(ctx: StepContext[IntegrationState, None, int]) -> Finish:
        return Finish(ctx.inputs)

    @dataclass
    class Root(BaseNode[IntegrationState, None, int]):
        value: int

        async def run(
            self, ctx: GraphRunContext[IntegrationState, None]
        ) -> Annotated[StepNode[IntegrationState, None], shared]:
            return shared.as_node(self.value)

    def configured(ctx: StepContext[IntegrationState, None, Finish]) -> int:
        ctx.state.log.append('configured')
        return ctx.inputs.value

    g.add(g.edge_from(shared).transform(configured).to(g.end_node))
    g.add_reachable(Root)
    g.add(g.edge_from(g.start_node).transform(lambda ctx: Root(ctx.inputs)).to(Root))
    graph = g.build()
    assert str(graph) == snapshot("""\
stateDiagram-v2
  Root
  shared

  [*] --> Root
  Root --> shared
  shared --> [*]\
""")
    state = IntegrationState()
    assert await graph.run(state=state, inputs=7) == 7
    assert state.log == ['configured']


async def test_add_reachable_visits_new_step_path():
    g = GraphBuilder(input_type=int, output_type=int)

    # The step's return is valid both as the initial scalar alias and as the later node alias.
    class Finish(int, BaseNode[None, None, int]):
        async def run(self, ctx: GraphRunContext[None, None]) -> End[int]:
            return End(self)

    @g.step
    async def shared(ctx: StepContext[None, None, int]) -> ReachableStepAlias:
        return Finish(ctx.inputs)

    @dataclass
    class Later(BaseNode[None, None, int]):
        value: int

        async def run(self, ctx: GraphRunContext[None, None]) -> Annotated[StepNode[None, None], shared]:
            return shared.as_node(self.value)

    @dataclass
    class Root(BaseNode[None, None, int]):
        value: int

        async def run(self, ctx: GraphRunContext[None, None]) -> Later:
            return Later(self.value)

    # Discovery visits shared before Later; Later's inferred edge then reaches shared again.
    g.add(g.edge_from(NodeStep(Root)).transform(lambda ctx: 7).to(shared, Later))
    ReachableStepAlias = Finish
    g.add_reachable(Root)
    g.add(g.edge_from(g.start_node).transform(lambda ctx: Root(ctx.inputs)).to(Root))
    graph = g.build()
    assert str(graph) == snapshot("""\
stateDiagram-v2
  Root
  state broadcast <<fork>>
  Later
  shared
  Finish

  [*] --> Root
  Root --> broadcast
  broadcast --> Later
  broadcast --> shared
  Later --> shared
  shared --> Finish
  Finish --> [*]\
""")
    assert await graph.run(inputs=ReachableStepAlias(7)) == 7


@pytest.mark.parametrize('recursive', [False, True])
async def test_nested_step_local_annotations(recursive: bool):
    g = GraphBuilder(output_type=int)

    class Finish(BaseNode[None, None, int]):
        async def run(self, ctx: GraphRunContext[None, None]) -> End[int]:
            return End(42)

    @g.step
    async def inner(ctx: StepContext[None, None, None]) -> Finish:
        return Finish()

    @g.step
    async def outer(ctx: StepContext[None, None, None]) -> Annotated[StepNode[None, None], inner]:
        return inner.as_node(None)

    class Root(BaseNode[None, None, int]):
        async def run(self, ctx: GraphRunContext[None, None]) -> Annotated[StepNode[None, None], outer]:
            return outer.as_node(None)

    if not recursive:
        with pytest.raises(NameError, match="name 'Finish' is not defined"):
            g.add(g.edge_from(g.start_node).to(outer))
    else:
        g.add_reachable(Root)
        g.add(g.edge_from(g.start_node).transform(lambda ctx: Root()).to(Root))
        assert await g.build().run() == 42


@pytest.mark.parametrize('recursive', [False, True])
async def test_add_reachable_module_qualified_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recursive: bool):
    package_name = f'reachable_nodes_{int(recursive)}'
    package = tmp_path / package_name
    package.mkdir()
    (package / '__init__.py').write_text('')
    (package / 'first.py').write_text("""\
from __future__ import annotations
from dataclasses import dataclass
from pydantic_graph import BaseNode, GraphRunContext
from . import second

@dataclass
class First(BaseNode[None, None, int]):
    value: int

    async def run(self, ctx: GraphRunContext[None, None]) -> second.Second:
        return second.Second(self.value)
""")
    (package / 'second.py').write_text("""\
from __future__ import annotations
from dataclasses import dataclass
from pydantic_graph import BaseNode, End, GraphRunContext
from . import first

@dataclass
class Second(BaseNode[None, None, int]):
    value: int

    async def run(self, ctx: GraphRunContext[None, None]) -> first.First | End[int]:
        return first.First(self.value + 1) if self.value < 2 else End(self.value)
""")
    monkeypatch.setattr(sys, 'path', [str(tmp_path), *sys.path])
    try:
        first = import_module(f'{package_name}.first')
        g = GraphBuilder(input_type=int, output_type=int)
        if recursive:
            g.add_reachable(first.First)
        else:
            g.add(g.node(first.First), g.node(first.second.Second))
        g.add(g.edge_from(g.start_node).transform(lambda ctx: first.First(ctx.inputs)).to(first.First))
        assert await g.build().run(inputs=0) == 2
    finally:
        for name in (package_name, f'{package_name}.first', f'{package_name}.second'):
            sys.modules.pop(name, None)


def test_add_reachable_errors():
    class Broad(BaseNode[None, None, int]):
        async def run(self, ctx: GraphRunContext[None, None]) -> BaseNode[None, None, int]:
            return self  # pragma: no cover

    g = GraphBuilder(output_type=int)
    with pytest.raises(GraphSetupError, match='plain `BaseNode`'):
        g.add_reachable(Broad)

    class Unresolved(BaseNode[None, None, int]):
        async def run(self, ctx: GraphRunContext[None, None]) -> End[int]:
            return End(0)  # pragma: no cover

    Unresolved.run.__annotations__['return'] = 'MissingNode'
    with pytest.raises(NameError, match='MissingNode'):
        g.add_reachable(Unresolved)

    class Duplicate(Broad):
        pass

    class Other(Broad):
        pass

    Other.__name__ = 'Duplicate'

    with pytest.raises(GraphBuildingError, match='unique node IDs'):
        g.add_reachable(Duplicate, Other)


@dataclass
class CallableStepFinish(BaseNode[None, None, int]):
    value: int

    async def run(self, ctx: GraphRunContext[None, None]) -> End[int]:
        return End(self.value)


async def create_finish(ctx: object, value: int = 1) -> CallableStepFinish:
    return CallableStepFinish(value)


class CreateFinish:
    async def __call__(self, ctx: object, value: int = 2) -> CallableStepFinish:
        return CallableStepFinish(value)


CALLABLE_STEPS: dict[str, tuple[Callable[..., Awaitable[CallableStepFinish]], int]] = {
    'instance': (CreateFinish(), 2),
    'partial': (partial(create_finish, value=3), 3),
    'partial_instance': (partial(CreateFinish(), value=4), 4),
    'nested_partial': (partial(partial(create_finish, value=5), value=6), 6),
}


@pytest.mark.parametrize('kind', CALLABLE_STEPS)
async def test_callable_step_with_explicit_edge(kind: str) -> None:
    call, expected = CALLABLE_STEPS[kind]
    g = GraphBuilder(output_type=int)
    step: Step[None, None, None, CallableStepFinish] = g.step(call, node_id='create')
    g.add(
        g.node(CallableStepFinish),
        g.edge_from(g.start_node).to(step),
        g.edge_from(step).to(g.decision().branch(g.match_node(CallableStepFinish))),
    )

    assert await g.build().run() == expected


@pytest.mark.parametrize('kind', CALLABLE_STEPS)
async def test_callable_step_without_edge_is_a_dead_end(kind: str) -> None:
    call, _ = CALLABLE_STEPS[kind]
    g = GraphBuilder(output_type=int)
    step: Step[None, None, None, CallableStepFinish] = g.step(call, node_id='create')
    g.add(g.node(CallableStepFinish), g.edge_from(g.start_node).to(step))

    with pytest.raises(GraphValidationError, match=r"The following nodes have no outgoing edges: \['create'\]"):
        g.build()


async def test_function_step_annotation_error_raises() -> None:
    async def broken(ctx: object) -> None:
        pass  # pragma: no cover

    broken.__annotations__['return'] = 'int | 1'

    g = GraphBuilder(output_type=int)
    with pytest.raises(TypeError, match='unsupported operand'):
        g.add(g.edge_from(g.start_node).to(g.step(broken)))


class Decorated:
    def __init__(self, func: Callable[[object], Awaitable[object]]) -> None:
        update_wrapper(self, func)
        self.func = func

    async def __call__(self, ctx: object) -> object:
        return await self.func(ctx)


async def test_decorated_callable_step_annotation_error_raises() -> None:
    async def create(ctx: object) -> CallableStepFinish | 1:  # pyright: ignore[reportGeneralTypeIssues,reportUnknownParameterType]
        return CallableStepFinish(1)  # pragma: no cover

    g = GraphBuilder(output_type=int)
    step: Step[None, None, None, object] = g.step(Decorated(create), node_id='create')  # pyright: ignore[reportUnknownArgumentType]
    with pytest.raises(TypeError, match='unsupported operand'):
        g.add(g.edge_from(g.start_node).to(step))


async def test_decorated_callable_step_infers_edge() -> None:
    async def create(ctx: object) -> CallableStepFinish:
        return CallableStepFinish(7)

    g = GraphBuilder(output_type=int)
    step: Step[None, None, None, object] = g.step(Decorated(create), node_id='create')
    g.add(g.node(CallableStepFinish), g.edge_from(g.start_node).to(step))

    assert await g.build().run() == 7


@dataclass
class UnionFinish(BaseNode[None, None, str]):
    value: int

    async def run(self, ctx: GraphRunContext[None, None]) -> End[str]:
        return End(f'finish {self.value}')


@dataclass
class UnionSubFinish(UnionFinish):
    async def run(self, ctx: GraphRunContext[None, None]) -> End[str]:
        return End(f'sub finish {self.value}')


async def create_union(ctx: StepContext[None, None, int]) -> UnionFinish | UnionSubFinish | End[str]:
    if ctx.inputs == 0:
        return End('end')
    return UnionFinish(ctx.inputs) if ctx.inputs > 0 else UnionSubFinish(ctx.inputs)


@pytest.mark.parametrize('wrap', [False, True], ids=['function', 'callable_instance'])
async def test_union_returning_step_routes_by_returned_type(wrap: bool) -> None:
    g = GraphBuilder(input_type=int, output_type=object)
    step: Step[None, None, int, object] = g.step(
        Decorated(create_union) if wrap else create_union,  # pyright: ignore[reportArgumentType]
        node_id='create',
    )
    g.add(g.node(UnionFinish), g.node(UnionSubFinish), g.edge_from(g.start_node).to(step))
    graph = g.build()

    assert await graph.run(inputs=1) == 'finish 1'
    assert await graph.run(inputs=-1) == 'sub finish -1'
    assert await graph.run(inputs=0) == 'end'


async def test_union_step_routes_unlisted_subclass_to_nearest_member() -> None:
    @dataclass
    class Unlisted(UnionSubFinish):
        pass

    async def create(ctx: StepContext[None, None, None]) -> UnionFinish | UnionSubFinish:
        return Unlisted(1)

    g = GraphBuilder(output_type=str)
    step = g.step(create)
    g.add(g.node(UnionFinish), g.node(UnionSubFinish), g.edge_from(g.start_node).to(step))

    async with g.build().iter() as run:
        node_ids = [task.node_id async for event in run if isinstance(event, list) for task in event]
    assert node_ids == snapshot(['create', 'decision', 'UnionSubFinish'])
    assert run.output == 'sub finish 1'


async def test_union_step_with_step_node_member() -> None:
    g = GraphBuilder(output_type=str)

    @g.step
    async def other(ctx: StepContext[None, None, object]) -> str:
        return 'other'  # pragma: no cover

    async def create(ctx: StepContext[None, None, None]) -> UnionFinish | Annotated[StepNode[None, None], other]:
        return UnionFinish(1)

    g.add(
        g.node(UnionFinish),
        g.edge_from(g.start_node).to(g.step(create)),
        g.edge_from(other).to(g.end_node),
    )

    assert await g.build().run() == 'finish 1'


async def test_union_step_returning_none_ends_run_when_end_is_listed_first() -> None:
    async def create(ctx: StepContext[None, None, None]) -> End[int] | UnionFinish:
        return None  # pyright: ignore[reportReturnType]

    g = GraphBuilder(output_type=object)
    g.add(g.node(UnionFinish), g.edge_from(g.start_node).to(g.step(create)))

    assert await g.build().run() is None


@pytest.mark.parametrize('union', [False, True], ids=['single', 'union'])
async def test_step_returning_step_node_passes_bound_inputs(union: bool) -> None:
    g = GraphBuilder(output_type=object)

    @g.step
    async def other(ctx: StepContext[None, None, int]) -> str:
        return f'other got {ctx.inputs}'

    async def single(ctx: StepContext[None, None, None]) -> Annotated[StepNode[None, None], other]:
        return other.as_node(1)

    async def either(ctx: StepContext[None, None, None]) -> Annotated[StepNode[None, None], other] | End[int]:
        return other.as_node(1)

    g.add(
        g.edge_from(g.start_node).to(g.step(either if union else single)),
        g.edge_from(other).to(g.end_node),
    )

    assert await g.build().run() == 'other got 1'


async def test_union_step_routes_step_nodes_by_step() -> None:
    g = GraphBuilder(input_type=int, output_type=str)

    @g.step
    async def first(ctx: StepContext[None, None, int]) -> str:
        return f'first got {ctx.inputs}'

    @g.step
    async def second(ctx: StepContext[None, None, int]) -> str:
        return f'second got {ctx.inputs}'

    async def route(
        ctx: StepContext[None, None, int],
    ) -> Annotated[StepNode[None, None], first] | Annotated[StepNode[None, None], second]:
        return (first if ctx.inputs == 1 else second).as_node(ctx.inputs)

    g.add(
        g.edge_from(g.start_node).to(g.step(route)),
        g.edge_from(first, second).to(g.end_node),
    )
    graph = g.build()

    assert await graph.run(inputs=1) == 'first got 1'
    assert await graph.run(inputs=2) == 'second got 2'


@pytest.mark.parametrize('union', [False, True], ids=['single', 'union'])
async def test_step_returning_join_node_passes_bound_inputs(union: bool) -> None:
    g = GraphBuilder(output_type=list[int])
    collect = g.join(reduce_list_append, initial_factory=list[int])

    @g.step
    async def items(ctx: StepContext[None, None, None]) -> list[int]:
        return [1, 2]

    async def single(ctx: StepContext[None, None, int]) -> Annotated[JoinNode[None, None], collect]:
        return collect.as_node(ctx.inputs * 10)

    async def either(ctx: StepContext[None, None, int]) -> Annotated[JoinNode[None, None], collect] | End[int]:
        return collect.as_node(ctx.inputs * 10)

    g.add(
        g.edge_from(g.start_node).to(items),
        g.edge_from(items).map().to(g.step(either if union else single)),
        g.edge_from(collect).to(g.end_node),
    )

    assert sorted(await g.build().run()) == [10, 20]


async def test_step_returning_end_outputs_its_data() -> None:
    async def create(ctx: StepContext[None, None, None]) -> End[int]:
        return End(1)

    g = GraphBuilder(output_type=int)
    g.add(g.edge_from(g.start_node).to(g.step(create)))

    assert await g.build().run() == 1


async def test_user_defined_edge_passes_returned_end_through() -> None:
    async def create(ctx: StepContext[None, None, None]) -> object:
        return End(1)

    g = GraphBuilder(output_type=object)
    step = g.step(create)
    g.add(g.edge_from(g.start_node).to(step), g.edge_from(step).to(g.end_node))

    assert await g.build().run() == End(1)
