"""Tests for Mermaid diagram rendering of beta graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pytest
import yaml

from pydantic_graph import GraphBuilder, StepContext, TypeExpression
from pydantic_graph.graph_builder import build_mermaid_graph


@dataclass
class SimpleState:
    counter: int = 0


@pytest.mark.parametrize(
    'title',
    [
        'Import: Phase 1',
        'Phase:',
        'Release #2',
        '[draft] Import',
        '"Import" and "Export"',
        '"C:\\Users"',
        ' Import ',
        'Import\nPhase 1',
        'Import\tPhase 1',
        '- Import',
        'true',
        'null',
        '2026',
        '2026-12-26',
        'Import: \U0001f600 \x85\u2028\x7f',
    ],
)
def test_render_quotes_title_that_yaml_would_not_read_back(title: str):
    g = GraphBuilder()
    g.add_edge(g.start_node, g.end_node)

    frontmatter = g.build().render(title=title).split('\n')[1]

    assert yaml.safe_load(frontmatter) == {'title': title}


@pytest.mark.parametrize(
    'title', ['My Graph', 'Import:Phase#1', 'C# [v2], 100% "done"', '-5 degrees', '2026 roadmap', '٢٠٢٦-12-26']
)
def test_render_keeps_plain_title_unquoted(title: str):
    g = GraphBuilder()
    g.add_edge(g.start_node, g.end_node)

    assert g.build().render(title=title).split('\n')[:3] == ['---', f'title: {title}', '---']


@pytest.mark.parametrize('title', ['"Import: Phase 1"', "'It''s: done'", ' "Import #1" '])
def test_render_keeps_already_quoted_title(title: str):
    g = GraphBuilder()
    g.add_edge(g.start_node, g.end_node)

    assert g.build().render(title=title).split('\n')[:3] == ['---', f'title: {title}', '---']


@pytest.mark.parametrize('title', ['08', '1e5', '0o7', '+.5', '09_30', '0o7_7', '1_0e5'])
def test_render_quotes_title_that_mermaid_reads_as_number(title: str):
    g = GraphBuilder()
    g.add_edge(g.start_node, g.end_node)

    assert g.build().render(title=title).split('\n')[:3] == ['---', f'title: "{title}"', '---']


async def test_render_with_step_label():
    """Test that step labels appear in mermaid output"""
    g = GraphBuilder(state_type=SimpleState, output_type=int)

    @g.step(label='Process Data')
    async def process(ctx: StepContext[SimpleState, None, None]) -> int:
        return 42  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(process),
        g.edge_from(process).to(g.end_node),
    )

    graph = g.build()
    mermaid = graph.render()
    assert 'Process Data' in mermaid


async def test_render_with_edge_labels():
    """Test that edge labels appear in mermaid output"""
    g = GraphBuilder(state_type=SimpleState, output_type=int)

    @g.step
    async def step_a(ctx: StepContext[SimpleState, None, None]) -> int:
        return 10  # pragma: no cover

    @g.step
    async def step_b(ctx: StepContext[SimpleState, None, int]) -> int:
        return ctx.inputs + 1  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).label('start edge').to(step_a),
        g.edge_from(step_a).label('middle edge').to(step_b),
        g.edge_from(step_b).to(g.end_node),
    )

    graph = g.build()
    mermaid_graph = build_mermaid_graph(graph.nodes, graph.edges_by_source)
    mermaid = mermaid_graph.render(edge_labels=True)
    assert 'start edge' in mermaid
    assert 'middle edge' in mermaid


async def test_render_without_edge_labels():
    """Test that edge labels can be suppressed."""
    g = GraphBuilder(state_type=SimpleState, output_type=int)

    @g.step
    async def step_a(ctx: StepContext[SimpleState, None, None]) -> int:
        return 10  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).label('hidden label').to(step_a),
        g.edge_from(step_a).to(g.end_node),
    )

    graph = g.build()
    mermaid_graph = build_mermaid_graph(graph.nodes, graph.edges_by_source)
    mermaid = mermaid_graph.render(edge_labels=False)
    assert 'hidden label' not in mermaid


async def test_render_decision_node():
    """Test rendering a decision node"""
    g = GraphBuilder(state_type=SimpleState, output_type=str)

    @g.step
    async def choose(ctx: StepContext[SimpleState, None, None]) -> Literal['a', 'b']:
        return 'a'  # pragma: no cover

    @g.step
    async def path_a(ctx: StepContext[SimpleState, None, object]) -> str:
        return 'A'  # pragma: no cover

    @g.step
    async def path_b(ctx: StepContext[SimpleState, None, object]) -> str:
        return 'B'  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(choose),
        g.edge_from(choose).to(
            g.decision()
            .branch(g.match(TypeExpression[Literal['a']]).to(path_a))
            .branch(g.match(TypeExpression[Literal['b']]).to(path_b))
        ),
        g.edge_from(path_a, path_b).to(g.end_node),
    )

    graph = g.build()
    mermaid = graph.render()
    # Decision nodes should be rendered with <<choice>> marker
    assert '<<choice>>' in mermaid


async def test_render_decision_branches():
    """Test rendering decision branches"""
    g = GraphBuilder(state_type=SimpleState, output_type=int)

    @g.step
    async def get_value(ctx: StepContext[SimpleState, None, None]) -> int:
        return 5  # pragma: no cover

    @g.step
    async def small(ctx: StepContext[SimpleState, None, int]) -> int:
        return ctx.inputs * 2  # pragma: no cover

    @g.step
    async def large(ctx: StepContext[SimpleState, None, int]) -> int:
        return ctx.inputs * 10  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(get_value),
        g.edge_from(get_value).to(
            g.decision()
            .branch(g.match(int, matches=lambda x: x < 10).to(small))
            .branch(g.match(int, matches=lambda x: x >= 10).to(large))
        ),
        g.edge_from(small, large).to(g.end_node),
    )

    graph = g.build()
    mermaid = graph.render()
    # Verify decision branches create edges from the decision node
    assert mermaid.count('-->') >= 2  # At least 2 edges from decision


async def test_render_decision_with_note():
    """Test rendering a decision with a note"""
    g = GraphBuilder(state_type=SimpleState, output_type=str)

    @g.step
    async def choose(ctx: StepContext[SimpleState, None, None]) -> Literal['x', 'y']:
        return 'x'  # pragma: no cover

    @g.step
    async def handler(ctx: StepContext[SimpleState, None, object]) -> str:
        return 'result'  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(choose),
        g.edge_from(choose).to(
            g.decision(note='Route based on input')
            .branch(g.match(TypeExpression[Literal['x']]).to(handler))
            .branch(g.match(TypeExpression[Literal['y']]).to(handler))
        ),
        g.edge_from(handler).to(g.end_node),
    )

    graph = g.build()
    mermaid = graph.render()
    # Decision notes should appear in the mermaid output
    assert 'Route based on input' in mermaid
    assert 'note right of' in mermaid


async def test_render_with_direction():
    """Test rendering with explicit direction"""
    g = GraphBuilder(state_type=SimpleState, output_type=int)

    @g.step
    async def step(ctx: StepContext[SimpleState, None, None]) -> int:
        return 1  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(step),
        g.edge_from(step).transform(lambda ctx: ctx.inputs * 2).to(g.end_node),
    )

    graph = g.build()

    # Test left-to-right direction
    mermaid_lr = graph.render(direction='LR')
    assert 'direction LR' in mermaid_lr

    # Test right-to-left direction
    mermaid_rl = graph.render(direction='RL')
    assert 'direction RL' in mermaid_rl


@pytest.mark.parametrize('newline', ['\n', '\r\n', '\r'], ids=['lf', 'crlf', 'cr'])
async def test_render_step_label_with_newline(newline: str):
    """Test that a newline in a step label becomes a Mermaid line break instead of splitting the statement"""
    g = GraphBuilder(state_type=SimpleState, output_type=int)

    @g.step(label=f'Fetch data{newline}from API')
    async def fetch(ctx: StepContext[SimpleState, None, None]) -> int:
        return 1  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).to(fetch),
        g.edge_from(fetch).to(g.end_node),
    )

    assert g.build().render() == (
        'stateDiagram-v2\n  fetch: Fetch data<br/>from API\n\n  [*] --> fetch\n  fetch --> [*]'
    )


@pytest.mark.parametrize('newline', ['\n', '\r\n', '\r'], ids=['lf', 'crlf', 'cr'])
async def test_render_edge_label_with_newline(newline: str):
    """Test that a newline in an edge label becomes a Mermaid line break instead of splitting the statement"""
    g = GraphBuilder(state_type=SimpleState, output_type=int)

    @g.step
    async def step_a(ctx: StepContext[SimpleState, None, None]) -> int:
        return 10  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).label(f'line1{newline}line2').to(step_a),
        g.edge_from(step_a).to(g.end_node),
    )

    assert g.build().render() == ('stateDiagram-v2\n  step_a\n\n  [*] --> step_a: line1<br/>line2\n  step_a --> [*]')


async def test_render_newline_free_labels_unchanged():
    """Test that labels without newlines render exactly as they did before"""
    g = GraphBuilder(state_type=SimpleState, output_type=int)

    @g.step(label='Process Data')
    async def process(ctx: StepContext[SimpleState, None, None]) -> int:
        return 42  # pragma: no cover

    g.add(
        g.edge_from(g.start_node).label('start edge').to(process),
        g.edge_from(process).to(g.end_node),
    )

    assert g.build().render() == (
        'stateDiagram-v2\n  process: Process Data\n\n  [*] --> process: start edge\n  process --> [*]'
    )

def test_render_step_and_edge_labels_with_semicolon():
    from pydantic_graph.beta import GraphBuilder, StepContext

    g = GraphBuilder(state_type=None)

    @g.step(label='a; b')
    async def first(ctx: StepContext[None, None, None]) -> None:
        return None

    g.add(
        g.edge_from(g.start_node).label('start; go').to(first),
        g.edge_from(first).to(g.end_node),
    )
    graph = g.build()
    assert graph.render() == (
        'stateDiagram-v2\n'
        '  first: a#59; b\n\n'
        '  [*] --> first: start#59; go\n'
        '  first --> [*]'
    )
