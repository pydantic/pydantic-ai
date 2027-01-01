from __future__ import annotations as _annotations

import asyncio
import gc
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier

import pytest
from pydantic_core import PydanticSerializationError
from pytest_mock import MockerFixture

from .._inline_snapshot import snapshot
from ..conftest import try_import

with try_import() as imports_successful:
    from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.trace import ProxyTracerProvider, SpanContext

    from pydantic_evals._task_run import CURRENT_TASK_RUN, run_task
    from pydantic_evals.otel._context_in_memory_span_exporter import (
        _add_context_span_exporter,  # pyright: ignore[reportPrivateUsage]
        _context_in_memory_providers,  # pyright: ignore[reportPrivateUsage]
        _ContextInMemorySpanExporter,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_evals.otel._context_subtree import (
        context_subtree,
    )
    from pydantic_evals.otel._errors import SpanTreeRecordingError
    from pydantic_evals.otel.span_tree import SPAN_TREE_ADAPTER, AttributeValue, SpanNode, SpanQuery, SpanTree

with try_import() as logfire_import_successful:
    import logfire
    from logfire.testing import CaptureLogfire

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='pydantic-evals not installed'),
    pytest.mark.skipif(not logfire_import_successful(), reason='logfire not installed'),
]


if logfire_import_successful():

    @pytest.fixture(autouse=True)
    def use_logfire(capfire: CaptureLogfire):
        assert capfire


async def test_context_subtree_concurrent():
    """Test that context_subtree correctly records spans in independent async contexts."""

    # Create independent async tasks
    async def task1():
        with context_subtree() as tree:
            with logfire.span('task1'):
                with logfire.span('task1_child1'):
                    await asyncio.sleep(0.01)
                with logfire.span('task1_child2'):
                    await asyncio.sleep(0.01)
        return tree

    async def task2():
        with context_subtree() as tree:
            with logfire.span('task2'):
                with logfire.span('task2_child1'):
                    await asyncio.sleep(0.01)
                    with logfire.span('task2_grandchild'):
                        await asyncio.sleep(0.01)
        return tree

    # Execute tasks concurrently
    tree1, tree2 = await asyncio.gather(task1(), task2())
    assert isinstance(tree1, SpanTree)
    assert isinstance(tree2, SpanTree)

    # Verify that tree1 only contains spans from task1
    assert len(tree1.roots) == 1, 'tree1 should have exactly one root span'
    assert tree1.roots[0].name == 'task1', 'tree1 root should be task1'
    assert not tree1.any(lambda node: node.name == 'task2'), 'tree1 should not contain task2 spans'
    assert not tree1.any(lambda node: node.name == 'task2_child1'), 'tree1 should not contain task2_child1 spans'
    assert not tree1.any(lambda node: node.name == 'task2_grandchild'), (
        'tree1 should not contain task2_grandchild spans'
    )

    # Verify task1 children
    task1_root = tree1.roots[0]
    assert len(task1_root.children) == 2, 'task1 should have exactly two children'
    task1_child_names = {child.name for child in task1_root.children}
    assert task1_child_names == {
        'task1_child1',
        'task1_child2',
    }, "task1's children should be task1_child1 and task1_child2"

    # Verify that tree2 only contains spans from task2
    assert len(tree2.roots) == 1, 'tree2 should have exactly one root span'
    assert tree2.roots[0].name == 'task2', 'tree2 root should be task2'
    assert not tree2.any(lambda node: node.name == 'task1'), 'tree2 should not contain task1 spans'
    assert not tree2.any(lambda node: node.name == 'task1_child1'), 'tree2 should not contain task1_child1 spans'
    assert not tree2.any(lambda node: node.name == 'task1_child2'), 'tree2 should not contain task1_child2 spans'

    # Verify task2 structure
    task2_root = tree2.roots[0]
    assert len(task2_root.children) == 1, 'task2 should have exactly one child'
    assert task2_root.children[0].name == 'task2_child1', "task2's child should be task2_child1"

    # Verify grandchild
    task2_child = task2_root.children[0]
    assert len(task2_child.children) == 1, 'task2_child1 should have exactly one child'
    assert task2_child.children[0].name == 'task2_grandchild', "task2_child1's child should be task2_grandchild"


@pytest.fixture
def span_tree() -> SpanTree:
    """Build deterministic input for pure tree queries, which have no provider request to record with VCR.

    Live Logfire/OTel capture is exercised separately by the `context_subtree` tests above.
    """

    def make_span(
        name: str,
        span_id: int,
        parent_span_id: int | None,
        start: int,
        duration: int,
        **attributes: AttributeValue,
    ) -> SpanNode:
        start_timestamp = datetime.fromtimestamp(start, tz=UTC)
        return SpanNode(
            name=name,
            trace_id=1,
            span_id=span_id,
            parent_span_id=parent_span_id,
            start_timestamp=start_timestamp,
            end_timestamp=start_timestamp + timedelta(seconds=duration),
            attributes=attributes,
        )

    tree = SpanTree()
    tree.add_spans(
        [
            make_span('root', 1, None, 1, 11, level='0'),
            make_span('child1', 3, 1, 2, 5, level='1', type='important'),
            make_span('grandchild1', 5, 3, 3, 1, level='2', type='important'),
            make_span('grandchild2', 7, 3, 5, 1, level='2', type='normal'),
            make_span('child2', 9, 1, 8, 3, level='1', type='normal'),
            make_span('grandchild3', 11, 9, 9, 1, level='2', type='normal'),
        ]
    )
    return tree


async def test_span_tree_flattened(span_tree: SpanTree):
    """Test the __iter__ method of SpanTree."""
    assert len(list(span_tree)) == 6, 'Should have 6 spans in total'

    # Check that all expected nodes are in the flattened list, ordered by start_timestamp
    node_names = [node.name for node in span_tree]
    expected_names = ['root', 'child1', 'grandchild1', 'grandchild2', 'child2', 'grandchild3']
    assert node_names == expected_names


async def test_span_tree_find_all(span_tree: SpanTree):
    """Test the find_all method of SpanTree."""
    # Find nodes with important type
    important_nodes = list(span_tree.find(lambda node: node.attributes.get('type') == 'important'))
    assert len(important_nodes) == 2
    important_names = {node.name for node in important_nodes}
    assert important_names == {'child1', 'grandchild1'}

    # Find nodes with level 2
    level2_nodes = list(span_tree.find(lambda node: node.attributes.get('level') == '2'))
    assert len(level2_nodes) == 3
    level2_names = {node.name for node in level2_nodes}
    assert level2_names == {'grandchild1', 'grandchild2', 'grandchild3'}


async def test_span_tree_any(span_tree: SpanTree):
    """Test the any() method of SpanTree."""
    # Test existence of a node by name
    assert span_tree.any(lambda node: node.name == 'grandchild2')

    # Test non-existence
    assert not span_tree.any(lambda node: node.name == 'non_existent')

    # Test existence by attribute
    assert span_tree.any(lambda node: node.attributes.get('type') == 'important')


async def test_span_node_find_children(span_tree: SpanTree):
    """Test the find_children method of SpanNode."""
    root_node = span_tree.roots[0]
    assert root_node.name == 'root'

    # Find all children with a level attribute
    child_nodes = list(root_node.find_children(lambda node: 'level' in node.attributes))
    assert len(child_nodes) == 2

    # Check that the children have the expected names
    child_names = {node.name for node in child_nodes}
    assert child_names == {'child1', 'child2'}


async def test_span_node_first_child(span_tree: SpanTree):
    """Test the first_child method of SpanNode."""
    root_node = span_tree.roots[0]

    # Find first child with important type
    first_important_child = root_node.first_child(lambda node: node.attributes.get('type') == 'important')
    assert first_important_child is not None
    assert first_important_child.name == 'child1'

    # Test for non-existent attribute
    non_existent = root_node.first_child(lambda node: node.attributes.get('non_existent') == 'value')
    assert non_existent is None


async def test_span_node_any_child(span_tree: SpanTree):
    """Test the any_child method of SpanNode."""
    root_node = span_tree.roots[0]

    # Test existence of child with normal type
    assert root_node.any_child(lambda node: node.attributes.get('type') == 'normal')

    # Test non-existence
    assert not root_node.any_child(lambda node: node.name == 'non_existent')


async def test_span_node_find_descendants(span_tree: SpanTree):
    """Test the find_descendants method of SpanNode."""
    root_node = span_tree.roots[0]

    # Find all descendants with level 2
    level2_nodes = list(root_node.find_descendants(lambda node: node.attributes.get('level') == '2'))
    assert len(level2_nodes) == 3

    # Check that they have the expected names
    level2_names = {node.name for node in level2_nodes}
    assert level2_names == {'grandchild1', 'grandchild2', 'grandchild3'}

    # Test descendant counts
    assert root_node.matches({'min_descendant_count': 5, 'max_descendant_count': 5})
    assert not root_node.matches({'min_descendant_count': 4, 'max_descendant_count': 4})
    assert not root_node.matches({'min_descendant_count': 6, 'max_descendant_count': 6})

    child1_node = root_node.first_child(lambda node: node.name == 'child1')
    assert child1_node is not None
    assert child1_node.matches({'min_descendant_count': 2, 'max_descendant_count': 2})

    grandchild1_node = root_node.first_descendant(lambda node: node.name == 'grandchild1')
    assert grandchild1_node is not None
    assert grandchild1_node.matches({'max_descendant_count': 0})
    assert not root_node.matches({'max_descendant_count': 0})


async def test_span_node_descendants_order(span_tree: SpanTree):
    """Descendants are walked depth-first, visiting siblings in start order."""
    root_node = span_tree.roots[0]

    assert [node.name for node in root_node.descendants] == snapshot(
        ['child1', 'grandchild1', 'grandchild2', 'child2', 'grandchild3']
    )


def _span(name: str, span_id: int, parent_span_id: int | None) -> SpanNode:
    """Build a span that starts at `span_id` seconds, for in-memory tree tests, which have no provider request to record with VCR."""
    return SpanNode(
        name=name,
        trace_id=1,
        span_id=span_id,
        parent_span_id=parent_span_id,
        start_timestamp=datetime.fromtimestamp(span_id, tz=UTC),
        end_timestamp=datetime.fromtimestamp(span_id + 1, tz=UTC),
        attributes={},
    )


async def test_span_node_first_descendant_repeated_name():
    """With a repeated span name, the earlier span in depth-first order is returned first."""
    tree = SpanTree()
    tree.add_spans([_span('root', 1, None), _span('tool_call', 2, 1), _span('tool_call', 3, 1)])
    root_node = tree.roots[0]
    query = SpanQuery(name_equals='tool_call')

    first = root_node.first_descendant(query)
    assert first is not None
    assert first.span_id == 2
    assert [node.span_id for node in root_node.find_descendants(query)] == snapshot([2, 3])


async def test_span_node_descendants_order_with_pruning(span_tree: SpanTree):
    root_node = span_tree.roots[0]
    descendants = root_node.find_descendants(lambda _: True, stop_recursing_when={'name_equals': 'child1'})

    assert [node.name for node in descendants] == snapshot(['child1', 'child2', 'grandchild3'])


async def test_span_tree_add_spans_keeps_children_in_start_order():
    tree = SpanTree()
    tree.add_spans([_span('root', 1, None), _span('b', 3, 1)])
    tree.add_spans([_span('a', 2, 1)])
    root_node = tree.roots[0]

    assert [node.name for node in root_node.children] == snapshot(['a', 'b'])
    assert [node.name for node in root_node.descendants] == snapshot(['a', 'b'])


async def test_span_tree_add_spans_keeps_manually_attached_child():
    """A child attached with `add_child`, and never added to the tree, survives a rebuild."""
    tree = SpanTree()
    tree.add_spans([_span('root', 1, None)])
    tree.roots[0].add_child(_span('manual', 2, 1))
    tree.add_spans([_span('unrelated', 3, None)])

    assert [node.name for node in tree.roots[0].children] == snapshot(['manual'])


@pytest.mark.parametrize('attach_first', [True, False])
async def test_span_tree_add_spans_keeps_position_of_manually_attached_child(attach_first: bool):
    """A rebuild doesn't move a manually attached child, and doesn't compare its timestamps."""
    root = _span('root', 1, None)
    manual = _span('manual', 4, 1)
    manual.start_timestamp = manual.start_timestamp.replace(tzinfo=None)
    tree = SpanTree()
    if attach_first:
        root.add_child(manual)
    tree.add_spans([root, _span('b', 3, 1)])
    if not attach_first:
        root.add_child(manual)
    tree.add_spans([_span('a', 2, 1)])

    expected = ['manual', 'a', 'b'] if attach_first else ['a', 'manual', 'b']
    assert [node.name for node in root.children] == expected


async def test_span_tree_add_spans_places_reparented_span_in_start_order():
    tree = SpanTree()
    tree.add_spans([_span('root', 1, None), _span('p', 2, 1), _span('later', 4, 1), _span('moved', 3, 2)])
    tree.add_spans([_span('moved', 3, 1)])

    assert [node.name for node in tree.roots[0].children] == snapshot(['p', 'moved', 'later'])


async def test_span_tree_add_spans_removes_span_from_old_parent():
    tree = SpanTree()
    child = _span('c', 3, 1)
    tree.add_spans([_span('p', 1, None), _span('q', 2, None), child])
    child.parent_span_id = 2
    tree.add_spans([child])
    p, q = tree.roots

    assert [node.name for node in p.children] == snapshot([])
    assert [node.name for node in q.children] == snapshot(['c'])
    assert child.parent is q


async def test_span_tree_add_spans_removes_re_added_span_from_old_parent():
    """The same trace and span id, added again as a new node under another parent."""
    tree = SpanTree()
    tree.add_spans([_span('p', 1, None), _span('q', 2, None), _span('c', 3, 1)])
    tree.add_spans([_span('c', 3, 2)])
    p, q = tree.roots

    assert not p.any_descendant({'name_equals': 'c'})
    assert [node.name for node in q.descendants] == snapshot(['c'])


async def test_span_tree_add_spans_root_gains_then_loses_parent():
    tree = SpanTree()
    child = _span('c', 2, None)
    tree.add_spans([_span('p', 1, None), child])
    child.parent_span_id = 1
    tree.add_spans([child])
    assert [node.name for node in tree.roots] == snapshot(['p'])

    child.parent_span_id = None
    tree.add_spans([child])
    assert [node.name for node in tree.roots] == snapshot(['p', 'c'])
    assert tree.roots[0].children == []
    assert child.parent is None


@pytest.mark.parametrize('new_parent_span_id', [None, 99])
async def test_span_tree_add_spans_child_that_loses_its_parent_becomes_root(new_parent_span_id: int | None):
    """A span becomes a root both with no parent id and with a parent id that is not in the tree."""
    tree = SpanTree()
    child = _span('c', 2, 1)
    tree.add_spans([_span('p', 1, None), child, _span('grandchild', 3, 2)])
    child.parent_span_id = new_parent_span_id
    tree.add_spans([child])
    p, root_child = tree.roots

    assert p.descendants == []
    assert root_child is child
    assert child.ancestors == []
    assert [node.name for node in child.descendants] == snapshot(['grandchild'])


@pytest.mark.parametrize('new_parent_span_id', [None, 99])
async def test_span_tree_add_spans_clears_link_to_replaced_parent(new_parent_span_id: int | None):
    """The parent is added again as a new node in the same call in which its child leaves it."""
    tree = SpanTree()
    child = _span('c', 2, 1)
    tree.add_spans([_span('p', 1, None), child])
    child.parent_span_id = new_parent_span_id
    tree.add_spans([_span('p', 1, None), child])
    p, root_child = tree.roots

    assert p.children == []
    assert root_child is child
    assert child.parent is None


async def test_span_node_matches(span_tree: SpanTree):
    """Test the matches method of SpanNode."""
    root_node = span_tree.roots[0]
    child1_node = root_node.first_child(lambda node: node.name == 'child1')
    assert child1_node is not None

    # Test matches by name
    assert child1_node.matches(SpanQuery(name_equals='child1'))
    assert not child1_node.matches(SpanQuery(name_equals='child2'))

    # Test matches by attributes
    assert child1_node.matches(SpanQuery(has_attributes={'level': '1', 'type': 'important'}))
    assert not child1_node.matches(SpanQuery(has_attributes={'level': '2', 'type': 'important'}))

    # Test matches by both name and attributes
    assert child1_node.matches(SpanQuery(name_equals='child1', has_attributes={'type': 'important'}))
    assert not child1_node.matches(SpanQuery(name_equals='child1', has_attributes={'type': 'normal'}))


async def test_span_node_matches_json_serialized_attributes():
    """Test that has_attributes matches dict and list values that are stored as JSON strings."""
    with context_subtree() as tree:
        with logfire.span(
            'span',
            dict_attr={'foo': 1, 'bar': {'baz': True}},
            list_attr=[1, 2, 3],
            str_attr='hello',
            numeric_str='42',
            bool_str='true',
            deep_str='[' * 10000 + ']' * 10000,
            big_int_str='{"a": ' + '1' * 5_000 + '}',
        ):
            pass

    assert isinstance(tree, SpanTree)
    node = tree.roots[0]
    # Logfire stores dict and list attribute values as JSON strings
    assert isinstance(node.attributes['dict_attr'], str)
    assert isinstance(node.attributes['list_attr'], str)

    # Dict attribute queried as a dict
    assert node.matches(SpanQuery(has_attributes={'dict_attr': {'foo': 1, 'bar': {'baz': True}}}))
    assert not node.matches(SpanQuery(has_attributes={'dict_attr': {'foo': 1, 'bar': {'baz': False}}}))
    assert not node.matches(SpanQuery(has_attributes={'dict_attr': {'wrong': 1}}))

    # List attribute queried as a list
    assert node.matches(SpanQuery(has_attributes={'list_attr': [1, 2, 3]}))
    assert not node.matches(SpanQuery(has_attributes={'list_attr': [1, 2, 4]}))

    # Combined with a plain string condition
    assert node.matches(SpanQuery(has_attributes={'dict_attr': {'foo': 1, 'bar': {'baz': True}}, 'str_attr': 'hello'}))

    # A stored string is not deserialized when the query value is a primitive:
    # the string '42' must not match the int 42, nor 'true' the bool True
    assert node.matches(SpanQuery(has_attributes={'numeric_str': '42'}))
    assert not node.matches(SpanQuery(has_attributes={'numeric_str': 42}))
    assert not node.matches(SpanQuery(has_attributes={'bool_str': True}))

    # A stored string that isn't valid JSON doesn't match a dict query, and neither does a missing attribute
    assert not node.matches(SpanQuery(has_attributes={'str_attr': {'key': 'val'}}))
    assert not node.matches(SpanQuery(has_attributes={'missing': {'key': 'val'}}))

    # A pathologically nested stored string doesn't crash matching
    assert not node.matches(SpanQuery(has_attributes={'deep_str': [1]}))
    # Nor does one holding an integer past the digit limit
    assert not node.matches(SpanQuery(has_attributes={'big_int_str': {'a': 1}}))


async def test_span_node_matches_native_sequence_attributes():
    """Test that a list query value matches a sequence attribute stored natively as a tuple by the OTel SDK."""
    from opentelemetry import trace as otel_trace

    tracer = otel_trace.get_tracer(__name__)
    with context_subtree() as tree:
        with tracer.start_as_current_span('span', attributes={'seq_attr': [1, 2, 3]}):
            pass

    assert isinstance(tree, SpanTree)
    node = tree.roots[0]
    # The OTel SDK stores sequence attribute values as tuples
    assert node.attributes['seq_attr'] == (1, 2, 3)

    assert node.matches(SpanQuery(has_attributes={'seq_attr': [1, 2, 3]}))
    assert not node.matches(SpanQuery(has_attributes={'seq_attr': [1, 2]}))


@pytest.mark.parametrize(
    'stored,expected,matches',
    [
        pytest.param(1, True, False, id='int-vs-true'),
        pytest.param(True, 1, False, id='bool-vs-int'),
        pytest.param(0, False, False, id='int-vs-false'),
        pytest.param(1.0, True, False, id='float-vs-true'),
        pytest.param('{"v": 1}', {'v': True}, False, id='json-dict'),
        pytest.param('{"v": [{"w": true}]}', {'v': [{'w': 1}]}, False, id='json-nested'),
        pytest.param('[true, 2]', [1, 2], False, id='json-list'),
        pytest.param({'v': 1}, {'v': True}, False, id='native-dict'),
        pytest.param((1, 2), [True, 2], False, id='tuple-vs-list'),
        pytest.param((True, 2), (1, 2), False, id='tuple-vs-tuple'),
        pytest.param({'v': (1, {'w': True})}, {'v': (1, {'w': 1})}, False, id='nested-tuple'),
        pytest.param(True, True, True, id='bool'),
        pytest.param(1, 1.0, True, id='int-vs-float'),
        pytest.param('{"v": 1}', {'v': 1.0}, True, id='json-int-vs-float'),
        pytest.param((1, True), [1.0, True], True, id='tuple-mixed'),
    ],
)
def test_span_node_attribute_boolean_does_not_match_number(
    stored: AttributeValue, expected: AttributeValue, matches: bool
):
    """Attribute matching is an in-memory comparison: there is no provider request for a cassette to record."""
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    node = SpanNode(
        name='span',
        trace_id=1,
        span_id=1,
        parent_span_id=None,
        start_timestamp=timestamp,
        end_timestamp=timestamp,
        attributes={'value': stored},
    )
    assert node.matches(SpanQuery(has_attributes={'value': expected})) is matches


@pytest.mark.parametrize(
    'attribute_value,expected',
    [
        pytest.param([1, 2], [1, 2], id='flat-sequence'),
        pytest.param({'nested': [1, 'value', None]}, {'nested': [1, 'value', None]}, id='nested-mapping'),
        pytest.param([1, 'value', None], [1, 'value', None], id='mixed-sequence'),
        pytest.param(None, None, id='null'),
        pytest.param(b'value', 'value', id='legacy-byte-string'),
    ],
)
def test_span_tree_attribute_json_roundtrip(attribute_value: AttributeValue, expected: AttributeValue):
    readable_span = ReadableSpan(
        name='span',
        context=SpanContext(trace_id=1, span_id=1, is_remote=False),
        attributes={'value': attribute_value},
        start_time=1_000_000_000,
        end_time=2_000_000_000,
    )
    span_tree = SpanTree()
    span_tree.add_readable_spans([readable_span])
    restored = SPAN_TREE_ADAPTER.validate_json(SPAN_TREE_ADAPTER.dump_json(span_tree))
    assert restored.roots[0].attributes['value'] == expected
    assert restored.roots[0].matches(SpanQuery(has_attributes={'value': expected}))


def test_span_tree_byte_encoding_is_unchanged(span_tree: SpanTree):
    span_tree.roots[0].attributes['value'] = b'\xff'
    with pytest.raises(PydanticSerializationError, match='utf-8'):
        SPAN_TREE_ADAPTER.dump_json(span_tree)


def test_span_node_null_attribute_query_matches_missing_key(span_tree: SpanTree):
    node = span_tree.roots[0]
    node.attributes['nullable'] = None
    assert node.matches(SpanQuery(has_attributes={'nullable': None}))
    assert node.matches(SpanQuery(has_attributes={'missing': None}))
    assert not node.matches(SpanQuery(has_attributes={'missing': 'value'}))
    assert node.matches(SpanQuery(has_attributes={'nullable': None}, has_attribute_keys=['nullable']))
    assert not node.matches(SpanQuery(has_attributes={'missing': None}, has_attribute_keys=['missing']))


async def test_span_tree_repr(span_tree: SpanTree):
    assert repr(SpanTree()) == snapshot('<SpanTree />')
    assert str(span_tree) == snapshot('<SpanTree num_roots=1 total_spans=6 />')
    assert repr(span_tree) == snapshot("""\
<SpanTree>
  <SpanNode name='root' >
    <SpanNode name='child1' >
      <SpanNode name='grandchild1' />
      <SpanNode name='grandchild2' />
    </SpanNode>
    <SpanNode name='child2' >
      <SpanNode name='grandchild3' />
    </SpanNode>
  </SpanNode>
</SpanTree>\
""")
    assert span_tree.repr_xml(include_children=False) == snapshot("""\
<SpanTree>
  <SpanNode name='root' children=... />
</SpanTree>\
""")
    assert span_tree.repr_xml(include_span_id=True) == snapshot("""\
<SpanTree>
  <SpanNode name='root' span_id='0000000000000001' >
    <SpanNode name='child1' span_id='0000000000000003' >
      <SpanNode name='grandchild1' span_id='0000000000000005' />
      <SpanNode name='grandchild2' span_id='0000000000000007' />
    </SpanNode>
    <SpanNode name='child2' span_id='0000000000000009' >
      <SpanNode name='grandchild3' span_id='000000000000000b' />
    </SpanNode>
  </SpanNode>
</SpanTree>\
""")
    assert span_tree.repr_xml(include_trace_id=True) == snapshot("""\
<SpanTree>
  <SpanNode name='root' trace_id='00000000000000000000000000000001' >
    <SpanNode name='child1' trace_id='00000000000000000000000000000001' >
      <SpanNode name='grandchild1' trace_id='00000000000000000000000000000001' />
      <SpanNode name='grandchild2' trace_id='00000000000000000000000000000001' />
    </SpanNode>
    <SpanNode name='child2' trace_id='00000000000000000000000000000001' >
      <SpanNode name='grandchild3' trace_id='00000000000000000000000000000001' />
    </SpanNode>
  </SpanNode>
</SpanTree>\
""")
    assert span_tree.repr_xml(include_start_timestamp=True) == snapshot("""\
<SpanTree>
  <SpanNode name='root' start_timestamp='1970-01-01T00:00:01+00:00' >
    <SpanNode name='child1' start_timestamp='1970-01-01T00:00:02+00:00' >
      <SpanNode name='grandchild1' start_timestamp='1970-01-01T00:00:03+00:00' />
      <SpanNode name='grandchild2' start_timestamp='1970-01-01T00:00:05+00:00' />
    </SpanNode>
    <SpanNode name='child2' start_timestamp='1970-01-01T00:00:08+00:00' >
      <SpanNode name='grandchild3' start_timestamp='1970-01-01T00:00:09+00:00' />
    </SpanNode>
  </SpanNode>
</SpanTree>\
""")
    assert span_tree.repr_xml(include_duration=True) == snapshot("""\
<SpanTree>
  <SpanNode name='root' duration='0:00:11' >
    <SpanNode name='child1' duration='0:00:05' >
      <SpanNode name='grandchild1' duration='0:00:01' />
      <SpanNode name='grandchild2' duration='0:00:01' />
    </SpanNode>
    <SpanNode name='child2' duration='0:00:03' >
      <SpanNode name='grandchild3' duration='0:00:01' />
    </SpanNode>
  </SpanNode>
</SpanTree>\
""")


async def test_span_node_repr(span_tree: SpanTree):
    node = span_tree.first({'name_equals': 'child2'})
    assert node is not None

    leaf_node = span_tree.first({'name_equals': 'grandchild1'})
    assert str(leaf_node) == snapshot("<SpanNode name='grandchild1' span_id='0000000000000005' />")

    assert str(node) == snapshot("<SpanNode name='child2' span_id='0000000000000009'>...</SpanNode>")
    assert repr(node) == snapshot("""\
<SpanNode name='child2' >
  <SpanNode name='grandchild3' />
</SpanNode>\
""")
    assert node.repr_xml(include_children=False) == snapshot("<SpanNode name='child2' children=... />")
    assert node.repr_xml(include_span_id=True) == snapshot("""\
<SpanNode name='child2' span_id='0000000000000009' >
  <SpanNode name='grandchild3' span_id='000000000000000b' />
</SpanNode>\
""")
    assert node.repr_xml(include_trace_id=True) == snapshot("""\
<SpanNode name='child2' trace_id='00000000000000000000000000000001' >
  <SpanNode name='grandchild3' trace_id='00000000000000000000000000000001' />
</SpanNode>\
""")
    assert node.repr_xml(include_start_timestamp=True) == snapshot("""\
<SpanNode name='child2' start_timestamp='1970-01-01T00:00:08+00:00' >
  <SpanNode name='grandchild3' start_timestamp='1970-01-01T00:00:09+00:00' />
</SpanNode>\
""")
    assert node.repr_xml(include_duration=True) == snapshot("""\
<SpanNode name='child2' duration='0:00:03' >
  <SpanNode name='grandchild3' duration='0:00:01' />
</SpanNode>\
""")


async def test_span_tree_ancestors_methods():
    """Test the ancestor traversal methods in SpanNode."""
    # Create spans with a deep structure for testing ancestor methods
    with context_subtree() as tree:
        with logfire.span('root', depth=0):
            with logfire.span('level1', depth=1):
                with logfire.span('level2', depth=2):
                    with logfire.span('level3', depth=3):
                        with logfire.span('leaf', depth=4):
                            # Add a log message to test nested logs
                            logfire.info('This is a leaf node log message')
    assert isinstance(tree, SpanTree)

    # Get the leaf node
    leaf_node = tree.first(lambda node: node.name == 'leaf')
    assert leaf_node is not None

    # Test find_ancestors
    ancestors = list(leaf_node.find_ancestors(lambda node: True))
    assert len(ancestors) == 4
    ancestor_names = [node.name for node in ancestors]
    assert ancestor_names == ['level3', 'level2', 'level1', 'root']

    # Test first_ancestor by name instead of depth comparison to avoid type issues
    level2_ancestor = leaf_node.first_ancestor(lambda node: node.name == 'level2')
    assert level2_ancestor is not None
    assert level2_ancestor.name == 'level2'

    # Test any_ancestor
    assert leaf_node.any_ancestor(lambda node: node.name == 'root')
    assert not leaf_node.any_ancestor(lambda node: node.name == 'non_existent')

    # Test ancestor query matches
    assert leaf_node.matches({'min_depth': 4, 'max_depth': 4})
    assert not leaf_node.matches({'min_depth': 3, 'max_depth': 3})
    assert not leaf_node.matches({'min_depth': 5, 'max_depth': 5})

    root_node = tree.first(lambda node: node.name == 'root')
    assert root_node is not None
    assert root_node.matches({'max_depth': 0})
    assert not leaf_node.matches({'max_depth': 0})

    assert [node.name for node in leaf_node.ancestors] == ['level3', 'level2', 'level1', 'root']
    assert leaf_node.matches({'some_ancestor_has': {'name_equals': 'level1'}})
    assert not leaf_node.matches({'some_ancestor_has': {'name_equals': 'level4'}})

    assert not leaf_node.matches({'all_ancestors_have': {'name_matches_regex': 'level'}})
    assert leaf_node.matches({'all_ancestors_have': {'name_matches_regex': 'level|root'}})

    assert not leaf_node.matches({'no_ancestor_has': {'name_matches_regex': 'root'}})
    assert leaf_node.matches({'no_ancestor_has': {'name_matches_regex': 'abc'}})

    # Test stop_recursing_when:
    assert not leaf_node.matches(
        {'some_ancestor_has': {'name_equals': 'level1'}, 'stop_recursing_when': {'name_equals': 'level2'}}
    )
    assert leaf_node.matches(
        {'all_ancestors_have': {'name_matches_regex': 'level'}, 'stop_recursing_when': {'name_equals': 'level1'}}
    )
    assert leaf_node.matches(
        {'no_ancestor_has': {'name_matches_regex': 'root'}, 'stop_recursing_when': {'name_equals': 'level1'}}
    )

    # Pruned results are reused by each recursive condition and must be reusable
    # collections rather than one-shot generators.
    assert not leaf_node.matches(
        {
            'all_ancestors_have': {'name_matches_regex': 'level|root'},
            'no_ancestor_has': {'name_equals': 'root'},
            'stop_recursing_when': {'name_equals': 'never'},
        }
    )


async def test_span_tree_descendants_methods():
    """Test the descendant traversal methods in SpanNode."""
    # Create spans with a deep structure for testing descendant methods
    with context_subtree() as tree:
        with logfire.span('root', depth=0):
            with logfire.span('level1', depth=1):
                with logfire.span('level2', depth=2):
                    with logfire.span('level3', depth=3):
                        logfire.info('leaf', depth=4)
    assert isinstance(tree, SpanTree)

    # Get the root node
    root_node = tree.roots[0]
    assert root_node.name == 'root'

    # Test find_descendants
    descendants = list(root_node.find_descendants(lambda node: True))
    assert len(descendants) == 4
    descendant_names = [node.name for node in descendants]
    assert descendant_names == ['level1', 'level2', 'level3', 'leaf']

    # Test first_descendant
    level2_descendant = root_node.first_descendant(lambda node: node.name == 'level2')
    assert level2_descendant is not None
    assert level2_descendant.name == 'level2'

    # Test any_descendant
    assert root_node.any_descendant(lambda node: node.name == 'leaf')
    assert not root_node.any_descendant(lambda node: node.name == 'non_existent')

    # Test descendant-related conditions in matches function
    # Test some_descendant_has
    assert root_node.matches({'some_descendant_has': {'name_equals': 'leaf'}})

    level2_node = root_node.first_descendant(lambda node: node.name == 'level2')
    assert level2_node is not None
    assert level2_node.matches({'some_descendant_has': {'name_equals': 'leaf'}})
    assert not level2_node.matches({'some_descendant_has': {'name_equals': 'level1'}})

    # Test all_descendants_have
    assert root_node.matches({'all_descendants_have': {'has_attribute_keys': ['depth']}})
    assert root_node.matches({'some_descendant_has': {'has_attributes': {'depth': 3}}})
    assert not root_node.matches({'all_descendants_have': {'has_attributes': {'depth': 3}}})

    # Test no_descendant_has
    no_descendant_query: SpanQuery = {'no_descendant_has': {'name_equals': 'non_existent'}}
    assert root_node.matches(no_descendant_query)

    level1_node = root_node.first_descendant(lambda node: node.name == 'level1')
    assert level1_node is not None
    assert level1_node.matches({'no_descendant_has': {'name_equals': 'level1'}})
    assert not level1_node.matches({'no_descendant_has': {'name_equals': 'level2'}})

    # Test complex descendant queries
    assert root_node.matches({'some_descendant_has': {'name_equals': 'leaf', 'has_attributes': {'depth': 4}}})

    # Test descendant queries with logical combinations
    logical_descendant_query: SpanQuery = {
        'some_descendant_has': {'and_': [{'name_contains': 'level'}, {'has_attributes': {'depth': 2}}]}
    }
    assert root_node.matches(logical_descendant_query)

    level3_node = root_node.first_descendant(lambda node: node.name == 'level3')
    assert level3_node is not None
    assert not level3_node.matches(logical_descendant_query)

    # Test descendant queries with negation
    negated_descendant_query: SpanQuery = {'no_descendant_has': {'not_': {'has_attributes': {'depth': 4}}}}
    assert not root_node.matches(negated_descendant_query)  # Should fail because level3 has depth=3

    leaf_node = root_node.first_descendant(lambda node: node.name == 'leaf')
    assert leaf_node is not None
    assert leaf_node.matches(negated_descendant_query)
    assert leaf_node.matches({'no_descendant_has': {'has_attributes': {'depth': 4}}})

    # Test stop_recursing_when:
    assert not root_node.matches(
        {'some_descendant_has': {'name_equals': 'leaf'}, 'stop_recursing_when': {'name_equals': 'level2'}}
    )
    assert root_node.matches(
        {'all_descendants_have': {'has_attribute_keys': ['depth']}, 'stop_recursing_when': {'name_equals': 'level2'}}
    )
    assert root_node.matches(
        {'no_descendant_has': {'name_equals': 'leaf'}, 'stop_recursing_when': {'name_equals': 'level3'}}
    )


async def test_span_query_stop_recursing_when_with_multiple_conditions():
    """Regression test for https://github.com/pydantic/pydantic-ai/issues/7484.

    When `stop_recursing_when` was present, the pruned descendants/ancestors were cached as a
    generator rather than a list, so only the first descendant/ancestor condition in the query saw
    any nodes and every later condition was evaluated against an (at least partially) exhausted
    iterator: `no_*_has` and `all_*_have` passed vacuously, `some_*_has` failed vacuously.
    """
    with context_subtree() as tree:
        with logfire.span('root', depth=0):
            with logfire.span('level1', depth=1):
                with logfire.span('level2', depth=2):
                    with logfire.span('level3', depth=3):
                        logfire.info('leaf', depth=4)
    assert isinstance(tree, SpanTree)

    root_node = tree.roots[0]
    leaf_node = root_node.first_descendant(lambda node: node.name == 'leaf')
    assert leaf_node is not None

    # An inert prune (matching no node) must not change the result of any multi-condition query.
    # `no_descendant_has` after another descendant condition: `level2` is a descendant, so this must fail.
    query: SpanQuery = {
        'all_descendants_have': {'has_attribute_keys': ['depth']},
        'no_descendant_has': {'name_equals': 'level2'},
    }
    assert not root_node.matches(query)
    assert not root_node.matches({**query, 'stop_recursing_when': {'name_equals': 'never-matches'}})

    # `all_descendants_have` after another descendant condition: `leaf` does not contain `level`.
    query = {
        'some_descendant_has': {'name_equals': 'leaf'},
        'all_descendants_have': {'name_contains': 'level'},
    }
    assert not root_node.matches(query)
    assert not root_node.matches({**query, 'stop_recursing_when': {'name_equals': 'never-matches'}})

    # Same on the ancestor side: `root` is an ancestor of the leaf, so this must fail.
    query = {
        'all_ancestors_have': {'has_attribute_keys': ['depth']},
        'no_ancestor_has': {'name_equals': 'root'},
    }
    assert not leaf_node.matches(query)
    assert not leaf_node.matches({**query, 'stop_recursing_when': {'name_equals': 'never-matches'}})

    # `root` does not contain `level`.
    query = {
        'some_ancestor_has': {'name_equals': 'root'},
        'all_ancestors_have': {'name_contains': 'level'},
    }
    assert not leaf_node.matches(query)
    assert not leaf_node.matches({**query, 'stop_recursing_when': {'name_equals': 'never-matches'}})

    # An effective prune applies to every condition in the query, not just the first: pruning at
    # `level2` leaves `level1` and `level2`, so `no_descendant_has` must fail even though
    # `some_descendant_has` already consumed past it.
    assert not root_node.matches(
        {
            'some_descendant_has': {'name_equals': 'level2'},
            'no_descendant_has': {'name_equals': 'level1'},
            'stop_recursing_when': {'name_equals': 'level2'},
        }
    )
    assert not leaf_node.matches(
        {
            'some_ancestor_has': {'name_equals': 'level2'},
            'no_ancestor_has': {'name_equals': 'level3'},
            'stop_recursing_when': {'name_equals': 'level2'},
        }
    )

    # Splitting each condition into its own `and_` sub-query, each carrying its own prune,
    # behaves identically to the combined queries above.
    assert not root_node.matches(
        {
            'and_': [
                {'some_descendant_has': {'name_equals': 'level2'}, 'stop_recursing_when': {'name_equals': 'level2'}},
                {'no_descendant_has': {'name_equals': 'level1'}, 'stop_recursing_when': {'name_equals': 'level2'}},
            ]
        }
    )
    assert root_node.matches(
        {
            'and_': [
                {'some_descendant_has': {'name_equals': 'level2'}, 'stop_recursing_when': {'name_equals': 'level2'}},
                {'no_descendant_has': {'name_equals': 'level3'}, 'stop_recursing_when': {'name_equals': 'level2'}},
            ]
        }
    )
    assert root_node.matches(
        {
            'some_descendant_has': {'name_equals': 'level2'},
            'no_descendant_has': {'name_equals': 'level3'},
            'stop_recursing_when': {'name_equals': 'level2'},
        }
    )


async def test_log_levels_and_exceptions():
    """Test recording different log levels and exceptions in spans."""
    with context_subtree() as tree:
        # Test different log levels
        with logfire.span('parent_span'):
            logfire.debug('Debug message')
            logfire.info('Info message')
            logfire.warn('Warning message')

            # Create child span with error
            with logfire.span('error_child') as error_span:
                logfire.error('Error occurred')
                # Record exception
                try:
                    raise ValueError('Test exception')
                except ValueError as e:
                    error_span.record_exception(e)
    assert isinstance(tree, SpanTree)

    # Verify log levels are preserved
    parent_span = tree.first(lambda node: node.name == 'parent_span')
    assert parent_span is not None

    # Find the error child span
    error_child = parent_span.first_child(lambda node: node.name == 'error_child')
    assert error_child is not None

    # Verify attributes reflect log levels and exceptions
    log_nodes = list(
        parent_span.find_descendants(
            lambda node: (
                'Debug message' in str(node.attributes)
                or 'Info message' in str(node.attributes)
                or 'Warning message' in str(node.attributes)
                or 'Error occurred' in str(node.attributes)
            )
        )
    )
    assert len(log_nodes) > 0, 'Should have log messages as spans'


async def test_span_query_basics(span_tree: SpanTree):
    """Test basic SpanQuery conditions on a span tree."""
    # Test name equality condition
    name_equals_query: SpanQuery = {'name_equals': 'child1'}
    matched_node = span_tree.first(name_equals_query)
    assert matched_node is not None
    assert matched_node.name == 'child1'

    # Test name contains condition
    name_contains_query: SpanQuery = {'name_contains': 'child'}
    matched_nodes = list(span_tree.find(name_contains_query))
    assert len(matched_nodes) == 5  # All nodes with "child" in name
    assert all('child' in node.name for node in matched_nodes)

    # Test name regex match condition
    name_regex_query: SpanQuery = {'name_matches_regex': r'^grand.*\d$'}
    matched_nodes = list(span_tree.find(name_regex_query))
    assert len(matched_nodes) == 3  # All grandchild nodes
    assert all(node.name.startswith('grand') and node.name[-1].isdigit() for node in matched_nodes)

    # Test has_attributes condition
    attr_query: SpanQuery = {'has_attributes': {'level': '1', 'type': 'important'}}
    matched_node = span_tree.first(attr_query)
    assert matched_node is not None
    assert matched_node.name == 'child1'
    assert matched_node.attributes.get('level') == '1'
    assert matched_node.attributes.get('type') == 'important'

    # Test has_attribute_keys condition
    attr_keys_query: SpanQuery = {'has_attribute_keys': ['level', 'type']}
    matched_nodes = list(span_tree.find(attr_keys_query))
    assert len(matched_nodes) == 5  # All nodes except root have both keys
    assert all('level' in node.attributes and 'type' in node.attributes for node in matched_nodes)


async def test_span_query_negation():
    """Test negation in SpanQuery."""

    # Create a simple tree for testing negation
    with context_subtree() as tree:
        with logfire.span('parent', category='main'):
            with logfire.span('child1', category='important'):
                pass
            with logfire.span('child2', category='normal'):
                pass
    assert isinstance(tree, SpanTree)

    # Test negation of name attribute
    not_query: SpanQuery = {'not_': {'name_equals': 'child1'}}
    matched_nodes = list(tree.find(not_query))
    assert len(matched_nodes) == 2
    assert all(node.name != 'child1' for node in matched_nodes)

    # Test negation of attribute condition
    not_attr_query: SpanQuery = {'not_': {'has_attributes': {'category': 'important'}}}
    matched_nodes = list(tree.find(not_attr_query))
    assert len(matched_nodes) == 2
    assert all(node.attributes.get('category') != 'important' for node in matched_nodes)

    # Test direct negation using the matches function
    parent_node = tree.first(lambda node: node.name == 'parent')
    assert parent_node is not None

    assert parent_node.matches({'name_equals': 'parent'})
    assert not parent_node.matches({'not_': {'name_equals': 'parent'}})


async def test_span_query_logical_combinations():
    """Test logical combinations (AND/OR) in SpanQuery."""

    with context_subtree() as tree:
        with logfire.span('root1', level='0'):
            with logfire.span('child1', level='1', category='important'):
                pass
            with logfire.span('child2', level='1', category='normal'):
                pass
            with logfire.span('special', level='1', category='important', priority='high'):
                pass
    assert isinstance(tree, SpanTree)

    # Test AND logic
    and_query: SpanQuery = {'and_': [{'name_contains': '1'}, {'has_attributes': {'level': '1'}}]}
    matched_nodes = list(tree.find(and_query))
    assert len(matched_nodes) == 1, matched_nodes
    assert all(node.name in ['child1'] for node in matched_nodes)

    # Test OR logic
    or_query: SpanQuery = {'or_': [{'name_contains': '2'}, {'has_attributes': {'level': '0'}}]}
    matched_nodes = list(tree.find(or_query))
    assert len(matched_nodes) == 2
    assert any(node.name == 'child2' for node in matched_nodes)
    assert any(node.attributes.get('level') == '0' for node in matched_nodes)

    # Test complex combination (AND + OR)
    complex_query: SpanQuery = {
        'and_': [
            {'has_attributes': {'level': '1'}},
            {'or_': [{'has_attributes': {'category': 'important'}}, {'name_equals': 'child2'}]},
        ]
    }
    matched_nodes = list(tree.find(complex_query))
    assert len(matched_nodes) == 3  # child1, child2, special
    matched_names = [node.name for node in matched_nodes]
    assert set(matched_names) == {'child1', 'child2', 'special'}


async def test_span_query_timing_conditions():
    """Test timing-related conditions in SpanQuery."""
    from datetime import timedelta

    with context_subtree() as tree:
        with logfire.span('fast_operation'):
            pass

        with logfire.span('medium_operation'):
            logfire.info('add a wait')

        with logfire.span('slow_operation'):
            logfire.info('add a wait')
            logfire.info('add a wait')
    assert isinstance(tree, SpanTree)

    durations = sorted([node.duration for node in tree if node.duration > timedelta(seconds=0)])
    fast_threshold = (durations[0] + durations[1]) / 2
    medium_threshold = (durations[1] + durations[2]) / 2

    # Test min_duration
    min_duration_query: SpanQuery = {'min_duration': fast_threshold}
    matched_nodes = list(tree.find(min_duration_query))
    assert len(matched_nodes) == 2
    assert 'fast_operation' not in [node.name for node in matched_nodes]

    # Test max_duration
    max_duration_queries: list[SpanQuery] = [
        {'min_duration': 0.001, 'max_duration': medium_threshold},
        {'min_duration': 0.001, 'max_duration': medium_threshold.seconds},
    ]
    for max_duration_query in max_duration_queries:
        matched_nodes = list(tree.find(max_duration_query))
        assert len(matched_nodes) == 2
        assert 'slow_operation' not in [node.name for node in matched_nodes]

    # Test min and max duration together using timedelta
    duration_range_query: SpanQuery = {
        'min_duration': fast_threshold,
        'max_duration': medium_threshold,
    }
    matched_node = tree.first(duration_range_query)
    assert matched_node is not None
    assert matched_node.name == 'medium_operation'


async def test_span_query_descendant_conditions():
    """Test descendant-related conditions in SpanQuery."""

    with context_subtree() as tree:
        with logfire.span('parent1'):
            with logfire.span('child1', type='important'):
                pass
            with logfire.span('child2', type='normal'):
                pass

        with logfire.span('parent2'):
            with logfire.span('child3', type='normal'):
                pass
            with logfire.span('child4', type='normal'):
                pass
    assert isinstance(tree, SpanTree)

    # Test some_child_has condition
    some_child_query: SpanQuery = {'some_child_has': {'has_attributes': {'type': 'important'}}}
    matched_node = tree.first(some_child_query)
    assert matched_node is not None
    assert matched_node.name == 'parent1'

    # Test all_children_have condition
    all_children_query: SpanQuery = {'all_children_have': {'has_attributes': {'type': 'normal'}}, 'min_child_count': 1}
    matched_node = tree.first(all_children_query)
    assert matched_node is not None
    assert matched_node.name == 'parent2'
    # A couple more tests for coverage reasons:
    assert tree.first({'all_children_have': {'has_attributes': {'type': 'unusual'}}, 'min_child_count': 1}) is None
    assert not matched_node.matches({'no_child_has': {'has_attributes': {'type': 'normal'}}})

    # Test no_child_has condition
    no_child_query: SpanQuery = {'no_child_has': {'has_attributes': {'type': 'important'}}, 'min_child_count': 1}
    matched_node = tree.first(no_child_query)
    assert matched_node is not None
    assert matched_node.name == 'parent2'


async def test_span_query_complex_hierarchical_conditions():
    """Test complex hierarchical queries with nested structures."""

    with context_subtree() as tree:
        with logfire.span('app', service='web'):
            with logfire.span('request', method='GET', path='/api/v1/users'):
                with logfire.span('db_query', table='users'):
                    pass
                with logfire.span('cache_lookup', cache='redis'):
                    pass
            with logfire.span('request', method='POST', path='/api/v1/users'):
                with logfire.span('db_query', table='users'):
                    pass
                with logfire.span('notification', channel='email'):
                    pass
    assert isinstance(tree, SpanTree)

    # Find the app span that has a POST request with a notification child
    complex_query: SpanQuery = {
        'name_equals': 'app',
        'some_child_has': {
            'name_equals': 'request',
            'has_attributes': {'method': 'POST'},
            'some_child_has': {'name_equals': 'notification'},
        },
    }

    matched_node = tree.first(complex_query)
    assert matched_node is not None
    assert matched_node.name == 'app'

    # Find request spans with both db_query and another operation
    request_with_db_and_other: SpanQuery = {
        'name_equals': 'request',
        'some_child_has': {'not_': {'name_equals': 'db_query'}},
    }

    matched_nodes = list(tree.find(request_with_db_and_other))
    assert len(matched_nodes) == 2  # Both requests have db_query and another operation


async def test_matches_function_directly():
    """Test the matches function directly with various SpanQuery combinations."""

    # Create a test span tree
    with context_subtree() as tree:
        with logfire.span('parent', level='1', category='main'):
            with logfire.span('child1', level='2', category='important'):
                pass
            with logfire.span('child2', level='2', category='normal'):
                pass
    assert isinstance(tree, SpanTree)

    parent_node = tree.roots[0]
    child1_node = parent_node.children[0]
    child2_node = parent_node.children[1]

    # Basic matches tests
    assert parent_node.matches({'name_equals': 'parent'})
    assert not child1_node.matches({'name_equals': 'parent'})

    # Test attribute matching
    assert parent_node.matches({'has_attributes': {'level': '1'}})
    assert not child1_node.matches({'has_attributes': {'level': '1'}})

    # Test logical combinations
    complex_query: SpanQuery = {'and_': [{'name_equals': 'child1'}, {'has_attributes': {'category': 'important'}}]}
    assert child1_node.matches(complex_query)
    assert not child2_node.matches(complex_query)

    # Test with descendants
    descendant_query: SpanQuery = {'some_child_has': {'name_equals': 'child1'}}
    assert parent_node.matches(descendant_query)
    assert not child1_node.matches(descendant_query)


async def test_span_query_child_count():
    """Test min_child_count and max_child_count conditions in SpanQuery."""

    # Create a tree with varying numbers of children
    with context_subtree() as tree:
        with logfire.span('parent_no_children'):
            pass

        with logfire.span('parent_one_child'):
            with logfire.span('child1'):
                pass

        with logfire.span('parent_two_children'):
            with logfire.span('child2'):
                pass
            with logfire.span('child3'):
                pass

        with logfire.span('parent_three_children'):
            with logfire.span('child4'):
                pass
            with logfire.span('child5'):
                pass
            with logfire.span('child6'):
                pass
    assert isinstance(tree, SpanTree)

    # Test min_child_count
    min_2_query: SpanQuery = {'min_child_count': 2}
    matched_nodes = list(tree.find(min_2_query))
    assert len(matched_nodes) == 2
    matched_names = {node.name for node in matched_nodes}
    assert matched_names == {'parent_two_children', 'parent_three_children'}

    # Test max_child_count
    max_1_query: SpanQuery = {'max_child_count': 1}
    matched_nodes = list(tree.find(max_1_query))
    assert len(matched_nodes) == 8  # parent_no_children, parent_one_child, and all the leaf nodes
    assert 'parent_two_children' not in {node.name for node in matched_nodes}
    assert 'parent_three_children' not in {node.name for node in matched_nodes}

    # Test both min and max together (range)
    child_range_query: SpanQuery = {'min_child_count': 1, 'max_child_count': 2}
    matched_nodes = list(tree.find(child_range_query))
    assert len(matched_nodes) == 2
    matched_names = {node.name for node in matched_nodes}
    assert matched_names == {'parent_one_child', 'parent_two_children'}

    # Test with other conditions
    complex_query: SpanQuery = {'name_contains': 'parent', 'min_child_count': 2}
    matched_nodes = list(tree.find(complex_query))
    assert len(matched_nodes) == 2
    assert all('parent' in node.name and len(node.children) >= 2 for node in matched_nodes)

    # Test direct usage of matches function
    parent_three = tree.first(lambda node: node.name == 'parent_three_children')
    assert parent_three is not None

    assert parent_three.matches({'min_child_count': 3})
    assert parent_three.matches({'min_child_count': 2, 'max_child_count': 3})
    assert not parent_three.matches({'max_child_count': 2})

    parent_no_children = tree.first(lambda node: node.name == 'parent_no_children')
    parent_one_child = tree.first(lambda node: node.name == 'parent_one_child')
    assert parent_no_children is not None
    assert parent_one_child is not None
    assert parent_no_children.matches({'max_child_count': 0})
    assert not parent_one_child.matches({'max_child_count': 0})

    # Test with logical operators
    logical_query: SpanQuery = {
        'and_': [{'name_contains': 'parent'}, {'min_child_count': 1}],
        'not_': {'max_child_count': 1},
    }
    matched_nodes = list(tree.find(logical_query))
    assert len(matched_nodes) == 2
    matched_names = {node.name for node in matched_nodes}
    assert matched_names == {'parent_two_children', 'parent_three_children'}


async def test_empty_sub_queries_are_real_conditions():
    """Empty sub-queries are applied as written, not skipped: `{}` matches every span and `or_: []` matches none."""
    with context_subtree() as tree:
        with logfire.span('root'):
            with logfire.span('child'):
                with logfire.span('grandchild'):
                    pass
    assert isinstance(tree, SpanTree)
    root = tree.roots[0]
    grandchild = root.children[0].children[0]

    assert not root.matches({'or_': []})
    assert not root.matches({'not_': {}})
    assert root.matches({'some_child_has': {}})
    assert not grandchild.matches({'some_child_has': {}})
    assert not root.matches({'no_child_has': {}})
    assert root.matches({'some_descendant_has': {}})
    assert not grandchild.matches({'some_descendant_has': {}})
    assert not root.matches({'no_descendant_has': {}})
    assert grandchild.matches({'some_ancestor_has': {}})
    assert not root.matches({'some_ancestor_has': {}})
    assert not grandchild.matches({'no_ancestor_has': {}})
    assert not root.matches({'some_descendant_has': {'name_equals': 'grandchild'}, 'stop_recursing_when': {}})
    assert not grandchild.matches({'some_ancestor_has': {'name_equals': 'root'}, 'stop_recursing_when': {}})


async def test_or_cannot_be_mixed(span_tree: SpanTree):
    with pytest.raises(ValueError) as exc_info:
        span_tree.first({'name_equals': 'child1', 'or_': [SpanQuery(name_equals='child2')]})
    assert str(exc_info.value) == snapshot("Cannot combine 'or_' conditions with other conditions at the same level")


async def test_context_subtree_custom_tracer_provider_without_add_span_processor(mocker: MockerFixture):
    """Test that context_subtree gracefully degrades when the TracerProvider lacks add_span_processor.

    This covers third-party TracerProviders like ddtrace's that don't implement
    the full OpenTelemetry SDK TracerProvider interface. See #3927.
    """

    mocker.patch('pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider', return_value=None)
    with context_subtree() as span_tree:
        pass
    assert str(span_tree) == snapshot(
        'The current TracerProvider (NoneType) does not support `add_span_processor`,'
        ' so span tree recording is not available.'
        ' Evaluation will still work, but `span_tree` will not be populated in evaluator results.'
    )


async def test_context_subtree_not_configured(mocker: MockerFixture):
    """A tracer provider that cannot take a span processor yields an error, not a tree."""
    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider', return_value=ProxyTracerProvider()
    )
    with context_subtree() as span_tree:
        pass
    assert str(span_tree) == snapshot(
        'To make use of the `span_tree` in an evaluator, you need to call '
        '`logfire.configure(...)` before running an evaluation. For more information, '
        'refer to the documentation at '
        'https://pydantic.dev/docs/ai/evals/evaluators/span-based/.'
    )


async def test_run_task_without_span_capture_when_task_raises(mocker: MockerFixture):
    """`run_task` records no span metrics when a failing task has no span tree to extract them from.

    Without a span-capturing tracer provider `context_subtree()` yields a `SpanTreeRecordingError`
    rather than a `SpanTree`, so there is nothing to extract and the original error still propagates.
    """
    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider', return_value=ProxyTracerProvider()
    )
    with pytest.raises(RuntimeError, match='boom'):
        with run_task() as get_eval_context_kwargs:
            raise RuntimeError('boom')

    kwargs = get_eval_context_kwargs()  # pyright: ignore[reportPossiblyUnboundVariable]
    assert isinstance(kwargs['_span_tree'], SpanTreeRecordingError)
    assert kwargs['metrics'] == {}
    assert CURRENT_TASK_RUN.get() is None


async def test_context_subtree_finalizes_tree_on_exception():
    """Spans completed before an exception are still added to the yielded SpanTree.

    Regression test for #6927: the tree was only finalized after the inner span
    context exited normally, so an exception escaping `context_subtree()` left the
    yielded tree empty even though spans had completed before the failure.
    """
    with pytest.raises(RuntimeError, match='boom'):
        with context_subtree() as tree:
            with logfire.span('before-error'):
                pass
            raise RuntimeError('boom')

    assert isinstance(tree, SpanTree)  # pyright: ignore[reportPossiblyUnboundVariable]
    assert [node.name for node in tree] == ['before-error']


async def test_context_subtree_clears_exporter_on_exception():
    """The span exporter does not retain spans when an exception escapes the context.

    Regression test for #6927: the exporter context was only cleared after the
    yield in `_context_subtree_spans`, so failed evaluations leaked their completed
    spans into the shared in-memory exporter.
    """
    exporter = _add_context_span_exporter()
    assert isinstance(exporter, _ContextInMemorySpanExporter)
    exporter._finished_spans.clear()  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(RuntimeError, match='boom'):
        with context_subtree():
            with logfire.span('before-error'):
                pass
            raise RuntimeError('boom')

    # Assert on the mapping, not on `get_finished_spans()`: the flattened view would also be
    # empty if the context's key survived holding an empty list, which is the unbounded-growth
    # half of #6927.
    assert exporter._finished_spans == {}  # pyright: ignore[reportPrivateUsage]


class RecordingTracerProvider:
    def __init__(self) -> None:
        self.processors: list[SpanProcessor] = []

    def add_span_processor(self, span_processor: SpanProcessor) -> None:
        self.processors.append(span_processor)


# `pydantic_evals/otel` makes no provider HTTP calls, and the exporter cache is not reachable through
# the public API, so the exporter-cache tests below are unit tests rather than VCR tests. They still
# drive `context_subtree()` itself rather than `_add_context_span_exporter`; most reach into the cache
# only to assert its state, and the one that seeds it by hand says so in its own docstring.


async def test_context_subtree_records_after_tracer_provider_shutdown():
    """A shut-down exporter must not be served from the cache.

    `TracerProvider.shutdown()` stops the exporter attached to it, but the provider keeps its
    identity, so the cache kept handing back the stopped exporter -- which drops every span it is
    given -- and `context_subtree()` silently yielded an empty tree from then on.
    """
    with context_subtree() as before_shutdown:
        with logfire.span('before_shutdown'):
            pass
    assert isinstance(before_shutdown, SpanTree)
    assert [node.name for node in before_shutdown.roots] == ['before_shutdown']

    logfire.shutdown(flush=False)

    with context_subtree() as after_shutdown:
        with logfire.span('after_shutdown'):
            pass
    assert isinstance(after_shutdown, SpanTree)
    assert [node.name for node in after_shutdown.roots] == ['after_shutdown']


async def test_context_subtree_records_after_plain_sdk_provider_shutdown(mocker: MockerFixture):
    """The same recovery on a plain `opentelemetry-sdk` provider, which is the tracer-side twin.

    Its logfire counterpart above cannot guard the tracer half: logfire's `_ProxyTracer` holds the
    `Tracer` it obtained before `shutdown()` and only refreshes it when the wrapped provider is
    swapped, so that path never asks the shut-down provider for a tracer -- an SDK that started
    handing out no-op tracers per `TracerProvider.Shutdown` would reinstate the empty-tree bug here
    alone. The other clause is not path-specific: `SpanProcessor.Shutdown` says an SDK SHOULD ignore
    `OnEnd` after shutdown, and `add_span_processor` appends to the very composite processor that
    `shutdown()` stopped, so a conformant SDK would starve both paths. Neither is required today.
    """
    tracer_provider = TracerProvider(shutdown_on_exit=False)
    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider', return_value=tracer_provider
    )

    with context_subtree() as before_shutdown:
        with tracer_provider.get_tracer(__name__).start_as_current_span('before_shutdown'):
            pass
    assert isinstance(before_shutdown, SpanTree)
    assert [node.name for node in before_shutdown.roots] == ['before_shutdown']

    tracer_provider.shutdown()

    with context_subtree() as after_shutdown:
        with tracer_provider.get_tracer(__name__).start_as_current_span('after_shutdown'):
            pass
    assert isinstance(after_shutdown, SpanTree)
    assert [node.name for node in after_shutdown.roots] == ['after_shutdown']


async def test_context_span_exporter_not_shared_between_equal_providers(mocker: MockerFixture):
    """Two distinct providers that compare equal each get their own exporter.

    An exporter only receives spans from the provider its processor was attached to, so sharing one
    between equal-but-distinct providers would leave the second with nothing to record from. The
    cache matches on identity for that reason; defining `__eq__` without `__hash__` here also makes
    this provider unhashable, which is the other reason it cannot be a dictionary key.
    """

    class ValueEqualTracerProvider(RecordingTracerProvider):
        def __eq__(self, other: object) -> bool:
            return isinstance(other, ValueEqualTracerProvider)

    first, second = ValueEqualTracerProvider(), ValueEqualTracerProvider()
    assert first is not second and first == second

    get_tracer_provider = mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider', return_value=first
    )
    with context_subtree():
        pass
    get_tracer_provider.return_value = second
    with context_subtree():
        pass

    assert len(first.processors) == 1
    assert len(second.processors) == 1
    first_processor, second_processor = first.processors[0], second.processors[0]
    assert isinstance(first_processor, SimpleSpanProcessor)
    assert isinstance(second_processor, SimpleSpanProcessor)
    # A shared entry would have left `second` attached to the exporter that only `first` ever feeds.
    assert first_processor.span_exporter is not second_processor.span_exporter


async def test_context_span_exporter_reused_for_the_same_provider(mocker: MockerFixture):
    """Repeated calls against one live provider share an exporter and attach a single processor.

    This is what the cache is for: without it a long-lived provider accumulates one span processor
    per evaluation. Counting constructions rather than only processors matters, because a cache hit
    that returned a fresh exporter would attach nothing new and still leave every call after the
    first yielding an empty tree.
    """
    constructed: list[_ContextInMemorySpanExporter] = []

    class CountingExporter(_ContextInMemorySpanExporter):
        def __init__(self) -> None:
            super().__init__()
            constructed.append(self)

    tracer_provider = RecordingTracerProvider()
    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider', return_value=tracer_provider
    )
    mocker.patch('pydantic_evals.otel._context_in_memory_span_exporter._ContextInMemorySpanExporter', CountingExporter)

    for _ in range(3):
        with context_subtree():
            pass

    assert len(tracer_provider.processors) == 1
    assert len(constructed) == 1


async def test_context_span_exporter_attaches_to_the_logfire_provider_it_caches(mocker: MockerFixture):
    """A Logfire proxy provider swap cannot separate the cache entry from its attachment."""

    class ProviderSwappingLogfireProxyTracerProvider:
        def __init__(self, first: RecordingTracerProvider, second: RecordingTracerProvider) -> None:
            self._provider = first
            self._next_provider = second

        @property
        def provider(self) -> RecordingTracerProvider:
            provider = self._provider
            self._provider = self._next_provider
            return provider

    first, second = RecordingTracerProvider(), RecordingTracerProvider()
    tracer_provider = ProviderSwappingLogfireProxyTracerProvider(first, second)
    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.LogfireProxyTracerProvider',
        ProviderSwappingLogfireProxyTracerProvider,
    )
    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider', return_value=tracer_provider
    )

    with context_subtree() as span_tree:
        pass
    assert isinstance(span_tree, SpanTree)

    assert len(first.processors) == 1
    assert not second.processors
    processor = first.processors[0]
    assert isinstance(processor, SimpleSpanProcessor)
    stored_provider, cached_exporter = _context_in_memory_providers[id(first)]
    assert isinstance(stored_provider, weakref.ref)
    assert stored_provider() is first
    assert processor.span_exporter is cached_exporter


async def test_context_span_exporter_retries_after_an_attachment_failure(mocker: MockerFixture):
    """A failed processor attachment cannot leave an unattached exporter in the cache."""

    class AttachmentFailed(Exception):
        pass

    class RaisingTracerProvider(RecordingTracerProvider):
        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0

        def add_span_processor(self, span_processor: SpanProcessor) -> None:
            self.attempts += 1
            raise AttachmentFailed('cannot attach processor')

    tracer_provider = RaisingTracerProvider()
    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider', return_value=tracer_provider
    )

    with pytest.raises(AttachmentFailed, match='cannot attach processor') as exc_info:
        with context_subtree():
            pass
    assert type(exc_info.value) is AttachmentFailed
    assert id(tracer_provider) not in _context_in_memory_providers

    with pytest.raises(AttachmentFailed, match='cannot attach processor') as exc_info:
        with context_subtree():
            pass
    assert type(exc_info.value) is AttachmentFailed
    assert tracer_provider.attempts == 2


async def test_context_span_exporter_cache_entry_dies_with_its_provider(mocker: MockerFixture):
    """A plain `opentelemetry-sdk` provider records, and its cache entry is released with it.

    The cache is keyed by `id()`, and `id()`s are recycled, so an entry that outlived its provider
    could be handed to whatever was later allocated at the same address. This also covers the
    non-logfire keying path, which every other test in this file reaches through logfire's proxy.
    """
    # `shutdown_on_exit` registers an `atexit` handler bound to the provider, which would keep it
    # alive regardless of the cache and make the collection assertion below meaningless.
    holder = [TracerProvider(shutdown_on_exit=False)]
    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider',
        side_effect=lambda: holder[0],
    )

    with context_subtree() as tree:
        with holder[0].get_tracer(__name__).start_as_current_span('plain_otel'):
            pass
    assert isinstance(tree, SpanTree)
    assert [node.name for node in tree.roots] == ['plain_otel']

    provider_id = id(holder[0])
    assert provider_id in _context_in_memory_providers

    provider_ref = weakref.ref(holder[0])
    holder.clear()
    gc.collect()
    assert provider_ref() is None
    assert provider_id not in _context_in_memory_providers


async def test_context_span_exporter_pins_a_provider_that_cannot_be_weakly_referenced(mocker: MockerFixture):
    """A provider `weakref.ref()` rejects is pinned in the cache rather than left uncached.

    Its entry can never be invalidated either way, so the choice is between pinning one provider and
    attaching a fresh span processor on every call -- and the uncached form is the worse of the two,
    because each orphaned exporter goes on collecting spans that nothing ever clears. Failing closed
    is not an option: the `TypeError` would escape `context_subtree()` and abort the evaluation.
    """

    # Standalone: a `RecordingTracerProvider` subclass would inherit `__weakref__` and so be weakrefable.
    class UnreferenceableTracerProvider:
        __slots__ = ('processors',)

        def __init__(self) -> None:
            self.processors: list[SpanProcessor] = []

        def add_span_processor(self, span_processor: SpanProcessor) -> None:
            self.processors.append(span_processor)

    tracer_provider = UnreferenceableTracerProvider()
    with pytest.raises(TypeError):
        weakref.ref(tracer_provider)

    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider', return_value=tracer_provider
    )

    with context_subtree() as span_tree:
        pass
    assert isinstance(span_tree, SpanTree)

    with context_subtree() as span_tree:
        pass
    assert isinstance(span_tree, SpanTree)

    assert len(tracer_provider.processors) == 1
    assert _context_in_memory_providers[id(tracer_provider)][0] is tracer_provider


async def test_context_span_exporter_refused_when_its_provider_was_recycled(mocker: MockerFixture):
    """An entry whose provider is no longer the one at that `id()` is refused, not served.

    The eviction callback normally removes an entry before its provider's address can be reused, so
    this arm is defence in depth -- and unreachable without seeding the cache by hand, which is why
    it is pinned here rather than left to a coincidence of allocation.
    """

    tracer_provider = RecordingTracerProvider()
    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider', return_value=tracer_provider
    )

    # Stand in for an entry left behind by a dead provider that happened to share this address: a
    # live exporter, but paired with some other provider.
    stale_exporter = _ContextInMemorySpanExporter()
    _context_in_memory_providers[id(tracer_provider)] = (
        TracerProvider(shutdown_on_exit=False),
        stale_exporter,
    )

    with context_subtree() as span_tree:
        pass
    assert isinstance(span_tree, SpanTree)

    assert len(tracer_provider.processors) == 1
    processor = tracer_provider.processors[0]
    assert isinstance(processor, SimpleSpanProcessor)
    assert processor.span_exporter is not stale_exporter
    stored_provider = _context_in_memory_providers[id(tracer_provider)][0]
    assert isinstance(stored_provider, weakref.ref)
    assert stored_provider() is tracer_provider


async def test_context_span_exporter_attached_once_under_concurrency(mocker: MockerFixture):
    """Concurrent first calls for one provider attach exactly one span processor.

    Unsynchronised, each racing caller attaches its own processor while only the last exporter stays
    reachable through the cache; the rest stay attached, collecting spans that nothing ever clears.
    The window between the cache miss and the attach is a few bytecodes wide, so it is held open
    here with a slow exporter constructor -- without the lock this attaches one processor per thread.
    """

    constructed: list[_ContextInMemorySpanExporter] = []

    class SlowToBuildExporter(_ContextInMemorySpanExporter):
        def __init__(self) -> None:
            time.sleep(0.05)
            super().__init__()
            constructed.append(self)

    tracer_provider = RecordingTracerProvider()
    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter.get_tracer_provider', return_value=tracer_provider
    )
    mocker.patch(
        'pydantic_evals.otel._context_in_memory_span_exporter._ContextInMemorySpanExporter', SlowToBuildExporter
    )

    workers = 4
    # A worker that never arrives fails the run instead of hanging it.
    barrier = Barrier(workers, timeout=5)

    def enter_context_subtree() -> None:
        barrier.wait()
        with context_subtree():
            pass

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for future in [executor.submit(enter_context_subtree) for _ in range(workers)]:
            future.result(timeout=10)

    assert len(tracer_provider.processors) == 1
    # The processor count alone stays green if the losing threads each build an exporter and hand it
    # back unattached, which is the silently-empty-`SpanTree` failure this whole cache exists to stop.
    assert len(constructed) == 1
    processor = tracer_provider.processors[0]
    assert isinstance(processor, SimpleSpanProcessor)
    assert processor.span_exporter is constructed[0]
    assert _context_in_memory_providers[id(tracer_provider)][1] is constructed[0]


async def test_span_node_status_captured():
    """`SpanNode.status` reflects the OTel span status (unset / ok / error)."""
    from opentelemetry import trace as otel_trace
    from opentelemetry.trace import StatusCode

    tracer = otel_trace.get_tracer(__name__)
    with context_subtree() as tree:
        with logfire.span('unset_span'):
            pass
        with tracer.start_as_current_span('ok_span') as ok_span:
            ok_span.set_status(StatusCode.OK)
        with pytest.raises(ValueError):
            with logfire.span('error_span'):
                raise ValueError('boom')

    assert isinstance(tree, SpanTree)
    statuses = {node.name: node.status for node in tree}
    assert statuses == {'unset_span': 'unset', 'ok_span': 'ok', 'error_span': 'error'}


async def test_span_query_has_status():
    """The `has_status` SpanQuery condition filters spans by status."""
    from opentelemetry import trace as otel_trace
    from opentelemetry.trace import StatusCode

    tracer = otel_trace.get_tracer(__name__)
    with context_subtree() as tree:
        with logfire.span('parent'):
            with logfire.span('unset_span'):
                pass
            with tracer.start_as_current_span('ok_span') as ok_span:
                ok_span.set_status(StatusCode.OK)
            with pytest.raises(ValueError):
                with logfire.span('error_span'):
                    raise ValueError('boom')

    assert isinstance(tree, SpanTree)

    assert [node.name for node in tree.find({'has_status': 'error'})] == ['error_span']
    assert [node.name for node in tree.find({'has_status': 'ok'})] == ['ok_span']
    assert [node.name for node in tree.find({'has_status': 'unset'})] == ['parent', 'unset_span']

    # Composes with other conditions and logical operators
    assert tree.any({'name_equals': 'error_span', 'has_status': 'error'})
    assert not tree.any({'name_equals': 'unset_span', 'has_status': 'error'})
    assert [node.name for node in tree.find({'not_': {'has_status': 'error'}})] == ['parent', 'unset_span', 'ok_span']

    # Composes with related-span conditions
    parent_node = tree.first({'name_equals': 'parent'})
    assert parent_node is not None
    assert parent_node.matches({'some_child_has': {'has_status': 'error'}})
    assert not parent_node.matches({'no_child_has': {'has_status': 'error'}})
