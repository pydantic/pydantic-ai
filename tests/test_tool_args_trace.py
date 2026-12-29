"""Unit tests for `ToolArgsTrace`: which of a call's arguments a hook changed, as the `execute_tool` span shows them.

Unit tests because each case drives the trace through a sequence of hand-offs a run only reaches with a hook that
makes exactly that change; `tests/test_logfire.py` covers the same rules through runs.
"""

from __future__ import annotations

import json
import warnings
from collections import OrderedDict, deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, NamedTuple

import pytest
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr

from pydantic_ai import _tool_args_trace
from pydantic_ai._instrumentation import serialize_any
from pydantic_ai._tool_args_trace import REDACTED, ToolArgsTrace
from pydantic_ai.messages import ToolCallPart


def masked(trace: ToolArgsTrace, args: str | dict[str, Any]) -> Any:
    return json.loads(trace.masked_arguments(ToolCallPart('tool', args)))


def executed(args: dict[str, Any], final: dict[str, Any], *, validated: bool = False) -> ToolArgsTrace:
    """A call with no validation hook that the execute hooks changed from `args` to `final`."""
    trace = ToolArgsTrace(validation_hooks=validated)
    trace.executing(args)
    trace.executing(final, handed_over=True)
    return trace


def test_nothing_changed_gives_the_models_own_json():
    trace = executed({'url': 'u'}, {'url': 'u'})

    assert (
        trace.masked_arguments(ToolCallPart('tool', '{"url":  "u"}'))
        == ToolCallPart('tool', '{"url":  "u"}').args_as_json_str()
    )
    assert masked(trace, {'url': 'u'}) == {'url': 'u'}


def test_a_changed_key_a_removed_key_and_a_changed_list_show_the_marker():
    model = {'url': 'u', 'note': 'n', 'items': ['a', 'b'], 'more': ['a', 'b'], 'flag': True}
    final = {'url': 'x', 'items': ['a'], 'more': ['a', 'c'], 'flag': 1, 'added': 'secret'}
    trace = executed(model, final)

    assert masked(trace, model) == {
        'url': REDACTED,
        'note': REDACTED,
        'items': REDACTED,
        'more': ['a', REDACTED],
        'flag': REDACTED,
    }


def test_a_nested_change_marks_only_the_leaf():
    model = {'opts': {'token': 'P', 'n': 1}, 'items': ['a']}
    trace = executed(model, {'opts': {'token': 'X', 'n': 1, 'x': 1}, 'items': ['a', 'b']})

    assert masked(trace, model) == {'opts': {'token': REDACTED, 'n': 1}, 'items': REDACTED}


def test_a_value_validation_converted_is_not_a_change():
    """Plain validation turned `"5"` into `5`; only what the hooks did to the validated value counts."""
    trace = ToolArgsTrace(validation_hooks=True)
    trace.raw_validated({'count': '5', 'url': 'u'})
    trace.validated({'count': 5, 'url': 'u'})
    trace.hooks_validated({'count': 5, 'url': 'u'})
    trace.executing({'count': 5, 'url': 'u'})
    trace.executing({'count': 5, 'url': 'x'}, handed_over=True)

    assert masked(trace, {'count': '5', 'url': 'u'}) == {'count': '5', 'url': REDACTED}


def test_a_hook_that_wrote_its_change_back_to_the_call_marks_the_value():
    """A `before_tool_validate` hook that changes the raw arguments: the model's call as it is now differs."""
    trace = ToolArgsTrace(validation_hooks=True)
    trace.raw_validated({'url': 'x'})
    trace.validated({'url': 'x'})
    trace.hooks_validated({'url': 'x'})
    trace.executing({'url': 'x'})
    trace.executing({'url': 'x'}, handed_over=True)

    assert masked(trace, {'url': 'u'}) == {'url': REDACTED}


def test_a_validation_hook_that_changed_the_validated_arguments_marks_the_value():
    trace = ToolArgsTrace(validation_hooks=True)
    trace.raw_validated({'url': 'u'})
    trace.validated({'url': 'u'})
    trace.hooks_validated({'url': 'x'})
    trace.executing({'url': 'x'}, handed_over=True)

    assert masked(trace, {'url': 'u'}) == {'url': REDACTED}


def test_an_alias_keeps_the_models_key_and_is_marked_beside_a_change():
    """The model sent `Region`; validation knows the field as `region`, so beside a change it is marked as well."""
    model = {'Region': 'eu', 'url': 'u'}

    changed_url = ToolArgsTrace(validation_hooks=False)
    changed_url.executing({'region': 'eu', 'url': 'u'})
    changed_url.executing({'region': 'eu', 'url': 'x'}, handed_over=True)
    assert masked(changed_url, model) == {'Region': REDACTED, 'url': REDACTED}

    changed_region = ToolArgsTrace(validation_hooks=False)
    changed_region.executing({'region': 'eu', 'url': 'u'})
    changed_region.executing({'region': 'us', 'url': 'u'}, handed_over=True)
    assert masked(changed_region, model) == {'Region': REDACTED, 'url': 'u'}


def test_a_key_a_hook_added_marks_nothing_the_model_sent():
    model = {'Region': 'eu'}
    trace = executed({'region': 'eu'}, {'region': 'eu', 'api_key': 'sk'})

    assert trace.masked_arguments(ToolCallPart('tool', model)) == '{"Region":"eu"}'


def test_a_tool_with_one_model_parameter_receives_the_models_arguments_under_its_name():
    model = {'url': 'u', 'note': 'n'}
    trace = executed({'params': {'url': 'u', 'note': 'n'}}, {'params': {'url': 'x', 'note': 'n'}})

    assert masked(trace, model) == {'url': REDACTED, 'note': 'n'}
    assert masked(executed({'params': {'url': 'u'}}, {'params': {'url': 'x'}}), {'params': {'url': 'u'}}) == {
        'params': {'url': REDACTED}
    }


def test_a_hook_that_replaced_the_wrapper_value_marks_the_whole_attribute():
    trace = executed({'params': {'url': 'u'}}, {'params': 'gone'})

    assert masked(trace, {'url': 'u'}) == REDACTED


def test_a_call_that_is_not_json_shows_a_marker_only_when_something_changed():
    unchanged = executed({}, {})
    assert masked(unchanged, 'not json') == {'INVALID_JSON': 'not json'}

    changed = executed({'url': 'u'}, {'url': 'x'})
    assert masked(changed, 'not json') == REDACTED

    with_hooks = ToolArgsTrace(validation_hooks=True)
    with_hooks.raw_validated('not json')
    with_hooks.validated({})
    with_hooks.hooks_validated({})
    with_hooks.executing({}, handed_over=True)
    assert masked(with_hooks, 'not json') == {'INVALID_JSON': 'not json'}
    with_hooks.raw_validated({'url': 'u'})
    assert masked(with_hooks, 'not json') == REDACTED


def test_arguments_a_hook_raised_before_handing_over_use_the_last_object_a_hook_was_given():
    """No hand-over means a hook raised: an edit it made in place before raising is what the tool would have got."""
    args = {'url': 'u'}
    trace = ToolArgsTrace(validation_hooks=False)
    trace.executing(args)
    args['url'] = 'x'
    trace.executing(args)

    assert masked(trace, {'url': 'u'}) == {'url': REDACTED}


def test_a_validation_that_gave_no_baseline_marks_the_whole_attribute():
    """Validation hooks that supplied the arguments themselves leave nothing to compare with."""
    trace = ToolArgsTrace(validation_hooks=True)
    trace.raw_validated({'url': 'u'})
    trace.hooks_validated({'url': 'u'})

    assert masked(trace, {'url': 'u'}) == REDACTED


def test_a_changed_list_or_a_non_json_value_a_hook_left_is_marked():
    model = {'items': [1, 2], 'opaque': 'x'}
    trace = executed(model, {'items': [1, 3], 'opaque': object()})

    assert masked(trace, model) == {'items': [1, REDACTED], 'opaque': REDACTED}


def test_a_decoy_key_named_like_the_validated_field_does_not_hide_the_changed_value():
    """The model sent `apiUrl` and also `api_url`: the marker must not land on the decoy and leave the real one."""
    model = {'url': 'u', 'loc': {'apiUrl': 'X', 'api_url': 'decoy'}}
    trace = executed({'url': 'u', 'loc': {'api_url': 'X'}}, {'url': 'u', 'loc': {'api_url': 'x'}})

    assert masked(trace, model) == {'url': 'u', 'loc': {'apiUrl': REDACTED, 'api_url': REDACTED}}


def test_a_decoy_key_named_like_the_single_parameter_does_not_hide_the_changed_value():
    model = {'apiUrl': 'X', 'p': 1}
    trace = executed({'p': {'api_url': 'X'}}, {'p': {'api_url': 'x'}})

    assert masked(trace, model) == {'apiUrl': REDACTED, 'p': REDACTED}


def test_a_decoy_key_named_like_the_field_of_a_single_parameter_does_not_hide_the_changed_value():
    model = {'apiUrl': 'X', 'api_url': 'decoy'}
    trace = executed({'p': {'api_url': 'X'}}, {'p': {'api_url': 'x'}})

    assert masked(trace, model) == {'apiUrl': REDACTED, 'api_url': REDACTED}


def test_a_decoy_key_beside_a_change_by_a_validation_hook_does_not_hide_the_changed_value():
    model = {'url': 'u', 'loc': {'apiUrl': 'X', 'api_url': 'decoy'}}
    baseline = {'url': 'u', 'loc': {'api_url': 'X'}}
    changed = {'url': 'u', 'loc': {'api_url': 'x'}}
    trace = ToolArgsTrace(validation_hooks=True)
    trace.raw_validated(model)
    trace.validated(baseline)
    trace.hooks_validated(changed)
    trace.executing(changed, handed_over=True)

    assert masked(trace, model) == {'url': 'u', 'loc': {'apiUrl': REDACTED, 'api_url': REDACTED}}


def test_a_lone_surrogate_in_the_arguments_does_not_fail_the_trace():
    """A string a JSON encoder cannot take, such as text decoded with `surrogateescape`, is compared as it is."""
    model = {'url': 'x\udc80', 'n': 1}
    trace = executed(model, {'url': 'x\udc80', 'n': 2})

    assert trace.masked_arguments(ToolCallPart('tool', model)) == '{"url":"x\\udc80","n":"[REDACTED]"}'


class Config(BaseModel):
    name: str
    token: str = Field(default='t', exclude=True)


class Handle:
    """An opaque object: every instance has the same `str()`."""

    def __str__(self) -> str:
        return 'handle'


_HANDLE = Handle()
_TOKEN_A = Config(name='n', token='a')


@pytest.mark.parametrize(
    ('before', 'after'),
    [
        pytest.param(SecretStr('a'), SecretStr('b'), id='secret-str'),
        pytest.param(_TOKEN_A, Config(name='n', token='b'), id='excluded-field'),
        pytest.param(_HANDLE, Handle(), id='equal-str'),
        pytest.param(1, 1.0, id='int-to-float'),
        pytest.param(1.0, 1, id='float-to-int'),
        pytest.param(0.0, -0.0, id='negative-zero'),
        pytest.param(float('inf'), None, id='inf-to-none'),
        pytest.param(float('inf'), float('-inf'), id='inf-to-negative-inf'),
        pytest.param(1, True, id='int-to-bool'),
    ],
)
def test_a_value_that_serializes_like_the_one_it_replaced_is_still_a_change(before: Any, after: Any):
    trace = executed({'v': before, 'keep': 'k'}, {'v': after, 'keep': 'k'})

    assert masked(trace, {'v': 'MODEL', 'keep': 'k'}) == {'v': REDACTED, 'keep': 'k'}


@pytest.mark.parametrize(
    'value',
    [SecretStr('a'), _TOKEN_A, _HANDLE, 1.5, float('nan'), -0.0, (1, 2), {'a', 'b'}, {'x': [1, {'y': None}]}],
)
def test_the_same_value_handed_on_again_is_not_a_change(value: Any):
    trace = executed({'v': value}, {'v': value})

    assert masked(trace, {'v': 'MODEL'}) == {'v': 'MODEL'}


@pytest.mark.parametrize(
    ('before', 'after'),
    [((1, 2), [1, 2]), ({'a', 'b'}, {'b', 'a'}), ({'a': 1, 'b': 2}, {'b': 2, 'a': 1})],
)
def test_plain_data_that_differs_only_in_container_type_or_order_is_not_a_change(before: Any, after: Any):
    trace = executed({'v': before}, {'v': after})

    assert masked(trace, {'v': 'MODEL'}) == {'v': 'MODEL'}


class Vault(BaseModel):
    model_config = ConfigDict(extra='allow')

    name: str
    token: str = Field(default='t', exclude=True)
    _key: str = PrivateAttr(default='k')


@dataclass
class Box:
    label: str
    items: list[str]


def in_place(value: Any, edit: Any) -> ToolArgsTrace:
    """A call whose execute hook edited `value`, held by the arguments, in place."""
    args = {'v': value, 'keep': 'k'}
    trace = ToolArgsTrace(validation_hooks=False)
    trace.executing(args)
    edit(value)
    trace.executing(args, handed_over=True)
    return trace


def set_token(vault: Vault) -> None:
    vault.token = '***'


def set_key(vault: Vault) -> None:
    vault._key = '***'  # pyright: ignore[reportPrivateUsage]


def set_extra(vault: Vault) -> None:
    vault.__pydantic_extra__ = {'extra': '***'}


def append_item(box: Box) -> None:
    box.items.append('y')


def append_second(pair: list[Box]) -> None:
    append_item(pair[1])


def relabel(box: Box) -> None:
    box.label = 'b'


@pytest.mark.parametrize(
    ('value', 'edit'),
    [
        pytest.param(Vault(name='n', token='a'), set_token, id='excluded-field'),
        pytest.param(Vault(name='n'), set_key, id='private-attribute'),
        pytest.param(Vault.model_validate({'name': 'n', 'extra': 'a'}), set_extra, id='extra-field'),
        pytest.param(Box('a', ['x']), append_item, id='dataclass-nested-list'),
        pytest.param(Box('a', ['x']), relabel, id='dataclass-field'),
    ],
)
def test_a_field_a_hook_edits_in_place_shows_the_marker(value: Any, edit: Any):
    assert masked(in_place(value, edit), {'v': 'MODEL', 'keep': 'k'}) == {'v': REDACTED, 'keep': 'k'}


def test_a_model_rebuilt_with_the_same_fields_is_not_a_change_and_another_type_or_field_set_is():
    first = executed(
        {'v': Vault.model_validate({'name': 'n', 'token': 'a', 'extra': 1})},
        {'v': Vault.model_validate({'name': 'n', 'token': 'a', 'extra': 1})},
    )
    other_fields = executed(
        {'v': Vault.model_validate({'name': 'n', 'extra': 1})}, {'v': Vault.model_validate({'name': 'n', 'other': 1})}
    )
    other_type = executed({'v': Box('a', [])}, {'v': Vault(name='a')})

    assert masked(first, {'v': 'MODEL'}) == {'v': 'MODEL'}
    assert masked(other_fields, {'v': 'MODEL'}) == {'v': REDACTED}
    assert masked(other_type, {'v': 'MODEL'}) == {'v': REDACTED}


def test_an_argument_that_holds_itself_does_not_fail_the_trace():
    loop: list[Any] = []
    loop.append(loop)

    assert masked(executed({'v': loop}, {'v': loop}), {'v': 'MODEL'}) == {'v': 'MODEL'}
    assert masked(executed({'v': loop}, {'v': []}), {'v': 'MODEL'}) == {'v': REDACTED}


def test_an_object_held_twice_in_one_argument_is_compared_at_each_place():
    """Only an object's ancestors make a cycle, so an in-place edit to a shared object marks every place it is held."""
    shared = Box('a', ['x'])
    trace = in_place([shared, shared], append_second)

    sent = {'label': 'a', 'items': ['x']}
    assert masked(trace, {'v': [sent, sent], 'keep': 'k'}) == {'v': [REDACTED, REDACTED], 'keep': 'k'}


def test_a_str_replaced_by_the_same_text_as_bytes_shows_the_marker():
    assert masked(executed({'v': 'abc'}, {'v': b'abc'}), {'v': 'MODEL'}) == {'v': REDACTED}


class Pair(NamedTuple):
    vault: Vault
    label: str


class Tags(set[str]):
    pass


class Names(list[str]):
    pass


def swap_in_deque(items: deque[SecretStr]) -> None:
    items[0] = SecretStr('hook')


def swap_in_ordered_dict(items: OrderedDict[str, SecretStr]) -> None:
    items['k'] = SecretStr('hook')


def edit_vault_in_named_tuple(pair: Pair) -> None:
    pair.vault.token = '***'


def edit_vault_in_ordered_dict(items: OrderedDict[str, Vault]) -> None:
    items['k'].token = '***'


def add_to_tags(tags: Tags) -> None:
    tags.add('b')


def rename_in_names(names: Names) -> None:
    names[0] = 'b'


@pytest.mark.parametrize(
    ('value', 'edit'),
    [
        pytest.param(deque([SecretStr('a')]), swap_in_deque, id='secret-in-deque'),
        pytest.param(
            OrderedDict[str, SecretStr]([('k', SecretStr('a'))]), swap_in_ordered_dict, id='secret-in-ordered-dict'
        ),
        pytest.param(Pair(Vault(name='n'), 'x'), edit_vault_in_named_tuple, id='model-in-named-tuple'),
        pytest.param(
            OrderedDict[str, Vault]([('k', Vault(name='n'))]), edit_vault_in_ordered_dict, id='model-in-ordered-dict'
        ),
        pytest.param(Tags({'a'}), add_to_tags, id='set-subclass'),
        pytest.param(Names(['a']), rename_in_names, id='list-subclass'),
    ],
)
def test_an_edit_inside_a_container_subclass_shows_the_marker(value: Any, edit: Any):
    assert masked(in_place(value, edit), {'v': 'MODEL', 'keep': 'k'}) == {'v': REDACTED, 'keep': 'k'}


def test_a_container_subclass_handed_on_unchanged_is_not_a_change():
    value = OrderedDict[str, list[SecretStr]]([('k', [SecretStr('a')])])

    assert masked(executed({'v': value}, {'v': value}), {'v': 'MODEL'}) == {'v': 'MODEL'}


def test_a_bytes_argument_is_never_encoded_while_tracing(monkeypatch: pytest.MonkeyPatch):
    """A large payload costs milliseconds to encode, and a call is snapshotted several times."""
    encoded: list[object] = []

    def encode(value: Any) -> str:
        encoded.append(value)
        return serialize_any(value)

    monkeypatch.setattr(_tool_args_trace, 'serialize_any', encode)
    payload = b'\xff' * 1024
    secret = SecretStr('a')
    before = {'v': payload, 'content': Box('a', []), 'secret': secret}
    trace = executed(before, {**before})

    assert masked(trace, {'v': 'MODEL', 'content': 'MODEL', 'secret': 'MODEL'}) == {
        'v': 'MODEL',
        'content': 'MODEL',
        'secret': 'MODEL',
    }
    # The secret is encoded, so the counter runs; the payload is not.
    assert encoded and all(value is secret for value in encoded)


def test_a_bytes_argument_replaced_by_other_bytes_shows_the_marker():
    assert masked(executed({'v': b'abc'}, {'v': b'abd'}), {'v': 'MODEL'}) == {'v': REDACTED}


def test_a_rejected_call_no_validation_hook_changed_gives_the_models_own_json():
    trace = ToolArgsTrace(validation_hooks=True)
    trace.raw_validated('{"url":  "u"}')

    call = ToolCallPart('tool', '{"url":  "u"}')

    assert trace.masked_rejected_arguments(call) == call.args_as_json_str()


def test_a_rejected_call_without_validation_hooks_gives_the_models_own_json():
    trace = ToolArgsTrace(validation_hooks=False)

    call = ToolCallPart('tool', '{"url":  "u"}')

    assert trace.masked_rejected_arguments(call) == call.args_as_json_str()


def test_a_rejected_call_whose_arguments_are_not_json_and_were_changed_marks_the_whole_attribute():
    trace = ToolArgsTrace(validation_hooks=True)
    trace.raw_validated({'url': 'x'})

    assert json.loads(trace.masked_rejected_arguments(ToolCallPart('tool', '{not json'))) == REDACTED


@pytest.mark.parametrize(
    'sent,before,after,shown',
    [
        pytest.param(['z', 'a'], {'a', 'z'}, {'a', 'zz'}, REDACTED, id='set'),
        pytest.param(['P', 'a'], ['a', 'P'], ['a', 'X'], REDACTED, id='sorted-list'),
        pytest.param(
            [{'name': 'P'}, {'name': 'a'}],
            [Vault(name='a'), Vault(name='P')],
            [Vault(name='a'), Vault(name='X')],
            REDACTED,
            id='models',
        ),
        pytest.param([['P', 'a']], [['a', 'P']], [['a', 'X']], REDACTED, id='nested'),
        pytest.param(['a', 'P'], ['a', 'P'], ['a', 'X'], ['a', REDACTED], id='plain-list'),
    ],
)
def test_a_list_the_validated_items_do_not_line_up_with_is_marked_whole(
    sent: list[Any], before: Any, after: Any, shown: Any
):
    """A set, or a validator that sorts, moves items, so a position in the validated value names another in the model's."""
    trace = executed({'v': before}, {'v': after})

    assert masked(trace, {'v': sent}) == {'v': shown}


def test_a_list_with_an_item_an_earlier_stage_marked_still_marks_items_by_position():
    trace = ToolArgsTrace(validation_hooks=True)
    trace.raw_validated({'v': ['X', 'b']})
    trace.validated({'v': ['X', 'b']})
    trace.hooks_validated({'v': ['X', 'b']})
    trace.executing({'v': ['X', 'c']}, handed_over=True)

    assert masked(trace, {'v': ['a', 'b']}) == {'v': [REDACTED, REDACTED]}


@dataclass
class Link:
    url: str | None = None
    link: str | None = None


@pytest.mark.parametrize(
    'sent,shown',
    [
        pytest.param({'url': 'P'}, {'url': REDACTED}, id='only-parameter-is-a-model'),
    ],
)
def test_a_key_beside_a_change_in_a_mapping_is_marked_when_validation_moved_its_value(
    sent: dict[str, Any], shown: dict[str, Any]
):
    """A model validator moved the value of `url` to `link`, and a hook replaced `link`."""
    trace = executed({'v': Link(link='P')}, {'v': Link(link='X')})

    assert masked(trace, sent) == shown


def test_a_key_beside_a_change_in_a_nested_dict_is_marked_when_validation_moved_its_value():
    trace = executed({'v': {'url': None, 'link': 'P'}}, {'v': {'url': None, 'link': 'X'}})

    assert masked(trace, {'v': {'url': 'P'}}) == {'v': {'url': REDACTED}}


def test_a_converted_parameter_is_not_marked_beside_a_changed_parameter():
    day = date(2026, 1, 1)
    trace = executed({'day': day, 'url': 'u'}, {'day': day, 'url': 'x'})

    assert masked(trace, {'day': '2026-01-01', 'url': 'u'}) == {'day': '2026-01-01', 'url': REDACTED}


def test_a_python_value_is_not_marked_beside_a_parameter_a_validation_hook_changed():
    day = date(2026, 1, 1)
    trace = ToolArgsTrace(validation_hooks=True)
    trace.raw_validated({'day': day, 'url': 'x'})
    trace.validated({'day': day, 'url': 'x'})
    trace.hooks_validated({'day': day, 'url': 'x'})
    trace.executing({'day': day, 'url': 'x'}, handed_over=True)

    assert masked(trace, {'day': day, 'url': 'u'}) == {'day': '2026-01-01', 'url': REDACTED}


def test_a_python_value_is_not_marked_in_a_rejected_call_beside_a_changed_parameter():
    day = date(2026, 1, 1)
    trace = ToolArgsTrace(validation_hooks=True)
    trace.raw_validated({'day': day, 'url': 'x'})

    call = ToolCallPart('tool', {'day': day, 'url': 'u'})

    assert json.loads(trace.masked_rejected_arguments(call)) == {'day': '2026-01-01', 'url': REDACTED}


@pytest.mark.parametrize('depth', [2, 20])
def test_a_nested_list_is_checked_for_lining_up_only_once(monkeypatch: pytest.MonkeyPatch, depth: int):
    """Checking again at every level would cost the depth times the size."""
    checked: list[object] = []
    lines_up = _tool_args_trace._lines_up  # pyright: ignore[reportPrivateUsage]

    def counting(model: Any, baseline: Any) -> bool:
        checked.append(model)
        return lines_up(model, baseline)

    def nest(leaf: str) -> Any:
        value: Any = leaf
        for _ in range(depth):
            value = [value]
        return value

    monkeypatch.setattr(_tool_args_trace, '_lines_up', counting)

    assert masked(executed({'v': nest('a')}, {'v': nest('b')}), {'v': nest('a')}) == {'v': nest(REDACTED)}
    assert len(checked) == depth + 1


class _Credentials(BaseModel):
    token: str


class _RaisingRepr:
    def __repr__(self) -> str:
        raise RuntimeError('repr raises')

    __str__ = __repr__


class _RaisingItems(Mapping[str, int]):
    def __getitem__(self, key: str) -> int:  # pragma: no cover
        return 1

    def __iter__(self) -> Iterator[str]:  # pragma: no cover
        return iter(['a'])

    def __len__(self) -> int:  # pragma: no cover
        return 1

    def items(self):
        raise RuntimeError('items raises')


class _SerializesAsCredentials:
    """An object that pydantic serializes with another type's schema, so a field value of the wrong type warns."""

    __pydantic_serializer__ = _Credentials.__pydantic_serializer__

    def __init__(self) -> None:
        self.token = b'b'


def test_taking_a_snapshot_emits_no_serializer_warning():
    value = _SerializesAsCredentials()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        trace = executed({'credentials': value}, {'credentials': value})
        masked(trace, {'credentials': 'x'})

    assert caught == []


@pytest.mark.parametrize(
    'raising',
    [
        pytest.param(lambda: frozenset({_RaisingRepr(), _RaisingRepr()}), id='set-of-objects-with-a-raising-repr'),
        pytest.param(_RaisingItems, id='mapping-whose-items-raises'),
        pytest.param(lambda: {_RaisingRepr(): 1}, id='key-whose-str-raises'),
    ],
)
def test_an_argument_whose_snapshot_raises_marks_only_its_key(raising: Any):
    value = raising()
    trace = executed({'url': 'u', 'raising': value}, {'url': 'u', 'raising': value})

    assert masked(trace, {'url': 'u', 'raising': 'x'}) == {'url': 'u', 'raising': REDACTED}
