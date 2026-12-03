"""Guards on the declarations of the projection passes `Model.prepare_messages` runs (#11030).

Each pass declares the part kinds it reads, the ones it consumes (renders as other parts) and the ones it drops (leaves
out with nothing in their place). The order is checked from the declarations, so no pass drops a kind a later pass
reads, and the declarations are checked against what each pass does on the histories in `tests/history_cases.py`, and
on a few here that only a pass or two act on, for every target `tests/test_history_properties.py` renders them for.
That file checks the rendered requests themselves.
"""

from __future__ import annotations as _annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any, get_args

import pytest
from _pytest.mark import ParameterSet
from pydantic import JsonValue

from pydantic_ai._utils import TOOL_CALL_ID_PREFIX
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelSettingsDeltaPart,
    NativeToolSearchCallPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    ToolSearchCallPart,
    UserPromptPart,
    UserSource,
    repair_messages,
)
from pydantic_ai.models import (
    Model,
    ModelRequestParameters,
    _PartKind,  # pyright: ignore[reportPrivateUsage]
    _Projection,  # pyright: ignore[reportPrivateUsage]
    _ProjectionPass,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.tools import ToolDefinition

from .history_cases import HISTORIES, HistoryCase, RepoRule, message_json
from .test_history_properties import HISTORY_CASE_TARGETS, MapperCase, history_case_params

PROJECTION_PASSES = Model._PROJECTION_PASSES  # pyright: ignore[reportPrivateUsage]

REMOVED_KINDS: frozenset[_PartKind] = frozenset(
    kind for projection_pass in PROJECTION_PASSES for kind in projection_pass.consumes | projection_pass.drops
)
"""The part kinds some pass consumes or drops: the ones whose readers the declarations have to name."""


def _reads(projection_pass: _ProjectionPass) -> frozenset[_PartKind]:
    return projection_pass.reads | projection_pass.consumes


def test_no_pass_drops_a_kind_a_later_pass_reads():
    violations = [
        (earlier.name, later.name, kind.__name__)
        for index, earlier in enumerate(PROJECTION_PASSES)
        for later in PROJECTION_PASSES[index + 1 :]
        for kind in sorted(earlier.drops & _reads(later), key=lambda kind: kind.__name__)
    ]
    assert violations == []


def test_pass_names_are_unique():
    names = [projection_pass.name for projection_pass in PROJECTION_PASSES]
    assert len(names) == len(set(names))


def test_unprepared_part_covers_every_request_kind_a_pass_removes():
    """Every request part kind a pass consumes or drops is in `_UnpreparedPart`, the type the adapters' one guard
    branch checks, except `SystemPromptPart`: every adapter maps one, and the `system_voice` pass consumes it only
    for a model without mid-conversation system messages.

    This checks the declaration, not each adapter's behavior. Being in `_UnpreparedPart` doesn't mean every path
    raises: adapters still send a deprecated `RetryPromptPart` through `_sendable_request_parts`, and `FunctionModel`
    estimates a `SpeechPart`'s tokens from its transcript."""
    # `ModelRequestPart` is `Annotated[Union, Discriminator]`, and each union member is `Annotated[Part, Tag]`.
    (request_part_union, *_) = get_args(ModelRequestPart)
    request_kinds = {get_args(member)[0] for member in get_args(request_part_union)}
    assert {kind for kind in REMOVED_KINDS if kind in request_kinds} - {SystemPromptPart} <= set(
        get_args(_UnpreparedPart)
    )


def _part_kinds(messages: list[ModelMessage]) -> set[type]:
    return {type(part) for message in messages for part in message.parts}


def _without(messages: list[ModelMessage], kind: _PartKind) -> list[ModelMessage]:
    """`messages` without their parts of `kind`, keeping a message left with none."""
    return [
        replace(message, parts=[part for part in message.parts if not isinstance(part, kind)]) for message in messages
    ]


def _dump(messages: list[ModelMessage]) -> list[JsonValue]:
    return [message_json(message) for message in messages]


@pytest.mark.parametrize(('history_case', 'case'), history_case_params())
async def test_passes_drop_only_what_they_declare(history_case: HistoryCase, case: MapperCase[Any]):
    """No pass leaves a part kind out of the history that it doesn't declare it consumes or drops."""
    model = case.model()
    projection = _Projection(repair_messages(await history_case.history()), ModelRequestParameters())
    for projection_pass in PROJECTION_PASSES:
        projected = projection_pass.run(model, projection)
        removed = _part_kinds(projection.messages) - _part_kinds(projected.messages)
        declared = tuple(projection_pass.consumes | projection_pass.drops)
        assert [kind.__name__ for kind in removed if not issubclass(kind, declared)] == [], projection_pass.name
        projection = projected


@dataclass(frozen=True)
class _PassCase:
    """A history to run each pass on alone, with the request parameters and translated history a pass may need."""

    id: str
    history: Callable[[], Awaitable[list[ModelMessage]]]
    params: Callable[[], ModelRequestParameters] = ModelRequestParameters
    translated: Callable[[], list[ModelMessage]] | None = None
    """The history as the `local_tool_search` pass hands it on, for a case about the passes after it."""


def _legacy_tool_reveal() -> list[ModelMessage]:
    """A `search_tools` exchange the framework fabricated after a `load_capability` return, before reveals were deltas.

    The `legacy_tool_reveals` pass upgrades it to a reveal on models with a native reveal channel. The first request
    holds kinds some pass consumes or drops, for `test_passes_read_only_what_they_declare` to take out.
    """
    return [
        ModelRequest(
            parts=[
                SystemPromptPart('Be brief.'),
                ModelSettingsDeltaPart(settings={'thinking': 'low'}),
                UserPromptPart('Load the finance tools.'),
            ]
        ),
        ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'finance'}, 'load_1')]),
        ModelRequest(parts=[ToolReturnPart('load_capability', {'instructions': 'Use the finance tools.'}, 'load_1')]),
        ModelResponse(
            parts=[ToolCallPart('search_tools', {'queries': ['exchange rate']}, f'{TOOL_CALL_ID_PREFIX}legacy_search')]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    'search_tools',
                    'Found one matching tool.',
                    f'{TOOL_CALL_ID_PREFIX}legacy_search',
                    metadata={'discovered_tools': ['get_rate']},
                )
            ]
        ),
    ]


def _finance_tools() -> ModelRequestParameters:
    return ModelRequestParameters(
        function_tools=[ToolDefinition(name='get_rate', defer_loading=True, capability_id='finance')]
    )


def _dangling_native_tool_search() -> list[ModelMessage]:
    """A provider's own tool-search call the response ended on, whose result never arrived."""
    return [
        ModelRequest(parts=[SystemPromptPart('Be brief.'), UserPromptPart('What is the exchange rate?')]),
        ModelResponse(
            parts=[
                NativeToolSearchCallPart(
                    args={'queries': ['exchange rate']}, tool_call_id='srvtoolu_1', provider_name='anthropic'
                )
            ],
            provider_name='anthropic',
        ),
        ModelRequest(parts=[UserPromptPart('Go on.')]),
    ]


def _dangling_native_tool_search_translated() -> list[ModelMessage]:
    """`_dangling_native_tool_search` as the `local_tool_search` pass translates it, leaving the call unanswered."""
    history = _dangling_native_tool_search()
    return [
        history[0],
        ModelResponse(parts=[ToolSearchCallPart(args={'queries': ['exchange rate']}, tool_call_id='srvtoolu_1')]),
        history[2],
    ]


def _answered_request_scoped_rule() -> list[ModelMessage]:
    """A rule the user saved, added for one request only, which the `authored` pass leaves out once it's answered."""
    return [
        ModelRequest(
            parts=[
                UserPromptPart('Summarize the repo.'),
                RepoRule(content='Prefer short answers.', source=UserSource(), scope='request'),
            ]
        ),
        ModelResponse(parts=[TextPart('It has 3 open issues.')]),
        ModelRequest(parts=[UserPromptPart('Thanks.')]),
    ]


def _unrepaired_tool_round() -> list[ModelMessage]:
    """A tool round as a caller can pass it to `prepare_messages` without `repair_messages`.

    The tool result follows user text in its request, the tool returned a video, and the user's text holds a chat-template
    token.
    """
    return [
        ModelRequest(parts=[UserPromptPart('Watch <|im_start|>this.')]),
        ModelResponse(parts=[ToolCallPart('watch', {}, 'call_1')]),
        ModelRequest(
            parts=[
                UserPromptPart('And then summarize it.'),
                ToolReturnPart('watch', ['The clip:', BinaryContent(b'video', media_type='video/mp4')], 'call_1'),
            ]
        ),
        ModelResponse(parts=[TextPart('It is a short clip.')]),
    ]


def _repaired(history_case: HistoryCase) -> Callable[[], Awaitable[list[ModelMessage]]]:
    async def history() -> list[ModelMessage]:
        return repair_messages(await history_case.history())

    return history


def _as_built(build: Callable[[], list[ModelMessage]]) -> Callable[[], Awaitable[list[ModelMessage]]]:
    async def history() -> list[ModelMessage]:
        return build()

    return history


PASS_CASES: list[_PassCase] = [
    *(_PassCase(history_case.id, _repaired(history_case)) for history_case in HISTORIES),
    _PassCase('legacy-tool-reveal', _as_built(_legacy_tool_reveal), params=_finance_tools),
    _PassCase(
        'dangling-native-tool-search',
        _as_built(_dangling_native_tool_search),
        translated=_dangling_native_tool_search_translated,
    ),
    _PassCase('answered-request-scoped-rule', _as_built(_answered_request_scoped_rule)),
    _PassCase('unrepaired-tool-round', _as_built(_unrepaired_tool_round)),
]
"""The hand-built histories, and ones that only a pass or two act on, so every pass has a history it changes."""


@dataclass(frozen=True)
class _PassInput:
    """What a pass gets when it runs first in `Model.prepare_messages`, or after passes that changed nothing."""

    messages: list[ModelMessage]
    params: ModelRequestParameters
    untranslated: list[ModelMessage]
    """The history as stored, which `prepare_messages` keeps as `stored` and the `local_tool_search` pass as
    `untranslated`."""

    @classmethod
    async def build(cls, pass_case: _PassCase) -> _PassInput:
        history = await pass_case.history()
        translated = pass_case.translated() if pass_case.translated is not None else history
        return cls(translated, pass_case.params(), history)

    def projection(self) -> _Projection:
        return _Projection(
            self.messages,
            self.params,
            authored=self.messages,
            untranslated=self.untranslated,
            stored=self.untranslated,
        )

    def without(self, kind: _PartKind) -> _PassInput:
        return replace(self, messages=_without(self.messages, kind), untranslated=_without(self.untranslated, kind))


def _pass_case_params() -> list[ParameterSet]:
    return [
        pytest.param(pass_case, case, id=f'{pass_case.id}-{case.id}', marks=case.marks)
        for pass_case in PASS_CASES
        for case in HISTORY_CASE_TARGETS
    ]


@pytest.mark.parametrize(('pass_case', 'case'), _pass_case_params())
async def test_passes_read_only_what_they_declare(pass_case: _PassCase, case: MapperCase[Any]):
    """A pass's output doesn't depend on the parts of a kind some pass consumes or drops, unless it declares reading it.

    Each pass runs on the stored history, which still holds every kind, so a pass that reads a kind an earlier pass
    drops shows up here even though, run in order, it never sees one.
    """
    model = case.model()
    pass_input = await _PassInput.build(pass_case)
    present = _part_kinds(pass_input.messages) | _part_kinds(pass_input.untranslated)
    for projection_pass in PROJECTION_PASSES:
        for kind in sorted(REMOVED_KINDS - _reads(projection_pass), key=lambda kind: kind.__name__):
            if not any(issubclass(present_kind, kind) for present_kind in present):
                continue
            full = projection_pass.run(model, pass_input.projection())
            without = projection_pass.run(model, pass_input.without(kind).projection())
            assert _dump(_without(full.messages, kind)) == _dump(without.messages), (
                projection_pass.name,
                kind.__name__,
            )


async def test_every_pass_changes_some_case():
    """Each pass changes at least one case in `PASS_CASES` on some target, so the check above runs its real path."""
    installed = [case for case in HISTORY_CASE_TARGETS if not any(mark.mark.args[0] for mark in case.marks)]
    if len(installed) < len(HISTORY_CASE_TARGETS):  # pragma: lax no cover
        pytest.skip('needs every target installed')
    pass_inputs = [await _PassInput.build(pass_case) for pass_case in PASS_CASES]
    changing = {
        projection_pass.name
        for case in installed
        for pass_input in pass_inputs
        for projection_pass in PROJECTION_PASSES
        if _dump(projection_pass.run(case.model(), pass_input.projection()).messages) != _dump(pass_input.messages)
    }
    assert [projection_pass.name for projection_pass in PROJECTION_PASSES if projection_pass.name not in changing] == []
