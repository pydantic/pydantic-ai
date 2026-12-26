"""A deferred capability loaded before a compaction stays loaded after it, or the model is told it isn't (#11264, #11770)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext
from pydantic_ai._capability_loads import keep_capability_loads
from pydantic_ai.capabilities import AbstractCapability, Capability, DynamicCapability
from pydantic_ai.messages import (
    CapabilityLoadDeltaPart,
    CompactionPart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextContent,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    sanitize_messages,
)
from pydantic_ai.models import TOOL_REMOVAL_ANNOUNCEMENT, Model, ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.compaction import (
    ClampOversizedMessages,
    ClearToolResults,
    RelevanceCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    compact_now,
)
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY

INSTRUCTIONS = 'Call get_forecast with a city name.'
STATED_INSTRUCTIONS = f'<system><pyai:context id="capability:weather">\n{INSTRUCTIONS}\n</pyai:context></system>'
"""The capability's instructions in the system voice, as `FunctionModel` receives them."""
STYLE_INSTRUCTIONS = 'Answer in one sentence.'
STATED_STYLE_INSTRUCTIONS = (
    f'<system><pyai:context id="capability:style">\n{STYLE_INSTRUCTIONS}\n</pyai:context></system>'
)
SUMMARY = 'Athens was sunny.'
"""Short enough that the compacted history is smaller than the original."""


class Weather(AbstractCapability[None]):
    def __init__(self, *, defer_loading: bool = True) -> None:
        self.id = 'weather'
        self.description = 'Weather forecasts for any city.'
        self.defer_loading = defer_loading

    def get_instructions(self) -> str:
        return INSTRUCTIONS

    def get_toolset(self) -> FunctionToolset[None]:
        toolset = FunctionToolset[None]()

        @toolset.tool_plain
        def get_forecast(city: str) -> str:
            return f'Sunny in {city}'

        return toolset


class Style(AbstractCapability[None]):
    """A deferred capability with instructions and no tools."""

    def __init__(self) -> None:
        self.id = 'style'
        self.description = 'How to phrase answers.'
        self.defer_loading = True

    def get_instructions(self) -> str:
        return STYLE_INSTRUCTIONS


def _stated(turn: _LaterTurn) -> list[str]:
    """What the requests of *turn* stated in the user's channel, the capabilities' instructions included."""
    return [text for request in turn.requests for text in _user_texts(request)]


def _agent(model: Model, *capabilities: AbstractCapability[None], from_code: bool = False) -> Agent[None, str]:
    return Agent(
        model, deps_type=type(None), capabilities=list(capabilities), tools=[open_weather] if from_code else []
    )


def open_weather(ctx: RunContext[None]) -> str:
    """Loads the weather capability from code, recording a `CapabilityLoadDeltaPart` rather than an exchange."""
    ctx.load_capability('weather')
    return 'Opened.'


def _first_turn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    step = sum(isinstance(message, ModelResponse) for message in messages)
    if step == 0:
        # The model loads the capability itself, or calls a tool that loads it from code.
        loader = 'open_weather' if 'open_weather' in {tool.name for tool in info.function_tools} else 'load_capability'
        return ModelResponse(parts=[ToolCallPart(loader, {'id': 'weather'} if loader == 'load_capability' else {})])
    if step == 1:
        return ModelResponse(parts=[ToolCallPart('get_forecast', {'city': 'Athens'})])
    return ModelResponse(parts=[TextPart('Sunny in Athens.')])


@dataclass
class _LaterTurn:
    """Calls `get_forecast` for *city*, recording what each request offered and said."""

    city: str = 'Oslo'
    tools: list[list[str]] = field(default_factory=list[list[str]])
    requests: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.tools.append(sorted(tool.name for tool in info.function_tools))
        self.requests.append(messages)
        returns = [
            part for part in messages[-1].parts if isinstance(part, ToolReturnPart) and part.tool_name == 'get_forecast'
        ]
        if returns:
            return ModelResponse(parts=[TextPart(str(returns[0].content))])
        return ModelResponse(parts=[ToolCallPart('get_forecast', {'city': self.city})])


@dataclass
class _Summarizer:
    """Writes `SUMMARY`, recording each transcript it was asked to summarize."""

    prompts: list[str] = field(default_factory=list[str])

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.prompts.append('\n'.join(_user_texts(messages)))
        return ModelResponse(parts=[TextPart(SUMMARY)])


def _summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(SUMMARY)])


def _judge(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Judges every step unneeded, so each one that can be is dropped or summarized."""
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'needed_verbatim': 0, 'still_matters': 0})])


def _user_texts(messages: Sequence[ModelMessage]) -> list[str]:
    return [
        item.content if isinstance(item, TextContent) else str(item)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
        for item in ([part.content] if isinstance(part.content, str) else part.content)
    ]


def _load_deltas(messages: Sequence[ModelMessage]) -> list[CapabilityLoadDeltaPart]:
    return [part for message in messages for part in message.parts if isinstance(part, CapabilityLoadDeltaPart)]


def _shape(messages: Sequence[ModelMessage]) -> list[str]:
    """Each message as one line naming its parts, so a snapshot pins where records go and what they hold."""

    def describe(part: object) -> str:
        match part:
            case CapabilityLoadDeltaPart():
                return f'load {part.loaded}'
            case ToolAvailabilityDeltaPart():
                return f'reveal {part.tools_added}'
            case ToolCallPart():
                return f'{part.tool_name}({part.args})'
            case ToolReturnPart():
                return f'{part.tool_name} return'
            case UserPromptPart():
                return f'user {" ".join(_user_texts([ModelRequest(parts=[part])]))!r}'
            case TextPart():
                return f'text {part.content!r}'
            case CompactionPart():
                return 'compaction' + (f' ({part.provider_name})' if part.provider_name else '')
            case InstructionDeltaPart():
                return f'instructions {part.id}'
            case InstructionBaselinePart():
                return 'baseline'
            case _:  # pragma: no cover
                return type(part).__name__

    return [f'{message.kind}: {", ".join(describe(part) for part in message.parts)}' for message in messages]


async def _first_turn_history(*, from_code: bool = False) -> list[ModelMessage]:
    # The first turn doesn't compact, so the load it made is in the history the next turn compacts.
    first = await _agent(FunctionModel(_first_turn), Weather(), from_code=from_code).run('Weather in Athens?')
    return first.all_messages()


async def _run_second_turn(
    compaction: AbstractCapability[None], *, from_code: bool = False, compact: bool = True
) -> tuple[_LaterTurn, list[ModelMessage]]:
    second_turn = _LaterTurn()
    second = await _agent(FunctionModel(second_turn), Weather(), compaction, from_code=from_code).run(
        'And in Oslo?', message_history=await _first_turn_history(from_code=from_code), compact=compact
    )
    return second_turn, second.all_messages()


STRATEGIES = [
    pytest.param(
        'summarizing',
        partial(SummarizingCompaction[None], keep_messages=1, model=FunctionModel(_summarize)),
        id='summarizing',
    ),
    pytest.param('sliding', partial(SlidingWindowCompaction[None], keep_messages=1), id='sliding'),
    pytest.param(
        'relevance-dropping',
        partial(RelevanceCompaction[None], FunctionModel(_judge), target_tokens=1, keep_tokens=1),
        id='relevance-dropping',
        marks=pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY),
    ),
    pytest.param(
        'relevance-summarizing',
        partial(
            RelevanceCompaction[None],
            FunctionModel(_judge),
            summarizer=SummarizingCompaction(model=FunctionModel(_summarize)),
            target_tokens=1,
            keep_tokens=1,
        ),
        id='relevance-summarizing',
    ),
]


SHAPES = snapshot(
    {
        'summarizing': [
            'request: compaction',
            "request: load ['weather'], reveal ['get_forecast'], instructions capability:weather",
            "request: user 'And in Oslo?', baseline",
            "response: get_forecast({'city': 'Oslo'})",
            'request: get_forecast return',
            "response: text 'Sunny in Oslo'",
        ],
        'sliding': [
            'request: compaction',
            "request: load ['weather'], reveal ['get_forecast'], instructions capability:weather",
            "request: user 'Weather in Athens?', baseline",
            "request: user 'And in Oslo?'",
            "response: get_forecast({'city': 'Oslo'})",
            'request: get_forecast return',
            "response: text 'Sunny in Oslo'",
        ],
        'relevance-dropping': [
            'request: compaction',
            "request: load ['weather'], reveal ['get_forecast'], instructions capability:weather",
            "request: user 'Weather in Athens?', baseline",
            "response: text 'Sunny in Athens.'",
            "request: user 'And in Oslo?'",
            "response: get_forecast({'city': 'Oslo'})",
            'request: get_forecast return',
            "response: text 'Sunny in Oslo'",
        ],
        'relevance-summarizing': [
            'request: compaction',
            "request: load ['weather'], reveal ['get_forecast'], instructions capability:weather",
            "response: text 'Sunny in Athens.'",
            "request: user 'And in Oslo?', baseline",
            "response: get_forecast({'city': 'Oslo'})",
            'request: get_forecast return',
            "response: text 'Sunny in Oslo'",
        ],
    }
)
CODE_LOAD_SHAPES = snapshot(
    {
        'summarizing': [
            'request: compaction',
            "request: load ['weather'], reveal ['get_forecast'], instructions capability:weather",
            "request: user 'And in Oslo?', baseline",
            "response: get_forecast({'city': 'Oslo'})",
            'request: get_forecast return',
            "response: text 'Sunny in Oslo'",
        ],
        'sliding': [
            'request: compaction',
            "request: load ['weather'], reveal ['get_forecast'], instructions capability:weather",
            "request: user 'Weather in Athens?', baseline",
            "request: user 'And in Oslo?'",
            "response: get_forecast({'city': 'Oslo'})",
            'request: get_forecast return',
            "response: text 'Sunny in Oslo'",
        ],
        'relevance-dropping': [
            'request: compaction',
            "request: load ['weather'], reveal ['get_forecast'], instructions capability:weather",
            "request: user 'Weather in Athens?', baseline",
            "response: text 'Sunny in Athens.'",
            "request: user 'And in Oslo?'",
            "response: get_forecast({'city': 'Oslo'})",
            'request: get_forecast return',
            "response: text 'Sunny in Oslo'",
        ],
        'relevance-summarizing': [
            'request: compaction',
            "request: load ['weather'], reveal ['get_forecast'], instructions capability:weather",
            "response: text 'Sunny in Athens.'",
            "request: user 'And in Oslo?', baseline",
            "response: get_forecast({'city': 'Oslo'})",
            'request: get_forecast return',
            "response: text 'Sunny in Oslo'",
        ],
    }
)


def ops_status() -> str:
    """Report the status of the operations queue."""
    return 'All clear.'  # pragma: no cover


def refund_status(order_id: str) -> str:
    """Look up the refund status for an order."""
    return f'{order_id}: refunded'  # pragma: no cover


def _host_only_ops() -> Capability[None]:
    """A deferred capability only application code can load."""
    return Capability[None](id='ops', tools=[ops_status], defer_loading=True, model_loadable=False)


def _refunds() -> Capability[None]:
    """A deferred capability the model can load."""
    return Capability[None](id='refunds', tools=[refund_status], defer_loading=True)


@dataclass
class _RecordLoaded(AbstractCapability[None]):
    loaded: list[set[str]] = field(default_factory=lambda: [])
    """`ctx.loaded_capability_ids` on each request."""

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.loaded.append(set(ctx.loaded_capability_ids))
        return request_context


@dataclass
class _Answer:
    """Answers at once, recording the tools and messages of each request."""

    tools: list[list[str]] = field(default_factory=list[list[str]])
    requests: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.tools.append(sorted(tool.name for tool in info.function_tools))
        self.requests.append(messages)
        return ModelResponse(parts=[TextPart('Done.')])


def _consecutive_requests(messages: list[ModelMessage]) -> bool:
    return any(isinstance(a, ModelRequest) and isinstance(b, ModelRequest) for a, b in zip(messages, messages[1:]))


class TestCapabilityLoadsAcrossCompaction:
    @pytest.mark.parametrize(('name', 'make'), STRATEGIES)
    async def test_a_loaded_capability_stays_loaded(
        self, name: str, make: Callable[..., AbstractCapability[None]]
    ) -> None:
        second_turn, messages = await _run_second_turn(make())

        # The first request after the compaction offers the capability's tools, and the run states its instructions.
        assert second_turn.tools[0] == ['get_forecast', 'load_capability']
        assert STATED_INSTRUCTIONS in _stated(second_turn)
        # And the model's call to one of them runs.
        assert messages[-1].parts == [TextPart('Sunny in Oslo')]
        # The load is recorded again as a delta and its reveal, never as a `load_capability` exchange the model didn't
        # make. They sit right after the summary, or ahead of the kept messages when nothing replaced the removed ones.
        assert _shape(messages) == SHAPES[name]
        assert not any(isinstance(part, LoadCapabilityCallPart) for message in messages for part in message.parts)

    @pytest.mark.parametrize(('name', 'make'), STRATEGIES)
    async def test_a_capability_loaded_from_code_stays_loaded(
        self, name: str, make: Callable[..., AbstractCapability[None]]
    ) -> None:
        second_turn, messages = await _run_second_turn(make(), from_code=True)

        assert second_turn.tools[0] == ['get_forecast', 'load_capability', 'open_weather']
        assert STATED_INSTRUCTIONS in _stated(second_turn)
        assert messages[-1].parts == [TextPart('Sunny in Oslo')]
        # Recorded again the way it was recorded: a delta, and the reveal of its tools.
        assert _shape(messages) == CODE_LOAD_SHAPES[name]

    @pytest.mark.parametrize(
        'compaction',
        [
            pytest.param(
                ClearToolResults[None](keep_pairs=1, clear_tool_inputs=True),
                id='clear',
                marks=pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY),
            ),
            pytest.param(
                ClampOversizedMessages[None](max_part_chars=10, keep_head_chars=1, keep_tail_chars=1), id='clamp'
            ),
        ],
    )
    async def test_strategies_that_keep_every_message_leave_loads_alone(
        self, compaction: AbstractCapability[None]
    ) -> None:
        # `ClampOversizedMessages` edits each request rather than compacting, so nothing asks it to compact.
        second_turn, messages = await _run_second_turn(
            compaction, compact=not isinstance(compaction, ClampOversizedMessages)
        )

        assert second_turn.tools[0] == ['get_forecast', 'load_capability']
        assert messages[-1].parts == [TextPart('Sunny in Oslo')]
        assert _load_deltas(messages) == []

    async def test_a_recorded_load_is_recorded_again_by_the_next_compaction_and_never_summarized(self) -> None:
        summarizer = _Summarizer()
        compaction = SummarizingCompaction[None](keep_messages=1, model=FunctionModel(summarizer))

        def load_both(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('load_capability', {'id': 'weather'}),
                        ToolCallPart('load_capability', {'id': 'style'}),
                    ]
                )
            return ModelResponse(parts=[TextPart('Loaded.')])

        first = await _agent(FunctionModel(load_both), Weather(), Style()).run('Weather in Athens?')
        history = first.all_messages()
        for city in ['Oslo', 'Paris']:
            later_turn = _LaterTurn(city)
            result = await _agent(FunctionModel(later_turn), Weather(), Style(), compaction).run(
                f'And in {city}?', message_history=history, compact=True
            )
            history = result.all_messages()
            # Each turn's first request compacts, and both capabilities are still loaded, in the order they loaded.
            assert later_turn.tools[0] == ['get_forecast', 'load_capability']
            texts = _stated(later_turn)
            assert texts.index(STATED_INSTRUCTIONS) < texts.index(STATED_STYLE_INSTRUCTIONS)
            # Each compaction summarized the earlier records away and recorded the loads anew, right after its summary.
            assert [delta.loaded for delta in _load_deltas(history)] == [['weather'], ['style']]
            summary_at = max(
                index
                for index, message in enumerate(history)
                if any(isinstance(part, CompactionPart) for part in message.parts)
            )
            assert _shape(history[summary_at + 1 : summary_at + 2]) == [
                "request: load ['weather'], reveal ['get_forecast'], load ['style'], "
                'instructions capability:weather, instructions capability:style'
            ]

        # Load state is never summarized, the model's own loads included: the records carry it.
        assert len(summarizer.prompts) > 1
        assert not any('load_capability' in prompt for prompt in summarizer.prompts)

    @pytest.mark.parametrize(
        'capabilities',
        [
            pytest.param([Weather(defer_loading=False)], id='now-always-on'),
            pytest.param([], id='no-longer-registered'),
        ],
    )
    async def test_a_load_the_run_has_no_use_for_is_not_recorded(
        self, capabilities: list[AbstractCapability[None]]
    ) -> None:
        compaction = SummarizingCompaction[None](keep_messages=1, model=FunctionModel(_summarize))
        model = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')]))
        result = await _agent(model, *capabilities, compaction).run(
            'Hi', message_history=await _first_turn_history(), compact=True
        )

        messages = result.all_messages()
        assert not any(isinstance(part, LoadCapabilityCallPart) for message in messages for part in message.parts)
        assert _load_deltas(messages) == []

    async def test_only_a_loads_own_reveal_is_recorded_with_it(self) -> None:
        # Tools revealed by a search or a tool's `ToolReturn(tools=...)` aren't the load's: they're kept, or not, apart.
        original: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('Weather in Athens?')]),
            ModelResponse(parts=[LoadCapabilityCallPart(args={'id': 'weather'}, tool_call_id='load')]),
            ModelRequest(
                parts=[
                    LoadCapabilityReturnPart(content={'message': 'loaded'}, tool_call_id='load'),
                    ToolAvailabilityDeltaPart(tools_added=['found'], tool_call_id='search'),
                    ToolAvailabilityDeltaPart(tools_added=['get_forecast'], tool_call_id='load'),
                    ToolAvailabilityDeltaPart(tools_added=['revealed']),
                ]
            ),
            ModelRequest(parts=[UserPromptPart('And in Oslo?')]),
        ]
        compacted = [original[0], original[-1]]

        result = keep_capability_loads(original, compacted, kept_from=1, deferred_ids={'weather'})

        assert _shape(result) == snapshot(
            [
                "request: user 'Weather in Athens?'",
                "request: load ['weather'], reveal ['get_forecast']",
                "request: user 'And in Oslo?'",
            ]
        )

    @pytest.mark.parametrize('load_call_id', [pytest.param(None, id='before-request'), pytest.param('tool', id='tool')])
    async def test_a_reveal_after_a_toolless_load_from_code_is_not_the_loads(self, load_call_id: str | None) -> None:
        # A load from code without tools leaves only its delta, so the reveal right after it is someone else's.
        original: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('Weather in Athens?')]),
            ModelResponse(parts=[TextPart('Sunny.')]),
            ModelRequest(
                parts=[
                    CapabilityLoadDeltaPart(loaded=['style'], tool_call_id=load_call_id),
                    ToolAvailabilityDeltaPart(tools_added=['found'], tool_call_id='search'),
                ]
            ),
            ModelRequest(parts=[UserPromptPart('And in Oslo?')]),
        ]
        compacted = [original[0], original[-1]]

        result = keep_capability_loads(original, compacted, kept_from=1, deferred_ids={'style'})

        assert _shape(result) == snapshot(
            [
                "request: user 'Weather in Athens?'",
                "request: load ['style']",
                "request: user 'And in Oslo?'",
            ]
        )

    async def test_an_unloaded_capability_is_not_recorded_again(self) -> None:
        # A per-step `DynamicCapability` that stopped returning a capability unloaded it, so compaction leaves it so.
        original: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('Weather in Athens?')]),
            ModelResponse(parts=[LoadCapabilityCallPart(args={'id': 'weather'}, tool_call_id='load')]),
            ModelRequest(
                parts=[
                    LoadCapabilityReturnPart(content={'message': 'loaded'}, tool_call_id='load'),
                    ToolAvailabilityDeltaPart(tools_added=['get_forecast'], tool_call_id='load'),
                ]
            ),
            ModelResponse(parts=[TextPart('Sunny.')]),
            ModelRequest(parts=[UserPromptPart('And in Oslo?'), CapabilityLoadDeltaPart(unloaded=['weather'])]),
            ModelResponse(parts=[TextPart('No forecast.')]),
            ModelRequest(parts=[UserPromptPart('Thanks')]),
        ]
        compacted = [original[0], original[-1]]

        result = keep_capability_loads(original, compacted, kept_from=1, deferred_ids={'weather'})

        assert result == compacted

    async def test_compact_now_records_loads_without_a_run(self) -> None:
        history = await _first_turn_history()
        next_prompt = ModelRequest(parts=[UserPromptPart('And in Oslo?')])

        compacted = await compact_now(
            SummarizingCompaction[None](keep_messages=1), [*history, next_prompt], model=FunctionModel(_summarize)
        )

        # There's no registry of the next run to check; that run ignores a load of a capability it doesn't register.
        assert [delta.loaded for delta in _load_deltas(compacted)] == [['weather']]
        assert compacted[-1] is next_prompt

    async def test_compact_now_leaves_the_instructions_the_history_stated_alone(self) -> None:
        history = await _first_turn_history()
        next_prompt = ModelRequest(parts=[UserPromptPart('And in Oslo?')])

        compacted = await compact_now(
            SummarizingCompaction[None](keep_messages=1), [*history, next_prompt], model=FunctionModel(_summarize)
        )

        # The agent it compacts on doesn't register the capability, but that doesn't withdraw its instructions.
        assert not any(isinstance(part, InstructionDeltaPart) for message in compacted for part in message.parts)
        # So the next run, which registers it, still has it loaded, with its tool and its instructions.
        later_turn = _LaterTurn()
        await _agent(FunctionModel(later_turn), Weather()).run(message_history=compacted)
        assert later_turn.tools[0] == ['get_forecast', 'load_capability']
        assert STATED_INSTRUCTIONS in _stated(later_turn)

    @pytest.mark.parametrize('from_code', [False, True], ids=['model-load', 'load-from-code'])
    @pytest.mark.parametrize('model_loadable', [True, False], ids=['model-loadable', 'host-only'])
    async def test_compact_now_keeps_a_models_load_from_counting_as_one_from_code(
        self, from_code: bool, model_loadable: bool
    ) -> None:
        """A model's load `compact_now` records again loads the capability only while the model may load it.

        Outside a run, which capabilities only application code can load is unknown, so a `load_capability` exchange
        is recorded again as a client's load, which a run drops for such a capability, as it would the exchange.
        Recorded as a load from code, it would load a capability only application code can load. A load from code is
        recorded again as one, and loads it either way.
        """
        history = await _first_turn_history(from_code=from_code)
        compacted = await compact_now(
            SummarizingCompaction[None](keep_messages=1),
            [*history, ModelRequest(parts=[UserPromptPart('And in Oslo?')])],
            model=FunctionModel(_summarize),
        )
        assert [delta.loaded for delta in _load_deltas(compacted)] == [['weather']]

        weather = Weather()
        weather.model_loadable = model_loadable
        later_turn = _LaterTurn()
        await _agent(FunctionModel(later_turn), weather, from_code=from_code).run(message_history=compacted)

        loaded = model_loadable or from_code
        offered = [*(['get_forecast'] if loaded else []), *(['load_capability'] if model_loadable else [])]
        assert later_turn.tools[0] == [*offered, *(['open_weather'] if from_code else [])]
        # Its instructions are stated once on the first request, or not at all.
        assert _user_texts(later_turn.requests[0]).count(STATED_INSTRUCTIONS) == (1 if loaded else 0)

    @pytest.mark.parametrize('from_client', [True, False], ids=['client-history', 'server-history'])
    async def test_compact_now_keeps_a_clients_load_from_counting_as_one_from_code(self, from_client: bool) -> None:
        """A client's load `compact_now` records again is still a client's load.

        Recorded again as a load from code, a client's load would load a capability only application code can load.
        """
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('Hello')]),
            ModelResponse(parts=[TextPart('Hi.')]),
            ModelRequest(
                parts=[
                    UserPromptPart('Open ops.'),
                    CapabilityLoadDeltaPart(loaded=['ops']),
                    ToolAvailabilityDeltaPart(tools_added=['ops_status']),
                    CapabilityLoadDeltaPart(loaded=['refunds']),
                ]
            ),
            ModelResponse(parts=[TextPart('Opened.')]),
            ModelRequest(parts=[UserPromptPart('Next')]),
        ]
        history = sanitize_messages(messages) if from_client else messages
        compacted = await compact_now(
            SummarizingCompaction[None](keep_messages=1), history, model=FunctionModel(_summarize)
        )
        assert [delta.loaded for delta in _load_deltas(compacted)] == [['ops'], ['refunds']]

        recorder = _RecordLoaded()
        later_turn = _Answer()
        agent = Agent(
            FunctionModel(later_turn), deps_type=type(None), capabilities=[_refunds(), _host_only_ops(), recorder]
        )
        await agent.run(message_history=compacted)

        assert recorder.loaded == [{'refunds'} if from_client else {'ops', 'refunds'}]
        assert ('ops_status' in later_turn.tools[0]) is not from_client

    async def test_compact_now_keeps_a_load_from_code_apart_from_a_clients_load(self) -> None:
        """`compact_now` records a load from code and a client's load in requests of their own, which runs keep apart.

        Merged into the request marked as the client's, the load from code would read as the client's, which a run drops
        for a capability only application code can load.
        """
        trusted: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('Hello')]),
            ModelResponse(parts=[TextPart('Hi.')]),
            ModelRequest(
                parts=[
                    UserPromptPart('Open ops.'),
                    CapabilityLoadDeltaPart(loaded=['ops']),
                    ToolAvailabilityDeltaPart(tools_added=['ops_status']),
                ]
            ),
            ModelResponse(parts=[TextPart('Opened.')]),
        ]
        client = sanitize_messages(
            [
                ModelRequest(parts=[UserPromptPart('Refunds.'), CapabilityLoadDeltaPart(loaded=['refunds'])]),
                ModelResponse(parts=[TextPart('Ok.')]),
                ModelRequest(parts=[UserPromptPart('Next')]),
            ]
        )
        compacted = await compact_now(
            SummarizingCompaction[None](keep_messages=1), [*trusted, *client], model=FunctionModel(_summarize)
        )
        assert [(delta.loaded, message.metadata) for message in compacted for delta in _load_deltas([message])] == [
            (['ops'], None),
            (['refunds'], {'__pydantic_ai__': {'unstated_loads': True}}),
        ]

        # The next run cleans the history as each run does at its start, and the one after it reads what that kept.
        second = _Answer()
        result = await Agent(
            FunctionModel(second), deps_type=type(None), capabilities=[_refunds(), _host_only_ops()]
        ).run('Again', message_history=compacted)
        recorder = _RecordLoaded()
        third = _Answer()
        await Agent(
            FunctionModel(third), deps_type=type(None), capabilities=[_refunds(), _host_only_ops(), recorder]
        ).run('Third', message_history=result.all_messages())

        assert recorder.loaded == [{'ops', 'refunds'}]
        assert not any(_consecutive_requests(messages) for messages in [*second.requests, *third.requests])

    @pytest.mark.parametrize('compact', [False, True], ids=['uncompacted', 'compact-now'])
    async def test_compact_now_keeps_a_models_reveal_counted_as_given(self, compact: bool) -> None:
        """The reveal of a model's load `compact_now` records again still counts as tools the model was given.

        Only the load is marked as a client's would be, as which capabilities only application code can load is
        unknown outside a run. The reveal is the model's own, so a later run that doesn't define its tool tells the
        model the tool was removed, as it does for the history before the compaction.

        The later run starts with a prompt of its own: resumed without one, the records would merge into the request it
        sends, which then counts as this run's, whose reveals aren't ones an earlier run gave the model.
        """
        next_prompt = ModelRequest(parts=[UserPromptPart('And in Oslo?')])
        history: list[ModelMessage] = [*await _first_turn_history(), next_prompt]
        if compact:
            history = await compact_now(
                SummarizingCompaction[None](keep_messages=1), history, model=FunctionModel(_summarize)
            )
            [recorded] = [message for message in history if _load_deltas([message])]
            assert recorded.metadata == {'__pydantic_ai__': {'unstated_loads': True}}

        seen: list[list[ModelMessage]] = []

        def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(messages)
            return ModelResponse(parts=[TextPart('No forecast.')])

        await _agent(FunctionModel(answer)).run(
            'Thanks', message_history=[*history, ModelResponse(parts=[TextPart('Checking Oslo.')])]
        )

        # The removal of the other tools the model had, like `load_capability`, may share the note.
        removal = TOOL_REMOVAL_ANNOUNCEMENT.format(names='')
        notes = [
            part.content
            for message in seen[0]
            for part in message.parts
            if isinstance(part, SystemPromptPart | UserPromptPart)
            and isinstance(part.content, str)
            and removal in part.content
        ]
        assert sum('`get_forecast`' in note for note in notes) == 1

    async def test_a_history_holding_only_recorded_loads_and_a_summary_is_not_summarized_again(self) -> None:
        history = await _first_turn_history()
        compacted = await compact_now(
            SummarizingCompaction[None](keep_messages=1),
            [*history, ModelRequest(parts=[UserPromptPart('And in Oslo?')])],
            model=FunctionModel(_summarize),
        )

        def must_not_summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise AssertionError('summarized again')  # pragma: no cover

        # Everything ahead of the newest message is the kept first prompt, the summary and the recorded load.
        again = await compact_now(
            SummarizingCompaction[None](keep_tokens=1),
            compacted,
            model=FunctionModel(must_not_summarize),
        )
        assert again == compacted

    async def test_recording_again_on_its_own_result_changes_nothing(self) -> None:
        # Core's compaction step (#11454) calls this after whichever compaction ran, a strategy's included.
        original = [*await _first_turn_history(), ModelRequest(parts=[UserPromptPart('And in Oslo?')])]
        agent = _agent(FunctionModel(_summarize), Weather(), SummarizingCompaction[None](keep_messages=1))
        compacted = (await agent.compact_history(original)).all_messages()
        # Core recorded the load again after the compaction.
        assert any("load ['weather']" in line for line in _shape(compacted))

        again = keep_capability_loads(original, compacted, kept_from=len(compacted) - 1, deferred_ids={'weather'})
        assert again == compacted


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_a_capability_from_a_per_step_factory_stays_loaded_across_compaction() -> None:
    """A load of a capability a `DynamicCapability(per_run_step=True)` returns is recorded again after the summary."""

    def weather(ctx: RunContext[None]) -> Weather:
        return Weather()

    def per_step() -> DynamicCapability[None]:
        return DynamicCapability(weather, per_run_step=True)

    first = await _agent(FunctionModel(_first_turn), per_step()).run('Weather in Athens?')
    second_turn = _LaterTurn()
    compaction = SummarizingCompaction[None](keep_messages=1, model=FunctionModel(_summarize))
    second = await _agent(FunctionModel(second_turn), per_step(), compaction).run(
        'And in Oslo?', message_history=first.all_messages(), compact=True
    )

    assert second.output == 'Sunny in Oslo'
    assert _shape(second.all_messages()) == snapshot(
        [
            'request: compaction',
            "request: load ['weather'], reveal ['get_forecast'], instructions capability:weather",
            "request: user 'And in Oslo?', baseline",
            "response: get_forecast({'city': 'Oslo'})",
            'request: get_forecast return',
            "response: text 'Sunny in Oslo'",
        ]
    )
