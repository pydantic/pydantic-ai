"""`ModelRequestParameters` is built locally before any provider request, so these are unit tests: no recording can reach it."""

from dataclasses import replace
from typing import Any, Literal
from unittest.mock import patch

import pytest
from pydantic import TypeAdapter

from pydantic_ai._parts_manager import tool_def_ui_visibility, ui_visibility_stamps
from pydantic_ai.messages import ModelMessage, ToolKind
from pydantic_ai.models import Model, ModelRequestParameters, ToolDefinition, ToolVisibility
from pydantic_ai.native_tools import (
    AbstractNativeTool,
    AdvisorTool,
    CodeExecutionTool,
    FileSearchTool,
    ImageGenerationTool,
    MCPServerTool,
    MemoryTool,
    WebFetchTool,
    WebSearchTool,
    WebSearchUserLocation,
)
from pydantic_ai.native_tools._tool_search import ToolSearchTool
from pydantic_ai.output import StructuredOutputMode
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings

from .._inline_snapshot import snapshot

ta = TypeAdapter(ModelRequestParameters)


def test_model_request_parameters_are_serializable():
    params = ModelRequestParameters(
        function_tools=[],
        native_tools=[],
        output_mode='text',
        allow_text_output=True,
        output_tools=[],
        output_object=None,
    )
    dumped = ta.dump_python(params)
    assert dumped == snapshot(
        {
            'function_tools': [],
            'native_tools': [],
            'tool_visibility': None,
            'revealed_tool_names': set(),
            'introduced_tool_names': set(),
            'deferred_capability_ids': set(),
            'deferred_capabilities': [],
            'output_mode': 'text',
            'output_object': None,
            'output_tools': [],
            'prompted_output_template': None,
            'allow_text_output': True,
            'allow_image_output': False,
            'instruction_parts': None,
            'instruction_visibility': None,
            'thinking': None,
            'cache': None,
        }
    )
    assert ta.validate_python(dumped) == params

    params = ModelRequestParameters(
        function_tools=[ToolDefinition(name='test')],
        native_tools=[
            WebSearchTool(user_location=WebSearchUserLocation(city='New York', country='US')),
            CodeExecutionTool(),
            WebFetchTool(),
            ImageGenerationTool(size='1024x1024'),
            MemoryTool(),
            MCPServerTool(id='deepwiki', url='https://mcp.deepwiki.com/mcp'),
            MCPServerTool(id='github', url='https://api.githubcopilot.com/mcp'),
        ],
        output_mode='text',
        allow_text_output=True,
        output_tools=[ToolDefinition(name='final_result')],
        output_object=None,
    )
    dumped = ta.dump_python(params)
    assert dumped == snapshot(
        {
            'function_tools': [
                {
                    'name': 'test',
                    'parameters_json_schema': {'type': 'object', 'properties': {}},
                    'description': None,
                    'outer_typed_dict_key': None,
                    'strict': None,
                    'sequential': False,
                    'kind': 'function',
                    'metadata': None,
                    'annotations': None,
                    'timeout': None,
                    'durable': None,
                    'ui_visibility': None,
                    'defer_loading': False,
                    'toolset_id': None,
                    'unless_native': None,
                    'with_native': None,
                    'unless_tool_kind': None,
                    'tool_kind': None,
                    'return_schema': None,
                    'include_return_schema': None,
                    'capability_id': None,
                }
            ],
            'native_tools': [
                {
                    'kind': 'web_search',
                    'optional': False,
                    'provider_settings': None,
                    'search_context_size': 'medium',
                    'user_location': {'city': 'New York', 'country': 'US'},
                    'blocked_domains': None,
                    'allowed_domains': None,
                    'max_uses': None,
                    'external_web_access': None,
                },
                {'kind': 'code_execution', 'optional': False, 'files': None},
                {
                    'kind': 'web_fetch',
                    'optional': False,
                    'provider_settings': None,
                    'max_uses': None,
                    'allowed_domains': None,
                    'blocked_domains': None,
                    'enable_citations': False,
                    'max_content_tokens': None,
                },
                {
                    'kind': 'image_generation',
                    'optional': False,
                    'provider_settings': None,
                    'action': 'auto',
                    'background': 'auto',
                    'input_fidelity': None,
                    'moderation': 'auto',
                    'model': None,
                    'output_compression': None,
                    'output_format': None,
                    'partial_images': 0,
                    'quality': 'auto',
                    'size': '1024x1024',
                    'aspect_ratio': None,
                },
                {'kind': 'memory', 'optional': False},
                {
                    'kind': 'mcp_server',
                    'optional': False,
                    'id': 'deepwiki',
                    'url': 'https://mcp.deepwiki.com/mcp',
                    'authorization_token': None,
                    'description': None,
                    'allowed_tools': None,
                    'headers': None,
                },
                {
                    'kind': 'mcp_server',
                    'optional': False,
                    'id': 'github',
                    'url': 'https://api.githubcopilot.com/mcp',
                    'authorization_token': None,
                    'description': None,
                    'allowed_tools': None,
                    'headers': None,
                },
            ],
            'tool_visibility': None,
            'revealed_tool_names': set(),
            'introduced_tool_names': set(),
            'deferred_capability_ids': set(),
            'deferred_capabilities': [],
            'output_mode': 'text',
            'output_object': None,
            'output_tools': [
                {
                    'name': 'final_result',
                    'parameters_json_schema': {'type': 'object', 'properties': {}},
                    'description': None,
                    'outer_typed_dict_key': None,
                    'strict': None,
                    'sequential': False,
                    'kind': 'function',
                    'metadata': None,
                    'annotations': None,
                    'timeout': None,
                    'durable': None,
                    'ui_visibility': None,
                    'defer_loading': False,
                    'toolset_id': None,
                    'unless_native': None,
                    'with_native': None,
                    'unless_tool_kind': None,
                    'tool_kind': None,
                    'return_schema': None,
                    'include_return_schema': None,
                    'capability_id': None,
                }
            ],
            'prompted_output_template': None,
            'allow_text_output': True,
            'allow_image_output': False,
            'instruction_parts': None,
            'instruction_visibility': None,
            'thinking': None,
            'cache': None,
        }
    )
    assert ta.validate_python(dumped) == params


@pytest.mark.parametrize(
    'tool',
    [
        WebSearchTool(provider_settings={'anthropic': {'response_inclusion': 'excluded'}}),
        WebSearchTool(provider_settings={'openrouter': {'engine': 'exa', 'max_results': 3}}),
        WebFetchTool(provider_settings={'anthropic': {'use_cache': False}}),
        AdvisorTool(model='advisor', provider_settings={'openrouter': {'forward_transcript': True}}),
        AdvisorTool(model='advisor', provider_settings={'anthropic': {'caching': '5m'}}),
        ImageGenerationTool(provider_settings={'openai': {'quality': 'high'}}),
        FileSearchTool(file_store_ids=['store'], provider_settings={'xai': {'retrieval_mode': 'keyword'}}),
    ],
)
def test_provider_settings_survive_serialization(tool: AbstractNativeTool):
    """Durable execution sends native tools through this round trip between activities."""
    params = ModelRequestParameters(native_tools=[tool])

    assert ta.validate_json(ta.dump_json(params)) == params


def test_provider_settings_payload_with_unknown_option_is_kept():
    """Like model settings, an option this version doesn't know is kept for a model that reads it, not rejected."""
    payload = {'native_tools': [{'kind': 'web_search', 'provider_settings': {'openrouter': {'future': 1}}}]}

    params = ta.validate_python(payload)

    assert params.native_tools == [WebSearchTool(provider_settings={'openrouter': {'future': 1}})]  # pyright: ignore[reportArgumentType]
    assert ta.validate_json(ta.dump_json(params)) == params


def test_model_request_parameters_cache_round_trip():
    """A non-`None` resolved `cache` survives serialization; durable-execution engines
    (e.g. Temporal) serialize the parameters across the activity boundary."""
    params = ModelRequestParameters(cache='1h')
    assert ta.validate_python(ta.dump_python(params)).cache == '1h'


def test_request_visibility_state_survives_serialization_but_stays_out_of_repr():
    """Visibility state has to cross a durable-execution boundary, and stay out of the repr.

    Temporal hands the model activity a `_RequestParams` carrying the whole
    `ModelRequestParameters`, serialized by the pydantic data converter, and the adapters read both
    sets on the far side — Anthropic decides there whether the corpus is capability-only. Excluding
    them from serialization would deliver empty state to every durable run, which nothing that
    stays inside one process would notice. `revealed_tool_names` stays out of the repr via
    `repr=False`; `tool_visibility` relies on the no-defaults repr instead — omitted while `None`
    (authored), visible once resolved — so object snapshots can see resolution state and never
    mismatch invisibly.
    """
    params = ModelRequestParameters(revealed_tool_names={'deferred_tool'})

    round_tripped = ta.validate_python(ta.dump_python(params, mode='json'))

    assert round_tripped.revealed_tool_names == {'deferred_tool'}
    assert repr(params) == snapshot('ModelRequestParameters(function_tools=[], native_tools=[], output_tools=[])')
    assert repr(replace(params, tool_visibility={'t': 'visible'})) == snapshot(
        "ModelRequestParameters(function_tools=[], native_tools=[], tool_visibility={'t': 'visible'}, output_tools=[])"
    )


@pytest.mark.parametrize('visibility', ['visible', 'deferred', 'withheld', 'via_history'])
def test_tool_visibility_round_trip_and_equality(
    visibility: Literal['visible', 'deferred', 'withheld', 'via_history'],
):
    params = ModelRequestParameters(function_tools=[ToolDefinition(name='t')], tool_visibility={'t': visibility})

    dumped = ta.dump_python(params, mode='json')
    round_tripped = ta.validate_python(dumped)
    assert round_tripped.tool_visibility == {'t': visibility}

    del dumped['tool_visibility']
    old_payload = ta.validate_python(dumped)
    assert old_payload.tool_visibility is None

    assert ModelRequestParameters(tool_visibility={'t': visibility}) == ModelRequestParameters(
        tool_visibility={'t': visibility}
    )
    assert ModelRequestParameters(tool_visibility={'t': visibility}) != ModelRequestParameters()


def test_visibility_of_unresolved_parameters_uses_authored_deferral() -> None:
    params = ModelRequestParameters(
        function_tools=[ToolDefinition(name='hidden', defer_loading=True), ToolDefinition(name='visible')]
    )
    assert params.visibility_of('hidden') == 'withheld'
    assert params.visibility_of('visible') == 'visible'
    assert params.visibility_of('unknown') == 'visible'


def test_available_tool_names_for_kind_skips_deferred_tools_until_history_reveals_them() -> None:
    lookup = ToolKind('request_parameters', 'lookup')
    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(name='search', tool_kind='request_parameters.search'),
            ToolDefinition(name='hidden_lookup', tool_kind=lookup, defer_loading=True),
            ToolDefinition(name='revealed_lookup', tool_kind=lookup, defer_loading=True),
            ToolDefinition(name='lookup', tool_kind=lookup),
        ],
        revealed_tool_names={'revealed_lookup'},
    )
    assert params.available_tool_names_for_kind(lookup) == ['revealed_lookup', 'lookup']
    assert params.available_tool_names_for_kind(lookup.id) == ['revealed_lookup', 'lookup']
    assert params.available_tool_names_for_kind('request_parameters.missing') == []


@pytest.mark.parametrize(
    'output_mode, expected_allow_text',
    [
        ('tool', False),
        ('native', True),
        ('prompted', True),
    ],
)
def test_with_default_output_mode(output_mode: StructuredOutputMode, expected_allow_text: bool):
    params = ModelRequestParameters(output_mode='auto', allow_text_output=True)
    resolved = params.with_default_output_mode(output_mode)
    assert resolved.output_mode == output_mode
    assert resolved.allow_text_output == expected_allow_text


def test_with_default_output_mode_noop_when_not_auto():
    params = ModelRequestParameters(output_mode='tool', allow_text_output=False)
    resolved = params.with_default_output_mode('native')
    assert resolved is params

    params = ModelRequestParameters(output_mode='tool', allow_text_output=True)
    resolved = params.with_default_output_mode('native')
    assert resolved is params
    assert resolved.allow_text_output is True


def test_with_default_output_mode_overrides_allow_text():
    params = ModelRequestParameters(output_mode='auto', allow_text_output=False)
    resolved = params.with_default_output_mode('native')
    assert resolved.output_mode == 'native'
    assert resolved.allow_text_output is True


def test_deferred_capability_ids_records_which_capabilities_defer_loading():
    """The field says which *capabilities* defer loading, which the tool definitions cannot.

    `capability_id` records which capability contributed a tool, and `defer_loading` is set both by
    a deferred capability and by a search-gated tool inside an always-on one — so ownership alone
    cannot tell the two apart. The agent reads it off the capability instances instead, and
    adapters and reveal-gating rely on it meaning what it says.
    """
    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(name='gated', defer_loading=True, capability_id='refunds'),
            ToolDefinition(name='searchable', defer_loading=True, capability_id='eager_capability'),
            ToolDefinition(name='plain', capability_id='eager_capability'),
        ],
        deferred_capability_ids={'refunds'},
    )
    assert params.deferred_capability_ids == {'refunds'}
    # `eager_capability` owns a deferred tool but does not itself defer, so it is absent — the
    # distinction that a derivation from the definitions would collapse.
    assert 'eager_capability' not in params.deferred_capability_ids


def test_old_serialized_payload_with_deferred_capability_ids_still_validates():
    """A v2.23-era Temporal payload carries the removed field; deserialization must not choke."""
    dumped = ta.dump_python(ModelRequestParameters(), mode='json')
    dumped['deferred_capability_ids'] = ['refunds']
    ta.validate_python(dumped)


def test_declared_tool_defs_never_drops_an_output_tool():
    """The visibility filter applies to function tools only.

    `tool_visibility` is keyed by name; a hidden function tool sharing a name with an output tool
    must not shadow the output tool out of the provider's `tools` collection.
    """
    output_tool = ToolDefinition(name='final_result', kind='output')
    params = ModelRequestParameters(
        function_tools=[ToolDefinition(name='final_result', defer_loading=True)],
        output_tools=[output_tool],
        tool_visibility={'final_result': 'withheld'},
    )
    assert params.declared_function_tools == []
    assert params.declared_tool_defs == {'final_result': output_tool}


def test_prepare_request_fused_and_custom_resolve_request_tools():
    """`Model.prepare_request` fuses return-schema and tool resolution while preserving subclass/instance overrides."""

    class DummyModel(Model):
        @property
        def system(self) -> str:
            return 'test'

        @property
        def model_name(self) -> str:
            return 'dummy'

        @property
        def base_url(self) -> str | None:
            return None

        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> Any:
            raise NotImplementedError

        @classmethod
        def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
            return frozenset({ToolSearchTool})

        @property
        def tool_deferral_mode(self) -> Literal['standalone', 'with_tool_search'] | None:
            return 'with_tool_search'

    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(
                name='searchable',
                description='Find records',
                defer_loading=True,
                with_native='tool_search',
                return_schema={'type': 'string'},
                include_return_schema=False,
            ),
            ToolDefinition(
                name='fallback',
                description='Local search',
                unless_native='tool_search',
                return_schema={'type': 'integer'},
                include_return_schema=True,
            ),
            ToolDefinition(
                name='plain_inject',
                description='Compute',
                return_schema={'type': 'integer'},
                include_return_schema=True,
            ),
        ],
        native_tools=[ToolSearchTool(optional=True)],
    )

    model = DummyModel(profile=ModelProfile(supports_tool_return_schema=False))
    _, prepared = model.prepare_request(None, params)
    by_name = {t.name: t for t in prepared.function_tools}
    assert set(by_name) == {'searchable', 'plain_inject'}
    assert by_name['searchable'].return_schema is None
    assert by_name['searchable'].with_native == 'tool_search'
    assert by_name['plain_inject'].return_schema is None
    assert by_name['plain_inject'].description is not None
    assert 'Return schema:' in by_name['plain_inject'].description
    assert prepared.tool_visibility == {'searchable': 'deferred', 'plain_inject': 'visible'}

    seen_return_schemas: list[dict[str, Any] | None] = []

    class CustomResolveModel(DummyModel):
        def _resolve_request_tools(self, params: ModelRequestParameters) -> ModelRequestParameters:
            seen_return_schemas.extend(t.return_schema for t in params.function_tools)
            return super()._resolve_request_tools(params)

    custom_model = CustomResolveModel(profile=ModelProfile(supports_tool_return_schema=False))
    _, custom_prepared = custom_model.prepare_request(None, params)
    # Subclass override receives params after `prepare_return_schemas` already ran.
    assert seen_return_schemas == [None, None, None]
    assert {t.name: t for t in custom_prepared.function_tools} == {t.name: t for t in prepared.function_tools}


def test_declared_function_tools_matches_visibility_of_fallbacks():
    """`declared_function_tools` matches `visibility_of` when `tool_visibility` is `None`, empty, or partial."""
    visible = ToolDefinition(name='visible_tool', defer_loading=False)
    deferred = ToolDefinition(name='deferred_tool', defer_loading=True)
    withheld = ToolDefinition(name='withheld_tool', defer_loading=True)
    via_history = ToolDefinition(name='history_tool', defer_loading=True)
    unlisted_plain = ToolDefinition(name='unlisted_plain', defer_loading=False)
    unlisted_deferred = ToolDefinition(name='unlisted_deferred', defer_loading=True)
    all_tools = [visible, deferred, withheld, via_history, unlisted_plain, unlisted_deferred]

    visibility_cases: tuple[dict[str, ToolVisibility] | None, ...] = (
        None,
        {},
        {
            'visible_tool': 'visible',
            'deferred_tool': 'deferred',
            'withheld_tool': 'withheld',
            'history_tool': 'via_history',
        },
    )
    for visibility in visibility_cases:
        params = ModelRequestParameters(function_tools=all_tools, tool_visibility=visibility)
        expected = [t for t in all_tools if params.visibility_of(t.name) not in ('withheld', 'via_history')]
        assert params.declared_function_tools == expected


def test_ui_visibility_stamps_includes_non_declared_and_output_tool_override():
    """`ui_visibility_stamps` covers `via_history`/`withheld` tools and respects output tool name shadowing."""
    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(name='revealed_private', defer_loading=True, ui_visibility='private'),
            ToolDefinition(name='withheld_redacted', defer_loading=True, ui_visibility='redacted'),
            ToolDefinition(
                name='withheld_unapproved_private',
                defer_loading=True,
                kind='unapproved',
                ui_visibility='private',
            ),
            ToolDefinition(name='shadowed_by_output', ui_visibility='private'),
            ToolDefinition(name='overridden_by_output', ui_visibility='private'),
        ],
        output_tools=[
            ToolDefinition(name='shadowed_by_output', kind='output', ui_visibility=None),
            ToolDefinition(name='overridden_by_output', kind='output', ui_visibility='private'),
        ],
        tool_visibility={
            'revealed_private': 'via_history',
            'withheld_redacted': 'withheld',
            'withheld_unapproved_private': 'withheld',
            'shadowed_by_output': 'visible',
            'overridden_by_output': 'visible',
        },
    )

    assert ui_visibility_stamps(params) == {
        'revealed_private': 'private',
        'withheld_redacted': 'redacted',
        'withheld_unapproved_private': 'redacted',
        'overridden_by_output': 'public',
    }
    assert 'declared_function_tools' not in params.__dict__
    expected_from_tool_defs = {
        name: visibility
        for name, tool_def in params.tool_defs.items()
        if (visibility := tool_def_ui_visibility(tool_def)) is not None
    }
    assert ui_visibility_stamps(params) == expected_from_tool_defs


def test_prepare_request_warns_for_dropped_unless_native_without_return_schema():
    """Dropped `unless_native` fallbacks still emit the `include_return_schema` warning on fused and two-step paths."""

    class DummyModel(Model):
        @property
        def system(self) -> str:
            return 'test'

        @property
        def model_name(self) -> str:
            return 'dummy'

        @property
        def base_url(self) -> str | None:
            return None

        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> Any:
            raise NotImplementedError

        @classmethod
        def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
            return frozenset({ToolSearchTool})

        @property
        def tool_deferral_mode(self) -> Literal['standalone', 'with_tool_search'] | None:
            return 'with_tool_search'

    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(
                name='fallback_none',
                description='Local search',
                unless_native='tool_search',
                return_schema=None,
                include_return_schema=True,
            ),
            ToolDefinition(
                name='fallback_empty',
                description='Local search 2',
                unless_native='tool_search',
                return_schema={},
                include_return_schema=True,
            ),
        ],
        native_tools=[ToolSearchTool()],
    )

    model = DummyModel(profile=ModelProfile(supports_tool_return_schema=False))
    with pytest.warns(UserWarning, match='has `include_return_schema` enabled but no meaningful return schema') as rec:
        _, fused = model.prepare_request(None, params)
    assert len(rec) == 2
    assert fused.function_tools == []

    class CustomResolveModel(DummyModel):
        def _resolve_request_tools(self, params: ModelRequestParameters) -> ModelRequestParameters:
            return super()._resolve_request_tools(params)

    custom_model = CustomResolveModel(profile=ModelProfile(supports_tool_return_schema=False))
    with pytest.warns(UserWarning, match='has `include_return_schema` enabled but no meaningful return schema') as rec2:
        _, two_step = custom_model.prepare_request(None, params)
    assert [str(w.message) for w in rec2] == [str(w.message) for w in rec]
    assert two_step.function_tools == []


def test_prepare_request_patch_instance_override_and_deferred_unresolved():
    """Class-level patch, instance override, and mid-prepare drop of tool resolution preserve return-schema handling."""

    class DummyModel(Model):
        @property
        def system(self) -> str:
            return 'test'

        @property
        def model_name(self) -> str:
            return 'dummy'

        @property
        def base_url(self) -> str | None:
            return None

        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> Any:
            raise NotImplementedError

        @classmethod
        def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
            return frozenset({ToolSearchTool})

        @property
        def tool_deferral_mode(self) -> Literal['standalone', 'with_tool_search'] | None:
            return 'with_tool_search'

    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(
                name='searchable',
                description='Find records',
                defer_loading=True,
                with_native='tool_search',
                return_schema={'type': 'string'},
                include_return_schema=False,
            ),
            ToolDefinition(
                name='plain_inject',
                description='Compute',
                return_schema={'type': 'integer'},
                include_return_schema=True,
            ),
        ],
        native_tools=[ToolSearchTool(optional=True)],
    )

    model = DummyModel(profile=ModelProfile(supports_tool_return_schema=False))

    seen_patch: list[dict[str, Any] | None] = []
    orig_resolve = Model._resolve_request_tools  # pyright: ignore[reportPrivateUsage]

    def patched_resolve(self: Model, p: ModelRequestParameters) -> ModelRequestParameters:
        seen_patch.extend(t.return_schema for t in p.function_tools)
        return orig_resolve(self, p)

    with patch.object(Model, '_resolve_request_tools', patched_resolve):
        _, patched_prepared = model.prepare_request(None, params)
    assert seen_patch == [None, None]
    assert patched_prepared.tool_visibility == {'searchable': 'deferred', 'plain_inject': 'visible'}

    seen_instance: list[dict[str, Any] | None] = []

    def instance_resolve(params: ModelRequestParameters) -> ModelRequestParameters:
        seen_instance.extend(t.return_schema for t in params.function_tools)
        return orig_resolve(model, params)

    model._resolve_request_tools = instance_resolve  # pyright: ignore[reportPrivateUsage]
    _, inst_prepared = model.prepare_request(None, params)
    assert seen_instance == [None, None]
    assert inst_prepared.tool_visibility == {'searchable': 'deferred', 'plain_inject': 'visible'}

    # If tool resolution becomes unnecessary between `_prepare_early_return_schemas` and the end of
    # `prepare_request`, the deferred `prepare_return_schemas` still runs on the unresolved path.
    class DroppingCacheModel(DummyModel):
        def _resolve_cache(
            self, model_settings: ModelSettings | None, params: ModelRequestParameters
        ) -> tuple[ModelSettings | None, ModelRequestParameters]:
            return model_settings, replace(params, native_tools=[], function_tools=[params.function_tools[1]])

    dropping_model = DroppingCacheModel(profile=ModelProfile(supports_tool_return_schema=False))
    _, dropped_prepared = dropping_model.prepare_request(None, params)
    assert dropped_prepared.tool_visibility == {'plain_inject': 'visible'}
    assert dropped_prepared.function_tools[0].return_schema is None
    assert dropped_prepared.function_tools[0].description is not None
    assert 'Return schema:' in dropped_prepared.function_tools[0].description
