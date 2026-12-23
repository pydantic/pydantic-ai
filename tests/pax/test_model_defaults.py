"""Family defaults and model-settings navigation, independent of the active model."""

from pathlib import Path

import pytest
from pydantic import JsonValue
from termflow.tui import MenuItem
from termflow.tui.keys import Key
from termflow.tui.menu import MenuResult

from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.model_options import model_options
from pydantic_ai_pax.models.model_settings import model_defaults
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu
from pydantic_ai_pax.ui.menus.model_menu import (
    ModelSettingsSource,
    build_model_settings_picker,
    model_settings_command,
    model_settings_summary,
)
from tests.pax.menu_script import Script, make_context, pick


@pytest.mark.parametrize('provider', ['openai', 'openai-codex', 'openai-chat', 'azure', 'openrouter', 'custom'])
@pytest.mark.parametrize('name', ['gpt-6', 'gpt-6-astra', 'gpt-6.1', 'gpt-5.6', 'gpt-5.6-pro', 'openai/gpt-5.6:free'])
def test_defaults_apply_without_saved_preferences(tmp_path: Path, provider: str, name: str) -> None:
    context, _ = make_context(tmp_path)
    model = f'{provider}:{name}'
    assert context.model_settings(model) == {
        'cache': True,
        'thinking': True,
        'service_tier': 'default',
        'openai_reasoning_effort': 'medium',
        'openai_reasoning_context': 'all_turns',
        'openai_reasoning_mode': 'standard',
        'openai_reasoning_summary': 'detailed',
        'openai_text_verbosity': 'low',
        **({'openai_service_tier': 'ultrafast'} if model == 'openai-codex:gpt-6-astra' else {}),
    }
    assert context.store.model_settings(model) == {}


@pytest.mark.parametrize('model', ['openai:gpt-5.5', 'openai:gpt-5.60', 'gpt-60', 'gpt-5.6ish', 'test', ''])
def test_other_models_only_cache(model: str) -> None:
    assert model_defaults(model=model) == {'cache': True}


@pytest.mark.parametrize(
    'model',
    [
        'anthropic:claude-sonnet-4-6',
        'claude-code:claude-sonnet-4-6',
        'bedrock:us.anthropic.claude-sonnet-4-6',
        'openrouter:anthropic/claude-sonnet-4.6',
        'openai:gpt-5.6',
    ],
)
def test_unified_cache_default_can_be_overridden(tmp_path: Path, model: str) -> None:
    """Every model caches through the unified setting, which the user can change per model."""
    context, _ = make_context(tmp_path)
    assert (context.model_settings(model) or {}).get('cache') is True
    source = ModelSettingsSource(context.store, model)
    menu = FieldMenu(source, searchable=False)
    row = menu.row_for('cache')
    assert row is not None
    assert source.current(row) == row.default == 'true'
    assert source.apply(row, 'false').startswith('Saved')
    assert context.store.model_settings(model) == {'cache': False}
    assert (context.model_settings(model) or {}).get('cache') is False
    assert source.apply(row, '1h').startswith('Saved')
    assert (context.model_settings(model) or {}).get('cache') == '1h'
    source.reset(row)
    assert (context.model_settings(model) or {}).get('cache') is True


@pytest.mark.parametrize('provider', ['anthropic', 'gateway/anthropic', 'claude-code'])
def test_saved_anthropic_cache_settings_still_apply(tmp_path: Path, provider: str) -> None:
    """Native Anthropic cache settings are no longer defaults, but saved ones still reach the run."""
    context, _ = make_context(tmp_path)
    model = f'{provider}:claude-sonnet-4-6'
    assert context.model_settings(model) == {'cache': True, 'thinking': True}
    native: dict[str, JsonValue] = {
        'anthropic_cache': False,
        'anthropic_cache_instructions': '1h',
        'anthropic_cache_tool_definitions': '1h',
    }
    source = ModelSettingsSource(context.store, model)
    menu = FieldMenu(source, searchable=False)
    for key in native:
        row = menu.row_for(key)
        assert row is not None
        assert source.current(row) == '(not set)'
    context.store.save_model_settings(model, native)
    assert context.model_settings(model) == {'cache': True, 'thinking': True, **native}


@pytest.mark.parametrize(
    'saved',
    [{}, {'anthropic_cache': False, 'anthropic_cache_instructions': '1h'}],
    ids=['unified', 'saved-native'],
)
async def test_cache_defaults_reach_anthropic_request(
    tmp_path: Path, saved: dict[str, JsonValue], allow_model_requests: None
) -> None:
    from anthropic import omit as OMIT
    from anthropic.types.beta import BetaTextBlock, BetaUsage

    from pydantic_ai import Agent, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from tests.models.test_anthropic import MockAnthropic, completion_message, get_mock_chat_completion_kwargs

    context, _ = make_context(tmp_path)
    name = 'anthropic:claude-sonnet-4-6'
    context.store.save_model_settings(name, saved)
    client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(type='text', text='Done')], BetaUsage(input_tokens=1, output_tokens=1))
    )
    model = AnthropicModel('claude-sonnet-4-6', provider=AnthropicProvider(anthropic_client=client))
    agent = Agent(model, instructions='Static instructions')

    @agent.tool_plain
    def lookup() -> str:  # pragma: no cover
        """Look up information."""
        return 'result'

    await agent.run(
        'Continue',
        model_settings=context.model_settings(name),
        message_history=[
            ModelRequest(parts=[UserPromptPart('Start')]),
            ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='call')]),
            ModelRequest(parts=[ToolReturnPart('lookup', 'result', tool_call_id='call')]),
        ],
    )
    request = get_mock_chat_completion_kwargs(client)[0]
    if saved:
        # A saved native setting takes precedence over the unified default.
        assert request['cache_control'] is OMIT
        # Claude Sonnet 4.6 gets the framing announcement from the first request by default, opening the
        # instructions, ahead of their cache point.
        assert 'cache_control' not in request['system'][0]
        assert request['system'][-1] == {
            'type': 'text',
            'text': 'Static instructions',
            'cache_control': {'type': 'ephemeral', 'ttl': '1h'},
        }
    else:
        assert request['cache_control']['type'] == 'ephemeral'
    assert model.resolve_cache_retention(None) is None  # Library defaults remain opt-in.
    # The thinking default is adaptive, at Anthropic's own default effort.
    assert request['thinking'] == {'type': 'adaptive', 'display': 'summarized'}
    assert request['output_config'] is OMIT


def test_bare_identity_and_override_reset(tmp_path: Path) -> None:
    assert model_defaults(model='gpt-6') == model_defaults(model='custom:gpt-6')
    context, _ = make_context(tmp_path)
    model = 'openai:gpt-6-astra'
    source = ModelSettingsSource(context.store, model)
    menu = FieldMenu(source, searchable=False)
    effort = menu.row_for('openai_reasoning_effort')
    assert effort is not None
    assert source.current(effort) == effort.default == 'medium'
    assert 'Reasoning Effort' in menu.details(MenuItem('', value=effort.key))
    assert not effort.allow_custom
    assert source.apply(effort, 'high').startswith('Saved')
    assert context.store.model_settings(model) == {'openai_reasoning_effort': 'high'}
    assert context.model_settings(model) == {**model_defaults(model=model), 'openai_reasoning_effort': 'high'}
    source.reset(effort)
    assert source.current(effort) == 'medium'
    context.store.save_model_settings(model, {'thinking': False})
    assert context.model_settings(model) == {**model_defaults(model=model), 'thinking': False}


async def test_picker_edits_multiple_models_without_selecting_them(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)
    names = ['openai:gpt-6-astra', 'openai:gpt-5.6']
    for name in names:
        context.store.add_model(name=name)
    selected = context.settings.model
    script = Script(
        lists=[
            pick(names[0]),
            pick('openai_reasoning_effort'),
            MenuResult(cancelled=True),
            pick(names[1]),
            pick('openai_text_verbosity'),
            MenuResult(cancelled=True),
            MenuResult(cancelled=True),
        ],
        choices=[pick('high'), pick('medium')],
        texts=[],
    )
    result = await model_settings_command(context, [], runners=script.runners)
    assert 'Saved openai_reasoning_effort' in result and 'Saved openai_text_verbosity' in result
    assert context.store.model_settings(names[0]) == {'openai_reasoning_effort': 'high'}
    assert context.store.model_settings(names[1]) == {'openai_text_verbosity': 'medium'}
    assert context.settings.model == selected and applied == []


@pytest.mark.parametrize('result', [MenuResult(cancelled=True), MenuResult(), pick(123), pick('missing')])
async def test_picker_exit(tmp_path: Path, result: MenuResult) -> None:
    context, _ = make_context(tmp_path)
    assert (
        await model_settings_command(context, [], runners=Script(lists=[result], choices=[], texts=[]).runners)
        == 'No changes.'
    )


def test_picker_builds_without_active_model(tmp_path: Path) -> None:
    context = CommandContext(
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'empty.db'),
        apply_setting=lambda key, settings: None,
    )
    menu = build_model_settings_picker(context=context, current=None)
    assert menu.highlighted is not None and menu.highlighted.disabled
    context.store.add_model(name='openai:gpt-6')
    menu = build_model_settings_picker(context=context, current='openai:gpt-6')
    assert menu.highlighted is not None and menu.highlighted.value == 'openai:gpt-6'


def test_picker_footer_names_its_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Not a VCR test: building and rendering the picker sends no model request."""
    context, _ = make_context(tmp_path)
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.menu_key', lambda: Key.ESCAPE)
    assert build_model_settings_picker(context=context, current=None).run().cancelled
    assert '/ search - Enter configure - Esc close' in capsys.readouterr().out


@pytest.mark.parametrize('model', ['openai:gpt-6', 'openai:gpt-5.6', 'openrouter:openai/gpt-6'])
def test_reasoning_models_hide_irrelevant_controls(model: str) -> None:
    assert (
        not {'temperature', 'top_p', 'top_k', 'seed', 'timeout', 'presence_penalty', 'frequency_penalty'}
        & model_options(model=model).keys()
    )


@pytest.mark.parametrize('model', ['google:gemini-3-pro', 'google:gemini-2.5-pro'])
def test_gemini_thinking(model: str) -> None:
    assert 'thinking' in model_options(model=model)


@pytest.mark.parametrize('model', ['custom:unknown', 'google:gemini-2.0-flash'])
def test_unknown_and_nonreasoning_fallbacks(model: str) -> None:
    assert 'thinking' not in model_options(model=model)


def test_model_preview(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    assert 'Prompt Caching: true' in model_settings_summary(store=context.store, model='test')
    context.store.save_model_settings('openai:gpt-6', {'openai_reasoning_effort': 'high'})
    text = model_settings_summary(store=context.store, model='openai:gpt-6')
    assert 'Reasoning Effort: high' in text and 'Verbosity: low' in text


def test_nonreasoning_openai_hides_verbosity() -> None:
    assert 'openai_text_verbosity' not in model_options(model='openai:gpt-4o')


@pytest.mark.parametrize(
    'name', ['openai-chat:gpt-6', 'openrouter:openai/gpt-6', 'vllm:openai/gpt-6', 'azure:gpt-6', 'azure:gpt-5.6']
)
def test_chat_compatible_reasoning_defaults_can_be_overridden(tmp_path: Path, name: str) -> None:
    context, _ = make_context(tmp_path)
    source = ModelSettingsSource(context.store, name)
    menu = FieldMenu(source)
    row = menu.row_for('openai_reasoning_effort')
    assert row is not None
    assert source.current(row) == 'medium'
    assert source.apply(row, 'high').startswith('Saved')
    verbosity = menu.row_for('openai_text_verbosity')
    assert verbosity is not None
    assert source.current(verbosity) == 'low'
    assert source.apply(verbosity, 'high').startswith('Saved')
    settings = context.model_settings(name)
    assert settings == {
        **model_defaults(model=name),
        'openai_reasoning_effort': 'high',
        'openai_text_verbosity': 'high',
    }
    assert menu.row_for('service_tier') is not None
    assert menu.row_for('openai_reasoning_mode') is None
    assert menu.row_for('openai_reasoning_context') is None
    assert menu.row_for('openai_reasoning_summary') is None
    source.reset(row)
    assert source.current(row) == 'medium'


@pytest.mark.parametrize('model', ['azure:o3', 'azure:gpt-5'])
def test_azure_without_family_defaults_keeps_generic_rows(model: str) -> None:
    """Only the GPT-6 and GPT-5.6 families get Chat Completions rows on Azure, for the defaults Pax sends."""
    assert set(model_options(model=model)) == {
        'max_tokens',
        'thinking',
        'custom_params',
        'cache',
        'context_window',
        'base_url',
        'api_key',
    }


@pytest.mark.parametrize('model', ['custom:gpt-6', 'custom:o3'])
def test_unknown_provider_does_not_claim_chat_protocol_support(model: str) -> None:
    assert set(model_options(model=model)) == {'max_tokens', 'thinking', 'custom_params', 'cache', 'context_window'}


@pytest.mark.parametrize(
    ('model', 'expected'),
    [
        ('anthropic:claude-opus-5-5', {'thinking': True}),
        ('anthropic@work:claude-opus-5-5', {'thinking': True}),
        ('gateway/anthropic:claude-sonnet-5-5', {'thinking': True}),
        ('claude-code:claude-sonnet-4-6', {'thinking': True}),
        ('anthropic:claude-haiku-4-5', {}),
        ('openrouter:anthropic/claude-opus-5-5', {}),
        ('bedrock:us.anthropic.claude-opus-5-5', {}),
    ],
)
def test_claude_thinking_default_follows_adaptive_support(model: str, expected: dict[str, JsonValue]) -> None:
    """Adaptive-capable Claude models on Anthropic's own APIs default to generic thinking, under any profile.

    Not a VCR test: `model_defaults` makes no provider request.
    """
    assert model_defaults(model=model) == {'cache': True, **expected}


def test_claude_thinking_default_has_an_editable_row(tmp_path: Path) -> None:
    """The Claude thinking default shows in `/model settings`, and a saved `thinking: false` replaces it.

    Not a VCR test: the editor and settings merging make no provider request.
    """
    context, _ = make_context(tmp_path)
    model = 'anthropic:claude-opus-5-5'
    source = ModelSettingsSource(context.store, model)
    row = FieldMenu(source, searchable=False).row_for('thinking')
    assert row is not None
    assert source.current(row) == 'true'
    assert source.apply(row, 'false').startswith('Saved')
    assert context.model_settings(model) == {'cache': True, 'thinking': False}
    source.reset(row)
    assert source.current(row) == 'true'
    assert FieldMenu(ModelSettingsSource(context.store, 'anthropic:claude-haiku-4-5')).row_for('thinking') is None


def test_saved_claude_thinking_mode_kept_beside_default(tmp_path: Path) -> None:
    """A saved native mode and effort are merged beside the generic thinking default.

    Not a VCR test: settings merging makes no provider request.
    """
    context, _ = make_context(tmp_path)
    model = 'anthropic:claude-opus-5-5'
    context.store.save_model_settings(model, {'anthropic_thinking_mode': 'disabled', 'anthropic_effort': 'low'})
    assert context.model_settings(model) == {
        'cache': True,
        'thinking': True,
        'anthropic_effort': 'low',
        'anthropic_thinking': {'type': 'disabled'},
    }


_ASTRA_DEFAULTS: dict[str, JsonValue] = {
    'cache': True,
    'thinking': True,
    'service_tier': 'default',
    'openai_reasoning_context': 'all_turns',
    'openai_reasoning_mode': 'standard',
    'openai_reasoning_summary': 'detailed',
    'openai_text_verbosity': 'low',
}


@pytest.mark.parametrize(
    'model', ['openai:gpt-6.3-astra', 'openai-responses:gpt-6.3-astra', 'openai@work:gpt-6.3-astra']
)
def test_astra_defaults_to_persistent_reasoning_without_effort(tmp_path: Path, model: str) -> None:
    """The deadline replaces Pax's default effort: core refuses the two together.

    Not a VCR test: no request is made; core's persistent reasoning tests record the deadline's requests.
    """
    context, _ = make_context(tmp_path)
    assert 'openai_persistent_reasoning' in model_options(model=model)
    assert context.model_settings(model) == {**_ASTRA_DEFAULTS, 'openai_reasoning_deadline': '24h'}


@pytest.mark.parametrize(
    'model',
    [
        'openai-codex:gpt-6.3-astra',
        'openai-chat:gpt-6.3-astra',
        'openrouter:openai/gpt-6.3-astra',
        'azure:gpt-6.3-astra',
        'gateway/openai:gpt-6.3-astra',
        'openai:gpt-6.2-astra',
    ],
)
def test_persistent_reasoning_only_where_the_deadline_is_accepted(tmp_path: Path, model: str) -> None:
    """Codex answers `Unsupported tool type: clock`, Chat Completions has no deadline, and the gateway is unverified.

    Not a VCR test: no request is made.
    """
    context, _ = make_context(tmp_path)
    assert 'openai_persistent_reasoning' not in model_options(model=model)
    settings = context.model_settings(model) or {}
    assert settings.get('openai_reasoning_effort') == 'medium'
    assert 'openai_reasoning_deadline' not in settings


def test_persistent_reasoning_row_turns_off_and_back_on(tmp_path: Path) -> None:
    """Off sends no deadline and brings the effort default back.

    Not a VCR test: the editor and settings merging make no provider request.
    """
    context, _ = make_context(tmp_path)
    model = 'openai:gpt-6.3-astra'
    source = ModelSettingsSource(context.store, model)
    row = FieldMenu(source, searchable=False).row_for('openai_persistent_reasoning')
    assert row is not None
    assert row.label == 'Persistent Reasoning'
    assert source.current(row) == row.default == 'true'
    assert source.apply(row, 'false').startswith('Saved')
    reread = FieldMenu(source, searchable=False).row_for('openai_persistent_reasoning')
    assert reread is not None and (source.current(reread), reread.default) == ('false', 'true')
    assert context.model_settings(model) == {
        **_ASTRA_DEFAULTS,
        'openai_reasoning_effort': 'medium',
        'openai_reasoning_deadline': None,
    }
    source.reset(row)
    assert (context.model_settings(model) or {}).get('openai_reasoning_deadline') == '24h'


def test_saved_effort_wins_over_the_persistent_reasoning_default(tmp_path: Path) -> None:
    """A saved effort keeps persistent reasoning off, and turning both on is refused.

    Not a VCR test: the editor and settings merging make no provider request.
    """
    context, _ = make_context(tmp_path)
    model = 'openai:gpt-6.3-astra'
    source = ModelSettingsSource(context.store, model)
    menu = FieldMenu(source, searchable=False)
    effort, persistent = menu.row_for('openai_reasoning_effort'), menu.row_for('openai_persistent_reasoning')
    assert effort is not None and persistent is not None
    assert source.apply(effort, 'high').startswith('Saved')
    settings = context.model_settings(model) or {}
    assert settings.get('openai_reasoning_effort') == 'high'
    assert settings.get('openai_reasoning_deadline') is None
    assert source.current(persistent) == 'false'
    assert source.apply(persistent, 'true') == (
        "openai_persistent_reasoning: Persistent reasoning can't be combined with a reasoning effort. "
        'Turn Persistent Reasoning off, or reset the effort.'
    )
    assert context.store.model_settings(model) == {'openai_reasoning_effort': 'high'}


def test_effort_beside_a_saved_persistent_reasoning_row_names_both_ways_out(tmp_path: Path) -> None:
    """Cycling the row back to `true` saves it, so an effort is refused with a message that says how to set one.

    Not a VCR test: the editor makes no provider request.
    """
    context, _ = make_context(tmp_path)
    model = 'openai:gpt-6.3-astra'
    source = ModelSettingsSource(context.store, model)
    menu = FieldMenu(source, searchable=False)
    effort, persistent = menu.row_for('openai_reasoning_effort'), menu.row_for('openai_persistent_reasoning')
    assert effort is not None and persistent is not None
    assert source.apply(persistent, 'false').startswith('Saved')
    assert source.apply(persistent, 'true').startswith('Saved')
    assert source.apply(effort, 'high') == (
        "openai_reasoning_effort: Persistent reasoning can't be combined with a reasoning effort. "
        'Turn Persistent Reasoning off, or reset the effort.'
    )
