"""The `/model` commands and menus, the catalog behind it, and per-model settings.

Not a VCR test: the menu and store tests in this file drive scripted runners and local storage and make no model request.
"""

import sqlite3
import sys
import threading
from collections.abc import Callable, Iterable
from contextlib import closing
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from genai_prices.data_snapshot import get_snapshot
from genai_prices.types import Provider
from pydantic import JsonValue, ValidationError
from rich.console import Console
from rich.text import Text
from termflow.tui import MenuItem
from termflow.tui.completion import CompleteEvent, Document
from termflow.tui.keys import Key
from termflow.tui.menu import Menu, MenuResult
from termflow.tui.textinput import TextInputResult

from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import Hooks
from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_pax import Session
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.credential_store import save_credentials
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import model_catalog
from pydantic_ai_pax.models.model_catalog import CatalogModel, catalog, genai_prices_models, runnable_providers
from pydantic_ai_pax.models.model_settings import ModelSettingsForm, model_settings_from_json
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.menus import model_menu
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu, Runners
from pydantic_ai_pax.ui.menus.menu_worker import without_terminal
from pydantic_ai_pax.ui.menus.model_identity import display_label
from pydantic_ai_pax.ui.menus.model_menu import (
    ModelMenu,
    ModelSettingsSource,
    build_model_settings_picker,
    open_add_model_menu,
    run_model_flow,
)
from pydantic_ai_pax.ui.menus.model_picker import (
    DeleteModel,
    DuplicateModel,
    EditDisplayLabel,
    EditModelSettings,
    ModelPickerAction,
    build_model_picker,
    model_command,
    model_completions,
)
from pydantic_ai_pax.ui.menus.set_menu import SettingsSource
from tests.pax.menu_script import QUIET, Script, make_context, pick, preview, typed

CLOSE = MenuResult(cancelled=True)


class FocusScript(Script):
    def __init__(self, lists: list[MenuResult], choices: list[MenuResult], texts: list[TextInputResult]) -> None:
        super().__init__(lists=lists, choices=choices, texts=texts)
        self.highlighted: list[object] = []

    def run_list(self, menu: Menu) -> MenuResult:
        self.highlighted.append(menu.highlighted.value if menu.highlighted is not None else None)
        return super().run_list(menu)


def test_catalog_merges_sources_and_only_lists_runnable_providers() -> None:
    providers = runnable_providers()
    assert {'openai', 'anthropic', 'google', 'openai-codex', 'github-copilot'} <= providers
    priced = genai_prices_models()
    assert priced and all(model.provider in providers for model in priced)
    assert all(':' not in model.name.partition(':')[2] for model in priced)
    priced_names = {model.name for model in priced}
    merged = catalog(include=['openai-codex:gpt-6-astra', ''])
    names = [model.name for model in merged]
    assert names == sorted(set(names))
    assert priced_names <= set(names)
    assert {
        'openai-codex:gpt-6.2-sol',
        'openai-codex:gpt-6.2-astra',
        'openai-codex:gpt-6.1-sol',
        'openai-codex:gpt-6-sol',
        'openai-codex:gpt-6-luna',
    } <= set(names)
    astra = next(model for model in merged if model.name == 'openai-codex:gpt-6-astra')
    assert astra.provider == 'openai-codex' and astra.context_window is None and astra.prices is None
    sonnet = next(model for model in merged if model.name.startswith('anthropic:claude') and model.prices)
    assert sonnet.context_window and 'MTok' in (sonnet.prices or '')


@pytest.mark.parametrize(
    ('current', 'offered'), [('openai:active', False), ('chain:fast', False), ('openai:active', True)]
)
def test_saved_chains_stay_out_of_the_provider_catalog(tmp_path: Path, current: str, offered: bool) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_chain(name='fast', models=['openai:deployment'])
    context.set_setting(['model', current])
    if offered:
        context.plugin_models = lambda: ('chain:fast',)
    assert 'chain' not in model_menu.ModelMenu(context).providers()
    assert 'chain:fast' in context.models()
    assert context.store.chains() == {'fast': ['openai:deployment']}


@pytest.mark.parametrize('profile', ['default', 'work', '*'])
def test_account_picks_do_not_add_duplicate_catalog_rows(tmp_path: Path, profile: str) -> None:
    context, _ = make_context(tmp_path)
    plain = model_menu.ModelMenu(context, provider='openai').models[0].name
    pinned = plain.replace('openai:', f'openai@{profile}:', 1)
    context.store.add_model(name=pinned)
    context.store.add_model(name='openai@work:custom-deployment')
    context.store.add_model(name='openai:plain-deployment')
    menu = model_menu.ModelMenu(context, provider='openai')
    names = {model.name for model in menu.models}
    assert plain in names
    assert pinned not in names
    assert 'openai@work:custom-deployment' not in names
    assert 'openai:plain-deployment' in names
    assert pinned in context.models()
    context.set_setting(['model', pinned])
    assert pinned in {model.name for model in model_menu.ModelMenu(context, provider='openai').models}


def test_add_model_defaults_to_a_provider_and_catalog_model(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    menu = model_menu.ModelMenu(context, provider='openai')
    highlighted = menu.build(menu.index_of(context.settings.model)).highlighted
    assert highlighted is not None
    assert highlighted.value == menu.models[0].name
    default = menu.build().highlighted
    assert default is not None
    assert default.value == menu.models[0].name
    provider = menu.build_providers().highlighted
    assert provider is not None
    assert provider.value == menu.providers()[0]
    empty_menu = model_menu.ModelMenu(context, provider='not-a-provider')
    assert empty_menu.index_of(None) == 0
    empty = empty_menu.build().highlighted
    assert empty is not None
    assert empty.label == 'Custom model...'


def test_catalog_only_suggests_supported_cloudflare_models(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = get_snapshot()
    cloudflare = next(provider for provider in snapshot.providers if provider.id == 'cloudflare')
    openai = next(provider for provider in snapshot.providers if provider.id == 'openai')
    cloudflare_ids = (
        '@cf/cloudflare/clef',
        '@cf/cloudflare/clef-flash',
        '@cf/meta/llama-4-scout-17b-16e-instruct',
        '@cf/cloudflare/clef-omni',
        '@cf/meta/llama-3.1-8b-instruct-fp8',
        '@cf/baai/bge-base-en-v1.5',
    )
    providers: list[Provider] = [
        replace(cloudflare, models=[replace(cloudflare.models[0], id=name) for name in cloudflare_ids]),
        replace(openai, models=[replace(openai.models[0], id='catalog-only')]),
    ]
    monkeypatch.setattr(
        'pydantic_ai_pax.models.model_catalog.get_snapshot', lambda: replace(snapshot, providers=providers)
    )
    decisions = {'cloudflare-decisions:@cf/cloudflare/clef', 'cloudflare-decisions:@cf/cloudflare/clef-flash'}
    supported = {'cloudflare:@cf/meta/llama-4-scout-17b-16e-instruct'}
    priced = genai_prices_models()
    assert {model.name for model in priced if model.provider == 'cloudflare'} == supported
    assert {model.name for model in priced if model.provider == 'cloudflare-decisions'} == decisions
    assert 'openai:catalog-only' in {model.name for model in priced}
    suggested = supported | {'cloudflare:@cf/openai/gpt-oss-20b'}
    assert {model.name for model in catalog() if model.provider == 'cloudflare'} == suggested
    custom = 'cloudflare:custom-model'
    assert {model.name for model in catalog(include=[custom]) if model.provider == 'cloudflare'} == suggested | {custom}


def test_settings_form_validates_and_converts() -> None:
    assert model_settings_from_json({}).to_model_settings() is None
    form = model_settings_from_json({'max_tokens': 100, 'thinking': 'high', 'parallel_tool_calls': False})
    assert form.to_model_settings() == {'max_tokens': 100, 'thinking': 'high', 'parallel_tool_calls': False}
    everything: dict[str, JsonValue] = {
        'max_tokens': 1,
        'temperature': 0.5,
        'top_p': 0.9,
        'top_k': 4,
        'seed': 2,
        'timeout': 30.0,
        'presence_penalty': 0.1,
        'frequency_penalty': -0.1,
        'parallel_tool_calls': True,
        'thinking': True,
        'service_tier': 'flex',
        'cache': '1h',
    }
    assert model_settings_from_json(everything).to_model_settings() == everything
    with pytest.raises(ValidationError):
        ModelSettingsForm(max_tokens=0)
    assert model_settings_from_json({'nope': 1}).to_model_settings() is None
    with pytest.raises(ValidationError):
        ModelSettingsForm.model_validate({'nope': 1})


def test_store_round_trips_model_settings(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    assert store.model_settings('x') == {}
    store.save_model_settings('x', {'max_tokens': 5})
    assert SettingsStore(store.path).model_settings('x') == {'max_tokens': 5}
    store.save_model_settings('x', {})
    assert store.model_settings('x') == {}


def test_model_settings_source(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    source = ModelSettingsSource(store, 'openai:gpt-5')
    menu = FieldMenu(source)
    keys = [row.key for row in menu.rows]
    assert keys[:4] == ['display_name', 'max_tokens', 'thinking', 'service_tier']
    assert not {'temperature', 'top_p', 'seed', 'timeout', 'top_k'} & set(keys)
    thinking = menu.row_for('thinking')
    assert thinking is not None and thinking.choices == ('true', 'false', 'minimal', 'low', 'medium', 'high', 'xhigh')
    tier = menu.row_for('service_tier')
    assert tier is not None and tier.choices == ('auto', 'default', 'flex', 'priority')
    max_tokens = menu.row_for('max_tokens')
    assert max_tokens is not None
    assert max_tokens.choices == () and source.title == 'Settings - openai:gpt-5'
    assert source.problem(max_tokens, '10') is None
    assert source.problem(max_tokens, '0') == 'Input should be greater than 0'
    assert source.problem(max_tokens, 'ten') is not None
    assert source.apply(max_tokens, '10') == 'Saved max_tokens for openai:gpt-5. Applies when this model is selected.'
    assert source.apply(thinking, 'high').startswith('Saved thinking')
    assert source.apply(max_tokens, '-1') == 'max_tokens: Input should be greater than 0'
    assert store.model_settings('openai:gpt-5') == {'max_tokens': 10, 'thinking': 'high'}
    assert source.current(max_tokens) == '10' and source.current(thinking) == 'high'
    assert source.reset(max_tokens) == 'Reset max_tokens for openai:gpt-5.'
    assert store.model_settings('openai:gpt-5') == {'thinking': 'high'}
    assert 'current  high' in menu.details(MenuItem('thinking', value='thinking'))


def test_provider_catalog_and_back_navigation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    menu = ModelMenu(context)
    assert menu.providers() == sorted(
        {model.name.partition(':')[0] for model in menu.models}
        | {'github-copilot', 'openrouter', 'openai-compatible', 'anthropic-compatible'}
    )
    codex = menu.for_provider('openai-codex')
    assert all(model.provider == 'openai-codex' for model in codex.models)
    assert {f'openai-codex:gpt-5.6-{suffix}' for suffix in ('luna', 'terra', 'sol')} <= {
        model.name for model in codex.models
    }
    assert menu.build_providers().highlighted == MenuItem('openai-codex', value='openai-codex')
    profiled, _ = make_context(tmp_path / 'profiled')
    profiled.settings = Settings(model='openai@work:gpt-5')
    profiled_menu = ModelMenu(profiled)
    assert profiled_menu.build_providers().highlighted == MenuItem('openai', value='openai')
    # Another account's model is listed under its provider, not as a provider of its own.
    assert 'openai@work' not in profiled_menu.providers()
    assert 'openai@work:gpt-5' in [model.name for model in profiled_menu.for_provider('openai').models]
    script = Script(
        lists=[pick('anthropic'), MenuResult(cancelled=True), pick('openai-codex'), pick('openai-codex:gpt-5.6-luna')],
        choices=[],
        texts=[],
    )
    assert run_model_flow(menu, script.runners) == ['Saved model. Applied.']
    assert context.settings.model == 'openai-codex:gpt-5.6-luna'
    assert run_model_flow(menu, Script(lists=[pick('openai-codex'), pick(0)], choices=[], texts=[]).runners) == []
    keys = iter(['home', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.menu_key', lambda: next(keys))
    selected = menu.build_providers().run().item
    assert selected is not None and selected.label == 'Custom model...'


@pytest.mark.parametrize('shortcut', [Key.TAB, 'ctrl-s'])
def test_settings_shortcut_does_not_consume_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], shortcut: str
) -> None:
    context, _ = make_context(tmp_path)
    menu = ModelMenu(context)
    keys = iter(['/', *'astra', shortcut])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.menu_key', lambda: next(keys))
    widget = menu.build()
    result = widget.run()
    output = capsys.readouterr().out
    assert widget.highlighted is not None
    assert 'gpt-6-astra' in str(widget.highlighted.value).lower()
    assert result == menu.settings_marker(widget, widget.highlighted)
    assert 'Tab settings' in output
    assert 'Ctrl+S' not in output
    with pytest.raises(StopIteration):
        next(keys)


@pytest.mark.parametrize('shortcut', [Key.TAB, 'ctrl-s'])
def test_settings_shortcut_leaves_custom_model_row_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shortcut: str
) -> None:
    context, _ = make_context(tmp_path)
    menu = ModelMenu(context)
    monkeypatch.setattr(model_menu, 'preview_width', lambda: 37)
    custom_details = menu.details(menu.items()[0])
    assert all(len(line) <= 37 for line in custom_details.splitlines())
    assert ' '.join(custom_details.split()) == (
        'Add a model not listed in the catalog. Enter its provider model ID and an optional display label, '
        'then configure its endpoint and settings.'
    )
    keys = iter(['home', shortcut, Key.ESCAPE])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.menu_key', lambda: next(keys))
    widget = menu.build()
    assert widget.run().cancelled
    assert widget.highlighted is not None and widget.highlighted.label == 'Custom model...'
    with pytest.raises(StopIteration):
        next(keys)


async def test_model_menu_rows_details_and_flow(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)
    menu = ModelMenu(context)
    assert menu.current == 'openai-codex:gpt-6-astra'
    items = menu.items()
    current = next(item for item in items if item.value == menu.current)
    assert current.label == f'{menu.current} (current)'
    assert items[0].label == 'Custom model...'
    assert all(item.label == item.value for item in items[1:] if item.value != menu.current)
    assert menu.index_of(menu.current) == items.index(current)
    assert menu.index_of('nope') == 1
    details = menu.details(current)
    assert 'provider  openai-codex' in details and 'context   unknown' in details and 'settings  none' in details
    priced = next(item for item in items if str(item.value).startswith('anthropic:claude'))
    assert 'tokens' in menu.details(priced) and 'MTok' in menu.details(priced)
    assert menu.details(MenuItem('stray', value='nope')) == ''
    assert menu.build() is not None
    marker = menu.settings_marker(object(), priced)
    assert marker is not None
    # `Tab` closes the list for the model's settings menu, then the list opens again on that model.
    script = Script(
        lists=[pick('anthropic'), marker, pick('max_tokens'), MenuResult(cancelled=True), pick(priced.value)],
        choices=[],
        texts=[typed('42')],
    )
    assert await open_add_model_menu(context, console=QUIET, runners=script.runners) == '\n'.join(
        [f'Saved max_tokens for {priced.value}. Applies when this model is selected.', 'Saved model. Applied.']
    )
    assert script.opened == ['list', 'list', 'list', 'text', 'list', 'list']
    assert context.settings.model == priced.value
    # Again from the reopened list, and backing out of it returns to the providers.
    closed = MenuResult(cancelled=True)
    script = Script(lists=[pick('anthropic'), marker, closed, marker, closed, closed, closed], choices=[], texts=[])
    assert await open_add_model_menu(context, console=QUIET, runners=script.runners) == 'No changes.'
    assert script.opened == ['list'] * 7
    assert applied == ['model']
    assert 'settings  max_tokens=42' in menu.details(priced)
    assert run_model_flow(menu, Script(lists=[MenuResult(cancelled=True)], choices=[], texts=[]).runners) == []
    assert run_model_flow(menu, Script(lists=[pick(0)], choices=[], texts=[]).runners) == []


async def test_browse_refocuses_the_just_edited_model(tmp_path: Path) -> None:
    """A second Tab-edit inside the browse loop reopens the list on the model just edited, not the stale focus."""
    context, _ = make_context(tmp_path)
    menu = ModelMenu(context, provider='anthropic')
    anthropic = [item for item in menu.items() if isinstance(item.value, str)]
    first, second = anthropic[1], anthropic[3]
    first_marker = menu.settings_marker(object(), first)
    second_marker = menu.settings_marker(object(), second)
    assert first_marker is not None and second_marker is not None
    closed = MenuResult(cancelled=True)
    script = FocusScript(
        lists=[pick('anthropic'), first_marker, closed, second_marker, closed, closed, closed],
        choices=[],
        texts=[],
    )
    assert await open_add_model_menu(context, console=QUIET, runners=script.runners) == 'No changes.'
    model_lists = [value for value in script.highlighted if isinstance(value, str) and value.startswith('anthropic:')]
    assert model_lists[1:] == [first.value, second.value]


async def test_model_menu_rebuilds_stay_off_the_event_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    menu = ModelMenu(context, provider='anthropic')
    anthropic = [item for item in menu.items() if isinstance(item.value, str)]
    first_marker = menu.settings_marker(object(), anthropic[1])
    second_marker = menu.settings_marker(object(), anthropic[3])
    assert first_marker is not None and second_marker is not None
    loop_thread = threading.get_ident()
    built_on: list[int] = []
    real_init = ModelMenu.__init__

    def recording_init(
        self: ModelMenu,
        command_context: CommandContext,
        *,
        provider: str | None = None,
        discovered: Iterable[CatalogModel] = (),
    ) -> None:
        built_on.append(threading.get_ident())
        real_init(self, command_context, provider=provider, discovered=discovered)

    monkeypatch.setattr(ModelMenu, '__init__', recording_init)
    script = FocusScript(
        lists=[pick('anthropic'), first_marker, CLOSE, second_marker, CLOSE, CLOSE, CLOSE],
        choices=[],
        texts=[],
    )
    assert await open_add_model_menu(context, console=QUIET, runners=script.runners) == 'No changes.'
    assert built_on and loop_thread not in built_on

    built_on.clear()

    async def signed_in(*, console: Console) -> bool:
        return True

    async def copilot_models() -> list[CatalogModel]:
        return [
            CatalogModel(name='github-copilot:claude-haiku-4.5', provider='github-copilot', label='claude-haiku-4.5')
        ]

    monkeypatch.setattr(model_menu.github_copilot, 'ensure_login', signed_in)
    monkeypatch.setattr(model_menu, 'github_copilot_models', copilot_models)
    copilot_script = Script(lists=[pick('github-copilot'), CLOSE, CLOSE], choices=[], texts=[])
    assert await open_add_model_menu(context, console=QUIET, runners=copilot_script.runners) == 'No changes.'
    assert built_on and loop_thread not in built_on


async def test_open_add_model_menu_and_settings_reach_the_run(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    assert await open_add_model_menu(context, console=QUIET, run=lambda menu: []) == 'No changes.'
    assert (
        await open_add_model_menu(context, console=QUIET, run=lambda menu: [menu.choose('test')])
        == 'Saved model. Applied.'
    )
    context.store.save_model_settings('test', {'max_tokens': 3, 'seed': 7})
    assert context.model_settings('test') == {'max_tokens': 3, 'seed': 7, 'cache': True}
    assert context.model_settings('other') == {'cache': True}
    seen: list[ModelSettings | None] = []
    hooks = Hooks[None]()

    @hooks.on.before_model_request
    async def capture(ctx: RunContext[None], request_context: ModelRequestContext) -> ModelRequestContext:
        seen.append(request_context.model_settings)
        return request_context

    session = Session(Agent(TestModel(custom_output_text='ok')), deps=None, plugins=[hooks])
    session.model_settings = context.model_settings('test')
    assert (await session.prompt('hi')).output == 'ok'
    assert seen == [{'max_tokens': 3, 'seed': 7, 'cache': True}]


def test_live_model_overrides_follow_saves_and_keep_the_last_valid_ones(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    live = context.live_model_overrides('test')
    assert live(None) == {}
    context.store.save_model_settings('test', {'seed': 7})
    assert live(None) == {'seed': 7}
    context.store.save_model_settings('test', {'temperature': 'hot'})
    assert live(None) == {'seed': 7}
    with pytest.raises(ValidationError):
        context.live_model_overrides('test')


def test_added_models_persist_independently_of_settings(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    original = context.settings.model
    assert original is not None
    assert context.store.models() == [original]
    ModelMenu(context).choose('test')
    context.store.add_model(name='test')
    context.store.save_model_settings('test', {'seed': 1})
    context.store.save_model_settings('test', {})
    assert SettingsStore(context.store.path).models() == sorted([original, 'test'])
    assert context.store.load().model == 'test'


async def test_saved_model_picker_and_completion(tmp_path: Path) -> None:

    context, applied = make_context(tmp_path)
    original = context.settings.model
    assert original is not None
    context.store.add_model(name='test')
    assert model_completions(context, ['']) == ['add', 'decision', 'settings', 'chains', *sorted([original, 'test'])]
    assert model_completions(context, ['settings', '']) == sorted([original, 'test'])
    assert 'openai-codex:' in model_completions(context, ['add', ''])
    assert model_completions(context, ['test', 'extra']) == []
    widget = build_model_picker(context)
    assert widget.highlighted == MenuItem(f'{original} (current)', value=original)
    script = Script(lists=[pick('test')], choices=[], texts=[])
    assert await model_command(context, [], console=QUIET, runners=script.runners) == 'Saved model. Applied.'
    assert context.settings.model == 'test' and applied == ['model']
    assert await model_command(context, [original], console=QUIET) == 'Saved model. Applied.'
    with pytest.raises(ValueError, match=r'Usage: /model \[NAME\] \| /model add \[NAME\]'):
        await model_command(context, ['test', 'extra'], console=QUIET)
    with pytest.raises(ValueError, match='Usage: /model'):
        await model_command(context, ['add', 'test', 'extra'], console=QUIET)


@pytest.mark.parametrize('args', [['unsaved:model'], ['add', 'unsaved:model']])
async def test_model_name_not_yet_saved_is_added_and_selected(tmp_path: Path, args: list[str]) -> None:
    context, applied = make_context(tmp_path)
    assert await model_command(context, args, console=QUIET) == 'Saved model. Applied.'
    assert context.settings.model == 'unsaved:model' and applied == ['model']
    reopened = SettingsStore(context.store.path)
    assert 'unsaved:model' in reopened.models() and reopened.load().model == 'unsaved:model'


async def test_model_add_subcommand_opens_add_flow(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)
    script = Script(lists=[pick('anthropic'), pick('anthropic:claude-sonnet-4-5')], choices=[], texts=[])
    assert await model_command(context, ['add'], console=QUIET, runners=script.runners) == 'Saved model. Applied.'
    assert context.settings.model == 'anthropic:claude-sonnet-4-5' and applied == ['model']


async def test_model_settings_subcommand(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)
    model = context.settings.model
    assert model is not None
    direct = Script(lists=[pick('max_tokens'), MenuResult(cancelled=True)], choices=[], texts=[typed('42')])
    assert await model_command(context, ['settings', model], console=QUIET, runners=direct.runners) == (
        f'Saved max_tokens for {model}. Applies when this model is selected.'
    )
    assert context.store.model_settings(model) == {'max_tokens': 42}
    picked = Script(lists=[MenuResult(cancelled=True)], choices=[], texts=[])
    assert await model_command(context, ['settings'], console=QUIET, runners=picked.runners) == 'No changes.'
    with pytest.raises(ValueError, match=r'Usage: /model settings \[NAME\]'):
        await model_command(context, ['settings', model, 'extra'], console=QUIET)
    assert context.settings.model == model and applied == []


@pytest.mark.parametrize('confirmation', [pick(True), pick(False), MenuResult(cancelled=True)])
async def test_model_settings_offers_to_add_model(tmp_path: Path, confirmation: MenuResult) -> None:
    context, applied = make_context(tmp_path)
    original = context.settings.model
    name = 'openai-chat@custom:example/model'
    accepted = confirmation.item is not None and confirmation.item.value is True
    script = Script(
        lists=[pick('max_tokens'), MenuResult(cancelled=True)] if accepted else [],
        choices=[confirmation],
        texts=[typed('42')] if accepted else [],
    )
    result = await model_command(context, ['settings', name], console=QUIET, runners=script.runners)
    reopened = SettingsStore(context.store.path)
    assert (name in reopened.models()) is accepted
    assert reopened.model_settings(name) == ({'max_tokens': 42} if accepted else {})
    assert result == (
        f'Saved max_tokens for {name}. Applies when this model is selected.' if accepted else 'No changes.'
    )
    assert script.opened == (['choice', 'list', 'text', 'list'] if accepted else ['choice'])
    assert context.settings.model == original and reopened.load().model == original and applied == []


async def test_model_settings_rejects_missing_sdk_before_prompting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, 'typesafe_sdk', None)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.providers.typesafe', raising=False)
    context, applied = make_context(tmp_path)
    original = context.settings.model
    name = 'typesafe:jev-latest'
    with pytest.raises(ValueError, match='not installed') as direct:
        await model_command(context, [name], console=QUIET)
    script = Script(lists=[MenuResult(cancelled=True)], choices=[pick(True)], texts=[])
    with pytest.raises(ValueError) as settings:
        await model_command(context, ['settings', name], console=QUIET, runners=script.runners)
    assert str(settings.value) == str(direct.value)
    assert script.opened == []
    assert name not in context.store.models()
    assert context.settings.model == original and context.store.load().model == original and applied == []


async def test_model_settings_rejects_unsaved_chain_before_prompting(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)
    original = context.settings.model
    script = Script(lists=[MenuResult(cancelled=True)], choices=[pick(True)], texts=[])
    with pytest.raises(ValueError, match='No chain named'):
        await model_command(context, ['settings', 'chain:missing'], console=QUIET, runners=script.runners)
    assert script.opened == []
    assert 'chain:missing' not in context.store.models() and context.store.chains() == {}
    assert context.settings.model == original and context.store.load().model == original and applied == []


@pytest.mark.parametrize('result', [MenuResult(cancelled=True), MenuResult(), pick(0)])
async def test_saved_model_picker_cancel(tmp_path: Path, result: MenuResult) -> None:

    context, applied = make_context(tmp_path)
    script = Script(lists=[result], choices=[], texts=[])
    assert await model_command(context, [], console=QUIET, runners=script.runners) == 'No changes.'
    assert applied == []


def test_empty_model_picker(tmp_path: Path) -> None:

    context = CommandContext(
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'empty.db'),
        apply_setting=lambda key, settings: None,
    )
    assert model_completions(context, []) == ['add', 'decision', 'settings', 'chains']
    widget = build_model_picker(context)
    assert widget.highlighted is not None
    assert not widget.highlighted.disabled
    assert widget.highlighted.value is ModelPickerAction.ADD


@pytest.mark.parametrize('initial_model', [None, 'test'])
async def test_select_new_model_from_picker(tmp_path: Path, initial_model: str | None) -> None:
    applied: list[str] = []
    context = CommandContext(
        settings=Settings(model=initial_model),
        store=SettingsStore(tmp_path / 'config.db'),
        apply_setting=lambda key, settings: applied.append(key),
    )
    assert context.store.models() == ([initial_model] if initial_model else [])
    script = Script(
        lists=[pick(ModelPickerAction.ADD), pick('anthropic'), pick('anthropic:claude-sonnet-4-5')],
        choices=[],
        texts=[],
    )
    assert await model_command(context, [], console=QUIET, runners=script.runners) == 'Saved model. Applied.'
    assert context.settings.model == 'anthropic:claude-sonnet-4-5'
    assert SettingsStore(context.store.path).load().model == context.settings.model
    assert context.settings.model in model_completions(context, [])
    assert applied == ['model']


async def test_cancel_adding_from_picker(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)
    original = context.settings.model
    script = Script(lists=[pick(ModelPickerAction.ADD), MenuResult(cancelled=True)], choices=[], texts=[])
    assert await model_command(context, [], console=QUIET, runners=script.runners) == 'No changes.'
    assert context.settings.model == original
    assert applied == []


@pytest.mark.parametrize('saved_default', [None, 'test', 'unused:model'])
def test_remove_model_persists_without_changing_other_preferences(tmp_path: Path, saved_default: str | None) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    if saved_default is not None:
        store.set('model', saved_default)
    store.set('display.thinking', False)
    settings: dict[str, JsonValue] = {'max_tokens': 5, 'custom_params': {'extra_body.key': 'value'}}
    for name in ['test', 'unused:model']:
        store.add_model(name=name)
        store.save_model_settings(name, settings)

    removable = saved_default != 'unused:model'
    assert store.remove_model(name='unused:model') is removable
    assert store.remove_model(name='unused:model') is removable
    reopened = SettingsStore(store.path)
    assert reopened.models() == (['test'] if removable else ['test', 'unused:model'])
    assert reopened.model_settings('unused:model') == ({} if removable else settings)
    assert reopened.model_settings('test') == settings
    expected: dict[str, JsonValue] = {'display.thinking': False}
    if saved_default is not None:
        expected['model'] = saved_default
    assert reopened.overrides() == expected
    reopened.add_model(name='unused:model')
    assert reopened.model_settings('unused:model') == ({} if removable else settings)


@pytest.mark.parametrize('delete_key', ['ctrl-d', 'delete'])
async def test_delete_model_through_picker_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], delete_key: str
) -> None:
    context, applied = make_context(tmp_path)
    original = context.settings.model
    assert original is not None
    context.store.set('model', original)
    context.store.add_model(name='unused:model')
    context.store.save_model_settings('unused:model', {'max_tokens': 5})
    pressed = iter(['/', *'unused:', delete_key, 'down', 'enter', 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))

    assert await model_command(context, [], console=QUIET) == 'Deleted unused:model.'
    assert context.settings.model == context.store.load().model == original
    assert applied == []
    assert SettingsStore(context.store.path).models() == [original]
    assert context.store.model_settings('unused:model') == {}
    assert model_completions(context, ['settings', '']) == [original]
    assert 'Deleted unused:model.' in capsys.readouterr().out


def test_model_picker_search_still_accepts_d(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='unused:model')
    pressed = iter(['/', *'used:', 'enter', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))
    result = build_model_picker(context).run()
    assert result.item is not None and result.item.value == 'unused:model'


@pytest.mark.parametrize('key', ['ctrl-d', 'delete', 'ctrl-e', 'ctrl-r', 'ctrl-y'])
def test_picker_management_keys_ignore_status_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    context, _ = make_context(tmp_path)
    pressed = iter(['end', key, 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))
    assert build_model_picker(context, message='Deleted unused:model.').run().cancelled


async def _duplicate_proxy_to_dest(context: CommandContext, *, in_use: str = 'openai@work:dest') -> str:
    context.store.add_model(
        name='openai:proxy', settings={'base_url': 'https://proxy.example/v1', 'api_key': 'WORK_KEY'}
    )
    script = Script(lists=[pick(DuplicateModel(name='openai:proxy')), CLOSE], choices=[], texts=[typed('openai:dest')])
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert f"'{in_use}' already uses this model ID" in result
    assert 'openai:dest' not in context.store.models()
    assert context.store.model_settings('openai:dest') == {}
    return result


async def test_duplicate_refuses_when_a_chain_member_uses_the_new_id(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.settings = context.settings.model_copy(update={'chains': {'team': ['openai@work:dest', 'openai:backup']}})
    await _duplicate_proxy_to_dest(context)


@pytest.mark.parametrize(
    'overrides',
    [
        {'run.decision_model': 'openai@work:dest'},
        {'sessions.naming_model': 'openai@work:dest'},
        {'models.chains': {'team': ['openai@work:dest', 'openai:backup']}},
    ],
)
async def test_duplicate_refuses_when_a_project_override_uses_the_new_id(
    tmp_path: Path, overrides: dict[str, JsonValue]
) -> None:
    context, _ = make_context(tmp_path)
    context.project = ProjectSettings(path=tmp_path / '.pax' / 'settings.json', overrides=overrides)
    await _duplicate_proxy_to_dest(context)


async def test_duplicate_refuses_when_a_project_plugin_pin_uses_the_new_id(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.project = ProjectSettings(
        path=tmp_path / '.pax' / 'settings.json',
        plugins=(
            PluginSettings(
                id='coder', factory='x:Plugin', settings={'delegate_models': {'w': {'model': 'openai@work:dest'}}}
            ),
        ),
    )
    await _duplicate_proxy_to_dest(context)


async def test_duplicate_refuses_when_another_sessions_model_uses_the_new_id(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    other = CommandContext(
        settings=context.settings.model_copy(update={'model': 'openai@work:dest'}),
        store=context.store,
        apply_setting=lambda key, settings: None,
    )
    context.model_contexts = lambda: [other]
    # The other session's model reaches the store only through its startup sync; drop that
    # entry so the reference exists only in the other session's live settings.
    assert context.store.remove_model(name='openai@work:dest')
    await _duplicate_proxy_to_dest(context)


async def test_duplicate_refuses_when_a_saved_chain_member_uses_the_new_id(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_chain(name='team', models=['openai@work:dest', 'openai:backup'])
    await _duplicate_proxy_to_dest(context)


async def test_duplicate_refuses_when_a_pooled_chain_member_uses_the_new_id(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_chain(name='team', models=['openai@*:dest', 'openai:backup'])
    await _duplicate_proxy_to_dest(context, in_use='openai@*:dest')


async def test_duplicate_refuses_when_a_saved_plugin_pin_uses_the_new_id(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_plugin(PluginSettings(id='advisor', factory='x:Plugin', settings={'model': 'openai@work:dest'}))
    await _duplicate_proxy_to_dest(context)


async def test_picker_settings_action_opens_the_editor(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:source')
    context.store.save_model_settings('openai:source', {'max_tokens': 64})
    script = Script(
        lists=[pick(EditModelSettings(name='openai:source')), pick('max_tokens'), CLOSE, CLOSE],
        choices=[],
        texts=[typed('128')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert 'Saved max_tokens for openai:source.' in result
    assert context.store.model_settings('openai:source') == {'max_tokens': 128}


async def test_duplicate_refuses_a_pooled_copy_and_keeps_the_plain_models_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a VCR test: duplicating and resolving against local storage make no model request."""
    context, _ = make_context(tmp_path)
    store = context.store
    store.add_model(name='openai:x', settings={'base_url': 'https://endpoint-a.example/v1'})
    store.add_model(name='openai:other', settings={'base_url': 'https://endpoint-b.example/v1'})
    with pytest.raises(ValueError, match='pooled'):
        store.duplicate_model(source='openai:other', name='openai@*:x', live_models=())
    store.add_model(name='openai@*:y', settings={'base_url': 'https://endpoint-b.example/v1'})
    with pytest.raises(ValueError, match='pooled'):
        store.duplicate_model(source='openai@*:y', name='openai@*:x', live_models=())
    assert 'openai@*:x' not in store.models()
    assert store.model_settings('openai@*:x') == {}
    # Every pooled account still resolves the plain model's own endpoint.
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    for account in ('work', 'side'):
        save_credentials(account=f'openai@{account}', value='{"token": "sk-test"}')
    resolver = ModelResolver(console=Console(file=StringIO()), plugins=lambda: {}, store=store)
    for account in ('work', 'side'):
        built = await resolver.resolve(f'openai@{account}:x')
        assert isinstance(built, Model)
        assert httpx.URL(built.base_url or '').host == 'endpoint-a.example'


@pytest.mark.parametrize(
    ('source_settings', 'name'),
    [
        ({'base_url': 'https://proxy.example/v1'}, 'claude-agent:sonnet'),
        ({'api_key': 'WORK_KEY'}, 'openai-codex:gpt-6'),
    ],
)
def test_duplicate_refuses_another_provider_and_saves_nothing(
    tmp_path: Path, source_settings: dict[str, JsonValue], name: str
) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:src', settings=source_settings)
    with pytest.raises(ValueError, match='provider and account'):
        context.store.duplicate_model(source='openai:src', name=name, live_models=())
    assert name not in context.store.models()
    assert context.store.model_settings(name) == {}


@pytest.mark.parametrize(
    ('source', 'name'),
    [
        ('openai:src', 'openai@work:copy'),
        ('openai:src', 'openai@default:copy'),
        ('openai@work:src', 'openai:copy'),
    ],
)
def test_duplicate_refuses_a_different_account(tmp_path: Path, source: str, name: str) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name=source, settings={'api_key': 'WORK_KEY'})
    with pytest.raises(ValueError, match='provider and account'):
        context.store.duplicate_model(source=source, name=name, live_models=())
    assert name not in context.store.models()
    assert context.store.model_settings(name) == {}


@pytest.mark.parametrize(
    ('existing', 'source', 'name'),
    [
        ('openai@*:y', 'openai@work:src', 'openai@work:y'),
        ('openai:y', 'openai@work:src', 'openai@work:y'),
        ('openai@work:b', 'openai:src', 'openai:b'),
    ],
)
def test_duplicate_refuses_an_id_in_use_on_the_provider(tmp_path: Path, existing: str, source: str, name: str) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name=existing, settings={'max_tokens': 5})
    context.store.add_model(name=source, settings={'base_url': 'https://proxy.example/v1'})
    with pytest.raises(ValueError) as excinfo:
        context.store.duplicate_model(source=source, name=name, live_models=())
    assert existing in str(excinfo.value) and 'already uses this model ID' in str(excinfo.value)
    assert name not in context.store.models()
    assert context.store.model_settings(name) == {}


async def test_duplicate_model_prompt_refuses_a_pooled_name(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:source'])
    context.store.save_model_settings('openai:source', {'max_tokens': 64})
    script = Script(
        lists=[pick(DuplicateModel(name='openai:source')), CLOSE],
        choices=[],
        texts=[typed('openai@*:copy')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert 'pooled (@*) model' in result
    assert 'openai@*:copy' not in context.store.models()
    assert context.store.model_settings('openai@*:copy') == {}


async def test_duplicate_model_prompt_refuses_another_provider_prefix(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:source'])
    context.store.save_model_settings('openai:source', {'max_tokens': 64})
    script = Script(
        lists=[pick(DuplicateModel(name='openai:source')), CLOSE],
        choices=[],
        texts=[typed('anthropic:copy')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert "'openai:' prefix" in result
    assert 'anthropic:copy' not in context.store.models()
    assert context.store.model_settings('anthropic:copy') == {}


def test_picker_preview_does_not_advertise_duplicate_on_a_pooled_row(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:deployment')
    context.store.add_model(name='openai@*:deployment')
    menu = build_model_picker(context)
    items = {item.value: item for item in menu._items}  # pyright: ignore[reportPrivateUsage]
    assert 'Ctrl+Y' not in preview(menu, items['openai@*:deployment'])
    assert 'Ctrl+Y' in preview(menu, items['openai:deployment'])


async def test_duplicate_model_copies_settings_and_opens_the_copy_editor(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    # The source is the current, delete-protected model; copying it is still allowed.
    context.set_setting(['model', 'openai:source'])
    saved: dict[str, JsonValue] = {
        'display_name': 'Source',
        'base_url': 'https://gateway.example/v1',
        'api_key': 'WORK_KEY',
        'max_tokens': 64,
        'custom_params': {'extra_body.flag': True},
        'future_field': {'value': 3},
    }
    context.store.save_model_settings('openai:source', saved)
    script = Script(
        lists=[pick(DuplicateModel(name='openai:source')), pick('max_tokens'), CLOSE, CLOSE],
        choices=[],
        texts=[typed('openai:copy'), typed('128')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert 'Duplicated openai:source as openai:copy.' in result
    assert context.store.model_settings('openai:copy') == {**saved, 'max_tokens': 128}
    assert context.store.model_settings('openai:source') == saved
    assert 'openai:copy' in context.store.models()


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('openai:taken', 'already has a saved entry or settings'),
        ('chain:team', 'not a fallback chain'),
        ('openai@Invalid:copy', 'must be 1 to 32 lowercase'),
        ('barename', 'full provider model ID'),
        ('openai:', 'full provider model ID'),
        (':copy', 'full provider model ID'),
        ('chain@work:copy', 'not a fallback chain'),
    ],
)
async def test_duplicate_model_refuses_taken_names_and_creates_nothing(
    tmp_path: Path, name: str, expected: str
) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:source'])
    context.set_setting(['models.chains', '{"team": ["openai:source", "openai:backup"]}'])
    context.store.add_model(name='openai:taken')
    context.store.save_model_settings('openai:taken', {'max_tokens': 5})
    before = context.store.models()
    script = Script(lists=[pick(DuplicateModel(name='openai:source')), CLOSE], choices=[], texts=[typed(name)])
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert expected in result
    assert context.store.models() == before
    assert context.store.model_settings('openai:taken') == {'max_tokens': 5}
    assert 'chain:team' not in context.store.models()


async def test_duplicate_model_carries_inherited_connection_settings(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_model_settings('openai:my-vllm', {'base_url': 'https://vllm.internal/v1', 'api_key': 'WORK_KEY'})
    script = Script(
        lists=[pick(DuplicateModel(name='openai@work:my-vllm')), CLOSE, CLOSE],
        choices=[],
        texts=[typed('openai@work:my-vllm-2')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert 'Duplicated openai@work:my-vllm as openai@work:my-vllm-2.' in result
    # base_url inherits from the plain row; api_key does not cross profiles.
    assert context.store.model_settings('openai@work:my-vllm-2') == {'base_url': 'https://vllm.internal/v1'}
    # The default profile is another account, so duplicating to it is refused.
    with pytest.raises(ValueError, match='provider and account'):
        context.store.duplicate_model(source='openai:my-vllm', name='openai@default:my-vllm-2', live_models=[])
    assert context.store.model_settings('openai@default:my-vllm-2') == {}


async def test_duplicate_model_refuses_when_the_new_id_is_in_use_on_another_account(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:proxy', settings={'base_url': 'https://proxy.example/v1'})
    context.store.add_model(name='openai@work:dest')
    script = Script(
        lists=[pick(DuplicateModel(name='openai:proxy')), CLOSE],
        choices=[],
        texts=[typed('openai:dest')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert "'openai@work:dest' already uses this model ID" in result
    assert 'openai:dest' not in context.store.models()
    assert context.store.model_settings('openai:dest') == {}


async def test_duplicate_model_name_taken_at_save_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:source'])
    context.store.save_model_settings('openai:source', {'max_tokens': 64})

    def taken(
        *,
        source: str,
        name: str,
        live_models: Iterable[str] = (),
    ) -> None:
        raise ValueError(f'{name!r} already has a saved entry or settings. Nothing was changed.')

    monkeypatch.setattr(context.store, 'duplicate_model', taken)
    script = Script(
        lists=[pick(DuplicateModel(name='openai:source')), CLOSE],
        choices=[],
        texts=[typed('openai:copy')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert 'already has a saved entry or settings. Nothing was changed.' in result
    assert 'openai:copy' not in context.store.models()
    assert context.store.model_settings('openai:source') == {'max_tokens': 64}


@pytest.mark.parametrize('answer', [TextInputResult(cancelled=True), typed('')])
async def test_duplicate_model_cancel_creates_nothing(tmp_path: Path, answer: TextInputResult) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:source'])
    context.store.save_model_settings('openai:source', {'max_tokens': 64})
    before = context.store.models()
    script = Script(
        lists=[pick(DuplicateModel(name='openai:source')), CLOSE],
        choices=[],
        texts=[answer],
    )
    assert await model_command(context, [], console=QUIET, runners=script.runners) == 'No changes.'
    assert context.store.models() == before
    assert context.store.model_settings('openai:source') == {'max_tokens': 64}


def test_picker_duplicate_key_only_acts_on_ordinary_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:deployment'])
    context.store.save_chain(name='best', models=['openai:deployment'])
    context.store.add_model(name='openai@*:deployment')
    for focus in (
        'openai:deployment',
        'openai@*:deployment',
        'chain:best',
        ModelPickerAction.ADD,
        ModelPickerAction.NEW_CHAIN,
    ):
        pressed = iter(['ctrl-y', 'escape'])
        monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))
        result = build_model_picker(context, focus=focus).run()
        if focus == 'openai:deployment':
            assert result.item is not None and result.item.value == DuplicateModel(name='openai:deployment')
        else:
            assert result.cancelled


async def test_ordinary_picker_actions_return_to_the_updated_model(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    context.store.add_model(name='openai:other')
    script = FocusScript(
        lists=[pick(EditDisplayLabel(name='openai:other')), CLOSE],
        choices=[],
        texts=[typed('Work')],
    )
    assert 'Saved' in await model_command(context, [], console=QUIET, runners=script.runners)
    assert context.settings.model == 'openai:old'
    assert display_label(context.store, 'openai:other').startswith('Work')
    # The reopened picker starts on the edited model, not the current one.
    assert script.highlighted[-1] == 'openai:other'


async def test_label_cancel_keeps_the_entry(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    script = Script(
        lists=[pick(EditDisplayLabel(name='openai:old')), CLOSE],
        choices=[],
        texts=[TextInputResult(cancelled=True)],
    )
    assert await model_command(context, [], console=QUIET, runners=script.runners) == 'No changes.'
    assert context.store.model_settings('openai:old') == {}
    assert 'openai:old' in SettingsStore(context.store.path).models()


def test_duplicate_model_store_refuses_a_taken_name_and_copies_settingless_models(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    store = context.store
    store.add_model(name='openai:src', settings={'base_url': 'https://example.com/v1'})
    store.add_model(name='openai:taken')
    with pytest.raises(ValueError, match='already has a saved entry or settings'):
        store.duplicate_model(source='openai:src', name='openai:taken', live_models=[])
    store.duplicate_model(source='openai:taken', name='openai:copy', live_models=[])
    assert 'openai:copy' in store.models()
    assert store.model_settings('openai:copy') == {}


@pytest.mark.parametrize('shortcut', ['ctrl-e', 'ctrl-r'])
def test_picker_keys_on_an_ordinary_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shortcut: str) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:deployment'])
    pressed = iter([shortcut])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))
    result = build_model_picker(context).run()
    assert result.item is not None
    expected = (
        EditDisplayLabel(name='openai:deployment')
        if shortcut == 'ctrl-r'
        else EditModelSettings(name='openai:deployment')
    )
    assert result.item.value == expected


def test_duplicate_skips_unreadable_saved_chains_and_unparseable_live_models(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.add_model(name='openai:src', settings={'base_url': 'https://example.com/v1'})
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute("INSERT INTO model_chains VALUES ('broken', 'not json')")
    store.duplicate_model(source='openai:src', name='openai:copy', live_models=['openai@Invalid:copy'])
    assert 'openai:copy' in store.models()


@pytest.mark.parametrize('confirmation', [MenuResult(cancelled=True), MenuResult(), pick(False)])
async def test_cancel_deleting_model(tmp_path: Path, confirmation: MenuResult) -> None:
    context, applied = make_context(tmp_path)
    context.store.add_model(name='unused:model')
    context.store.save_model_settings('unused:model', {'max_tokens': 5})
    script = Script(
        lists=[pick(DeleteModel(name='unused:model')), MenuResult(cancelled=True)], choices=[confirmation], texts=[]
    )
    assert await model_command(context, [], console=QUIET, runners=script.runners) == 'No changes.'
    assert 'unused:model' in context.store.models()
    assert context.store.model_settings('unused:model') == {'max_tokens': 5}
    assert applied == []
    assert script.opened == ['list', 'choice', 'list']


async def test_cannot_delete_current_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    context, applied = make_context(tmp_path)
    original = context.settings.model
    assert original is not None
    context.store.save_model_settings(original, {'max_tokens': 5})
    pressed = iter(['ctrl-d', 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))
    assert await model_command(context, [], console=QUIET) == 'No changes.'
    assert context.store.models() == [original]
    assert context.store.model_settings(original) == {'max_tokens': 5}
    assert context.settings.model == original and applied == []
    assert 'Select another model' in capsys.readouterr().out


async def test_saved_default_changed_during_delete_confirmation(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)
    context.store.add_model(name='unused:model')
    context.store.save_model_settings('unused:model', {'max_tokens': 5})
    script = Script(lists=[pick(DeleteModel(name='unused:model')), MenuResult(cancelled=True)], choices=[], texts=[])

    def confirm_after_default_changes(menu: Menu) -> MenuResult:
        SettingsStore(context.store.path).set('model', 'unused:model')
        return pick(True)

    runners = Runners(run_list=script.run_list, run_choice=confirm_after_default_changes, run_text=script.run_text)
    assert await model_command(context, [], console=QUIET, runners=runners) == 'No changes.'
    assert 'unused:model' in context.store.models()
    assert context.store.model_settings('unused:model') == {'max_tokens': 5}
    assert context.store.load().model == 'unused:model' and applied == []


@pytest.mark.parametrize('current', [None, 'test'])
async def test_cannot_delete_saved_default_model(
    tmp_path: Path, current: str | None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', 'saved:default')
    store.save_model_settings('saved:default', {'max_tokens': 5})
    # The saved default's reason wins over the naming model's on the same model.
    store.set('sessions.naming_model', 'saved:default')
    store.add_model(name='system-one:nimble')
    store.set('run.decision_model', 'system-one:nimble')
    context = CommandContext(
        settings=Settings(model=current),
        store=store,
        apply_setting=lambda key, settings: None,
    )
    pressed = iter(['home', 'ctrl-d', 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))
    assert await model_command(context, [], console=QUIET) == 'No changes.'
    output = capsys.readouterr().out
    assert 'saved:default (saved default)' in output
    assert 'system-one:nimble (in use)' in output
    assert 'sessions.naming_model uses this model' not in output
    assert 'This is your saved default model.' in output
    assert '/set model' in output
    assert 'Delete saved:default?' not in output
    assert 'saved:default' in store.models()
    assert store.model_settings('saved:default') == {'max_tokens': 5}
    assert store.load().model == 'saved:default'
    assert context.settings.model == current


@pytest.mark.parametrize('keys', [['enter'], ['escape'], ['ctrl-c']])
async def test_delete_confirmation_keeps_model_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keys: list[str]
) -> None:
    context, applied = make_context(tmp_path)
    context.store.add_model(name='unused:model')
    pressed = iter(['/', *'unused:', 'ctrl-d', *keys, 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))
    assert await model_command(context, [], console=QUIET) == 'No changes.'
    assert 'unused:model' in context.store.models() and applied == []


@pytest.mark.parametrize('ending', [MenuResult(cancelled=True), MenuResult(), pick(0), pick('test')])
async def test_delete_then_leave_or_select_model(tmp_path: Path, ending: MenuResult) -> None:
    context, applied = make_context(tmp_path)
    context.store.add_model(name='unused:model')
    context.store.add_model(name='test')
    script = Script(lists=[pick(DeleteModel(name='unused:model')), ending], choices=[pick(True)], texts=[])
    selected = ending.item is not None and ending.item.value == 'test'
    expected = 'Deleted unused:model.' + ('\nSaved model. Applied.' if selected else '')
    assert await model_command(context, [], console=QUIET, runners=script.runners) == expected
    assert 'unused:model' not in context.store.models()
    assert applied == (['model'] if selected else [])


async def test_delete_last_model_then_add_from_picker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, applied = make_context(tmp_path)
    context.settings = Settings(model=None)
    for name in context.store.models():
        context.store.remove_model(name=name)
    context.store.add_model(name='unused:model')
    pressed = iter(['ctrl-d', 'down', 'enter', 'ctrl-d', 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))
    assert await model_command(context, [], console=QUIET) == 'Deleted unused:model.'
    assert context.store.models() == [] and applied == []
    assert build_model_picker(context).highlighted == MenuItem('Add a model...', value=ModelPickerAction.ADD)
    script = Script(lists=[pick(ModelPickerAction.ADD), pick('test'), pick('test')], choices=[], texts=[])
    assert await model_command(context, [], console=QUIET, runners=script.runners) == 'Saved model. Applied.'
    assert context.store.models() == ['test'] and applied == ['model']


async def test_select_model_whose_provider_extra_is_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('typesafe_sdk', reason='needs the `typesafe` extra')
    monkeypatch.setenv('TYPESAFE_API_KEY', 'test-key')
    context, applied = make_context(tmp_path)
    context.store.add_model(name='typesafe:jev-latest')
    assert await model_command(context, ['typesafe:jev-latest'], console=QUIET) == 'Saved model. Applied.'
    assert applied == ['model']
    assert infer_model('typesafe:jev-latest').system == 'typesafe'


@pytest.mark.parametrize(
    ('model', 'sdk', 'expected'),
    [
        pytest.param(
            'typesafe:jev-latest',
            'typesafe_sdk',
            [
                'Cannot use typesafe:jev-latest: the `typesafe` extra is not installed in the Python Pax runs on',
                "uv tool install 'pydantic-ai-pax[typesafe]'",
                'pip install "pydantic-ai-slim[typesafe]"',
                'uv run --package pydantic-ai-pax --extra typesafe pax',
            ],
            id='clai2-extra',
        ),
        pytest.param(
            'gateway/groq:llama-3.3-70b-versatile',
            'groq',
            [
                'Cannot use gateway/groq:llama-3.3-70b-versatile: the `groq` extra is not installed',
                "uv tool install 'pydantic-ai-pax[groq]'",
                'uv run --package pydantic-ai-pax --extra groq pax',
            ],
            id='extra-named-by-core',
        ),
    ],
)
async def test_select_model_whose_provider_sdk_is_missing_fails_before_saving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, sdk: str, expected: list[str]
) -> None:
    monkeypatch.setitem(sys.modules, sdk, None)
    provider_module = model.partition(':')[0].rpartition('/')[2]
    monkeypatch.delitem(sys.modules, f'pydantic_ai.providers.{provider_module}', raising=False)
    context, applied = make_context(tmp_path)
    original = context.settings.model
    context.store.add_model(name=model)
    with pytest.raises(ValueError) as exc_info:
        await model_command(context, [model], console=QUIET)
    message = str(exc_info.value)
    assert all(part in message for part in expected), message
    assert sys.executable in message
    assert context.settings.model == original and context.store.load().model == original and applied == []
    model_row = FieldMenu(SettingsSource(context)).rows[0]
    assert model_row.key == 'model'
    assert SettingsSource(context).problem(model_row, model) == message
    assert SettingsSource(context).apply(model_row, model) == f'model: {message}'


def test_missing_sdk_hint_keeps_installed_extras(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The install command names the extras the `uv tool` install has, so following it does not remove them."""
    monkeypatch.setitem(sys.modules, 'groq', None)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.providers.groq', raising=False)
    environment = tmp_path / 'pydantic-ai-pax'
    environment.mkdir()
    (environment / 'uv-receipt.toml').write_text(
        '[tool]\nrequirements = [{ name = "pydantic-ai-pax", extras = ["e2b", "mistral"] }]\n', encoding='utf-8'
    )
    monkeypatch.setattr(sys, 'prefix', str(environment))
    with pytest.raises(ValueError) as exc_info:
        model_catalog.check_installed('groq:llama-3.3-70b-versatile')
    assert "Install Pax with it: `uv tool install 'pydantic-ai-pax[e2b,groq,mistral]'`" in str(exc_info.value)


@pytest.mark.parametrize(
    'error',
    ['Please install the SDK for groq.', 'Please install `groq` to use it: `pip install "pydantic-ai-slim[cli]"`.'],
    ids=['no-extra-named', 'extra-pax-does-not-offer'],
)
def test_missing_sdk_without_a_pax_extra_reports_core_error(monkeypatch: pytest.MonkeyPatch, error: str) -> None:
    """Without a Pax extra to name, Pax passes core's error on instead of suggesting a `pydantic-ai-pax[...]` install.

    A unit test, not a VCR test: an installed SDK is what makes a recorded request possible, so the missing-SDK
    error, and an extra Pax does not offer such as `cli`, can only be produced by raising it here.
    """

    def missing(provider: str) -> type:
        raise ImportError(error)

    monkeypatch.setattr(model_catalog, 'infer_provider_class', missing)
    with pytest.raises(ValueError) as exc_info:
        model_catalog.check_installed('groq:llama')
    assert str(exc_info.value) == f'Cannot use groq:llama with the Python Pax runs on ({sys.executable}): {error}'


def test_cloudflare_chat_checks_optional_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cloudflare keeps native decision imports independent from the optional chat SDK, which chat still needs.

    A unit test, not a VCR test: `check_installed` makes no request, and a missing SDK can only be produced by
    raising its import error here.
    """

    def missing_sdk(module: str):
        assert module == 'pydantic_ai.models.cloudflare'
        raise ImportError('Please install the OpenAI SDK')

    monkeypatch.setattr('pydantic_ai_pax.models.model_catalog.import_module', missing_sdk)
    with pytest.raises(ValueError, match='OpenAI SDK'):
        model_catalog.check_installed('cloudflare:@cf/meta/llama-4-scout-17b-16e-instruct')


def test_cloudflare_clef_does_not_require_chat_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cloudflare keeps native decision imports independent from the optional chat SDK: Clef imports no chat module.

    A unit test, not a VCR test: `check_installed` makes no request.
    """
    no_chat_import = Mock()
    monkeypatch.setattr('pydantic_ai_pax.models.model_catalog.import_module', no_chat_import)
    model_catalog.check_installed('cloudflare-decisions:@cf/cloudflare/clef-flash')
    no_chat_import.assert_not_called()


async def test_shell_registers_model_subcommands_and_deprecated_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model='test'),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    commands = shell.commands

    def completions(text: str) -> list[str]:
        return [c.text for c in commands.get_completions(Document(text), CompleteEvent())]

    help_text = await commands.execute_async('/help')
    assert '/add_model: Deprecated: use /model add' in help_text
    assert '/model_settings: Deprecated: use /model settings' in help_text
    assert '/chain: Alias of /model chains' in help_text
    assert completions('/model ') == ['add', 'decision', 'settings', 'chains', 'test']
    assert completions('/model settings ') == completions('/model_settings ') == ['test']
    assert 'openai-codex:' in completions('/model add ') and completions('/model add ') == completions('/add_model ')
    mid_turn = ('/model', '/model add', '/model settings', '/model chains', '/add_model', '/model_settings', '/chain')
    assert all(commands.runs_during_turn(text) for text in mid_turn)
    assert not commands.runs_during_turn('/model add test')
    assert await commands.execute_async('/model unsaved:one') == 'Saved model. Applied.'
    assert await commands.execute_async('/add_model unsaved:two') == 'Saved model. Applied.'
    assert store.models() == ['test', 'unsaved:one', 'unsaved:two'] and store.load().model == 'unsaved:two'
    with without_terminal('/model_settings unsaved:three'):
        with pytest.raises(ValueError, match='opens a terminal menu or prompt'):
            await commands.execute_async('/model_settings unsaved:three')
    assert 'unsaved:three' not in store.models()
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.field_menu.menu_key', lambda: 'escape')
    assert await commands.execute_async('/model_settings test') == 'No changes.'


@pytest.mark.parametrize(
    'model', ['anthropic:claude-sonnet-4-5', 'vllm:my/model', 'openai:gpt-6-astra', 'custom:model']
)
def test_context_window_row_stores_and_clears(tmp_path: Path, model: str) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    source = ModelSettingsSource(store, model)
    row = next(row for row in source.rows() if row.key == 'context_window')
    assert source.current(row) == '(not set)'
    assert source.problem(row, '0') is not None
    assert source.apply(row, '32768') == f'Saved context_window for {model}. Applies when this model is selected.'
    assert store.model_settings(model)['context_window'] == 32768
    assert source.current(row) == '32768'
    assert model_settings_from_json(store.model_settings(model)).to_model_settings() is None, 'not a request setting'
    source.reset(row)
    assert 'context_window' not in store.model_settings(model)


def test_a_chain_has_no_context_window_or_display_label(tmp_path: Path) -> None:
    """Each model in a chain keeps its own context window and display label."""
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='pair', models=['anthropic:claude-sonnet-4-5', 'openai:gpt-5'])
    source = ModelSettingsSource(store, 'chain:pair', settings_as='anthropic:claude-sonnet-4-5')
    assert {'context_window', 'display_name'}.isdisjoint(row.key for row in source.rows())


def test_model_details_show_the_saved_context_window(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    menu = ModelMenu(context)
    priced = next(item for item in menu.items() if str(item.value).startswith('anthropic:claude'))
    context.store.save_model_settings(str(priced.value), {'context_window': 32768})
    assert 'context   32,768 tokens' in menu.details(priced)


def test_settings_picker_previews_saved_models_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    context, _ = make_context(tmp_path)
    for name in context.store.models():
        context.store.remove_model(name=name)
    summary = Mock(return_value='Previewed settings')
    monkeypatch.setattr(model_menu, 'model_settings_summary', summary)
    monkeypatch.setattr(model_menu, 'menu_key', lambda: Key.ESCAPE)
    assert build_model_settings_picker(context=context, current=None).run().cancelled
    assert 'No models added.' in capsys.readouterr().out
    summary.assert_not_called()

    context.store.add_model(name='openai:gpt-5')
    assert build_model_settings_picker(context=context, current='openai:gpt-5').run().cancelled
    assert 'Previewed settings' in capsys.readouterr().out
    summary.assert_called_with(
        store=context.store, model='openai:gpt-5', settings_as=context.settings_model('openai:gpt-5')
    )


def test_a_provider_without_models_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Not a VCR test: this local menu flow makes no model request."""
    context, _ = make_context(tmp_path)
    keys = iter([Key.TAB, 'ctrl-s', Key.ESCAPE])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.menu_key', lambda: next(keys))
    assert ModelMenu(context).for_provider('openrouter').build().run().cancelled
    assert 'No models for this provider.' in capsys.readouterr().out


def _picked(result: MenuResult) -> object:
    return None if result.cancelled or result.item is None else result.item.value


def _provider(context: CommandContext) -> object:
    return _picked(ModelMenu(context).build_providers().run())


def _model_to_configure(context: CommandContext) -> object:
    return _picked(build_model_settings_picker(context=context, current=None).run())


def _picker_model(context: CommandContext) -> object:
    return _picked(build_model_picker(context).run())


@pytest.mark.parametrize(
    ('module', 'choose', 'query', 'expected'),
    [
        ('model_menu', _provider, 'anthropic', 'anthropic'),
        ('model_menu', _model_to_configure, 'gpt-5', 'openai:gpt-5'),
        ('model_picker', _picker_model, 'gpt-5', 'openai:gpt-5'),
    ],
)
def test_model_menus_search_after_slash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    module: str,
    choose: Callable[[CommandContext], object],
    query: str,
    expected: str,
) -> None:
    """Plain letters do not filter and `/` starts the search; in the picker, which has hotkeys, the first Enter keeps the matches.

    Not a VCR test: these menus are driven with scripted keys and make no model request.
    """
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:gpt-5')
    enters = ['enter', 'enter'] if module == 'model_picker' else ['enter']
    pressed = iter([*'zz', '/', *query, *enters])
    monkeypatch.setattr(f'pydantic_ai_pax.ui.menus.{module}.menu_key', lambda: next(pressed))
    assert choose(context) == expected
    with pytest.raises(StopIteration):
        next(pressed)
    shown = capsys.readouterr().out
    assert '/ search - Enter' in shown and 'type to filter -' not in shown


@pytest.mark.parametrize('columns', [80, 120])
def test_model_picker_preview_wraps_to_its_pane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], columns: int
) -> None:
    """Termflow cuts preview lines at the pane, so the preview wraps to the pane's width, long names included.

    Not a VCR test: rendering the picker makes no model request.
    """
    context, _ = make_context(tmp_path)
    name = 'openrouter:anthropic/claude-sonnet-with-a-name-longer-than-the-pane'
    context.store.add_model(name=name)
    monkeypatch.setenv('COLUMNS', str(columns))
    monkeypatch.setenv('LINES', '60')
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: Key.ESCAPE)
    assert build_model_picker(context, focus=name).run().cancelled
    frame = Text.from_ansi(capsys.readouterr().out.replace('\r\n', '\n')).plain.splitlines()
    pane = [line.partition(' \u2502 ')[2] for line in frame if ' \u2502 ' in line]
    assert name in ''.join(pane)
    assert ' '.join(' '.join(pane).split()).endswith('removes this model and its settings after confirmation.')
    assert 'Enter selects this model for the next prompt.' in ' '.join(' '.join(pane).split())
    if columns == 120:
        assert any('Ctrl+D or Delete removes this model and its' in line for line in pane)
