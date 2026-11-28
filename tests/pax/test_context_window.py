"""The per-model context window `/model settings` saves, and the default vLLM's `/v1/models` gives it."""

import io
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.models import Model, infer_model_profile
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.compaction import resolve_context_window
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import vllm
from pydantic_ai_pax.models.context_window import ContextWindowModel
from pydantic_ai_pax.models.model_settings import model_settings_from_json
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.menus.model_menu import ModelSettingsSource
from tests.pax.menu_script import make_context
from tests.pax.test_compaction import make_plugin

CLAUDE = 'anthropic:claude-sonnet-4-5'


@pytest.fixture(autouse=True)
def anthropic_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test-key')


@pytest.mark.parametrize('model', [CLAUDE, 'vllm:my/model', 'openai:gpt-6-astra', 'custom:model'])
def test_settings_row_stores_and_clears_the_window(tmp_path: Path, model: str) -> None:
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


async def test_unset_keeps_the_detected_window(tmp_path: Path) -> None:
    resolver = ModelResolver(console=Console(file=io.StringIO()), store=SettingsStore(tmp_path / 'config.db'))
    assert await resolver.resolve(CLAUDE) == CLAUDE
    assert resolve_context_window(CLAUDE) == infer_model_profile(CLAUDE).get('context_window')


@pytest.mark.parametrize('name', [CLAUDE, 'anthropic@default:claude-sonnet-4-5'])
async def test_saved_window_is_the_built_models_profile(tmp_path: Path, name: str) -> None:
    """Saved for the plain model, it also applies to its default account, as a saved `base_url` does."""
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings(CLAUDE, {'context_window': 32_000})
    model = await ModelResolver(console=Console(file=io.StringIO()), store=store).resolve(name)
    assert isinstance(model, ContextWindowModel)
    assert model.profile == {**model.wrapped.profile, 'context_window': 32_000}
    assert resolve_context_window(model) == 32_000


async def test_a_chains_window_applies_to_every_member(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='pair', models=[CLAUDE, 'test'])
    store.save_model_settings('test', {'context_window': 8_000})
    resolver = ModelResolver(console=Console(file=io.StringIO()), store=store)
    model = await resolver.resolve('chain:pair')
    assert isinstance(model, Model) and model.context_window == 8_000, 'the smallest member window'
    store.save_model_settings('chain:pair', {'context_window': 64_000})
    model = await resolver.resolve('chain:pair')
    assert isinstance(model, Model) and model.context_window == 64_000


async def test_compaction_reads_the_saved_window() -> None:
    session = Session(
        Agent(ContextWindowModel(TestModel(profile={'context_window': 1_000_000}), window=32_000)), deps=None
    )
    plugin = make_plugin(session)
    session.plugins = plugin.capabilities
    await session.prompt('hello')
    assert plugin.host.status.context_window == 32_000


@pytest.mark.parametrize('saved', [None, 32_000])
async def test_status_row_shows_the_saved_window(tmp_path: Path, saved: int | None) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    if saved is not None:
        store.save_model_settings(CLAUDE, {'context_window': saved})
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=[],
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=CLAUDE),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        load_plugins=False,
    )
    try:
        shell.show_model()
        assert shell.status.model_window == (saved or infer_model_profile(CLAUDE).get('context_window'))
    finally:
        await shell.close('exit')


async def test_discovery_keeps_the_served_context_length() -> None:
    def response(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={'data': [{'id': 'base', 'max_model_len': 131072}, {'id': 'lora'}]})

    assert await vllm.discover(
        vllm.Connection(url='http://localhost:8000', token=SecretStr('')), transport=httpx.MockTransport(response)
    ) == {'base': 131072, 'lora': None}


@pytest.mark.parametrize(
    ('served', 'saved', 'expected'),
    [(131072, None, 131072), (None, None, None), (0, None, None), (131072, 32_000, 32_000)],
)
async def test_connect_defaults_the_window_from_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, served: int | None, saved: int | None, expected: int | None
) -> None:
    context, _ = make_context(tmp_path)
    if saved is not None:
        context.store.save_model_settings('vllm:my/model', {'context_window': saved})

    async def prompt() -> vllm.Connection:
        return vllm.Connection(url='http://localhost:8000')

    async def discovery(connection: vllm.Connection) -> dict[str, int | None]:
        return {'my/model': served}

    monkeypatch.setattr(vllm, 'prompt_connection', prompt)
    monkeypatch.setattr(vllm, 'discover', discovery)

    def choose(names: list[str]) -> str:
        return names[0]

    monkeypatch.setattr(vllm, 'choose', choose)
    assert await vllm.connect(context, []) == 'Saved model. Applied.'
    assert context.store.model_settings('vllm:my/model').get('context_window') == expected
    source = ModelSettingsSource(context.store, 'vllm:my/model')
    row = next(row for row in source.rows() if row.key == 'context_window')
    source.reset(row)
    assert 'context_window' not in context.store.model_settings('vllm:my/model'), 'the user can clear it'
