"""Shared setup for Pax's stock coding agent outside the interactive terminal."""

import os
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from pathlib import Path

from anyio import CancelScope, to_thread
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai_pax.builtin_plugins.repo_context import active_global_file_paths
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config.builtins import STOCK_PLUGINS
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.resolver import CodexProviderHold, ModelResolver
from pydantic_ai_pax.plugins import SessionEndReason, SessionStart
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.runtime.session import (
    EnteredModels,
    ModelDefaults,
    SessionModels,
    StockAgent,
    global_files_authority,
    local_workspace,
)
from pydantic_ai_pax.runtime.strict_schemas import NON_STRICT_SCHEMAS
from pydantic_ai_pax.runtime.temporary_directory import temporary_directory


@asynccontextmanager
async def open_configured_stock_agent(
    *,
    workspace: str | Path,
    model: Model | str | None = None,
    capabilities: Sequence[AgentCapability[None]] = (),
    plugin_settings: Mapping[str, Mapping[str, JsonValue]] | None = None,
    setting: Callable[[str], JsonValue] | None = None,
) -> AsyncGenerator[Agent[None, str]]:
    """Open Pax's stock coding agent with an optional host-setting reader for internal callers such as `pax acp`."""
    async with open_stock_agent_plugins(
        workspace=workspace, model=model, capabilities=capabilities, plugin_settings=plugin_settings, setting=setting
    ) as (agent, _):
        yield agent


@asynccontextmanager
async def open_stock_agent_plugins(
    *,
    workspace: str | Path,
    model: Model | str | None = None,
    capabilities: Sequence[AgentCapability[None]] = (),
    plugin_settings: Mapping[str, Mapping[str, JsonValue]] | None = None,
    setting: Callable[[str], JsonValue] | None = None,
) -> AsyncGenerator[tuple[Agent[None, str], SessionPlugins[None]]]:
    """`open_configured_stock_agent`'s agent, with the plugins it loaded, for a caller that reads their settings."""
    from pydantic_ai_pax.models.model_settings import default_model_settings

    stock = {plugin.id: plugin for plugin in STOCK_PLUGINS if plugin.id in ('coder', 'repo_context', 'compaction')}
    # Task control and host user-global instruction files are opt-in outside the CLI.
    defaults: Mapping[str, Mapping[str, JsonValue]] = {
        'coder': {'task_control': False},
        'repo_context': {'global_files': False},
    }
    overrides = plugin_settings or {}
    if unknown := sorted(overrides.keys() - stock.keys()):
        raise UserError(
            f'`plugin_settings` configures only {", ".join(map(repr, stock))}, not {", ".join(map(repr, unknown))}.'
        )
    declarations = [
        plugin.model_copy(
            update={'settings': {**plugin.settings, **defaults.get(plugin.id, {}), **overrides.get(plugin.id, {})}}
        )
        for plugin in stock.values()
    ]
    # Unlike `create_stock_agent`, no guide to customizing the terminal app, whose plugins never load here.
    template = StockAgent(
        model if isinstance(model, Model) else None, deps_type=type(None), output_type=str, capabilities=[]
    )
    reason: SessionEndReason = 'error'
    # A private settings store keeps the user's saved and drop-in plugins out; plugin output goes nowhere.
    root = Path(workspace).resolve()
    async with (
        temporary_directory(prefix='pax-') as config,
        CodexProviderHold({}) as codex,
        AsyncExitStack() as entered,
    ):
        with open(os.devnull, 'w', encoding='utf-8') as sink:
            console = Console(file=sink, force_terminal=False)
            store = SettingsStore(config / 'config.db')
            models = ModelResolver(
                console=console,
                store=store,
                codex_providers=codex.providers,
                hold_codex_provider=codex.hold,
                release_codex_provider=codex.release,
            )
            model_defaults = ModelDefaults[None](lambda name: default_model_settings(model=name, saved={}))
            loader = SessionPlugins[None](
                store=store,
                console=console,
                commands=Commands(workspace=lambda: root),
                session_start=lambda: SessionStart(agent=template),
                builtin=declarations,
                setting=setting,
                workspace=lambda: root,
                resolve_model=models.resolve,
                model_settings=model_defaults.defaults,
            )
            models.plugins = loader.model_providers
            try:
                for declaration in declarations:
                    await loader.load(declaration.id, reason='startup')
                bound: list[AgentCapability[None]] = [*loader.run_capabilities(), *capabilities, NON_STRICT_SCHEMAS]
                path_authority = await to_thread.run_sync(
                    partial(global_files_authority, active_global_file_paths(loader.loaded_plugins()), working_dir=root)
                )
                # A fallback: a `pax acp --stock` session supplies its folder through a per-run capability function.
                if (local := local_workspace(bound, root, path_authority=path_authority, defer=True)) is not None:
                    bound.append(local)
                agent = template.with_plugins(
                    [
                        *bound,
                        SessionModels[None](EnteredModels(models.resolve, entered)),
                        model_defaults,
                    ],
                    model=model if isinstance(model, str) else None,
                )
                async with agent:
                    yield agent, loader
                reason = 'exit'
            finally:
                with CancelScope(shield=True):
                    await loader.close(reason)
