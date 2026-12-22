"""Models the `/model add` menu can offer, with what is known about each.

genai-prices is the first source. Add another (models.dev, a provider API) as one more
function returning `CatalogModel`s and merge it in `catalog()`.
"""

import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import metadata

from genai_prices.data_snapshot import get_snapshot

from pydantic_ai.models import known_model_names
from pydantic_ai.providers import infer_provider_class
from pydantic_ai_pax.cli.install import install_hint
from pydantic_ai_pax.models import claude_code, github_copilot, hosted
from pydantic_ai_pax.models.profiles import provider_of

CODEX_MODELS = tuple(
    f'openai-codex:{model}'
    for model in (
        'gpt-6.2-sol',
        'gpt-6.2-astra',
        'gpt-6.1-sol',
        'gpt-6-astra',
        'gpt-6-sol',
        'gpt-6-luna',
        'gpt-5.6-luna',
        'gpt-5.6-terra',
        'gpt-5.6-sol',
    )
)
CLAUDE_AGENT_MODELS = tuple(
    f'claude-agent:{model}'
    for model in (
        'claude-fable-5-2',
        'claude-haiku-4-5',
        'claude-haiku-5-5',
        'claude-opus-4-8',
        'claude-opus-5-5',
        'claude-sonnet-4-6',
        'claude-sonnet-5-5',
    )
)
"""Claude models Claude Code can run, offered in the catalog and setting completions."""

EXTRA_PROVIDERS = frozenset({'claude-agent', 'github-copilot', 'openai-codex', *hosted.ENDPOINTS})
"""Provider prefixes Pax or core can run that core does not list in `known_model_names()`."""

_SLIM_EXTRA = re.compile(r'pydantic-ai-slim\[([\w-]+)\]')
"""The extra core's missing-SDK `ImportError` names."""


@dataclass(frozen=True, kw_only=True)
class CatalogModel:
    """One model as the menu shows it."""

    name: str
    provider: str
    label: str
    context_window: int | None = None
    prices: str | None = None


def runnable_providers() -> frozenset[str]:
    """Provider prefixes Pax can run: core's, plus the ones only its resolver accepts."""
    return frozenset(name.partition(':')[0] for name in known_model_names()) | EXTRA_PROVIDERS


def check_installed(name: str) -> None:
    """Raise `ValueError` with install commands if the SDK for `name`'s provider is missing here.

    Core imports provider SDKs lazily, so without this a missing extra only surfaces on the next turn.
    """
    provider = provider_of(name)
    if provider == 'claude-agent':
        claude_code.add_sdk_path()
        try:
            import_module('claude_agent_sdk')
            import_module('pydantic_ai.providers.claude_agent')
        except ImportError as exc:
            where = f'the Python Pax runs on ({sys.executable})'
            raise ValueError(
                f'Cannot use {name}: the Claude Agent SDK is not installed in {where}. '
                'Run /login claude-agent to install it there, '
                'or `pip install "pydantic-ai-slim[claude-agent]"`.'
            ) from exc
        return
    try:
        infer_provider_class('openai-chat' if provider in hosted.ENDPOINTS else provider)
        if provider == 'cloudflare':
            # Core imports the chat model's OpenAI SDK only when it builds the model; `cloudflare-decisions:` needs none.
            import_module('pydantic_ai.models.cloudflare')
    except ValueError:
        return  # Not a core provider, like Pax's own `openai-compatible:`; the turn resolves or reports it.
    except ImportError as exc:
        where = f'the Python Pax runs on ({sys.executable})'
        # Core's error names the `pydantic-ai-slim` extra, which differs from the prefix for `gateway/groq` and the like.
        named = _SLIM_EXTRA.search(str(exc))
        if named is None or named[1] not in (metadata('pydantic-ai-pax').get_all('Provides-Extra') or ()):
            raise ValueError(f'Cannot use {name} with {where}: {exc}') from exc
        extra = named[1]
        raise ValueError(
            f'Cannot use {name}: the `{extra}` extra is not installed in {where}. '
            f'Install Pax with it: `{install_hint(extra)}`, '
            f'or install it there with `pip install "pydantic-ai-slim[{extra}]"`, '
            f'or from a pydantic-ai checkout run `uv run --package pydantic-ai-pax --extra {extra} pax`.'
        ) from exc


def genai_prices_models() -> list[CatalogModel]:
    """Current (not deprecated) models from genai-prices, for providers core can run."""
    providers = runnable_providers()
    known_names = frozenset(known_model_names())
    found: list[CatalogModel] = []
    for provider in get_snapshot().providers:
        if provider.id not in providers:
            continue
        for model in provider.models:
            if model.deprecated or ':' in model.id:
                continue
            if (name := _catalog_name(provider.id, model.id, known_names)) is None:
                continue
            found.append(
                CatalogModel(
                    name=name,
                    provider=provider_of(name),
                    label=model.name or model.id,
                    context_window=model.context_window,
                    prices=str(model.prices),
                )
            )
    return found


def _catalog_name(provider_id: str, model_id: str, known_names: frozenset[str]) -> str | None:
    """The name to offer a genai-prices row under, or `None` to leave it out.

    Cloudflare's pricing rows do not identify tasks, so only verified Agent model IDs are offered, Clef under its own
    `cloudflare-decisions:` prefix.
    """
    name = f'{provider_id}:{model_id}'
    if provider_id != 'cloudflare':
        return name
    return next((ref for ref in (f'cloudflare-decisions:{model_id}', name) if ref in known_names), None)


async def github_copilot_models() -> list[CatalogModel]:
    """Discover the signed-in account's visible, Chat Completions-compatible models."""
    return [
        CatalogModel(name=f'github-copilot:{name}', provider='github-copilot', label=name)
        for name in await github_copilot.discover()
    ]


def catalog(*, include: Iterable[str] = (), discovered: Iterable[CatalogModel] = ()) -> list[CatalogModel]:
    """Merge sources; authenticated discovery replaces static entries for the providers it contains."""
    models = {model.name: model for model in genai_prices_models()}
    for name in (
        *known_model_names(),
        *CODEX_MODELS,
        *CLAUDE_AGENT_MODELS,
        *hosted.MODELS,
        *include,
    ):
        if name and name not in models:
            models[name] = CatalogModel(name=name, provider=provider_of(name), label=name.partition(':')[2])
    discovered = tuple(discovered)
    providers = {model.provider for model in discovered}
    models = {name: model for name, model in models.items() if model.provider not in providers}
    models.update((model.name, model) for model in discovered)
    return [models[name] for name in sorted(models)]
