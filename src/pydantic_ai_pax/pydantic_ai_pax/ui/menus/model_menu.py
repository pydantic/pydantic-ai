"""The `/model add` menu: pick the model for the next prompt, or edit one model's settings."""

import os
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import Literal, get_args, get_origin

from anyio import to_thread
from pydantic import JsonValue, TypeAdapter, ValidationError
from rich.console import Console
from termflow.tui import MenuBuilder, MenuItem
from termflow.tui.keys import Key
from termflow.tui.menu import Menu, MenuResult

from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.api_keys import load_keys
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import COMPATIBLE, CONNECTIONS, compatible, github_copilot, openrouter
from pydantic_ai_pax.models.chains import chain_name
from pydantic_ai_pax.models.context_window import saved_context_window
from pydantic_ai_pax.models.key_profiles import key_variables
from pydantic_ai_pax.models.model_catalog import CatalogModel, catalog, github_copilot_models
from pydantic_ai_pax.models.model_options import model_options, validate_model_options
from pydantic_ai_pax.models.model_settings import (
    ModelSettingsForm,
    chosen_codex_speed,
    model_defaults,
    with_codex_speed,
)
from pydantic_ai_pax.models.profiles import ALL, DEFAULT, base_model, parse_model, provider_of
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, Option, SettingsMenu
from pydantic_ai_pax.ui.menus.custom_params import edit_custom_params
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs, run_settings_menu
from pydantic_ai_pax.ui.menus.field_menu import TERMINAL, Runners, first_error, shown
from pydantic_ai_pax.ui.menus.key_menu import ADD, create_key, key_action
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, run_worker
from pydantic_ai_pax.ui.menus.model_identity import display_label_problem, model_id_problem, model_label
from pydantic_ai_pax.ui.menus.slash_search import slash_search
from pydantic_ai_pax.ui.rendering.rendering import markdown_style

_HINT = 'Enter add and use model - Tab settings - Esc close'
_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
_CONNECTS = ('github-copilot', 'openrouter', *COMPATIBLE)
"""Providers `/model add` connects to first: a sign-in, or an address to discover models at."""


class _AddModel(Enum):
    CUSTOM = 'custom'


@dataclass(frozen=True)
class _EditSettings:
    """What the `Tab` key hands back to the loop instead of a model name."""

    model: str


class ModelSettingsSource:
    """One model's overrides, from `ModelSettingsForm`, saved in the store."""

    def __init__(
        self,
        store: SettingsStore,
        model: str,
        *,
        settings_as: str | None = None,
        offer_keys: bool = False,
        rename_model: Callable[[str, str], str] | None = None,
        validate_model: Callable[[str], object] = lambda model: None,
    ) -> None:
        """Edits are saved under `model`, offering and validating the controls of `settings_as` (default `model`).

        `offer_keys` lists the saved `/keys` names as the API key's choices, reading the keyring each time.
        """
        self._store = store
        self.model = model
        self._settings_as = settings_as or model
        self._offer_keys = offer_keys
        self._rename_model = rename_model
        self._validate_model = validate_model

    @property
    def title(self) -> str:
        """Menu title naming the model."""
        return f'Settings - {model_label(self._store, self.model)}'

    def rows(self) -> list[FieldRow]:
        """Every form field with its description and any fixed choices."""
        rows: list[FieldRow] = []
        if chain_name(self.model) is None:
            rows.append(
                FieldRow(
                    key='display_name',
                    label='Display label',
                    description='A label in model menus. Requests still use the provider model ID. Leave empty to use the ID.',
                    default='',
                )
            )
            if self._rename_model is not None:
                rows.append(
                    FieldRow(
                        key='model_id',
                        label='Provider model ID',
                        description='The model ID sent to this provider, without the provider prefix. Saved settings follow the new ID. Unavailable during active turns, forks or tasks; labels and request settings remain editable.',
                        default=parse_model(self.model).name,
                    )
                )
        options = self._options()
        saved = self._store.model_settings(self.model)
        for key, info in ModelSettingsForm.model_fields.items():
            if key not in options and key not in saved:
                continue
            rows.append(
                FieldRow(
                    key=key,
                    label=setting_label(key),
                    allow_custom=False,
                    description=info.description or '',
                    default=shown(
                        model_defaults(model=self._settings_as, saved=with_codex_speed(saved, None)).get(key)
                    ),
                    choices=options.get(key, ()) or _choices(info.annotation),
                    note=self._environment_key() if key == 'api_key' and 'api_key' not in saved else '',
                )
            )
        return rows

    def _options(self) -> dict[str, tuple[str, ...]]:
        """The rows to offer, with the saved `/keys` names as the API key's choices."""
        options = model_options(model=self._settings_as)
        if self.model != self._settings_as:  # A chain, or a plugin model shown with another's controls.
            options.pop('base_url', None)
            options.pop('api_key', None)
        if chain_name(self.model) is not None:  # Each model in a chain keeps its own window.
            options.pop('context_window', None)
        if parse_model(self.model).profile == ALL:  # Each pooled account keeps its own key.
            options.pop('api_key', None)
        if self._offer_keys and 'api_key' in options:
            options['api_key'] = tuple(load_keys())
        return options

    def _environment_key(self) -> str:
        """Where the key comes from without one saved: the connection, sign-in, or environment variable."""
        ref = parse_model(self.model)
        if ref.profile not in (None, DEFAULT):
            return f'from the {ref.account} sign-in'
        plain = base_model(self.model)
        if ref.profile == DEFAULT and isinstance(inherited := self._store.model_settings(plain).get('api_key'), str):
            return f'from {inherited}, saved for {plain}'
        if ref.provider in CONNECTIONS:
            return f'from the {ref.provider} connection'
        variable = next((name for name in key_variables(ref.provider) if os.environ.get(name)), None)
        return f'from {variable} in the environment' if variable else ''

    def current(self, row: FieldRow) -> str:
        """The effective value, without persisting inherited defaults."""
        saved = self._store.model_settings(self.model)
        if row.key == 'display_name':
            return str(saved.get('display_name', ''))
        if row.key == 'model_id':
            return parse_model(self.model).name
        values = {**model_defaults(model=self._settings_as, saved=saved), **chosen_codex_speed(saved)}
        return shown(values.get(row.key))

    def problem(self, row: FieldRow, text: str) -> str | None:
        """Why `text` is not valid for the row, or `None` if it is."""
        if row.key == 'display_name':
            return display_label_problem(text)
        if row.key == 'model_id':
            return self._model_id_problem(text)
        try:
            self._validated(row, text)
        except (ValidationError, ValueError) as exc:
            return first_error(exc)
        return None

    def apply(self, row: FieldRow, raw: str) -> str:
        """Validate the whole form with this change, then save it."""
        if row.key in ('display_name', 'model_id'):
            return self._apply_identity(row, raw)
        try:
            form = self._validated(row, raw)
        except (ValidationError, ValueError) as exc:
            return f'{row.key}: {first_error(exc)}'
        saved = {
            key: value
            for key, value in self._store.model_settings(self.model).items()
            if key not in ModelSettingsForm.model_fields
        }
        values = {**saved, **form.model_dump(exclude_none=True)}
        if row.key == 'codex_speed':
            values = with_codex_speed(values, form.codex_speed)
        elif row.key == 'service_tier':  # The tier just picked decides the Codex speed.
            values.pop('codex_speed', None)
        self._store.save_model_settings(self.model, values)
        return f'Saved {row.key} for {self.model}. Applies when this model is selected.'

    def _apply_identity(self, row: FieldRow, raw: str) -> str:
        """Save the cosmetic label or move the provider ID with the model's settings."""
        if problem := self.problem(row, raw):
            return problem
        if row.key == 'model_id':
            old = self.model
            new = self._model_id(raw)
            if new == old:
                return 'No changes.'
            assert self._rename_model is not None
            try:
                warning = self._rename_model(old, new)
            except ValueError as exc:
                return str(exc)
            if self._settings_as == old:
                self._settings_as = new
            self.model = new
            return f'Saved provider model ID: {new}. Applies to the next prompt.' + (f' {warning}' if warning else '')
        saved = self._store.model_settings(self.model)
        if raw.strip():
            saved['display_name'] = raw.strip()
        else:
            saved.pop('display_name', None)
        self._store.save_model_settings(self.model, saved)
        return f'Saved display label for {self.model}.'

    def reset(self, row: FieldRow) -> str:
        """Drop one override."""
        if row.key == 'model_id':
            return 'The provider model ID has no default. Edit it to change the model.'
        saved = self._store.model_settings(self.model)
        saved.pop(row.key, None)
        if row.key == 'anthropic_thinking_mode':
            saved.pop('anthropic_thinking_budget', None)
            saved.pop('anthropic_thinking_display', None)
            saved.pop('anthropic_preserved_thinking', None)
        if row.key == 'codex_speed':
            saved = with_codex_speed(saved, None)
        self._store.save_model_settings(self.model, saved)
        return f'Reset {row.key} for {self.model}.'

    def _model_id(self, text: str) -> str:
        ref = parse_model(self.model)
        return f'{ref.account}:{text.strip()}' if ref.provider else text.strip()

    def _model_id_problem(self, text: str) -> str | None:
        return model_id_problem(
            self._store, self._model_id(text), text, previous=self.model, validate=self._validate_model
        )

    def _validated(self, row: FieldRow, text: str) -> ModelSettingsForm:
        try:
            value = _JSON.validate_json(text)
        except ValidationError:
            value = text
        saved = {
            key: value
            for key, value in self._store.model_settings(self.model).items()
            if key in ModelSettingsForm.model_fields
        }
        form = ModelSettingsForm.model_validate({**saved, row.key: value})
        validate_model_options(model=self._settings_as, form=form)
        if row.key == 'api_key' and form.api_key is not None and form.api_key not in load_keys():
            raise ValueError(f'{form.api_key} is not in /keys. Save the key there first.')
        return form


def setting_label(key: str) -> str:
    """How the settings menu names a `ModelSettingsForm` field."""
    labels = {
        'max_tokens': 'Max Output Tokens',
        'top_p': 'Top-P (Nucleus Sampling)',
        'cache': 'Prompt Caching',
        'base_url': 'Base URL',
        'api_key': 'API Key',
        'openai_text_verbosity': 'Verbosity',
        'codex_speed': 'Speed',
        'anthropic_thinking_mode': 'Extended Thinking',
        'anthropic_thinking_budget': 'Thinking Budget',
        'anthropic_effort': 'Effort',
        'anthropic_thinking_display': 'Thinking Display',
        'anthropic_preserved_thinking': 'Preserved Thinking',
        'anthropic_interleaved_thinking': 'Interleaved Thinking',
        'glm_thinking': 'Thinking (GLM)',
        'glm_clear_thinking': 'Clear Thinking (GLM)',
        'glm_reasoning_effort': 'Reasoning Effort (GLM)',
    }
    return labels.get(key, key.removeprefix('openai_').removeprefix('anthropic_').replace('_', ' ').title())


def _choices(annotation: object) -> tuple[str, ...]:
    members = get_args(annotation) if get_origin(annotation) is not None else (annotation,)
    choices: list[str] = []
    for member in members:
        if member is bool:
            choices += ['true', 'false']
        elif get_origin(member) is Literal:
            choices += [str(literal) for literal in get_args(member)]
    return tuple(choices)


class ModelMenu:
    """The model list with a details pane; Enter picks, `Tab` opens that model's settings."""

    def __init__(
        self, context: CommandContext, *, provider: str | None = None, discovered: Iterable[CatalogModel] = ()
    ) -> None:
        """Keep the current model unless authenticated discovery excludes it."""
        self.context = context
        self.provider = provider
        self.discovered = tuple(discovered)
        saved: list[str] = [name for name in context.store.models() if '@' not in name.partition(':')[0]]
        self.models = [
            model
            for model in catalog(
                include=[
                    name
                    for name in (context.settings.model or '', *saved, *context.plugin_models())
                    if chain_name(name) is None
                ],
                discovered=self.discovered,
            )
            if provider is None or model.provider == provider
        ]

    @property
    def current(self) -> str | None:
        """The model `/set model` holds right now."""
        return self.context.settings.model

    @property
    def store(self) -> SettingsStore:
        """Where models, their settings, and accounts are saved."""
        return self.context.store

    @property
    def settings(self) -> Settings:
        """The session's settings, such as the accounts `accounts.list` sets."""
        return self.context.settings

    def items(self) -> list[MenuItem]:
        """One row per model, marking the current one; a provider with no catalog models says so below the custom row."""
        labels = {name: model_label(self.store, name) for name in self.store.models()}
        return [
            MenuItem('Custom model...', value=_AddModel.CUSTOM),
            *[
                MenuItem(
                    f'{labels.get(model.name, model.name)}{" (current)" if model.name == self.current else ""}',
                    value=model.name,
                )
                for model in self.models
            ],
            *([] if self.models else [MenuItem('No models for this provider.', disabled=True)]),
        ]

    def details(self, item: MenuItem) -> str:
        """The right-hand panel: provider, context window, prices, saved overrides."""
        if item.value is _AddModel.CUSTOM:
            return 'Add a model not listed in the catalog.\nEnter its provider model ID and an optional display label, then configure its endpoint and settings.'
        model = self.model_for(item.value)
        if model is None:
            return ''
        overrides: dict[str, JsonValue] = {
            key: value for key, value in self.context.store.model_settings(model.name).items() if key != 'display_name'
        }
        window = saved_context_window(self.context.store, model.name) or model.context_window
        lines = [
            model.label,
            '',
            f'provider  {model.provider}',
            f'context   {_tokens(window) or "unknown"}',
            f'prices    {model.prices or "unknown"}',
            f'settings  {", ".join(f"{key}={shown(value)}" for key, value in overrides.items()) or "none"}',
        ]
        return '\n'.join(lines)

    def build(self, initial: int = 1) -> Menu:
        """The model list, opened on the current model or the first catalog row after `Custom model...`."""
        builder = (
            MenuBuilder('Models')
            .style(markdown_style())
            .items(self.items() or [MenuItem('No models for this provider.', disabled=True)])
            .initial_index(min(initial, len(self.models)))
            .preview(self.details)
        )
        hotkeys = {Key.TAB: self.settings_marker, 'ctrl-s': self.settings_marker}
        return slash_search(builder, footer=_HINT, key_source=menu_key, hotkeys=hotkeys)

    def settings_marker(self, menu: object, item: MenuItem) -> MenuResult | None:
        """Tab: hand the model back to the loop tagged for its settings editor; a placeholder or non-model row has none."""
        if item.disabled or not isinstance(item.value, str):
            return None
        return MenuResult(item=MenuItem(item.label, value=_EditSettings(item.value)))

    def choose(self, name: str) -> str:
        """Make `name` the model for the next prompt."""
        return self.context.set_setting(['model', name])

    def model_for(self, name: object) -> CatalogModel | None:
        """Look a model up by its qualified name."""
        return next((model for model in self.models if model.name == name), None)

    def index_of(self, name: str | None) -> int:
        """Where a model sits, falling back to the first catalog row or the sole custom row."""
        return next(
            (index for index, model in enumerate(self.models, start=1) if model.name == name), 1 if self.models else 0
        )

    def providers(self) -> list[str]:
        """Unique provider prefixes from the merged catalog."""
        return sorted({model.provider for model in self.models} | set(_CONNECTS))

    def build_providers(self) -> Menu:
        """Choose a provider before browsing its models."""
        providers = self.providers()
        current = provider_of(self.current or '')
        builder = (
            MenuBuilder('Providers')
            .style(markdown_style())
            .items(
                [
                    MenuItem('Custom model...', value=_AddModel.CUSTOM),
                    *[MenuItem(provider, value=provider) for provider in providers],
                ]
            )
            .initial_index(providers.index(current) + 1 if current in providers else 1)
        )
        return slash_search(builder, footer='Enter browse models - Esc close', key_source=menu_key)

    def for_provider(self, provider: str) -> 'ModelMenu':
        """Browse one provider without changing the active model."""
        return ModelMenu(self.context, provider=provider, discovered=self.discovered)

    def settings_menu(self, name: str) -> SettingsMenu:
        """`name`'s settings, as `/model settings NAME` shows them."""
        return model_settings_menu(
            self.context.store,
            name,
            settings_as=self.context.settings_model(name),
            rename_model=self.context.rename_model,
            validate_model=partial(self.context.validate, 'model'),
        )


def _tokens(count: int | None) -> str:
    return f'{count:,} tokens' if count is not None else ''


def run_model_flow(menu: ModelMenu, runners: Runners = TERMINAL, *, connect_provider: bool = False) -> list[str]:
    """Show the providers, then one's models; Enter picks and closes.

    `Tab` on a model raises `_OpenSettings` (and a provider that connects first `_ConnectProvider`),
    so the caller closes this worker before that menu opens, as `open_add_model_menu` does.
    """
    messages: list[str] = []
    while True:
        selection = runners.run_list(menu.build_providers())
        if selection.cancelled or selection.item is None:
            return messages
        if selection.item.value is _AddModel.CUSTOM:
            raise _CreateCustom(provider=None)
        if not isinstance(selection.item.value, str):
            return messages
        if selection.item.value in _CONNECTS and connect_provider:
            raise _ConnectProvider(messages, provider=selection.item.value)
        provider_menu = menu.for_provider(selection.item.value)
        if _run_provider(provider_menu, runners, messages):
            return messages


def _run_provider(menu: ModelMenu, runners: Runners, messages: list[str], *, focus: str | None = None) -> bool:
    """Whether a model was picked; the list opens on `focus`, else the current model."""
    while True:
        result = runners.run_list(menu.build(menu.index_of(focus or menu.current)))
        if result.cancelled or result.item is None:
            return False
        value = result.item.value
        if value is _AddModel.CUSTOM:
            raise _CreateCustom(provider=menu.provider)
        if isinstance(value, _EditSettings):
            raise _OpenSettings(menu=menu, model=value.model)
        if isinstance(value, str):
            from pydantic_ai_pax.ui.menus.accounts_menu import choose_account

            name = choose_account(menu.store, value, runners, menu.settings.accounts)
            if name is None:
                continue
            messages.append(menu.choose(name))
        return True


async def open_add_model_menu(
    context: CommandContext,
    *,
    console: Console,
    run: Callable[[ModelMenu], list[str]] | None = None,
    runners: Runners = TERMINAL,
) -> str:
    """Show the menu in a thread; the pick and any settings edits apply to the next prompt.

    A provider sign-in prints through `console`, the shell's, so its URL stays in the transcript.
    """

    def flow(menu: ModelMenu) -> list[str]:
        return run_model_flow(menu, runners, connect_provider=True)

    accumulated: list[str] = []
    while True:
        try:
            messages = await run_worker(lambda: (run or flow)(ModelMenu(context)))
        except _CreateCustom as request:
            result = await _create_and_configure(context, request, runners, accumulated)
        except _OpenSettings as request:
            result = await _edit_and_browse(context, request, runners, accumulated)
        except _ConnectProvider as request:
            accumulated.extend(request.messages)
            result = await _connect(context, request.provider, console=console, runners=runners, messages=accumulated)
        else:
            return '\n'.join([*accumulated, *messages]) or 'No changes.'
        if result is not None:
            return result


async def _create_and_configure(
    context: CommandContext, request: '_CreateCustom', runners: Runners, messages: list[str]
) -> str | None:
    from pydantic_ai_pax.ui.menus.custom_model_menu import create_custom_model

    name = await create_custom_model(context, TerminalDialogs(runners), provider=request.provider)
    if name is None:
        return None
    name, edited = await edit_model_settings(context, name, runners)
    messages += edited
    messages.append(context.set_setting(['model', name]))
    return '\n'.join(messages)


async def _edit_and_browse(
    context: CommandContext, request: '_OpenSettings', runners: Runners, messages: list[str]
) -> str | None:
    name, edited = await edit_model_settings(context, request.model, runners)
    messages += edited
    refreshed = ModelMenu(context, provider=request.menu.provider, discovered=request.menu.discovered)
    return '\n'.join(messages) if await _browse(refreshed, runners, messages, focus=name) else None


async def _connect(
    context: CommandContext, provider: str, *, console: Console, runners: Runners, messages: list[str]
) -> str | None:
    """Connect `provider` and pick one of its models; what `/model add` returns, or `None` to reopen the providers."""
    if provider == 'github-copilot':
        signed_in = await github_copilot.ensure_login(console=console)
        models = await github_copilot_models()
        if signed_in:
            for model in models:
                context.store.add_model(name=model.name)
        provider_menu = ModelMenu(context, provider='github-copilot', discovered=models)
        if await _browse(provider_menu, runners, messages):
            return '\n'.join(messages) or 'No changes.'
        return None
    if provider == 'openrouter':
        result = await openrouter.connect(context, [], console=console)
    else:
        result = await compatible.connect(context, provider)
    if result == 'Connection cancelled.':
        return None
    return '\n'.join([*messages, result])


async def _browse(menu: ModelMenu, runners: Runners, messages: list[str], *, focus: str | None = None) -> bool:
    """One provider's models until one is picked (`True`) or the list closes; `Tab` edits a model between."""
    while True:
        try:
            return await run_worker(partial(_run_provider, menu, runners, messages, focus=focus))
        except _CreateCustom as request:
            if await _create_and_configure(menu.context, request, runners, messages) is not None:
                return True
        except _OpenSettings as request:
            focus, edited = await edit_model_settings(menu.context, request.model, runners)
            messages += edited
            menu = ModelMenu(menu.context, provider=menu.provider, discovered=menu.discovered)


class _CreateCustom(Exception):
    """Release the catalog worker before asking for a custom model's identity."""

    def __init__(self, *, provider: str | None) -> None:
        self.provider = provider
        super().__init__()


class _ConnectProvider(Exception):
    """Release the menu worker before prompting or awaiting provider discovery."""

    def __init__(self, messages: list[str], *, provider: str) -> None:
        self.provider = provider
        self.messages = messages
        super().__init__()


class _OpenSettings(Exception):
    """Release the menu worker before a model's settings menu opens, as `/plugins` does for a plugin's."""

    def __init__(self, *, menu: ModelMenu, model: str) -> None:
        self.menu = menu
        self.model = model
        super().__init__()


async def add_model(context: CommandContext, dialogs: Dialogs) -> list[str]:
    """`/model add` through `Dialogs`: a provider, one of its catalog models, and its account, then select it.

    Providers that connect first (GitHub Copilot, OpenRouter, OpenAI- and Anthropic-compatible servers) sign in or ask for an address in the
    terminal, so they are left to `/model add` there.
    """
    menu = await to_thread.run_sync(ModelMenu, context)
    providers = [provider for provider in menu.providers() if provider not in _CONNECTS]
    provider = provider_of(menu.current or '')
    while True:
        picked = await dialogs.choose(
            title='Add a model: provider',
            options=[
                Option(
                    value='custom',
                    label='Custom model...',
                    description='Enter a provider and model ID not listed in the catalog.',
                ),
                *[Option(value=name, label=name) for name in providers],
            ],
            current=provider if provider in providers else None,
            description='Connect GitHub Copilot, OpenRouter, or a compatible server with /model add in the terminal.',
        )
        if picked is None:
            return []
        if picked == 'custom':
            from pydantic_ai_pax.ui.menus.custom_model_menu import create_custom_model

            name = await create_custom_model(context, dialogs)
            if name is None:
                continue
            return [await to_thread.run_sync(menu.choose, name)]
        provider = picked
        name = await _pick_catalog_model(menu, dialogs, provider)
        if name is not None:
            return [await to_thread.run_sync(menu.choose, name)]


async def _pick_catalog_model(menu: ModelMenu, dialogs: Dialogs, provider: str) -> str | None:
    """Choose a catalog model and one of its accounts, or return to providers."""
    context = menu.context
    name = await dialogs.choose(
        title=f'Add a model: {provider}',
        options=[
            Option(
                value=model.name,
                label=model.name,
                description=' · '.join(fact for fact in (model.label, _tokens(model.context_window)) if fact),
            )
            for model in menu.models
            if model.provider == provider
        ],
        current=menu.current,
    )
    if name is None:
        return None
    from pydantic_ai_pax.ui.menus.accounts_menu import account_options

    accounts = await to_thread.run_sync(account_options, context.store, name, context.settings.accounts)
    if accounts:
        name = await dialogs.choose(title=f'Which {provider} account?', options=accounts)
        if name is None:
            return None
    return name


async def model_settings_command(context: CommandContext, args: list[str], *, runners: Runners = TERMINAL) -> str:
    """Pick a saved model to edit, or open a named one, without switching models."""
    if len(args) > 1:
        raise ValueError('Usage: /model settings [NAME]')
    if not args:
        messages = await _pick_model_settings(context, runners)
        return '\n'.join(messages) or 'No changes.'
    name = args[0]
    if name not in configurable_models(context):
        if (chain := chain_name(name)) is not None:
            raise ValueError(f'No chain named `{chain}`. Create one with `/model chains`.')
        await to_thread.run_sync(context.validate, 'model', name)
        if not await TerminalDialogs(runners).confirm(
            title=f'Create {name}?',
            yes='Create model',
            no='Cancel',
            description='Add this model and open its settings.',
        ):
            return 'No changes.'
        await to_thread.run_sync(partial(context.store.add_model, name=name))
    messages = await run_settings_menu(
        model_settings_menu(
            context.store,
            name,
            settings_as=context.settings_model(name),
            rename_model=context.rename_model,
            validate_model=partial(context.validate, 'model'),
        ),
        runners,
    )
    return '\n'.join(messages) or 'No changes.'


def model_settings_menu(
    store: SettingsStore,
    model: str,
    *,
    settings_as: str | None = None,
    rename_model: Callable[[str, str], str] | None = None,
    validate_model: Callable[[str], object] = lambda model: None,
) -> SettingsMenu:
    """One model's settings, as `/model settings NAME`, the `/model add` list's `Tab`, and the web UI show them.

    Edits save under `model`, offering and validating the controls of `settings_as` (default `model`).
    """
    source = ModelSettingsSource(
        store, model, settings_as=settings_as, offer_keys=True, rename_model=rename_model, validate_model=validate_model
    )
    return SettingsMenu(
        source=source,
        actions={
            'api_key': key_action(partial(_select_api_key, source)),
            'custom_params': lambda dialogs: edit_custom_params(dialogs, store=store, model=source.model),
        },
        searchable=False,
    )


async def edit_model_settings(context: CommandContext, name: str, runners: Runners = TERMINAL) -> tuple[str, list[str]]:
    """Configure a model and return its possibly changed provider ID, keeping the next picker on that entry."""
    menu = model_settings_menu(
        context.store,
        name,
        settings_as=context.settings_model(name),
        rename_model=context.rename_model,
        validate_model=partial(context.validate, 'model'),
    )
    messages = await run_settings_menu(menu, runners)
    assert isinstance(menu.source, ModelSettingsSource)
    return menu.source.model, messages


async def _select_api_key(source: ModelSettingsSource, dialogs: Dialogs) -> str:
    """Choose a saved key, or create and select one, for this model."""
    rows = await to_thread.run_sync(source.rows)
    row = next((row for row in rows if row.key == 'api_key'), None)
    if row is None:
        raise ValueError('This model takes no API key from /model settings.')
    current = await to_thread.run_sync(source.current, row)
    chosen = await dialogs.choose(
        title='Choose API Key',
        options=[
            *(Option(value=name, label=name) for name in row.choices),
            Option(value=ADD, label='Add an API key'),
        ],
        current=current,
    )
    if chosen is None:
        return ''
    messages: list[str] = []
    if chosen == ADD:
        created = await create_key(dialogs)
        if created is None:
            return ''
        chosen, message = created
        messages.append(message)
    try:
        messages.append(await to_thread.run_sync(source.apply, row, chosen))
    except (OSError, sqlite3.Error) as exc:
        messages.append(f'Could not select API key `{chosen}` for `{source.model}`. Try again in `/model settings`.')
        raise ValueError('\n'.join(messages)) from exc
    return '\n'.join(messages)


def configurable_models(context: CommandContext) -> list[str]:
    """The saved models, and the decision model, which is never a chat model and so is configured without being added."""
    names = context.models()
    decision = context.settings.decision_model
    return names if decision is None or decision in names else [*names, decision]


def build_model_settings_picker(*, context: CommandContext, current: str | None) -> Menu:
    """Choose a model to configure without changing the active run model."""
    names = configurable_models(context)

    builder = (
        MenuBuilder('Model Settings - /model settings - Select a Model')
        .style(markdown_style())
        .items(
            [MenuItem(model_label(context.store, name), value=name) for name in names]
            or [MenuItem('No models added. Use /model add first.', disabled=True)]
        )
        .list_width(40)
        .initial_index(names.index(current) if current in names else 0)
        .preview(
            lambda item: (
                ''
                if item.disabled
                else model_settings_summary(
                    store=context.store, model=str(item.value), settings_as=context.settings_model(str(item.value))
                )
            )
        )
    )
    return slash_search(builder, footer='Enter configure - Esc close', key_source=menu_key)


def model_settings_summary(*, store: SettingsStore, model: str, settings_as: str | None = None) -> str:
    """Preview effective settings without mutating the model or its saved overrides."""
    saved = store.model_settings(model)
    values = {**model_defaults(model=settings_as or model, saved=saved), **chosen_codex_speed(saved)}
    # Never empty: every model has at least Pax's prompt caching default.
    lines = [model_label(store, model), '', 'Configured settings:']
    lines.extend(f'{setting_label(key)}: {shown(value)}' for key, value in values.items() if key != 'display_name')
    return '\n'.join(lines)


async def _pick_model_settings(context: CommandContext, runners: Runners) -> list[str]:
    """Return from a model's editor to the picker, preserving its selection."""
    current = context.settings.model
    messages: list[str] = []
    while True:
        result = await run_worker(
            lambda: runners.run_list(build_model_settings_picker(context=context, current=current))
        )
        if result.cancelled or result.item is None or not isinstance(result.item.value, str):
            return messages
        current = result.item.value
        if current not in configurable_models(context):
            return messages
        current, edited = await edit_model_settings(context, current, runners)
        messages += edited
