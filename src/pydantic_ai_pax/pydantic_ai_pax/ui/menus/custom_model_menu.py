"""Guided custom-model creation, shared by terminal and web dialogs."""

from functools import partial

from anyio import to_thread
from pydantic import JsonValue

from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config.model_references import DISPLAY_NAME
from pydantic_ai_pax.plugins.menus import Dialogs
from pydantic_ai_pax.ui.menus.accounts_menu import choose_model_account
from pydantic_ai_pax.ui.menus.model_identity import (
    display_label_problem,
    model_id_syntax_problem,
    new_model_id_problem,
    provider_problem,
)


async def create_custom_model(context: CommandContext, dialogs: Dialogs, *, provider: str | None = None) -> str | None:
    """Ask for provider, request ID and cosmetic label; save nothing until all three are accepted."""
    if provider is None:
        provider = await dialogs.text(
            title='Custom model: provider',
            label='Provider',
            check=provider_problem,
            description='The provider prefix, such as openai, anthropic, or a plugin provider. Add @PROFILE for a saved account.',
        )
    if not provider:
        return None
    provider = provider.strip()
    if error := provider_problem(provider):
        raise ValueError(error)

    note = ''
    while True:
        asked = await _ask_identity(context, dialogs, provider, note)
        if asked is None:
            return None
        model_id, label = asked
        name = f'{provider}:{model_id}'
        chosen = await choose_model_account(context.store, dialogs, name, listed=context.settings.accounts)
        if chosen is None:
            return None
        name = chosen
        if error := await to_thread.run_sync(
            partial(new_model_id_problem, context.store, name, validate=partial(context.validate, 'model'))
        ):
            note = f' {error}'
            continue
        label = label.strip()
        settings: dict[str, JsonValue] = {DISPLAY_NAME: label} if label else {}
        try:
            await to_thread.run_sync(partial(context.store.add_model, name=name, settings=settings))
        except ValueError:
            note = f' {name!r} was saved elsewhere meanwhile; choose another ID.'
            continue
        return name


async def _ask_identity(context: CommandContext, dialogs: Dialogs, provider: str, note: str) -> tuple[str, str] | None:
    """Ask for the provider model ID and cosmetic label; `None` when either prompt is cancelled."""

    def problem(model_id: str) -> str | None:
        return new_model_id_problem(
            context.store, f'{provider}:{model_id}', validate=partial(context.validate, 'model')
        )

    while True:
        model_id = await dialogs.text(
            title='Custom model: provider model ID',
            label='Provider model ID',
            description=(
                f'The exact ID sent to {provider}, without its provider prefix. '
                f'It does not have to appear in the catalog.{note}'
            ),
            check=lambda text: model_id_syntax_problem(f'{provider}:{text}'),
        )
        if not model_id:
            return None
        if error := await to_thread.run_sync(problem, model_id):
            note = f' {error}'
            continue
        break
    label = await dialogs.text(
        title='Custom model: display label',
        label='Display label (optional)',
        description='A name shown in model menus. Leave empty to show the provider model ID. Enter saves the model; Esc cancels.',
        check=display_label_problem,
    )
    return None if label is None else (model_id, label)
