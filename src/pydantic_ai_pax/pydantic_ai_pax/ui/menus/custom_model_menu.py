"""Guided custom-model creation, shared by terminal and web dialogs."""

from functools import partial

from anyio import to_thread
from pydantic import JsonValue

from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config.model_references import DISPLAY_NAME
from pydantic_ai_pax.models.chains import PREFIX
from pydantic_ai_pax.models.profiles import parse_model
from pydantic_ai_pax.plugins.menus import Dialogs
from pydantic_ai_pax.ui.menus.model_identity import display_label_problem, model_id_problem
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text


def provider_problem(provider: str) -> str | None:
    """Validate a provider/account prefix independently of the model ID."""
    if (
        not provider
        or ':' in provider
        or any(char.isspace() for char in provider)
        or terminal_text(provider, keep='') != provider
    ):
        return 'Enter a provider prefix, without a colon, spaces, or control characters.'
    try:
        ref = parse_model(f'{provider}:model')
    except ValueError as exc:
        return str(exc)
    return 'Use /model chains to create a fallback chain.' if ref.provider == PREFIX else None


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

    def problem(model_id: str) -> str | None:
        return model_id_problem(
            context.store, f'{provider}:{model_id}', model_id, validate=partial(context.validate, 'model')
        )

    note = ''
    while True:
        model_id = await dialogs.text(
            title='Custom model: provider model ID',
            label='Provider model ID',
            description=(
                f'The exact ID sent to {provider}, without its provider prefix. '
                f'It does not have to appear in the catalog.{note}'
            ),
            check=problem,
        )
        if not model_id:
            return None
        if error := await to_thread.run_sync(problem, model_id):
            raise ValueError(error)
        label = await dialogs.text(
            title='Custom model: display label',
            label='Display label (optional)',
            description='A name shown in model menus. Leave empty to show the provider model ID. Enter saves the model; Esc cancels.',
            check=display_label_problem,
        )
        if label is None:
            return None
        name = f'{provider}:{model_id}'
        settings: dict[str, JsonValue] = {DISPLAY_NAME: label} if label else {}
        try:
            await to_thread.run_sync(partial(context.store.add_model, name=name, settings=settings))
        except ValueError:
            note = f' `{name}` was saved elsewhere meanwhile; choose another ID.'
            continue
        return name
