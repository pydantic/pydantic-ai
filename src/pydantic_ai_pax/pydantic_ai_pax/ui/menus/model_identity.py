"""Cosmetic model labels and validation for the model menus."""

from collections.abc import Callable

from pydantic import JsonValue

from pydantic_ai_pax.config.model_references import plugin_model_references
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text


def model_label(store: SettingsStore, model: str) -> str:
    """A cosmetic label alongside its unambiguous provider ID, or the ID alone."""
    label = store.model_settings(model).get('display_name')
    return f'{label} ({model})' if isinstance(label, str) and label else model


def display_label_problem(text: str) -> str | None:
    """Display labels occupy one inert line in model menus."""
    return (
        'Use a single line without control characters.'
        if any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in text)
        else None
    )


def plugin_model_pins(plugin_id: str, settings: JsonValue, *, model: str) -> list[str]:
    """Explicit summary and delegate model selections to repair before an ID moves."""
    return [
        terminal_text(f'{plugin_id}.{path}', keep='')
        for path, target in plugin_model_references(settings).items()
        if target == model
    ]


def model_id_problem(
    store: SettingsStore,
    model: str,
    model_id: str,
    *,
    previous: str | None = None,
    validate: Callable[[str], object] = lambda model: None,
) -> str | None:
    """Validate a request ID and its destination before the authoritative transaction checks."""
    if not model_id.strip() or terminal_text(model_id, keep='') != model_id or any(char.isspace() for char in model_id):
        return 'Enter the provider model ID without spaces or control characters.'
    if model != previous and (model in store.models() or store.model_settings(model)):
        return f'{model} already has a saved entry or settings. Edit it with /model settings.'
    try:
        validate(model)
    except ValueError as exc:
        return str(exc)
    return None
