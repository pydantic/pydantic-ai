"""Cosmetic model labels and validation for the model menus."""

from collections.abc import Callable, Mapping

from pydantic import JsonValue

from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins.menus import FieldRow
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

DISPLAY_NAME = 'display_name'
"""The `model_settings` row key holding a model's cosmetic label, which request settings never carry."""

DISPLAY_LABEL_ROW = FieldRow(
    key=DISPLAY_NAME,
    label='Display label',
    description='A label in model menus. Requests still use the provider model ID. Leave empty to use the ID.',
    default='',
)
"""The one editable row for a model's cosmetic label."""


def model_label(store: SettingsStore, model: str) -> str:
    """A cosmetic label alongside its unambiguous provider ID, or the ID alone."""
    label = store.model_settings(model).get(DISPLAY_NAME)
    return f'{label} ({model})' if isinstance(label, str) and label else model


def request_overrides(saved: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Saved settings without the cosmetic label: the overrides a request-settings reader may list."""
    return {key: value for key, value in saved.items() if key != DISPLAY_NAME}


def display_label_problem(text: str) -> str | None:
    """Display labels occupy one inert line in model menus."""
    return (
        'Use a single line without control characters.'
        if any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in text)
        else None
    )


def model_id_problem(
    store: SettingsStore,
    model: str,
    model_id: str,
    *,
    validate: Callable[[str], object] = lambda model: None,
) -> str | None:
    """Validate a request ID and its destination before the authoritative transaction checks."""
    if not model_id.strip() or terminal_text(model_id, keep='') != model_id or any(char.isspace() for char in model_id):
        return 'Enter the provider model ID without spaces or control characters.'
    if model in store.models() or store.model_settings(model):
        return f'{model!r} already has a saved entry or settings. Edit it with /model settings.'
    try:
        validate(model)
    except ValueError as exc:
        return str(exc)
    return None
