"""Cosmetic model labels and validation for the model menus."""

from collections.abc import Callable

from pydantic_ai_pax.config.model_references import DISPLAY_NAME
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.chains import PREFIX
from pydantic_ai_pax.models.profiles import parse_model
from pydantic_ai_pax.plugins.menus import FieldRow
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

DISPLAY_LABEL_ROW = FieldRow(
    key=DISPLAY_NAME,
    label='Display label',
    description='A label in model menus. Requests still use the provider model ID. Leave empty to use the ID.',
    default='',
)
"""The one editable row for a model's cosmetic label."""


def display_label(store: SettingsStore, model: str) -> str:
    """A cosmetic label alongside its unambiguous provider ID, or the ID alone."""
    label = store.model_settings(model).get(DISPLAY_NAME)
    return f'{label} ({model})' if isinstance(label, str) and label else model


def display_label_problem(text: str) -> str | None:
    """Display labels occupy one inert line in model menus."""
    return 'Use a single line without control characters.' if terminal_text(text, keep='') != text else None


def provider_problem(provider: str) -> str | None:
    """Validate a provider/account prefix independently of the model ID."""
    if ':' in provider or not _bare_identity(provider):
        return 'Enter a provider prefix, without a colon, spaces, or control characters.'
    try:
        ref = parse_model(f'{provider}:model')
    except ValueError as exc:
        return str(exc)
    return 'Use /model chains to create a fallback chain.' if ref.provider == PREFIX else None


def model_id_problem(
    store: SettingsStore,
    model: str,
    model_id: str,
    *,
    validate: Callable[[str], object] = lambda model: None,
) -> str | None:
    """Validate a request ID and its destination before the authoritative transaction checks."""
    if not _bare_identity(model_id):
        return 'Enter the provider model ID without spaces or control characters.'
    if model in store.models() or store.model_settings(model):
        return f'{model!r} already has a saved entry or settings. Edit it with /model settings.'
    try:
        validate(model)
    except ValueError as exc:
        return str(exc)
    return None


def new_model_id_problem(
    store: SettingsStore,
    model_id: str,
    *,
    validate: Callable[[str], object] = lambda model: None,
) -> str | None:
    """Validate a full provider model ID for a new saved model: custom-create and duplicate share this."""
    try:
        ref = parse_model(model_id)
    except ValueError as exc:
        return str(exc)
    if ref.provider == PREFIX:
        return 'Enter a model ID, not a fallback chain.'
    if not ref.provider or not ref.name:
        return 'Enter the full provider model ID, such as openai:my-deployment.'
    return model_id_problem(store, model_id, model_id, validate=validate)


def _bare_identity(text: str) -> bool:
    """One non-blank identity token: no spaces or control characters."""
    return bool(text.strip()) and terminal_text(text, keep='') == text and not any(c.isspace() for c in text)
