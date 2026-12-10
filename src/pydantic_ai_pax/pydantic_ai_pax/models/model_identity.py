"""Saved model labels and references; provider-qualified IDs remain the request identity."""

from pydantic import JsonValue

from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

MODEL_REFERENCES = ('model', 'run.decision_model', 'sessions.naming_model', 'models.chains')
"""Preferences that refer to saved model IDs."""


def model_label(store: SettingsStore, model: str) -> str:
    """A cosmetic label alongside its unambiguous provider ID, or the ID alone."""
    label = store.model_settings(model).get('display_name')
    return f'{label} ({model})' if isinstance(label, str) and label else model


def renamed_references(values: dict[str, JsonValue], *, old: str, new: str) -> dict[str, JsonValue]:
    """Changed model preferences only, preserving unrelated and unknown values."""
    changed: dict[str, JsonValue] = {}
    for key in MODEL_REFERENCES[:-1]:
        if values.get(key) == old:
            changed[key] = new
    chains = values.get('models.chains')
    if not isinstance(chains, dict):
        return changed
    updated: dict[str, JsonValue] = {
        name: renamed_members(members, old=old, new=new) for name, members in chains.items()
    }
    if updated != chains:
        changed['models.chains'] = updated
    return changed


def renamed_members(members: JsonValue, *, old: str, new: str) -> JsonValue:
    """Replace model references in a chain's list, preserving unknown shapes unchanged."""
    if not isinstance(members, list):
        return members
    return [new if member == old else member for member in members]


def display_label_problem(text: str) -> str | None:
    """Display labels occupy one inert line in model menus."""
    return (
        'Use a single line without control characters.'
        if any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in text)
        else None
    )


def plugin_model_pins(plugin_id: str, settings: JsonValue, *, model: str) -> list[str]:
    """Explicit summary and delegate model selections to repair before an ID moves."""
    if not isinstance(settings, dict):
        return []
    pins = (
        [terminal_text(f'{plugin_id}.summarization_model', keep='')]
        if settings.get('summarization_model') == model
        else []
    )
    delegates = settings.get('delegate_models')
    if not isinstance(delegates, dict):
        return pins
    return [
        *pins,
        *[
            terminal_text(f'{plugin_id}.delegate_models[{name}].model', keep='')
            for name, option in delegates.items()
            if isinstance(option, dict) and option.get('model') == model
        ],
    ]
