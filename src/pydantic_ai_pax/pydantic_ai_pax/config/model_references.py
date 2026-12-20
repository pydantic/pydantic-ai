"""Known saved and live model references, excluding historical identities."""

from collections.abc import Iterable, Mapping

from pydantic import JsonValue

MODEL_REFERENCES = ('model', 'run.decision_model', 'sessions.naming_model', 'models.chains')
"""Preferences that refer to saved model IDs."""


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


def plugin_model_references(settings: JsonValue) -> dict[str, str]:
    """Known plugin model selections by field path."""
    if not isinstance(settings, dict):
        return {}
    models: dict[str, str] = {}
    if isinstance(model := settings.get('model'), str):
        models['model'] = model
    if isinstance(summary := settings.get('summarization_model'), str):
        models['summarization_model'] = summary
    for field in ('delegate_models', 'sub_agent_models'):
        if isinstance(delegates := settings.get(field), dict):
            models.update(
                {
                    f'{field}[{name}].model': model
                    for name, option in delegates.items()
                    if isinstance(option, dict) and isinstance(model := option.get('model'), str)
                }
            )
    return models


def plugin_model_pins(plugin_id: str, settings: JsonValue, *, model: str) -> list[str]:
    """Explicit summary and delegate model selections to repair before an ID moves."""
    return [f'{plugin_id}.{path}' for path, target in plugin_model_references(settings).items() if target == model]


def model_references(values: Mapping[str, JsonValue], *, plugins: Iterable[JsonValue] = ()) -> set[str]:
    """Live model selections in preferences and known plugin settings, excluding historical identities."""
    models = {value for key in MODEL_REFERENCES[:-1] if isinstance(value := values.get(key), str)}
    chains = values.get('models.chains')
    if isinstance(chains, dict):
        for members in chains.values():
            if isinstance(members, list):
                models.update(member for member in members if isinstance(member, str))
    for settings in plugins:
        models.update(plugin_model_references(settings).values())
    return models
