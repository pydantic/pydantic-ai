"""Known saved and live model references, excluding historical identities."""

from collections.abc import Iterable, Mapping

from pydantic import JsonValue

MODEL_PREFERENCES = ('model', 'sessions.naming_model', 'run.decision_model')
"""Preferences naming a saved model or chain, which removing it would leave dangling."""

MODEL_REFERENCES = (*MODEL_PREFERENCES, 'models.chains')
"""Preferences that refer to saved model IDs, chains included."""

DISPLAY_NAME = 'display_name'
"""The `model_settings` row key holding a model's cosmetic label, which request settings never carry."""


def request_overrides(saved: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Saved settings without the cosmetic label: the overrides a request-settings reader may list."""
    return {key: value for key, value in saved.items() if key != DISPLAY_NAME}


def _plugin_model_references(settings: JsonValue) -> set[str]:
    """Known plugin model selections."""
    if not isinstance(settings, dict):
        return set()
    models: set[str] = set()
    if isinstance(model := settings.get('model'), str):
        models.add(model)
    if isinstance(summary := settings.get('summarization_model'), str):
        models.add(summary)
    for field in ('delegate_models', 'sub_agent_models'):
        if isinstance(delegates := settings.get(field), dict):
            models.update(
                model
                for option in delegates.values()
                if isinstance(option, dict) and isinstance(model := option.get('model'), str)
            )
    return models


def model_references(values: Mapping[str, JsonValue], *, plugins: Iterable[JsonValue] = ()) -> set[str]:
    """Live model selections in preferences and known plugin settings, excluding historical identities."""
    models = {value for key in MODEL_PREFERENCES if isinstance(value := values.get(key), str)}
    chains = values.get('models.chains')
    if isinstance(chains, dict):
        for members in chains.values():
            if isinstance(members, list):
                models.update(member for member in members if isinstance(member, str))
    for settings in plugins:
        models.update(_plugin_model_references(settings))
    return models
