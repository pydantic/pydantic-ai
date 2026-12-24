"""The settings a nested request on the run's model is sent, for tests that compare all of them."""

from pydantic_ai.settings import ModelSettings, merge_model_settings
from pydantic_ai_harness._inherited_settings import nested_run_settings


def nested(settings: ModelSettings | None = None) -> ModelSettings:
    """`settings` as a nested request on the run's model is sent them; `test_inherited_settings.py` checks the wire."""
    return merge_model_settings(nested_run_settings(None), settings) or {}
