"""What a nested request on the run's model turns off, for tests that compare its whole settings."""

from typing import cast

from pydantic_ai.settings import ModelSettings

_TURNED_OFF: dict[str, object] = {
    'openai_conversation_id': None,
    'openai_previous_response_id': None,
    'openai_native_tools': [],
    'anthropic_previous_message_id': None,
    'anthropic_container': False,
    'xai_previous_response_id': None,
    'google_interactions_native_tools': [],
    'claude_agent_inherit_mcp_servers': False,
}


def nested(settings: ModelSettings | None = None) -> ModelSettings:
    """`settings` as a nested request on the run's model is sent them."""
    return cast(ModelSettings, {**_TURNED_OFF, **(settings or {})})
