"""Pax's Claude Code MCP Servers setting for `claude-agent` models."""

from __future__ import annotations

import pytest

from pydantic_ai_pax.models.model_options import model_options, validate_model_options
from pydantic_ai_pax.models.model_settings import ModelSettingsForm
from pydantic_ai_pax.ui.menus.model_menu import setting_label


def test_the_claude_code_mcp_servers_setting_is_offered_for_claude_agent_models_only() -> None:
    form = ModelSettingsForm(claude_agent_inherit_mcp_servers=True)
    assert form.to_model_settings() == {'claude_agent_inherit_mcp_servers': True}
    assert ModelSettingsForm().to_model_settings() is None
    assert 'claude_agent_inherit_mcp_servers' in model_options(model='claude-agent:claude-opus-5-5')
    assert 'claude_agent_inherit_mcp_servers' not in model_options(model='anthropic:claude-opus-5-5')
    assert setting_label('claude_agent_inherit_mcp_servers') == 'Claude Code MCP Servers'
    with pytest.raises(ValueError, match='claude_agent_inherit_mcp_servers is not supported'):
        validate_model_options(model='anthropic:claude-opus-5-5', form=form)
