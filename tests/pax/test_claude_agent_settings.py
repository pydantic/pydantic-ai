"""The `/model` setting that lets `claude-agent` models bring the user's Claude Code MCP servers."""

from pathlib import Path

import pytest

from pydantic_ai_pax.models.model_options import model_options
from pydantic_ai_pax.models.model_settings import ModelSettingsForm, model_settings_from_json
from pydantic_ai_pax.ui.menus.model_menu import ModelSettingsSource
from tests.pax.menu_script import make_context

KEY = 'claude_agent_inherit_mcp_servers'


def test_offered_only_for_claude_agent_models() -> None:
    assert KEY in model_options(model='claude-agent:claude-opus-5-5')
    assert KEY in model_options(model='claude-agent@work:claude-opus-5-5')
    assert KEY not in model_options(model='anthropic:claude-opus-5-5')


def test_off_by_default() -> None:
    settings = model_settings_from_json({}, model='claude-agent:claude-opus-5-5').to_model_settings() or {}
    assert KEY not in settings


@pytest.mark.parametrize(
    'typed,saved',
    [
        ('true', True),
        ('false', False),
        ('github', ['github']),
        ('github, claude.ai Linear', ['github', 'claude.ai Linear']),
        ('["github"]', ['github']),
    ],
)
def test_typed_in_the_editor(tmp_path: Path, typed: str, saved: bool | list[str]) -> None:
    context, _ = make_context(tmp_path)
    model = 'claude-agent:claude-opus-5-5'
    source = ModelSettingsSource(context.store, model)
    row = next(row for row in source.rows() if row.key == KEY)
    assert row.label == 'Claude Code MCP Servers'
    assert row.choices == ('true', 'false')
    assert row.allow_custom
    source.apply(row, typed)
    assert context.store.model_settings(model) == {KEY: saved}
    assert ModelSettingsForm.model_validate({KEY: saved}).to_model_settings() == {KEY: saved}
