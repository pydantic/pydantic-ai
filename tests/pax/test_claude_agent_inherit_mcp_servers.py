"""The `claude_agent_inherit_mcp_servers` model setting, offered for `claude-agent` models."""

from pathlib import Path

import pytest

from pydantic_ai_pax.models.model_options import model_options, validate_model_options
from pydantic_ai_pax.models.model_settings import ModelSettingsForm
from pydantic_ai_pax.ui.menus.model_menu import ModelSettingsSource
from tests.pax.menu_script import make_context

KEY = 'claude_agent_inherit_mcp_servers'


def _form(**values: object) -> ModelSettingsForm:
    return ModelSettingsForm.model_validate(values)


@pytest.mark.parametrize(
    'value,expected',
    [
        (True, True),
        (False, False),
        (['claude.ai Slack'], ['claude.ai Slack']),
        ('claude.ai Slack, claude.ai Gmail', ['claude.ai Slack', 'claude.ai Gmail']),
    ],
)
def test_maps_into_model_settings(*, value: object, expected: object) -> None:
    assert dict(_form(**{KEY: value}).to_model_settings() or {}) == {KEY: expected}
    assert _form().to_model_settings() is None


@pytest.mark.parametrize(
    'model,offered',
    [
        ('claude-agent:claude-opus-5-5', True),
        ('claude-agent@work:claude-opus-5-5', True),
        ('anthropic:claude-opus-5-5', False),
        ('claude-code:claude-opus-5-5', False),
        ('openai:gpt-6-astra', False),
    ],
)
def test_offered_for_claude_agent_only(*, model: str, offered: bool) -> None:
    assert (KEY in model_options(model=model)) is offered


def test_validates() -> None:
    form = _form(**{KEY: ['claude.ai Slack']})
    validate_model_options(model='claude-agent@work:claude-opus-5-5', form=form)
    with pytest.raises(ValueError, match='not supported'):
        validate_model_options(model='anthropic:claude-opus-5-5', form=form)
    for bad in ('', ' , ', 'a,,b', [], [''], 3):
        with pytest.raises(ValueError):
            _form(**{KEY: bad})


def test_editor_row_takes_typed_names(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    model = 'claude-agent@work:claude-opus-5-5'
    source = ModelSettingsSource(context.store, model)
    row = next(row for row in source.rows() if row.key == KEY)
    assert (row.label, row.choices) == ('Inherit MCP servers', ())
    assert source.problem(row, 'claude.ai Slack, claude.ai Gmail') is None
    assert source.problem(row, 'true') is None
    assert source.problem(row, ' , ')
    source.apply(row, 'claude.ai Slack, claude.ai Gmail')
    assert context.store.model_settings(model) == {KEY: ['claude.ai Slack', 'claude.ai Gmail']}
