"""`/model decision`, which picks the `run.decision_model` setting.

These drive the menus with scripted runners, since they read terminal keys and send no model request a
cassette could record.
"""

from dataclasses import replace
from pathlib import Path

import pytest
from termflow.tui.menu import Menu, MenuResult
from termflow.tui.textinput import TextInput, TextInputResult

from pydantic_ai_pax.ui.menus.decision_menu import CLEAR, CUSTOM, build_decision_menu
from pydantic_ai_pax.ui.menus.model_picker import ModelPickerAction, build_model_picker, model_command
from tests.pax.menu_script import QUIET, Script, make_context, pick, typed


def labels(menu: Menu) -> list[str]:
    return [item.label for item in menu._items]  # pyright: ignore[reportPrivateUsage]


async def test_model_decision_sets_and_clears_the_setting_by_name(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)

    assert 'run.decision_model' in await model_command(context, ['decision', 'typesafe:jev-latest'], console=QUIET)
    assert context.settings.decision_model == 'typesafe:jev-latest'
    assert context.store.load().decision_model == 'typesafe:jev-latest'
    assert applied == ['run.decision_model']

    await model_command(context, ['decision', 'off'], console=QUIET)
    assert context.settings.decision_model is None
    assert context.store.load().decision_model is None

    with pytest.raises(ValueError, match='Usage: /model decision'):
        await model_command(context, ['decision', 'a', 'b'], console=QUIET)
    with pytest.raises(ValueError, match='String should match pattern'):
        await model_command(context, ['decision', 'openai:gpt-5'], console=QUIET)
    assert context.settings.decision_model is None


async def test_model_decision_menu_picks_a_preset_and_turns_it_off(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    assert labels(build_decision_menu(context)) == [
        'typesafe:jev-latest',
        'typesafe:jev-preview',
        'system-one:nimble',
        'system-one:clm-latest',
        'Custom decision model...',
    ]

    script = Script(lists=[pick('system-one:nimble')], choices=[], texts=[])
    assert 'run.decision_model' in await model_command(context, ['decision'], console=QUIET, runners=script.runners)
    assert context.settings.decision_model == 'system-one:nimble'

    menu = build_decision_menu(context)
    assert menu.highlighted is not None and menu.highlighted.label == 'system-one:nimble (current)'
    assert labels(menu)[-1] == 'Turn the decision model off'

    script = Script(lists=[pick(CLEAR)], choices=[], texts=[])
    await model_command(context, ['decision'], console=QUIET, runners=script.runners)
    assert context.settings.decision_model is None

    script = Script(lists=[MenuResult(cancelled=True)], choices=[], texts=[])
    assert await model_command(context, ['decision'], console=QUIET, runners=script.runners) == 'No changes.'


async def test_custom_decision_model_opens_its_model_settings(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    script = Script(
        lists=[pick(CUSTOM), pick('base_url'), MenuResult(cancelled=True)],
        choices=[],
        texts=[typed(' system-one@lab:my-model '), typed('https://decisions.example.com/v1')],
    )
    await model_command(context, ['decision'], console=QUIET, runners=script.runners)
    assert context.settings.decision_model == 'system-one@lab:my-model'
    assert context.store.model_settings('system-one@lab:my-model')['base_url'] == 'https://decisions.example.com/v1'

    assert labels(build_decision_menu(context))[0] == 'system-one@lab:my-model (current)'

    shown: list[TextInput] = []

    def cancel_text(widget: TextInput) -> TextInputResult:
        shown.append(widget)
        return TextInputResult(cancelled=True)

    script = Script(lists=[pick(CUSTOM)], choices=[], texts=[])
    runners = replace(script.runners, run_text=cancel_text)
    assert await model_command(context, ['decision'], console=QUIET, runners=runners) == 'No changes.'
    validator = shown[0]._validator  # pyright: ignore[reportPrivateUsage]
    assert validator is not None
    assert validator('typesafe:jev-latest') is None
    assert validator('openai:gpt-5') is not None


async def test_model_picker_opens_the_decision_menu(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    picker = build_model_picker(context)
    row = next(item for item in picker._items if item.value is ModelPickerAction.DECISION)  # pyright: ignore[reportPrivateUsage]
    assert row.label == 'Decision model (none)...'
    assert 'turn it off' in picker._preview_text(row)  # pyright: ignore[reportPrivateUsage]

    script = Script(lists=[pick(ModelPickerAction.DECISION), pick('typesafe:jev-latest')], choices=[], texts=[])
    await model_command(context, [], console=QUIET, runners=script.runners)
    assert context.settings.decision_model == 'typesafe:jev-latest'
    assert 'Decision model (typesafe:jev-latest)...' in labels(build_model_picker(context))
