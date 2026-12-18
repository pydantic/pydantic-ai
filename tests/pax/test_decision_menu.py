"""`/model decision`, which picks the `run.decision_model` setting.

These drive the menus with scripted runners or scripted keys, since they read the terminal and send no model request
a cassette could record.
"""

import io
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from termflow.tui.keys import Key
from termflow.tui.menu import MenuResult

from pydantic_ai_pax.ui.menus.decision_menu import CLEAR, CUSTOM, build_decision_menu, open_decision_menu
from pydantic_ai_pax.ui.menus.model_picker import ModelPickerAction, build_model_picker, model_command
from tests.pax.menu_script import QUIET, Script, make_context, pick, typed


def feed(monkeypatch: pytest.MonkeyPatch, module: str, *keys: str) -> io.StringIO:
    """Answer the menus in `module` with `keys`, then Esc, and capture what they paint."""
    remaining: Iterator[str] = iter(keys)
    monkeypatch.setattr(f'pydantic_ai_pax.ui.menus.{module}.menu_key', lambda: next(remaining, Key.ESCAPE))
    output = io.StringIO()
    monkeypatch.setattr('sys.stdout', output)
    monkeypatch.setenv('COLUMNS', '120')
    monkeypatch.setenv('LINES', '30')
    return output


async def test_model_decision_sets_and_clears_the_setting_by_name(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)

    assert 'run.decision_model' in await model_command(context, ['decision', 'system-one:nimble'], console=QUIET)
    assert context.settings.decision_model == 'system-one:nimble'
    assert context.store.load().decision_model == 'system-one:nimble'
    assert applied == ['run.decision_model']

    await model_command(context, ['decision', 'off'], console=QUIET)
    assert context.settings.decision_model is None
    assert context.store.load().decision_model is None

    with pytest.raises(ValueError, match='Usage: /model decision'):
        await model_command(context, ['decision', 'a', 'b'], console=QUIET)
    with pytest.raises(ValueError, match='String should match pattern'):
        await model_command(context, ['decision', 'openai:gpt-5'], console=QUIET)
    assert context.settings.decision_model is None


async def test_a_typesafe_decision_model_needs_its_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the `typesafe` extra the name is refused before it is saved, as `/model` refuses a chat model."""
    monkeypatch.setitem(sys.modules, 'typesafe_sdk', None)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.providers.typesafe', raising=False)
    context, applied = make_context(tmp_path)
    with pytest.raises(ValueError, match='the `typesafe` extra is not installed'):
        await model_command(context, ['decision', 'typesafe:jev-latest'], console=QUIET)
    assert context.store.load().decision_model is None and applied == []
    with pytest.raises(ValueError) as error:
        await model_command(context, ['decision', 'typesafe:\x1b]0;spoof\x07'], console=QUIET)
    assert '\x1b' not in str(error.value) and '\\x1b]0;spoof\\x07' in str(error.value)


async def test_a_typesafe_decision_model_is_saved_with_its_extra(tmp_path: Path) -> None:
    pytest.importorskip('typesafe_sdk', reason='needs the `typesafe` extra')
    context, _ = make_context(tmp_path)
    await model_command(context, ['decision', 'typesafe:jev-latest'], console=QUIET)
    assert context.store.load().decision_model == 'typesafe:jev-latest'


async def test_model_decision_menu_picks_a_preset_and_turns_it_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, applied = make_context(tmp_path)
    script = Script(lists=[pick('system-one:nimble')], choices=[], texts=[])
    assert 'run.decision_model' in await model_command(context, ['decision'], console=QUIET, runners=script.runners)
    assert context.settings.decision_model == 'system-one:nimble'

    output = feed(monkeypatch, 'decision_menu')
    assert build_decision_menu(context).run().cancelled
    painted = output.getvalue()
    for label in ('typesafe:jev-latest', 'system-one:nimble (current)', 'Custom decision model...'):
        assert label in painted
    assert 'Turn the decision model off' in painted
    assert 'System One Nimble' in painted, 'the current preset is highlighted'

    applied.clear()
    script = Script(lists=[pick('system-one:nimble')], choices=[], texts=[])
    assert await model_command(context, ['decision'], console=QUIET, runners=script.runners) == 'No changes.'
    assert applied == []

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


async def test_a_custom_name_is_checked_as_it_is_typed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    custom_row = [Key.DOWN] * 4 + [Key.ENTER]
    erase = [Key.BACKSPACE] * len('system-one:')
    output = feed(monkeypatch, 'decision_menu', *custom_row, *erase, *'openai:gpt-5', Key.ENTER)
    assert await open_decision_menu(context) == 'No changes.'
    assert 'String should match pattern' in output.getvalue()
    assert context.store.load().decision_model is None


async def test_a_saved_name_is_shown_inert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A name from an approved project file reaches the menus, so its control characters are not sent raw."""
    context, _ = make_context(tmp_path)
    context.set_setting(['run.decision_model', 'system-one:\x1b]0;spoof\x07'])
    output = feed(monkeypatch, 'decision_menu')
    build_decision_menu(context).run()
    output_picker = feed(monkeypatch, 'model_picker')
    build_model_picker(context).run()
    for painted in (output.getvalue(), output_picker.getvalue()):
        assert '\x1b]0;spoof' not in painted and '\\x1b]0;spoof\\x07' in painted


async def test_model_picker_opens_the_decision_menu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    output = feed(monkeypatch, 'model_picker', '/', *'Decision')
    build_model_picker(context).run()
    assert 'Decision model (none)...' in output.getvalue()
    assert 'compaction, and system_one' in output.getvalue()

    script = Script(lists=[pick(ModelPickerAction.DECISION), pick('system-one:nimble')], choices=[], texts=[])
    await model_command(context, [], console=QUIET, runners=script.runners)
    assert context.settings.decision_model == 'system-one:nimble'


async def test_a_valid_typed_name_is_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    feed(monkeypatch, 'decision_menu', *[Key.DOWN] * 4, Key.ENTER, *'my-model', Key.ENTER)
    for module in ('dialogs', 'field_menu', 'model_menu'):
        monkeypatch.setattr(f'pydantic_ai_pax.ui.menus.{module}.menu_key', lambda: Key.ESCAPE)
    assert await open_decision_menu(context) == 'Saved run.decision_model. Applies at next start or /reload.'
    assert context.store.load().decision_model == 'system-one:my-model'
