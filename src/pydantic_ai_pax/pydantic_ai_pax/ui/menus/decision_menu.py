"""`/model decision`: pick, type, or clear the `run.decision_model` setting."""

from dataclasses import dataclass
from functools import partial

from termflow.tui import MenuBuilder, MenuItem, TextInputBuilder
from termflow.tui.menu import Menu

from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.models.decision_model import DECISION_MODEL
from pydantic_ai_pax.ui.menus.dialogs import run_settings_menu
from pydantic_ai_pax.ui.menus.field_menu import TERMINAL, Runners, first_error
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, run_worker
from pydantic_ai_pax.ui.menus.slash_search import slash_search
from pydantic_ai_pax.ui.rendering.rendering import markdown_style
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

PRESETS: tuple[tuple[str, str], ...] = (
    ('typesafe:jev-latest', 'TypeSafe Jev (latest). Needs the typesafe extra and reads TYPESAFE_API_KEY.'),
    ('typesafe:jev-preview', 'TypeSafe Jev (preview). Needs the typesafe extra and reads TYPESAFE_API_KEY.'),
    ('system-one:nimble', 'System One Nimble. Set its base_url and api_key in /model settings.'),
    ('system-one:clm-latest', 'System One CLM (latest). Set its base_url and api_key in /model settings.'),
)
"""Decision models the menu offers by name, with the text its preview shows."""

CUSTOM = '__decision_custom__'
CLEAR = '__decision_clear__'


@dataclass(frozen=True)
class _Choice:
    message: str
    custom: str | None = None
    """A typed model name, whose `/model settings` open next so its `base_url` and `api_key` can be set."""


def build_decision_menu(context: CommandContext) -> Menu:
    """The list of preset decision models, a custom entry, and, while one is set, an entry that clears it."""
    current = context.settings.decision_model
    presets = list(PRESETS)
    if current is not None and current not in dict(presets):
        presets.insert(0, (current, 'The decision model set now.'))
    descriptions = dict(presets)
    # A saved name can come from an approved project file, so its control characters are made inert.
    items = [
        MenuItem(terminal_text(f'{name} (current)' if name == current else name, keep=''), value=name)
        for name, _ in presets
    ]
    items.append(MenuItem('Custom decision model...', value=CUSTOM))
    descriptions[CUSTOM] = 'Type a system-one: or typesafe: model name, then set its base_url and api_key.'
    if current is not None:
        items.append(MenuItem('Turn the decision model off', value=CLEAR))
        descriptions[CLEAR] = 'Unset run.decision_model, which turns off the features that use it.'
    builder = (
        MenuBuilder('Decision model')
        .style(markdown_style())
        .items(items)
        .initial_index(next((index for index, (name, _) in enumerate(presets) if name == current), 0))
        .preview(lambda item: descriptions.get(str(item.value), ''))
    )
    return slash_search(builder, footer='Enter select - Esc close', key_source=menu_key)


def _pick(context: CommandContext, runners: Runners) -> _Choice | None:
    result = runners.run_list(build_decision_menu(context))
    if result.cancelled or result.item is None or not isinstance(result.item.value, str):
        return None
    choice = result.item.value
    if choice == CLEAR:
        return _Choice(message=context.reset_setting(DECISION_MODEL))
    if choice == context.settings.decision_model:
        # Picking the current one saves nothing, so a value a project file set stays the project's.
        return None
    if choice != CUSTOM:
        return _Choice(message=context.set_setting([DECISION_MODEL, choice]))
    typed = runners.run_text(
        TextInputBuilder('Custom decision model')
        .style(markdown_style())
        .prompt('Model: ')
        .initial(terminal_text(context.settings.decision_model or 'system-one:', keep=''))
        .validator(lambda text: _problem(context, text.strip()))
        .footer_hint('Enter next - Esc close')
        .key_source(menu_key)
        .build()
    )
    if typed.cancelled or typed.value is None:
        return None
    name = typed.value.strip()
    return _Choice(message=context.set_setting([DECISION_MODEL, name]), custom=name)


def _problem(context: CommandContext, text: str) -> str | None:
    try:
        context.validate(DECISION_MODEL, text)
    except ValueError as exc:
        return first_error(exc)
    return None


async def open_decision_menu(context: CommandContext, *, runners: Runners = TERMINAL) -> str:
    """Pick the decision model; a custom one then opens its `/model settings`."""
    choice = await run_worker(partial(_pick, context, runners))
    if choice is None:
        return 'No changes.'
    messages = [choice.message]
    if choice.custom is not None:
        from pydantic_ai_pax.ui.menus.model_menu import model_settings_menu

        menu = model_settings_menu(context.store, choice.custom, settings_as=context.settings_model(choice.custom))
        messages += await run_settings_menu(menu, runners)
    return '\n'.join(messages)


async def decision_command(context: CommandContext, args: list[str], *, runners: Runners = TERMINAL) -> str:
    """`/model decision` opens the menu, `/model decision NAME` sets the model, and `/model decision off` clears it."""
    if len(args) > 1:
        raise ValueError('Usage: /model decision [NAME|off]')
    if not args:
        return await open_decision_menu(context, runners=runners)
    if args[0] == 'off':
        return context.reset_setting(DECISION_MODEL)
    return context.set_setting([DECISION_MODEL, args[0]])
