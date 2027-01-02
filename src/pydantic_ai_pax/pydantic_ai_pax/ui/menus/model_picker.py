"""`/model`: select, add, delete, duplicate, or configure models, and create, edit, rename, or delete fallback chains."""

from dataclasses import dataclass
from enum import Enum
from functools import partial

from anyio import to_thread
from rich.console import Console
from termflow.tui import MenuBuilder, MenuItem
from termflow.tui.menu import Menu, MenuResult
from termflow.tui.terminal import terminal_size

from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.commands import set_completions
from pydantic_ai_pax.config.model_references import MODEL_PREFERENCES, request_overrides
from pydantic_ai_pax.models.chains import chain_name
from pydantic_ai_pax.models.profiles import is_pooled, same_account
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, Option, SettingsMenu
from pydantic_ai_pax.runtime.model_cooldowns import ModelCooldowns
from pydantic_ai_pax.ui.control_hints import fit_hints
from pydantic_ai_pax.ui.menus.chain_menu import ChainChange, chain_details, edit_chain, rename_chain
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs, preview_width, wrap
from pydantic_ai_pax.ui.menus.field_menu import TERMINAL, RowHandlers, Runners, first_error, shown
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, run_worker
from pydantic_ai_pax.ui.menus.model_identity import DISPLAY_LABEL_ROW, display_label, new_model_id_problem
from pydantic_ai_pax.ui.menus.slash_search import SEARCH_HINT, slash_search
from pydantic_ai_pax.ui.rendering.rendering import markdown_style
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text


class ModelPickerAction(Enum):
    """Actions distinct from saved model names."""

    ADD = 'add'
    DECISION = 'decision'
    NEW_CHAIN = 'new chain'


@dataclass(frozen=True, kw_only=True)
class DeleteModel:
    """Request confirmation before deleting a saved model."""

    name: str


@dataclass(frozen=True, kw_only=True)
class EditChain:
    """`Ctrl+E` on a chain: change its models and their order."""

    name: str
    """The chain's `NAME`, without `chain:`."""


@dataclass(frozen=True, kw_only=True)
class RenameChain:
    """`Ctrl+R` on a chain: give it another name."""

    name: str
    """The chain's `NAME`, without `chain:`."""


@dataclass(frozen=True, kw_only=True)
class EditModelSettings:
    """`Ctrl+E` on an ordinary model: open its settings."""

    name: str


@dataclass(frozen=True, kw_only=True)
class EditDisplayLabel:
    """`Ctrl+R` on an ordinary model: edit only its display label."""

    name: str


@dataclass(frozen=True, kw_only=True)
class DuplicateModel:
    """`Ctrl+Y` on an ordinary model: copy its saved settings to a new model."""

    name: str


MODEL_SUBCOMMANDS = ('add', 'decision', 'settings', 'chains')
"""`/model` subcommands; model names normally start with `PROVIDER:`, so none is called like one."""

_USAGE = (
    'Usage: /model [NAME] | /model add [NAME] | /model decision [NAME|off] | /model settings [NAME] | /model chains'
)
_DELETE_DETAILS = (
    'Remove this saved model and its\nper-model settings.\n\nProvider credentials are kept.\nThis cannot be undone.'
)
_HINTS = (
    'Enter select',
    'Ctrl+E settings/edit chain',
    'Ctrl+R label/rename chain',
    'Ctrl+Y duplicate',
    'Ctrl+D/Del delete',
)


def model_completions(context: CommandContext, args: list[str]) -> list[str]:
    """Read the saved list on each completion so changes appear immediately."""
    if len(args) <= 1:
        return [*MODEL_SUBCOMMANDS, *context.models()]
    if len(args) == 2 and args[0] == 'add':
        return list(set_completions(['model', args[1]], plugin_models=context.plugin_models()))
    if len(args) == 2 and args[0] == 'settings':
        return context.models()
    return []


def _configured(name: str) -> str:
    return f'chain:{name} is set in the models.chains setting; change it there.'


_SAVED_DEFAULT = 'This is your saved default model. Choose another with /set model first.'


def _protected_models(context: CommandContext) -> dict[str, str]:
    """Explain why the current model, saved model preferences, and chains the settings set cannot be deleted."""
    protected = {f'chain:{name}': _configured(name) for name in context.settings.chains}
    overrides = context.store.overrides()
    # The saved default comes last, so its reason wins.
    for key in reversed(MODEL_PREFERENCES):
        if isinstance(model := overrides.get(key), str):
            protected[model] = (
                _SAVED_DEFAULT if key == 'model' else f'{key} uses this model. Change it with /set {key} first.'
            )
    if context.settings.model is not None:
        protected[context.settings.model] = 'Select another model before deleting the current model.'
    return protected


def build_model_picker(context: CommandContext, *, message: str = '', focus: object = None) -> Menu:
    """List saved models, then fallback chains, with routes to add, select, edit, and delete them.

    The cursor starts on `focus` when it is a row's value, else on the current model.
    """
    names = context.models()
    chains = context.chains()
    current = context.settings.model
    protected = _protected_models(context)

    def row(name: str) -> MenuItem:
        return MenuItem(f'{display_label(context.store, name)}{_status(context, name, protected, chains)}', value=name)

    items = [row(name) for name in names if chain_name(name) is None]
    items.append(MenuItem('Add a model...', value=ModelPickerAction.ADD))
    decision = terminal_text(context.settings.decision_model or 'none', keep='')
    items.append(MenuItem(f'Decision model ({decision})...', value=ModelPickerAction.DECISION))
    items.append(MenuItem('Fallback chains', disabled=True))
    items += [row(name) for name in names if chain_name(name) is not None]
    items.append(MenuItem('New fallback chain...', value=ModelPickerAction.NEW_CHAIN))
    if message:
        items.append(MenuItem(message, disabled=True))

    # Headings and the status row have no value, so neither `None` target can land on them.
    rows = [(index, item.value) for index, item in enumerate(items) if not item.disabled]
    initial = next((index for target in (focus, current) for index, value in rows if value == target), 0)
    builder = (
        MenuBuilder('Select model')
        .style(markdown_style())
        .items(items)
        .initial_index(initial)
        .preview(partial(_picker_preview, chains=chains, protected=protected, cooldowns=context.cooldowns))
    )
    hotkeys = {
        'ctrl-d': _delete_key,
        'delete': _delete_key,
        'ctrl-e': partial(_edit_key, EditChain, EditModelSettings),
        'ctrl-r': partial(_edit_key, RenameChain, EditDisplayLabel),
        'ctrl-y': _duplicate_key,
    }
    footer = fit_hints(_HINTS, width=terminal_size()[0] - 1 - len(SEARCH_HINT), last='Esc close')
    return slash_search(builder, footer=footer, key_source=menu_key, hotkeys=hotkeys)


def _cooldown_label(cooldowns: ModelCooldowns | None, name: str, chains: dict[str, list[str]]) -> str | None:
    """The quota cooldown of a model, or of a chain whose every model is in one."""
    if cooldowns is None:
        return None
    chain = chain_name(name)
    return cooldowns.status_label(*([name] if chain is None else chains.get(chain, [])))


def _status(context: CommandContext, name: str, protected: dict[str, str], chains: dict[str, list[str]]) -> str:
    tags: list[str] = []
    if name == context.settings.model:
        tags.append('current')
    elif chain_name(name) in context.settings.chains:
        tags.append('settings')
    elif name in protected:
        tags.append('saved default' if protected[name] == _SAVED_DEFAULT else 'in use')
    if (cooldown := _cooldown_label(context.cooldowns, name, chains)) is not None:
        tags.append(cooldown)
    return f' ({", ".join(tags)})' if tags else ''


def _delete_key(menu: Menu, item: MenuItem) -> MenuResult | None:
    if not item.disabled and isinstance(item.value, str):
        return MenuResult(item=MenuItem(item.label, value=DeleteModel(name=item.value)))
    return None


def _duplicate_key(menu: Menu, item: MenuItem) -> MenuResult | None:
    if item.disabled or not isinstance(item.value, str) or chain_name(item.value) is not None or is_pooled(item.value):
        return None
    return MenuResult(item=MenuItem(item.label, value=DuplicateModel(name=item.value)))


def _edit_key(
    chain_action: type[EditChain] | type[RenameChain],
    model_action: type[EditModelSettings] | type[EditDisplayLabel],
    menu: Menu,
    item: MenuItem,
) -> MenuResult | None:
    if item.disabled or not isinstance(item.value, str):
        return None
    chain = chain_name(item.value)
    if chain is not None:
        value: EditChain | RenameChain | EditModelSettings | EditDisplayLabel = chain_action(name=chain)
    else:
        value = model_action(name=item.value)
    return MenuResult(item=MenuItem(item.label, value=value))


def _picker_preview(
    item: MenuItem,
    *,
    chains: dict[str, list[str]],
    protected: dict[str, str],
    cooldowns: ModelCooldowns | None = None,
) -> str:
    return '\n'.join(
        wrap(_picker_details(item, chains=chains, protected=protected, cooldowns=cooldowns), preview_width())
    )


def _picker_details(
    item: MenuItem,
    *,
    chains: dict[str, list[str]],
    protected: dict[str, str],
    cooldowns: ModelCooldowns | None = None,
) -> str:
    if item.disabled:
        return item.label
    if isinstance(item.value, str):
        deletion = (
            protected.get(item.value) or 'Ctrl+D or Delete removes this model and its settings after confirmation.'
        )
        cooldown_note = ''
        if (label := _cooldown_label(cooldowns, item.value, chains)) is not None:
            cooldown_note = f'\n\nWarning: {label}.'
        if (chain := chain_name(item.value)) is not None:
            lines = [item.value, '', *chain_details(chains.get(chain)), '', 'Enter selects this chain.']
            lines += ['Ctrl+E changes its models, Ctrl+R renames it.', '', deletion]
            return '\n'.join(lines) + cooldown_note
        copy_hint = '' if is_pooled(item.value) else '\nCtrl+Y copies its settings to a new model.'
        return f'{item.label}{cooldown_note}\n\nEnter selects this model for the next prompt.\n\nCtrl+E opens /model settings.\nCtrl+R changes its display label.{copy_hint}\n\n{deletion}'
    if item.value is ModelPickerAction.NEW_CHAIN:
        return 'Create a fallback chain: models tried in order, each taking over when the one before it fails.'
    if item.value is ModelPickerAction.DECISION:
        return 'Pick the decision model that smart_search, relevance compaction, and system_one use, or turn it off.'
    return 'Browse providers or add a custom model by its provider model ID.'


def _chain_action(context: CommandContext, value: object, runners: Runners) -> ChainChange | None:
    """Run the chain editor a picker row asked for; raises `ValueError` with why it changed nothing."""
    if isinstance(value, EditChain | RenameChain) and value.name in context.settings.chains:
        raise ValueError(_configured(value.name))
    if isinstance(value, RenameChain):
        if f'chain:{value.name}' in _protected_models(context):
            raise ValueError(f'Select another model before renaming chain:{value.name}.')
        return rename_chain(context, value.name, runners)
    return edit_chain(context, value.name if isinstance(value, EditChain) else None, runners)


def _run_model_picker(
    context: CommandContext, *, runners: Runners, focus: object = None
) -> tuple[MenuResult, list[str]]:
    messages: list[str] = []
    message = ''
    while True:
        result = runners.run_list(build_model_picker(context, message=message, focus=focus))
        value = None if result.cancelled or result.item is None else result.item.value
        if value is ModelPickerAction.NEW_CHAIN or isinstance(value, EditChain | RenameChain):
            try:
                change = _chain_action(context, value, runners)
            except ValueError as exc:
                message = str(exc)
                continue
            if change is None:
                message = ''
                continue
            message = change.message
            messages.append(message)
            focus = f'chain:{change.name}'
            continue
        if not isinstance(value, DeleteModel):
            return result, messages
        message = _confirm_delete(context, value.name, runners, message=message, messages=messages)


def _confirm_delete(context: CommandContext, name: str, runners: Runners, *, message: str, messages: list[str]) -> str:
    """Delete a saved model once confirmed, recording it in `messages`; the picker's next notice, `message` when kept."""
    if reason := _protected_models(context).get(name):
        return reason
    confirmation = runners.run_choice(
        MenuBuilder(f'Delete {name}?')
        .style(markdown_style())
        .items([MenuItem('Keep model', value=False), MenuItem('Delete model', value=True)])
        .preview(lambda item: _DELETE_DETAILS)
        .footer_hint('Enter select - Esc keep model')
        .key_source(menu_key)
        .build()
    )
    if not confirmation.cancelled and confirmation.item is not None and confirmation.item.value is True:
        removed, message = _remove(context, name)
        if removed:
            messages.append(message)
    return message


def _remove(context: CommandContext, name: str) -> tuple[bool, str]:
    """Delete a saved model and its settings unless another session just saved a preference naming it; what to say."""
    if not context.store.remove_model(name=name):
        return False, f'Kept {name}: a saved model setting now uses it.'
    return True, f'Deleted {name}.'


async def model_command(
    context: CommandContext, args: list[str], *, console: Console, runners: Runners = TERMINAL
) -> str:
    """Select a model by name or through the picker, or run the `add`, `decision`, `settings`, and `chains` subcommands.

    A name not yet in the saved list is added; an unknown model fails on the next request. `console` is
    the shell's, which a provider sign-in from `/model add` prints through.
    """
    if args[:1] == ['settings']:
        from pydantic_ai_pax.ui.menus.model_menu import model_settings_command

        return await model_settings_command(context, args[1:], runners=runners)
    if args[:1] == ['decision']:
        from pydantic_ai_pax.ui.menus.decision_menu import decision_command

        return await decision_command(context, args[1:], runners=runners)
    if args == ['add']:
        from pydantic_ai_pax.ui.menus.model_menu import open_add_model_menu

        return await open_add_model_menu(context, console=console, runners=runners)
    focus: object = None
    if args[:1] == ['chains']:
        focus = _chains_focus(context, args[1:])
        args = []
    if args[:1] == ['add']:
        args = args[1:]
    if len(args) > 1:
        raise ValueError(_USAGE)
    if args:
        return context.set_setting(['model', args[0]])
    messages: list[str] = []
    while True:
        result, changes = await run_worker(lambda: _run_model_picker(context, runners=runners, focus=focus))
        messages += changes
        value = None if result.cancelled or result.item is None else result.item.value
        if (edited := await _edited_model(context, value, runners)) is not None:
            focus, more = edited
            messages += more
            continue
        messages += await _selection(context, value, console=console, runners=runners)
        return '\n'.join(messages) or 'No changes.'


async def _edited_model(context: CommandContext, value: object, runners: Runners) -> tuple[str, list[str]] | None:
    """Run a picker edit or duplicate request, returning the next focus and its messages."""
    if isinstance(value, (EditModelSettings, EditDisplayLabel)):
        return await _edit_model(context, value, runners)
    if isinstance(value, DuplicateModel):
        return await _duplicate_model(context, value, runners)
    return None


async def _edit_model(
    context: CommandContext, request: EditModelSettings | EditDisplayLabel, runners: Runners
) -> tuple[str, list[str]]:
    from pydantic_ai_pax.ui.menus.model_menu import ModelSettingsSource, edit_model_settings

    if isinstance(request, EditModelSettings):
        return request.name, await edit_model_settings(context, request.name, runners)
    source = ModelSettingsSource(context.store, request.name)
    row = DISPLAY_LABEL_ROW
    label = await TerminalDialogs(runners).text(
        title=f'Display label - {request.name}',
        label='Display label',
        initial=await to_thread.run_sync(source.current, row),
        check=lambda text: source.problem(row, text),
        description='Changes the label in menus. Requests still use the provider model ID. Leave empty to use the ID.',
    )
    return request.name, [] if label is None else [await to_thread.run_sync(source.apply, row, label)]


async def _duplicate_model(context: CommandContext, request: DuplicateModel, runners: Runners) -> tuple[str, list[str]]:
    """Copy a saved model's settings to a new model, then open the copy's settings editor.

    Cancelling the name prompt, or a name another session took first, creates nothing and
    leaves the source selected. Deletion protection never blocks copying a model.
    """
    from pydantic_ai_pax.ui.menus.model_menu import edit_model_settings

    def problem(text: str) -> str | None:
        if issue := new_model_id_problem(context.store, text, validate=partial(context.validate, _MODEL)):
            return issue
        if is_pooled(request.name) or is_pooled(text):
            return (
                f'Cannot duplicate {request.name!r} as {text!r}: duplicating cannot copy or create a pooled (@*) model.'
            )
        if not same_account(request.name, text):
            prefix = request.name.partition(':')[0]
            return (
                f"A copy keeps the source provider and account, so name it with the '{prefix}:' prefix. "
                'To use another provider or account, add the model by hand.'
            )
        return None

    name = await TerminalDialogs(runners).text(
        title=f'Duplicate model - {request.name}',
        label='New model ID',
        check=problem,
        description='The copy gets every saved setting of the source model, then opens for editing.',
    )
    if not name:
        return request.name, []
    if error := await to_thread.run_sync(problem, name):
        return request.name, [error]
    try:
        await to_thread.run_sync(
            partial(
                context.store.duplicate_model,
                source=request.name,
                name=name,
                live_models=context.live_model_references(),
            )
        )
    except ValueError as exc:
        return request.name, [str(exc)]
    edited = await edit_model_settings(context, name, runners)
    return name, [f'Duplicated {request.name} as {name}.', *edited]


async def _selection(context: CommandContext, value: object, *, console: Console, runners: Runners) -> list[str]:
    if value is ModelPickerAction.ADD:
        from pydantic_ai_pax.ui.menus.model_menu import open_add_model_menu

        return [await open_add_model_menu(context, console=console, runners=runners)]
    if value is ModelPickerAction.DECISION:
        from pydantic_ai_pax.ui.menus.decision_menu import open_decision_menu

        return [await open_decision_menu(context, runners=runners)]
    return [context.set_setting(['model', value])] if isinstance(value, str) else []


def _chains_focus(context: CommandContext, rest: list[str]) -> object:
    """`/model chains` opens the picker on its fallback chains: the first one, or the row that creates one."""
    if rest:
        raise ValueError('Usage: /model chains. Create, edit, rename, and delete fallback chains in its picker.')
    chains = [name for name in context.models() if chain_name(name) is not None]
    return chains[0] if chains else ModelPickerAction.NEW_CHAIN


_MODEL = 'model'
_ADD = 'add'
_REMOVE = 'remove'
_ROWS = (_MODEL, _ADD, _REMOVE)
"""`/model`'s menu rows that are not saved models; a model named like one gets no row of its own."""


class ModelsSource:
    """`/model`'s list as a menu's rows: the model for the next prompt, each saved model and chain, add, and remove.

    Only the first row takes a value. A saved model's row opens its settings and shows its saved overrides.
    """

    title = 'Models'

    def __init__(self, context: CommandContext) -> None:
        """Selections go through `context`, as `/model NAME` does."""
        self._context = context

    def rows(self) -> list[FieldRow]:
        """The model row, the saved models, the add and remove rows, then the fallback chains."""
        names = self._context.models()
        chains = self._context.chains()
        protected = _protected_models(self._context)

        def saved(name: str) -> FieldRow:
            chain = chain_name(name)
            return FieldRow(
                key=name,
                label=display_label(self._context.store, name),
                description='' if chain is None else ' '.join(chain_details(chains.get(chain))),
                default='',
                note=_status(self._context, name, protected, chains).strip(' ()'),
            )

        listed = _saved(names)
        return [
            FieldRow(
                key=_MODEL,
                label='Model for the next prompt',
                description='Selected as /model NAME selects it: the session switches now and keeps it as the default.',
                default=shown(None),
                choices=tuple(names),
            ),
            *(saved(name) for name in listed if chain_name(name) is None),
            FieldRow(
                key=_ADD, label='Add a model', description='Browse providers or add a custom model by ID.', default=''
            ),
            FieldRow(
                key=_REMOVE, label='Remove a model', description='Forget a saved model and its settings.', default=''
            ),
            *(saved(name) for name in listed if chain_name(name) is not None),
        ]

    def current(self, row: FieldRow) -> str:
        """The selected model, the settings a saved model overrides, or nothing for the add and remove rows."""
        from pydantic_ai_pax.ui.menus.model_menu import setting_label

        if row.key == _MODEL:
            return shown(self._context.settings.model)
        if row.key in (_ADD, _REMOVE):
            return ''
        overrides = request_overrides(self._context.store.model_settings(row.key))
        return ', '.join(setting_label(key) for key in overrides) or 'Defaults'

    def problem(self, row: FieldRow, text: str) -> str | None:
        """Why `/model TEXT` would be refused, or `None`; the add and remove rows take no text."""
        if row.key != _MODEL:
            return f'{row.label} takes no value; choose it instead.'
        try:
            self._context.validate(_MODEL, text)
        except ValueError as exc:
            return first_error(exc)
        return None

    def apply(self, row: FieldRow, raw: str) -> str:
        """Select `raw` for the next prompt, exactly as `/model RAW` does."""
        return self._context.set_setting([_MODEL, raw])

    def reset(self, row: FieldRow) -> str:
        """Forget the saved default model, as `/set` does; the other rows hold nothing to reset."""
        if row.key != _MODEL:
            return f'{row.label} has nothing to reset.'
        return self._context.reset_setting(_MODEL)


def _saved(names: list[str]) -> list[str]:
    return [name for name in names if name not in _ROWS]


def models_menu(context: CommandContext) -> SettingsMenu:
    """Bare `/model`'s menu, which the web UI shows: each saved model's row opens `/model settings NAME`'s menu."""
    from pydantic_ai_pax.ui.menus.model_menu import add_model

    source = ModelsSource(context)
    return SettingsMenu(
        source=source,
        actions={_ADD: partial(add_model, context), _REMOVE: partial(remove_model, context)},
        menus=RowHandlers(source, lambda name: partial(_settings_menu, context, name), lambda key: key not in _ROWS),
    )


def _settings_menu(context: CommandContext, name: str) -> SettingsMenu:
    from pydantic_ai_pax.ui.menus.model_menu import model_settings_menu

    return model_settings_menu(context.store, name, settings_as=context.settings_model(name))


async def remove_model(context: CommandContext, dialogs: Dialogs) -> list[str]:
    """Delete a saved model or chain after confirming, as `Ctrl+D` in the `/model` picker does."""
    names = await to_thread.run_sync(context.models)
    protected = await to_thread.run_sync(_protected_models, context)
    name = await dialogs.choose(
        title='Remove a model',
        options=[
            Option(value=name, label=display_label(context.store, name), description=protected.get(name, ''))
            for name in names
        ],
        description='Removes a saved model or fallback chain and its settings.',
    )
    if name is None:
        return []
    if reason := protected.get(name):
        return [reason]
    if not await dialogs.confirm(
        title=f'Delete {name}?', yes='Delete model', no='Keep model', description=_DELETE_DETAILS
    ):
        return []
    _, message = await to_thread.run_sync(_remove, context, name)
    return [message]
