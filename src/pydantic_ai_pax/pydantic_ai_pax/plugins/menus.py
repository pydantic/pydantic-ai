"""A plugin's settings menu, declared once and shown by the terminal or by the web UI.

`Plugin.settings_menu` returns a `SettingsMenu`: a `FieldSource` whose rows each edit one value,
and `actions` for rows that need more than a value, such as picking a `/keys` entry or signing in.
An action asks the user through `Dialogs`, which the terminal shows as full-screen widgets and the
web UI as dialogs in the page, so one declaration serves both.
"""

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field, is_dataclass
from enum import Enum
from types import NoneType, UnionType
from typing import Annotated, Generic, Literal, Protocol, TypeVar, Union, get_args, get_origin, is_typeddict

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError
from pydantic_core import to_jsonable_python

__all__ = (
    'Action',
    'ChoicePreview',
    'CloseMenu',
    'Dialogs',
    'FieldRow',
    'FieldSource',
    'ModelFieldSource',
    'NOT_SET',
    'Option',
    'SettingsMenu',
)

_SettingsT = TypeVar('_SettingsT', bound=BaseModel)
_ModelT = TypeVar('_ModelT', bound=BaseModel)
_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)

NOT_SET = '(not set)'
"""Placeholder displayed for a field whose value is not set; the typed editor starts empty instead."""


class _SettingsHost(Protocol):
    """The `PluginHost` surface `ModelFieldSource` reads and writes settings through."""

    def settings(self, model: type[_ModelT], /) -> _ModelT: ...

    def save_settings(self, settings: BaseModel, /) -> None: ...


class ChoicePreview(Protocol):
    """Render a sample of `choice` for the terminal choice picker's right-hand panel, `width` cells wide."""

    def __call__(self, choice: str, /, *, width: int) -> str: ...


@dataclass(frozen=True, kw_only=True)
class FieldRow:
    """One editable field as the menu sees it."""

    key: str
    description: str
    default: str
    choices: tuple[str, ...] = ()
    label: str = ''
    choice_labels: Mapping[str, str] = field(default_factory=dict[str, str])
    allow_custom: bool = True
    secret: bool = False
    note: str = ''
    """Where the value comes from when not from the user; shown muted after the value."""
    preview: ChoicePreview | None = None
    """Renders a sample of each choice in the terminal choice picker."""
    button: str = ''
    """What the web UI's button for a row with an action says, such as `View…`.

    When empty, `Change…` for a row with a value or a secret, else `Open…`.
    """

    def display(self, value: str) -> str:
        """Label a choice without changing its stored or validated value."""
        return self.choice_labels.get(value, value)


class FieldSource(Protocol):
    """Where the rows come from and where edits go. Every method is synchronous and may block, so callers run it off the event loop."""

    @property
    def title(self) -> str:
        """Menu title."""
        ...

    def rows(self) -> Sequence[FieldRow]:
        """Every editable field, in display order."""
        ...

    def current(self, row: FieldRow) -> str:
        """The active value as the user would type it; the typed editor opens holding it unless it is the row's `default`."""
        ...

    def problem(self, row: FieldRow, text: str) -> str | None:
        """Why `text` is not valid for the row, or `None` when it is."""
        ...

    def apply(self, row: FieldRow, raw: str) -> str:
        """Save and apply a non-empty value; return the message to show."""
        ...

    def reset(self, row: FieldRow) -> str:
        """Forget the override; return the message to show."""
        ...


class ActionFieldSource:
    """The refusals of a `FieldSource` whose rows are all actions: none takes typed text or resets."""

    def problem(self, row: FieldRow, text: str) -> str | None:
        """Every row is chosen, not typed."""
        return f'{row.label} has no value to set; choose it instead.'

    def apply(self, row: FieldRow, raw: str) -> str:
        """Refuse typed text with `problem`."""
        raise ValueError(self.problem(row, raw))

    def reset(self, row: FieldRow) -> str:
        """Refuse a reset with `problem`."""
        raise ValueError(self.problem(row, ''))


def first_error(exc: ValueError) -> str:
    """The first validation message, which is all a one-line hint has room for."""
    return exc.errors()[0]['msg'] if isinstance(exc, ValidationError) else str(exc)


def _type_needs_json(annotation: object) -> bool:
    """Whether a single non-union, non-`Literal` annotation accepts a non-string JSON value."""
    if is_typeddict(annotation) or is_dataclass(annotation):
        return True
    target = get_origin(annotation) or annotation
    if not isinstance(target, type) or issubclass(target, (str, bytes)):
        return False
    if issubclass(target, Enum):
        return any(not isinstance(member.value, str) for member in target)
    return issubclass(target, (int, float, Sequence, Mapping, AbstractSet, BaseModel))


def _needs_json(annotation: object) -> bool:
    """Whether `annotation` accepts a non-string JSON value (`bool`, number, array, or object)."""
    origin = get_origin(annotation)
    if origin is Annotated:
        return _needs_json(get_args(annotation)[0])
    if origin in (Union, UnionType):
        return any(_needs_json(arg) for arg in get_args(annotation))
    if origin is Literal:
        return any(not isinstance(value, (str, NoneType)) for value in get_args(annotation))
    return _type_needs_json(annotation)


class ModelFieldSource(Generic[_SettingsT]):
    """A `FieldSource` backed by a Pydantic settings model, reading and saving through `PluginHost`.

    Handles `settings`, `current`, `problem`, `apply`, `reset`, and `bool`/JSON coercion automatically.
    Use directly with static or dynamic `rows`, or subclass to customize individual rows via `rows`,
    `current`, `parse`, `updated`, `apply`, `reset`, or `save`.
    """

    def __init__(
        self,
        host: _SettingsHost,
        model: type[_SettingsT],
        *,
        title: str,
        rows: Sequence[FieldRow] | Callable[[], Sequence[FieldRow]] = (),
    ) -> None:
        """Read and save `model` through `host`; `rows` may be a sequence or a zero-argument callable."""
        self._host = host
        self._model = model
        self.title = title
        self._rows = rows

    @property
    def settings(self) -> _SettingsT:
        """The saved settings, including edits made earlier in this menu."""
        return self._host.settings(self._model)

    def rows(self) -> Sequence[FieldRow]:
        """Every editable field, in display order."""
        return self._rows() if callable(self._rows) else self._rows

    def current(self, row: FieldRow) -> str:
        """The active value as the user would type it.

        Returns `row.default` for `None` when the model field defaults to `None` (otherwise `NOT_SET`),
        `(hidden)` for a non-`None` `secret=True` row, string values as-is, and all other values as JSON.
        """
        value: object = getattr(self.settings, row.key)
        if value is None:
            field_info = self._model.model_fields.get(row.key)
            return row.default if field_info is not None and field_info.default is None else NOT_SET
        if row.secret:
            return '(hidden)'
        jsonable = to_jsonable_python(value)
        if isinstance(jsonable, str):
            return jsonable
        return json.dumps(jsonable)

    def parse(self, row: FieldRow, raw: str) -> JsonValue:
        """Convert typed text `raw` into the JSON value for `row`, matching the model field's type."""
        field_info = self._model.model_fields.get(row.key)
        if field_info is None or not _needs_json(field_info.annotation):
            return raw
        try:
            parsed = _JSON.validate_json(raw)
        except ValidationError:
            return raw
        return raw if isinstance(parsed, str) else parsed

    def updated(self, row: FieldRow, raw: str) -> _SettingsT:
        """Validate the settings with `row` changed to `raw`, without saving."""
        current = self.settings
        data: dict[str, object] = {name: getattr(current, name) for name in current.model_fields_set}
        data[row.key] = self.parse(row, raw)
        return self._model.model_validate(data, by_name=True)

    def problem(self, row: FieldRow, text: str) -> str | None:
        """Validate against the whole settings model, as saving would."""
        try:
            self.updated(row, text)
        except ValueError as exc:
            return first_error(exc)
        return None

    def apply(self, row: FieldRow, raw: str) -> str:
        """Save immediately; the loader loads the plugin again when the menu closes."""
        self.save(self.updated(row, raw))
        return f'Saved {row.label or row.key}.'

    def reset(self, row: FieldRow) -> str:
        """Restore one option's default."""
        current = self.settings
        data: dict[str, object] = {name: getattr(current, name) for name in current.model_fields_set}
        data.pop(row.key, None)
        self.save(self._model.model_validate(data, by_name=True))
        return f'Reset {row.label or row.key}.'

    def save(self, settings: _SettingsT) -> None:
        """Persist `settings` to the plugin's declaration."""
        self._host.save_settings(settings)


@dataclass(frozen=True, kw_only=True)
class Option:
    """One answer `Dialogs.choose` offers."""

    value: str
    """What `choose` returns when this option is picked."""
    label: str
    description: str = ''
    """More about the option, beside the list in the terminal and under the label in the browser."""


class Dialogs(Protocol):
    """Ask the user things, wherever they opened the menu: the terminal, or the web UI.

    Every method waits for the answer. Backing out (Esc, or closing the dialog) returns `None` or
    `False`, never raises.
    """

    async def choose(
        self, *, title: str, options: Sequence[Option], current: str | None = None, description: str = ''
    ) -> str | None:
        """The picked option's `value`, or `None` when the user backed out. `current` is marked and starts selected."""
        ...

    async def text(
        self,
        *,
        title: str,
        label: str = 'Value',
        placeholder: str = '',
        initial: str = '',
        secret: bool = False,
        check: Callable[[str], str | None] | None = None,
        description: str = '',
        multiline: bool = False,
    ) -> str | None:
        """The typed text, stripped, or `None` when the user backed out.

        `secret` masks it. `check` says why non-empty text is not acceptable, or returns `None`;
        the dialog stays open until it accepts the text or the text is empty. `description` says
        more above the input, such as where to find the value, with a link to open. `multiline`
        takes text with line breaks, such as instructions, in a text editor; it is never masked.
        Without it, an `initial` of several lines is still edited over several lines where the
        surface can, as the web UI does.
        """
        ...

    async def confirm(self, *, title: str, yes: str, no: str, description: str = '') -> bool:
        """Whether the user picked `yes`; `no`, which starts selected, and backing out are `False`."""
        ...

    async def view(self, *, title: str, text: str) -> None:
        """Show `text`, read-only and scrollable, until the user closes it."""
        ...

    async def wait(
        self, *, title: str, description: str, task: Callable[[Callable[[str], None]], Awaitable[object]]
    ) -> bool:
        """Run `task` behind a waiting screen the user can cancel; whether it finished.

        `task` gets a `show` function whose latest text the screen shows, such as a sign-in link
        or code. The screen closes when `task` returns; cancelling it cancels `task`. `task`'s
        errors propagate.
        """
        ...


class CloseMenu(tuple[str, ...]):
    """The messages an action returns, as `CloseMenu(['Saved.'])`, when its menu should close once the action is done.

    For an action that starts what the menu is for. The terminal closes the menu the action's row is in and
    shows the messages; leaving a menu another opened returns to that one, as Esc does. The web UI shows the
    messages, as after any action. Being a sequence of the messages, it is what any other caller expects.
    """

    __slots__ = ()


Action = Callable[[Dialogs], Awaitable[Sequence[str]]]
"""What a row with more than a value to edit does when chosen: ask through `Dialogs`, save, and return messages to show.

Return them as a `CloseMenu` to close the menu as well.
"""


@dataclass(frozen=True, kw_only=True)
class SettingsMenu:
    """A plugin's settings menu: rows that edit a value each, and actions for rows that need more."""

    source: FieldSource
    actions: Mapping[str, Action] = field(default_factory=dict[str, Action])
    """Row key to what choosing that row does, instead of editing its value.

    Looked up each time a row is chosen, like `menus`.
    """
    menus: 'Mapping[str, Callable[[], SettingsMenu]]' = field(default_factory=dict[str, 'Callable[[], SettingsMenu]'])
    """Row key to the menu choosing that row opens, built when it opens; leaving it returns to this one.

    Looked up each time a row is chosen. A plain `dict` keeps the rows it was built with, so a row an action
    adds meanwhile opens its menu once this menu is built again; any other `Mapping` that follows the rows,
    computing its keys when read, gives that row its menu at once.
    """
    searchable: bool = True
    """Whether the terminal list can be filtered.

    Lists offering Space cycling use `/` to start search; printable keys then edit the query.
    Cycling requires multiple declared choices and no action/submenu mapping.
    Lists without eligible rows filter as you type and keep uppercase `R` for reset.
    Nonsearchable lists have no search and use lowercase `r` for reset.
    """
    on_open: Callable[[], Awaitable[Sequence[str]]] | None = None
    """Run when the menu opens, before its rows are read; returns lines to show, like an action.

    The terminal runs it once, as the menu opens; if it raises, the menu does not open. The web UI keeps
    no menu open between edits, so it runs it before each edit made through the menu, not when the page
    only shows the rows. A menu a row opens runs its own, after this one's.
    """
    on_close: Callable[[], Awaitable[Sequence[str]]] | None = None
    """Run when the menu closes, even after an action or edit failed; returns lines to show, like an action.

    The terminal runs it as the user leaves the menu; the web UI after each edit made through the menu,
    including one whose value the row rejected. After a failure its lines are not shown: the error is.
    """


async def while_open(menu: SettingsMenu, use: Callable[[], Awaitable[Sequence[str]]]) -> list[str]:
    """Run `use` between `menu`'s `on_open` and `on_close`, which runs even when `use` raises; every line, in order.

    Where the terminal and the web UI run the hooks; not part of the plugin API.
    """
    messages = [] if menu.on_open is None else list(await menu.on_open())
    try:
        messages += await use()
    finally:
        if menu.on_close is not None:
            messages += await menu.on_close()
    return messages
