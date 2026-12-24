"""Context-bound controls shared by input handlers and their keyboard hints."""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

from termflow.ansi.utils import visible_length

from pydantic_ai_pax.config.input_bindings import InputAction, InputBindings, KeyboardLabels, canonical_key, key_label

ControlAction = (
    InputAction
    | Literal[
        'page-up',
        'page-down',
        'interrupt',
        'stop-editing',
        'steer-next',
        'task-background',
        'task-stop',
        'task-resume',
        'task-move',
        'select',
        'back',
        'save',
        'cancel',
        'close',
        'scroll',
    ]
)
HintContext = Literal['composer', 'transcript', 'tasks', 'choice', 'text', 'wait', 'pager']

_KEYBOARD: ContextVar[Callable[[], KeyboardLabels]] = ContextVar('hint_keyboard', default=lambda: 'neutral')


@contextmanager
def keyboard_hints(labels: Callable[[], KeyboardLabels]) -> Generator[None]:
    """Use the shown session's keyboard in nested menus, including their worker threads."""
    token = _KEYBOARD.set(labels)
    try:
        yield
    finally:
        _KEYBOARD.reset(token)


@dataclass(frozen=True, kw_only=True)
class ControlBinding:
    """Decoded keys and the UI contexts where they perform an action."""

    action: ControlAction
    keys: tuple[str, ...]
    contexts: tuple[HintContext, ...]
    description: str


CONTROLS: tuple[ControlBinding, ...] = (
    ControlBinding(action='page-up', keys=('pageup',), contexts=('transcript',), description='page up'),
    ControlBinding(action='page-down', keys=('pagedown',), contexts=('transcript',), description='page down'),
    ControlBinding(action='interrupt', keys=('escape',), contexts=('composer',), description='interrupt'),
    ControlBinding(action='stop-editing', keys=('escape',), contexts=('composer',), description='stop editing'),
    ControlBinding(action='steer-next', keys=('ctrl-n',), contexts=('composer',), description='steer next'),
    ControlBinding(action='task-background', keys=('ctrl-b',), contexts=('tasks',), description='background'),
    ControlBinding(action='task-stop', keys=('ctrl-x',), contexts=('tasks', 'composer'), description='stop'),
    ControlBinding(action='task-resume', keys=('ctrl-r',), contexts=('tasks',), description='resume'),
    ControlBinding(action='task-move', keys=('up', 'down'), contexts=('tasks',), description='tasks'),
    ControlBinding(action='select', keys=('enter',), contexts=('choice',), description='select'),
    ControlBinding(action='back', keys=('escape',), contexts=('choice',), description='back'),
    ControlBinding(action='save', keys=('enter',), contexts=('text',), description='save'),
    ControlBinding(action='cancel', keys=('escape',), contexts=('text',), description='cancel'),
    ControlBinding(action='cancel', keys=('enter', 'escape'), contexts=('wait',), description='cancel'),
    ControlBinding(action='close', keys=('escape',), contexts=('tasks',), description='close'),
    ControlBinding(action='close', keys=('q', 'escape'), contexts=('pager',), description='close'),
    ControlBinding(action='scroll', keys=('up', 'down'), contexts=('pager',), description='scroll'),
    ControlBinding(action='scroll', keys=('pageup', 'pagedown'), contexts=('tasks',), description='scroll'),
)


@dataclass(frozen=True, kw_only=True)
class ControlHint:
    """An available action, its effective decoded keys, and its displayed label."""

    keys: tuple[str, ...]
    label: str
    description: str

    def render(self, *, separator: str = ' ') -> str:
        """Keep the key and its action together."""
        return f'{self.label}{separator}{self.description}'


@dataclass(frozen=True, kw_only=True)
class ControlHints:
    """Resolve hints for one UI context using keyboard preferences, never the server OS."""

    context: HintContext
    keyboard: KeyboardLabels = field(default_factory=lambda: _KEYBOARD.get()())
    bindings: InputBindings = field(default_factory=InputBindings)
    ctrl_enter_steers: bool = False

    def hint(self, action: ControlAction, description: str | None = None) -> ControlHint:
        """Resolve a control only where a handler supports it."""
        if self.context == 'composer' and action in ('send', 'steer', 'newline', 'question', 'queue'):
            keys = (self._composer_key(action),)
            text = description if description is not None else action
        else:
            binding = next(
                (control for control in CONTROLS if control.action == action and self.context in control.contexts), None
            )
            if binding is None:
                raise ValueError(f'{action!r} has no binding in {self.context!r}.')
            keys = binding.keys
            text = binding.description if description is None else description
        grouped: dict[tuple[str, ...], str] = {
            ('up', 'down'): '↑↓',
            ('pageup', 'pagedown'): {
                'mac': 'Fn+↑/↓',
                'pc': 'PgUp/PgDn',
                'neutral': 'PgUp/PgDn (Fn+↑/↓)',
            }[self.keyboard],
        }
        label = grouped.get(keys, '/'.join(key_label(key, keyboard=self.keyboard) for key in keys))
        return ControlHint(keys=keys, label=label, description=text)

    def _composer_key(self, action: InputAction) -> str:
        """Resolve transport fallbacks before applying the user's keyboard labels."""
        if action == 'steer' and self.ctrl_enter_steers:
            return 'ctrl-enter'
        if action == 'newline' and not self.ctrl_enter_steers:
            return 'ctrl-j'
        return canonical_key(self.bindings.key(action))

    def footer(self, actions: Sequence[ControlAction], *, width: int) -> str:
        """Fit complete control suggestions in priority order."""
        return fit_hints([self.hint(action).render() for action in actions], width=width)


def fit_hints(hints: Sequence[str], *, width: int, separator: str = ' - ', last: str = '') -> str:
    """Join as many leading hints as fit before `last`, which always shows, measuring terminal columns rather than code points."""
    shown: list[str] = []
    tail = [last] if last else []
    for hint in hints:
        if visible_length(separator.join([*shown, hint, *tail])) > width:
            break
        shown.append(hint)
    return separator.join([*shown, *tail])


def scrolled_hint(*, width: int, keyboard: KeyboardLabels) -> str:
    """Page down toward newer output; never promise a jump to the latest row."""
    down = ControlHints(context='transcript', keyboard=keyboard).hint('page-down')
    for text in (
        f' ↓ more below · {down.render()} ',
        f' ↓ {down.render()} ',
        f' ↓ {down.label} ',
        ' ↓ more below ',
        ' ↓ ',
    ):
        if visible_length(text) <= width:
            return text
    return ''
