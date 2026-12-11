"""Composer bindings expressed as decoded keys, not keyboard or server detection."""

from typing import Literal, assert_never, get_args

from pydantic import BaseModel, ConfigDict, model_validator

InputAction = Literal['send', 'steer', 'newline', 'question', 'queue']
KeyboardLabels = Literal['neutral', 'mac', 'pc']
BINDING_ACTIONS: tuple[InputAction, ...] = get_args(InputAction)
QuestionSubmit = Literal['ask', 'answer', 'follow-up']
QuestionPlacement = Literal['picker', 'composer']
BusyDelivery = Literal['after-turn', 'next-checkpoint']
KEYBOARD_LABELS: tuple[KeyboardLabels, ...] = get_args(KeyboardLabels)
QUESTION_SUBMITS: tuple[QuestionSubmit, ...] = get_args(QuestionSubmit)
QUESTION_PLACEMENTS: tuple[QuestionPlacement, ...] = get_args(QuestionPlacement)
BUSY_DELIVERIES: tuple[BusyDelivery, ...] = get_args(BusyDelivery)

# The editor treats these reports as one key (`LivePrompt.effective_key`). Changing
# their action separately would promise a distinction the editor does not make.
KEY_ALIASES: dict[str, str] = {
    'ctrl-m': 'enter',
    'ctrl-enter': 'enter',
    'ctrl-shift-enter': 'enter',
    'option-enter': 'alt-enter',
    'cmd-enter': 'super-enter',
}
BINDABLE_KEYS: tuple[str, ...] = (
    'enter',
    'alt-enter',
    'shift-enter',
    'super-enter',
    'alt-shift-enter',
    'super-shift-enter',
    'ctrl-s',
    'ctrl-t',
    'alt-s',
    'alt-n',
    'alt-a',
    'alt-q',
    'f2',
    'f3',
    'f4',
)


def canonical_key(key: str) -> str:
    """Use the decoder's identity for aliases, rejecting unknown editing shortcuts."""
    key = key.lower()
    key = KEY_ALIASES.get(key, key)
    if key.startswith('option-'):
        key = 'alt-' + key.removeprefix('option-')
    elif key.startswith('cmd-'):
        key = 'super-' + key.removeprefix('cmd-')
    if key not in BINDABLE_KEYS:
        raise ValueError(
            f'Choose a decoded key from: {", ".join(BINDABLE_KEYS)}. Ctrl+J inserts a newline, or steers on Windows.'
        )
    return key


def plugin_key(key: str) -> str:
    """Validate a key for a plugin's action: a bindable key, or `ctrl-x` followed by a letter or digit."""
    prefix, _, second = key.lower().partition(' ')
    if prefix == 'ctrl-x' and len(second) == 1 and second.isascii() and second.isalnum():
        return f'ctrl-x {second}'
    return canonical_key(key)


class InputBindings(BaseModel):
    """One explicit key per action; Ctrl+J remains a transport-independent newline fallback."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    send: str = 'enter'
    steer: str = 'alt-enter'
    newline: str = 'shift-enter'
    question: str = 'f2'
    queue: str = 'f4'

    @model_validator(mode='after')
    def distinct_actions(self) -> 'InputBindings':
        """Reject aliases and collisions at the shared settings boundary."""
        keys = (
            canonical_key(self.send),
            canonical_key(self.steer),
            canonical_key(self.newline),
            canonical_key(self.question),
            canonical_key(self.queue),
        )
        if len(set(keys)) != len(keys):
            raise ValueError(
                'Input actions collide after decoding. Test a key with /input test; use Ctrl+J for newline.'
            )
        return self

    def action(self, key: str) -> InputAction | None:
        """The effective action for a decoded key, including the fixed newline fallback."""
        if key == 'ctrl-j' or key == canonical_key(self.newline):
            return 'newline'
        if key == canonical_key(self.send):
            return 'send'
        if key == canonical_key(self.steer):
            return 'steer'
        if key == canonical_key(self.question):
            return 'question'
        if key == canonical_key(self.queue):
            return 'queue'
        return None

    def key(self, action: InputAction) -> str:
        """The key saved for `action`."""
        match action:
            case 'send':
                return self.send
            case 'steer':
                return self.steer
            case 'newline':
                return self.newline
            case 'question':
                return self.question
            case 'queue':
                return self.queue
            case _:
                assert_never(action)

    def label(self, action: InputAction, *, keyboard: KeyboardLabels = 'neutral') -> str:
        """Label keys for the user's keyboard, independent of the remote machine's OS."""
        return key_label(canonical_key(self.key(action)), keyboard=keyboard)


def key_label(key: str, *, keyboard: KeyboardLabels = 'neutral') -> str:
    """Name a decoded key for the user's keyboard, including Apple compact navigation keys."""
    if len(key) == 1:
        return key
    labels: dict[str, str] = {
        'alt': 'Option' if keyboard == 'mac' else 'Alt',
        'super': 'Cmd' if keyboard == 'mac' else 'Win' if keyboard == 'pc' else 'Super',
        'enter': 'Return' if keyboard == 'mac' else 'Enter',
        'escape': 'Esc',
        'pageup': 'Fn+↑' if keyboard == 'mac' else 'PgUp' if keyboard == 'pc' else 'PgUp/Fn+↑',
        'pagedown': 'Fn+↓' if keyboard == 'mac' else 'PgDn' if keyboard == 'pc' else 'PgDn/Fn+↓',
        'up': '↑',
        'down': '↓',
    }
    return '+'.join(labels.get(part, part.capitalize()) for part in key.split('-'))
