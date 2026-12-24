"""Explicit key calibration on the composer's existing input reader."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, assert_never

from pydantic_ai_pax.config.input_bindings import InputAction, InputBindings, KeyboardLabels, key_label
from pydantic_ai_pax.ui.prompt.prompt_buffer import PromptBuffer

SendRoute = Literal['save', 'question', 'send', 'after-turn', 'next-checkpoint']
"""What Send does with the draft now; each caller words it for its own surface."""


def describe_send_route(route: SendRoute, *, question_hint: str | None = None) -> str:
    """Describe what Send does for `route`."""
    match route:
        case 'save':
            return 'save queued edit'
        case 'question':
            assert question_hint is not None
            return question_hint
        case 'send':
            return 'send'
        case 'after-turn':
            return 'after turn'
        case 'next-checkpoint':  # pragma: no branch -- the cases cover every `SendRoute`.
            return 'next checkpoint'


@dataclass(frozen=True, kw_only=True)
class InputContext:
    """Composer state snapshot used to describe effective key actions during calibration and hints."""

    bindings: InputBindings
    send_route: SendRoute
    question_hint: str | None
    turn_active: bool
    editing: bool
    draft_text: str
    has_queued: bool
    backtab_toggles_plan_mode: bool


@dataclass(kw_only=True)
class KeyTest:
    """Observe decoded keys without running any composer action or recording input content."""

    report: str = 'Press the key to test. Ctrl+G closes; no prompts or interrupts run here.'

    def observe(self, key: str, *, keyboard: KeyboardLabels, action: str, steer: str, newline: str) -> None:
        """Show key identity and its effective action, never a draft or paste payload.

        `steer` and `newline` name the keys the composer's hints name for those actions.
        """
        identity = key if len(key) > 1 else 'text key'
        self.report = f'Decoded: {identity}; action: {action}.'
        if key == 'enter':
            enter = 'Return' if keyboard == 'mac' else 'Enter'
            self.report += f' {enter}/Ctrl+M share this action; a lost modifier cannot be recovered.'
        if key == 'paste':
            self.report = 'Decoded: bracketed paste (contents hidden); action: insert text, never submit.'
        self.report += (
            f' Newline fallback: {newline}. Steer: {steer} or {key_label("alt-m", keyboard=keyboard)}. Ctrl+G closes.'
        )

    def observe_unsupported(self) -> None:
        """Report an unsupported terminal key report without echoing raw bytes."""
        self.report = (
            'Unsupported terminal key report (contents hidden). No action. '
            'Try Ctrl+J for newline or a tested alternative binding. Ctrl+G closes.'
        )

    def frame(self, *, width: int, height: int) -> tuple[str, ...]:
        """Wrap the calibration report to fit the terminal frame."""
        width = max(1, width)
        return tuple(self.report[start : start + width] for start in range(0, len(self.report), width))[
            : max(1, height - 2)
        ]


class PromptCalibration:
    """Explicit key calibration control on the composer's sole key reader."""

    def __init__(
        self,
        *,
        paint: Callable[[], None],
        keyboard_labels: Callable[[], KeyboardLabels],
        effective_key: Callable[[str], str],
        key_label: Callable[[InputAction], str],
        context: Callable[[], InputContext],
    ) -> None:
        self.paint = paint
        self.keyboard_labels = keyboard_labels
        self.effective_key = effective_key
        self.key_label = key_label
        self.context = context
        self.test: KeyTest | None = None

    def start(self) -> None:
        """Start observing keys without taking over the input reader."""
        self.test = KeyTest()

    def end(self) -> None:
        """Return to the unchanged composer once the explicit close key's batch ends."""
        self.test = None
        self.paint()

    def unrecognized(self, _: str) -> None:
        """Report unsupported controls without echoing bytes that could contain pasted text."""
        if self.test is not None:
            self.test.observe_unsupported()
            self.paint()

    def feed(self, key: str, data: str, *, draft: PromptBuffer) -> bool:
        """Observe keys without executing actions; retain text typed during the test."""
        if self.test is None:
            return False
        if key == 'ctrl-g':
            # Keep the rest of this decoder batch in calibration, even held Enter.
            asyncio.get_running_loop().call_soon(self.end)
            return True
        self.test.observe(
            key,
            keyboard=self.keyboard_labels(),
            action=self.input_action(key),
            steer=self.key_label('steer'),
            newline=self.key_label('newline'),
        )
        if key == 'paste' or (len(key) == 1 and key.isprintable()):
            draft.insert(data if key == 'paste' else key, paste=True)
        return True

    def frame(self, *, width: int, height: int) -> tuple[str, ...] | None:
        """Render the active calibration report, or `None` when inactive."""
        return None if self.test is None else self.test.frame(width=width, height=height)

    def input_action(self, key: str) -> str:
        """Describe the action calibration suppresses in this composer context."""
        state = self.context()
        action = state.bindings.action(self.effective_key(key))
        if action is not None:
            return self._binding_action(action, state)
        match key:
            case 'pageup':
                return 'page up'
            case 'pagedown':
                return 'page down'
            case 'ctrl-c':
                return 'interrupt' if state.turn_active else 'clear draft / exit gesture'
            case 'escape':
                return (
                    'stop editing'
                    if state.editing
                    else 'interrupt'
                    if state.turn_active
                    else 'dismiss / rewind gesture'
                )
            case 'ctrl-d':
                return 'delete' if state.draft_text else 'exit'
            case 'ctrl-l':
                return 'clear transcript'
            case 'ctrl-v' | 'alt-v':
                return 'paste image'
            case 'ctrl-r':
                return 'search history'
            case 'backtab' if state.backtab_toggles_plan_mode:
                return 'toggle plan mode'
            case 'tab' | 'backtab':
                return 'complete'
            case 'ctrl-n':
                return 'steer oldest queued prompt'
            case _:
                return 'edit'

    @staticmethod
    def _binding_action(action: InputAction, state: InputContext) -> str:
        match action:
            case 'send':
                return describe_send_route(state.send_route, question_hint=state.question_hint)
            case 'steer':
                if not state.draft_text.strip():
                    return (
                        'steer oldest queued' if state.turn_active and state.has_queued else 'no active steering target'
                    )
                if state.send_route == 'next-checkpoint':
                    # Send steers this draft, so the steer key queues it after the turn instead.
                    return 'queue after turn'
                return 'steer' if state.turn_active else 'send'
            case 'newline':
                return 'newline'
            case 'question':
                return 'focus question' if state.question_hint is not None else 'no pending question'
            case 'queue':
                return 'queue actions'
            case _:
                assert_never(action)
