"""F4 queue panel and explicit mixed-queue delivery choice on the composer's sole key reader."""

import asyncio
from collections.abc import Callable

from termflow.tui.layout import truncate

from pydantic_ai_pax.commands import expand_bare_command
from pydantic_ai_pax.config.input_bindings import BusyDelivery, InputBindings
from pydantic_ai_pax.ui.prompt.prompt_buffer import PromptBuffer
from pydantic_ai_pax.ui.prompt.prompt_queue import QueuedPrompt, can_steer
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text


class PromptQueuePanel:
    """Visible queue actions keeping entry identity rather than queue position."""

    def __init__(
        self,
        *,
        runnable: Callable[[], list[QueuedPrompt]],
        busy_delivery: Callable[[], BusyDelivery],
        remember_busy_delivery: Callable[[BusyDelivery], object],
        edit: Callable[[QueuedPrompt], None],
        discard: Callable[[QueuedPrompt], None],
        steer: Callable[[str], bool],
        paste: Callable[[str], None],
        set_notice: Callable[[str], None],
        on_toggle: Callable[[], None],
    ) -> None:
        self.runnable = runnable
        self.busy_delivery = busy_delivery
        self.remember_busy_delivery = remember_busy_delivery
        self.edit = edit
        self.discard = discard
        self.steer = steer
        self.paste = paste
        self.set_notice = set_notice
        self.on_toggle = on_toggle
        self.open = False
        self.selected: QueuedPrompt | None = None
        self._armed = False

    def close(self) -> None:
        """Close the queue panel without altering the draft or queue."""
        self.open = False

    def arm(self) -> None:
        """Only fresh input after opening the queue can activate its actions."""
        self._armed = True

    def feed(self, key: str, data: str, *, draft: PromptBuffer, bindings: InputBindings) -> bool:
        """Consume queue-panel keys; unhandled keys close the panel and fall through to the draft."""
        if bindings.action(key) == 'queue':
            self.open = not self.open
            self.selected = next(iter(self.runnable()), None)
            self._armed = False
            # A key that closes the panel reaches the editor, so it must not confirm a question focused before queue actions.
            self.on_toggle()
            asyncio.get_running_loop().call_soon(self.arm)
            return True
        if not self.open:
            return False
        if not self._armed:
            if key == 'paste':
                self.paste(data)
            elif len(key) == 1 and key.isprintable():
                draft.insert(key)
            return True
        if key == 'm':
            mode: BusyDelivery = 'next-checkpoint' if self.busy_delivery() == 'after-turn' else 'after-turn'
            self.remember_busy_delivery(mode)
            return True
        if key in ('escape', 'ctrl-c'):
            self.open = False
            return True
        return self.entry_key(key)

    def entry_key(self, key: str) -> bool:
        """Apply an explicit action only while the selected entry is still runnable; other keys close the panel.

        A key the panel does not handle falls through to the editor, so typing after opening queue actions keeps its letters.
        """
        entries = self.runnable()
        entry = self.selected
        if entry is None:
            # The panel opened on an empty queue, so it offers only the delivery mode.
            self.open = False
            return False
        if entry not in entries:
            # The selected entry ran or was removed while the panel was open: its actions explain why they do nothing,
            # and any other key reaches the editor.
            self.open = False
            if key in ('e', 'd', 's'):
                self.set_notice('That message is no longer queued.')
                return True
            return False
        match key:
            case 'up' | 'down':
                self.selected = entries[(entries.index(entry) + (-1 if key == 'up' else 1)) % len(entries)]
            case 'e':
                self.edit(entry)
                self.open = False
            case 'd':
                self.discard(entry)
                self.open = False
            case 's':
                if self.steer(entry.text):
                    self.discard(entry)
                else:
                    self.set_notice('Cannot steer this input now. Commands and shell lines never steer.')
                self.open = False
            case _:
                self.open = False
                return False
        return True

    def frame(self, *, draft: PromptBuffer, width: int, height: int) -> tuple[str, ...] | None:
        """Render the queue panel over the draft, or `None` when closed."""
        if not self.open:
            return None
        entry = self.selected
        if entry is None:
            return (
                truncate(f'New busy: {self.busy_delivery().replace("-", " ")} - m change - Esc close', width),
                *draft.rows(width=width, limit=max(1, height - 3)),
            )
        preview = ' '.join(terminal_text(entry.text).split())
        return (
            truncate('e Edit - d Remove - s Steer - Esc close', width),
            truncate(f'New busy: {self.busy_delivery().replace("-", " ")} - m change', width),
            truncate('Queue: Up/Down choose (after turn)', width),
            truncate(preview, width),
            *draft.rows(width=width, limit=max(1, height - 6)),
        )


class PromptDeliveryChoice:
    """Explicit mixed-queue delivery timing choice on the composer's sole key reader."""

    def __init__(
        self,
        *,
        busy_delivery: Callable[[], BusyDelivery],
        steer: Callable[[str], bool],
        finish_steering: Callable[[str], None],
        keep_position: Callable[[], None],
        after_run: Callable[[], bool],
        paste: Callable[[str], None],
        set_notice: Callable[[str], None],
        on_open: Callable[[], None],
    ) -> None:
        """`after_run` queues the draft as the next prompt once the run has no checkpoint left, returning whether it did."""
        self.busy_delivery = busy_delivery
        self.steer = steer
        self.finish_steering = finish_steering
        self.keep_position = keep_position
        self.after_run = after_run
        self.paste = paste
        self.set_notice = set_notice
        self.on_open = on_open
        self.active = False
        self._armed = False

    def close(self) -> None:
        """Leave the delivery choice without altering the draft or queue."""
        self.active = False

    def arm(self) -> None:
        """Only fresh input after opening the choice can activate its actions."""
        self._armed = True

    def choose(self) -> None:
        """Hold the entire draft/edit unchanged while the user chooses actual delivery timing."""
        self.active = True
        self.on_open()
        self._armed = False
        asyncio.get_running_loop().call_soon(self.arm)

    def checkpoint(
        self, command: str, *, draft: PromptBuffer, active_turn: bool, editing: bool, has_queued: bool
    ) -> bool:
        """Use native delivery only when unambiguous; otherwise keep the draft for an explicit choice."""
        if self.busy_delivery() != 'next-checkpoint' or not can_steer(command):
            return False
        if not active_turn and not editing and not has_queued:
            return False
        if editing:
            self.choose()
        elif not has_queued and self.steer(command):
            self.finish_steering(draft.text.strip())
        elif not self.after_run():
            self.choose()
        return True

    def feed(self, key: str, data: str, *, draft: PromptBuffer) -> bool:
        """Require fresh, explicit intent before changing a mixed queue's delivery order."""
        if not self.active:
            return False
        if key == 'paste':
            self.paste(data)
        elif not self._armed:
            if len(key) == 1 and key.isprintable():
                draft.insert(key)
        elif key in ('escape', 'ctrl-c'):
            self.active = False
            self.set_notice('')
        elif key == 'q':
            self.active = False
            self.set_notice('')
            self.keep_position()
        elif key == 's':
            text = draft.text.strip()
            if self.steer(text):
                self.active = False
                self.finish_steering(text)

        return True

    def frame(
        self, *, draft: PromptBuffer, width: int, height: int, active_turn: bool, notice: str
    ) -> tuple[str, ...] | None:
        """Show actual timing and failed steering alongside explicit delivery choices."""
        if not self.active:
            return None
        timing = 'after turn' if active_turn else 'separate turn'
        steer = (
            's Steer/promote: next checkpoint'
            if draft.text.strip() and can_steer(expand_bare_command(draft.text))
            else 'Steer unavailable: commands/shell/blank'
        )
        notice_rows = (truncate(' '.join(terminal_text(notice).split()), width),) if notice else ()
        return (
            truncate('Delivery: next checkpoint requested', width),
            truncate(steer if active_turn else 's Retry when a turn is active', width),
            truncate(f'q Keep queue position: {timing}', width),
            truncate('Esc cancel: keep draft/edit', width),
            *notice_rows,
            truncate('s goes ahead of any queued entries', width),
            *draft.rows(width=width, limit=max(1, height - 8 - len(notice_rows))),
        )[: max(1, height - 2)]
