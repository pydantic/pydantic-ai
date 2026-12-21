"""Who has to step aside when a plugin takes the whole terminal mid-run."""

from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar

import anyio

from pydantic_ai_pax.plugins import FullScreen, bare_screen

_OVERLAY: ContextVar[object | None] = ContextVar('_OVERLAY', default=None)
"""The overlay the current context runs inside, inherited by its menu threads and their actions."""
_SCREEN: ContextVar['Screen | None'] = ContextVar('_SCREEN', default=None)
"""The `Screen` owning the active `full()` block, so `ask_user`'s picker can register its own cancel scope."""


@contextmanager
def picker_scope() -> Generator[anyio.CancelScope]:
    """Register a cancel scope for an open picker with the active `Screen`, if any, so focus switches can stop it."""
    screen = _SCREEN.get()
    with anyio.CancelScope() as scope:
        if screen is not None:
            screen.set_picker(scope)
        try:
            yield scope
        finally:
            if screen is not None:
                screen.set_picker(None)


class Screen:
    """The shell's `FullScreen`: bound to the live renderer and status row for the length of one prompt.

    Plugin hosts are created once at load time, but what has to stop before a widget can draw
    changes every prompt. Hosts hold `screen.full`; the prompt loop binds what it means.

    One widget owns the screen at a time: a second `full()` (a parallel tool call, say) waits for
    the first to exit. It is not re-entrant; a widget that opens another widget does so inside
    its own block, not through a nested `full()`. The exception is a command run inside
    `overlay()`: it owns the screen already, so plugin code it runs (loading or configuring a
    plugin mid-turn) passes straight through `full()` instead of waiting for itself. Idle commands,
    menus, `!!` lines and `/rewind` hold `overlay()` too, through `SessionRuntime._released()`, so a
    `!` line's password relay or full-screen handover waits for them.
    """

    def __init__(self) -> None:
        """Start without a stream or editor to suspend."""
        self._take: FullScreen = bare_screen
        self._owner = anyio.Lock(fast_acquire=True)
        self._overlay: object | None = None
        self.editor: FullScreen | None = None
        self._picker: anyio.CancelScope | None = None
        self._releasing = 0

    def set_picker(self, scope: anyio.CancelScope | None) -> None:
        """Record or clear the active picker's cancel scope; cancel at once if a focus switch is pending."""
        self._picker = scope
        if scope is not None and self._releasing:
            scope.cancel()

    @contextmanager
    def bound(self, take: FullScreen) -> Generator[None]:
        """While active, `full()` defers to `take`; afterwards it is a no-op again."""
        self._take = take
        try:
            yield
        finally:
            self._take = bare_screen

    @asynccontextmanager
    async def releasing(self) -> AsyncGenerator[None]:
        """Stop an active picker and wait for any active `full()` owner to release the screen before focus moves.

        Non-picker `full()` owners (such as a key dialog) are never cancelled; focus waits until they finish.
        Inside `overlay()`, the caller already owns the screen, so this passes straight through.
        """
        if self._overlay is not None and _OVERLAY.get() is self._overlay:
            yield
            return
        self._releasing += 1
        try:
            if self._picker is not None:
                self._picker.cancel()
            async with self._owner:
                yield
        finally:
            self._releasing -= 1

    @asynccontextmanager
    async def full(self) -> AsyncGenerator[None]:
        """Own the terminal until the block exits. Give this to `PluginHost` as its `full_screen`."""
        if self._overlay is not None and _OVERLAY.get() is self._overlay:
            yield
            return
        async with self._owner, self._take(), (self.editor or bare_screen)():
            token = _SCREEN.set(self)
            try:
                yield
            finally:
                _SCREEN.reset(token)

    @asynccontextmanager
    async def overlay(self) -> AsyncGenerator[None]:
        """Own the terminal for a menu or command, mid-turn or idle, leaving any stream running.

        Unlike `full()`, the turn is not paused: its output is held by the menu worker
        instead. Widgets still take turns, so a question the agent asks waits for the menu.
        """
        async with self._owner, (self.editor or bare_screen)():
            self._overlay = object()
            token = _OVERLAY.set(self._overlay)
            try:
                yield
            finally:
                _OVERLAY.reset(token)
                self._overlay = None
