"""Signing in to a service the same way in every plugin: only when the user asks, never while loading or in a prompt.

The session waits for every plugin to load, and a prompt waits for its tools, so a browser sign-in started there that
nobody finishes holds everything up. A plugin therefore offers its sign-in from its settings menu or a command, through
`sign_in_now`, behind a waiting screen that Esc closes. Runs use only what is already stored: without a sign-in the
plugin adds no tools and `warn_if_signed_out` says how to sign in, and a sign-in the service rejects fails the run at
once with `SignInRequiredError`.

A `SignInMethod` is one service's sign-in. `pydantic_ai_pax.mcp.OAuthSignIn` is the one for an MCP server's browser
OAuth; `pydantic_ai_pax.pkce.PKCESignIn` and Logfire's device sign-in are others.
"""

import warnings
from collections.abc import Awaitable, Callable
from typing import Protocol, overload

from anyio import to_thread
from rich.console import Console
from typing_extensions import deprecated

from pydantic_ai.exceptions import PydanticAIDeprecationWarning, UserError
from pydantic_ai.models._transport_errors import redact_echoed_header_value
from pydantic_ai_pax.commands import Command, SubcommandHandler
from pydantic_ai_pax.plugins.menus import Dialogs
from pydantic_ai_pax.plugins.process_plugins import handled_session
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs, deprecated_runners, runners_attribute
from pydantic_ai_pax.ui.menus.field_menu import Runners
from pydantic_ai_pax.ui.rendering import theme

__all__ = (
    'SIGNING_IN',
    'SUBCOMMANDS',
    'SignInMethod',
    'SignInRequiredError',
    'Signing',
    'is_signed_in',
    'not_signed_in',
    'run_subcommand',
    'sign_in_command',
    'sign_in_now',
    'sign_in_subcommands',
    'sign_out_now',
    'status',
    'wait_for_sign_in',
    'warn_if_signed_out',
)


SIGNING_IN = 'a sign-in'
"""The user wait a sign-in reports on its session while its waiting screen is open."""


class SignInRequiredError(UserError):
    """A run needs a sign-in that only the user can start; the message says how."""


class Signing(Protocol):
    """What the waiting screen needs: a name to show and the sign-in to wait on."""

    @property
    def service(self) -> str:
        """The service's name in messages, such as `Notion`."""
        ...

    async def sign_in(self, *, show: Callable[[str], object]) -> object:
        """Sign in now, opening the browser. `show` displays what the user may need, such as a link and a code.

        Each call replaces what the previous one showed, so a retried attempt never leaves a stale link up.
        """
        ...


class SignInMethod(Protocol):
    """One service's sign-in, a `Signing` that can also say whether it is signed in and sign out.

    `signed_in` and `sign_out` read or write the credential store, so call them off the loop.
    """

    @property
    def service(self) -> str:
        """The service's name in messages, such as `Notion`."""
        ...

    async def sign_in(self, *, show: Callable[[str], object]) -> object:
        """As `Signing.sign_in`."""
        ...

    @property
    def setup(self) -> str:
        """The command that signs in, such as `/plugins configure notion`."""
        ...

    def signed_in(self) -> bool | None:
        """Whether a sign-in is stored; `None` when the credential store cannot be read."""
        ...

    def sign_out(self) -> None:
        """Forget the stored sign-in."""
        ...


def not_signed_in(method: SignInMethod) -> str:
    """The one wording for a missing sign-in."""
    return f'Not signed in to {method.service}. Run {method.setup} to sign in.'


def status(method: SignInMethod) -> str:
    """Whether `method` is signed in, as one line. Reads the credential store; call it off the loop."""
    return _status(method, method.signed_in())


def _status(method: SignInMethod, signed_in: bool | None) -> str:
    if signed_in is None:
        return f'Could not tell whether {method.service} is signed in: the keyring could not be read.'
    return f'Signed in to {method.service}.' if signed_in else not_signed_in(method)


async def is_signed_in(method: SignInMethod) -> bool:
    """Whether `method` has a stored sign-in, checked off the event loop (`False` when unreadable)."""
    return bool(await to_thread.run_sync(method.signed_in, abandon_on_cancel=True))


async def warn_if_signed_out(method: SignInMethod, console: Console) -> bool:
    """For `on_session_start`: whether `method` is signed in, after printing how to sign in when it is not."""
    signed_in = await to_thread.run_sync(method.signed_in, abandon_on_cancel=True)
    if not signed_in:
        # From the answer already read off the loop: reading the keyring again here could block the loop.
        console.print(_status(method, signed_in), style=theme.color(theme.WARNING), markup=False, highlight=False)
    return bool(signed_in)


_Method = SignInMethod | Callable[[], SignInMethod]
"""A `SignInMethod`, or a zero-argument callable returning one when it depends on current plugin settings."""


RUNNERS: Runners
"""Deprecated: pass a `Dialogs` through `dialogs=`; reading it warns."""


def __getattr__(name: str) -> Runners:
    return runners_attribute(__name__, name)


# TODO(1.0): remove with the deprecated overloads that take `dialogs` positionally.
def _dialogs(function: str, positional: tuple[Dialogs | None, ...], dialogs: Dialogs | None) -> Dialogs | None:
    """`dialogs`, also when passed at its old position, with a deprecation warning."""
    match positional:
        case ():
            return dialogs
        case (given,) if dialogs is None:
            warnings.warn(f'Pass `dialogs` to `{function}` by keyword.', PydanticAIDeprecationWarning, stacklevel=3)
            return given
        case _:
            raise TypeError(f"{function}() got multiple values for argument 'dialogs'")


def _resolve(method: _Method) -> SignInMethod:
    return method() if callable(method) else method


@overload
async def sign_in_now(method: SignInMethod, *, dialogs: Dialogs | None = None) -> str: ...


@overload
@deprecated('Pass `dialogs` to `sign_in_now` by keyword.', category=PydanticAIDeprecationWarning)
async def sign_in_now(method: SignInMethod, dialogs: Dialogs | None, /) -> str: ...


async def sign_in_now(method: SignInMethod, *positional: Dialogs | None, dialogs: Dialogs | None = None) -> str:
    """Sign in behind the waiting screen, and say how it went. Esc cancels; nothing here raises a sign-in failure.

    `dialogs` shows the screen, such as the one a settings menu action gets; `None` means the terminal.
    """
    dialogs = _dialogs('sign_in_now', positional, dialogs)
    try:
        finished = await wait_for_sign_in(method, dialogs=dialogs)
    except Exception as exc:  # noqa: BLE001 -- every sign-in fails its own way; each leaves the service signed out.
        reason = redact_echoed_header_value(str(exc)).rstrip('.')
        return f'Could not sign in to {method.service}: {reason}. Run {method.setup} to try again.'
    if not finished:
        return f'{method.service} sign-in cancelled. Run {method.setup} to try again.'
    return f'Signed in to {method.service}.'


async def sign_out_now(method: SignInMethod) -> str:
    """Forget the sign-in, and say so."""
    await to_thread.run_sync(method.sign_out, abandon_on_cancel=True)
    return f'Signed out of {method.service}. Run {method.setup} to sign in again.'


SUBCOMMANDS = ('login', 'logout', 'status')
"""What `run_subcommand` handles, for a command's completion."""


def _sign_in_handlers(method: _Method, *, dialogs: Dialogs | None = None) -> dict[str, Callable[[], Awaitable[str]]]:
    return {
        'login': lambda: sign_in_now(_resolve(method), dialogs=dialogs),
        'logout': lambda: sign_out_now(_resolve(method)),
        'status': lambda: to_thread.run_sync(status, _resolve(method), abandon_on_cancel=True),
    }


@overload
async def run_subcommand(
    method: SignInMethod | Callable[[], SignInMethod], args: list[str], *, dialogs: Dialogs | None = None
) -> str | None: ...


@overload
@deprecated('Pass `dialogs` to `run_subcommand` by keyword.', category=PydanticAIDeprecationWarning)
async def run_subcommand(
    method: SignInMethod | Callable[[], SignInMethod], args: list[str], dialogs: Dialogs | None, /
) -> str | None: ...


async def run_subcommand(
    method: SignInMethod | Callable[[], SignInMethod],
    args: list[str],
    *positional: Dialogs | None,
    dialogs: Dialogs | None = None,
) -> str | None:
    """`login`, `logout`, or `status` (also no arguments); `None` for anything else, so a command can add its own."""
    dialogs = _dialogs('run_subcommand', positional, dialogs)
    if len(args) > 1:
        return None
    handler = _sign_in_handlers(method, dialogs=dialogs).get(args[0] if args else 'status')
    return None if handler is None else await handler()


def sign_in_subcommands(
    method: SignInMethod | Callable[[], SignInMethod], *, dialogs: Dialogs | None = None
) -> dict[str, SubcommandHandler]:
    """Standard `login`, `logout`, and `status` handlers for `Command.subcommands`."""
    return dict(_sign_in_handlers(method, dialogs=dialogs))


def sign_in_command(
    name: str, method: SignInMethod | Callable[[], SignInMethod], *, status: SubcommandHandler | None = None
) -> Command:
    """`/NAME [login | logout | status]`, for a plugin whose command does nothing else.

    `status` replaces the sign-in's own, for a plugin that can also connect another way, such as with a key.
    A callable `method` is only called when a subcommand runs, so it may need settings that are not set yet.
    """
    service = 'the service' if callable(method) else method.service
    handlers = sign_in_subcommands(method)
    if status is not None:
        handlers['status'] = status
    return Command.subcommands(
        name,
        f'Sign in to {service} in the browser, sign out, or show the sign-in (/{name} login|logout).',
        handlers,
        default='status',
        during_turn=True,
    )


@overload
async def wait_for_sign_in(method: Signing, *, dialogs: Dialogs | None = None) -> bool: ...


@overload
@deprecated('Pass `dialogs` to `wait_for_sign_in` by keyword.', category=PydanticAIDeprecationWarning)
async def wait_for_sign_in(method: Signing, dialogs: Dialogs | None, /) -> bool: ...


async def wait_for_sign_in(method: Signing, *positional: Dialogs | None, dialogs: Dialogs | None = None) -> bool:
    """Run `method.sign_in` behind `dialogs`' waiting screen; whether it finished. Esc cancels it; its errors propagate.

    The screen closes by itself when the sign-in returns, and shows the latest text the sign-in passed to `show`.
    `None` shows it in the terminal. Meanwhile the session being handled reports `SIGNING_IN` as a user wait.
    """
    dialogs = _dialogs('wait_for_sign_in', positional, dialogs)
    if dialogs is None:
        dialogs = TerminalDialogs(deprecated_runners(globals()))
    session = handled_session()
    finished = (lambda: None) if session is None else session.wait_for_user(SIGNING_IN)
    try:
        return await dialogs.wait(
            title=f'Signing in to {method.service}',
            description=(
                f'Finish signing in to {method.service} in your browser.\n\n'
                f'Esc cancels; Pax keeps working without {method.service}.'
            ),
            task=lambda show: method.sign_in(show=show),
        )
    finally:
        finished()
