"""`pax --login`: one sign-in, as `/login` runs it, without starting a session; the exit status says how it went.

An ACP client runs it for Terminal Auth, appending `--login` to the command it starts `pax acp` with, so
`pax acp --login` does the same. The client reconnects when it exits with status 0.
"""

import sys

from rich.console import Console

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.auth import CodexAuth, login_command
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import SignInCancelled
from pydantic_ai_pax.models.resolver import CodexProviderHold
from pydantic_ai_pax.ui.rendering.tool_output import terminal_plain_text


async def sign_in(target: str, *, store: SettingsStore) -> int:
    """Sign in to `target` (`NAME[@PROFILE]`), or to the one picked from Pax's sign-ins when it is empty.

    0 once signed in; 1 when the sign-in was cancelled or failed, which stderr says.
    """
    async with CodexProviderHold({}) as codex:
        try:
            message = await login_command(
                [target] if target else [],
                codex=CodexAuth(Console(), providers=codex.providers, hold=codex.hold, release=codex.release),
                store=store,
            )
        except (UserError, ValueError) as exc:
            print(terminal_plain_text(str(exc)), file=sys.stderr)
            return 1
    if not message:  # The picker was dismissed.
        print('Sign-in cancelled.', file=sys.stderr)
        return 1
    cancelled = isinstance(message, SignInCancelled)
    print(terminal_plain_text(message), file=sys.stderr if cancelled else sys.stdout)
    return 1 if cancelled else 0
