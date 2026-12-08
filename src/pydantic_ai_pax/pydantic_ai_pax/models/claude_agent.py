"""Claude accounts for `claude-agent` models: `claude-agent@PROFILE` runs on a Claude Code login of its own.

Each profile is a directory Pax keeps beside its credentials, handed to Claude Code as `CLAUDE_CONFIG_DIR`. Claude
Code's own `claude auth login` signs in to it and Claude Code alone reads and writes it: Pax implements no OAuth, and
never opens, reads or copies anything in the directory. It only asks `claude auth status --json` whether the login worked.
"""

import os
import shlex
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from anyio import to_thread
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config.settings_store import SettingsStore, StoredAccount
from pydantic_ai_pax.models.profiles import account
from pydantic_ai_pax.paths import config_dir

if TYPE_CHECKING:
    from pydantic_ai.models.claude_agent import ClaudeAgentModel
    from pydantic_ai.providers.claude_agent import ClaudeAgentProvider

ACCOUNT = 'claude-agent'
"""The `/login` name and model prefix; an account other than the default is `claude-agent@PROFILE`."""

Execute = Callable[[Sequence[str], Mapping[str, str], bool], tuple[int, str]]
"""Run a command with an environment, capturing its output when asked, else on the terminal; the exit code and output."""

_ELSEWHERE_LOGINS = dict.fromkeys(
    (
        'ANTHROPIC_API_KEY',
        'ANTHROPIC_AUTH_TOKEN',
        'CLAUDE_CODE_OAUTH_TOKEN',
        'CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR',
        'CLAUDE_CODE_OAUTH_REFRESH_TOKEN',
        'CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR',
        'ANTHROPIC_PROFILE',
        'ANTHROPIC_IDENTITY_TOKEN',
        'ANTHROPIC_IDENTITY_TOKEN_FILE',
        'ANTHROPIC_FEDERATION_RULE_ID',
    ),
    '',
)
"""Logins from the environment, which Claude Code would prefer, and report signed in, over the profile directory's."""

_INSTALL = 'Claude accounts need the `claude-agent` extra: pip install "pydantic-ai-pax[claude-agent]".'


class _Status(BaseModel):
    """The two fields of `claude auth status --json` Pax uses."""

    model_config = ConfigDict(extra='ignore', populate_by_name=True)

    logged_in: bool = Field(alias='loggedIn')
    email: str | None = None


def profile_dir(profile: str) -> Path:
    """Where Claude Code keeps the login for `profile`, beside Pax's own credentials."""
    return config_dir() / ACCOUNT / profile


def _execute(command: Sequence[str], env: Mapping[str, str], capture: bool) -> tuple[int, str]:
    """Run `command` to completion; without `capture` it owns the terminal, so the user can finish the login."""
    done = subprocess.run(command, env=dict(env), capture_output=capture, text=True, check=False)
    return done.returncode, done.stdout if capture else ''


def executable() -> str:
    """The `claude` the Claude Agent provider runs by default: the one bundled with `claude-agent-sdk`, else on `PATH`."""
    try:
        import claude_agent_sdk
    except ImportError:
        raise UserError(_INSTALL) from None
    bundled = Path(claude_agent_sdk.__file__).parent / '_bundled' / ('claude.exe' if os.name == 'nt' else 'claude')
    if bundled.is_file():
        return str(bundled)
    if (found := _on_path()) is not None:
        return found
    raise UserError('Claude Code was not found. Install it from https://code.claude.com, then run /login again.')


def _on_path() -> str | None:
    """`claude` on `PATH`, looked up as `claude-agent-sdk` does.

    On Windows, only a native `claude.exe` in an absolute `PATH` entry: `shutil.which` would search the working
    directory first.
    """
    if os.name != 'nt':
        return shutil.which('claude')
    for directory in os.environ.get('PATH', '').split(os.pathsep):
        if os.path.isabs(directory) and os.path.isfile(exe := os.path.join(directory, 'claude.exe')):
            return exe
    return None


async def login(*, profile: str, store: SettingsStore | None, execute: Execute | None = None) -> str:
    """Run Claude Code's own sign-in for `profile` in the terminal and save the account when it logged in."""
    run = execute or _execute
    target = account(ACCOUNT, profile)
    cli = await to_thread.run_sync(executable)
    directory, fresh = await to_thread.run_sync(_prepare, profile)
    env = {**os.environ, **_ELSEWHERE_LOGINS, **_profile_env(directory)}
    code, _ = await to_thread.run_sync(run, [cli, 'auth', 'login'], env, False)
    status = await _status(run, cli, env) if code == 0 else None
    if status is None or not status.logged_in:
        if fresh:  # Only removes the folder Pax just made, and only while Claude Code left it empty.
            await to_thread.run_sync(_remove_empty, directory)
        raise UserError(f'Claude Code did not sign in to {target}. Run /login {target} to try again.')
    if store is not None:
        # Claude Code keeps the login, so Pax lists the account as a sign-in someone else owns. Its email stays with
        # Claude Code: `/accounts` shows the profile name.
        store.add_account(StoredAccount(provider=ACCOUNT, profile=profile, plugin_login=ACCOUNT))
    who = f' as {status.email}' if status.email else ''
    return f'Signed in to {target}{who}. Use {target}:MODEL.'


def _profile_env(directory: Path) -> dict[str, str]:
    """Claude Code keeps its login where `CLAUDE_SECURESTORAGE_CONFIG_DIR` says when it's set, so both name the profile."""
    return {'CLAUDE_CONFIG_DIR': str(directory), 'CLAUDE_SECURESTORAGE_CONFIG_DIR': str(directory)}


def _remove_empty(directory: Path) -> None:
    with suppress(OSError):
        directory.rmdir()


def _prepare(profile: str) -> tuple[Path, bool]:
    """The profile's directory, created private if need be, and whether this made it."""
    directory = profile_dir(profile)
    fresh = not directory.exists()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    return directory, fresh


async def _status(run: Execute, cli: str, env: Mapping[str, str]) -> _Status | None:
    """What `claude auth status --json` reports, or `None` when it did not answer with JSON."""
    code, output = await to_thread.run_sync(run, [cli, 'auth', 'status', '--json'], env, True)
    try:
        return _Status.model_validate_json(output) if code == 0 else None
    except ValidationError:
        return None


def sign_out_message(profile: str) -> str:
    """What `/accounts` says when it removes an account: Claude Code keeps the login in its directory."""
    directory = profile_dir(profile)
    return (
        f'Removed {account(ACCOUNT, profile)} from the list. Claude Code keeps the sign-in in {directory}; '
        f'to end it, run `{" ".join(f"{name}={shlex.quote(value)}" for name, value in _profile_env(directory).items())} '
        'claude auth logout`.'
    )


@cache
def _provider(directory: Path) -> 'ClaudeAgentProvider':
    """One provider per directory, so a profile's Claude Code processes and prompt cache outlive a model."""
    try:
        from pydantic_ai.providers.claude_agent import ClaudeAgentProvider
    except ImportError:
        raise UserError(_INSTALL) from None
    return ClaudeAgentProvider(config_dir=directory)


def model(name: str, *, profile: str) -> 'ClaudeAgentModel':
    """Claude Code's model `name` on the Claude Code login of `profile`."""
    directory = profile_dir(profile)
    if not directory.is_dir():
        raise UserError(f'{account(ACCOUNT, profile)} is not signed in. Run /login {account(ACCOUNT, profile)}.')
    try:
        from pydantic_ai.models.claude_agent import ClaudeAgentModel
    except ImportError:
        raise UserError(_INSTALL) from None
    return ClaudeAgentModel(name, provider=_provider(directory))
