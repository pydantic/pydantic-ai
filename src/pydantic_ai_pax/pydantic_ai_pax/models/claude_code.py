"""Claude Code sign-in and `claude-agent:` models, on Pydantic AI's Claude Agent provider.

Pax stores no Claude credentials. `/login claude-agent` runs the Claude Code executable's own
`claude auth login` and passes a sign-in code the user pastes straight to it. `claude-agent:` models run
through `ClaudeAgentProvider`, which starts that same signed-in Claude Code through the Claude Agent SDK.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn

from anyio import CancelScope, to_thread
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic.alias_generators import to_camel
from rich.console import Console
from rich.style import Style
from rich.text import Text

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.models import SignInCancelled
from pydantic_ai_pax.models.profiles import account, parse_model, split_profile
from pydantic_ai_pax.paths import config_dir as pax_config_dir, state_dir as pax_state_dir
from pydantic_ai_pax.plugins.menus import Dialogs
from pydantic_ai_pax.runtime.processes import absolute_program, windows_program
from pydantic_ai_pax.ui.prompt import line_input
from pydantic_ai_pax.ui.rendering import theme

if TYPE_CHECKING:
    from packaging.requirements import Requirement

    from pydantic_ai.models.claude_agent import ClaudeAgentModel

ACCOUNT = 'claude-agent'
CANCELLED = SignInCancelled('Claude Code sign-in cancelled.')
LOGIN_TIMEOUT = 300.0
"""Seconds a sign-in may wait for the browser or a pasted code."""
URL_TIMEOUT = 30.0
"""Seconds `claude auth login` may take to show its sign-in link."""
STATUS_TIMEOUT = 20.0
"""Seconds `claude auth status` or `claude auth logout` may take."""
STOP_TIMEOUT = 5.0
"""Seconds `claude` has to exit once asked to stop, before it is killed."""
_PASTE_PROMPT = 'Paste the code Claude Code shows (Esc cancels): '
_URL = re.compile(r'https://[^\s\x07\x1b]+')
_CSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
"""One terminal control sequence, as Claude Code colors its output with."""
_NUMBER = re.compile(r'\d+')
"""The numbers in a model name, which `_version` sorts by."""
_OTHER_LOGIN = frozenset(
    {
        # Core's `_ENV` in `pydantic_ai/providers/_claude_agent_sessions.py` blanks these before it starts Claude Code,
        # so the request is signed by the user's login and not by a key or endpoint set for another provider.
        # `tests/pax/test_claude_code.py` keeps the two lists identical.
        'ANTHROPIC_API_KEY',
        'ANTHROPIC_AUTH_TOKEN',
        'ANTHROPIC_BASE_URL',
        'ANTHROPIC_CUSTOM_HEADERS',
        'ANTHROPIC_UNIX_SOCKET',
        'CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR',
        'ANTHROPIC_PROFILE',
        'ANTHROPIC_IDENTITY_TOKEN',
        'ANTHROPIC_IDENTITY_TOKEN_FILE',
        'ANTHROPIC_FEDERATION_RULE_ID',
        'CLAUDE_CODE_USE_BEDROCK',
        'CLAUDE_CODE_USE_VERTEX',
        'CLAUDE_CODE_USE_FOUNDRY',
        'CLAUDE_CODE_USE_GATEWAY',
        'CLAUDE_CODE_USE_MANTLE',
        'CLAUDE_CODE_USE_ANTHROPIC_AWS',
        'CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD',
    }
)
"""Environment variables that would make Claude Code use an API key or another endpoint instead of its login."""


_RESTART = (
    'The Claude Agent SDK was installed, but this Pax process cannot import it yet. '
    'Restart Pax and run /login claude-agent again.'
)
"""Raised when this process can't use what was installed, such as after it imported the SDK that was replaced."""
_LATEST_FAMILIES = ('claude-fable-', 'claude-opus-')
"""The model families a sign-in prefers: it selects the newest of these, else the newest model."""


def sdk_dir() -> Path:
    """Where Pax installs the Claude Agent SDK: a folder of its own, outside any `uv tool` environment.

    `/update` rebuilds the `uv tool` environment Pax runs on from the extras it was installed with, which drops
    packages added by `uv pip install`. A folder under Pax's state folder stays across updates.
    """
    return pax_state_dir() / ACCOUNT / 'site-packages'


def add_sdk_path() -> None:
    """Let this Python import what `sdk_dir()` holds, after the modules it already has."""
    path = str(sdk_dir())
    if path not in sys.path:
        sys.path.append(path)
        importlib.invalidate_caches()


def _sdk_from_pax() -> bool:
    """Whether `claude_agent_sdk` is the copy in `sdk_dir()` rather than one in the Python Pax runs on."""
    module = importlib.import_module('claude_agent_sdk')
    file = getattr(module, '__file__', None)
    return file is not None and Path(file).resolve().is_relative_to(sdk_dir().resolve())


def _extra_requirements() -> list[Requirement]:
    """The `claude-agent` extra's requirements of the `pydantic-ai-slim` Pax runs."""
    from packaging.requirements import Requirement

    requirements: list[Requirement] = []
    for text in importlib.metadata.requires('pydantic-ai-slim') or ():
        requirement = Requirement(text)
        if requirement.marker is not None and requirement.marker.evaluate({'extra': 'claude-agent'}):
            requirements.append(requirement)
    return requirements


def _installed(requirement: Requirement) -> importlib.metadata.Distribution | None:
    """The distribution `requirement` names, when this Python has one that satisfies it."""
    try:
        found = importlib.metadata.distribution(requirement.name)
    except importlib.metadata.PackageNotFoundError:
        return None
    return found if requirement.specifier.contains(found.version, prereleases=True) else None


def _dependencies(found: importlib.metadata.Distribution) -> list[Requirement]:
    """`found`'s requirements that apply to this Python, without any extra."""
    from packaging.requirements import Requirement

    dependencies: list[Requirement] = []
    for text in found.requires or ():
        requirement = Requirement(text)
        if requirement.marker is None or requirement.marker.evaluate({'extra': ''}):
            dependencies.append(requirement)
    return dependencies


def sdk_requirements() -> list[str]:
    """The Claude Agent SDK requirements this Python does not satisfy, following what is installed's dependencies.

    Starts at the `claude-agent` extra of the `pydantic-ai-slim` Pax runs on, then walks the Requires-Dist of every
    package already installed, from the environment or from `sdk_dir()`, so that a package a newer SDK adds is
    found too. What is left goes into `sdk_dir()` with `--no-deps`: the environment already has the rest.
    """
    add_sdk_path()
    pending = _extra_requirements()
    missing: list[str] = []
    seen: set[str] = set()
    while pending:
        requirement = pending.pop()
        if requirement.name.lower() in seen:
            continue
        seen.add(requirement.name.lower())
        found = _installed(requirement)
        if found is None:
            # The marker was evaluated above. pip and uv see no active extra for a standalone requirement.
            requirement.marker = None
            missing.append(str(requirement))
            continue
        pending.extend(_dependencies(found))
    return missing


def sdk_installed() -> bool:
    """Whether this Pax can build `claude-agent:` models: the SDK is here, and enough for the `pydantic-ai-slim` it runs."""
    add_sdk_path()
    try:
        importlib.import_module('claude_agent_sdk')
        importlib.import_module('pydantic_ai.models.claude_agent')
    except ImportError:
        return False
    # A copy Pax installed itself is only good while it satisfies the `pydantic-ai-slim` this Pax runs.
    return not _sdk_from_pax() or not sdk_requirements()


def sdk_hint() -> str:
    """How to install the Claude Agent SDK; a `uv tool` install has no `pip` of its own."""
    from pydantic_ai_pax.cli.self_update import running

    pip = '' if running().tool else ', or `pip install "pydantic-ai-slim[claude-agent]"`'
    return f'Run /login claude-agent to install it{pip}.'


def install_command() -> list[str]:
    """How to install what `sdk_dir()` lacks: `uv pip`, else `pip`."""
    from pydantic_ai_pax.cli.self_update import find_uv

    target = str(sdk_dir())
    uv = find_uv()
    if uv is not None:
        return [uv, 'pip', 'install', '--no-config', '--python', sys.executable, '--no-deps', '--target', target]
    # pip skips an entry that already exists in the target folder unless `--upgrade` is given, and still succeeds.
    return [sys.executable, '-I', '-m', 'pip', 'install', '--isolated', '--upgrade', '--no-deps', '--target', target]


def install_sdk() -> None:
    """Install what `sdk_dir()` lacks, raising `UserError` when that fails."""
    add_sdk_path()
    requirements = sdk_requirements()
    # A copy of the SDK this process already imported stays in `sys.modules` when its files are replaced.
    loaded = bool(requirements) and sys.modules.get('claude_agent_sdk') is not None and _sdk_from_pax()
    while requirements:
        try:
            # A neutral directory, so a checkout's `uv.toml` config or `pip.py` cannot redirect or shadow the install.
            result = subprocess.run(
                [*install_command(), *requirements],
                cwd=tempfile.gettempdir(),
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                check=False,
            )
        except OSError as exc:
            raise UserError(_install_failed(str(exc), requirements)) from None
        if result.returncode != 0:
            raise UserError(_install_failed(_last_line(result.stderr) or _last_line(result.stdout), requirements))
        importlib.invalidate_caches()
        still = sdk_requirements()
        if still == requirements:
            # The environment's own copy comes before `sdk_dir()` on `sys.path`, so this install cannot help.
            named = _quoted(requirements)
            raise UserError(
                'The Claude Agent SDK in the Python Pax runs on does not match the pydantic-ai-slim Pax runs with: '
                f'{named}. Upgrade it with `uv pip install --upgrade {named}`, then run /login claude-agent again.'
            )
        requirements = still
    if loaded:
        raise UserError(_RESTART)


def _quoted(requirements: Sequence[str]) -> str:
    return ' '.join(f'"{item}"' for item in requirements)


def _install_failed(reason: str, requirements: Sequence[str]) -> str:
    detail = f': {reason}' if reason else ''
    return (
        f'Installing the Claude Agent SDK failed{detail}. '
        f'Install it yourself with `uv pip install --no-deps --target "{sdk_dir()}" {_quoted(requirements)}`, '
        'then run /login claude-agent again.'
    )


def _last_line(text: str | None) -> str:
    lines = [_URL.sub('<link>', _strip(line)) for line in (text or '').splitlines() if _strip(line)]
    return lines[-1] if lines else ''


async def ensure_sdk(console: Console) -> None:
    """Install the Claude Agent SDK and its bundled Claude Code when missing, as `/login` needs them."""
    if await to_thread.run_sync(sdk_installed):
        return
    console.print(
        'Installing the Claude Agent SDK and Claude Code (about 170 MB)' + '\u2026', style=theme.color(theme.INFO)
    )
    await to_thread.run_sync(install_sdk)
    if not await to_thread.run_sync(sdk_installed):
        raise UserError(_RESTART)


class AuthStatus(BaseModel):
    """What `claude auth status --json` says about a Claude Code login."""

    model_config = ConfigDict(alias_generator=to_camel)

    logged_in: bool = False
    email: str | None = None
    subscription_type: str | None = None


def claude_command() -> list[str]:
    """The `claude` executable: the one bundled with `claude-agent-sdk`, else the one installed for the user.

    Raises:
        UserError: When Claude Code cannot be found.
    """
    add_sdk_path()
    with suppress(ImportError):
        package = Path(str(importlib.import_module('claude_agent_sdk').__file__)).parent
        bundled = package / '_bundled' / ('claude.exe' if os.name == 'nt' else 'claude')
        if bundled.is_file():
            return [str(bundled)]
    found = windows_program('claude') if os.name == 'nt' else absolute_program('claude')
    if found is not None:
        return [found]
    locations = (
        [Path.home() / '.local/bin/claude.exe']
        if os.name == 'nt'
        else [
            Path.home() / '.npm-global/bin/claude',
            Path('/usr/local/bin/claude'),
            Path.home() / '.local/bin/claude',
            Path.home() / 'node_modules/.bin/claude',
            Path.home() / '.yarn/bin/claude',
            Path.home() / '.claude/local/claude',
        ]
    )
    for location in locations:
        if location.is_file():
            return [str(location)]
    raise UserError(
        'Claude Code is not installed. Run /login claude-agent to install the Claude Agent SDK, with its '
        'bundled Claude Code, or install Claude Code itself.'
    )


def profile_config_dir(profile: str) -> Path:
    """Where a profile's Claude Code keeps its configuration and login, passed as `CLAUDE_CONFIG_DIR`."""
    return pax_config_dir() / ACCOUNT / profile


def claude_environment(profile: str | None = None) -> dict[str, str]:
    """The environment to run `claude` in: its own login, and the profile's configuration directory."""
    env = {name: value for name, value in os.environ.items() if name not in _OTHER_LOGIN}
    if profile is not None:
        env['CLAUDE_CONFIG_DIR'] = str(profile_config_dir(profile))
    return env


def _auth(*args: str, profile: str | None) -> subprocess.CompletedProcess[str]:
    """Run a `claude auth` command that takes no input."""
    try:
        return subprocess.run(
            [*claude_command(), 'auth', *args],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            env=claude_environment(profile),
            stdin=subprocess.DEVNULL,
            check=False,
            timeout=STATUS_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise UserError(f'claude auth {args[0]} did not answer within {STATUS_TIMEOUT:g} seconds.') from None
    except OSError as exc:
        raise UserError(f'claude auth {args[0]} could not start: {exc}') from None


def status(profile: str | None = None) -> AuthStatus:
    """Whether Claude Code is signed in, and to which account, for the default or a profile's login."""
    result = _auth('status', '--json', profile=profile)
    try:
        return AuthStatus.model_validate_json(result.stdout)
    except ValidationError:
        raise UserError('Claude Code returned a sign-in status Pax cannot read.') from None


def logout(profile: str | None = None) -> str:
    """Sign Claude Code out of its login: `claude auth logout`."""
    result = _auth('logout', profile=profile)
    if result.returncode != 0:
        raise UserError(_failure([result.stdout, result.stderr], command='logout'))
    return f'Signed out of {_account_label(profile)}.'


class RunningLogin:
    """A running `claude auth login`: the process and what it has written so far."""

    def __init__(self, process: subprocess.Popen[str]) -> None:
        self.process = process
        self.output: queue.Queue[str | None] = queue.Queue()
        self.seen: list[str] = []
        self.done = threading.Event()

    def send(self, code: str) -> None:
        """Give the process a code the user pasted."""
        assert self.process.stdin is not None  # Popen was given stdin=PIPE.
        try:
            self.process.stdin.write(code + '\n')
            self.process.stdin.flush()
        except OSError:  # The process ended while the code was being typed, as the browser finished.
            pass


def start_login(profile: str | None = None) -> RunningLogin:
    """Start `claude auth login` for the default or a profile's login, reading its output in a thread."""
    try:
        process = subprocess.Popen(
            [*claude_command(), 'auth', 'login'],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            env=claude_environment(profile),
        )
    except OSError as exc:
        raise UserError(f'claude auth login could not start: {exc}') from None
    running = RunningLogin(process=process)
    threading.Thread(target=_read, args=(running,), daemon=True).start()
    return running


def _read(running: RunningLogin) -> None:
    assert running.process.stdout is not None  # Popen was given stdout=PIPE.
    with running.process.stdout:
        for line in running.process.stdout:
            running.seen.append(line)
            running.output.put(line)
    running.output.put(None)
    running.done.set()


def authorization_url(running: RunningLogin, *, timeout: float | None = None) -> str | None:
    """The link `claude auth login` prints to sign in, or `None` when it exits or shows none in `timeout`."""
    deadline = time.monotonic() + (URL_TIMEOUT if timeout is None else timeout)
    while time.monotonic() < deadline:
        try:
            line = running.output.get(timeout=0.05)
        except queue.Empty:
            if running.process.poll() is not None:
                return None
            continue
        if line is None:
            return None
        if found := _URL.search(_strip(line)):
            return found.group(0)
    return None


async def login(
    *, console: Console, account: str = ACCOUNT, dialogs: Dialogs | None = None, reuse: bool = False
) -> str:
    """Sign in through Claude Code's own `claude auth login`, for the default account or `account`'s profile.

    `console` shows the link and takes a pasted code when the browser cannot reach this machine. With
    `dialogs`, the link shows on their waiting screen instead, and dismissing it cancels the sign-in.
    `reuse` keeps a login Claude Code already has.
    """
    _, profile = split_profile(account)
    who = _account_label(profile)
    await ensure_sdk(console)
    if reuse:
        with suppress(UserError):  # Signing in settles a status that can't be read.
            if (info := await to_thread.run_sync(partial(status, profile))).logged_in:
                return f'{_connected(info, profile)} Run /login {_model_prefix(profile)} again to switch accounts.'
    running = await to_thread.run_sync(partial(start_login, profile))
    try:
        if dialogs is not None:
            return await _login_with_dialogs(running, dialogs=dialogs, who=who, profile=profile)
        return await _login_in_terminal(running, console=console, who=who, profile=profile)
    finally:
        with CancelScope(shield=True):
            await to_thread.run_sync(_stop, running.process)


async def _login_in_terminal(running: RunningLogin, *, console: Console, who: str, profile: str | None) -> str:
    url = await to_thread.run_sync(partial(authorization_url, running))
    if url is None:
        _failed(running)
    console.print(f'Sign in to {who} in your browser. Waiting up to five minutes.', style=theme.color(theme.INFO))
    console.print(Text(url, style=Style(link=url)), highlight=False)
    console.print(
        'If the browser cannot reach this machine (for example over SSH), paste the code Claude Code shows.',
        style=theme.color(theme.MUTED),
    )
    waited = await _wait(running, console=console, timeout=LOGIN_TIMEOUT)
    if waited == 'cancelled':
        return CANCELLED
    if waited == 'timeout':
        raise UserError(_timed_out(profile))
    return await _finished(running, profile)


async def _login_with_dialogs(running: RunningLogin, *, dialogs: Dialogs, who: str, profile: str | None) -> str:
    result: list[str] = [CANCELLED]

    async def authorize(show: Callable[[str], None]) -> None:
        url = await to_thread.run_sync(partial(authorization_url, running))
        if url is None:
            _failed(running)
        show(f'Open this link to sign in:\n\n{url}')
        if await _wait(running, timeout=LOGIN_TIMEOUT) == 'timeout':
            raise UserError(_timed_out(profile))
        result[0] = await _finished(running, profile)

    description = (
        f'Sign in to {who} in your browser. This closes by itself once Claude Code has the sign-in; '
        f'if it asks for a code, run /login {_model_prefix(profile)} in the terminal instead.'
    )
    if not await dialogs.wait(title=f'Signing in to {who}', description=description, task=authorize):
        return CANCELLED
    return result[0]


async def _wait(
    running: RunningLogin, *, timeout: float, console: Console | None = None
) -> Literal['done', 'cancelled', 'timeout']:
    """Wait for `claude auth login` to finish, feeding it a pasted code when there is a `console`.

    `'cancelled'` when the user dismissed the pasted code, `'timeout'` when the deadline passed.
    """
    # Since `anyio` 4.17.0 a cancelled `run_sync` waits for its thread; this one ends only once the process is stopped.
    exited = asyncio.ensure_future(to_thread.run_sync(running.process.wait, abandon_on_cancel=True))
    prompt: asyncio.Task[str | None] | None = None
    try:
        async with asyncio.timeout(timeout):
            while True:
                if console is None:
                    await asyncio.wait({exited})
                    break
                prompt = asyncio.ensure_future(line_input.read_line(_PASTE_PROMPT, console=console, hidden=True))
                done, _pending = await asyncio.wait({exited, prompt}, return_when=asyncio.FIRST_COMPLETED)
                if exited in done:
                    prompt.cancel()
                    await asyncio.gather(prompt, return_exceptions=True)
                    prompt = None
                    break
                text = prompt.result()
                prompt = None
                if text is None:
                    return 'cancelled'
                if text := text.strip():
                    await to_thread.run_sync(partial(running.send, text))
            await exited
    except TimeoutError:
        return 'timeout'
    finally:
        if prompt is not None:
            prompt.cancel()
            await asyncio.gather(prompt, return_exceptions=True)
        if not exited.done():
            exited.cancel()
            await asyncio.gather(exited, return_exceptions=True)
    return 'done'


async def _finished(running: RunningLogin, profile: str | None) -> str:
    """The message for a `claude auth login` that exited, saying what Claude Code now holds."""
    lines = await to_thread.run_sync(_complete, running)
    if running.process.returncode != 0:
        raise UserError(_failure(lines))
    info = await to_thread.run_sync(partial(status, profile))
    if not info.logged_in:
        raise UserError('claude auth login finished, but claude auth status shows no login.')
    return _connected(info, profile)


def _connected(info: AuthStatus, profile: str | None) -> str:
    details = ' '.join(filter(None, [info.email, info.subscription_type]))
    suffix = f' ({details})' if details else ''
    return f'{_account_label(profile)} connected{suffix}. Use {_model_prefix(profile)}:MODEL.'


def _complete(running: RunningLogin) -> list[str]:
    """Everything the process wrote, once its output has ended."""
    running.done.wait(1)
    return running.seen


def _account_label(profile: str | None) -> str:
    return 'Claude Code' if profile is None else f'Claude Code profile {profile}'


def _model_prefix(profile: str | None) -> str:
    return account(ACCOUNT, profile)


def _timed_out(profile: str | None) -> str:
    return f'Claude Code login timed out. Run /login {_model_prefix(profile)} to try again.'


def _failed(running: RunningLogin) -> NoReturn:
    """Raise the failure for a `claude auth login` that printed no link."""
    if running.process.poll() is not None:
        raise UserError(_failure(_complete(running)))
    raise UserError(f'claude auth login showed no sign-in link within {URL_TIMEOUT:g} seconds.')


def _strip(line: str) -> str:
    """`line` without the terminal escapes Claude Code wraps its output in."""
    out: list[str] = []
    index = 0
    while index < len(line):
        char = line[index]
        if char == '\x1b':
            if line.startswith(']8;;', index + 1):  # An OSC 8 hyperlink: ESC ]8;;, the link, and BEL.
                end = line.find('\x07', index + 5)
                index = len(line) if end == -1 else end + 1
                continue
            if (csi := _CSI.match(line, index)) is not None:
                index = csi.end()
                continue
        out.append(char)
        index += 1
    return ''.join(out).strip()


def _failure(output: Sequence[str], *, command: str = 'login') -> str:
    return f'claude auth {command} failed: {_last_line("".join(output)) or "no output"}'


def _stop(process: subprocess.Popen[str]) -> None:
    """Stop `claude` if it is still running, and close its input."""
    if process.stdin is not None:
        with suppress(OSError):
            process.stdin.close()
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(STOP_TIMEOUT)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def default_model(models: Sequence[str]) -> str:
    """The newest Fable or Opus model among `models`, else the newest model.

    `models` are names as `/model` saves them, such as `claude-agent:claude-opus-5-5`.
    """
    latest = [model for model in models if _bare(model).startswith(_LATEST_FAMILIES)]
    return max(latest or list(models), key=_version)


def _version(model: str) -> tuple[int, ...]:
    """The numbers in a model's name, so `claude-opus-5-5` sorts above `claude-fable-5-2`."""
    return tuple(int(number) for number in _NUMBER.findall(_bare(model)))


def _bare(model: str) -> str:
    """`claude-agent:claude-opus-5-5` as `claude-opus-5-5`."""
    return model.partition(':')[2] or model


def model(name: str) -> ClaudeAgentModel:
    """`claude-agent[@PROFILE]:NAME` as core's `ClaudeAgentModel`, on the profile's Claude Code login."""
    ref = parse_model(name)
    add_sdk_path()
    try:
        from pydantic_ai.models.claude_agent import ClaudeAgentModel, ClaudeAgentModelSettings
        from pydantic_ai.providers.claude_agent import ClaudeAgentProvider
    except ImportError as exc:
        raise UserError(f'Claude Code models need the Claude Agent SDK. {sdk_hint()}') from exc
    settings = (
        ClaudeAgentModelSettings(claude_agent_config_dir=profile_config_dir(ref.profile)) if ref.profile else None
    )
    # The SDK would otherwise fall back to its own `PATH` lookup for `claude`.
    return ClaudeAgentModel(ref.name, provider=ClaudeAgentProvider(cli_path=claude_command()[0]), settings=settings)
