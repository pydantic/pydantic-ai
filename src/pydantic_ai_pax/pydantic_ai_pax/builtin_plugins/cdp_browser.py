"""Drive a local Chrome or Chromium tab with raw Chrome DevTools Protocol commands (`browser_cdp`), loaded on demand.

The built-in `cdp_browser` plugin: harness `CDPBrowser` registered with `defer_loading=True`, so its tool schema
stays out of context and no browser starts until the model loads the capability and calls a browser tool. If Chrome
or Chromium is unavailable, loading the capability returns a clear, actionable error instead of failing Pax startup.

Each is off until turned on in its settings: `browser_drive`, which reaches a goal on a page with `run.decision_model`;
a kept `user_data_dir` profile; the model showing the window; and the model handing its page to you in a plain window.
"""

import shutil
import zipfile
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Generic

import anyio
import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, field_validator, model_validator

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, ValidatedToolArgs
from pydantic_ai.exceptions import ModelRetry, SkipToolExecution, UserError
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.tools import ToolDefinition, ToolDenied
from pydantic_ai_harness._capability_tree import capabilities_of_type
from pydantic_ai_harness.cdp_browser import CDPBrowser
from pydantic_ai_harness.cdp_browser._client import find_chrome
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.plan_mode import PlanModeGuard
from pydantic_ai_pax.builtin_plugins.chrome_download import chrome_for_testing_platform, download_chrome_for_testing
from pydantic_ai_pax.config import PERMISSIONS_SETTING
from pydantic_ai_pax.models.decision_model import decision_model
from pydantic_ai_pax.paths import state_dir
from pydantic_ai_pax.plugins import DepsT, Plugin, PluginHost
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, SettingsMenu
from pydantic_ai_pax.runtime.permissions import require_tool_approval
from pydantic_ai_pax.ui.menus.field_menu import first_error
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

CAPABILITY_ID = 'cdp_browser'
_DESCRIPTION = (
    'Drive a local Chrome tab: open pages, click, fill forms and read content with `browser_cdp`. '
    'Load it when a task needs a website.'
)
_DESCRIPTION_WITH_DRIVER = (
    'Drive a local Chrome tab: open pages, click, fill forms and read content with `browser_cdp`, '
    'and reach a goal on a page step by step with `browser_drive`. Load it when a task needs a website.'
)


class CDPBrowserSettings(BaseModel):
    """The JSON a `cdp_browser` declaration may carry: `CDPBrowser`'s configurable options."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    headless: bool = Field(
        default=True,
        description='Run Chrome without a window; a visible window lets the model paste from your desktop clipboard.',
    )
    chrome_path: str | None = Field(
        default=None,
        description='Path to the Chrome or Chromium binary; leave blank to use `CHROME_PATH` or auto-detect.',
    )
    chrome_sandbox: bool = Field(
        default=True,
        description='Run Chrome with its renderer sandbox. Turn off only where the sandbox cannot start.',
    )
    user_data_dir: str | None = Field(
        default=None,
        description=(
            "Chrome profile directory kept across sessions, sign-ins included, relative to Pax's state directory; "
            'leave blank for a throwaway one.'
        ),
    )
    drive: bool = Field(
        default=False,
        description=(
            'Offer `browser_drive`, which sends page text, URLs and form values to `run.decision_model`, '
            'and to the main model to write form text and break ties.'
        ),
    )
    headless_override: bool = Field(default=False, description='Let the model show or hide the Chrome window.')
    keep_open: bool = Field(
        default=False,
        description=(
            'Let the model reopen its page in a plain Chrome window after its turn, outside the egress guard; '
            'browser calls fail until you close it. Needs a profile directory.'
        ),
    )
    allowed_domains: list[str] | None = Field(
        default=None,
        description=(
            'Domains that navigation and page data requests (`fetch`, XHR, WebSocket) may reach; images and other '
            'subresources are not limited. `None` allows every public host.'
        ),
    )
    block_private_addresses: bool = Field(
        default=True,
        description='Refuse loopback, private, and link-local addresses. Turn off to reach a local dev server.',
    )

    @field_validator('chrome_path', 'user_data_dir')
    @classmethod
    def _non_blank_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError('Enter a path, or reset to use the default.')
        return stripped

    @field_validator('allowed_domains')
    @classmethod
    def _non_empty_domains(cls, domains: list[str] | None) -> list[str] | None:
        if domains is None:
            return None
        cleaned = [domain.strip() for domain in domains if domain.strip()]
        if not cleaned:
            raise ValueError('Name at least one domain, or reset to allow every public host.')
        return cleaned

    @model_validator(mode='after')
    def _keep_open_needs_profile(self) -> 'CDPBrowserSettings':
        if self.keep_open and self.user_data_dir is None:
            raise ValueError('Keeping Chrome open needs a profile directory to attach to; set Profile directory first.')
        return self


def _profile_dir(settings: CDPBrowserSettings) -> Path | None:
    """The kept profile: a relative `user_data_dir` under Pax's state directory, an absolute one as given."""
    return None if settings.user_data_dir is None else state_dir() / Path(settings.user_data_dir).expanduser()


def _executable_exists(path: str) -> bool:
    return bool(shutil.which(path)) or Path(path).is_file()


def _check_chrome_available(chrome_path: str | None) -> None:
    """Verify a Chrome or Chromium binary is reachable, raising `FileNotFoundError` with setup guidance otherwise."""
    if chrome_path is not None:
        if not _executable_exists(chrome_path):
            raise FileNotFoundError(
                f'Chrome or Chromium was not found at {chrome_path!r}. '
                'Install Google Chrome or Chromium, or update `chrome_path` with `/plugins configure cdp_browser` '
                '(or reset it to auto-detect).'
            )
        return
    try:
        found = find_chrome()
    except FileNotFoundError:
        raise FileNotFoundError(
            'Chrome or Chromium is not available: no browser binary was found. '
            'Install Google Chrome or Chromium, set `CHROME_PATH`, or configure `chrome_path` with '
            '`/plugins configure cdp_browser`.'
        ) from None
    if not _executable_exists(found):
        raise FileNotFoundError(
            f'Chrome or Chromium was not found at {found!r} (from `CHROME_PATH`). '
            'Install Google Chrome or Chromium, update `CHROME_PATH`, or configure `chrome_path` with '
            '`/plugins configure cdp_browser`.'
        )


@dataclass
class _CDPBrowserGuard(AbstractCapability[DepsT]):
    """Check Chrome on load, hold browser calls for approval outside `full`, and refuse `browser_drive` when planning."""

    capability_id: str
    chrome_path: str | None
    permission_mode: Callable[[], str]

    async def before_tool_execute(
        self,
        ctx: RunContext[DepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        if tool_def.tool_kind == 'capability-load' and args.get('id') == self.capability_id:
            try:
                await anyio.to_thread.run_sync(_check_chrome_available, self.chrome_path)
            except FileNotFoundError as exc:
                raise ModelRetry(str(exc)) from None
        elif tool_def.capability_id == self.capability_id:
            modes = self._modes(ctx)
            drive = tool_def.name == 'browser_drive'
            if drive and modes & {'plan', 'read-only'}:
                raise SkipToolExecution(
                    ToolDenied(
                        '`browser_drive` acts on pages without asking per step, so it is off in plan and read-only '
                        'modes; use `browser_cdp`.'
                    )
                )
            if not ctx.tool_call_approved and modes != {'full'}:
                raise require_tool_approval(
                    'Browser access can reach external hosts'
                    + (
                        ', and `browser_drive` sends page text to the decision model and the main model.'
                        if drive
                        else '.'
                    )
                )
        return args

    def _modes(self, ctx: RunContext[DepsT]) -> set[str]:
        """The run's permission modes, plus `plan` while plan mode is on.

        The run's `Permissions` modes win over the saved setting, so a mode the session narrows for a turn, such as
        read-only after plan mode is switched on mid-turn, applies here too.
        """
        bound = ctx.capabilities.values()
        modes = {permissions.mode_for(ctx) for permissions in capabilities_of_type(bound, Permissions)}
        modes = modes or {self.permission_mode()}
        if any(guard.is_active(ctx) for guard in capabilities_of_type(bound, PlanModeGuard)):
            modes.add('plan')
        return modes


class CDPBrowserPlugin(Plugin[CDPBrowserSettings, DepsT]):
    """Deferred `CDPBrowser` capability with a settings menu and load-time Chrome availability check."""

    def __init__(self, host: PluginHost[DepsT], settings: CDPBrowserSettings) -> None:
        super().__init__(host, settings)
        self.driver: Model | None = None
        """The `run.decision_model` model that drives `browser_drive`, read by `prepare` when `drive` is on."""

    async def prepare(self) -> None:
        if not self.settings.drive:
            return
        try:
            self.driver = await decision_model(self.host)
        except UserError as exc:
            # `browser_cdp` works without a driver, so a decision model that cannot be built only turns off `browser_drive`.
            problem = str(exc)
        else:
            if self.driver is not None:
                return
            problem = 'set run.decision_model with /model decision.'
        self.host.warn(f'Browser driver is off: {problem}')

    def _permission_mode(self) -> str:
        with suppress(KeyError):
            return str(self.host.setting(PERMISSIONS_SETTING))
        # Fail closed when a host does not expose `run.permissions`.
        return 'read-only'

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        settings = self.settings
        return (
            CDPBrowser[DepsT](
                id=CAPABILITY_ID,
                description=_DESCRIPTION if self.driver is None else _DESCRIPTION_WITH_DRIVER,
                defer_loading=True,
                headless=settings.headless,
                allow_headless_override=settings.headless_override,
                allow_keep_open=settings.keep_open,
                chrome_path=settings.chrome_path,
                chrome_sandbox=settings.chrome_sandbox,
                user_data_dir=_profile_dir(settings),
                allowed_domains=settings.allowed_domains,
                block_private_addresses=settings.block_private_addresses,
                driver=self.driver,
            ),
            _CDPBrowserGuard[DepsT](
                capability_id=CAPABILITY_ID,
                chrome_path=settings.chrome_path,
                permission_mode=self._permission_mode,
            ),
        )

    def settings_menu(self) -> SettingsMenu:
        source = CDPBrowserSource(self.host)
        return SettingsMenu(source=source, actions={DOWNLOAD_CHROME: partial(download_chrome, source)})


_BOOL_CHOICES = ('true', 'false')
DOWNLOAD_CHROME = 'download_chrome'
"""The row that downloads Chrome for Testing, an action rather than a setting."""

_ROWS: tuple[FieldRow, ...] = (
    FieldRow(
        key='headless',
        label='Headless',
        description='Headless hides Chrome; a visible window lets the model paste from your desktop clipboard.',
        default='true',
        choices=_BOOL_CHOICES,
        choice_labels={'true': 'headless', 'false': 'visible window'},
        allow_custom=False,
    ),
    FieldRow(
        key='chrome_path',
        label='Chrome path',
        description='Path to the Chrome or Chromium binary. Reset to use CHROME_PATH or auto-detect.',
        default='',
    ),
    FieldRow(
        key=DOWNLOAD_CHROME,
        label='Download Chrome',
        description="Download Google's Chrome for Testing into Pax's state directory and use it as the Chrome path.",
        default='',
    ),
    FieldRow(
        key='chrome_sandbox',
        label='Renderer sandbox',
        description='Run Chrome with its renderer sandbox. Turn off only where the sandbox cannot start.',
        default='true',
        choices=_BOOL_CHOICES,
        choice_labels={'true': 'on', 'false': 'off'},
        allow_custom=False,
    ),
    FieldRow(
        key='user_data_dir',
        label='Profile directory',
        description='Chrome profile kept across sessions, sign-ins included; a relative path is under the state directory.',
        default='',
    ),
    FieldRow(
        key='drive',
        label='Browser driver',
        description=(
            'Offer browser_drive, which sends page text, URLs and form values to run.decision_model, '
            'and to the main model to write form text and break ties.'
        ),
        default='false',
        choices=_BOOL_CHOICES,
        choice_labels={'true': 'on', 'false': 'off'},
        allow_custom=False,
    ),
    FieldRow(
        key='headless_override',
        label='Model shows window',
        description='Let the model show or hide the Chrome window.',
        default='false',
        choices=_BOOL_CHOICES,
        choice_labels={'true': 'allowed', 'false': 'off'},
        allow_custom=False,
    ),
    FieldRow(
        key='keep_open',
        label='Model keeps Chrome open',
        description=(
            'Let the model reopen its page in a plain Chrome window after its turn, outside the egress guard; '
            'browser calls fail until you close it. Needs a profile directory.'
        ),
        default='false',
        choices=_BOOL_CHOICES,
        choice_labels={'true': 'allowed', 'false': 'off'},
        allow_custom=False,
    ),
    FieldRow(
        key='allowed_domains',
        label='Allowed domains',
        description=(
            'Comma-separated domains that navigation and page data requests may reach; subresources are not limited. '
            'Reset to allow every public host.'
        ),
        default='',
    ),
    FieldRow(
        key='block_private_addresses',
        label='Block private addresses',
        description='Refuse loopback, private, and link-local addresses. Turn off to reach a local dev server.',
        default='true',
        choices=_BOOL_CHOICES,
        choice_labels={'true': 'blocked', 'false': 'allowed'},
        allow_custom=False,
    ),
)


_CURRENT: dict[str, Callable[[CDPBrowserSettings], str]] = {
    'headless': lambda settings: str(settings.headless).lower(),
    'chrome_path': lambda settings: settings.chrome_path or '',
    DOWNLOAD_CHROME: lambda settings: _download_label(),
    'chrome_sandbox': lambda settings: str(settings.chrome_sandbox).lower(),
    'user_data_dir': lambda settings: settings.user_data_dir or '',
    'drive': lambda settings: str(settings.drive).lower(),
    'headless_override': lambda settings: str(settings.headless_override).lower(),
    'keep_open': lambda settings: str(settings.keep_open).lower(),
    'allowed_domains': lambda settings: ', '.join(settings.allowed_domains or ()),
    'block_private_addresses': lambda settings: str(settings.block_private_addresses).lower(),
}
"""Each row's value as the menu shows it, read field by field so a renamed field fails type checking."""


class CDPBrowserSource(Generic[DepsT]):
    """The settings menu's rows, read from and saved straight to the plugin's settings."""

    title = 'CDP Browser'

    def __init__(self, host: PluginHost[DepsT]) -> None:
        self._host = host

    @property
    def settings(self) -> CDPBrowserSettings:
        """The saved settings, including edits made earlier in this menu."""
        return self._host.settings(CDPBrowserSettings)

    def rows(self) -> list[FieldRow]:
        return list(_ROWS)

    def current(self, row: FieldRow) -> str:
        return _CURRENT[row.key](self.settings)

    def problem(self, row: FieldRow, text: str) -> str | None:
        try:
            self._updated(row, text)
        except ValidationError as exc:
            return first_error(exc)
        return None

    def apply(self, row: FieldRow, raw: str) -> str:
        self.save(self._updated(row, raw))
        return f'Saved {row.label}.'

    def reset(self, row: FieldRow) -> str:
        if row.key == DOWNLOAD_CHROME:
            return 'Nothing to reset.'
        data = self.settings.model_dump(mode='json')
        del data[row.key]
        try:
            settings = CDPBrowserSettings.model_validate(data)
        except ValidationError as exc:
            return first_error(exc)
        self.save(settings)
        return f'Reset {row.label}.'

    def save(self, settings: CDPBrowserSettings) -> None:
        self._host.save_settings(settings)

    def _updated(self, row: FieldRow, raw: str) -> CDPBrowserSettings:
        data = self.settings.model_dump(mode='json')
        value: JsonValue = raw
        if row.key == 'allowed_domains':
            value = [part.strip() for part in raw.split(',')]
        elif row.choices == _BOOL_CHOICES and raw in _BOOL_CHOICES:
            value = raw == 'true'
        data[row.key] = value
        return CDPBrowserSettings.model_validate(data)


def _download_label() -> str:
    try:
        return f'install ({chrome_for_testing_platform()})'
    except RuntimeError:
        return 'not available on this system'


async def download_chrome(source: CDPBrowserSource[DepsT], dialogs: Dialogs) -> list[str]:
    """Download Chrome for Testing for this system and save it as the Chrome path."""
    try:
        plat = chrome_for_testing_platform()
    except RuntimeError as exc:
        return [str(exc)]
    dest = state_dir() / 'chrome-for-testing'
    downloaded: list[Path] = []

    async def task(show: Callable[[str], None]) -> None:
        downloaded.append(await download_chrome_for_testing(dest, on_status=show))

    try:
        finished = await dialogs.wait(
            title='Download Chrome',
            description=f'Downloading Chrome for Testing ({plat}) into {terminal_text(str(dest), keep="")}. Press Esc to cancel.',
            task=task,
        )
    except (RuntimeError, ValueError, httpx.HTTPError, OSError, zipfile.BadZipFile) as exc:
        return [f'Download failed: {exc}']
    if not finished:
        return ['Download cancelled.']
    source.save(source.settings.model_copy(update={'chrome_path': str(downloaded[0])}))
    return [
        f'Downloaded Chrome for Testing to {terminal_text(str(downloaded[0]), keep="")} and saved it as the Chrome path.'
    ]
