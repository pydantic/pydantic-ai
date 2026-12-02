"""Drive a local Chrome or Chromium tab with raw Chrome DevTools Protocol commands (`browser_cdp`), loaded on demand.

The built-in `cdp_browser` plugin: harness `CDPBrowser` registered with `defer_loading=True`, so its tool schema
stays out of context and no browser starts until the model loads the capability and calls `browser_cdp`. If Chrome
or Chromium is unavailable, loading the capability returns a clear, actionable error instead of failing Pax startup.
"""

import shutil
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Generic

import anyio
import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, field_validator

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, ValidatedToolArgs
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness.cdp_browser import CDPBrowser
from pydantic_ai_harness.cdp_browser._client import find_chrome
from pydantic_ai_pax.builtin_plugins.chrome_download import (
    chrome_for_testing_platform,
    cloakbrowser_extra_args,
    cloakbrowser_platform,
    download_chrome_for_testing,
    download_cloakbrowser,
)
from pydantic_ai_pax.config import PERMISSIONS_SETTING
from pydantic_ai_pax.models.decision_model import decision_model
from pydantic_ai_pax.paths import state_dir
from pydantic_ai_pax.plugins import DepsT, Plugin, PluginHost
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, SettingsMenu
from pydantic_ai_pax.runtime.permissions import require_tool_approval
from pydantic_ai_pax.ui.menus.field_menu import first_error
from pydantic_ai_pax.ui.rendering import theme

CAPABILITY_ID = 'cdp_browser'
_DESCRIPTION = (
    'Browse the web in a real Chrome browser — open websites, search online (shopping, flights, docs, prices, etc.), '
    'fill forms, click buttons, read pages, and take screenshots using `browser_cdp`. Load whenever the user asks to '
    'look something up on a website or interact with a web page.'
)
_DESCRIPTION_WITH_DRIVER = (
    'Browse the web in a real Chrome browser — open websites, search online (shopping, flights, docs, prices, etc.), '
    'fill forms, click buttons, read pages, and interact with any site using a fast decision-model driver (`drive`) or '
    'raw CDP (`browser_cdp`). Load whenever the user asks to look something up on a website or do anything in a browser.'
)


class CDPBrowserSettings(BaseModel):
    """The JSON a `cdp_browser` declaration may carry: `CDPBrowser`'s configurable options."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    headless: bool = Field(default=True, description='Run Chrome without a window.')
    chrome_path: str | None = Field(
        default=None,
        description='Path to the Chrome or Chromium binary; leave blank to use `CHROME_PATH` or auto-detect.',
    )
    cloakbrowser: bool = Field(
        default=False,
        description='Pass CloakBrowser fingerprint flags on launch (use with a CloakBrowser binary).',
    )
    chrome_sandbox: bool = Field(
        default=True,
        description='Run Chrome with its renderer sandbox. Turn off only where the sandbox cannot start.',
    )
    user_data_dir: str | None = Field(
        default=None,
        description=(
            "Chrome profile directory reused across sessions; leave blank to use Pax's persistent profile "
            'under its state directory.'
        ),
    )
    allowed_domains: list[str] | None = Field(
        default=None,
        description='Domains the browser may reach; `None` allows every public host.',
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
    """Check Chrome availability on load and hold `browser_cdp` for approval outside `full` permission mode."""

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
        elif tool_def.capability_id == self.capability_id and not ctx.tool_call_approved:
            if self.permission_mode() != 'full':
                raise require_tool_approval('Browser access can reach external hosts.')
        return args


class CDPBrowserPlugin(Plugin[CDPBrowserSettings, DepsT]):
    """Deferred `CDPBrowser` capability with a settings menu and load-time Chrome availability check."""

    def __init__(self, host: PluginHost[DepsT], settings: CDPBrowserSettings) -> None:
        super().__init__(host, settings)
        self.driver_model: Model | None = None

    async def prepare(self) -> None:
        try:
            self.driver_model = await decision_model(self.host)
        except UserError as exc:  # Browser keeps working with raw `browser_cdp` when decision model fails to load.
            self.host.console.print(f'Browser driver is off: {exc}', style=theme.color(theme.WARNING), markup=False)
            self.driver_model = None

    def _permission_mode(self) -> str:
        with suppress(KeyError):
            return str(self.host.setting(PERMISSIONS_SETTING))
        # Fail closed when a host does not expose `run.permissions`.
        return 'read-only'

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        settings = self.settings
        profile_dir = settings.user_data_dir if settings.user_data_dir is not None else state_dir() / 'chrome-profile'
        extra_args = cloakbrowser_extra_args(headless=settings.headless) if settings.cloakbrowser else ()
        return (
            CDPBrowser[DepsT](
                id=CAPABILITY_ID,
                description=_DESCRIPTION_WITH_DRIVER if self.driver_model is not None else _DESCRIPTION,
                defer_loading=True,
                headless=settings.headless,
                allow_headless_override=True,
                allow_keep_open=True,
                chrome_path=settings.chrome_path,
                chrome_sandbox=settings.chrome_sandbox,
                user_data_dir=profile_dir,
                extra_args=extra_args,
                allowed_domains=settings.allowed_domains,
                block_private_addresses=settings.block_private_addresses,
                driver=self.driver_model,
            ),
            _CDPBrowserGuard[DepsT](
                capability_id=CAPABILITY_ID,
                chrome_path=settings.chrome_path,
                permission_mode=self._permission_mode,
            ),
        )

    def settings_menu(self) -> SettingsMenu:
        source = CDPBrowserSource(self.host)
        return SettingsMenu(
            source=source,
            actions={
                'download_chrome': partial(_download_chrome_action, source),
                'download_cloakbrowser': partial(_download_cloakbrowser_action, source),
            },
        )


_BOOL_CHOICES = ('true', 'false')

_ROWS: tuple[FieldRow, ...] = (
    FieldRow(
        key='headless',
        label='Headless',
        description='Run Chrome without a visible window.',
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
        key='download_chrome',
        label='Download Chrome',
        description='Download Google Chrome for Testing for this OS into Pax state and set Chrome path.',
        default='',
    ),
    FieldRow(
        key='download_cloakbrowser',
        label='Download CloakBrowser',
        description='Download CloakBrowser (fingerprint-patched Chromium) for this OS, set Chrome path, and enable CloakBrowser flags.',
        default='',
    ),
    FieldRow(
        key='cloakbrowser',
        label='CloakBrowser flags',
        description='Pass CloakBrowser fingerprint flags on launch. Enabled automatically by Download CloakBrowser.',
        default='false',
        choices=_BOOL_CHOICES,
        choice_labels={'true': 'on', 'false': 'off'},
        allow_custom=False,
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
        description="Chrome profile directory reused across sessions. Reset to use Pax's default profile.",
        default='',
    ),
    FieldRow(
        key='allowed_domains',
        label='Allowed domains',
        description='Comma-separated domains the browser may reach. Reset to allow every public host.',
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
        settings = self.settings
        if row.key == 'chrome_path':
            return settings.chrome_path or ''
        if row.key == 'download_chrome':
            try:
                return f'install ({chrome_for_testing_platform()})'
            except RuntimeError:
                return 'unsupported OS'
        if row.key == 'download_cloakbrowser':
            try:
                return f'install ({cloakbrowser_platform()})'
            except RuntimeError:
                return 'unsupported OS'
        if row.key == 'user_data_dir':
            return settings.user_data_dir or ''
        if row.key == 'allowed_domains':
            return ', '.join(settings.allowed_domains) if settings.allowed_domains is not None else ''
        return str(getattr(settings, row.key)).lower()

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
        if row.key in ('download_chrome', 'download_cloakbrowser'):
            return 'Nothing to reset.'
        data = self.settings.model_dump(mode='json')
        del data[row.key]
        self.save(CDPBrowserSettings.model_validate(data))
        return f'Reset {row.label}.'

    def save(self, settings: CDPBrowserSettings) -> None:
        self._host.save_settings(settings)

    def _updated(self, row: FieldRow, raw: str) -> CDPBrowserSettings:
        data = self.settings.model_dump(mode='json')
        value: JsonValue = raw
        if row.key == 'allowed_domains':
            value = [part.strip() for part in raw.split(',')]
        elif (
            row.key in ('headless', 'chrome_sandbox', 'block_private_addresses', 'cloakbrowser')
            and raw in _BOOL_CHOICES
        ):
            value = raw == 'true'
        data[row.key] = value
        return CDPBrowserSettings.model_validate(data)


async def _download_chrome_action(source: CDPBrowserSource[DepsT], dialogs: Dialogs) -> list[str]:
    """Download Chrome for Testing for the current OS and save its path as `chrome_path`."""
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
            description=f'Downloading Google Chrome for Testing ({plat}) into {dest}. Press Esc to cancel.',
            task=task,
        )
    except (RuntimeError, httpx.HTTPError, OSError) as exc:
        return [f'Download failed: {exc}']
    if not finished or not downloaded:
        return ['Download cancelled.']
    binary = downloaded[0]
    updated = source.settings.model_copy(update={'chrome_path': str(binary), 'cloakbrowser': False})
    source.save(updated)
    return [f'Downloaded Chrome for Testing to {binary} and saved Chrome path.']


async def _download_cloakbrowser_action(source: CDPBrowserSource[DepsT], dialogs: Dialogs) -> list[str]:
    """Download CloakBrowser for the current OS, save its path as `chrome_path`, and enable fingerprint flags."""
    try:
        plat = cloakbrowser_platform()
    except RuntimeError as exc:
        return [str(exc)]
    dest = state_dir() / 'cloakbrowser'
    downloaded: list[Path] = []

    async def task(show: Callable[[str], None]) -> None:
        downloaded.append(await download_cloakbrowser(dest, on_status=show))

    try:
        finished = await dialogs.wait(
            title='Download CloakBrowser',
            description=f'Downloading CloakBrowser ({plat}) into {dest}. Press Esc to cancel.',
            task=task,
        )
    except (RuntimeError, httpx.HTTPError, OSError) as exc:
        return [f'Download failed: {exc}']
    if not finished or not downloaded:
        return ['Download cancelled.']
    binary = downloaded[0]
    updated = source.settings.model_copy(update={'chrome_path': str(binary), 'cloakbrowser': True})
    source.save(updated)
    return [f'Downloaded CloakBrowser to {binary}, saved Chrome path, and enabled CloakBrowser flags.']
