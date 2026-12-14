"""Drive a local Chrome or Chromium tab with raw Chrome DevTools Protocol commands (`browser_cdp`), loaded on demand.

The built-in `cdp_browser` plugin, off by default so the agent never drives a browser you didn't turn on: harness `CDPBrowser` registered with `defer_loading=True`, so its tool schema
stays out of context and no browser starts until the model loads the capability and calls `browser_cdp`. If Chrome
or Chromium is unavailable, loading the capability returns a clear, actionable error instead of failing Pax startup.
"""

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Generic

import anyio
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, field_validator

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AgentCapability, ValidatedToolArgs
from pydantic_ai_harness.cdp_browser import (
    DEFAULT_ALLOWED_CDP_METHODS,
    FILE_UPLOAD_CDP_METHODS,
    CDPBrowser,
    uploads_outside,
)
from pydantic_ai_harness.cdp_browser._client import find_chrome
from pydantic_ai_pax.plugins import DepsT, Plugin, PluginHost, SessionEnd
from pydantic_ai_pax.plugins.menus import FieldRow, SettingsMenu
from pydantic_ai_pax.runtime.permissions import ToolHoldGuard, host_permission_mode
from pydantic_ai_pax.runtime.session import latest_workspace_ref, local_workspace_provider
from pydantic_ai_pax.ui.menus.field_menu import first_error

CAPABILITY_ID = 'cdp_browser'
_DESCRIPTION = 'Drive a Chrome tab with raw Chrome DevTools Protocol commands (`browser_cdp`).'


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

    @field_validator('chrome_path')
    @classmethod
    def _non_blank_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError('Enter a path to Chrome or Chromium, or reset to auto-detect.')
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


class CDPBrowserPlugin(Plugin[CDPBrowserSettings, DepsT]):
    """Deferred `CDPBrowser` capability with a settings menu and load-time Chrome availability check.

    One Chrome serves every prompt of the session, delegated tasks included, one command at a time, and closes when
    the session ends or the plugin unloads. Uploads are allowed; one from outside the workspace, or any in a sandbox
    conversation, is held for approval in every permission mode.
    """

    def __init__(self, host: PluginHost[DepsT], settings: CDPBrowserSettings) -> None:
        super().__init__(host, settings)
        self._browser = CDPBrowser[DepsT](
            id=CAPABILITY_ID,
            description=_DESCRIPTION,
            defer_loading=True,
            session_scope='agent',
            headless=settings.headless,
            chrome_path=settings.chrome_path,
            chrome_sandbox=settings.chrome_sandbox,
            allowed_domains=settings.allowed_domains,
            block_private_addresses=settings.block_private_addresses,
            allowed_methods=(*DEFAULT_ALLOWED_CDP_METHODS, *FILE_UPLOAD_CDP_METHODS),
        )

    def _permission_mode(self) -> str:
        return host_permission_mode(self.host.setting)

    async def _check_available(self) -> str | None:
        try:
            await anyio.to_thread.run_sync(_check_chrome_available, self.settings.chrome_path)
        except FileNotFoundError as exc:
            return str(exc)
        return None

    async def _upload_hold(self, ctx: RunContext[DepsT], args: ValidatedToolArgs) -> str | None:
        # Chrome reads this machine's files, so in a sandbox even a launch-folder file may be one the sandbox lacks.
        ref = latest_workspace_ref(ctx.messages)
        sandboxed = ref is not None and ref.provider != local_workspace_provider()
        root = None if sandboxed else self.host.directory
        if not (outside := await uploads_outside(str(args.get('method')), args.get('params'), root=root)):
            return None
        # Name the file Chrome will read, which a symlink can hide.
        files = ', '.join(
            f'{u.written} -> {u.resolved}' if u.resolved is not None and str(u.resolved) != u.written else u.written
            for u in outside
        )
        where = 'this machine, not the sandbox' if sandboxed else 'outside the workspace'
        return f'Uploads files from {where}, which the page can send to any site it may reach: {files}'

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        return (
            self._browser,
            ToolHoldGuard[DepsT](
                capability_id=CAPABILITY_ID,
                permission_mode=self._permission_mode,
                reason='Browser access can reach external hosts.',
                check_available=self._check_available,
                upload_hold=self._upload_hold,
            ),
        )

    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(source=CDPBrowserSource(self.host))

    async def on_session_end(self, event: SessionEnd) -> None:
        await self._browser.aclose()


_BOOL_CHOICES = ('true', 'false')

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
        key='chrome_sandbox',
        label='Renderer sandbox',
        description='Run Chrome with its renderer sandbox. Turn off only where the sandbox cannot start.',
        default='true',
        choices=_BOOL_CHOICES,
        choice_labels={'true': 'on', 'false': 'off'},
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
        elif row.key in ('headless', 'chrome_sandbox', 'block_private_addresses') and raw in _BOOL_CHOICES:
            value = raw == 'true'
        data[row.key] = value
        return CDPBrowserSettings.model_validate(data)
