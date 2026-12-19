"""Drive a local Chrome or Chromium tab with Chrome DevTools Protocol commands (`browser_cdp`), loaded on demand.

The built-in `browser` plugin (stored on disk under its former `cdp_browser` id so older builds keep sharing
preferences), off by default so the agent never drives a browser you didn't turn on: harness `CDPBrowser` registered
with `defer_loading=True`, so its tool schema stays out of context and no browser starts until the model loads the
capability and calls `browser_cdp`. If Chrome or Chromium is unavailable, loading the capability returns a clear,
actionable error instead of failing Pax startup.
"""

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Generic

import anyio
from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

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
from pydantic_ai_pax.plugins.menus import FieldRow, ModelFieldSource, SettingsMenu
from pydantic_ai_pax.runtime.permissions import ToolHoldGuard
from pydantic_ai_pax.runtime.session import latest_workspace_ref, local_workspace_provider

CAPABILITY_ID = 'browser'
_DESCRIPTION = 'Drive a Chrome tab with Chrome DevTools Protocol commands (`browser_cdp`).'


class CDPBrowserSettings(BaseModel):
    """The JSON a `browser` declaration may carry: `CDPBrowser`'s configurable options."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    headless: bool = Field(
        default=True,
        description='Run the browser without a window; a visible window lets the model paste from your desktop clipboard.',
    )
    allowed_domains: list[str] | None = Field(
        default=None,
        description=(
            'Domains, with their subdomains, that navigation and page data requests (`fetch`, XHR, WebSocket, '
            '`sendBeacon`) may reach; images and other subresources are not limited. Unset allows every public host.'
        ),
    )
    block_private_addresses: bool = Field(
        default=True,
        description='Refuse loopback, private, and link-local addresses. Turn off to reach a local dev server.',
    )
    chrome_path: str | None = Field(
        default=None,
        description='Path to the Chrome or Chromium binary; leave blank to use `CHROME_PATH` or auto-detect.',
    )
    chrome_sandbox: bool = Field(
        default=True,
        description='Run Chrome with its renderer sandbox. Turn off only where the sandbox cannot start.',
    )

    @model_validator(mode='before')
    @classmethod
    def _migrate_playwright_settings(cls, data: object) -> object:
        """Accept `chromium_sandbox` saved by the retired Playwright `browser` plugin as `chrome_sandbox`."""
        if not isinstance(data, dict):
            return data
        raw: dict[object, object] = data  # pyright: ignore[reportUnknownVariableType]
        if 'chromium_sandbox' not in raw:
            return raw
        migrated = {key: value for key, value in raw.items() if key != 'chromium_sandbox'}
        migrated.setdefault('chrome_sandbox', raw['chromium_sandbox'])
        return migrated

    @field_validator('allowed_domains')
    @classmethod
    def _non_empty_domains(cls, domains: list[str] | None) -> list[str] | None:
        if domains is None:
            return None
        cleaned = [domain.strip() for domain in domains if domain.strip()]
        if not cleaned:
            raise ValueError('Name at least one domain, or reset to allow every public host.')
        return cleaned

    @field_validator('chrome_path')
    @classmethod
    def _non_blank_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError('Enter a path to Chrome or Chromium, or reset to auto-detect.')
        return stripped


def _executable_exists(path: str) -> bool:
    return bool(shutil.which(path)) or Path(path).is_file()


def _check_chrome_available(chrome_path: str | None) -> None:
    """Verify a Chrome or Chromium binary is reachable, raising `FileNotFoundError` with setup guidance otherwise."""
    if chrome_path is not None:
        if not _executable_exists(chrome_path):
            raise FileNotFoundError(
                f'Chrome or Chromium was not found at {chrome_path!r}. '
                'Install Google Chrome or Chromium, or update `chrome_path` with `/plugins configure browser` '
                '(or reset it to auto-detect).'
            )
        return
    try:
        found = find_chrome()
    except FileNotFoundError:
        raise FileNotFoundError(
            'Chrome or Chromium is not available: no browser binary was found. '
            'Install Google Chrome or Chromium, set `CHROME_PATH`, or configure `chrome_path` with '
            '`/plugins configure browser`.'
        ) from None
    if not _executable_exists(found):
        raise FileNotFoundError(
            f'Chrome or Chromium was not found at {found!r} (from `CHROME_PATH`). '
            'Install Google Chrome or Chromium, update `CHROME_PATH`, or configure `chrome_path` with '
            '`/plugins configure browser`.'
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
            ToolHoldGuard[DepsT].for_host(
                self.host,
                capability_id=CAPABILITY_ID,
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


class CDPBrowserSource(ModelFieldSource[CDPBrowserSettings], Generic[DepsT]):
    """The settings menu's rows, read from and saved straight to the plugin's settings."""

    title = 'Browser'

    def __init__(self, host: PluginHost[DepsT]) -> None:
        super().__init__(host, CDPBrowserSettings, title=self.title, rows=_ROWS)

    def current(self, row: FieldRow) -> str:
        if row.key == 'allowed_domains' and self.settings.allowed_domains is not None:
            return ', '.join(self.settings.allowed_domains)
        return super().current(row)

    def parse(self, row: FieldRow, raw: str) -> JsonValue:
        if row.key == 'allowed_domains':
            return [part.strip() for part in raw.split(',')]
        return super().parse(row, raw)
