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

from pydantic_ai.capabilities import AgentCapability, ValidatedToolArgs
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai_harness._typeguards import is_object_list, is_str_keyed_dict
from pydantic_ai_harness.cdp_browser import DEFAULT_ALLOWED_CDP_METHODS, FILE_UPLOAD_CDP_METHODS, CDPBrowser
from pydantic_ai_harness.cdp_browser._client import find_chrome
from pydantic_ai_pax.plugins import DepsT, Plugin, PluginHost
from pydantic_ai_pax.plugins.menus import FieldRow, SettingsMenu
from pydantic_ai_pax.runtime.permissions import BrowserGuard, host_permission_mode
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


def _uploaded_files(args: ValidatedToolArgs) -> list[str]:
    """The host files a `browser_cdp` call uploads: `files`, or the `data.files` of a drag event."""
    method = args.get('method')
    if method not in FILE_UPLOAD_CDP_METHODS:
        return []
    params = args.get('params')
    holder = params.get('data') if is_str_keyed_dict(params) and method == 'Input.dispatchDragEvent' else params
    files = holder.get('files') if is_str_keyed_dict(holder) else None
    return [str(file) for file in files] if is_object_list(files) else []


class CDPBrowserPlugin(Plugin[CDPBrowserSettings, DepsT]):
    """Deferred `CDPBrowser` capability with a settings menu and load-time Chrome availability check.

    Uploads are allowed; one from outside the workspace is held for approval in every permission mode.
    """

    def _permission_mode(self) -> str:
        return host_permission_mode(self.host.setting)

    async def _check_available(self) -> str | None:
        try:
            await anyio.to_thread.run_sync(_check_chrome_available, self.settings.chrome_path)
        except FileNotFoundError as exc:
            return str(exc)
        return None

    async def _outside_uploads(self, args: ValidatedToolArgs) -> list[str]:
        if not (files := _uploaded_files(args)):
            return []
        if relative := [file for file in files if not Path(file).is_absolute()]:
            raise ModelRetry(f'Upload files by absolute path, got {", ".join(relative)}')
        workspace = await anyio.Path(self.host.workspace).resolve()
        outside: list[str] = []
        for file in files:
            resolved = await anyio.Path(file).resolve()
            if not resolved.is_relative_to(workspace):
                # Name the file Chrome will read, which a symlink can hide.
                outside.append(file if str(resolved) == file else f'{file} -> {resolved}')
        return outside

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        settings = self.settings
        return (
            CDPBrowser[DepsT](
                id=CAPABILITY_ID,
                description=_DESCRIPTION,
                defer_loading=True,
                headless=settings.headless,
                chrome_path=settings.chrome_path,
                chrome_sandbox=settings.chrome_sandbox,
                allowed_domains=settings.allowed_domains,
                block_private_addresses=settings.block_private_addresses,
                allowed_methods=(*DEFAULT_ALLOWED_CDP_METHODS, *FILE_UPLOAD_CDP_METHODS),
            ),
            BrowserGuard[DepsT](
                capability_id=CAPABILITY_ID,
                permission_mode=self._permission_mode,
                check_available=self._check_available,
                outside_uploads=self._outside_uploads,
            ),
        )

    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(source=CDPBrowserSource(self.host))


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
