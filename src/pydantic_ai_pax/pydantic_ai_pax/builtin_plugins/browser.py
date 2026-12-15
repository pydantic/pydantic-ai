"""Browse the web in a headless Chromium on this machine, refusing private and loopback addresses by default.

The built-in `browser` plugin, off until enabled: harness `PlaywrightBrowser`, headless and refusing private
addresses by default, with optional `allowed_domains`, `headless`, `chromium_sandbox`, and
`block_private_addresses` settings. It needs the `playwright` extra (`uv tool install 'pydantic-ai-pax[playwright]'`)
and Playwright's Chromium (`playwright install chromium`); enabling it without the extra fails the load with that
command, and a missing Chromium is reported when the model loads the capability.

Chromium runs where Pax runs, also for a conversation in a `/workspace`. Like `cdp_browser`, it is deferred and holds
browser calls for approval outside `full` mode or while plan mode is on.
"""

import shlex
import sys
from collections.abc import Sequence
from importlib.util import find_spec
from urllib.parse import urlsplit

import anyio
from pydantic import BaseModel, ConfigDict, Field

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_harness.cdp_browser import EgressPolicy, EgressRequest
from pydantic_ai_pax.builtin_plugins.cdp_browser import DomainsFieldSource
from pydantic_ai_pax.cli.install import install_hint
from pydantic_ai_pax.plugins import DepsT, Plugin
from pydantic_ai_pax.plugins.menus import FieldRow, SettingsMenu
from pydantic_ai_pax.runtime.permissions import ToolHoldGuard, host_permission_mode

CAPABILITY_ID = 'playwright_browser'
DESCRIPTION = (
    'High-level Playwright tools (`navigate`, `snapshot`, `click`, `type_text`, `screenshot`) '
    'driving a Playwright-managed Chromium for JS-heavy pages and multi-step flows.'
)
"""The catalog line the model reads before it loads the tools."""

CHECK_TIMEOUT = 3
"""Seconds the capability-load Chromium check may take; past that it is skipped, and the tools report a miss."""


def install_chromium_command() -> str:
    """Playwright's installer run by Pax's own interpreter: a `playwright` command on `PATH` may be another one."""
    executable = f'"{sys.executable}"' if sys.platform == 'win32' else shlex.quote(sys.executable)
    return f'{executable} -E -P -m playwright install chromium'


async def _chromium_installed() -> bool | None:
    """Whether Playwright's Chromium binary exists, or `None` if the check could not tell."""
    from playwright.async_api import Error as PlaywrightError, async_playwright

    try:
        with anyio.fail_after(CHECK_TIMEOUT):
            async with async_playwright() as playwright:
                executable = playwright.chromium.executable_path
            installed = await anyio.Path(executable).exists()
    except (PlaywrightError, OSError):
        # A driver that fails to start, or that `fail_after` cut off (its `TimeoutError` is an `OSError`): let the
        # capability load so the browser tools report a browser that cannot start themselves.
        return None
    return installed


class _ChromiumCheck:
    """Return an install hint if Chromium is missing; checks one load at a time and stops once Chromium is found."""

    def __init__(self) -> None:
        self._lock = anyio.Lock()
        self._found = False

    async def __call__(self) -> str | None:
        async with self._lock:
            if self._found:
                return None
            installed = await _chromium_installed()
            self._found = installed is True
            if installed is False:
                return f'The browser plugin needs Chromium. Run {install_chromium_command()}'
            return None


class BrowserSettings(BaseModel):
    """The JSON a `browser` declaration may carry."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    headless: bool = Field(
        default=True,
        description='Run Chromium without a window; a visible window lets the model paste from your desktop clipboard.',
    )
    chromium_sandbox: bool = Field(
        default=True,
        description='Run Chromium with its renderer sandbox. Turn off only where the sandbox cannot start.',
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


class _BrowserEgressPolicy(EgressPolicy):
    """An `EgressPolicy` that always refuses `file:` and non-HTTP(S) navigation URLs."""

    def enforced(self) -> bool:
        return True

    def _scheme_reason(self, request: EgressRequest) -> str | None:
        if request.url == 'about:blank':
            return None
        scheme = urlsplit(request.url).scheme.lower()
        if scheme == 'file':
            return 'file: URLs are not allowed'
        if request.kind == 'navigation' and scheme not in ('http', 'https'):
            return f'unsupported URL scheme: {scheme or "none"}'
        return None

    def refuse(self, request: EgressRequest) -> str | None:
        return self._scheme_reason(request) or super().refuse(request)

    def needs_resolution(self, request: EgressRequest) -> bool:
        if self._scheme_reason(request) is not None:
            return False
        # Plain `EgressPolicy` skips the base class's `refuse`-override fallback so domain-refused hosts aren't resolved.
        plain = EgressPolicy(allowed_domains=self.allowed_domains, block_private_addresses=self.block_private_addresses)
        return plain.needs_resolution(request)


def _description(key: str) -> str:
    return BrowserSettings.model_fields[key].description or ''


_ROWS = (
    FieldRow(
        key='headless',
        label='Headless',
        description=_description('headless'),
        default='true',
        choices=('true', 'false'),
        choice_labels={'true': 'headless', 'false': 'visible window'},
        allow_custom=False,
    ),
    FieldRow(
        key='chromium_sandbox',
        label='Renderer sandbox',
        description=_description('chromium_sandbox'),
        default='true',
        choices=('true', 'false'),
        choice_labels={'true': 'on', 'false': 'off'},
        allow_custom=False,
    ),
    FieldRow(
        key='allowed_domains',
        label='Allowed domains',
        description='Comma-separated domains, with their subdomains, that navigation and page data requests may '
        'reach; subresources are not limited. Reset to allow every public host.',
        default='',
    ),
    FieldRow(
        key='block_private_addresses',
        label='Block private addresses',
        description=_description('block_private_addresses'),
        default='true',
        choices=('true', 'false'),
        choice_labels={'true': 'blocked', 'false': 'allowed'},
        allow_custom=False,
    ),
)


class BrowserPlugin(Plugin[BrowserSettings, DepsT]):
    """Harness `PlaywrightBrowser`, headless and refusing private addresses by default, deferred until loaded."""

    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(source=DomainsFieldSource(self.host, BrowserSettings, title='Browser', rows=_ROWS))

    def _permission_mode(self) -> str:
        return host_permission_mode(self.host.setting)

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        if find_spec('playwright') is None:
            raise ImportError(
                'The browser needs Playwright, which this Pax was installed without. Install Pax with it: '
                f'{install_hint("playwright")}, then run {install_chromium_command()}.'
            )
        # Imported here: the `playwright` extra is optional, and the check above names the command that installs it.
        from pydantic_ai_harness.playwright import PlaywrightBrowser

        settings = self.settings
        return (
            PlaywrightBrowser[DepsT](
                id=CAPABILITY_ID,
                headless=settings.headless,
                chromium_sandbox=settings.chromium_sandbox,
                policy=_BrowserEgressPolicy(
                    allowed_domains=settings.allowed_domains,
                    block_private_addresses=settings.block_private_addresses,
                ),
                defer_loading=True,
                description=DESCRIPTION,
            ),
            ToolHoldGuard[DepsT](
                capability_id=CAPABILITY_ID,
                permission_mode=self._permission_mode,
                reason='Browser access can reach external hosts.',
                check_available=_ChromiumCheck(),
            ),
        )
