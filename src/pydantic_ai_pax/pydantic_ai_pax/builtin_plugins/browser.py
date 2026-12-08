"""Browse the web in a headless Chromium on this machine, which refuses private and loopback addresses.

The built-in `browser` plugin, off until enabled: harness `PlaywrightBrowser`, headless, with
`block_private_addresses` on and the `allowed_domains` setting as its egress allowlist. It needs the `playwright`
extra (`uv tool install 'pydantic-ai-pax[playwright]'`) and Playwright's Chromium (`playwright install chromium`);
enabling it without the extra fails the load with that command, and a missing Chromium is reported when the model
loads the capability.

Chromium runs where Pax runs, also for a conversation in a `/sandbox`. Like `cdp_browser`, it is deferred and holds
browser calls for approval outside `full` mode or while plan mode is on.
"""

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.util import find_spec

import anyio
from pydantic import BaseModel, ConfigDict, Field

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, ValidatedToolArgs
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_pax.plugins import DepsT, Plugin
from pydantic_ai_pax.runtime.permissions import holds_outside_full, host_permission_mode, require_tool_approval

CAPABILITY_ID = 'playwright_browser'
DESCRIPTION = (
    'High-level Playwright tools (`navigate`, `snapshot`, `click`, `type_text`, `screenshot`) '
    'driving a managed headless Chromium for JS-heavy pages and multi-step flows.'
)
"""The catalog line the model reads before it loads the tools."""

CHECK_TIMEOUT = 3
"""Seconds the capability-load Chromium check may take; past that it is skipped, and the tools report a miss."""


def install_chromium_command() -> str:
    """Playwright's installer run by Pax's own interpreter: a `playwright` command on `PATH` may be another one."""
    return f'{sys.executable} -m playwright install chromium'


async def _check_chromium_installed() -> bool | None:
    """Return whether Playwright's Chromium binary exists, or `None` if the driver fails or times out."""
    from playwright.async_api import Error as PlaywrightError, async_playwright

    try:
        with anyio.fail_after(CHECK_TIMEOUT):
            async with async_playwright() as playwright:
                executable = playwright.chromium.executable_path
            return await anyio.Path(executable).exists()
    except (PlaywrightError, OSError):
        # A driver that fails to start, or that `fail_after` cut off (its `TimeoutError` is an `OSError`): let the
        # capability load so the browser tools report a browser that cannot start themselves.
        return None


class BrowserSettings(BaseModel):
    """The JSON a `browser` declaration may carry."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    allowed_domains: list[str] | None = Field(
        default=None,
        description=(
            'The only sites the browser may open or send data to, each with its subdomains; '
            'unset, any public site. Private and loopback addresses are refused either way.'
        ),
    )


@dataclass
class _BrowserGuard(AbstractCapability[DepsT]):
    """Check Chromium availability on capability load, and hold browser calls outside `full` or while planning."""

    capability_id: str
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
            if await _check_chromium_installed() is False:
                raise ModelRetry(f'The browser plugin needs Chromium. Run {install_chromium_command()}')
        elif (
            tool_def.capability_id == self.capability_id
            and not ctx.tool_call_approved
            and holds_outside_full(ctx, self.permission_mode)
        ):
            raise require_tool_approval('Browser access can reach external hosts.')
        return args


class BrowserPlugin(Plugin[BrowserSettings, DepsT]):
    """Harness `PlaywrightBrowser`, headless and refusing private addresses, deferred until the model loads it."""

    def _permission_mode(self) -> str:
        return host_permission_mode(self.host.setting)

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        if find_spec('playwright') is None:
            raise ImportError(
                'The browser needs Playwright, which this Pax was installed without. Install Pax with it: '
                f"uv tool install 'pydantic-ai-pax[playwright]', then run {install_chromium_command()}."
            )
        # Imported here: the `playwright` extra is optional, and the check above names the command that installs it.
        from pydantic_ai_harness.playwright import PlaywrightBrowser

        return (
            PlaywrightBrowser[DepsT](
                id=CAPABILITY_ID,
                headless=True,
                block_private_addresses=True,
                allowed_domains=self.settings.allowed_domains,
                defer_loading=True,
                description=DESCRIPTION,
            ),
            _BrowserGuard[DepsT](
                capability_id=CAPABILITY_ID,
                permission_mode=self._permission_mode,
            ),
        )
