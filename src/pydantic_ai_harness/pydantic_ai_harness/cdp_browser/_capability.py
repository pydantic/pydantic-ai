"""CDP Browser capability -- a throwaway Chrome the model drives with raw Chrome DevTools Protocol commands.

The dated external-service assumptions this package relies on (launch, auto-attach, request interception,
teardown) are recorded in the `_client` module docstring.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import KnownModelName, Model
from pydantic_ai.tools import AgentDepsT
from pydantic_ai_harness._browser_egress import EgressPolicy
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness.cdp_browser._driver_config import CDPDriver
from pydantic_ai_harness.cdp_browser._toolset import DEFAULT_ALLOWED_CDP_METHODS, CDPBrowserToolset, check_extra_args

if TYPE_CHECKING:
    from pydantic_ai.durable_exec import DurabilityEngineSpec


@dataclass
class CDPBrowser(AbstractCapability[AgentDepsT]):
    """Lets the agent drive a Chrome tab by sending raw Chrome DevTools Protocol commands.

    Protocol reference: <https://chromedevtools.github.io/devtools-protocol/>.

    Adds the `browser_cdp` tool, and `browser_drive` when `driver` is set. Each run launches its own Chrome with a
    throwaway profile, closed when the run ends, unless `user_data_dir` names one to keep (see that field for how runs
    share a kept profile's Chrome). Raw CDP is a low-level API, so models do best with it when they write code that
    calls the tool in loops: combine it with `CodeMode`.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness import CDPBrowser, CodeMode

    agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[CDPBrowser(), CodeMode()])
    ```

    Requires Chrome or Chromium, and the `cdp-browser` optional extra:

    ```bash
    pip install 'pydantic-ai-harness[cdp-browser]'
    ```

    Only the commands in `allowed_methods` can be sent. Every request any frame or worker makes is paused until the
    egress policy allows it: by default every public host is reachable and private, loopback, link-local and other
    reserved addresses are refused. On an HTTP request Chrome resolves a name again before it connects, so DNS
    rebinding is not closed.

    WebSocket connections go through a local proxy that applies the same policy.

    Durable execution (e.g. `TemporalDurability`) is not supported: a live browser cannot survive activity replay
    or worker restart, so combining both on one agent, or wrapping the agent in a deprecated wrapper agent such as
    `TemporalAgent`, raises `UserError` at construction.
    """

    _: KW_ONLY

    headless: bool = True
    """Run Chrome without a window."""

    allow_headless_override: bool = False
    """Let the model pass `headless` to a tool call, to show the browser in a window or hide it again.

    Switching restarts Chrome on a blank page. Without this, the tools' schemas leave `headless` out. A headed run
    shares the desktop's clipboard, so this also lets the model, and any page text that steers it, paste and read it.
    """

    allow_keep_open: bool = False
    """Let the model pass `keep_open=True` to a tool call, to reopen its page's site in a plain window when the run ends.

    A person can then use it, for example to sign in, and the next run on the same `user_data_dir` keeps the sign-in.
    The window has no DevTools port, so no run controls it. Needs `user_data_dir`. Without this, the tools' schemas
    leave `keep_open` out.
    """

    chrome_path: str | None = None
    """The Chrome or Chromium binary. Defaults to `CHROME_PATH`, then the usual install locations."""

    chrome_sandbox: bool = True
    """Run Chrome with its renderer sandbox, as `PlaywrightBrowser.chromium_sandbox` does.

    On by default: this capability opens pages nobody vetted, and the sandbox is what keeps a renderer that a crafted
    page compromises from reaching the host. Set `False` where the sandbox cannot start, such as a container without
    the kernel privileges it needs, or a Linux host that restricts unprivileged user namespaces for a Chromium build
    with no AppArmor profile of its own. A renderer exploit then runs with the agent's own access.
    """

    user_data_dir: str | Path | None = None
    """A Chrome profile directory to use and keep, so cookies, logins and storage carry over between runs.

    `None` (default) gives each run a throwaway profile, removed when the run ends. Chrome runs one process per profile,
    so a run whose `user_data_dir` a running Chrome already uses, such as a concurrent run of the same agent, opens a
    tab of its own in that Chrome instead of launching one. That Chrome keeps the launch options it was started with,
    and closes when the run that launched it ends.
    """

    extra_args: Sequence[str] = ()
    """More Chrome command-line flags, such as `--window-size=1280,900`, added after the ones `CDPBrowser` always passes.

    Flags `CDPBrowser` sets itself, such as `--proxy-server`, `--user-data-dir` and `--disable-features`, raise
    `UserError`: a second one would replace its own, and with it the egress guard's set-up.
    """

    allowed_methods: Sequence[str] = DEFAULT_ALLOWED_CDP_METHODS
    """The CDP commands the model may send. Defaults to `DEFAULT_ALLOWED_CDP_METHODS`."""

    allowed_domains: list[str] | None = None
    """Egress allowlist. `None` (default) allows every public host.

    Each entry matches its exact host and any subdomain. It bounds top-level navigation and the requests a page's
    scripts use to move data (`fetch`, XHR, EventSource, `sendBeacon`); passive subresources and sub-frame documents
    are left alone. Pass an `EgressPolicy` as `policy` for anything this does not express.
    """

    block_private_addresses: bool = True
    """Refuse addresses that are not globally routable, for every request of every frame and worker.

    Covers the cloud metadata endpoint (`169.254.169.254`), loopback (`127.0.0.1`, `::1`, `localhost`) and the RFC 1918
    ranges, whatever `allowed_domains` says. A hostname is resolved first, so a name pointing at one of those
    addresses is refused too, as is one whose lookup does not answer. Set `False` when the agent should reach a local
    app or an internal dashboard.
    """

    policy: EgressPolicy | None = None
    """Full egress policy, the same `EgressPolicy` `PlaywrightBrowser` takes, for rules the shorthands cannot express.

    Mutually exclusive with `allowed_domains` and `block_private_addresses`. Absent from `from_spec`, since a
    policy subclass can carry arbitrary code.
    """

    overlay: bool = False
    """Show a moving cursor and a labelled box on the element each interaction acts on, for someone watching.

    Needs `headless=False`, since only a window shows it. The overlay is a script added to every page in the tab, and
    each interaction waits briefly so it can be seen.
    """

    driver: CDPDriver | Model | KnownModelName | str | None = None
    """A decision model that drives the page toward a goal, adding the `browser_drive` tool next to `browser_cdp`.

    Pass a model or model name for the defaults, or a `CDPDriver` to set the text and tiebreak models or the step
    limits. `None` (default) adds only `browser_cdp`.
    """

    id: str | None = 'cdp_browser'
    """Stable capability ID, so its instructions are addressable and `defer_loading=True` needs none.

    An agent has one `browser_cdp` tool, so two `CDPBrowser` sharing this `id` are one browser stated twice when they
    agree, and an error when they differ, since a merge could widen the commands or the egress one of them was given.
    To keep two, give each its own `id` and wrap them in `PrefixTools`.
    """

    _policy: EgressPolicy = field(init=False, repr=False, compare=False)
    _driver: CDPDriver | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.policy is not None and (self.allowed_domains is not None or not self.block_private_addresses):
            raise UserError(
                'Pass either policy or the allowed_domains/block_private_addresses shorthands, not both: '
                'set those fields on the policy instead, so one object decides.'
            )
        if self.allow_keep_open and self.user_data_dir is None:
            raise UserError(
                'allow_keep_open reopens the page in a window on the profile, for a later run to keep what the user '
                'does there: set user_data_dir.'
            )
        if self.overlay and self.headless:
            raise UserError(
                'overlay shows a person watching the browser where it acts, which needs a window: set headless=False.'
            )
        # A tuple, so the same commands given as a list and as a tuple compare equal in `combine`.
        self.allowed_methods = tuple(self.allowed_methods)
        self.extra_args = check_extra_args(self.extra_args)
        self._policy = self.policy or EgressPolicy(
            allowed_domains=self.allowed_domains, block_private_addresses=self.block_private_addresses
        )
        self._driver = (
            None
            if self.driver is None
            else self.driver
            if isinstance(self.driver, CDPDriver)
            else CDPDriver(self.driver)
        )

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one browser stated twice; two that disagree raise rather than merge."""
        return one_per_id(capabilities)

    def durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None:
        """Refuse every durable engine: a live Chrome cannot be checkpointed across durable units or worker restarts.

        Without this, the composition fails inside the first tool call instead.
        """
        return f'a live Chrome cannot survive {spec.durable_unit_noun} replay or worker restart'

    def get_toolset(self) -> CDPBrowserToolset[AgentDepsT]:
        """Provide the `browser_cdp` tool, and `browser_drive` when `driver` is set."""
        toolset = CDPBrowserToolset[AgentDepsT](
            headless=self.headless,
            allow_headless_override=self.allow_headless_override,
            allow_keep_open=self.allow_keep_open,
            chrome_path=self.chrome_path,
            chrome_sandbox=self.chrome_sandbox,
            user_data_dir=self.user_data_dir,
            extra_args=self.extra_args,
            allowed_methods=self.allowed_methods,
            policy=self._policy,
            overlay=self.overlay,
            driver=self._driver,
            id=self.id,
        )
        toolset._lazy = self.defer_loading  # pyright: ignore[reportPrivateUsage]
        return toolset

    @classmethod
    def from_spec(
        cls,
        *,
        headless: bool = True,
        allow_headless_override: bool = False,
        allow_keep_open: bool = False,
        chrome_path: str | None = None,
        chrome_sandbox: bool = True,
        user_data_dir: str | None = None,
        extra_args: list[str] | None = None,
        allowed_methods: list[str] | None = None,
        allowed_domains: list[str] | None = None,
        block_private_addresses: bool = True,
        overlay: bool = False,
        driver: str | None = None,
        id: str | None = 'cdp_browser',
        description: str | None = None,
        defer_loading: bool = False,
    ) -> CDPBrowser[AgentDepsT]:
        """Construct the capability from serializable spec options; `policy` is left out, as it can carry code."""
        return cls(
            headless=headless,
            allow_headless_override=allow_headless_override,
            allow_keep_open=allow_keep_open,
            chrome_path=chrome_path,
            chrome_sandbox=chrome_sandbox,
            user_data_dir=user_data_dir,
            extra_args=() if extra_args is None else extra_args,
            allowed_methods=DEFAULT_ALLOWED_CDP_METHODS if allowed_methods is None else allowed_methods,
            allowed_domains=allowed_domains,
            block_private_addresses=block_private_addresses,
            overlay=overlay,
            driver=driver,
            id=id,
            description=description,
            defer_loading=defer_loading,
        )
