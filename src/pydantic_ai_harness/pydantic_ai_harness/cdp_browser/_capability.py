"""CDP Browser capability -- a throwaway Chrome the model drives with raw Chrome DevTools Protocol commands.

The dated external-service assumptions this package relies on (launch, auto-attach, request interception,
teardown) are recorded in the `_client` module docstring.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import BaseDurabilityCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT
from pydantic_ai_harness._browser_egress import EgressPolicy
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness.cdp_browser._driver import CDPDriver, DriverModel
from pydantic_ai_harness.cdp_browser._toolset import DEFAULT_ALLOWED_CDP_METHODS, CDPBrowserToolset

if TYPE_CHECKING:
    from pydantic_ai.agent import AbstractAgent


@dataclass
class CDPBrowser(AbstractCapability[AgentDepsT]):
    """Lets the agent drive a Chrome tab by sending raw Chrome DevTools Protocol commands.

    Protocol reference: <https://chromedevtools.github.io/devtools-protocol/>.

    Adds one tool, `browser_cdp`. Each run launches its own Chrome with a throwaway profile and closes it when the
    run ends. Raw CDP is a low-level API, so models do best with it when they write code that calls the tool in
    loops: combine it with `CodeMode`.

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

    _durable_unsupported_reason: ClassVar[str | None] = 'a live Chrome cannot survive activity replay or worker restart'

    _: KW_ONLY

    headless: bool = True
    """Run Chrome without a window."""

    chrome_path: str | None = None
    """The Chrome or Chromium binary. Defaults to `CHROME_PATH`, then the usual install locations."""

    allow_headless_override: bool = False
    """Allow the model to override `headless` per tool call via the `headless` argument."""

    allow_keep_open: bool = False
    """Allow the model to leave Chrome open after a run via `keep_open=True` (requires `user_data_dir`)."""

    chrome_sandbox: bool = True
    """Run Chrome with its renderer sandbox, as `PlaywrightBrowser.chromium_sandbox` does.

    On by default: this capability opens pages nobody vetted, and the sandbox is what keeps a renderer that a crafted
    page compromises from reaching the host. Set `False` where the sandbox cannot start, such as a container without
    the kernel privileges it needs, or a Linux host that restricts unprivileged user namespaces for a Chromium build
    with no AppArmor profile of its own. A renderer exploit then runs with the agent's own access.
    """

    user_data_dir: str | Path | None = None
    """Persistent Chrome profile directory reused across launches (`--user-data-dir`).

    When `None` (default), each run uses a throwaway profile that is deleted on exit. Set to a directory path to
    preserve cookies, logins, and local storage across runs.
    """

    extra_args: Sequence[str] = ()
    """Additional command-line flags passed to Chrome on launch (e.g. CloakBrowser fingerprint flags)."""

    overlay: bool | None = None
    """Show a visual cursor and labelled bounding box around elements the agent interacts with.

    Defaults to `None`, which enables the overlay automatically when running headed (`headless=False`) and disables it
    when headless. Set `True` or `False` to force it on or off.

    Each interaction is shown for 0.3 seconds before it takes effect, or 0.2 seconds during `drive`. A click the agent makes from JavaScript is
    held back for that long too, so it happens just after its expression finishes, which the tool's instructions
    tell the model.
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

    driver: CDPDriver | DriverModel | None = None
    """Optional decision-model browser driver, enabling the `drive` tool alongside `browser_cdp`.

    Pass a model name or `Model` (e.g. `'system-one:nimble'`) for defaults, or a `CDPDriver(...)`
    to customize `text_model`, `tiebreak_model`, `max_steps`, or `max_page_chars`. When `None` (default),
    only `browser_cdp` is registered.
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
        # Tuples, so list and tuple inputs compare equal in `combine`.
        self.allowed_methods = tuple(self.allowed_methods)
        self.extra_args = tuple(self.extra_args)
        self._policy = self.policy or EgressPolicy(
            allowed_domains=self.allowed_domains, block_private_addresses=self.block_private_addresses
        )
        if self.driver is None:
            self._driver = None
        elif isinstance(self.driver, CDPDriver):
            self._driver = self.driver
        else:
            self._driver = CDPDriver(self.driver)

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one browser stated twice; two that disagree raise rather than merge."""
        return one_per_id(capabilities)

    def for_agent(self, agent: AbstractAgent[AgentDepsT, object]) -> AbstractCapability[AgentDepsT]:
        """Refuse to bind to a durable-execution agent.

        Durable execution replays tool calls as activities, and a live Chrome cannot be checkpointed across activity
        boundaries or worker restarts; without this guard the composition fails inside the first tool call instead.
        Detection matches `BaseDurabilityCapability`, the shared base of the bundled Temporal, DBOS and Prefect
        integrations, as `PlaywrightBrowser.for_agent` does. The deprecated wrapper agents add no durability
        capability, so they refuse the browser themselves, from `_durable_unsupported_reason`.
        """
        siblings: list[AbstractCapability[AgentDepsT]] = []
        agent.root_capability.apply(siblings.append)
        if any(isinstance(sibling, BaseDurabilityCapability) for sibling in siblings):
            raise UserError(
                'CDPBrowser does not support durable execution (e.g. TemporalDurability): '
                f'{self._durable_unsupported_reason}. '
                'Run the browser agent outside the durable agent, or remove the durability capability.'
            )
        return self

    def get_toolset(self) -> CDPBrowserToolset[AgentDepsT]:
        """Provide the `browser_cdp` tool (and `drive` when `driver` is configured)."""
        toolset = CDPBrowserToolset[AgentDepsT](
            headless=self.headless,
            allow_headless_override=self.allow_headless_override,
            allow_keep_open=self.allow_keep_open,
            chrome_path=self.chrome_path,
            chrome_sandbox=self.chrome_sandbox,
            user_data_dir=self.user_data_dir,
            extra_args=self.extra_args,
            overlay=self.overlay,
            allowed_methods=self.allowed_methods,
            policy=self._policy,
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
        overlay: bool | None = None,
        allowed_methods: list[str] | None = None,
        allowed_domains: list[str] | None = None,
        block_private_addresses: bool = True,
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
            overlay=overlay,
            allowed_methods=DEFAULT_ALLOWED_CDP_METHODS if allowed_methods is None else allowed_methods,
            allowed_domains=allowed_domains,
            block_private_addresses=block_private_addresses,
            driver=driver,
            id=id,
            description=description,
            defer_loading=defer_loading,
        )
