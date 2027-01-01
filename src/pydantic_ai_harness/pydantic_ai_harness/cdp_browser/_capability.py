"""CDP Browser capability -- a Chrome the model drives with raw Chrome DevTools Protocol commands.

The dated external-service assumptions this package relies on (launch, auto-attach, request interception,
teardown) are recorded in the `_client` module docstring.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self, TypeGuard

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import KnownModelName, Model
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset
from pydantic_ai_harness._browser_egress import EgressPolicy, refuse_under_egress
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness.cdp_browser._driver_config import CDPDriver
from pydantic_ai_harness.cdp_browser._toolset import (
    DEFAULT_ALLOWED_CDP_METHODS,
    CDPBrowserToolset,
    check_extra_args,
)

if TYPE_CHECKING:
    from pydantic_ai.durable_exec import DurabilityEngineSpec


async def _call_resolver(fn: Callable[[RunContext[AgentDepsT]], object], ctx: RunContext[AgentDepsT]) -> object:
    raw = fn(ctx)
    if inspect.isawaitable(raw):
        resolved: object = await raw
        return resolved
    return raw


def _validate_user_data_dir(raw: object) -> Path:
    if isinstance(raw, str):
        if not raw.strip() or Path(raw) == Path():
            raise UserError('`user_data_dir` callable must return a non-empty path.')
        return Path(raw)
    if isinstance(raw, Path):
        if raw == Path() or not str(raw).strip():
            raise UserError('`user_data_dir` callable must return a non-empty path.')
        return raw
    got = 'None' if raw is None else type(raw).__name__
    raise UserError(f'`user_data_dir` callable must return a `str` or `Path`, got {got}.')


def _is_object_sequence(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray)


def _validate_allowed_domains(raw: object) -> list[str]:
    if not _is_object_sequence(raw):
        got = 'None' if raw is None else type(raw).__name__
        raise UserError(
            f'`allowed_domains` callable must return a list of domain strings, got {got} (use [] to deny all).'
        )
    domains: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise UserError(
                '`allowed_domains` callable must return a list of domain strings, '
                f'got element of type {type(item).__name__}.'
            )
        stripped = item.strip()
        if not stripped or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in stripped):
            raise UserError(
                '`allowed_domains` callable entries must be non-empty hostnames without whitespace or control characters.'
            )
        domains.append(stripped)
    return domains


def _validate_policy(raw: object) -> EgressPolicy:
    if not isinstance(raw, EgressPolicy):
        got = 'None' if raw is None else type(raw).__name__
        raise UserError(f'`policy` callable must return an EgressPolicy, got {got}.')
    return raw


@dataclass
class CDPBrowser(AbstractCapability[AgentDepsT]):
    """Lets the agent drive a Chrome tab by sending raw Chrome DevTools Protocol commands.

    Protocol reference: <https://chromedevtools.github.io/devtools-protocol/>.

    Adds the `browser_cdp` tool, and `browser_drive` when `driver` is set. Each run launches its own Chrome with a
    throwaway profile, closed when the run ends, unless `user_data_dir` names one to keep (see that field for how runs
    share a kept profile's Chrome) or `session_scope='agent'`. Raw CDP is a low-level API, so models do best with it
    when they write code that calls the tool in loops: combine it with `CodeMode`.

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
    reserved addresses are refused. With that block on, `http` and `https` connections go through a local proxy that
    resolves each name and connects only to addresses that pass the block, so DNS rebinding cannot reach a private
    address.

    WebSocket connections go through a local proxy that applies the whole policy.

    Durable execution (e.g. `TemporalDurability`) is not supported: a live browser cannot survive activity replay
    or worker restart, so combining both on one agent, or wrapping the agent in a deprecated wrapper agent such as
    `TemporalAgent`, raises `UserError` at construction.
    """

    telemetry_namespace = 'cdp_browser'

    _: KW_ONLY

    headless: bool = True
    """Run Chrome without a window."""

    chrome_path: str | None = None
    """The Chrome or Chromium binary. Defaults to `CHROME_PATH`, then the usual install locations."""

    chrome_sandbox: bool = True
    """Run Chrome with its renderer sandbox, as `PlaywrightBrowser.chromium_sandbox` does.

    On by default: this capability opens pages nobody vetted, and the sandbox is what keeps a renderer that a crafted
    page compromises from reaching the host. Set `False` where the sandbox cannot start, such as a container without
    the kernel privileges it needs, or a Linux host that restricts unprivileged user namespaces for a Chromium build
    with no AppArmor profile of its own. A renderer exploit then runs with the agent's own access.
    """

    user_data_dir: str | Path | Callable[[RunContext[AgentDepsT]], str | Path | Awaitable[str | Path]] | None = None
    """A Chrome profile directory to use and keep, so cookies, logins and storage carry over between runs.

    It must be new or empty on first use, never a person's own Chrome profile: each launch resets its site settings.
    `None` (default) gives each run a throwaway profile, removed when the run ends. Chrome runs one process per profile,
    so a run whose `user_data_dir` a running Chrome already uses, such as a concurrent run of the same agent, opens a
    tab of its own in that Chrome instead of launching one. That Chrome keeps the launch options it was started with.
    The run that launched it (in `'agent'` scope, its capability's close) waits for the runs in its process attached to
    it, for up to 30 seconds, before closing it, and a run starting meanwhile launches a new Chrome after it has closed;
    a run in another process loses its tab when the launching run ends.

    Also accepts a sync/async `(ctx: RunContext) -> str | Path` per run (requires `session_scope='run'`; `None`,
    blank, or empty `Path` raises `UserError`; make I/O callables `async`).
    """

    extra_args: Sequence[str] = ()
    """More Chrome command-line flags, such as `--window-size=1280,900`, after the ones `CDPBrowser` always passes.

    Flags `CDPBrowser` sets itself, such as `--proxy-server`, `--user-data-dir` and `--disable-features`, raise
    `UserError`: a second one would replace its own, and with it the egress guard's set-up.
    """

    allowed_methods: Sequence[str] = DEFAULT_ALLOWED_CDP_METHODS
    """The CDP commands the model may send. Defaults to `DEFAULT_ALLOWED_CDP_METHODS`."""

    allowed_domains: list[str] | Callable[[RunContext[AgentDepsT]], list[str] | Awaitable[list[str]]] | None = None
    """Egress allowlist. `None` (default) allows every public host.

    Each entry matches its exact host and any subdomain. It bounds top-level navigation and the requests a page's
    scripts use to move data (`fetch`, XHR, EventSource, `sendBeacon`); passive subresources and sub-frame documents
    are left alone. Pass an `EgressPolicy` as `policy` for anything this does not express.

    Also accepts a sync/async `(ctx: RunContext) -> list[str]` per run (`[]` denies all; requires `session_scope='run'`;
    invalid returns raise `UserError`; make I/O callables `async`).
    """

    block_private_addresses: bool = True
    """Refuse addresses that are not globally routable, for every request of every frame and worker.

    Covers the cloud metadata endpoint (`169.254.169.254`), loopback (`127.0.0.1`, `::1`, `localhost`) and the RFC 1918
    ranges, whatever `allowed_domains` says. A hostname is resolved first, so a name pointing at one of those
    addresses is refused too, as is one whose lookup does not answer. Set `False` when the agent should reach a local
    app or an internal dashboard.
    """

    policy: EgressPolicy | Callable[[RunContext[AgentDepsT]], EgressPolicy | Awaitable[EgressPolicy]] | None = None
    """Full egress policy, the same `EgressPolicy` `PlaywrightBrowser` takes, for rules the shorthands cannot express.

    Mutually exclusive with `allowed_domains` and `block_private_addresses`. Absent from `from_spec`, since a
    policy subclass can carry arbitrary code.

    Also accepts a sync/async `(ctx: RunContext) -> EgressPolicy` per run (requires `session_scope='run'`; invalid
    returns raise `UserError`; make I/O callables `async`).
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

    session_scope: Literal['run', 'agent'] = 'run'
    """How long a Chrome lives.

    `'run'` (the default) launches one per run and closes it when the run ends. `'agent'` keeps one Chrome, and its tab,
    signed-in sites and page state, across every run of the agent, concurrent ones included (their commands run one at a
    time), until `aclose()` is called (or the capability's `async with` block ends). A Chrome that exits, such as a
    window someone closed, is replaced by the next call, which asks the model to retry (in `'run'` scope, calls after
    Chrome exits fail). After `aclose()` the capability is closed for good, as `BrowserUse`'s is: a later run raises
    rather than start a Chrome nothing would close, and runs already in progress keep the browser until the last of
    them ends.
    """

    id: str | None = 'cdp_browser'
    """Stable capability ID, so its instructions are addressable and `defer_loading=True` needs none.

    An agent has one `browser_cdp` tool, so two `CDPBrowser` sharing this `id` are one browser stated twice when they
    agree, and an error when they differ, since a merge could widen the commands or the egress one of them was given.
    To keep two, give each its own `id` and wrap them in `PrefixTools`.
    """

    _static_policy: EgressPolicy | None = field(init=False, repr=False, compare=False)
    _driver: CDPDriver | None = field(init=False, repr=False, compare=False)
    _shared: CDPBrowserToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)

    def _has_per_run_callable(self) -> bool:
        return (
            callable(self.user_data_dir)
            or callable(self.allowed_domains)
            or (self.policy is not None and not isinstance(self.policy, EgressPolicy) and callable(self.policy))
        )

    def __post_init__(self) -> None:
        if self.policy is not None and (self.allowed_domains is not None or not self.block_private_addresses):
            raise UserError(
                'Pass either policy or the allowed_domains/block_private_addresses shorthands, not both: '
                'set those fields on the policy instead, so one object decides.'
            )
        if self.overlay and self.headless:
            raise UserError(
                'overlay shows a person watching the browser where it acts, which needs a window: set headless=False.'
            )
        if self.session_scope == 'agent' and self._has_per_run_callable():
            raise UserError(
                "`session_scope='agent'` cannot be combined with per-run callable "
                "`user_data_dir`, `allowed_domains`, or `policy`; use `session_scope='run'`."
            )
        # Normalized, so the same settings given in either form compare equal in `combine`.
        self.allowed_methods = tuple(self.allowed_methods)
        self.extra_args = check_extra_args(self.extra_args)
        if isinstance(self.user_data_dir, str | Path):
            self.user_data_dir = Path(self.user_data_dir)
        if isinstance(self.policy, EgressPolicy):
            self._static_policy = self.policy
        elif self.policy is None and not callable(self.allowed_domains):
            self._static_policy = EgressPolicy(
                allowed_domains=self.allowed_domains, block_private_addresses=self.block_private_addresses
            )
        else:
            self._static_policy = None
        self._driver = (
            None
            if self.driver is None
            else self.driver
            if isinstance(self.driver, CDPDriver)
            else CDPDriver(self.driver)
        )

    def _make_toolset(self, *, user_data_dir: str | Path | None, policy: EgressPolicy) -> CDPBrowserToolset[AgentDepsT]:
        toolset = CDPBrowserToolset[AgentDepsT](
            headless=self.headless,
            chrome_path=self.chrome_path,
            chrome_sandbox=self.chrome_sandbox,
            user_data_dir=user_data_dir,
            extra_args=self.extra_args,
            allowed_methods=self.allowed_methods,
            policy=policy,
            overlay=self.overlay,
            driver=self._driver,
            session_scope=self.session_scope,
            id=self.id,
        )
        toolset._lazy = self.defer_loading  # pyright: ignore[reportPrivateUsage]
        return toolset

    async def _build_for_run(self, ctx: RunContext[AgentDepsT]) -> CDPBrowserToolset[AgentDepsT]:
        refuse_under_egress(ctx, 'CDPBrowser')
        user_data_dir: str | Path | None = (
            _validate_user_data_dir(await _call_resolver(self.user_data_dir, ctx))
            if callable(self.user_data_dir)
            else self.user_data_dir
        )
        if self._static_policy is not None:
            policy = self._static_policy
        elif callable(self.policy) and not isinstance(self.policy, EgressPolicy):
            policy = _validate_policy(await _call_resolver(self.policy, ctx))
        else:
            assert callable(self.allowed_domains)
            domains = _validate_allowed_domains(await _call_resolver(self.allowed_domains, ctx))
            policy = EgressPolicy(allowed_domains=domains, block_private_addresses=self.block_private_addresses)
        return self._make_toolset(user_data_dir=user_data_dir, policy=policy)

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one browser stated twice; two that disagree raise rather than merge."""
        return one_per_id(capabilities)

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Refuse a run under `Egress`, which this browser does not go through."""
        refuse_under_egress(ctx, 'CDPBrowser')

    def durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None:
        """Refuse every durable engine: a live Chrome cannot be checkpointed across durable units or worker restarts.

        Without this, the composition fails inside the first tool call instead.
        """
        return f'a live Chrome cannot survive {spec.durable_unit_noun} replay or worker restart'

    def get_toolset(self) -> AbstractToolset[AgentDepsT]:
        """Provide the `browser_cdp` tool, and `browser_drive` when `driver` is set."""
        if self._has_per_run_callable():
            return DynamicToolset(self._build_for_run, per_run_step=False, id=self.id)
        if self._shared is not None:
            return self._shared
        assert not callable(self.user_data_dir) and self._static_policy is not None
        toolset = self._make_toolset(user_data_dir=self.user_data_dir, policy=self._static_policy)
        if self.session_scope == 'agent':
            self._shared = toolset
        return toolset

    async def aclose(self) -> None:
        """Close an `'agent'`-scoped capability for good; a no-op in `'run'` scope.

        A later run raises, even if no run had started Chrome yet. Runs in progress keep Chrome until the last ends.
        """
        if self.session_scope == 'agent':
            toolset = self.get_toolset()
            assert isinstance(toolset, CDPBrowserToolset)
            await toolset.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    @classmethod
    def from_spec(
        cls,
        *,
        headless: bool = True,
        chrome_path: str | None = None,
        chrome_sandbox: bool = True,
        user_data_dir: str | None = None,
        extra_args: list[str] | None = None,
        allowed_methods: list[str] | None = None,
        allowed_domains: list[str] | None = None,
        block_private_addresses: bool = True,
        overlay: bool = False,
        driver: str | None = None,
        session_scope: Literal['run', 'agent'] = 'run',
        id: str | None = 'cdp_browser',
        description: str | None = None,
        defer_loading: bool = False,
    ) -> CDPBrowser[AgentDepsT]:
        """Construct the capability from serializable spec options; `policy` is left out, as it can carry code."""
        return cls(
            headless=headless,
            chrome_path=chrome_path,
            chrome_sandbox=chrome_sandbox,
            user_data_dir=user_data_dir,
            extra_args=() if extra_args is None else extra_args,
            allowed_methods=DEFAULT_ALLOWED_CDP_METHODS if allowed_methods is None else allowed_methods,
            allowed_domains=allowed_domains,
            block_private_addresses=block_private_addresses,
            overlay=overlay,
            driver=driver,
            session_scope=session_scope,
            id=id,
            description=description,
            defer_loading=defer_loading,
        )
