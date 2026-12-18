from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic_ai._ssrf import DEFAULT_TOTAL_TIMEOUT
from pydantic_ai._warnings import suppress_provider_field_warnings
from pydantic_ai.exceptions import UserError
from pydantic_ai.native_tools import AbstractNativeTool, WebFetchTool
from pydantic_ai.tools import AgentDepsT, RunContext, Tool
from pydantic_ai.toolsets import AbstractToolset

from ._native_restrictions import NativeRestriction, same_restriction
from .native_or_local import NativeOrLocalTool


@dataclass(init=False)
class WebFetch(NativeOrLocalTool[AgentDepsT]):
    """URL fetching capability.

    Uses the model's native URL fetching and raises `UserError` on models that
    don't support it natively. Pass `local=True` to opt into a local fallback
    (requires the `web-fetch` optional group):

    ```bash
    pip install "pydantic-ai-slim[web-fetch]"
    ```
    """

    allowed_domains: list[str] | None
    """Only fetch from these domains.

    Applied by the native tool and by the bundled `local=True` fetch tool. Beside any other `local` tool, requires
    native support. A tool passed as `native` has to set the same value.
    """

    blocked_domains: list[str] | None
    """Never fetch from these domains.

    Applied by the native tool and by the bundled `local=True` fetch tool. Beside any other `local` tool, requires
    native support. A tool passed as `native` has to set the same value.
    """

    max_uses: int | None
    """Maximum number of fetches per run. Requires native support. A tool passed as `native` has to set the same value."""

    enable_citations: bool | None
    """Enable citations for fetched content. Native-only; ignored by local tools."""

    max_content_tokens: int | None
    """Maximum content length in tokens. Native-only; ignored by local tools."""

    total_timeout: float | None
    """Timeout in seconds for the whole fetch when the bundled local tool downloads it, every redirect
    hop and the body read included. `None` means no total limit. Ignored by native fetching and by a
    `local` tool of your own, which download in their own way.
    """

    id: str | None = 'web_fetch'
    """One-off: an agent searches, fetches or generates one way, so the id is fixed.

    Declared here rather than only as an `__init__` default so the class states it where
    `_declares_default_id` -- and a reader -- can see it.
    """

    def __init__(
        self,
        *,
        native: WebFetchTool
        | Callable[[RunContext[AgentDepsT]], Awaitable[WebFetchTool | None] | WebFetchTool | None]
        | bool = True,
        local: Tool[AgentDepsT] | Callable[..., Any] | bool | None = None,
        allowed_domains: list[str] | None = None,
        blocked_domains: list[str] | None = None,
        max_uses: int | None = None,
        enable_citations: bool | None = None,
        max_content_tokens: int | None = None,
        total_timeout: float | None = DEFAULT_TOTAL_TIMEOUT,
        id: str | None = 'web_fetch',
        defer_loading: bool = False,
        description: str | None = None,
    ) -> None:
        self.id = id
        self.description = description
        self.defer_loading = defer_loading
        self.native = native
        self.local = local
        self.allowed_domains = allowed_domains
        self.blocked_domains = blocked_domains
        self.max_uses = max_uses
        self.enable_citations = enable_citations
        self.max_content_tokens = max_content_tokens
        self.total_timeout = total_timeout
        self.__post_init__()

    def __post_init__(self) -> None:
        # Checked before the base, whose error for a constraint beside `native=False` doesn't name a way to keep it.
        if self.native is False and self._local_lacks_domain_filters():
            raise UserError(
                '`WebFetch(native=False)` with `allowed_domains` or `blocked_domains` requires `local=True`: the bundled '
                'fetch tool applies them, and a `local` tool of your own does not. To use your own tool, apply the '
                'filters in it and leave them off the capability.'
            )
        super().__post_init__()

    def _local_lacks_domain_filters(self) -> bool:
        """Whether domain filters are set beside a `local` tool that isn't the bundled one applying those filters."""
        if self.allowed_domains is None and self.blocked_domains is None:
            return False
        local = self.local
        if local is None or isinstance(local, bool):
            return False
        if callable(local) or not isinstance(local, Tool):
            return True
        try:
            from pydantic_ai.common_tools.web_fetch import WebFetchLocalTool
        except ImportError:
            # Without the `web-fetch` optional group, `local` can't be the bundled tool.
            return True
        # Read off the tool `web_fetch_tool` builds, whose function is a bound method of its `WebFetchLocalTool`, rather
        # than off the declared `local=True`, which `dataclasses.replace` doesn't carry over.
        fetch_tool = local.function.__self__ if inspect.ismethod(local.function) else None
        return not (
            isinstance(fetch_tool, WebFetchLocalTool)
            and (self.allowed_domains is None or same_restriction(self.allowed_domains, fetch_tool.allowed_domains))
            and (self.blocked_domains is None or same_restriction(self.blocked_domains, fetch_tool.blocked_domains))
        )

    def _default_native(self) -> WebFetchTool:
        kwargs: dict[str, Any] = {}
        if self.allowed_domains is not None:
            kwargs['allowed_domains'] = self.allowed_domains
        if self.blocked_domains is not None:
            kwargs['blocked_domains'] = self.blocked_domains
        if self.max_uses is not None:
            kwargs['max_uses'] = self.max_uses
        if self.enable_citations is not None:
            kwargs['enable_citations'] = self.enable_citations
        if self.max_content_tokens is not None:
            kwargs['max_content_tokens'] = self.max_content_tokens
        # TODO(v3): when `WebFetchTool.enable_citations` and `max_content_tokens` are removed, pass them in
        # `provider_settings['anthropic']` instead. Doing it before v3 would change what those fields read on the tool.
        with suppress_provider_field_warnings():
            return WebFetchTool(**kwargs)

    def _native_unique_id(self) -> str:
        return WebFetchTool.kind

    def _resolve_local_strategy(self, name: str | bool) -> Tool[AgentDepsT] | AbstractToolset[AgentDepsT]:
        if name is True:
            try:
                from pydantic_ai.common_tools.web_fetch import web_fetch_tool
            except ImportError as e:
                raise UserError(
                    'WebFetch(local=True) requires the `web-fetch` optional group — '
                    '`pip install "pydantic-ai-slim[web-fetch]"`.'
                ) from e
            allowed_domains, blocked_domains = self.allowed_domains, self.blocked_domains
            if isinstance(self.native, WebFetchTool):
                # A filter set only on the native tool applies to the bundled tool that stands in for it too.
                allowed_domains = self.native.allowed_domains if allowed_domains is None else allowed_domains
                blocked_domains = self.native.blocked_domains if blocked_domains is None else blocked_domains
            return web_fetch_tool(
                allowed_domains=allowed_domains, blocked_domains=blocked_domains, total_timeout=self.total_timeout
            )
        raise UserError(
            f'WebFetch(local={name!r}) is not a known strategy. '
            'Pass `local=True` for the default markdownify-based tool, or a Tool/callable directly.'
        )

    def _requires_native(self) -> bool:
        return self.max_uses is not None or self._local_lacks_domain_filters()

    def _native_restrictions(
        self, native: AbstractNativeTool | None
    ) -> dict[str, tuple[NativeRestriction, NativeRestriction]]:
        tool = native if isinstance(native, WebFetchTool) else WebFetchTool()
        return {
            'allowed_domains': (self.allowed_domains, tool.allowed_domains),
            'blocked_domains': (self.blocked_domains, tool.blocked_domains),
            'max_uses': (self.max_uses, tool.max_uses),
        }
