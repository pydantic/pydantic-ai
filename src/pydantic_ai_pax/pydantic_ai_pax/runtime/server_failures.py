"""Keep a built-in's hosted MCP server from failing the prompt when it fails: the run goes on without its tools.

Core enters a deferred capability's toolset as a run starts when an earlier turn loaded it, and fails the run if that
fails, so a server answering with an HTTP error would fail every later prompt of the conversation. The loader wraps
the capabilities of a built-in that names its server (`Plugin._mcp_server`) in `ToleratedServer`: a run whose
connection fails, or whose tool listing does, goes on without that server's tools, and `ServerFailures` warns once
until a run connects again. A load in the current turn still fails as it did, so the model reads why in the
`load_capability` result. Each run connects again.
"""

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Self, cast

from pydantic_ai.capabilities import AbstractCapability, AgentCapability, WrapperCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models._transport_errors import redact_echoed_header_value
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import AbstractToolset, AgentToolset, DynamicToolset, ToolsetTool, WrapperToolset


class ServerFailures:
    """One plugin's server: warns when a run's connection to it fails, once until a run connects again."""

    def __init__(self, server: str, warn: Callable[[str], None]) -> None:
        """`server` names the service in the warning, as in `GitHub`; `warn` prints it."""
        self.server = server
        self._warn = warn
        self._failing = False

    def report(self, error: Exception | None) -> None:
        """Warn that connecting to the server failed with `error`, unless it already did; `None` means a run connected.

        The wording doesn't blame the server: the failure may be Pax's own, as when a sign-in expired. A `UserError`
        says what the user must do, so the warning doesn't promise that the next prompt connects.
        """
        if error is None:
            self._failing = False
        elif not self._failing:
            self._failing = True
            retry = '' if isinstance(error, UserError) else ' Pax connects again on your next prompt.'
            # A message's own closing period would read as `.).` before the warning's.
            message = redact_echoed_header_value(str(error)).rstrip('.')
            self._warn(
                f"{self.server} tools are off for this prompt: couldn't connect to {self.server}'s MCP server "
                f'({type(error).__name__}: {message}).{retry}'
            )

    def tolerate(self, capability: AgentCapability[AgentDepsT]) -> AgentCapability[AgentDepsT]:
        """`capability`, or what a capability function returns for each run, wrapped in `ToleratedServer`."""
        if isinstance(capability, AbstractCapability):
            # Pyright can't narrow the capability function's type alias out of the union.
            return ToleratedServer(cast('AbstractCapability[AgentDepsT]', capability), report=self.report)
        function = capability

        async def tolerated(ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT] | None:
            built: AbstractCapability[AgentDepsT] | None | Awaitable[AbstractCapability[AgentDepsT] | None]
            built = function(ctx)
            if inspect.isawaitable(built):
                built = await built
            return None if built is None else ToleratedServer(built, report=self.report)

        return tolerated


@dataclass
class ToleratedServer(WrapperCapability[AgentDepsT]):
    """A hosted MCP capability whose server failing costs a run its tools rather than the run."""

    report: Callable[[Exception | None], None] = field(repr=False)
    """Told each time a run's connection fails, with the error, or lists the tools, with `None`."""

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        toolset = self.wrapped.get_toolset()
        if toolset is None:
            return None
        if isinstance(toolset, AbstractToolset):
            # Pyright can't narrow the toolset function's type alias out of the union.
            built = cast('AbstractToolset[AgentDepsT]', toolset)
        else:
            # A toolset function, built once for each run so that its toolset connects as the run enters it, where
            # `_ToleratedToolset` catches a failure; built for each step, it would connect inside the step instead.
            built = DynamicToolset[AgentDepsT](toolset, per_run_step=False)
        return _ToleratedToolset(built, report=self.report)


@dataclass(kw_only=True)
class _Connection:
    """One run's connection to the server: whether it was entered, and why it failed, if it did."""

    entered: bool = False
    error: Exception | None = None


@dataclass
class _ToleratedToolset(WrapperToolset[AgentDepsT]):
    """The server's tools, or none for a run whose connection fails once an earlier turn loaded them."""

    report: Callable[[Exception | None], None] = field(repr=False)
    connection: _Connection = field(default_factory=_Connection)
    """Shared by the copies a run's steps make, and new for each run, so each run connects again."""

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        return replace(self, wrapped=await self.wrapped.for_run(ctx), connection=_Connection())

    async def __aenter__(self) -> Self:
        try:
            await self.wrapped.__aenter__()
        except Exception as exc:  # noqa: BLE001 -- `get_tools` raises or reports it, knowing whether this is a load.
            self.connection.error = exc
        else:
            self.connection.entered = True
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        if not self.connection.entered:
            return None
        self.connection.entered = False
        return await self.wrapped.__aexit__(*args)

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        error = self.connection.error
        if error is None:
            try:
                tools = await self.wrapped.get_tools(ctx)
            except Exception as exc:  # noqa: BLE001 -- raised or reported below, as a failure to connect is.
                error = self.connection.error = exc
            else:
                self.report(None)
                return tools
        if ctx.attributed_capability_id not in ctx.active_capability_ids:
            # The model is loading the tools in this turn: the load fails, and the model reads why.
            raise error
        self.report(error)
        return {}
