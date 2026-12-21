"""Code mode capability that routes selected tools through a Monty sandbox."""

from __future__ import annotations

from collections.abc import AsyncIterable, Awaitable, Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai import AbstractToolset
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    DurableTraits,
    ToolSearch as _ToolSearch,
    durable_operation,
)
from pydantic_ai.capabilities.abstract import DeferLoading
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    AgentStreamEvent,
    InstructionCapabilityPart,
    ModelMessage,
    ModelResponse,
    NativeToolSearchReturnPart,
    OperatorSource,
    OperatorText,
    SystemPromptPart,
    post_compaction_window,
)
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition, ToolSelector
from pydantic_ai_harness._code_tools import check_native_capabilities
from pydantic_ai_harness._combine import one_per_id

# From `_monty_exec`, whose guarded import names the `code-mode` extra when `pydantic-monty` is missing.
from pydantic_ai_harness._monty_exec import ExternalModule, build_remote_pool, session_os_policy
from pydantic_ai_harness._monty_turns import MontyTurn, TurnRequest, redacted_error_type, run_monty_turn
from pydantic_ai_harness._warn import positional_args_deprecated, renamed_duration_limit
from pydantic_ai_harness.code_mode._eager import EagerCodeModeToolset
from pydantic_ai_harness.code_mode._repl_store import CodeModeReplStore
from pydantic_ai_harness.code_mode._speculation import (
    MAX_SPECULATIONS_PER_PART,
    SpeculationCoordinator,
    SpeculationStats,
)
from pydantic_ai_harness.code_mode._toolset import (
    CodeModeMount,
    CodeModeOS,
    CodeModeOSPolicy,
    CodeModeResourceLimits,
    CodeModeToolset,
    as_os_handler,
    check_external_modules,
    downgrade_read_write_mounts,
    monty_sandbox_from_url,
)
from pydantic_ai_harness.tool_bridge import ToolBridge

if TYPE_CHECKING:
    from pydantic_monty import AsyncMontyRemote

    from pydantic_ai.capabilities.abstract import ValidatedToolArgs
    from pydantic_ai.messages import ToolCallPart
    from pydantic_ai.models import ModelRequestContext


_DISCOVERY_ANNOUNCEMENT_PREFIX = (
    'New functions are now available inside `run_code`. Their signatures have been '
    'added to the available-functions catalog in the system prompt'
)
_DISCOVERY_ANNOUNCEMENT_ORIGIN = 'pydantic-ai-harness.code_mode.discovery.v1'
"""`SystemPromptPart.metadata['origin']` of a discovery announcement an earlier version recorded, whose
`metadata['tools']` lists the names it announced."""


@dataclass(kw_only=True)
class DiscoveryAnnouncementPart(InstructionCapabilityPart, namespace='code_mode', name='discovery_announcement'):
    """The notice `CodeMode(dynamic_catalog=True)` enqueues when a tool search makes new functions callable in `run_code`.

    Its text names each new function by the Python identifier `run_code` calls it by. Find announcements in history
    by this type.
    """

    tools: tuple[str, ...] = ()
    """The names of the tools it announces, as the search found them. Never sent to the model."""


@positional_args_deprecated('tools', 'max_retries')
@dataclass
class CodeMode(AbstractCapability[AgentDepsT]):
    """Capability that exposes selected tools as callables inside a `run_code` sandbox.

    By default (`tools='all'`) every eligible regular tool the agent has is wrapped
    behind a single `run_code` tool -- the model writes Python that calls them as
    functions instead of issuing tool calls directly. Tools annotated
    `model_facing=True` (such as `search_tools`, `load_capability`, and
    `ComputerUse`'s `computer`), undiscovered deferred tools,
    `requires_approval=True` and external tools, native fallbacks, and other
    code-execution tools remain native.

    Pass a list of tool names or a callable predicate to `tools` to split the
    toolset: matching tools become callables inside the sandbox, and the rest
    stay visible to the model as normal tool calls. List capability classes in
    `native_capabilities` to keep all of their tools native without naming them.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness import CodeMode

    # Sandbox all tools
    agent = Agent('openai:gpt-5', capabilities=[CodeMode()])

    # Sandbox only specific tools
    agent = Agent('openai:gpt-5', capabilities=[CodeMode(tools=['search', 'fetch'])])
    ```

    By default, sandboxed code cannot touch the host -- no filesystem, environment
    variables, or clock. Four parameters open it up:

    - `mount` shares specific host directories: reach for it when the agent reads or
      writes real files.
    - `os_access` routes the sandbox's OS calls to a handler you provide: reach for it
      when the agent needs environment variables, the clock, or filesystem behavior you
      control.
    - `os_policy` sets the sandbox's own clock and time zone (or sleep and random-seed
      policies), merged over the defaults that route them to `os_access`.
    - `external_modules` lets sandboxed code import modules whose functions run on the
      host: reach for it when the agent needs a library Monty can't run, such as DuckDB.

    The built-in `OSAccess` has an isolated filesystem and environment but uses the
    host clock by default; custom OS handlers can expose other host resources.

    ```python
    from pydantic_monty import MountDir

    agent = Agent('openai:gpt-5', capabilities=[CodeMode(mount=MountDir(virtual_path='/work', host_path='/tmp/agent-work'))])
    ```
    """

    tools: ToolSelector[AgentDepsT] = field(default='all')
    """Which wrapped tools should be sandboxed inside `run_code`.

    - `'all'` (default): every eligible regular tool the agent has is sandboxed.
      Tools registered with `requires_approval=True` and external tools stay native,
      so their deferred calls pause the run as usual. Tools gated by `.approval_required()`
      keep `kind='function'` and are still sandboxed.
    - `Sequence[str]`: only tools whose names are listed are sandboxed.
    - Callable `(ctx, tool_def) -> bool | Awaitable[bool]`: tools where the
      callable returns `True` are sandboxed; the rest stay as native tool calls.

    An explicit selector can sandbox `requires_approval=True` and external tools, but calling one
    from `run_code` then needs a `HandleDeferredToolCalls` capability to resolve it inline.
    """

    _: KW_ONLY
    native_capabilities: Sequence[type[AbstractCapability[Any]]] = ()
    """Capability classes whose tools stay regular tool calls, whatever `tools` selects.

    A tool matches when the capability that contributed it, or one it wraps (as `PrefixTools` does), is an
    instance of a listed class. A deferred `CombinedCapability` contributes its children's tools itself, so
    list the group's own class to keep them native. Takes classes, so an agent spec can't set it.
    """

    max_retries: int = 3
    """Maximum number of retries for the `run_code` tool (syntax errors count as retries)."""

    id: str | None = 'code_mode'
    """Stable capability ID, so its instructions are addressable, `defer_loading=True` needs none, and a
    durable run can send its Monty turns to activities.

    An agent has one `run_code` tool, so two `CodeMode` sharing this `id` are one configuration stated
    twice when they agree, and an error when they differ. To keep two, give each its own `id` and wrap
    them in `PrefixTools`, since their tool names are the same.
    """

    max_tool_calls: int = 100
    """Maximum nested tool calls dispatched by one `run_code` invocation.

    Budget is reserved before each call is scheduled, so a snippet cannot allocate host tasks
    beyond this many. Calls past the budget are refused at the sandbox call site.
    """

    os_access: CodeModeOS | None = None
    """Give sandboxed code environment variables, the clock, and file I/O through a handler you provide; unset, they are unavailable.

    Pass an `AbstractOS` such as `OSAccess`, or a handler called with keyword arguments (see
    `pydantic_monty.OsHandler`). A plain function is called from a Monty thread, not the event
    loop's thread, with the run's contextvars set, so it must not touch asyncio objects; an `async`
    handler is awaited on an event loop instead. Inside a Temporal workflow, clock, environment, and
    randomness calls run on the workflow's own thread, so the handler can use `workflow.now()`. Under
    Azure Durable Task, `CodeMode` refuses to run with a handler; see the Code Mode guide.
    The positional `(name, args, kwargs)` form is deprecated.
    """

    mount: CodeModeMount | None = None
    """Host directories to expose to sandboxed `pathlib` code; each mount's `mode` controls whether writes reach the host."""

    os_policy: CodeModeOSPolicy | None = None
    """Monty session policies for the sandbox's clock, timezone, sleep, and randomness.

    Keys you set are merged over the defaults, which route the clock, sleeps, and random seeding
    to `os_access` (so without a handler, the clock and unseeded `random` are unavailable).
    `{'datetime': 'system', 'timezone': 'Europe/Paris'}` gives sandboxed code the worker's clock
    in that zone without any handler; a `datetime` value freezes the clock at that instant;
    `{'timezone': 'Europe/Paris'}` alone keeps the clock on `os_access` but makes `astimezone()`,
    `%Z`, and `time.tzname` report that zone. See `pydantic_monty.OSPolicy` for every key.

    Under durable execution, a `'system'` clock or `random_start` is read again on replay; keep
    the defaults (or fixed values) there.
    """

    external_modules: Mapping[str, ExternalModule] | None = None
    """Host modules sandboxed code can import, keyed by module name.

    Monty runs only its own subset of Python, so a library such as DuckDB can't be imported in the
    sandbox. A `pydantic_monty.ExternalModule` stands in for it: `import duckdb` binds the module,
    and each call to one of its functions pauses the sandbox and runs that function on the host.

    Every module and submodule needs `stubs`: the `run_code` description shows them to the model,
    and Monty's type checker reads them. A name Monty bundles, such as `math`, is rejected. A sync
    function runs in a worker thread (inline inside a Temporal workflow) and an async one
    on the event loop, concurrently with other async calls, like tools. An exception a function
    raises is raised at its call site in the sandbox. Calls into modules are not tool calls: they
    don't count toward `max_tool_calls` and don't appear in the message history.

    Inside a durable run, module functions run in the workflow, as `os_access` does, and run again
    when it replays, so they must return the same values each time. Give the agent a tool for work
    that has side effects or reads changing data: tools run as durable steps.
    """

    resource_limits: CodeModeResourceLimits | Literal['unlimited'] | None = None
    """Sandbox execution limits.

    `None` applies a 30-second execution and 256 MiB heap backstop. `max_duration_seconds` is per
    snippet: no single `run_code` snippet runs longer than it, and it is not a run-wide budget.
    `'unlimited'` removes the time and memory caps, but Monty's finite suspension and recursion
    caps still apply. Set `max_suspensions` to bound cumulative host interactions across consecutive snippets.
    """

    allow_final_output: bool = False
    """Let sandboxed code submit the agent run's final output, so the model doesn't have to copy a computed value into its output.

    The sandbox gets one function per output type, named and typed like the output tools listed in
    [`RunContext.output_tools`][pydantic_ai.tools.RunContext.output_tools], in every output mode. A call
    submits through [`RunContext.submit_output`][pydantic_ai.tools.RunContext.submit_output] and stops the code: an
    accepted output ends the run once the `run_code` call returns, and a rejected one answers `run_code` with the
    validation errors and uses up an output retry, keeping the REPL's variables so the model can fix the value
    and call again.
    """

    eager: bool = False
    """Execute complete streamed statements before the `run_code` call finishes.

    Needs asyncio, like the sandbox executor, and is inactive under durable execution. Side
    effects cannot be rolled back and run before hooks on `run_code` see the completed call.
    See the Code Mode guide for the execution and `restart` semantics.
    """

    speculate: Sequence[str] | Literal['declared'] | None = None
    """Launch side-effect-free sandbox calls while the `run_code` arguments are still streaming.

    Calls to eligible functions whose arguments are all keyword literals start as soon as their
    text has streamed; when the completed snippet dispatches the same call, the in-flight result
    is adopted instead of starting cold. Pass the names of tools that are safe to run early, or
    `'declared'` to trust what the tools declare about themselves (`Tool(metadata={'read_only':
    True})` or the MCP `readOnlyHint` annotation). At most `max_tool_calls` (and never more than
    32) calls start early per `run_code` call, and they do not reserve from `max_tool_calls`:
    unclaimed launches are extra bounded work alongside the dispatches the snippet makes.
    Composes with `eager`. Inactive under durable execution and when the run's parallel
    execution mode is sequential. See the Code Mode guide for the mechanics.
    """

    monty_sandbox: str | Callable[[], AsyncMontyRemote | Awaitable[AsyncMontyRemote]] | None = field(
        default=None, repr=False
    )
    """Where sandboxed code runs: an `http://`, `https://`, `ws://`, or `wss://` URL of the server root, with no path, query, or fragment, which connects without a key, or a sync or async function that returns a `pydantic_monty.AsyncMontyRemote`, called for each run, or for each turn when turns run as activities. Unset, code runs locally.

    A remote pool's `request_timeout` adds a per-turn transport deadline to `max_duration_seconds`.
    Under durable execution, only the transport deadline applies in workflow or orchestrator code; a
    turn that runs as an activity keeps `max_duration_seconds`. Tools, `os_access`, and print output
    stay in your process, and so do mounts unless turns run as activities, where the activity worker
    reads them. Under Azure Durable Task, every turn runs as an activity.
    """

    monty_sandbox_url: str | None = field(default=None, repr=False)
    """Deprecated: pass `monty_sandbox=url` instead."""

    repl_store: CodeModeReplStore[AgentDepsT] | None = None
    """Keep the `run_code` REPL across agent runs in this store.

    Unset, each agent run starts a fresh REPL. With a store, a run that calls `run_code` restores
    the state the store returns and saves the REPL when it ends, so a conversation of several runs
    keeps its variables, imports, and function definitions. After `restart: true` the run saves its
    new REPL, or `None` when the restarted snippet failed before creating one. A state Monty cannot
    load is dropped and the run starts fresh. Not used under durable execution. See the Code Mode
    guide for an example.
    """

    dynamic_catalog: bool = True
    """Keep the `run_code` tool definition cache-stable as the sandboxed toolset grows. Default: `True`.

    With `dynamic_catalog=True`:

    - `run_code.description` keeps only the static base prose (sandbox restrictions, return-value contract), so
      the tool-definitions block stays byte-stable across discoveries;
    - the "available functions" catalog (TypedDict definitions + signatures) goes into the agent's
      instructions as an [`InstructionPart`][pydantic_ai.messages.InstructionPart] with the id
      `toolset:code_mode:catalog` and `on_change='append'`, so a discovery appends the updated catalog to the
      message history instead of rewriting the instructions. Like other appending blocks, it's sent right after
      the static instructions, ahead of dynamic instructions that rewrite the prefix, and on Anthropic, Bedrock
      and OpenRouter's Anthropic routes it gets a cache point of its own, so new conversations reuse it;
    - deferred tools that `run_code` will take over stay off the wire until they're found through the local
      `search_tools` tool or by loading their capability, and are callable only from `run_code` after that, so
      no tool declaration changes. When a `tools` selector keeps other deferred tools native, `search_tools`
      searches those too and the native tool search isn't sent. With the `'bm25'` and `'regex'` `ToolSearch`
      strategies only the native tool search can find them, so they're declared for it and the declaration is
      dropped once they move into `run_code`;
    - the functions `run_code` gains from tools a search found are announced in a short
      [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] enqueued through
      [`RunContext.enqueue`][pydantic_ai.tools.RunContext.enqueue], naming them as `run_code` calls them.
      Loading a capability appends only the catalog update.

    The cache stays intact only if a callable `tools` selector gives the same answer for a tool before and
    after it's revealed: one that sandboxes a tool only once it's revealed declares it natively first and then
    drops the declaration.

    With `dynamic_catalog=False`, the signatures of all sandboxed tools are rendered into `run_code`'s
    description instead, which lives in the prompt-cache-keyed tool-definitions block, so a tool revealed
    mid-run (by [`ToolSearch`][pydantic_ai.capabilities.ToolSearch] or a capability load) changes the
    description and invalidates the cached prefix from that point on. Deferred tools are declared to the
    provider's native tool search where there is one.

    Earlier releases defaulted to `False`.
    """

    speculation_stats: SpeculationStats = field(default_factory=SpeculationStats, init=False, repr=False, compare=False)
    """Aggregate launch/adopt/evict counters across this instance's runs, when `speculate` is set."""

    def durable_traits(self) -> DurableTraits:
        return DurableTraits(operations_need_id=False)

    _speculation: SpeculationCoordinator[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)

    _in_flight_announcements: set[str] = field(default_factory=set[str], init=False, repr=False, compare=False)

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one configuration stated twice; two that disagree raise rather than merge."""
        return one_per_id(capabilities)

    def __post_init__(self) -> None:
        # Converted once here, so the per-run copies and the toolsets built from this do not warn again.
        self.os_access = as_os_handler(self.os_access)
        self.monty_sandbox = monty_sandbox_from_url(self.monty_sandbox, self.monty_sandbox_url, 'CodeMode')
        self.monty_sandbox_url = None
        self.resource_limits = renamed_duration_limit(self.resource_limits, 'CodeMode')
        check_external_modules(self.external_modules or {})
        if isinstance(self.speculate, str) and self.speculate != 'declared':
            raise UserError(
                f"`speculate` accepts a list of tool names or the string 'declared', not {self.speculate!r}. "
                'To allowlist one tool, pass a one-element list.'
            )
        check_native_capabilities(self.native_capabilities)

    @classmethod
    def from_spec(
        cls,
        tools: Literal['all'] | Sequence[str] | dict[str, Any] = 'all',
        max_retries: int = 3,
        *,
        id: str | None = 'code_mode',
        description: str | None = None,
        defer_loading: DeferLoading = False,
        max_tool_calls: int = 100,
        resource_limits: CodeModeResourceLimits | Literal['unlimited'] | None = None,
        eager: bool = False,
        speculate: Sequence[str] | Literal['declared'] | None = None,
        monty_sandbox: str | None = None,
        dynamic_catalog: bool = True,
        allow_final_output: bool = False,
        **kwargs: Any,
    ) -> CodeMode[Any]:
        """Build from an agent spec, naming the fields a spec can express.

        Core reads this signature to generate the spec's JSON schema. Inherited, core falls back
        to the variadic base `from_spec`, because `__init__`'s `AsyncMontyRemote` hint is a
        `TYPE_CHECKING` import, and publishes only the bare `'CodeMode'`. Reading `__init__`
        would not help: `os_access`, `mount`, `repl_store`, and a `monty_sandbox` factory have
        no JSON schema, and would drop the keyword form.
        `**kwargs` reaches `__init__` unchanged, so a spec that set anything else still loads.
        """
        return cls(
            tools,
            max_retries=max_retries,
            id=id,
            description=description,
            defer_loading=defer_loading,
            max_tool_calls=max_tool_calls,
            resource_limits=resource_limits,
            eager=eager,
            speculate=speculate,
            monty_sandbox=monty_sandbox,
            dynamic_catalog=dynamic_catalog,
            allow_final_output=allow_final_output,
            **kwargs,
        )

    def get_ordering(self) -> CapabilityOrdering:
        """CodeMode wraps around ToolSearch, so that `search_tools` stays native, and ToolBridge, so that its dispatchers are sandboxed."""
        return CapabilityOrdering(position='outermost', wraps=[_ToolSearch, ToolBridge])

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> CodeMode[AgentDepsT]:
        """Return a fresh instance so concurrent runs don't share announcement or speculation state."""
        if not self.dynamic_catalog and self.speculate is None:
            return self
        clone = replace(self)
        # `replace` re-runs `__init__`, resetting `init=False` fields: in-flight announcements start
        # fresh (intended), and the stats object is rebound so callers holding this instance
        # observe counters accumulated by its per-run clones.
        clone.speculation_stats = self.speculation_stats
        if self.speculate is not None:
            allowlist = 'declared' if isinstance(self.speculate, str) else frozenset(self.speculate)
            clone._speculation = SpeculationCoordinator(
                allowlist=allowlist,
                stats=self.speculation_stats,
                launch_cap=min(MAX_SPECULATIONS_PER_PART, self.max_tool_calls),
            )
        return clone

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Clear announcements that the next model step has incorporated or discarded."""
        self._in_flight_announcements.clear()
        return request_context

    @property
    def _moves_tools_behind_its_own(self) -> bool:
        # A tool it takes off the list stays callable through `run_code`, so leaving the list isn't a withdrawal.
        return True

    @property
    def _wrapper_toolset_only_relocates_tools(self) -> bool:
        # Its wrapper restricts nothing: every tool it takes off the list stays callable through `run_code`. So until a
        # deferred instance loads, core skips it and the agent's tools are offered as they are without it. A subclass
        # that overrides `get_wrapper_toolset` may restrict tools, so its wrapper applies before the load.
        return type(self).get_wrapper_toolset is CodeMode.get_wrapper_toolset

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        """Wrap the agent's assembled toolset, splitting it into native + sandboxed subsets if needed."""
        if self.eager:
            return EagerCodeModeToolset(
                wrapped=toolset,
                tools=self.tools,
                native_capabilities=self.native_capabilities,
                max_retries=self.max_retries,
                max_tool_calls=self.max_tool_calls,
                resource_limits=self.resource_limits,
                dynamic_catalog=self.dynamic_catalog,
                os_access=self.os_access,
                mount=self.mount,
                os_policy=self.os_policy,
                external_modules=self.external_modules,
                monty_sandbox=self.monty_sandbox,
                repl_store=self.repl_store,
                allow_final_output=self.allow_final_output,
                capability=self,
                speculation=self._speculation,
            )
        return CodeModeToolset(
            wrapped=toolset,
            tools=self.tools,
            native_capabilities=self.native_capabilities,
            max_retries=self.max_retries,
            max_tool_calls=self.max_tool_calls,
            resource_limits=self.resource_limits,
            dynamic_catalog=self.dynamic_catalog,
            os_access=self.os_access,
            mount=self.mount,
            os_policy=self.os_policy,
            external_modules=self.external_modules,
            monty_sandbox=self.monty_sandbox,
            repl_store=self.repl_store,
            allow_final_output=self.allow_final_output,
            capability=self,
            speculation=self._speculation,
        )

    @durable_operation('monty_turn')
    async def _monty_turn(self, ctx: RunContext[AgentDepsT], request: TurnRequest) -> MontyTurn:
        """Run one turn of the remote sandbox in an activity, outside the workflow task.

        `CodeModeToolset._durable_turn` says when a run uses it. The pool is opened per turn: the
        session lives on the server between turns, so nothing here needs to outlive one.
        """
        assert self.monty_sandbox is not None, 'only a remote sandbox runs turns as durable operations'
        try:
            async with await build_remote_pool(self.monty_sandbox, request.limits) as pool:
                return await run_monty_turn(
                    pool,
                    request,
                    os_policy=session_os_policy(self.os_policy),
                    mount=(
                        downgrade_read_write_mounts(self.mount)
                        if request.read_only_mounts and self.mount is not None
                        else self.mount
                    ),
                    external_modules=self.external_modules,
                )
        except Exception as error:
            # The engines record an activity's failure, cause included, in workflow history, and a pool
            # or connection error's text can carry the pool's URL or credentials, so only the type's
            # name is kept, and the retry policy matches it. A `UserError` stays one, which Temporal
            # does not retry; the `monty_sandbox` factory can raise one, so its text is dropped too.
            name = type(error).__name__
            redacted = (UserError if isinstance(error, UserError) else redacted_error_type(name))(name)
        # Raised outside the `except` block, so it has no `__context__` at all: the Durable Task SDK records
        # `__cause__ or __context__` and ignores the `__suppress_context__` that `raise ... from None` sets.
        raise redacted

    @property
    def has_wrap_run_event_stream(self) -> bool:
        """Report the stream hook only when a streamed execution tier is enabled.

        The base class detects a class-level override, which would put every `CodeMode` user in
        streaming mode; gating on the instance keeps plain `CodeMode` runs non-streaming.
        """
        return self.eager or self.speculate is not None

    async def wrap_run_event_stream(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        stream: AsyncIterable[AgentStreamEvent],
    ) -> AsyncIterable[AgentStreamEvent]:
        """Feed streamed `run_code` argument deltas to the eager pump and the speculation launcher.

        Wrapped events pass through unmodified; the watchers act by side effect, enqueueing
        closed statements for the live REPL and launching eligible calls. Inactive under durable
        execution, where overlapping non-deterministic work with the stream has no place in a
        replayed workflow.
        """
        toolset = None if ctx.durability.active else CodeModeToolset.from_run_context(ctx)
        async for event in stream:
            yield event
            if toolset is not None:
                await toolset.observe_stream_event(event, ctx)

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        """Announce newly-discovered tools from a local `search_tools` return.

        Only active with `dynamic_catalog=True`. The native-search path is handled by
        [`after_model_request`][pydantic_ai_harness.CodeMode.after_model_request] instead
        (server-side search emits a `NativeToolSearchReturnPart` rather than a regular tool
        execute result).
        """
        if self.dynamic_catalog and tool_def.tool_kind == 'tool-search':
            await self._announce_newly_callable(ctx, _extract_discovered_names(result))
        return result

    async def after_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        """Announce newly-discovered tools from a native (server-side) tool-search return.

        Only active with `dynamic_catalog=True`.
        """
        if self.dynamic_catalog:
            for part in response.parts:
                if isinstance(part, NativeToolSearchReturnPart):
                    await self._announce_newly_callable(ctx, _extract_discovered_names(part.content))
        return response

    async def _announce_newly_callable(self, ctx: RunContext[AgentDepsT], names: Sequence[str]) -> None:
        """Enqueue the functions `run_code` gains from tools a search found, unless already announced.

        Only a found tool the next step actually sandboxes is announced, under the function name that step
        gives it: not one the `tools` selector keeps native, nor one whose name sanitizes to a function another
        tool keeps. Names already announced in visible history or this step are skipped.
        """
        toolset = CodeModeToolset.from_run_context(ctx)
        if toolset is None:
            # Only a hook called outside a run, with no tools installed, gets here.
            return
        announced = _visible_announced_tools(ctx.messages) | self._in_flight_announcements
        fresh = [name for name in names if name not in announced]
        functions = await toolset._functions_revealed_by(ctx, fresh)  # pyright: ignore[reportPrivateUsage]
        if not functions:
            return
        self._in_flight_announcements.update(functions)
        # A name can come from a remote MCP server, so the text names each function only by the Python
        # identifier `run_code` calls it by, which can't carry markup or prose. The tool names as found are
        # kept in the metadata, which the model never sees.
        listing = ', '.join(f'`{function}`' for function in functions.values())
        # The framework's own wording, naming each function by the identifier `run_code` calls it by.
        ctx.enqueue(
            DiscoveryAnnouncementPart(
                content=OperatorText(f'{_DISCOVERY_ANNOUNCEMENT_PREFIX}: {listing}.'),
                source=OperatorSource(),
                tools=tuple(functions),
            )
        )


def _visible_announced_tools(messages: Sequence[ModelMessage]) -> set[str]:
    """Read the names announced after the latest compaction boundary.

    An announcement is a `DiscoveryAnnouncementPart`, identified by its type and the `tools` it lists, which survive
    serialization and the merging of adjacent requests; its text never counts, so a system prompt that merely reads
    like one adds nothing. An earlier version recorded it as a `SystemPromptPart` marked by its `metadata` (`origin`
    and `tools`), which still counts. An announcement a history processor or a UI round trip dropped no longer
    counts, so the tool is announced again when it's next discovered, and so is a tool from a history recorded before
    announcements were marked.
    """
    announced: set[str] = set()
    for message in post_compaction_window(messages):
        for part in message.parts:
            if isinstance(part, DiscoveryAnnouncementPart):
                announced.update(part.tools)
            elif (
                isinstance(part, SystemPromptPart)
                and part.metadata is not None
                and part.metadata.get('origin') == _DISCOVERY_ANNOUNCEMENT_ORIGIN
            ):
                announced.update(_announced_names(part.metadata.get('tools')))
    return announced


_NAMES_ADAPTER = TypeAdapter(list[str])


def _announced_names(tools: object) -> list[str]:
    """Read an announcement's `metadata['tools']`, or `[]` if it isn't a list of names."""
    try:
        return _NAMES_ADAPTER.validate_python(tools)
    except ValidationError:
        return []


class _DiscoveredCatalog(TypedDict):
    """Lenient view of a tool-search return: just the entry list, items left unvalidated."""

    discovered_tools: list[object]


class _DiscoveredEntry(TypedDict):
    """Lenient view of one discovered-tool entry: only the name we announce."""

    name: str


_CATALOG_ADAPTER = TypeAdapter(_DiscoveredCatalog)
_ENTRY_ADAPTER = TypeAdapter(_DiscoveredEntry)


def _extract_discovered_names(content: object) -> list[str]:
    """Read newly-discovered tool names from a tool-search return content.

    Carried on both the local `ToolSearchReturnPart` and the native
    `NativeToolSearchReturnPart`. Validated leniently: a malformed catalog yields `[]` and a
    malformed entry is skipped, since the announcement is a courtesy nudge, not load-bearing
    logic.
    """
    try:
        catalog = _CATALOG_ADAPTER.validate_python(content)
    except ValidationError:
        return []
    names: list[str] = []
    for entry in catalog['discovered_tools']:
        try:
            names.append(_ENTRY_ADAPTER.validate_python(entry)['name'])
        except ValidationError:
            continue
    return names
