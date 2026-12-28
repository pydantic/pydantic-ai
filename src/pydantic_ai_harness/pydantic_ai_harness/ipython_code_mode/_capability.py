"""Code mode capability that runs model-written code in a persistent IPython kernel."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai import AbstractToolset
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, ToolSearch
from pydantic_ai.tools import AgentDepsT, ToolSelector
from pydantic_ai_harness._code_tools import check_native_capabilities
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness._from_spec import use_default_from_spec
from pydantic_ai_harness._judge import SerializableToolSelector
from pydantic_ai_harness.ipython_code_mode._kernel import IPythonKernel
from pydantic_ai_harness.ipython_code_mode._toolset import IPythonCodeModeToolset
from pydantic_ai_harness.tool_bridge import ToolBridge

if TYPE_CHECKING:
    from pydantic_ai.durable_exec import DurabilityEngineSpec


@dataclass
class IPythonCodeMode(AbstractCapability[AgentDepsT]):
    """Capability that gives the model a `run_code` tool backed by a persistent IPython kernel.

    !!! warning "Not a sandbox"
        Code runs as a full CPython process with your user's permissions: it can read and write
        files, reach the network, and start processes. Do not use this capability in a webserver,
        or anywhere it handles untrusted input, without a sandbox around the kernel. For production
        and web-facing agents, use the Monty-based [`CodeMode`][pydantic_ai_harness.CodeMode].

    Like `CodeMode`, it wraps the agent's eligible tools behind a single `run_code` tool: they
    become synchronous functions in the kernel namespace, and each call is dispatched back through
    Pydantic AI. Unlike `CodeMode`, the code can import any installed package, and variables,
    imports, functions, and loaded data carry over between calls for the whole run.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness import IPythonCodeMode

    # Local agent only: model-written code runs with your permissions.
    agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[IPythonCodeMode()])
    ```

    The kernel runs on this machine. A run whose workspace is not this machine's own writable folder is
    refused with `UserError` before any code runs, until the kernel can run through the workspace. Use it
    with a local or windows, writable workspace (`LocalWorkspace`, or `WindowsWorkspace` on Windows) or no workspace at all, and `CodeMode` where the workspace is not
    this machine's own folder. Refused, with the reason named: another provider's workspace (not local or windows), bubblewrap-wrapped,
    attached with no ref, read-only, an explicit `UnavailableWorkspace`, or a workspace that reports no
    environment; and a realtime session whose agent has a workspace capability or runs under
    `override(workspace=...)`, since realtime sessions do not support workspaces yet. Not detected: a custom
    wrapper that confines commands over a local workspace, a backend of your own whose ref names the provider
    `local` or `windows` but runs elsewhere, and a run or realtime session continuing a history that names a
    sandbox workspace with no workspace capability or override.
    """

    tools: ToolSelector[AgentDepsT] = field(default='all')
    """Which tools to define as functions in the kernel.

    - `'all'` (default): every eligible regular tool the agent has.
    - `Sequence[str]`: only tools whose names are listed.
    - Callable `(ctx, tool_def) -> bool | Awaitable[bool]`: tools where the callable returns `True`.

    The rest stay visible to the model as normal tool calls, as do tools annotated
    `model_facing=True` (such as `search_tools`, `load_capability`, and `ComputerUse`'s
    `computer`), tools not yet revealed by tool search, native fallbacks, and other
    code-execution tools.
    """

    max_retries: int = 3
    """Maximum number of retries for the `run_code` tool; code that raises counts as one."""

    _: KW_ONLY

    native_capabilities: Sequence[type[AbstractCapability[Any]]] = ()
    """Capability classes whose tools stay regular tool calls, whatever `tools` selects.

    A tool matches when the capability that contributed it, or one it wraps (as `PrefixTools` does), is an
    instance of a listed class. A deferred `CombinedCapability` contributes its children's tools itself, so
    list the group's own class to keep them native. Takes classes, so an agent spec can't set it.
    """

    max_tool_calls: int = 100
    """Maximum function calls one `run_code` call may make; calls past it raise `ToolCallError` in the kernel."""

    timeout: float | None = 60.0
    """Seconds one `run_code` call may run, not counting time spent in tool calls.

    Code still running then is interrupted with `KeyboardInterrupt`, and the kernel keeps its state.
    Code that ignores the interrupt for 5 more seconds gets its kernel shut down, and the next call
    starts a fresh one. A killed kernel that doesn't exit can hold up shutdown for up to 30 more seconds.
    `None` removes the limit.
    """

    kernel: IPythonKernel | None = None
    """A kernel to keep across agent runs, with its state.

    Unset, each run starts its own kernel when the model first runs code and shuts it down when the
    run ends. With a `LocalWorkspace` or `WindowsWorkspace`, that kernel runs in the workspace's working
    directory with the environment the workspace gives commands, not the agent process's. Pass an
    `IPythonKernel` to share one kernel across the runs of a conversation; you own it and shut it down,
    and it keeps the `cwd` and `env` you give it.
    """

    id: str | None = field(default='ipython_code_mode', kw_only=True)
    """Fixed, so two `IPythonCodeMode` on one agent that agree are one, and two that differ raise when it's built.

    Both register `run_code`. To keep two, give each its own `id` and wrap them in `PrefixTools`.
    """

    # Core reads this signature to generate the spec's JSON schema. Inherited, core falls back to the variadic base
    # `from_spec`, because the `ToolSelector` hint on `tools` refers to `ToolDefinition`, which this module doesn't
    # import, and publishes only the bare `'IPythonCodeMode'`. Reading `__init__` would not help: generating the
    # schema fails on `kernel`, whose `IPythonKernel` has no JSON schema.
    @classmethod
    def from_spec(
        cls,
        tools: SerializableToolSelector = 'all',
        max_retries: int = 3,
        *,
        id: str | None = 'ipython_code_mode',
        description: str | None = None,
        defer_loading: bool = False,
        native_capabilities: tuple[()] = (),
        max_tool_calls: int = 100,
        timeout: float | None = 60.0,
        kernel: None = None,
    ) -> IPythonCodeMode[AgentDepsT]:
        """Build from an agent spec, where `tools` takes names or metadata, and `native_capabilities` and `kernel` stay unset."""
        return cls(
            tools,
            max_retries,
            id=id,
            description=description,
            defer_loading=defer_loading,
            native_capabilities=native_capabilities,
            max_tool_calls=max_tool_calls,
            timeout=timeout,
            kernel=kernel,
        )

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one configuration stated twice; two that disagree raise rather than merge.

        Merging field by field would keep one of two `kernel`s silently, and union what two `tools` selectors move
        behind `run_code`.
        """
        return one_per_id(capabilities)

    def __post_init__(self) -> None:
        check_native_capabilities(self.native_capabilities)

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        use_default_from_spec(cls, IPythonCodeMode)

    def durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None:
        """Refuse every durable engine: it replays a workflow's code on recovery, which can't rebuild a kernel's state."""
        return "a kernel's state cannot be replayed"

    def get_ordering(self) -> CapabilityOrdering:
        """Wrap around `ToolSearch`, so `search_tools` stays native, and `ToolBridge`, so its dispatchers are sandboxed."""
        return CapabilityOrdering(position='outermost', wraps=[ToolSearch, ToolBridge])

    @property
    def _moves_tools_behind_its_own(self) -> bool:
        # A tool it takes off the list stays callable through `run_code`, so leaving the list isn't a withdrawal.
        return True

    @property
    def _wrapper_toolset_only_relocates_tools(self) -> bool:
        # Its wrapper restricts nothing: every tool it takes off the list stays callable through `run_code`. So until a
        # deferred instance loads, core skips it and the agent's tools are offered as they are without it. A subclass
        # that overrides `get_wrapper_toolset` may restrict tools, so its wrapper applies before the load.
        return type(self).get_wrapper_toolset is IPythonCodeMode.get_wrapper_toolset

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        """Wrap the agent's assembled toolset, splitting it into native tools and kernel functions."""
        return IPythonCodeModeToolset(
            wrapped=toolset,
            tool_selector=self.tools,
            native_capabilities=self.native_capabilities,
            max_retries=self.max_retries,
            max_tool_calls=self.max_tool_calls,
            timeout=self.timeout,
            kernel=self.kernel,
            capability=self,
        )
