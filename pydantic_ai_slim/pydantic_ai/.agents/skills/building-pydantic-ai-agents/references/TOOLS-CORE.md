# Tools Core

Read this file when the user wants to add function tools, organize toolsets, connect MCP servers, or use explicit common search tools.

## Add Tools to an Agent

Use `@agent.tool_plain` for pure functions and `@agent.tool` for tools that need `RunContext`.

```python
import random

from pydantic_ai import Agent, RunContext

agent = Agent('google:gemini-4-hydrogen', name='dice_tools_agent', deps_type=str)


@agent.tool_plain
def roll_dice() -> str:
    return str(random.randint(1, 6))


@agent.tool
def get_player_name(ctx: RunContext[str]) -> str:
    return ctx.deps
```

Use `Tool(fn)` when tools are defined outside the agent file or shared between agents.

## Choosing a Tool Registration Method

Default choices:

- `@agent.tool` when the tool needs deps, usage, retry count, or message history
- `@agent.tool_plain` when the tool is a plain function
- `Tool(...)` in `tools=[...]` when the tool should be reusable across agents
- `FunctionToolset` when multiple related tools should be managed as a group

## Share Thread-Bound Resources With Sync Tools

Sync tools run on worker threads, and parallel tool calls (and concurrent runs) can run them at the same time. Thread-bound or non-thread-safe resources, such as a SQLAlchemy `scoped_session` (its session is thread-local, so a tool on a worker thread doesn't get the session the calling code set up) or one shared `Session`, break in confusing ways. `UseThreadExecutor` doesn't help: it only bounds the pool, and tools still run on its worker threads, possibly concurrently ([docs](https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#parallel-tool-calls-concurrency)).

- Carry the session factory (a `sessionmaker`, not a session) in `deps`, and have each DB tool open its own session, e.g. `with ctx.deps.session_factory() as session:`, so nothing depends on which thread runs it.
- Or make the tool `async def` and use an async driver/`AsyncSession`, so it runs on the event loop.
- If tools must share one non-thread-safe resource, guard it with a `threading.Lock`; `sequential=True` serializes tools only within one run, not across concurrent runs. A library that needs single-thread affinity goes behind an `async def` tool that dispatches to a module-level `ThreadPoolExecutor(max_workers=1)` with `run_in_executor`.

## Describe Enum Options to the Model

An `Enum` parameter or field reaches the model as a bare list of values. Mix in `UseEnumMemberDocstrings` to
send the docstring written under each member as that option's description; the enum then renders as `anyOf` of
described `const`s. This is the enum counterpart to `model_config = ConfigDict(use_attribute_docstrings=True)`
on a Pydantic model — an `Enum` has no config to carry a flag, and any assigned class attribute becomes a
member, so a base class is the marker.
The docstrings are read from source (a notebook cell works). An enum built by calling an opted-in enum class
(`Priority('Urgency', {...})`) has none, and neither does one in a module installed as bytecode only, without its
`.py` file. Either way it warns with `EnumDocstringsUnavailableWarning` and stays a plain list: install the module's
`.py` source, or use `Choices()` for options built at run time.

```python
from enum import StrEnum

from pydantic_ai import Agent, UseEnumMemberDocstrings

agent = Agent('openai:gpt-5.2', name='ticket_agent')


class Urgency(UseEnumMemberDocstrings, StrEnum):
    """How urgent the ticket is."""

    low = 'low'
    """Can wait a week."""
    high = 'high'
    """Needs attention today."""


@agent.tool_plain
def set_urgency(urgency: Urgency) -> str:
    """Set the urgency of the ticket."""
    return f'Urgency set to {urgency.value}.'
```

Without the mix-in the docstrings are ignored and the schema is unchanged. `Literal`s have nowhere to write a
docstring; use a described `Enum` when the model needs to know what each option means.

A `bool` has two answers and nowhere to describe them; `Annotated[bool, BoolCriteria(true='...', false='...')]`
sends what each one means the same way, and the value stays a plain `bool`.

## Organize or Restrict Which Tools an Agent Can Use

Use toolsets when the user has multiple related tools or wants cross-cutting behavior applied to a group.

Examples:

- `FunctionToolset` for a bundle of Python tools
- MCP servers, which are themselves toolsets
- wrapper toolsets for approval, deferred loading, or other cross-cutting behavior

## Access Usage Stats, Message History, or Retry Count in Tools

Route this to `@agent.tool` with `RunContext`.

Useful `RunContext` fields include:

- `ctx.deps`
- `ctx.usage`
- `ctx.messages`
- `ctx.retry`
- `ctx.run_step` — the model requests of this run so far; starts again at 1 in every run, so key per-run
  mechanics (idempotency keys) on it
- `ctx.conversation_step` — the model requests of the whole conversation so far, derived from the message
  history; build instructions, system prompts or model settings from it, so a run restarted from the history
  shows the model the same content
- `ctx.realtime` — whether the run is a realtime session
- `ctx.realtime_session` — the live `RealtimeSession` in tools and `on_event` hooks (`None` in
  classic runs, setup hooks, and throughout `wrap_run`, whose context copy predates the connection)

Inside a realtime tool, `await ctx.realtime_session.close()` hangs up cleanly: the calling tool does
not resume, and its call is recorded as interrupted. Use `ctx.cancel()` instead when the session
context should raise `RunCancelled`; that route also records the call as interrupted.

## Take Trusted Ids and Scope From Deps, Not Tool Parameters

Every tool parameter is filled in by the model, so anything the model can be talked into writing is untrusted: a tenant, user, account or partner id, a role, or a scope or filter that limits which rows a query may touch. Don't expose these as parameters, even with a docstring saying "the current user". Put them in `deps`, set by your application from the authenticated session, and read them with `ctx.deps` in an `@agent.tool`. The model then only chooses what is its to choose, such as the status to filter by, and the tool applies the scope itself.

```python
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext


@dataclass
class SupportDeps:
    partner_id: str  # from the authenticated session


agent = Agent('openai:gpt-5.2', name='orders_agent', deps_type=SupportDeps)


def fetch_orders(partner_id: str, status: str) -> list[str]:
    return []  # query your database


# Don't: the model can pass any partner's id.
@agent.tool_plain
def list_orders_unsafe(partner_id: str, status: str) -> list[str]:
    return fetch_orders(partner_id, status)


# Do: the scope comes from deps; the model only picks the status.
@agent.tool
def list_orders(ctx: RunContext[SupportDeps], status: str) -> list[str]:
    return fetch_orders(ctx.deps.partner_id, status)
```

When the model must choose among ids it may legitimately use, validate its choice against deps in the tool and raise `ModelRetry` listing the allowed ones, the same way an output validator does (see [Validate Output Against Your Domain](./AGENTS-CORE.md#validate-output-against-your-domain)). The same rule applies to dynamic instructions: a function passed to `@agent.instructions` should read the tenant or role from `ctx.deps`, not from anything the model wrote earlier in the run, such as a tool's arguments or result.

## Use MCP Servers

For URL-based MCP servers, use the `MCP` capability — it runs the MCP server locally by default and lets you opt into the model provider's native MCP support with `native=True`. See the [MCP capability docs](https://pydantic.dev/docs/ai/capabilities/mcp/).

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import MCP

agent = Agent(
    'openai:gpt-5.2',
    name='mcp_agent',
    capabilities=[
        MCP('https://mcp.example.com/api'),               # Streamable HTTP, local-only by default
        MCP('https://mcp.example.com/other', native=True),  # opt into native with local fallback
    ],
)
```

The capability's first positional arg is the URL. To pass any other `MCPToolset` input — a `fastmcp.client.transports.*Transport`, pre-built `fastmcp.Client`, in-process `FastMCP` server, or local script path — use the `local=` keyword:

```python
from fastmcp.client.transports import StdioTransport

from pydantic_ai import Agent
from pydantic_ai.capabilities import MCP

agent = Agent(
    'openai:gpt-5.2',
    name='mcp_stdio_agent',
    capabilities=[MCP(local=StdioTransport(command='python', args=['mcp_server.py']))],
)
```

To keep an MCP server's tool names from colliding with other tools, pass `tool_prefix`: `MCP(url, tool_prefix='docs')` exposes `search` as `docs_search`, and `MCP(url, id='docs', tool_prefix=True)` uses the explicit `id=` as the prefix (`True` without `id=` raises `UserError`; the URL-derived id is never used). `allowed_tools` still names the server's own tools, and the `id` doesn't change. The prefix applies to local tools only; native MCP tools are named by the provider. Prefixing by default is planned for v3.

To use the skills an MCP server publishes, pass `MCP(url, id='docs', include_skills=True)` (needs `pydantic-ai-slim[mcp-skills]`). Each skill becomes a deferred capability `docs/<skill>` that the model loads with `load_capability`, which adds its `SKILL.md` to the instructions; its other files are read with a `read_mcp_skill_file` tool and checked against the skill's listed size and SHA-256 digest. A skill the server lists as `"dynamic"`, with no sizes or digests, is offered only with `include_skills={'allow_dynamic': True}`, and its files then aren't checked. It needs an explicit `id=` and a toolset the capability builds, from `url=` or a client, transport or server passed as `local=`: a pre-built `MCPToolset` raises `UserError`. See [Server skills](https://pydantic.dev/docs/ai/capabilities/mcp/#server-skills).

When each user has their own credentials for the MCP server (a multi-user or multi-tenant app), pass a function of the run context as the credentials instead of a fixed value: `MCP(url, authorization_token=lambda ctx: ctx.deps.mcp_token)` on the capability, or `MCPToolset(url, auth=lambda ctx: ctx.deps.mcp_token)` (and likewise `headers=`). It's called at the start of each run, and each run connects in an MCP session of its own with what it returned. Don't share one toolset between users with a fixed `httpx.Auth` that reads the user from a `ContextVar`: one session is opened as one user, and on FastMCP 3 overlapping runs send their requests with the first run's token. A toolset with function credentials never connects outside an agent run, so `async with toolset:` is a no-op and direct calls like `list_tools()` raise `UserError`; use `await toolset.for_run(ctx)` to get a connectable copy. See [per-user authentication](https://pydantic.dev/docs/ai/mcp/client/#per-user-authentication).

When you need to manage the toolset lifecycle yourself, share an MCP server across multiple agents, or use FastMCP-specific configuration that doesn't fit the capability shape, use [`MCPToolset`](https://pydantic.dev/docs/ai/mcp/client/) directly and pass it via `toolsets=[...]`. Its `tool_error_behavior` controls how a tool error from the server surfaces: `'retry'` (default) raises `ModelRetry`, `'failed'` raises `ToolFailed` (recorded as `outcome='failed'`), and `'error'` raises the raw `fastmcp` `ToolError`. For SEP-1686 tools with optional task support, set `prefer_tasks=False` to use normal calls; required tasks still use task-augmented execution. By default the toolset connects and lists its tools once per run, even when the model uses none of them; to avoid that for rarely used servers (such as deferred ones), pass the tools from `await toolset.list_tools()`, taken ahead of time, as `MCPToolset(url, tools=tools)`: `get_tools` then builds from that list without connecting, and the session opens lazily at the first tool call and stays open until the toolset exits. The list is used as given, so refreshing it is up to the app, and it can't be combined with `include_instructions=True`.

An agent inside an MCP server can use `MCPSamplingModel(ctx.session)` to request inference from the connected client. It accepts prior function tool calls, results, and retries via `message_history` using the MCP 2025-11-25 sampling format. This preserves completed tool exchanges; it does not enable new tool calls or multimodal tool results, and a request with function or output tools raises `ModelFeatureUnsupportedError`. It sends its request in the middle of the tool call, so the client must connect with FastMCP 3 or a FastMCP 4 `Client(..., mode='legacy')`; on FastMCP 4's default (2026-07-28) protocol the request fails with `NoBackChannelError`. See [MCP sampling](https://pydantic.dev/docs/ai/mcp/server/#mcp-sampling) and [how the server asks](https://pydantic.dev/docs/ai/mcp/client/#how-the-server-asks).

## Search with DuckDuckGo, Tavily, or Exa

Use common tools when the user wants explicit search tools rather than provider-adaptive capabilities.

```python
from pydantic_ai import Agent
from pydantic_ai.common_tools.duckduckgo import duckduckgo_search_tool

agent = Agent(
    'openai:gpt-5.2',
    name='duckduckgo_search_agent',
    tools=[duckduckgo_search_tool()],
    instructions='Search DuckDuckGo for the given query and return the results.',
)
```

Good default split:

- use the `WebSearch()` capability when the user wants the provider's native search; it is native-only by default, so add `local='duckduckgo'` (or another tool) to search on models without native search
- use `duckduckgo_search_tool()` / Tavily / Exa when the user explicitly wants those engines as tools
