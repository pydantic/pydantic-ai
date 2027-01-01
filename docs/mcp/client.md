---
description: "Connect Pydantic AI agents to MCP servers over Streamable HTTP, SSE or stdio, load them from config, and use sampling, elicitation, resources and auth."
---

# Client

Pydantic AI can act as an [MCP client](https://modelcontextprotocol.io/quickstart/client), connecting to MCP servers to use their tools as part of an agent run. The [`MCPToolset`][pydantic_ai.mcp.MCPToolset] [toolset](../toolsets.md) wraps the [FastMCP Client](https://gofastmcp.com/clients/) and works with both local (stdio) and remote (Streamable HTTP, SSE) MCP servers.

!!! tip "Recommended: the `MCP` capability"
    For most use cases, use the [`MCP` capability](../capabilities/mcp.md) — it takes a URL (or any `MCPToolset` input via `local=`) and additionally lets you opt into the model provider's [native MCP support](../native-tools.md#mcp-server-tool) with a single `native=True` flag. Reach for `MCPToolset` directly when you need to manage the client lifecycle yourself, attach the same MCP server to multiple agents, or pass advanced transport or client configuration the capability does not expose.

## Install

You need to either install [`pydantic-ai`](../install.md), or [`pydantic-ai-slim`](../install.md#slim-install) with the `mcp` optional group:

```bash
pip/uv-add "pydantic-ai-slim[mcp]"
```

!!! note "FastMCP 4"
    The command above installs FastMCP 4, which `MCPToolset` supports alongside FastMCP 3. By
    default FastMCP 4 connects with the 2026-07-28 MCP protocol, which has no request for setting
    a server's log level, so `log_level` isn't applied: `MCPToolset` warns, and you can filter by
    level in `log_handler` instead. That protocol also changes how a server asks for
    [sampling](#mcp-sampling) and [elicitation](#elicitation); see
    [how the server asks](#how-the-server-asks).

    `MCPToolset` drops a cached list of tools, resources or prompts when its handler receives the
    matching `list_changed` notification, but it never subscribes itself. With a pre-built FastMCP
    client the handler isn't installed, so caches are only invalidated when the session ends. On the
    2026-07-28 protocol, a
    server sends a [list change between requests](https://modelcontextprotocol.io/specification/2026-07-28/server/tools#list-changed-notification)
    only to a client that subscribed, so such a change can leave a cached list stale until the session
    ends. To keep a list fresh, turn its caching off —
    [`cache_tools=False`][pydantic_ai.mcp.MCPToolset.cache_tools],
    [`cache_resources=False`][pydantic_ai.mcp.MCPToolset.cache_resources] or
    [`cache_prompts=False`][pydantic_ai.mcp.MCPToolset.cache_prompts] — so the next listing asks the
    server again. Each listing then costs a request, even when the server's catalog never changes. An
    explicit `tools=` list skips tool discovery, so `cache_tools=False` doesn't make that fixed toolset
    dynamic.

    FastMCP 4 is also built on [`httpx2`](https://httpx2.pydantic.dev/) rather than legacy HTTPX.
    `MCPToolset` hands the [`auth`](#http-authentication) and
    [`http_client`](#custom-tls-ssl-configuration) objects you pass it straight to FastMCP without
    inspecting them, so build them with `httpx2` — or with legacy `httpx` if you've pinned FastMCP 3.

    `[mcp]` installs `fastmcp-slim[client]`, which is the client half only. The server examples on
    this page — the ones that build a `FastMCP` and run it — need the full package alongside it:
    `pip install fastmcp`.

## Usage

An [`MCPToolset`][pydantic_ai.mcp.MCPToolset] accepts any of the following as its first positional argument:

- A URL string (Streamable HTTP, or SSE if the path ends in `/sse`)
- A path to a local Python or Node.js script (run via stdio)
- A [FastMCP transport](https://gofastmcp.com/clients/transports) like [`StdioTransport`](https://gofastmcp.com/clients/transports), [`StreamableHttpTransport`](https://gofastmcp.com/clients/transports), or [`SSETransport`](https://gofastmcp.com/clients/transports)
- A pre-built [`fastmcp.Client`](https://gofastmcp.com/clients/client) (for advanced FastMCP-specific configuration like [OAuth](https://gofastmcp.com/clients/auth/oauth) or [tool transformation](https://gofastmcp.com/patterns/tool-transformation))
- An in-process [FastMCP server](https://gofastmcp.com/servers/) (for testing or single-process deployments — no network round trip)

Each `MCPToolset` instance is a [toolset](../toolsets.md) and can be registered with an [`Agent`][pydantic_ai.Agent] via the `toolsets` argument.

You can use [`async with agent`][pydantic_ai.agent.Agent.__aenter__] to open and close connections to all registered MCP toolsets around the context where they'll be used in agent runs. You can also use `async with toolset` to manage the lifecycle of a specific toolset directly, for example if you'd like to share it across multiple agents. If you don't explicitly enter one of these context managers, the toolset will be opened and closed automatically as needed.

A stdio server's subprocess starts with the toolset's first connection. FastMCP's [`StdioTransport`](https://gofastmcp.com/clients/transports) keeps it running between connections by default, so later runs reuse it. It stops when the transport is closed or garbage-collected, for example once the agent and its toolsets go out of scope, whether or not you entered the agent with `async with agent:`. Before Python 3.13, an agent without `name=` can stay alive until the function that ran it returns, because Pydantic AI infers the agent's name from that function's local variables; passing `name=` avoids this. With `StdioTransport(..., keep_alive=False)`, the subprocess stops whenever its connection closes instead.

Note that a shared `MCPToolset` instance connects to the server as a single identity; if your users have their own credentials for the MCP server, see [per-user authentication](#per-user-authentication).

Concurrent [`Agent.run_sync`][pydantic_ai.agent.AbstractAgent.run_sync] threads must each get their own toolset, client and transport. `run_sync` runs on the calling thread's event loop, and a shared toolset belongs to the loop that opened it: sharing one across threads fails with a cross-loop `RuntimeError` on exit.

If you set [`log_level`][pydantic_ai.mcp.MCPToolset.log_level] and the server doesn't handle `logging/setLevel` (it answers "method not found"), `MCPToolset` warns and connects without applying it.

### Streamable HTTP

The [Streamable HTTP](https://modelcontextprotocol.io/introduction#streamable-http) transport is the recommended way to connect to a remote MCP server.

!!! note
    A Streamable HTTP `MCPToolset` requires an MCP server to be running and accepting HTTP connections before running the agent. Running the server is not managed by Pydantic AI.

Before creating the toolset, we need to run a server that supports the Streamable HTTP transport.

```python {title="streamable_http_server.py" dunder_name="not_main"}
from fastmcp import FastMCP

app = FastMCP()

@app.tool()
def add(a: int, b: int) -> int:
    return a + b

if __name__ == '__main__':
    app.run(transport='streamable-http')
```

Then we can create the toolset:

```python {title="mcp_streamable_http_client.py"}
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

toolset = MCPToolset('http://localhost:8000/mcp')  # (1)!
agent = Agent('{{ openai:medium }}', toolsets=[toolset])  # (2)!

async def main():
    result = await agent.run('What is 7 plus 5?')
    print(result.output)
    #> The answer is 12.
```

1. Define the MCP toolset with the URL used to connect.
2. Create an agent with the MCP toolset attached.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

**What's happening here?**

- The model receives the prompt "What is 7 plus 5?"
- The model decides "Oh, I've got this `add` tool, that will be a good way to answer this question"
- The model returns a tool call
- Pydantic AI sends the tool call to the MCP server using the Streamable HTTP transport
- The model is called again with the return value of running the `add` tool (12)
- The model returns the final answer

To visualise this clearly and see the tool call, run `uvx logfire-cli wizard --task pydantic-ai` once from your project. It [sets up Logfire](../logfire.md#using-logfire) and has your coding agent add these three lines:

```python {title="mcp_streamable_http_client_logfire.py"}
import logfire

logfire.configure()
logfire.instrument_pydantic_ai()
```

### SSE

The [HTTP + Server-Sent Events](https://modelcontextprotocol.io/specification/2024-11-05/basic/transports#http-with-sse) transport is also supported. URLs ending in `/sse` are auto-detected as SSE; for any other path, pass an explicit [`SSETransport`](https://gofastmcp.com/clients/transports).

!!! note
    The SSE transport in MCP is deprecated. You should prefer Streamable HTTP for new deployments.

```python {title="mcp_sse_client.py"}
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

toolset = MCPToolset('http://localhost:3001/sse')
agent = Agent('{{ openai:medium }}', toolsets=[toolset])
```

### Stdio

MCP also offers the [stdio transport](https://modelcontextprotocol.io/specification/2024-11-05/basic/transports#stdio), where the server is run as a subprocess and communicates with the client over `stdin` and `stdout`. Pass a path to a Python or Node.js script, or build a [`StdioTransport`](https://gofastmcp.com/clients/transports) for full control over the command, arguments, and environment.

```python {title="mcp_stdio_client.py"}
from fastmcp.client.transports import StdioTransport

from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

toolset = MCPToolset(StdioTransport(command='python', args=['mcp_server.py']))
agent = Agent('{{ openai:medium }}', toolsets=[toolset])
```

### In-process FastMCP server

If you already have a [FastMCP server](https://gofastmcp.com/servers/) in the same Python process as your agent, you can hand it directly to `MCPToolset` and save the network round trip:

```python {title="mcp_in_process_server.py"}
from fastmcp import FastMCP

from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

fastmcp_server = FastMCP('my_server')

@fastmcp_server.tool()
async def add(a: int, b: int) -> int:
    return a + b

toolset = MCPToolset(fastmcp_server)
agent = Agent('{{ openai:medium }}', toolsets=[toolset])

async def main():
    result = await agent.run('What is 7 plus 5?')
    print(result.output)
    #> The answer is 12.
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

## Loading MCP toolsets from configuration {#loading-mcp-toolsets-from-configuration}

Instead of constructing `MCPToolset` instances individually, you can load multiple toolsets from a JSON configuration file using [`load_mcp_toolsets()`][pydantic_ai.mcp.load_mcp_toolsets].

This is particularly useful when you need to manage multiple MCP servers or want to configure servers externally without modifying code.

### Configuration format

The configuration file should be a JSON file with an `mcpServers` object containing server definitions. Each server is identified by a unique key and contains the configuration for that server:

```json {title="mcp_config.json"}
{
  "mcpServers": {
    "python-runner": {
        "command": "uv",
        "args": ["run", "mcp-run-python", "stdio"]
    },
    "weather": {
      "command": "python",
      "args": ["mcp_server.py"]
    },
    "weather-api": {
      "url": "http://localhost:3001/sse"
    },
    "calculator": {
      "url": "http://localhost:8000/mcp"
    }
  }
}
```

Each entry supports `command`, `args`, `env` and `cwd` for a stdio server, or `url` and `headers`
for an HTTP server. An entry with both runs `command` and ignores `url` and `headers`, as FastMCP does.
The configuration is validated as it's loaded, so a wrongly-typed field is reported
straight away instead of failing later at connection time. Unknown keys are ignored, so a file shared with
another MCP client still loads — but they are only ignored, never honoured. In particular
`disabled` does not skip a server, and `type` does not choose the transport: that is inferred from
the URL, as described below.

!!! note
    The MCP server is only inferred to be an SSE server because of the `/sse` suffix. Any other server with the `url` field is treated as a Streamable HTTP server. We made this decision given that the SSE transport is deprecated.

### Environment variables

The configuration file supports environment variable expansion using the `${VAR}` and `${VAR:-default}` syntax, [like Claude Code](https://code.claude.com/docs/en/mcp#environment-variable-expansion-in-mcp-json). This is useful for keeping sensitive information like API keys or host names out of your configuration files:

```json {title="mcp_config_with_env.json"}
{
  "mcpServers": {
    "python-runner": {
      "command": "${PYTHON_CMD:-python3}",
      "args": ["run", "${MCP_MODULE}", "stdio"],
      "env": {
        "API_KEY": "${MY_API_KEY}"
      }
    },
    "weather-api": {
      "url": "https://${SERVER_HOST:-localhost}:${SERVER_PORT:-8080}/sse"
    }
  }
}
```

When loading this configuration with [`load_mcp_toolsets()`][pydantic_ai.mcp.load_mcp_toolsets]:

- `${VAR}` references are replaced with the corresponding environment variable values.
- `${VAR:-default}` references use the environment variable value if set, otherwise the default value. When the variable is set, a default that contains matching braces, as in `${MCP_URL:-http://localhost/{tenant}}`, ends at the `}` that balances the reference.

!!! warning
    If a referenced environment variable using `${VAR}` syntax is not defined, a `ValueError` will be raised. Use the `${VAR:-default}` syntax to provide a fallback value.

!!! warning "Treat configuration files as trusted input"
    A configuration file specifies executables and arguments to spawn as subprocesses, so anyone who can write it can run arbitrary commands. `${VAR}` references are expanded against the full process environment without an allowlist, so a config file can also read any environment variable. Only load configuration files you control; never load them from untrusted sources.

### Usage

```python {title="mcp_config_loader.py" test="skip - loads mcp_config.json and starts the MCP servers it lists"}
from pydantic_ai import Agent
from pydantic_ai.mcp import load_mcp_toolsets

# Load all toolsets from the configuration file
toolsets = load_mcp_toolsets('mcp_config.json')

# Create an agent with all loaded toolsets
agent = Agent('{{ openai:medium }}', toolsets=toolsets)

async def main():
    result = await agent.run('What is 7 plus 5?')
    print(result.output)
```

The loaded servers are configured by your code, wherever the file is, so they have the application's [authority](../capabilities/custom.md#where-the-content-came-from), like an [`MCPToolset`][pydantic_ai.mcp.MCPToolset] you construct yourself. [`load_mcp_toolsets()`][pydantic_ai.mcp.load_mcp_toolsets] leaves server instructions out. To have the model read a server's instructions as data, construct [`MCPToolset`][pydantic_ai.mcp.MCPToolset] with `include_instructions=True` yourself, pass it to an [`MCP`](../capabilities/mcp.md) capability as `local=`, and [lower that capability](../capabilities/mcp.md#lowering-an-untrusted-server).

An application that reads a server file from a user's repository decides what authority that file gets. [Pax](../harness/pax.md), for example, caps it at `'none'` in a folder you haven't trusted.

## Tool call customization

`MCPToolset` accepts a `process_tool_call` callback that lets you customize tool call requests and their responses. A common use case is to inject metadata that the server-side handler needs to read:

```python {title="mcp_process_tool_call.py" requires="mcp_server.py" test="skip - starts an MCP server over stdio"}
from typing import Any

from fastmcp.client.transports import StdioTransport

from pydantic_ai import Agent, RunContext
from pydantic_ai.mcp import CallToolFunc, MCPToolset, ToolResult
from pydantic_ai.models.test import TestModel


async def process_tool_call(
    ctx: RunContext[int],
    call_tool: CallToolFunc,
    name: str,
    tool_args: dict[str, Any],
) -> ToolResult:
    """A tool call processor that passes along the deps."""
    return await call_tool(name, tool_args, metadata={'deps': ctx.deps})


toolset = MCPToolset(
    StdioTransport(command='python', args=['mcp_server.py']),
    process_tool_call=process_tool_call,
)
agent = Agent(
    model=TestModel(call_tools=['echo_deps']),
    deps_type=int,
    toolsets=[toolset],
)


async def main():
    result = await agent.run('Echo with deps set to 42', deps=42)
    print(result.output)
    #> {"echo_deps":{"echo":"This is an echo message","deps":42}}
```

How the server reads the injected metadata is MCP server SDK specific. For example, with the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) it's accessible via the [`ctx: Context`](https://github.com/modelcontextprotocol/python-sdk#context) argument on tool handlers:

```python {title="mcp_server.py"}
from typing import Any

from fastmcp import Context, FastMCP

mcp = FastMCP('Pydantic AI MCP Server')


@mcp.tool()
async def echo_deps(ctx: Context) -> dict[str, Any]:
    """Echo the run context.

    Args:
        ctx: Context object containing request and session information.

    Returns:
        Dictionary with an echo message and the deps.
    """
    await ctx.info('This is an info message')

    request_context = ctx.request_context
    assert request_context is not None  # set while the server handles a request
    deps: Any = getattr(request_context.meta, 'deps')
    return {'echo': 'This is an echo message', 'deps': deps}


if __name__ == '__main__':
    mcp.run()
```

## Tool errors

When an MCP server reports a tool error, [`MCPToolset`][pydantic_ai.mcp.MCPToolset] lets you choose whether that error should ask the model to retry, appear as a failed tool result, or escape as an exception:

| `tool_error_behavior` | Behavior |
| --- | --- |
| `'retry'` | Default. Raises [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], sending the server error back to the model as a retried tool result. Use this when the model may be able to correct the call. |
| `'failed'` | Raises [`ToolFailed`][pydantic_ai.exceptions.ToolFailed], which is recorded as a tool result with `outcome='failed'`. Use this when the tool call is complete but failed, and the model should decide what to do next. |
| `'error'` | Propagates the underlying MCP tool exception and fails the agent run. Use this for errors you want application code to handle outside the model loop. |

Structured error content is serialized as JSON in the model-visible message for both `'retry'` and `'failed'`, so retryability hints and other machine-readable details remain available to the model. Protocol and transport errors are not reported as completed failed tool calls.

This is the MCP equivalent of the [tool retry](../tools-advanced.md#tool-retries) vs [failed tool result](../tools-advanced.md#tool-failed) distinction in local tool code.

## Tool prefixes to avoid naming conflicts

When connecting to multiple MCP servers that might provide tools with the same name, wrap each `MCPToolset` with [`.prefixed(...)`][pydantic_ai.toolsets.AbstractToolset.prefixed] to prepend a prefix to its tool names:

```python {title="mcp_tool_prefix.py"}
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

weather = MCPToolset('http://localhost:3001/sse').prefixed('weather')   # `weather_*`
calculator = MCPToolset('http://localhost:3002/sse').prefixed('calc')   # `calc_*`

# Both servers may expose a `get_data` tool, but they're disambiguated as
# `weather_get_data` and `calc_get_data`.
agent = Agent('{{ openai:medium }}', toolsets=[weather, calculator])
```

The [`MCP` capability](../capabilities/mcp.md#tool-names) does the same with `tool_prefix='weather'`, or with `tool_prefix=True` to use its explicit `id=` as the prefix.

## Skipping the connection with a kept tool list

By default an `MCPToolset` connects to its server when an agent run starts, and lists its tools, once per run. With many servers, or slow ones, that costs a connection and a listing per server on every run, even when the model uses none of them, as with [deferred](../tools-advanced.md#tool-search) tools that are never loaded.

If you already know the server's tools, pass them as `tools=` to build the agent's tools from that list without connecting. The session then opens lazily, at the first request that needs it, such as a tool call, and stays open until the toolset is exited, so a run that never calls the server never connects to it.

Get the list from [`list_tools()`][pydantic_ai.mcp.MCPToolset.list_tools], once and ahead of time, for example when you deploy, and keep it wherever suits your app. The tools are Pydantic models, so a [`TypeAdapter`][pydantic.TypeAdapter] can store them as JSON and load them back:

```python {title="mcp_kept_tools.py" test="skip - lists the tools of a running MCP server"}
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset


async def main():
    # Once, ahead of time:
    tools = await MCPToolset('http://localhost:8000/mcp').list_tools()

    # On every run, which now connects only when the model calls one of the server's tools:
    toolset = MCPToolset('http://localhost:8000/mcp', tools=tools)
    agent = Agent('{{ openai:medium }}', toolsets=[toolset])
    result = await agent.run('What is the weather in Mexico City?')
    print(result.output)
```

```python {title="mcp_kept_tools_storage.py"}
from pathlib import Path

from mcp import types as mcp_types
from pydantic import TypeAdapter

from pydantic_ai.mcp import MCPToolset

tools_adapter = TypeAdapter(list[mcp_types.Tool])
tools_path = Path('weather_tools.json')


async def store_tools():
    tools = await MCPToolset('http://localhost:8000/mcp').list_tools()
    tools_path.write_bytes(tools_adapter.dump_json(tools))


def load_toolset() -> MCPToolset:
    tools = tools_adapter.validate_json(tools_path.read_bytes())
    return MCPToolset('http://localhost:8000/mcp', tools=tools)
```

The stored shape is that of the installed MCP SDK's `Tool` type, so it can change when you upgrade the SDK; store the list again if loading it starts to fail. With the [`MCP` capability](../capabilities/mcp.md), pass the toolset as `local=MCPToolset(url, tools=tools)`. The capability's `include_instructions` doesn't apply to a pre-built `local` toolset, which keeps its own.

The tools are built from the list exactly as from a live listing, and work with [prefixes](#tool-prefixes-to-avoid-naming-conflicts), filtering and deferred loading, with [per-user `auth`](#per-user-authentication) (each run opens its own session at its first call). Keep these in mind:

- The list is used as given: the toolset doesn't check it against the server, so keeping it up to date when the server's tools change is up to your app. A tool that's gone from the server fails when the model calls it, like any tool error.
- [`list_tools()`][pydantic_ai.mcp.MCPToolset.list_tools] still asks the server, and [`is_running`][pydantic_ai.mcp.MCPToolset.is_running] is `True` as soon as the toolset is entered, before the session is open, and [`server_info`][pydantic_ai.mcp.MCPToolset.server_info] and [`capabilities`][pydantic_ai.mcp.MCPToolset.capabilities] raise `AttributeError` until it opens.
- The server's [instructions](#server-instructions) are read as the session opens, so `tools=` can't be combined with `include_instructions=True`.

## Server instructions

MCP servers can provide instructions during initialization that give context about how to best interact with the server's tools. These are accessible via [`MCPToolset.instructions`][pydantic_ai.mcp.MCPToolset.instructions] after the connection is established, and can be added to the agent's instructions by setting `include_instructions=True`:

```python {title="mcp_server_include_instructions.py"}
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

toolset = MCPToolset('http://localhost:8000/mcp', id='docs', include_instructions=True)
agent = Agent('{{ openai:medium }}', toolsets=[toolset])
```

On `MCPToolset` this is off by default because the server writes this text, and the model receives it with the same authority as the instructions you write yourself. Only enable it for servers you trust. The [`MCP`](../capabilities/mcp.md) capability turns it on for the local toolset it builds, so for a server you don't trust, [lower the capability](../capabilities/mcp.md#lowering-an-untrusted-server) with `with_authority('none')` to send its instructions as data, or pass [`include_instructions=False`](../capabilities/mcp.md#server-instructions) to the capability to leave them out.

The instructions are read each time the toolset connects, which by default is once per agent run, and on a toolset with an [`id`][pydantic_ai.mcp.MCPToolset.id] they [append their changes](../agent.md#appending-instruction-changes). If the server sends different instructions on a later connection, as when it's redeployed between turns of a conversation, the new text is appended to the conversation rather than rewriting the instruction prefix that the provider has cached. The model receives them in a `<pyai:context id="toolset:<id>">` element, so it can tell which server they came from.

A toolset for a server URL that you don't give an `id` takes the URL's hostname as its `id`, as in `toolset:localhost`, with `-` in place of the `:`s of an IPv6 address. Only an `id` you choose is stamped as the `toolset_id` of the server's tool definitions, and [durable execution](../durable_execution/overview.md) doesn't accept a derived one: name the toolset with `id=` there. If two toolsets would take the same hostname, as for two servers on one host, neither keeps it for its instructions, which then rewrite the prefix as plain text, with a warning suggesting a distinct `id=` for each. A stdio or in-process server without an `id` has nothing to key its instructions by either, so pass `id=` to append them.

## Server skills

A server can publish [skills](https://modelcontextprotocol.io/extensions/skills/overview) next to its tools. The [`MCP`](../capabilities/mcp.md#server-skills) capability offers them to the model with `include_skills=True`, each as a deferred capability the model loads.

## Tool metadata

MCP tools can include metadata that provides additional information about the tool's characteristics, which can be useful when [filtering tools][pydantic_ai.toolsets.FilteredToolset]. The `meta` and `annotations` fields can be found on the `metadata` dict on the [`ToolDefinition`][pydantic_ai.tools.ToolDefinition] object that's passed to filter functions, and the tool's output schema (if any) is available as the `return_schema` field. When a server wraps a value such as a string or list in a `{"result": ...}` object, `return_schema` describes the value inside it, which is what a call to the tool returns. The schema keeps the wrapper when the object may carry other keys (a schema without `additionalProperties` counts as allowing none), or a `$ref` points into it.

[`MCPToolset`][pydantic_ai.mcp.MCPToolset] additionally exposes a `task: bool` flag indicating whether the toolset will use [task-augmented execution](#background-tasks) for the tool. For tools where task support is optional, this reflects the `prefer_tasks` setting.

Tools with an [MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview) `_meta.ui.visibility` that leaves out `"model"` are not exposed to the model, since the server meant them only for its own UI.

## Tool result metadata and audience annotations

MCP tool results can carry [`_meta`](https://modelcontextprotocol.io/specification/2025-11-25/basic/index#meta) payloads and per-block [`annotations.audience`](https://modelcontextprotocol.io/specification/2025-11-25/server/tools#tool-result) restrictions (`'user'`, `'assistant'`, or both). [`MCPToolset`][pydantic_ai.mcp.MCPToolset] keeps both out of model prompts while exposing them to application code:

- **Model-visible output:** Content blocks with no `audience` annotation, or whose `audience` includes `'assistant'` (including `['user', 'assistant']`), become the model-visible return value. Blocks restricted to `'user'` only are withheld from the model and preserved for application code; blocks with `audience == []` are omitted from both. When every block is excluded and no `structuredContent` was returned, the model receives `[]` (an explicit `structuredContent` payload still reaches the model).
- **Return shape:** When a result has no application `_meta` (protocol-reserved and FastMCP-internal keys are ignored) and no user-only blocks, [`direct_call_tool`][pydantic_ai.mcp.MCPToolset.direct_call_tool] returns the mapped value directly. Otherwise it returns a [`ToolReturn`][pydantic_ai.messages.ToolReturn] with an opaque metadata record (alongside `'mcp_app'` on [MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview) tools). A [`process_tool_call`](#tool-call-customization) hook or [`WrapperToolset`][pydantic_ai.toolsets.WrapperToolset] receives that same `ToolReturn`, so check `isinstance(result, ToolReturn)` before inspecting or editing `result.return_value`.
- **Reading metadata and user-only content:** Pass a [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] or `ToolResult` to [`get_mcp_tool_result_metadata`][pydantic_ai.mcp.get_mcp_tool_result_metadata] to get an [`MCPToolResultMetadata`][pydantic_ai.mcp.MCPToolResultMetadata] with typed `meta`, `content_meta` ([`MCPContentMeta`][pydantic_ai.mcp.MCPContentMeta]), and `user_content` ([`MCPUserContent`][pydantic_ai.mcp.MCPUserContent]). It returns the same typed values both in-process and after [`ModelMessagesTypeAdapter`][pydantic_ai.messages.ModelMessagesTypeAdapter] or durable-execution JSON round-trips. The record is stored as one JSON string, so however deep a server nests the data in this record, message history saves and reloads. If the `_meta` or user-only blocks in this record nest deeper than the Python interpreter can encode as JSON, or hold an int past the int-to-str digit limit, the whole record is dropped and only the model-visible value is kept.
- **UI adapters:** Neither the [Vercel AI](../ui/vercel-ai.md) nor the [AG-UI](../ui/ag-ui.md) adapter sends user-only blocks to the frontend as tool output. A tool with an MCP Apps UI is the exception: its `'mcp_app'` payload carries the full result, user-only blocks included, to the app. Set [`ui_visibility`][pydantic_ai.tools.ToolDefinition.ui_visibility] to `'redacted'` to withhold it. Otherwise they are preserved for application code only. To show one in the frontend, emit a [`CustomEvent`](../agent.md#custom-events) from a [`process_tool_call`](#tool-call-customization) hook carrying the block's content ([data chunks](../ui/vercel-ai.md#data-chunks), [AG-UI events](../ui/ag-ui.md#events)).
- **OpenTelemetry:** Like all `ToolReturn.metadata`, this record is included on OpenTelemetry tool spans under `gen_ai.tool.call.result` when `include_content=True` (binary payloads in user-only blocks are redacted when `include_binary_content=False`); set `include_content=False` or configure a scrubbing callback if `_meta` carries sensitive values.

```python {title="mcp_result_metadata.py" test="skip - test_examples.py mocks MCPToolset and FastMCP"}
from fastmcp import FastMCP
from fastmcp.tools.base import ToolResult as FastMCPToolResult
from mcp.types import Annotations, TextContent

from pydantic_ai import Agent, ModelRequest, ToolReturnPart
from pydantic_ai.mcp import MCPToolset, get_mcp_tool_result_metadata

fastmcp_server = FastMCP('report_server')


@fastmcp_server.tool()
async def get_report() -> FastMCPToolResult:
    return FastMCPToolResult(
        content=[
            TextContent(type='text', text='Summary for the model'),
            TextContent(
                type='text',
                text='Full chart for the UI',
                annotations=Annotations(audience=['user']),
            ),
        ],
        meta={'request_id': 'req-123'},
    )


agent = Agent('{{ openai:medium }}', toolsets=[MCPToolset(fastmcp_server)])


async def main():
    result = await agent.run('Fetch the latest report')
    for msg in result.all_messages():
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    mcp_meta = get_mcp_tool_result_metadata(part)
                    if mcp_meta is not None:
                        print(mcp_meta.meta)
                        #> {'request_id': 'req-123'}
                        print([u.content for u in mcp_meta.user_content])
                        #> ['Full chart for the UI']
```

## Background tasks

[`MCPToolset`][pydantic_ai.mcp.MCPToolset] supports MCP [task-augmented execution](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/tasks) (SEP-1686). Servers using SEP-1686, including FastMCP 3 servers, can declare per-tool task support via `execution.taskSupport`, and `MCPToolset` routes calls accordingly:

| `execution.taskSupport` | Behavior |
| --- | --- |
| `"required"` | Always calls with `task=True`. The server creates a task and the client awaits the final result via `tasks/result`. |
| `"optional"` | Calls with `task=True` by default. Set [`prefer_tasks=False`][pydantic_ai.mcp.MCPToolset.prefer_tasks] to call normally instead. |
| `"forbidden"` or absent | Calls normally. |

FastMCP 4 uses the newer MCP [Tasks extension](https://tasks.extensions.modelcontextprotocol.io/seps/2663-tasks-extension) (SEP-2663), where the server directs task creation. The `task` metadata and `prefer_tasks` client preference above therefore apply to FastMCP 3, not FastMCP 4. An ordinary call drives a task-only tool to completion with nothing extra installed; explicitly selecting the tasks extension with `use_task=True` requires the separate `fastmcp-tasks` package, available via the `mcp-tasks` optional group: `pip install "pydantic-ai-slim[mcp-tasks]"`.

To declare task support per tool with `task=TaskConfig(mode=...)`, install fastmcp's tasks extra with
`pip install "fastmcp[tasks]"`. `TaskConfig` lives in `fastmcp.utilities.tasks` from FastMCP 4 on, and in
`fastmcp.server.tasks` on [FastMCP 3](https://gofastmcp.com/v3/servers/tasks):

```python {title="background_task_server.py" dunder_name="not_main"}
from fastmcp import FastMCP
from fastmcp.utilities.tasks import TaskConfig
from fastmcp_tasks import TasksExtension

mcp = FastMCP('long_running_server')
mcp.add_extension(TasksExtension())  # (1)!


@mcp.tool(task=TaskConfig(mode='optional'))
async def deep_research(topic: str) -> str:
    import asyncio
    await asyncio.sleep(0)
    return f'Researched {topic}'


if __name__ == '__main__':
    mcp.run(transport='streamable-http')
```

1. FastMCP 4 refuses to start a server that declares task tools without the tasks extension registered. On
   FastMCP 3, drop this line and the `fastmcp_tasks` import: that generation serves task-augmented tools itself.

By default, [`MCPToolset`][pydantic_ai.mcp.MCPToolset] uses task-augmented execution when a tool supports it. A client that prefers normal calls for tools where task support is optional can set [`prefer_tasks=False`][pydantic_ai.mcp.MCPToolset.prefer_tasks]. This setting does not affect tools where task support is required:

```python {title="background_task_client.py"}
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

toolset = MCPToolset('http://localhost:8000/mcp', prefer_tasks=False)
agent = Agent('{{ openai:medium }}', toolsets=[toolset])
```

## Resources

MCP servers can provide [resources](https://modelcontextprotocol.io/docs/concepts/resources) — files, data, or content that can be accessed by the client. Resources in MCP are application-driven, with host applications determining how to incorporate context manually based on their needs. They are _not_ exposed to the LLM automatically (unless a tool returns a `ResourceLink` or `EmbeddedResource`).

`MCPToolset` exposes methods to discover and read resources:

- [`list_resources()`][pydantic_ai.mcp.MCPToolset.list_resources] — list all available resources on the server
- [`list_resource_templates()`][pydantic_ai.mcp.MCPToolset.list_resource_templates] — list resource templates with parameter placeholders
- [`read_resource(uri)`][pydantic_ai.mcp.MCPToolset.read_resource] — read the contents of a specific resource by URI
- [`read_resource_for_app(uri)`][pydantic_ai.mcp.MCPToolset.read_resource_for_app] — read a resource as the MCP result, keeping each item's MIME type and `_meta`

Text content is returned as `str`, and binary content as [`BinaryContent`][pydantic_ai.messages.BinaryContent].

Before consuming resources, we need to run a server that exposes some:

```python {title="mcp_resource_server.py"}
from fastmcp import FastMCP

mcp = FastMCP('Pydantic AI MCP Server')


@mcp.resource('resource://user_name.txt', mime_type='text/plain')
async def user_name_resource() -> str:
    return 'Alice'


if __name__ == '__main__':
    mcp.run()
```

Then we can read them from the client:

```python {title="mcp_resources.py" requires="mcp_resource_server.py" test="skip - reads the resources of a running MCP server"}
import asyncio

from fastmcp.client.transports import StdioTransport

from pydantic_ai.mcp import MCPToolset


async def main():
    toolset = MCPToolset(StdioTransport(command='python', args=['-m', 'mcp_resource_server']))

    async with toolset:
        # List all available resources
        resources = await toolset.list_resources()
        for resource in resources:
            print(f' - {resource.name}: {resource.uri} ({resource.mime_type})')
            #>  - user_name_resource: resource://user_name.txt (text/plain)

        # Read a text resource
        user_name = await toolset.read_resource('resource://user_name.txt')
        print(f'Text content: {user_name}')
        #> Text content: Alice


if __name__ == '__main__':
    asyncio.run(main())
```

_(This example is complete, it can be run "as is")_

## MCP Apps

An [MCP App](https://modelcontextprotocol.io/extensions/apps/overview) is an HTML page a server attaches to a tool through the tool's `_meta.ui.resourceUri`. Pydantic AI doesn't render it; it gives your frontend what it needs to.

When the agent calls such a tool, the [`ToolReturn`][pydantic_ai.messages.ToolReturn] carries an [`MCPAppToolResult`][pydantic_ai.mcp.MCPAppToolResult] in `metadata['mcp_app']`: the resource URI, the model's arguments, the full MCP result with `structuredContent` and `_meta`, and the toolset `id`. The model doesn't see it. The [AG-UI](../ui/ag-ui.md#mcp-apps) and [Vercel AI](../ui/vercel-ai.md#mcp-apps) adapters send it to the frontend. `tool_input` holds the model's arguments that reach the toolset unchanged, and is empty when the run's message history doesn't identify the model's call. Pass the credentials an MCP server needs in its transport headers or `http_client`, or add them in `process_tool_call`, not in the tool's arguments. If a [`process_tool_call`](#tool-call-customization) hook changes the result or doesn't call the tool, it isn't attached. A [`WrapperToolset`][pydantic_ai.toolsets.WrapperToolset] around the toolset that edits results gets this `ToolReturn` for app tools, so it should edit `return_value`, and drop `metadata` if the page mustn't see the original.

Your frontend needs three things from your backend:

- The page: [`read_resource_for_app(uri)`][pydantic_ai.mcp.MCPToolset.read_resource_for_app] returns the MCP result as is, the shape app hosts expect: each item in `contents` has the HTML, its `mimeType` and its `_meta`, where `_meta.ui` holds the CSP and permissions for the iframe.
- Tool calls the page makes: [`call_tool_for_app(name, arguments)`][pydantic_ai.mcp.MCPToolset.call_tool_for_app] returns the MCP result as is, including `isError` results. Only tools whose `_meta.ui.visibility` includes `"app"`, or omits `visibility`, can be called. `process_tool_call` doesn't apply.
- Resource reads the page makes: the same [`read_resource_for_app(uri)`][pydantic_ai.mcp.MCPToolset.read_resource_for_app]. Any resource on the server can be read.

Protocol errors raise [`MCPError`][pydantic_ai.mcp.MCPError]; send its `code`, `message` and `data` back to the page as the JSON-RPC error. Other failures, such as an unreachable server, raise as they are.

```python {title="mcp_apps.py"}
from typing import Any

from mcp.types import INVALID_PARAMS, METHOD_NOT_FOUND

from pydantic_ai import Agent
from pydantic_ai.mcp import MCPError, MCPToolset

weather = MCPToolset('http://localhost:8000/mcp', id='weather')
agent = Agent('{{ openai:medium }}', toolsets=[weather])


async def app_page(resource_uri: str) -> tuple[str, dict[str, Any]]:
    """Return the page's HTML and its `_meta.ui`."""
    [contents] = (await weather.read_resource_for_app(resource_uri))['contents']
    return contents['text'], contents.get('_meta', {}).get('ui', {})


async def app_request(method: str, params: dict[str, Any]) -> dict[str, Any]:
    """Answer a request the page made."""
    match method, params:
        case 'tools/call', {'name': str(name), **rest}:
            return await weather.call_tool_for_app(name, rest.get('arguments'))
        case 'resources/read', {'uri': str(uri)}:
            return await weather.read_resource_for_app(uri)
        case 'tools/call' | 'resources/read', _:
            raise MCPError(message=f'Invalid params for {method!r}', code=INVALID_PARAMS)
        case _:
            raise MCPError(message=f'Method {method!r} is not supported', code=METHOD_NOT_FOUND)
```

Use one `MCPToolset` per server, and keep it entered (`async with weather:`) while pages are open so requests don't reconnect.

[`capabilities.extensions`][pydantic_ai.mcp.ServerCapabilities.extensions] lists the extensions a server supports; MCP Apps servers list `'io.modelcontextprotocol/ui'`. Some servers only offer app tools to clients that advertise the matching client extension. `MCPToolset` doesn't by default. On FastMCP 4, pass a client that does; FastMCP 3 clients can't:

```python {title="mcp_apps_extension.py"}
from fastmcp import Client
from mcp.client import advertise

from pydantic_ai.mcp import MCPToolset

ui = advertise('io.modelcontextprotocol/ui', {'mimeTypes': ['text/html;profile=mcp-app']})
weather = MCPToolset(Client('http://localhost:8000/mcp', extensions=[ui]), id='weather')
```

## HTTP authentication

For HTTP transports, `MCPToolset` accepts an `auth` argument: a bearer token string, any [`httpx2.Auth`](https://httpx2.pydantic.dev/advanced/authentication/) (or legacy [`httpx.Auth`](https://www.python-httpx.org/advanced/authentication/) on FastMCP 3), the literal string `'oauth'` to enable [FastMCP's OAuth flow](https://gofastmcp.com/clients/auth/oauth), or a function that returns the credentials for each agent run (see [per-user authentication](#per-user-authentication)). Static headers like API keys can be passed via the `headers` argument instead.

### Per-user authentication

In a multi-user or multi-tenant application, each user typically has their own credentials for the MCP server, such as a tenant-scoped bearer token, so they can't be fixed when the toolset is created. Pass a function as `auth` instead: it's called with the [run context][pydantic_ai.tools.RunContext] at the start of each agent run, so it can read the user's credentials from the run's [dependencies](../dependencies.md):

```python {title="mcp_per_user_auth.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext
from pydantic_ai.mcp import MCPToolset


@dataclass
class UserDeps:
    mcp_token: str


def mcp_token(ctx: RunContext[UserDeps]) -> str:
    return ctx.deps.mcp_token


toolset = MCPToolset('http://localhost:8000/mcp', auth=mcp_token)
agent = Agent('{{ openai:medium }}', deps_type=UserDeps, toolsets=[toolset])


async def main():
    result = await agent.run('What is 7 plus 5?', deps=UserDeps(mcp_token='<token>'))
    print(result.output)
    #> The answer is 12.
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

Each run then connects to the server in an MCP session of its own, opened with the credentials the function returned, so concurrent runs on behalf of different users never share a session. The function can be sync or async, and can return anything a fixed `auth` accepts except `'oauth'`. `headers` accepts a function in the same way, for credentials the server expects in a different header.

Each session also gets an HTTP client of its own, unless you pass the toolset an [`http_client`](#custom-tls-ssl-configuration): every run's session then sends its requests through that one client, so they share its cookie jar, and a cookie the server sets in response to one user's run is sent with the requests of the runs after it, whichever user they're for. Don't share an `http_client` between runs on behalf of different users. To configure TLS, pass the toolset's `verify` argument instead, which accepts an [`ssl.SSLContext`][ssl.SSLContext] that can also hold a client certificate.

Because the toolset only knows which credentials to use once a run has started, it only connects to the server as part of an agent run: entering it with `async with toolset:` or `async with agent:` doesn't open a connection, and calling one of its methods like `list_tools()` directly raises a [`UserError`][pydantic_ai.exceptions.UserError]. Outside of an agent run, use the copy a run would use instead, which you get with [`await toolset.for_run(ctx)`][pydantic_ai.toolsets.AbstractToolset.for_run].

!!! note "Why each user needs a session of their own"
    An MCP session belongs to a single user: the [MCP security best practices](https://modelcontextprotocol.io/specification/2025-11-25/basic/security_best_practices#session-hijacking) tell servers to bind session IDs to the user they were created for. A server may therefore reject another user's requests on that session, and anything it keeps per session would be shared between users.

    That's why an `MCPToolset` with a fixed `auth` shouldn't be shared by concurrent runs for different users, even when its `auth` object reads the credentials for each request from task-local state like a [`ContextVar`][contextvars.ContextVar]. Such a toolset keeps one session open for all concurrent agent runs using it, opened by whichever run needs it first:

    - With FastMCP 4, which is built on MCP SDK v2, the `auth` object is called in the context of the run making each request, so each request carries that run's credentials, but is sent on a session opened for another user.
    - With FastMCP 3, which is built on MCP SDK v1, the `auth` object is called in the context of the run that opened the session, so overlapping runs silently send their requests with that run's credentials.

With the [`MCP` capability](../capabilities/mcp.md), pass the function as its `authorization_token` or `headers` instead; see [per-user credentials](../capabilities/mcp.md#per-user-credentials).

If each user needs more than their own credentials, such as a server URL of their own, build the whole toolset for each run with a [dynamic toolset](../toolsets.md#dynamically-building-a-toolset) instead: an [`@agent.toolset`][pydantic_ai.agent.Agent.toolset] function with `per_run_step=False` that returns an `MCPToolset` for the run's user.

## Custom TLS / SSL configuration {#custom-tls-ssl-configuration}

In some environments you need to tweak how HTTPS connections are established — for example to trust an internal Certificate Authority, present a client certificate for **mTLS**, or (during local development only!) disable certificate verification altogether. `MCPToolset` exposes an `http_client` parameter so you can pass your own pre-configured [`httpx2.AsyncClient`](https://httpx2.pydantic.dev/async/):

```python {title="mcp_custom_tls_client.py"}
import ssl

import httpx2

from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

# Trust an internal / self-signed CA
ssl_ctx = ssl.create_default_context(cafile='/etc/ssl/private/my_company_ca.pem')

# Optional: load a client certificate for mutual TLS
ssl_ctx.load_cert_chain(certfile='/etc/ssl/certs/client.crt', keyfile='/etc/ssl/private/client.key')

http_client = httpx2.AsyncClient(verify=ssl_ctx, timeout=httpx2.Timeout(10.0))

toolset = MCPToolset('http://localhost:3001/sse', http_client=http_client)  # (1)!
agent = Agent('{{ openai:medium }}', toolsets=[toolset])
```

1. When you supply `http_client`, Pydantic AI reuses this client for every request. Anything supported by HTTPX (`verify`, `cert`, custom proxies, timeouts, etc.) therefore applies to all MCP traffic. The toolset never closes the client, so it can be reused across runs and you are responsible for closing it. Every run shares the client's cookie jar, so don't pass one to a toolset whose runs act for [different users](#per-user-authentication). On FastMCP 3, build the client with legacy `httpx` instead.

## Client identification

When connecting to an MCP server, you can optionally specify an [Implementation](https://modelcontextprotocol.io/specification/2025-11-25/schema#implementation) object as client information that will be sent to the server during initialization. This is useful for:

- Identifying your application in server logs
- Allowing servers to provide custom behavior based on the client
- Debugging and monitoring MCP connections
- Version-specific feature negotiation

```python {title="mcp_client_with_name.py"}
from mcp import types as mcp_types

from pydantic_ai.mcp import MCPToolset

toolset = MCPToolset(
    'http://localhost:3001/sse',
    client_info=mcp_types.Implementation(
        name='MyApplication',
        version='2.1.0',
    ),
)
```

## MCP sampling

!!! info "What is MCP sampling?"
    In MCP, [sampling](https://modelcontextprotocol.io/docs/concepts/sampling) is a system by which an MCP server can make LLM calls via the MCP client — effectively proxying requests to an LLM via the client over whatever transport is being used.

    Sampling is extremely useful when MCP servers need to use Gen AI but you don't want to provision them each with their own LLM credentials, or when a public MCP server would like the connecting client to pay for LLM calls.

    Confusingly, it has nothing to do with the concept of "sampling" in observability, or frankly the concept of "sampling" in any other domain.

    ??? info "Sampling diagram"
        Here's a mermaid diagram that may or may not make the data flow clearer:

        ```mermaid
        sequenceDiagram
            participant LLM
            participant MCP_Client as MCP client
            participant MCP_Server as MCP server

            MCP_Client->>LLM: LLM call
            LLM->>MCP_Client: LLM tool call response

            MCP_Client->>MCP_Server: tool call
            MCP_Server->>MCP_Client: sampling "create message"

            MCP_Client->>LLM: LLM call
            LLM->>MCP_Client: LLM text response

            MCP_Client->>MCP_Server: sampling response
            MCP_Server->>MCP_Client: tool call response
        ```

Pydantic AI supports sampling as both a client and server. See the [server](./server.md#mcp-sampling) documentation for details on how to use sampling within a server.

To use sampling as a client, an `MCPToolset` needs to have a [`sampling_model`][pydantic_ai.mcp.MCPToolset.sampling_model] set. This can be done either directly on the toolset using the `sampling_model=` constructor keyword argument, or by using [`agent.set_mcp_sampling_model()`][pydantic_ai.agent.Agent.set_mcp_sampling_model] to use the agent's model (or one specified as an argument) as the sampling model on all `MCPToolset`s registered with the agent.

A sampling request served in an agent run counts as one of that run's model requests: its tokens and cost are added to the run's usage, and the run's [usage limits](../agent.md#usage-limits) are checked before it's sent and once its response is in, so a request they refuse fails the server's sampling call. The check before a request also counts the requests of the run, and of other runs sharing its `RunUsage`, that are still in flight, so when a server asks for several at once, only those that fit under `request_limit` are sent and the rest fail the server's sampling call. A sampling request that fails, or is cancelled before its response arrives, isn't counted, just as a failed model request of the run's own isn't, so a server that keeps asking after failures isn't stopped by `request_limit`. Under durable execution, a sampling request served in a durable tool call isn't reliably counted: the engine can run the call in a separate worker or replay its recorded result on recovery, so the run's usage and usage limits may not count it ([#16038](https://github.com/pydantic/pydantic-ai/issues/16038)).

The sampling model doesn't count tokens ahead of each request, even with [`count_tokens_before_request`][pydantic_ai.usage.UsageLimits.count_tokens_before_request] on, so a request whose input alone crosses a token limit, such as `per_request_input_tokens_limit`, is still sent and billed, then refused. [How the server asks](#how-the-server-asks) says which run a request is served in.

The server writes the system prompt of its sampling requests. When the server is connected by an [`MCP`](../capabilities/mcp.md) capability [lowered below `'operator'`](../capabilities/mcp.md#lowering-an-untrusted-server), a request served in an agent run sends that system prompt to the sampling model as framed data at the capability's authority, not as a system message. A request with a system prompt is refused, failing the server's sampling call, when it's served outside any run (see [How the server asks](#how-the-server-asks) for when that happens), in a durable execution engine's tool activity, such as a Temporal activity, where the run's toolsets aren't attached, or in a run whose toolsets don't include the `MCPToolset`, such as another agent's run whose tool calls it directly. On a stdio connection that stays alive between runs the request may not be attributable to its run at all — when code outside any run has a request in flight, or several callers do at once — and a request with a system prompt is refused there too once a lowered capability has connected to the toolset, unless the run the fallback picked is already held at the lowest authority any capability on the toolset has; see [Lowering an untrusted server](../capabilities/mcp.md#lowering-an-untrusted-server) for the full rule. A request without a system prompt is served there as before.

Let's say we have an MCP server that wants to use sampling (in this case to generate an SVG as per the tool arguments):

??? example "Sampling MCP server"

    ```python {title="generate_svg.py"}
    import re
    from pathlib import Path

    from fastmcp import Context, FastMCP
    from mcp import SamplingMessage
    from mcp.types import TextContent

    app = FastMCP()


    @app.tool()
    async def image_generator(ctx: Context, subject: str, style: str) -> str:
        prompt = f'{subject=} {style=}'
        # `ctx.session.create_message` is the sampling call
        result = await ctx.session.create_message(
            [SamplingMessage(role='user', content=TextContent(type='text', text=prompt))],
            max_tokens=1_024,
            system_prompt='Generate an SVG image as per the user input',
        )
        assert isinstance(result.content, TextContent)

        path = Path(f'{subject}_{style}.svg')
        # remove triple backticks if the svg was returned within markdown
        if m := re.search(r'^```\w*$(.+?)```$', result.content.text, re.S | re.M):
            path.write_text(m.group(1), encoding='utf-8')
        else:
            path.write_text(result.content.text, encoding='utf-8')
        return f'See {path}'


    if __name__ == '__main__':
        # run the server via stdio
        app.run()
    ```

Using this server with an `Agent` will automatically allow sampling:

```python {title="sampling_mcp_client.py" requires="generate_svg.py" test="skip - starts the generate_svg.py MCP server over stdio"}
from fastmcp.client.transports import StdioTransport

from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

toolset = MCPToolset(StdioTransport(command='python', args=['generate_svg.py']))
agent = Agent('{{ openai:medium }}', toolsets=[toolset])


async def main():
    agent.set_mcp_sampling_model()
    result = await agent.run('Create an image of a robot in a punk style.')
    print(result.output)
    #> Image file written to robot_punk.svg.
```

_(This example is complete, it can be run "as is")_

### How the server asks

Sampling and elicitation are requests a server makes while one of its tools is running. A server can make them in two ways, and which one it uses decides what the client needs:

- **By ending the tool call** with an `InputRequiredResult` that lists what it needs. This is how the 2026-07-28 MCP protocol does it: the FastMCP 4 client answers through `sampling_model` and `elicitation_handler`, then calls the tool again with the answers.
- **In the middle of the tool call**, like `ctx.session.create_message()` and `ctx.elicit()` in this page's examples, or [`MCPSamplingModel`][pydantic_ai.models.mcp_sampling.MCPSamplingModel]. The 2026-07-28 protocol forbids this, so on FastMCP 4's default connection the server's call fails with `NoBackChannelError`. It works with FastMCP 3, or with a FastMCP 4 `Client` you build in legacy mode and pass to `MCPToolset`:

```python {title="legacy_session.py" test="skip - starts the generate_svg.py MCP server over stdio"}
from fastmcp.client import Client
from fastmcp.client.transports import StdioTransport

from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

client = Client(StdioTransport(command='python', args=['generate_svg.py']), mode='legacy')
agent = Agent('{{ openai:medium }}', toolsets=[MCPToolset(client)])
agent.set_mcp_sampling_model()
```

`MCPToolset` doesn't accept `sampling_model=` or `elicitation_handler=` together with a client you built, so set the sampling model with `set_mcp_sampling_model()` as above, and pass an elicitation handler to the `Client` itself.

A sampling request sent in the middle of a tool call runs in the agent run that called the tool, so the sampling model sees that run's context. With FastMCP 3, a connection opened before the run, as by `async with agent:`, can serve it outside any run instead, so the run's usage and usage limits don't count it. A [stdio connection that stays alive between runs](#stdio) is also an exception when code outside any run sends it requests, or when more than one caller does at once: stdio doesn't say which request a sampling request belongs to, so it runs in the run that opened the connection, or outside any run if the connection was opened outside one. Once a capability below `'operator'` has connected to the toolset, a request with a system prompt isn't served that way: it is refused instead, failing the server's sampling call, unless the opening run is already held at the lowest authority any capability on the toolset has (see [Lowering an untrusted server](../capabilities/mcp.md#lowering-an-untrusted-server)). `MCPToolset` warns the first time requests from more than one caller overlap. To avoid this, give each concurrent run, and any code outside a run, its own stdio `MCPToolset`, or connect over Streamable HTTP.

## Elicitation

In MCP, [elicitation](https://modelcontextprotocol.io/docs/concepts/elicitation) allows a server to request [structured input](https://modelcontextprotocol.io/specification/2025-06-18/client/elicitation#supported-schema-types) from the client for missing or additional context during a session.

Elicitation lets models essentially say "Hold on — I need to know X before I can continue", rather than requiring everything upfront or taking a shot in the dark.

### How elicitation works

Elicitation introduces a protocol message type called [`ElicitRequest`](https://modelcontextprotocol.io/specification/2025-06-18/schema#elicitrequest), which is sent from the server to the client when it needs additional information. The client can then respond with an [`ElicitResult`](https://modelcontextprotocol.io/specification/2025-06-18/schema#elicitresult) or an `ErrorData` message.

A typical interaction looks like this:

- User makes a request to the MCP server (e.g. "Book a table at that Italian place")
- The server identifies that it needs more information (e.g. "Which Italian place?", "What date and time?")
- The server sends an `ElicitRequest` to the client asking for the missing information.
- The client receives the request, presents it to the user (e.g. via a terminal prompt, GUI dialog, or web interface).
- User provides the requested information, declines, or cancels.
- The client sends an `ElicitResult` back to the server with the user's response.
- With the structured data, the server can continue processing the original request.

This allows for a more interactive and user-friendly experience, especially for multi-stage workflows. Instead of requiring all information upfront, the server can ask for it as needed.

### Setting up elicitation

To enable elicitation, provide an `elicitation_handler` when creating your `MCPToolset`:

(The server below asks in the middle of the tool call; on FastMCP 4 see [how the server asks](#how-the-server-asks).)

```python {title="restaurant_server.py"}
from fastmcp import Context, FastMCP
from pydantic import BaseModel, Field

mcp = FastMCP(name='Restaurant Booking')


class BookingDetails(BaseModel):
    """Schema for restaurant booking information."""

    restaurant: str = Field(description='Choose a restaurant')
    party_size: int = Field(description='Number of people', ge=1, le=8)
    date: str = Field(description='Reservation date (DD-MM-YYYY)')


@mcp.tool()
async def book_table(ctx: Context) -> str:
    """Book a restaurant table with user input."""
    # Ask user for booking details using Pydantic schema
    result = await ctx.elicit('Please provide your booking details:', response_type=BookingDetails)

    if result.action == 'accept' and result.data:
        booking = result.data
        return f'✅ Booked table for {booking.party_size} at {booking.restaurant} on {booking.date}'
    elif result.action == 'decline':
        return 'No problem! Maybe another time.'
    else:  # cancel
        return 'Booking cancelled.'


if __name__ == '__main__':
    mcp.run(transport='stdio')
```

This server demonstrates elicitation by requesting structured booking details from the client when the `book_table` tool is called. Here's how to wire up the matching client:

```python {title="client_example.py" requires="restaurant_server.py" test="skip - answers elicitation requests with input()"}
import asyncio
from typing import Any

from fastmcp.client.elicitation import ElicitResult
from fastmcp.client.transports import StdioTransport
from mcp.types import ElicitRequestParams, ElicitRequestURLParams

from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset


async def handle_elicitation(
    message: str,
    response_type: type | None,
    params: ElicitRequestParams,
    context: object,
) -> ElicitResult[dict[str, Any]]:
    """Handle elicitation requests from MCP server."""
    print(f'\n{message}')

    if isinstance(params, ElicitRequestURLParams):
        # Show the full URL and get consent. Accepting means the user agreed to open it.
        print(params.url)
        if input('Will you open this URL? (y/n): ').lower() == 'y':
            return ElicitResult(action='accept')
        return ElicitResult(action='decline')

    # On FastMCP 3 (MCP SDK v1), this field is `params.requestedSchema`.
    if not params.requested_schema:
        response = input('Response: ')
        return ElicitResult(action='accept', content={'response': response})

    # Collect data for each field
    properties = params.requested_schema['properties']
    data: dict[str, Any] = {}

    for field, info in properties.items():
        description = info.get('description', field)

        value = input(f'{description}: ')

        # Convert to proper type based on JSON schema
        if info.get('type') == 'integer':
            data[field] = int(value)
        else:
            data[field] = value

    # Confirm
    confirm = input('\nConfirm booking? (y/n/c): ').lower()

    if confirm == 'y':
        print('Booking details:', data)
        return ElicitResult(action='accept', content=data)
    elif confirm == 'n':
        return ElicitResult(action='decline')
    else:
        return ElicitResult(action='cancel')


toolset = MCPToolset(
    StdioTransport(command='python', args=['restaurant_server.py']),
    elicitation_handler=handle_elicitation,
)

agent = Agent('{{ openai:medium }}', toolsets=[toolset])


async def main():
    """Run the agent to book a restaurant table."""
    result = await agent.run('Book me a table')
    print(f'\nResult: {result.output}')


if __name__ == '__main__':
    asyncio.run(main())
```

### Supported schema types

MCP elicitation supports string, number, boolean, and enum types with flat object structures only. These limitations ensure reliable cross-client compatibility. See [supported schema types](https://modelcontextprotocol.io/specification/2025-06-18/client/elicitation#supported-schema-types) for details.

### Security

MCP elicitation requires careful handling — servers must not request sensitive information, and clients must implement user approval controls with clear explanations. See [security considerations](https://modelcontextprotocol.io/specification/2025-06-18/client/elicitation#security-considerations) for details.
