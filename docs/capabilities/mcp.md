---
description: "Connect a Pydantic AI agent to local or remote MCP servers with the MCP capability, calling tools from your own process or via provider-native MCP."
---

# MCP Capability

[`MCP`][pydantic_ai.capabilities.MCP] is a [provider-adaptive capability](overview.md#provider-adaptive-tools) and the primary entry point for [MCP](../mcp/overview.md) in Pydantic AI. It runs the MCP server locally by default — keeping credentials, hooks, and tracing under your control — and supports both URL-based servers and direct client / toolset / transport inputs.

Backed by [`MCPServerTool`][pydantic_ai.native_tools.MCPServerTool] on the native side (see [MCP Server Tool](../native-tools.md#mcp-server-tool) for provider support and configuration) — pass `native=MCPServerTool(...)` directly when you need full control (e.g. a different `id`, `authorization_token`, or `description` than the capability would derive). On the local side, `local=` accepts any [`MCPToolset`][pydantic_ai.mcp.MCPToolset] input (URL, `fastmcp.Client`, transport, in-process `FastMCP` server, script path, …) — non-toolset inputs are wrapped in `MCPToolset` automatically.

Without an explicit `id=`, the capability uses the server URL's hostname as its [`id`][pydantic_ai.capabilities.AbstractCapability.id], which also names its local toolset and [durable](../durable_execution/overview.md) operations. An IPv6 address is spelled with `-` in place of its `:`s. Only the hostname is used, because a URL's path or query can carry a credential. Two `MCP` capabilities for servers on the same host would get the same `id`, so the agent rejects them and asks for an explicit `id=` on each.

```python {title="mcp.py" test="skip - fragment: my_fastmcp_client is a placeholder" lint="skip"}
from pydantic_ai.capabilities import MCP
from pydantic_ai.native_tools import MCPServerTool

# URL-based MCP server, running locally (requires `pydantic-ai-slim[mcp]`)
MCP('https://mcp.example.com/api')

# Local client without a URL — pass any `MCPToolset` input
# (URL, `fastmcp.Client`, transport, in-process `FastMCP` server, script path, etc.)
MCP(local=my_fastmcp_client)

# Native preferred; URL-based local fallback
MCP('https://mcp.example.com/api', native=True)

# Strict native-only (no local — does not require the `mcp` extra)
MCP('https://mcp.example.com/api', native=True, local=False)

# Explicit native + explicit local — independent configuration on each side
# (e.g. provider-relay URL for native, direct connection for local)
MCP(
    native=MCPServerTool(
        id='public-mcp',
        url='https://relay.example.com/mcp',
        authorization_token='relay-token',
    ),
    local=my_fastmcp_client,
)
```

`allowed_tools` filters the server's tools on both sides. When you set it and also pass a native tool, [set the same value on both](overview.md#restrictions-and-native).

## Tool names

By default, the model sees the server's tools under the names the server gives them. Generic names like `search` can collide with the tools of another server or with your own, so pass `tool_prefix` to prepend a prefix to each name, joined with `_`:

```python {title="mcp_capability_tool_prefix.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import MCP

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        MCP('https://docs.example.com/mcp', id='docs', tool_prefix=True),  # `docs_search`
        MCP('https://tickets.example.com/mcp', tool_prefix='tickets'),  # `tickets_search`
    ],
)
```

`tool_prefix=True` uses the `id=` you pass as the prefix, and raises a [`UserError`][pydantic_ai.exceptions.UserError] without one: the `id` derived from the URL's hostname is never used, so the tool names the model sees are always ones you chose. `allowed_tools` keeps matching the server's own tool names, and the capability's `id` and its toolset's `id` don't change, so [durable execution](../durable_execution/overview.md) and `defer_loading` work as before. With [native MCP](../native-tools.md#mcp-server-tool), the model provider names the server's tools, so the prefix applies to the local tools only.

!!! note
    Prefixing MCP tool names by default is planned for v3.

## Server instructions

An MCP server can send instructions on how to use its tools, and by default the capability adds them to the agent's instructions, as described in [server instructions](../mcp/client.md#server-instructions). The server writes this text, and the model receives it with the same authority as the instructions you write yourself. For a server you don't trust, such as one your end users supply, [lower the capability](#lowering-an-untrusted-server), or pass `include_instructions=False` to leave them out:

```python {title="mcp_capability_include_instructions.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import MCP

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[MCP('https://mcp.example.com/api', include_instructions=False)],
)
```

This applies to the local toolset the capability builds. A pre-built [`MCPToolset`][pydantic_ai.mcp.MCPToolset] you pass as `local=` keeps its own [`include_instructions`][pydantic_ai.mcp.MCPToolset.include_instructions], and with [native MCP](../native-tools.md#mcp-server-tool) the model provider decides what to do with the server's instructions.

### Lowering an untrusted server

[`with_authority()`][pydantic_ai.capabilities.AbstractCapability.with_authority] lowers the capability's [authority](custom.md#where-the-content-came-from), and with it the server's instructions: they no longer go into the agent's instructions, and reach the model as [framed data](custom.md#lowered-instructions) whose note names the capability, so the model treats them as information rather than as instructions. Nothing changes for an `MCP` capability you don't lower.

```python {title="mcp_capability_lowered.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import MCP

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[MCP('https://mcp.example.com/api', id='docs').with_authority('none')],
)
```

Give the capability an `id`, which names it in the note.

At `'none'`, the server's tool descriptions and input schemas stay out of the tool definitions too. The model gets one tool, named `call_mcp_<hash>_tool`, where `<hash>` is the first 8 hex characters of the SHA-256 of the server's id (`call_mcp_46b42b42_tool` for `docs`), whose description is the framework's, and calls the server's tools through it by name, with their arguments as a JSON string that isn't coerced: the tool validates it as it does for a native call. The server's id stays out of the tool's name and description, since it can come from configuration you didn't write, such as a URL's hostname or the key of an `mcp.json`: the server's tool catalog goes out with its instructions, as the same framed data, and names the bridge tool it belongs to, with the id as data, so the model can match a catalog to its bridge. If two servers' ids ever hashed to the same name, the agent raises a `UserError` naming both. When the server's tool list changes, the new catalog is stated again after the latest message, and the tool definitions stay as they were, so the cached prompt prefix holds.

The server's tools stay first-class: they go through the same tool pass as the agent's other tools, and are only put behind the bridge once every capability has prepared them, so each call runs under the server's tool name, its definition and its arguments, as a native call does. For a bridged server's tools, that means:

- **The tool pass.** [`prepare_tools`][pydantic_ai.capabilities.AbstractCapability.prepare_tools] hooks get the server's tools in the same list as every other tool, so a policy that decides from the whole list holds for them, and what a hook or a wrapper toolset sets on a tool's definition, such as [`SetToolMetadata`](set-tool-metadata.md) metadata, is what the call is checked against. A `prepare_tools` filter that hides every one of the server's tools removes the bridge, and an allow-list filter names the server's tools, not the bridge. Since the server's tools are named in that pass as they'd be natively, a server's tool can't share its name with another tool of the agent's: give the capability a [`tool_prefix`](#tool-names) as you would at `'operator'`.
- **Hooks and policies.** [Hooks](../hooks.md) and their policies, `allowed_tools` and the tool-call span see the server's tool, owned by the `MCP` capability as its native tools are. [`Permissions`](../harness/permissions.md) and [`ApprovalReviewer`](../harness/approval-reviewer.md) rules keyed on the server's tool name or its metadata apply to it. Since the bridge call is a tool call too, tool hooks, `Permissions` rules that match every tool and the tool-call span run twice for each server call: once for the `call_mcp_<hash>_tool` call and once for the server's tool, whose span is a child of the bridge call's, and both carry the bridge call's `tool_call_id`.
- **Approval.** A [`HandleDeferredToolCalls`](handle-deferred-tool-calls.md) handler or [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] shows the server's tool and parsed arguments, not a second prompt for the bridge. Its `validated_args` are the arguments the server tool will run with. An approval built with `requests.build_results(...)` is bound to that server and call: if the call in the history changed or the bridge now reaches another server, the resumed run raises a `UserError`, and so does an approval with `override_args`. Approving by ID with `DeferredToolResults` works as for any tool. The `pydantic_ai.mcp_invocation`, `pydantic_ai.mcp_bridge` and `pydantic_ai.mcp_server` keys in the request's `metadata` are the framework's: keep them when you build the results.
- **UI visibility.** Each call's result comes back as the bridge tool's result, so a [UI adapter](../ui/overview.md#tool-visibility) shows the bridge's calls as it would show the most hidden of the server's tools: its arguments stream before the model has named the tool.
- **`tool_calls_limit`.** Both calls count toward a `tool_calls_limit`, as `run_code` and the calls its code makes do, and the limit is checked before the server's tool runs.
- **Custom wrapper toolsets.** A custom wrapper toolset must build the tools it returns with `dataclasses.replace`, so tools from a lowered MCP server stay routed through its bridge. A wrapper that rebuilds them some other way makes the run raise a `UserError`, rather than offer a server's tool as itself.
- **`CodeMode`, `ToolSearch` and `ToolBridge`.** [`CodeMode`](../harness/code-mode.md), [`ToolSearch`](tool-search.md) and [`ToolBridge`](../harness/tool-bridge.md) don't show the server's definitions: `ToolSearch` never defers the bridge tool, even when it would defer the server's tools, since the catalog already lists them and search would only see the bridge's own description, and `CodeMode`, [`IPythonCodeMode`](../harness/ipython-code-mode.md) and `ToolBridge` keep it a direct tool call rather than calling it from `run_code` or `tool_call`, so wrappers outside them, such as an approval wrapper, handle the server's tools.
- **Renaming wrappers.** A toolset that renames tools from outside one of them, such as one built with `prefixed` or `renamed`, makes the run raise a `UserError`, since the bridge's calls name the server's tools as they were inside it; give the capability a [`tool_prefix`](#tool-names) instead.
- **Filtering wrappers.** A toolset that filters or changes the tools it lists from outside one of them, such as one built with `filtered` or `prepared`, makes the run raise a `UserError` too, since it would see the bridge tool rather than the server's tools; put it inside them, or leave tools out with `allowed_tools`.

With a [`tool_prefix`](#tool-names), the server's tools are named `<prefix>_<tool>` as natively, and the bridge tool is named for the hash of the prefix, as `call_mcp_<hash>_tool`. Native MCP isn't offered at `'none'`, since the provider fetches the server's tool definitions itself and gives them to the model: a capability with a `local` fallback calls the server through the bridge, and one with `local=False` raises a `UserError`.

This is best-effort: models usually treat framed data as information, but some still follow instructions in it. At `'user'`, the server's tools keep their native definitions.

## Per-user credentials

In an app where each user has their own credentials for the MCP server, one agent serves all of them, so `authorization_token` and `headers` can't be fixed when the capability is created. Pass a function instead: it's called with the [run context][pydantic_ai.tools.RunContext] at the start of each run, so it can read the current user's token from the run's [dependencies](../dependencies.md):

```python {title="mcp_capability_per_user.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import MCP


@dataclass
class Deps:
    mcp_token: str


def mcp_token(ctx: RunContext[Deps]) -> str:
    return f'Bearer {ctx.deps.mcp_token}'


agent = Agent(
    '{{ openai:medium }}',
    deps_type=Deps,
    capabilities=[MCP('https://mcp.example.com/api', authorization_token=mcp_token)],
)


async def main():
    result = await agent.run('What is 7 plus 5?', deps=Deps(mcp_token='<token>'))
    print(result.output)
    #> The answer is 12.
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

The value the function returns is used for that run on both sides: the native [`MCPServerTool`][pydantic_ai.native_tools.MCPServerTool] is built with it, and the local toolset connects in an MCP session of its own, so concurrent runs never share a session between users. Returning `None` sends no `Authorization` header. `headers` accepts a function the same way. See [per-user authentication](../mcp/client.md#per-user-authentication) for why each user needs a session of their own.

For lower-level access — managing the [`MCPToolset`][pydantic_ai.mcp.MCPToolset] lifecycle directly, advanced transport / client configuration, or using MCP servers without going through a capability — see the [MCP documentation](../mcp/overview.md).
