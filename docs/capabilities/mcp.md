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

Below `'operator'`, at `'user'` or `'none'`, the server's tool descriptions and input schemas stay out of the tool definitions too: the server wrote them, so their [`description_authority`][pydantic_ai.tools.ToolDefinition.description_authority] is the capability's. The model gets one tool, named `call_mcp_<hash>_tool`, where `<hash>` is the first 8 hex characters of the SHA-256 of the capability's id (`call_mcp_46b42b42_tool` for `docs`), whose description is the framework's, and calls the server's tools through it by name, with their arguments as a JSON string that isn't coerced: the tool validates it as it does for a native call. The server's id stays out of the tool's name and description, since it can come from configuration you didn't write, such as a URL's hostname or the key of an `mcp.json`: the server's tool catalog goes out with its instructions, as the same framed data, and names the tool it belongs to, with the id as data, so the model can match a catalog to its tool. If two servers' ids ever hashed to the same name, the agent raises a `UserError` naming both. When the server's tool list changes, the new catalog is stated again after the latest message, and the tool definitions stay as they were, so the cached prompt prefix holds.

The server's tools stay first-class: they go through the same tool pass as the agent's other tools, and are only put behind the gate tool once every capability has prepared them, so each call runs under the server's tool name, its definition and its arguments, as a native call does. For the server's tools behind the gate tool, that means:

- **The tool pass.** [`prepare_tools`][pydantic_ai.capabilities.AbstractCapability.prepare_tools] hooks get the server's tools in the same list as every other tool, so a policy that decides from the whole list holds for them, and what a hook or a wrapper toolset sets on a tool's definition, such as [`SetToolMetadata`](set-tool-metadata.md) metadata, is what the call is checked against. A `prepare_tools` filter that hides every one of the server's tools removes the gate tool, and an allow-list filter names the server's tools, not the gate tool. Since the server's tools are named in that pass as they'd be natively, a server's tool can't share its name with another tool of the agent's: give the capability a [`tool_prefix`](#tool-names) as you would at `'operator'`.
- **Hooks and policies.** [Hooks](../hooks.md) and their policies, `allowed_tools` and the tool-call span see the server's tool, owned by the `MCP` capability as its native tools are. [`Permissions`](../harness/permissions.md) and [`ApprovalReviewer`](../harness/approval-reviewer.md) rules keyed on the server's tool name or its metadata apply to it. Since the gate tool's call is a tool call too, tool hooks, `Permissions` rules that match every tool and the tool-call span run for each server call twice: for the `call_mcp_<hash>_tool` call and for the server's tool, whose span is a child of the gate tool call's. Both carry the gate tool call's `tool_call_id`.
- **Approval.** A [`HandleDeferredToolCalls`](handle-deferred-tool-calls.md) handler or [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] shows the server's tool and parsed arguments, not a second prompt for the gate tool. Its `validated_args` are the arguments the server tool will run with. An approval built with `requests.build_results(...)` is bound to that server and call: if the call in the history changed or the gate tool now reaches another server, the resumed run raises a `UserError`, and so does an approval with `override_args`. Approving by ID with `DeferredToolResults` works as for any tool. The `pydantic_ai.gated_invocation`, `pydantic_ai.gate_tool` and `pydantic_ai.gate_namespace` keys in the request's `metadata` are the framework's: keep them when you build the results.
- **UI visibility.** Each call's result comes back as the gate tool's result, so a [UI adapter](../ui/overview.md#tool-visibility) shows the gate tool's calls as it would show the most hidden of the server's tools: its arguments stream before the model has named the tool. When some of those tools have a `ui_visibility` and others don't, the gate tool's calls are `'private'`, since the others get the adapter's default, which may be stricter.
- **`tool_calls_limit`.** Both calls count toward a `tool_calls_limit`, as `run_code` and the calls its code makes do, and the limit is checked before the server's tool runs.
- **Wrapper toolsets.** The gate tool is added after every wrapper toolset, so a wrapper that filters, renames or requires approval for tools, inside or outside `ToolSearch`, `CodeMode` or `ToolBridge`, applies to the server's tools as it does natively. A custom wrapper toolset must build the definitions it returns with `dataclasses.replace`, so they keep their `description_authority` and stay behind the gate tool.
- **`CodeMode`, `ToolBridge` and `ToolSearch`.** [`CodeMode`](../harness/code-mode.md) and [`ToolBridge`](../harness/tool-bridge.md) leave the server's tools out, so the model calls them through the gate tool rather than from `run_code`, and [`ToolSearch`](tool-search.md) doesn't defer them, even when they're marked `defer_loading` or its `tools` selects them, since the catalog lists them anyway: the gate tool is offered from the first request, unless an on-demand capability holds it back until it's loaded.

With a [`tool_prefix`](#tool-names), the server's tools are named `<prefix>_<tool>` as natively, and the gate tool is still named for the hash of the capability's id. A capability without an `id` (`MCP(local=..., tool_prefix='wiki')`) names its gate tool for the hash of the prefix instead, and its catalog names the server by it, so the gate tool keeps its name from run to run. Native MCP isn't offered below `'operator'`, since the provider fetches the server's tool definitions itself and gives them to the model: a capability with a `local` fallback calls the server through the gate tool, and one with `local=False` raises a `UserError`. The native tool's `allowed_tools`, on an instance you pass or on the one a `native` function returns for the step, still limits the tools the gate tool lists and calls.

When the server asks for a completion through [MCP sampling](../mcp/client.md#mcp-sampling), the system prompt it sends is its own text too: the sampling model gets it as framed data at the capability's authority, as the server's instructions are, not as a system message. The messages of the request go out as the server wrote them, as they do at `'operator'`. A sampling request with a system prompt served outside any agent run, such as on a connection opened before the run with FastMCP 3 (see [How the server asks](../mcp/client.md#how-the-server-asks)), has no capability to take the authority of, so it's refused: the server's sampling call fails with an error saying so. The same goes for one served in a durable execution engine's tool activity, such as a Temporal activity, where the run's toolsets aren't attached, so the capability isn't found either. So does one served in a run whose toolsets don't include the `MCPToolset`, such as another agent's run whose tool calls it directly, and one on a kept-alive stdio connection that the fallback couldn't attribute to the run that sent it, because code outside any run had a request in flight, or several callers did at once — unless the run the fallback picked is already held at the lowest authority any capability on the toolset has, in which case it's served held there, whoever sent it. Once a capability below `'operator'` has connected to an `MCPToolset`, including one it shares with an `'operator'` capability, that toolset refuses every sampling request with a system prompt that it cannot attribute to the run that sent it: served outside a run, in such an activity, in a run that doesn't connect it, or on such a connection picked from a run held above that lowest authority. One attributed to its own run is served as before, even in a run connecting only at `'operator'`, and one without a system prompt is served either way, since its messages go out as the server wrote them. So call the server's tools from the agent run that connects to it, without durable execution or under DBOS or Prefect, and don't open its connection outside one, or keep the capability at `'operator'` if you trust the server.

To keep a server's tools native, with its definitions in your voice, don't lower the capability: that trusts the server's tool descriptions and input schemas as your own text.

This is best-effort: models usually treat framed data as information, but some still follow instructions in it.

## Server skills

A server can publish [skills](https://modelcontextprotocol.io/extensions/skills/overview) next to its tools: instructions for a kind of task, in a `SKILL.md` file with other files beside it. Pass `include_skills=True` to offer them to the model:

```python {title="mcp_capability_include_skills.py" test="skip - the docs tests replace the MCP toolset with a fake one, which has no Skills extension"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import MCP

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[MCP(url='http://localhost:8000/mcp', id='docs', include_skills=True)],
)
```

Each skill becomes a [deferred capability](on-demand.md) with the id `<capability id>/<skill path>`, such as `docs/pdf-processing` for `skill://pdf-processing/SKILL.md`, or `docs/acme/billing/refunds` for `skill://acme/billing/refunds/SKILL.md`. A `:` in the path is written `%3A`, since an id can't contain one. The model sees each skill's id and description in the `load_capability` catalog, and loading one adds its `SKILL.md` to the instructions. Both name the server the skill came from by the capability's id, such as "From the MCP server `docs`", so the model can tell a server's skills from your own instructions, as the [Skills extension requires](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/seps/2640-skills-extension.md#security-implications). The model reads the skill's other files, such as `references/FORMS.md`, with a `read_mcp_skill_file` tool, and only after it loaded the skill. Files are fetched only when the model asks for them. Like any loaded capability, a skill stays loaded for the rest of the conversation, and a run that continues the message history shows its `SKILL.md` again.

The skills are listed at the start of each run. Pydantic AI checks each file before showing it:

- A file is read only if the run's listing of the skill names it, and only when its size and SHA-256 digest match that listing. If the skill changed on the server since, the file isn't shown.
- The frontmatter of `SKILL.md` must match the one the server listed.
- A skill whose files the server lists as `"dynamic"` can't be checked this way, so it isn't offered unless you turn on [dynamic skills](#dynamic-skills).

These checks confirm a file is the one the server listed, not that following it is safe. A skill's `allowed-tools` field is ignored. The skills' instructions carry the capability's authority, so for a server you don't trust, [lower the capability](#lowering-an-untrusted-server): below `'operator'`, the catalog entries and each `SKILL.md` go out as framed data rather than in the system prompt, and `read_mcp_skill_file` is offered through the gate tool, like the server's tools.

!!! warning
    A skill can tell the model to run scripts or commands. If the agent has tools that run code or shell commands or write files, put them behind [tool approval](../deferred-tools.md#human-in-the-loop-tool-approval) or in a sandbox when `include_skills=True` is on.

`include_skills` needs:

- An `id`, which names the skills.
- The local toolset the capability builds, from `url=` or from a client, transport or server passed as `local=`. A toolset you build yourself, or native MCP alone, raises a `UserError`, since that toolset's client has to declare the Skills extension.
- A capability that isn't deferred, since a deferred capability can't hold others: leave `defer_loading` off.
- FastMCP 4.1.2 or later, a server on MCP protocol revision `2026-07-28` or later, and PyYAML, all installed by the `mcp-skills` optional group: `pip install "pydantic-ai-slim[mcp-skills]"`.

### Dynamic skills

A server that generates a skill's files when they're read lists the skill with `"resources": "dynamic"` instead of its files, sizes and digests. Pydantic AI leaves these skills out unless you ask for them. `include_skills` takes a dict of [`MCPSkillsOptions`][pydantic_ai.capabilities.MCPSkillsOptions] for this, where `True` means every option at its default:

```python {title="mcp_capability_dynamic_skills.py" test="skip - the docs tests replace the MCP toolset with a fake one, which has no Skills extension"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import MCP

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[MCP(url='http://localhost:8000/mcp', id='docs', include_skills={'allow_dynamic': True})],
)
```

A dynamic skill is offered and loaded like any other, with one difference: its files can't be checked. The model reads files by path from the skill's folder, and the file it gets is whatever the server sends at that moment. For a dynamic skill, `read_mcp_skill_file` normalizes `path`, then refuses it if, as normalized or after up to 4 rounds of percent-decoding, it contains a backslash or a `.`, `..` or empty segment. A path that is still percent-encoded after 4 rounds is refused too. Only the frontmatter of `SKILL.md` is still compared with the listing. Turn this on only for a server you trust to send the files you expect.

Give each server with skills a [`tool_prefix`](#tool-names) when an agent uses more than one, so their `read_mcp_skill_file` tools get different names. Server skills don't run under [durable execution](../durable_execution/overview.md) yet: an agent with them raises a `UserError` there.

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
