# ACP (Agent Client Protocol)

> [!WARNING]
> **Experimental.** This capability lives under `pydantic_ai_harness.experimental` and may
> change or be removed in any release without a deprecation period. Import it from the
> experimental path (there is no top-level export):
>
> ```python
> from pydantic_ai_harness.experimental.acp import run_acp_stdio_sync
> ```
>
> Importing any experimental capability emits a `HarnessExperimentalWarning`. Silence **all**
> harness experimental warnings with a single filter (no per-capability lines needed):
>
> ```python
> import warnings
> from pydantic_ai_harness.experimental import HarnessExperimentalWarning
>
> warnings.filterwarnings('ignore', category=HarnessExperimentalWarning)
> ```

Serve any Pydantic AI `Agent` to editors and terminal UIs like [Zed](https://zed.dev/docs/ai/external-agents) over the [Agent Client Protocol](https://agentclientprotocol.com) (ACP), a stdio JSON-RPC protocol for external coding agents.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/experimental/acp/)

```mermaid
flowchart TB
    accTitle: ACP: serve an agent to Zed and other editors
    accDescr: The editor launches your script as a subprocess and sends session/new with cwd and session/prompt to run_acp_stdio, where session_config roots tools at cwd. run_acp_stdio runs the Agent and streams text and tool calls back to the editor as session/update. When a tool call requires approval, run_acp_stdio sends session/request_permission to the editor. Allowing the call resumes the run; rejecting it blocks the tool call.
    editor["Editor (Zed, TUI)<br/>launches subprocess"]:::external
    acp["run_acp_stdio()<br/>session_config roots tools at cwd"]:::capability
    agent(["Agent<br/>agent.run()"])
    blocked["tool call rejected"]:::blocked

    editor -->|"session/new (cwd),<br/>session/prompt"| acp
    acp -->|"runs turn,<br/>resumes on allow"| agent
    agent -->|"text, tool calls,<br/>pending approval"| acp
    acp -->|"session/update,<br/>session/request_permission"| editor
    acp -.-x|"reject"| blocked

    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## What the adapter handles

`run_acp_stdio` serves any Pydantic AI `Agent` over stdin/stdout with dual-stack ACP v1/v2 negotiation (`ACPRouter`, a subclass of `AgentProtocolRouter`), so you do not have to implement the ACP server side yourself. Clients requesting protocol version 2 get the ACP v2 runtime (receipt-based turns, patch-based `tool_call_update`, first-class `terminal_update` / `terminal_output_chunk` streaming, and `session/resume` replay); v1 clients keep the ACP v1 runtime on the same endpoint.

On ACP v2 connections, a shared v1 `session_config` is bridged with `client_capabilities=None` and a stub `session.client` that raises `RuntimeError` if called directly (`session_update`, `request_permission`, `read_text_file`, and so on). If that `session_config` calls `acp_filesystem` or `acp_terminal`, v2 sessions are refused with an error rather than given local files and commands. Pass `v2_session_config` alongside `session_config` when you need the native `ACPv2Session` and `ACPv2Client` on v2 connections, or pass `PydanticAIACPAgent(...)` directly to `acp.run_agent(...)` to stay v1-only if your server relies on v1 client RPCs.

| ACP needs | The adapter provides |
|---|---|
| Dual-stack protocol negotiation | Serves ACP v1 and ACP v2 on one stdio endpoint via `create_acp_router` / `ACPRouter` |
| Streamed assistant text and reasoning | Agent text/thinking deltas, chunked under the wire limit |
| Rich tool calls (`kind`, file `locations`, diffs) | A presenter that recognizes `FileSystem`/`Shell` tool calls (with git patches and live terminal streaming on v2) |
| Human-in-the-loop tool approval | Maps ACP permission requests to Pydantic AI's deferred-approval tools |
| Per-workspace sessions | A `session_config` hook to root tools at the client's working directory |
| Cancellation, multi-turn history, session close | Handled per session |

## Installation

uv:

```bash
uv add "pydantic-ai-harness[acp]"
```

pip:

```bash
pip install "pydantic-ai-harness[acp]"
```

This pulls in the [`agent-client-protocol`](https://pypi.org/project/agent-client-protocol/) SDK. Only `pydantic_ai_harness.experimental.acp` depends on it; the rest of the harness does not.

## Quick start

Write a script that builds your agent and serves it:

```python
# my_acp_agent.py
from pydantic_ai import Agent
from pydantic_ai_harness.experimental.acp import run_acp_stdio_sync


def build_agent() -> Agent[None, str]:
    return Agent('anthropic:claude-sonnet-5', instructions='You are a coding assistant.')


if __name__ == '__main__':
    run_acp_stdio_sync(build_agent())
```

`run_acp_stdio_sync` blocks for the lifetime of the connection, serving as the `main()` of an editor-launched agent. Inside an existing event loop, use the async `run_acp_stdio` instead.

## Connecting from an editor

ACP clients launch the agent as a subprocess. In Zed, register it as an [external agent](https://zed.dev/docs/ai/external-agents) in `settings.json`:

```json
{
  "agent_servers": {
    "My Pydantic AI Agent": {
      "type": "custom",
      "command": "python",
      "args": ["/absolute/path/to/my_acp_agent.py"],
      "env": { "ANTHROPIC_API_KEY": "..." }
    }
  }
}
```

Any ACP-compatible client works the same way: point it at `python my_acp_agent.py`. Refer to your editor's external-agent documentation for the exact config location.

To use a ready-made coding agent instead of writing one, [Pax](https://pydantic.dev/docs/ai/pax/) serves its own over this adapter with `pax acp`, or `uvx pydantic-ai-pax acp` without installing it. See [Serving it over ACP](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#serving-it-over-acp) in the Pax reference.

The provider environment must be available to the launched subprocess. GUI editors and SDK-based
test wrappers may not source your interactive shell startup files, and the ACP Python SDK's
`spawn_agent_process` helper starts from a trimmed default environment unless you pass `env`
explicitly. If a real-model agent exits before initialize or fails provider auth, first verify that
the command's process can see variables such as `ANTHROPIC_API_KEY`.

## Rooting tools at the workspace

A coding agent should read and write files in the workspace the editor opened, not wherever the subprocess started. ACP gives each session a working directory (`cwd`); a `session_config` factory turns that into per-session tools:

```python
from pydantic_ai import Agent
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.experimental.acp import ACPSession, ACPSessionConfig, run_acp_stdio_sync
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.shell import Shell

agent = Agent('anthropic:claude-sonnet-5')


def session_config(session: ACPSession) -> ACPSessionConfig[None]:
    # Run file and shell tools in the directory the client opened.
    workspace = LocalWorkspaceBackend(session.cwd)
    return ACPSessionConfig(deps=None, capabilities=[FileSystem[None](), Shell[None]()], workspace=workspace)


if __name__ == '__main__':
    run_acp_stdio_sync(agent, session_config=session_config)
```

The factory runs once per session with the client's [`ACPSession`][pydantic_ai_harness.experimental.acp.ACPSession] setup (its `cwd`, `mcp_servers`, and capabilities) and returns an [`ACPSessionConfig`][pydantic_ai_harness.experimental.acp.ACPSessionConfig] whose `deps`, `capabilities`, `toolsets`, and optional `workspace` apply to every run in that session. This is correct across multiple concurrent sessions in one process, where a single static `FileSystem` could not be.

Use `capabilities` for session behavior so hooks, instructions, ordering constraints, and capability event ownership are preserved. Keep `toolsets` for bare toolsets such as MCP servers. Session capabilities and toolsets are added to the agent's own configuration.

Without it, v2 sessions get `session_config` through the bridge. To read native ACP v2 session fields (`ACPv2Session`, with its `ACPv2Client` and v2 `mcp_servers`, including entries the bridge rejects), pass `v2_session_config` to `run_acp_stdio` / `run_acp_stdio_sync` or `create_acp_router`:

```python
from pydantic_ai import Agent
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.experimental.acp import (
    ACPSession,
    ACPSessionConfig,
    ACPv2Session,
    create_acp_router,
)
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.shell import Shell

agent = Agent('anthropic:claude-sonnet-5')


def config_for(cwd: str) -> ACPSessionConfig[None]:
    workspace = LocalWorkspaceBackend(cwd)
    return ACPSessionConfig(deps=None, capabilities=[FileSystem[None](), Shell[None]()], workspace=workspace)


def session_config(session: ACPSession) -> ACPSessionConfig[None]:
    return config_for(session.cwd)


def v2_session_config(session: ACPv2Session) -> ACPSessionConfig[None]:
    # `session.client` is the native `ACPv2Client` and `session.mcp_servers` the unbridged v2 list.
    return config_for(session.cwd)


router = create_acp_router(agent, session_config=session_config, v2_session_config=v2_session_config)
```

## Editor-native filesystem and shell (optional)

The local `FileSystem` and `Shell` above operate on the session's workspace (with `LocalWorkspaceBackend`, the agent machine's own disk and subprocesses). An editor's source of truth is different: it has unsaved buffers, the file layout it considers the workspace, and (for a remote or containerized editor) the machine where the code lives. When the client advertises support, [`acp_filesystem`][pydantic_ai_harness.experimental.acp.acp_filesystem] and [`acp_terminal`][pydantic_ai_harness.experimental.acp.acp_terminal] give the agent `read_file`/`write_file`/`run_command` tools that route through the client, so it acts where the user is:

```python
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.shell import Shell
from pydantic_ai_harness.experimental.acp import ACPSession, ACPSessionConfig, acp_filesystem, acp_terminal


def session_config(session: ACPSession) -> ACPSessionConfig[None]:
    # Use the editor's filesystem/terminal when offered; otherwise fall back to local.
    fs = acp_filesystem(session) or FileSystem[None]()
    shell = acp_terminal(session) or Shell[None]()
    workspace = LocalWorkspaceBackend(session.cwd)
    return ACPSessionConfig(deps=None, capabilities=[fs, shell], workspace=workspace)
```

Each helper returns a core `Toolset` capability wrapping the client-backed toolset. Pass it in `capabilities`, not `toolsets`. To use a bare toolset directly, construct `ACPFileSystemToolset` or `ACPTerminalToolset` instead. These wrappers add no telemetry spans; core already traces their tool calls.

Each helper returns `None` when the client did not advertise the capability (including on a native `ACPv2Session`, since ACP v2 removed client-side `fs/*` and `terminal/*` RPCs), so the `or` falls back to local and the agent works either way. Called from a v1 `session_config` on an ACP v2 connection, they refuse the session instead: pass `v2_session_config` to choose v2's tools explicitly. The tool names match the local `FileSystem`/`Shell`, so rich rendering (next section) is identical. The editor's `write_file` also has the same tool kind, so [`Permissions`](../../permissions/) and [`PlanMode`](../../plan_mode/) gate it like `FileSystem`'s. `acp_terminal` runs the command in the editor's environment and returns its captured output (see [Limitations](#cancellation-and-limitations)). If your server depends on v1 editor-native `fs/*` / `terminal/*` RPCs or calling `session.client` directly even for clients that advertise protocol version 2, serve `PydanticAIACPAgent(...)` directly with `acp.run_agent(...)` instead of the dual-stack `run_acp_stdio` router.

If a client advertises filesystem reads but not writes, `acp_filesystem` keeps editor-native reads and sends writes through the session's workspace (`ACPSessionConfig.workspace`), bounded by `session.cwd`; without one, they go to this machine at `session.cwd`. Use this only when that workspace shares the editor's disk; for a remote editor, those writes land on the agent's side.

## Tool approval

Mark a tool to require approval and ACP relays the decision to the client, which shows the user an approve/reject prompt:

```python
@agent.tool_plain(requires_approval=True)
def delete_file(path: str) -> str:
    ...
```

The lifecycle the client sees is `pending` (awaiting approval) -> `in_progress` (granted, running) -> `completed`/`failed`, so an unapproved action is never shown as already running. "Always allow"/"always reject" decisions are remembered for the session, scoped by default to the exact call (tool name plus arguments) so approving one call does not approve a different one. Pass `permission_policy` to widen or narrow that scope.

## Rich tool rendering

By default the adapter recognizes the harness `FileSystem` and `Shell` tool calls by name and annotates them with a descriptive `title` (such as the command text for shell calls, `Read <path>`, `Edit <path>`, or `Search '<pattern>'`), an ACP `kind` (`read`/`edit`/`search`/`execute`), the file `locations` they touch, and an inline diff for edits (unified `git_patch` on ACP v2), so the editor renders readable labels, click-to-file links, and diff views instead of bare tool names and opaque JSON. Tool completions include bounded text `content` alongside `raw_output` without overwriting start-time diffs. On ACP v1, when the client advertises `_meta.terminal_output`, `execute` tool calls register a display-only terminal (`terminal_info`), stream live `Shell` output (`CommandOutputEvent`) via `terminal_output`, and close with `terminal_exit`; on ACP v2, `execute` calls stream unconditionally via first-class `terminal_update` and `terminal_output_chunk` updates. Pass `tool_presenter` to add rendering for your own tools (optionally with `chain_presenters` ahead of the default), or `lambda _call: None` to disable it.

## MCP servers

An ACP client may offer MCP servers during session setup. This adapter does not connect them itself; a `session_config` is the place to turn `session.mcp_servers` into Pydantic AI toolsets. If a client sends MCP servers and no `session_config` is installed to consume them, the session request is rejected (rather than ignoring them) so the mismatch is visible. The spec expects every agent to accept stdio MCP servers, so an agent meant for arbitrary editors should install a `session_config` that connects them (for example with `pydantic_ai.mcp.MCPToolset`).

A spec-following client only sends HTTP/SSE MCP servers when the agent advertises support for those transports during `initialize` (on ACP v1, stdio servers are not capability-gated; on ACP v2, `session.mcp.stdio` is advertised automatically whenever `session_config` is set, and `sse` is v1-only). When your `session_config` connects them, say so (on `PydanticAIACPv2Agent`, `acp.experimental.v2.schema.McpCapabilities` is also accepted):

```python
PydanticAIACPAgent(
    agent,
    session_config=connect_mcp_servers,
    mcp_capabilities=schema.McpCapabilities(http=True, sse=True),
)
```

## Prompt content types

The agent advertises which prompt content it accepts. The default is **text only**, so a client is not invited to send blocks a text model cannot handle. Enable the kinds your model supports:

```python
from acp import schema

run_acp_stdio_sync(agent, prompt_capabilities=schema.PromptCapabilities(image=True, embedded_context=True))
```

## Session persistence

Pass a `session_store` to let a client reopen a past conversation (`session/load` on ACP v1; `session/resume` with optional `replay_from` on ACP v2). Each committed turn is persisted as the model's message history plus the client-visible transcript (`updates` on ACP v1, `v2_updates` on ACP v2, containing the user's messages plus everything streamed back). Reopening restores the history into the agent and replays the transcript to the client so its UI is rebuilt as the user last saw it. Once a session has committed turns on one protocol version, reopening it on the other protocol is rejected with `invalid_params` rather than serving an incomplete replay, leaving the stored session intact. Without a store, v1 `session/load` is rejected as unsupported, while v2 `session/resume` can still reattach and replay resident sessions on the same connection and rejects unknown session ids as not found.

```python
from pydantic_ai_harness.experimental.acp import InMemorySessionStore

run_acp_stdio_sync(agent, session_store=InMemorySessionStore())
```

`InMemorySessionStore` keeps sessions for the lifetime of the process. Implement the `SessionStore` protocol (`save`/`load` a `StoredSession`) over a file or database to make them survive a restart; the stored values are Pydantic models, so they serialize directly with Pydantic.

Session persistence is for *reopening a conversation*; it is orthogonal to per-run durability. To also make individual turns resumable after an interruption (or resume a long sub-agent run), add [Step Persistence](../../step_persistence/) to the agent: each ACP turn is one agent run, so the two compose without extra glue.

## Model selection

Pass `models` to advertise a stable ACP session config option named `model` (using Pydantic AI [model names](https://ai.pydantic.dev/models/)). The first is each session's default. A selection is applied as a per-run override without mutating the shared agent, and is persisted with the session when a `session_store` is set.

```python
run_acp_stdio_sync(agent, models=['anthropic:claude-sonnet-5', 'anthropic:claude-opus-4-8', 'openai:gpt-4o'])
```

A model id is any string a Pydantic AI model accepts, so models not listed in `KnownModelName` work too. Pass `models='all'` to offer every model `KnownModelName` lists (its default is then the first known model, so curate the list when you want a specific default). Without `models`, no model config option is advertised.

To advertise ids Pydantic AI's `infer_model` does not understand (for example OAuth or subscription models), pass `model_resolver` to map the selected id to a prebuilt `Model`; returning the id unchanged falls back to `infer_model`.

## Token usage

Each completed turn reports its token counts (input/output/total, plus cached tokens), summed across any approval pauses. On ACP v1 this is carried on `PromptResponse` (an UNSTABLE field that clients without support ignore); on ACP v2 `PromptResponse` returns the immediate receipt (`message_id`) and token usage is reported on the terminal `idle` `state_update`.

On ACP v1, each completed turn that made a model request also ends with a `usage_update` session notification. `used` is the context size the next request starts from (estimated with `estimate_context_tokens`: the latest response's reported context plus anything committed after it), rather than the turn-wide usage, and `size` is the context window of the model that served that request, falling back to `DEFAULT_CONTEXT_WINDOW` when it cannot be resolved. The notification is not persisted in the session transcript or replayed by `session/load`.

## Cancellation and limitations

- **Cancellation.** `session/cancel` and `session/close` cancel the in-flight turn; close waits for it to unwind before returning. A cancelled turn is kept in the session history up to where it stopped (its prompt and every completed tool call), so the next prompt knows what already ran, and a call cut short is marked interrupted. Cooperative async tools stop promptly. A synchronous tool already running in a worker thread cannot be force-stopped, so its side effects may complete after the turn reports `cancelled`; prefer async tools for cancellation-sensitive work.
- **Prompt echo.** On ACP v2, a prompt is echoed live under the receipt's `messageId` when its turn starts, so a prompt cancelled before the echo begins gets no user message. A non-text block over 48 KiB, such as a large attached file, is reported live without its content, which appears only on replay.
- **Queued prompts.** On ACP v2, prompts sent during a turn queue behind it. A session holds up to 32 unfinished prompts, 64 MiB in total, and rejects another as an invalid request until one ends. A prompt sent to an idle session can be larger.
- **Usage limits.** ACP turns have no request limit by default. Pass `usage_limits=UsageLimits(...)` to bound model requests, tokens, tool calls, or cost. Reaching a configured limit ends the turn with `max_tokens` for a token limit, or `max_turn_requests` for a request, tool-call, or cost limit. The messages exchanged before the limit are committed, so the next turn sees which tools already ran, except tool calls the limit stopped before they ran. The response for that turn reports the usage of every model response received before the limit.
- **Refusals.** A model refusal ends the turn with the `refusal` stop reason: a refused response the run returns as its output, and a `ContentFilterError`, whichever way it was raised (the agent loop for a response with no text, such as an empty or reasoning-only one, `RaiseContentFilterError`, or your own code). The run still ends with the `ContentFilterError`; only the report to the client changes. The turn is committed as a usage limit at the same point commits it, without the refused response: the tool calls that ran stay, and a prompt that got no further is not kept, so the next turn does not resend the refused content.
- **Approval detection.** Tools that require approval are recognized when they live in a `FunctionToolset` (which the harness `FileSystem`/`Shell` and `@agent.tool` both use). A tool whose approval requirement is decided dynamically per call (by raising `ApprovalRequired` from its body) starts as `in_progress`, and any side effects it ran *before* raising have already happened by the time the client is asked; use an `ApprovalRequiredToolset` (which gates before the tool body runs) for actions that must not partially execute before approval. A tool added only per run (via a capability's `for_run()`, or the callable arm of an `AgentToolset`) is not recognized up front, but the run reports exactly which calls paused for approval, and the adapter corrects their announced status to `pending` before asking the client.
- **Overwrite diffs.** `write_file` renders an overwrite as if creating a new file (no prior contents), so the diff understates what it replaced.
- **Live terminal panes.** `acp_terminal` returns a command's captured output; it does not embed a *live* terminal pane in the tool call, which would need the terminal id at call-start, before the command runs.
- **Images.** Prompt image blocks are off by default and must be enabled via `prompt_capabilities` with a model that accepts them (see [Prompt content types](#prompt-content-types)). The harness `FileSystem.read_file` is text-only, so the agent cannot open image files from the workspace itself.
- **Slash commands.** The adapter does not yet advertise any commands (`available_commands`), so no slash commands appear in the client.
- **MCP servers.** Client-offered MCP servers are passed to your `session_config` to turn into toolsets (advertise the transports with `mcp_capabilities`); the adapter does not auto-connect them. Resource metadata is not yet wired end-to-end.

## Telemetry

The adapter emits no spans of its own. It runs the agent through its normal run, so core's agent run, model request, and tool spans cover each prompt turn, and it translates the run's stream events into ACP session updates for the client. A session store failure is logged as an error through `logging` and does not fail the turn; a cancellation that lands during the save is logged as a warning and the prompt answers `cancelled`.

## API

```python {test="skip - signature listing, not a complete call"}
run_acp_stdio(            # async; serve dual-stack v1/v2 until the client disconnects
    agent,
    *,
    deps=None,
    name=None,            # advertised name; defaults to the agent's name
    version='0.1.0',
    session_config=None,  # per-session deps/capabilities/toolsets/workspace (shared across v1 and v2)
    v2_session_config=None, # dual-stack entry points only: native ACPv2Session override for v2 (requires session_config)
    permission_policy=None,   # scope of remembered "always" approval decisions
    prompt_capabilities=None, # defaults to text-only
    mcp_capabilities=None,    # MCP transports to advertise; needs a session_config to connect them
    tool_presenter=None,      # defaults to the FileSystem/Shell presenter
    session_store=None,       # enables session/load (v1) and durable session/resume replay (v2)
    models=None,              # models offered as the `model` config option ('all' for every `KnownModelName`)
    model_resolver=None,      # maps an advertised model id to the Model used for the run
    usage_limits=None,        # no request limit by default; pass UsageLimits(...) to set ceilings
)

run_acp_stdio_sync(...)   # synchronous wrapper, same arguments

create_acp_router(        # dual-stack v1/v2 ACPRouter (also accepts v1_agent_cls / v2_agent_cls)
    agent, *, ..., v1_agent_cls=None, v2_agent_cls=None
)
PydanticAIACPAgent(agent, *, ...)    # ACP v1 agent object (no v2_session_config), to embed in a custom server
PydanticAIACPv2Agent(agent, *, ...)  # ACP v2 agent object (session_config receives ACPv2Session; no v2_session_config)
```

## Further reading

- [Agent Client Protocol](https://agentclientprotocol.com): protocol specification
- [Zed external agents](https://zed.dev/docs/ai/external-agents): editor-side configuration
- [Human-in-the-loop tool approval](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/#human-in-the-loop-tool-approval) (Pydantic AI)
- [Pydantic AI capabilities](https://ai.pydantic.dev/capabilities/)
