---
description: "Bundle tools, instructions, model settings and hooks into reusable Pydantic AI capabilities, and browse the built-in capabilities you can add to any agent."
---

# Capabilities

A capability is a reusable, composable unit of agent behavior. Instead of threading multiple arguments through your `Agent` constructor — [instructions](../agent.md#instructions) here, [model settings](../agent.md#model-run-settings) there, a [toolset](../toolsets.md) somewhere else, a [history processor](../message-history.md#processing-message-history) on yet another parameter — you can bundle related behavior into a single capability and pass it via the [`capabilities`][pydantic_ai.agent.Agent.__init__] parameter.

Capabilities can provide any combination of:

* **Tools** — via [toolsets](../toolsets.md) or [native tools](../native-tools.md)
* **Lifecycle hooks** — intercept and modify model requests, tool calls, and the overall run
* **Instructions** — static or dynamic [instruction](../agent.md#instructions) additions
* **Model settings** — static or per-step [model settings](../agent.md#model-run-settings)
* **Models** — static or adaptive model selection and application-specific model ID resolution

This makes them the primary extension point for Pydantic AI. Whether you're building a memory system, a guardrail, a cost tracker, or an approval workflow, a capability is the right abstraction.

Capabilities can be always-on or [loaded by the model on demand](on-demand.md): an on-demand (deferred) capability keeps its instructions and tools hidden until the model loads it, so use one to [gate a workflow's or skill's tools](on-demand.md#hide-tools-until-loaded) as a bundle, and [tool search](../tools-advanced.md#tool-search) to let the model find individual tools in a large catalog. The [capability index below](#available-capabilities) covers Pydantic AI and [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/). [Third-party packages](third-party.md) provide many more capabilities, and you can define your own [declaratively](#bundling-behavior-with-capability) or by [subclassing](custom.md). To run agents durably across failures, restarts, and long waits, see [Durable Execution](../durable_execution/overview.md).

## Available capabilities

Capabilities come from two packages, and they compose with each other and with capabilities you define. Core (`pydantic-ai`) ships the capabilities that require model or framework support: provider-native tools, provider APIs, and deep loop integration. **[Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/)**, the official capability SDK and harness for Pydantic AI, ships everything else, from single capabilities to [complete agents](https://pydantic.dev/docs/ai/harness/coder/). The **Package** column says which; every entry links to its documentation.

### Harnesses

Complete agent stacks as regular combined capabilities: one import gives you a working agent, and you can take either apart into the blocks below.

| Harness | Package | What it provides |
|---|---|---|
| [Coder](https://pydantic.dev/docs/ai/harness/coder/) | Harness | A complete coding-agent stack: files, shell, repo context, planning, a read-only explorer sub-agent, and context controls |
| [Researcher](https://pydantic.dev/docs/ai/harness/researcher/) | Harness | A complete web-research stack: search, page fetching, a delegated sub-researcher, and bounded tool output |

### Workspaces

<span id="execution-environments"></span>

Where the agent runs commands and keeps files: this machine, a container, or a sandbox. [Compare them](../workspace.md#supported-workspaces).

| Capability | Package | What it does |
|---|---|---|
| [Local Workspace](../workspace.md) | Core | Commands and files in a directory on this machine; no isolation. Adds no tools: pair it with the [Files & shell](#files-shell) tools or your own |
| [Docker Container](../harness/docker-container.md) | Harness | Commands and files in a local [Docker](https://www.docker.com/) or Podman container |
| [Smol Sandbox](https://pydantic.dev/docs/ai/harness/smol-sandbox/) | Harness | Commands and files in a [smolvm](https://github.com/smol-machines/smolvm) microVM on your own machine; no cloud account |
| [BoxLite Sandbox](https://pydantic.dev/docs/ai/harness/boxlite-sandbox/) | Harness | Commands and files in a [BoxLite](https://github.com/boxlite-ai/boxlite) micro-VM on your own machine, with an optional egress allow-list; no cloud account |
| [OpenSandbox](https://pydantic.dev/docs/ai/harness/opensandbox-sandbox/) | Harness | Commands and files in a sandbox on your own [OpenSandbox](https://open-sandbox.ai) server, on Docker or Kubernetes |
| [Kubernetes Sandbox](https://pydantic.dev/docs/ai/harness/kubernetes-sandbox/) | Harness | Commands and files in a sandbox pod from a Kubernetes [agent-sandbox](https://agent-sandbox.sigs.k8s.io) warm pool |
| [Modal Sandbox](https://pydantic.dev/docs/ai/harness/modal-sandbox/) | Harness | Commands and files in an isolated [Modal](https://modal.com) cloud sandbox |
| [E2B Sandbox](https://pydantic.dev/docs/ai/harness/e2b-sandbox/) | Harness | Commands and files in an isolated [E2B](https://e2b.dev) cloud sandbox |
| [Daytona Sandbox](https://pydantic.dev/docs/ai/harness/daytona-sandbox/) | Harness | Commands and files in an isolated [Daytona](https://www.daytona.io) cloud sandbox |
| [Render Sandboxes](https://pydantic.dev/docs/ai/harness/render-sandboxes/) | Harness | Commands and files in an isolated [Render](https://render.com/docs/sandboxes) sandbox |
| [Agent37 Sandbox](../harness/agent37-sandbox.md) | Harness | Commands and files in a persistent [Agent37](https://www.agent37.com/docs/) instance |
| [Sprites Sandbox](https://pydantic.dev/docs/ai/harness/sprites-sandbox/) | Harness | Commands and files in a persistent [Fly.io Sprite](https://sprites.dev) |
| [boxd Sandbox](https://pydantic.dev/docs/ai/harness/boxd-sandbox/) | Harness | Commands and files in an isolated [boxd](https://boxd.sh) cloud machine |
| [Bedrock AgentCore Sandbox](https://pydantic.dev/docs/ai/harness/bedrock-agentcore-sandbox/) | Harness | Commands and files in an [Amazon Bedrock AgentCore](https://aws.amazon.com/bedrock/agentcore/) Code Interpreter session in your AWS account |
| [Azure Container Apps Sandbox](https://pydantic.dev/docs/ai/harness/azure-container-apps-sandbox/) | Harness | Commands and files in an [Azure Container Apps](https://learn.microsoft.com/azure/container-apps/sandboxes-overview) sandbox in your Azure subscription |
| [SSH Workspace](https://pydantic.dev/docs/ai/harness/ssh-workspace/) | Harness | Commands and files on a remote host over your `ssh` client, as your SSH user; not sandboxed there |
| [Bubblewrapped Workspace](https://pydantic.dev/docs/ai/harness/bubblewrap-sandbox/) | Harness | Wraps another workspace capability so its commands run in a Linux [bubblewrap](https://github.com/containers/bubblewrap) wrapper on that workspace's host (best-effort convenience, not a security boundary) |

### Files & shell {#files-shell}

The tools the model uses in the run's workspace, whichever one it is.

| Capability | Package | What it does |
|---|---|---|
| [FileSystem](https://pydantic.dev/docs/ai/harness/filesystem/) | Harness | Read, write, edit, search files under a root; path-traversal and symlink safe, secrets read-only |
| [Smart Search](https://pydantic.dev/docs/ai/harness/smart-search/) | Harness | Code search by behavior in the run's workspace: plain-English queries, ranked excerpts, judged by any model (a decision model over System One, or TypeSafe's Jev, recommended) |
| [Shell](https://pydantic.dev/docs/ai/harness/shell/) | Harness | Command execution with allowlists, denylists, timeouts, and credential-stripping |

### Tools & native abilities {#tools-native-abilities}

Abilities the provider executes natively, and connections to any MCP server.

| Capability | Package | What it does |
|---|---|---|
| [MCP](mcp.md) | Core | Connect any MCP server's tools; local by default, provider-native connectors opt-in |
| [Image Generation](image-generation.md) | Core | Generate and edit images; provider-native where supported, direct image-model fallback elsewhere |
| [File Understanding](file-understanding.md) | Core | Describe images, documents, audio and video the model cannot read, with a model that can |
| [Native Tool](../native-tools.md) | Core | Register any provider-native tool with the agent |

### Integrations {#integrations}

Tools from third-party services, most through the service's own hosted MCP server. The [Integrations](../harness/integrations.md) page groups them by what they connect to.

| Capability | Package | What it does |
|---|---|---|
| [GitHub](https://pydantic.dev/docs/ai/harness/github/) | Harness | Read and change repositories, issues, and pull requests through GitHub's hosted MCP server |
| [Linear](https://pydantic.dev/docs/ai/harness/linear/) | Harness | Read and update issues, projects, and comments through Linear's hosted MCP server |
| [Macroscope](https://pydantic.dev/docs/ai/harness/macroscope/) | Harness | Run a local [Macroscope](https://docs.macroscope.com/cli) code review and hand the findings to the agent |
| [LocalStack](https://pydantic.dev/docs/ai/harness/localstack/) | Harness | An emulated AWS environment with AWS CLI tools |
| [Google Workspace](https://pydantic.dev/docs/ai/harness/google-workspace/) | Harness | Use Gmail, Calendar, Drive, Docs, Sheets, Slides, Chat, and People through Google's hosted MCP servers |
| [Notion](https://pydantic.dev/docs/ai/harness/notion/) | Harness | Search and edit pages in a Notion workspace through Notion's hosted MCP server |
| [Slack](https://pydantic.dev/docs/ai/harness/slack/) | Harness | Read and send messages, browse channels, and edit canvases through Slack's hosted MCP server |
| [Day AI](https://pydantic.dev/docs/ai/harness/day-ai/) | Harness | Search and update CRM records and read meeting context through [Day AI](https://day.ai)'s hosted MCP server |
| [Grain](https://pydantic.dev/docs/ai/harness/grain/) | Harness | Search and read meetings, transcripts, and notes, and create clips and tag meetings, through [Grain](https://grain.com)'s hosted MCP server |
| [Pylon](https://pydantic.dev/docs/ai/harness/pylon/) | Harness | Work with support issues, accounts, and contacts through [Pylon](https://www.usepylon.com)'s hosted MCP server |
| [StackOne](https://pydantic.dev/docs/ai/harness/stackone/) | Harness | Act on linked SaaS accounts (HRIS, ATS, CRM, …) via [StackOne](https://www.stackone.com) |
| [PostHog](https://pydantic.dev/docs/ai/harness/posthog/) | Harness | Query product analytics and manage feature flags, experiments, and dashboards through PostHog's hosted MCP server |
| [Logfire MCP](https://pydantic.dev/docs/ai/harness/logfire-mcp/) | Harness | Query traces and telemetry and manage projects through the hosted [Logfire](https://pydantic.dev/logfire) MCP server |
| [Ordinal](https://pydantic.dev/docs/ai/harness/ordinal/) | Harness | Draft, schedule, and analyze social posts through [Ordinal](https://www.tryordinal.com)'s hosted MCP server |

### Web & research {#web-research}

Finding and reading things on the open web.

| Capability | Package | What it does |
|---|---|---|
| [Web Search](web-search.md) | Core | Provider-native search where available, local DuckDuckGo fallback everywhere |
| [Web Fetch](web-fetch.md) | Core | Fetch and read URLs, native or local |
| [X Search](x-search.md) | Core | Search X; native on xAI, subagent fallback elsewhere |
| [Citations](../citations.md) | Core | Ask providers to cite the documents and pages behind the answer |
| [Exa Search](https://pydantic.dev/docs/ai/harness/exa-search/) | Harness | Web research via [Exa](https://exa.ai): excerpted search, full-page reads, opt-in cited deep search |
| [Exa Agent](https://pydantic.dev/docs/ai/harness/exa-search/) | Harness | Delegate open-ended research to the Exa Agent API |
| [You.com Search](https://pydantic.dev/docs/ai/harness/youdotcom/) | Harness | Web search and page reads via [You.com](https://you.com): query-relevant excerpts or full-page markdown |
| [You.com Research](https://pydantic.dev/docs/ai/harness/youdotcom/) | Harness | Cited answers and multi-step research via the You.com Answer, Research, and Finance Research APIs |
| [Firecrawl Search](../harness/firecrawl-search.md) | Harness | Web research via [Firecrawl](https://www.firecrawl.dev): search with query-relevant highlights or full-page markdown, and page scraping |
| [Keenable Search](../harness/keenable-search.md) | Harness | Web research via [Keenable](https://keenable.ai): excerpted search and full-page reads, keyless and with no extra to install |
| [Browser Use](https://pydantic.dev/docs/ai/harness/browser-use/) | Harness | Hand web tasks to an autonomous [browser-use](https://github.com/browser-use/browser-use) agent driving a real browser |
| [CDP Browser](https://pydantic.dev/docs/ai/harness/cdp-browser/) | Harness | Drive a throwaway Chrome tab with raw DevTools Protocol commands, best from Code Mode |
| [Playwright Browser](https://pydantic.dev/docs/ai/harness/playwright/) | Harness | Drive a real Chromium page yourself: navigate, click, type, read, and inspect what the page did |
| [Computer Use](https://pydantic.dev/docs/ai/harness/computer-use/) | Harness | See and control the desktop of the run's workspace with screenshots, mouse, and keyboard |

### Reasoning, planning & delegation {#reasoning-planning-delegation}

How the agent thinks and divides the work.

| Capability | Package | What it does |
|---|---|---|
| [Thinking](thinking.md) | Core | Provider-adaptive extended thinking at configurable effort |
| [Adaptive Reasoning](https://pydantic.dev/docs/ai/harness/adaptive-reasoning/) | Harness | Raise or lower thinking effort per model request, from what the request answers |
| [Planning](https://pydantic.dev/docs/ai/harness/planning/) | Harness | Model-owned task plans with a cache-safe live reminder |
| [Sub-agents](https://pydantic.dev/docs/ai/harness/subagents/) | Harness | Delegate self-contained tasks to named child agents |
| [Dynamic Workflow](https://pydantic.dev/docs/ai/harness/dynamic-workflow/) | Harness | The model orchestrates sub-agents from one Python script: fan-out, chain, vote in a single tool call, with hard `max_agent_calls` budgets |
| [Advisor](https://pydantic.dev/docs/ai/harness/advisor/) | Harness | Let an executor consult a stronger model mid-run |
| [Background Tools](https://pydantic.dev/docs/ai/harness/background-tools/) | Harness | Run selected tools concurrently; results arrive as follow-up messages |

### Context management

How the agent spends its context window: the difference between an agent that degrades over a long run and one that doesn't, and between paying for tokens N times or once.

| Capability | Package | What it does |
|---|---|---|
| [Code Mode](https://pydantic.dev/docs/ai/harness/code-mode/) | Harness | The model writes one Python script that calls many tools inside a [Monty](https://github.com/pydantic/monty) sandbox: one round-trip instead of N, and intermediate results never enter the context window |
| [IPython Code Mode](https://pydantic.dev/docs/ai/harness/ipython-code-mode/) | Harness | Code Mode with a persistent [IPython](https://ipython.org/) kernel in place of the Monty sandbox: full CPython and any installed package, with state kept between calls. For local agents only; not a sandbox |
| [Tool Bridge](https://pydantic.dev/docs/ai/harness/tool-bridge/) | Harness | Keep the tool list the model sees fixed behind `tool_search`, `tool_describe` and `tool_call`, so the prompt cache holds however many tools sit behind them |
| [Tool Search](tool-search.md) | Core | Load tool definitions on demand instead of carrying hundreds in every prompt |
| [Caching](caching.md) | Core | Provider-adaptive prompt caching of tools, instructions and the conversation, at a configurable retention |
| [Compaction](compaction.md) | Core | Provider-native compaction on OpenAI and Anthropic; the provider summarizes history server-side |
| [Compaction](https://pydantic.dev/docs/ai/harness/compaction/) | Harness | Model-agnostic strategies: tool-result clearing, sliding-window trimming, LLM summarization, tiered; all window-relative, with live usage reporting |
| [Tool Output Limits](https://pydantic.dev/docs/ai/harness/tool-output-limits/) | Harness | Truncate, spill to a queryable file, or summarize oversized tool returns at the source |
| [Warn On Cache Busts](https://pydantic.dev/docs/ai/harness/warn-on-cache-busts/) | Harness | Detect prompt-cache prefix collapses between requests, from the provider's own numbers |
| [Label Cross Model History](https://pydantic.dev/docs/ai/harness/label-cross-model-history/) | Harness | Tell the model when earlier assistant turns came from another model, after a model switch or handoff |

### Knowledge & memory {#knowledge-memory}

What the agent knows and remembers, loaded when relevant instead of carried in every prompt. [Persistence](../persistence.md) covers how these sit next to the conversation history itself, which is an agent's memory of the run it is in.

| Capability | Package | What it does |
|---|---|---|
| [Memory](https://pydantic.dev/docs/ai/harness/memory/) | Harness | A persistent, namespaced notebook: bounded prompt injection, on-demand search; in-memory/file/Postgres stores |
| [Pixeltable](https://pydantic.dev/docs/ai/harness/pixeltable/) | Harness | Query and search allowed Pixeltable tables; persist the memory notebook in Pixeltable |
| [Conversation Search](https://pydantic.dev/docs/ai/harness/conversation-search/) | Harness | BM25 search over stored history, including turns compaction dropped |
| [Work Log](https://pydantic.dev/docs/ai/harness/work-log/) | Harness | Every tool call with its full result, including calls inside Code Mode, in a log the model searches and reads back |
| [Skills](https://pydantic.dev/docs/ai/harness/skills/) | Harness | Load [Agent Skill](on-demand.md) (`SKILL.md`) instructions on demand |
| [Repo Context](https://pydantic.dev/docs/ai/harness/repo-context/) | Harness | Start runs oriented: `AGENTS.md`/`CLAUDE.md` + repository structure |
| [Pydantic AI Docs](https://pydantic.dev/docs/ai/harness/pydantic-ai-docs/) | Harness | On-demand Pydantic AI documentation lookup |
| [Announce Current Time](https://pydantic.dev/docs/ai/harness/announce-current-time/) | Harness | Today's date, or the current hour, in a time zone you pick, without breaking the prompt cache |

### Control & safety {#control-safety}

Bounding what the agent may do, and keeping it on-instructions.

| Capability | Package | What it does |
|---|---|---|
| [Guardrails](https://pydantic.dev/docs/ai/harness/guardrails/) | Harness | Validate/block/redact user input, tool calls, tool results, and output, including secret masking and parallel async guards |
| [Network Egress](../egress.md) | Core | Route outbound URL fetches and media downloads through one egress proxy, failing closed |
| [Goal](https://pydantic.dev/docs/ai/harness/goal/) | Harness | Require a caller-defined completion check before an unattended run ends |
| [Prompt Injection Defender](https://pydantic.dev/docs/ai/harness/prompt-injection-defender/) | Harness | Classify local tool results for indirect prompt injection and optionally withhold high-risk results |
| [Artifact Scanning](https://pydantic.dev/docs/ai/harness/artifact-scanning/) | Harness | Scan memory files and skills for prompt injection, credential exfiltration, and hidden content before they are stored or loaded |
| [Spend Limits](https://pydantic.dev/docs/ai/harness/spend/) | Harness | Cross-window USD/token budgets and per-response cost tracking, per model and per tenant |
| [Ask User](https://pydantic.dev/docs/ai/harness/ask-user/) | Harness | Let the model ask the user multiple-choice questions mid-run; you supply the answerer (terminal, web, test) |
| [Deny Unanswered](https://pydantic.dev/docs/ai/harness/deny-unanswered/) | Harness | Deny approval and question calls that nobody answered by the end of an unattended run, in parent and child agents |
| [Tool approval](../deferred-tools.md#human-in-the-loop-tool-approval) | Core | Flag tool calls that need human approval before they run |
| [Handle Deferred Tool Calls](handle-deferred-tool-calls.md) | Core | Resolve approvals, answers and external results on deferred tool calls inside the run, in place or by waiting for them, durably on Temporal, DBOS, AWS Lambda and Absurd |
| [Approval Reviewer](https://pydantic.dev/docs/ai/harness/approval-reviewer/) | Harness | A second model answers one risk question per call waiting for approval, approves the low-risk ones, and leaves the rest to a person |
| [Permissions](https://pydantic.dev/docs/ai/harness/permissions/) | Harness | Ask a person before file writes and commands, by permission mode: full access, auto (asks before risky commands), or read-only; allow, ask about, or deny tool calls and shell commands by rule |
| [System Reminders](https://pydantic.dev/docs/ai/harness/system-reminders/) | Harness | Cache-safe re-injection of guidance mid-run to counter instruction fade |
| [Detect Loops](https://pydantic.dev/docs/ai/harness/detect-loops/) | Harness | Notice repeated tool calls, results, alternations, or responses, or a response repeating itself as it streams, and nudge the model, stop the run, or call your handler |
| [Trajectory Judge](https://pydantic.dev/docs/ai/harness/trajectory-judge/) | Harness | A second model reviews the live run every N requests over a sliding token window and steers it mid-run |
| [Tool Call Judge](https://pydantic.dev/docs/ai/harness/tool-call-judge/) | Harness | A second model answers one risk question about selected tool calls, blocking the risky ones before the tool function runs, with no person on the other end |
| [Refine Output](https://pydantic.dev/docs/ai/harness/refine-output/) | Harness | Send the agent back to review and revise its output before the run ends |
| [Require Verification](https://pydantic.dev/docs/ai/harness/require-verification/) | Harness | Send the agent back to run its checks when it tries to finish after editing code without a passing check since its last edit |

### Self-extension

| Capability | Package | What it does |
|---|---|---|
| [Capability Creation](https://pydantic.dev/docs/ai/harness/capability-creation/) | Harness | The agent writes, validates, and persists *new capabilities* during a run; the host loads them into a later run via `load_active(workspace)` and `capabilities=` |
| [Dynamic Output](https://pydantic.dev/docs/ai/harness/dynamic-output/) | Harness | The agent authors, versions, and immediately activates its own Pydantic output model during a run via `author_output_schema` and `prepare_output_tools` |

### Execution runtime

Outside the loop: how runs persist, survive failures, and get observed and configured in production.

| Capability | Package | What it does |
|---|---|---|
| [Durable execution](../durable_execution/overview.md) | Core | Runs that survive restarts and failures on [Temporal](../harness/temporal.md), [DBOS](../harness/dbos.md), or [Prefect](../harness/prefect.md), with [Restate](../durable_execution/restate.md), [Hatchet](../durable_execution/hatchet.md) and [Airflow](../durable_execution/airflow.md) integrations |
| [AWS Lambda durability](https://pydantic.dev/docs/ai/harness/aws-lambda/) | Harness | Checkpoint model requests and tool calls into AWS Lambda durable function steps |
| [Absurd durability](https://pydantic.dev/docs/ai/harness/absurd/) | Harness | Checkpoint model requests, MCP calls, and tool calls into Absurd steps on PostgreSQL |
| [pgtask durability](https://pydantic.dev/docs/ai/harness/pgtask/) | Harness | Checkpoint model requests, MCP calls, and tool calls into pgtask steps on PostgreSQL |
| [Render Workflows](../harness/render-workflows.md) | Harness | Run model requests and tool calls as chained task runs with separate retries, timeouts, and compute settings; retrying the task that runs the agent can repeat completed work |
| [Step Persistence](https://pydantic.dev/docs/ai/harness/step-persistence/) | Harness | Save, restore, resume (`continue_run`), and fork (`fork_run`) runs; file/SQLite/Mongo backends |
| [Instrumentation](instrumentation.md) | Core | OpenTelemetry GenAI spans for every model and tool call; the raw material for [Logfire](https://pydantic.dev/logfire) traces |
| [Managed Prompt](https://pydantic.dev/docs/ai/harness/managed-prompt/) | Harness | Back instructions with a [Logfire](https://pydantic.dev/logfire)-managed prompt; version and roll out without redeploying |
| [Repair Tool Arguments](https://pydantic.dev/docs/ai/harness/repair-tool-arguments/) | Harness | Repair malformed JSON tool arguments before schema validation |
| [Thread Executor](thread-executor.md) | Core | Run sync tools on a shared thread pool |
| [Batch Model Requests](../batch.md#agents) | Core | Send model requests through provider batch APIs, at batch prices |

### Loop customization

Core also ships capabilities for customizing the agent loop itself, mostly for production servers:

| Capability | Package | What it does |
|---|---|---|
| [Hooks](../hooks.md) | Core | Decorator-based lifecycle hook registration |
| [Select Model](select-model.md) | Core | Select a static or per-step model with a callable |
| [Model Instructions](model-instructions.md) | Core | Add instructions per model, matched by name or with a callable |
| [Model Fallback](model-fallback.md) | Core | Attempt other models when a request fails or its response is rejected |
| [Model From Credentials](model-from-credentials.md) | Core | Pick the model from the provider credentials set when a run starts, falling back across them |
| [Retry On Model Errors](retry-on-model-errors.md) | Core | Attempt the same model again when a request fails with a transient error |
| [Resolve Model ID](resolve-model-id.md) | Core | Resolve custom, application-specific model IDs with a callable |
| [Prepare Tools / Prepare Output Tools](prepare-tools.md) | Core | Filter or modify function and [output tool][pydantic_ai.output.ToolOutput] definitions per step |
| [Prefix Tools](prefix-tools.md) | Core | Wrap a capability and prefix its tool names |
| [Include Tool Return Schemas](include-tool-return-schemas.md) | Core | Include return type schemas in tool definitions sent to the model |
| [Set Tool Metadata](set-tool-metadata.md) | Core | Merge metadata key-value pairs onto selected tools |
| [Raise Content Filter Error](raise-content-filter-error.md) | Core | Raise [`ContentFilterError`][pydantic_ai.exceptions.ContentFilterError] whenever a model response has `finish_reason='content_filter'` |
| [Reinject System Prompt](reinject-system-prompt.md) | Core | Reinject the configured system prompt when the incoming message history is missing one |
| [Process History](process-history.md) | Core | Wrap a [history processor](../message-history.md#processing-message-history) |
| [Process Event Stream](process-event-stream.md) | Core | Forward [agent stream events](process-event-stream.md) to a handler function |

The authoring primitives, [`Capability`][pydantic_ai.capabilities.Capability] for [bundling behavior without subclassing](#bundling-behavior-with-capability) and [`Toolset`][pydantic_ai.capabilities.Toolset] for wrapping an [`AbstractToolset`][pydantic_ai.toolsets.AbstractToolset], are covered below. [ACP](https://pydantic.dev/docs/ai/harness/acp/) *(experimental, Harness)* serves any agent to editors like Zed over the [Agent Client Protocol](https://agentclientprotocol.com). Capabilities that can be declared in [YAML/JSON agent specs](../agent-spec.md#capability-spec-syntax) are listed there.

```python {title="native_capabilities.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Thinking, WebSearch

agent = Agent(
    '{{ anthropic:xlarge }}',
    instructions='You are a research assistant. Be thorough and cite sources.',
    capabilities=[
        Thinking(effort='high'),
        WebSearch(local='duckduckgo'),
    ],
)
```

[Instructions](../agent.md#instructions) and [model settings](../agent.md#model-run-settings) are configured directly via the `instructions` and `model_settings` parameters on `Agent` (or [`AgentSpec`][pydantic_ai.agent.AgentSpec]). Capabilities are for behavior that goes beyond simple configuration — tools, lifecycle hooks, and custom extensions. They compose well, especially when you want to reuse the same configuration across multiple agents or load it from a [spec file](../agent-spec.md).

## Deriving agents with `with_capabilities`

When an application or server wraps a pre-built `Agent` with extra capabilities (such as hooks, retries, telemetry, or [durable execution](../durable_execution/overview.md)), use [`Agent.with_capabilities()`][pydantic_ai.agent.Agent.with_capabilities] to derive a new agent without mutating the source:

```python {title="with_capabilities.py" run_agent="derived"}
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Caching, Hooks, Thinking
from pydantic_ai.models import ModelRequestContext

audit = Hooks()


@audit.on.before_model_request
async def log_step(ctx: RunContext[None], request_context: ModelRequestContext) -> ModelRequestContext:
    return request_context


base = Agent(
    'test',
    name='assistant',
    instructions='Be concise.',
    capabilities=[Thinking(effort='low')],
)

derived = base.with_capabilities(
    [Caching()],
    outer=[audit],
)
```

`with_capabilities(capabilities=(), *, outer=(), model=UNSET)` behaves as if `[*outer, *base_capabilities, *capabilities]` had been passed to the constructor:

- **`outer=` vs `capabilities=`**: `outer` prepends capabilities ahead of the source agent's own within the same ordering tier, while `capabilities` appends them after. Explicit ordering tiers ([`get_ordering`][pydantic_ai.capabilities.AbstractCapability.get_ordering]) still sort across the full list — a capability on the source agent declaring `position='outermost'` sorts ahead of default-tier `outer` capabilities. When an `outer` capability shares an `id` with one on the source agent, same-class capabilities that declare a default `id` merge via `combine` at the **last** occurrence's position (different classes or classes without a default `id` raise [`UserError`][pydantic_ai.exceptions.UserError]); in the default merge, later non-`None` scalar values win and collections are unioned, so `outer` is list placement rather than an isolation boundary.
- **`model=`**: replaces the derived agent's default model before capabilities and durability bind to it (pass `model=None` to clear the default model, or omit it to keep the source agent's model). `run(model=...)`, `override(model=...)`, and model-selecting capabilities like `SelectModel` still take precedence over the default model, while `ModelFallback` tries the replaced default first before falling back to its candidates (unless `sticky=True` has pinned the conversation to a candidate). To wrap whichever model serves each attempt, implement [`get_wrapper_model`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_model]; for once-per-request policy, implement [`wrap_model_request`][pydantic_ai.capabilities.AbstractCapability.wrap_model_request].
- **Durability**: add durability capabilities last. Calling `with_capabilities()` on an agent that already has a durability capability raises [`UserError`][pydantic_ai.exceptions.UserError].

## Bundling behavior with `Capability`

You don't need a subclass to define a capability of your own: [`Capability`][pydantic_ai.capabilities.Capability] bundles instructions, function tools, and [toolsets](../toolsets.md) declaratively — think of it as defining a skill:

```python {title="capability_shorthand.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Capability

refunds = Capability(
    id='refunds',
    description='Use for refund eligibility and refund status.',
    instructions='Always confirm the order ID before issuing a refund.',
)


@refunds.tool_plain
def refund_status(order_id: str) -> str:
    """Look up the refund status for an order."""
    return f'Order {order_id}: refund issued on 2026-05-01.'


agent = Agent('{{ openai:medium }}', capabilities=[refunds])
```

Add `defer_loading=True` and the bundle becomes an [on-demand capability](on-demand.md) that stays collapsed to a one-line catalog entry until the model loads it — like [Agent Skills](on-demand.md#loading-skills-from-markdown-files), which you can wrap in a `Capability` directly. See [The `Capability` convenience class](on-demand.md#the-capability-convenience-class) for the full API. For behavior beyond instructions, tools, and toolsets — lifecycle hooks, model settings, native tools — subclass [`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability] as covered in [Building Custom Capabilities](custom.md).

## Capability events

Reusable capabilities can publish typed [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent]s for coordination and observability. Give an event family a stable namespace, define each payload as a dataclass, and emit it from an async capability hook, capability-contributed tool or the capability's [wrapper toolset](custom.md#toolset-wrapping) by awaiting [`ctx.emit()`][pydantic_ai.tools.RunContext.emit]:

```python {title="capability_events.py"}
from dataclasses import dataclass
from typing import Any

from pydantic_ai import CapabilityEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.toolsets import AgentToolset, FunctionToolset

WORKSPACE = 'workspace'


@dataclass(kw_only=True)
class FileWriteEvent(CapabilityEvent, namespace=WORKSPACE):
    path: str
    bytes_written: int


workspace = FunctionToolset()


@workspace.tool
async def write_file(ctx: RunContext[Any], path: str, content: str) -> str:
    await ctx.emit(FileWriteEvent(path=path, bytes_written=len(content)))
    return f'Wrote {path}'


@dataclass
class Workspace(AbstractCapability[Any]):
    def get_toolset(self) -> AgentToolset[Any] | None:
        return workspace
```

_(This example is complete, it can be run "as is")_

Keep the namespace in a module-level constant and give it the capability's name or [`id`][pydantic_ai.capabilities.AbstractCapability.id]: every event in the family repeats it, and it's the prefix subscribers match on.

A capability publishes capability events specifically, and emitting an application [`CustomEvent`][pydantic_ai.messages.CustomEvent] from one raises a [`UserError`][pydantic_ai.exceptions.UserError]; see [Which event type do I use?](../agent.md#which-event-type) for the split. The payload cannot use the field names the envelope needs for itself: `data`, `capability_id`, `tool_call_id`, `tool_name`, and `event_kind` are rejected when the class is defined.

When `capability_id` is unset, Pydantic AI stamps it with the emitting capability's run id. For a capability you gave an `id`, that is the `id`. For one you did not, it is a handle the framework mints for that run — `'<file_reader:4f3a9c>'` — which differs every run and must not be matched on; give the capability an explicit `id` if a subscriber needs to recognize the capability an event is attributed to. A capability can set `capability_id` itself to emit on another's behalf, so it records attribution, not a verified emitter: don't use it to decide what an event is allowed to do. Events emitted by its tools also receive `tool_call_id` and `tool_name`. They surface on the [agent run event stream](../agent.md#streaming-all-events) but are internal coordination signals, so UI adapters do not forward them by default. A protocol adapter can override [`handle_capability_event()`][pydantic_ai.ui.UIEventStream.handle_capability_event] to map one onto its own protocol, building the payload itself as `CapabilityEvent` has no `to_payload()`. An application that wants to expose one to a frontend can instead listen for it with [`@agent.on_event`][pydantic_ai.agent.Agent.on_event] and emit an application `CustomEvent` carrying the public payload:

```python {title="republish_capability_event.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, CapabilityEvent, CustomEvent, RunContext

SEARCH_INDEX = 'search_index'


@dataclass(kw_only=True)
class IndexRebuiltEvent(CapabilityEvent, namespace=SEARCH_INDEX):
    documents: int


@dataclass(kw_only=True)
class SearchReadyEvent(CustomEvent):
    documents: int


agent = Agent('test')


@agent.on_event(IndexRebuiltEvent)
async def republish(ctx: RunContext, event: IndexRebuiltEvent) -> None:
    await ctx.emit(SearchReadyEvent(documents=event.documents))
```

_(This example is complete, it can be run "as is")_

The listener belongs to the application rather than to a capability, so it is one of the places application `CustomEvent`s can be emitted. [`Hooks.on.event`][pydantic_ai.capabilities.Hooks] does the same job when you want a `Hooks` capability anyway — for the other [hook families](../hooks.md), or to choose where it sits among the other capabilities.

The namespace and event name form the serialized `kind` (for example, `workspace.file_read`), and the event name is derived from the class name unless you pass an explicit `name=`. A namespace is required: defining a `CapabilityEvent` subclass without one raises `TypeError` there and then, rather than letting an unnamespaced event reach the stream. You only give it once per family, though — an event subclassing another capability event inherits its namespace and contributes just its own name, so a shared base is the tidiest way to define a family — and a subclass can pass its own `namespace=` to move out of the one it inherited. Mark a base that only carries the namespace and fields common to the family `abstract=True`, and it stays out of the registry and can't be emitted itself, while its subclasses register as usual. Decorate it with `@dataclass` like any other event: an undecorated base contributes no fields at all, which is rejected rather than left to surface as a payload quietly missing them. The `kind` is the event's wire identifier, so renaming the class renames the tag with it, breaking compatibility wherever events outlive the emitting process — [durable execution](../durable_execution/overview.md) histories and caches, persisted event logs, subscribers matching on the kind. A capability published as a library should pin `name=` on each of its events. Kinds are registered when the class is defined and must be unique within the process; re-executing the same class definition (as when re-running a notebook cell) replaces the registration. Import the module defining an event before creating the adapter that deserializes it, as each pydantic `TypeAdapter` captures the kinds registered when it is created. Otherwise the event becomes an [`UnknownCapabilityEvent`][pydantic_ai.messages.UnknownCapabilityEvent] and a `UserWarning` is emitted, without losing payload fields; serializing it again preserves the wire representation so a later consumer can recover the typed event. An event class whose schema can't be built, for example because an annotation names a type imported only under `TYPE_CHECKING`, degrades the same way with a `UserWarning` naming the class, and instances of it that are emitted are serialized with only their envelope fields such as the `kind`, not their payload, so make the annotation resolvable at runtime if you see that warning. A [capability part](custom.md#capability-parts) class whose schema can't be built isn't skipped like this: any schema that includes message history, durable execution unit results among them, still fails when it's used, as saving such a part without its fields would lose them.

### Reacting to events

Use [`@on_event`][pydantic_ai.capabilities.on_event] on an async capability method to react to selected event classes. For example, a repository-context capability can enqueue instructions immediately after a file-system capability reports reading a repository guidance file:

```python {title="react_to_capability_events.py"}
from dataclasses import dataclass
from typing import Any

from pydantic_ai import CapabilityEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, on_event

REPO_CONTEXT = 'repo_context'


@dataclass(kw_only=True)
class FileReadEvent(CapabilityEvent, namespace=REPO_CONTEXT):
    path: str


@dataclass(kw_only=True)
class DirectoryListedEvent(CapabilityEvent, namespace=REPO_CONTEXT):
    path: str


class RepoContext(AbstractCapability[Any]):
    @on_event(FileReadEvent, DirectoryListedEvent)
    async def _follow_discovered_instructions(
        self,
        ctx: RunContext[Any],
        event: FileReadEvent | DirectoryListedEvent,
    ) -> None:
        if event.path.endswith('AGENTS.md'):
            ctx.enqueue(f'Follow the instructions in {event.path}.')
```

Filtering is explicit: the decorator uses `isinstance` against the classes passed to it. A bare `@on_event` receives the full [`AgentStreamEvent`][pydantic_ai.messages.AgentStreamEvent] union, including model response deltas, tool call and result events, deferred and [enqueued-message](../message-history.md#injecting-messages-mid-run) events, [custom events](../agent.md#custom-events), and capability events.

Name the classes when you can. Beyond narrowing the `event` argument for the type checker, the classes are what let dispatch skip a capability without descending into it: a capability is only woken for events one of its listeners accepts. A bare `@on_event` — or an overridden [`on_event()`][pydantic_ai.capabilities.AbstractCapability.on_event], whose dispatch isn't knowable in advance — opts that capability into every event, and a capability that combines others reports the union of its children's. If you override `on_event()` and can describe what it dispatches, override [`listens_to()`][pydantic_ai.capabilities.AbstractCapability.listens_to] alongside it to say so.

Listeners run sequentially in capability order, and marked methods within one capability run in definition order. The emitting capability also receives its own events. By default, listeners run when the event reaches its position in the stream, so listener ordering always matches stream ordering and listener work does not add to the emitter's latency. For events emitted during tool execution, listeners run before the next model request. An event emitted during `before_model_request` may only reach listeners after that request begins, with the same as-soon-as-possible timing as [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue].

Decision events that need listener mutations before the emitter continues declare `dispatch='immediate'` on the event class:

Building on the workspace capability above, a write can announce itself before it happens and let a listener veto it:

```python {title="cancellable_capability_event.py"}
from dataclasses import dataclass
from typing import Any

from pydantic_ai import CapabilityEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, on_event
from pydantic_ai.toolsets import FunctionToolset

WORKSPACE = 'workspace'


@dataclass(kw_only=True)
class FileWriteStartEvent(
    CapabilityEvent, namespace=WORKSPACE, dispatch='immediate'
):
    path: str
    cancelled: bool = False
    cancel_reason: str | None = None

    def cancel(self, reason: str | None = None) -> None:
        self.cancelled = True
        self.cancel_reason = reason


workspace = FunctionToolset()


@workspace.tool
async def write_file(ctx: RunContext[Any], path: str, content: str) -> str:
    event = await ctx.emit(FileWriteStartEvent(path=path))  # (1)!
    if event.cancelled:  # (2)!
        return f'Refused to write {path}: {event.cancel_reason}'
    return f'Wrote {path}'


class ProtectGitDirectory(AbstractCapability[Any]):
    @on_event(FileWriteStartEvent)
    async def _veto_writes_to_git(
        self, ctx: RunContext[Any], event: FileWriteStartEvent
    ) -> None:
        if event.path.startswith('.git/'):
            event.cancel('.git/ is managed by the repository, not the agent')
```

1. `emit` returns only once every listener has run, and returns the same instance it was given.
2. So the decision is readable immediately after, on either the returned event or the emitter's own reference.

_(This example is complete, it can be run "as is")_

For immediate dispatch, Pydantic AI buffers the event before invoking listeners, but stream consumers only receive it once all listeners have run, so they never observe a decision half-made. Attribution is stamped on the event in place, so after `await ctx.emit(event)` the emitter can read `event.cancelled` off its own reference (the same instance `emit` returns), and an event emitted by a listener appears after the decision event in the stream. Inline events are still delivered exactly once, including when the same event instance is re-emitted. Stream-dispatch listeners run inside user-defined [`wrap_run_event_stream()`][pydantic_ai.capabilities.AbstractCapability.wrap_run_event_stream] wrappers.

!!! note
    Any `on_event` listener automatically enables streaming for an otherwise non-streaming `agent.run()`: model requests are made with the provider's streaming API so events exist to listen to. Providers treat streaming and non-streaming requests the same in almost all respects, but if you need to guarantee non-streamed requests, don't attach listeners.

## Seeing what a capability did {#seeing-what-a-capability-did}

With [Logfire](../logfire.md) set up through `logfire.instrument_pydantic_ai()`, a run's trace shows which capabilities it had and what they did:

- The agent run span lists the run's capabilities in `pydantic_ai.capabilities`, and each model request span lists the ones in force on that step in `pydantic_ai.active_capabilities`.
- A decision or a piece of work a capability records is a span of its own, tagged with `pydantic_ai.capability.id`, under the span that was current when it recorded it, such as the model request or tool call it acted on.
- What a capability told the model is in the `gen_ai.input.messages` of the model request that sent it, with a note saying who wrote it when your code didn't.

Content, including the messages, is recorded by default. Pass `include_content=False` to leave it out. See [Reading a capability's trace](custom.md#reading-a-capabilitys-trace) for an example.

Some capabilities' effects are easy to miss. Their pages say what to look for in the trace: [compaction](compaction.md#compaction-events), [system reminders](../harness/system-reminders.md#telemetry), [tool approvals](../logfire.md#approval-decisions) and [permissions](../harness/permissions.md#telemetry), the [tool call judge](../harness/tool-call-judge.md#observability) and [trajectory judge](../harness/trajectory-judge.md#telemetry), [sub-agents](../harness/subagents.md#telemetry), and [state](custom.md#how-state-is-recorded).

## Provider-adaptive tools

[`WebSearch`][pydantic_ai.capabilities.WebSearch], [`WebFetch`][pydantic_ai.capabilities.WebFetch], [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration], [`XSearch`][pydantic_ai.capabilities.XSearch], and [`MCP`][pydantic_ai.capabilities.MCP] each cover a single capability (web search, URL fetch, image generation, X search, MCP) across two implementations:

- **Native** — invoked by the model provider when the model supports it. The work happens on the provider's side (e.g. Anthropic's web search runs server-side, returning results inline).
- **Local** — runs in your Python process. Used when the model doesn't support the native tool; your code does the work (e.g. calling DuckDuckGo directly).

| Capability | Local fallback | Notes |
|---|---|---|
| [`WebSearch`][pydantic_ai.capabilities.WebSearch] | `local='duckduckgo'` or `local=True` (DuckDuckGo) | Requires the `duckduckgo` optional group |
| [`WebFetch`][pydantic_ai.capabilities.WebFetch] | `local=True` (markdownify-based fetch) | Requires the `web-fetch` optional group |
| [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration] | Direct model via `local=ImageGenerator(...)` or `fallback_image_model='provider:image-model'`, or subagent via `fallback_subagent_model=` | The direct routes use the [direct image-generation API](../image-generation.md) without a subagent |
| [`XSearch`][pydantic_ai.capabilities.XSearch] | Subagent via `fallback_subagent_model=` | No default non-xAI fallback; set `fallback_subagent_model` to an xAI model that supports [`XSearchTool`][pydantic_ai.native_tools.XSearchTool] |
| [`MCP`][pydantic_ai.capabilities.MCP] | Direct connection to the MCP server (the default) | Accepts any [`MCPToolset`][pydantic_ai.mcp.MCPToolset] input; transport is auto-detected from a URL |

Because these capabilities contribute model-facing tools, their `id`, `description`, and `defer_loading` fields are meaningful: set `description` and `defer_loading` when that tool should stay hidden until the model loads the matching workflow with the `load_capability` tool. Each of these covers a single fixed concern, so `id` already defaults to a stable value (`'web_search'`, `'web_fetch'`, `'image_generation'`, `'x_search'`; `MCP` derives one from the server URL) — which is what [durable execution](../durable_execution/overview.md) identifies the toolset they contribute by, so it works unconfigured. Set `id` only to rename it, and see [building custom capabilities](custom.md) for what happens when two share one. This includes [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration] when image generation should only be available for an image-specific workflow, whether it resolves to a native image tool, a direct image-model fallback, or the subagent fallback.

A [`Capability`][pydantic_ai.capabilities.Capability] contributing several [toolsets](../toolsets.md) names each one `'{capability_id}_{index}'` — those are the ids [durable execution](../durable_execution/overview.md) registers them under.

Configure each side via the `native=` and `local=` kwargs. `native=` accepts `True` (use the capability's default [native tool](../native-tools.md) instance), `False` (disable native), an explicit instance like `WebSearchTool(...)` for fine-grained config, or a callable taking [`RunContext`][pydantic_ai.tools.RunContext] that returns a native tool or `None` (see [Dynamic Configuration](../native-tools.md#dynamic-configuration)). A factory that returns `None` omits the native tool for that request. `local=` accepts `True` (the bundled local fallback, on capabilities that have one — `WebSearch` and `WebFetch`), `False` (disable local), a named strategy string where supported, or any callable, [`Tool`][pydantic_ai.tools.Tool], or [`AbstractToolset`][pydantic_ai.toolsets.AbstractToolset] — and, on `ImageGeneration`, an [`ImageGenerator`][pydantic_ai.images.ImageGenerator]. Optional installs needed for the local fallback are opt-in — the capability raises a [`UserError`][pydantic_ai.exceptions.UserError] at construction (with an install hint) when you ask for a local strategy whose extra isn't installed.

!!! note "`None` on a capability with a `fallback_subagent_model`"
    [`XSearch`][pydantic_ai.capabilities.XSearch] and [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration] route unsupported models to a subagent instead of a local tool. Once a `fallback_subagent_model` is set, a factory returning `None` no longer omits anything: the subagent tool stays offered to the model, even one that supports the native tool, and calling it raises [`UserError`][pydantic_ai.exceptions.UserError] — see [X Search](x-search.md) and [Image Generation](image-generation.md).

```python {title="provider_adaptive_tools.py" lint="skip"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import MCP, ImageGeneration, WebFetch, WebSearch, XSearch

agent = Agent(
    '{{ anthropic:xlarge }}',
    capabilities=[
        # Native when supported; DuckDuckGo fallback on unsupported models
        WebSearch(local='duckduckgo'),
        # Native when supported; markdownify-based fallback on unsupported models
        WebFetch(local=True),
        # Native when supported; direct image-model fallback otherwise
        ImageGeneration(fallback_image_model='{{ openai:image }}'),
        # Native on xAI; on other models, explicitly delegate to an xAI model
        XSearch(fallback_subagent_model='{{ xai:medium }}'),
        # Runs the MCP server locally by default; pass `native=True` to also advertise native MCP
        MCP('https://mcp.example.com/api'),
    ],
)
```

`MCP` defaults the other way from the others: because MCP carries credentials, it runs locally by default and you opt into native MCP with `native=True`. The others default to native and you opt into local with `local=`.

[`XSearch`][pydantic_ai.capabilities.XSearch] is slightly different from [`WebSearch`][pydantic_ai.capabilities.WebSearch] and [`WebFetch`][pydantic_ai.capabilities.WebFetch]: there is no default non-xAI fallback. If your agent is not running on an xAI model, set `fallback_subagent_model` explicitly to an xAI model that supports [`XSearchTool`][pydantic_ai.native_tools.XSearchTool].

!!! note "`fallback_model` is deprecated"
    On both [`XSearch`][pydantic_ai.capabilities.XSearch] and [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration], `fallback_model` is the former name of `fallback_subagent_model`. It keeps working — in Python and in an [agent spec](../agent-spec.md) — and warns; passing both names is refused: [`UserError`][pydantic_ai.exceptions.UserError] when you construct the capability, and the `ValueError` the spec loader wraps it in when you load a spec. The new name says which fallback it configures: an extra agent run, as against a `local=` tool — or, on `ImageGeneration`, a `fallback_image_model` — running in your own process.

Some constraint fields require the native tool (the bundled local fallback can't enforce them) — passing them locks the capability to the native path. If the model doesn't support the native tool, or its native tool can't apply the constraint (see [restricting parameters](../native-tools.md#restricting-parameters)), the capability raises a [`UserError`][pydantic_ai.exceptions.UserError].

```python {title="constraints.py" lint="skip"}
from pydantic_ai.capabilities import WebFetch, WebSearch

# Limit to 5 searches per run — requires native (the local fallback can't track call count)
WebSearch(max_uses=5)

# Only fetch example.com — enforced locally when native is unavailable or can't apply the filter
WebFetch(allowed_domains=['example.com'], local=True)
```

### Restrictions and `native=` {#restrictions-and-native}

Some capability fields restrict what the native tool may do: `allowed_domains`, `blocked_domains` and `max_uses` on `WebSearch` and `WebFetch`, `external_web_access=False` on `WebSearch`, `allowed_x_handles` and `excluded_x_handles` on `XSearch`, and `allowed_tools` on `MCP`. A native tool you pass as `native=` carries its own configuration, so a restriction you set on the capability has to be set to the same value on that tool. Otherwise the capability raises a [`UserError`][pydantic_ai.exceptions.UserError]: at construction for an instance, and when it's resolved for a callable. Two capabilities merged into one are checked the same way, and also raise when a later one that leaves `native=True` replaces an instance whose restriction the merged capability doesn't set to the same value. So does a `dataclasses.replace` copy whose restriction you change: pass `native=True` to `replace` to rebuild the native tool.

```python {title="restrictions_and_native.py"}
from pydantic_ai.capabilities import WebFetch
from pydantic_ai.native_tools import WebFetchTool

# The native tool applies the filter, or is left out on models that can't; the bundled fetch tool applies it too
WebFetch(
    native=WebFetchTool(allowed_domains=['example.com'], optional=True),
    allowed_domains=['example.com'],
    local=True,
)
```

### Building your own

All five capabilities are subclasses of [`NativeOrLocalTool`][pydantic_ai.capabilities.NativeOrLocalTool], which you can use directly or subclass to build your own provider-adaptive tools. For example, to pair [`CodeExecutionTool`][pydantic_ai.native_tools.CodeExecutionTool] with a local fallback:

```python {title="custom_native_or_local.py" test="skip - fragment: my_local_executor is a placeholder" lint="skip"}
from pydantic_ai.native_tools import CodeExecutionTool
from pydantic_ai.capabilities import NativeOrLocalTool

cap = NativeOrLocalTool(native=CodeExecutionTool(), local=my_local_executor)
```

## Third-party capabilities

Third-party packages publish capabilities of their own — see [Third-Party Capabilities](third-party.md) for the ecosystem, and [Publishing capabilities](custom.md#publishing-capabilities) for making your own capability available to others.
