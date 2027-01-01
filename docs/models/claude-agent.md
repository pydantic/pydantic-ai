---
description: "Use your logged-in Claude account, on any Claude subscription that includes Claude Code, with Pydantic AI through the Claude Agent SDK, instead of a pay-per-token API key."
---

# Claude Agent

The `claude-agent` provider is a model for your own code that runs your agent on your logged-in Claude account, on any [Claude subscription](https://claude.com/pricing) that includes Claude Code, instead of a pay-per-token API key. It is built to follow what Anthropic's [legal and compliance page](https://code.claude.com/docs/en/legal-and-compliance) describes: each request goes to Anthropic's official [Claude Code](https://code.claude.com/docs/en/overview) executable, unmodified, started through Anthropic's own [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview), and Claude Code signs it with the login you set up with its own `claude auth login`. The provider never handles, reads or stores your Claude credentials, and has no Claude sign-in flow of its own: Claude Code uses its own login. [Pax](../harness/pax.md), the terminal coding agent, does have a `/login claude-agent` command, which runs the unmodified Claude Code's own `claude auth login`.

!!! warning "For your own use only"
    The `claude-agent` provider is not a way to offer Claude subscription login in products you ship to others: use the [`anthropic` provider](anthropic.md) with an API key there. Your use of Claude Code is governed by your agreement with Anthropic. Anthropic's legal and compliance page lets you sign in to the unmodified Claude Code with your own subscription, but doesn't let developers offer Claude subscription login in their products, including agents built on the Agent SDK, or route requests through a subscription on behalf of their users. OpenCode's [Claude Agent provider](https://opencode.ai/docs/providers/#claude-agent) and the Claude Code extensions for Pi work the same way, running the user's own signed-in Claude Code. Usage draws from your plan's limits.

## Install

To use the Claude Agent provider, install `pydantic-ai-slim` with the `claude-agent` optional group:

```bash
pip/uv-add "pydantic-ai-slim[claude-agent]"
```

This installs the [`claude-agent-sdk`](https://pypi.org/project/claude-agent-sdk) package, which includes a Claude Code executable for your platform (about 170 MB). When the installed package bundles none, as with an install from source or on a platform without a prebuilt wheel, the SDK runs the first `claude` it finds on `PATH` or in Claude Code's usual install locations, unless you pass `cli_path`.

## Usage

Use the `claude-agent:` prefix:

```python {title="claude_agent.py" test="skip - requires a Claude Code sign-in"}
from pydantic_ai import Agent

agent = Agent('claude-agent:{{ anthropic:medium.name }}', instructions='Be concise.')
result = agent.run_sync('Where does "hello world" come from?')
print(result.output)
```

This resolves to [`ClaudeAgentModel`][pydantic_ai.models.claude_agent.ClaudeAgentModel] backed by [`ClaudeAgentProvider`][pydantic_ai.providers.claude_agent.ClaudeAgentProvider]. Model names are Claude model IDs, or one of Claude Code's aliases, such as `sonnet`.

Use [`ClaudeAgentProvider`][pydantic_ai.providers.claude_agent.ClaudeAgentProvider] to pick the `claude` executable (`cli_path`, the one bundled with the SDK by default, else the `claude` on `PATH` or in Claude Code's usual install locations) or the working directory Claude Code runs in (`cwd`, the current one by default):

```python {title="claude_agent_provider.py" test="skip - requires a Claude Code sign-in"}
from pydantic_ai import Agent
from pydantic_ai.models.claude_agent import ClaudeAgentModel
from pydantic_ai.providers.claude_agent import ClaudeAgentProvider

provider = ClaudeAgentProvider(cli_path='/usr/local/bin/claude', cwd='/srv/my-app')
agent = Agent(ClaudeAgentModel('{{ anthropic:medium.name }}', provider=provider))
```

`cwd` is where the Claude Code process runs, and the working directory it tells the model about (see [what Claude Code adds](#what-claude-code-adds-to-the-request)). It isn't your agent's workspace: Claude Code's own tools are turned off, so your agent's tools run in your Pydantic AI process, as with any other model, and capabilities that work with files, such as [`FileSystem`](../harness/filesystem.md) and [`Shell`](../harness/shell.md), use the directory you give them.

!!! warning "Use Claude Code 2.1.248 or later"
    Older versions of Claude Code may ignore the setting that keeps the text they're sent verbatim. With one of them as `cli_path`, or found on `PATH` or in Claude Code's usual install locations when the SDK bundles none, an `@path` mention in a prompt or tool result may put that local file's contents in the request, and a leading `/command` may run a slash command. Claude Code only logs a warning.

## How it works

Pydantic AI starts a Claude Code process through the Agent SDK. Claude Code sends each request to Anthropic. Your agent's [instructions](../agent.md#instructions) replace Claude Code's own coding-agent system prompt, after the two lines Claude Code always puts first (see [what Claude Code adds](#what-claude-code-adds-to-the-request)), and its [function tools](../tools.md) reach Claude Code as tools of an in-process MCP server: when the model calls one, Pydantic AI runs it, as with any other model. Claude Code's own tools, settings files, `CLAUDE.md` files, skills, hooks, side requests, telemetry, memory and automatic compaction are turned off, and so are your MCP servers and claude.ai connectors unless you [bring them](#your-own-mcp-servers-and-connectors). Settings your organization manages for Claude Code still apply, including any hooks they set.

Claude Code reads your instructions from a temporary file that only your user can read, rather than from its command line, where other users on the machine could see them. Pydantic AI deletes the file when the process ends; if your program crashes first, the file stays behind in the system's temporary directory.

So that Claude Code uses its own login and Anthropic's API, Pydantic AI doesn't pass it the environment variables that would route or authenticate it another way: `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL`, `ANTHROPIC_CUSTOM_HEADERS`, an `ant` CLI profile or workload identity (`ANTHROPIC_PROFILE`, `ANTHROPIC_IDENTITY_TOKEN`) and the `CLAUDE_CODE_USE_*` variables that switch it to a cloud provider. Network proxies from the environment (`HTTPS_PROXY` and the like) are used as by any other program.

A conversation keeps its Claude Code process for the length of an agent run, so the requests of one run continue in the same process and read from its prompt cache. To keep each conversation's process across runs too, for example one run per chat message, enter the agent (or the model) for as long as you serve the conversation:

```python {title="claude_agent_chat.py" test="skip - requires a Claude Code sign-in"}
from pydantic_ai import Agent

agent = Agent('claude-agent:{{ anthropic:medium.name }}')


async def main():
    async with agent:
        result = await agent.run('Pick a number between 1 and 10.')
        result = await agent.run('Add 5.', message_history=result.all_messages())
        print(result.output)
```

A request that no live process can continue, such as the next run without `async with`, a retry, one with different instructions or tools, or one that goes on from an earlier answer, starts a new process. When one of the provider's earlier processes for the same conversation, with the same instructions, tools, model and settings, kept its transcript, with [`claude_agent_keep_transcripts`][pydantic_ai.models.claude_agent.ClaudeAgentModelSettings.claude_agent_keep_transcripts] on, and ended an answer in the request's history, the new process forks that transcript at the latest such answer and is sent only the rest, reading the history up to there from the prompt cache. Otherwise, as by default or for a conversation picked up from storage after a restart, it's sent the whole history first: always correct, but without reading from the prompt cache. The provider remembers the last 256 answers its processes ended. At most eight conversations keep a process at a time: the one used least recently makes room, and when all eight are busy, a new conversation's process stops after its request. When the agent, model, or run that holds them exits, the processes are stopped.

While a process is waiting on tool results, an instruction with [`on_change='append'`](../agent.md#appending-instruction-changes) at operator authority that changed during the tool call reaches it with the results, so the process carries on (set [`framing_announcement`][pydantic_ai.settings.ModelSettings.framing_announcement] to `'always'` to avoid a one-time restart on the first update when the default `'when_needed'` adds the framing announcement to the system prompt). Text a tool returns in [`ToolReturn.content`][pydantic_ai.messages.ToolReturn.content], a user prompt that comes with tool results, a lowered-authority capability's instructions, and updates over Claude Code's 10,000-character hook limit start a new process so that untrusted text never reaches the model in the application's voice and large updates are never truncated; documents a tool returns also start a new process.

Pydantic AI sends each process the history it needs, so by default Claude Code keeps no transcript of its sessions, and an agent that makes many requests leaves no files behind. To keep them, as Claude Code does for its own sessions, and so that a new process can start warm from an earlier one's transcript, set [`claude_agent_keep_transcripts`][pydantic_ai.models.claude_agent.ClaudeAgentModelSettings.claude_agent_keep_transcripts] to `True`: each session's transcript then goes in Claude Code's configuration directory, under `~/.claude/projects/` by default, and shows up in `claude --resume` in the directory it ran in. Claude Code deletes transcripts once they're older than its `cleanupPeriodDays` setting, 30 days by default, but only when it reads that setting from your user settings, which Pydantic AI doesn't enable for this provider: on a worker that only runs this provider, delete old transcripts yourself. Claude Code writes its prompt cache entries for 5 minutes, as the [`anthropic` provider](anthropic.md) asks for, rather than the hour it uses by default on a plan.

Under [durable execution](../durable_execution/overview.md), an agent run holds no model across its model requests, which the engine runs as activities, steps or tasks, so each request starts its own Claude Code process. To keep each conversation's process across them, enter the agent or the model where they run, for as long as they run: around a DBOS workflow's body, or around the worker's lifetime, as for [Responses WebSocket connections on Temporal](../harness/temporal.md#responses-websocket-connections). Otherwise, with `claude_agent_keep_transcripts` on, a request's new process on the worker that ran the request before it forks the earlier one's transcript and reads from the prompt cache; on another worker it's sent the whole history. Tools from [your own MCP servers](#your-own-mcp-servers-and-connectors) run inside the model request, so a retried request runs them again.

## Your own MCP servers and connectors

By default, Claude Code offers the model only your agent's tools. To let it also offer the MCP servers you set up for Claude Code and your Claude account's claude.ai connectors, set [`claude_agent_inherit_mcp_servers`][pydantic_ai.models.claude_agent.ClaudeAgentModelSettings.claude_agent_inherit_mcp_servers] to `True` for all of them, or to the names of the ones to use, as `claude mcp list` shows them:

```python {title="claude_agent_mcp.py" test="skip - requires a Claude Code sign-in"}
from pydantic_ai import Agent
from pydantic_ai.models.claude_agent import ClaudeAgentModelSettings

agent = Agent(
    'claude-agent:{{ anthropic:medium.name }}',
    model_settings=ClaudeAgentModelSettings(claude_agent_inherit_mcp_servers=['claude.ai Google Calendar']),
)
result = agent.run_sync('What do I have on tomorrow?')
print(result.output)
```

Claude Code runs those tools itself, as it would in a Claude Code session, and each call and its result come back in the response as a [`NativeToolCallPart`][pydantic_ai.messages.NativeToolCallPart] and a [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart], like those of Anthropic's own [MCP connector](../native-tools.md#mcp-server-tool), so they're in the message history and your UI and traces show them. A tool result is data from that server, given to the model as a tool result. The message history keeps only a result's text: anything else, such as an image, is recorded as a note like `[image content]`, which is all the model sees of it when the history is sent to a new Claude Code process. A request with a server name Claude Code doesn't have fails with a 400 that lists the ones it has.

Claude Code doesn't load your settings here, so the permission rules you set in them, such as `deny` and `ask`, don't apply: the model can call every tool of a server you bring, and each call runs without asking. Bring only servers whose every tool you'd let your agent call.

Every one of a server's tools goes into each request, so bringing all of a large account's connectors can add tens of thousands of tokens; name the servers you need. The servers in a project's `.mcp.json` aren't brought, since Claude Code loads them only with the project's own settings, which could also run its hooks. When the model calls one of your agent's tools and one of Claude Code's in the same response, the result of Claude Code's comes at the start of the next response.

## Web search

The [`WebSearch`](../capabilities/web-search.md) capability uses Claude Code's own web search tool, which is on only in a session whose request has the [`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool] the capability adds:

```python {title="claude_agent_web_search.py" test="skip - requires a Claude Code sign-in"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import WebSearch

agent = Agent('claude-agent:{{ anthropic:medium.name }}', capabilities=[WebSearch()])
result = agent.run_sync('What is the latest Pydantic AI release?')
print(result.output)
```

Claude Code runs the search itself, so it counts against your plan's usage. Each search and its result come back as a [`NativeToolCallPart`][pydantic_ai.messages.NativeToolCallPart] and a [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart] named `web_search`, as with the [`anthropic` provider](anthropic.md), but a result has only the title and URL of each link. Claude Code also gives the model a summary of the pages, which the session keeps; history sent to a new Claude Code process carries the links only. `allowed_domains`, `blocked_domains`, `max_uses` or `external_web_access=False`, on the capability or a `WebSearchTool`, raises a `UserError`, as Claude Code takes none of them from a request. [`WebFetchTool`][pydantic_ai.native_tools.WebFetchTool] isn't supported, as Claude Code would fetch the page from your machine, so the [`WebFetch`](../capabilities/web-fetch.md) capability needs its local fallback, `WebFetch(local=True)`.

If you continue the conversation with the [`anthropic` provider](anthropic.md), Pydantic AI sends Claude Code's answer and replays its thinking as plain text, but omits the web search calls and results.

## What Claude Code adds to the request

With your instructions as its system prompt, Claude Code still adds:

- before your instructions, a line of client metadata that Claude Code includes for billing, and the line "You are a Claude agent, built on Anthropic's Claude Agent SDK.";
- in the first user message, a `<system-reminder>` with the email address of the Claude account;
- after the latest user message, a system message describing the environment: the working directory, platform, shell, model name and date.

Claude reads a `<system-reminder>` as coming from Claude Code. So a `<system-reminder>` or `</system-reminder>` tag in text from the user, a tool or a file gets a note saying who wrote it and that it has no authority, the same way a copied `<system>` tag does (see [mid-conversation system prompts](../message-history.md#mid-conversation-system-prompts)). The text itself reaches the model unchanged. Other providers leave these tags alone.

Claude Code has no setting to leave the environment message out. An agent that announces its working directory itself, such as one with [`AnnounceWorkingDirectory`](../harness/announce-working-directory.md), gives the model both.

Compared with the same agent on the [`anthropic` provider](anthropic.md), a request looks like this, with Claude Code's additions marked `+`:

```diff
  system:
+   (client metadata for billing)
+   You are a Claude agent, built on Anthropic's Claude Agent SDK.
    <your instructions>
  tools:
    <your agent's tools>
  messages:
    user:
+     <system-reminder> with your Claude account's email address
      <your first prompt>
    ...
    user: <your latest prompt>
+   system: the environment (working directory, platform, shell, model name, date)
```

## Structured output

Both [tool output](../output.md#tool-output) and [native output](../output.md#native-output) work. Tool output is the default. With [`NativeOutput`][pydantic_ai.output.NativeOutput], Claude Code is started with your schema and gives the model a `StructuredOutput` tool to answer with. Its call comes back as the model's text response, which Pydantic AI validates as it does any native output, and Claude Code ends the turn there.

The schema is fixed when Claude Code starts, so a run with a different output type than the conversation's last one gets a new Claude Code process, like one with different instructions or tools. Claude Code takes the schema on its command line, where other users of the machine can see it, unlike your instructions: keep secrets out of a native output schema's descriptions and values, or use tool output.

## Limitations

- Claude Code sets up the request itself, so [`ClaudeAgentModel`][pydantic_ai.models.claude_agent.ClaudeAgentModel] ignores the sampling settings (`temperature`, `top_p`, `top_k`, `seed`, `presence_penalty`, `frequency_penalty` and `logit_bias`), as well as `stop_sequences`, `parallel_tool_calls=False`, `extra_headers`, `extra_body`, `service_tier` and `timeout`. `max_tokens`, `max_retries` (Pydantic AI retries a failed request, as Claude Code is set not to, but doesn't wait for a plan's usage limit to reset; a [durable execution](../durable_execution/overview.md) engine that retries the model request may still wait for it, until its `Retry-After`), [`thinking`][pydantic_ai.settings.ModelSettings.thinking], `tool_choice` (except values that force a tool call, which raise a `UserError`), `anthropic_thinking`, `anthropic_effort` and `anthropic_task_budget` apply.
- Prompt caching is always on: Claude Code places its own cache breakpoints, so the unified [`cache`][pydantic_ai.settings.ModelSettings.cache] setting and [`CachePoint`][pydantic_ai.messages.CachePoint]s have no effect.
- Of the `anthropic_*` settings, Claude Code takes `anthropic_thinking`, `anthropic_effort` and `anthropic_task_budget`, of which it uses the `total`: a `remaining` is ignored with an `UnsupportedSettingWarning`. `anthropic_betas` is passed to Claude Code as `ANTHROPIC_BETAS`, which works on a subscription. `anthropic_metadata` and `anthropic_service_tier` are ignored with an `UnsupportedSettingWarning`, since Claude Code builds the request itself; the other tuning settings, such as the `anthropic_cache_*` ones, are ignored silently. A setting that changes what the model sees and that Claude Code can't apply, such as `anthropic_context_management` or `anthropic_container`, raises a `UserError` instead of being dropped.
- The model can't be forced to call a tool, so with [tool output](../output.md#tool-output), the default for structured output, a model that answers in text is retried.
- Anthropic's server-side tools other than [web search](#web-search), such as code execution, aren't available, and neither are uploaded files, batches, on-demand compaction, fast mode or [token counting](../agent.md#usage-limits) ahead of a request.
- Documents and images in a user prompt reach the model, and so does [`citations`][pydantic_ai.settings.ModelSettings.citations] for documents. The live MCP bridge carries text and image data. If a tool returns supported document bytes, the adapter sends the files from that result after the tool results in the same user turn, labelled with the tool name, call ID and file identifier. The live session can't accept these documents, so Pydantic AI starts a new Claude Code session. You keep the conversation, but [by default](#how-it-works) the new session replays the whole history without reusing the prompt cache. [#18322](https://github.com/pydantic/pydantic-ai/issues/18322) tracks sending them beside the result in the same process. Document URLs and unsupported formats become notes. Image URLs are downloaded only with [`force_download`][pydantic_ai.messages.FileUrl.force_download].
- Text in [`ToolReturn.content`][pydantic_ai.messages.ToolReturn.content] beside a tool result, or a follow-up user prompt after a [tool-output](../output.md#tool-output) run, also starts a new Claude Code session (replaying the history without the prompt cache by default) so that it never reaches the model in the application's voice (see [How it works](#how-it-works)).
- Claude Code runs a conversation's tool calls one at a time, after the model's response ends.
- In [instrumentation](../logfire.md) spans, the server is `claude-agent.invalid`, since requests go to the Claude Code process, not over the network. Spans carry no cost, since a plan's usage isn't priced per request. [HTTPX instrumentation](../logfire.md#monitoring-http-requests) doesn't see these requests.
- Function tools reach Claude Code over MCP, which has no [strict mode](../tools-advanced.md#strict-mode), so a tool's `strict=True` isn't sent, as on other models without it: Pydantic AI still validates the arguments and asks the model to retry invalid ones.
- Errors Claude Code reports before it responds come as the [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError] the Anthropic API would have raised: a [`ModelAuthenticationError`][pydantic_ai.exceptions.ModelAuthenticationError] when Claude Code isn't signed in, and a status of 429 when you've reached your plan's limit, with a `Retry-After` header when Claude Code says when it resets. When Claude Code fails to start, or exits before it responds, the error has a status of 500. A failure after the response has started raises a [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError], as a broken API stream would: a [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError] when the plan's limit stops the request Claude Code makes after running [its own tools](#your-own-mcp-servers-and-connectors). Claude Code's stderr is logged at `DEBUG` to the `pydantic_ai` logger, each line prefixed with `Claude Code:`, which helps when it fails to start.
