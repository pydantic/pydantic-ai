---
description: "Run the same Pydantic AI agent headless, in a terminal, behind a web UI or your own frontend, in an editor, over voice, or as a server for other agents."
---

# Interfaces

A Pydantic AI [agent](agent.md) is plain Python with no interface baked in: the same agent can run headless inside your backend, chat in a terminal, serve a web UI, power your own frontend, live inside an editor, answer to other agents, hold a spoken conversation, or work on a repository with nobody watching. Each surface has its own page:

| Surface | What it looks like | Where |
|---|---|---|
| **Your code** | `result = await agent.run('...')`, an ordinary awaitable in any Python function, with [typed output](output.md) | [Running agents](agent.md#running-agents) |
| **Terminal** | `pax` for a coding agent with plugins, sandboxes and sessions, `pax --agent mymodule:agent` for any agent you can import, headless with `pax -p "..."`; or `agent.to_cli_sync()` from your own code, which opens Pax when it is installed ([Custom agents](cli.md#custom-agents)) | [Pax](harness/pax.md) |
| **Web chat** | A built-in browser chat for any agent: `agent.to_web()`, or the deprecated `clai web` | [Web Chat UI](web.md) |
| **Your frontend** | Stream agent runs to your own UI over the [AG-UI](ui/ag-ui.md) or [Vercel AI](ui/vercel-ai.md) protocols, including Vercel's `useChat` React hooks | [UI Event Streams](ui/overview.md) |
| **Editors** | Serve an agent to Zed and other editors over the [Agent Client Protocol](https://agentclientprotocol.com) | [ACP](https://pydantic.dev/docs/ai/harness/acp/) |
| **Other agents** | Serve an agent to other agents over the Agent2Agent protocol, via the separate `fasta2a` package | [A2A](https://github.com/datalayer/fasta2a) |
| **Voice** | The same agent, tools, and observability over a live audio session; voice is just another frontend | [Realtime](realtime/overview.md) |
| **GitHub** | Run an agent on issues, pull requests or a schedule, sandboxed on a runner, writing back through safe outputs; the one surface with nobody at the other end | [GitHub Agentic Workflows](https://pydantic.dev/docs/ai/harness/gh-aw/) |

Because interfaces are separate from the agent, features work across all of them: [deferred tools and approval](deferred-tools.md#human-in-the-loop-tool-approval) surface wherever the agent runs (approval prompts in the CLI, approval UI events in your frontend), the same deployed agent can serve the web UI for your team and the AG-UI stream for your product at once, and a [realtime session](realtime/overview.md) can hand its history to a text run and back. Complete agents work everywhere too: [Pax](harness/pax.md) runs the [Harness](https://pydantic.dev/docs/ai/harness/)'s [Coder](https://pydantic.dev/docs/ai/harness/coder/) in your terminal, and `pax --agent mymodule:agent` runs yours in the same interface.
