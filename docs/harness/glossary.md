---
title: Glossary
description: "The terms the Pydantic AI Harness and Pax docs use: which ones they expect you to know, and what the others mean."
---

# Glossary

The Harness and [Pax](pax.md) docs use one word for each idea. This page lists the words they expect you to know and defines the rest.

## Terms we expect you to know

Agent, tool, model, prompt, context window, token, [MCP](../mcp/overview.md), skill, hook, sandbox, and Git worktree mean what they mean elsewhere. Where Pydantic AI narrows one of them, the table below says how.

## Terms we define

| Term | Meaning |
|---|---|
| Capability | A reusable piece of agent behaviour (tools, instructions, hooks or settings) you add with `Agent(capabilities=[...])`. See [Capabilities](../capabilities/overview.md). |
| Harness | The capabilities around a model that let it do long-running work. Pydantic AI Harness is the package of them; [`Coder`](coder.md) and [`Researcher`](researcher.md) are ready-made harnesses built from them. |
| Pax, plugin | Pax is the terminal coding agent built on the Harness. Its plugins turn Harness capabilities on and add commands and settings around them; a plugin and the capability behind it share a name where they can (`ask_user` and `AskUser`). |
| Workspace | Where the agent's files and commands live: your machine with `LocalWorkspace`, a container, or a remote machine. See [Workspaces](index.md#workspaces). Pax's `/workspace` starts a new conversation in one. |
| Working directory | The directory inside a workspace where tools start. It is not the workspace. Pax's web `/cd` starts a new session in another one. |
| Sandbox | A workspace isolated from your machine, such as [E2B](e2b-sandbox.md), [Modal](modal-sandbox.md) or [Daytona](daytona-sandbox.md). [Bubblewrap](bubblewrap-sandbox.md) only keeps a trusted agent inside its directory; it is not a security boundary. |
| Interpreter | [Code Mode](code-mode.md) runs model-written Python in the Monty interpreter, in the agent's process unless you point it at a remote one. It is not a sandbox workspace. |
| Authority | How far the model trusts content, by who wrote it: `'operator'` (the application's), `'user'` (the user's) or `'none'` (data, such as a tool's output or someone else's file). Pax's `/trust` sets the authority of the folder a session works in. |
| Sub-agent | Another agent the parent hands a task to, in its own run that never sees the parent's conversation. See [Sub-agents](subagents.md). |
| Delegate, task | The parent delegates a task to a sub-agent with the `delegate_task` tool. A background task keeps running while the parent continues; Pax lists them under `/tasks`. |
| Plan, plan mode | A plan is the todo list [`Planning`](planning.md) keeps. [Plan mode](plan-mode.md) is a read-only phase in which the agent writes a plan, in `Planning` when it has it, for you to approve before it changes anything. |
| Compaction | Shrinking the message history to fit the context window, by summarising or dropping old messages. See [Compaction Strategies](compaction.md). |
| Conversation, session | A conversation is the message history of one or more runs, kept by a [Conversation Store](conversation-store.md) and searched with [Conversation Search](conversation-search.md). A Pax session is one conversation open in Pax; `/resume` reopens one. |
| Hook | In Pydantic AI, a Python callback on a step of the agent loop. See [Hooks](../hooks.md). Pax's `hooks` plugin runs commands instead, before and after tool calls and as a turn starts and ends. |
| Deferred tool | A tool call the run stops on, to be approved or answered outside it and then resumed. See [Deferred Tools](../deferred-tools.md). |
| Durable execution | Running an agent so it survives a crash or restart and continues from its last completed step. See [Durable Execution](../durable_execution/overview.md). |
| Peer | Another agent session an agent can message without controlling its run. See [Peers](peers.md). |
