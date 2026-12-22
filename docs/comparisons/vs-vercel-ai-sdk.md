# Pydantic AI vs Vercel AI SDK

The Vercel AI SDK adds model calls, tool loops and streaming chat to a TypeScript app, with `useChat` hooks and a broad provider registry; [Eve](https://eve.dev), a separate Apache-2.0 package, adds an agent harness on top. Pydantic AI is the Python back end for that UI: a typed [`Agent`][pydantic_ai.Agent], the [Harness SDK](https://pydantic.dev/docs/ai/harness/), and a [Vercel AI stream adapter](../ui/vercel-ai.md) so `useChat` renders our agents.

Pydantic AI is one part of a stack: the [Harness SDK](https://pydantic.dev/docs/ai/harness/) for capabilities and complete agents, [Pax](../harness/pax.md) to run any of your agents in a coding terminal, [Pydantic Evals](../evals.md) for evaluation, [Pydantic Graph](../graph.md) for graph-based workflows, [Pydantic Logfire](https://pydantic.dev/logfire) for observability, and [Pydantic](https://pydantic.dev/docs/validation/latest/get-started/) itself for validation. The tables below cover the whole of it.

**Already built on the Vercel AI SDK?** The [`migrating-vercel-ai-sdk-and-eve-to-pydantic-ai`](../framework-migration.md) skill ports an existing application to Pydantic AI one working path at a time, preserving behavior rather than translating API names.

## Framework

| | Vercel AI SDK | Pydantic AI and [Harness SDK](https://pydantic.dev/docs/ai/harness/) |
|---|---|---|
| Language | TypeScript | Python |
| License | Apache-2.0 | MIT |
| Model providers | Many | [Many](../models/overview.md) |
| Extensibility | Middleware, tools | [Capabilities and toolsets](../extensibility.md); [120+ with the Harness SDK](https://pydantic.dev/docs/ai/harness/) |
| Harnesses | [Eve](https://eve.dev), a separate package; adapters drive external harnesses | Built-in [`Coder`](https://pydantic.dev/docs/ai/harness/coder/) and [`Researcher`](https://pydantic.dev/docs/ai/harness/researcher/), or compose your own |
| Observability | OpenTelemetry | [OpenTelemetry](../logfire.md#using-opentelemetry), including [Pydantic Logfire](https://pydantic.dev/logfire) |
| Enterprise support | None documented for the AI SDK; [Vercel Enterprise](https://vercel.com/enterprise) for the platform | [For the framework itself](../enterprise-support.md), no platform required |
| Durable execution | Yes | [Ten integrations](../durable_execution/overview.md) |
| Interfaces | React chat UI, stream protocol, GitHub Action | [Pax](../harness/pax.md) coding terminal (`pax --agent` runs yours), [legacy CLI](../cli.md) (`clai`), [web chat](../web.md), [AG-UI](../ui/ag-ui.md), [Vercel AI](../ui/vercel-ai.md), [ACP](https://pydantic.dev/docs/ai/harness/acp/) (experimental), [GitHub Agentic Workflows](https://pydantic.dev/docs/ai/harness/gh-aw/) |
| Realtime voice | Yes (experimental) | [Realtime](../realtime/overview.md) |
| Evals | Yes (Eve) | [Pydantic Evals](../evals.md) |
| Image generation | Yes | [Image Generation](../image-generation.md) |

## Features

| | Vercel AI SDK | Pydantic AI and [Harness SDK](https://pydantic.dev/docs/ai/harness/) |
|---|---|---|
| Multi-agent | Yes (Eve) | [Sub-agents](https://pydantic.dev/docs/ai/harness/subagents/), [delegation](../multi-agent-applications.md), or [`pydantic-graph`](../graph.md) |
| Planning | Yes (Eve) | [Planning](https://pydantic.dev/docs/ai/harness/planning/) |
| Skills | Yes (Eve); provider-hosted in the SDK | [Skills](https://pydantic.dev/docs/ai/harness/skills/) |
| Memory | Yes (Eve) | [Memory](https://pydantic.dev/docs/ai/harness/memory/) |
| Compaction | Yes (Eve); `pruneMessages` in the SDK | [Compaction](../capabilities/compaction.md) |
| Guardrails | Yes | [Guardrails](https://pydantic.dev/docs/ai/harness/guardrails/) |
| Code sandboxes | Yes (experimental) | [Your machine, SSH and 13 sandboxes](../workspace.md#supported-workspaces), with per-path [authority](../workspace-custom.md#path-authority) |
| Browser use | No | [Web & research](https://pydantic.dev/docs/ai/harness/#web--research), and [computer use](../harness/computer-use.md) on a desktop in 11 sandboxes |

## Using them together

These are not exclusive. Keep your Vercel AI SDK frontend and run a Pydantic AI backend behind it: [`VercelAIAdapter`](../ui/vercel-ai.md) speaks the Vercel AI Data Stream Protocol, so `useChat` and AI Elements render a Python agent's runs without frontend changes. [AG-UI](../ui/ag-ui.md) is the same deal for any AG-UI frontend.

*Last checked: 2026-09-24*

## Sources

- [Vercel AI SDK introduction](https://ai-sdk.dev/docs/introduction)
- [Vercel AI SDK agents documentation](https://ai-sdk.dev/docs/agents/overview)
- [Eve](https://eve.dev)
- [Eve evals](https://github.com/vercel/eve/blob/main/docs/evals/index.mdx)
- [Eve memory](https://github.com/vercel/eve/blob/main/docs/memory/index.mdx)
