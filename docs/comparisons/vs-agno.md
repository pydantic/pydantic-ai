# Pydantic AI vs Agno

Agno is a Python agent framework that optimizes for breadth: a very large tool catalogue, teams, step workflows, and AgentOS to run and watch them. Pydantic AI gives you that breadth on a typed core with strict Pydantic validation: [capabilities](../capabilities/overview.md) and the [Harness SDK](https://pydantic.dev/docs/ai/harness/) for the batteries, [sub-agents](https://pydantic.dev/docs/ai/harness/subagents/) for teams, [`pydantic-graph`](../graph.md) for workflows, and [Pydantic Logfire](https://pydantic.dev/logfire) to run and watch them.

Pydantic AI is one part of a stack: the [Harness SDK](https://pydantic.dev/docs/ai/harness/) for capabilities and complete agents, [Pax](../harness/pax.md) to run any of your agents in a coding terminal, [Pydantic Evals](../evals.md) for evaluation, [Pydantic Graph](../graph.md) for graph-based workflows, [Pydantic Logfire](https://pydantic.dev/logfire) for observability, and [Pydantic](https://pydantic.dev/docs/validation/latest/get-started/) itself for validation. The tables below cover the whole of it.

**Already built on Agno?** The [`migrating-agno-to-pydantic-ai`](../framework-migration.md) skill ports an existing application to Pydantic AI one working path at a time, preserving behavior rather than translating API names.

## Framework

| | Agno | Pydantic AI and [Harness SDK](https://pydantic.dev/docs/ai/harness/) |
|---|---|---|
| Language | Python | Python |
| License | Apache-2.0 | MIT |
| Model providers | Many | [Many](../models/overview.md) |
| Extensibility | Tools, toolkits | [Capabilities and toolsets](../extensibility.md); [120+ with the Harness SDK](https://pydantic.dev/docs/ai/harness/) |
| Harnesses | Build your own | Built-in [`Coder`](https://pydantic.dev/docs/ai/harness/coder/) and [`Researcher`](https://pydantic.dev/docs/ai/harness/researcher/), or compose your own |
| Observability | OpenTelemetry | [OpenTelemetry](../logfire.md#using-opentelemetry), including [Pydantic Logfire](https://pydantic.dev/logfire) |
| Enterprise support | With an [Agno platform plan](https://www.agno.com/pricing) | [For the framework itself](../enterprise-support.md), no platform required |
| Durable execution | Yes | [Ten integrations](../durable_execution/overview.md) |
| Interfaces | AG-UI, A2A, chat platforms | [Pax](../harness/pax.md) coding terminal (`pax --agent` runs yours), [legacy CLI](../cli.md) (`clai`), [web chat](../web.md), [AG-UI](../ui/ag-ui.md), [Vercel AI](../ui/vercel-ai.md), [ACP](https://pydantic.dev/docs/ai/harness/acp/) (experimental), [GitHub Agentic Workflows](https://pydantic.dev/docs/ai/harness/gh-aw/) |
| Realtime voice | No | [Realtime](../realtime/overview.md) |
| Evals | Yes | [Pydantic Evals](../evals.md) |
| Image generation | Yes | [Image Generation](../image-generation.md) |

## Features

| | Agno | Pydantic AI and [Harness SDK](https://pydantic.dev/docs/ai/harness/) |
|---|---|---|
| Multi-agent | Yes | [Sub-agents](https://pydantic.dev/docs/ai/harness/subagents/), [delegation](../multi-agent-applications.md), or [`pydantic-graph`](../graph.md) |
| Planning | Task mode for teams; goal and plan tracking for agents with [session context](https://docs.agno.com/learning/stores/session-context#planning-mode) | [Planning](https://pydantic.dev/docs/ai/harness/planning/) |
| Skills | Yes | [Skills](https://pydantic.dev/docs/ai/harness/skills/) |
| Memory | Yes | [Memory](https://pydantic.dev/docs/ai/harness/memory/) |
| Compaction | Opt-in [compaction](https://github.com/agno-agi/agno/blob/v3.3.7/libs/agno/agno/compaction/compaction.py) that keeps recent runs, summarizes older messages and archives them for search; history window, session summaries | [Compaction](../capabilities/compaction.md) |
| Guardrails | Yes | [Guardrails](https://pydantic.dev/docs/ai/harness/guardrails/) |
| Code sandboxes | Yes | [Your machine, SSH and 14 sandboxes](../workspace.md#supported-workspaces), with per-path [authority](../workspace-custom.md#path-authority) |
| Browser use | Yes | [Web & research](https://pydantic.dev/docs/ai/harness/#web--research), and [computer use](../harness/computer-use.md) on a desktop in 11 sandboxes |

*Last checked: 2026-12-22*

## Sources

- [Agno documentation](https://docs.agno.com/introduction)
- [AgentOS documentation](https://docs.agno.com/agent-os/introduction)
- [Agno session context: planning mode](https://docs.agno.com/learning/stores/session-context#planning-mode)
