# Pydantic AI vs Pi

Pi is a TypeScript coding agent from Earendil Works: a terminal agent you extend with hooks, skills and packages, or embed through `createAgentSession`. In Pydantic AI, a [coding agent](https://pydantic.dev/docs/ai/harness/coder/) is one [configuration](../capabilities/overview.md) of a general [`Agent`][pydantic_ai.Agent], and the [skills](https://pydantic.dev/docs/ai/harness/skills/), [sandbox](../workspace.md#supported-workspaces) and [sub-agents](https://pydantic.dev/docs/ai/harness/subagents/) are each a capability you can swap.

Pydantic AI is one part of a stack: the [Harness SDK](https://pydantic.dev/docs/ai/harness/) for capabilities and complete agents, [Pax](../harness/pax.md) to run any of your agents in a coding terminal, [Pydantic Evals](../evals.md) for evaluation, [Pydantic Graph](../graph.md) for graph-based workflows, [Pydantic Logfire](https://pydantic.dev/logfire) for observability, and [Pydantic](https://pydantic.dev/docs/validation/latest/get-started/) itself for validation. The tables below cover the whole of it.

**Already built on Pi?** The [`migrating-pi-to-pydantic-ai`](../framework-migration.md) skill ports an existing application to Pydantic AI one working path at a time, preserving behavior rather than translating API names.

## Framework

| | Pi | Pydantic AI and [Harness SDK](https://pydantic.dev/docs/ai/harness/) |
|---|---|---|
| Language | TypeScript | Python |
| License | MIT | MIT |
| Model providers | Many | [Many](../models/overview.md) |
| Extensibility | Extensions, skills, `pi install` | [Capabilities and toolsets](../extensibility.md); [120+ with the Harness SDK](https://pydantic.dev/docs/ai/harness/) |
| Harnesses | Pi itself; extend it or embed it | Built-in [`Coder`](https://pydantic.dev/docs/ai/harness/coder/) and [`Researcher`](https://pydantic.dev/docs/ai/harness/researcher/), or compose your own |
| Observability | Telemetry contract, no exporter | [OpenTelemetry](../logfire.md#using-opentelemetry), including [Pydantic Logfire](https://pydantic.dev/logfire) |
| Enterprise support | None documented | [For the framework itself](../enterprise-support.md), no platform required |
| Durable execution | Yes (experimental): [`pi-durable`](https://github.com/earendil-works/pi/tree/main/packages/durable) | [Ten integrations](../durable_execution/overview.md) |
| Interfaces | CLI, browser app (Pi Roam, experimental) | [Pax](../harness/pax.md) coding terminal (`pax --agent` runs yours), [legacy CLI](../cli.md) (`clai`), [web chat](../web.md), [AG-UI](../ui/ag-ui.md), [Vercel AI](../ui/vercel-ai.md), [ACP](https://pydantic.dev/docs/ai/harness/acp/) (experimental), [GitHub Agentic Workflows](https://pydantic.dev/docs/ai/harness/gh-aw/) |
| Realtime voice | No | [Realtime](../realtime/overview.md) |
| Evals | No | [Pydantic Evals](../evals.md) |
| Image generation | Yes, in [`codemode`](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/codemode.md#generate-images) | [Image Generation](../image-generation.md) |

## Features

| | Pi | Pydantic AI and [Harness SDK](https://pydantic.dev/docs/ai/harness/) |
|---|---|---|
| Multi-agent | No | [Sub-agents](https://pydantic.dev/docs/ai/harness/subagents/), [delegation](../multi-agent-applications.md), or [`pydantic-graph`](../graph.md) |
| Planning | No | [Planning](https://pydantic.dev/docs/ai/harness/planning/) |
| Skills | Yes | [Skills](https://pydantic.dev/docs/ai/harness/skills/) |
| Memory | No | [Memory](https://pydantic.dev/docs/ai/harness/memory/) |
| Compaction | Yes | [Compaction](../capabilities/compaction.md) |
| Guardrails | Yes (`tool_call` hook) | [Guardrails](https://pydantic.dev/docs/ai/harness/guardrails/) |
| Code sandboxes | No | [Your machine, SSH and 13 sandboxes](../workspace.md#supported-workspaces), with per-path [authority](../workspace-custom.md#path-authority) |
| Browser use | No | [Web & research](https://pydantic.dev/docs/ai/harness/#web--research), and [computer use](../harness/computer-use.md) on a desktop in 11 sandboxes |

## FAQ

**Can I build a coding agent like this in Python?** Yes. Give your agent the
[`Coder()`](https://pydantic.dev/docs/ai/harness/coder/) capability, or start from the harness
repository's [complete coding agent](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_harness/examples/coding_agent.py),
built from the pieces `Coder` puts together.

**Is there a terminal coding agent like Pi in Python?** Yes: [Pax](../harness/pax.md). It runs `Coder` by default, `pax --agent` runs your own agent, and a Pax plugin can be any Pydantic AI capability, so the same class serves your terminal and your production agent.

**Can I control which content my agent treats as instructions?** Yes. What a capability tells the model mid-conversation is a typed part that records who wrote it (you, your user, or nobody you trust), and Pydantic AI speaks it in the voice that authority allows; what a capability enqueues can be lowered, never raised, as it moves through a run. Tool results and fetched pages stay data on every provider, and text that imitates the framework's own frames is flagged to the model. A workspace's files carry your authority unless you mark them untrusted, path by path. See [Where the content came from](../capabilities/custom.md#where-the-content-came-from) for the source and authority table, [Capability parts](../message-history.md#capability-parts) for how they are stored, and [Marking who wrote the files](../workspace-custom.md#workspace-authority).

*Last checked: 2026-12-22*

## Sources

- [Pi coding agent documentation](https://github.com/earendil-works/pi/tree/main/packages/coding-agent)
- [Pi packages](https://github.com/earendil-works/pi/tree/main/packages)
- [Pi Roam](https://github.com/earendil-works/pi/blob/main/apps/roam/docs/pi-roam.md)
- [`pi-durable` README](https://github.com/earendil-works/pi/tree/main/packages/durable)
- [Pi codemode: generate images](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/codemode.md#generate-images)
