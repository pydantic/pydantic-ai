---
description: "Find community capability packages for Pydantic AI, covering Agent Skills, SQL analytics and RAG."
---

# Third-Party Capabilities

[Capabilities](overview.md) are the recommended way for third-party packages to extend Pydantic AI, since they can bundle tools with hooks, instructions, and model settings. See [Extensibility](../extensibility.md) for the full ecosystem, including [third-party toolsets](../toolsets.md#third-party-toolsets) that can also be wrapped as capabilities.

Before reaching for a package here, check the [capability index](overview.md#available-capabilities), which covers Pydantic AI and [Pydantic AI Harness](../harness/index.md), the official capability SDK, including planning, compaction, sub-agents, guardrails, file system and shell access, and sandboxes. This page lists community packages for use cases those don't cover, or that build on them.

## Agent Skills

Pydantic AI Harness's [`Skills`](../harness/skills.md) turns each `SKILL.md` package in a workspace directory into an [on-demand capability](on-demand.md) that the model loads when it needs it. Building on `Skills`:

* [`pydantic-ai-skills`](https://github.com/DougTrajano/pydantic-ai-skills) by [Doug Trajano](https://github.com/DougTrajano) - `SkillsCapability` hands `SKILL.md` discovery, validation, and instruction rendering to `Skills` and adds what it leaves out. `read_skill_resource` and `run_skill_script` tools reach a loaded skill's bundled `references/`, `assets/`, and `scripts/` files, with `${SKILL_DIR}` placeholders substituted for real paths, and scripts run through a pluggable executor with container and virtual-filesystem sandboxes. Remote skill libraries come from `GitSkillsRegistry` and `S3SkillsRegistry`, and skills defined in Python can sit in the same catalog as `SKILL.md` skills.

## Data & Analytics {#data-analytics}

Capabilities for querying and analyzing structured data help agents answer questions over files and databases:

* [`pydantic-ai-chdb`](https://github.com/chdb-io/pydantic-ai-chdb) - `ChDBCapability` gives agents analytical SQL over local files (Parquet/CSV/JSON), object storage, and remote databases with [chDB](https://clickhouse.com/docs/en/chdb), the in-process ClickHouse engine — the engine itself needs no server or connection string to run (remote sources are reached via ClickHouse table functions, which take their own credentials). Registers `run_select_query` (read-only ClickHouse SQL with parameter binding), `list_databases`, `list_tables`, `describe_table`, `get_sample_data`, `list_functions`, and `attach_file` (opt-in writable sessions) tools plus schema-first instructions. Sessions default to the engine-level `readonly=2` setting with capped results, and typed engine errors are mapped to [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] so the model can correct its queries. Works with [agent specs](../agent-spec.md) out of the box, so it can be loaded via [`from_spec`][pydantic_ai.capabilities.AbstractCapability.from_spec] / [`Agent.from_spec`][pydantic_ai.agent.Agent.from_spec]. Also available as a lower-level [toolset](../toolsets.md) via [`ChDBCapability(...).get_toolset()`][pydantic_ai.capabilities.AbstractCapability.get_toolset].

## Retrieval & RAG {#retrieval-rag}

Pydantic AI demonstrates the retrieval pattern in the [RAG example](../examples/rag.md), where a search tool is registered against a vector database. The following community-developed packages provide reusable implementations of this pattern as capabilities, bundling retrieval tools with citation handling and instructions:

* [`haiku.rag`](https://github.com/ggozad/haiku.rag) - Local-first document RAG for Pydantic AI agents, backed by embedded [LanceDB](https://lancedb.com/) with no database server required. `RAGCapability` provides hybrid vector and full-text search, optional reranking, structure-aware context expansion, citations to page numbers and section headings, and model-written Python executed in a [Monty](https://github.com/pydantic/monty) sandbox over a virtual document filesystem, so a question that needs counting, aggregation or traversal across the corpus is answered by code the model writes, with search available from inside it. Each document's [`DoclingDocument`](https://docling-project.github.io/docling/concepts/docling_document/) structure is preserved, which is what the context expansion, the page and section citations and the sandbox's document filesystem resolve against. Retrieved figures are passed to vision-capable models as images, and with a multimodal embedder they share the text vector space, so a text query can retrieve a figure and an image can be the query. `EvidenceCompactionCapability` keeps multi-turn requests smaller by retaining previously cited evidence while replacing uncited earlier search results, and `CitationPolicyCapability` requires answers to explicitly declare whether, and by what, they are grounded. `RAGCapability` supports deferred loading and [agent specs](../agent-spec.md), so it can be loaded via [`from_spec`][pydantic_ai.capabilities.AbstractCapability.from_spec] / [`Agent.from_spec`][pydantic_ai.agent.Agent.from_spec]. The package also exposes lower-level [toolsets](../toolsets.md) through `create_search_toolset()` and `create_document_toolset()`.

## Workspaces

Pydantic AI Harness provides built-in workspace capabilities for Docker, Kubernetes, SSH, and cloud sandboxes. This community packages add support for additional runtimes implementing `WorkspaceBackend`:

- [`pydantic-ai-apple-container`](https://github.com/<your-username>/pydantic-ai-apple-container) - `AppleContainer` and `AppleContainerBackend` run isolated Linux micro-VMs on Apple Silicon (macOS 26+) via Apple's native [`container`](https://github.com/apple/container) CLI, giving agents hardware-isolated execution without Docker Desktop. Supports `shell=True` and `shell=False` execution, POSIX exit codes, environment variables, timeouts, output limits, and process-group cancellation that terminates foreground commands without disturbing detached background processes. Containers are tagged with `ai.pydantic.workspace=true` and validated by ID format so reattach and `destroy()` refuse to operate on unmanaged containers. Exposes `cpus`, `memory`, `working_dir`, and `allow_internet_access` (defaulting to `--network none`) configuration, works with agent specs via `from_spec` / `Agent.from_spec`, and passes the full `WorkspaceBackendSuite` conformance suite.

To add your package to this page, open a pull request.

To publish your own capability package, see [Publishing capabilities](custom.md#publishing-capabilities) and [Extensibility](../extensibility.md).
