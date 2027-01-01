---
description: "Install Pydantic AI with pip or uv on Python 3.11+, or install pydantic-ai-slim with only the optional extras for the model providers and integrations you use."
---

# Installation

Pydantic AI is available on PyPI as [`pydantic-ai`](https://pypi.org/project/pydantic-ai/) so installation is as simple as:

```bash
pip/uv-add pydantic-ai
```

(Requires Python 3.11+)

This installs the `pydantic_ai` package, core dependencies, and libraries required to use the OpenAI, Anthropic, and Google models, plus the [CLI](cli.md), [MCP](mcp/client.md), [Evals](evals.md), [Web UI](ui/overview.md), and [Logfire](logfire.md) integrations.
To use any other models or integrations, add the relevant extras to your install command, e.g. `pydantic-ai[bedrock,temporal]`. Alternatively, you can install the [`pydantic-ai-slim`](#slim-install) package with only the extras you need.

## Next steps

Build your first agent with the [Agents guide](agent.md), or start from one of the [examples](examples/setup.md).
To see what your agent does, run `uvx logfire-cli wizard --task pydantic-ai` once to [set up Pydantic Logfire](logfire.md#using-logfire), which has a [free tier](https://pydantic.dev/pricing/) (no credit card; sign up with just a GitHub account); you can [use it for local development](logfire.md#local-development) even if your team uses another tool in production.
To reach models from several providers with one API key, use the [Pydantic AI Gateway](gateway.md).
If a coding agent is building with you, install the [Pydantic AI skill](coding-agent-skills.md).
When you're ready to deploy, read [Going to Production](production.md).

## TLS certificates

Pydantic AI's own HTTP requests, and those of providers migrated to [`httpx2`](https://httpx2.pydantic.dev/), verify TLS certificates against the operating system trust store rather than shipping a `certifi` bundle.
Minimal container images and corporate proxies that rely on a private CA therefore need those certificates installed in the image (for example the `ca-certificates` package, plus your proxy's root CA).
Alternatively, pass such a provider an `httpx2.AsyncClient` you configured yourself through its `http_client` argument — see the [provider docs](models/overview.md) for the client each one accepts.
Providers whose SDKs still use legacy `httpx` (such as Groq and Cohere) keep its `certifi`-based verification and take a legacy `httpx.AsyncClient` instead.

## Package metadata

`pydantic_ai` and some of its dependencies, such as `httpx2` and `genai-prices`, read their installed package metadata when they're imported.
Packaging that removes the `*.dist-info` directories to make a bundle smaller, such as the `slim: true` option of the Serverless Framework's `serverless-python-requirements` plugin for AWS Lambda, makes `import pydantic_ai` fail with `PackageNotFoundError: No package metadata was found for ...`.
Keep the `*.dist-info` directories in the bundle, for example with `slim: false`.

## Running Examples

We distribute the [`pydantic_ai_examples`](https://github.com/pydantic/pydantic-ai/tree/main/examples/pydantic_ai_examples) directory as a separate PyPI package ([`pydantic-ai-examples`](https://pypi.org/project/pydantic-ai-examples/)) to make examples extremely easy to customize and run.

To install examples, use the `examples` optional group:

```bash
pip/uv-add "pydantic-ai[examples]"
```

To run the examples, follow instructions in the [examples docs](examples/setup.md).

## Slim Install

If you know which model you're going to use and want to avoid installing superfluous packages, you can use the [`pydantic-ai-slim`](https://pypi.org/project/pydantic-ai-slim/) package.
For example, if you're using just [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel], you would run:

```bash
pip/uv-add "pydantic-ai-slim[openai]"
```

`pydantic-ai-slim` has the following optional groups:

* `logfire` — installs [Pydantic Logfire](logfire.md) dependency `logfire` [PyPI ↗](https://pypi.org/project/logfire){:target="_blank"}
* `evals` — installs [Pydantic Evals](evals.md) dependency `pydantic-evals` [PyPI ↗](https://pypi.org/project/pydantic-evals){:target="_blank"}
* `openai` — installs [OpenAI Model](models/openai.md) dependency `openai` [PyPI ↗](https://pypi.org/project/openai){:target="_blank"}
* `google` — installs [Google Model](models/google.md) dependency `google-genai` [PyPI ↗](https://pypi.org/project/google-genai){:target="_blank"}
* `anthropic` — installs [Anthropic Model](models/anthropic.md) dependency `anthropic` [PyPI ↗](https://pypi.org/project/anthropic){:target="_blank"}
* `claude-agent` — installs [Claude Agent](models/claude-agent.md) dependencies `anthropic` [PyPI ↗](https://pypi.org/project/anthropic){:target="_blank"}, `claude-agent-sdk` [PyPI ↗](https://pypi.org/project/claude-agent-sdk){:target="_blank"} and `mcp` [PyPI ↗](https://pypi.org/project/mcp){:target="_blank"}
* `groq` — installs [Groq Model](models/groq.md) dependency `groq` [PyPI ↗](https://pypi.org/project/groq){:target="_blank"}
* `mistral` — installs [Mistral Model](models/mistral.md) dependency `mistralai` [PyPI ↗](https://pypi.org/project/mistralai){:target="_blank"}
* `cohere` - installs [Cohere Model](models/cohere.md) dependency `cohere` [PyPI ↗](https://pypi.org/project/cohere){:target="_blank"}
* `bedrock` - installs [Bedrock Model](models/bedrock.md) dependency `boto3` [PyPI ↗](https://pypi.org/project/boto3){:target="_blank"}
* `bedrock-mantle` - installs [Bedrock Mantle Model](models/bedrock.md#bedrock-mantle) dependencies `openai` [PyPI ↗](https://pypi.org/project/openai){:target="_blank"} and `botocore` [PyPI ↗](https://pypi.org/project/botocore){:target="_blank"}
* `xai` - installs [xAI Model](models/xai.md) dependency `xai-sdk` [PyPI ↗](https://pypi.org/project/xai-sdk){:target="_blank"}
* `openrouter` - installs the [OpenRouter](models/openrouter.md) dependency `openai` [PyPI ↗](https://pypi.org/project/openai){:target="_blank"}
* `zai` - installs the [Z.AI](models/zai.md) dependency `openai` [PyPI ↗](https://pypi.org/project/openai){:target="_blank"}
* `snowflake` - installs the [Snowflake Cortex](models/snowflake.md) dependency `openai` [PyPI ↗](https://pypi.org/project/openai){:target="_blank"}
* `crusoe` - installs the [Crusoe](models/crusoe.md) dependency `openai` [PyPI ↗](https://pypi.org/project/openai){:target="_blank"}
* `cerebras` - installs the [Cerebras](models/cerebras.md) dependency `openai` [PyPI ↗](https://pypi.org/project/openai){:target="_blank"}
* `typesafe` - installs the [TypeSafe (Jev)](models/typesafe.md) dependency `typesafe-sdk` [PyPI ↗](https://pypi.org/project/typesafe-sdk){:target="_blank"}
* `huggingface` - installs [Hugging Face Model](models/huggingface.md) dependency `huggingface-hub` [PyPI ↗](https://pypi.org/project/huggingface-hub){:target="_blank"}
* `fishaudio-agents-realtime` - installs [Fish Audio Hosted Voice Agents](realtime/fishaudio.md) dependency `livekit` [PyPI ↗](https://pypi.org/project/livekit){:target="_blank"}
* `sentence-transformers` - installs [Sentence Transformers Embedding Model](embeddings.md#sentence-transformers-local) dependency `sentence-transformers` [PyPI ↗](https://pypi.org/project/sentence-transformers){:target="_blank"}
* `voyageai` - installs [VoyageAI Embedding Model](embeddings.md#voyageai) dependency `voyageai` [PyPI ↗](https://pypi.org/project/voyageai){:target="_blank"}
* `duckduckgo` - installs [DuckDuckGo Search Tool](common-tools.md#duckduckgo-search-tool) dependency `ddgs` [PyPI ↗](https://pypi.org/project/ddgs){:target="_blank"}
* `tavily` - installs [Tavily Search Tool](common-tools.md#tavily-search-tool) dependency `tavily-python` [PyPI ↗](https://pypi.org/project/tavily-python){:target="_blank"}
* `exa` - installs [Exa Search Tool](common-tools.md#exa-search-tool) dependency `exa-py` [PyPI ↗](https://pypi.org/project/exa-py){:target="_blank"}
* `web-fetch` - installs [Web Fetch Tool](common-tools.md#web-fetch-tool) dependency `markdownify` [PyPI ↗](https://pypi.org/project/markdownify){:target="_blank"}
* `cli` - installs [CLI](cli.md) dependencies `rich` [PyPI ↗](https://pypi.org/project/rich){:target="_blank"}, `prompt-toolkit` [PyPI ↗](https://pypi.org/project/prompt-toolkit){:target="_blank"}, `argcomplete` [PyPI ↗](https://pypi.org/project/argcomplete){:target="_blank"}, `pyperclip` [PyPI ↗](https://pypi.org/project/pyperclip){:target="_blank"}, and `pyyaml` [PyPI ↗](https://pypi.org/project/PyYAML){:target="_blank"}
* `realtime` - installs [Realtime (speech-to-speech)](realtime/overview.md) dependency `websockets` [PyPI ↗](https://pypi.org/project/websockets){:target="_blank"}
* `openai-realtime` - installs the [OpenAI realtime models](realtime/openai.md) dependencies `openai` [PyPI ↗](https://pypi.org/project/openai){:target="_blank"} and `websockets` [PyPI ↗](https://pypi.org/project/websockets){:target="_blank"}
* `google-realtime` - installs the [Gemini Live model](realtime/gemini.md) dependencies `google-genai` [PyPI ↗](https://pypi.org/project/google-genai){:target="_blank"} and `websockets` [PyPI ↗](https://pypi.org/project/websockets){:target="_blank"}
* `xai-realtime` - installs the [xAI Grok Voice model](realtime/xai.md) dependencies `xai-sdk` [PyPI ↗](https://pypi.org/project/xai-sdk){:target="_blank"}, `openai` [PyPI ↗](https://pypi.org/project/openai){:target="_blank"}, and `websockets` [PyPI ↗](https://pypi.org/project/websockets){:target="_blank"}
* `elevenlabs-agents-realtime` - installs the [ElevenLabs Agents model](realtime/elevenlabs.md#elevenlabs-agents) dependency `websockets` [PyPI ↗](https://pypi.org/project/websockets){:target="_blank"}
* `elevenlabs-realtime` - installs the [Eleven Realtime model](realtime/elevenlabs.md#eleven-realtime) dependencies `openai` [PyPI ↗](https://pypi.org/project/openai){:target="_blank"} and `websockets` [PyPI ↗](https://pypi.org/project/websockets){:target="_blank"}
* `mcp` - installs [MCP](mcp/client.md) dependency `fastmcp-slim[client]` [PyPI ↗](https://pypi.org/project/fastmcp-slim){:target="_blank"}
* `mcp-tasks` - installs the [MCP](mcp/client.md) FastMCP 4 tasks extension (`use_task=True`) dependency `fastmcp-tasks` [PyPI ↗](https://pypi.org/project/fastmcp-tasks){:target="_blank"}
* `mcp-skills` - installs what [MCP server skills](capabilities/mcp.md#server-skills) need: FastMCP 4.1.2 or later and `pyyaml` [PyPI ↗](https://pypi.org/project/PyYAML){:target="_blank"}
* `ui` - installs [UI Event Streams](ui/overview.md) dependency `starlette` [PyPI ↗](https://pypi.org/project/starlette){:target="_blank"}
* `web` - installs [Web UI](ui/overview.md) dependencies `starlette` [PyPI ↗](https://pypi.org/project/starlette){:target="_blank"} and `uvicorn` [PyPI ↗](https://pypi.org/project/uvicorn){:target="_blank"}
* `ag-ui` - installs [AG-UI Event Stream Protocol](ui/ag-ui.md) dependencies `ag-ui-protocol` [PyPI ↗](https://pypi.org/project/ag-ui-protocol){:target="_blank"} and `starlette` [PyPI ↗](https://pypi.org/project/starlette){:target="_blank"}
* `retries` - installs [transport retries](retries.md#transport-retries) dependency `tenacity` [PyPI ↗](https://pypi.org/project/tenacity){:target="_blank"}, plus legacy `httpx` [PyPI ↗](https://pypi.org/project/httpx){:target="_blank"} support until Pydantic AI v3
* `temporal` - installs [Temporal Durable Execution](harness/temporal.md) dependency `temporalio` [PyPI ↗](https://pypi.org/project/temporalio){:target="_blank"}
* `dbos` - installs [DBOS Durable Execution](harness/dbos.md) dependency `dbos` [PyPI ↗](https://pypi.org/project/dbos){:target="_blank"}
* `prefect` - installs [Prefect Durable Execution](harness/prefect.md) dependency `prefect` [PyPI ↗](https://pypi.org/project/prefect){:target="_blank"}
* `hatchet` - installs [Hatchet Durable Execution](durable_execution/hatchet.md) dependency `hatchet-sdk` [PyPI ↗](https://pypi.org/project/hatchet-sdk){:target="_blank"}
* `spec` - installs [AgentSpec](agent-spec.md) dependencies `pyyaml` [PyPI ↗](https://pypi.org/project/PyYAML){:target="_blank"} and `pydantic-handlebars` [PyPI ↗](https://pypi.org/project/pydantic-handlebars){:target="_blank"}
* `jsonschema` - installs the [`StructuredDict(validate=True)`](output.md#structured-dict) dependency `jsonschema` [PyPI ↗](https://pypi.org/project/jsonschema){:target="_blank"}

You can also install dependencies for multiple models and use cases, for example:

```bash
pip/uv-add "pydantic-ai-slim[openai,google,logfire]"
```

With Pydantic AI installed, build your first agent with the [Agents guide](agent.md).
