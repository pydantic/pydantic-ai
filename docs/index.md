---
title: Pydantic AI
hideTitle: true
description: "How Python does AI: agents, realtime voice, image generation, embeddings. Every model, every interface, typed end to end."
---

<div style="text-align: center">
  <img class="off-glb only-dark" src="./img/pydantic-ai-dark.svg" alt="Pydantic AI" />
</div>
<div style="text-align: center">
  <img class="off-glb only-light" src="./img/pydantic-ai-light.svg" alt="Pydantic AI" />
</div>
<p style="text-align: center">
  <em>How Python does AI</em>
</p>
<p style="text-align: center">
  <a href="https://github.com/pydantic/pydantic-ai/actions/workflows/ci.yml?query=branch%3Amain">
    <img src="https://github.com/pydantic/pydantic-ai/actions/workflows/ci.yml/badge.svg?event=push" alt="CI" />
  </a>
  <img src="https://img.shields.io/badge/coverage-100%25-brightgreen.svg" alt="Coverage" />
  <a href="https://pypi.python.org/pypi/pydantic-ai">
    <img src="https://img.shields.io/pypi/v/pydantic-ai.svg" alt="PyPI" />
  </a>
  <a href="https://github.com/pydantic/pydantic-ai">
    <img src="https://img.shields.io/pypi/pyversions/pydantic-ai.svg" alt="versions" />
  </a>
  <a href="https://github.com/pydantic/pydantic-ai/blob/main/LICENSE">
    <img src="https://img.shields.io/github/license/pydantic/pydantic-ai.svg" alt="license" />
  </a>
  <a href="https://logfire.pydantic.dev/docs/join-slack/">
    <img src="https://img.shields.io/badge/Slack-Join%20Slack-4A154B?logo=slack" alt="Join Slack" />
  </a>
</p>

<p style="text-align: center; font-size: 1.15em">
  Agents, realtime voice, image generation, embeddings. Every model, every interface, typed end to end.
</p>

**Pydantic AI** is the Python AI SDK: a typed, [extensible](extensibility.md) agent loop with [every model](models/overview.md) a string swap away, and [another one to fall back to](capabilities/model-fallback.md) when a provider fails. The same agent [runs everywhere you need it](interfaces.md): behind a [web frontend](ui/overview.md), in the [terminal](harness/pax.md), on a [voice call](realtime/overview.md), on a [durable background queue](durable_execution/overview.md), in [GitHub Actions](https://pydantic.dev/docs/ai/harness/gh-aw/), or as a plain object you call [`run()`](agent.md#running-agents) on. [Image generation](image-generation.md) and [embeddings](embeddings.md) come in the same box.

**[Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/)** is the SDK for agents that take on complex, long-running work, like fixing a codebase or researching a question for hours: everything they need, snapped on as [capabilities](capabilities/overview.md), from [memory](https://pydantic.dev/docs/ai/harness/memory/), [guardrails](https://pydantic.dev/docs/ai/harness/guardrails/), and [sub-agents](https://pydantic.dev/docs/ai/harness/subagents/) to [planning](https://pydantic.dev/docs/ai/harness/planning/), [context management](https://pydantic.dev/docs/ai/harness/compaction/), and [persistence](persistence.md), up to a complete [coding agent](https://pydantic.dev/docs/ai/harness/coder/).

[Pydantic Evals](evals.md) grades an agent's final outputs and [tool-call trajectories](evals/evaluators/agentic.md), on datasets or [live production traffic](evals/online-evaluation.md), and [Pydantic Graph](graph.md) gives you typed control flow when one agent loop is not enough. Both are separate open-source packages, and so are [genai-prices](https://github.com/pydantic/genai-prices), which keeps model pricing current, and [Monty](https://github.com/pydantic/monty), the sandboxed Python interpreter that runs model-written code.

[Pydantic Logfire](https://pydantic.dev/logfire) is the AI engineering platform that sees your whole app, not just the LLM calls, and the [Pydantic AI Gateway](gateway.md) is one key for every model with real-time cost monitoring and budget control; our [instrumentation](logfire.md) is plain OpenTelemetry, so any backend you already run works.

[The Pydantic Stack](stack.md) lists every piece, what it is, and how you install it or sign up for it.

!!! tip "Choosing a model"
    Use the [Pydantic AI Model Registry](https://pydantic.dev/models/) to choose a model: every model Pydantic AI can use, with prices, benchmark scores and a [model selector](https://pydantic.dev/models/select/) that recommends models for your agent. Don't let your coding agent choose from memory. Its training data is months old, so it suggests old models, which usually cost more and are less capable than the newer models that replaced them. It also knows more about its own developer's models than anyone else's, so it leans towards them. See [Choosing a model](models/overview.md#choosing-a-model).

## What are you building?

From simple typed data extraction to complex, long-running multi-agent collaboration, Pydantic AI and [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/) have got you covered.

=== "Coding agent" {#coding-agent}

    A complete coding agent in your terminal: workspace-rooted [file access](https://pydantic.dev/docs/ai/harness/filesystem/), allowlisted [shell](https://pydantic.dev/docs/ai/harness/shell/), [repo orientation](https://pydantic.dev/docs/ai/harness/repo-context/), [planning](https://pydantic.dev/docs/ai/harness/planning/), and [context management](https://pydantic.dev/docs/ai/harness/compaction/) that survives long sessions. Here with [web search](capabilities/web-search.md) and a second-opinion [advisor](https://pydantic.dev/docs/ai/harness/advisor/) snapped on alongside:

    ```bash
    pip/uv-add pydantic-ai "pydantic-ai-harness[coder]"
    ```

    ```python {test="skip - uses Coder from pydantic-ai-harness and opens an interactive CLI" lint="skip"}
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import LocalWorkspace, WebSearch
    from pydantic_ai_harness import Advisor, Coder

    agent = Agent(
        '{{ anthropic:xlarge }}',
        capabilities=[
            LocalWorkspace('.'),  # or a sandbox: DockerContainer(), E2BSandbox(), ModalSandbox(), ...
            Coder(),  # files, shell, repo context, sub-agents, context management
            WebSearch(),  # look up docs and error messages on the web
            Advisor('{{ openai:medium }}'),  # a second opinion from another model when stuck
        ],
    )
    agent.to_cli_sync()
    ```

    The agent needs a workspace: without one a run fails at its start. `LocalWorkspace` works in a directory on this
    machine; swap it for any of the [supported workspaces](workspace.md#supported-workspaces), from a local Docker
    container or micro-VM to a Modal, E2B, Daytona or Render sandbox, and the agent's commands run there instead.

    [`Coder`](https://pydantic.dev/docs/ai/harness/coder/) is a regular [combined capability](capabilities/custom.md#composition-and-middleware-semantics), not a black box: use it whole, or use the blocks it bundles directly; the two are equivalent:

    ```python {test="skip - fragment: FileSystem and the other blocks come from pydantic-ai-harness" lint="skip"}
    capabilities = [
        LocalWorkspace('.'),
        FileSystem(), Shell(), RepoContext(), SubAgents(...),
        ClearToolResults(), ToolOutputLimits(), RepairToolArguments(),
    ]
    ```

    Run the file and you're chatting with the agent in your terminal. To use a coding agent rather than build one, run [Pax](harness/pax.md), the coding-agent TUI built on the Harness. It runs `Coder` by default, and your own agent with `--agent`:

    ```bash
    uv tool install pydantic-ai-pax
    pax
    ```

    **Build this →** [Coder](https://pydantic.dev/docs/ai/harness/coder/), from the [Harness](https://pydantic.dev/docs/ai/harness/)

    **Run it on GitHub →** [GitHub Agentic Workflows](https://pydantic.dev/docs/ai/harness/gh-aw/), on issues, pull requests or a schedule

=== "Data extraction" {#data-extraction}

    Give the agent an [output type](output.md) and [tools](tools.md), and every run comes back validated and typed:

    ```bash
    pip/uv-add pydantic-ai
    ```

    ```python {title="review_sentiment.py"}
    from typing import Literal

    from pydantic import BaseModel, Field

    from pydantic_ai import Agent, RunContext


    class Sentiment(BaseModel):
        label: Literal['positive', 'negative', 'neutral']
        score: float = Field(ge=-1, le=1)


    agent = Agent('{{ openai:medium }}', output_type=Sentiment)


    @agent.tool
    def recent_reviews(ctx: RunContext, product: str) -> list[str]:
        """Fetch recent review snippets for a product."""
        return ['The new release fixed everything I complained about!']


    result = agent.run_sync('How are people feeling about the Extract app?')
    print(result.output)
    #> label='positive' score=0.9
    ```

    The [`@agent.tool`](tools.md) function receives a [`RunContext`][pydantic_ai.tools.RunContext] that carries your [dependencies](dependencies.md) in; the rest of its signature and its docstring become the tool schema, arguments are [validated](tools.md#function-tools-and-schema) before your code runs, and the run is guaranteed to return a `Sentiment`, so your IDE, type checker, and the LLM all agree on the returned type.

    **Build this →** [Agents](agent.md), [Function Tools](tools.md), and [Structured Output](output.md)

=== "Durable workflow" {#durable-workflow}

    Attach [`TemporalDurability`](durable_execution/temporal.md) and the same agent runs inside a [Temporal](durable_execution/temporal.md) workflow under [durable execution](durable_execution/overview.md): every model and tool call becomes a durable activity, so a run working through a background queue survives restarts, failures, and long waits:

    ```bash
    pip/uv-add "pydantic-ai[temporal]"
    ```

    ```python {title="durable_research.py"}
    from temporalio import workflow

    from pydantic_ai import Agent
    from pydantic_ai.capabilities import WebFetch, WebSearch
    from pydantic_ai.durable_exec.temporal import PydanticAIWorkflow, TemporalDurability

    agent = Agent(
        '{{ openai:medium }}',
        instructions='Research the topic and write a structured brief.',
        name='researcher',
        capabilities=[WebSearch(), WebFetch(), TemporalDurability()],
    )


    @workflow.defn
    class ResearchWorkflow(PydanticAIWorkflow):
        __pydantic_ai_agents__ = [agent]

        @workflow.run
        async def run(self, topic: str) -> str:
            result = await agent.run(f'Write a brief on: {topic}')
            return result.output
    ```

    [DBOS](durable_execution/dbos.md) and [Prefect](durable_execution/prefect.md) attach the same way, first-party and co-maintained, with [Restate, Hatchet, AWS Lambda, Airflow, Absurd, pgtask, and Azure Durable Task](durable_execution/overview.md) integrations besides.

    Saving, resuming, and forking a run need no engine: [`StepPersistence`](harness/step-persistence.md) from Pydantic AI Harness snapshots every settled step to a store you choose, the way a checkpointer does (see [Persistence](persistence.md)). The engine is for recovering a run that crashes partway through a step.

    **Build this →** [Durable Execution](durable_execution/overview.md)

=== "Realtime voice" {#realtime-voice}

    Put the same agent on a live voice session, [tools](realtime/tools.md) and [capabilities](realtime/capabilities.md) included:

    ```bash
    pip/uv-add "pydantic-ai[openai-realtime]"
    ```

    ```python {test="skip - voice session with your microphone and speaker; microphone_chunks and play_audio are placeholders" lint="skip"}
    import asyncio

    from pydantic_ai import Agent
    from pydantic_ai.capabilities import MCP

    agent = Agent(
        instructions='You are a helpful voice assistant.',
        capabilities=[MCP('https://internal.example.com/mcp')],  # capabilities work in voice too
    )

    @agent.tool_plain
    def order_status(order_id: str) -> str:
        """Look up the status of an order."""
        return f'Order {order_id}: shipped, arriving Thursday.'

    async with agent.realtime('{{ openai:realtime }}').session() as session:
        microphone = asyncio.create_task(session.send_audio(microphone_chunks()))  # your microphone → the model
        speaker = asyncio.create_task(play_audio(session.stream_audio()))  # model audio → your speaker
        async for part in session.stream_transcripts():
            print(f'{part.speaker}: {part.transcript}')
    ```

    The model calls your tools mid-conversation while it keeps talking, and every session is [instrumented](logfire.md); voice is just another frontend, on OpenAI Realtime, Gemini Live, Azure, and xAI Grok Voice.

    **Build this →** [Realtime Voice](realtime/overview.md), starting from the [voice assistant example](examples/realtime-voice.md)

=== "Image gen" {#image-gen}

    Generate an image with a dedicated image model, no agent run required:

    ```bash
    pip/uv-add pydantic-ai
    ```

    ```python {title="logo_generation.py"}
    from pathlib import Path

    from pydantic_ai import ImageGenerator

    generator = ImageGenerator('{{ openai:image }}')
    result = generator.generate_sync('A minimalist logo for a coffee shop called Extract.')
    Path('logo.png').write_bytes(result.image.data)
    ```

    That [standalone image API](image-generation.md) is for when your application decides; when an agent run decides, there is [provider-native generation](native-tools.md#image-generation-tool) with `output_type=BinaryImage` for a typed image [output](output.md#image-output), and the [`ImageGeneration` capability](capabilities/image-generation.md) with its fallbacks for models that generate no images of their own.

    **Build this →** [Image Generation](image-generation.md)

!!! tip "See your first run in Logfire"
    Run `uvx logfire-cli wizard --task pydantic-ai` once from your project, and every model call and tool call shows up in [Pydantic Logfire](https://pydantic.dev/logfire): it signs you in, picks or creates a project, and has your coding agent add these two lines. Logfire has a [free tier](https://pydantic.dev/pricing/) that needs no credit card, and you can sign up with just a GitHub account, so you can use it while you develop even if your team uses another tool in production. The [Logfire guide](logfire.md#using-logfire) has the details, and [any OpenTelemetry backend](logfire.md#using-opentelemetry) works instead.

    ```python
    import logfire

    logfire.configure()
    logfire.instrument_pydantic_ai()
    ```

!!! tip "No API key yet?"
    You don't need a provider API key to try any of this. Pass the built-in [`'test'` model](testing.md#unit-testing-with-testmodel) (`Agent('test')`), which runs entirely offline without calling an LLM, so you can exercise your agent, tools, and outputs first. When you're ready for a real model, the [Pydantic AI Gateway](gateway.md) gives you one key for models from OpenAI, Anthropic, Google Cloud, Groq, and AWS Bedrock, or see [Models and Providers](models/overview.md) to pick a provider and set its own API key.

## Why Pydantic AI

- **Any model, one Python API.** [Virtually every model and provider](models/overview.md) (OpenAI, Anthropic, Google, Bedrock, Azure AI Foundry, Groq, Mistral, xAI, Ollama, and dozens more), swappable with a string, or through the [Pydantic AI Gateway](gateway.md): one key for all of them, with failover and cost monitoring built in. No flagship feature is locked to one vendor. Choose a model with the [Pydantic AI Model Registry](https://pydantic.dev/models/), not your coding agent's memory, which is months out of date and leans towards its own developer's models.

- **Typed end to end.** [Structured outputs](output.md), typed [dependency injection](dependencies.md), [typed tools](tools.md): your IDE, type checker, and coding agent all know what your agent returns, moving whole classes of errors from runtime to write-time. When plain control flow isn't enough, [Pydantic Graph](graph.md) brings the same typing to graph-based workflows.

- **Measured, not vibes.** OpenTelemetry-native [instrumentation](logfire.md#using-logfire) works with any OTel backend; run `uvx logfire-cli wizard --task pydantic-ai` once to light up [Pydantic Logfire](https://pydantic.dev/logfire) for real-time debugging, tracing, and cost tracking backed by [genai-prices](https://github.com/pydantic/genai-prices). [Pydantic Evals](evals.md) grades final outputs and [tool-call trajectories](evals/evaluators/agentic.md), against datasets in code or, with [online evaluation](evals/online-evaluation.md), a sample of live production traffic.

- **Batteries, composably.** One primitive, the [capability](capabilities/overview.md), bundles [tools](tools.md), [instructions](agent.md#instructions), [hooks](hooks.md), and [model settings](agent.md#model-run-settings) into reusable units. Core ships fundamentals like [MCP](capabilities/mcp.md) and [web search](capabilities/web-search.md), the [Harness](https://pydantic.dev/docs/ai/harness/) ships everything else, and complete agents like [Coder](https://pydantic.dev/docs/ai/harness/coder/) and [Researcher](https://pydantic.dev/docs/ai/harness/researcher/) are just capabilities composed: they come apart the way they went together. Or skip code entirely with [YAML/JSON agent specs](agent-spec.md).

- **[Every interface](interfaces.md).** One agent definition runs in [Pax](harness/pax.md), the terminal TUI that also has a headless mode (`pax -p "..."`), a [built-in web chat](web.md), or [realtime speech](realtime/overview.md); [UI event streams](ui/overview.md) (AG-UI, Vercel AI) connect it to your own frontend or anything else; [ACP](https://pydantic.dev/docs/ai/harness/acp/) serves it as an editor agent; and [GitHub Agentic Workflows](https://pydantic.dev/docs/ai/harness/gh-aw/) runs it headless on issues, pull requests or a schedule.

- **Durable execution.** [Durable execution](durable_execution/overview.md) on ten engines: Temporal, DBOS, Prefect, Restate, AWS Lambda, Hatchet, Airflow, Absurd, pgtask, and Azure Durable Task, the first five co-maintained with the vendor teams. Agents survive restarts and run for days on the engine you already operate, with [human-in-the-loop approval](deferred-tools.md#human-in-the-loop-tool-approval) built in.

- **Coming from another framework?** The [comparisons](comparisons/index.md) show where Pydantic AI differs from LangChain, Google ADK, Microsoft Agent Framework, the Claude Agent SDK and the other frameworks people ask us about, and the [migration skills](framework-migration.md) let your coding agent port an existing application over.

Built by the [Pydantic](https://docs.pydantic.dev) team: [Pydantic Validation](https://pydantic.dev/docs/) is the validation layer of the OpenAI SDK, the Anthropic SDK, the Google ADK, LangChain, and most of the AI ecosystem (and the foundation FastAPI was built on). Pydantic AI brings that same feeling to agents. [Built with Pydantic AI](built-with.md) lists open source projects and organizations that run on it.

**Sign up for our newsletter, *The Pydantic Stack*, with updates & tutorials on Pydantic AI, Logfire, and Pydantic:**

  <form method="POST" action="https://eu.customerioforms.com/forms/submit_action?site_id=53d2086c3c4214eaecaa&form_id=14b22611745b458&success_url=https://pydantic.dev/docs/ai/" class="md-typeset" style="display: flex; align-items: center; gap: 0.5rem; width: 100%;">
      <input
      type="email"
      id="email_input"
      name="email"
      class="md-input md-input--stretch"
      style="flex: 1; background: var(--md-default-bg-color); color: var(--md-default-fg-color);"
      required
      placeholder="Email"
      data-1p-ignore
      data-lpignore="true"
      data-protonpass-ignore="true"
      data-bwignore="true"
      />
      <input type="hidden" id="source_input" name="source" value="pydantic-ai" />
      <button type="submit" class="md-button md-button--primary">Subscribe</button>
  </form>

## Putting it together: a bank support agent

Here's a support agent for a bank, showing several features working together: [dependency injection](dependencies.md) carrying a database connection into instructions and tools, [function tools](tools.md) the model calls, [structured output](output.md) validated on every run, a reusable [capability](capabilities/overview.md) bundling the customer context, and an [on-demand capability](capabilities/on-demand.md) the model loads only when the conversation calls for it:

```python {title="bank_support.py"}
from dataclasses import dataclass

from pydantic import BaseModel, Field
from pydantic_ai import Agent, Capability, RunContext

from bank_database import DatabaseConn


@dataclass
class SupportDependencies:  # (1)!
    customer_id: int
    db: DatabaseConn  # (2)!


class SupportOutput(BaseModel):  # (3)!
    support_advice: str = Field(description='Advice returned to the customer')
    block_card: bool = Field(description="Whether to block the customer's card")
    risk: int = Field(description='Risk level of query', ge=0, le=10)


customer_context = Capability[SupportDependencies](  # (4)!
    id='customer-context',
    description="Who the customer is and what's on their account.",
)


@customer_context.instructions  # (5)!
async def add_customer_name(ctx: RunContext[SupportDependencies]) -> str:
    customer_name = await ctx.deps.db.customer_name(id=ctx.deps.customer_id)
    return f"The customer's name is {customer_name!r}"


@customer_context.tool  # (6)!
async def customer_balance(
    ctx: RunContext[SupportDependencies], include_pending: bool
) -> float:
    """Returns the customer's current account balance."""  # (7)!
    return await ctx.deps.db.customer_balance(
        id=ctx.deps.customer_id,
        include_pending=include_pending,
    )


refunds = Capability[SupportDependencies](  # (8)!
    id='refunds',
    description='Refund eligibility and refund status.',
    defer_loading=True,
)


@refunds.tool
async def refund_status(ctx: RunContext[SupportDependencies]) -> str:
    """Look up the refund status for the customer's most recent charge."""
    return await ctx.deps.db.refund_status(id=ctx.deps.customer_id)


support_agent = Agent(  # (9)!
    '{{ openai:medium }}',  # (10)!
    deps_type=SupportDependencies,
    output_type=SupportOutput,  # (11)!
    instructions=(
        'You are a support agent in our bank, give the '
        'customer support and judge the risk level of their query.'
    ),
    capabilities=[customer_context, refunds],  # (12)!
)


...  # (13)!


async def main():
    deps = SupportDependencies(customer_id=123, db=DatabaseConn())
    result = await support_agent.run('What is my balance?', deps=deps)  # (14)!
    print(result.output)
    """
    support_advice='Hello John, your current account balance, including pending transactions, is $123.45.' block_card=False risk=1
    """

    result = await support_agent.run('I just lost my card!', deps=deps)
    print(result.output)
    """
    support_advice="I'm sorry to hear that, John. We are temporarily blocking your card to prevent unauthorized transactions." block_card=True risk=8
    """

    result = await support_agent.run(  # (15)!
        'Was I refunded for the duplicate charge on my last statement?', deps=deps
    )
    print(result.output)
    """
    support_advice='Good news, John: the duplicate charge on your last statement was refunded on 2026-05-01.' block_card=False risk=1
    """
```

1. The `SupportDependencies` dataclass is used to pass data, connections, and logic into the model that will be needed when running [instructions](agent.md#instructions) and [tool](tools.md) functions. Pydantic AI's system of [dependency injection](dependencies.md) provides a [type-safe](agent.md#static-type-checking) way to customise the behavior of your agents, and can be especially useful when running [unit tests](testing.md) and evals.
2. This is a simple sketch of a database connection, used to keep the example short and readable. In reality, you'd be connecting to an external database (e.g. PostgreSQL) to get information about customers.
3. This [Pydantic](https://docs.pydantic.dev) model is used to constrain the structured data returned by the agent. From this simple definition, Pydantic builds the JSON Schema that tells the LLM how to return the data, and performs validation to guarantee the data is correct at the end of the run.
4. A [`Capability`][pydantic_ai.capabilities.Capability] bundles related instructions and tools into one reusable unit: the same primitive behind [built-in capabilities](capabilities/overview.md) like [web search](capabilities/web-search.md) and everything in the [Harness](https://pydantic.dev/docs/ai/harness/). This one carries the customer context; you could drop it into any other agent's `capabilities` list as-is.
5. Dynamic [instructions](agent.md#instructions) can make use of dependency injection. Dependencies are carried via the [`RunContext`][pydantic_ai.tools.RunContext] argument, which is parameterized with the `deps_type` from above. If the type annotation here is wrong, static type checkers will catch it.
6. The [`tool`](tools.md) decorator registers a function whose signature becomes a tool the LLM may call while responding to a user. Again, dependencies are carried via [`RunContext`][pydantic_ai.tools.RunContext]; any other arguments become the tool schema passed to the LLM. Pydantic is used to validate these arguments, and errors are passed back to the LLM so it can retry.
7. The docstring of a tool is also passed to the LLM as the description of the tool. Parameter descriptions are [extracted](tools.md#function-tools-and-schema) from the docstring and added to the parameter schema sent to the LLM.
8. `defer_loading=True` makes this an [on-demand capability](capabilities/on-demand.md), like an [Agent Skill](capabilities/on-demand.md#loading-skills-from-markdown-files). It collapses to a one-line catalog entry in the prompt, and its tools stay hidden until the model decides it's relevant and loads it with the framework-managed `load_capability` tool.
9. This [agent](agent.md) will act as first-tier support in a bank. Agents are generic in the type of dependencies they accept and the type of output they return. In this case, the support agent has type `#!python Agent[SupportDependencies, SupportOutput]`.
10. Here we configure the agent to use an [OpenAI](api/models/openai.md) model; you can also set the model when running the agent.
11. The response from the agent will be guaranteed to be a `SupportOutput`. Since the agent is generic, it'll also be typed as a `SupportOutput` to aid with static type checking. If validation fails, the agent is [prompted to try again](agent.md#reflection-and-self-correction).
12. Mount the capabilities on the agent. More [capabilities](capabilities/overview.md), like [web search](capabilities/web-search.md) or anything from the [Harness](https://pydantic.dev/docs/ai/harness/), snap on alongside them in the same list.
13. In a real use case, you'd add more tools and longer instructions to the agent to extend the context it's equipped with and support it can provide.
14. [Run the agent](agent.md#running-agents) asynchronously, conducting a conversation with the LLM until a final response is reached. Even in this fairly simple case, the agent will exchange multiple messages with the LLM as tools are called to retrieve an output.
15. This turn exercises the deferred capability: the model sees the `refunds` catalog entry, calls `load_capability` with `id='refunds'`, and only then gets the `refund_status` tool to answer with: [on-demand loading](capabilities/on-demand.md) in action.

The [dependencies](dependencies.md) dataclass carries the database connection into [instructions](agent.md#instructions) and [tools](tools.md) with full type safety: swap in a test double and the same agent runs in [unit tests](testing.md) and evals. And because the customer context is a [capability](capabilities/overview.md), it composes: the same unit drops into a voice agent or a web app unchanged.

!!! tip "Complete `bank_support.py` example"
    The code included here is incomplete for the sake of brevity (the definition of `DatabaseConn` is missing); you can find the complete `bank_support.py` example [here](examples/bank-support.md).

## Instrumentation with Pydantic Logfire

Pydantic AI is [OpenTelemetry](https://opentelemetry.io/)-native: the [Instrumentation](capabilities/instrumentation.md) capability emits standard OTel spans for every model call and tool call, and [any OTLP backend works](logfire.md#alternative-observability-backends). The easiest setup is the [`logfire` SDK](logfire.md#using-logfire), which speaks plain OpenTelemetry and can point at [Pydantic Logfire](https://pydantic.dev/logfire) or any other backend.

Even a simple agent with just a handful of tools can result in a lot of back-and-forth with the LLM, making it nearly impossible to be confident of what's going on just from reading the code. To watch the runs above in action, run `uvx logfire-cli wizard --task pydantic-ai` once from your project. It [sets up Logfire](logfire.md#using-logfire) and has your coding agent add the following instrumentation:

```python {title="bank_support_with_logfire.py" hl_lines="6-10" test="skip - abridged with ... from the bank support example" lint="skip"}
...
from pydantic_ai import Agent, RunContext

from bank_database import DatabaseConn

import logfire

logfire.configure()  # (1)!
logfire.instrument_pydantic_ai()  # (2)!
logfire.instrument_sqlite3()  # (3)!

...

support_agent = Agent(
    '{{ openai:medium }}',
    deps_type=SupportDependencies,
    output_type=SupportOutput,
    instructions=(
        'You are a support agent in our bank, give the '
        'customer support and judge the risk level of their query.'
    ),
    capabilities=[customer_context],
)
```

1. Configure the Logfire SDK. The wizard sets up the project first.
2. This will instrument all Pydantic AI agents used from here on out. To instrument only a specific agent, add an [`Instrumentation`][pydantic_ai.capabilities.Instrumentation] entry to the agent's `capabilities=[...]`.
3. In our demo, `DatabaseConn` uses [`sqlite3`][] to connect to a PostgreSQL database, so [`logfire.instrument_sqlite3()`](https://logfire.pydantic.dev/docs/integrations/databases/sqlite3/)
   is used to log the database queries.

That's enough to get the following view of your agent in action:

/// public-trace | https://logfire-eu.pydantic.dev/public-trace/a2957caa-b7b7-4883-a529-777742649004?spanId=31aade41ab896144
    title: 'Logfire instrumentation for the bank agent'
///

See [Monitoring and Performance](logfire.md) to learn more.

## `llms.txt`

The Pydantic AI documentation is available in the [llms.txt](https://llmstxt.org/) format.
This format is defined in Markdown and suited for LLMs and AI coding assistants and agents.

Two formats are available:

- [`llms.txt`](https://pydantic.dev/docs/ai/llms.txt): a file containing a brief description
  of the project, along with links to the different sections of the documentation. The structure
  of this file is described in details [here](https://llmstxt.org/#format).
- [`llms-full.txt`](https://pydantic.dev/docs/ai/llms-full.txt): Similar to the `llms.txt` file,
  but every link content is included. Note that this file may be too large for some LLMs.

As of today, these files are not automatically leveraged by IDEs or coding agents, but they will use it if you provide a link or the full text.


## Next steps

**Run something right now.** [Pax](harness/pax.md), the coding-agent TUI built on the Harness, puts a complete [coding agent](https://pydantic.dev/docs/ai/harness/coder/) in your terminal:

```bash
uv tool install pydantic-ai-pax
pax
```

Point it at an agent of your own with `pax --agent mymodule:agent`.

Or [install Pydantic AI](install.md), choose a model with the [Pydantic AI Model Registry](https://pydantic.dev/models/) (the [Pydantic AI Gateway](gateway.md) is one key for all of them), and put your own coding agent to work: install the [Pydantic AI skill](coding-agent-skills.md) to give it up-to-date framework knowledge, point it at the [examples](examples/setup.md) and the [Harness index](https://pydantic.dev/docs/ai/harness/), and tell it what you'd like to build.

**See what your agent did.** Run `uvx logfire-cli wizard --task pydantic-ai` once to [set up instrumentation](logfire.md#using-logfire), and every model call and tool call shows up. It's standard OpenTelemetry: [Pydantic Logfire](https://pydantic.dev/logfire), which has a [free tier](https://pydantic.dev/pricing/) (no credit card; sign up with just a GitHub account), is the easiest way to look, and any OTLP backend works.

**Ship it.** [Going to Production](production.md) answers what teams ask before shipping an agent, from crash recovery and human approval to cost limits, tracing and deployment.

**Put it to work on a repository.** That same agent, or one you write yourself, runs on issues, pull requests or a schedule as a [GitHub Agentic Workflow](https://pydantic.dev/docs/ai/harness/gh-aw/): headless, in a sandbox, writing back through safe outputs.

**Go deeper.** The [Agents guide](agent.md) is the core walkthrough; the [API Reference](api/agent.md) covers the full interface; the [Harness](https://pydantic.dev/docs/ai/harness/) has the batteries.

**Get help.** Join [Slack](https://logfire.pydantic.dev/docs/join-slack/) or file an issue on [:simple-github: GitHub](https://github.com/pydantic/pydantic-ai/issues).

## Part of the Pydantic Stack

Everything you need to ship production-grade AI agents:

- [Pydantic Validation](https://pydantic.dev/docs/validation/latest/): the validation layer underneath all of it
- [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/): the Harness SDK of ready-made capabilities and complete agents
- [Pydantic Logfire](https://pydantic.dev/logfire): AI-first, full-stack observability
- [Pydantic AI Gateway](gateway.md): one key for every model, with cost monitoring and spending limits
- [Pydantic Evals](evals.md): evaluate any Python function, agents included, from final outputs to [tool-call trajectories](evals/evaluators/agentic.md), on datasets or [live traffic](evals/online-evaluation.md) (with [production evals on Logfire](https://pydantic.dev/logfire/evals))
- [Pydantic Graph](graph.md): typed graph control flow
- [genai-prices](https://github.com/pydantic/genai-prices): model pricing data, kept current
- [Monty](https://github.com/pydantic/monty): a sandboxed Python interpreter for model-written code
