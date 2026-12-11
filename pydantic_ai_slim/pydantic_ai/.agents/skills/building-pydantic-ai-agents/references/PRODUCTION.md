# Going to Production

The questions teams ask before shipping an agent, with the short answer and where the full one
lives. The agent you build runs in the user's own process: there is no Pydantic-hosted agent
runtime, so "deploying" means deploying their Python application.

The docs page this mirrors is [Going to Production](https://pydantic.dev/docs/ai/production/).

## Start from how the run begins

Who is waiting decides the shape of the whole thing. Ask before designing.

| How it starts | What you build | What to get right |
|---|---|---|
| A person waiting in a web app | The agent runs inside a route of their application | [Stream to the frontend](#serve-it-to-a-frontend) and store each run's `Conversation` [in their database](#keep-conversation-state) |
| Nobody waiting: a queue, event or schedule | A job in their task queue, or a step in their pipeline | Usually returns [structured output](./AGENTS-CORE.md) for their code to store; decide [what a crash costs](#decide-what-a-crash-costs) |
| A person waiting in a terminal | The run lives as long as the session, so nothing to host | [Pax](https://pydantic.dev/docs/ai/pax/) runs any agent in a terminal (`pax --agent mymodule:agent`, headless with `pax -p`); `Agent.to_cli()` for your own wrapper, or [`Coder`](https://pydantic.dev/docs/ai/harness/coder/) from the Harness for building a coding agent; to keep a conversation past the session, loop around `agent.run()` and store the `Conversation` |

## Decide what a crash costs

A run in flight **dies with the process**. For most agents, starting it again is fine, and that is
the right default: do not reach for durable execution because production sounds like it needs it.

Reach for more only when one of these is true:

- Starting the run over would repeat a lot of paid-for work or side effects.
- The run is a workflow that itself waits days, for an [approval](#human-approval-that-resumes-later).

Then there are two levels, and they are not the same:

- **`StepPersistence`** (Harness) continues from the last tool-call snapshot, with no engine to run. A tool call in the ledger that never finished has an unknown outcome, so check the external system before re-running it. Snapshots hold messages only, not the usage and pending deferred calls a `Conversation` carries, so they complement storing it rather than replace it. See [Step Persistence](https://pydantic.dev/docs/ai/harness/step-persistence/).
- **Durable execution** replays completed model requests and journaled tool calls after a crash, and **re-runs the one that was in flight from its start**. So a tool with side effects has to be safe to repeat, for instance by passing an idempotency key to the API it calls. This is the point to get right: a crash mid-call is *not* covered for you. Runs on an engine the user operates, via `pydantic-ai-slim` with one engine's extra such as `[dbos]` or `[temporal]`. See [Use Durable Execution](./ORCHESTRATION-AND-INTEGRATIONS.md#use-durable-execution).

## Bound cost and runaway loops

Both, and they answer different questions:

- `UsageLimits` per run: this run cannot exceed N requests or tokens. A run given `conversation=` or `usage=` counts on from that usage, so the limit covers the whole conversation; to cap each turn, add the carried counts to each limit. See [Limiting each turn of a conversation](https://pydantic.dev/docs/ai/core-concepts/agent/#limiting-each-turn-of-a-conversation).
- `SpendLimits` (Harness) per day, tenant or month: this tenant cannot exceed a budget. Two caveats that only matter in production: its default store is in memory, so a budget resets on every restart and is not shared between worker processes, and it is a brake rather than a reservation, so concurrent runs can overshoot. See [Spend](https://pydantic.dev/docs/ai/harness/spend/). Where neither caveat is acceptable, the Gateway enforces daily, weekly and monthly caps per project, user and key before the request reaches the provider.

A loop that never terminates is a cost incident, so set the per-run limit on every agent that runs
unattended, not just the expensive ones.

## Survive a provider outage

Inside an agent, the two capabilities are `RetryOnModelErrors`, which honors `Retry-After`, and `ModelFallback`, which moves to another model; they compose. See
[Handle Provider Failures](./AGENTS-CORE.md#handle-provider-failures).

Do not reach for a retrying HTTP transport here: that is for code outside an agent, and it stacks with the SDK's own retries. The Gateway can fail over between providers serving the same model, when they are configured as gateway endpoints, which is narrower than "it covers outages for you".

## Where API keys go

Environment variables, or one Pydantic AI Gateway key standing in for every provider. Never in
source, never in a prompt, and never echoed into telemetry (see **Telemetry safety** in `SKILL.md`).

## Keep conversation state

Store the run's `Conversation` in the user's database; a `ConversationStore` does it for them. This
is the piece most often got wrong by re-sending a prompt instead of resuming, which repeats the tool
calls. **A conversation ID is a key, not a credential**, and the store enforces that for you rather
than you doing it by hand: pass the caller's `scope=` to `load`, `save` and `delete`, and a
conversation saved under another scope is treated as one the store doesn't have, so a guessed ID
can't reach another owner's. Concurrent writers go through `revision`: `save` raises
`ConversationConflict` when someone else saved in between, so load it again and rerun the turn only
if repeating its tool calls is safe. Reach for a version column or a per-conversation lock only if
you store a `Conversation` without a `ConversationStore`. See
[Input and History](./INPUT-AND-HISTORY.md#work-with-message-history) and **A failed run's work
isn't lost** in `SKILL.md`.

## Use the memory you already have

If the application already stores what the agent needs to remember about an account, customer or other entity, that database is the agent's memory. Don't add a second store for it. Expose it as a typed, entity-scoped read (and write) tool whose entity, and tenant if account IDs are only unique within one, come from `ctx.deps`, filled from the authenticated request, not from a model-supplied argument, so the model can't ask for another entity's records. Return a type with only the fields the model needs, not the application's own model, so a field added to that model later doesn't also reach the provider. For data the model should read before the user's question, load the slice in your code and put it in the prompt, or enqueue it as a `DataCapabilityPart` subclass with `ctx.enqueue(..., placement='before_prompt')` from a capability's `before_model_request` hook (from a tool, the request being prepared has no user prompt, so it falls back to `'append'`; see [Capabilities and Hooks](./CAPABILITIES-AND-HOOKS.md)).

```python {test="skip" lint="skip"}
from dataclasses import dataclass

from myapp.db import Database, InvoiceSummary  # your own client and summary type

from pydantic_ai import Agent, RunContext


@dataclass
class Deps:
    tenant_id: str
    account_id: str
    db: Database


agent = Agent('openai:gpt-5.2', deps_type=Deps)


@agent.tool
async def get_open_invoices(ctx: RunContext[Deps]) -> list[InvoiceSummary]:
    """List this account's open invoices."""
    return await ctx.deps.db.open_invoice_summaries(ctx.deps.tenant_id, ctx.deps.account_id)
```

The Harness `Memory` capability is for the other case: a notebook the model itself writes and searches across runs, whose namespace is likewise resolved by your code (for example from `ctx.deps`), not by the model. See [Memory](https://pydantic.dev/docs/ai/harness/memory/).

When several independent consumers (webhooks, queue workers, users) act on one account, key the `ConversationStore` conversation by the account or entity so they share one history. Then:

- **Share it only between consumers allowed to see all of it.** A privileged worker's tool results, replayed in a customer's run, reach the customer. Otherwise key it by audience as well.
- **Separate conversations for separate approvals.** The conversation ID also scopes approvals remembered for it (Harness `Permissions` with `remember=True`), so one consumer's approval lets every other consumer of that conversation repeat the call. Consumers that must approve separately need their own conversation ID, or turn remembered approvals off.
- **Make the ID unique across tenants**, in an encoding two different pairs can't share even when an ID contains the separator (`f'{len(tenant)}:{tenant}:{account_id}'`). `scope=` doesn't make overlapping IDs safe: it turns silent sharing into a permanent `ConversationConflict` for the tenant that saved second.
- **Authorize before loading.** Take `tenant` and `account_id` from the authenticated request and check that the caller may act on that account: `scope=` only compares the scope you pass with the stored one, it doesn't authorize the caller.
- **Keep customer data out of traces.** The conversation ID is recorded as `gen_ai.conversation.id`, so if tenant or account IDs are customer data, map them to an opaque ID instead.
- **Pass `scope=tenant` to both `load` and `save`**, so it also checks that the caller owns the conversation. A `save` without it stores the conversation with no scope, and every later `load(..., scope=tenant)` then returns `None`.

Create the conversation the first time, because `save` rejects a new `Conversation` whose ID already exists:

```python {test="skip" lint="skip"}
from pydantic_ai import Agent, Conversation, UsageLimits
from pydantic_ai.conversation_store import ConversationConflict, ConversationStore

agent = Agent('openai:gpt-5.2')


async def chat(
    store: ConversationStore, tenant: str, account_id: str, prompt: str, *, retry_safe: bool = False
) -> str:
    conversation_id = f'{len(tenant)}:{tenant}:{account_id}'
    for _ in range(3):
        conversation = await store.load(conversation_id, scope=tenant) or Conversation(conversation_id=conversation_id)
        result = await agent.run(
            prompt,
            conversation=conversation,
            usage_limits=UsageLimits(request_limit=conversation.usage.requests + 10),  # per turn, not per account
        )
        try:
            await store.save(result, scope=tenant)
        except ConversationConflict:
            # Another consumer saved first. Running the turn again repeats its tool calls,
            # so only do it when they're safe to repeat (no emails sent, no cards charged).
            if not retry_safe:
                raise
            continue
        return result.output
    raise ConversationConflict(conversation_id)
```

A run given `conversation=` counts its usage limits from the conversation's usage, and one account-wide conversation grows fastest: with the default `request_limit` of 50, every consumer's turns would fail once the account has made 50 requests. So the example limits each turn instead (see [Limiting each turn of a conversation](https://pydantic.dev/docs/ai/core-concepts/agent/#limiting-each-turn-of-a-conversation)). Every consumer's turns are also replayed to the model on later runs, so trim the history or compact it before it reaches the context window (see [Manage Context Size](./INPUT-AND-HISTORY.md#manage-context-size)). The saved history also keeps whatever the runs read from your database, so data you delete or redact there has to be removed from the stored conversations too, or kept out of them.

Pydantic AI doesn't order runs per account, so if concurrent runs must not both act, serialize them per account yourself (a queue partitioned by account, or a lock) before the run.

## Human approval that resumes later

[Deferred tools](./TOOLS-ADVANCED.md) end the run, and a later run resumes it. The run does not sit
in memory waiting, which is why the gap can be days and why this works in a plain web app without
durable execution.

## Limit what the agent can touch

Three separate controls, often needed together: per-caller tool exposure
([Organize or Restrict Which Tools an Agent Can Use](./TOOLS-CORE.md#organize-or-restrict-which-tools-an-agent-can-use)),
approval on the risky tools
([Require Tool Approval](./TOOLS-ADVANCED.md#require-tool-approval-human-in-the-loop)),
and a sandbox for model-written code. `LocalWorkspace` isolates nothing: for untrusted code
use a sandbox provider. See [Workspaces](./WORKSPACES.md). To route URL downloads, `WebFetch(native=False, local=True)` / `web_fetch_tool()`, and launched `PlaywrightBrowser` / `CDPBrowser` sessions through an egress proxy (failing closed, with original hostnames forwarded to the proxy), attach `Egress(EgressProxy(...))` (from `pydantic_ai.capabilities`) and opt provider/MCP HTTP clients in via `create_async_httpx2_client(proxy=...)`; see [Network Egress](https://pydantic.dev/docs/ai/production/egress/).

## See what happened

OpenTelemetry traces of every run, model request and tool call, in Logfire or any OTel backend. Set
this up by default, before shipping rather than after the first incident; `SKILL.md` has the setup
and the credential handling.

Under DBOS, don't call `logfire.instrument_sqlalchemy()` with no arguments: it instruments every SQLAlchemy
engine in the process, including the engine DBOS creates for its system database, and that database's queue
polling and transaction setup then produce most of your spans. Pass the app's own engine instead
(`logfire.instrument_sqlalchemy(engine=app_engine)`), so the system database engine, which DBOS creates unless
you give it one with `system_database_engine`, stays uninstrumented.

To use Logfire for local development without a deployment exporting to it, see the **Local development** bullet in `SKILL.md`.

## Test and evaluate changes

Unit tests with `TestModel` first, then evals on datasets and on live traffic. The second half is
the one teams skip: a prompt change that passes unit tests can still regress quality, and only an
eval catches it. The two halves live in different references: [Testing and Debugging](./TESTING-AND-DEBUGGING.md) for the unit tests, and
[Systematically Verify Agent Behavior with Evals](./ORCHESTRATION-AND-INTEGRATIONS.md#systematically-verify-agent-behavior-with-evals) for the
evals, which is also where to start for [online evaluation](https://pydantic.dev/docs/ai/evals/online-evaluation/) of live traffic.

## Serve it to a frontend

`AGUIAdapter` or `VercelAIAdapter`, streaming from any ASGI app. Pass `conversation_store=` and
`conversation_scope=<the authenticated user or tenant>` and the adapter does the loading, saving and
scoping above for you, answering 404 for a conversation that scope can't reach. The skill content is
in [Input and History](./INPUT-AND-HISTORY.md#correlate-runs-with-run_id-and-conversation_id).

Pick the adapter that matches the frontend, not the other way round: `VercelAIAdapter` for AI SDK UI
(`useChat`), `AGUIAdapter` for AG-UI clients such as CopilotKit. Both serve the same way:

```python
from starlette.requests import Request
from starlette.responses import Response

from pydantic_ai import Agent
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.ui.vercel_ai import VercelAIAdapter

agent = Agent('openai:gpt-5.2')
store = InMemoryConversationStore()  # a database-backed store in production


def authenticated_user_id(request: Request) -> str: ...  # your own authentication


async def chat(request: Request) -> Response:  # called from the app's own authenticated route
    user_id = authenticated_user_id(request)  # the signed-in user's stable ID, never one the client sends
    return await VercelAIAdapter.dispatch_request(
        request, agent=agent, sdk_version=6, conversation_store=store, conversation_scope=user_id
    )
```

- A store makes `usage_limits`, including the default `request_limit` of 50, cover the whole conversation, and a failed run isn't saved, so a conversation that reaches a limit can't continue: size `usage_limits` for a whole chat. Whether the default should cap a whole stored conversation is an open question: [#16915](https://github.com/pydantic/pydantic-ai/issues/16915).
- Keep the history on the server (`conversation_store=`, or `manage_message_history='server'` with your own `message_history`): client-held history, the default, is supported but discouraged. The client can edit or forge it, state that needs trusted history (`__pydantic_ai__` metadata, which `sanitize_messages` drops) is recomputed or lost on the round trip, every request carries the whole conversation, and `ui_visibility` placeholders come back as tool results.

- `VercelAIAdapter` targets AI SDK v5 unless you set `sdk_version`. Set it to the frontend's major version (`6` or `7`): tool approval streaming (`requires_approval=True` tools) needs `6` or later.
- For approval-gated tools especially, the server-held history means an approval can only answer a tool call the stored history is waiting on. For AG-UI, approvals are interrupts: include `DeferredToolRequests` in the agent's `output_type`. See [UI Event Streams](https://pydantic.dev/docs/ai/integrations/ui/overview/) for both protocols' approval flows.
- Everything the client sends (messages, and AG-UI's `tools`) is untrusted. Enforce authorization inside the tool function against the authenticated user in `deps`, not against the client's approval. The adapter strips untrusted parts by default; see its [trust model](https://pydantic.dev/docs/ai/integrations/ui/overview/#trust-model-for-client-submitted-messages).

**The adapter endpoint is not an authentication boundary.** Run it inside the application's own authenticated route, because messages submitted by a client are untrusted. Mounting `dispatch_request` on a bare route hands anyone who finds it an agent run.

## Deploy it

As the user's own Python process: a web app, a worker, a pipeline step or a function. Nothing of
ours runs anywhere else, which is usually the answer a platform team is looking for.

### Sync job workers (Celery, RQ, Dramatiq)

A task function that is plain `def` still has to start an event loop to run the agent. An HTTP client's connections belong to the loop that opened them, so how you start that loop decides whether clients leak or fail:

- Where every task runs on the same thread (Celery's prefork pool, a single-threaded RQ or Dramatiq worker), call `agent.run_sync()`: repeated calls in one thread share a loop, and so share the client. In a thread pool, a call on a different thread from the last one replaces the client without closing it, so use one of the recipes below.
- When the task code starts its own loop (`asyncio.run()` or an async task wrapper) and a worker process runs one task at a time (Celery's default prefork pool, RQ's fork-per-job worker), enter the agent inside the loop, so the client closes before its loop does (under prefork, `run_sync()` above is the simpler choice):

```python
import asyncio

from pydantic_ai import Agent

agent = Agent('openai:gpt-5.2', name='summarize_agent')


async def _summarize(text: str) -> str:
    async with agent:
        result = await agent.run(f'Summarize: {text}')
    return result.output


def summarize_task(text: str) -> str:  # the Celery/RQ task body
    return asyncio.run(_summarize(text))
```

- When tasks run at the same time in one process on separate threads (Celery's `--pool threads`), the `async with agent:` blocks overlap and the agent's one client is shared by loops that run at once. Give each task its own model, enter it with `async with` so it closes the client its provider created, and pass it as `model=` to the run:

```python
import asyncio

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel

agent = Agent(name='summarize_agent')


async def _summarize_concurrently(text: str) -> str:
    async with OpenAIChatModel('gpt-5.2') as model:
        result = await agent.run(f'Summarize: {text}', model=model)
    return result.output


def summarize_task_concurrent(text: str) -> str:
    return asyncio.run(_summarize_concurrently(text))
```

- Don't run the agent from Celery's `gevent` or `eventlet` pools: every task there is a greenlet on the same OS thread, and asyncio tracks the running loop per OS thread, so a second task's `asyncio.run()` fails while the first one's loop runs. Use the prefork or threads pool for tasks that run agents.

- Don't cache an `http_client` or SDK client you created across `asyncio.run()` calls, or share one between worker threads: Pydantic AI never replaces a client you pass in, so it fails on the next loop with the SDK's own `Event loop is closed` error, and it never closes one either. Let the model create its own client in the task's loop and close it there, as above.

See [Models overview](https://pydantic.dev/docs/ai/models/overview/#http-client-lifecycle) for the client lifecycle.

## For enterprise questions

What leaves their infrastructure, which models they may use, approvals and audit trails, central
model access and spending caps, and compliance or self-hosting are answered by
[Pydantic AI for Enterprise](https://pydantic.dev/docs/ai/production/enterprise/). Pydantic AI is
MIT-licensed and runs on Azure OpenAI, Amazon Bedrock and Google Vertex AI as well as on models the
user hosts themselves.

For how real systems are structured, see
[Built with Pydantic AI](https://pydantic.dev/docs/ai/overview/built-with/).
