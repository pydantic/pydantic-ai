---
description: "Make Pydantic AI agents durable with DBOS, checkpointing model requests and MCP calls to Postgres or SQLite so a workflow resumes from its last completed step."
---

# DBOS Durability

[DBOS](https://www.dbos.dev/) is a lightweight [durable execution](https://docs.dbos.dev/architecture) library natively integrated with Pydantic AI. [Build Reliable and Observable AI Agents with Pydantic AI and DBOS](https://pydantic.dev/articles/pydantic-ai-dbos) on the Pydantic blog walks through an example.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/dbos/)

Import [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability] and its supporting types from `pydantic_ai_harness.dbos`, and install the `pydantic-ai-harness[dbos]` extra. The code lives in `pydantic_ai.durable_exec.dbos` until Pydantic AI v3, when it moves to the harness. Both paths give the same objects, so imports from `pydantic_ai.durable_exec.dbos` keep working until v3, and switching between them doesn't change any recorded workflow or step name. The deprecated `DBOSAgent` is not re-exported here; it stays importable from the core path until v3.

## Durable Execution

DBOS workflows make your program **durable** by checkpointing its state in a database. If your program ever fails, when it restarts all your workflows will automatically resume from the last completed step.

* **Workflows** must be deterministic and generally cannot include I/O.
* **Steps** may perform I/O (network, disk, API calls). If a step fails, it restarts from the beginning.

Every workflow input and step output is durably stored in the system database. When workflow execution fails, whether from crashes, network issues, or server restarts, DBOS leverages these checkpoints to recover workflows from their last completed step.

DBOS **queues** provide durable, database-backed alternatives to systems like Celery or BullMQ, supporting features such as concurrency limits, rate limits, timeouts, and prioritization. See the [DBOS docs](https://docs.dbos.dev/architecture) for details.

The diagram below shows the overall architecture of an agentic application in DBOS.
DBOS runs fully in-process as a library. Functions remain normal Python functions but are checkpointed into a database (Postgres or SQLite).

```text
                    Clients
            (HTTP, RPC, Kafka, etc.)
                        |
                        v
+------------------------------------------------------+
|               Application Servers                    |
|                                                      |
|   +----------------------------------------------+   |
|   |        Pydantic AI + DBOS Libraries          |   |
|   |                                              |   |
|   |  [ Workflows (Agent Run Loop) ]              |   |
|   |  [ Steps (Tool, MCP, Model) ]                |   |
|   |  [ Queues ]   [ Cron Jobs ]   [ Messaging ]  |   |
|   +----------------------------------------------+   |
|                                                      |
+------------------------------------------------------+
                        |
                        v
+------------------------------------------------------+
|                      Database                        |
|   (Stores workflow and step state, schedules tasks)  |
+------------------------------------------------------+
```

See the [DBOS documentation](https://docs.dbos.dev/architecture) for more information.

## Durable Agent

Add durable execution to any [`Agent`][pydantic_ai.agent.Agent] by attaching the [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability] [capability](../capabilities/overview.md). When the agent runs inside a DBOS workflow, the capability routes [model requests](../models/overview.md) and [MCP communication](../mcp/client.md) through DBOS steps. To make a run durable, call `agent.run()` inside a `@DBOS.workflow`.

The agent stays a normal `Agent` everywhere — outside a DBOS workflow the capability is transparent, and the original agent, model, and MCP server can still be used as normal.

Custom tool functions and event stream handlers registered on the agent directly or through another capability are **not automatically wrapped** by DBOS. An `event_stream_handler=` passed to `DBOSDurability` runs inside a DBOS step and receives live-streamed events.
If they involve non-deterministic behavior or perform I/O, you should explicitly decorate them with `@DBOS.step`.

Here is a simple but complete example of attaching durable execution to an agent. All it requires is to install Pydantic AI Harness with the `dbos` extra, which brings in the DBOS [open-source library](https://github.com/dbos-inc/dbos-transact-py), and the model provider you use:

```bash
pip/uv-add "pydantic-ai-harness[dbos]" "pydantic-ai-slim[openai]"
```

After that, run the following example code:

```python {title="dbos_durability.py" test="skip - launches DBOS, whose process-wide instance would outlive the example"}
from dbos import DBOS, DBOSConfig

from pydantic_ai import Agent
from pydantic_ai_harness.dbos import DBOSDurability

dbos_config: DBOSConfig = {
    'name': 'pydantic_dbos_agent',
    'system_database_url': 'sqlite:///dbostest.sqlite',  # (1)!
}
DBOS(config=dbos_config)

agent = Agent(
    '{{ openai:medium }}',
    instructions="You're an expert in geography.",
    name='geography',  # (2)!
    capabilities=[DBOSDurability()],  # (3)!
)


@DBOS.workflow()  # (4)!
async def answer(question: str) -> str:
    result = await agent.run(question)
    return result.output


async def main():
    DBOS.launch()
    answer_text = await answer('What is the capital of Mexico?')
    print(answer_text)
    #> Mexico City (Ciudad de México, CDMX)
```

1. This example uses SQLite. Postgres is recommended for production.
2. The agent's `name` is used to uniquely identify its workflows.
3. Attach durability via `capabilities=[...]`. The capability routes model requests and MCP communication through DBOS steps when the agent runs inside a workflow. Because DBOS workflows must be registered before `DBOS.launch()`, the agent must also be constructed before calling `DBOS.launch()`.
4. Wrap `agent.run()` in your own `@DBOS.workflow` to make the run durable.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

Because the same agent works inside and outside a DBOS workflow, [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability] composes with all other [capabilities](../capabilities/overview.md) without each needing a DBOS-specific wrapper variant.

For more information on how to use DBOS in Python applications, see their [Python SDK guide](https://docs.dbos.dev/python/programming-guide).

### Wrapper-agent path (deprecated)

!!! warning "Deprecated"
    [`DBOSAgent`][pydantic_ai.durable_exec.dbos.DBOSAgent] is the original wrapper-agent path for DBOS integration and will be removed in v3. New code should use the [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability] capability shown above.

    **When migrating, you must wrap the run in a workflow yourself.** `DBOSAgent` wrapped `run` / `run_sync` as a DBOS workflow automatically; `DBOSDurability` deliberately does not — a run is only durable when `agent.run()` is called inside your own `@DBOS.workflow`. Porting the constructor arguments but calling `agent.run()` directly produces a run that works but is **not durable**.

    To recover in-flight wrapper-era workflows during migration, enable `register_legacy_workflows=True` on [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability] and pin DBOS `application_version` across the deploy (version gating applies to any DBOS code change). Drop the flag once those workflows have drained.

Any agent can be wrapped in a [`DBOSAgent`][pydantic_ai.durable_exec.dbos.DBOSAgent] to get a durable agent variant that routes model requests and MCP communication through DBOS steps:

```python {title="dbos_agent.py" test="skip - shows the deprecated DBOSAgent, whose warning fails the docs tests"}
from pydantic_ai import Agent
from pydantic_ai.durable_exec.dbos import DBOSAgent

agent = Agent('{{ openai:medium }}', name='geography')
dbos_agent = DBOSAgent(agent)  # Use `dbos_agent` in place of `agent`.
```

Migrating to the capability means attaching `DBOSDurability` and adding the workflow decorator that `DBOSAgent` used to apply for you:

```diff
-dbos_agent = DBOSAgent(agent)
-result = await dbos_agent.run(prompt)
+agent = Agent(..., capabilities=[DBOSDurability()])
+
+@DBOS.workflow()
+async def answer(prompt: str) -> str:
+    result = await agent.run(prompt)
+    return result.output
```

## DBOS Integration Considerations

When using DBOS with Pydantic AI agents, there are a few important considerations to ensure workflows and toolsets behave correctly.

### Agent and Toolset Requirements

Each agent instance must have a unique `name` so DBOS can correctly resume workflows after a failure or restart.

Each [`MCPToolset`][pydantic_ai.mcp.MCPToolset] must have a unique [`id`][pydantic_ai.toolsets.AbstractToolset.id], as DBOS derives its step names and per-run tool-defs cache key from it. This field is normally optional, but is required when using DBOS, and the hostname a URL toolset without one takes as its `id` doesn't count. It should not be changed once the durable agent has been deployed to production, as this would break active workflows.

MCP tools perform I/O and always run in their DBOS step. Setting a tool's `metadata={'dbos': False}`
is rejected instead of running the MCP call inline in workflow code.

An MCP server is connected once per workflow rather than once per step: the first step that needs it
connects it — inside a step, so DBOS retries a failed connection like any other step failure — and the
workflow holds the session until the run ends. Tool discovery still runs its `get_tools` step, and
whether it runs is decided by the run's own recorded history rather than by what a warm process
happens to hold, so the step sequence stays the same on recovery; the server's own
[`cache_tools`][pydantic_ai.mcp.MCPToolset.cache_tools] then answers those steps from the session the
run is already holding, without another round trip. Concurrent runs in one process share a server's session, as they do outside a
workflow, and it is closed once the last of them ends.

[`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset]s, including those contributed by a [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability], are wrapped too and require a stable `id`. Tool discovery, argument validation, and calls run as `{name}__dynamic_toolset__{id}.get_tools`, `{name}__dynamic_toolset__{id}.validate_args`, and `{name}__dynamic_toolset__{id}.call_tool` steps. A tool's [`args_validator`](../tools-advanced.md#args-validator) runs in the `validate_args` step, which re-resolves the toolset like `call_tool`; a tool without one schedules no validation step. Validation runs before [approval and deferral](../deferred-tools.md), so rejected arguments never reach an approver. All of the dynamic toolset's I/O — including MCP communication — happens inside those steps, so it is checkpointed. When the factory is built with `per_run_step=False`, the run resolves the toolset once and each step reuses it, entering it the first time a step needs it and leaving it entered for the rest of the run. Building a toolset is not the same as connecting it — an `MCPToolset` opens nothing until it is entered — so connecting happens inside a step, where it is retried like any other step failure. The factory itself, and the `for_run` of the toolset it returns (for an [`MCPToolset`][pydantic_ai.mcp.MCPToolset], its `auth` or `headers` function), run in workflow code and re-run whenever that replays, so like the capability factory below they must be deterministic given the run's `deps`: build the toolset in the factory and leave its I/O to the steps. This is the lifecycle a non-durable run gives the toolset, so a toolset's own caching — such as [`cache_tools`][pydantic_ai.mcp.MCPToolset.cache_tools] on an `MCPToolset` the factory returns — works as it does outside a workflow, instead of being discarded between steps. A `per_run_step=True` factory is re-resolved inside each step, as it asks to be, with the run context of that step. If the tool it returns for a call has a different argument schema or [`kind`][pydantic_ai.tools.ToolDefinition.kind] than the one it listed, such as one that needs approval when the listed one didn't, the call raises a [`UserError`][pydantic_ai.exceptions.UserError] instead of running the tool. What a `prepare_tools` or other wrapper changes in the listed tool doesn't count. For a `DynamicCapability`, DBOS reuses the capability resolved for the run inside those steps. The capability factory itself runs in workflow code and re-runs when a workflow recovers, so like all workflow code it must be deterministic given the run's `deps`: construct the toolset in the factory and leave its I/O to the steps.

A toolset contributed by a [capability](../capabilities/overview.md) — a [`Capability`][pydantic_ai.capabilities.Capability] with `tools=`, or a locally-running [`MCP`][pydantic_ai.capabilities.MCP] server — derives its `id` from the capability's own [`id`][pydantic_ai.capabilities.AbstractCapability.id], so set `Capability(id='...', tools=[...])` or `MCP(id='...', url='...')`. An `MCP` resolves its `id` in precedence order: an explicit `id=`, then a `native=MCPServerTool(...)` id, then the server URL's hostname. Two `MCP` capabilities on one host are rejected, so give each an explicit `id`. A bare non-URL local client (e.g. `MCP(local=Path(...))`) with none of these stays id-less and must be given an explicit `id` to be used here.

Function tools and event stream handlers registered on the agent directly or through another capability are not automatically wrapped by DBOS. An `event_stream_handler=` passed to `DBOSDurability` runs inside a DBOS step and receives live-streamed events. For directly registered tools and handlers, you can decide how to integrate them:

* Decorate with `@DBOS.step` if the function involves non-determinism or I/O.
* Skip the decorator if durability isn't needed, so you avoid the extra DB checkpoint write.
* If the function needs to enqueue tasks or invoke other DBOS workflows, run it inside the agent's main workflow (not as a step).

A function tool running in the workflow can load an [on-demand capability](../capabilities/on-demand.md) with [`ctx.load_capability()`][pydantic_ai.tools.RunContext.load_capability], but a tool running as a step can't; see [Loading a capability from code](../capabilities/on-demand.md#loading-from-code-durable).

[`ModelFallback`][pydantic_ai.capabilities.ModelFallback] falls back from a streamed response its response handlers reject. Workflows started before it did so keep accepting such a response, with the warning it gave then, so that they recover with the steps they recorded: a run [patches](https://docs.dbos.dev/python/tutorials/upgrading-workflows) its workflow when the handlers reject a streamed response, and a workflow without the patch marker accepts it.

A [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] applies its `sequential=True` and `defer_loading=True` to the [`Tool`][pydantic_ai.tools.Tool] instances it holds. Workflows started before Pydantic AI did so keep listing those tools without them, so that they recover with the steps they recorded: a run holding such a tool [patches](https://docs.dbos.dev/python/tutorials/upgrading-workflows) its workflow when it starts, and a workflow without the patch marker gets the old listing.

A [custom toolset](../toolsets.md#building-a-custom-toolset) subclassing [`AbstractToolset`][pydantic_ai.toolsets.AbstractToolset] isn't one of the types above, so its own `get_tools()` and `call_tool()` run in workflow code rather than in a step. That's fine if they perform no I/O and are deterministic. If they do perform I/O, either move that I/O into function tools on a [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset], each decorated with `@DBOS.step` as described above (DBOS otherwise runs function tools in workflow code), or return the toolset from a dynamic toolset or a [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability], whose tool listing and tool calls both run inside steps. DBOS wraps neither a function toolset's listing nor its calls, so an overridden `get_tools()` or `call_tool()` is not covered either: the I/O belongs in tool functions decorated with `@DBOS.step`. See [Custom toolsets and durable execution](../toolsets.md#custom-toolsets-and-durable-execution).

All other agents and toolsets are supported.

### Tools with Side Effects

A plain function tool runs as workflow code. Recovering a workflow runs its code again from the start and skips only the recorded steps, so every tool call the workflow made runs again, even one whose effect happened many steps before the crash. A tool that charges a card, sends an email or writes to another system can therefore repeat its effect each time the workflow recovers.

Put the call in a `@DBOS.step`, so a recovered workflow replays its recorded result instead of calling again. A crash in the middle of the step, after the effect happened but before DBOS recorded the result, still runs the step again, so also pass the external system an idempotency key. Key it on `f'{DBOS.workflow_id}:{ctx.run_step}:{ctx.tool_call_id}'`:

```python {title="dbos_side_effects.py"}
import httpx
from dbos import DBOS

from pydantic_ai import Agent, RunContext
from pydantic_ai_harness.dbos import DBOSDurability

agent = Agent('{{ openai:medium }}', name='support', capabilities=[DBOSDurability()])


@DBOS.step()  # (1)!
async def issue_refund(order_id: str, idempotency_key: str) -> str:
    async with httpx.AsyncClient() as client:
        response = await client.post(
            'https://payments.example.com/refunds',
            json={'order_id': order_id},
            headers={'Idempotency-Key': idempotency_key},  # (2)!
        )
        response.raise_for_status()
        return response.json()['refund_id']


@agent.tool
async def refund_order(ctx: RunContext, order_id: str) -> str:
    """Refund an order."""
    key = f'{DBOS.workflow_id}:{ctx.run_step}:{ctx.tool_call_id}'  # (3)!
    return await issue_refund(order_id, key)
```

1. A recovered workflow replays the step's recorded result instead of calling the payments API again.
2. Covers a crash in the middle of the step, which runs it again.
3. Computed in workflow code, where it comes out the same when the workflow is recovered.

The key is stable across recovery: the tool call ID, including the `pyd_ai_` ID Pydantic AI generates when a provider sends none, comes from the response of the model request step, which DBOS recorded. The tool call ID isn't unique on its own, as some providers reuse tool call IDs across responses, so the key includes the run step as well.

A workflow forked with [`DBOS.fork_workflow`](https://docs.dbos.dev/python/reference/contexts#fork_workflow) gets a new workflow ID, so its keys differ from the original's and a tool call the fork runs again repeats its effect. If a forked workflow must not repeat it, build the key from an ID you pass in as a workflow input instead of `DBOS.workflow_id`. DBOS only recovers a workflow on the [application version](https://docs.dbos.dev/python/tutorials/upgrading-workflows) it started on, so after a deploy that changes the version, an older workflow continues only through a fork.

To find out after a crash which tool calls completed and which may or may not have had their effect, Pydantic AI Harness's [`StepPersistence`](step-persistence.md) keeps a [tool-effect ledger](step-persistence.md#what-it-gives-you) that works alongside `DBOSDurability`.

### Human-in-the-Loop

A tool that [requires approval](../deferred-tools.md#human-in-the-loop-tool-approval) or is executed externally ends the run with [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output. On DBOS, end the workflow there as well, and resume the conversation in a new workflow with the stored history and the [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults]. Nothing stays pending while a person decides, so you can deploy in between:

```python {title="dbos_human_in_the_loop.py" test="skip - runs a DBOS workflow, which needs DBOS launched"}
from dbos import DBOS

from pydantic_ai import Agent, Conversation, DeferredToolRequests, DeferredToolResults
from pydantic_ai_harness.dbos import DBOSDurability

agent = Agent(
    '{{ openai:medium }}',
    name='support',
    output_type=[str, DeferredToolRequests],
    capabilities=[DBOSDurability()],
)


@agent.tool_plain(requires_approval=True)
async def close_account(user_id: str) -> str:
    """Close a user's account."""
    return f'Account {user_id} closed'


@DBOS.workflow()
async def chat(
    prompt: str | None,
    conversation: Conversation | None = None,
    deferred_tool_results: DeferredToolResults | None = None,
) -> Conversation:
    result = await agent.run(
        prompt, conversation=conversation, deferred_tool_results=deferred_tool_results
    )
    return result.conversation  # (1)!


async def main():
    conversation = await chat('Please close my account, my user ID is 42.')
    requests = conversation.deferred_tool_requests
    if requests is not None:  # (2)!
        results = requests.build_results(approve_all=True)  # (3)!
        conversation = await chat(None, conversation, results)
```

1. The conversation keeps the pending [`deferred_tool_requests`][pydantic_ai.conversation.Conversation.deferred_tool_requests], so it's everything the next workflow needs. Workflow inputs and outputs are stored with DBOS's serializer, like any other.
2. In an application, store the conversation, as [Pausing a conversation](../deferred-tools.md#pausing-a-conversation) shows, and start the next workflow once someone has answered.
3. The approved call runs in the new workflow, so key its side effects as in [Tools with Side Effects](#tools-with-side-effects).

A [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler that takes a [resume token](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token) raises a [`UserError`][pydantic_ai.exceptions.UserError] on DBOS until a DBOS waiter lands ([#13200](https://github.com/pydantic/pydantic-ai/issues/13200)). A handler with two parameters, `(ctx, requests)`, runs in workflow code, so it may wait inside the workflow by awaiting [`DBOS.recv_async`](https://docs.dbos.dev/python/reference/contexts#recv_async), which DBOS records, and return the `DeferredToolResults` your approval endpoint sends with `DBOS.send_async`. Put the notification that asks for a decision in a `@DBOS.step`, so recovery doesn't send it again. Set `timeout_seconds` explicitly, as the default is 60 seconds; on a timeout, `recv_async` returns `None`, the handler declines, and the run ends with `DeferredToolRequests` output. While it waits, the workflow stays `PENDING`, and the run's [`timeout=`](#run-timeouts) and any `SetWorkflowTimeout` keep counting. A waiting workflow only recovers on the application version it started on, which DBOS computes from a hash of your workflow source unless you set it, so pin `application_version` if you may deploy while it waits.

Tools that [run in the background](background-tools.md) finish before the run pauses for deferred calls, but they're in-process tasks that aren't recovered after a crash.

### Agent Run Context and Dependencies

By default, DBOS checkpoints workflow inputs/outputs and step outputs into a database using [`pickle`](https://docs.python.org/3/library/pickle.html). But you can optionally supply a [custom serializer](https://docs.dbos.dev/python/reference/contexts#custom-serialization) through DBOS configuration. So what crosses DBOS's serializer must be serializable: the results of tools that run in a step or child workflow, and the arguments of your own workflow. The [dependencies](../dependencies.md) object you pass to [`Agent.run()`][pydantic_ai.agent.Agent.run] / [`Agent.run_sync()`][pydantic_ai.agent.Agent.run_sync] only crosses it when a tool runs in a [child workflow](#child-workflows), which takes it as an input, or when you pass it to your own workflow, as the deprecated [`DBOSAgent`][pydantic_ai.durable_exec.dbos.DBOSAgent] does on every run; otherwise the run keeps it in the workflow's process.
You may also want to keep the inputs and outputs small (under \~2 MB). PostgreSQL and SQLite support up to 1 GB per field, but large objects may impact performance.

If you don't pass `run_id` or `conversation_id` to [`Agent.run()`][pydantic_ai.agent.Agent.run] in a workflow, the defaults are derived from the workflow ID rather than generated at random, so a recovered workflow keeps the IDs its completed steps already saw.

### Workspaces

Attach the [workspace](../workspace.md) capability, such as `LocalWorkspace`, when you construct the agent, and use `ctx.workspace` as in any run. Each workspace call made in workflow code, including from function tools, which DBOS runs in the workflow, is a step, so file contents and command output count toward the [size guidance above](#agent-run-context-and-dependencies).
A tool that runs in a [child workflow](#child-workflows) records its workspace calls as steps of the child workflow instead, after one more step that reattaches to the workspace.

DBOS stores workflow-side workspace call arguments (commands, `env=`, file contents) in history.
Keep secrets in the workspace capability's `env=` instead of passing them to workspace calls;
calls from function tools run in the workflow too, so their arguments are stored as well. Protect stored history with an appropriate payload codec.

Adding a workspace to an agent changes its workflows' steps, so let in-flight workflows finish or
deploy the change as a new application version; DBOS can't recover a workflow started before it.

### Model Selection at Runtime

[`Agent.run(model=...)`][pydantic_ai.agent.Agent.run] supports both model strings (like `'{{ openai:medium }}'`) and model instances. A model instance can't be serialized across the step boundary, and rebuilding one from its `model_id` string would build a *different* model — the same model name on whatever provider the worker's environment implies, so the request would go to another endpoint with other credentials. An instance that isn't registered ahead of time is therefore rejected with a `UserError`. There are two ways to use a specific instance: pre-register it by passing a `models` dict to [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability] and reference it by key (or pass the registered instance), or pass a model-name string and build the instance inside the step with a [`ResolveModelId`](../capabilities/resolve-model-id.md) capability — the right choice when the model depends on the run's `deps`, e.g. per-user credentials. Model-name strings themselves never need registering. The agent's own model, set at construction, is always available as the default.

To use a test model with an agent built at module level, register it in your test setup with `register_model()` on the same `DBOSDurability` instance, then select it with [`agent.override(model=...)`][pydantic_ai.agent.Agent.override], by key or by that instance:

```python {test="skip - fragment: durability, agent and my_workflow are defined in the reader's app" lint="skip"}
durability.register_model('test', FunctionModel(my_model_function))
with agent.override(model='test'):
    result = await my_workflow()
```

The registered key is the identity sent across the step boundary. A registration lives in its process, so a replacement worker in another process has to register the same key.

To customize how a model string is built — a custom provider, or per-user credentials carried on the run's `deps` — add a [`ResolveModelId`](../capabilities/resolve-model-id.md) capability before `DBOSDurability`: it gets first crack at every string, and the resolver runs again inside the step with the run's actual `deps`, so it must be deterministic for a given `(model_id, deps)` and must not perform external I/O.

### Capabilities at Runtime

Attach capabilities that contribute executing toolsets or durable operations when the agent is constructed, so `DBOSDurability.for_agent()` can register their steps before the application starts. A per-run capability that only adds hooks, instructions or settings is allowed; one that contributes an executing toolset or `@durable_operation` methods, wraps the run's toolsets (`get_wrapper_toolset`), supplies a workspace (`get_workspace`), or chooses or wraps the model (`resolve_model_id`, `get_model` or `get_wrapper_model`), still raises a `UserError`. Only an [`ExternalToolset`][pydantic_ai.toolsets.ExternalToolset], or a [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] whose tools are all async and set [`durable=False`](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit), counts as a non-executing contribution: DBOS refuses any other per-run `FunctionToolset`, so its tools never run outside a step unnoticed. This exemption applies to per-run capabilities, not raw `agent.run(toolsets=...)`, whose existing restrictions are unchanged. A capability whose [`durable_traits()`][pydantic_ai.capabilities.AbstractCapability.durable_traits] sets `safe_at_runtime=True`, like [`Instrumentation`][pydantic_ai.capabilities.Instrumentation], skips this check. Outside a workflow the durability capability is transparent, so per-run capabilities are fine there.

Inside a workflow, the deprecated `DBOSAgent` refuses a per-run capability that can't run durably at all, such as [`PlaywrightBrowser`](playwright.md), [`CDPBrowser`](cdp-browser.md) or [`IPythonCodeMode`](ipython-code-mode.md): passing one to `agent.run(capabilities=[...])` raises a `UserError`, as wrapping an agent that uses one does.

[`agent.override(capabilities=...)`][pydantic_ai.agent.AbstractAgent.override] replaces the agent's capabilities, so build its list from `agent.effective_root_capability.capabilities` to keep the bound [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability]: a list without it raises a [`UserError`][pydantic_ai.exceptions.UserError]. Inside a workflow, the capabilities the list adds are held to the same rule as `agent.run(capabilities=[...])`.

### Streaming

[`Agent.run_stream()`][pydantic_ai.agent.Agent.run_stream] and [`Agent.run_stream_events()`][pydantic_ai.agent.Agent.run_stream_events] work inside a DBOS workflow, but their events are buffered rather than delivered in real time. The model stream runs inside the durable step, and once the step completes the workflow replays its final response: each part arrives as one [`PartStartEvent`][pydantic_ai.messages.PartStartEvent] carrying its full content, rather than as the deltas the model streamed, so the deltas aren't recorded in the step's result.

For handlers with I/O side effects, pass `event_stream_handler=` to [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability]. Model events are delivered live inside each model-request step, while each tool event is delivered in its own event-handler step. As with any DBOS step, a handler may run more than once if the workflow recovers before its step is checkpointed, so keep its side effects idempotent. A [`ModelResponseRejectedEvent`][pydantic_ai.messages.ModelResponseRejectedEvent] gets its own step too, except in a workflow started by an earlier version, which didn't hand it to the handler and recovers the same way: a `DBOS.patch_async()` marker tells the two apart. A model-request step that DBOS retries in the same process streams its response again, and each model event's [`origin`](../agent.md#replaced-responses) records which execution of the step streamed it, so a handler can tell the executions apart. DBOS keeps a step's attempt count in memory, so a step that runs again when a recovered workflow resumes it starts over at `execution_attempt=1`, and its events can't be told apart from the first run's.

Upgrading to this version adds two event stream handler steps to a run in which stateless [`OpenAICompaction`][pydantic_ai.models.openai.OpenAICompaction] compacts, for its [compaction events](../capabilities/compaction.md#compaction-events), so workflows already in flight that compact this way and have an `event_stream_handler` recover with a different step sequence: let them finish on the previous version before upgrading, or fork them from a step before the compaction. Workflows without an `event_stream_handler`, or that don't use `OpenAICompaction(stateless=True)`, are unaffected by that.

With [`ModelFallback`][pydantic_ai.capabilities.ModelFallback], or a hook of your own that raises [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest], stateless `OpenAICompaction` now compacts in each request attempt, for the model serving it. Every attempt that reaches compaction emits a compaction start event, even when its candidate isn't an `OpenAIResponsesModel` and declines to compact; only an `OpenAIResponsesModel` candidate makes the compaction call. When an attempt fails, its compaction is discarded and a later `OpenAIResponsesModel` candidate compacts again. Stateless `OpenAICompaction` also makes a run retry a request that exceeds the model's context window, even without `ModelFallback`: the request is compacted and sent again, which is one more compaction call and one more model request. A workflow already in flight that used stateless `OpenAICompaction` and hits either case can therefore recover with extra steps; let it finish on the previous version, or fork it from a step before the compaction. Without `ModelFallback`, a hook that raises `RetryModelRequest`, or an overflow, a step makes one attempt and compacts once, as before.

An event emitted with [`ctx.emit()`][pydantic_ai.tools.RunContext.emit] inside a tool call takes its handler step's journal position at emission, before the tool's later durable calls. The handler still runs in the stream consumer, in emission order and after immediate capability listeners settle. `emit` does not wait for the handler, so a handler can depend on later tool work and a tool can emit progress before waiting for a consumer's response. Emissions from hooks outside tool calls retain their existing step ordering.

!!! warning "Compatibility impact: recorded event-handler step order"

    Reserving handler positions changes the recorded step sequence of tools that emit events and make durable calls. Before upgrading, let in-flight workflows finish or deploy the upgrade as a new DBOS application version. Recovering an older workflow with the new code can raise `DBOSUnexpectedStepError`. Runs without a durability handler and legacy-wrapper workflows retain their existing step sequence.

!!! warning "Compatibility impact: upgrading across v2.60.0 or v2.62.0 with an event stream handler"

    Two releases added events that a durability `event_stream_handler=` receives, each in an event-handler step of its own, so they change the recorded step sequence of the workflows that emit them:

    - v2.60.0 ([#9405](https://github.com/pydantic/pydantic-ai/pull/9405)) emits a [`ToolAvailabilityDeltaEvent`][pydantic_ai.messages.ToolAvailabilityDeltaEvent] when a tool joins the agent's tools mid-run, such as one a [`PrepareTools`][pydantic_ai.capabilities.PrepareTools] callback or a dynamic toolset starts offering after the first model request. Its step starts before the next model request.
    - v2.62.0 ([#11111](https://github.com/pydantic/pydantic-ai/pull/11111)) emits a [`ModelSettingsDeltaEvent`][pydantic_ai.messages.ModelSettingsDeltaEvent] when a model request's `thinking` effort level differs from the one in effect: on the first model request that names a level, as `thinking='low'` in model settings or [`Thinking(effort='high')`][pydantic_ai.capabilities.Thinking] do, and again whenever it changes after that. Its step starts before that model request. A run whose `thinking` never names a level, such as one that only uses `thinking=True`, emits none.

    A workflow that got past one of those points on an earlier release has a model-request step recorded where the upgraded code now starts an event-handler step, so recovering it can raise `DBOSUnexpectedStepError`. This affects workflows with a durability `event_stream_handler=` that are in flight across the upgrade. Workflows without one, and workflows started after the upgrade, are unaffected. Before upgrading past either release, let those workflows finish or deploy the upgrade as a new DBOS application version.

Alternatively, register [`ProcessEventStream`][pydantic_ai.capabilities.ProcessEventStream]. Its handler runs in workflow code and must be deterministic because it re-runs on workflow replay. Tool and final-output events arrive live, while model events are replayed from the final response after each model request completes. For examples, see the [streaming docs](../agent.md#streaming-all-events).

A durability `event_stream_handler=` and a separately registered `ProcessEventStream` are two distinct handlers, and each fires once. The durability handler receives live events inside the durable step, while `ProcessEventStream` sees the buffered replay in workflow code.

A per-run handler passed to `Agent.run(event_stream_handler=...)` also runs workflow-side against replayed model events.

A tool call that runs in a DBOS step or child workflow — an MCP or dynamic-toolset tool, or a function tool with `child_workflow` metadata — and a capability's [`durable_operation`][pydantic_ai.capabilities.durable_operation] carry what they emit with [`ctx.emit()`][pydantic_ai.tools.RunContext.emit] and enqueue with [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue] in their recorded result. The workflow queues those messages when the step returns, and when it fails: the error the step raises carries what it enqueued and emitted before it raised, or what its last attempt did once its retries are used up, and recovery gets that error back from DBOS with them. That needs DBOS's default serializer, which pickles the error it records: a custom serializer, such as DBOS's portable JSON one, records only the error's message, name, code and data, so with one a failed step's messages and events are dropped, on the first run as on a recovery. An event is still delivered live while the step runs, and recovery, which replays the recorded result without re-running the step, emits the recorded events again, before the tool's result event, and queues the messages again. A crash after a live emit but before the step's result is recorded runs the step again, so that event can be delivered twice. Other steps don't carry them: inside an `event_stream_handler`'s step, a step you open yourself with `@DBOS.step`, or a step of the deprecated `DBOSAgent`, `ctx.enqueue()` raises a [`UserError`][pydantic_ai.exceptions.UserError], as recovery would drop the message, and an emitted event is delivered when the step actually runs and *not* re-emitted on recovery, like a log line. Plain function tools and [capability](../capabilities/overview.md) hooks run in workflow code, where an emit re-runs with the rest of the workflow. Capability listeners registered with [`@on_event`][pydantic_ai.capabilities.on_event] run in workflow code too, so they re-run on recovery and must be deterministic; keep I/O in a durability `event_stream_handler=`, which runs in its own step. [`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight] raises a [`UserError`][pydantic_ai.exceptions.UserError] throughout a DBOS run (see [#16537](https://github.com/pydantic/pydantic-ai/issues/16537)): DBOS identifies each recorded step by the order it starts in, so on recovery work running alongside the run could start its steps in a different order and read the recorded result of another step. See [Work that outlives a step](../capabilities/custom.md#in-flight-work).

Because the model stream is consumed inside the step, cancelling it from the workflow side (e.g. with [`AgentStream.cancel()`][pydantic_ai.result.AgentStream.cancel]) is not available across the durable boundary.

[`CancellationToken`][pydantic_ai.CancellationToken] cannot be passed to a DBOS durable run, and [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel] raises a clear [`UserError`][pydantic_ai.exceptions.UserError] inside a step-wrapped unit (a dynamic or MCP tool, or an `event_stream_handler`) whose recorded result would replay without re-running on recovery. A plain function tool runs at workflow level under DBOS, where `cancel()` works and is replay-consistent. To stop a run from outside, cancel the DBOS workflow. DBOS aborts the run with its own exception rather than an `asyncio.CancelledError` (`DBOSWorkflowCancelledError`, or `DBOSWorkflowConflictIDError` on dbos 3.2 and later), but the run's state is attached to it all the same, so catching it inside the workflow and calling [`RunCancelled.from_cancellation()`][pydantic_ai.exceptions.RunCancelled.from_cancellation] recovers the [message history after cancellation](../agent.md#message-history-after-cancellation). The `DBOSAwaitedWorkflowCancelledError` the workflow's caller receives doesn't carry it, as DBOS builds that error from the workflow's recorded status. A workflow that fails with an [`AgentRunError`][pydantic_ai.exceptions.AgentRunError] stores the run's whole [`conversation`][pydantic_ai.exceptions.AgentRunError.conversation] with the recorded error; catch the error in the workflow to keep it out.

[`Agent.run_stream_sync()`][pydantic_ai.agent.Agent.run_stream_sync] is not for workflow code: it requires no running event loop and wraps `run_stream()`. Under [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability], use the buffered async streaming APIs above or [`Agent.run()`][pydantic_ai.agent.Agent.run] with an event stream handler. Outside a workflow, an agent with `DBOSDurability` behaves like a normal agent, so `run_stream_sync()` works as usual. (Wrapper `DBOSAgent` forbids `run_stream` inside workflows — use `run` + event stream handler there.)

### Run Timeouts

A run's [`timeout=`](../timeouts.md#bounding-a-whole-run) works inside a workflow. The run's start time is recorded as a `{name}.run_start_time` step, so a recovered workflow keeps the deadline the run started with, and may find it has already passed. When the deadline passes, the run raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut] in workflow code, where you can catch it. The deprecated `DBOSAgent` rejects `timeout=`.

The deadline bounds the agent run, not the workflow. To bound the whole workflow as well, start it inside DBOS's `SetWorkflowTimeout`, which cancels the workflow when it expires.

### Counting Tokens Before a Request

With [`count_tokens_before_request=True`](../agent.md#usage-limits), the token count runs as a `{name}__model.count_tokens` step ahead of each model request step, so recovery replays the recorded count instead of calling the provider again.

!!! warning "Compatibility impact: recorded token-count steps"

    Recording the count as a step adds a step ahead of each model request step of a run that sets `count_tokens_before_request=True`. Before upgrading, let in-flight workflows that set it finish, or deploy the upgrade as a new DBOS application version. Recovering an older workflow with the new code can raise `DBOSUnexpectedStepError`. Runs without `count_tokens_before_request` keep their existing step sequence.

### Suspended Turns and Background Mode

When a provider pauses a model turn mid-flight (Anthropic `pause_turn`) or runs it as a server-side job that's polled until it's ready ([OpenAI background mode](../models/openai.md#background-mode)), each segment runs in a separate model request step, and the wait between polls is a durable `DBOS.sleep` step, so recovery skips completed waits. The suspended [`ModelResponse`][pydantic_ai.messages.ModelResponse] and background job ID are checkpointed between segments, while the final response is merged and usage is recorded once. A [`message_history`](../message-history.md) ending in a suspended response is passed to the first step. Size step timeouts for one provider round trip. If an error abandons a suspended job, its provider teardown runs in a dedicated cancellation step. [Batched requests](../batch.md#durable-execution) work the same way: submitting a request and each check on its batch are separate steps, with durable sleeps between checks.

### Waiting for approvals and answers

A [`HandleDeferredToolCalls`](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token) handler that takes a resume token, and Pydantic AI Harness's [`AskUser`](ask-user.md), get an answer on a deferred tool call without ending the run, through [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]. Under `DBOSDurability`, in workflow code, the workflow records the wait, so a person can take days and a recovered workflow keeps waiting without asking again. [The same agent on DBOS](../capabilities/handle-deferred-tool-calls.md#the-same-agent-on-dbos) shows an approval flow end to end.

- **The token names the workflow**: it's `<workflow ID>:<event key>`, where the event key is a UUID a `{agent}__external_event.{name}` step draws for each wait (`{agent}` is the `DBOSDurability` name, and `{name}` the wait's: the `name` of `HandleDeferredToolCalls`, `'deferred_tool_calls'` by default, or `'ask_user_question'` for `AskUser`), so a token for an earlier wait never resolves a later one.
- **The handler runs in a `{agent}__external_event.{name}.ask` step**, in the workflow's process, with the run's own [`RunContext`][pydantic_ai.tools.RunContext]. The step records its result, so a recovered workflow doesn't call it again, and an answer it returns in place is reused. It takes DBOS's default step options, so DBOS doesn't retry it when it fails, but a step that was running when the process died runs again on recovery: keep it quick and idempotent, for example by keying the message it sends on the token.
- **The answer is a DBOS message**: [`resolve_external_event(token, payload)`][pydantic_ai.durable_exec.dbos.resolve_external_event] sends it to the workflow on a topic of the wait's own, and [`fail_external_event(token, reason)`][pydantic_ai.durable_exec.dbos.fail_external_event] ends the wait without an answer. Both use `DBOS.send_async` from a process that launched DBOS, or the `client=` you pass, a `DBOSClient` for the application's system database, from anywhere else. The message is in DBOS's portable JSON format, so the workflow reads it whatever serializer the sender has. The workflow receives it with `DBOS.recv_async`, which records it; the first message ends the wait, and DBOS doesn't store a later one for the same token. A message sent before the workflow starts waiting is kept until it does. When no workflow has the ID, sending raises DBOS's `DBOSNonExistentWorkflowError`.
- **A `timeout` is the receive's timeout**: DBOS records when it expires as a `DBOS.sleep` step, so a recovered workflow keeps the original deadline. A message already sent when a recovered workflow reaches the receive still ends the wait, even if it arrived after the deadline while no process was running the workflow. When it expires, the wait raises [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError], and `HandleDeferredToolCalls` denies the pending calls. Without a `timeout`, the receive waits a hundred years.
- **A fork taken mid-wait waits on its own**: a workflow forked with `DBOS.fork_workflow` while a wait is pending replays the same event key, but under the fork's workflow ID, so an answer sent with the original token reaches only the original. To resolve the fork's wait, pass a token that names the fork, `<fork workflow ID>:<event key>`; otherwise it waits until its timeout, a hundred years when none is set.

The event key is in the workflow's recorded steps and isn't a secret: anyone who can write to the system database can send the workflow a message and resolve its waits without going through your approval endpoint, so protect the system database as you would the workflows themselves, and authorize the approver in your endpoint.

!!! warning "Compatibility impact: recorded wait steps"

    A wait records four steps in the workflow (the key, the handler's answer, the receive and its timeout), or two when the handler answers in place, and their names include the wait's `name`. Changing a wait's `name`, or adding or removing a wait, changes the step sequence, so let in-flight workflows finish or deploy the change as a new DBOS application version. Recovering an older workflow with the new code can raise `DBOSUnexpectedStepError`.

Waiting from inside a step, such as an MCP tool call, isn't possible: the wait has to be recorded by the workflow, so `wait_for_external_event` raises a `UserError` there.

### Delegating to Another Agent

A tool that [delegates to another agent](../multi-agent-applications.md#agent-delegation) needs that agent to have its own `DBOSDurability` with a unique `name`: the nested agent's step and child workflow names are prefixed with it, and without the capability its model requests would run as unrecorded workflow code.

Called from a plain function tool, the nested run records its steps in the parent workflow's history, alongside the parent's own. When parallel tool calls run the nested agent at the same time, recovery can hand one call's recorded results to another, as [Concurrent Agent Runs](#concurrent-agent-runs) describes. Don't call the nested agent from inside a `@DBOS.step`: DBOS runs a step called from a step as a plain function, so none of the nested run's model requests are recorded.

Run the delegating tool in a [child workflow](#child-workflows) instead, so the nested run gets a history of its own. To select it for a tool you don't decorate yourself, pass `SetToolMetadata(tools=[...], dbos={'child_workflow': ChildWorkflowConfig(...)})` to the parent agent.

### Child workflows

An async function tool can run as a DBOS [child workflow](https://docs.dbos.dev/python/tutorials/workflow-tutorial) instead of in the parent workflow's code. This is useful when the tool runs a nested agent with its own `DBOSDurability`: the nested model requests and tool calls are recorded as steps in the child's history instead of the parent's, and recovery resumes the child from its own checkpoints.

Set the tool's `'dbos'` metadata to a dictionary whose only key is `'child_workflow'`, with a [`ChildWorkflowConfig`][pydantic_ai.durable_exec.dbos.ChildWorkflowConfig] value, directly or with [`SetToolMetadata`][pydantic_ai.capabilities.SetToolMetadata]:

```python {title="dbos_child_workflow.py"}
from dbos import DBOS

from pydantic_ai import Agent
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.dbos import ChildWorkflowConfig, DBOSDurability

researcher = Agent('{{ openai:medium }}', name='researcher', capabilities=[DBOSDurability()])

delegation = FunctionToolset(id='delegation')


@delegation.tool_plain(
    metadata={'dbos': {'child_workflow': ChildWorkflowConfig(workflow_timeout_sec=600)}}
)
async def research(topic: str) -> str:
    """Research a topic in depth."""
    result = await researcher.run(f'Research: {topic}')
    return result.output


lead = Agent(
    '{{ openai:medium }}', name='lead', toolsets=[delegation], capabilities=[DBOSDurability()]
)


@DBOS.workflow()
async def lead_workflow(prompt: str) -> str:
    result = await lead.run(prompt)
    return result.output
```

Each `research` call starts a `lead__function_toolset__delegation.call_tool__child_workflow` workflow. Tools registered on the agent itself (with `Agent(tools=...)`) start a `lead__function_toolset__<agent>.call_tool__child_workflow` workflow. The tool arguments, the serialized run context, and `deps` are the child's workflow inputs, so they must be serializable. Context fields that aren't serialized, like `ctx.messages`, as well as `ctx.in_flight`, raise a `UserError` in the tool. What the tool emits with `ctx.emit()` and enqueues with `ctx.enqueue()` is carried in the child workflow's result and reaches the parent's run when the call returns. An exception raised by the tool body fails the child workflow and reaches the parent's tool call.

The child workflow's ID is derived from the parent workflow ID, the run ID, the run step, the tool call ID, and how many times the call has run (a capability can run it again). Recovery matches each tool call to its own child, even when parallel tool calls start their children in a different order than before the crash. If you pass `run_id=`, give each run in a workflow a different ID, and the same ID when the workflow re-executes on recovery.

The tool's result is recorded as the child's output, along with the usage the child added to `ctx.usage`, for example through a nested run given `usage=ctx.usage`. The child runs in the parent's process and gets the parent run's `deps` object, so changes the tool makes to it reach the parent only when the parent's own execution runs the child body. They're lost when recovery hands the parent the child's recorded result instead, and when it resumes an interrupted child, which DBOS reruns from its recorded inputs. A per-run budget the tool keeps in `deps`, like a cap on how often it runs, therefore becomes unreliable when the tool moves from the parent workflow, where function tools run by default, into a child workflow. Enforce it from the parent instead, in a tool hook like `before_tool_execute`, which runs in the parent workflow with its live `deps`. What nested runs inherit from their parent is discussed in [pydantic-ai#13135](https://github.com/pydantic/pydantic-ai/issues/13135).

#### Usage and usage limits

The usage a child records is added to the parent run's usage when its result arrives, on recovery too, including with a `ModelRetry` or another control-flow exception. The parent's [token and cost limits](../agent.md#usage-limits) are checked right then, its request limit before its next request, and its tool call limit before the next batch of tool calls the model requests.

- The child gets a copy of the parent's usage as it was when the child started. Parallel children don't see each other's usage, so together they can exceed a limit before the parent raises [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded].
- A child workflow that fails returns no usage.
- A workflow started by an earlier version recovers as it did then: the child shares the parent's live usage, and its recorded result adds nothing. A `DBOS.patch_async()` marker tells the two apart, which a run on an agent with child workflows records as it starts.

Child workflows are only supported for async tools in a [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] with a unique `id`. Select the child workflow before the agent is constructed, in the tool's metadata or with a `SetToolMetadata` passed to the agent: that's when its toolset registers the child workflow, which DBOS must have before `DBOS.launch()` to recover it. A tool decorated with `@agent.tool` after construction raises a `UserError` inside a workflow, and a `SetToolMetadata` passed at run time, or a `prepare` function that adds the metadata, is only honored in toolsets that already register a child workflow: in any other toolset the tool runs in the parent workflow. DBOS hashes registered workflows into the [application version](https://docs.dbos.dev/python/tutorials/upgrading-workflows) it computes, so adding a child workflow, or renaming its toolset `id` or agent `name`, is a version change: let in-flight workflows finish or pin `application_version` before such deploys.

A child workflow inherits its parent's deadline. `ChildWorkflowConfig(workflow_timeout_sec=...)` gives it a timeout of its own, and DBOS's [`SetWorkflowTimeout(None)`](https://docs.dbos.dev/python/reference/contexts#setworkflowtimeout) around a workflow you start yourself gives it none.

The child workflows Pydantic AI starts don't go through a queue. If a tool enqueues workflows itself and waits for them, don't enqueue them on a queue with a concurrency limit whose slots their waiting parents also hold: once parents fill every slot, no child can start, and the parents wait forever. Give the children a queue of their own, or start them directly. To give such a workflow a deterministic ID of your own, use [`SetWorkflowID`](https://docs.dbos.dev/python/reference/contexts#setworkflowid) with an ID built from the run, which stays the same when the parent is recovered:

```python {title="dbos_enqueue_children.py" test="skip - launches DBOS without the DBOS(config=...) set up earlier on the page"}
import asyncio

from dbos import DBOS, SetWorkflowID, SetWorkflowTimeout

from pydantic_ai import Agent, RunContext
from pydantic_ai_harness.dbos import DBOSDurability

researcher = Agent('{{ openai:medium }}', name='researcher', capabilities=[DBOSDurability()])


@DBOS.workflow()
async def research(topic: str) -> str:
    result = await researcher.run(f'Research: {topic}')
    return result.output


lead = Agent('{{ openai:medium }}', name='lead', capabilities=[DBOSDurability()])


@lead.tool
async def research_topics(ctx: RunContext, topics: list[str]) -> list[str]:
    """Research several topics in parallel."""
    handles = []
    for index, topic in enumerate(topics):
        workflow_id = f'{ctx.run_id}:{ctx.run_step}:{ctx.tool_call_id}:{index}'
        with SetWorkflowTimeout(None), SetWorkflowID(workflow_id):  # (1)!
            handles.append(await DBOS.enqueue_workflow_async('research', research, topic))
    return list(await asyncio.gather(*(handle.get_result() for handle in handles)))


async def main():
    DBOS.launch()
    await DBOS.register_queue_async('research', worker_concurrency=4)  # (2)!
```

1. `SetWorkflowTimeout(None)` keeps the parent's deadline off the child. Unless you pass `run_id=` to the run, the run ID is derived from the workflow ID, so like the key in [Tools with Side Effects](#tools-with-side-effects) it's stable when the parent is recovered and changes in a fork. The run step tells apart tool calls that reuse an ID.
2. A queue only for the children: the workflows running `lead` don't take its slots, so a waiting parent can't keep its children from starting.

### Concurrent Agent Runs

Every run of an agent records its model requests and tool calls as steps with the same names, and DBOS replays a recovered workflow's steps in the order they start, checking only their names. When one workflow runs the same agent more than once at the same time, like `asyncio.gather(agent.run(...), agent.run(...))` or parallel tool calls that each run the same nested agent, the runs can start their steps in a different order during recovery than they originally did. Recovery then hands each run the results the other one recorded, and the workflow carries on with them.

A run also patches its workflow when it starts if it holds a `Tool` instance that a `FunctionToolset` made sequential or deferred, or if its agent has [child workflow](#child-workflows) tools. If another run in the workflow starts a step at that moment, the workflow behaves as it did before that patch: it lists those instances' tools without `sequential` and `defer_loading`, or its child workflows share the parent's live usage and their recorded results [add nothing](#usage-and-usage-limits). If a patch was recorded, recovery can fail with `DBOSUnexpectedStepError` when another run starts a step while recovery checks for it.

Give each concurrent run a workflow of its own, so its steps are recorded and replayed in a sequence of their own: call a `@DBOS.workflow` function that runs the agent once, or run a tool that runs a nested agent in a [child workflow](#child-workflows).

```python {title="dbos_concurrent_runs.py"}
import asyncio

from dbos import DBOS

from pydantic_ai import Agent
from pydantic_ai_harness.dbos import DBOSDurability

agent = Agent('{{ openai:medium }}', name='geography', capabilities=[DBOSDurability()])


@DBOS.workflow()
async def answer(question: str) -> str:  # (1)!
    result = await agent.run(question)
    return result.output


@DBOS.workflow()
async def answer_both(first: str, second: str) -> list[str]:
    return list(await asyncio.gather(answer(first), answer(second)))
```

1. Called from another workflow, `answer` runs as a child workflow with steps of its own.

### Parallel Tool Execution

Under DBOS, tools are executed in parallel by default to minimize latency. Tool result events are emitted in tool-call order after all parallel tool calls complete.
It's equivalent to the behavior of [`with agent.parallel_tool_call_execution_mode('parallel_ordered_events')`][pydantic_ai.agent.AbstractAgent.parallel_tool_call_execution_mode].

!!! warning "Durable calls in parallel tools"

    DBOS requires durable steps to start in a deterministic order. When tools run concurrently, a tool that awaits one durable operation before starting another can interleave differently with sibling tools or their emitted-event handlers during replay. Recovery then fails or, when the reordered steps have the same name, hands one call's recorded results to another.

    For this pattern, set `parallel_execution_mode='sequential'` on [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability]. To run independent sequences concurrently, put each sequence in a separate [child workflow](https://docs.dbos.dev/python/tutorials/workflow-tutorial#running-async-steps-in-parallel).
Some work is known to run alongside other work, so it runs in a workflow of its own: the tool calls of a response that run at the same time when the run has a [workspace](../workspace.md) (each makes workspace calls, which are steps), a [`DynamicWorkflow`](../harness/dynamic-workflow.md) sub-agent call, an `InputGuardrail(parallel=True)` guard, and each workspace call [`RepoContext`](repo-context.md) makes alongside others as it loads a run's files, which it does on DBOS only when the workspace isn't on `LocalWorkspaceBackend` or `WindowsWorkspaceBackend` ([#14500](https://github.com/pydantic/pydantic-ai/issues/14500)). A call that runs in a [child workflow](#child-workflows) of its own keeps it. Before the work starts, it gets a step of the run's workflow, `<agent>__concurrent_unit`, in dispatch order; its own workflow, `<run workflow ID>-unit-<digest of the work's key>`, is run from that step, which records its result. Its own steps, including its workspace calls and a nested agent run's, are numbered in its own workflow. Recovery and a fork replay the step, or attach to the work's workflow by its ID. `DBOSDurability` registers the `<agent>__concurrent_unit` workflow only for an agent built with a workspace capability or a capability that runs such work, such as `DynamicWorkflow` or `InputGuardrail(parallel=True)` ([`runs_concurrent_work`][pydantic_ai.capabilities.DurableTraits.runs_concurrent_work]). DBOS computes one application version from every workflow registered in the process, so an application with none of these keeps its version, and one with any of them gets a new version (see the warning below). A `DynamicWorkflow` sub-agent built with none runs its unit in its orchestrator's workflow. A workspace given per run to an agent built without one is refused, as before.

The work runs in this process, with the run's own context, dependencies and DBOS identity, so only its result crosses DBOS's serializer. As in a step, what a tool call enqueues with `ctx.enqueue()` and emits with `ctx.emit()` is recorded with its result and applied again on recovery, an event dispatched immediately is delivered when the tool actually runs and isn't re-emitted on recovery, and `ctx.cancel()` and `ctx.submit_output()` raise: mark a tool that submits the run's output `sequential=True` or `durable=False` to run it in the run's own workflow. Inside it, `DBOS.workflow_id` is its own workflow's. Its workflow isn't a DBOS child of the run's, so cancelling or deleting the run's workflow doesn't reach it, even with `delete_children=True`: its ID starts with `f'{workflow_id}-unit-'`, so cancel or delete the workflows `DBOS.list_workflows(workflow_id_prefix=f'{workflow_id}-unit-')` lists too. DBOS recovers it alongside the run's. The work is handed to its workflow in the run's own process, so the two have to run in the same process: they do when DBOS recovers both, as it recovers each process's workflows, and the run executes a pending unit in its own process rather than queueing it. Resuming or forking a run's workflow on another worker leaves its pending units without their work, and they fail once the run's workflow ends.

Only what runs inside a tool call is in its workflow: a step another capability's `wrap_tool_execute` records before it calls `handler`, such as a [`durable_operation`][pydantic_ai.capabilities.durable_operation], is still the run's, so keep tools sequential if such a hook awaits before recording one. Rewinding the run's workflow with `DBOS.rewind_workflow` keeps its ID, so work dispatched again under the same key reuses its unit's recorded result; fork the workflow instead to run it again. A workflow recorded before this was patched runs that work as it did then, once DBOS recovers it. A run probes for the `DBOS.patch-pydantic_ai:concurrent_units` marker once per workflow: when it starts with a workspace, or else the first time it dispatches such work. A unit whose run's workflow has ended fails when DBOS recovers it instead of waiting to be handed its work.

!!! warning "New application version for applications with concurrent work"

    Registering `<agent>__concurrent_unit` changes DBOS's computed application version for the whole application, not just that agent, and DBOS doesn't automatically recover workflows started under another version. Before upgrading an application with an agent that has a workspace, `DynamicWorkflow` or `InputGuardrail(parallel=True)`, let its in-flight workflows finish, pin `application_version`, or enable DBOS patching, which fixes the version.

Set `max_tool_concurrency` on [`Agent`][pydantic_ai.Agent] to bound parallel step fan-out within
each run. This limit is independent of `parallel_execution_mode`; sequential mode remains a
stricter limit of one.

### Toolsets at Runtime

Pass every executing toolset that needs durable wrapping to the agent constructor so its steps are registered before the workflow runs. This includes [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset]: give it an explicit `id` and pass it to `Agent(toolsets=[...])`. The [`@agent.toolset`][pydantic_ai.agent.Agent.toolset] decorator registers after the engine's durable units were created, so under [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability] using it inside a workflow raises a `UserError`. The deprecated `DBOSAgent` doesn't run this check: inside a workflow it runs the step-wrapped toolset list frozen at wrap time, so a toolset registered that late is silently left out of the run.

Additional toolsets can be passed per run via `agent.run(toolsets=...)`. Non-executing toolsets like [`ExternalToolset`][pydantic_ai.toolsets.ExternalToolset], and [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset]s whose tools DBOS runs inline, are supported. [`MCPToolset`][pydantic_ai.mcp.MCPToolset]s and dynamic toolsets passed at runtime raise a `UserError`.

Toolsets swapped in with [`agent.override(toolsets=...)`][pydantic_ai.agent.AbstractAgent.override] inside a workflow are held to the same rule, as they also arrive after the agent's steps were registered. A toolset added at runtime also cannot reuse the `id` of one the agent was constructed with, as the `id` is what identifies which registered toolset's step a tool call is dispatched to.

### Sending messages to a running workflow

Attach [`Inbox`][pydantic_ai.capabilities.Inbox] (without a `source`) alongside
[`DBOSDurability`][pydantic_ai_harness.dbos.DBOSDurability] to let external callers send mid-run
messages via [`send_to_run`][pydantic_ai_harness.dbos.send_to_run]:

```python {test="skip - requires DBOS launch" gateway_toggle="skip"}
from dbos import DBOS

from pydantic_ai import Agent
from pydantic_ai.capabilities import Inbox
from pydantic_ai_harness.dbos import DBOSDurability, send_to_run

agent = Agent(
    '{{ openai:medium }}',
    name='assistant',
    capabilities=[DBOSDurability(), Inbox()],
)


@DBOS.workflow()
async def assistant_workflow(prompt: str) -> str:
    result = await agent.run(prompt)
    return result.output


async def steer(workflow_id: str) -> None:
    status = await send_to_run(
        workflow_id,
        'Focus only on the EU region.',
        message_id='steer-1',
    )
    if status == 'not_running':
        # The run already ended (or hasn't entered Inbox yet); start a follow-up workflow instead.
        ...
```

Each run opens a per-run notification topic and uses a closing-flag handshake over DBOS events so
`send_to_run` returns `'accepted'` or `'not_running'` without blocking on in-flight model or tool
steps. `message_id` is deduplicated for the lifetime of the targeted run, and rejected messages
stay isolated on the finished run's topic so they never leak into a later run. When nesting
multiple agents in one DBOS workflow, give each a distinct `Inbox(address=...)`.

If the run pauses on `DeferredToolRequests`, accepted messages are recorded in the paused history.
If the run instead pauses on `PendingModelResponse`, exits a finalized `run_stream()`, or fails
with an error, buffered messages remain on the closed `AgentRun.pending_messages` — which is
readable via `agent.iter()`, not via `agent.run()` or `run_stream()`. For application-owned
recovery across those exits, authorization, typed parts (such as `PeerMessagePart`), UI
inspection, or cross-engine mailbox transactions, pass an application-owned
[`InboxSource`][pydantic_ai.capabilities.InboxSource] instead (see
[Folding external messages into durable runs](../message-history.md#folding-external-messages-into-durable-runs)).


## Step Configuration

You can customize DBOS step behavior, such as retries, by passing [`StepConfig`][pydantic_ai.durable_exec.dbos.StepConfig] objects to the [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability] constructor:

- `mcp_step_config`: The DBOS step config to use for MCP server communication. No retries if omitted.
- `model_step_config`: The DBOS step config to use for model request steps. No retries if omitted. The model request step carries the [durable-execution retry layer](../retries.md#the-layers) — see [Retry multiplication](../retries.md#retry-multiplication) for how `StepConfig` retries stack with the SDK client's and transport's retries.
- `event_stream_handler_step_config`: The DBOS step config to use for event stream handler steps (`DBOSDurability` only). No retries if omitted.

Besides the retry policy (`retries_allowed`, `max_attempts`, `interval_seconds` and `backoff_rate`), a `StepConfig` takes DBOS's other [step options](https://docs.dbos.dev/python/reference/decorators#step):

- `should_retry`: a function that decides which errors are retried; see [Step Retries](#step-retries). It may be called more than once for the same error, so make it a pure function of the error.
- `timeout_seconds`: DBOS cancels a step that runs longer than this and raises a `DBOSStepTimeoutError`. With `retries_allowed`, that error is retried like any other, and each attempt gets a fresh timeout. On a model step, the timeout covers the whole response, including streaming it and the event stream handler that consumes the stream inside the step.
- `preemptible`: when `True`, DBOS cancels a running step when its workflow is cancelled, instead of letting it finish.

Unlike the [Temporal](temporal.md#per-tool-activity-config) and [Prefect](prefect.md#tool-wrapping) integrations, DBOS takes no per-tool step config: tool metadata other than [`child_workflow`](#child-workflows) is ignored, and there's no way to opt an individual tool out of step wrapping.

For custom tools, you can annotate them directly with [`@DBOS.step`](https://docs.dbos.dev/python/reference/decorators#step) or [`@DBOS.workflow`](https://docs.dbos.dev/python/reference/decorators#workflow) decorators as needed. These decorators have no effect outside DBOS workflows, so tools remain usable in non-DBOS agents.


## Step Retries

On top of the automatic retries for request failures that DBOS will perform, Pydantic AI and various provider API clients also have their own request retry logic. Enabling these at the same time may cause the request to be retried more often than expected, and a retry inside the step waits out the provider's `Retry-After` there, rather than as the durable wait described below.

When using DBOS, it's recommended to not use [transport retries](../retries.md#transport-retries) and to turn off your provider API client's own retry logic, by setting [`ModelSettings['max_retries']`](../retries.md#setting-the-sdk-retry-count-per-request) to `0`, so the engine is the [one retry owner](../retries.md#choosing-one-retry-owner).

You can customize DBOS's retry policy using [step configuration](#step-configuration).

DBOS retries a step inside the step, after sleeping its backoff in the process that runs it. A model step (a model request, and also the steps that compact messages or cancel a suspended response) is different when the model error says how long to wait before trying again, in its [`retry_after`][pydantic_ai.exceptions.ModelAPIError.retry_after] (read from a `Retry-After` or `retry-after-ms` header, for example), and `model_step_config` allows another attempt: the step records the failed attempt, the workflow waits that long with a durable [`DBOS.sleep`](https://docs.dbos.dev/python/reference/contexts#sleep), which a recovered workflow doesn't sleep again, and the request runs again in a new step with the attempts the step had left. The step's journal then shows the model step, a `DBOS.sleep` step, and the model step again. The wait is capped at DBOS's own backoff for that attempt or a minute, whichever is longer, so a provider asking for hours doesn't park the workflow for hours. A model error without a `retry_after` gets DBOS's own backoff, as before, and the deprecated `DBOSAgent` doesn't wait `retry_after`.

Whatever `max_attempts` says, a step with `retries_allowed` isn't retried when it fails with an error a retry can't fix: a [`UserError`][pydantic_ai.exceptions.UserError], `PydanticUserError`, [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior], [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded], [`SuspendedResponseExpired`][pydantic_ai.exceptions.SuspendedResponseExpired], `WorkspaceTimeoutError`, `WorkspaceOutputLimitError`, `WorkspaceReadOnlyError` or `WorkspaceUnavailableError`, or a subclass of one of them ([`NON_RETRYABLE_ERRORS`][pydantic_ai.durable_exec.NON_RETRYABLE_ERRORS]). The same goes for an [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] raised for a `fallback_on` that names it, and for a [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup] whose every error is one a retry can't fix. A fallback chain that ran into rate limits or outages is still retried. The step fails once, with that error itself rather than DBOS's `DBOSMaxStepRetriesExceeded`. The deprecated `DBOSAgent`'s MCP steps still retry every error their step config's `should_retry` allows, including errors a retry can't fix.

To choose which other errors are retried, set `should_retry` in the step config to a function that takes the exception and returns whether to retry it (or an awaitable of that). When it returns `False`, the step fails at once with that error, and a model error's `retry_after` isn't waited out either:

```python {title="dbos_should_retry.py"}
from pydantic_ai.exceptions import ModelAuthenticationError
from pydantic_ai_harness.dbos import DBOSDurability, StepConfig


def should_retry(error: BaseException) -> bool:
    return not isinstance(error, ModelAuthenticationError)


durability = DBOSDurability(
    model_step_config=StepConfig(retries_allowed=True, max_attempts=5, should_retry=should_retry)
)
```

When the provider rejects the Native Output schema the model inferred as [too complex](../models/anthropic.md#schema-complexity-limits), workflow code attempts the request again in Tool Output, in a new step. The switch lasts for the agent run: a new run in the same or another workflow infers Native Output again and waits for the rejection once more. To skip that wait, wrap the output type in [`ToolOutput`][pydantic_ai.output.ToolOutput].

## Telemetry

`DBOSDurability` emits no spans of its own. Pydantic AI's agent run, model request, and tool spans come from core, and DBOS records the workflow and step history. The integration is the one in [`pydantic_ai.durable_exec.dbos`](https://github.com/pydantic/pydantic-ai/tree/main/pydantic_ai_slim/pydantic_ai/durable_exec/dbos/), re-exported here.

## Observability with Logfire

DBOS can be configured to generate OpenTelemetry spans for each workflow and step execution, and Pydantic AI emits spans for each agent run, model request, and tool invocation. Run `uvx logfire-cli wizard --task pydantic-ai` once to [set up Pydantic Logfire](../logfire.md#using-logfire) and send these spans there for a full, end-to-end view of what's happening in your application.

See the [DBOS docs](https://docs.dbos.dev/python/tutorials/logging-and-tracing) for logging and tracing details.
