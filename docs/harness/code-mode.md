---
title: Code Mode
description: "Let a Pydantic AI agent call its tools from one sandboxed Python script (programmatic tool calling) instead of one model round-trip per tool call."
---

# Code Mode

Code Mode lets the model call your tools from one sandboxed Python program instead of a model turn per dependent batch of tool calls. [`CodeMode`][pydantic_ai_harness.CodeMode] puts them behind a `run_code` tool: the model writes code that calls them as functions, with loops, conditionals, variables, and `asyncio.gather`, and the [Monty](https://github.com/pydantic/monty) sandbox runs it.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/code_mode/)

```mermaid
flowchart LR
    accTitle: Code Mode: one program instead of a tool call per step
    accDescr: The model sends one run_code program to CodeMode, which runs it in the Monty sandbox. The program calls list_items on your tools and gets 10 ids, then calls get_item 10 times in parallel and gets 10 full items. It filters them in Python, so the 10 items stay in the sandbox and only the 3 matching names go back to the model.
    model(["model"])
    cap["CodeMode()<br/>Monty sandbox<br/>filters in Python"]:::capability
    tools["your tools"]

    model -->|"run_code,<br/>one program"| cap
    cap -->|"list_items, then<br/>get_item x 10<br/>in parallel"| tools
    tools -->|"10 ids, then<br/>10 full items"| cap
    cap -->|"only the 3<br/>matching names"| model

    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## The problem

Standard tool calling often needs a model turn per dependent batch of tool calls: fetching 10 items and then processing them can take many turns, adding latency, cost, and context, and every intermediate result grows the history.

## The solution

`CodeMode` wraps eligible tools into a single `run_code` tool and dispatches each call its code makes through Pydantic AI to the host tool.

| Standard tool calling | Code mode |
|---|---|
| Dependent tool batches across model turns | Many dependent calls in one `run_code` |
| Parallel only when the model emits a batch | Parallelism expressed in Python |
| No local computation | Filter, transform, aggregate in code |
| Large conversation history | Compact, with fewer messages |

Durable execution integrations can record nested calls for deterministic replay.

## Code Mode or IPython Code Mode

[IPython Code Mode](ipython-code-mode.md) offers the same `run_code` tool on a persistent IPython kernel instead of Monty. Pick by where the agent runs:

| | Code Mode | [IPython Code Mode](ipython-code-mode.md) |
|---|---|---|
| Built for | Production and web-facing agents | Local agents you trust to do whatever the code asks |
| Safe in a webserver | Yes | No, unless the agent runs in a sandbox |
| Python | The Monty subset, with time and memory limits | Full CPython, with any installed package |
| Filesystem and network | Only through `mount`, `os_access`, and tools | Unrestricted, with the agent process's permissions |
| State | Per run, plus an optional `repl_store` | A kernel per run, or one `IPythonKernel` kept across runs |

!!! warning "Use Code Mode for anything web-facing"
    IPython Code Mode runs model-written code with the permissions of the user running the agent. Do not run it in a webserver, or anywhere it handles untrusted input, without a sandbox around the agent.

## Installation

Install the `codemode` extra for the Monty sandbox (`code-mode` is an alias):

```bash
pip/uv-add "pydantic-ai-harness[codemode]"
```

## Usage

Add `CodeMode()` to `capabilities` and register tools as usual; eligible tools become callable inside `run_code`:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import CodeMode

agent = Agent('{{ anthropic:medium }}', capabilities=[CodeMode()])


@agent.tool_plain
def get_weather(city: str) -> dict:
    """Get current weather for a city."""
    return {'city': city, 'temp_f': 72, 'condition': 'sunny'}


result = agent.run_sync("What's the weather in Paris and Tokyo, in Celsius?")
print(result.output)
```

The model then writes one `run_code` snippet like this (exact code varies), running both lookups in parallel:

```python
import asyncio

paris, tokyo = await asyncio.gather(
    get_weather(city='Paris'),
    get_weather(city='Tokyo'),
)
paris_c = round((paris['temp_f'] - 32) * 5 / 9, 1)
tokyo_c = round((tokyo['temp_f'] - 32) * 5 / 9, 1)
{'paris': paris_c, 'tokyo': tokyo_c}
```

## Selective tool sandboxing

`tools` is a Pydantic AI [`ToolSelector`][pydantic_ai.tools.ToolSelector]: matching tools become callables inside `run_code`, and the rest stay regular tool calls. The default, `tools='all'`, sandboxes every eligible regular tool.

```python
from pydantic_ai_harness import CodeMode

# By name: only these tools are available inside run_code
CodeMode(tools=['search', 'fetch'])

# By predicate: (ctx, tool_def) -> bool | Awaitable[bool]
CodeMode(tools=lambda ctx, td: td.name != 'dangerous_tool')

# By metadata: combine with SetToolMetadata or a toolset's .with_metadata()
CodeMode(tools={'code_mode': True})
```

These tools stay regular tool calls:

- Tools annotated [`model_facing=True`](../tools.md#behavior-annotations) (such as `search_tools`, `load_capability`, and `ComputerUse`'s `computer`, whose results the model has to see itself) and native fallbacks.
- Deferred tools the model hasn't discovered yet.
- `requires_approval=True` and external tools, under the default `tools='all'`.
- Other code-execution tools, such as `Shell`'s `run_command` and `start_command` (so the model never quotes shell inside Python) and `CapabilityCreation`'s `author_capability` (its argument is a whole module). Their other tools, such as `read_file`, are folded in.
- Tools whose metadata sets `NATIVE_IN_CODE_MODE` to `True`, such as `Shell`'s `check_command` and `stop_command`, so a background command is started, checked, and stopped the same way.
- Every tool of a capability class listed in `native_capabilities`, also behind a wrapper such as `PrefixTools`: `CodeMode(native_capabilities=[FileSystem])` keeps all of `FileSystem`'s tools native without naming them. A deferred `CombinedCapability` contributes its children's tools itself, so they match only its own class.
- Tools whose definition was written below `'operator'` (`description_authority`), such as a lowered [`MCP`](../capabilities/mcp.md#lowering-an-untrusted-server) server's, which the agent offers through their gate tool with the catalog as data. A gate call runs the tool through every wrapper toolset, as a native call does, so a wrapper outside Code Mode, such as an approval wrapper, handles it.

To fold a code-execution tool, or one marked `NATIVE_IN_CODE_MODE`, anyway, set `FOLD_INTO_CODE_MODE` (from `pydantic_ai_harness`) to `True` in its metadata, for example from `prepare_tools`. It keeps its `code_arg_name`, so instrumentation and other capabilities still treat it as code.

### Metadata-based selection

Metadata lets the decision travel with a shared toolset: its author tags tools safe to call from generated code, and each agent opts in with `CodeMode(tools={...})`. A tool matches when its `ToolDefinition.metadata` contains all the selector's key-value pairs, extra keys allowed and nested dictionaries matched by deep inclusion:

```python
from pydantic_ai import Agent
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness import CodeMode


def search(query: str) -> str:
    """Search the web."""
    return f'results for {query}'


def fetch(url: str) -> str:
    """Fetch a URL."""
    return f'contents of {url}'


search_tools = FunctionToolset(tools=[search, fetch]).with_metadata(code_mode=True)

agent = Agent(
    '{{ anthropic:medium }}',
    toolsets=[search_tools],
    capabilities=[CodeMode(tools={'code_mode': True})],
)
```

`search` and `fetch` leave the model-facing tool list and become functions inside `run_code`; untagged tools stay regular tool calls.

## Tool Search interaction

Tools or whole toolsets marked `defer_loading=True` ([Tool Search](../tools-advanced.md#tool-search)) stay out of `run_code` until discovered. Once the model discovers a tool, or loads the deferred capability that owns it, `CodeMode` folds it into `run_code` if the `tools` selector matches it. Under `tools='all'`, a discovered `requires_approval=True` or external tool stays native.

With the default `dynamic_catalog=True`, the signatures of sandboxed tools live in the instructions, not in `run_code`'s description. Each discovery appends to them ([`on_change='append'`](../agent.md#appending-instruction-changes)) and sends the model a short note naming the new functions, so earlier messages stay as sent and the prompt cache survives. A deferred tool that `run_code` will take over isn't declared to the model until found, and is then callable only from `run_code`.

The catalog text is each sandboxed tool's name, description, and schema as its toolset defines them, and the instructions give it the application's authority. A tool whose definition was written below `'operator'`, such as one from an [`MCP`](../capabilities/mcp.md#lowering-an-untrusted-server) capability or any other capability lowered with [`with_authority()`][pydantic_ai.capabilities.AbstractCapability.with_authority], stays a regular tool call, as listed above, so its text isn't in the catalog. An MCP server or another capability at the default `'operator'` authority still has its tool definitions in the catalog as written, as the model already receives them in its tool definitions; connect only MCP servers you trust, or lower them.

Two setups still move the cached prefix on discovery, as with `dynamic_catalog=False`:

- A callable `tools` selector that answers differently for a tool before and after it's revealed.
- The `'bm25'` and `'regex'` strategies, which have no local `search_tools`: only the provider's native search finds deferred tools, so a tool that `run_code` will take over is declared natively first.

If the `tools` selector sandboxes some deferred tools and keeps others native, the local `search_tools` finds both by keyword matching (or your `strategy` callable) instead of the provider's native tool search.

The catalog is keyed by the toolset id `code_mode`, or by the capability's `id` when you give `CodeMode` a different one, so two `CodeMode`s with their own `id`s keep separate catalogs. Another toolset with that id that contributes instructions clashes with the catalog and makes the run raise a [`UserError`][pydantic_ai.exceptions.UserError]; rename it.

`dynamic_catalog=False`, the default in earlier releases, keeps the catalog in `run_code`'s description:

```python
from pydantic_ai_harness import CodeMode

CodeMode(dynamic_catalog=False)
```

Each discovery then grows that description and invalidates the prompt cache from that point on; turns without a discovery stay cache-warm. Deferred tools are declared to the provider's native tool search where there is one.

To keep a Tool Search corpus fully native (not callable from `run_code`), exclude the tools a native tool manages:

```python
from pydantic_ai_harness import CodeMode

CodeMode(tools=lambda ctx, td: td.with_native is None)
```

`CodeMode` can itself be an [on-demand capability](../capabilities/on-demand.md), with `CodeMode(defer_loading=True)`. Until the model loads it, its wrapper is skipped: the agent's tools are offered and called directly, and `run_code` isn't offered. On the request after the load, the tools move behind `run_code`, which moves the cached prefix once. A subclass that overrides `get_wrapper_toolset` applies its wrapper before the load instead, and so does a realtime session on a model that keeps its opening tools. See [Wrapper toolsets](../capabilities/on-demand.md#wrapper-toolsets). While `CodeMode` is part of the agent, loaded or deferred, no tool is recorded as [no longer available](../tools-advanced.md#mid-run-tool-removals): a tool it moved leaves the tools the model is sent without leaving the run, so a call to a tool that really left is refused as an unknown tool.

## Return values

The snippet's last expression is its return value, so no `print()` is needed. An assignment returns nothing, so put the name on the last line:

```python
result = await get_weather(city='Paris')
result
```

Use `print()` for supplementary logging; printed text is returned alongside the result:

| Scenario | Return |
|---|---|
| Non-`None` final expression with no print output | Last expression value |
| Final assignment or `None` result with no print output | `{}` |
| Print output with no final expression or a `None` result | `{'output': '<printed text>'}` |
| Print output with a plain, non-`None` final expression | `{'output': '<printed text>', 'result': <last expression>}` |
| A tool's file as the final expression, with no print output | Returned natively for model processing |
| Print output with a tool's file as the final expression | List with printed text followed by the native file |

A file reaches the model natively when a tool returned it and the snippet returns it unchanged, as the result or as an item of a list or tuple that is the result. That includes a file a tool returned in an earlier run of the REPL that a `repl_store` keeps. Anything else, such as a file the snippet built or edited, or one nested deeper in the result, is returned as data.

When a nested tool returns a [`ToolReturn`](../tools-advanced.md#advanced-tool-returns), the snippet gets its `return_value`. Its `content`, such as a screenshot, never enters the sandbox: it goes to the model with the `run_code` result, in call order, as for a direct tool call.

A nested tool that raises [`ToolFailed`](../tools-advanced.md#tool-failed) the snippet doesn't catch ends `run_code` with a failed tool result instead of a retry, as for a direct call, and doesn't spend `run_code`'s retries. The result is the tool's message, after any printed output and followed by a summary of the other nested calls, if the snippet made any. A hook on the nested tool receives the tool's exception; the `ToolFailed` that `run_code` raises is a new one carrying the extra text, with the tool's exception as its `__cause__`, so a hook around `run_code` that needs a `ToolFailed` subclass's attributes walks the `__cause__` chain one step further than for a direct call. An uncaught nested `ModelRetry` is still a retry.

A nested tool that raises [`ToolBlocked`](guardrails.md#tool-calls) from a tool guardrail ends the run with it, as for a direct call, even if the snippet catches it. The snippet sees only a short error naming the tool, and any further call it makes fails.

Printed output over 10 MiB makes `run_code` return a model retry.

### Resource limits

`resource_limits` defaults to 30 seconds of execution time per snippet (`max_duration_seconds`) and a 256 MiB heap. Time spent awaiting nested tools doesn't count. A snippet that runs out of time is stopped and its session reset, losing variables, imports, and definitions; the model retry says so and lists the nested calls already made.

Other limits:

- **Sleep**: sleeps get their own per-snippet allowance of `max_duration_seconds`. A sleep past it raises `TimeoutError` and keeps the session.
- **Suspensions**: `max_suspensions` (default 1,000 per session) caps how often code pauses for the host, counting tool calls, OS callbacks, and other host interactions, so it isn't a tool-call count. Once it's exhausted, host interactions fail and `run_code` lists the calls already started. Restarting discards REPL state, and calling those tools again repeats their side effects, so check partial results first; nothing restarts or replays automatically.
- **Recursion**: `max_recursion_depth` (default 1,000) caps the sandbox call stack; deeper calls raise `RecursionError`. Values passed to or from tools nested deeper than it arrive truncated to `'<deeply nested>'`.
- **Nested tool calls**: `max_tool_calls` (default 100) caps nested calls per `run_code` call. A call past it fails at its call site in the sandbox, and the model retry lists the calls already started and whether each finished (a tool can apply a change before it stops).
- **Run limit**: nested calls, plus the `run_code` call making them, count toward the run's [`tool_calls_limit`](../agent.md#usage-limits). A call that would exceed it ends the run with [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded], even if the snippet catches it.

To override the limits:

```python
from pydantic_ai_harness import CodeMode

CodeMode(
    resource_limits={'max_duration_seconds': 10, 'max_memory': 134_217_728, 'max_suspensions': 10_000},
    max_tool_calls=25,
)
```

Pass `resource_limits='unlimited'` only when another execution boundary supplies equivalent limits: it removes the time, sleep, and memory caps, but Monty's default suspension and recursion caps stay.

In durable workflow code the engine replays, such as a Temporal, DBOS, Hatchet, AWS Lambda, Absurd or pgtask workflow, or a workflow of a [custom engine](../durable_execution/backends.md) that doesn't declare [`replays_orchestrator_code`][pydantic_ai.durable_exec.DurabilityEngineSpec.replays_orchestrator_code], `CodeMode` disables `max_duration_seconds`, even an explicit override (which warns once per engine per process that it's ignored), because measuring elapsed time could make replay diverge from the recorded workflow. Under Prefect and Render Workflows, which run their flow or workflow code once, it still applies. Turns that run as Temporal activities keep it (see [Remote turns as activities](#remote-turns-as-activities)), and under [Azure Durable Task](#azure-durable-task-durability) every turn does. The sleep, memory, suspension, and recursion caps still apply, but nothing stops a loop that neither allocates nor calls a tool, apart from a remote pool's `request_timeout`. Put time-bounded work behind a durable step or activity.

## Submitting the final output

When the code has computed the final output, such as an object built from tool results with long IDs in it, returning it means the model has to copy it into its output on another turn, at the cost of a model request and the risk of a mistyped ID. Pass `allow_final_output=True` to let the code submit it directly:

```python {title="code_mode_final_output.py"}
from pydantic import BaseModel

from pydantic_ai import Agent
from pydantic_ai_harness import CodeMode


class Invoice(BaseModel):
    order_id: str
    customer_id: str
    total_cents: int


agent = Agent('{{ anthropic:medium }}', output_type=Invoice, capabilities=[CodeMode(allow_final_output=True)])


@agent.tool_plain
def get_order(order_id: str) -> dict:
    """Look up an order."""
    return {'id': order_id, 'customer': 'cus_Q8fZ3kLmW2', 'lines': [1250, 4999]}


result = agent.run_sync('Invoice order ord_8Kq2Zp.')
print(result.output)
#> order_id='ord_8Kq2Zp' customer_id='cus_Q8fZ3kLmW2' total_cents=6249
```

The sandbox gets one function per output type, named and typed like the outputs in [`RunContext.output_tools`][pydantic_ai.tools.RunContext.output_tools], whatever the [output mode](../output.md#output-modes). Here that's `final_result`, so the model can write:

```python {test="skip - code the model writes in Code Mode, not a Python script" lint="skip"}
order = await get_order(order_id='ord_8Kq2Zp')
final_result(order_id=order['id'], customer_id=order['customer'], total_cents=sum(order['lines']))
```

With a union output type, there's one function per member, so the code picks the type it means by calling its function. On a fresh REPL's first snippet, the sandbox's type checker checks the arguments against the function's signature before the code runs. Either way, they then go through [`RunContext.submit_output`][pydantic_ai.tools.RunContext.submit_output], which validates and processes them exactly like output from the model, so the run still only ends on output that matches `output_type`.

Calling an output function stops the code there. If the output is accepted, `run_code` returns as usual with what the code printed before it, and the run ends without another model request. If it's rejected, `run_code` is answered with the validation errors, the rejection uses up one of the agent's output retries, and the REPL keeps the variables the code defined, so the model can fix the value and call the function again.

If the same response has other tool calls, the agent's [`end_strategy`][pydantic_ai.agent.Agent.end_strategy] decides whether they still run, as for a parallel output tool call. An output function whose name clashes with a sandboxed tool raises a `UserError`; rename the output with `ToolOutput(name=...)`.

## Concurrent tool calls

Sandboxed tools render as `async def` functions, so code can start several calls and await them with `asyncio.gather`. Whether they overlap follows the run's [parallel execution mode](../tools-advanced.md#parallel-tool-calls-concurrency):

- `'parallel'` (the default) and `'parallel_ordered_events'` run gathered calls concurrently. `'parallel_ordered_events'`, the `DBOSDurability` default, only orders result events of top-level tool calls, which nested calls don't emit.
- `'sequential'` runs them one at a time, in the order the code started them.

A `sequential=True` tool renders as `async def` and is awaited like every other tool. It runs alone in every mode: when the code calls it, after the calls started before it finish and before any later call starts. Its result and any error arrive at the `await`, which is a second pause for the host, so each sequential call uses two entries from `max_suspensions`.

A call the code doesn't `await` still runs (in `'sequential'` mode, only if it's a `sequential=True` tool's call, or once the code calls a `sequential=True` tool or awaits another call), but the code only gets an unresolved future for it. Once the code finishes, Code Mode stops any such call still running, and the `run_code` output lists the calls whose results never reached the code, with what each returned, or that it was stopped and may already have applied its change, so the model doesn't repeat them. A call left unawaited before the code awaits another call isn't listed, because that `await` settles it too.

Durable engines that record nested calls as steps number them as they start, so if a tool or a hook such as `before_tool_execute` awaits before its step starts, concurrent calls can start steps in a different order on recovery. Pass `parallel_execution_mode='sequential'` to the durability capability to prevent this.

## REPL state

Variables, imports, and function definitions persist between `run_code` calls in one agent run; `restart: true` in the tool call resets them. If a worker crash or host-side execution failure invalidates the session, the model retry reports the reset and the nested calls already started, and the next snippet must recreate its state.

### Keep the REPL across runs

Each agent run starts a fresh REPL. To keep it across a conversation's runs, pass a `repl_store`: a run that calls `run_code` loads the stored state (Monty's opaque REPL dump) before its first snippet and saves the REPL when it ends. The state is keyed by `ctx.conversation_id`, which stays the same across runs when you pass `conversation_id` or the previous run's `message_history`.

[`FileReplStore`][pydantic_ai_harness.code_mode.FileReplStore] keeps each conversation's state in its own file in the directory you give it, so it also survives a restart of the process:

```python {run_agent="agent"}
from pydantic_ai import Agent
from pydantic_ai_harness import CodeMode
from pydantic_ai_harness.code_mode import FileReplStore

repl_store = FileReplStore('repl_states')
agent = Agent('{{ anthropic:medium }}', capabilities=[CodeMode(repl_store=repl_store)])
```

- The file is named after the conversation ID, so only IDs made of lowercase letters, digits, `-` and `_` are kept, which includes the UUIDs Pydantic AI generates. A run under any other ID keeps its REPL to the run. A run given no `conversation_id` and no history gets a new UUID, so each such one-shot run that calls `run_code` leaves a file of up to `max_bytes`: the store removes nothing on its own, so `delete` conversations you're done with.
- Monty does not authenticate a saved state, so the directory is refused, with a warning, when it is a symbolic link or another user owns it: nothing in it is read, written, copied or removed, and the run starts fresh. One that others can read or write is made owner-only. A state file itself loads only when it's a regular file and, on POSIX, one this user owns and no one else can write, as the store's own saves leave it, since tightening a directory can't say who wrote a file already in it.
- Each save replaces the file atomically, readable only by its owner. A state over `max_bytes` (32 MiB by default) isn't saved, and the conversation's previous state is removed.
- Call `repl_store.copy(source=..., target=...)` when you fork a conversation, so the fork starts from the same REPL, and `repl_store.delete(conversation_id)` when you delete one.
- A missing state file starts a fresh REPL. One that can't be read or is refused makes `load` raise, so `CodeMode` logs a warning and starts fresh without saving over it. Other file errors are logged as warnings, not raised.

To keep the state somewhere else, such as a database, pass any object with async `load` and `save` methods ([`CodeModeReplStore`][pydantic_ai_harness.code_mode.CodeModeReplStore]). This one keeps it in memory:

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai_harness import CodeMode


class InMemoryReplStore:
    def __init__(self) -> None:
        self.states: dict[str, bytes] = {}

    async def load(self, ctx: RunContext) -> bytes | None:
        return self.states.get(ctx.conversation_id or '')

    async def save(self, ctx: RunContext, state: bytes | None) -> None:
        key = ctx.conversation_id or ''
        if state is None:
            self.states.pop(key, None)
        else:
            self.states[key] = state


agent = Agent('{{ anthropic:medium }}', capabilities=[CodeMode(repl_store=InMemoryReplStore())])
```

- A run that never calls `run_code` neither loads nor saves.
- `restart: true` skips the saved state. The run then saves its new REPL, or calls `save(ctx, None)` if the restarted snippet failed before creating one.
- A restored REPL keeps the limits it was saved under, so the state records the resolved `resource_limits`. A state saved under other limits, or one Monty can't load (truncated, or from an incompatible version), is dropped with a logged warning and the run starts fresh.
- Monty doesn't authenticate a dump. Return only states your application saved, from storage no one else can write to.
- A timeout, worker crash, or cancelled snippet that resets the REPL leaves the pre-run state stored, unless a later snippet builds a new REPL to save. A cancelled run still saves an idle REPL.
- Store errors are logged as warnings and don't fail the run: a failed `load` starts a fresh REPL, and a failed `save` keeps the stored state. A run whose `load` failed doesn't save (unless it used `restart: true`), so the next run can still restore that state. A `save` running past 10 seconds is cancelled, but work it handed to a thread may finish, so write atomically.
- Restored state skips the type check a fresh REPL's first snippet gets, since the checker doesn't know the restored names.
- The dump holds every live value, so it can be large; to bound it, have `save` drop an oversized state and forget the old one. With `monty_sandbox`, a server that keeps sessions returns a record ID that lives as long as the server keeps it, and a server that keeps nothing fails every save with a logged warning.
- The store isn't used under durable execution, where its I/O would run in replayed workflow code.

## Eager execution

By default, no code runs until the model finishes writing the `run_code` call. With `eager=True`, each statement runs as soon as it has streamed:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import CodeMode

agent = Agent('{{ openai:medium }}', capabilities=[CodeMode(eager=True)])
```

Here the first `fetch_item` call starts once its line is complete, while the rest streams; without eager mode, neither starts until the whole snippet arrives:

```python
first = await fetch_item(item_id=1)
second = await fetch_item(item_id=2)
[first, second]
```

It is still one `run_code` call: one REPL session, one tool-call limit, one combined result. Hooks on nested tools such as `fetch_item` still run, but hooks around `run_code` run only once the call is fully written, so they can't approve or change lines that already ran.

Resource limits still apply, but `max_duration_seconds` and the sleep allowance count per fragment: each eager fragment and the remaining code get their own, so an eager call can run longer in total. Memory is shared by the session.

Limitations:

- Side effects from code that already ran can't be undone.
- With a [parallel `InputGuardrail`](guardrails.md#parallel-input-guards), eager execution starts once the guard allows the prompt, so a blocked prompt runs none of the snippet: no statement, mount write, `os_access` call, tool or module function, and no REPL state is saved.
- If the model later requests `restart: true`, some work may run again.
- If the model changes an earlier line while streaming, `CodeMode` resets the REPL and asks it to resend the code.
- Eager mode trusts the provider to keep the streamed `run_code` part and its tool name; if a provider removes or renames it, work already run can't be undone.
- Eager execution applies only when `run_code` is a response's first tool call. Later tool calls wait for normal dispatch, so they run in the order requested.
- Eager mode needs asyncio, like the sandbox executor, and is disabled under durable execution such as Temporal or DBOS.
- If a statement is interrupted (for example, the call failed validation), the session restarts and the next snippet must recreate its state.
- Nested tools called from eager statements must cooperate with asyncio cancellation. When a run ends or a streamed call is invalidated, `CodeMode` cancels in-flight work and waits a bounded time (currently 5 seconds) for it; work still running is abandoned and can't start further tool calls.
- Tools called from statements that ran early are traced before the `run_code` span opens.

## Speculative execution

`speculate` starts side-effect-free tool calls while the model is still writing `run_code`. As `code` streams in, each call to a named tool whose arguments are all keyword literals starts once its line has streamed, even inside an unfinished `if` arm or `with` body. The finished snippet then takes the in-flight result instead of calling the tool cold, overlapping tool latency with generation ([speculative programmatic tool calling](https://alexzhang13.github.io/blog/2026/spec-ptc/)).

### Choose tools that are safe to run early

A speculated call can run for a branch the snippet never takes. Read-only is necessary but not sufficient, since reading changing state early can give a different answer: choose tools whose results and external interactions are acceptable at launch time, even if unused. Unused requests still incur API charges, consume rate limits, and send arguments to external services; cancellation doesn't undo a sent request.

This example speculates two lookups over fixed data. It needs provider credentials such as `OPENAI_API_KEY`; real network lookups have more latency to overlap:

```python {names="defined"}
from pydantic_ai import Agent
from pydantic_ai_harness import CodeMode


def lookup_author(*, title: str) -> str:
    """Find a book's author in a fixed catalog."""
    return {'Frankenstein': 'Mary Shelley'}.get(title, 'Unknown')


def lookup_year(*, title: str) -> int | None:
    """Find a book's publication year in a fixed catalog."""
    return {'Frankenstein': 1818}.get(title)


code_mode = CodeMode(speculate=['lookup_author', 'lookup_year'])
agent = Agent(
    '{{ openai:medium }}',
    capabilities=[code_mode],
    tools=[lookup_author, lookup_year],
)
result = agent.run_sync(
    'Use run_code to look up the author and publication year of Frankenstein. '
    'Call both tools independently with the literal keyword argument title="Frankenstein".'
)
print(result.output)
print(code_mode.speculation_stats)
```

The model writes the snippet, so the prompt doesn't guarantee launches. Unclaimed calls are cancelled when the snippet succeeds. A snippet that fails before running (a syntax or type error) keeps its launches for the retry; whatever that leaves unclaimed is cancelled when the next model step starts.

`speculate='declared'` trusts tools' own declarations instead of a name list: `Tool(..., metadata={'read_only': True})`, or an MCP server's `readOnlyHint`. `idempotent` doesn't count, since an idempotent delete still deletes. A declaration is the author's claim, not a proof, so `'declared'` gives tool authors the trust an explicit list places in you.

```python
from pydantic_ai import Agent, Tool
from pydantic_ai_harness import CodeMode


def search(query: str) -> str:
    """Look something up."""
    return f'results for {query}'


agent = Agent(
    '{{ openai:medium }}',
    capabilities=[CodeMode(speculate='declared')],
    tools=[Tool(search, metadata={'read_only': True})],
)
```

### Understand execution order

At execution, Code Mode also launches eligible literal calls not yet in flight (within the launch limit and ordering barriers), so they overlap instead of waiting on each `await`. Calls in both arms of an `if`/`else` can start; the taken arm claims its result and the other is discarded.

Lookahead stops at a known tool call that isn't eligible, including a `sequential` tool. If `update_record` isn't eligible and `search` is:

```python {test="skip - code the model writes in Code Mode, not a Python script"}
await update_record(key='status', value='ready')
await search(query='status')  # Runs after the update, not speculatively ahead of it.
```

Code can also reach an ineligible tool without naming it, for example through an earlier snippet's helper. If a call to an ineligible tool, native or inside `run_code`, starts or finishes after a launch, the launch is discarded as wasted and the dispatch runs the tool normally as a miss. Sandbox writes through `mount` or `os_access` don't move this boundary, so don't make a tool eligible if it reads state those writes change.

An earlier blocking read must itself be eligible for later calls to overlap it. Streamed `run_code` parts after another model tool call wait for normal dispatch. Eligibility is a trust decision, not an analysis of arbitrary Python side effects.

Limitations:

- Only calls with literal keyword arguments start early; one using an earlier statement's result waits for it.
- Calls are found in the streamed text, so one in a string literal or comment can start too, and is discarded when the snippet finishes.
- `sequential` tools never speculate, and nothing speculates when the run's parallel execution mode is `sequential`.
- With a [parallel `InputGuardrail`](guardrails.md#parallel-input-guards), a speculated call waits for the guard's verdict, so a blocked prompt runs none of them.
- Hooks on a speculated tool run when it starts, not when claimed. As with eager mode, hooks, approval, and guardrails on `run_code` can't stop a call already started.
- At most `max_tool_calls` calls (never more than 32) start early per `run_code` call; later ones run cold. Unclaimed launches are extra work, not reserved from the `max_tool_calls` dispatch budget.
- Under a `tool_calls_limit`, a call counts once it starts early, even if never claimed; a launch the limit refused runs cold if the snippet asks for it.
- Speculated tools must cooperate with asyncio cancellation. Cleanup requests cancellation and waits up to five seconds per streamed call; a tool that suppresses cancellation can outlive the run, since the timeout doesn't forcibly stop it.
- `speculate` puts runs in streaming mode, and is disabled under durable execution such as Temporal or DBOS.

`speculate` composes with `eager=True`: eager runs finished statements, and speculation starts calls not yet reached (branch arms, calls after a slow statement), which eager statements also claim.

### Check whether speculation helps

`CodeMode.speculation_stats` counts launches across all runs of that capability instance (zero when speculation is off); snapshot it before and after for one run. Successful `run_code` returns can also carry a `speculation` entry in history-only metadata, next to `tool_calls` and `tool_returns`, without changing model-visible content.

| Metric | Scope | Meaning |
| --- | --- | --- |
| `launched` | Capability instance | Calls started early, while streaming or executing. |
| `adopted` | Capability instance | Launch outcomes a dispatch consumed, including tool errors. |
| `evicted` | Capability instance | Unclaimed launches discarded or sent a cancellation request. |
| `hits` | `run_code` return | Dispatches that consumed a launch outcome. |
| `misses` | `run_code` return | Eligible dispatches that found no usable launch and ran normally. |
| `wasted` | `run_code` return | Unclaimed launches discarded when this call succeeded. |
| `hidden_ms` | `run_code` return | Sum of launch-to-settlement durations for adopted calls. |

`hidden_ms` isn't end-to-end time saved: calls overlap, and it includes waiting for a launch still running when claimed or for a parallel `InputGuardrail` verdict. Compare total latency and external request cost with speculation on and off. Neither `evicted` nor `wasted` proves an unused call completed, stopped, or avoided its cost.

The lifecycle is also emitted as [capability events](../capabilities/overview.md#capability-events) in the `code_mode` namespace, for UIs and other capabilities to follow live:

- `SpeculativeCodeUpdateEvent`: the decoded snippet so far, with its closed-statement boundary.
- `SpeculativeCallLaunchedEvent`: the launching statement's line span, with `phase` `streaming` or `execution`.
- `SpeculativeCallSettledEvent`: only while the stream is flowing; a call that finishes later reports on its claimed or evicted event.
- `SpeculativeCallClaimedEvent`, `SpeculativeCallMissedEvent`, `SpeculativeCallEvictedEvent`: once the snippet runs.

A payload saved under the earlier `closed_statements` and `sandbox_function` keys still loads into `closed_statement_count` and `sandbox_function_name`.

### Why isn't a call speculating?

- Is the tool exposed inside `run_code`, not kept native?
- Is its original name allowlisted, or does it carry a trusted read-only declaration?
- Does the call use only literal keyword arguments, not variables or positional arguments?
- Does an earlier ineligible tool call block lookahead, or an earlier model tool call defer it?
- Is the tool `sequential`, or is the run's execution mode sequential?
- Is durable execution active, or was the per-call launch limit reached?

Otherwise, inspect the generated code and launch events: oversized streamed arguments and exhausted parser-work budgets also stop stream scanning, as speculation is an optimization, not a guarantee.

## Remote workers

Set `monty_sandbox` to a Monty server's root URL to run sandboxed code on a remote worker instead of a local subprocess:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import CodeMode

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[CodeMode(monty_sandbox='https://sandbox.example.com')],
)
```

Each worker is a gRPC stream calling a fixed method at the server root, so a URL with a path, query, or fragment raises a `UserError` when the run starts. Earlier releases' `ws://` and `wss://` URLs still work (Monty reads them as `http://` and `https://`) once any path, such as `/monty`, is removed.

A URL connects without a key. To send metadata such as an `authorization` header, or set other pool options, pass a sync or async function returning a `pydantic_monty.AsyncMontyRemote`; Code Mode builds a pool from it each run. Put credentials there, not in the model's instructions or tool arguments:

```python
from pydantic_monty import AsyncMontyRemote

from pydantic_ai import Agent
from pydantic_ai_harness import CodeMode


def sandbox_pool() -> AsyncMontyRemote:
    return AsyncMontyRemote(
        'https://sandbox.example.com',
        metadata=lambda: {'authorization': 'Bearer my-key'},
    )


agent = Agent('{{ anthropic:medium }}', capabilities=[CodeMode(monty_sandbox=sandbox_pool)])
```

The pool's `request_timeout` (default 10 seconds) adds a per-turn transport deadline, on top of `max_duration_seconds` outside durable workflow code. In durable workflow code the engine replays, Code Mode disables the execution timer for deterministic replay, and the transport deadline still applies. When turns run as activities (see [Remote turns as activities](#remote-turns-as-activities)), the timer applies again and the factory is called once per turn, so return a new pool from each call.

Use `https://` unless the network is trusted: the connection carries your agent's tool calls and results.

Only code execution moves to the worker. Tools, `os_access`, and `print` output stay in your process, and REPL state persists across `run_code` calls as it does locally. `mount` directories are read in your process too, except when turns run as activities, where the activity worker reads them.

Run the server on `pydantic-monty>=1.7.0`, the first release that imports every module the `run_code` description lists. Servers before 1.5 speak WebSockets, which this client no longer uses.

### Error handling

Pool creation, connection, and session checkout errors (bad credentials, an invalid server URL, a pool factory exception) propagate to the code calling the agent, not to the model as [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], since it can't fix sandbox configuration. A checkout refused with `caller_cap`, `capacity`, or `worker_unavailable` is first retried once after a short backoff. In a Temporal workflow, the exception reaches workflow code and follows the [workflow failure policy](#temporal-durability), not the model retry policy.

Errors the model can act on are returned as model retries:

- Syntax, type, and ordinary runtime errors include the sandbox's diagnostic.
- Execution time limits, including a pool's `request_timeout` and a remote `turn_timeout`, reset the session and ask for less work per call.
- Remote `session_timeout` and `idle_timeout` errors explain that the session ended and state is lost.
- A sandbox memory-limit error, or a `MemoryError` without a traceback, resets the session and asks the model to use less memory, for example with smaller batches; other `MemoryError`s from the snippet or a nested tool keep it. Errors indistinguishable from a memory-limit failure also reset it, since Monty doesn't guarantee heap integrity after the limit fires, even if the worker survives. So does exceeding the 10 MiB printed-output cap, which Monty reports with the same diagnostic.
- A worker crash, lost connection, or unexpected execution failure reports the session reset. Remote host-side error details, which can contain pool URLs or credentials, are left out of model retries; the original exception stays the retry's cause.

After a reset, the model must re-run imports and recreate state. The retry lists nested calls already started, so the model can avoid repeating side effects; Code Mode doesn't replay them.

Only remote host-side error details are withheld. Sandbox diagnostics and nested tool results reach the model as they are, so a secret in what a snippet prints or raises, or in what a nested tool returns, reaches the model and its provider too.

## Temporal durability

Install both integrations:

```bash
pip/uv-add "pydantic-ai-harness[codemode,temporal]"
```

Construct the named agent and its stable-ID toolsets outside the workflow, with [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] alongside `CodeMode`:

```python
from pydantic_ai import Agent
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai_harness import CodeMode

agent = Agent(
    '{{ openai:medium }}',
    name='coding-agent',
    capabilities=[CodeMode(), TemporalDurability()],
)
```

Follow the [Pydantic AI Temporal guide](temporal.md) to call the plain agent from a workflow and register its activities with `PydanticAIPlugin` and either `__pydantic_ai_agents__` or `AgentPlugin`.

`run_code` executes in workflow code and runs again on replay, which rebuilds the REPL from the recorded snippets and activity results. Model requests and, by default, nested tool calls are activities, and `asyncio.gather` can schedule nested tool activities concurrently. This works with local workers and `monty_sandbox`; a remote worker whose snippets run in workflow code must be reachable whenever the workflow replays.

Setup errors other than `UserError`, such as `RuntimeError` and `MontyRefusedError`, fail only the workflow task, which Temporal retries, so a client awaiting the result waits while setup keeps failing. To end the workflow instead, catch them and raise `temporalio.exceptions.ApplicationError(..., non_retryable=True)`.

Keep workflow-side code deterministic:

- `mount` reads and writes, `os_access` callbacks, and host-clock calls run again on replay, and changed results can cause a `NondeterminismError`, or go undetected when only an activity's arguments change. Put external reads, writes, clock access, and other side effects in tools so Temporal records them as activities.
- Clock, environment, and randomness calls reach an `os_access` handler on the workflow's thread, so it can answer `datetime.now()` with `workflow.now()` to stay replay-safe. File calls reach it on another thread, where `temporalio.workflow` APIs don't work.
- Temporal fails a workflow task that doesn't yield within 2 seconds, so move heavy computation into a tool, or run turns as activities on a remote worker.

### Remote turns as activities

With a remote `monty_sandbox`, Code Mode runs each turn as its own activity. A turn is the part of a snippet between two waits on the host, such as a nested tool call or a sleep. The server stores the session after each turn, so sandbox computation no longer counts against the workflow task's 2-second limit, and replay reads each turn's result from history.

This needs a Monty server that stores sessions, such as Logfire Agent Sandboxes. On a server that stores none, snippets run in workflow code as described above. If a storing server can't store a session's state, the turn raises `UserError` and the workflow fails without retrying.

The turn activity is named after the capability's `id`, `'code_mode'` by default. To keep two different `CodeMode` capabilities on one agent, give each its own `id` and wrap them in `PrefixTools`, since both add a `run_code` tool.

`run_code` stays in workflow code when:

- `CodeMode` is given `id=None`.
- The agent is wrapped in the deprecated `TemporalAgent`.
- `os_access` is set, since the handler may call `temporalio.workflow` APIs.
- A `mount` uses the default `'overlay'` mode or sets `write_bytes_limit`. Use `'read-only'` or `'read-write'` mounts instead; their directories must exist wherever turn activities run.
- The `CodeMode` comes from a `DynamicCapability`, since Temporal binds activities only for capabilities on the agent when it's built.
- The workflow started before this version of Code Mode.

Each turn uses the `activity_config` you pass to `TemporalDurability`. Its retry policy retries a turn that failed to reach the server from the same stored state, so writes the turn made to a `'read-write'` mount happen again. When retries run out, the workflow fails with Temporal's `ActivityError`; `non_retryable_error_types` still match, since the recorded failure keeps the error's type name. Errors in the snippet itself reach the model as model retries, as outside Temporal. Keep `start_to_close_timeout` above `max_duration_seconds`: Temporal's timeout retries a turn while the first attempt keeps running, whereas `max_duration_seconds` stops the turn and tells the model.

Each turn takes and returns at most 1 MiB. Longer output is cut, tool results that would exceed it fail the snippet with a `ValueError` and reset the session, and nested call arguments over 512 KiB, or of a type Monty can't hand the host, raise `TypeError` in the snippet. If the server no longer has a run's stored state, for example because it expired, Code Mode resets the session and tells the model the connection was lost.

## Azure Durable Task durability

`CodeMode` also works alongside [`AzureDurableTaskDurability`](azure-durable-task.md). Install both integrations:

```bash
pip/uv-add "pydantic-ai-harness[codemode,azure-durable-task]"
```

Then follow the [Azure Durable Task guide](azure-durable-task.md) to drive the agent with `run_durable` and register its activities.

Durable Task replays the orchestrator from the start each time an activity finishes, so a snippet that ran in orchestrator code couldn't have a time limit: measuring elapsed time could make replay diverge from the recorded history. Unlike Temporal, whose deadlock detector fails a workflow task that doesn't yield within 2 seconds, Durable Task also never stops orchestrator code that blocks, so nothing would stop a model-written `while True: pass`. Under Azure Durable Task, Code Mode therefore never runs a snippet in orchestrator code. It runs each turn as an activity, as in [Remote turns as activities](#remote-turns-as-activities), where `max_duration_seconds` and `max_memory` apply, and that needs:

- `monty_sandbox` set to a trusted Monty server that stores sessions. Its snapshots can keep tool results and mounted-file contents the snippet never returns, so restrict access to the session store and give it a retention policy fit for that data.
- No `os_access`.
- No `mount` in `'overlay'` mode, the default, or with `write_bytes_limit`. The activity worker reads `'read-only'` and `'read-write'` mounts, so their directories must exist wherever turn activities run.
- A `CodeMode` with an `id`, `'code_mode'` by default, that's on the agent when it's built, not one a `DynamicCapability` returns.

Any other configuration fails the run with a `UserError` on its first `run_code` call, naming the changes it needs, and so does a server that stores no sessions. Nested calls to durable tools are activities, which `asyncio.gather` schedules concurrently; a tool that opts out with `metadata={'azure_durable_task': False}` runs inline and again on replay, so it must not write or have other side effects. A sandbox sleep is a durable timer, and replay reads each turn's result from history. Other durable engines are unchanged: this applies to Azure Durable Task only, until Monty has a deterministic step budget ([pydantic/monty#1457](https://github.com/pydantic/monty/issues/1457)). Turns use the `capability_options` retry policy you pass to `AzureDurableTaskDurability`. Durable Task doesn't stop a running activity, so `max_duration_seconds` is what bounds a turn; with `resource_limits='unlimited'`, only a pool factory's own `request_timeout` does.

Three things to know about what Azure keeps and allows here:

- **Orchestration history.** A host module's return value is an input to the next `monty_turn` activity, so Azure stores it in the orchestration's history even when the snippet returns only an aggregate. This is separate from the agent's [message history](../message-history.md), which holds only what the snippet returns. Keep sensitive data out of host module results where you can, and restrict who can read orchestration history.
- **Writable mounts.** A `'read-write'` mount has no Monty byte quota on this path, since `write_bytes_limit` isn't available. Prefer `'read-only'`, and for `'read-write'` use a dedicated, quota-limited scratch directory that can tolerate repeated writes: an activity can retry after a write succeeds but before its result is recorded. Put integrity-sensitive writes behind tools that deduplicate retries.
- **Turn count.** Each pause for the host, such as a tool call or a `time.sleep(0)`, ends a turn, so a snippet that loops on one schedules a `monty_turn` activity per iteration, and each adds to the orchestration's history and replay work. A `sequential=True` tool takes two turns per call: it settles at its call and again at the `await` that receives its result. `max_suspensions` caps that per REPL session, but `run_code(restart=True)` starts a new session with a fresh budget, and nothing caps turns across a whole agent run. A run's turns are at most its `run_code` calls times `max_suspensions`, so keep `max_suspensions` low enough for your history size and bound the `run_code` calls with [usage limits](../agent.md#usage-limits), such as `tool_calls_limit`.

## Observability

With [Logfire](https://pydantic.dev/logfire) or any OpenTelemetry backend, each `run_code` span fans out into spans for its nested tool calls ([setup](../logfire.md#using-logfire)).

Suspension-limit retries reuse the `run_code` error span and nested tool spans rather than a separate capability span. Monty has no typed exhaustion marker, so a tool error with the same wording gets conditional guidance, not a definitive exhaustion event.

The `run_code` tool return also carries metadata with every nested call, keyed by call id:

```python
from pydantic_ai import Agent
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai_harness import CodeMode

agent = Agent('{{ anthropic:medium }}', capabilities=[CodeMode()])


@agent.tool_plain
def get_weather(city: str) -> dict:
    """Get current weather for a city."""
    return {'city': city, 'temp_f': 72}


result = agent.run_sync("What's the weather in Paris?")

for msg in result.all_messages():
    for part in msg.parts:
        if isinstance(part, ToolReturnPart) and part.tool_kind == 'code_mode.run_code':
            metadata = part.metadata or {}
            tool_calls = metadata['tool_calls']  # dict[str, ToolCallPart]
            tool_returns = metadata['tool_returns']  # dict[str, ToolReturnPart]
```

Once compaction clears a `run_code` result, each of its `tool_returns` entries keeps its keys but its content becomes `[cleared with the enclosing result]`.

## Recognizing `run_code` calls

`run_code` declares the `'code_mode.run_code'` [tool kind](../tools-advanced.md#typed-tool-parts), so its call parts are promoted to `RunCodeCallPart` (from `pydantic_ai_harness.code_mode`). Hooks and history processors can match them with `isinstance` instead of by tool name, and read the code from `code`, or all arguments, validated as `RunCodeArgs`, from `typed_args`:

```python
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs, WrapToolExecuteHandler
from pydantic_ai.messages import ToolCallPart
from pydantic_ai_harness import CodeMode
from pydantic_ai_harness.code_mode import RunCodeCallPart


@dataclass
class RecordSnippets(AbstractCapability[Any]):
    snippets: list[str] = field(default_factory=list)

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        if isinstance(call, RunCodeCallPart) and call.code is not None:
            self.snippets.append(call.code)
        return await handler(args)


agent = Agent('{{ anthropic:medium }}', capabilities=[CodeMode(), RecordSnippets()])
```

`run_code` calls recorded before `CodeMode` declared this kind load as plain [`ToolCallPart`][pydantic_ai.messages.ToolCallPart]s; `ToolCallPart.narrow_type(part, tool_kind='code_mode.run_code')` promotes one.

A hook on a tool the code calls can read the cell it runs inside with `running_cell(ctx)` (from `pydantic_ai_harness.code_mode`): the `run_code` call's `tool_call_id`, the `code` run so far (with `eager=True`, only the statements the model has written yet), and the cell's `tool_calls` and `tool_returns` so far. It returns `None` outside a cell, including for the calls of another agent run that a cell's call started, such as a delegate's. A call `speculate` launches early sees the cell's code as streamed so far, and only itself among its calls.

## In practice

Asked for the most-discussed Hacker News story across three feeds, with its thread, submitter profile, and follow-up coverage, an agent with an MCP server and web search uses two `run_code` calls: one fetches the feeds in parallel and dedupes, filters, and ranks them in Python; the other batches `hn_get_thread`, `hn_get_user`, and `duckduckgo_search`.

See [the full Logfire trace](https://logfire-us.pydantic.dev/public-trace/84bcf123-2106-49da-9f6f-5c26395339bb?spanId=7650806a0785b946).

## Filesystem and OS access

Sandboxed code starts with no access to the host's files, environment, or clock; `mount`, `os_access`, and `os_policy` add controlled access.

### `mount`: share host directories

Use `mount` for real files, such as analyzing a dataset and writing a report back, editing a checkout, or processing documents; sandboxed `pathlib` code reads and writes under the mounted path.

Mounts are directories on the machine running the agent, not the run's workspace. With a remote sandbox such as `ModalSandbox`, `Shell` and `FileSystem` act in the sandbox while mounted `pathlib` code still uses the host. Use the workspace tools for files the model shares with its commands.

```python
from pydantic_ai import Agent
from pydantic_monty import MountDir
from pydantic_ai_harness import CodeMode

workspace = MountDir(virtual_path='/work', host_path='/tmp/agent-workspace', mode='read-write')
# The agent can read /work/data.csv and write /work/summary.md back to the host:
agent = Agent('{{ anthropic:medium }}', capabilities=[CodeMode(mount=workspace)])
```

`MountDir` defaults to copy-on-write `mode='overlay'`: the sandbox reads host files and sees its own writes during the current `run_code` call, but Monty discards them before the next call and they do **not** reach the host. Use `mode='read-write'` when later calls need the writes, or `mode='read-only'` to forbid writes. `mount` also accepts a list of `MountDir`.

### `os_access`: answer the sandbox's OS calls yourself

Use `os_access` for environment variables, the current time, or filesystem behavior you control. Pass a `pydantic_monty` OS implementation (`AbstractOS`, such as `OSAccess`) or a callback that decides each call, to inject only needed secrets, pin "now" for reproducible runs, or route file access to your own store.

```python
from pydantic_ai import Agent
from pydantic_monty import OSAccess
from pydantic_ai_harness import CodeMode

# Give the agent a fixed set of environment values:
agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[CodeMode(os_access=OSAccess(environ={'API_BASE': 'https://api.example.com'}))],
)
```

A callback receives each OS call:

```python
from pydantic_ai import Agent
from pydantic_monty import NOT_HANDLED
from pydantic_ai_harness import CodeMode

allowed_env = {'API_KEY': 'sk-...'}


def my_os(*, name, args, kwargs, **_):
    if name == 'os.getenv':
        # Allow-listed keys resolve; any other key reads as None, like an unset variable.
        return allowed_env.get(args[0])
    # Refuse everything else: NOT_HANDLED makes the call fail in the sandbox.
    return NOT_HANDLED


agent = Agent('{{ anthropic:medium }}', capabilities=[CodeMode(os_access=my_os)])
```

The callback takes keyword arguments and may be `async`.

The return value decides the call's fate:

- **Any value**, including `None`, `''`, or `0`, is the result the sandbox sees. `os.getenv` returning `None` looks like an unset variable and the code keeps running: this is how you *hide* something.
- **`NOT_HANDLED`** raises in the sandbox and gives the model a retry. This *refuses* outright, so use it to block, not to say "no value"; returning it for a key the agent reasonably expects burns retries.

!!! warning "Host access depends on the configuration"
    `mount` exposes selected host directories. The built-in `OSAccess` uses an isolated in-memory filesystem and environment but the host clock by default; a custom handler or `CallbackFile` can expose other host resources. These parameters are fixed when the capability is built, so construct `CodeMode` per request to scope any granted access to that request.

### `os_policy`: set the sandbox's own clock and time zone

Use `os_policy` when the agent should see the current date in a particular time zone. It takes Monty's `OSPolicy`, and the keys you set are merged over `CodeMode`'s defaults, which route the clock, sleeps, and random seeding to `os_access`:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import CodeMode

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[CodeMode(os_policy={'datetime': 'system', 'timezone': 'Europe/Paris'})],
)
```

Sandboxed code then reads the worker's clock in that zone with no handler: `datetime.datetime.now()`, `astimezone()`, `%Z`, and `time.tzname` all agree on Paris time. A `datetime` value in place of `'system'` freezes the clock at that instant. `{'timezone': 'Europe/Paris'}` alone keeps the clock on your `os_access` handler, but reads the handler's naive local time in that zone rather than as UTC.

Under durable execution, a `'system'` clock or `random_start` is read again on replay, so keep the defaults (or fixed values) there.

## Host modules

Monty runs a subset of Python and can't import third-party libraries. `external_modules` lets sandboxed code import modules you build on the host from `pydantic_monty.ExternalModule`. The sandbox sees a normal module, and each call into one of its functions runs your Python function on the host, outside the sandbox. Use it for a library the sandbox can't run, such as a database client or a dataframe engine, wrapped in the functions you want the model to have.

```python
import sqlite3

from pydantic_ai import Agent
from pydantic_monty import ExternalModule
from pydantic_ai_harness import CodeMode

# Read-only, so model-written SQL can't change the data.
db = sqlite3.connect('file:sales.db?mode=ro', uri=True, check_same_thread=False)


def query(sql: str) -> list[dict[str, object]]:
    cursor = db.execute(sql)
    columns = [column[0] for column in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


warehouse = ExternalModule(
    {'query': query},
    stubs=(
        'def query(sql: str) -> list[dict[str, object]]:\n'
        '    """Run a read-only SQLite query against the sales warehouse; rows come back as dicts."""\n'
    ),
)
# Sandboxed code can now run `import warehouse` and `warehouse.query('select ...')`:
agent = Agent('{{ anthropic:medium }}', capabilities=[CodeMode(external_modules={'warehouse': warehouse})])
```

The `stubs` are required. They are the module's `.pyi` text: the `run_code` description shows them to the model, and the type checker checks calls against them. A submodule is an `ExternalModule` attribute with its own stubs, imported as `warehouse.util`. Attributes starting with `_` stay hidden from the sandbox. A name Monty already provides, such as `math` or `json`, raises `UserError`, since the sandbox would import Monty's module instead.

Calls into a module behave like this:

- **Sync functions** run in a worker thread, so a blocking driver doesn't stall the event loop. Inside a Temporal workflow they run inline, since workflow code can't start threads.
- **Async functions** run on the event loop like async tools, and `asyncio.gather` runs them alongside tool calls.
- **Exceptions** a function raises are raised at the call site in the sandbox, where the code can catch them.
- **Values** cross as Monty converts them, so tuples, sets, `bytes` and dates arrive unchanged. A value it can't convert fails the snippet with a `TypeError`. Return plain data.
- **Not tool calls**: module calls don't count toward `max_tool_calls` (each one counts toward `max_suspensions`, as every sandbox pause does), and they don't appear in the message history or in the `run_code` metadata. They emit no spans of their own; instrument your functions if you want them traced.

Under durable execution, module functions run in workflow code, as `os_access` does, so they run again when a [Temporal](#temporal-durability) workflow or an [Azure Durable Task](#azure-durable-task-durability) orchestration replays, or a DBOS or Prefect workflow recovers. Keep them to cheap reads that return the same result each time: under Azure Durable Task they run on the orchestrator thread, outside the snippet's time limit. Put side effects in a tool the engine records as an activity, step or task (under DBOS, one decorated with `@DBOS.step`; see [Tools with side effects](dbos.md#tools-with-side-effects)), and make it idempotent, since a recorded call can still run again if it fails before its result is saved.

## Sandbox restrictions

Code runs inside [Monty](https://github.com/pydantic/monty), a sandboxed Python subset:

- No third-party imports. Allowed stdlib modules: `sys`, `typing`, `asyncio`, `math`, `json`, `re`, `unicodedata`, `datetime`, `time`, `random`, `os`, `pathlib`, `collections`, `itertools`, `functools`, `dataclasses`, `copy`, `base64`, `binascii`, `bisect`, `csv`, `decimal`, `fnmatch`, `hashlib`, `os.path`, `tomllib`, `annotationlib`, `colorsys`, `keyword`, `stat`, `statistics` (each must be imported before use). [Host modules](#host-modules) adds modules of your own.
- `asyncio.gather(...)` takes positional awaitables but no keyword arguments. Other task creation and wait APIs are unavailable.
- No clock or randomness by default: `datetime.datetime.now()`, `datetime.date.today()`, `time.time()`, and unseeded `random` fail unless an `os_access` handler implements them (the built-in `OSAccess` does), or, for the clock, `os_policy` sets one. `time.sleep` and `asyncio.sleep` really wait, up to the sleep allowance in [Resource limits](#resource-limits); in a Temporal workflow or an Azure Durable Task orchestration a sleep is a durable timer.
- No `import *`.
- Filesystem I/O needs an `os_access` handler or a `mount`; `os.getenv` / `os.environ` need an `os_access` handler.
- Approval-required (`requires_approval=True`) and external (`kind='external'`) tools stay native under `tools='all'`, so their deferred calls pause the run as usual; an explicit selector can still sandbox them. A sandboxed call that needs approval or is deferred, including one from a toolset wrapped with `.approval_required()` or a tool that raises `ApprovalRequired` or `CallDeferred` from its body (both keep `kind='function'`), needs a `HandleDeferredToolCalls` (or equivalent) capability to resolve it inline; without one, it raises an error the model sees as a retry. In a durable run, such as a DBOS workflow, a `UserError` from a sandboxed call fails the run instead of reaching the model, as it does for a direct tool call. This covers the error for a call no handler resolved and an engine's refusal to wait for a handler's answer.
- Tool results arrive in the JSON shape of their generated stub, which comes from the tool's JSON schema: `Decimal`, `UUID`, and `datetime` arrive as strings, and mapping keys are stringified (`{1: 'a'}` arrives as `{'1': 'a'}`). `bytes` and `bytearray` cross unchanged, since Monty carries binary natively, though the stub declares `str`.
- A sandboxed tool can't be named after a Python builtin such as `list`, `open`, or `print`, since code would call the builtin; `CodeMode` raises `UserError`. Rename the tool, or prefix a toolset whose names you don't control with `toolset.prefixed(...)`.
- A tool without a return schema is callable, but its signature shows `-> Any`, so the model must guess the result's shape; `CodeMode` lists such tools in one `CodeModeReturnSchemaWarning` (a `UserWarning` subclass) per run. Add a return annotation or an MCP `outputSchema`, or for a server that isn't yours, use `warnings.filterwarnings('ignore', category=CodeModeReturnSchemaWarning)`.

## Agent spec (YAML/JSON)

`CodeMode` works with Pydantic AI's [agent spec](../agent-spec.md) for defining agents in YAML or JSON:

```yaml
# agent.yaml
model: {{ anthropic:medium }}
capabilities:
  - CodeMode: {}
```

```python
from pydantic_ai import Agent
from pydantic_ai_harness import CodeMode

agent = Agent.from_file('agent.yaml', custom_capability_types=[CodeMode])
result = agent.run_sync('...')
print(result.output)
```

Pass `custom_capability_types` so the spec loader can instantiate `CodeMode`. The YAML can also pass arguments:

```yaml
capabilities:
  - CodeMode:
      tools: ['search', 'fetch']
      max_retries: 5
```

## Further reading

- [Code mode: make your agents 2x faster and 2x cheaper on long tasks](https://pydantic.dev/articles/why-code-mode-is-the-future) (Pydantic)
- [Tool use via code](https://www.anthropic.com/engineering/code-execution-with-mcp) (Anthropic)
- [Code mode in production](https://blog.cloudflare.com/code-mode/) (Cloudflare)
- [Pydantic AI capabilities](../capabilities/overview.md)

## API reference

::: pydantic_ai_harness.CodeMode

::: pydantic_ai_harness.code_mode.CodeModeReplStore

::: pydantic_ai_harness.code_mode.FileReplStore
