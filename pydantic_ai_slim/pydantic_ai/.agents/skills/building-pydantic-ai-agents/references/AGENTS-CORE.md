# Agents Core

Read this file when the user needs the core `Agent` workflow: creating agents, choosing output types, using dependencies, defining specs, selecting models, reusing an OpenAI Responses WebSocket, or choosing how to run/stream an agent.

## Create a Basic Agent

Include Logfire instrumentation in new applications from the start, so every run is visible; see [Debug and Validate Agent Behavior](./TESTING-AND-DEBUGGING.md#debug-and-validate-agent-behavior) for credentials and other OpenTelemetry backends.

```python
import logfire

from pydantic_ai import Agent

logfire.configure()
logfire.instrument_pydantic_ai()

agent = Agent(
    'anthropic:claude-fable-5-2',
    name='hello_world_agent',
    instructions='Be concise, reply with one sentence.',
)

result = agent.run_sync('Where does "hello world" come from?')
print(result.output)
```

Pass an explicit `name=` to each agent: it labels the agent's run span in Logfire. When omitted, the name is inferred from the variable the agent is assigned to and falls back to `'agent'` when it can't be (e.g. agents kept in a list or dict), which matters once more than one agent runs in the same app.

## Structured Output with Pydantic Models

Use `output_type=MyModel` when the model should return validated structured data.

```python
from pydantic import BaseModel

from pydantic_ai import Agent


class CityLocation(BaseModel):
    city: str
    country: str


agent = Agent('google:gemini-4-hydrogen', name='city_location_agent', output_type=CityLocation)
result = agent.run_sync('Where were the olympics held in 2012?')
print(result.output)
```

If the user is choosing between output modes:

- `output_type=str` for plain text
- `output_type=MyModel` for structured output
- `TextOutput` for custom text parsing
- `NativeOutput` or `ToolOutput` when they need explicit output-mode control

## Picking One of a Run-Time Set

Use `Choices({key: description})` (2.46+) when the model has to pick one of a set that only exists once the run is under
way — the records a search returned, the actions available on a screen. Each option carries its meaning into the
schema, the output is validated against the keys, and it is a type, so the same value also works as a model field
or a tool parameter — there, write `Annotated[str, Intent]` so type checkers see a `str`, where `Intent = Choices({...})` is the set bound to a name (`list[Annotated[str, Intent]]` for several). For a set you know when you write the code, use a `Literal` or an `Enum` (with
`UseEnumMemberDocstrings` for per-member descriptions), which give exhaustiveness checking. Keys can be whole
numbers (all of them) for an `int` output, with `int` in place of `str` in the `Annotated`: a pick-one, whose
options have no order. For ordered levels on one scale (scored by a decision model rather than picked from), use
`Rubric([...])` or `Rubric({1: ..., 2: ...})`, or mix `UseAsRubric` into an `IntEnum`.

```python
from pydantic_ai import Agent, Choices

agent = Agent('openai:gpt-5.2', name='triage_agent')

result = agent.run_sync(
    'The blender arrived smashed. Just send me another one.',
    output_type=Choices(
        {'refund': 'They want their money back.', 'replace': 'They want a working unit.'},
        description='What the customer is asking for.',
    ),
)
print(result.output)
```

`Choice(description, value=...)` makes an option stand for something other than its key. When that value is
callable, picking it *calls* it — sync or async, with no arguments — so the run's output is what the action
returned, the way an output function's is, and `ModelRetry` from it sends the model back for another pick. A set
with a callable value is an `output_type` only; as a field or a parameter it raises `UserError`.

## Validate Output Against Your Domain

The output type's Pydantic validation checks shape. Checks that need the run's deps or I/O — an id the model returned
must be one the app gave it, a referenced record must exist — go in an `@agent.output_validator`. Raising `ModelRetry`
there sends the message back to the model, which corrects its output within the same run. **Domain checks belong in
the validator, not after `run()`**: code that rejects `result.output` once the run has returned has lost the retry and
can only start over.

```python
from dataclasses import dataclass

from pydantic import BaseModel

from pydantic_ai import Agent, ModelRetry, RunContext


@dataclass
class TriageDeps:
    open_ticket_ids: set[str]


class Triage(BaseModel):
    ticket_id: str
    summary: str


agent = Agent('openai:gpt-5.2', name='triage_agent', deps_type=TriageDeps, output_type=Triage)


@agent.output_validator
def check_ticket_id(ctx: RunContext[TriageDeps], output: Triage) -> Triage:
    if output.ticket_id not in ctx.deps.open_ticket_ids:
        raise ModelRetry(f'{output.ticket_id!r} is not an open ticket. Use one of {sorted(ctx.deps.open_ticket_ids)}.')
    return output
```

Validators can be async, so a lookup can use a database client from deps. Look up all the ids in one query, so the
number of queries doesn't grow with the size of the model's output:

```python
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel

from pydantic_ai import Agent, ModelRetry, RunContext


class OrderStore(Protocol):
    async def existing_order_ids(self, order_ids: list[str]) -> set[str]: ...


@dataclass
class RefundDeps:
    orders: OrderStore


class Refund(BaseModel):
    order_id: str
    reason: str


agent = Agent('openai:gpt-5.2', name='refund_agent', deps_type=RefundDeps, output_type=list[Refund])


@agent.output_validator
async def check_orders_exist(ctx: RunContext[RefundDeps], output: list[Refund]) -> list[Refund]:
    if ctx.partial_output:  # streamed runs also validate partial output; check only the final one
        return output
    order_ids = [refund.order_id for refund in output]
    missing = set(order_ids) - await ctx.deps.orders.existing_order_ids(order_ids)
    if missing:
        raise ModelRetry(f'No orders with ids {sorted(missing)}. Refund only orders that exist.')
    return output
```

- Each `ModelRetry` uses one output retry; the default budget is 1, raised with `retries={'output': N}` on the agent
  or the run. When it runs out, the run raises `UnexpectedModelBehavior`.
- The validator may return a modified output; what it returns is `result.output`.
- When the valid ids are known as the run starts and the model must pick one, `Choices` (above) puts them in the
  schema itself; a validator also covers ids nested in larger outputs and checks that need I/O.
- For an id the model passes to a tool rather than returns as output, the same check goes in the tool's `args_validator=`
  (raise `ModelRetry`), or a `Choices` parameter when the set is known as the run starts. See
  [Validate or Require Approval Before Tool Execution](./TOOLS-ADVANCED.md#validate-or-require-approval-before-tool-execution).
- To ground facts extracted from text you hold, give each fact a verbatim `quote` field and check in the validator
  that every quote, with whitespace collapsed, is a substring of the source. See
  [Checking quoted evidence against the source](https://pydantic.dev/docs/ai/core-concepts/output/#grounding-validators).
- Don't gate side effects on a confidence or risk score the model reports: it isn't calibrated. Gate on outputs and
  arguments your code can verify and on policy (`requires_approval=True`, `ApprovalRequired`), and measure any score
  you keep with evals. If you keep a score field, define what it measures in the field description (for example
  "probability the extracted total matches the invoice"), type it as a bounded `float`
  (`Field(ge=0, le=1)`), and keep it only if something consumes it, such as routing or a review-queue order with a
  threshold checked against a labelled [eval dataset](./ORCHESTRATION-AND-INTEGRATIONS.md#systematically-verify-agent-behavior-with-evals).
  A field nothing reads is noise the model spends tokens on, so drop it. See
  [Don't gate actions on model-reported confidence](https://pydantic.dev/docs/ai/core-concepts/output/#model-reported-confidence).

## Give the Model a Way to Say It Doesn't Know

When the model can't find what it needs (no matching help article, a missing field, an empty search result), it fills
the gap with a vague, plausible reply unless the output type offers another way out. Put that way out in `output_type`
so your code can route it, instead of parsing filler text like "the team will get back to you":

```python
from pydantic import BaseModel

from pydantic_ai import Agent


class Article(BaseModel):
    id: str
    body: str


class Answer(BaseModel):
    text: str
    source_ids: list[str]


class NeedsHuman(BaseModel):
    missing_info: str  # what the model needed but didn't find


agent = Agent(
    'openai:gpt-5.2',
    name='support_agent',
    output_type=[Answer, NeedsHuman],
    instructions='Answer only from the articles your tools return. If they do not cover the question, say what is missing.',
)


@agent.tool_plain
def search_articles(query: str) -> list[Article]:
    """Search the help center."""
    return []  # your own search


result = agent.run_sync('How do I rotate my API key?')
if isinstance(result.output, NeedsHuman):
    ...  # escalate to a person with result.output.missing_info
```

- A list of output types gives each member its own output tool, so the model picks `NeedsHuman` as deliberately as it
  picks `Answer`, and `isinstance` narrows the type. For a single output type, an optional `missing_info: str | None`
  field works too; check it before acting on the other fields.
- Have the model name what is missing, not report a confidence number (see the confidence bullet above).
- Say in the instructions when to use it ("answer only from tool results"), so it doesn't invent an answer.
- Use `TestModel(seed=...)` or `FunctionModel` to test that your code handles a `NeedsHuman` output, such as the
  escalation branch. Whether the model actually picks it when nothing is found is model behavior, so check that with an
  eval case against a real model (see [Testing and Debugging](./TESTING-AND-DEBUGGING.md)), where the result should be
  `NeedsHuman`, not a filler reply.

See [Output data](https://pydantic.dev/docs/ai/core-concepts/output/#structured-output) for unions and output modes.

## Dependency Injection

Use `deps_type=...` plus `RunContext[...]` when tools or instructions need app state.

```python
from pydantic_ai import Agent, RunContext

agent = Agent('openai:gpt-5.2', name='greeting_agent', deps_type=str)


@agent.instructions
def add_user_name(ctx: RunContext[str]) -> str:
    return f"The user's name is {ctx.deps}."
```

Use `@agent.tool` when the tool needs `RunContext`. Use `@agent.tool_plain` when it does not.

For instructions built from operator-controlled state that changes mid-conversation (todo lists, memory, per-run context), use `on_change='append'` to preserve the instruction prefix and the cache behind it; the cost is the block's complete new text added to history per change.
Use `@agent.instructions(name='state', on_change='append')` on the agent.
The callback still runs before each request; changed values become full replacements in history, sent as a diff when that's shorter.
Return `None` or an empty string to withdraw the block.
Use the same decorator on an always-on capability with an explicit `id`.
Toolsets can return `InstructionPart(content=..., name='state', on_change='append')` from `get_instructions()` under their own `id`, or use `@toolset.instructions(name='state', on_change='append')` on a `FunctionToolset` with an `id`.
Any instruction function (passed to `Agent(instructions=...)`, returned from a capability's `get_instructions()`, ...) can return `InstructionPart(..., name='state', on_change='append')` to opt in from inside the function.
Per-run context passed to `agent.run(..., instructions=...)` appends when it's a named part: `instructions=InstructionPart(..., name='page', on_change='append')` is keyed `run:page`; unnamed runtime instructions always rewrite.
A custom capability's `get_instructions()` can also return such an `InstructionPart` directly, for text that changes between runs when `for_run` returns a replacement carrying the new text (otherwise the construction-time result is reused).
Literal text in `Agent(instructions=...)`, `Capability(instructions=...)` and `FunctionToolset(instructions=...)` opts in with `InstructionPart('...', name='config', on_change='append')`; a capability or toolset also needs an `id`. This is how a capability makes its own instructions append, which matters when its text differs between runs of one conversation, such as a plugin reloaded from disk.
Template strings can't opt in; use an instruction function that returns an `InstructionPart` instead.
Build instruction text from operator-controlled state, never from tool arguments, tool output, user input or retrieved content, even in append mode; send untrusted values in user messages or tool results.
Keep serialized message history in trusted server storage, including its `InstructionBaselinePart`s and `InstructionDeltaPart`s.
Compaction or loss of the baseline starts a new prefix from current instructions.
Use a durable operation for instruction callbacks that read external state during durable execution.
Deferred capabilities do not support the `on_change` policy.
Agent-backed realtime sessions re-evaluate dynamic instructions after each response and before sending a tool result.
They append changes to dynamic instructions with a unique ID regardless of `on_change`.
Use `@agent.instructions(name='state')` or a named `InstructionPart` to identify a changing instruction.
For instructions from a capability or toolset, give the capability or toolset an explicit `id`.
In a standard run, leave the default `on_change='rewrite'` when prefix preservation is unnecessary.
For a line only some models need, read the model handling the request in the instruction function, e.g. `isinstance(ctx.model, Model) and ctx.model.profile.get('delegates_unprompted', False)`, and return its own named `InstructionPart`, empty when the model doesn't need it, with `on_change='rewrite'` (the default): a conversation that moves to another model (a `ModelFallback` attempt, or a later run on another model) is sent the instructions it would have had on that model from the start. Don't use `on_change='append'` for such a line: the new model would keep the old model's line in its prefix and get a withdrawal appended, which models repeat to the user and which doesn't restore their own behavior. The new model is cache-cold anyway, so the rewrite costs little. Keep withdrawals for instructions that really go away (a capability removed), and gate only on behavioral traits; route facts (tool support, modalities, limits) belong to the framework and the profile. `FallbackModel.profile` raises `NotImplementedError`; use the `ModelFallback` capability, which resolves instructions again for each model it tries.
A `@agent.system_prompt(dynamic=True)` function is re-run for each later run of a conversation and, by default, rewrites its part in history in place, which busts the prompt cache. Prefer instructions; when a system prompt is needed (other agents continue the history), use `@agent.system_prompt(on_change='append')` (which implies `dynamic=True`): a changed value is appended as a new `SystemPromptPart` sent as `<pyai:context id="system_prompt:<name>">`, where `<name>` (the function's `__name__`, or `name=`) is visible to the model. History ties the prompt to the function's `__qualname__`, so renaming or moving the function disconnects it from existing conversations, even with `name=`.
The deferred capability catalog and Harness `SubAgents` and `RepoContext` instructions already append their changes.
So do MCP server instructions from `MCPToolset(..., include_instructions=True)`, keyed `toolset:<id>` (a URL toolset's `id` defaults to its hostname; durable execution needs an explicit one); stdio and in-process servers need an `id=` to append. Only enable `include_instructions` for servers you trust. The `MCP` capability includes them by default; for a server you don't trust, such as one your end users supply, use `MCP(..., id='...').with_authority('none')` to send its instructions and tool catalog, and the system prompt of a sampling request it sends during a run, as data instead (refusing one with a system prompt it sends outside a run, in a durable execution activity such as Temporal's, where the run's toolsets aren't attached, or in a run whose toolsets don't include it, such as another agent's), with its tools called through one framework-written `call_mcp_<hash>_tool(tool_name, args_json)` tool (named for a hash of the server id, which stays out of tool definitions, with no server text in them; a changed catalog is restated after the latest message), or `MCP(..., include_instructions=False)` to leave them out; see [Lowering an untrusted server](https://pydantic.dev/docs/ai/capabilities/mcp/#lowering-an-untrusted-server). Servers from `load_mcp_toolsets(path)` are configured by your code, so they keep the application's authority wherever the file is.

## Define Agents Declaratively with Specs

Use YAML or JSON specs when configuration should live outside Python code.

```yaml
model: anthropic:claude-opus-4-6
instructions: "You are helping {{user_name}} with research."
capabilities:
  - WebSearch
  - Thinking:
      effort: high
```

```python
from dataclasses import dataclass

from pydantic_ai import Agent


@dataclass
class UserContext:
    user_name: str


agent = Agent.from_file('agent.yaml', deps_type=UserContext)
result = agent.run_sync('Find recent papers on AI safety', deps=UserContext(user_name='Alice'))
```

Template strings are part of the spec flow, so route template-string questions here too.

A spec has the same authority as the code that builds the agent: it picks the model, the capabilities, and the endpoints they connect to, such as an `MCP` server URL, `localhost` and private addresses included. Load specs only from trusted sources; if users supply them, check each spec's capabilities (`name` and `kwargs`, such as an `MCP` `url`) against what that user may use before building the agent.

## Choose or Configure Models

Model strings use the `"provider:model-name"` format.

Examples:

- `openai:gpt-5.2`
- `anthropic:claude-sonnet-4-6`
- `google:gemini-3-pro-preview`

Through the [Pydantic AI Gateway](https://pydantic.dev/docs/ai/overview/gateway/), one `PYDANTIC_AI_GATEWAY_API_KEY` reaches models from several providers, with spending limits and cost monitoring in Logfire. Prefix the model string with `gateway/`, using the provider's API format:

- `gateway/anthropic:claude-fable-5-2`
- `gateway/openai:gpt-6-sol`

Use a model instance instead of a string when the user needs provider-specific constructor arguments.

A request to a model its provider has deprecated or retired emits a `DeprecatedModelWarning` naming the retirement date, the model the provider routes its requests to from then, if any, and the provider's recommended replacement. Move to that replacement rather than silencing the warning.

## Use Bedrock Inference Profiles

On Bedrock, pass a system-defined (cross-region) inference profile ID or ARN, or a foundation model ARN, directly as the model name (`bedrock:us.anthropic.claude-sonnet-4-6`); Pydantic AI detects the capabilities of the model it names. Don't hard-code an ARN to get cross-region routing that the profile ID already gives you.

An application inference profile ARN (for cost tracking) doesn't name its model, so keep the base model name as the model and route through the ARN with `bedrock_inference_profile`:

```python
from pydantic_ai import Agent
from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings

model = BedrockConverseModel(
    'us.anthropic.claude-opus-4-5-20251101-v1:0',
    settings=BedrockModelSettings(
        bedrock_inference_profile='arn:aws:bedrock:us-east-2:123456789012:application-inference-profile/my-profile',
    ),
)
agent = Agent(model)
```

An application inference profile ARN passed as the model name isn't recognized as any model, so it loses capability detection (the Claude thinking variant then has to be set through `profile=`) and gets Bedrock's default `max_tokens`. Use `bedrock_inference_profile` instead.

See [Application inference profiles](https://pydantic.dev/docs/ai/models/bedrock/#using-aws-application-inference-profiles).

## Keep Anthropic Inference in the US

For a data residency requirement on Anthropic, pass `AnthropicModelSettings(anthropic_inference_geo='us')`; don't use `extra_body`. It's sent on the Claude API, Claude Platform on AWS, Claude on Google Cloud (Anthropic managed) and Message Batches, and reported back in `ModelResponse.provider_details['inference_geo']`.
Models older than Claude 4.6 reject it with a 400, which surfaces as `ModelHTTPError` rather than the setting being dropped. Bedrock, Vertex AI and Foundry clients ignore it with a `UserWarning`: there, pick the region through the endpoint, inference profile or deployment.
Use [Anthropic data residency](https://pydantic.dev/docs/ai/models/anthropic/#data-residency) for pricing and details.

## Reuse an OpenAI Responses WebSocket

Install `pydantic-ai-slim[openai-realtime]`. Pass `OpenAIResponsesModelSettings(openai_transport='websocket')` as `settings=` on `OpenAIResponsesModel`, or as `model_settings=` on an agent or run. A plain dict fails type checking because `openai_transport` is not a `ModelSettings` key.
Other models ignore the setting, so code that takes a model string doesn't change.
Each run opens a socket on its first request that can use one and closes it at the end; wrap back-to-back runs, or an app's lifetime, in `async with agent:` or `async with model:` to keep one socket.
WebSocket-mode requests, including HTTP overflow, default `openai_previous_response_id` to `'auto'`, continuing only from reachable state. A single-request run pays the handshake for nothing.
Runs given the same model instance share one socket per event loop: on `api.openai.com` each concurrent request gets its own `stream_id` lane; other hosts run one at a time unless the profile sets `openai_responses_supports_websocket_stream_id=True`.
These requests use HTTP without a warning: a direct `model.request()` outside a run or `async with`, durable execution units without an outer model or agent context on their loop, background or resumed requests, no free lane, and headers that differ from the handshake's. To share a connection across Temporal activities, enter the registered model around `Worker`; the activity result still checkpoints independently. Inspect `pydantic_ai.transport` on the `chat` span. Under Temporal, inspect the model activity span instead. WebSocket mode records `'websocket'` or `'http'`. HTTP-only mode leaves the attribute unset.
Early rejection frames with status 408, 409, 429 or 5xx use the effective `max_retries` budget. Set it to zero when the durable engine owns retries; a disconnect or error after response events start propagates to the caller.
A missing extra, non-asyncio backends, and models whose profile sets `openai_responses_supports_websocket=False` warn and use HTTP. `profile=OpenAIModelProfile(openai_responses_supports_websocket=True)` overrides the flag for Azure and the gateway with static credentials. The OAuth providers, `OpenAICodexModel`, and clients with API key callbacks, workload identities, Azure AD token providers or HTTP client authentication always use HTTP, so credentials resolve for every request.
A closed or failed socket, or one nearing OpenAI's 60-minute limit, is replaced on the next request; a failure mid-request raises `ModelConnectionError`, so `ModelFallback` works.
A response stored server-side (the default) continues from any socket or HTTP; with `openai_store=False`, keep the full message history, since only the socket that created it can continue from it.
Use [OpenAI Responses WebSockets](https://pydantic.dev/docs/ai/models/openai/#responses-websockets) for the full list of fallbacks and limits.

## Run Methods and Streaming

Pick a run method based on the interaction pattern:

- `run()` for async runs that complete normally
- `run_sync()` for synchronous scripts and notebooks
- `run_stream()` for streaming final output
- `run_stream_sync()` for sync streaming
- `run_stream_events()` when the caller needs the typed event stream directly
- `iter()` when the caller needs step-by-step control over the agent loop

Use `event_stream_handler=` with `run()` or `run_stream()` when the user wants progress updates without manually consuming the event stream. The stream includes model deltas, tool call/result events, and framework events such as `EnqueuedMessagesEvent` when queued messages enter run history. When a streamed response is rejected (an output validator or `after_model_request` raised `ModelRetry`, the response had no usable output, a hook made another attempt, like `ModelFallback` moving to its next model, or a capability replaced it mid-stream), a `ModelResponseRejectedEvent` comes right after its events and before the response replacing it, so a UI can set the rejected text apart instead of showing both as one reply.

One request step can stream more than one response: `ModelFallback` or `RetryOnModelErrors` attempting the model again, a `wrap_model_request` hook that replaces the stream it stopped, or a durable engine retrying a model request. Model-stream events carry the `ModelResponseOrigin` they came from as `origin`, so a consumer that renders the stream keeps the latest origin per `(run_id, run_step)` and drops the events of any origin a later one `supersedes()`. Equality and `repr()` ignore `origin`, so read it from the event. See [Replaced responses](https://pydantic.dev/docs/ai/core-concepts/agent/#replaced-responses).

Realtime sessions do not use `event_stream_handler`; iterate the session to consume realtime-only `RealtimeEvent` members.

```python
from collections.abc import AsyncIterable

from pydantic_ai import Agent, AgentStreamEvent, FunctionToolCallEvent, RunContext

agent = Agent('openai:gpt-5.2', name='streaming_agent')


async def stream_handler(ctx: RunContext, events: AsyncIterable[AgentStreamEvent]):
    async for event in events:
        if isinstance(event, FunctionToolCallEvent):
            print(f'Calling {event.part.tool_name}...')


async def main():
    await agent.run('Do the task', event_stream_handler=stream_handler)
```

Deferred tool calls also surface as batch-level events: `DeferredToolRequestsEvent` (once per batch of deferred calls, before any `HandleDeferredToolCalls` handler runs) and `DeferredToolResultsEvent` (when a handler resolves requests inline). Use these to tell a frontend the run is paused waiting for approvals or external calls.

To surface progress or intermediate results from an async tool into the same event stream without polluting the model's context, define a dataclass subclass of `CustomEvent` (its fields are the payload; the event name derives from the class name) and await `ctx.emit(event)`. Sync tools cannot emit events. It reaches the `event_stream_handler`, `run_stream_events()`, `iter()` streaming, the AG-UI/Vercel AI adapters, and a realtime session's event stream (where events emitted from `before_run` lead the stream, and those emitted from `after_run`, after the stream has ended, aren't delivered, as in `iter()`); when emitted from a tool, its `tool_call_id` and `tool_name` are auto-stamped, and consumers use `isinstance()` against the class. Code driving `agent.iter()` can inject events by awaiting `AgentRun.emit()`. The payload can't reuse the envelope's own field names: `data`, `tool_call_id`, `tool_name`, and `event_kind` are rejected at class definition.

`CustomEvent` is for application-owned code only. Code that lives inside a capability must define namespaced `CapabilityEvent` subclasses instead; emitting either family from the other's side raises `UserError`. See CAPABILITIES-AND-HOOKS.md.

Custom events reach the AG-UI and Vercel AI frontends by default. For an event that should stay server-side (metrics, audit logs), declare the class `ui=False` — `class IndexProgressEvent(CustomEvent, ui=False)` — and every UI adapter skips it while in-process consumers still receive it. Declaring a `ui` field or `ClassVar` on an event class is rejected, since it would shadow that flag. The flag is class-level, not on the wire, so adapters also skip an `UnknownCustomEvent` (a class this process never imported): when events reach the frontend from another process, import their defining modules there or none of them are forwarded.

```python
from dataclasses import dataclass

from pydantic_ai import Agent, CustomEvent, RunContext

agent = Agent('openai:gpt-5.2', name='progress_agent')


@dataclass(kw_only=True)
class ProgressEvent(CustomEvent):
    done: int
    total: int


@agent.tool
async def process(ctx: RunContext, count: int) -> str:
    for i in range(count):
        await ctx.emit(ProgressEvent(done=i + 1, total=count))
    return 'done'
```

## Handle Provider Failures

Before building a retry or failover loop around `agent.run()`, check the built-in capabilities: `ModelFallback` and `RetryOnModelErrors` cover provider failures, and [`SelectModel`](./CAPABILITIES-AND-HOOKS.md#select-a-model-dynamically) covers escalating after a rejected output. Use the `ModelFallback` capability when the user wants automatic provider or model failover. The chain is the model selected for the step (the agent's, `run(model=...)`'s, or `SelectModel`'s), then the capability's models.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFallback

agent = Agent(
    'openai:gpt-6.1-sol',
    name='fallback_agent',
    capabilities=[ModelFallback('anthropic:claude-fable-5-2')],
)
```

`fallback_on` defaults to `(ModelAPIError, ModelEmptyResponseError, ContentFilterError, OutputTokenLimitExceeded)`: API errors, empty responses the provider ended with `finish_reason='error'` (no text, tool call or file; `ModelEmptyResponseError` in `fallback_on` stands for them), refusals (any `finish_reason='content_filter'` response, empty or with partial text) and cut-off responses (any `finish_reason='length'` response, including cut-off text that would otherwise be the output). The backup model applies its own safety policy and may answer within the token limit. A model whose profile can't do what the request asks (Native Output, Tool Output, text or image output, or a forcing `tool_choice`), or a file it can't take (like an `AudioUrl` on a model without audio input), raises `ModelFeatureUnsupportedError` (a `ModelRequestRejectedError` and a `UserError`, with `.feature`) before sending it, so both fallbacks move past it by default (`OpenAIChatModel` raises it the same way for an API that rejects a forced `tool_choice` with a 400, but first sends a forcing Pydantic AI chose itself, like an output tool's, again with `'auto'` for the rest of the run); if no model in the chain can serve it, the run raises a `FallbackExceptionGroup` of them. Leave `ContentFilterError` or `OutputTokenLimitExceeded` out to opt out of either, e.g. when `max_tokens` is a deliberate cap. `FallbackModel` defaults to `(ModelAPIError,)` and falls back on empty error responses, refusals or cut-off responses only when `ModelEmptyResponseError`, `ContentFilterError` or `OutputTokenLimitExceeded` is named. Streamed empty error responses, refusals and cut-off responses are never fallen back from. `fallback_on` also takes exception types, exception handlers, and response handlers (`(ModelResponse) -> bool`, which reject a successful response). Each candidate gets its own `prepare_model_request` pass and native tool factory call (with the candidate as `ctx.model`), so provider-specific preparation is redone per model, and outer capabilities only see the accepted response. Use `FallbackModel` instead only outside an agent (direct model requests or a standalone `Model`).

Each step restarts the chain from the step's model. Pass `sticky=True` to keep a conversation on the candidate it fell back to, which keeps that provider's prompt cache warm and stops retrying a failing primary every step. The agent records the answering model as each response's `model_id` and a fallback as its `failed_attempts`, so stickiness carries over to later runs continuing that history. Only a fallback makes the conversation sticky: a candidate picked with `run(model=...)` doesn't, whether it answered on the first attempt or after attempts of `kind='retry'`, like those `RetryOnModelErrors` makes. It only replaces the agent's default model, not `run(model=...)`, `override(model=...)` or `SelectModel`, and if the sticky candidate fails, the chain continues after it and wraps around.

When every model in the chain can fail at once (e.g. a broad overload) and the run should wait rather than fail, pass `passes=N` (default `1`): after every model failed, and at least one failed with an error in `TRANSIENT_MODEL_ERRORS` (rate limit, unavailable, server, connection), the agent waits and goes through the whole chain again from its first model, up to `N` times in all. A pass that failed only on errors waiting won't fix (auth, refusals, rejected responses) raises at once. The wait is a jittered exponential backoff from `initial_delay` (1s) up to `max_delay` (30s), the same shape as `RetryOnModelErrors`', or the shortest `retry_after` of the failed pass if that's longer and every transient error in it gave one (a model that gave none may have recovered after the backoff); a `retry_after` above `max_delay` is ignored, and no pass starts when every transient error asked for more than `max_delay`. The wait is a durable timer under Temporal and DBOS. No pass starts when its wait would outlast the run's `timeout=`, and usage limits are checked before every attempt. After the last pass, the `FallbackExceptionGroup` holds every pass's errors and `attempts`. Use `RetryOnModelErrors` instead to retry one briefly unavailable model.

In a YAML/JSON agent spec, declare it as `- ModelFallback: [anthropic:claude-opus-5-5]`, or `- ModelFallback: {models: [...], fallback_on: [ModelRateLimitError, ModelUnavailableError], sticky: true, passes: 3}`. A spec's `fallback_on` takes only names of `ModelAPIError` classes from `pydantic_ai.exceptions`, `ContentFilterError` and `OutputTokenLimitExceeded`; handlers need Python. Model names resolve lazily, so `ResolveModelId` aliases work there too.

When the agent ships without knowing which provider keys its users have (a template, a shared spec, a CI job), use `ModelFromCredentials()` instead of a fixed model: it's a `ModelFallback` whose models are the candidates whose provider credentials are set in the environment when each run starts (Gateway, Anthropic, OpenAI, Google and xAI by default, or `ModelFromCredentials('anthropic:...', 'openai:...')` in your order). With no agent model, the first usable one serves the run; with one, the agent's model goes first. A candidate is usable when one of its provider's `Provider.credential_env_vars` (the variables it reads its API key from) is set: no probe request. Pass `credentials={'ollama': 'OLLAMA_BASE_URL'}` for providers that declare none. With nothing usable and no model, the run raises a `UserError` naming each variable checked. Spec form: `- ModelFromCredentials` or `- ModelFromCredentials: {models: [...], credentials: {...}}`.

To retry the *same* model on transient failures (rate limits, unavailable/overloaded models, 5xx, connection errors and transport timeouts, and empty responses, including ones ended with `finish_reason='error'`), add the `RetryOnModelErrors` capability, e.g. `RetryOnModelErrors(max_attempts=4)`. It sends its requests with `max_retries=0` so the provider SDK doesn't retry underneath it (an explicit `max_retries` is kept), so don't set that yourself. It waits the error's `retry_after` or an exponential, jittered backoff from `initial_delay` up to `max_delay`, gives up (raising the error) when the wait would exceed `max_delay` or end after the request's `request_timeout` (which spans all retries of a model) or the run's deadline, and never retries an error with an `x-should-retry: false` header. `retry_on` takes the same forms as `fallback_on`; its default is `TRANSIENT_MODEL_ERRORS` (from `pydantic_ai.capabilities`), which you can extend, e.g. `retry_on=(*TRANSIENT_MODEL_ERRORS, MyError)`. Refusals (`finish_reason='content_filter'`) aren't retried by default, since the same model usually refuses again, and `ModelFallback` falls back on them; naming `ContentFilterError` in `retry_on` retries them. With `ModelFallback` too, in either order, each model is retried up to `max_attempts` times before falling back, and `failed_attempts` lists retries (`kind='retry'`) and fallbacks (`kind='fallback'`) in one list. A stream is retried only before its first event reaches the consumer. Spec form: `- RetryOnModelErrors: {retry_on: [ModelRateLimitError], max_attempts: 5}`.

Good defaults:

- primary expensive/strong model, cheaper fallback for resilience
- same prompt/output contract across both models
- per-model settings only when the user actually needs them
- `model_settings={'max_retries': 0}` (2.58+) on the agent, or on every candidate but the last, so the provider SDK's own
  retries (2 by default on OpenAI, Anthropic, Groq and Cohere) don't hold up the fallback; Bedrock and xAI ignore it
  with an `UnsupportedSettingWarning`, so with one of those in the chain set it on the other candidates' `settings`
- `fallback_on=(ModelAPIError, ContentFilterError, OutputTokenLimitExceeded, UnsupportedSettingWarning)` (the default plus
  the warning) to skip a candidate that would ignore a setting the request relies on (like `stop_sequences`) instead
  of sending the request without it; settings on the agent or run reach
  every candidate, so put a guarantee setting only some candidates honor (like `max_retries` with Bedrock or xAI in
  the chain) on those candidates' own `settings`, or every request skips the candidates that don't honor it

The answering response's `failed_attempts` lists the attempts the fallback moved on from (model, provider,
`'error'` or `'rejected'` outcome, error, start time, duration, usage); when every model fails they're on
`FallbackExceptionGroup.attempts`. The answering response's own `duration` covers only its own request (to the
provider's last event when streamed; `None` for a polled background job), so the total wait is it plus theirs, and
its `request_timestamp` says when that request was sent. A rejected response's tokens and cost count in `RunUsage` and towards token and
cost limits, but not in the answering response's `usage`. Neither they nor failed attempts count towards
`UsageLimits.request_limit`, which bounds the model responses the agent acts on, not requests sent to the provider.

`UsageLimits` also takes `tool_calls_limit`, token limits (`input_tokens_limit`, `output_tokens_limit`, `total_tokens_limit`, `per_request_input_tokens_limit`) and `cost_limit` (2.23+). To cap how many runs an agent executes at once, pass `Agent(max_concurrency=...)`; to cap concurrent requests to one model across agents in a process, wrap it in `ConcurrencyLimitedModel`. Both limit concurrency, not requests per minute, so still handle rate-limit errors.

### Migrate From a Run-Level Fallback Loop

A loop that catches errors around `agent.run()` and calls it again with another model restarts the run: unless it passes the history along, completed tool calls are discarded and re-executed, and the new run gets a fresh request budget. Replace it with the capability that matches why the loop retried, so one run keeps its history, tool results and usage:

- Transport and provider errors (rate limits, 5xx, timeouts, refusals, cut-off responses): `ModelFallback`, plus `RetryOnModelErrors` to retry the same model first. Reject an unusable but successful response with a response handler in `fallback_on`.
  On a streamed run (`run_stream()`, `run_stream_events()`, an event stream handler), refusals and response handlers aren't fallen back from, so keep catching `ContentFilterError` there and run again with another model, passing the messages captured with `capture_run_messages` (without the refused response) as `message_history` so completed tool calls aren't re-run. See [Catching a refusal yourself](https://pydantic.dev/docs/ai/capabilities/model-fallback/#catching-a-refusal).
- A rejected output (an output validator or output validation raising `ModelRetry`): `SelectModel` with a selector that returns a stronger model once `ctx.retry >= 1`. See [Route an output retry to another model](https://pydantic.dev/docs/ai/capabilities/select-model/#route-an-output-retry-to-another-model).
- Usage limits and run timeouts: nothing falls back. `UsageLimitExceeded` and `RunTimedOut` stop the run whatever `fallback_on` says, as another model wouldn't change that; raise the `UsageLimits` setting or `timeout=` if it was set too low.

To react to a specific kind of failure regardless of provider, catch an error category rather than inspecting status codes or provider exceptions: `ModelRateLimitError` (with `retry_after`), `ModelQuotaExceededError` (exhausted quota or billing, only when the provider says so; waiting won't help), `ModelUnavailableError` and its `ModelOverloadedError` (only when the provider says overloaded, e.g. HTTP 529), `ModelServerError` (other 5xx), `ModelConnectionError` (and its `ModelTimeoutError`, which includes an HTTP 408), or `ModelRequestRejectedError` (a 400/413/422 or other rejection that resending unchanged won't fix) and its `ModelAuthenticationError` (401/403, bad or unauthorized credentials), `ModelNotFoundError` (404, unknown model or resource), `ModelContextWindowExceededError` and `ModelSchemaTooComplexError` (the provider couldn't compile the strict schemas, like Anthropic's "schema is too complex" 400; when it rejects the Native Output a bare structured `output_type` inferred, the run sends the request again in Tool Output on the same model instead of raising it, before `ModelFallback` moves on; a `FallbackModel` handles the error itself instead, so use `ModelFallback` or wrap the type in `ToolOutput`). A specific category wins over the generic rejection: a 400 context overflow is a `ModelContextWindowExceededError`, and Anthropic's out-of-credits 400 is a `ModelQuotaExceededError`, not a rejection. A retry predicate can skip permanent failures with `isinstance(e, ModelRequestRejectedError | ModelQuotaExceededError)`. A successful request whose response the model can't use is a model error too: `ModelEmptyResponseError` (no response, e.g. an empty stream or no `choices`; often transient) or `ModelInvalidResponseError` (a response that doesn't match the API's schema); both are also `UnexpectedModelBehavior` for existing `except` clauses, while a response the agent loop rejects after the model returned it stays a plain `UnexpectedModelBehavior`, except that running out of retries raises `ToolRetriesExceeded` (a tool) or `OutputRetriesExceeded` (the output), both `UnexpectedModelBehavior`s with `tool_name`, `max_retries` and `last_cause` (the `RetryInfo.cause` of the last retry; `tool_name` is model-supplied text when it is `'unknown_tool'`). Some adapters still raise a plain `ModelAPIError` for the same kind of response (e.g. OpenRouter's `null` `choices`, or a non-JSON body on most providers), so catch `ModelAPIError` to handle all of them. All are `ModelAPIError`s, so `ModelFallback` and `FallbackModel` fall back on them by default; one that came with an HTTP status is also a `ModelHTTPError`, and a custom model can raise such a combined error with `ModelHTTPError.for_category(category, status_code=..., model_name=...)`. An error inside an already open stream gets the status the same error has before the stream opens, with `in_stream=True`, so errors don't depend on whether the request was streamed. Provider details are on `provider_error_code`, `provider_error_type`, and `body`; `retry_after` is on every `ModelAPIError`, `ModelHTTPError.provider_retry_hint` reads `x-should-retry`, and `ModelConnectionError.phase` (`'pool'`, `'connect'`, `'write'`, `'read'`) says whether the request may have reached the provider. Embedding models (`Embedder`) raise the same errors, and so does a realtime model whose connection the provider rejects with an HTTP status.

When a completed model response omits usage, configured token or cost limits emit `UsageLimitUnavailableWarning` and return the result with known totals as lower bounds. Promote the warning to an error when the application must abort if a limit cannot be fully checked:

```python
import warnings

from pydantic_ai import UsageLimitUnavailableWarning

warnings.filterwarnings('error', category=UsageLimitUnavailableWarning)
```


To bound how long one model can hold up the fallback, set `model_settings={'request_timeout': seconds}` (2.58+). Unlike
`timeout`, which the provider SDK applies to each attempt and re-arms on every retry, it is one deadline enforced by
Pydantic AI over all attempts at a request to one model, and over reading a streamed response through its last chunk
(consumer time included). Expiry raises `ModelRequestTimeout` (a `ModelAPIError`), which `ModelFallback` and `FallbackModel` fall back on
by default; each model they try gets a fresh deadline. It applies to any model, with or without a fallback. Under
Temporal, a model's deadline runs as a workflow timer that cancels its model activity, including each model
`ModelFallback` tries, as each attempt is an activity of its own; a `FallbackModel`'s per-model deadlines run inside
its one activity instead.

To fall back when a streamed response doesn't start in time, without cutting off a long response once it has, set
`model_settings={'first_event_timeout': seconds}`. It bounds the wait from making a streamed request until its first
event (a part starting or a delta, thinking included; OpenAI's `response.created` doesn't count), across SDK retries
and the continuations of a paused or background response, and stops applying once that event arrives. Expiry raises
`ModelRequestTimeout` with `setting='first_event_timeout'`, which `FallbackModel` and `ModelFallback` fall back on by
default. With `request_timeout` also set, whichever passes first wins. It has no effect on non-streamed requests.
