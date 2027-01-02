# Tools Advanced

Read this file when the user wants advanced tool behavior: approval, retries, failed tool results, validation, timeouts, rich tool returns, or tool search/deferred loading.

## Require Tool Approval (Human in the Loop)

Use deferred tools when the run should pause for approval.

```python
from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    DeferredToolResults,
    ToolDenied,
)

agent = Agent('openai:gpt-5.2', name='approval_agent', output_type=[str, DeferredToolRequests])


@agent.tool_plain(requires_approval=True)
def delete_file(path: str) -> str:
    return f'File {path!r} deleted'


result = agent.run_sync('Delete __init__.py')
messages = result.all_messages()

assert isinstance(result.output, DeferredToolRequests)
results = DeferredToolResults()
for call in result.output.approvals:
    # Your decision logic (ask a human, check a policy) on the validated args the tool will receive;
    # here an exact-match allowlist
    allowed = result.output.validated_args[call.tool_call_id]['path'] in {'tmp/cache.txt'}
    # True approves; ToolDenied(message) denies and tells the model why
    results.approvals[call.tool_call_id] = allowed or ToolDenied('That file may not be deleted')

# Resume from the history plus the decisions; no new prompt is needed
result = agent.run_sync(message_history=messages, deferred_tool_results=results)
print(result.output)
```

Two key rules:

- `DeferredToolRequests` must be in the output type
- for conditional approval, raise `ApprovalRequired(...)` instead of marking the whole tool `requires_approval=True` — from the tool function, or from its `args_validator=` so invalid arguments are rejected before a human is asked (see below)

Keep the approval act out of the model's reach, and put the check on the tool:

- Approving is your application's act, never a tool the model can call. Don't give the model an `approve_request(request_id, reviewed_by)` tool: the model would be approving itself under a name it chose. Resolve the deferral outside the model: in the `DeferredToolResults` your code passes back, or in a `HandleDeferredToolCalls` handler. Take the reviewer's identity from the authenticated session your application holds (record it in `DeferredToolResults.answered_by`, or read it from `ctx.deps`), not from a model-supplied argument. The `answered_by` value is recorded as given on the approved call's `execute_tool` span as `pydantic_ai.approval.answered_by`, even with `include_content=False`, so pass an opaque ID when user IDs are sensitive. The decision itself is a `pydantic_ai.approval.decision` event, on the `execute_tool` span for an approval and on the run span for a denial.
- Put the approval on the tool itself (`requires_approval=True`, `ApprovalRequired`, or an approval-requiring toolset or capability that wraps every path to it), so there is one check on every door. A check in one agent's prompt or tool list can be routed around: a peer agent or delegate with broader tools can be asked to do what the first agent was denied.

To get an answer inside the run instead of ending it, add `HandleDeferredToolCalls(handler)` from `pydantic_ai.capabilities` (it adds no tool; it resolves the deferred calls other tools raise). A `handler(ctx, requests)` answers in place with `DeferredToolResults` or returns `None` to decline (next handler, else `DeferredToolRequests` output); it is not journaled, so under a durable engine it reruns on replay. A handler with a third required positional parameter, `handler(ctx, requests, token)` with `timeout=`/`name=` allowed only on this form, gets a resume token (sync or async; sync runs in a worker thread), which either returns `DeferredToolResults` to answer in place (policy, bot, terminal prompt; journaled under a durable engine so replay reuses it) or delivers the token to the approver (Slack message, email link, DB row) and returns `None`, and then waits until separate code resolves the token with the JSON form of `DeferredToolResults` (`{"approvals": {"<tool_call_id>": true}, "answered_by": {"<tool_call_id>": "alice"}}`; the answerer is recorded on the resulting `ToolReturnPart.answered_by` in history, kept in server-held history and reset when a client sends history back). `requests.kind(tool_call_id)` is `'approval'`, `'question'` (from `CallDeferred(kind='question')`, e.g. harness `AskUser`) or `'external'`. Without a durable engine the wait is in process: resolve with `pydantic_ai.external_events.resolve_external_event(token, decision)` (or `fail_external_event(token, reason)`) from anywhere in the same process, e.g. an approval endpoint; it dies with the process. On AWS Lambda durable functions (harness `AWSLambdaDurability`) the token is a callback ID, the wait is journaled and suspends the execution, and the approver calls `send_durable_execution_callback_success`. On Absurd (harness `AbsurdDurability`) the token is `<queue name>:<event key>`, the wait is an Absurd event that suspends the task, and the approver calls `await pydantic_ai_harness.absurd.resolve_external_event(client, token, decision)` (or `fail_external_event(client, token, reason)`) with an `AsyncAbsurd` client. On Temporal (`TemporalDurability`) the token is `<workflow ID>:<event key>`, with an `id` (`HandleDeferredToolCalls(handler, id='approvals')`, stable since the history records it) the handler runs in the capability's own activity on the worker's agent with the worker-side context a tool gets (`ctx.messages`/`ctx.prompt` absent), without one in a local activity from the workflow's agent; either way the result is recorded in the history, the workflow waits on a condition (a `timeout` is a workflow timer), and the approver calls `await pydantic_ai.durable_exec.temporal.resolve_external_event(client, token, decision)` (or `fail_external_event(client, token, reason)`), which signals the workflow; the workflow declares no signal. Without an `id`, import the agent's module in the workflow module under `workflow.unsafe.imports_passed_through()`, or the handler is the sandbox's re-imported copy with its own clients. On DBOS (`DBOSDurability`) the token is also `<workflow ID>:<event key>`: the key is drawn in a `{agent}__external_event.{name}` step, the handler runs in a `{agent}__external_event.{name}.ask` step whose result is recorded, the workflow waits in `DBOS.recv_async` (a `timeout` is the receive's recorded timeout), and the approver calls `await pydantic_ai.durable_exec.dbos.resolve_external_event(token, decision)` (or `fail_external_event(token, reason)`), which sends the workflow a DBOS message in portable JSON; pass `client=DBOSClient(...)` from a process that didn't launch DBOS. On Prefect (`PrefectDurability`) the token is `<flow run ID>:<event key>`, the handler runs in a cached task in the flow's process (a retried flow run reuses its answer), the approver calls `await pydantic_ai.durable_exec.prefect.resolve_external_event(token, decision)` (or `await fail_external_event(token, reason)`) with no client, which stores a flow run input, and the flow polls the Prefect API for it every two seconds, holding its process for the whole wait; a flow that dies mid-wait recovers through the flow's `retries=`, which reuses the cached key, answer and deadline. On other durable engines the engine refuses the wait with `UserError`: an unrecorded wait would ask again on replay, could get a different answer and diverge from the journal, and is lost on restart. A timeout or failure denies pending approvals and fails pending external calls with a message, and the run continues. The token form orders itself innermost, so other deferred-call handlers (a token-less `HandleDeferredToolCalls`, harness `ApprovalReviewer`, harness `AskUser` for its own questions) run before it. `run_stream()` also runs the deferred handlers before ending on a call to a `requires_approval`/external tool, unless text streamed before the call (the call then ends the run unresolved, as `DeferredToolRequests` output or a `UserError` if that isn't an output type, without reaching the handlers). Prefer it over a token-less handler that awaits a human in a durable run: such a handler isn't journaled (re-notifies on replay) and holds the execution while it waits. `RequestInput(ask, ...)` is the deprecated spelling of the token form.

Deferred batches also surface in the event stream: `DeferredToolRequestsEvent` carries the `DeferredToolRequests` once per batch, before any `HandleDeferredToolCalls` handler runs; `DeferredToolResultsEvent` carries the `DeferredToolResults` when a handler resolves requests inline (not when results are provided to a new run via `deferred_tool_results`). A realtime session emits both the same way, with each deferred call as its own batch. A handler that takes a resume token and hands it on also emits `DeferredToolCallsWaitStartEvent` (the pending `requests`, never the token: the server keeps the token from the handler under its own ID for the pending request, as tool call IDs can repeat across runs) while the run waits, and `DeferredToolCallsWaitEndEvent` when the wait ends, in a realtime session too.

## Approve in the Background (Pause, Notify, Resume)

When the approver answers minutes or days later (a background job, a queue worker, a webhook), end the run instead of waiting in it. Keep `DeferredToolRequests` in `output_type`, and when a run ends with it, store `result.conversation`: it carries the pending requests, which can't be rebuilt from the messages (approval vs external, per-call metadata).

```python
from collections.abc import Mapping

from myapp.approvals import claim_paused, notify_approver, save_paused, save_resumed

from pydantic_ai import Agent, ConversationTypeAdapter, DeferredToolRequests, ToolDenied

agent = Agent('openai:gpt-5.2', output_type=[str, DeferredToolRequests])


async def start(prompt: str) -> None:
    result = await agent.run(prompt)
    if isinstance(result.output, DeferredToolRequests):
        save_paused(result.conversation_id, ConversationTypeAdapter.dump_json(result.conversation))  # your storage, with a created-at time
        # Slack, email, a review queue: show each call's `validated_args`, which is what the tool will receive
        notify_approver(result.conversation_id, result.output)


async def on_decision(conversation_id: str, decisions: Mapping[str, bool | ToolDenied], approver: str) -> None:  # tool_call_id -> decision
    # Atomically claim the paused record (conditional delete or status update, or a lock held for the whole run),
    # so a second delivery of the same decision finds nothing and stops here.
    paused = claim_paused(conversation_id)  # your storage; returns None if already claimed
    if paused is None:
        return
    conversation = ConversationTypeAdapter.validate_json(paused)
    assert conversation.deferred_tool_requests is not None
    results = conversation.deferred_tool_requests.build_results(
        approvals=decisions, answered_by=dict.fromkeys(decisions, approver)
    )
    result = await agent.run(conversation=conversation, deferred_tool_results=results)
    # Persist result.conversation (or store a new paused record if it paused again), or release the claim on failure.
    save_resumed(conversation_id, result)
```

- Resume with the same agent (same tools) and `conversation=`; no new prompt is needed. `build_results` raises `ValueError` for a tool call ID that isn't pending in the snapshot it was given, which catches unknown IDs but not a decision that was already applied: claiming the paused record before the run is what makes a decision single-use. Deny with `ToolDenied('reason')` instead of `False` to tell the model why. The resumed run can pause again, so handle `DeferredToolRequests` there too.
- Expiry is yours: the framework doesn't expire pending requests. Store a timestamp with the paused conversation, and when the approver is too late, drop it or resume with `ToolDenied('Approval expired')` so the model can tell the user. Re-check that the world hasn't changed before applying a late approval.
- Several workers may resume the same conversation, and a `ConversationStore` `revision` check only rejects the second *save* after `agent.run()`, not the second execution of the approved tool. Claim the paused record atomically before resuming, as above, and make the tool itself idempotent (for example with a key built from `ctx.tool_call_id`) so a retry after a crash past the claim doesn't repeat its side effect. See [Input and History](./INPUT-AND-HISTORY.md).
- Put a Harness [`ApprovalReviewer`](https://pydantic.dev/docs/ai/harness/approval-reviewer/) in front to have a second model approve the low-risk calls inline, so only the rest pause for a person.
- Full example: [Pausing a conversation](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/#pausing-a-conversation). For a wait that must survive restarts inside one run, use the token form of `HandleDeferredToolCalls` above, with a durable engine.

**Tool approval or a typed proposal?** Use deferred tools when the approver reviews a tool call: the same agent continues after the decision. When the approver reviews a business change (a refund, a plan, an edit to a record), have the agent return a typed `output_type` proposal instead and let your code apply it after approval: the approver sees a domain object rather than tool arguments, and nothing runs until your code applies it. Don't give the agent a tool for an action whose only job is to be approved.

## Make an Agent Resilient with Retries

Raise `ModelRetry` from inside the tool when the model should correct and try again.

```python
from pydantic_ai import Agent, ModelRetry, RunContext

agent = Agent('openai:gpt-5.2', name='retry_agent', deps_type=dict[str, int])


@agent.tool(retries=2)
def get_user_by_name(ctx: RunContext[dict[str, int]], name: str) -> int:
    user_id = ctx.deps.get(name)
    if user_id is None:
        raise ModelRetry(f'No user found with name {name!r}')
    return user_id
```

Use retries for recoverable model mistakes, not application crashes.

The retry is recorded as that call's own `ToolReturnPart` with `outcome='retried'`, carrying the `ModelRetry` message or the validation errors, and reaches the model on the provider's error channel. Its `retry` (a `RetryInfo`) says why in `cause` (a `ToolRetryCause`): `'validation_error'`, `'model_retry'`, or `'unknown_tool'` / `'unavailable_tool'` for a call rejected before any tool ran, which no tool hook sees. `attempt` is which retry of that tool this is (from 1) and `max_retries` the limit, both `None` when the retry isn't charged to the budget. None of it is sent to the model. Match these when you read history: `RetryPromptPart` is deprecated and no longer emitted, and a retry that answers no tool call is a `RetryFeedbackPart` instead. `pydantic_ai.messages.is_retry(part)` matches both; a failed call (`outcome='failed'`) isn't a retry, so check `part.outcome in ERROR_OUTCOMES` on a `BaseToolReturnPart` to find every tool error.

Arguments that fail validation because the model sent an object or array as a JSON string (a string starting with `{` or `[` where the schema expects one, or the whole arguments as one JSON string) are decoded and validated again before any retry; if they pass, the tool runs and the decoded arguments replace the call's in history. Arguments that validate as sent are never changed.

Set the agent-wide tool-retry default with `Agent(retries={'tools': N})`, and override it for a single run (or `iter`) with `agent.run(retries={'tools': N})` — explicit per-tool `retries=` and per-toolset `FunctionToolset(max_retries=N)` still win. A bare `int` at run time overrides both budgets (matching construction), so pass a dict like `{'tools': N}` or `{'output': N}` to change just one.

## Report a Failed Tool Result

Not every failure is a retry. Choose the exception by what you want the model to do next:

- `ModelRetry` — the model should **try again** with corrected arguments or a different approach. Consumes the tool's retry budget.
- `ToolFailed` — the call is **done and failed** (resource missing, operation unsupported, definitive upstream error). The model should **see the result and adapt**. Does **not** consume the retry budget — bound repeated failures with `UsageLimits` at the run level.
- Any other exception propagates and aborts the run.

```python
from pydantic_ai import Agent, RunContext, ToolFailed
from pydantic_ai.capabilities import LocalWorkspace

agent = Agent('openai:gpt-5.2', capabilities=[LocalWorkspace('.')])


@agent.tool
async def read_file(ctx: RunContext[None], path: str) -> str:
    try:
        return await ctx.workspace.read_text(path)
    except FileNotFoundError:
        raise ToolFailed(f'File not found: {path}')
```

Tools that touch project files should use `ctx.workspace`, not `Path` or `open()`, so they follow the agent into sandboxes and remote workspaces and respect workspace authority (`ReadOnlyWorkspace`, trusted workspaces). See [WORKSPACES.md](WORKSPACES.md).

The failure is recorded in message history as a `ToolReturnPart` with `outcome='failed'` — the other error outcome beside `'retried'` — and traced as an error in telemetry. Pydantic AI uses the provider's native error field where one exists; otherwise model-visible content is JSON-framed as `{"error": ...}` so the failure remains explicit.

`ToolFailed` can also be raised from an `args_validator` (see below) and from tool validation/execution hooks with the same model-visible and retry-budget behavior. This is useful for converting a third-party exception into a failed result in one place instead of per tool. MCP servers expose the same retry-vs-failed choice via `tool_error_behavior`. For deferred tools, a `ToolFailed` instance can be supplied as a `DeferredToolResults.calls` value to report an external execution failure, just like `ModelRetry` requests a retry from there.

`ToolFailed` is handled only for function tools, their `args_validator`, and tool validation/execution hooks. Output functions and output validators use `ModelRetry` to request another attempt; there, `ToolFailed` is an ordinary exception that aborts the run unless an output-process error hook recovers from it.

## Validate or Require Approval Before Tool Execution

Use `args_validator=` when arguments are structurally valid but still need business-rule validation before execution or approval. A validator returns `None` on success, raises `ModelRetry` to ask the model to correct the arguments and try again, or raises `ToolFailed` to report a terminal failure the model should adapt to instead of retrying.

It can also raise `ApprovalRequired` or `CallDeferred` to defer the call, exactly as the tool function can — and this is the better place for a conditional-approval decision, since bad arguments are rejected before a human is asked to approve them. The tool isn't executed, the deferral doesn't consume the retry budget, and once the call is approved the validator runs again with `ctx.tool_call_approved` set to `True`.

```python
from pydantic_ai import (
    Agent,
    ApprovalRequired,
    DeferredToolRequests,
    ModelRetry,
    RunContext,
)

agent = Agent('openai:gpt-5.2', name='validation_agent', deps_type=int, output_type=[str, DeferredToolRequests])


def validate_transfer(ctx: RunContext[int], amount: int) -> None:
    if amount > ctx.deps:
        raise ModelRetry(f'Amount must not exceed {ctx.deps}')
    if amount > 100 and not ctx.tool_call_approved:
        raise ApprovalRequired()


@agent.tool(args_validator=validate_transfer)
def transfer_funds(ctx: RunContext[int], amount: int) -> str:
    return f'Transferred {amount}'
```

Validation runs before the approval/deferral gate, so invalid arguments are retried instead of sent to an approver. Under durable execution, a tool with an `args_validator` gets its own validation activity, step, or task; tools without one schedule no extra durable unit.

## Use Advanced Tool Features

Reach for these features when the user needs more than a simple function tool:

- `ToolReturn` for rich return values, separate content/metadata, and `tools` names that reveal deferred tools
- `prepare=` for dynamic tool definitions
- `timeout=` for tool execution limits, or `Agent(tool_timeout=...)` for a default on every tool registered on the agent
- `Agent(max_tool_concurrency=N)` to bound concurrent tool calls within each run
- `annotations=ToolAnnotations(read_only=..., destructive=..., idempotent=..., open_world=..., long_running=..., model_facing=...)` to declare facts about the tool (mirroring MCP's `ToolAnnotations`, plus `long_running` for tools that typically take seconds or more and `model_facing` for tools whose result the model has to receive itself, which MCP never sets) — never sent to the model; a capability may act on an annotation that's set, never on one left `None`; realtime sessions act on `long_running=True` (an instruction line on OpenAI/xAI, `NON_BLOCKING` on Gemini Live, forced pre-tool speech on synced ElevenLabs Agents tools), Harness `BackgroundTools` runs `long_running=True` tools in the background by default, Harness Code Mode keeps `model_facing=True` tools out of `run_code`, and nothing in core Pydantic AI acts on the others yet; placement and run policy stay in `durable`, `sequential`, `timeout`, `defer_loading` and `ui_visibility`. MCP tools carry the server's hints, so trust them only for trusted servers. Capabilities should read `ToolDefinition.annotations` instead of pattern-matching tool names
- `sequential=True` to make a tool a barrier — it runs alone (tools emitted before it finish first, tools after it start once it finishes) while other tools parallelize around it; works on function tools and on output tools via `ToolOutput(sequential=True)`

Example with `ToolReturn`:

```python
from pydantic_ai import Agent, BinaryContent, ToolReturn

agent = Agent('openai:gpt-5.2', name='tool_return_agent')


@agent.tool_plain
def click_and_capture(x: int, y: int) -> ToolReturn:
    return ToolReturn(
        return_value=f'Successfully clicked at ({x}, {y})',
        content=['After:', BinaryContent(data=b'png-data', media_type='image/png')],
        metadata={'coordinates': {'x': x, 'y': y}},
    )
```

Whether a file returned from a tool can travel inside the tool result depends on the model and the file's media type. It goes inside the tool result on Anthropic and OpenAI Responses (images and documents), Gemini 3 (the types in `google_supported_mime_types_in_tool_returns`), and Bedrock (the media kinds a family supports). Everything else — OpenAI Chat Completions, Groq, Mistral, xAI, Hugging Face, Gemini 2.5 and earlier, plus a media type Gemini 3 or Bedrock can't carry, such as audio or video on Gemini 3 — travels on the user channel instead, framed as `<pyai:tool_result tool_name="..." tool_call_id="..." file_id="...">` ... `</pyai:tool_result>` — one set of tags per file — so the model doesn't read tool output as something the user uploaded; the tool result carries `See file <id>.` in its place, except on a failed Gemini return, whose native `error` string takes no file references. A file the model can't read at all, as its profile's file-input flags (`supports_image_input`, `supports_document_input`, `supports_audio_file_input`, `supports_video_input`, and the media types each kind is narrowed to, such as `supported_image_media_types`) say, is replaced in the tool result by a note such as `File d9a13f (audio/mpeg, 48,213 bytes) was not sent: this model cannot read audio files.` instead of failing the request: audio and video on Anthropic and OpenAI Responses, a HEIC image on Claude, OpenAI and Groq models, any file on Cohere, and so on. `FileUnderstanding` describes such a file in text first when configured. A file in a user prompt or in `ToolReturn.content` is sent as it is and still fails a model that can't take it. The framing is applied while the request is built — the file itself stays on the `ToolReturnPart` in history — and it is prompt text, so it says where content came from without attesting it. `ToolReturn.content` is sent unframed: that is user content you chose to add.

Set `tools=['tool_name']` when the call makes a tool declared with `defer_loading=True` available. The executor deduplicates names in first-occurrence order, omits names already revealed, and stores a `ToolAvailabilityDeltaPart` immediately after that call's `ToolReturnPart`. The recorded name remains revealed when history is resumed; an unknown or already-visible name is a no-op when rendered.

Every searchable deferred tool stays in the search corpus after discovery. A `CompactionPart` resets prospective discovery at its exact position, so future requests reveal pre-boundary tools again. For a call in the response currently being dispatched, earlier evidence still counts when the serving provider did not honor that boundary on the request wire; otherwise a call without visible evidence is refused with a "not available yet" retry.

## Add Tools Mid-Run Without Busting the Prompt Cache

Tools may join a run after its first request: `FunctionToolset.add_function()`/`add_tool()` called from inside a tool, a dynamic toolset (`@agent.toolset`) returning more, an MCP server's `tools/list_changed`, or `prepare_tools`/a per-tool `prepare` letting one through. Don't hand-write a `ToolAvailabilityDeltaPart` for these. Each step, the framework compares the visible function tools with those the run started with, records every newcomer as a `ToolAvailabilityDeltaPart` beside that step's tool results, and sets `ModelRequestParameters.introduced_tool_names`. Only immediately available function tools count: a newcomer with `defer_loading=True` joins the tool search corpus and is revealed when a search finds it.

- First-party OpenAI Responses (`OpenAIProvider`) delivers the newcomer as an `additional_tools` item, so `tools[]` stays byte-identical.
- Anthropic models with tool search (Sonnet 4.5+, Opus 4.5+, Haiku 4.5+) deliver it as a `defer_loading` declaration plus a `tool_addition` block (or a synthesized `tool_reference` result). This is stable once a deferred tool is already declared; some models (e.g. Opus 4.8) add a one-time preamble (about 93 tokens) with the first deferred declaration, which moves the cached prefix on that request. A run with a deferred capability that has tools avoids that by declaring a wire-only placeholder deferred tool, `pydantic_ai_deferred_tools` (a reserved name, never in history or `ctx.tools`), from its first request, so the preamble is in the prefix from the start; it costs those tokens once and nothing on older models.
- Everything else, including older Anthropic models and OpenAI-compatible Responses endpoints, appends it to `tools[]` and adds a one-line announcement.

Exception: when no plainly visible tool is left to keep stable (the run started with no visible function, output or native tools, or every tool it started with has since left), the tools present go straight into `tools[]` without being recorded as new, which also keeps Anthropic from receiving a request whose tools are all deferred.

Replays, retries and later runs over the same history don't re-announce it. A compaction during the run re-announces it once without changing `tools[]`; a later run that starts after the compaction declares it in `tools[]` from its first request. The comparison is per run, so a tool that is new to a later run (e.g. unlocked by an approval) goes into `tools[]` from that run's first request. Callability is unchanged: the tool is callable as soon as it exists. Under Temporal, tools run in activities, which aren't re-executed on replay, so drive mid-run changes from workflow-side code (a `prepare_tools` keyed on run state, a dynamic toolset) rather than from inside a tool.

Tools that leave mid-run (a `prepare_tools`/per-tool `prepare` hiding a spent tool, a dynamic toolset or MCP server dropping one, a `before_model_request` hook filtering it out) are recorded too: the same step's `ToolAvailabilityDeltaPart` names each function tool the model has been given that's no longer among the step's tools in `tools_removed`. What it has been given is read from history, so a restart from any point records the same removals: tools a delta or tool search revealed, function tools it called and got a result from, and tools this run offered. A later run over the history that doesn't define one records its removal too. Of the messages a UI client sends, only a reveal is discounted: `sanitize_messages` marks a request whose `ToolAvailabilityDeltaPart` reveals tools, so it's neither counted nor allowed to lift a withdrawal; a call with a result counts whoever wrote it, and only a plain identifier name (`[A-Za-z0-9_-]`, up to 64 characters) is named in the note. A removal is never sent to the client, so each later turn over a client-held history records and announces it again; keep the history on the server to announce it once. Under a capability that moves the agent's tools behind its own (Code Mode, IPython Code Mode, Tool Bridge), loaded or deferred, no removal is recorded and an earlier withdrawal of a tool it still defines isn't enforced. Every model gets an appended note ("The following tool(s) are no longer available: ..."), whatever its addition channel, since no native removal is used yet; a call to the tool is refused with a tool error and not run (the first refusal doesn't count against its retries); and its definition leaves `tools[]`, which moves the cached prefix. A tool that comes back is a newcomer again. Deferred tools still in the search corpus haven't left, and a tool only ever in an earlier run's `tools[]`, never revealed or called, leaves no trace, so it isn't tracked.

## Control Tool Execution When an Output Tool Is Called

When a model calls an output tool (structured output) in the *same* response as other tools, the agent's `end_strategy` controls how those calls run and which one becomes the final result. Most agents never need to touch this, since most responses don't mix an output tool with other tools.

Three strategies (set on the agent, e.g. `Agent(..., end_strategy='exhaustive')`):

- `'graceful'` (default): tools run in emission order; function tools always run (in parallel where possible); the first successful output tool wins, later output tools are skipped. Use when function tool side effects (logging, notifications) should still happen.
- `'early'`: output tools run in emission order, stopping at the first success; function tools in the same response are skipped if an output succeeds, but run if *every* output fails. Fastest when you don't need those function tools once you have a result.
- `'exhaustive'`: every tool runs in parallel; the first valid output by emission order wins; other output tools still execute. Gives the model full visibility that each tool ran, at the cost of discarded output-tool side effects.

Pending work wins under every strategy: an output tool call made while `'drain'` `ctx.in_flight` work runs or enqueued content hasn't reached the model is refused with a free `cause='unavailable_tool'` retry, before output functions and validators run. Under `'early'` a refused output lets the response's function tools run, and work they start counts toward the next output. Start work with `on_end='cancel'` (or register it with `on_end='detach'`) to let an output win over it.

Retry-wins (under `'graceful'` / `'exhaustive'`): if a function tool raises `ModelRetry` (or its args fail validation) in the same response as a successful output, the output result is suppressed so the model addresses the retry next round. Does not apply under `'early'`, nor when streaming (`run_stream` commits the first matching output immediately, behaving like `'early'`).

Native/prompted/image output (`output_type` uses `NativeOutput`, `PromptedOutput`, or image output): the final result comes from the text/image the model returns, not an output tool. Because the model is asked to produce that output directly it usually returns it alone, but some models occasionally return it *and* a function tool call in one response. Under `'early'` a valid output ends the run and the co-emitted function tools are skipped (output that fails validation falls through to the tools); under `'graceful'` / `'exhaustive'` the function tools run and (outside streaming) the run continues. Only applies to *function* tools — a co-emitted output-tool or deferred call takes precedence and the output/image does not preempt it.

Plain text output (`output_type=str` / `TextOutput`, incl. a `str` fallback) is treated differently: the model isn't told its text is the final result, so text alongside a tool call is usually preamble, not an answer. Plain text never preempts a co-emitted function tool — the tool runs under `'early'` exactly as under `'graceful'`. (Streaming still commits the first text as it streams, regardless of `end_strategy`.)

To run a whole run's tools serially, use `with agent.parallel_tool_call_execution_mode('sequential'):` or set `parallel_tool_calls=False` on model settings.

See [Parallel Output Tool Calls](https://pydantic.dev/docs/ai/core-concepts/output/#parallel-output-tool-calls) and [tools-advanced docs](https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#parallel-tool-calls-concurrency).

## Submit the Final Output From a Tool

When a tool already has everything the output needs (e.g. records with long IDs it fetched), have it call `await ctx.submit_output(name, args)` instead of returning the data for the model to copy. `ctx.output_tools` holds the submittable outputs, one `ToolDefinition` per output type keyed by name (like `ctx.tools`), with the same names in every output mode (the output tools for `ToolOutput`; the names tool output would have used for `NativeOutput`/`PromptedOutput`; one taking `response` for text output). The submission goes through the same validation, output functions, output validators and output hooks as model output, so the run still only ends on output matching `output_type`. Once accepted, the tool's call counts as an output tool call at its position, and the run ends after the response's tool calls (per `end_strategy`), with no extra model request. A submission made while `'drain'` work runs or enqueued content is pending is refused before it's processed, like an output tool call: `submit_output()` returns as usual and the tool's return in history is replaced by the refusal.

A rejected submission uses an output retry and raises `ToolRetryError` (from `pydantic_ai.exceptions`): let it propagate, and re-raise it from any broad `except Exception`, so the model gets the errors as the tool's result. A capability's `before_tool_execute`/`after_tool_execute`/`wrap_tool_execute` hooks can submit on behalf of their tool call the same way.

Other capability hooks can submit too: the run then ends before the next model request is sent (that request isn't sent), or, from `after_model_request`, with the submission as an output tool call at the start of the response; a rejection there raises `ModelRetry` with the errors and uses no output retry, and only one such submission can be accepted per run. Output functions, validators and output hooks can't submit.

Under durable execution, only a tool that runs in the agent's own code can submit: `submit_output()` raises `UserError` in a Temporal activity, DBOS step or Prefect task (including one the tool itself runs), so mark the (async) tool `metadata={'temporal': False}` or `metadata={'prefect': False}`; DBOS function tools already run in the workflow.

See [Submitting output from a tool](https://pydantic.dev/docs/ai/core-concepts/output/#submit-output).

## Handle Network Errors and Rate Limiting Automatically

For tool-call retries, use `ModelRetry` and tool `retries=...`.

To retry the agent's model requests on rate limits, overloaded or unavailable models, 5xx and connection errors, add the `RetryOnModelErrors` capability (see [Handle Provider Failures](./AGENTS-CORE.md#handle-provider-failures)). It honors `retry_after`, backs off with jitter, and turns off the provider SDK's own retries for its requests. Do not assume `ModelRetry` alone solves provider failures: it asks the model to try again, it doesn't resend a failed request.

For model requests made outside an agent (direct model requests or a standalone `Model`), use a retrying transport instead: pass a retrying transport such as `AsyncHTTPX2TenacityTransport` to `create_async_httpx2_client(transport=...)` (from `pydantic_ai.models`), which keeps Pydantic AI's client timeouts and user agent, and give the client to the provider as `http_client`. The provider SDK client retries too, on top of the transport; set `model_settings={'max_retries': 0}` to leave retrying to the transport alone, or another count to change the SDK's.

## Recognize Tools by Kind, Not Name

Tool names can be renamed or prefixed, so never recognize a tool by `tool_name`. Match framework tools with `isinstance` on their typed parts (`ToolSearchCallPart`, `LoadCapabilityReturnPart`, ...).

To make your own tool recognizable, define a `ToolKind` with a namespace, a name and optionally the shapes of the tool's arguments and result. Its id, `'{namespace}.{name}'`, is stored on parts, so never rename it. Register typed parts for it with the `kind` class argument (no `@dataclass` needed), parameterizing the base with the kind's shape, and pass the kind as the tool's `tool_kind`:

```python
from typing_extensions import TypedDict

from pydantic_ai import Agent, ToolKind
from pydantic_ai.messages import ToolCallPart, ToolReturnPart


class LookupArgs(TypedDict):
    sku: str


class LookupResult(TypedDict):
    in_stock: bool


lookup = ToolKind('inventory', 'lookup', args=LookupArgs, content=LookupResult)


class LookupCallPart(ToolCallPart[LookupArgs], kind=lookup):
    pass


class LookupReturnPart(ToolReturnPart[LookupResult], kind=lookup):
    pass


agent = Agent('openai:gpt-5.2')


@agent.tool_plain(tool_kind=lookup)
def check_stock(args: LookupArgs) -> LookupResult:
    return {'in_stock': args['sku'].startswith('A')}
```

- The function can take the kind's `args` shape as its one parameter (the model still sees its fields as parameters) or the fields as separate parameters (`def check_stock(sku: str) -> LookupResult`).
- `part.typed_args` is the validated `LookupArgs` and `part.typed_content` the validated `LookupResult`, or `None` while the arguments stream in or if they don't fit. Don't redeclare `args` or `content`.
- The base's type parameter must match the kind's shape (`ToolCallPart[LookupArgs]` for `args=LookupArgs`); a mismatch is a type error and raises `UserError` when the class is defined. A kind without shapes takes a bare `ToolCallPart` / `ToolReturnPart`.
- A typed part may only add properties. Any field raises `UserError` when the class is defined.
- A kind can also declare `metadata=`, the shape of the `metadata` its tool returns through `ToolReturn`. Metadata stays in the history and is never sent to the model. The return part then takes both shapes, as in `ToolReturnPart[LookupResult, LookupMetadata]`. `part.typed_metadata` is the validated metadata, or `None` if it doesn't fit. Metadata doesn't change whether a part is promoted.
- `tool_kind` is accepted by `Tool`, the `@agent.tool` / `@agent.tool_plain` / `FunctionToolset.tool` decorators and `ToolDefinition` (e.g. `replace(tool_def, tool_kind=lookup)` in `prepare`), as the `ToolKind` or its id.
- A run raises `UserError` for a kind that isn't defined, or when the tool's parameters don't fit `args` or its return type doesn't fit `content` (a required field missing or optional, or a mismatched JSON type). Type checkers check the return type already.
- Call and return parts are promoted whenever a `ModelResponse` / `ModelRequest` is built, so hooks and history processors can use `isinstance(part, LookupCallPart)`.
- A history whose kind isn't defined still loads, as base parts that keep their `tool_kind`.

See [Typed tool parts](https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#typed-tool-parts).

To make a tool step aside when a more general tool is on the agent, set `ToolDefinition.unless_tool_kind` to that tool's kind (e.g. `replace(tool_def, unless_tool_kind=file_read)` in `prepare`); to name a tool in instructions or tool results, use `ctx.tool_name_for_kind(file_read)` instead of a hard-coded name:

- The tool is left out of the step when another tool in it has that kind: not sent to the model, not callable, and not returned by `tool_name_for_kind`. It's the local-tool counterpart of `unless_native`.
- A deferred (`defer_loading`) tool counts as present, so the answer doesn't change when it is revealed.
- A tool is only left out in favor of a tool that stays; when tools would each be left out in favor of the other, the one listed first stays. The kind doesn't need to be defined: only ids are compared, so an unknown kind means there's nothing to step aside for.
- `tool_name_for_kind` returns the prefixed name, `None` when no tool has the kind, and the first in `ctx.tools` order when several do. Instruction functions see the current step's tools; `get_tools` / `prepare_tools` see the previous step's.
- In a model adapter, `model_request_parameters.available_tool_names_for_kind(kind)` lists the tools of the kind that the model can call on this request. It leaves out a tool with `defer_loading=True` until the history reveals it.

See [Superseding a tool by kind](https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#unless-tool-kind).

## Tool Search and Tool-Level Deferred Loading

Use tool-level deferred loading when the agent has many tools and the model should discover individual tools on demand via `search_tools`.

Choose which tools are searchable in one place with `ToolSearch(tools=...)`: `'all'`, a list of tool names, a metadata dict, or a callable (a `ToolSelector`). Output tools and the framework's `search_tools` and `load_capability` are never made searchable. A bare `ToolSearch()` defers nothing; it only configures how search runs.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import ToolSearch

agent = Agent('openai:gpt-5.2', name='tool_search_agent', capabilities=[ToolSearch(tools='all')])
```

You can also mark individual tools, or a whole toolset with `.defer_loading()`; a tool is deferred if any of these selects it:

```python
from pydantic_ai import Agent

agent = Agent('openai:gpt-5.2', name='tool_search_agent')


@agent.tool_plain(defer_loading=True)
def lookup_internal_policy(policy_name: str) -> str:
    return f'policy details for {policy_name}'
```

Good fit:

- large MCP servers
- big tool catalogs
- situations where loading all tool schemas would bloat context

For bundle-level progressive disclosure of instructions plus tools, read [Capabilities on Demand](./ON-DEMAND-CAPABILITIES.md) instead.
