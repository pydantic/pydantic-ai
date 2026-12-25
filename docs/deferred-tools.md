---
description: "Add human-in-the-loop tool approval to Pydantic AI agents, or hand tool calls to a frontend or background worker, and resume the run with the results."
---

# Deferred Tools

There are a few scenarios where the model should be able to call a tool that should not or cannot be executed during the same agent run inside the same Python process:

- it may need to be approved by the user first
- it may depend on an upstream service, frontend, or user to provide the result
- the result could take longer to generate than it's reasonable to keep the agent process running

To support these use cases, Pydantic AI provides the concept of deferred tools, which come in two flavors documented below:

- tools that [require approval](#human-in-the-loop-tool-approval)
- tools that are [executed externally](#external-tool-execution)

!!! tip "Approving a business change rather than a tool call"
    Before reaching for deferred approvals, consider whether the person is really reviewing a change to your data, such as a refund or a record update. If so, give the agent read-only tools, have it produce a typed plan, and let your code apply the plan once it's approved, as shown in [Extract, decide, write](multi-agent-applications.md#extract-decide-write).

When the model calls a deferred tool, there are two ways to resolve it:

- **Resolve it inline**, using a [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] [capability](capabilities/overview.md) with a handler that resolves some or all of the pending calls. The agent run continues in a single call without needing to end and restart — use this when the resolver (e.g. an approval gate, an external service client) lives in the same process as the agent. See [Resolving deferred calls with a handler](#resolving-deferred-calls-with-a-handler).
- **End the run** with a [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output object containing information about the deferred tool calls; the caller gathers approvals/results and then starts a new agent run with the original run's [message history](message-history.md) plus a [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults] object. That follow-up is a separate agent run with its own [`run_id`](message-history.md#correlating-runs-with-run_id-and-conversation_id) (do not reuse the paused run's); keep pause/resume correlation via `conversation_id`. Use this when the resolver lives outside the agent process — e.g. a UI adapter that surfaces pending calls to a user and starts a follow-up run once it has their response.

The two flows compose: a handler can resolve a subset of calls and let the rest bubble up as `DeferredToolRequests` output for an outer caller to handle.

To wait for an answer from outside the process without ending the run, give the [`HandleDeferredToolCalls`](capabilities/handle-deferred-tool-calls.md#two-forms-of-handler) handler a third parameter, a resume token. It either answers right away or hands the token to the approver, and your approval endpoint resolves the token with the decision. By default the wait happens in your process. In a [durable execution](durable_execution/overview.md) run on an engine that supports it, currently [Temporal](harness/temporal.md#waiting-for-approvals-and-answers), [DBOS](harness/dbos.md#waiting-for-approvals-and-answers), [AWS Lambda durable functions](harness/aws-lambda.md#approvals) and [Absurd](harness/absurd.md#waiting-for-approvals-and-answers), the engine records the wait and suspends the run until the decision arrives.

Each pending call says what it waits for: [`DeferredToolRequests.kind()`][pydantic_ai.tools.DeferredToolRequests.kind] returns `'approval'` for a call in `approvals`, and `'question'` or `'external'` for one in `calls`. A tool marks a call as a question for the user, rather than work done elsewhere, with `raise CallDeferred(kind='question')`; Pydantic AI Harness's [`AskUser`](harness/ask-user.md) does. The answer can say who gave it in [`DeferredToolResults.answered_by`][pydantic_ai.tools.DeferredToolResults.answered_by], which Pydantic AI reports but doesn't check. Pydantic AI also records the answerer on the resulting [`ToolReturnPart.answered_by`][pydantic_ai.messages.ToolReturnPart.answered_by] in the message history, so a run resumed from stored history, or audited later, can still tell who approved or denied each call. It survives server-held history (including a UI adapter's `manage_message_history='server'`), but not a round trip through a client: [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] resets it on history a client sent, so a client can't name an approver. An instrumented run also records each approval decision as a [`pydantic_ai.approval.decision` event](logfire.md#approval-decisions).

The stop-the-world flow requires `DeferredToolRequests` to be in the `Agent`'s [`output_type`](output.md#structured-output) so that the possible types of the agent run output are correctly inferred. If your agent can also be used in a context where no deferred tools are available and you don't want to deal with that type everywhere you use the agent, you can instead pass the `output_type` argument when you run the agent using [`agent.run()`][pydantic_ai.agent.AbstractAgent.run], [`agent.run_sync()`][pydantic_ai.agent.AbstractAgent.run_sync], [`agent.run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream], or [`agent.iter()`][pydantic_ai.agent.Agent.iter]. Note that the run-time `output_type` overrides the one specified at construction time (for type inference reasons), so you'll need to include the original output type explicitly.

## Resolving deferred calls with a handler

The recommended way to handle deferred tool calls is to register a [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] [capability](capabilities/overview.md) whose handler receives the [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] and returns a [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults] resolving some or all of them. The tool execution pipeline applies the results inline and the agent run continues in a single call, as if the deferred tools had returned normally.

With a handler in place, `DeferredToolRequests` no longer needs to be declared as an output type — unless you also want unresolved calls to bubble up to the caller (see below).

[`DeferredToolRequests.build_results()`][pydantic_ai.tools.DeferredToolRequests.build_results] is a convenience constructor — it validates that every tool call ID refers to a pending request of the correct kind, and accepts `approve_all=True` to auto-approve any approval requests not otherwise specified.

```python {title="deferred_tool_handler.py"}
from pydantic_ai import (
    Agent,
    ApprovalRequired,
    CallDeferred,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    ToolDenied,
)
from pydantic_ai.capabilities import HandleDeferredToolCalls


async def handle_deferred(
    ctx: RunContext, requests: DeferredToolRequests
) -> DeferredToolResults:
    approvals: dict[str, bool | ToolDenied] = {}
    for call in requests.approvals:
        if call.tool_name == 'delete_file':
            approvals[call.tool_call_id] = ToolDenied('Deleting files is not allowed')
        else:
            approvals[call.tool_call_id] = True

    calls = {call.tool_call_id: f'(external result for {call.tool_name})' for call in requests.calls}

    return requests.build_results(approvals=approvals, calls=calls)


agent = Agent(
    '{{ openai:medium }}',
    capabilities=[HandleDeferredToolCalls(handler=handle_deferred)],
)


@agent.tool_plain(requires_approval=True)
def delete_file(path: str) -> str:
    return f'File {path!r} deleted'  # (1)!


@agent.tool
def update_file(ctx: RunContext, path: str, content: str) -> str:
    if path == '.env' and not ctx.tool_call_approved:
        raise ApprovalRequired
    return f'File {path!r} updated: {content!r}'


@agent.tool_plain
async def send_to_worker(task: str) -> str:
    raise CallDeferred  # (2)!
```

1. Never reached here — the handler denies this call, so the model sees the denial message instead.
2. The handler supplies the result for this external call, so the tool body just signals the deferral.

If the handler declines to resolve some or all of the calls (by omitting them from the returned [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults] or returning `None`), the next [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] (or any other capability that overrides the [`handle_deferred_tool_calls`][pydantic_ai.capabilities.AbstractCapability.handle_deferred_tool_calls] hook) gets a chance, and any still-unresolved calls bubble up as a [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output. To allow that bubble-up, include `DeferredToolRequests` in the agent's `output_type` — so you can combine inline handling with the stop-the-world flow when it makes sense.

[`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] and [`run_stream_sync()`][pydantic_ai.agent.AbstractAgent.run_stream_sync] give the handlers the calls first too, as long as the model didn't stream text before them: they [end the run at the first part of the response that matches the output type](output.md#parallel-output-tool-calls) as soon as it streams, so a call to a tool that requires approval or is external after streamed text still ends the run without reaching the handlers. The run's output is then the unresolved [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests], not the text, or a `UserError` if `DeferredToolRequests` isn't in the agent's `output_type`.

If you're [building a custom capability](capabilities/custom.md) that needs to resolve approvals or external calls itself (e.g. a sandbox that exposes deferred tools), override the [`handle_deferred_tool_calls`][pydantic_ai.capabilities.AbstractCapability.handle_deferred_tool_calls] hook directly on your capability instead of registering a separate `HandleDeferredToolCalls`. The same hook is also available via the [`Hooks`][pydantic_ai.capabilities.Hooks] capability — see [Hooks](hooks.md#deferred-tool-call-hook).

The sections below describe the two kinds of deferred tools the handler can resolve, as well as the alternative stop-the-world flow for each. See [Capabilities](capabilities/overview.md) for how multiple capabilities compose, including [`WrapperCapability`][pydantic_ai.capabilities.WrapperCapability] and the `capabilities=[...]` list.

## Human-in-the-Loop Tool Approval

If a tool function always requires approval, you can pass the `requires_approval=True` argument to the [`@agent.tool`][pydantic_ai.agent.Agent.tool] decorator, [`@agent.tool_plain`][pydantic_ai.agent.Agent.tool_plain] decorator, [`Tool`][pydantic_ai.tools.Tool] class, [`FunctionToolset.tool`][pydantic_ai.toolsets.FunctionToolset.tool] decorator, or [`FunctionToolset.add_function()`][pydantic_ai.toolsets.FunctionToolset.add_function] method. Inside the function, you can then assume that the tool call has been approved.

To require approval for every tool in a [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset], pass `requires_approval=True` to its constructor. It applies to `Tool` instances too; only a function added with `requires_approval=False` opts out.

In a [realtime session](realtime/tools.md#deferred-and-approval-required-tools), approval must be resolved inline, typically by a [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler (a capability hook can resolve it too); a call nothing resolves is refused every time.

If approval depends on the tool call's arguments or the agent [run context][pydantic_ai.tools.RunContext], such as [dependencies](dependencies.md) or message history, raise [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] from the tool function. The [`RunContext.tool_call_approved`][pydantic_ai.tools.RunContext.tool_call_approved] property will be `True` if the tool call has already been approved.

You can also raise it from the tool's [`args_validator`](tools-advanced.md#args-validator), which runs before the tool function and lets you reject invalid arguments before asking a human to approve them.

Base the decision on arguments and context your code can check, not on a confidence or risk score the model reports: see [Don't gate actions on model-reported confidence](output.md#model-reported-confidence).

To require approval for calls to tools provided by a [toolset](toolsets.md) (like an [MCP server](mcp/client.md)), see the [`ApprovalRequiredToolset` documentation](toolsets.md#requiring-tool-approval).

!!! warning "Approval is not an authorization boundary against an untrusted client"
    When you serve an agent over a [UI adapter](ui/overview.md#trust-model-for-client-submitted-messages), the approval decision is submitted by the client along with the rest of the request, and the adapter has no server-side record of which tool calls it issued. A client that can reach the endpoint can approve a tool call of its own making. Human-in-the-loop approval protects against the *model* acting without human sign-off; it does not replace [keeping the history on the server](ui/overview.md#keeping-the-history-on-the-server), authenticating the adapter endpoint and enforcing authorization for sensitive actions inside the tool function itself, which runs regardless of how the call entered the history. This applies to any endpoint that accepts a client's `message_history`, not just the adapters — see [Trust boundary for client-supplied history](message-history.md#trust-boundary-for-client-supplied-history) and [Trust model for client-submitted messages](ui/overview.md#trust-model-for-client-submitted-messages).

When the model calls a tool that requires approval, the agent run will end with a [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output object with an `approvals` list holding [`ToolCallPart`s][pydantic_ai.messages.ToolCallPart] containing the tool name, the arguments as the model sent them, and a unique tool call ID. To show whoever approves a call what will run, read `validated_args[call.tool_call_id]` instead: the arguments the tool will receive, once validated against its schema and rewritten by any [tool validation hook](hooks.md#tool-validation-hooks), such as `after_tool_validate`. The [`validated_args`][pydantic_ai.tools.DeferredToolRequests.validated_args] reference covers the form they're stored in. [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] and [`run_stream_sync()`][pydantic_ai.agent.AbstractAgent.run_stream_sync] don't fill it for a call they end on because its tool requires approval or is external, which they do when no capability can [resolve deferred calls](#resolving-deferred-calls-with-a-handler) ([#13690](https://github.com/pydantic/pydantic-ai/issues/13690)).

`validated_args` includes each parameter's default and any value a validation hook added, and it travels wherever the requests do, such as into a stored [conversation](#pausing-a-conversation), so a validation hook shouldn't add a value, such as a credential, that the approver mustn't see. Read such a value from [dependencies](dependencies.md) in the tool, or add it in a [`before_tool_execute`](hooks.md#tool-execution-hooks) hook. The [AG-UI approval prompt](ui/ag-ui.md#tool-approval-interrupts) shows the client only the arguments the model sent.

When the approved call resumes, the model's arguments are validated again, hooks included. A validation hook whose output isn't determined by the arguments alone, such as one that reads the time or an account balance, can then give the tool different arguments than `validated_args` showed. To make such a change only once the call is approved, rewrite the arguments in [`before_tool_execute`](hooks.md#tool-execution-hooks) instead, which for a `requires_approval=True` tool runs only once the call is approved. To let whoever approves the call change its arguments, approve it with [`ToolApproved(override_args=...)`][pydantic_ai.tools.ToolApproved]; validation, hooks included, then runs on those arguments instead of the model's.

Once you've gathered the user's approvals or denials, you can build a [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults] object with an `approvals` dictionary that maps each tool call ID to a boolean, a [`ToolApproved`][pydantic_ai.tools.ToolApproved] object (with optional `override_args`), or a [`ToolDenied`][pydantic_ai.tools.ToolDenied] object (with an optional custom `message` to provide to the model). You can also provide a `metadata` dictionary on `DeferredToolResults` that maps each tool call ID to a dictionary of metadata that will be available in the tool's [`RunContext.tool_call_metadata`][pydantic_ai.tools.RunContext.tool_call_metadata] attribute. This `DeferredToolResults` object can then be provided to one of the agent run methods as `deferred_tool_results`, alongside the original run's [message history](message-history.md) or its [conversation](#pausing-a-conversation), which also keeps the requests for when the answers come later.

!!! warning "Approved calls are at-least-once on resume"
    On resume, an approved call counts as done only if the message history or conversation you pass already contains its result. If the process stops after the tool executed but before you store the updated messages or conversation, or if two workers resume from the same stored state with the same approval, the call replays and the tool runs again. Make side effects safe to repeat (see [crash recovery](production.md#crash)): pass the external API an idempotency key built from a stable application operation ID (created and stored before the first attempt and reused on resume) and [`RunContext.tool_call_id`][pydantic_ai.tools.RunContext.tool_call_id], or record the key and apply the effect in one transaction. Everything in the tool body outside that key still runs again, and checking the external system before acting does not prevent duplicates from concurrent resumes or crashes partway through the effect.

Here's an example that shows how to require approval for all file deletions, and for updates of specific protected files:

```python {title="tool_requires_approval.py"}
from pydantic_ai import (
    Agent,
    ApprovalRequired,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    ToolDenied,
)

agent = Agent('{{ openai:medium }}', output_type=[str, DeferredToolRequests])

PROTECTED_FILES = {'.env'}


@agent.tool
def update_file(ctx: RunContext, path: str, content: str) -> str:
    if path in PROTECTED_FILES and not ctx.tool_call_approved:
        raise ApprovalRequired(metadata={'reason': 'protected'})  # (1)!
    return f'File {path!r} updated: {content!r}'


@agent.tool_plain(requires_approval=True)
def delete_file(path: str) -> str:
    return f'File {path!r} deleted'


result = agent.run_sync('Delete `__init__.py`, write `Hello, world!` to `README.md`, and clear `.env`')
messages = result.all_messages()

assert isinstance(result.output, DeferredToolRequests)
requests = result.output
print(requests)
"""
DeferredToolRequests(
    calls=[],
    approvals=[
        ToolCallPart(
            tool_name='update_file',
            args={'path': '.env', 'content': ''},
            tool_call_id='update_file_dotenv',
        ),
        ToolCallPart(
            tool_name='delete_file',
            args={'path': '__init__.py'},
            tool_call_id='delete_file',
        ),
    ],
    metadata={'update_file_dotenv': {'reason': 'protected'}},
    validated_args={
        'update_file_dotenv': {'path': '.env', 'content': ''},
        'delete_file': {'path': '__init__.py'},
    },
)
"""

results = DeferredToolResults()
for call in requests.approvals:
    result = False
    if call.tool_name == 'update_file':
        # Approve all updates
        result = True
    elif call.tool_name == 'delete_file':
        # deny all deletes
        result = ToolDenied('Deleting files is not allowed')

    results.approvals[call.tool_call_id] = result

result = agent.run_sync(
    'Now create a backup of README.md',  # (2)!
    message_history=messages,
    deferred_tool_results=results,
)
print(result.output)
"""
Here's what I've done:
- Attempted to delete __init__.py, but deletion is not allowed.
- Updated README.md with: Hello, world!
- Cleared .env (set to empty).
- Created a backup at README.md.bak containing: Hello, world!

If you want a different backup name or format (e.g., timestamped like README_2025-11-24.bak), let me know.
"""
print(result.all_messages())
"""
[
    ModelRequest(
        parts=[
            UserPromptPart(
                content='Delete `__init__.py`, write `Hello, world!` to `README.md`, and clear `.env`',
                timestamp=datetime.datetime(...),
            )
        ],
        timestamp=datetime.datetime(...),
        run_id='...',
        conversation_id='...',
    ),
    ModelResponse(
        parts=[
            ToolCallPart(
                tool_name='delete_file',
                args={'path': '__init__.py'},
                tool_call_id='delete_file',
            ),
            ToolCallPart(
                tool_name='update_file',
                args={'path': 'README.md', 'content': 'Hello, world!'},
                tool_call_id='update_file_readme',
            ),
            ToolCallPart(
                tool_name='update_file',
                args={'path': '.env', 'content': ''},
                tool_call_id='update_file_dotenv',
            ),
        ],
        usage=RequestUsage(cost=Decimal('0.000336'), input_tokens=63, output_tokens=21),
        model_name='{{ openai:medium.name }}',
        model_id='{{ openai:medium }}',
        timestamp=datetime.datetime(...),
        run_id='...',
        conversation_id='...',
    ),
    ModelRequest(
        parts=[
            ToolReturnPart(
                tool_name='update_file',
                content="File 'README.md' updated: 'Hello, world!'",
                tool_call_id='update_file_readme',
                timestamp=datetime.datetime(...),
            )
        ],
        timestamp=datetime.datetime(...),
        run_id='...',
        conversation_id='...',
        metadata={'__pydantic_ai__': {'deferred_pause': True}},
    ),
    ModelRequest(
        parts=[
            ToolReturnPart(
                tool_name='delete_file',
                content='Deleting files is not allowed',
                tool_call_id='delete_file',
                timestamp=datetime.datetime(...),
                outcome='denied',
            ),
            ToolReturnPart(
                tool_name='update_file',
                content="File '.env' updated: ''",
                tool_call_id='update_file_dotenv',
                timestamp=datetime.datetime(...),
            ),
            UserPromptPart(
                content='Now create a backup of README.md',
                timestamp=datetime.datetime(...),
            ),
        ],
        timestamp=datetime.datetime(...),
        run_id='...',
        conversation_id='...',
    ),
    ModelResponse(
        parts=[
            ToolCallPart(
                tool_name='update_file',
                args={'path': 'README.md.bak', 'content': 'Hello, world!'},
                tool_call_id='update_file_backup',
            )
        ],
        usage=RequestUsage(cost=Decimal('0.000482'), input_tokens=86, output_tokens=31),
        model_name='{{ openai:medium.name }}',
        model_id='{{ openai:medium }}',
        timestamp=datetime.datetime(...),
        run_id='...',
        conversation_id='...',
    ),
    ModelRequest(
        parts=[
            ToolReturnPart(
                tool_name='update_file',
                content="File 'README.md.bak' updated: 'Hello, world!'",
                tool_call_id='update_file_backup',
                timestamp=datetime.datetime(...),
            )
        ],
        timestamp=datetime.datetime(...),
        run_id='...',
        conversation_id='...',
    ),
    ModelResponse(
        parts=[
            TextPart(
                content="Here's what I've done:\n- Attempted to delete __init__.py, but deletion is not allowed.\n- Updated README.md with: Hello, world!\n- Cleared .env (set to empty).\n- Created a backup at README.md.bak containing: Hello, world!\n\nIf you want a different backup name or format (e.g., timestamped like README_2025-11-24.bak), let me know."
            )
        ],
        usage=RequestUsage(cost=Decimal('0.001076'), input_tokens=93, output_tokens=89),
        model_name='{{ openai:medium.name }}',
        model_id='{{ openai:medium }}',
        timestamp=datetime.datetime(...),
        run_id='...',
        conversation_id='...',
    ),
]
"""
```

1. The optional `metadata` parameter can attach arbitrary context to deferred tool calls, accessible in `DeferredToolRequests.metadata` keyed by `tool_call_id`.
2. This second agent run continues from where the first run left off, providing the tool approval results and optionally a new `user_prompt` to give the model additional instructions alongside the deferred results.

_(This example is complete, it can be run "as is")_

!!! note "Tool result ordering"
    Tool results follow the order in which the model emitted the corresponding tool calls. In the message history above, `delete_file`'s denied result appears before `update_file`'s result for `.env` because the model emitted `delete_file` first. This is an intentional behavior change in v2: results are no longer grouped by tool kind, so the ordering you see reflects the model's emission order.

### Binding approval to tool-call arguments

For sensitive tools, it can be useful to bind the approval decision to the exact
tool name and arguments that were presented to the reviewer. This prevents an
approval from being treated as a reusable session flag if the action changes
before execution.

One way to do this is to compute a stable fingerprint for each pending
[`ToolCallPart`][pydantic_ai.messages.ToolCallPart], store it with the approval
metadata, and recompute it inside the tool before performing the side effect:

```python {title="approval_bound_tool_call.py"}
import hashlib
import json
from typing import Any

from pydantic_ai import (
    Agent,
    ApprovalRequired,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
)


def tool_call_fingerprint(tool_name: str, args: dict[str, Any]) -> str:
    payload = json.dumps(
        {'tool_name': tool_name, 'args': args},
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


agent = Agent('openai:gpt-5.2', output_type=[str, DeferredToolRequests])


@agent.tool
def update_file(ctx: RunContext, path: str, content: str) -> str:
    if path == '.env' and not ctx.tool_call_approved:
        raise ApprovalRequired(metadata={'reason': 'protected'})

    if ctx.tool_call_approved:
        metadata = ctx.tool_call_metadata or {}
        expected_fingerprint = metadata.get('approved_fingerprint')
        actual_fingerprint = tool_call_fingerprint(
            'update_file',
            {'path': path, 'content': content},
        )
        if expected_fingerprint != actual_fingerprint:
            raise RuntimeError('Approved tool call no longer matches execution arguments.')

    return f'File {path!r} updated: {content!r}'


result = agent.run_sync('Clear `.env`')
messages = result.all_messages()

assert isinstance(result.output, DeferredToolRequests)
requests = result.output

results = DeferredToolResults()
for call in requests.approvals:
    results.approvals[call.tool_call_id] = True
    results.metadata[call.tool_call_id] = {
        'approved_fingerprint': tool_call_fingerprint(call.tool_name, call.args_as_dict()),
    }

agent.run_sync(message_history=messages, deferred_tool_results=results)
```

This pattern does not replace authenticating the caller or authorizing the tool
function. It adds an additional invariant: the approval result is only valid for
the specific tool call that produced the fingerprint.

## External Tool Execution

When the result of a tool call cannot be generated inside the same agent run in which it was called, the tool is considered to be external.
Examples of external tools are client-side tools implemented by a web or app frontend, and slow tasks that are passed off to a background worker or external service instead of keeping the agent process running.

If whether a tool call should be executed externally depends on the tool call arguments, the agent [run context][pydantic_ai.tools.RunContext] (e.g. [dependencies](dependencies.md) or message history), or how long the task is expected to take, you can define a tool function and conditionally raise the [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] exception. Before raising the exception, the tool function would typically schedule some background task and pass along the [`RunContext.tool_call_id`][pydantic_ai.tools.RunContext.tool_call_id] so that the result can be matched to the deferred tool call later.

As with approval, the tool's [`args_validator`](tools-advanced.md#args-validator) can raise `CallDeferred` too, so only calls with valid arguments are handed off.

If a tool is always executed externally and its definition is provided to your code along with a JSON schema for its arguments, you can use an [`ExternalToolset`](toolsets.md#external-toolset). If the external tools are known up front and you don't have the arguments JSON schema handy, you can also define a tool function with the appropriate signature that does nothing but raise the [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] exception.

When the model calls an external tool, the agent run will end with a [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output object with a `calls` list holding [`ToolCallPart`s][pydantic_ai.messages.ToolCallPart] containing the tool name, the arguments as the model sent them, and a unique tool call ID. As for approvals, [`validated_args`][pydantic_ai.tools.DeferredToolRequests.validated_args] holds each call's arguments once validated.

Once the tool call results are ready, you can build a [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults] object with a `calls` dictionary that maps each tool call ID to an arbitrary value to be returned to the model, a [`ToolReturn`](tools-advanced.md#advanced-tool-returns) object, or an exception in case the tool call failed: a [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] if the model should [try again](tools-advanced.md#tool-retries), or a [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] if the failure should be reported to the model as a [failed result](tools-advanced.md#tool-failed) (without consuming the tool's retry budget) so it can decide how to proceed. This `DeferredToolResults` object can then be provided to one of the agent run methods as `deferred_tool_results`, alongside the original run's [message history](message-history.md) or its [conversation](#pausing-a-conversation), which also keeps the requests for when the answers come later.

Here's an example that shows how to move a task that takes a while to complete to the background and return the result to the model once the task is complete:

```python {title="external_tool.py"}
import asyncio
from dataclasses import dataclass
from typing import Any

from pydantic_ai import (
    Agent,
    CallDeferred,
    DeferredToolRequests,
    DeferredToolResults,
    ModelRetry,
    RunContext,
)


@dataclass
class TaskResult:
    task_id: str
    result: Any


async def calculate_answer_task(task_id: str, question: str) -> TaskResult:
    await asyncio.sleep(1)
    return TaskResult(task_id=task_id, result=42)


agent = Agent('{{ openai:medium }}', output_type=[str, DeferredToolRequests])

tasks: list[asyncio.Task[TaskResult]] = []


@agent.tool
async def calculate_answer(ctx: RunContext, question: str) -> str:
    task_id = f'task_{len(tasks)}'  # (1)!
    task = asyncio.create_task(calculate_answer_task(task_id, question))
    tasks.append(task)

    raise CallDeferred(metadata={'task_id': task_id})  # (2)!


async def main():
    result = await agent.run('Calculate the answer to the ultimate question of life, the universe, and everything')
    messages = result.all_messages()

    assert isinstance(result.output, DeferredToolRequests)
    requests = result.output
    print(requests)
    """
    DeferredToolRequests(
        calls=[
            ToolCallPart(
                tool_name='calculate_answer',
                args={
                    'question': 'the ultimate question of life, the universe, and everything'
                },
                tool_call_id='pyd_ai_tool_call_id',
            )
        ],
        approvals=[],
        metadata={'pyd_ai_tool_call_id': {'task_id': 'task_0'}},
        validated_args={
            'pyd_ai_tool_call_id': {
                'question': 'the ultimate question of life, the universe, and everything'
            }
        },
    )
    """

    done, _ = await asyncio.wait(tasks)  # (3)!
    task_results = [task.result() for task in done]
    task_results_by_task_id = {result.task_id: result.result for result in task_results}

    results = DeferredToolResults()
    for call in requests.calls:
        try:
            task_id = requests.metadata[call.tool_call_id]['task_id']
            result = task_results_by_task_id[task_id]
        except KeyError:
            result = ModelRetry('No result for this tool call was found.')

        results.calls[call.tool_call_id] = result

    result = await agent.run(message_history=messages, deferred_tool_results=results)
    print(result.output)
    #> The answer to the ultimate question of life, the universe, and everything is 42.
    print(result.all_messages())
    """
    [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content='Calculate the answer to the ultimate question of life, the universe, and everything',
                    timestamp=datetime.datetime(...),
                )
            ],
            timestamp=datetime.datetime(...),
            run_id='...',
            conversation_id='...',
        ),
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='calculate_answer',
                    args={
                        'question': 'the ultimate question of life, the universe, and everything'
                    },
                    tool_call_id='pyd_ai_tool_call_id',
                )
            ],
            usage=RequestUsage(
                cost=Decimal('0.000256'), input_tokens=63, output_tokens=13
            ),
            model_name='{{ openai:medium.name }}',
            model_id='{{ openai:medium }}',
            timestamp=datetime.datetime(...),
            run_id='...',
            conversation_id='...',
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='calculate_answer',
                    content=42,
                    tool_call_id='pyd_ai_tool_call_id',
                    timestamp=datetime.datetime(...),
                )
            ],
            timestamp=datetime.datetime(...),
            run_id='...',
            conversation_id='...',
        ),
        ModelResponse(
            parts=[
                TextPart(
                    content='The answer to the ultimate question of life, the universe, and everything is 42.'
                )
            ],
            usage=RequestUsage(
                cost=Decimal('0.000408'), input_tokens=64, output_tokens=28
            ),
            model_name='{{ openai:medium.name }}',
            model_id='{{ openai:medium }}',
            timestamp=datetime.datetime(...),
            run_id='...',
            conversation_id='...',
        ),
    ]
    """
```

1. Generate a task ID that can be tracked independently of the tool call ID.
2. The optional `metadata` parameter passes the `task_id` so it can be matched with results later, accessible in `DeferredToolRequests.metadata` keyed by `tool_call_id`.
3. In reality, this would typically happen in a separate process that polls for the task status or is notified when all pending tasks are complete.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

## Pausing a conversation

A run that ends with [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] has paused its conversation: the next run can't go on until the calls are answered, and the answers often come later — a reviewer approves the refund tomorrow, a job finishes on another machine. The run's [`conversation`][pydantic_ai.agent.AgentRunResult.conversation] keeps the requests as [`deferred_tool_requests`][pydantic_ai.conversation.Conversation.deferred_tool_requests], so the conversation you store is everything you need to resume.

That matters because the requests can't be rebuilt from the messages. The history shows which calls are unanswered, but not which need approval and which an external result, or the metadata a tool attached when it deferred. Store the conversation, and those travel with it:

```python {title="pausing_a_conversation.py"}
from pydantic_ai import (
    Agent,
    ApprovalRequired,
    ConversationTypeAdapter,
    DeferredToolRequests,
    RunContext,
)

agent = Agent('{{ openai:medium }}', output_type=[str, DeferredToolRequests])


@agent.tool
def update_file(ctx: RunContext, path: str, content: str) -> str:
    if path == '.env' and not ctx.tool_call_approved:
        raise ApprovalRequired(metadata={'reason': 'protected'})
    return f'File {path!r} updated: {content!r}'


@agent.tool_plain(requires_approval=True)
def delete_file(path: str) -> str:
    return f'File {path!r} deleted'


result = agent.run_sync('Delete `__init__.py`, write `Hello, world!` to `README.md`, and clear `.env`')
stored = ConversationTypeAdapter.dump_json(result.conversation)  # (1)!

conversation = ConversationTypeAdapter.validate_json(stored)  # (2)!
requests = conversation.deferred_tool_requests
assert requests is not None
print(requests.metadata)
#> {'update_file_dotenv': {'reason': 'protected'}}

results = requests.build_results(approvals={'update_file_dotenv': True, 'delete_file': False})  # (3)!
result = agent.run_sync(
    'Now create a backup of README.md',
    conversation=conversation,
    deferred_tool_results=results,
)
print(result.conversation.deferred_tool_requests)  # (4)!
#> None
```

1. Store the paused conversation, for example keyed by `result.conversation_id`.
2. Later — in another request, once someone has reviewed the pending calls — load it back.
3. [`build_results`][pydantic_ai.tools.DeferredToolRequests.build_results] checks each answer against the request it answers, so a stale or mistyped tool call ID fails here rather than in the run.
4. The run finished, so the conversation it hands back isn't waiting on anything.

_(This example is complete, it can be run "as is")_

## Observing deferred tool calls in a stream

Like any other tool call, a deferred tool call emits a [`FunctionToolCallEvent`][pydantic_ai.messages.FunctionToolCallEvent] into the [event stream](agent.md#streaming-events-and-final-output) — but that event alone doesn't tell a stream consumer that the call is paused waiting for interaction, or what kind of interaction is expected. Two additional [`AgentStreamEvent`][pydantic_ai.messages.AgentStreamEvent]s carry that context:

- [`DeferredToolRequestsEvent`][pydantic_ai.messages.DeferredToolRequestsEvent] — emitted once per batch of deferred calls, carrying the [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests]. It's emitted before any [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler runs, so it doesn't say that a call is actually waiting: to show the calls a handler is waiting on, use the wait events below. If no handler resolves all of the requests, the run ends with the pending requests as its `DeferredToolRequests` output.
- [`DeferredToolResultsEvent`][pydantic_ai.messages.DeferredToolResultsEvent] — emitted when a handler resolves (some of) the requests, carrying the [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults]. The resolved calls then execute through the regular pipeline, emitting a [`FunctionToolResultEvent`][pydantic_ai.messages.FunctionToolResultEvent] each. No event is emitted when results are instead provided to a new run via `deferred_tool_results`, as in that case the caller already knows them.
- [`DeferredToolCallsWaitStartEvent`][pydantic_ai.messages.DeferredToolCallsWaitStartEvent] and [`DeferredToolCallsWaitEndEvent`][pydantic_ai.messages.DeferredToolCallsWaitEndEvent] — emitted when a handler that takes a [resume token](capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token) has handed it on and the run starts waiting for the answer, and when that wait ends. They reach the stream while the run waits, so a frontend can show the pending calls. See [Showing the wait in a stream](capabilities/handle-deferred-tool-calls.md#showing-the-wait-in-a-stream).

This keeps resolution and presentation decoupled: a handler can contain pure resolution logic (e.g. waiting for a person's decision through a [resume token](capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token)), while a stream consumer owns all communication with the frontend, without maintaining its own mapping of which tools are interactive.

Continuing the [handler example](#resolving-deferred-calls-with-a-handler) from above:

```python {title="deferred_tool_events.py" requires="deferred_tool_handler.py"}
from pydantic_ai import DeferredToolRequestsEvent, DeferredToolResultsEvent

from deferred_tool_handler import agent


async def main():
    async with agent.run_stream_events(
        'Delete `__init__.py`, write `Hello, world!` to `README.md`, and clear `.env`'
    ) as events:
        async for event in events:
            if isinstance(event, DeferredToolRequestsEvent):
                print(f'Approvals needed: {[call.tool_name for call in event.requests.approvals]}')
                #> Approvals needed: ['update_file', 'delete_file']
            elif isinstance(event, DeferredToolResultsEvent):
                print(f'Resolved: {list(event.results.approvals)}')
                #> Resolved: ['update_file_dotenv', 'delete_file']
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

## See Also

- [Function Tools](tools.md) - Basic tool concepts and registration
- [Advanced Tool Features](tools-advanced.md) - Custom schemas, dynamic tools, and execution details
- [Toolsets](toolsets.md) - Managing collections of tools, including `ExternalToolset` for external tools
- [Message History](message-history.md) - Working with message history for deferred tools, including [`run_id` / `conversation_id`](message-history.md#correlating-runs-with-run_id-and-conversation_id)
- [Realtime tools](realtime/tools.md#deferred-and-approval-required-tools) - Approval-required and deferred tools in a live voice session
