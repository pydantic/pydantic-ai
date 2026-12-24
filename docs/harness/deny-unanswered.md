---
title: Deny Unanswered
description: "Deny approval-required calls and unanswered AskUser questions with readable results, so an unattended run finishes instead of pausing on deferred calls."
---

# Deny Unanswered

`DenyUnanswered` denies approval-required calls and unanswered `AskUser` questions with readable results, so a run nobody attends finishes instead of pausing on `DeferredToolRequests`.

Deferred calls exist for a caller who answers them in a second run. In an unattended run nobody ever will: approvals wait on a person who is not there, questions wait on a user who left, and the run ends with [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests]. [`DenyUnanswered`][pydantic_ai_harness.deny_unanswered.DenyUnanswered] ends the wait inside the run:

- A held approval is denied with [`message`][pydantic_ai_harness.deny_unanswered.DenyUnanswered.message] ([`ToolDenied`][pydantic_ai.tools.ToolDenied]).
- A deferred [`AskUser`](ask-user.md) question, including one whose tool `PrefixTools` renamed, is answered with [`question_message`][pydantic_ai_harness.deny_unanswered.DenyUnanswered.question_message], which says nobody is available to answer rather than that the user declined.

Any other deferred call stays deferred for its own handler. Without `DenyUnanswered`, nothing changes. It records `'deny_unanswered'` as the [`answered_by`](../capabilities/handle-deferred-tool-calls.md) of every call it denies or answers, so the `ToolReturnPart.answered_by` in server-held history tells its results from ones a person or another handler gave. A client that sends the history back [loses it](../ui/overview.md#keeping-the-history-on-the-server).

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/deny_unanswered/)

```mermaid
flowchart TB
    accTitle: Deny Unanswered: deferred calls nobody attended get results inside the run
    accDescr: The model's tool calls include deferred calls. Earlier handlers, such as HandleDeferredToolCalls or an approval handler, get the first say. DenyUnanswered runs innermost on what is left: it denies held approvals with message and answers ask_user_question calls with question_message, and the run continues with those results. Any other deferred call stays deferred. SubAgents and DynamicWorkflow child runs get the parent's DenyUnanswered.
    model(["model"])
    earlier["earlier handlers<br/>HandleDeferredToolCalls,<br/>approval handler"]
    deny["DenyUnanswered()<br/>innermost"]:::capability
    other["other deferred calls<br/>stay deferred"]
    child["SubAgents and<br/>DynamicWorkflow<br/>child runs"]
    model -->|"deferred calls"| earlier
    earlier -->|"what is left"| deny
    deny -->|"ToolDenied(message),<br/>question_message"| model
    deny -.->|"not an approval<br/>or ask_user_question"| other
    deny -.->|"forwarded to"| child
    classDef capability stroke:#E520E9,stroke-width:2px
```

## Usage

```python {run_agent="agent"}
from pydantic_ai import Agent
from pydantic_ai_harness import AskUser, DenyUnanswered

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        AskUser(answerer=None),  # no answerer: every question is deferred
        DenyUnanswered(),
    ],
)
```

Use `message` and `question_message` to change the text the model sees for a denied approval and an unanswered question:

```python
from pydantic_ai_harness import DenyUnanswered

deny = DenyUnanswered(
    message='No one is on duty, so the request was not approved.',
    question_message='No one is on duty to answer; pick a safe default and say which one.',
)
```

Two `DenyUnanswered` on one agent share the default `id` `'deny_unanswered'` and combine into one: the later custom `message` and `question_message` win, so a custom message survives a later plain `DenyUnanswered()`. A `DenyUnanswered` passed to a run replaces the agent's. To keep two apart, give one its own `id`.

## Forwarding to children

[`SubAgents`](subagents.md) delegations and [`DynamicWorkflow`](dynamic-workflow.md) child runs carry the parent run's `DenyUnanswered` into the child's capabilities when it is present, so a delegate that asks a question or requests approval is denied inside the child run too, and the delegation finishes instead of returning a pending child. The handler runs innermost, after every handler that may ask the user, so a present human still wins. The parent's `DenyUnanswered` is passed to the child run, so it replaces a `DenyUnanswered` the child's agent carries.

This forwarding is specific to `DenyUnanswered` for now: a general way for capabilities to pass themselves on to child runs is being designed in [#13135](https://github.com/pydantic/pydantic-ai/issues/13135) and will replace it.

Two kinds of delegation do not receive the parent run's capabilities, so nothing is forwarded there and the child keeps its own behavior: one that a durable engine runs as a tool activity, such as a named sub-agent under `TemporalDurability`, and a remote sub-agent that a `SubAgentWorker` runs for `TaskControl(remote_agents=...)`. Give such a child, or the worker's agent, its own `DenyUnanswered` when it should deny too.

## Telemetry

When it denies or answers anything, `DenyUnanswered` records one `deny_unanswered answered deferred calls` decision (a span that ends at once) per batch of deferred calls, with these attributes:

- `pydantic_ai.deny_unanswered.denied_tool_call_ids`: the tool call ids of the approvals it denied.
- `pydantic_ai.deny_unanswered.answered_tool_call_ids`: the tool call ids of the `AskUser` questions it answered with `question_message`.

It records no content: `message` and `question_message` are not recorded. Core also records each denied approval as a `pydantic_ai.approval.decision` event with `pydantic_ai.approval.approved=false`, as it does for any denial, but that event doesn't say who denied it. The decision puts in the trace what `answered_by`, described above, puts in history.

## API reference

::: pydantic_ai_harness.deny_unanswered.DenyUnanswered

::: pydantic_ai_harness.deny_unanswered.DEFAULT_MESSAGE

::: pydantic_ai_harness.deny_unanswered.DEFAULT_QUESTION_MESSAGE
