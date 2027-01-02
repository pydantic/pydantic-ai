---
description: "Make sure a Pydantic AI agent's system prompt is always sent, even when message history from a UI or database has dropped it, with ReinjectSystemPrompt."
---

# Reinject System Prompt

[`ReinjectSystemPrompt`][pydantic_ai.capabilities.ReinjectSystemPrompt] is a [capability](overview.md) that ensures the agent's configured [`system_prompt`](../agent.md#system-prompts) is at the head of the first [`ModelRequest`][pydantic_ai.messages.ModelRequest] on every model request. By default, if any [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] is already present in the history, the capability is a no-op (so multi-agent handoff and user-managed system prompts remain authoritative). Set `replace_existing=True` to instead make the agent's configured prompt win — useful when the history comes from an untrusted source and the server's prompt must win. The agent's own prompts in the history the run started with, the configured prompt's copies and every rendering of a dynamic system prompt, are replaced by the prompt it prepends. Any other [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] is removed, or, with `forward_foreign_prompts=True`, lowered to the user's authority: the model reads its text as framed data, behind a note that it was a system message in the stored conversation and isn't the application's, the same as [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] lowers it. A copy of the agent's prompt that `sanitize_messages` already lowered is replaced too, so it isn't repeated as text. It can't tell a client's system prompt from one an earlier server-side run persisted, so it removes (or lowers) both; system prompts added during the run, for example by a capability or [`ctx.enqueue`][pydantic_ai.tools.RunContext.enqueue], are kept. On later steps of the run, the prompt it put at the head stays as it is while it renders the same, and is replaced when a [dynamic system prompt](../agent.md#system-prompts) renders differently. It handles `SystemPromptPart`s only, so pass untrusted history through [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] as well to also lower the [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart]s that can reach the model in that same voice. A dynamic system prompt that this capability re-renders gets the current run's [`RunContext`][pydantic_ai.tools.RunContext], including `metadata`, `run_id` and the `run_step` of the request it renders for.

It declares a default `id` of `'reinject_system_prompt'`, so two instances merge instead of raising a duplicate-id error — see [building custom capabilities](custom.md) for the merge rules.

Useful when `message_history` comes from a source that doesn't round-trip system prompts — UI frontends, database persistence layers, conversation compaction pipelines. Without this capability, an agent configured with a `system_prompt` will silently run without it if the history doesn't already include one.

```python {title="reinject_system_prompt.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ReinjectSystemPrompt
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    UserPromptPart,
)

agent = Agent('test', system_prompt='You are a helpful assistant.', capabilities=[ReinjectSystemPrompt()])

# History that's missing the system prompt (e.g. reconstructed from a UI frontend).
history = [
    ModelRequest(parts=[UserPromptPart(content='Hi')]),
    ModelResponse(parts=[TextPart(content='Hello!')]),
]

# Without the capability, the agent would run without its configured system prompt.
# With the capability, the system prompt is reinjected at the head of the first request.
result = agent.run_sync('Follow up', message_history=history)
first_request = result.all_messages()[0]
assert isinstance(first_request, ModelRequest)
system_prompt = first_request.parts[0]
assert isinstance(system_prompt, SystemPromptPart)
assert system_prompt.content == 'You are a helpful assistant.'
```

_(This example is complete, it can be run "as is")_

The [UI adapters](../ui/ag-ui.md) (AG-UI, Vercel AI) automatically add this capability with `replace_existing=True` in their `manage_system_prompt='server'` mode. The client's system prompts reach it already lowered by [`sanitize_messages`][pydantic_ai.messages.sanitize_messages], so their reinjector replaces the system prompts the history opens with, every rendering of the agent's dynamic system prompts and any copy of its configured prompt, including the copies a client sent back, and keeps server-side history's other system prompts, such as one an earlier run enqueued. A client's copy of a dynamic prompt carries no reference to the prompt it came from, so it's recognized by its text: one the agent no longer renders that way stays in the history as the client's data.

Used directly with `replace_existing=True`, it removes the history's system prompts that aren't the agent's own, such as another agent's in a history handed over to this one. Pass `forward_foreign_prompts=True` to keep them as framed data at the user's authority instead. A prompt an earlier agent forwarded this way stays another agent's: a later `ReinjectSystemPrompt` that doesn't forward removes it too. A forwarded prompt is lowered only in what the model is sent: the run's [`conversation`][pydantic_ai.agent.AgentRunResult.conversation], which a conversation store saves, keeps it as it was given, so a [guardrail](../harness/guardrails.md) that redacts it covers what the model reads, not what's stored. Remove or redact such a prompt in the history before the run if it mustn't be stored.
