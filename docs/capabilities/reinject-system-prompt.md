---
description: "Make sure a Pydantic AI agent's system prompt is always sent, even when message history from a UI or database has dropped it, with ReinjectSystemPrompt."
---

# Reinject System Prompt

[`ReinjectSystemPrompt`][pydantic_ai.capabilities.ReinjectSystemPrompt] is a [capability](overview.md) that ensures the agent's configured [`system_prompt`](../agent.md#system-prompts) is at the head of the first [`ModelRequest`][pydantic_ai.messages.ModelRequest] on every model request. By default, if any [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] is already present in the history, the capability is a no-op (so multi-agent handoff and user-managed system prompts remain authoritative). Set `replace_existing=True` to instead strip the `SystemPromptPart`s in the history the run started with before prepending the agent's configured prompt — useful when the history comes from an untrusted source and the server's prompt must win. It can't tell a client's system prompt from one an earlier server-side run persisted, so it replaces both; system prompts added during the run, for example by a capability or [`ctx.enqueue`][pydantic_ai.tools.RunContext.enqueue], are kept. On later steps of the run, the prompt it put at the head stays as it is while it renders the same, and is replaced when a [dynamic system prompt](../agent.md#system-prompts) renders differently. It strips `SystemPromptPart`s only, so pass untrusted history through [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] as well to also drop the [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart]s that can reach the model in that same voice.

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

The [UI adapters](../ui/ag-ui.md) (AG-UI, Vercel AI) automatically add this capability with `replace_existing=True` in their `manage_system_prompt='server'` mode. They strip the client's system prompts themselves, so their reinjector replaces only the system prompts the history opens with, every rendering of the agent's dynamic system prompts and any copy of its configured prompt, and keeps server-side history's other system prompts, such as one an earlier run enqueued.
