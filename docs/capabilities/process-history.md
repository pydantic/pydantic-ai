---
description: "Trim, redact or summarize the message history before each model request in a Pydantic AI run by wrapping a history processor in the ProcessHistory capability."
---

# Process History

[`ProcessHistory`][pydantic_ai.capabilities.ProcessHistory] is a [capability](overview.md) that wraps a [history processor](../message-history.md#processing-message-history): a function that receives the message history before each model request and returns the (possibly modified) list of messages to send. Use it to trim old turns, redact sensitive content, or summarize long conversations:

```python {title="process_history.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.messages import ModelMessage


def keep_recent(messages: list[ModelMessage]) -> list[ModelMessage]:
    return messages[-5:]  # (1)!


agent = Agent('{{ openai:medium }}', capabilities=[ProcessHistory(keep_recent)])
```

1. Keep only the five most recent messages. In practice you'll want to keep the first request too, so the system prompt survives — see [Processing Message History](../message-history.md#processing-message-history) for complete patterns.

The processor may be sync or async, and may optionally take a [`RunContext`][pydantic_ai.tools.RunContext] as its first argument to access dependencies and run state. Multiple `ProcessHistory` capabilities apply in registration order. Note that the processed messages *replace* the run's message history, so [`all_messages()`][pydantic_ai.agent.AgentRunResult.all_messages] returns the processed history; the result's [`conversation`][pydantic_ai.agent.AgentRunResult.conversation] keeps the original history and every message the run added, so you don't need a copy to store or continue the whole conversation.

`ProcessHistory` runs its processor as the [`process_history`](custom.md#processing-history) capability hook, once per request step. Implement that hook in a capability of your own to combine it with other behavior, or use [`before_model_request`](../hooks.md#model-request-hooks) to change only what one request sends or to short-circuit the model call; [Which hook to use for the history](../hooks.md#which-hook-when) compares them. See [Processing Message History](../message-history.md#processing-message-history) for the full guide, including summarization examples and interactions with [`new_messages()`][pydantic_ai.agent.AgentRunResult.new_messages].

## Changing only the request {#request-only}

`ProcessHistory` makes the processed messages the run's history, so [`all_messages()`][pydantic_ai.agent.AgentRunResult.all_messages] and [`new_messages()`][pydantic_ai.agent.AgentRunResult.new_messages] return them too. When the processing is only for the model, such as sending older results of a bulky tool as a placeholder to save tokens, and the run's messages must keep what the tools returned, write a [custom capability](custom.md) instead. Its [`before_model_request`][pydantic_ai.capabilities.AbstractCapability.before_model_request] hook assigns the processor's result to `request_context.messages`, which [changes only what the request sends](custom.md#steering-messages-and-reminders), and leaves [`ctx.messages`][pydantic_ai.tools.RunContext.messages], the run's history, alone:

```python {title="request_only_history.py"}
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel


@dataclass
class RequestOnlyHistory(AbstractCapability[Any]):
    processor: Callable[[list[ModelMessage]], list[ModelMessage]]

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        request_context.messages = self.processor(request_context.messages)
        return request_context


def omit_older_results(messages: list[ModelMessage]) -> list[ModelMessage]:
    processed: list[ModelMessage] = []
    for i, message in enumerate(messages):
        if isinstance(message, ModelRequest) and i < len(messages) - 1:
            message = replace(  # (1)!
                message,
                parts=[
                    replace(part, content='[older result omitted]')
                    if isinstance(part, ToolReturnPart)
                    else part
                    for part in message.parts
                ],
            )
        processed.append(message)
    return processed


def tool_results(messages: list[ModelMessage]) -> list[Any]:
    return [p.content for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]


sent: list[list[Any]] = []


def search_three_times(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # (2)!
    sent.append(tool_results(messages))
    if len(sent) <= 3:
        return ModelResponse(parts=[ToolCallPart('search', {'query': f'query {len(sent)}'})])
    return ModelResponse(parts=[TextPart('Found it.')])


agent = Agent(
    FunctionModel(search_three_times),
    capabilities=[RequestOnlyHistory(omit_older_results)],
)


@agent.tool_plain
def search(query: str) -> str:
    return f'long result for {query}'


result = agent.run_sync('Find it.')
print(sent[-1])
#> ['[older result omitted]', '[older result omitted]', 'long result for query 3']
print(tool_results(result.new_messages()))
#> ['long result for query 1', 'long result for query 2', 'long result for query 3']
```

1. Build new messages and parts instead of changing them in place: the messages in `request_context.messages` are the ones the history holds, so a change in place reaches the history too.
2. A [`FunctionModel`][pydantic_ai.models.function.FunctionModel] that records the tool results each request sends, standing in for a real model.

Pick this over `ProcessHistory` when `all_messages()` and `new_messages()`, and anything you store from them, must keep the originals. Because the history keeps the originals, the processor runs over the full original history before every request, not over its own earlier output as it does in `ProcessHistory`, so an expensive processor, such as one that summarizes with a model, pays that cost on every request. A processor that changes content an earlier request already sent [moves the cached prefix](custom.md#steering-messages-and-reminders) either way: this example moves it each time a new result arrives, since that turns the result before it into a placeholder, and `ProcessHistory` with the same processor sends the same messages. A processor whose output varies from call to call, as a model's summary can, also moves it on every request when applied this way, since it runs again over the originals; under `ProcessHistory` it gets its own earlier output back and can leave it as it is.
