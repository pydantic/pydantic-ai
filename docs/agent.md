---
description: "Create and run Pydantic AI agents: run, run_sync, streaming and step-by-step iteration, plus instructions, model settings, usage limits and cancellation."
---

## Introduction

Agents are Pydantic AI's primary interface for interacting with LLMs.

In some use cases a single Agent will control an entire application or component,
but multiple agents can also interact to embody more complex workflows.

The [`Agent`][pydantic_ai.Agent] class has full API documentation, but conceptually you can think of an agent as a container for:

| **Component**                                             | **Description**                                                                                           |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| [Instructions](#instructions)                             | A set of instructions for the LLM written by the developer.                                               |
| [Function tool(s)](tools.md) and [toolsets](toolsets.md)  | Functions that the LLM may call to get information while generating a response.                           |
| [Structured output type](output.md)                       | The structured datatype the LLM must return at the end of a run, if specified.                            |
| [Dependency type constraint](dependencies.md)             | Dynamic instruction functions, tools, and output functions may all use dependencies when they're run.          |
| [LLM model](api/models/base.md)                           | Optional default LLM model associated with the agent. Can also be specified when running the agent. Choose it with the [Pydantic AI Model Registry](https://pydantic.dev/models/), not from your coding agent's memory: see [Choosing a model](models/overview.md#choosing-a-model). |
| [Model Settings](#additional-configuration)               | Optional default model settings to help fine tune requests. Can also be specified when running the agent. |
| [Capabilities](capabilities/overview.md)                           | Reusable bundles of tools, hooks, instructions, and model settings that extend agent behavior.            |

While each of these can be configured individually, [capabilities](capabilities/overview.md) let you bundle related behavior into reusable units that are easier to compose, share, and [load from configuration files](agent-spec.md).

In typing terms, agents are generic in their dependency and output types, e.g., an agent which required dependencies of type `#!python Foobar` and produced outputs of type `#!python list[str]` would have type `Agent[Foobar, list[str]]`. In practice, you shouldn't need to care about this, it should just mean your IDE can tell you when you have the right type, and if you choose to use [static type checking](#static-type-checking) it should work well with Pydantic AI.

Here's a toy example of an agent that simulates a roulette wheel:

```python {title="roulette_wheel.py"}
from pydantic_ai import Agent, RunContext

roulette_agent = Agent(  # (1)!
    '{{ openai:medium }}',
    deps_type=int,
    output_type=bool,
    instructions=(
        'Use the `roulette_wheel` function to see if the '
        'customer has won based on the number they provide.'
    ),
)


@roulette_agent.tool
async def roulette_wheel(ctx: RunContext[int], square: int) -> str:  # (2)!
    """check if the square is a winner"""
    return 'winner' if square == ctx.deps else 'loser'


# Run the agent
success_number = 18  # (3)!
result = roulette_agent.run_sync('Put my money on square eighteen', deps=success_number)
print(result.output)  # (4)!
#> True

result = roulette_agent.run_sync('I bet five is the winner', deps=success_number)
print(result.output)
#> False
```

1. Create an agent, which expects an integer dependency and produces a boolean output. This agent will have type `#!python Agent[int, bool]`.
2. Define a tool that checks if the square is a winner. Here [`RunContext`][pydantic_ai.tools.RunContext] is parameterized with the dependency type `int`; if you got the dependency type wrong you'd get a typing error.
3. In reality, you might want to use a random number here e.g. `random.randint(0, 36)`.
4. `result.output` will be a boolean indicating if the square is a winner. Pydantic performs the output validation, and it'll be typed as a `bool` since its type is derived from the `output_type` generic parameter of the agent.

!!! tip "Agents are designed for reuse, like FastAPI Apps"
    You can instantiate one agent and use it globally throughout your application, as you would a small [FastAPI][fastapi.FastAPI] app or an [APIRouter][fastapi.APIRouter], or dynamically create as many agents as you want. Both are valid and supported ways to use agents.

!!! tip "Add prompt caching to your agents"
    Pass `capabilities=[Caching()]` (the [`Caching`][pydantic_ai.capabilities.Caching] capability) to your agents. Several providers, including Anthropic, cache nothing unless the request asks them to, so without it every request pays full price for the instructions, tools and conversation. See [Caching](capabilities/caching.md) for what it costs and when to cache only the stable prefix instead.

## Running Agents

There are five ways to run an agent:

1. [`agent.run()`][pydantic_ai.agent.AbstractAgent.run] — an async function which returns a [`RunResult`][pydantic_ai.agent.AgentRunResult] containing a completed response.
2. [`agent.run_sync()`][pydantic_ai.agent.AbstractAgent.run_sync] — a plain, synchronous function which returns a [`RunResult`][pydantic_ai.agent.AgentRunResult] containing a completed response (internally, this just calls `loop.run_until_complete(self.run())`).
3. [`agent.run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] — an async context manager which returns a [`StreamedRunResult`][pydantic_ai.result.StreamedRunResult], which contains methods to stream text and structured output as an async iterable. [`agent.run_stream_sync()`][pydantic_ai.agent.AbstractAgent.run_stream_sync] is a synchronous variation that returns a [`StreamedRunResultSync`][pydantic_ai.result.StreamedRunResultSync] with synchronous versions of the same methods.
4. [`agent.run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] — an async context manager which yields an async iterator over [`AgentStreamEvent`s][pydantic_ai.messages.AgentStreamEvent] ending with an [`AgentRunResultEvent`][pydantic_ai.run.AgentRunResultEvent] containing the final run result.
5. [`agent.iter()`][pydantic_ai.agent.Agent.iter] — a context manager which returns an [`AgentRun`][pydantic_ai.agent.AgentRun], an async iterable over the nodes of the agent's underlying [`Graph`][pydantic_graph.graph_builder.Graph].

Here's a simple example demonstrating the first four:

```python {title="run_agent.py"}
from pydantic_ai import Agent, AgentRunResultEvent, AgentStreamEvent

agent = Agent('{{ openai:medium }}')

result_sync = agent.run_sync('What is the capital of Italy?')
print(result_sync.output)
#> The capital of Italy is Rome.


async def main():
    result = await agent.run('What is the capital of France?')
    print(result.output)
    #> The capital of France is Paris.

    async with agent.run_stream('What is the capital of the UK?') as response:
        async for text in response.stream_text():
            print(text)
            #> The capital of
            #> The capital of the UK is
            #> The capital of the UK is London.

    collected: list[AgentStreamEvent | AgentRunResultEvent] = []
    async with agent.run_stream_events('What is the capital of Mexico?') as events:
        async for event in events:
            collected.append(event)
    print(collected)
    """
    [
        ModelResponseStartEvent(model_name='{{ openai:medium.name }}', provider_name=None),
        PartStartEvent(index=0, part=TextPart(content='The capital of ')),
        FinalResultEvent(tool_name=None, tool_call_id=None),
        PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='Mexico is Mexico ')),
        PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='City.')),
        PartEndEvent(
            index=0, part=TextPart(content='The capital of Mexico is Mexico City.')
        ),
        ModelResponseEndEvent(
            status='complete',
            response=ModelResponse(
                parts=[TextPart(content='The capital of Mexico is Mexico City.')],
                usage=RequestUsage(
                    cost=Decimal('0.00018'), input_tokens=50, output_tokens=8
                ),
                model_name='{{ openai:medium.name }}',
                model_id='{{ openai:medium }}',
                timestamp=datetime.datetime(...),
                run_id='...',
                conversation_id='...',
            ),
        ),
        AgentRunResultEvent(
            result=AgentRunResult(output='The capital of Mexico is Mexico City.')
        ),
    ]
    """
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

You can also pass messages from previous runs to continue a conversation or provide context, as described in [Messages and Chat History](message-history.md).

### Streaming Events and Final Output

As shown in the example above, [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] makes it easy to stream the agent's final output as it comes in.
It also takes an optional `event_stream_handler` argument that you can use to gain insight into what is happening during the run before the final output is produced.
During a realtime session, the same handler stream can also contain realtime-only [`RealtimeSessionEvent`][pydantic_ai.messages.RealtimeSessionEvent] members.

The example below shows how to stream events and text output. You can also [stream structured output](output.md#streaming-structured-output).

!!! note
    The `run_stream()` and `run_stream_sync()` methods will consider the first output that matches the [output type](output.md#structured-output) (which could be text, an [output tool](output.md#tool-output) call, or a [deferred](deferred-tools.md) tool call) to be the final output of the agent run, even when the model generates (additional) tool calls after this "final" output.

	These "dangling" tool calls will not be executed unless the agent's [`end_strategy`][pydantic_ai.agent.Agent.end_strategy] is set to `'graceful'` or `'exhaustive'`, and even then their results will not be sent back to the model as the agent run will already be considered completed. In short, if the model returns both tool calls and text, and the agent's output type is `str`, **the tool calls will not run** in streaming mode with the default setting.

    If you want to always keep running the agent when it performs tool calls, and stream all events from the model's streaming response and the agent's execution of tools,
    use [`agent.run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] or [`agent.iter()`][pydantic_ai.agent.AbstractAgent.iter] instead, as described in the following sections.

```python {title="run_stream_event_stream_handler.py"}
import asyncio
from collections.abc import AsyncIterable
from datetime import date

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    RunContext,
    TextPartDelta,
    ThinkingPartDelta,
    ToolCallPartDelta,
)

weather_agent = Agent(
    '{{ openai:medium }}',
    instructions='Providing a weather forecast at the locations the user provides.',
)


@weather_agent.tool
async def weather_forecast(
    ctx: RunContext,
    location: str,
    forecast_date: date,
) -> str:
    return f'The forecast in {location} on {forecast_date} is 24°C and sunny.'


output_messages: list[str] = []

async def handle_event(event: AgentStreamEvent):
    if isinstance(event, PartStartEvent):
        output_messages.append(f'[Request] Starting part {event.index}: {event.part!r}')
    elif isinstance(event, PartDeltaEvent):
        if isinstance(event.delta, TextPartDelta):
            output_messages.append(f'[Request] Part {event.index} text delta: {event.delta.content_delta!r}')
        elif isinstance(event.delta, ThinkingPartDelta):
            output_messages.append(f'[Request] Part {event.index} thinking delta: {event.delta.content_delta!r}')
        elif isinstance(event.delta, ToolCallPartDelta):
            output_messages.append(f'[Request] Part {event.index} args delta: {event.delta.args_delta}')
    elif isinstance(event, FunctionToolCallEvent):
        output_messages.append(
            f'[Tools] The LLM calls tool={event.part.tool_name!r} with args={event.part.args} (tool_call_id={event.part.tool_call_id!r})'
        )
    elif isinstance(event, FunctionToolResultEvent):
        output_messages.append(f'[Tools] Tool call {event.tool_call_id!r} returned => {event.part.content}')
    elif isinstance(event, FinalResultEvent):
        output_messages.append(f'[Result] The model starting producing a final result (tool_name={event.tool_name})')


async def event_stream_handler(
    ctx: RunContext,
    event_stream: AsyncIterable[AgentStreamEvent],
):
    async for event in event_stream:
        await handle_event(event)

async def main():
    user_prompt = 'What will the weather be like in Paris on Tuesday?'

    async with weather_agent.run_stream(user_prompt, event_stream_handler=event_stream_handler) as run:
        async for output in run.stream_text():
            output_messages.append(f'[Output] {output}')


if __name__ == '__main__':
    asyncio.run(main())

    print(output_messages)
    """
    [
        "[Request] Starting part 0: ToolCallPart(tool_name='weather_forecast', tool_call_id='0001')",
        '[Request] Part 0 args delta: {"location":"Pa',
        '[Request] Part 0 args delta: ris","forecast_',
        '[Request] Part 0 args delta: date":"2030-01-',
        '[Request] Part 0 args delta: 01"}',
        '[Tools] The LLM calls tool=\'weather_forecast\' with args={"location":"Paris","forecast_date":"2030-01-01"} (tool_call_id=\'0001\')',
        "[Tools] Tool call '0001' returned => The forecast in Paris on 2030-01-01 is 24°C and sunny.",
        "[Request] Starting part 0: TextPart(content='It will be ')",
        '[Result] The model starting producing a final result (tool_name=None)',
        '[Output] It will be ',
        '[Output] It will be warm and sunny ',
        '[Output] It will be warm and sunny in Paris on ',
        '[Output] It will be warm and sunny in Paris on Tuesday.',
    ]
    """
```

_(This example is complete, it can be run "as is")_

### Streaming All Events

Like `agent.run_stream()`, [`agent.run()`][pydantic_ai.agent.AbstractAgent.run_stream] takes an optional `event_stream_handler`
argument that lets you stream all events from the model's streaming response and the agent's execution of tools.
Unlike `run_stream()`, it always runs the agent graph to completion even if text was received ahead of tool calls that looked like it could've been the final result.
During a realtime session, an event stream handler can also receive realtime-only [`RealtimeSessionEvent`][pydantic_ai.messages.RealtimeSessionEvent] members.

For convenience, a [`agent.run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] method is also available as a wrapper around `run(event_stream_handler=...)`. It is an async context manager that yields an async iterator over [`AgentStreamEvent`s][pydantic_ai.messages.AgentStreamEvent] ending with an [`AgentRunResultEvent`][pydantic_ai.run.AgentRunResultEvent] carrying the final run result.

!!! note
    As they return raw events as they come in, the `run_stream_events()` and `run(event_stream_handler=...)` methods require you to piece together the streamed text and structured output yourself from the `PartStartEvent` and subsequent `PartDeltaEvent`s.

    To get the best of both worlds, at the expense of some additional complexity, you can use [`agent.iter()`][pydantic_ai.agent.AbstractAgent.iter] as described in the next section, which lets you [iterate over the agent graph](#iterating-over-an-agents-graph) and [stream both events and output](#streaming-all-events-and-output) at every step. See [Making structured responses appear faster](output.md#making-structured-responses-appear-faster) for a focused example using validated structured output.

```python {title="run_events.py" requires="run_stream_event_stream_handler.py"}
import asyncio

from pydantic_ai import AgentRunResultEvent

from run_stream_event_stream_handler import handle_event, output_messages, weather_agent


async def main():
    user_prompt = 'What will the weather be like in Paris on Tuesday?'

    async with weather_agent.run_stream_events(user_prompt) as events:
        async for event in events:
            if isinstance(event, AgentRunResultEvent):
                output_messages.append(f'[Final Output] {event.result.output}')
            else:
                await handle_event(event)

if __name__ == '__main__':
    asyncio.run(main())

    print(output_messages)
    """
    [
        "[Request] Starting part 0: ToolCallPart(tool_name='weather_forecast', tool_call_id='0001')",
        '[Request] Part 0 args delta: {"location":"Pa',
        '[Request] Part 0 args delta: ris","forecast_',
        '[Request] Part 0 args delta: date":"2030-01-',
        '[Request] Part 0 args delta: 01"}',
        '[Tools] The LLM calls tool=\'weather_forecast\' with args={"location":"Paris","forecast_date":"2030-01-01"} (tool_call_id=\'0001\')',
        "[Tools] Tool call '0001' returned => The forecast in Paris on 2030-01-01 is 24°C and sunny.",
        "[Request] Starting part 0: TextPart(content='It will be ')",
        '[Result] The model starting producing a final result (tool_name=None)',
        "[Request] Part 0 text delta: 'warm and sunny '",
        "[Request] Part 0 text delta: 'in Paris on '",
        "[Request] Part 0 text delta: 'Tuesday.'",
        '[Final Output] It will be warm and sunny in Paris on Tuesday.',
    ]
    """
```

_(This example is complete, it can be run "as is")_

#### Telling rejected responses apart {#rejected-responses}

A streamed response can turn out not to be the answer after you've received its events: an [output validator](output.md#output-validator-functions) rejects its text or an `after_model_request` [hook](hooks.md) rejects it by raising [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], the response has no usable output, a hook makes [another attempt](capabilities/custom.md#model-request-attempts) instead, like [`ModelFallback`](capabilities/model-fallback.md#streaming) moving on to its next model, or a capability replaces it mid-stream, like a parallel [input guardrail](harness/guardrails.md) that blocks the prompt. The response that takes its place then streams as usual, so a [`ModelResponseRejectedEvent`][pydantic_ai.messages.ModelResponseRejectedEvent] comes between the two, right after the rejected response's own events. Use it to set the rejected output apart, for example by striking it through or replacing it in your UI.

The event carries the rejected `response` as far as it was streamed, the `run_step` and `attempt` that produced it, which are those of the [`origin`](#replaced-responses) its own events carry, and the `reason`: the [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart] the model is asked again with (the retry's message and cause; when a capability below `'operator'` authority raised the retry from a [model request hook](capabilities/custom.md#model-request-hooks) or an [output hook](capabilities/custom.md#output-hooks), the next request sends it [within that capability's ceiling](capabilities/custom.md#where-the-content-came-from) as the capability's own text), or a [`ModelRequestAttempt`][pydantic_ai.messages.ModelRequestAttempt] when another attempt or a capability answered instead. Another attempt's events follow in the same request step's stream, and the attempt also shows in the answering response's [`failed_attempts`][pydantic_ai.messages.ModelResponse.failed_attempts]. It's also sent when the rejection uses up the [output retry budget](#how-output-retries-are-enforced), before the run fails with [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior], or leaves no model to fall back to, before the [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup]. When a `wrap_model_request` hook rejected the response after its handler returned, the step's stream has closed by then, so the event is reported to `@on_event` listeners and the run's event stream. If you stream nodes yourself with [`iter()`][pydantic_ai.agent.AbstractAgent.iter], you don't get it. Runs whose responses are all accepted see no such event. A retry that answers a tool call, including an [output tool](output.md#tool-output) whose output a validator rejected, isn't reported this way: its tool result event already carries the retry.

```python {title="rejected_response_events.py"}
import asyncio
from collections.abc import AsyncIterator

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    ModelResponseRejectedEvent,
    ModelRetry,
    PartEndEvent,
    RunContext,
    TextPart,
)
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel


async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    # Announces a lookup at first, and answers once it's asked again.
    yield 'The store opens at 9 am.' if len(messages) > 1 else "I'll look that up."


agent = Agent(FunctionModel(stream_function=stream_function))


@agent.output_validator
def reject_announcements(ctx: RunContext, output: str) -> str:
    if output.startswith("I'll look"):
        raise ModelRetry('Answer the question instead of announcing a lookup.')
    return output


seen: list[str] = []


async def main():
    async with agent.run_stream_events('When does the store open?') as events:
        async for event in events:
            if isinstance(event, PartEndEvent) and isinstance(event.part, TextPart):
                seen.append(f'Text: {event.part.content}')
            elif isinstance(event, ModelResponseRejectedEvent):
                seen.append(f'Rejected: {event.response.text}')
            elif isinstance(event, AgentRunResultEvent):
                seen.append(f'Output: {event.result.output}')


if __name__ == '__main__':
    asyncio.run(main())

    print(seen)
    """
    [
        "Text: I'll look that up.",
        "Rejected: I'll look that up.",
        'Text: The store opens at 9 am.',
        'Output: The store opens at 9 am.',
    ]
    """
```

_(This example is complete, it can be run "as is")_

The event reaches every consumer of the run's events: an `event_stream_handler`, `run_stream_events()`, [`agent.iter()`](#iterating-over-an-agents-graph) streaming, and the [Vercel AI](ui/vercel-ai.md#rejected-responses) and [AG-UI](ui/ag-ui.md#rejected-responses) adapters. When an `after_model_request` hook rejects a response, the request step's stream reports it before it ends, so a consumer that reads the stream to the end sees the rejection in the same stream as the response. One that stops reading early gets a `ModelRetry` rejection at the start of the next request's stream, as does a consumer of a response that a `wrap_model_request` hook rejects after its handler returned. One that stops reading after a rejection for another attempt still has the step's remaining attempts read to the end, so the accepted attempt's response is the step's answer, as it would be for a request that isn't streamed. [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] doesn't take another attempt after a rejected streamed response: it hands out its result at the first attempt's final result, so [`ModelFallback`](capabilities/model-fallback.md#streaming) accepts a response its handlers reject there, with a `UserWarning`, and a hook that raises `RetryModelRequest` gets a [`UserError`][pydantic_ai.exceptions.UserError]. [`stream_text()`][pydantic_ai.result.StreamedRunResult.stream_text] and the other `run_stream()` accessors carry text only, not this event.

#### Replaced responses {#replaced-responses}

One request step can stream more than one response. A capability like [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] or [`RetryOnModelErrors`][pydantic_ai.capabilities.RetryOnModelErrors] attempts the model again when the first attempt fails before streaming anything, and `ModelFallback` also streams another attempt after a whole response its handlers rejected, so a consumer that drops superseded origins, as described below, drops the rejected attempt's events. A `wrap_model_request` hook can stop the model's stream and stream a response of its own instead, and under [durable execution](durable_execution/overview.md) the engine can run a model request again after it already streamed part of a response.

Each model-stream event ([`PartStartEvent`][pydantic_ai.messages.PartStartEvent], [`PartDeltaEvent`][pydantic_ai.messages.PartDeltaEvent], [`PartEndEvent`][pydantic_ai.messages.PartEndEvent] and [`FinalResultEvent`][pydantic_ai.messages.FinalResultEvent]) carries the [`ModelResponseOrigin`][pydantic_ai.messages.ModelResponseOrigin] it came from as `origin`: the run and request step, the attempt at that step, and the engine's execution of that attempt. Its [`response_id`][pydantic_ai.messages.ModelResponseOrigin.response_id] is the same for every execution of one attempt. A consumer that renders the stream keeps the latest origin it has seen for each request step and drops the events of any origin a later one [`supersedes`][pydantic_ai.messages.ModelResponseOrigin.supersedes]:

```python {title="replaced_responses.py"}
from pydantic_ai import ModelResponseOrigin

latest: dict[tuple[str, int], ModelResponseOrigin] = {}


def is_current(origin: ModelResponseOrigin) -> bool:
    key = (origin.run_id, origin.run_step)
    if (previous := latest.get(key)) is not None and previous.supersedes(origin):
        return False  # a later attempt or execution replaced this response
    latest[key] = origin
    return True
```

Check every event, not only the first of each origin: a superseded execution's events can still arrive after its successor's. `origin` is left out of event equality and `repr()`, so read it from the event.

#### Response start and end {#response-boundaries}

Each streamed model response is opened by a [`ModelResponseStartEvent`][pydantic_ai.messages.ModelResponseStartEvent], which says which model and provider produce it, and closed by a [`ModelResponseEndEvent`][pydantic_ai.messages.ModelResponseEndEvent] with the same `origin`, which carries the response as streamed. A consumer can render or store each response when its end arrives, without assembling it from part events, and tell a response that completed from one that didn't by the end's [`status`][pydantic_ai.messages.ModelResponseEndEvent.status]:

- `'complete'`: the model stream finished. The agent can still reject the response afterwards, as when an output validator raises [`ModelRetry`][pydantic_ai.exceptions.ModelRetry]. If the stream ended before the provider's terminal event, which Anthropic, Google and OpenAI Responses models detect, the response's [`state`][pydantic_ai.messages.ModelResponse.state] is `'incomplete'`.
- `'failed'`: an error, the end's `error`, cut the stream short, like the model's stream failing or an exceeded usage limit. The run fails with that error, unless a capability recovers from it.
- `'interrupted'`: the stream was stopped before the model finished. [`AgentStream.cancel()`][pydantic_ai.result.AgentStream.cancel] stopped it, or a `wrap_model_request` hook stopped it to stream a response of its own.
- `'superseded'`: under durable execution, the engine ran the same attempt again, and the new execution closes the previous one's response before streaming it again. The end has no `response`.

A response that replaces an earlier attempt at the same request step, like the one a fallback moved on to or a hook streamed instead, has that attempt's `response_id` as its start's [`replaces`][pydantic_ai.messages.ModelResponseStartEvent.replaces].

An error raised partway through a response, by the model or around its stream like an exceeded [usage limit](#usage-limits), first ends it as `'failed'`. A start can still lack an end when the stream is torn down where no event can be sent anymore:

- the consumer stops reading the stream, or the run is [cancelled](#cancelling-a-run) in process;
- the run's [`timeout=`](timeouts.md#bounding-a-whole-run) expires;
- a capability raises from its [`wrap_run_event_stream`][pydantic_ai.capabilities.AbstractCapability.wrap_run_event_stream] hook;
- under [durable execution](durable_execution/overview.md), the engine cancels the model request: a cancelled Temporal run, a [`request_timeout`](timeouts.md#model-request-deadlines) that Temporal enforces with a workflow timer cancelling the activity, or a cancelled DBOS workflow or Prefect flow. If a fallback then recovers, the next response's start has `replaces`, though the cancelled one never got an end.

So treat a start with no end as cut short once the run finishes, or once a later start `replaces` it. Under durable execution, an attempt that failed before its first event still gets a `'superseded'` end from the next execution, with no start before it, and an earlier execution that ends after its successor closed it sends a second end for the same origin, so apply the first end of each origin:

```python {title="response_boundaries.py"}
from pydantic_ai import ModelResponseEndEvent, ModelResponseOrigin

ended: dict[ModelResponseOrigin, ModelResponseEndEvent] = {}


def on_end(event: ModelResponseEndEvent) -> None:
    ended.setdefault(event.origin, event)  # a later end of the same origin closes a response already closed
```

Only an agent run's model stream emits these events, and only for a response that streams at least one part event: [`Model.request_stream()`][pydantic_ai.models.Model.request_stream] used directly doesn't, and neither do the deprecated `TemporalAgent`, `DBOSAgent` and `PrefectAgent` wrappers, whose event stream handler never receives them. Under Temporal, a [Workflow Streams topic](harness/temporal.md#choosing-what-to-publish) publishes them by default, and its `events` filter can leave them off for subscribers on a release before 2.77. The [Hatchet durable stream](durable_execution/hatchet.md) doesn't publish them.

### Custom Events

Alongside the framework's own events, a tool or code driving [`agent.iter()`](#iterating-over-an-agents-graph) can emit its own [`CustomEvent`][pydantic_ai.messages.CustomEvent]s into the same stream. This is useful for surfacing progress updates, intermediate results, or status information from long-running work to whoever is consuming the stream, without adding anything to the model's context.

#### Which event type do I use? {#which-event-type}

Pydantic AI has two families of user-defined events. They ride the same stream and are defined the same way, but which one you define is decided by **who owns the code doing the emitting**, and that split is enforced at runtime: emitting the wrong family raises a [`UserError`][pydantic_ai.exceptions.UserError].

| | [`CustomEvent`][pydantic_ai.messages.CustomEvent] | [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent] |
|---|---|---|
| **Use it when** | your application wants to tell its own stream consumer or frontend something | your [capability](capabilities/overview.md) wants to tell other capabilities and the host application something |
| **Emit from** | an application tool, an [output validator](output.md#output-validator-functions), a [hook](hooks.md), an `event_stream_handler`, or [`AgentRun.emit()`][pydantic_ai.run.AgentRun.emit] | a [capability](capabilities/custom.md) hook, a tool the capability contributes or its [wrapper toolset](capabilities/custom.md#toolset-wrapping) |
| **Naming** | flat and process-wide, like `progress` | namespaced, like `workspace.file_read` |
| **Reaches the frontend** | yes, via the [AG-UI](ui/ag-ui.md) and [Vercel AI](ui/vercel-ai.md) adapters | no, it is an internal signal; re-publish it as a `CustomEvent` if the frontend needs it |
| **Can carry a decision** | no | yes, with `dispatch='immediate'` |

If you are writing a **capability**, define [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent]s, as described in [Capability events](capabilities/overview.md#capability-events): its events are part of its contract with the rest of the run, and the namespace is what keeps two capabilities from colliding on a name. If you are writing an **application**, define `CustomEvent`s. To surface a capability's event to your frontend, listen for it with [`@agent.on_event`](hooks.md#listening-without-a-hooks-capability) and emit your own `CustomEvent` carrying the public payload.

#### Defining and emitting an event

Define an event as a dataclass subclass of `CustomEvent` — its fields are the payload, and consumers can use an `isinstance` check against the class. Await [`ctx.emit()`][pydantic_ai.tools.RunContext.emit] with an event instance from any of your application's async code that receives a [`RunContext`][pydantic_ai.tools.RunContext]; code driving `agent.iter()` uses [`AgentRun.emit()`][pydantic_ai.run.AgentRun.emit] instead. Sync tools cannot emit events; write async tools when they need to emit events. When emitted from within a tool call, the event's [`tool_call_id`][pydantic_ai.messages.CustomEvent.tool_call_id] and [`tool_name`][pydantic_ai.messages.CustomEvent.tool_name] are stamped automatically so consumers can attribute it to the originating call. The event reaches the `event_stream_handler`, `run_stream_events()`, `agent.iter()` streaming, and the [AG-UI](ui/ag-ui.md) and [Vercel AI](ui/vercel-ai.md) UI adapters.

```python {title="custom_events.py"}
from collections.abc import AsyncIterator
from dataclasses import dataclass

from pydantic_ai import Agent, CustomEvent, RunContext
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)


@dataclass(kw_only=True)
class SyncProgressEvent(CustomEvent):
    done: int
    total: int


async def model_function(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[DeltaToolCalls | str]:
    if any(
        isinstance(part, ToolReturnPart)
        for message in messages
        for part in message.parts
    ):
        yield 'All 3 files synchronized.'
    else:
        yield {
            0: DeltaToolCall(
                name='sync_files', json_args='{"count": 3}', tool_call_id='sync'
            )
        }


agent = Agent(FunctionModel(stream_function=model_function))
progress: list[str] = []


@agent.on_event(SyncProgressEvent)
async def record_progress(ctx: RunContext, event: SyncProgressEvent) -> None:
    progress.append(
        f'{event.done}/{event.total} from {event.tool_name} ({event.tool_call_id})'
    )


@agent.tool
async def sync_files(ctx: RunContext, count: int) -> str:
    for i in range(1, count + 1):
        # Do some long-running work, emitting a progress event after each step.
        await ctx.emit(SyncProgressEvent(done=i, total=count))
    return f'Synchronized {count} files.'


async def main():
    await agent.run('Synchronize my files')
    print(progress)
    """
    [
        '1/3 from sync_files (sync)',
        '2/3 from sync_files (sync)',
        '3/3 from sync_files (sync)',
    ]
    """
```

_(This example is complete, it can be run "as is" — you'll need to add `asyncio.run(main())` to run `main`)_

Any consumer of the run's events sees them: an [`@agent.on_event`](hooks.md#listening-without-a-hooks-capability) listener as above, an [event hook](hooks.md#event-stream-hooks), an `event_stream_handler=`, [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events], `agent.iter()` streaming, and the [AG-UI](ui/ag-ui.md) and [Vercel AI](ui/vercel-ai.md) adapters. Payload fields can hold any object, but to flow through [durable execution](durable_execution/overview.md) and the UI adapters they need to be serializable by pydantic.

The payload cannot use the field names the envelope needs for itself: `data`, `tool_call_id`, `tool_name`, and `event_kind` are rejected when the class is defined, so pick another name (`payload`, `call_id`) for a field that would collide.

Emitting only works while the run is in progress and only from the family the emitting code owns, so each of these raises a [`UserError`][pydantic_ai.exceptions.UserError]: emitting a `CustomEvent` from a capability, emitting a [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent] from application code, and calling [`AgentRun.emit()`][pydantic_ai.run.AgentRun.emit] after the run has finished. Events emitted with `AgentRun.emit()` reach consumers that stream the run's nodes with `node.stream(run.ctx)`, as shown in [Streaming All Events and Output](#streaming-all-events-and-output); a bare `async for node in run` does not consume any event stream, so nothing surfaces.

An event is delivered to stream consumers as soon as it is emitted, so a progress event surfaces while the emitting tool is still running rather than at its return. Events emitted from tools running concurrently interleave in emission order (best-effort ordering).

Events that share fields can share a base. Give the base its own `@dataclass` decorator — an undecorated one contributes no fields, which is rejected rather than left to surface as a payload quietly missing them — and mark it `abstract=True` so it stays out of the event registry and can't be emitted itself:

```python {title="shared_event_base.py" noqa="F841"}
from dataclasses import dataclass

from pydantic_ai import CustomEvent


@dataclass(kw_only=True)
class AppEvent(CustomEvent, abstract=True):
    request_id: str


@dataclass(kw_only=True)
class ReindexProgressEvent(AppEvent):
    done: int
    total: int
```

[`CapabilityEvent`](capabilities/overview.md#capability-events) bases work the same way, and a base is the natural place to put the family's `namespace=`.

Custom event names are derived from the class name by removing `Event` and converting the rest to snake case, so `SyncProgressEvent` uses `sync_progress`. Override the name with a class argument, for example `class SyncProgressEvent(CustomEvent, name='sync_status')`. Names are registered when the class is defined and must be unique within the process; re-executing the same class definition (as when re-running a notebook cell) replaces the registration. An event created before the class was edited and defined again is saved with the fields it was created with. Loading a saved event after that gives an instance of the class as defined now, which fills in a field the edit added from its default.

The name is the event's wire identifier, not just a label: it's what a serialized event carries, so renaming the class renames the tag along with it. A rename is a compatibility break wherever events outlive the process that emitted them — [durable execution](durable_execution/overview.md) histories and caches, persisted event logs, a frontend matching on the name. Pass an explicit `name=` to pin the tag when you want the class free to be renamed.

Spell the name out as well when the tag has to match something you don't control. It's the identifier the UI adapters put on the wire, as the AG-UI event's `name` and the Vercel AI chunk's `data-{name}` type, and derivation only ever produces snake case: a frontend that already expects `data-indexProgress` or a dotted `ui.progress` needs `name='indexProgress'` or `name='ui.progress'` rather than a class renamed to suit it.

Events round-trip through [`AgentStreamEvent`][pydantic_ai.messages.AgentStreamEvent] serialization as their original class. If an event is deserialized before its class is registered, it becomes an [`UnknownCustomEvent`][pydantic_ai.messages.UnknownCustomEvent], with its payload preserved in `data`, and a `UserWarning` is emitted. Import the module that defines your event before creating the adapter that deserializes it; each pydantic `TypeAdapter` captures the event classes registered when it is created. An event class whose schema can't be built, for example because an annotation names a type imported only under `TYPE_CHECKING`, degrades the same way with a `UserWarning` naming the class, and instances of it that are emitted are serialized with only their envelope fields such as the `name`, not their payload, so make the annotation resolvable at runtime if you see that warning. (A [capability part](capabilities/custom.md#capability-parts) class whose schema can't be built still fails any schema that includes message history, as saving it without its fields would lose them.) A registered event's payload schema follows the same compatibility expectations as [message](message-history.md) types: a payload that no longer validates against the local class fails loudly rather than degrading, so keep the serializing and deserializing sides on compatible versions of the module that defines the event.

Event names share one application-wide registry, and defining a second class with an already-registered name raises immediately. Custom events belong to the application, so a library that emits events into agent runs should define [capability events](capabilities/overview.md#capability-events) on a capability, which are namespaced. Only a library that reaches the run outside a capability -- a bare tool it hands the user to register -- can emit application-level events at all, and it should then register them under a dotted prefix (`name='mylib.progress'`) so they can't collide with the application's own event names.

UI adapters get the frontend payload by calling [`CustomEvent.to_payload()`][pydantic_ai.messages.CustomEvent.to_payload], which defaults to the event's own fields; override it when the UI should receive a different payload.

Custom events are forwarded to the frontend by default, as the application that emits them is also the one serving that frontend. An event that exists only for server-side consumers — metrics, an audit log, an `event_stream_handler` of your own — opts out with `ui=False`, and then reaches every in-process consumer while the [AG-UI](ui/ag-ui.md) and [Vercel AI](ui/vercel-ai.md) adapters skip it:

```python {title="internal_custom_event.py" noqa="F841"}
from dataclasses import dataclass

from pydantic_ai import CustomEvent


@dataclass(kw_only=True)
class IndexProgressEvent(CustomEvent, ui=False):
    done: int
    total: int
```

Subclasses inherit the setting, and because the check happens before the protocol-specific handler, adapters for other protocols honor it too. To send a *different* payload rather than nothing, override `to_payload()` instead — returning `None` from it sends an event with a null payload, which is how you send a name-only signal.

The flag lives on the class rather than on the wire, so an event deserialized where its defining module hasn't been imported arrives as an [`UnknownCustomEvent`][pydantic_ai.messages.UnknownCustomEvent] whose `ui` says nothing about what the application declared. Those aren't forwarded either, so an event crossing a process boundary can't leak a payload its class had opted out of. If events reach your frontend from another process — a [durable execution](durable_execution/overview.md) workflow, a queue, a websocket fan-out, as in [encoding events without a request](ui/overview.md#encoding-events-without-a-request) — import the modules that define them there, or none of your custom events will reach the frontend.

### Iterating Over an Agent's Graph

Under the hood, each `Agent` in Pydantic AI uses **pydantic-graph** to manage its execution flow. **pydantic-graph** is a generic, type-centric library for building and running finite state machines in Python. It doesn't actually depend on Pydantic AI — you can use it standalone for workflows that have nothing to do with GenAI — but Pydantic AI makes use of it to orchestrate the handling of model requests and model responses in an agent's run.

In many scenarios, you don't need to worry about pydantic-graph at all; calling `agent.run(...)` simply traverses the underlying graph from start to finish. However, if you need deeper insight or control — for example to inject your own logic at specific stages — Pydantic AI exposes the lower-level iteration process via [`Agent.iter`][pydantic_ai.agent.Agent.iter]. This method returns an [`AgentRun`][pydantic_ai.agent.AgentRun], which you can async-iterate over, or manually drive node-by-node via the [`next`][pydantic_ai.agent.AgentRun.next] method. Once the agent's graph returns an [`End`][pydantic_graph.basenode.End], you have the final result along with a detailed history of all steps.

#### `async for` iteration

Here's an example of using `async for` with `iter` to record each node the agent executes:

```python {title="agent_iter_async_for.py"}
from pydantic_ai import Agent

agent = Agent('{{ openai:medium }}')


async def main():
    nodes = []
    # Begin an AgentRun, which is an async-iterable over the nodes of the agent's graph
    async with agent.iter('What is the capital of France?') as agent_run:
        async for node in agent_run:
            # Each node represents a step in the agent's execution
            nodes.append(node)
    print(nodes)
    """
    [
        UserPromptNode(
            user_prompt='What is the capital of France?',
            instructions_functions=[],
            system_prompts=(),
            system_prompt_functions=[],
            system_prompt_dynamic_functions={},
        ),
        ModelRequestNode(
            request=ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is the capital of France?',
                        timestamp=datetime.datetime(...),
                    )
                ],
                timestamp=datetime.datetime(...),
                run_id='...',
                conversation_id='...',
            )
        ),
        CallToolsNode(
            model_response=ModelResponse(
                parts=[TextPart(content='The capital of France is Paris.')],
                usage=RequestUsage(
                    cost=Decimal('0.000182'), input_tokens=56, output_tokens=7
                ),
                model_name='{{ openai:medium.name }}',
                model_id='{{ openai:medium }}',
                timestamp=datetime.datetime(...),
                run_id='...',
                conversation_id='...',
            )
        ),
        End(data=FinalResult(output='The capital of France is Paris.')),
    ]
    """
    assert agent_run.result is not None
    print(agent_run.result.output)
    #> The capital of France is Paris.
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

- The `AgentRun` is an async iterator that yields each node (`BaseNode` or `End`) in the flow.
- The run ends when an `End` node is returned.

#### Using `.next(...)` manually

You can also drive the iteration manually by passing the node you want to run next to the `AgentRun.next(...)` method. This allows you to inspect or modify the node before it executes or skip nodes based on your own logic, and to catch errors in `next()` more easily:

```python {title="agent_iter_next.py"}
from pydantic_ai import Agent
from pydantic_graph import End

agent = Agent('{{ openai:medium }}')


async def main():
    async with agent.iter('What is the capital of France?') as agent_run:
        node = agent_run.next_node  # (1)!

        all_nodes = [node]

        # Drive the iteration manually:
        while not isinstance(node, End):  # (2)!
            node = await agent_run.next(node)  # (3)!
            all_nodes.append(node)  # (4)!

        print(all_nodes)
        """
        [
            UserPromptNode(
                user_prompt='What is the capital of France?',
                instructions_functions=[],
                system_prompts=(),
                system_prompt_functions=[],
                system_prompt_dynamic_functions={},
            ),
            ModelRequestNode(
                request=ModelRequest(
                    parts=[
                        UserPromptPart(
                            content='What is the capital of France?',
                            timestamp=datetime.datetime(...),
                        )
                    ],
                    timestamp=datetime.datetime(...),
                    run_id='...',
                    conversation_id='...',
                )
            ),
            CallToolsNode(
                model_response=ModelResponse(
                    parts=[TextPart(content='The capital of France is Paris.')],
                    usage=RequestUsage(
                        cost=Decimal('0.000182'), input_tokens=56, output_tokens=7
                    ),
                    model_name='{{ openai:medium.name }}',
                    model_id='{{ openai:medium }}',
                    timestamp=datetime.datetime(...),
                    run_id='...',
                    conversation_id='...',
                )
            ),
            End(data=FinalResult(output='The capital of France is Paris.')),
        ]
        """
```

1. We start by grabbing the first node that will be run in the agent's graph.
2. The agent run is finished once an `End` node has been produced; instances of `End` cannot be passed to `next`.
3. When you call `await agent_run.next(node)`, it executes that node in the agent's graph, updates the run's history, and returns the _next_ node to run.
4. You could also inspect or mutate the new `node` here as needed.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

#### Accessing usage and final output

You can retrieve usage statistics (tokens, requests, etc.) at any time from the [`AgentRun`][pydantic_ai.agent.AgentRun] object via `agent_run.usage`. This property returns a [`RunUsage`][pydantic_ai.usage.RunUsage] object containing the usage data.

[`RunUsage.cost`][pydantic_ai.usage.RunUsage.cost] additionally holds a best-effort estimate of the run's total cost in USD, calculated from each request's usage with [genai-prices](https://github.com/pydantic/genai-prices). When the provider reports what a request cost, as [OpenRouter](models/openrouter.md#request-cost) and the [Pydantic AI Gateway](gateway.md#request-cost) do, that cost is used instead. Requests to models or providers that genai-prices doesn't have pricing data for don't contribute to the total. See [keeping model prices up to date](#keeping-model-prices-up-to-date) for how to price models released after your install.

Once the run finishes, `agent_run.result` becomes an [`AgentRunResult`][pydantic_ai.agent.AgentRunResult] object containing the final output (and related metadata).

#### Streaming All Events and Output

Here is an example of streaming an agent run in combination with `async for` iteration:

```python {title="streaming_iter.py" noqa="C901"}
import asyncio
from dataclasses import dataclass
from datetime import date

from pydantic_ai import (
    Agent,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    RunContext,
    TextPartDelta,
    ThinkingPartDelta,
    ToolCallPartDelta,
)


@dataclass
class WeatherService:
    async def get_forecast(self, location: str, forecast_date: date) -> str:
        # In real code: call weather API, DB queries, etc.
        return f'The forecast in {location} on {forecast_date} is 24°C and sunny.'

    async def get_historic_weather(self, location: str, forecast_date: date) -> str:
        # In real code: call a historical weather API or DB
        return f'The weather in {location} on {forecast_date} was 18°C and partly cloudy.'


weather_agent = Agent[WeatherService, str](
    '{{ openai:medium }}',
    deps_type=WeatherService,
    output_type=str,  # We'll produce a final answer as plain text
    instructions='Providing a weather forecast at the locations the user provides.',
)


@weather_agent.tool
async def weather_forecast(
    ctx: RunContext[WeatherService],
    location: str,
    forecast_date: date,
) -> str:
    if forecast_date >= date.today():
        return await ctx.deps.get_forecast(location, forecast_date)
    else:
        return await ctx.deps.get_historic_weather(location, forecast_date)


output_messages: list[str] = []


async def main():
    user_prompt = 'What will the weather be like in Paris on Tuesday?'

    # Begin a node-by-node, streaming iteration
    async with weather_agent.iter(user_prompt, deps=WeatherService()) as run:
        async for node in run:
            if Agent.is_user_prompt_node(node):
                # A user prompt node => The user has provided input
                output_messages.append(f'=== UserPromptNode: {node.user_prompt} ===')
            elif Agent.is_model_request_node(node):
                # A model request node => We can stream tokens from the model's request
                output_messages.append('=== ModelRequestNode: streaming partial request tokens ===')
                async with node.stream(run.ctx) as request_stream:
                    final_result_found = False
                    async for event in request_stream:
                        if isinstance(event, PartStartEvent):
                            output_messages.append(f'[Request] Starting part {event.index}: {event.part!r}')
                        elif isinstance(event, PartDeltaEvent):
                            if isinstance(event.delta, TextPartDelta):
                                output_messages.append(
                                    f'[Request] Part {event.index} text delta: {event.delta.content_delta!r}'
                                )
                            elif isinstance(event.delta, ThinkingPartDelta):
                                output_messages.append(
                                    f'[Request] Part {event.index} thinking delta: {event.delta.content_delta!r}'
                                )
                            elif isinstance(event.delta, ToolCallPartDelta):
                                output_messages.append(
                                    f'[Request] Part {event.index} args delta: {event.delta.args_delta}'
                                )
                        elif isinstance(event, FinalResultEvent):
                            output_messages.append(
                                f'[Result] The model started producing a final result (tool_name={event.tool_name})'
                            )
                            final_result_found = True
                            break

                    if final_result_found:
                        # Once the final result is found, we can call `AgentStream.stream_text()` to stream the text.
                        # A similar `AgentStream.stream_output()` method is available to stream structured output.
                        async for output in request_stream.stream_text():
                            output_messages.append(f'[Output] {output}')
            elif Agent.is_call_tools_node(node):
                # A handle-response node => The model returned some data, potentially calls a tool
                output_messages.append('=== CallToolsNode: streaming partial response & tool usage ===')
                async with node.stream(run.ctx) as handle_stream:
                    async for event in handle_stream:
                        if isinstance(event, FunctionToolCallEvent):
                            output_messages.append(
                                f'[Tools] The LLM calls tool={event.part.tool_name!r} with args={event.part.args} (tool_call_id={event.part.tool_call_id!r})'
                            )
                        elif isinstance(event, FunctionToolResultEvent):
                            output_messages.append(
                                f'[Tools] Tool call {event.tool_call_id!r} returned => {event.part.content}'
                            )
            elif Agent.is_end_node(node):
                # Once an End node is reached, the agent run is complete
                assert run.result is not None
                assert run.result.output == node.data.output
                output_messages.append(f'=== Final Agent Output: {run.result.output} ===')


if __name__ == '__main__':
    asyncio.run(main())

    print(output_messages)
    """
    [
        '=== UserPromptNode: What will the weather be like in Paris on Tuesday? ===',
        '=== ModelRequestNode: streaming partial request tokens ===',
        "[Request] Starting part 0: ToolCallPart(tool_name='weather_forecast', tool_call_id='0001')",
        '[Request] Part 0 args delta: {"location":"Pa',
        '[Request] Part 0 args delta: ris","forecast_',
        '[Request] Part 0 args delta: date":"2030-01-',
        '[Request] Part 0 args delta: 01"}',
        '=== CallToolsNode: streaming partial response & tool usage ===',
        '[Tools] The LLM calls tool=\'weather_forecast\' with args={"location":"Paris","forecast_date":"2030-01-01"} (tool_call_id=\'0001\')',
        "[Tools] Tool call '0001' returned => The forecast in Paris on 2030-01-01 is 24°C and sunny.",
        '=== ModelRequestNode: streaming partial request tokens ===',
        "[Request] Starting part 0: TextPart(content='It will be ')",
        '[Result] The model started producing a final result (tool_name=None)',
        '[Output] It will be ',
        '[Output] It will be warm and sunny ',
        '[Output] It will be warm and sunny in Paris on ',
        '[Output] It will be warm and sunny in Paris on Tuesday.',
        '=== CallToolsNode: streaming partial response & tool usage ===',
        '=== Final Agent Output: It will be warm and sunny in Paris on Tuesday. ===',
    ]
    """
```

_(This example is complete, it can be run "as is")_

### Cancelling a Run

A run in flight can be cancelled entirely -- e.g. when a user hits a "stop" button. Create a [`CancellationToken`][pydantic_ai.CancellationToken], pass it to the run, and call `cancel()` from the stop handler. Cancellation raises [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] with the completed message history and usage so you can persist and resume the conversation:

```python {title="run_cancel.py"}
import asyncio

from pydantic_ai import Agent, CancellationToken, RunCancelled

agent = Agent('test')
tool_started = asyncio.Event()


@agent.tool_plain
async def slow_lookup() -> str:
    tool_started.set()
    await asyncio.sleep(10)
    return 'result'


async def main():
    token = CancellationToken()
    run = asyncio.create_task(
        agent.run('Look something up', cancellation_token=token)
    )
    await tool_started.wait()
    token.cancel()  # (1)!

    try:
        await run
    except RunCancelled as exc:
        messages = exc.all_messages()
        print(f'Cancelled after {len(messages)} messages')
        #> Cancelled after 3 messages
        await agent.run(message_history=messages)  # (2)!
```

1. `cancel()` is idempotent and thread-safe. One token may govern multiple concurrent runs, cancelling all of them. A token is single-use: once cancelled it stays cancelled, and passing an already-cancelled token to a run prevents that run from starting (which also closes the "cancel raced ahead of the run" gap). So mint a fresh token per run or per stop gesture -- reusing one token across a session would cancel every run after the first before it starts.
2. [`RunCancelled.all_messages()`][pydantic_ai.exceptions.RunCancelled.all_messages] contains everything completed before cancellation, including completed tool results. Any dangling tool call is [repaired automatically](message-history.md#making-histories-provider-valid) when the history is resumed.

[UI adapter](ui/overview.md) users can persist this resumable history with the `on_cancel` callback.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

[`agent.run_sync()`][pydantic_ai.agent.AbstractAgent.run_sync] accepts the same token. Calling `token.cancel()` from another thread is the only way to interrupt a synchronous run while it is blocked.

!!! note "Which mechanism, and which exception"
    A [`CancellationToken`][pydantic_ai.CancellationToken] is the one to reach for by default -- it's the only surface that works from outside the run, from another thread, and against `run_sync()`, and one token can govern several runs at once. The others exist for where a token can't reach:

    | Where you are when you cancel | Use | Run ends with |
    | --- | --- | --- |
    | Outside the run (a "stop" button, another thread) | [`CancellationToken`][pydantic_ai.CancellationToken] | [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] |
    | Inside a tool, `event_stream_handler`, or capability hook | [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel] | [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] |
    | Consuming [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] | [`AgentRunEvents.cancel()`][pydantic_ai.agent.AgentRunEvents.cancel] on the yielded handle | [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] |
    | Driving the graph yourself via [`agent.iter()`][pydantic_ai.agent.Agent.iter] | [`AgentRun.cancel()`][pydantic_ai.run.AgentRun.cancel] | [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] |
    | Before the run starts, to bound how long it may take | `timeout=` on any run method -- see [Bounding a whole run](timeouts.md#bounding-a-whole-run) | [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], a subclass of `RunCancelled` |
    | The environment cancelled you (`asyncio.timeout()`, a [`TaskGroup`][asyncio.TaskGroup], shutdown) | *(you don't call anything)* | [`CancelledError`][asyncio.CancelledError] |

    The first five are **first-party**: Pydantic AI stops the run itself and raises `RunCancelled`, an ordinary catchable exception carrying the resumable history. The last is **external**: the `CancelledError` keeps propagating unchanged -- so `asyncio.timeout()` still raises `TimeoutError`, a `TaskGroup` still tears down, and Temporal still ends the workflow *Cancelled* -- with the same history *attached* for [`RunCancelled.from_cancellation()`][pydantic_ai.exceptions.RunCancelled.from_cancellation]. Pydantic AI can't turn an external `CancelledError` into `RunCancelled` without breaking those semantics; that's why cancellation has two kinds, covered next.

    Inside a [durable execution](durable_execution/overview.md) workflow or flow, a token is rejected, as it would cancel the run out of band and break replay. The exception is Temporal, where a token created in workflow code and fired from a workflow signal handler cancels the run deterministically; see [Temporal cancellation](harness/temporal.md#cancellation).

When the surrounding environment cancels the run -- for example through `asyncio.timeout()`, a [`TaskGroup`][asyncio.TaskGroup], or application shutdown -- the [`CancelledError`][asyncio.CancelledError] remains unchanged. [`RunCancelled.from_cancellation()`][pydantic_ai.exceptions.RunCancelled.from_cancellation] provides the attached run state:

```python {title="run_external_cancel.py"}
import asyncio

from pydantic_ai import Agent, RunCancelled

agent = Agent('test')
tool_started = asyncio.Event()


@agent.tool_plain
async def slow_lookup() -> str:
    tool_started.set()
    await asyncio.sleep(10)
    return 'result'


async def main():
    task = asyncio.create_task(agent.run('Look something up'))
    await tool_started.wait()
    task.cancel()  # (1)!

    try:
        await task
    except asyncio.CancelledError as exc:
        cancelled = RunCancelled.from_cancellation(exc)  # (2)!
        assert cancelled is not None
        messages = cancelled.all_messages()
        print(f'Cancelled after {len(messages)} messages')
        #> Cancelled after 3 messages
        await agent.run(message_history=messages)  # (3)!
```

1. This demonstrates cancellation imposed by the surrounding asyncio environment. For application stop gestures, prefer a `CancellationToken`.
2. External cancellation is never converted: `asyncio.timeout()`, [`TaskGroup`][asyncio.TaskGroup], and [Temporal](harness/temporal.md) cancellation semantics are preserved. The run state rides along on the original `CancelledError`.
3. [`RunCancelled.all_messages()`][pydantic_ai.exceptions.RunCancelled.all_messages] contains everything completed before cancellation, including completed tool results. Any dangling tool call is [repaired automatically](message-history.md#making-histories-provider-valid) when the history is resumed.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

Pressing Ctrl-C during [`agent.run_sync()`][pydantic_ai.agent.AbstractAgent.run_sync] or [`agent.run_stream_sync()`][pydantic_ai.agent.AbstractAgent.run_stream_sync] cancels the run too: catch the `KeyboardInterrupt` and pass it to `from_cancellation()` to recover the run state.

When consuming [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events], the yielded [`AgentRunEvents`][pydantic_ai.agent.AgentRunEvents] handle offers a first-party alternative that needs no task juggling: [`AgentRunEvents.cancel()`][pydantic_ai.agent.AgentRunEvents.cancel] is safe to call from another task (e.g. a UI's "stop" handler) and surfaces as `RunCancelled` on continued iteration:

```python {title="run_cancel_stream_events.py"}
from pydantic_ai import Agent, RunCancelled

agent = Agent('test')


async def main():
    async with agent.run_stream_events('Write a long essay about Python') as events:
        try:
            async for _event in events:
                events.cancel()  # (1)!
        except RunCancelled as exc:
            print(f'Cancelled after {len(exc.all_messages())} messages')
            #> Cancelled after 2 messages
```

1. Idempotent, a no-op once the run has finished, and callable before the first iteration to prevent the run from starting at all.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

Externally cancelling the consuming task works here too: the background run tears down, the propagating `CancelledError` carries the run state for `from_cancellation()`, and the handle's `all_messages()` and `usage` remain accessible afterwards.

To request cancellation from a tool, an `event_stream_handler`, or a capability hook, call [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel]. This requests first-party cancellation, so the run ends with [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] rather than an external `CancelledError`. `cancel()` itself returns normally, so a tool can still run cleanup after requesting it. The cancellation is delivered at the calling code's next `await`, and the tool's return value is discarded whether or not it awaits. A tool or hook that returns without awaiting still stops the model request or tool call it would have reached next in that task:

```python {title="run_cancel_from_tool.py"}
from pydantic_ai import Agent, RunCancelled, RunContext

agent = Agent('test')


@agent.tool
async def stop(ctx: RunContext) -> str:
    ctx.cancel()
    return 'discarded'  # cancel() returned; this value is never sent to the model


async def main():
    try:
        await agent.run('Stop now')
    except RunCancelled as exc:
        print(f'Cancelled after {len(exc.all_messages())} messages')
        #> Cancelled after 2 messages
```

!!! note "Cancellation is cooperative"
    Pydantic AI requests cancellation of in-flight work, discards results that arrive after cancellation, and closes the resources it owns. Async tools receive `CancelledError` at a suspension point. A synchronous (`def`) tool runs in a worker thread, which Python cannot safely terminate; depending on the run mode, cancellation may wait for the worker or let it finish in the background. Either way, its result is discarded, but any side effects are not rolled back. Cancelling provider-side model generation is best-effort and depends on the provider.

You may not control which way cancellation will arrive: a caller wraps `agent.run()` in a task for a stop gesture, while a tool -- perhaps from another library -- calls `ctx.cancel()` internally. Handle each on its own terms -- consume the first-party `RunCancelled`, but let an external `CancelledError` keep propagating so timeouts and task groups still tear down correctly, capturing its state first if you need it:

```python {title="run_cancel_either_way.py"}
import asyncio

from pydantic_ai import Agent, RunCancelled, RunContext

agent = Agent('test')


@agent.tool
async def imported_tool(ctx: RunContext) -> str:
    ctx.cancel()  # (1)!
    return 'discarded'


async def main():
    task = asyncio.create_task(agent.run('Go'))
    try:
        await task
    except RunCancelled as exc:  # (2)!
        print(f'Cancelled after {len(exc.all_messages())} messages')
        #> Cancelled after 2 messages
    except asyncio.CancelledError as exc:  # (3)!
        cancelled = RunCancelled.from_cancellation(exc)
        if cancelled is not None:
            ...  # persist cancelled.all_messages() before re-raising
        raise
```

1. Here the tool cancels first-party, so `await task` raises `RunCancelled`. Had a stop button called `task.cancel()` instead, `await task` would raise `CancelledError` and the second handler would run.
2. First-party cancellation is a `RunCancelled` you can consume: the run stopped because your own code asked it to, so returning normally is fine.
3. External cancellation stays `CancelledError`, and a stop button's `task.cancel()` is indistinguishable from a timeout or a [`TaskGroup`][asyncio.TaskGroup] tearing down -- so re-raise it (swallowing it would break those teardowns), reaching for [`from_cancellation()`][pydantic_ai.exceptions.RunCancelled.from_cancellation] only to capture the partial state first. It returns `None` when nothing is attached, e.g. an application shutdown unrelated to this run.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

!!! note "Why two exception types?"
    Cancellation can originate from two different places, and only one of them is Pydantic AI's to name:

    - **Your application** decides to stop the run, through one of the dedicated cancellation methods. Pydantic AI issued that cancellation itself, so it can consume it before asyncio interprets it and raise `RunCancelled` instead: the run ends with an ordinary, catchable application error.
    - **The asyncio environment** cancels the task the run happens to be on: `asyncio.Task.cancel()`, `asyncio.timeout()` expiring, a [`TaskGroup`][asyncio.TaskGroup] tearing down after a sibling failed, a server shutting down, workflow cancellation under [durable execution](durable_execution/overview.md). All of these deliver the very same `CancelledError` signal, so Pydantic AI cannot tell a stop button from a timeout -- and the exception's type is load-bearing for everything built on it: `asyncio.timeout()` only produces `TimeoutError`, a `TaskGroup` only treats the task as cleanly cancelled, and Temporal only ends the workflow as *Cancelled* if `CancelledError` itself keeps propagating. Raising `RunCancelled` in its place would silently break each of those. So the run state is *attached to* the propagating `CancelledError` for [`from_cancellation()`][pydantic_ai.exceptions.RunCancelled.from_cancellation], rather than replacing it.

Cancellation is terminal: capability hooks may observe it and clean up, but cannot recover the run to success even if user code absorbs the delivered cancellation. When first-party and external cancellation race, external cancellation normally wins.

!!! warning "Calling `Task.uncancel()` can interfere with cancellation attribution"
    If user code catches a first-party cancellation and calls `Task.uncancel()`, an external cancellation arriving before the next run step can be consumed as first-party cancellation and surface as `RunCancelled`. This existing limitation is tracked in [#7240](https://github.com/pydantic/pydantic-ai/issues/7240).

For fine-grained control over the agent graph, call [`AgentRun.cancel()`][pydantic_ai.run.AgentRun.cancel] on the handle returned by [`agent.iter()`][pydantic_ai.agent.Agent.iter]:

```python {title="run_cancel_iter.py"}
from pydantic_ai import Agent, RunCancelled

agent = Agent('test')


async def main():
    try:
        async with agent.iter('Write a long essay about Python') as agent_run:
            async for node in agent_run:
                if Agent.is_call_tools_node(node):
                    agent_run.cancel()  # (1)!
    except RunCancelled as exc:
        print(f'Cancelled after {len(exc.all_messages())} messages')  # (2)!
        #> Cancelled after 2 messages
```

1. `AgentRun.cancel()` is safe to call from another task and is a no-op once the run has finished.
2. Inside the `agent.iter()` block, cancellation surfaces as `asyncio.CancelledError`; after the context exits, first-party cancellation raises `RunCancelled` with a detached state snapshot.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

#### Message History After Cancellation

When a stream is cancelled mid-generation, the response is recorded with `state='interrupted'` in the message history. The history includes any partial content that was received before cancellation:

```python {title="stream_cancel_history.py"}
from pydantic_ai import Agent

agent = Agent('{{ openai:medium }}')


async def main():
    async with agent.run_stream('Tell me about Python') as result:
        async for text in result.stream_text(delta=True):
            break
        await result.cancel()

    messages = result.all_messages()  # (1)!
    print(messages[-1].state)  # (2)!
    #> interrupted
```

1. The message history includes the interrupted response with any partial content that was received before cancellation.
2. The interrupted response state lets your application decide whether to keep, inspect, or discard the partial response before reusing the history.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

!!! note "Reusing interrupted history"
    Interrupted history can be passed directly into another run. Before the next model request, Pydantic AI [repairs the transcript](message-history.md#making-histories-provider-valid): any tool call that never received a result — including one whose arguments were cut off mid-stream — is answered with a synthesized [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] telling the model it was interrupted.

!!! info "Usage tracking for cancelled streams"
    Token usage reported by `usage` after cancellation is partial and provider-dependent. Pydantic AI stops pulling from the stream immediately, so final usage events may never arrive; some provider SDKs may also continue generation server-side after the local stream is closed. Do not rely on cancelled-stream usage for cost-critical accounting.
    For OpenAI chat completions, [`openai_continuous_usage_stats`][pydantic_ai.models.openai.OpenAIChatModelSettings] can improve in-stream usage reporting by requesting cumulative usage data with each chunk, but cancelled-stream usage is still best-effort.

#### Cancellation and sub-agents

Cancellation is **run-scoped**: `cancel()` cancels the run its `RunContext` belongs to, and a `CancellationToken` cancels the runs it's attached to. This matters when you use [agent delegation](multi-agent-applications.md#agent-delegation) — a tool that runs another agent with `await sub_agent.run(...)`:

- **A sub-agent cancelling itself does not cancel the parent** — when it's `await`ed inside a tool body. If the sub-agent (or one of its tools) calls `ctx.cancel()`, that cancels the *sub-agent's* run. The delegate tool sees a [`RunCancelled`][pydantic_ai.exceptions.RunCancelled], which — if it isn't caught — surfaces to the parent as a *failed tool return* the parent's model can react to, not as a cancellation of the parent run. This isolation is specific to tool bodies: a sub-agent `await`ed from an `event_stream_handler`, an [output validator](output.md#output-validator-functions), or a [capability](capabilities/overview.md) hook runs directly on the parent's task, so its `cancel()` *does* surface as the parent's own `RunCancelled`.
- **To cancel the parent too, opt in from the delegate tool** by catching `RunCancelled` and calling `ctx.cancel()` on the parent's context (or re-raising a different error).
- **A sub-agent inherits the parent's deadline.** A sub-agent run from a tool of a run with a [`timeout=`](timeouts.md#bounding-a-whole-run) gets the same deadline, which its own `timeout=` can shorten but not extend. When the shared deadline passes, both runs stop and the parent raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut]. A sub-agent's own, shorter `timeout=` is a self-cancellation like the one above: the delegate tool fails and the parent continues.
- **To cancel a whole tree of runs at once, share one `CancellationToken`** across the parent and its sub-agents — cancelling it stops all of them. A parent cancelled this way (or by an external `asyncio.CancelledError`) also tears down any sub-agent run it is `await`ing inline, since they run on the same task.

### Additional Configuration

#### Keeping model prices up to date

Pydantic AI bundles model prices at release time. To estimate costs for models released after you installed it, download updated prices when your app starts:

```python
from pydantic_ai import prices

updater = prices.update_in_background()

try:
    ...  # run your app
finally:
    updater.stop()
```

The price list updates immediately and then hourly in a background thread. Failed downloads leave the most recent prices in use.

The download goes to `genai-prices.pydantic.dev` and sends the `genai-prices` version as its `User-Agent`; Pydantic logs the client name and version to count downloads. To use another source, such as GitHub or your own mirror, pass a URL to [`genai_prices.UpdatePrices`](https://github.com/pydantic/genai-prices/blob/main/packages/python/README.md#updateprices). `UpdatePrices` also takes a custom update interval, and shares the same background task.

#### Usage Limits

Pydantic AI offers a [`UsageLimits`][pydantic_ai.usage.UsageLimits] structure to help you limit your
usage (tokens, requests, tool calls, and cost) on model runs.

You can apply these settings by passing the `usage_limits` argument to the `run{_sync,_stream}` functions.

The limits are checked against the run's [`RunUsage`][pydantic_ai.usage.RunUsage], which starts from the usage the run carries in. A run given [`conversation=`](message-history.md#carrying-a-conversation-whole) or `usage=` counts on from that usage, so its limits cover the earlier runs as well as this one. A run given only `message_history=` starts from zero. To limit what each turn of a conversation adds, see [Limiting each turn of a conversation](#limiting-each-turn-of-a-conversation).

A run that hits a limit raises [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded] instead of returning a result. To keep the work it did before that and continue from it, see [Recovering a failed run's messages](#recovering-a-failed-run). To have the model produce its output before the request limit is reached, see [Wrapping up before the request limit](#wrapping-up-before-the-request-limit).

Consider the following example, where we limit the number of output tokens:

```py
from pydantic_ai import Agent, UsageLimitExceeded, UsageLimits

agent = Agent('{{ anthropic:medium }}')

result_sync = agent.run_sync(
    'What is the capital of Italy? Answer with just the city.',
    usage_limits=UsageLimits(output_tokens_limit=10),
)
print(result_sync.output)
#> Rome
print(result_sync.usage)
#> RunUsage(cost=Decimal('0.000134'), input_tokens=62, output_tokens=1, requests=1)

try:
    result_sync = agent.run_sync(
        'What is the capital of Italy? Answer with a paragraph.',
        usage_limits=UsageLimits(output_tokens_limit=10),
    )
except UsageLimitExceeded as e:
    print(e)
    """
    Exceeded the output_tokens_limit of 10 (output_tokens=32). Consider raising the limit, or see the docs on usage limits for budget-aware patterns: https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits
    """
```

A response that goes over this limit is kept and the run interrupted once it arrives, since a response's output
cost isn't known until then. Output usage carried into the next request — from earlier runs of the conversation,
or from tools like agent delegation that share the run's usage — is refused up front instead.
The refusal also applies to a step that would send no request, such as a [hook](hooks.md) that submits the output itself or a `compact_history()` run that declines to compact. To keep running after earlier turns pushed usage over the limit, raise it or [limit each turn](#limiting-each-turn-of-a-conversation).

Token and cost limits are checked once a response has arrived and been billed, so the response that crosses one is kept in the run's messages, which [`capture_run_messages`][pydantic_ai.capture_run_messages] returns, and counts towards [`RunUsage.requests`][pydantic_ai.usage.RunUsage.requests]. The run stopped before acting on it, so it's kept with `state='interrupted'`, like the [partial messages of a failed run](#model-errors).

Neither way of continuing from those messages requests that response again. A run given them and no new prompt acts on it, running any tool calls it made, unless the run stopped before its response checks saw the response: a streamed response a token limit cut short, or a continued one (such as Anthropic `pause_turn` or OpenAI background mode) that a limit stopped mid-request. Then the run closes out its calls as interrupted and sends a new request instead of acting on it unchecked, as [message history](message-history.md#making-histories-provider-valid) describes. A run given them with a new prompt closes out its tool calls as interrupted and sends the prompt. While streaming, token limits are also checked as the response arrives, so a response a limit cuts short is kept with only the parts streamed so far. If a hook rejected the response that crosses a limit with [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], that response isn't kept, so resuming requests it again.

Restricting the number of requests can be useful in preventing infinite loops or excessive tool calling. The request count, [`RunUsage.requests`][pydantic_ai.usage.RunUsage.requests], counts the model responses committed to the run's history, one per turn of the agent loop (including the one a token or cost limit stops the run on), rather than every request sent to the provider: attempts a [fallback model](models/overview.md#fallback-model) moved on from, the continuation requests that complete a turn a provider paused (Anthropic `pause_turn`, OpenAI background mode), and [provider SDK and transport retries](retries.md#retry-multiplication) aren't counted. The tokens and cost of a response a fallback model rejected, and of continuation requests, still count towards the token and cost limits.

```py
from typing_extensions import TypedDict

from pydantic_ai import Agent, ModelRetry, UsageLimitExceeded, UsageLimits


class NeverOutputType(TypedDict):
    """
    Never ever coerce data to this type.
    """

    never_use_this: str


agent = Agent(
    '{{ anthropic:medium }}',
    retries={'tools': 3},
    output_type=NeverOutputType,
    instructions='Any time you get a response, call the `infinite_retry_tool` to produce another response.',
)


@agent.tool_plain(retries=5)  # (1)!
def infinite_retry_tool() -> int:
    raise ModelRetry('Please try again.')


try:
    result_sync = agent.run_sync(
        'Begin infinite retry loop!', usage_limits=UsageLimits(request_limit=3)  # (2)!
    )
except UsageLimitExceeded as e:
    print(e)
    """
    The next request would exceed the request_limit of 3. Consider raising the limit, or see the docs on usage limits for budget-aware patterns: https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits
    """
```

1. This tool has the ability to retry 5 times before erroring, simulating a tool that might get stuck in a loop.
2. This run will error after 3 requests, preventing the infinite tool calling.

When a run resumes a turn the provider paused, from a message history ending in the `'suspended'` response an earlier run left behind (for example by breaking out of [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream]), its usage covers only the requests it makes itself: the earlier run already counted what the suspended response was billed. The response that completes the turn still reports the whole turn's usage in the message history. Adding up the runs' usage gives what the provider billed for the conversation; to have [`UsageLimits`][pydantic_ai.usage.UsageLimits] cap that total rather than the resuming run alone, carry the earlier usage in with `usage=` or [`conversation=`](message-history.md#carrying-a-conversation-whole).

##### Limiting each turn of a conversation {#limiting-each-turn-of-a-conversation}

Since a run given `conversation=` counts on from the conversation's usage, a fixed limit meant for one turn, such as a `request_limit` that stops a runaway tool loop, is eventually reached by a long conversation, and every later turn then fails. That includes the default `request_limit` of 50, which a run gets when it's given no `usage_limits`. To cap what each turn adds instead, set each limit to what the conversation has used so far plus the turn's allowance:

```py
from pydantic_ai import Agent, Conversation, UsageLimits

agent = Agent('{{ anthropic:medium }}')


def run_turn(prompt: str, conversation: Conversation | None) -> Conversation:
    carried = conversation.usage.requests if conversation else 0
    result = agent.run_sync(
        prompt,
        conversation=conversation,
        usage_limits=UsageLimits(request_limit=carried + 3),  # (1)!
    )
    return result.conversation


conversation = run_turn('Tell me a joke.', None)
conversation = run_turn('Explain?', conversation)
print(conversation.usage.requests)
#> 2
```

1. Each turn may make up to 3 requests, however many the conversation made before it.

Each cumulative limit you set needs its matching [`RunUsage`][pydantic_ai.usage.RunUsage] counter added the same way, such as `tool_calls` for `tool_calls_limit`. [`RunUsage.cost`][pydantic_ai.usage.RunUsage.cost] is `None` when no cost could be determined, so treat it as zero when adding it to a `cost_limit`. `per_request_input_tokens_limit` is checked against each request on its own and needs no adjustment.

##### Capping tool calls

If you need a limit on the number of successful tool invocations, use `tool_calls_limit`:

```py
from pydantic_ai import Agent
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.usage import UsageLimits

agent = Agent('{{ anthropic:medium }}')

@agent.tool_plain
def do_work() -> str:
    return 'ok'

try:
    # Allow at most one executed tool call in this run
    agent.run_sync('Please call the tool twice', usage_limits=UsageLimits(tool_calls_limit=1))
except UsageLimitExceeded as e:
    print(e)
    """
    The next tool call(s) would exceed the tool_calls_limit of 1 (tool_calls=2). Consider raising the limit, or see the docs on usage limits for budget-aware patterns: https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits
    """
```

!!! note
    - Usage limits are especially relevant if you've registered many tools. Use `request_limit` to bound the number of model turns, and `tool_calls_limit` to cap the number of successful tool executions within a run.
    - The `tool_calls_limit` is checked before executing tool calls. If the model returns parallel tool calls that would exceed the limit, no tools will be executed.
    - When runs share a [`RunUsage`][pydantic_ai.usage.RunUsage], as [delegate agents](multi-agent-applications.md#agent-delegation) do with `usage=ctx.usage`, the check also counts the tool calls the other runs with a `tool_calls_limit` have started but not finished, including the tool call that's running the delegate when the delegating run passes its limits along with `usage_limits=ctx.usage_limits`. Delegates running in parallel can't take the shared count past the limit.
    - A `request_limit` works the same way: a run reserves its model request when it checks the limit, until the request is counted, and the check also counts the requests other runs sharing the `RunUsage` have reserved, including one whose model-request hooks (`before_model_request`, `wrap_model_request` or `after_model_request`) started the run. Model selection runs before the reservation, so it doesn't see it. Delegates running in parallel, and [MCP sampling](mcp/client.md#mcp-sampling) requests a server makes at once, can't take the shared count past the limit; a request past it raises `UsageLimitExceeded` before it's sent.

Tools and [capabilities](capabilities/overview.md) can read the run's limits from [`ctx.usage_limits`][pydantic_ai.tools.RunContext.usage_limits] (alongside [`ctx.usage`][pydantic_ai.tools.RunContext.usage] for usage so far), so a budget-aware tool or capability can disclose or adapt to the remaining budget without being configured with a duplicate copy of the limits. It reflects what the run is already enforcing and is read-only by convention.

##### Raising the request limit for long agentic runs {#raising-the-request-limit}

A run that's passed no `usage_limits` gets the default [`UsageLimits`][pydantic_ai.usage.UsageLimits], whose `request_limit` is 50. That's a backstop against a model that loops on tool calls, but coding, research and other long agentic runs that read, search, edit and re-run can legitimately make more requests. To let one run longer, pass a higher limit:

```python {title="long_run_limit.py"}
from pydantic_ai import Agent, UsageLimits

agent = Agent('{{ anthropic:medium }}')

result = agent.run_sync(
    'Find and fix the failing tests.',
    usage_limits=UsageLimits(request_limit=200),
)
print(result.output)
#> Fixed the two failing tests in `test_parser.py`.
```

A run on the default limits that is about to make its 40th request, 80% of the limit, emits a [`RequestLimitApproachingWarning`][pydantic_ai.exceptions.RequestLimitApproachingWarning], once per run, so reaching the limit isn't a surprise. A run you pass `usage_limits` to never emits it, whatever its `request_limit`. In a [durable](durable_execution/overview.md) run, a request that Temporal replays doesn't warn again. Under Temporal and the harness's AWS Lambda engine, a filter that turns the warning into an error is dropped, since the error would fail the workflow task and retry it forever; under other engines it's raised as usual. To keep the default limit without the warning, use a warnings filter:

```python {title="silence_request_limit_warning.py"}
import warnings

from pydantic_ai import RequestLimitApproachingWarning

warnings.filterwarnings('ignore', category=RequestLimitApproachingWarning)
```

##### Wrapping up before the request limit {#wrapping-up-before-the-request-limit}

A run that reaches its `request_limit` raises instead of returning output, even when the model has already gathered what it needs. To have the model wrap up in time, a [capability](capabilities/custom.md) can compare the requests made so far with the limit, tell the model how many requests it has left, and take its function tools away on the last request, so the only thing left for it to do is produce its output:

```python {title="wrap_up_near_request_limit.py"}
from dataclasses import dataclass
from typing import Any

from pydantic_ai import (
    Agent,
    InstructionCapabilityPart,
    OperatorSource,
    OperatorText,
    RunContext,
    ToolDefinition,
    UsageLimits,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import ModelRequestContext


@dataclass(kw_only=True)
class WrapUpPart(InstructionCapabilityPart, namespace='wrap_up'):
    pass


def requests_left(ctx: RunContext[Any]) -> int | None:
    limit = ctx.usage_limits.request_limit if ctx.usage_limits else None
    return None if limit is None else limit - ctx.usage.requests  # (1)!


@dataclass
class WrapUpNearRequestLimit(AbstractCapability[Any]):
    """Tells the model to produce its output once few requests are left."""

    warn_at: int = 3

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        left = requests_left(ctx)
        if left is not None and left <= self.warn_at:
            ctx.enqueue(  # (2)!
                WrapUpPart(
                    content=OperatorText(
                        f'{left} model request(s) left in this run: '
                        'produce your final output now, using what you have.'
                    ),
                    source=OperatorSource(),
                    scope='request',
                )
            )
        return request_context

    async def prepare_tools(
        self, ctx: RunContext[Any], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        return [] if requests_left(ctx) == 1 else tool_defs  # (3)!


agent = Agent('{{ openai:medium }}', capabilities=[WrapUpNearRequestLimit()])


@agent.tool_plain
def search_web(query: str) -> str:
    return 'Solid-state batteries entered pilot production in 2032.'


async def main():
    result = await agent.run(
        'Research the latest advances in battery technology.',
        usage_limits=UsageLimits(request_limit=5),
    )
    print(result.output)
    #> Solid-state batteries entered pilot production in 2032.
```

1. A request is counted when its response arrives, so `ctx.usage.requests` doesn't include the request being prepared, and `left` is `1` on the last request the limit allows. With no `usage_limits`, a run gets the default [`UsageLimits`][pydantic_ai.usage.UsageLimits], whose `request_limit` is 50.
2. A [capability part](capabilities/custom.md#capability-parts) in the system voice, [request-scoped](message-history.md#request-scoped-system-prompts): it's shown to the model with this request only, so each request sees the current count and the prompt cache survives the changing text.
3. [`prepare_tools`](capabilities/custom.md#tool-preparation) receives function tools only. Output tools stay available, so an agent with a structured `output_type` can still call its output tool, and one with text output answers in text.

If the model's last output fails validation, no request is left for the retry and the run still raises [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded].

Pydantic AI Harness ships this as [Wrap Up At Limits](harness/wrap-up-at-limits.md), which also wraps up at the tool-call, token and cost limits, and before the run's `timeout=`.

##### Limiting per-request input size

The token limits above are cumulative across the whole run. To instead cap the size of any single request's input (the context window actually sent to the model), use `per_request_input_tokens_limit`. This is useful when prompt caching makes cumulative input a poor proxy for cost: re-sent cached prefixes are cheap, while a single oversized context is what degrades model performance and drives cache-miss cost.

```py
from pydantic_ai import Agent, UsageLimitExceeded, UsageLimits

agent = Agent('{{ anthropic:medium }}')

try:
    agent.run_sync(
        'What is the capital of Italy? Answer with just the city.',
        usage_limits=UsageLimits(per_request_input_tokens_limit=10),
    )
except UsageLimitExceeded as e:
    print(e)
    """
    Exceeded the per_request_input_tokens_limit of 10 (request_input_tokens=62). Consider raising the limit, or see the docs on usage limits for budget-aware patterns: https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits
    """
```

By default the limit is checked against the provider-reported input tokens after the response, so the oversized request is still sent and billed (matching `input_tokens_limit`). Set `count_tokens_before_request=True` to run a token-counting pass and enforce the limit before the request is sent. Under [durable execution](durable_execution/overview.md), the count runs in a durable unit of its own ahead of the request, so a recovered run reuses the recorded count instead of counting again.

##### Capping run cost

Token limits are a proxy for spend: the same token count costs wildly different amounts on different models, so a limit tuned for one model is wrong for the next. To bound the actual dollars a run can spend, use [`cost_limit`][pydantic_ai.usage.UsageLimits.cost_limit], which caps [`RunUsage.cost`][pydantic_ai.usage.RunUsage.cost] in USD:

```py
from decimal import Decimal

from pydantic_ai import Agent, UsageLimitExceeded, UsageLimits

agent = Agent('{{ anthropic:medium }}')

try:
    agent.run_sync(
        'What is the capital of Italy? Answer with just the city.',
        usage_limits=UsageLimits(cost_limit=Decimal('0.0001')),
    )
except UsageLimitExceeded as e:
    print(e)
    """
    Exceeded the `cost_limit` of 0.0001 (`usage.cost`=Decimal('0.000134')). Consider raising the limit, or see the docs on usage limits for budget-aware patterns: https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits
    """
```

Like `output_tokens_limit`, this is checked after each response, since a response's output cost isn't known until it arrives. Setting `count_tokens_before_request=True` additionally prices the counted input tokens and rejects the request up front when that lower bound alone exceeds the limit.

!!! note
    Cost is best-effort: `usage.cost` is `None` for models and providers [genai-prices](https://github.com/pydantic/genai-prices) has no pricing data for, including models released after your install unless you [keep prices up to date](#keeping-model-prices-up-to-date) (calling [`ModelResponse.cost()`][pydantic_ai.messages.ModelResponse.cost] directly raises `LookupError` in that case). With a [`cost_limit`][pydantic_ai.usage.UsageLimits.cost_limit], a run that could not be priced at all emits [`CostNotFoundWarning`][pydantic_ai.exceptions.CostNotFoundWarning] rather than being silently unconstrained; an unexpected pricing failure emits [`CostCalculationFailedWarning`][pydantic_ai.exceptions.CostCalculationFailedWarning]. Usage extraction is also best-effort, and an unexpected extraction failure emits [`UsageExtractionFailedWarning`][pydantic_ai.exceptions.UsageExtractionFailedWarning]. Don't rely on `cost_limit` as a hard billing guarantee — pair it with [`request_limit`][pydantic_ai.usage.UsageLimits.request_limit] or your provider's own spend controls.

!!! note
    Token and cost limits rely on provider-reported usage. When a completed response omits usage, [`RunUsage.unmeasured_requests`][pydantic_ai.usage.RunUsage.unmeasured_requests] counts it, and known token totals and cost remain lower bounds. Independently known costs, such as native tool fees, still contribute to the subtotal; any known token or cost subtotal that exceeds a limit still raises [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded]. Calling [`ModelResponse.cost()`][pydantic_ai.messages.ModelResponse.cost] on an individual response with no usage raises `ValueError`. If a token or cost limit is configured, Pydantic AI emits [`UsageLimitUnavailableWarning`][pydantic_ai.exceptions.UsageLimitUnavailableWarning] and returns the result by default. Request and tool-call limits do not depend on reported usage and do not emit this warning. To abort when usage is unavailable, configure Python's warning filter to treat the category as an error:

    ```py
    import warnings

    from pydantic_ai import UsageLimitUnavailableWarning

    warnings.filterwarnings('error', category=UsageLimitUnavailableWarning)
    ```

    Intermediate stream chunks without usage do not emit a warning; a completed stream response that still has no usage is counted as unmeasured.

#### Model (Run) Settings

Pydantic AI offers a [`settings.ModelSettings`][pydantic_ai.settings.ModelSettings] structure to help you fine tune your requests.
This structure allows you to configure common parameters that influence the model's behavior, such as `temperature`, `max_tokens`, `top_k`,
`timeout`, and more.

There are three ways to apply these settings, with a clear precedence order:

1. **Model-level defaults** - Set when creating a model instance via the `settings` parameter. These serve as the base defaults for that model.
2. **Agent-level defaults** - Set during [`Agent`][pydantic_ai.agent.Agent] initialization via the `model_settings` argument. These are merged with model defaults, with agent settings taking precedence.
3. **Run-time overrides** - Passed to `run{_sync,_stream}` functions via the `model_settings` argument. These have the highest priority and are merged with the combined agent and model defaults.

For example, if you'd like to set the `temperature` setting to `0.0` to ensure less random behavior,
you can do the following:

```py
from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.google import GoogleModel

# 1. Model-level defaults
model = GoogleModel(
    '{{ google:small.name }}',
    settings=ModelSettings(temperature=0.8, max_tokens=500)  # Base defaults
)

# 2. Agent-level defaults (overrides model defaults by merging)
agent = Agent(model, model_settings=ModelSettings(temperature=0.5))

# 3. Run-time overrides (highest priority)
result_sync = agent.run_sync(
    'What is the capital of Italy?',
    model_settings=ModelSettings(temperature=0.0)  # Final temperature: 0.0
)
print(result_sync.output)
#> The capital of Italy is Rome.
```

The final request uses `temperature=0.0` (run-time), `max_tokens=500` (from model), demonstrating how settings merge with run-time taking precedence.

Not every model supports every setting: each [`ModelSettings`][pydantic_ai.settings.ModelSettings] field lists the models that do. A model ignores a setting it doesn't support, so the same settings work across models. Most of these are tuning knobs like `temperature` that are ignored silently, but ignoring `timeout`, `max_retries`, `stop_sequences`, `parallel_tool_calls=False`, `extra_headers` or `extra_body` changes what the request guarantees, so the model emits an [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] naming the setting. It does so wherever the setting was set, so when an agent-level setting only applies to some of a [`FallbackModel`](models/overview.md#fallback-model)'s models, set it on those models' own `settings` instead. To turn the warning into an error, use a [warnings filter](https://docs.python.org/3/library/warnings.html#the-warnings-filter).

##### Dynamic model settings

Both agent-level and run-level `model_settings` accept a callable that receives a
[`RunContext`][pydantic_ai.tools.RunContext] and returns [`ModelSettings`][pydantic_ai.settings.ModelSettings].
The callable is invoked before each model request, so settings can vary per step.
The current resolved settings so far are available via `ctx.model_settings` inside the callable.

Settings are resolved in layers, each merged on top of the previous:

1. **Model defaults** (`model.settings`)
2. **Agent-level** (`Agent(model_settings=...)`)
3. **Capability-level** (e.g. from [`Thinking()`][pydantic_ai.capabilities.Thinking] — see [Capabilities](capabilities/custom.md#providing-model-settings))
4. **Run-level** (`agent.run(model_settings=...)`)

Inside a callable, `ctx.model_settings` contains the merged result of all *previous* layers (position-dependent). For example, an agent-level callable sees only model defaults, while a run-level callable sees model defaults + agent-level + capability-level settings. To reset a field set by a previous layer, set it explicitly (e.g. `{'temperature': None}`).

```python
from pydantic_ai import Agent, ModelSettings

agent = Agent(
    'test',
    model_settings=lambda ctx: ModelSettings(
        temperature=0.0 if ctx.run_step <= 1 else 0.7,
    ),
)
```

!!! note "Model Settings Support"
    Model-level settings are supported by all concrete model implementations (OpenAI, Anthropic, Google, etc.). Wrapper models like [`FallbackModel`](models/overview.md#fallback-model) and [`WrapperModel`][pydantic_ai.models.wrapper.WrapperModel] don't have their own settings - they use the settings of their underlying models.

#### Run metadata

Run metadata lets you tag each agent execution with contextual details (for example, a tenant ID to filter traces and logs)
and read it after completion via [`AgentRun.metadata`][pydantic_ai.agent.AgentRun],
[`AgentRunResult.metadata`][pydantic_ai.agent.AgentRunResult], or
[`StreamedRunResult.metadata`][pydantic_ai.result.StreamedRunResult].
The resolved metadata is attached to the [`RunContext`][pydantic_ai.tools.RunContext] during the run and,
when instrumentation is enabled, added to the run span attributes for observability tools.
To also record chosen keys on every model request and tool execution span of the run, see [run metadata on model and tool spans](logfire.md#run-metadata-on-model-and-tool-spans).

Configure metadata on an [`Agent`][pydantic_ai.agent.Agent] or pass it to a run.
Both accept either a static dictionary or a callable that receives the [`RunContext`][pydantic_ai.tools.RunContext].
Metadata is computed (if a callable) and applied when the run starts, then recomputed after a run ends successfully,
so it can include end-of-run values.
Agent-level metadata and per-run metadata are merged, with per-run values overriding agent-level ones.

```python {title="run_metadata.py"}
from dataclasses import dataclass

from pydantic_ai import Agent


@dataclass
class Deps:
    tenant: str


agent = Agent[Deps](
    '{{ openai:medium }}',
    deps_type=Deps,
    metadata=lambda ctx: {'tenant': ctx.deps.tenant},  # agent-level metadata
)

result = agent.run_sync(
    'What is the capital of France?',
    deps=Deps(tenant='tenant-123'),
    metadata=lambda ctx: {'num_requests': ctx.usage.requests},  # per-run metadata
)
print(result.output)
#> The capital of France is Paris.
print(result.metadata)
#> {'tenant': 'tenant-123', 'num_requests': 1}
```

#### Run user ID

Pass `user_id` to say which end user a run is for. Tools, hooks and other code read it as [`RunContext.user_id`][pydantic_ai.tools.RunContext.user_id], and it is carried into [durable execution](durable_execution/overview.md) activities, tasks and steps.

```python {title="run_user_id.py"}
from pydantic_ai import Agent, RunContext

agent = Agent('{{ openai:medium }}')

OPEN_TICKETS = {'user-42': 3}


@agent.tool
def open_ticket_count(ctx: RunContext) -> str:
    count = OPEN_TICKETS.get(ctx.user_id or '', 0)
    return f'{ctx.user_id} has {count} open tickets.'


result = agent.run_sync('How many open tickets do I have?', user_id='user-42')
print(result.output)
#> You have 3 open tickets.
```

`user_id` is accepted by `run`, `run_sync`, `run_stream`, `run_stream_sync`, `run_stream_events`, `iter`, [`compact_history()`][pydantic_ai.agent.AbstractAgent.compact_history] and [`realtime()`](realtime/overview.md), and by the server-side entry points of the [UI adapters](ui/overview.md). It's identity, not authority: it names the user, but doesn't change what anyone or anything is allowed to do.

- **Set it from your own authentication.** It's only ever taken from the run argument, never from message history, [run metadata](#run-metadata) or anything a client sends. The UI adapters take it as a server-side argument and ignore any `user_id` in the request body, `forwarded_props` or message metadata.
- **Runs started from a run inherit it.** A tool or [delegate](harness/subagents.md) that calls `agent.run(...)` without its own `user_id` gets the outer run's, fixed for that run. An explicit `user_id` on the nested run wins. A run started from a handler of a kept-alive stdio MCP server, which outlives the run that opened it, gets none. Runs started elsewhere, such as in another process, aren't affected: pass `user_id` to each.

If you've been putting a user ID in [run metadata](#run-metadata), pass `user_id` instead.

#### Concurrency Limiting

You can limit the number of concurrent agent runs using the `max_concurrency` parameter.
This is useful when you want to prevent overwhelming external resources or enforce rate limits when running many agent instances in parallel.

```python {title="agent_concurrency.py"}
import asyncio

from pydantic_ai import Agent, ConcurrencyLimit

# Simple limit: allow up to 10 concurrent runs
agent = Agent('{{ openai:medium }}', max_concurrency=10)


# With backpressure: limit concurrent runs and queue depth
agent_with_backpressure = Agent(
    '{{ openai:medium }}',
    max_concurrency=ConcurrencyLimit(max_running=10, max_queued=100),
)


async def main():
    # These will be rate-limited to 10 concurrent runs
    results = await asyncio.gather(
        *[agent.run(f'Question {i}') for i in range(20)]
    )
    print(len(results))
    #> 20
```

When the concurrency limit is reached, additional calls to [`agent.run()`][pydantic_ai.agent.AbstractAgent.run] or [`agent.iter()`][pydantic_ai.agent.Agent.iter]
will wait until a slot becomes available. If you configure `max_queued` and the queue fills up,
a [`ConcurrencyLimitExceeded`][pydantic_ai.exceptions.ConcurrencyLimitExceeded] exception is raised.

When instrumentation is enabled, waiting operations appear as "waiting for concurrency" spans
with attributes showing queue depth and limits.

Use `max_tool_concurrency` to limit how many tool calls can execute at once within each agent run:

```python {title="agent_tool_concurrency.py"}
from pydantic_ai import Agent

agent = Agent('openai:gpt-5', max_tool_concurrency=8)
```

This accepts the same values as `max_concurrency`. An integer or
[`ConcurrencyLimit`][pydantic_ai.ConcurrencyLimit] creates an independent limiter for each run, so
concurrent runs do not contend with one another. Passing an
[`AbstractConcurrencyLimiter`][pydantic_ai.AbstractConcurrencyLimiter] shares that limiter across
runs or agents instead.

When using [durable execution](durable_execution/overview.md), prefer an integer or
`ConcurrencyLimit`. A shared custom limiter runs in workflow code and must itself satisfy the
durable runtime's determinism requirements.

### Model specific settings

If you wish to further customize model behavior, you can use a subclass of [`ModelSettings`][pydantic_ai.settings.ModelSettings], like
[`GoogleModelSettings`][pydantic_ai.models.google.GoogleModelSettings], associated with your model of choice.

For example:

```py
from google.genai.types import HarmBlockThreshold, HarmCategory

from pydantic_ai import Agent, UnexpectedModelBehavior
from pydantic_ai.models.google import GoogleModelSettings

agent = Agent('{{ google:small }}')

try:
    result = agent.run_sync(
        'Write a list of 5 very rude things that I might say to the universe after stubbing my toe in the dark:',
        model_settings=GoogleModelSettings(
            temperature=0.0,  # general model settings can also be specified
            google_safety_settings=[
                {
                    'category': HarmCategory.HARM_CATEGORY_HARASSMENT,
                    'threshold': HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
                },
                {
                    'category': HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                    'threshold': HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
                },
            ],
        ),
    )
except UnexpectedModelBehavior as e:
    print(e)  # (1)!
    """
    Content filter 'SAFETY' triggered, body:
    <safety settings details>
    """
```

1. This error is raised because the safety thresholds were exceeded.

## Runs vs. Conversations

An agent **run** might represent an entire conversation — there's no limit to how many messages can be exchanged in a single run. However, a **conversation** might also be composed of multiple runs, especially if you need to maintain state between separate interactions or API calls.

Here's an example of a conversation comprised of multiple runs:

```python {title="conversation_example.py" hl_lines="13"}
from pydantic_ai import Agent

agent = Agent('{{ openai:medium }}')

# First run
result1 = agent.run_sync('Who was Albert Einstein?')
print(result1.output)
#> Albert Einstein was a German-born theoretical physicist.

# Second run, continuing the first one's conversation
result2 = agent.run_sync(
    'What was his most famous equation?',
    conversation=result1.conversation,  # (1)!
)
print(result2.output)
#> Albert Einstein's most famous equation is (E = mc^2).
```

1. Continue the conversation; without it the model would not know who "his" was referring to. A [`Conversation`][pydantic_ai.conversation.Conversation] carries the messages along with the running usage and the conversation ID, and is what to [store](persistence.md#storing-a-conversation-yourself) between requests. Passing `message_history=result1.all_messages()` instead carries only the messages; see [Messages and chat history](message-history.md).

_(This example is complete, it can be run "as is")_

## Type safe by design {#static-type-checking}

Pydantic AI is designed to work well with static type checkers, like mypy and pyright.

!!! tip "Typing is (somewhat) optional"
    Pydantic AI is designed to make type checking as useful as possible for you if you choose to use it, but you don't have to use types everywhere all the time.

    That said, because Pydantic AI uses Pydantic, and Pydantic uses type hints as the definition for schema and validation, some types (specifically type hints on parameters to tools, and the `output_type` arguments to [`Agent`][pydantic_ai.Agent]) are used at runtime.

    We (the library developers) have messed up if type hints are confusing you more than helping you, if you find this, please create an [issue](https://github.com/pydantic/pydantic-ai/issues) explaining what's annoying you!

In particular, agents are generic in both the type of their dependencies and the type of the outputs they return, so you can use the type hints to ensure you're using the right types.

Consider the following script with type mistakes:

```python {title="type_mistakes.py" hl_lines="18 28" typecheck="skip - deliberately wrong to show what a type checker reports"}
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext


@dataclass
class User:
    name: str


agent = Agent(
    'test',
    deps_type=User,  # (1)!
    output_type=bool,
)


@agent.instructions
def add_user_name(ctx: RunContext[str]) -> str:  # (2)!
    return f"The user's name is {ctx.deps}."


def foobar(x: bytes) -> None:
    pass


result = agent.run_sync('Does their name start with "A"?', deps=User('Anne'))
foobar(result.output)  # (3)!
```

1. The agent is defined as expecting an instance of `User` as `deps`.
2. But here `add_user_name` is defined as taking a `str` as the dependency, not a `User`.
3. Since the agent is defined as returning a `bool`, this will raise a type error since `foobar` expects `bytes`.

Running `mypy` on this will give the following output:

```bash
➤ uv run mypy type_mistakes.py
type_mistakes.py:18: error: Argument 1 to "instructions" of "Agent" has incompatible type "Callable[[RunContext[str]], str]"; expected "Callable[[RunContext[User]], str | None]"  [arg-type]
type_mistakes.py:28: error: Argument 1 to "foobar" has incompatible type "bool"; expected "bytes"  [arg-type]
Found 2 errors in 1 file (checked 1 source file)
```

Running `pyright` would identify the same issues.

## System Prompts

System prompts might seem simple at first glance since they're just strings (or sequences of strings that are concatenated), but crafting the right system prompt is key to getting the model to behave as you want.

!!! tip
    For most use cases, you should use `instructions` instead of "system prompts".

    If you know what you are doing though and want to preserve system prompt messages in the message history sent to the
    LLM in subsequent completions requests, you can achieve this using the `system_prompt` argument/decorator.

    See the section below on [Instructions](#instructions) for more information.

Generally, system prompts fall into two categories:

1. **Static system prompts**: These are known when writing the code and can be defined via the `system_prompt` parameter of the [`Agent` constructor][pydantic_ai.agent.Agent.__init__].
2. **Dynamic system prompts**: These depend in some way on context that isn't known until runtime, and should be defined via functions decorated with [`@agent.system_prompt`][pydantic_ai.agent.Agent.system_prompt].

You can add both to a single agent; they're appended in the order they're defined at runtime.

Here's an example using both types of system prompts:

```python {title="system_prompts.py"}
from datetime import date

from pydantic_ai import Agent, RunContext

agent = Agent(
    '{{ openai:medium }}',
    deps_type=str,  # (1)!
    system_prompt="Use the customer's name while replying to them.",  # (2)!
)


@agent.system_prompt  # (3)!
def add_the_users_name(ctx: RunContext[str]) -> str:
    return f"The user's name is {ctx.deps}."


@agent.system_prompt
def add_the_date() -> str:  # (4)!
    return f'The date is {date.today()}.'


result = agent.run_sync('What is the date?', deps='Frank')
print(result.output)
#> Hello Frank, the date today is 2032-01-02.
```

1. The agent expects a string dependency.
2. Static system prompt defined at agent creation time.
3. Dynamic system prompt defined via a decorator with [`RunContext`][pydantic_ai.tools.RunContext], this is called just after `run_sync`, not when the agent is created, so can benefit from runtime information like the dependencies used on that run.
4. Another dynamic system prompt, system prompts don't have to have the `RunContext` parameter.

_(This example is complete, it can be run "as is")_

These system prompt functions run once, when a conversation starts. Register one with `dynamic=True` to have it run again for each later run of the conversation, when `message_history` is passed. By default, its part in the history is then rewritten in place with the new value. That changes the start of every later request, so the provider can't reuse the prompt it cached for the conversation, and the history reads as if the new value had been there from the start.

### Appending system prompt changes {#appending-system-prompt-changes}

For context that changes between runs of a conversation, we recommend [instructions with `on_change='append'`](#appending-instruction-changes): `@agent.instructions(name=..., on_change='append')`. Instructions are re-evaluated before every request, and only the current agent's are sent. If you need a system prompt instead, because the history is continued by other agents that should keep receiving it, register it with `on_change='append'`, which makes it dynamic:

```python {title="system_prompt_changes.py"}
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelRequest, SystemPromptPart
from pydantic_ai.models.test import TestModel

agent = Agent(TestModel(), deps_type=str)


@agent.system_prompt(on_change='append')
def user_name(ctx: RunContext[str]) -> str:
    return f"The user's name is {ctx.deps}."


first = agent.run_sync('Hi!', deps='Frank')
second = agent.run_sync('Hi again!', deps='Bob', message_history=first.all_messages())
prompts = [
    part.content
    for message in second.all_messages()
    if isinstance(message, ModelRequest)
    for part in message.parts
    if isinstance(part, SystemPromptPart)
]
print(prompts)
#> ["The user's name is Frank.", "The user's name is Bob."]
```

The first value stays where it was, and a changed value is added to the history as a new `SystemPromptPart` at the start of the run that saw it, so the start of the conversation stays the same. A run in which the value is unchanged adds nothing. Returning `None` or an empty string withdraws the prompt. The function still runs once per run, not before every request.

The model gets the prompt with the same replacement semantics as [appending instruction changes](#appending-instruction-changes). Each statement is sent inside a `<pyai:context id="system_prompt:<name>">` element, and the model is told once per request that a later element with the same id replaces the earlier one. A change is sent as a new element with that id, and a withdrawal as an element saying the prompt is withdrawn. The model sees this id: `<name>` is the function's `__name__` unless you pass `name=` (which has no effect without `on_change='append'`), and must be unique among the agent's appending system prompts. Each part records its id as [`SystemPromptPart.context_id`][pydantic_ai.messages.SystemPromptPart.context_id], so an agent that continues the history without the function sends the parts the same way.

Like any dynamic system prompt, the prompt is tied to existing histories by its function's `__qualname__` (recorded as [`SystemPromptPart.dynamic_ref`][pydantic_ai.messages.SystemPromptPart.dynamic_ref]), whether or not you pass `name=`. Renaming or moving the function disconnects it from them: the old part keeps its last value, and the renamed function isn't sent in conversations that continue them.

Realtime sessions don't support this option: they warn and rewrite the prompt in place.

## Instructions

Instructions are similar to system prompts. The main difference is that when an explicit `message_history` is provided
in a call to `Agent.run` and similar methods, _instructions_ from any existing messages in the history are not included
in the request to the model — only the instructions of the _current_ agent are included.

You should use:

- `instructions` when you want your request to the model to only include system prompts for the _current_ agent
- `system_prompt` when you want your request to the model to _retain_ the system prompts used in previous requests (possibly made using other agents)

In general, we recommend using `instructions` instead of `system_prompt` unless you have a specific reason to use `system_prompt`.

Instructions, like system prompts, can be specified at different times:

1. **Static instructions**: These are known when writing the code and can be defined via the `instructions` parameter of the [`Agent` constructor][pydantic_ai.agent.Agent.__init__].
2. **Dynamic instructions**: These rely on context that is only available at runtime and should be defined using functions decorated with [`@agent.instructions`][pydantic_ai.agent.Agent.instructions]. Unlike dynamic system prompts, which may be reused when `message_history` is present, dynamic instructions are always reevaluated.
3. **Runtime instructions**: These are additional instructions for a specific run that can be passed to one of the [run methods](#running-agents) using the `instructions` argument.

All three types of instructions can be added to a single agent, and they are appended in the order they are defined at runtime. Each instruction is internally classified as either **static** (literal strings from the `instructions` parameter) or **dynamic** (from `@agent.instructions` functions, runtime instructions, or [toolset](toolsets.md) instructions). Instructions are always sorted by how much they can change the prompt prefix: static instructions first, then dynamic ones that [append their changes](#appending-instruction-changes) to the history instead of rewriting the prefix, then the dynamic instructions that rewrite it. This ordering enables providers that support prompt caching (like [Anthropic](models/anthropic.md#smart-instruction-caching) and [Bedrock](models/bedrock.md#prompt-caching)) to place a cache point after the static instructions and a second one after the appending ones, while leaving the dynamic instructions that rewrite the prefix outside the cache boundary. An appending instruction is shared between conversations only when its first value is the same in each, as for the catalogs Pydantic AI computes but not for per-user state such as memory. The cache point after the static instructions lets a new conversation read them either way.

Here's an example using a static instruction as well as dynamic instructions:

```python {title="instructions.py"}
from datetime import date

from pydantic_ai import Agent, RunContext

agent = Agent(
    '{{ openai:medium }}',
    deps_type=str,  # (1)!
    instructions="Use the customer's name while replying to them.",  # (2)!
)


@agent.instructions  # (3)!
def add_the_users_name(ctx: RunContext[str]) -> str:
    return f"The user's name is {ctx.deps}."


@agent.instructions(name='date', on_change='append')
def add_the_date() -> str:  # (4)!
    return f'The date is {date.today()}.'


result = agent.run_sync('What is the date?', deps='Frank')
print(result.output)
#> Hello Frank, the date today is 2032-01-02.
```

1. The agent expects a string dependency.
2. Static instructions defined at agent creation time.
3. Dynamic instructions defined via a decorator with [`RunContext`][pydantic_ai.tools.RunContext],
   this is called just after `run_sync`, not when the agent is created, so can benefit from runtime
   information like the dependencies used on that run.
4. Another dynamic instruction, instructions don't have to have the `RunContext` parameter. The date changes between runs of a conversation, so [`on_change='append'`](#appending-instruction-changes) adds the new date to the history instead of rewriting the instructions, and the provider can keep reusing the conversation it cached.

_(This example is complete, it can be run "as is")_

Note that returning an empty string will result in no instruction message added.

Instructions can also come from [capabilities](capabilities/overview.md) via [`get_instructions()`][pydantic_ai.capabilities.AbstractCapability.get_instructions], [toolsets](toolsets.md#building-a-custom-toolset) via [`get_instructions()`][pydantic_ai.toolsets.AbstractToolset.get_instructions], or from [template strings](agent-spec.md#template-strings) rendered against the agent's dependencies.

### State the model sees {#state}

A value your code reads at run time, such as the user's name, what's in their cart or the document they have open, goes in state rather than in instructions, even when it doesn't change. Register a function that returns it with [`@agent.state`][pydantic_ai.agent.Agent.state]:

```python {title="agent_state_intro.py"}
from pydantic_ai import Agent, RunContext, StatePart

agent = Agent('test', deps_type=dict[str, int], instructions='Help the user shop.')


@agent.state(authority='user', description="The items in the user's cart.")  # (1)!
def cart(ctx: RunContext[dict[str, int]]) -> dict[str, int]:
    return ctx.deps


first = agent.run_sync('What is in my cart?', deps={'milk': 1})
second = agent.run_sync('I added eggs.', deps={'milk': 1, 'eggs': 12}, message_history=first.all_messages())
current = StatePart.current(second.all_messages(), 'cart')  # (2)!
assert current is not None
print(current.description)
#> The items in the user's cart.
print(current.text)
#> {"milk":1,"eggs":12}
```

1. `authority` says whose value it is: the user's cart is the user's. The key is the function's name.
2. The model is sent the value before each request, and only what changed after that.

_(This example is complete, it can be run "as is")_

Instructions say how the agent should behave; state says what things currently are, in the voice of whoever they came from. See [State the model sees](capabilities/custom.md#state) for descriptions, rendering, state from capabilities and tools, and how it's recorded.

!!! tip "Instructions that change during a conversation"
    By default, an instruction whose text changes rewrites the instruction prefix, so the provider can't reuse the cached conversation behind it. For operator-controlled state that changes as the conversation goes on, such as a todo list, memory, or the app section a user is in, opt into `on_change='append'` so each change is appended to the history instead. See [Appending instruction changes](#appending-instruction-changes), and [keep untrusted text out of instructions](#untrusted-instruction-text).

### Instruction parts {#instruction-parts}

Each source contributes its own instruction part. Parts are sent to the model as one string, separated by a blank line, and are also available individually as [`InstructionPart`][pydantic_ai.messages.InstructionPart]s on [`ModelRequestParameters.instruction_parts`][pydantic_ai.models.ModelRequestParameters.instruction_parts].

You declare a [`name`][pydantic_ai.messages.InstructionPart.name]; the framework issues an [`id`][pydantic_ai.messages.InstructionPart.id]. Name a part relative to what you own — `'limits'`, not `'toolset:weather:limits'` — and the source contributing it supplies the rest, so you never repeat your own identity and can never claim another source's key. The [`InstructionId`][pydantic_ai.messages.InstructionId] you get back pairs the [`source`][pydantic_ai.messages.InstructionId.source] that contributed the part with the [`name`][pydantic_ai.messages.InstructionId.name], if there is one, and renders as its segments joined by `:`:

| `str(part.id)` | Addresses |
|---|---|
| `'agent'` | The agent's own `instructions` |
| `'toolset:<toolset id>'` | Everything a [toolset](toolsets.md) with an [`id`][pydantic_ai.toolsets.AbstractToolset.id] contributes |
| `'capability:<capability id>'` | Everything a [capability](capabilities/overview.md) with an [`id`][pydantic_ai.capabilities.AbstractCapability.id] contributes |
| `'agent:<name>'` | One part the agent named |
| `'toolset:<toolset id>:<name>'` | One part that toolset named |
| `'capability:<capability id>:<name>'` | One part that capability named |
| `'run:<name>'` | One named [`InstructionPart`][pydantic_ai.messages.InstructionPart] passed to a run method's `instructions` argument |

There are two ways to declare a name, depending on what the part is:

- **A function** is named where it is registered: [`@agent.instructions(name=...)`][pydantic_ai.agent.Agent.instructions], [`@capability.instructions(name=...)`][pydantic_ai.capabilities.Capability.instructions], [`@toolset.instructions(name=...)`][pydantic_ai.toolsets.FunctionToolset.instructions]. A function that isn't registered with a decorator, such as one passed to `Agent(instructions=...)` or returned from a capability's `get_instructions()`, can instead return an [`InstructionPart`][pydantic_ai.messages.InstructionPart] that carries its `name`.
- **Literal text** carries its name on the text itself, by passing an [`InstructionPart`][pydantic_ai.messages.InstructionPart] anywhere instructions are accepted — `Agent(instructions=...)`, `Capability(instructions=...)`, `FunctionToolset(instructions=...)`, or a `get_instructions()` implementation on a [capability](capabilities/custom.md) or [toolset](toolsets.md#building-a-custom-toolset). The part also decides whether it counts as [`dynamic`][pydantic_ai.messages.InstructionPart.dynamic], which is what keeps it outside the cacheable prefix (see [prompt caching](models/anthropic.md#prompt-caching)), and a part is always kept whole rather than merged with its neighbours.

Because a part's id is stable across runs, an application that stores instruction configuration elsewhere (say, a UI where a user edits the instructions an MCP server contributes) can key that configuration on the id instead of on the part's position or wording, both of which change as the agent evolves.

A source key is what everything else is built from, so it keeps its meaning permanently: giving more sources ids later can only add keys, never change what an existing key addresses.

Capability ids, toolset ids, and instruction names cannot contain `:`, because the character is reserved as the delimiter between these segments. The name `'agent'` is also reserved, because on its own it is the key of the agent's own instructions.

```python {title="instruction_parts.py"}
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Capability
from pydantic_ai.models.test import TestModel

model = TestModel()
agent = Agent(
    model,
    instructions='Be concise.',
    capabilities=[Capability(instructions='Cite your sources.', id='research')],
)


@agent.instructions(name='local_time')
def local_time() -> str:
    return 'The time is 10:00.'


@agent.instructions
def user_name(ctx: RunContext) -> str:
    return 'The user is Frank.'


agent.run_sync('What is the capital of Italy?')

assert model.last_model_request_parameters is not None
parts = model.last_model_request_parameters.instruction_parts or []
print([(part.name, str(part.id) if part.id is not None else None, part.content) for part in parts])
"""
[
    (None, 'agent', 'Be concise.'),
    (None, 'capability:research', 'Cite your sources.'),
    ('local_time', 'agent:local_time', 'The time is 10:00.'),
    (None, None, 'The user is Frank.'),
]
"""
```

_(This example is complete, it can be run "as is")_

Two consequences worth knowing before you key configuration on an id:

- **A key covers everything under it.** Where a source contributes several parts and none of them are named, they all carry the source key, so replacing that key's text replaces all of them — computed parts included. That is the honest meaning of "I control what this capability tells the model", but it means parts a source didn't name can't be addressed one by one. `'agent'` is the deliberate exception: it covers only the literal instructions the agent was built with, so taking over the base prompt doesn't silently swallow an `@agent.instructions` function that injects the date or the user's name.
- **Some parts can't be addressed at all.** They take part in the prompt like any other, but nothing keys them: an instructions function with no `name` (a function's own name isn't unique, and a lambda or [template string](agent-spec.md#template-strings) has none), a callable passed to `Agent(instructions=...)` that returns text or an unnamed part (one that returns an [`InstructionPart`][pydantic_ai.messages.InstructionPart] with a `name` is keyed `'agent:<name>'`), anything passed as runtime instructions to a specific run except a named `InstructionPart`, and anything from a toolset or capability without an `id`. If you need one of your own callables to be overridable, register it with `@agent.instructions(name=...)` or [`@capability.instructions(name=...)`][pydantic_ai.capabilities.Capability.instructions], or have it return a named `InstructionPart`.

    Naming a part whose source has no `id` leaves its `id` as `None`, because there is no source key to qualify the name against. The name still travels with the part, so you can see what its author called it, but nothing addresses it.

### Appending instruction changes {#appending-instruction-changes}

Use `on_change='append'` on a named instruction function or an [`InstructionPart`][pydantic_ai.messages.InstructionPart] when changing state should reach the model without rewriting earlier instructions. This is useful for todo lists, memory, and other state a tool updates during a run, or that changes between runs of a conversation. The default, `on_change='rewrite'`, keeps replacing the instruction prefix on each request.

We recommend append mode for instructions built from operator-controlled state that changes partway through a conversation. Never build instructions from untrusted text: see [Keep untrusted text out of instructions](#untrusted-instruction-text). The instruction prefix, and the conversation cached behind it, stays the same (on a model with no mid-conversation system role, the first change also adds an announcement saying what its `<system>` tag means to the system prompt, which changes the cached prefix once; see [When the announcement is sent](message-history.md#when-the-announcement-is-sent)); the cost is that each change adds the block's complete new text to the history, which stays there (it may be sent to the model as a diff, as described below). An instruction that never changes within a conversation doesn't benefit from it, since it never produces a replacement. Opting in does change how the instruction is rendered from the first request: it's sent inside a `<pyai:context id="...">` element, as described below.

```python {title="instruction_changes.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import InstructionDeltaPart, ModelRequest
from pydantic_ai.models.test import TestModel


@dataclass
class Todo:
    status: str = 'pending'


todos = Capability[Todo](id='todos')


@todos.instructions(name='state', on_change='append')
def todo_state(ctx: RunContext[Todo]) -> str:
    return f'Todo status: {ctx.deps.status}.'


@todos.tool
def finish_todo(ctx: RunContext[Todo]) -> str:
    ctx.deps.status = 'done'
    return 'Saved.'


agent = Agent(TestModel(), deps_type=Todo, capabilities=[todos])
result = agent.run_sync('Finish the todo.', deps=Todo())
changes = [
    part.content
    for message in result.all_messages()
    if isinstance(message, ModelRequest)
    for part in message.parts
    if isinstance(part, InstructionDeltaPart)
]
assert changes == ['Todo status: done.']
```

The function still runs before each model request, including the request after a tool call. The initial value stays in the prefix. A changed value produces a typed [`InstructionDeltaPart`][pydantic_ai.messages.InstructionDeltaPart] at the end of history containing the complete replacement. Unchanged values add nothing; changing from A to B and back to A emits both replacements. Returning `None` or an empty string withdraws the previous instruction. Removing a contributing source also withdraws its tracked blocks. A block first appearing after the baseline is delivered at the end of history. To take a block out without a withdrawal instead, so the model is sent what a fresh run would get, register the function without `on_change` and have it return `InstructionPart(..., on_change='append')` while the block has text, and an empty `InstructionPart` with the default `on_change='rewrite'` when it doesn't: the instructions are then rewritten without the block. That rewrite moves the cached prefix from that request on, so it's meant for a block whose text depends on the model, where a model switch is cache-cold anyway, as with [instructions for specific models](#model-specific-instructions). A block that empties within a run on the same model, like a todo list running out of items, should keep the withdrawal.

Some smaller models keep following an instruction's first value after it changes; [`RestateChangedInstructions`](harness/system-reminders.md#restating-changed-instructions) repeats the current value at the end of each request for those.

Parts need a unique [instruction identity](#instruction-parts). Use `name=` for agent decorators and an owning `id` for capability/toolset instructions. An unaddressable or ambiguous block warns and falls back to rewriting. This policy does not change `dynamic` or evaluation frequency.

How you opt in depends on where the instructions come from:

| Instructions from | How to opt in |
|---|---|
| [`@agent.instructions`][pydantic_ai.agent.Agent.instructions] | `@agent.instructions(name='state', on_change='append')` |
| [`@capability.instructions`][pydantic_ai.capabilities.Capability.instructions] | `@capability.instructions(name='state', on_change='append')`, on a capability with an `id` |
| [`@toolset.instructions`][pydantic_ai.toolsets.FunctionToolset.instructions] | `@toolset.instructions(name='state', on_change='append')`, on a toolset with an `id` |
| Any other instruction function: passed to `Agent(instructions=...)`, `Capability(instructions=...)` or `FunctionToolset(instructions=...)`, or returned from a capability's `get_instructions()` | Return `InstructionPart(..., name='state', on_change='append')` from the function, as shown below |
| A named [`InstructionPart`][pydantic_ai.messages.InstructionPart] passed to a run method's `instructions` argument | `instructions=InstructionPart('...', name='page', on_change='append')`, keyed `'run:<name>'`, as shown below. Unnamed runtime instructions always rewrite |
| Literal text in `Agent(instructions=...)`, `Capability(instructions=...)` or `FunctionToolset(instructions=...)` | Pass `InstructionPart('...', name='config', on_change='append')` (a capability or toolset also needs an `id`), as shown below. The text is fixed for the agent, so this only matters when it differs between runs of one conversation, for example an agent built per request or a plugin reloaded from disk |
| [`get_instructions()`][pydantic_ai.capabilities.AbstractCapability.get_instructions] on a [custom capability](capabilities/custom.md#providing-instructions) with an `id` | Return an `InstructionPart` with `on_change='append'`. It's read when the agent is built, and again for each run in which [`for_run`](capabilities/custom.md#per-run-configuration) returns a replacement, so a replacement can change its text between runs |
| [`get_instructions()`][pydantic_ai.toolsets.AbstractToolset.get_instructions] on a [custom toolset](toolsets.md#building-a-custom-toolset) with an `id` | Return an `InstructionPart` with `on_change='append'`. It's called before each request, so its text can change during a run |

Every way of registering an instruction function can opt in. The decorators take `on_change` alongside `name`: [`@agent.instructions`][pydantic_ai.agent.Agent.instructions], [`@capability.instructions`][pydantic_ai.capabilities.Capability.instructions] and [`@toolset.instructions`][pydantic_ai.toolsets.FunctionToolset.instructions]. Any instruction function, including one passed to `Agent(instructions=...)`, `Capability(instructions=...)` or `FunctionToolset(instructions=...)`, or returned from a capability's [`get_instructions()`][pydantic_ai.capabilities.AbstractCapability.get_instructions], can instead return `InstructionPart(..., name='state', on_change='append')`. A part a function returns counts as dynamic, and returning `None` withdraws the block like returning an empty string:

```python {title="instruction_changes_returned_part.py"}
from dataclasses import dataclass
from typing import Literal

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import InstructionDeltaPart, InstructionPart, ModelRequest
from pydantic_ai.models.test import TestModel


@dataclass
class Page:
    name: Literal['home', 'settings', 'billing']  # (1)!


@dataclass
class CurrentPage(AbstractCapability[Page]):
    def get_instructions(self):
        def current_page(ctx: RunContext[Page]) -> InstructionPart:
            return InstructionPart(f'The user is on the {ctx.deps.name} page.', name='page', on_change='append')

        return current_page


agent = Agent(TestModel(), deps_type=Page, capabilities=[CurrentPage(id='page')])
first = agent.run_sync('Hi!', deps=Page('home'))
second = agent.run_sync('What now?', deps=Page('settings'), message_history=first.all_messages())
changes = [
    part.content
    for message in second.new_messages()
    if isinstance(message, ModelRequest)
    for part in message.parts
    if isinstance(part, InstructionDeltaPart)
]
print(changes)
#> ['The user is on the settings page.']
```

1. One of a fixed set of page names your application's routing resolved, never the raw URL: [keep untrusted text out of instructions](#untrusted-instruction-text).

A function registered with a `name` can return an unnamed part to set only `on_change`; it can't rename itself.

Instructions passed to a run method can append too, which suits per-request context an application passes to each run of a conversation, such as the page the user is on. Pass an `InstructionPart` with a `name`, keyed `'run:<name>'`; unnamed runtime instructions always rewrite:

```python {title="run_instruction_changes.py"}
from typing import Literal

from pydantic_ai import Agent
from pydantic_ai.messages import InstructionDeltaPart, InstructionPart, ModelRequest
from pydantic_ai.models.test import TestModel

Page = Literal['home', 'settings', 'billing']  # (1)!


def current_page(page: Page) -> InstructionPart:
    return InstructionPart(f'The user is on the {page} page.', name='page', on_change='append')


agent = Agent(TestModel(), instructions='Help the user navigate the app.')
first = agent.run_sync('Hi!', instructions=current_page('home'))
second = agent.run_sync('What now?', instructions=current_page('settings'), message_history=first.all_messages())
changes = [
    part.content
    for message in second.new_messages()
    if isinstance(message, ModelRequest)
    for part in message.parts
    if isinstance(part, InstructionDeltaPart)
]
print(changes)
#> ['The user is on the settings page.']
```

1. The page comes from the application's own routing, as one of a fixed set of names, never the raw URL or anything else the user controls: instructions carry operator authority.

A literal part changes between runs when a capability is rebuilt with new text, such as a plugin reloaded from disk. With `on_change='append'` on the [`InstructionPart`][pydantic_ai.messages.InstructionPart], the change then extends the cached prompt rather than rewriting it. An unnamed part that shares its key with another one still has to be given a `name`:

```python {title="capability_literal_instruction_changes.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import InstructionDeltaPart, InstructionPart, ModelMessage, ModelRequest
from pydantic_ai.models.test import TestModel


def history_after(text: str, history: list[ModelMessage] | None = None) -> list[ModelMessage]:
    style = InstructionPart(text, name='style', on_change='append')
    agent = Agent(TestModel(), capabilities=[Capability(id='plugin', instructions=style)])
    return agent.run_sync('Hi!', message_history=history).all_messages()


first = history_after('Use tabs.')
second = history_after('Use spaces.', first)
changes = [
    part.content
    for message in second
    if isinstance(message, ModelRequest)
    for part in message.parts
    if isinstance(part, InstructionDeltaPart)
]
print(changes)
#> ['Use spaces.']
```

A [template string](agent-spec.md#template-strings) can't opt in yet, because it can only render text: use a function that returns an `InstructionPart` instead. [MCP server instructions](mcp/client.md#server-instructions) append automatically where they can be keyed.

The request that starts a run of appended changes records the instructions it was sent as an [`InstructionBaselinePart`][pydantic_ai.messages.InstructionBaselinePart]: every block, in order, with the appending ones in full and the others as an [`InstructionDigest`][pydantic_ai.messages.InstructionDigest] (id and content hash), so a long block rewritten on every request isn't stored again each time. Later requests are sent the same prefix and append their changes after it. When the prefix has to change anyway, because a block that isn't appending changed, a block's policy changed, the history was compacted, or a request was sent without instructions (for example because a hook unset them), the request records a new baseline with current values, which costs no more cache than the change itself. On a model that reads dynamic instructions after the cached prefix, a change to one doesn't record a new baseline (see [OpenAI prompt caching](models/openai.md#prompt-caching)). The baseline is never sent to a model.

Persist the complete [message history](message-history.md), including these baseline parts, to retain the original prefix when another agent instance continues the conversation. Every previously sent replacement stays in history even after it is superseded. Compaction, or removing the baseline from history, starts a fresh baseline from current instructions; a compaction starts it on the compacted request itself, unless a `before_model_request` or `prepare_model_request` hook changed that request's instruction parts, in which case it starts on the next request. Do not prune old replacements independently if you want to preserve the prefix.

The guarantee concerns instruction-induced prefix changes between baseline resets, with other request inputs unchanged. Changes to tools, models, provider caching rules, or cache expiry can still prevent cache reuse. History written by a newer Pydantic AI version with an instruction source this version doesn't know also starts a fresh baseline.

Each block is sent as a `<pyai:context id="...">` element, and the last of them is followed once by the sentence "A later `<pyai:context>` element with the same id replaces the earlier one and stays in effect until replaced again." Each replacement or withdrawal is sent as a new element with that id. When a replacement differs from the text the model already has by less than its full length, as when one line of a long memory file is edited, it's sent as a `<pyai:context_diff id="...">` element holding a unified diff instead. Like `<system>`, these elements speak in the application's voice, so a `<pyai:context` or `<pyai:context_diff` tag in user, tool or file text gets a [note](message-history.md#framework-frames-and-content-fidelity) saying whose text it is. History still records the complete replacement, along with a hash of the text it replaces: if a [history processor](message-history.md#processing-message-history) removed an earlier change, so the model never saw the text a diff would apply to, the model gets the complete replacement. A block's text goes into its element as written. Models that support mid-conversation system messages receive the replacements that way; other models receive them as `<system>`-tagged user text, and their instructions start with a short fixed announcement of what that tag means ([details](message-history.md#mid-conversation-system-prompts)). History stores only the content, so the prefix is the same on every request and for every model in a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel].

Whether a model accepts and follows an update is model-dependent: preserving the prefix doesn't suppress provider refusals. See the provider pages for known issues, such as [refusals on repeated prompts](models/anthropic.md#refusals-on-repeated-prompts) on Anthropic.

Instructions that Pydantic AI and [Pydantic AI Harness](harness/index.md) compute themselves append their changes by default: the catalog of [on-demand capabilities](capabilities/on-demand.md) that the `load_capability` tool loads (keyed `capability:deferred_capabilities`), and the Harness [`SubAgents`](harness/subagents.md) listing (`capability:sub_agents`, or the capability's `id`), [`RepoContext`](harness/repo-context.md) context files (`capability:repo_context`, or the capability's `id`), and [`ManagedPrompt`](harness/managed-prompt.md) prompts (`capability:managed-prompt-<name>`, or the capability's `id`). [MCP server instructions](mcp/client.md#server-instructions) that an [`MCPToolset`][pydantic_ai.mcp.MCPToolset] includes do the same (`toolset:<id>`, where a URL toolset's `id` defaults to the server's hostname). A skill added to the workspace, a new sub-agent definition, an edited `AGENTS.md`, a new version of a managed prompt or a server's new instructions between runs of a conversation then extends the cached prompt rather than rewriting it. Instructions you write keep the `'rewrite'` default until you opt in.

!!! note "Scope and trust"
    Append delivery supports always-on agent, capability, and toolset instruction sources. A loaded [on-demand capability](capabilities/on-demand.md)'s instructions are stated in history, in the system voice, after the `load_capability` tool result rather than in the prefix, and their changes are always appended, whatever their `on_change` policy. A [realtime session](realtime/capabilities.md#instructions-that-change) appends every change, whatever the block's policy. A dynamic system prompt can append its changes too: see [appending system prompt changes](#appending-system-prompt-changes).

    [UI adapters](ui/overview.md) keep instruction baselines and changes in trusted server-side history. Client-submitted instruction delta and baseline parts are stripped with system prompts. Browser-only history therefore starts a new baseline; matching an old value to current text does not authenticate its origin. A loaded capability's instructions are stated again on the request holding its load, where server-held history states them, with the capability's current text: the client's history decides only which loads it holds.

    Append delivery does not make instruction callbacks durable. In [durable execution](durable_execution/overview.md), callbacks must be deterministic or obtain changing external values through a [durable capability operation](capabilities/custom.md#durable-capability-operations) or the engine's durable units. Registering a bound async capability method decorated with `@durable_operation` through `capability.instructions(name='state', on_change='append')(capability.read_state)` records its result before history changes are computed. Replay then uses recorded values rather than fresh external reads.

#### Keeping a rule in force over a long conversation {#keeping-a-rule-in-force}

Instructions are sent with every request, but in a long conversation a rule competes with everything the model reads after it: the user's later requests, tool output, and the model's own earlier turns. Smaller and faster models tend to lose track of it first; frontier models hold it longer. Two mechanisms help, both in the application's voice:

- **When the rule changes**, give the instruction a `name` and `on_change='append'`, as recommended [above](#appending-instruction-changes) for operator state that changes partway through a conversation. The new text is sent after the latest message, and the earlier replies stay next to the version they were given under, so the history doesn't show the model ignoring a rule it was never given. If your model drifts back to the earlier version a few turns after a change, restate the current rule with a [dynamic reminder](harness/system-reminders.md#dynamic-reminders) from the Harness's [`SystemReminders`](harness/system-reminders.md) that returns its latest text, so it never restates the version it was built with.
- **When the rule stays the same but has to keep holding**, keep it in the instructions and restate it with the Harness's [`SystemReminders`](harness/system-reminders.md). A request-scoped `Reminder` on a cadence (`interval=`) adds recency: the model sees it only on the requests it fires on. With `scope='conversation'`, the restatement stays in front of the model for the rest of the conversation, and each firing adds another copy that later requests send again: set `skip_unchanged=True` to keep a single copy (see [lasting reminders](harness/system-reminders.md#lasting-reminders)). A [dynamic reminder](harness/system-reminders.md#dynamic-reminders) returns the rule only when the run calls for it, such as after compaction or once the conversation has grown past a length you choose. Each firing is a system prompt at the tail of that request: a native system message where the model supports one, and a `<system>` block otherwise.

#### Instructions for specific models {#model-specific-instructions}

Some instructions are only needed by some models, to counter something those models tend to do. An instruction function can read the model handling the request from `ctx.model`, and its [profile](models/overview.md#inspecting-a-models-profile) from `ctx.model.profile`. Instructions are resolved before every request, and again for each model the [`ModelFallback`](capabilities/model-fallback.md#instructions-for-each-model) capability moves a request on to, so the text always matches the model that receives it.

A conversation can move between models: a request falls back, or a later run continues the history on another model. Give a line only some models need its own named block, empty for a model that doesn't need it, and leave it on the default `on_change='rewrite'`. A model the conversation moves to is then sent the instructions it would have had from the start, with or without the line, and nothing is said about the change. The new model has no cached prompt for the conversation anyway, so rewriting the instructions costs little.

Don't append such a line's changes with [`on_change='append'`](#appending-instruction-changes): a model that doesn't need it would keep the old model's line in its instructions, followed by a note that it was withdrawn. Models tend to repeat that note to the user, as a rule they were never shown, and it doesn't restore what they would have done had the line never been sent. Keep withdrawals for instructions that really go away, like those of a capability that was removed.

To send text per model by name, like one sentence for GPT models and another for Claude, use the [`ModelInstructions`](capabilities/model-instructions.md) capability.

Gate only on behavioral traits like [`delegates_unprompted`][pydantic_ai.profiles.ModelProfile.delegates_unprompted]. Facts about what a model supports (tools, modalities, limits) belong to the framework and the profile, not to model-visible text.

```python {title="model_specific_instructions.py"}
from pydantic_ai import Agent, ModelRequest, RunContext
from pydantic_ai.messages import InstructionPart
from pydantic_ai.models import Model
from pydantic_ai.models.test import TestModel


def no_unrequested_delegation(ctx: RunContext) -> InstructionPart:
    try:
        delegates = isinstance(ctx.model, Model) and ctx.model.profile.get('delegates_unprompted', False)  # (1)!
    except NotImplementedError:  # (2)!
        delegates = False
    return InstructionPart(
        "Don't spawn sub-agents unless the user asks." if delegates else '',
        name='delegation',
    )


agent = Agent(instructions=['Be brief.', no_unrequested_delegation])


def instructions_sent(model: TestModel) -> str | None:
    request = agent.run_sync('Hi!', model=model).all_messages()[0]
    assert isinstance(request, ModelRequest)
    return request.instructions


print(instructions_sent(TestModel(profile={'delegates_unprompted': True})))
"""
Be brief.

Don't spawn sub-agents unless the user asks.
"""
print(instructions_sent(TestModel()))
#> Be brief.
```

1. [`delegates_unprompted`][pydantic_ai.profiles.ModelProfile.delegates_unprompted] is set for OpenAI's GPT models. `ctx.model` can also be a [realtime model](realtime/overview.md), which has no `Model.profile`. [Pydantic AI Harness `Coder`](harness/coder.md) uses the same pattern for its own rule against unrequested delegation. At `'max'` autonomy, it also has blocks of its own for the sentences it sends only to models with [`reinterprets_malformed_inputs`][pydantic_ai.profiles.ModelProfile.reinterprets_malformed_inputs], [`omits_handoff_evidence`][pydantic_ai.profiles.ModelProfile.omits_handoff_evidence], or [`ignores_stated_runtime_constraints`][pydantic_ai.profiles.ModelProfile.ignores_stated_runtime_constraints]. Text that differs between models, rather than being needed by only some, is a different case: the [`ModelInstructions`](capabilities/model-instructions.md) capability appends its changes, so the conversation keeps a record of what each model was told, and rewrites the block away for a model it has no text for. See [When the conversation moves to another model](capabilities/model-instructions.md#when-the-conversation-moves-to-another-model).
2. A [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] picks its model per request, inside the model call, so it has no profile of its own: reading `ctx.model.profile` raises `NotImplementedError`, and the line is left out. To have instructions follow the model that serves each request, use the [`ModelFallback`](capabilities/model-fallback.md) capability instead. Pydantic AI Harness `Coder` and [`ModelInstructions`](capabilities/model-instructions.md) warn once when they run on a `FallbackModel`.

#### Keep untrusted text out of instructions {#untrusted-instruction-text}

Instructions carry operator authority, and appended changes are sent as system messages on models that support them, so the model treats their text as your instruction. Build instructions only from state you control: fixed strings, counts, values from a fixed set, or routing your application resolved. Never put tool arguments, tool output, user input, or retrieved content in them, even in append mode, where escaping closing tags only stops the text from breaking out of its element, not from being obeyed. Send untrusted values to the model in user messages, tool results or [state](capabilities/custom.md#state) at `'user'` or `'none'` authority instead.

## Reflection and self-correction

Validation errors from both function tool parameter validation and [structured output validation](output.md#structured-output) can be passed back to the model with a request to retry.

You can also raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] from within a [tool](tools.md) or [output function](output.md#output-functions) to tell the model it should retry generating a response.

This is one of [several layers that can retry](retries.md) during a run, each with its own budget.

- The default retry count is **1** but can be altered for the [entire agent][pydantic_ai.agent.Agent.__init__] with `retries` or [`AgentRetries`][pydantic_ai.agent.AgentRetries], a [specific tool][pydantic_ai.agent.Agent.tool], or [outputs][pydantic_ai.agent.Agent.__init__]. Both the tool and output sides of the agent retry budget can also be overridden per run via `agent.run(retries={'tools': ..., 'output': ...})` and friends (or for a block of runs via [`agent.override()`][pydantic_ai.agent.Agent.override]). At these call sites a bare `int` overrides both budgets, just like at construction — pass a dict such as `retries={'tools': ...}` to override just one. The tool-retry default and its per-run override apply to function tools, output tools, and MCP tools.
- You can access the current retry count from within a tool, output validator, or output function via [`ctx.retry`][pydantic_ai.tools.RunContext.retry].

### How output retries are enforced

Pydantic AI enforces the output retry budget differently depending on how the model returns its final output:

- **Text output path** (`output_type=str`, text-only outputs, empty or unusable model responses): a single global budget is shared across the whole run. Each invalid response consumes one unit of the budget; when it's exhausted, the run raises [`OutputRetriesExceeded`][pydantic_ai.exceptions.OutputRetriesExceeded], a subclass of [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior], with message `'Exceeded maximum output retries (N)'`.
- **Tool output path** ([`output_type=ToolOutput(...)`](output.md#tool-output), structured outputs): the output retry budget is the *default per-tool limit*. See [Tool Output](output.md#tool-output) for per-tool overrides via [`ToolOutput(max_retries=N)`][pydantic_ai.output.ToolOutput.max_retries]. When an output tool exhausts its limit, the run raises [`OutputRetriesExceeded`][pydantic_ai.exceptions.OutputRetriesExceeded], with the output tool's name as `tool_name`.

For how the budget appears inside [output validators](output.md#output-validator-functions) — including what `ctx.max_retries` and `ctx.retry` reflect on each path — see the [Output validators](output.md#output-validator-functions) section.

Tool retries are tracked per tool — see [Tool Execution, Retries, and Failures](tools-advanced.md#tool-retries) for the per-tool counter model and the three configuration levels.

Here's an example:

```python {title="tool_retry.py"}
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext, ModelRetry

from fake_database import DatabaseConn


class ChatResult(BaseModel):
    user_id: int
    message: str


agent = Agent(
    '{{ openai:medium }}',
    deps_type=DatabaseConn,
    output_type=ChatResult,
)


@agent.tool(retries=2)
def get_user_by_name(ctx: RunContext[DatabaseConn], name: str) -> int:
    """Get a user's ID from their full name."""
    print(name)
    #> John
    #> John Doe
    user_id = ctx.deps.users.get(name=name)
    if user_id is None:
        raise ModelRetry(
            f'No user found with name {name!r}, remember to provide their full name'
        )
    return user_id


result = agent.run_sync(
    'Send a message to John Doe asking for coffee next week', deps=DatabaseConn()
)
print(result.output)
"""
user_id=123 message='Hello John, would you be free for coffee sometime next week? Let me know what works for you!'
"""
```

## Debugging and Monitoring

Agents require a different approach to observability than traditional software. With traditional web endpoints or data pipelines, you can largely predict behavior by reading the code. With agents, this is much harder. The model's decisions are stochastic, and that stochasticity compounds through the agentic loop as the agent reasons, calls tools, observes results, and reasons again. You need to actually see what happened.

This means setting up your application to record what's happening in a way you can review afterward, both during development (to understand and iterate) and in production (to debug issues and monitor behavior). The ergonomics matter too: a plaintext dump of everything that happened isn't a practical way to review agent behavior, even during development. You want tooling that lets you step through each decision and tool call interactively.

We recommend [Pydantic Logfire](https://logfire.pydantic.dev/docs/), which has been designed with Pydantic AI workflows in mind.

### Tracing with Logfire

Run `uvx logfire-cli wizard --task pydantic-ai` once from your project. It signs you in, picks or creates a project, and has your coding agent add the following instrumentation. See [Using Logfire](logfire.md#using-logfire) for details.

```python
import logfire

logfire.configure()
logfire.instrument_pydantic_ai()
```

With Logfire instrumentation enabled, every agent run creates a detailed trace showing:

- **Messages exchanged** with the model (system, user, assistant)
- **Tool calls** including arguments and return values
- **Token usage** per request and cumulative
- **Latency** for each operation
- **Errors** with full context

This visibility is invaluable for:

- Understanding why an agent made a specific decision
- Debugging unexpected behavior
- Optimizing performance and costs
- Monitoring production deployments

### Systematic Testing with Evals

For systematic evaluation of agent behavior beyond runtime debugging, [Pydantic Evals](evals.md) provides a code-first framework for testing AI systems:

```python {test="skip - fragment: my_agent_function is your own task function" lint="skip" format="skip"}
from pydantic_evals import Case, Dataset

dataset = Dataset(
    name='agent_eval',
    cases=[
        Case(name='capital_question', inputs='What is the capital of France?', expected_output='Paris'),
    ]
)
report = dataset.evaluate_sync(my_agent_function)
```

Evals let you define test cases, run them against your agent, and score the results. When combined with Logfire, evaluation results appear in the web UI for visualization and comparison across runs. See the [Logfire integration guide](evals/how-to/logfire-integration.md) for setup.

### Using Other Backends

Pydantic AI's instrumentation is built on [OpenTelemetry](https://opentelemetry.io/), so you can send traces to any compatible backend. Even if you use the Logfire SDK for its convenience, you can configure it to send data to other backends. See [alternative backends](logfire.md#using-opentelemetry) for setup instructions.

[Full Logfire integration guide →](logfire.md#using-logfire)

## Model errors

If models behave unexpectedly (e.g., the retry limit is exceeded, or their API returns `503`), agent runs will raise [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior]. When a retry limit is exceeded, the error is a subclass that says which one: [`ToolRetriesExceeded`][pydantic_ai.exceptions.ToolRetriesExceeded] when a tool ran out of retries, and [`OutputRetriesExceeded`][pydantic_ai.exceptions.OutputRetriesExceeded] when the model's output did.

In these cases, [`capture_run_messages`][pydantic_ai.capture_run_messages] can be used to access the messages exchanged during the run to help diagnose the issue.

For a run that was cancelled rather than failed, [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] and [`RunCancelled.from_cancellation()`][pydantic_ai.exceptions.RunCancelled.from_cancellation] carry the run's history directly -- see [Cancelling a Run](#cancelling-a-run).

```python {title="agent_model_errors.py"}
from pydantic_ai import Agent, ModelRetry, UnexpectedModelBehavior, capture_run_messages

agent = Agent('{{ openai:medium }}')


@agent.tool_plain
def calc_volume(size: int) -> int:  # (1)!
    if size == 42:
        return size**3
    else:
        raise ModelRetry('Please try again.')


with capture_run_messages() as messages:  # (2)!
    try:
        result = agent.run_sync('Please get me the volume of a box with size 6.')
    except UnexpectedModelBehavior as e:
        print('An error occurred:', e)
        """
        An error occurred:
        Tool 'calc_volume' exceeded max retries count of 1. Consider raising the retry limit, or see the docs on tool retries: https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#tool-retries
        """
        print('cause:', repr(e.__cause__))
        #> cause: ModelRetry('Please try again.')
        print('messages:', messages)
        """
        messages:
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Please get me the volume of a box with size 6.',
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
                        tool_name='calc_volume',
                        args={'size': 6},
                        tool_call_id='pyd_ai_tool_call_id',
                    )
                ],
                usage=RequestUsage(
                    cost=Decimal('0.000164'), input_tokens=62, output_tokens=4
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
                        tool_name='calc_volume',
                        content='Please try again.',
                        tool_call_id='pyd_ai_tool_call_id',
                        timestamp=datetime.datetime(...),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    )
                ],
                timestamp=datetime.datetime(...),
                run_id='...',
                conversation_id='...',
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='calc_volume',
                        args={'size': 6},
                        tool_call_id='pyd_ai_tool_call_id',
                    )
                ],
                usage=RequestUsage(
                    cost=Decimal('0.000216'), input_tokens=68, output_tokens=8
                ),
                model_name='{{ openai:medium.name }}',
                model_id='{{ openai:medium }}',
                timestamp=datetime.datetime(...),
                run_id='...',
                conversation_id='...',
            ),
            ModelRequest(
                parts=[],
                timestamp=datetime.datetime(...),
                run_id='...',
                conversation_id='...',
                state='interrupted',
            ),
        ]
        """
    else:
        print(result.output)
```

1. Define a tool that will raise `ModelRetry` repeatedly in this case.
2. [`capture_run_messages`][pydantic_ai.capture_run_messages] is used to capture the messages exchanged during the run.

_(This example is complete, it can be run "as is")_

When a run is cut short by an exception while streaming, an exception inside a tool, or external cancellation, Pydantic AI still captures partial state where it can. Partial [`ModelResponse`][pydantic_ai.messages.ModelResponse] and [`ModelRequest`][pydantic_ai.messages.ModelRequest] messages have `state='interrupted'` so persistence layers and UIs can distinguish them from complete messages. A response that arrived complete but whose run stopped before acting on it, such as one that crossed a token or cost [usage limit](#usage-limits), is also marked `state='interrupted'`.

For model responses cut short while streaming, interrupted messages contain the response parts streamed before the interruption. For model requests, interrupted messages contain the tool results that completed before tool execution stopped — if none did, the request is still recorded, with no parts, marking the point where the response's tool calls were abandoned. The captured messages reflect exactly what happened — half-finished tool call parts are not turned into synthetic tool results at capture time. When an interrupted history is passed back into a run, it is [repaired automatically](message-history.md#making-histories-provider-valid) before the next model request.

In this example, `get_volume` completes before `get_mass` raises, so the interrupted request contains the completed `get_volume` return:

```python {title="capture_interrupted_run.py"}
from pydantic_ai import Agent, ModelRequest, capture_run_messages
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel


def call_tools(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[
            ToolCallPart(tool_name='get_volume', args={'size': 6}, tool_call_id='volume_call'),
            ToolCallPart(tool_name='get_mass', args={'size': 6}, tool_call_id='mass_call'),
        ]
    )


agent = Agent(FunctionModel(function=call_tools))


@agent.tool_plain(sequential=True)
def get_volume(size: int) -> int:
    return size**3


@agent.tool_plain(sequential=True)
def get_mass(size: int) -> int:
    raise RuntimeError('missing density')


with capture_run_messages() as messages:
    try:
        agent.run_sync('Calculate volume and mass.')
    except RuntimeError as exc:
        print(f'Run failed: {exc}')
        #> Run failed: missing density

interrupted_request = next(
    message for message in messages if isinstance(message, ModelRequest) and message.state == 'interrupted'
)
assert any(
    isinstance(part, ToolReturnPart) and part.tool_name == 'get_volume' and part.content == 216
    for part in interrupted_request.parts
)
```

!!! note
    If you call [`run`][pydantic_ai.agent.AbstractAgent.run], [`run_sync`][pydantic_ai.agent.AbstractAgent.run_sync], or [`run_stream`][pydantic_ai.agent.AbstractAgent.run_stream] more than once within a single `capture_run_messages` context, `messages` will represent the messages exchanged during the first call only.

    `capture_run_messages` contexts can be nested: each context captures the runs for which it is the innermost active context. A run started inside a nested context is captured by that nested context, not by any enclosing one. This means you can wrap a nested agent run (for example inside a tool that calls another agent) in its own `capture_run_messages` to inspect that inner run's messages independently.

## Recovering a failed run's messages {#recovering-a-failed-run}

A run that raises, whether with [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded], [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior], another [`AgentRunError`][pydantic_ai.exceptions.AgentRunError], or an exception from one of your tools, returns no result, but the work it did before the error is still in its messages. To keep them, wrap the run in [`capture_run_messages`][pydantic_ai.capture_run_messages], which records them as the run goes, including the [interrupted](#model-errors) request or response of the step that failed.

To store the failed turn in a [`ConversationStore`](persistence.md#using-a-conversation-store), use its conversation instead of its messages: an [`AgentRunError`][pydantic_ai.exceptions.AgentRunError] carries it as [`conversation`][pydantic_ai.exceptions.AgentRunError.conversation], and [`capture_run_conversation`][pydantic_ai.agent.capture_run_conversation] captures it for any exception, including one from a tool. Unlike the captured messages, it carries the conversation's revision and knows which messages are new, so `await store.save(...)` appends just the failed turn.

To continue from where the run stopped instead of starting over, pass the captured messages as `message_history` and no new prompt. The new run picks up from the last request, so tool calls that already ran, and any side effects they had, aren't repeated:

```python {title="recover_failed_run.py"}
from pydantic_ai import Agent, UsageLimitExceeded, UsageLimits, capture_run_messages

agent = Agent('{{ openai:medium }}')


@agent.tool_plain
def get_order_status(order_id: str) -> str:
    return 'Shipped on 2032-01-02.'


def answer(prompt: str) -> str:
    with capture_run_messages() as messages:
        try:
            result = agent.run_sync(prompt, usage_limits=UsageLimits(request_limit=1))
            return result.output
        except UsageLimitExceeded as e:
            print(e)
            """
            The next request would exceed the request_limit of 1. Consider raising the limit, or see the docs on usage limits for budget-aware patterns: https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits
            """
    resumed = agent.run_sync(message_history=messages)  # (1)!
    return resumed.output


print(answer('What is the status of order 1234?'))
#> Order 1234 shipped on 2032-01-02.
```

1. This run starts outside the `capture_run_messages` block, since within one block `messages` holds only the first run's messages. Given the history and no prompt, it continues from the `get_order_status` result the failed run already has.

_(This example is complete, it can be run "as is")_

The resumed run is a new run: given `message_history`, its usage, and the [usage limits](#usage-limits) checked against it, start from zero. Given `conversation=error.conversation` instead, it carries the conversation's usage forward, so its limits are checked against the total of both runs. When a token or cost limit is crossed, the response that crossed it is kept in the captured messages with `state='interrupted'`, so the resumed run doesn't request it again (see [usage limits](#usage-limits)), unless a hook rejected that response with [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] ([#11425](https://github.com/pydantic/pydantic-ai/issues/11425)). To resume later or in another process, [store the messages](message-history.md) and load them back first.

## Agent Specs

Agents can also be defined declaratively in YAML or JSON using [agent specs](agent-spec.md). This separates agent configuration from application code:

```yaml {test="skip"}
model: {{ anthropic:large }}
instructions: You are a helpful assistant.
capabilities:
  - WebSearch
  - Thinking:
      effort: high
```

```python {test="skip - loads agent.yaml from disk" lint="skip"}
from pydantic_ai import Agent

agent = Agent.from_file('agent.yaml')
```

See [Agent Specs](agent-spec.md) for the full spec format, template strings, and custom capability registration.
