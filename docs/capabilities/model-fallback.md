---
description: "Fall back to other models when a Pydantic AI model request fails or its response is rejected, with the ModelFallback capability."
---

# Model Fallback

[`ModelFallback`][pydantic_ai.capabilities.ModelFallback] is a [capability](overview.md) that attempts other models when the one serving a request fails, or returns a response you reject. It's the way to fall back to other models in an agent; [`FallbackModel`](../models/overview.md#fallback-model) remains for [direct model requests](../direct.md) and standalone models (see [Migrating from `FallbackModel`](#migrating-from-fallbackmodel)). The chain is the model selected for the step, followed by the capability's models:

```python {title="model_fallback_capability.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFallback

# Try the OpenAI model first, then the Anthropic one.
agent = Agent('{{ openai:medium }}', capabilities=[ModelFallback('{{ anthropic:medium }}')])
```

Because the chain starts from the model selected for the step, `ModelFallback` composes with the agent's model, a model passed to `agent.run(model=...)`, and [`SelectModel`](select-model.md): whichever model they choose is attempted first. When the agent has no model and nothing else selects one, the first of `ModelFallback`'s models is used for the first attempt:

```python {title="model_fallback_without_agent_model.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFallback

agent = Agent(capabilities=[ModelFallback('{{ openai:medium }}', '{{ anthropic:medium }}')])
```

To fall back across the providers whose API keys are set when a run starts, rather than a fixed list, use [`ModelFromCredentials`](model-from-credentials.md), a `ModelFallback` that picks its models from the credentials in the environment.

A model that was already attempted in the step is skipped, whichever capability attempted it, so listing the agent's own model among the candidates doesn't cause a duplicate request.

Falling back is not retrying: the next model usually can't use the prompt cache that earlier requests built on the first one, and can answer differently and at a different price. Leave a transient failure, like a dropped connection, to a retry of the same model, with a budget small enough that it doesn't hold up the fallback when the model stays down: add [`RetryOnModelErrors`](retry-on-model-errors.md), and each model in the chain is retried before the request moves on to the next one (see [Retry or fall back](retry-on-model-errors.md#retry-or-fall-back)). See [Recovery scopes compared](../retries.md#recovery-scopes) and [Choosing one retry owner](../retries.md#choosing-one-retry-owner).

## When to fall back

By default, `ModelFallback` moves on when a request raises [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError], the error a model raises when the provider's API fails, such as a 4xx or 5xx response, or sends a response the model can't use, such as an empty stream (see [Handling Model API Errors](../models/overview.md#handling-model-api-errors)), when the provider [ends an empty response with an error](#empty-error-responses), when the model [refuses](#refusals), and when the [output is cut off](#token-limit) by the token limit: `fallback_on` defaults to `(ModelAPIError, ModelEmptyResponseError, ContentFilterError, OutputTokenLimitExceeded)`.

That includes a request the model can't serve. When the model's [profile](../models/overview.md#inspecting-a-models-profile) says it doesn't support what the request asks for, like [Native Output](../output.md#native-output) from a model without JSON schema output, [function tools](../tools.md) or [Tool Output](../output.md#tool-output) from one without tool calling, text or image output, or a [`tool_choice`](../tools-advanced.md#tool-choice) that forces tool use from one that can't force it, Pydantic AI raises [`ModelFeatureUnsupportedError`][pydantic_ai.exceptions.ModelFeatureUnsupportedError] without sending the request, and `ModelFallback` moves on to the next model. The same goes for a file the model can't take, like an [`AudioUrl`][pydantic_ai.messages.AudioUrl] sent to a model without audio input: it raises a `ModelFeatureUnsupportedError` (that's also the `NotImplementedError` or `RuntimeError` it raised before, so an existing `except` keeps catching it), and the run moves on to a model that takes the file. The skipped model is recorded in the response's [`failed_attempts`](#failed-attempts-and-telemetry) like any other. When no model in the chain can serve the request, the run raises a [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup] of these errors. Each is also a [`UserError`][pydantic_ai.exceptions.UserError], which is what a model without a fallback raises, as before. Under [durable execution](../durable_execution/overview.md), AWS Lambda, Azure Durable Task and Render Workflows lose the error class, so `ModelFallback` doesn't move on there ([#13318](https://github.com/pydantic/pydantic-ai/issues/13318)); AWS Lambda also retries it first.

The `fallback_on` parameter takes the same forms as [`FallbackModel`'s](../models/overview.md#fallback-model), whose default is `(ModelAPIError,)`:

- a tuple of exception types
- an exception handler, `(Exception) -> bool`
- a response handler, `(ModelResponse) -> bool`, which rejects a response that was returned successfully
- a sequence mixing any of the above

Handlers may be sync or async. A handler whose first parameter is annotated as [`ModelResponse`][pydantic_ai.messages.ModelResponse] is a response handler; any other handler is an exception handler. See [Response-Based Fallback](../models/overview.md#response-based-fallback) for examples of handlers, which work the same for both.

!!! warning "A response handler on its own replaces the default"
    Passing only a response handler as `fallback_on` replaces the default `(ModelAPIError, ModelEmptyResponseError, ContentFilterError, OutputTokenLimitExceeded)`, so API errors, empty error responses, refusals and cut-off responses are no longer fallen back from. To keep falling back on them, pass both in a list, as below.

Here the first model's answer is blank and rejected by a response handler, the second model fails, and the third answers. The answering response lists both attempts it moved on from, and the rejected response's tokens count in the run's usage:

```python {title="model_fallback_mixed_policy.py"}
from pydantic_ai import Agent, ModelAPIError, ModelMessage, ModelResponse, TextPart
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.exceptions import ContentFilterError, ModelEmptyResponseError, OutputTokenLimitExceeded
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage


def blank(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart('\n\n')],
        usage=RequestUsage(input_tokens=60, output_tokens=100),
    )


def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelAPIError('second', 'Service unavailable')


def complete(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart('The capital of France is Paris.')],
        usage=RequestUsage(input_tokens=60, output_tokens=8),
    )


def is_blank(response: ModelResponse) -> bool:
    return not response.tool_calls and not (response.text or '').strip()


agent = Agent(
    # These deterministic models stand in for three providers.
    FunctionModel(blank, model_name='primary'),
    capabilities=[
        ModelFallback(
            FunctionModel(unavailable, model_name='second'),
            FunctionModel(complete, model_name='backup'),
            fallback_on=[ModelAPIError, ModelEmptyResponseError, ContentFilterError, OutputTokenLimitExceeded, is_blank],
        )
    ],
)
result = agent.run_sync('What is the capital of France?')
print(result.output)
#> The capital of France is Paris.
print(result.usage)
#> RunUsage(input_tokens=120, output_tokens=108, requests=1)
for attempt in result.response.failed_attempts or []:
    print(attempt.model_name, attempt.outcome, attempt.usage)
    #> primary rejected RequestUsage(input_tokens=60, output_tokens=100)
    #> second error None
```

When every model has failed or been rejected, `ModelFallback` raises [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup] with every exception, plus a [`ResponseRejected`][pydantic_ai.models.fallback.ResponseRejected] counting any rejected responses.

!!! note
    Provider SDKs often retry failed requests themselves before raising, which delays falling back. Set [`ModelSettings['max_retries']`](../retries.md#setting-the-sdk-retry-count-per-request) to `0` on the agent, or on each candidate model but the last. Or add [`RetryOnModelErrors`](retry-on-model-errors.md), which turns the SDK's retries off for you and retries each model in a way you control. As with `FallbackModel`, a candidate's own `settings` apply only to that candidate, and settings on the agent or run apply to every candidate. See [The layers](../retries.md#the-layers) in the retries guide for the full retry map.

A run that reaches its `timeout=` stops with [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut] wherever it is, including in the middle of a candidate's request: the remaining candidates aren't attempted. Likewise, a request that exceeds the run's [usage limits](../agent.md#usage-limits) raises [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded] whatever `fallback_on` says, as another model wouldn't change that.

## Falling back when the provider ends an empty response with an error {#empty-error-responses}

A provider can end a response with a [`finish_reason`][pydantic_ai.messages.ModelResponse.finish_reason] of `'error'` instead of raising an error: Gemini's `MALFORMED_FUNCTION_CALL`, Bedrock's `malformed_model_output` and `malformed_tool_use`, and Mistral's and OpenRouter's `'error'`. When such a response has nothing the agent can act on, no text, tool call or file, only thinking at most, the agent would send the model a retry prompt, which the same model often fails again, or, when the output type allows `None`, accept it as a `None` output. `ModelFallback` moves on to the next model instead. Naming [`ModelEmptyResponseError`][pydantic_ai.exceptions.ModelEmptyResponseError] in `fallback_on`, as the default does, is what turns this on, as `ContentFilterError` does for refusals. Naming `ModelAPIError` alone doesn't.

```python {title="model_fallback_on_empty_error_response.py"}
from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.models.function import AgentInfo, FunctionModel


def malformed(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[], finish_reason='error')


def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('Paris.')])


agent = Agent(
    # Deterministic stand-ins: a model whose provider ends its response with an error, and one that answers.
    FunctionModel(malformed, model_name='failing-stand-in'),
    capabilities=[ModelFallback(FunctionModel(answer, model_name='backup-stand-in'))],
)
result = agent.run_sync('What is the capital of France?')
print(result.output)
#> Paris.
for attempt in result.response.failed_attempts or []:
    print(attempt.model_name, attempt.outcome)
    #> failing-stand-in rejected
```

A few things to know about falling back on empty error responses:

- **A response with text isn't fallen back from.** A `finish_reason='error'` response with text, or a tool call, is handled as it would be without `ModelFallback`: its text can be the run's output.
- **A [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] doesn't fall back on them by default.** Name `ModelEmptyResponseError` in its `fallback_on`, as in `fallback_on=(ModelAPIError, ModelEmptyResponseError)`.
- **Without a fallback, the agent sends the retry prompt**, which uses up the [output retry budget](../retries.md#output-retries), or, when the output type allows `None`, accepts the response as `None`. To retry the same model with backoff instead, add [`RetryOnModelErrors`](retry-on-model-errors.md), which retries these responses by default.
- **When every model returns an empty error response, the run raises.** `ModelFallback` raises [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup] once the chain runs out, where without it the agent would have sent the retry prompt, which often recovers (Gemini's `MALFORMED_FUNCTION_CALL` especially). To retry instead, add [`RetryOnModelErrors`](retry-on-model-errors.md), which resends the request to each model with backoff before falling back. To keep the retry prompt itself, leave `ModelEmptyResponseError` out of `fallback_on`.
- **A [streamed](#streaming) empty error response isn't fallen back from.** Its finish reason is only known once it has been streamed, so it's accepted, without a warning, and the agent sends it the retry prompt, or, when the output type allows `None`, accepts it as `None`.

## Falling back when a model refuses {#refusals}

A model sometimes refuses a request on safety grounds that another model would carry out, as a coding agent can find when a task touches on security. Pydantic AI reports a refusal as a successful response with a [`finish_reason`][pydantic_ai.messages.ModelResponse.finish_reason] of `'content_filter'`, and puts the provider's explanation, where it gives one, in [`provider_details['refusal']`][pydantic_ai.messages.ModelResponse.provider_details]: Anthropic's `stop_reason: 'refusal'` with its `stop_details`, the `refusal` that OpenAI sends in place of content, and Azure's content filter.

`ModelFallback` moves on from a refusal by default, to the next model, which applies its own provider's safety policy. That's the capability doing what you add it for; the agent on its own keeps its content-filter behavior, so without `ModelFallback` an empty refusal raises `ContentFilterError` and one with text is the run's output. It does so whether the response is empty or has partial text: Anthropic [recommends](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback) treating any partial output of a refused response as incomplete, and pointing the retry at a fallback model rather than the same one, which usually refuses again. Naming [`ContentFilterError`][pydantic_ai.exceptions.ContentFilterError] in `fallback_on`, as the default does, is what turns this on: the agent raises that error only after it has accepted a response, too late to fall back from it, so in `fallback_on` it stands for the response it's raised for.

```python {title="model_fallback_on_refusal.py"}
from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.models.function import AgentInfo, FunctionModel


def refuse(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[],
        finish_reason='content_filter',
        provider_details={'finish_reason': 'refusal', 'refusal': "I can't help with that request."},
    )


def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart("The input isn't escaped before it reaches the query; here's the fix.")]
    )


agent = Agent(
    # Deterministic stand-ins: an Anthropic model that refuses, and an OpenAI model that takes over.
    FunctionModel(refuse, model_name='anthropic-stand-in'),
    capabilities=[ModelFallback(FunctionModel(answer, model_name='openai-stand-in'))],
)
result = agent.run_sync('Explain the vulnerability in this code and how to fix it.')
print(result.output)
#> The input isn't escaped before it reaches the query; here's the fix.
for attempt in result.response.failed_attempts or []:
    print(attempt.model_name, attempt.outcome)
    #> anthropic-stand-in rejected
```

A few things to know about falling back on refusals:

- **To have a refusal end the run instead, opt out** with `fallback_on=(ModelAPIError, OutputTokenLimitExceeded)`. An empty refusal then raises `ContentFilterError`, and one with text is the run's output, as without `ModelFallback`; add [`RaiseContentFilterError`](raise-content-filter-error.md) to raise on those too.
- **A [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] doesn't fall back on refusals by default.** Pass it `fallback_on=(ModelAPIError, ContentFilterError)`.
- **It happens per request.** When a model refuses partway through a run, only that request moves to the next model, with the run's message history so far. The responses the first model gave earlier in the run stay in the history. Anthropic recommends staying on the fallback model for the rest of the conversation, which [`sticky=True`](#staying-on-the-model-that-answered) does.
- **Without a fallback, an empty refusal raises `ContentFilterError`.** It's an [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior], not a `ModelAPIError`, and so is a thinking-only refusal. Its message starts with `Content filter triggered.` and then names the reason: `Refusal: '...'` with the text from `provider_details['refusal']` for an OpenAI refusal, or `Finish reason: 'refusal'` for an Anthropic one, whose refusal text is then only in the error's `body`, the serialized response. [`failed_attempts`][pydantic_ai.messages.ModelResponse.failed_attempts] records a refused attempt as `rejected`, without its `provider_details`.
- **A [streamed](#streaming) refusal isn't fallen back from.** It's only known once it has been streamed, so it's accepted, without a warning, and an empty one then raises `ContentFilterError`. To fall back there, catch it and run again with another model, as [shown below](#catching-a-refusal).
- **Some refusals are caused by the prompt.** Anthropic's `reasoning_extraction` refusals come from prompts or tool schemas that ask the model to put its reasoning in its output, which Anthropic says to change instead (see [Refusals on repeated prompts](../models/anthropic.md#refusals-on-repeated-prompts)). Falling back to another provider still works for them.

### Catching a refusal yourself {#catching-a-refusal}

Without `ModelFallback`, or on a streamed run, catch `ContentFilterError` and run again with another model. To keep the work the run had done, such as tool calls, wrap it in [`capture_run_messages`][pydantic_ai.capture_run_messages] and pass the captured messages as `message_history`, leaving out the last one, the refused response:

```python {title="catch_content_filter_error.py"}
from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelResponse,
    TextPart,
    capture_run_messages,
)
from pydantic_ai.exceptions import ContentFilterError
from pydantic_ai.models.function import AgentInfo, FunctionModel


def refuse(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[],
        finish_reason='content_filter',
        provider_details={
            'finish_reason': 'refusal',
            'refusal_category': 'reasoning_extraction',
        },
    )


def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('Here is the review.')])


primary = FunctionModel(refuse, model_name='primary')
backup = FunctionModel(answer, model_name='backup')
agent = Agent(primary)

def review(prompt: str) -> str:
    with capture_run_messages() as messages:
        try:
            return agent.run_sync(prompt).output
        except ContentFilterError:
            pass
    return agent.run_sync(message_history=messages[:-1], model=backup).output  # (1)!


print(review('Review this transcript.'))
#> Here is the review.
```

1. This run starts outside the `capture_run_messages` block, since within one block `messages` holds only the first run's messages. `messages[:-1]` leaves out the refused response.

See [Recovering a failed run's messages](../agent.md#recovering-a-failed-run) for more.

## Falling back when the output is cut off {#token-limit}

A response that reaches the [`max_tokens`][pydantic_ai.settings.ModelSettings.max_tokens] model setting, or the model's own output limit, is cut off, with a [`finish_reason`][pydantic_ai.messages.ModelResponse.finish_reason] of `'length'`. Models differ in how much they write for the same request, so another one may answer within the limit. `ModelFallback` moves on from a cut-off response by default, because without it a cut-off text answer is [the run's output](../output.md#truncated-output) and looks complete. Naming [`OutputTokenLimitExceeded`][pydantic_ai.exceptions.OutputTokenLimitExceeded] in `fallback_on`, as the default does, is what turns this on, as `ContentFilterError` does for refusals.

```python {title="model_fallback_on_token_limit.py"}
from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.models.function import AgentInfo, FunctionModel


def cut_off(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('The three largest cities are Tokyo, Delhi and')], finish_reason='length')


def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('Tokyo, Delhi and Shanghai.')])


agent = Agent(
    # Deterministic stand-ins: a verbose model that runs out of tokens, and a terser one that takes over.
    FunctionModel(cut_off, model_name='verbose-stand-in'),
    capabilities=[ModelFallback(FunctionModel(answer, model_name='terse-stand-in'))],
)
result = agent.run_sync('Name the three largest cities.', model_settings={'max_tokens': 10})
print(result.output)
#> Tokyo, Delhi and Shanghai.
for attempt in result.response.failed_attempts or []:
    print(attempt.model_name, attempt.outcome)
    #> verbose-stand-in rejected
```

A few things to know about falling back on cut-off responses:

- **To accept cut-off responses instead, opt out** with `fallback_on=(ModelAPIError, ModelEmptyResponseError, ContentFilterError)`, for instance when `max_tokens` is a deliberate cap on the answer's length, or you check `result.response.finish_reason` yourself. Cut-off text is then the run's output, as without `ModelFallback`.
- **Every cut-off response falls back**, whatever it holds: text, which the agent can't tell from a complete answer, structured output or tool call arguments that may fail validation, and the rare one whose output is complete but still reached the limit, such as tool calls that all parse. A response that reached the limit is one the model didn't finish, the way a refusal's partial output is one the provider says to discard.
- **When every model is cut off, the run raises.** `ModelFallback` raises [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup], where without it the last cut-off text would have been the output. Raise `max_tokens` if that happens often.
- **A [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] doesn't fall back on cut-off responses by default.** Name `OutputTokenLimitExceeded` in its `fallback_on`.
- **A [streamed](#streaming) cut-off response isn't fallen back from.** Its finish reason is only known once it has been streamed, so it's accepted, without a warning, and the agent then handles it [as it would](../output.md#truncated-output) without `ModelFallback`.
- **`IncompleteToolCall` doesn't stand for cut-off responses.** It's the `OutputTokenLimitExceeded` the agent raises for a tool call whose arguments were cut off; name `OutputTokenLimitExceeded` itself.

## Falling back when a model would ignore a setting {#unsupported-settings}

A model that doesn't support a setting the request relies on, such as `stop_sequences` or `parallel_tool_calls=False`, ignores it and emits an [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] (tuning knobs like `temperature` are ignored silently). Settings chosen for one model then go to a fallback model that sends the request without them. To move on from such a model instead, name the warning in `fallback_on`:

```python {title="model_fallback_on_unsupported_setting.py"}
from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart, UnsupportedSettingWarning
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.exceptions import ContentFilterError, ModelAPIError, OutputTokenLimitExceeded
from pydantic_ai.models.function import AgentInfo, FunctionModel


class NoStopSequences(FunctionModel):
    # Stands in for a model that doesn't support `stop_sequences`.
    unsupported_settings = frozenset({'stop_sequences'})


def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('Paris')])


agent = Agent(
    NoStopSequences(answer, model_name='primary'),
    capabilities=[
        ModelFallback(
            FunctionModel(answer, model_name='backup'),
            fallback_on=(ModelAPIError, ContentFilterError, OutputTokenLimitExceeded, UnsupportedSettingWarning),
        )
    ],
)
result = agent.run_sync('What is the capital of France?', model_settings={'stop_sequences': ['\n']})
print(result.response.model_name)
#> backup
for attempt in result.response.failed_attempts or []:
    print(attempt.model_name, attempt.outcome)
    #> primary error
```

A few things to know about falling back on settings a model would ignore:

- **Nothing is sent.** The model raises the warning as the attempt's error instead of emitting it, before the request goes out, so it's recorded in [`failed_attempts`][pydantic_ai.messages.ModelResponse.failed_attempts] as an `error` and costs nothing.
- **When every model would ignore a setting, the run raises** a [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup] of the warnings.
- **Put a setting only some candidates honor on their own `settings`.** Settings on the agent or run reach every candidate, so a guarantee setting like `max_retries` with a Bedrock or xAI model in the chain makes every request skip that model. Put it on the `settings` of the candidates that honor it, so it only goes where it's honored.
- **A nested `FallbackModel` is moved on from as a whole** when its own `fallback_on` doesn't name the warning, even if a later model in it honors the setting.
- **Only `UnsupportedSettingWarning` itself turns this on.** A supertype like `Exception` doesn't, and a subclass raises a `UserError`. [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] takes it the same way.
- **Under [durable execution](#durable-execution)**, the warning is raised inside the model's durable unit. On [Temporal](../harness/temporal.md) it crosses the activity boundary as itself, and the activity isn't retried, since the same model would raise it again. On [DBOS](../harness/dbos.md), [Prefect](../harness/prefect.md), [Absurd](../harness/absurd.md), [pgtask](../harness/pgtask.md) and [AWS Lambda](../harness/aws-lambda.md), the step runs in the same process and the warning reaches `ModelFallback` directly. On [Azure Durable Task](../harness/azure-durable-task.md) it arrives as `durabletask.task.TaskFailedError`, and on [Render Workflows](../harness/render-workflows.md) as `render.client.errors.TaskRunError` with only the message, so `ModelFallback` can't match it there, as with a `ModelAPIError` today.
- **Outside Temporal, a step or task retry policy retries the attempt first**, like one you've configured or Lambda's default one, before the warning reaches `ModelFallback`. That costs time but sends nothing.

## In agent specs {#agent-specs}

`ModelFallback` can be declared in an [agent spec](../agent-spec.md), with its models as a list of model names:

```yaml {title="fallback_agent.yaml" test="skip"}
model: {{ openai:medium }}
capabilities:
  - ModelFallback: [{{ anthropic:medium }}]
```

As in Python, the spec's `model:` is attempted first, and a spec without one uses the first of `ModelFallback`'s models for the first attempt.

To choose when to fall back, give the models and `fallback_on` as keyword arguments. In a spec, `fallback_on` takes the names of [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] and its subclasses in [`pydantic_ai.exceptions`][pydantic_ai.exceptions], such as [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError] and [`ModelUnavailableError`][pydantic_ai.exceptions.ModelUnavailableError], [`ContentFilterError`][pydantic_ai.exceptions.ContentFilterError], [`OutputTokenLimitExceeded`][pydantic_ai.exceptions.OutputTokenLimitExceeded] and [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] (see [Falling back when a model would ignore a setting](#unsupported-settings)). Exception and response handlers can only be passed in Python:

```yaml {title="fallback_on_agent.yaml" test="skip"}
model: {{ openai:medium }}
capabilities:
  - ModelFallback:
      models: [{{ anthropic:medium }}, {{ google:medium }}]
      fallback_on: [ModelRateLimitError, ModelUnavailableError]
```

A spec can also set [`sticky: true`](#staying-on-the-model-that-answered) and [`passes`, `initial_delay` and `max_delay`](#going-through-the-chain-again) the same way.

Model names are resolved when they're attempted, like those passed to `ModelFallback(...)`, so a spec can also list model IDs of your own that a [`ResolveModelId`](resolve-model-id.md) capability resolves, passed to [`Agent.from_spec()`][pydantic_ai.agent.Agent.from_spec] or [`Agent.from_file()`][pydantic_ai.agent.Agent.from_file] with `capabilities=`.

## How attempts work

Each model attempted is an *attempt* within the same request step, not a new step:

- `before_model_request` and `wrap_model_request` run once per step, and the model never sees a retry prompt.
- [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request] runs again for every attempt, with `request_context.model` set to the model about to serve it. [`RunContext.model`][pydantic_ai.tools.RunContext.model] stays the model selected for the step, so a hook that depends on the serving model, its [profile](../models/overview.md#inspecting-a-models-profile) or its context window reads `request_context.model`. The model's own message preparation and token counting are redone for each candidate, and so is any preparation a capability does in `prepare_model_request`, rather than inherited from the previous one. The built-in compaction capabilities, including the Harness ones, still run in `before_model_request` for now, so they decide once per step for the step's model, and every candidate inherits that decision. A capability's [`compact_history`](compaction.md#the-compaction-hook) hook runs per attempt instead, for the candidate serving it. See [Retrying and falling back](custom.md#model-request-attempts).
- Instructions and model settings are resolved again for each model after the first, with that model as `ctx.model`: the agent's and capabilities' [instructions](../agent.md#instructions), including [`get_instructions`][pydantic_ai.capabilities.AbstractCapability.get_instructions] functions, and [`model_settings`](../agent.md#model-run-settings) and [`get_model_settings`][pydantic_ai.capabilities.AbstractCapability.get_model_settings] callables. So each model is sent the instructions and settings it would be sent on its own, and the request recorded in message history has the instructions and settings of the model that answered. Settings a `before_model_request` hook changed still apply on top. Instruction parts a `before_model_request` hook changed are sent to every model as the hook left them. Other hooks, and the run's tools, see the step's model as `ctx.model`. See [Instructions for each model](#instructions-for-each-model).
- A [native tool factory](../native-tools.md#dynamic-configuration) is called again for each model after the first, with that model as `ctx.model`, so each model is sent the native tools it would be sent on its own, and a [provider-adaptive tool](overview.md#provider-adaptive-tools)'s local fallback is offered to a model its native tool doesn't apply to. A native tool a `before_model_request` hook removed stays removed.
- `after_model_request` hooks of capabilities outside `ModelFallback` only ever see the response that was accepted. `ModelFallback` is positioned innermost, so it judges a response before them.
- `usage.requests` counts the step once, so [`UsageLimits.request_limit`][pydantic_ai.usage.UsageLimits.request_limit] bounds how many steps the agent takes rather than how many models it tried. The tokens and cost of every attempt that produced a response, including rejected ones, are counted in the run's usage and checked against token and cost limits before the next attempt.

## Instructions for each model

Instructions and model settings that depend on the model can read it from `ctx.model`. `ModelFallback` resolves them again for each model it moves on to, and with [`sticky=True`](#staying-on-the-model-that-answered) for the model a conversation stays on. That way, a model a request falls back to is sent its own instructions and settings, not the first model's:

```python {title="model_fallback_instructions.py"}
from dataclasses import dataclass
from typing import Any

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, RunContext, TextPart
from pydantic_ai.capabilities import AbstractCapability, ModelFallback
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings


@dataclass
class PerModelTuning(AbstractCapability[Any]):
    def get_instructions(self):
        def instructions(ctx: RunContext[Any]) -> str:
            if ctx.model.model_name == 'backup':
                return 'Answer in one word.'
            return 'Answer briefly.'

        return instructions

    def get_model_settings(self):
        def settings(ctx: RunContext[Any]) -> ModelSettings:
            return {'temperature': 0.0 if ctx.model.model_name == 'backup' else 0.7}

        return settings


def primary_response(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelAPIError(model_name='primary', message='Overloaded')


def backup_response(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    temperature = (info.model_settings or {}).get('temperature')
    return ModelResponse(parts=[TextPart(f'{info.instructions} (temperature {temperature})')])


# These deterministic responses stand in for calls to a primary model that's down and a backup model.
primary = FunctionModel(primary_response, model_name='primary')
backup = FunctionModel(backup_response, model_name='backup')

agent = Agent(primary, capabilities=[PerModelTuning(), ModelFallback(backup)])

result = agent.run_sync('What is the capital of France?')
print(result.output)
#> Answer in one word. (temperature 0.0)
request = result.all_messages()[0]
assert isinstance(request, ModelRequest)
print(request.instructions)
#> Answer in one word.
```

A line that only some models need goes in its own block, empty for the other models, with the default [`on_change='rewrite'`][pydantic_ai.messages.InstructionPart.on_change]: after a switch, the new model gets exactly the instructions a fresh run on it would, with or without the line. Text that differs between models is best appended with `on_change='append'` instead, so the new model sees the earlier model's text and then its own. [`ModelInstructions`](model-instructions.md#when-the-conversation-moves-to-another-model) does both: it appends a change, and drops the block for a model it has no text for. See [Instructions for specific models](../agent.md#model-specific-instructions).

Only the instructions and model settings are resolved again: a toolset from [`get_toolset`][pydantic_ai.capabilities.AbstractCapability.get_toolset], `before_model_request` and `wrap_model_request` hooks, and the tools the model calls see the model selected for the step as `ctx.model`. Toolsets' instructions, like an MCP server's, are resolved once per step too, so an attempt doesn't ask a toolset for them again under durable execution. The instructions of [deferred capabilities][pydantic_ai.capabilities.AbstractCapability.defer_loading] the model has loaded, which are delivered through message history, are also resolved once per step. An agent or capability instruction function that makes a [durable call](../durable_execution/overview.md) runs again for each model after the first, and so makes that call again. A suspended response that's [continued](#continuing-suspended-responses) keeps the instructions it was sent.

## Failed attempts and telemetry

Failed attempts are recorded the same way [`FallbackModel` records them](../models/overview.md#failed-attempts-and-usage). The response that answers lists every attempt `ModelFallback` moved on from in [`failed_attempts`][pydantic_ai.messages.ModelResponse.failed_attempts], along with any attempt [`RetryOnModelErrors`](retry-on-model-errors.md) retried, which has a [`kind`][pydantic_ai.messages.ModelRequestAttempt.kind] of `'retry'` rather than `'fallback'`, and when every model fails, the [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup] lists them in `attempts`. A rejected response's tokens and cost are counted once, in the run's [`RunUsage`][pydantic_ai.usage.RunUsage], whichever of the two you use.

When the agent is [instrumented](../logfire.md), the model request (`chat`) span is named after the model that answered and describes it, with its usage. Each failed attempt gets its own `model request attempt <model name>` child span with an ERROR status: an error is recorded on it as an exception, and a rejected response carries its usage, cost and finish reason. The span names the model it tried in its `gen_ai.request.model` and `gen_ai.provider.name` attributes, and its zero-based position among the request's attempts in `pydantic_ai.model_request.attempt`. When every model fails, the `chat` span is named after the last model attempted. See [Failed attempts and usage](../models/overview.md#failed-attempts-and-usage) for how these spans relate to the ones the tried model opens itself.

## Streaming

A streamed request falls back if it fails before any output reaches you: `ModelFallback` waits for each candidate's stream to produce its first event before handing it over, so a connection error, an error status, or an error the provider reports right after accepting the request (like an overload) can still be handled. The first event is then replayed, so you see the same stream. Once output has been streamed, a failure is raised to you rather than retried. `FallbackModel` streams the same way.

Response handlers judge a streamed response once it has streamed to the end. One they reject has already reached you, so the stream then reports a [`ModelResponseRejectedEvent`](../agent.md#rejected-responses) and streams the next model's response after it, in the same request step. A response you stop reading before it ends, cancel, or read with [`agent.run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream], which hands out its result at the first attempt's final result, is accepted as is, with a `UserWarning`. `FallbackModel` still accepts a streamed response without its response handlers, with the same warning. A streamed [refusal](#refusals), [cut-off response](#token-limit) or [empty error response](#empty-error-responses) is accepted too, as it would be without `ModelFallback`: only response handlers judge a streamed response. A request is streamed whenever something consumes the run's events: [`agent.run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream], [`agent.run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] (which the [UI adapters](../ui/overview.md) use), [`agent.iter()`][pydantic_ai.agent.Agent.iter] with `node.stream()`, and [`agent.run()`][pydantic_ai.agent.AbstractAgent.run] or [`agent.run_sync()`][pydantic_ai.agent.AbstractAgent.run_sync] with an `event_stream_handler`, an [`agent.on_event`][pydantic_ai.agent.Agent.on_event] listener, or a capability that reacts to events. A capability of your own can reject a streamed response you read to the end the same way, by raising [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest] from `after_model_request`. Unlike `ModelFallback`, it isn't told whether you stopped reading the stream, cancelled it or read it with `run_stream()`: raised for such a response, `RetryModelRequest` raises a [`UserError`][pydantic_ai.exceptions.UserError]. See [Retrying and falling back](custom.md#model-request-attempts).

## Staying on the model that answered

By default, every request step starts the chain from the model selected for it, so a conversation that fell back goes back to the first model at its next step. With `sticky=True`, it keeps using the candidate that answered instead. That keeps hitting the same provider's prompt cache, and doesn't make every step wait on a model that's failing:

```python {title="model_fallback_sticky.py"}
from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.models.function import AgentInfo, FunctionModel


def primary_response(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    raise ModelAPIError(model_name='primary', message='Overloaded')


def backup_response(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('Paris')])


# These deterministic responses stand in for calls to a primary model that's down and a backup model.
primary = FunctionModel(primary_response, model_name='primary')
backup = FunctionModel(backup_response, model_name='backup')

agent = Agent(primary, capabilities=[ModelFallback(backup, sticky=True)])

result = agent.run_sync('What is the capital of France?')
print([attempt.model_name for attempt in result.response.failed_attempts or []])
#> ['primary']
result = agent.run_sync('Are you sure?', message_history=result.all_messages())
print(result.response.model_name, result.response.failed_attempts)
#> backup None
```

The second run goes straight to the backup model. Every response records the model that served it as [`model_id`][pydantic_ai.messages.ModelResponse.model_id], and the attempts that failed before it as [`failed_attempts`][pydantic_ai.messages.ModelResponse.failed_attempts], so this holds for any later run that continues the conversation, in this process or another. Only a fallback makes a conversation sticky: an answer from a candidate you picked for one run, with `agent.run(model=...)`, doesn't change which model later runs start from, whether it came on the first attempt or after attempts of `kind='retry'`, like those `RetryOnModelErrors` makes. The conversation stays on the candidate it fell back to until it fails. The chain then moves on to the models after it, and comes back around to the step's own model and the models before it, so no model the chain would have attempted is left out. Once the step's own model answers, the conversation starts from it again.

`sticky` only replaces the agent's default model: a model passed to `agent.run(model=...)` or [`Agent.override`][pydantic_ai.agent.Agent.override], or selected by a capability such as [`SelectModel`](select-model.md), is still attempted first. A recorded candidate that's no longer among `ModelFallback`'s models is ignored.

`sticky` keeps one conversation off a failing model. To keep every conversation off it until it has had time to recover, write a capability like the [circuit breaker](custom.md#circuit-breaker) example.

## Going through the chain again

By default, a request every model in the chain failed raises a [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup] straight away. When the models are likely to come back soon, as when several providers are overloaded at the same moment, set `passes` to go through the whole chain again after a wait, starting over from the model the first pass started with:

```python {title="model_fallback_passes.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFallback

# Try both models, and if both fail with a transient error, try both again after up to a second, then up to two.
agent = Agent('{{ openai:medium }}', capabilities=[ModelFallback('{{ anthropic:medium }}', passes=3)])
```

`passes` counts the first time through, so the default `1` never starts over. Another pass is only worth it if waiting may fix what went wrong, so one is only started when at least one model in the pass that failed raised one of the errors [`TRANSIENT_MODEL_ERRORS`][pydantic_ai.capabilities.TRANSIENT_MODEL_ERRORS] lists: a rate limit, an unavailable or overloaded model, a server error or a connection error, unless the provider said retrying won't help. A pass that failed only on errors like an authentication error or a refusal, or on responses `fallback_on` rejected, would fail the same way again, so its `FallbackExceptionGroup` is raised straight away. The wait before the second pass is `initial_delay` seconds (1 by default), doubled for each pass after it up to `max_delay` (30 by default), with a random part of up to half of it taken off, so that runs failing at the same moment don't all try again at the same moment too. When a model in the pass that failed asked to wait longer in its error's [`retry_after`][pydantic_ai.exceptions.ModelAPIError.retry_after], the shortest such wait is used instead, so the model that recovers first is tried again as soon as it can. A model that failed without a `retry_after` may have recovered by the end of the backoff, so when one did, the backoff alone is waited. As with [`RetryOnModelErrors`](retry-on-model-errors.md), a `retry_after` above `max_delay` is left out: that model can't recover in time, but another one in the pass may, and no pass is started when every model that may recover asked for more than `max_delay`. No pass is started either when its wait would end after the run's [`timeout=`](../timeouts.md#bounding-a-whole-run), and the run's [usage limits](../agent.md#usage-limits) are checked before every attempt in every pass, as they are within one.

Each pass goes through the chain as the first one did, falling back on what `fallback_on` matches, with [`RetryOnModelErrors`](retry-on-model-errors.md)'s retries of each model within the pass. All the attempts are attempts within the same request step, so the response that answers lists those of every earlier pass in [`failed_attempts`][pydantic_ai.messages.ModelResponse.failed_attempts], each with a [`kind`][pydantic_ai.messages.ModelRequestAttempt.kind] of `'fallback'`. When the last pass fails too, the `FallbackExceptionGroup` holds the errors of every pass and lists all their attempts. The agent attempts a request at most 100 times across all models and passes, after which it raises a [`UserError`][pydantic_ai.exceptions.UserError].

Prefer `RetryOnModelErrors` to retry one model that's briefly unavailable: another pass also tries every other model again first. Reach for `passes` when every model in the chain can fail at once, and the run is worth waiting for rather than failing.

## Continuing suspended responses

Some providers suspend a response and continue it on a later request, like Anthropic's `pause_turn` or OpenAI's background mode. Every response records the model that served it as [`model_id`][pydantic_ai.messages.ModelResponse.model_id], so when a later run resumes a suspended response one of `ModelFallback`'s models started, the continuation goes to that model rather than to the first model in the chain. A suspended response started by a model outside the chain is continued by the step's model, as without `ModelFallback`. Response handlers judge the continued response like any other. If that continuation fails or is rejected, the suspended response is dropped and the turn is generated again by the next model in the chain after the one it was pinned to, as it would have been had the response failed in the run that started it. The chain doesn't start over: with [batching](../batch.md), the first model would only accept a new batch, and the request would never reach the models after it. A rejected response the provider is still working on, like a batch request that hasn't finished, has its job cancelled.

## Request deadlines

A [`request_timeout`](../timeouts.md#model-request-deadlines) in the model settings bounds each model's attempt as a whole, across the provider SDK's own retries: each model `ModelFallback` tries gets a fresh deadline, and the [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout] it raises when the deadline passes moves on to the next model by default. A model's own `settings` can set a different `request_timeout` or `first_event_timeout` for it, which applies only when neither the agent nor the run sets one, as those take precedence.

On a streamed request, [`first_event_timeout`](../timeouts.md#waiting-for-the-first-event) also bounds each model's wait for its first output, and whichever deadline passes first applies: a model that hasn't started streaming in time raises `ModelRequestTimeout` too, and `ModelFallback` moves on to the next model, which gets a fresh deadline. Once a response has started, the setting no longer applies, so a long response isn't cut off.

## Batching

With [`BatchModelRequests`](../batch.md), every attempt is batched with the model that serves it, so when the first model's batch request fails, the request goes into a batch on the next model. Batching submits a request again itself after a transient failure, so `ModelFallback` only sees a batch failure once resubmitting is used up, or one resubmitting wouldn't fix.

## Durable execution

Under a [durability capability](../durable_execution/overview.md), each attempt is a durable model operation of its own: on [Temporal](../harness/temporal.md), an activity per model tried. The activity's retry policy retries a failed request before the error reaches `ModelFallback`'s `fallback_on`, and Temporal's default retry policy retries without limit: set `maximum_attempts` in the retry policy of `TemporalDurability`'s [`model_activity_config`](../harness/temporal.md#activity-configuration) so that a failing model doesn't hold up the fallback. Each model's `request_timeout` deadline runs as a durable timer around its own activity. Its `first_event_timeout` deadline runs inside the activity, which is what sees the stream's events, so the `ModelRequestTimeout` it raises fails the activity there. `ModelRequestTimeout` is in [`non_retryable_model_errors`](../harness/temporal.md#activity-retries) by default, so the activity isn't retried and `ModelFallback` moves on to the next model straight away. So are a rejected request and an exhausted quota.

The wait before [another pass through the chain](#going-through-the-chain-again) is a durable timer on Temporal and a durable sleep on DBOS, which a replay waits out the same way. On Prefect and the Pydantic AI Harness engines, it's a plain sleep in the process for now, which a recovered run waits out again. Whether a pass starts at all depends on the time left before the run's `timeout=`: on DBOS, a recovered workflow reads that from the current clock, so after a long outage it can stop where the original run would have started another pass. On Temporal, an activity's retry policy retries a failed attempt within a pass, before the model counts as failed for that pass: a pass only moves on once each model's activity has given up.

A streamed request is consumed inside its durable unit, where its events reach a durability capability's `event_stream_handler`, so a stream that fails after producing output there is raised rather than fallen back from, as outside durable execution, and what it produced counts towards the run's usage. A streamed response the response handlers reject is judged in workflow code once its durable unit has finished, so the `event_stream_handler` gets the rejected response's events, then the `ModelResponseRejectedEvent`, then the next model's events from its own durable unit.

The exception and response handlers in `fallback_on` run in workflow code, not in the model's durable operation, as they decide which model is tried next. When Temporal replays a workflow, they run again over the recorded errors and responses, so keep them deterministic and free of I/O. To log from one on Temporal, use `workflow.logger`, which skips records while the workflow is replaying; move other I/O into a [durable capability operation](custom.md#durable-capability-operations).

A model `ModelFallback` moves to is rebuilt for its activity like any model a run uses: a model name string is built on the worker, and a model instance must be registered with the durability capability's `models`, then given to `ModelFallback` by that name:

```python {title="model_fallback_temporal.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

backup = AnthropicModel('{{ anthropic:medium.name }}', provider=AnthropicProvider(api_key='...'))

agent = Agent(
    '{{ openai:medium }}',
    name='resilient_agent',
    capabilities=[
        ModelFallback('backup'),
        TemporalDurability(models={'backup': backup}),
    ],
)
```

Instructions and model settings are resolved again for each model a step falls back to (see [Instructions for each model](#instructions-for-each-model)):

!!! warning "Upgrading with runs in flight"
    Resolving instructions and settings again for a fallback attempt changes what a run records once it falls back. Before upgrading, let in-flight runs finish, or deploy the upgrade as a new version:

    - A run recorded before the upgrade that already fell back, and whose instructions make a durable call, schedules a durable unit on replay that its history doesn't have. That's a nondeterminism error on Temporal, Azure and Render, a `DBOSUnexpectedStepError` on DBOS, and shifted `#n` step names on Lambda, Absurd and pgtask.
    - On Prefect, a flow run retried across the upgrade whose fallback attempt now gets different instructions or settings misses the model request's task cache and sends that request again. Every later attempt misses once after upgrading in the same way, since its task key now includes the attempt number, so it sends that request again; see [Model request cache keys for later attempts changed](../harness/prefect.md#caching-and-idempotency).

A `FallbackModel` instead runs its whole chain inside one activity, along with the deadlines it gives each model, and when every model fails, its [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup] reaches the workflow without the attempts it lists, so the usage of the responses it rejected isn't recorded.

## Migrating from `FallbackModel`

`ModelFallback` is the recommended way to fall back to other models inside an agent. [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] isn't deprecated and doesn't warn: like [`InstrumentedModel`][pydantic_ai.models.instrumented.InstrumentedModel] next to the [`Instrumentation`](instrumentation.md) capability, it remains the way to fall back with [direct model requests](../direct.md) or a standalone [`Model`][pydantic_ai.models.Model], outside an agent.

To move an agent to the capability, keep the first model as the agent's model and pass the rest, with the same `fallback_on`, to `ModelFallback`:

```python {title="model_fallback_migration.py" test="skip - before/after fragment: primary, backup and is_blank are placeholders" lint="skip"}
# Before
agent = Agent(FallbackModel(primary, backup, fallback_on=[ModelAPIError, is_blank]))

# After
agent = Agent(primary, capabilities=[ModelFallback(backup, fallback_on=[ModelAPIError, is_blank])])
```

Everything a `FallbackModel` does carries over:

- `fallback_on` takes the same exception types, exception handlers and response handlers, mixed in a list, sync or async.
- Each model keeps its own `settings`, and settings on the agent or run apply to every model.
- The answering response lists the attempts moved on from in [`failed_attempts`][pydantic_ai.messages.ModelResponse.failed_attempts], and when every model fails, [`FallbackExceptionGroup.attempts`][pydantic_ai.exceptions.FallbackExceptionGroup] lists them.
- A rejected response's tokens and cost count in the run's usage and towards its limits, also when the run is cancelled, times out or ends on an error `fallback_on` doesn't cover.
- Each model gets fresh `request_timeout` and `first_event_timeout` deadlines.
- A stream that fails before any output falls back, and response handlers don't apply to a streamed response.
- A suspended response is continued on the model that started it.
- The same spans: a `chat` span for the model that answered, and a `model request attempt` span for each attempt moved on from.

Behavior differences:

- **Empty error responses, refusals and cut-off responses fall back by default.** `ModelFallback`'s default `fallback_on` is `(ModelAPIError, ModelEmptyResponseError, ContentFilterError, OutputTokenLimitExceeded)`, so it moves on when the provider [ends an empty response with an error](#empty-error-responses), a model [refuses](#refusals) or its [output is cut off](#token-limit); `FallbackModel`'s is `(ModelAPIError,)`. Pass `fallback_on=(ModelAPIError,)` to keep `FallbackModel`'s behavior.

And a few things only the capability can do:

- [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request] runs for each model, so hooks see the model that will serve the request, its profile and context window, and prepare the request for it. The model's own message preparation and token counting are redone for each model too, so [`count_tokens_before_request`][pydantic_ai.usage.UsageLimits.count_tokens_before_request] works. A count that fails with a [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] moves on to the next model like a failed request does, including when the count endpoint rejects something the request itself would have accepted.
- A [native tool factory](../native-tools.md#dynamic-configuration) sees the model each attempt is at as `ctx.model`, where under a `FallbackModel` it sees the `FallbackModel` itself.
- The chain starts from the model selected for the step, so it composes with `agent.run(model=...)` and [`SelectModel`](select-model.md).
- Under [durable execution](#durable-execution), each attempt is a durable model operation of its own.
- With [batching](#batching), each attempt goes into a batch on its own model.
- A failed or rejected continuation of a resumed suspended response moves on to the next model rather than starting the chain over.
