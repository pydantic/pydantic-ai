---
description: "Debug Pydantic AI agent runs and fix common errors involving event loops, API keys, missing provider prefixes, upgrades, model profiles, provider requests, retries, message history, and durable execution."
---

# Troubleshooting

This page starts with how to debug an agent run, whether it raised an error or finished but did the wrong thing. It then lists common errors, headed by the error message where one exists. If your problem isn't covered here or elsewhere in the documentation, ask in the [Pydantic Slack](help.md) or create an issue on [GitHub](https://github.com/pydantic/pydantic-ai/issues).

## Debugging an agent

If the run raised an error, search this page for its message first. If it isn't listed, the steps below show which model request or tool call failed and what led up to it.

Many agent problems don't raise an error at all. The run finishes, but the agent called the wrong tool, ignored an instruction, looped, or gave a worse answer than you expected. For this kind of misbehaviour, the cause is often in what the model was sent. Tool bugs, provider errors and lifecycle errors need their own investigation. The same process works when you hand the problem to a coding agent: "find out why my agent does X" goes much faster when the agent can read the run.

### Look at what the model saw

1. **Reproduce it in one run.** Use the same prompt, `message_history`, dependencies, model and settings. A problem that only shows up in a long conversation usually needs that history.
2. **Record the run.** With [Pydantic Logfire](logfire.md), `logfire.configure()` and `logfire.instrument_pydantic_ai()` record every run as a trace. Each model request span carries the instructions (`gen_ai.system_instructions`), the messages as sent (`gen_ai.input.messages`, only the current request with `include_message_history=False`), the tool definitions with their descriptions and schemas (`gen_ai.tool.definitions`), the response and its token usage. Message and tool content depends on `include_content`, and prepared request parameters depend on `include_model_request_parameters`. Each tool call gets a span with its arguments and result, and the agent run span has the whole history (`pydantic_ai.all_messages`). Your coding agent can query these traces itself through the [Logfire MCP server](https://pydantic.dev/docs/logfire/guides/mcp-server/), and the [free tier](logfire.md#local-development) is enough for local debugging. The instrumentation is plain OpenTelemetry, so the same spans can go to [any OpenTelemetry backend](logfire.md#using-opentelemetry) instead.
3. **Without a backend**, read the messages: [`result.all_messages()`][pydantic_ai.agent.AgentRunResult.all_messages] after the run, or [`capture_run_messages()`][pydantic_ai.capture_run_messages] when the run raises (see [Model errors](agent.md#model-errors)). Each [`ModelRequest`][pydantic_ai.messages.ModelRequest] carries the instructions it was sent with, but not the tool definitions.
4. **Read the run in order.** Check the instructions and tool descriptions first: are they what you meant, and do they mention the tool you expected? Then, for each response, check which tools the model called and with what arguments, what each tool returned, and whether any tool retry ([`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] with `outcome='retried'`) or [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart] sent an error back to the model. Last, check [`model_name`][pydantic_ai.messages.ModelResponse.model_name] on each response, the usage, and where the run stopped.
5. **Pin it down in a test.** Write the responses you recorded into a test function and use it with [`FunctionModel`][pydantic_ai.models.function.FunctionModel]. This checks your tools, validators and history processing without calling a model. [`Agent.override()`][pydantic_ai.agent.Agent.override] swaps the model, dependencies or toolsets for the test. See [Unit testing](testing.md). To check that a prompt or tool description change helps across many inputs, not just the one you looked at, use [Pydantic Evals](evals.md).

### Where the cause usually is

- **The model ignores an instruction or picks the wrong tool.** Read the instructions and tool definitions as sent. A tool's description comes from its [docstring](tools.md#docstrings), and its parameter descriptions from the docstring's arguments section; dynamic instructions and capabilities can add text you didn't write yourself.
- **A tool is never called.** Check whether it was offered at all: it's missing from `gen_ai.tool.definitions` when a [`prepare` function](tools-advanced.md#tool-prepare) or [`PrepareTools`](capabilities/prepare-tools.md) returned `None` for it, or when it belongs to an [on-demand capability](capabilities/on-demand.md) or [Tool Search](capabilities/tool-search.md) that the model hasn't loaded yet.
- **The answer changed after a validation error.** A failed argument validation, a tool or [output validator](output.md#output-validator-functions) raising [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], or output that doesn't match `output_type` is sent back to the model, which tries again and may take a different route. See [Retries](retries.md).
- **The agent forgets earlier context.** [History processors](message-history.md#processing-message-history) and [compaction](capabilities/compaction.md) replace the history the model sees. Compare `gen_ai.input.messages` on the model request span with the history you passed in.
- **A setting has no effect.** See the next section: some settings are dropped for models that don't support them.
- **Another model answered.** With [`ModelFallback`](capabilities/model-fallback.md) or [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel], the response's `model_name` says which model answered and [`failed_attempts`][pydantic_ai.messages.ModelResponse.failed_attempts] lists the ones that failed before it.
- **The model refuses the task.** A safety refusal is a response with a `'content_filter'` finish reason, and an empty one raises [`ContentFilterError`][pydantic_ai.exceptions.ContentFilterError]. To have another model take over, see [Falling back when a model refuses](capabilities/model-fallback.md#refusals).
- **The answer is cut off.** A response that reached the `max_tokens` limit has a `'length'` finish reason. When it has no usable output, it raises [`OutputTokenLimitExceeded`][pydantic_ai.exceptions.OutputTokenLimitExceeded]. To have another model take over, see [Falling back when the output is cut off](capabilities/model-fallback.md#token-limit).
- **A request is sent many more times than expected, or a fallback is slow to start.** The transport, the provider SDK and a durable execution engine can each retry the same request, and their attempts multiply. See [Choosing one retry owner](retries.md#choosing-one-retry-owner).
- **The run stops early.** A [usage limit](agent.md#usage-limits) raises [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded]; a tool that needs approval or is deferred ends the run with [`DeferredToolRequests`](deferred-tools.md) as its output.

### Failures that raise no error

These conditions do not raise an exception. Each appears in a different place: a deferred request is the run output, unavailable cost is `None` on [`RunUsage`][pydantic_ai.usage.RunUsage], and fallback attempts are on [`ModelResponse.failed_attempts`][pydantic_ai.messages.ModelResponse.failed_attempts].

- **`thinking` is dropped for a model whose profile doesn't support it.** The unified [`thinking`](capabilities/thinking.md) setting is only passed on when the model's profile sets `supports_thinking` or `thinking_always_enabled`, and is removed without a warning otherwise. The model request span records settings after Pydantic AI prepares the request, so dropped `thinking` is absent. That absence is the clue when you know you set it. This is common for model names behind OpenAI-compatible servers that Pydantic AI doesn't recognize. If the model does support it, use a narrow `profile=` override as described under [Model Providers](#model-providers) below.
- **Unsupported tuning settings are ignored.** Settings like `temperature` or `seed` that a model doesn't support are skipped silently, so the same settings work across models. The model request span records the prepared settings, so a dropped setting is absent. Only settings that change what a request guarantees (`timeout`, `max_retries`, `stop_sequences`, `parallel_tool_calls=False`, `extra_headers` and `extra_body`) emit an [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning]. Turn the warning into an error with `warnings.filterwarnings('error', category=UnsupportedSettingWarning)` while debugging.
- **History processors drop messages.** A processor or compaction step that removes too much leaves the model without context, with no error. Mutating messages in place instead of building new ones emits a best-effort [`MessageHistoryMutatedWarning`][pydantic_ai.exceptions.MessageHistoryMutatedWarning].
- **Deferred and approval-required tools pause the run.** The run ends normally with a [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output instead of the output you expected; see [Deferred Tools](deferred-tools.md).
- **Cost isn't priced.** [`cost`][pydantic_ai.usage.RunUsage.cost] is `None` for models that [genai-prices](https://github.com/pydantic/genai-prices) has no price for, including models newer than your install. A run with a `cost_limit` emits [`CostNotFoundWarning`][pydantic_ai.exceptions.CostNotFoundWarning] instead of failing, and [`UsageLimitUnavailableWarning`][pydantic_ai.exceptions.UsageLimitUnavailableWarning] when responses omit usage under a token or cost limit. See [Usage Limits](agent.md#usage-limits).
- **Text output is cut off.** A text answer that reached the `max_tokens` limit is returned as the output, with a [`finish_reason`][pydantic_ai.messages.ModelResponse.finish_reason] of `'length'` on `result.response`. See [Output cut off by the token limit](output.md#truncated-output).
- **Fallback switches models.** A failed model is skipped without an error as long as a later one answers, so you may be running on your second choice. Check `failed_attempts`.

## Jupyter Notebook Errors

### `RuntimeError: This event loop is already running`

**Modern Jupyter/IPython (7.0+)**: This environment supports top-level `await` natively. You can use [`Agent.run()`][pydantic_ai.agent.Agent.run] directly in notebook cells without additional setup:

```python {test="skip - fragment: awaits at the top level, as in a Jupyter notebook" lint="skip"}
from pydantic_ai import Agent

agent = Agent('{{ openai:medium }}')
result = await agent.run('Who let the dogs out?')
```

**Legacy environments or specific integrations**: If you encounter event loop conflicts, use [`nest-asyncio`](https://pypi.org/project/nest-asyncio/):

```python {test="skip - nest_asyncio.apply() patches asyncio for the whole process"}
import nest_asyncio

from pydantic_ai import Agent

nest_asyncio.apply()

agent = Agent('{{ openai:medium }}')
result = agent.run_sync('Who let the dogs out?')
```

**Note**: This also applies to Google Colab and [Marimo](https://github.com/marimo-team/marimo) environments.

## `RuntimeError: Event loop is closed`

Synchronous methods like [`Agent.run_sync()`][pydantic_ai.agent.AbstractAgent.run_sync] reuse the thread's current event loop, and install a fresh one if other code closed it. If this error is raised from inside `httpx2` (or legacy `httpx`) during a model request, the agent was already used before its event loop was closed: the provider's HTTP connection pool still holds connections bound to the dead loop. Recreate the agent together with its model and provider (or pass a fresh `http_client` to the provider); reusing an existing `Model` instance keeps the dead connection pool. Avoid closing an event loop that other code is still using.

## [`UserError`][pydantic_ai.exceptions.UserError]: `Agent.run_sync()` and `Agent.run_stream_sync()` cannot be used inside a synchronous tool, output function, or other function called during an agent run, ...

This error means a synchronous [tool](tools.md), [output function](output.md#output-functions), or other function called during an agent run tried to start a nested run with [`Agent.run_sync()`][pydantic_ai.agent.AbstractAgent.run_sync] or [`Agent.run_stream_sync()`][pydantic_ai.agent.AbstractAgent.run_stream_sync]. The sync run methods can only be used from regular application code, outside of a run: inside one, the parent run is still waiting on your function while the nested run blocks it, which can deadlock, so Pydantic AI raises this error instead.

Make the delegating function `async def` and `await` the inner run, as shown in [Agent delegation](multi-agent-applications.md#agent-delegation). The parent agent can still be started with `run_sync()` from normal synchronous application code. If the delegating function also needs to do blocking work, push just that part into [`asyncio.to_thread()`][asyncio.to_thread].

## API Key Configuration

### [`UserError`][pydantic_ai.exceptions.UserError]: Set the `OPENAI_API_KEY` environment variable or pass it via `OpenAIProvider(api_key=...)` to use the OpenAI provider.

The provider name and environment variable vary. Set the key named in the error, or pass `api_key` to that provider. See [Models](models/overview.md) for provider setup.

To try Pydantic AI without an API key, use the built-in [`'test'` model](testing.md#unit-testing-with-testmodel): [`Agent('test')`][pydantic_ai.agent.Agent].

## Upgrading from V1

### V1 migration errors

The [V1 → V2 Migration Map](migration.md) lists every renamed or removed API. These common errors have direct replacements:

| Error | V1 | V2 |
|---|---|---|
| `ImportError: ...OpenAIModel was removed in Pydantic AI V2` | `OpenAIModel` | [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel] |
| `TypeError: Agent.__init__() got an unexpected keyword argument 'result_type'` | `result_type=` | `output_type=` |
| `PydanticAIDeprecationWarning: ...usage is a property, not a method` (`TypeError: 'RunUsage' object is not callable` before v2.64.0) | `result.usage()` | `result.usage` |
| `AttributeError: 'FunctionToolResultEvent' object has no attribute 'result'` | `event.result` | [`event.part`][pydantic_ai.messages.ToolResultEvent.part] |
| `AttributeError: 'dict' object has no attribute 'supports_thinking'` | `profile.supports_thinking` | `profile.get('supports_thinking')` |

If a dependency breaks on V2, check whether it allows `pydantic-ai>=1` without an upper bound. Pin `pydantic-ai<2` until that dependency supports V2.

## Installation and Dependencies

### ImportError: Please install `boto3` to use the Bedrock model, ...

Each provider's SDK is an optional dependency, and the error names the extra that installs it. As of V2, a bare `pip install pydantic-ai` no longer includes `bedrock`, `groq`, `mistral`, `cohere`, `xai`, `huggingface`, `temporal`, `ag-ui`, `ui` or `spec`, so code that worked on V1 can hit this after upgrading. Add the extras you use, for example `uv add 'pydantic-ai[bedrock,groq]'`. [Slim Install](install.md#slim-install) has the full list.

If you already installed the extra the error names, install the missing package directly as a workaround, and please [report it](https://github.com/pydantic/pydantic-ai/issues): the extra should have pulled it in.

## Model Providers

### [`UserError`][pydantic_ai.exceptions.UserError]: `Unknown model: <name>. Did you mean '<provider>:<name>'?`

In Pydantic AI, string model identifiers require an explicit provider prefix (for example, `'{{ openai:medium }}'`). If you pass an unadorned model name such as `'{{ openai:medium.name }}'`, Pydantic AI does not guess the provider and raises this error, suggesting the matching known model identifier.

To resolve this, specify the provider prefix explicitly, or instantiate the concrete model class:

```python {test="skip"}
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel

# Option 1: Specify provider prefix
agent = Agent('{{ openai:medium }}')

# Option 2: Instantiate concrete model
agent = Agent(OpenAIResponsesModel('{{ openai:medium.name }}'))
```

### [`UserError`][pydantic_ai.exceptions.UserError]: `Native structured output is not supported by this model.` {#stale-model-profiles}

A new or unrecognized model can be rejected or quietly get the wrong capabilities when your installed model profiles are stale. You may instead see `Tool output is not supported by this model.`, or find that a supported setting has no effect.

Upgrade Pydantic AI first and check the provider prefix and model ID. Then inspect `model.profile` for the capability Pydantic AI resolved. Use a narrow `profile=` override only when the upstream model really supports that capability. A partial profile is merged over the provider defaults. See [Models, providers, and profiles](models/overview.md#models-and-providers).

### [`UserError`][pydantic_ai.exceptions.UserError]: `Model '...' is not served by the Bedrock Converse API. ...`

Pydantic AI keeps a list of the OpenAI models that Bedrock serves on its Converse API (the `bedrock:` prefix) and refuses the others, which AWS serves only through Bedrock Mantle (the `bedrock-mantle:` prefix). When AWS starts serving a new model on Converse, the list catches up in a release, so upgrade first: Converse support arrived for GPT-5.6 Sol, Luna and Terra in v2.45.0, for GPT-6 Sol, Luna and Astra in v2.49.0, and for GPT-6.1 Sol in v2.55.0. If the model is Mantle-only, use the `bedrock-mantle:` prefix and install the `bedrock-mantle` extra; see [OpenAI model routes](models/bedrock.md#bedrock-openai-model-routes) and [Bedrock Mantle](models/bedrock.md#bedrock-mantle).

If AWS already serves the model on Converse and no release knows it yet, follow the [model profile guidance above](#stale-model-profiles). The narrow override is `BedrockConverseModel(model_name, profile={'bedrock_supported_on_converse': True})`.

### [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError]: `status_code: 400, model_name: ..., body: ...`

The provider rejected the request, and `body` is the provider's own error response, also available as the exception's [`body`][pydantic_ai.exceptions.ModelAPIError.body]. Read it first: it usually names the field or setting the provider didn't accept.

For tool and structured-output schemas, check the provider's supported JSON Schema subset. Constructs such as references, unions or constrained types may be rejected even when the schema is valid JSON Schema. Remove `strict=True` if the provider cannot enforce the generated schema. You can also switch output modes: [`ToolOutput`][pydantic_ai.output.ToolOutput] sends a tool schema, [`NativeOutput`][pydantic_ai.output.NativeOutput] uses the provider's native structured-output API, and [`PromptedOutput`][pydantic_ai.output.PromptedOutput] puts the schema in the prompt. See [Structured output](output.md#structured-output).

To handle specific failures, catch the error categories rather than matching on the message text, which differs between providers: [`ModelContextWindowExceededError`][pydantic_ai.exceptions.ModelContextWindowExceededError] for "maximum context length" or "prompt is too long", [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError] for rate limits, [`ModelQuotaExceededError`][pydantic_ai.exceptions.ModelQuotaExceededError] for exhausted credits or billing, and [`ModelAuthenticationError`][pydantic_ai.exceptions.ModelAuthenticationError] for a 401 or 403. An HTTP error in one of these categories is still a `ModelHTTPError` too, so existing `except ModelHTTPError` blocks keep working. The first three arrived in v2.59.0 and `ModelAuthenticationError` in v2.62.0. See [Handling Model API Errors](models/overview.md#handling-model-api-errors).

To inspect the provider request and response, pass a custom `httpx2` or legacy `httpx` client to the provider. Logfire's [HTTPX integration](logfire.md#monitoring-http-requests) records the request, response and headers.

## Tools and Capabilities

### [`UserError`][pydantic_ai.exceptions.UserError]: `Prepare function 'filter_tools' returned None`; return `[]` to expose no tools, ...

When defining a custom `prepare_tools` hook or [`PrepareTools`](capabilities/prepare-tools.md) capability to dynamically filter tools before a model turn, the hook must return a list of tool definitions (`list[ToolDefinition]`), even if no tools should be active for that step. Returning `None` raises this error.

Return an empty list `[]` instead of `None`. This differs from the [per-tool `prepare` function](tools-advanced.md#tool-prepare), where returning `None` omits just that one tool:

```python {test="skip"}
from pydantic_ai import RunContext
from pydantic_ai.tools import ToolDefinition


async def filter_tools(ctx: RunContext[None], tools: list[ToolDefinition]) -> list[ToolDefinition]:
    if ctx.retry > 0:
        return []  # Return empty list, not None
    return tools
```

## Usage Limits and Retries

### [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded]: `The next request would exceed the request_limit of 50`

Every run has a default [`request_limit`][pydantic_ai.usage.UsageLimits.request_limit] of 50 model requests, which stops a model that loops on tool calls from running forever. Long agentic runs can reach it legitimately. Raise it with `usage_limits=UsageLimits(request_limit=200)` on `run()`, `run_sync()` or `run_stream()`, or pass `request_limit=None` to remove it. A run on the default limit warns with [`RequestLimitApproachingWarning`][pydantic_ai.exceptions.RequestLimitApproachingWarning] at its 40th request; see [Raising the request limit](agent.md#raising-the-request-limit).

An agent run from inside a tool or capability with `usage=ctx.usage` counts its requests against the parent run's usage, but without `usage_limits` it applies the default limit of 50 to that shared count. Pass `usage_limits=ctx.usage_limits` along with `usage=ctx.usage`, or limits of its own. See [Usage Limits](agent.md#usage-limits) and [Agent delegation](multi-agent-applications.md#agent-delegation).

### [`ToolRetriesExceeded`][pydantic_ai.exceptions.ToolRetriesExceeded]: `Tool 'my_tool' exceeded max retries count of 1. ...`

The model called `my_tool` with arguments that failed validation, or the tool raised [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], more times than the tool's retry budget allows. The error's `last_cause` says which, and is `'unknown_tool'` when the model called a tool that doesn't exist: `tool_name` is then a name the model made up. The default budget is `1` retry per tool. Raise it for one tool with `@agent.tool(retries=N)`, or for every tool with `Agent(retries={'tools': N})`. If the model keeps sending the same wrong arguments, a clearer docstring or argument descriptions usually help more than extra retries. To see what the model sent, wrap the run in [`capture_run_messages()`][pydantic_ai.capture_run_messages] as shown in [Model errors](agent.md#model-errors). [Tool retries](tools-advanced.md#tool-retries) explains which retry setting wins.

A retry can mask a flaky tool when a later attempt succeeds. With instrumentation, each retried call has its own span with `ERROR` status, retry attributes and the feedback sent to the model. Without a trace, the retry appears in message history as that tool call's [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] with `outcome='retried'`. To find retries in history from code, use [`is_retry()`][pydantic_ai.messages.is_retry]. A tool's retry count resets after it succeeds. A [capability](capabilities/overview.md) implementing `on_tool_execute_error` can also turn an exception into a tool result. See [Auditing rejected tool calls](retries.md#auditing-rejected-tool-calls).

### A tool raises its original exception and ends the run

Ordinary exceptions from a tool propagate and end the run. Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] when the model can correct its arguments or choose another approach. Let real application failures propagate so callers can handle them.

### [`OutputRetriesExceeded`][pydantic_ai.exceptions.OutputRetriesExceeded]: `Exceeded maximum output retries (1)`

The model's final answer failed validation against your `output_type`, or an [output validator](output.md#output-validator-functions) raised `ModelRetry`, more often than the output retry budget allows. A response with no usable output, such as empty text or plain text when the output type needs structured data, also uses up this budget. The error's `last_cause` says which of these the last attempt was. When the output was an [output tool](output.md#tool-output) call, `tool_name` is that output tool. The default is `1`: raise it with `Agent(retries={'output': N})`, or per run with `agent.run(..., retries={'output': N})`.

Smaller and local models often answer in text instead of calling the output tool. For those, try [`NativeOutput`](output.md#native-output) where the model supports it, or [`PromptedOutput`](output.md#prompted-output). If an empty answer is acceptable, make the output type optional (`output_type=str | None`) so that an empty response ends the run with `None`; see [Optional output](output.md#optional-output). Use [`capture_run_messages()`][pydantic_ai.capture_run_messages] to inspect the response that failed, and see [Output retries](retries.md#output-retries).

### [`OutputTokenLimitExceeded`][pydantic_ai.exceptions.OutputTokenLimitExceeded]: `Model token limit (...) exceeded ...`

The response reached the [`max_tokens`][pydantic_ai.settings.ModelSettings.max_tokens] limit, shown in parentheses (or `provider default` when you didn't set one), before the model finished its output. The rest of the message says where it was cut off: before any output was generated, often while the model was thinking; while generating structured output, leaving incomplete JSON; or, as [`IncompleteToolCall`][pydantic_ai.exceptions.IncompleteToolCall], while generating a tool call's arguments. Re-prompting the model with the same limit would run into it again, so the run ends right away when the arguments don't validate, for a [function tool](tools.md) call as for an output tool call. A function tool call in a response that also has an output tool call with valid arguments is not treated as cut off: under the `'graceful'` and `'exhaustive'` [end strategies](output.md#parallel-output-tool-calls) it's retried, and under `'early'` it's skipped once that output becomes the final result. Raise `max_tokens`, ask for a shorter answer, or have [another model take over](capabilities/model-fallback.md#token-limit). See [Output cut off by the token limit](output.md#truncated-output).

## Message History

### [`UserError`][pydantic_ai.exceptions.UserError]: `Cannot provide a new user prompt when the message history contains unprocessed tool calls. ...`

The `message_history` you passed ends with a model response whose tool calls have no results yet, and you also passed a new prompt. This usually happens when your application saved the history of a run that stopped after the model asked for tools but before they ran. Either run without a new prompt, which executes the pending tool calls and continues the run; pass their results with `deferred_tool_results=...` if the calls were [deferred](deferred-tools.md); or, to abandon them, pass the history through [`repair_messages()`][pydantic_ai.messages.repair_messages] first. See [Making histories provider-valid](message-history.md#making-histories-provider-valid).

Before v2.38.0, a run cancelled during its first tool call also left a history that raised this error. Upgrade if that is how you got here.

### `Reasoning input is not enabled for this model`

Thinking and reasoning history can contain provider-signed or encrypted data. Another provider, model family, API endpoint or account may reject it. Pydantic AI sends stateless artifacts back only when the new model has the same canonical system or declares it compatible. It otherwise uses that model's fallback, such as rendering thinking as text or omitting a foreign compaction item.

Upgrade first, then pass the original serialized [`ModelMessage`][pydantic_ai.messages.ModelMessage] objects so their provider provenance is preserved. Do not copy signatures or encrypted fields into hand-built messages. If old history lacks that provenance, start a new conversation with a text summary instead of reusing its provider-specific thinking. See [Sending history to another provider](message-history.md#sending-history-to-another-provider).

## Durable Execution

### [`UserError`][pydantic_ai.exceptions.UserError]: Toolsets that are 'leaves' (i.e. those that implement their own tool listing and calling) need to have a unique `id` in order to be used with Temporal. ...

Durable execution names each toolset's activities after the toolset's `id`, so that a restarted workflow runs the same code. Give every toolset that runs its own tools a stable `id`: `FunctionToolset(id=...)`, `MCPToolset(..., id=...)` or `DynamicToolset(id=...)`. When a capability contributes the toolset, set the capability's `id` instead, for example `Capability(id='search', tools=[...])` or `MCP(url='...', id='docs')`. A capability function passed directly to `capabilities=` can't carry an `id`, so wrap it: `DynamicCapability(my_func, id='...')`. DBOS and Prefect raise the same error under their own names. See [Agent Names and Toolset IDs](durable_execution/temporal.md#agent-names-and-toolset-ids).

## Observability

### A banner saying `observability: off` appears in logs or in your application's output

The first agent run can print this banner to `stderr` until instrumentation is configured. See [The first-run banner](logfire.md#the-first-run-banner) to configure instrumentation or turn it off.

## Upgrade First

Many errors are fixed in newer Pydantic AI versions, so upgrade first and check the [release notes](https://github.com/pydantic/pydantic-ai/releases). This includes `TypeError: Cannot instantiate typing.Union` or `TypeError: 'typing.Union' object is not callable`, `ModuleNotFoundError: No module named 'httpx'` with `MistralModel`, and `PydanticSchemaGenerationError: Unable to generate pydantic-core schema for <class 'temporalio.workflow._event_groups.EventGroup'>`.
