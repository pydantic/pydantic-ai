---
description: "Let a Pydantic AI agent search X (Twitter) posts with the XSearch capability, natively on xAI models or delegated to an xAI subagent from other models."
---

# X Search

The [`XSearch`][pydantic_ai.capabilities.XSearch] [capability](overview.md) gives your agent search over X (Twitter) posts. It's a [provider-adaptive tool](overview.md#provider-adaptive-tools) backed by [`XSearchTool`][pydantic_ai.native_tools.XSearchTool] on the native side — see [X Search Tool](../native-tools.md#x-search-tool) for configuration options.

Unlike [Web Search](web-search.md) and [Web Fetch](web-fetch.md), there is no default non-xAI fallback: X search is only available natively on xAI models. If your agent is not running on an xAI model, set `fallback_subagent_model` explicitly to an xAI model that supports [`XSearchTool`][pydantic_ai.native_tools.XSearchTool], and search requests are delegated to that model as a subagent tool:

```python {title="x_search.py" test="skip" lint="skip"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import XSearch

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[XSearch(fallback_subagent_model='{{ xai:medium }}')],
)
```

The subagent's requests and tokens count toward the agent run's usage and its [usage limits](../agent.md#usage-limits). Its model does not count tokens ahead of each request, even with [`count_tokens_before_request`][pydantic_ai.usage.UsageLimits.count_tokens_before_request] on: the token limits are checked against each of its responses instead.

!!! note "`fallback_model` is deprecated"
    `fallback_model` is the former name of `fallback_subagent_model`. It keeps working, in Python and in an [agent spec](../agent-spec.md), and warns; passing both names is refused: [`UserError`][pydantic_ai.exceptions.UserError] when you construct the capability, and the `ValueError` the spec loader wraps it in when you load a spec.

`native=` can be a factory: a callable taking [`RunContext`][pydantic_ai.tools.RunContext] that returns [`XSearchTool`][pydantic_ai.native_tools.XSearchTool] or `None` — [`XSearchNativeTool`][pydantic_ai.common_tools.x_search.XSearchNativeTool] is the type the `fallback_subagent_model` subagent accepts. It resolves on each model request, and again when the subagent runs — so keep it free of one-shot side effects. Both resolutions belong to the same run and carry the same `deps`, but they do not share a [`RunContext`][pydantic_ai.tools.RunContext]: the subagent resolves from its own tool call, so `tool_call_id` and `tool_name` name that call instead of being `None`, and `messages` holds the run so far. Read `ctx.deps` for configuration that has to match across both. On the subagent, capability-level fields such as `include_output` override the factory result. `allowed_x_handles` and `excluded_x_handles` don't override it: when you set one on the capability, the factory has to return a tool with the same value, and so does an instance passed as `native=`. Otherwise `XSearch` raises a [`UserError`][pydantic_ai.exceptions.UserError], with or without a `fallback_subagent_model` ([details](overview.md#restrictions-and-native)). See [Dynamic Configuration](../native-tools.md#dynamic-configuration).

!!! note "A factory returning `None`"
    `None` omits the tool for that request only when no `fallback_subagent_model` is set. With a `fallback_subagent_model`, the subagent tool is offered to the model whenever the factory returns `None` — even on a model that supports [`XSearchTool`][pydantic_ai.native_tools.XSearchTool] natively — and calling it raises [`UserError`][pydantic_ai.exceptions.UserError] rather than searching X with default settings.

!!! note "Durable execution with Temporal"
    The `fallback_subagent_model` subagent's tool call runs inside a Temporal activity, so a `native=` factory resolved there receives the limited [`TemporalRunContext`][pydantic_ai.durable_exec.temporal.TemporalRunContext]: reading `ctx.messages`, or any other field Temporal does not carry, raises a [`UserError`][pydantic_ai.exceptions.UserError]. `ctx.deps` does cross the boundary, so keep the factory reading `deps` only. See [Agent Run Context and Dependencies](../durable_execution/temporal.md#agent-run-context-and-dependencies) for the fields that are available. The activity's `ctx.usage` is a copy, so the subagent's usage stays in the activity: it is missing from the run's usage, and the run's later limit checks do not count it. [DBOS](../durable_execution/dbos.md) and [Prefect](../durable_execution/prefect.md) pass the live `RunContext` and are unaffected.
