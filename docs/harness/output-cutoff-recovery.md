# Output Cutoff Recovery

Answer or retry a response the output token limit cut off before it had usable output.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/output_cutoff_recovery/)

Core returns a response with `finish_reason='length'` as the run's output when it has text or a complete tool call, and raises [`OutputTokenLimitExceeded`][pydantic_ai.exceptions.OutputTokenLimitExceeded] — or [`IncompleteToolCall`][pydantic_ai.exceptions.IncompleteToolCall] for a tool call whose arguments were cut off — when it has neither: an empty, blank or thinking-only response, or a tool call with truncated arguments. Re-prompting with the same `max_tokens` would cut off again.

`OutputCutoffRecovery` gives such a request step up to `retries` further attempts, each with function tools disallowed and, when `max_tokens` is set, twice the output room. When the retries are used up it substitutes `fallback_text` as the response's text, keeping `finish_reason='length'` and the usage, so the run ends with an answer instead of an error. With `fallback_text=None` the error propagates.

## Usage

```python
from pydantic_ai import Agent
from pydantic_ai_harness import OutputCutoffRecovery

agent = Agent('anthropic:claude-opus-5-5', capabilities=[OutputCutoffRecovery()])
```

| Field | Default | Meaning |
|---|---|---|
| `retries` | `1` | How many times a request step tries again after an unusable cut-off response |
| `fallback_text` | `DEFAULT_OUTPUT_CUTOFF_FALLBACK` | The answer substituted when the retries are used up; `None` lets the error propagate |

A response that already has usable output is left alone, and so is a streamed one: its consumer may already have seen it. The fallback is plain text, so it applies only when the request allows text output; a structured-output run should use the retries with `fallback_text=None`.

`OutputCutoffRecovery` is opt-in: a run without it raises on an unusable cut-off response as before.

## API

::: pydantic_ai_harness.output_cutoff_recovery.OutputCutoffRecovery

::: pydantic_ai_harness.output_cutoff_recovery.DEFAULT_OUTPUT_CUTOFF_FALLBACK
