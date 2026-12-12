# Native Anthropic async tools: plan

> Status: **plan for maintainer alignment**, no code yet. This file gets deleted once the shape is agreed and the
> implementation PR replaces it. Part of #12543, which asks for the wire facts and a recommended shape first.

## 1. What Anthropic shipped (9 Dec 2026)

[Async tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/async-tools) are stable on the Messages
API, with no beta header. SDK types arrived in `anthropic==2.19.0` (`types/wait_tool_20261101_param.py`, plus a
`status` field in `types/tool_result_block_param.py`). They aren't in 2.18.0, and our floor is `anthropic>=1.15.0`.

- A slow custom tool call is answered right away with `tool_result` `status: "running"`. The final result comes later
  in an ordinary user message, as a second `tool_result` with the same `tool_use_id` and no `status`.
- `status` is `running` / `completed` / `failed`. `failed` means the same as `is_error: true`, and a block can't
  carry both. A first result with no `status` is final, so the call takes no later result.
- `{"type": "wait_20261101", "name": "wait", "max_wait_seconds": N}` is a tool Claude calls when it has nothing to do
  until a result arrives. It has to be declared from the first request (so `tools` doesn't change midway), and in
  every request whose history holds a running or late result. The API doesn't wait itself: the app sends the next
  request when a result is ready or the timeout has passed, and answers the `wait` call with a plain result.
- Stateless. There's no `previous_response_id`, the late result is simply replayed in history.
- Only custom tools can be async: not server tools, MCP connector tools, programmatic tool calls or Anthropic-schema
  client tools. Support is per model (`capabilities.async_tools.supported` on the Models API). On Bedrock it's
  InvokeModel only, not Converse.

## 2. How it maps onto what we already have

`BackgroundTools` (harness) already has this shape, just on the user channel:

| `BackgroundTools` today | Anthropic native |
|---|---|
| "running in background (task id)" `ToolReturnPart`, `outcome='success'` | `tool_result` with `status: "running"` |
| `BackgroundToolResultPart` (carries the original `tool_call_id`) on the user channel | late `tool_result` on the same `tool_use_id` |
| instructions: "end your response, the run resumes when the result arrives" | Claude calls `wait` |

So the native path changes how existing parts are sent to Anthropic. It doesn't need a new loop.

## 3. Proposed shape

1. **Core: mark a return as running.** Add `'running'` to `ToolReturnPart.outcome`. It's an open call, not an
   error, so it stays out of `ERROR_OUTCOMES`. The question is whether a new `Literal` member is allowed under the
   version policy (Q1).
2. **Core: let a late result follow a running one.** History checks accept exactly one later return for a
   `tool_call_id` whose earlier return is `'running'`, and nothing else. `_repair_dangling_tool_calls` keeps working
   unchanged, because a running return already pairs the call (Q2: reuse `ToolReturnPart` for the late result, or
   keep `BackgroundToolResultPart`).
3. **Anthropic adapter, behind a profile flag.** `AnthropicModelProfile.anthropic_supports_async_tools`, on for the
   models the docs list and off for clients that can't take it, like `anthropic_supports_message_threads`. When on:
   - a `'running'` return goes out as `status: "running"`, and the late result as a plain `tool_result` on that id;
   - `wait_20261101` is declared from the first request whenever an async-capable tool is present, so `tools` (and
     the prompt cache) stay stable;
   - a `wait` call surfaces as a normal tool call that the capability answers (see 4).
   When off, or when another model reads the history (a `FallbackModel`, replay), the running + late pair is folded
   back into today's user-channel form. Users who don't opt in see no change.
4. **`BackgroundTools` uses the native path where the profile allows it.** It emits the running return and the late
   result natively and answers `wait` once a result is ready or the timeout passes, otherwise it keeps today's
   behaviour. This answers #12543 Q1 with "yes, where supported" and gives a model-agnostic fallback for free.
5. **SDK.** Either bump the floor to `anthropic>=2.19.0`, or build the two shapes as plain dicts until a bump is due
   (Q3, the same trade-off #12257 had).

On #12543 Q3 (agent loop): a response never ends with an unpaired call, so the `pending_tool_calls` block at
`_agent_graph.py` isn't hit. A run can finish while a call is running only when `BackgroundTools` lets it, which it
already handles today.

## 4. Out of scope here

OpenAI `async: true` and realtime `async_tool_calls`. Item 1 is meant as the shared concept they can map onto later,
and I'd like a maintainer's view on whether it should be a `ToolDefinition` field instead (Q4). Managed Agents'
`async_tools` session setting is also out of scope.

## 5. Testing

Recorded cassettes on `claude-haiku-5-5`: a running call, a `wait`, a late result, the same thing streamed, and a
fallback to a non-Anthropic model that folds the pair. I don't have a personal Anthropic key to record with, so the
recordings would need a maintainer or a key from the team.

## 6. Open questions

- **Q1.** Is `'running'` in `ToolReturnPart.outcome` OK under the version policy, or should it be a separate field?
- **Q2.** Should the late result be a second `ToolReturnPart`, or stay `BackgroundToolResultPart`?
- **Q3.** Bump to `anthropic>=2.19.0`, or plain dicts for now?
- **Q4.** Should "this tool may run async" live on `ToolDefinition`, so OpenAI and realtime can share it?
- **Q5.** Is the native path worth having in core `AnthropicModel` without `BackgroundTools`, or only through it?
