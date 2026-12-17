# toolsets/ Guidelines

Toolsets are reusable tool collections with lifecycle, instructions, and execution boundaries.

Before you change the `AbstractToolset` contract, a toolset's lifecycle, or how names and retries pass through a wrapper, read [Tools, Toolsets and MCP](../../../agent_docs/tools-and-mcp.md). Its "This check" section lists what a reviewer verifies.

- Prefer wrapper toolsets for cross-cutting behavior such as filtering, prefixing, approval, deferral, metadata, or schema changes; avoid modifying every concrete toolset for behavior that can compose.
- Keep `get_tools`, `get_instructions`, lifecycle, and `call_tool` semantics aligned. If a wrapper forwards one of these, check whether it should forward the others.
- Preserve tool identity and stable naming across wrappers, MCP, deferred execution, message history, and durable engines.
- Return tool output through the tool result channel, never as system voice, and keep the tools the model is shown stable mid-run. A function tool that becomes available mid-run, through a reveal (tool search or a capability load) or because a toolset, MCP server or `prepare_tools` adds it, is recorded in history as a `ToolAvailabilityDeltaPart` ([#9405](https://github.com/pydantic/pydantic-ai/pull/9405)). Removing a tool ([#6985](https://github.com/pydantic/pydantic-ai/issues/6985)) or changing its definition records nothing and changes the tool list sent to the model. See [Message History & Prompt Caching](../../../agent_docs/message-history-and-caching.md).
- Do not put feature-specific state on `Agent` when a toolset or capability can own it.
- Test through public agent/toolset behavior where possible; snapshot message/tool-call history when behavior affects protocol shape.

## Lifecycle

- One toolset instance can serve concurrent runs and can be entered more than once: `Agent.__aenter__` enters the registered instances, and each run enters what `for_run()` returned. Count entries, as `MCPToolset` does, or keep entered state on the per-run instance `for_run()` returns. A single exit stack stored on a shared instance leaks the first entry.
- Return a new instance from `for_run()` for state that must differ per run. Return `self` to share.
- A toolset that returns a new instance from `for_run_step()` exits what it replaced and enters the replacement itself; the run only exits the instance it entered.

## Wrappers

- Change a tool with `dataclasses.replace()` on the `ToolsetTool` and `ToolDefinition` you received, so the validator, `max_retries`, `capability_id` and `toolset_id` survive.
- A wrapper that renames tools does three things: it maps the name back in `call_tool`, it sets `ctx.tool_name` to the inner name, and it lists the inner tools with `with_tool_name_layer(ctx, ...)` so an inner tool's `prepare` reads its own retry count.
- Call a user's filter, prepare or factory function with `without_tool_name_path(ctx)`.
- A wrapper that only passes instructions on does not override `get_instructions`; one that writes its own does, and returns the parts its children contributed unchanged so they keep their ids.
