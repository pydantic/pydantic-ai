---
description: "Let a Pydantic AI agent fetch the contents of URLs with the WebFetch capability, using the provider's native web fetch tool or a local fallback on other models."
---

# Web Fetch

The [`WebFetch`][pydantic_ai.capabilities.WebFetch] [capability](overview.md) lets your agent fetch the contents of URLs. Like all [provider-adaptive tools](overview.md#provider-adaptive-tools), it prefers the provider's native web fetch tool and can fall back to a local implementation on other models.

[`WebFetch`][pydantic_ai.capabilities.WebFetch] defaults to native-only. Backed by [`WebFetchTool`][pydantic_ai.native_tools.WebFetchTool] on the native side (see [Web Fetch Tool](../native-tools.md#web-fetch-tool) for provider support and configuration) — pass `native=WebFetchTool(...)` directly for full control.

For the local side, pass `local=True` for the bundled [markdownify-based fetch tool](../common-tools.md#web-fetch-tool) (requires the `web-fetch` optional group), or any callable, [`Tool`][pydantic_ai.tools.Tool], or [`AbstractToolset`][pydantic_ai.toolsets.AbstractToolset].

Native constraint fields: `allowed_domains`, `blocked_domains`, `max_uses`, `enable_citations`, `max_content_tokens`. `max_uses` requires native. With `local=True`, the bundled fetch tool applies the domain filters when native isn't available, or when the model's native web fetch can't apply them (Gemini's URL context and DeepSeek's `deepseek-flash` URL reading apply none of them). Filters you set only on a `native=WebFetchTool(...)` instance apply to the bundled fetch tool too. Filters on a tool that a `native=` function returns don't, so set them on the capability as well.

`total_timeout` is different: it is local-only, and reaches only the bundled `local=True` tool. Native fetching ignores it, and a `local` tool of your own uses its own setting if it has one, so `WebFetch(local=web_fetch_tool(total_timeout=600), total_timeout=60)` downloads with 600 seconds. Set it on the capability — as an agent spec has to, where `local` can only be `true` — or on `web_fetch_tool(...)` itself.

A `local` tool of your own doesn't receive the domain filters, so setting them on `WebFetch` itself disables it: `WebFetch` raises a [`UserError`][pydantic_ai.exceptions.UserError] on a model that has no native web fetch or whose native web fetch can't apply them, and at construction with `native=False`. To fall back to a local tool that applies the filters itself, put them on the native tool instead:

```python {title="web_fetch_restricted_fallback.py"}
from pydantic_ai.capabilities import WebFetch
from pydantic_ai.native_tools import WebFetchTool


def fetch_pydantic_docs(path: str) -> str:
    """Fetch a page from pydantic.dev only."""
    return f'contents of https://pydantic.dev/{path}'


web_fetch = WebFetch(native=WebFetchTool(allowed_domains=['pydantic.dev']), local=fetch_pydantic_docs)
```

When you set `allowed_domains`, `blocked_domains`, or `max_uses` on the capability and also pass a native tool, [set the same value on both](overview.md#restrictions-and-native).

```python {title="web_fetch.py" lint="skip"}
from pydantic_ai.capabilities import WebFetch

# Native-only — raises on models without native web fetch
WebFetch()

# Native preferred; markdownify-based fallback (needs `pydantic-ai-slim[web-fetch]`)
WebFetch(local=True)

# Domain filters applied by the bundled fetch tool when native isn't available
WebFetch(allowed_domains=['example.com'], local=True)
```
