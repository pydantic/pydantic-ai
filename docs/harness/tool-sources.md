---
title: Sources from Your Own Tools
description: "Return sources from your own tools in the same ToolReturn.metadata['sources'] shape as the harness search capabilities, so one loop renders sources from your tools and the search capabilities alike."
---

# Sources from Your Own Tools

Your own tools can return their sources in the same shape as the harness search
capabilities, so one loop over the message history renders sources from your
tools and the search capabilities alike, for tools the model calls directly.

The search capabilities ([Exa Search](exa-search.md), [You.com](youdotcom.md),
[Keenable Search](keenable-search.md) and [Firecrawl Search](firecrawl-search.md))
each return a [`ToolReturn`][pydantic_ai.messages.ToolReturn] whose
`metadata['sources']` is a list of `{'url': ..., 'title': ...}` records, with
absolute `http`/`https` URLs and `title` being `None` when the source has none.
A user-defined tool returns sources in that same shape. The example uses an
OpenAI model, so set `OPENAI_API_KEY`:

```python
from pydantic_ai import Agent, ToolReturn
from pydantic_ai.messages import ModelRequest, ToolReturnPart

agent = Agent('{{ openai:medium }}')


@agent.tool_plain
def search_docs(query: str) -> ToolReturn:
    return ToolReturn(
        return_value='Returns are accepted within 30 days of purchase.',
        metadata={
            'sources': [{'url': 'https://example.com/returns', 'title': 'Return policy'}]
        },
    )

result = agent.run_sync('How long do I have to return an item?')
print(result.output)
#> Returns are accepted within 30 days of purchase.

for message in result.all_messages():
    if isinstance(message, ModelRequest):
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and isinstance(part.metadata, dict):
                for source in part.metadata.get('sources', []):
                    print(source['url'], source['title'] or source['url'])
                    #> https://example.com/returns Return policy
```

The loop reads [`ToolReturnPart.metadata`][pydantic_ai.messages.ToolReturnPart]'s
`'sources'`, so it renders sources from your tools and from the search
capabilities alike, for tools the model calls directly. Under
[Code Mode](code-mode.md) or [IPython Code Mode](ipython-code-mode.md), a tool
called from `run_code` returns its result nested in that call's
`metadata['tool_returns']`, which this loop does not read.

A [`ToolReturn`][pydantic_ai.messages.ToolReturn]'s `metadata` is never sent to
the model, so put any source text or URLs you want the model to cite in its
`return_value`. [`TextPart.citations`][pydantic_ai.messages.TextPart.citations]
holds only what the provider returned, so these sources do not appear there, and
they do not reach a Vercel AI frontend by themselves; to return a
`SourceUrlChunk` instead, see [Data Chunks](../ui/vercel-ai.md#data-chunks). For
the provider-native citation shape, see [Citations](../citations.md).
