---
title: Sources from Your Own Tools
description: "Return sources from your own tools in the same ToolReturn.metadata['sources'] shape as the harness search capabilities, so one loop renders citations from every tool."
---

# Sources from Your Own Tools

Your own tools can return their sources in the same shape as the harness search
capabilities, so one loop over the message history renders sources from every
tool in a run.

The search capabilities ([Exa Search](exa-search.md), [You.com](youdotcom.md),
[Keenable Search](keenable-search.md) and [Firecrawl Search](firecrawl-search.md))
each return a `ToolReturn` whose `metadata['sources']` is a list of
`{'url': ..., 'title': ...}` records. A user-defined tool returns sources in that
same shape:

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
            if isinstance(part, ToolReturnPart) and part.metadata is not None:
                for source in part.metadata.get('sources', []):
                    print(source['url'], source['title'])
                    #> https://example.com/returns Return policy
```

The loop reads `ToolReturnPart.metadata['sources']`, so it renders sources from
your tools and from the search capabilities alike.

A [`ToolReturn`][pydantic_ai.messages.ToolReturn]'s `metadata` is never sent to
the model, so put any source text or URLs you want the model to cite in its
`return_value`. `TextPart.citations` stays
provider-populated; see [Citations](../citations.md) for the provider-native
citation shape.
