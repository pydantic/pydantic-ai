---
description: "Use Sarvam AI's own models and the open-weight models it serves with Pydantic AI through SarvamProvider, with the sarvam: prefix."
---

# Sarvam AI

Use [Sarvam AI](https://www.sarvam.ai/)'s own models, and the open-weight models it serves, through [`SarvamProvider`][pydantic_ai.providers.sarvam.SarvamProvider]. The provider prefix is `sarvam:`, and it uses Sarvam's OpenAI-compatible [Chat Completions API](https://docs.sarvam.ai/api/token-factory/chat-completions).

## Install

Install Pydantic AI with the OpenAI SDK used by this integration:

```bash
pip/uv-add "pydantic-ai-slim[openai]"
```

## Configuration

Create an [API key](https://docs.sarvam.ai/api-reference/authentication) on the [Sarvam dashboard](https://indus.sarvam.ai/).

## Environment variable

Once you have the API key, you can set it as an environment variable:

```bash
export SARVAM_API_KEY='your-api-key'
```

You can then use [`SarvamProvider`][pydantic_ai.providers.sarvam.SarvamProvider] by name:

```python
from pydantic_ai import Agent

agent = Agent('sarvam:sarvam-105b')
...
```

Or initialise the model and provider directly:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.sarvam import SarvamProvider

model = OpenAIChatModel('glm5.3-flash', provider=SarvamProvider(api_key='your-sarvam-api-key'))
agent = Agent(model)
...
```

## Choosing a model

Sarvam suggests:

- **Indian languages**: `sarvam-105b`, or `sarvam-105b-conversations` for voice agents, which answers without reasoning first.
- **Coding and agents**: `glm5.3`.
- **Low-cost open-weight chat**: `glm5.3-flash`, which also reads images.
- **Fast answers, with image input**: `gemma4`, which only reasons if you ask it to.

Sarvam [lists all its models](https://docs.sarvam.ai/api/token-factory/models) with their context windows, prices and limits. Use the model IDs as Sarvam writes them: `glm5.3` and `qwen38-27b`, without a `<vendor>/` prefix.

## Indian languages

`sarvam-105b` supports English and the 10 most-spoken Indian languages, which it reads in their own scripts or in Latin letters. This agent turns a support message in Hindi into fields your code can use:

```python {title="sarvam_support_ticket.py"}
from typing import Literal

from pydantic import BaseModel

from pydantic_ai import Agent


class Ticket(BaseModel):
    order_id: str
    issue: Literal['late', 'damaged', 'wrong item']


agent = Agent(
    'sarvam:sarvam-105b',
    output_type=Ticket,
    instructions='Extract the support ticket from the message.',
)
result = agent.run_sync('मेरा ऑर्डर A-1042 टूटा हुआ आया है, कृपया मदद करें।')
print(repr(result.output))
#> Ticket(order_id='A-1042', issue='damaged')
```

## Reasoning

Set the unified [`thinking`](../capabilities/thinking.md) setting to control how much a model reasons:

```python
from pydantic_ai import Agent, ModelSettings

agent = Agent('sarvam:sarvam-105b', model_settings=ModelSettings(thinking='high'))
...
```

It's sent as the closest `reasoning_effort` the model accepts:

| Models | Without `thinking` | `thinking=False` | Efforts |
|---|---|---|---|
| `sarvam-105b` | Reasons | Turns reasoning off | `'low'`, `'medium'`, `'high'` |
| `sarvam-105b-conversations` | Doesn't reason | Not sent | None: the setting is ignored |
| `glm5.3`, `glm5.3-flash` | Reasons | Sends `'low'`, as GLM can't turn reasoning off | `'low'`, `'high'`, `'max'` |
| `deepseekv4.1-flash-*` | Reasons | Turns reasoning off | `'low'`, `'high'`, `'max'` |
| `qwen38-27b` | Reasons | Turns reasoning off | `'low'`, `'medium'`, `'high'` |
| `gemma4` | Doesn't reason | Turns reasoning off | `'low'`, `'high'`, `'max'` |

Reasoning counts toward [`max_tokens`][pydantic_ai.settings.ModelSettings.max_tokens]. `glm5.3` reasons at `'max'` effort by default and stops after 2,048 output tokens, so on a longer task it can run out before it answers, which raises [`OutputTokenLimitExceeded`][pydantic_ai.exceptions.OutputTokenLimitExceeded]. Set both:

```python
from pydantic_ai import Agent, ModelSettings

agent = Agent('sarvam:glm5.3', model_settings=ModelSettings(thinking='high', max_tokens=16_384))
...
```

## Structured output

`sarvam-105b` and `qwen38-27b` skip reasoning when a request forces a tool call or sets a `response_format`, whatever the effort, and their answers get worse. So on these two models:

- An `output_type` that doesn't pick a mode uses [Prompted Output](../output.md#prompted-output), where other models use [Tool Output](../output.md#tool-output).
- [`ToolOutput`][pydantic_ai.output.ToolOutput] offers the output tool without forcing a call to it, unless you turn reasoning off with `thinking=False`.
- [`NativeOutput`][pydantic_ai.output.NativeOutput] always answers without reasoning. Use it for simple extraction, not for answers the model has to work out.

On `glm5.3-flash`, the default Tool Output is more reliable than `NativeOutput`.

`gemma4` and `sarvam-105b-conversations` can keep repeating tool calls when every step has to call one, so Pydantic AI doesn't force tool calls on them, and an explicit [`tool_choice`][pydantic_ai.settings.ModelSettings.tool_choice] that forces one raises a [`UserError`][pydantic_ai.exceptions.UserError].

## Prompt caching

Sarvam caches long repeated prompts without any configuration, and reports the cached tokens as [`cache_read_tokens`][pydantic_ai.usage.RunUsage.cache_read_tokens].

On `gemma4`, send the same [`x-session-affinity`](https://docs.sarvam.ai/api/token-factory/chat-completions#session-affinity-for-multi-turn-conversations) header on every turn of a conversation, so that each turn is more likely to find the previous one in the cache:

```python
from uuid import uuid4

from pydantic_ai import Agent, ModelSettings

agent = Agent('sarvam:gemma4')
session = ModelSettings(extra_headers={'x-session-affinity': str(uuid4())})

first = agent.run_sync('Plan a day in Jaipur.', model_settings=session)
second = agent.run_sync(
    'Now add a stop for lunch.',
    message_history=first.all_messages(),
    model_settings=session,
)
...
```

Use a new random ID for each conversation, without any personal data in it. Sarvam currently supports the header only on `gemma4`.

## Images

`gemma4`, `glm5.3-flash`, `qwen38-27b` and the `deepseekv4.1-flash-*` models read images. Sarvam doesn't fetch image URLs, so pass a [`BinaryContent`][pydantic_ai.messages.BinaryContent], or set `force_download=True` on an [`ImageUrl`][pydantic_ai.messages.ImageUrl] for Pydantic AI to download the image and send its content:

```python
from pydantic_ai import Agent, ImageUrl

agent = Agent('sarvam:gemma4')
result = agent.run_sync(
    [
        'What company is this logo from?',
        ImageUrl(url='https://iili.io/3Hs4FMg.png', force_download=True),
    ]
)
print(result.output)
"""
This is the logo for Pydantic, a data validation and settings management library in Python.
"""
```

None of these models read PDFs, audio or video.

## Embeddings

Sarvam also serves an [embedding model](https://docs.sarvam.ai/api/token-factory/embeddings-api), `embeddinggemma-2`, which you can use with an [`Embedder`][pydantic_ai.embeddings.Embedder]. It expects a prefix that says what each text is for, and Sarvam doesn't add one for you:

```python {title="sarvam_embeddings.py"}
from pydantic_ai import Embedder

embedder = Embedder('sarvam:embeddinggemma-2')


async def main():
    documents = await embedder.embed_documents(
        ['title: none | text: Refunds reach your bank account in 5 to 7 working days.']
    )
    query = await embedder.embed_query('task: search result | query: when do I get my money back?')
    print(len(documents.embeddings[0]), len(query.embeddings[0]))
    #> 768 768
```

See [every prefix](https://docs.sarvam.ai/api/token-factory/models/embeddinggemma-2#task-prefixes). The [`dimensions`][pydantic_ai.embeddings.EmbeddingSettings.dimensions] setting isn't supported: Sarvam rejects it with a 400. See [Embeddings](../embeddings.md) for more.

## Errors

Sarvam answers a wrong API key with a 403, which raises [`ModelAuthenticationError`][pydantic_ai.exceptions.ModelAuthenticationError].

## Custom HTTP client

You can customize the `SarvamProvider` with a custom `httpx2.AsyncClient`:

```python
from httpx2 import AsyncClient

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.sarvam import SarvamProvider

custom_http_client = AsyncClient(timeout=30)
model = OpenAIChatModel(
    'sarvam-105b',
    provider=SarvamProvider(api_key='your-sarvam-api-key', http_client=custom_http_client),
)
agent = Agent(model)
...
```
