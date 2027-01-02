---
description: 'Use native Cloudflare Workers AI chat, decision, Clairic extraction, embedding and image models with shared account configuration.'
---

# Cloudflare Workers AI

Use the prefix and interface for your task:

| Interface | Prefix | Native Workers AI task | Adapter |
| --- | --- | --- | --- |
| `Agent` | `cloudflare:` | Chat, including supported vision inputs | [`CloudflareChatModel`][pydantic_ai.models.cloudflare.CloudflareChatModel] |
| `Agent` | `cloudflare-decisions:` | Clef decisions | [`CloudflareDecisionsModel`][pydantic_ai.models.cloudflare_decisions.CloudflareDecisionsModel] |
| `Agent` | `cloudflare-clairic:` | Clairic typed extraction, estimates and forecasts | [`CloudflareClairicModel`][pydantic_ai.models.cloudflare_clairic.CloudflareClairicModel] |
| `Embedder` | `cloudflare:` | Text embeddings | [`CloudflareEmbeddingModel`][pydantic_ai.embeddings.cloudflare.CloudflareEmbeddingModel] |
| `ImageGenerator` | `cloudflare:` | Image generation and editing | [`CloudflareImageGenerationModel`][pydantic_ai.images.cloudflare.CloudflareImageGenerationModel] |

Any full Workers AI model ID is accepted; the autocomplete list is representative, and constructing a
model makes no catalog request.

These models run on Cloudflare. Third-party model routing through AI Gateway, speech/realtime, and
standalone reranking, classification, translation and image-to-text APIs are outside these adapters.

## Install and authenticate

For chat and embeddings, install `pydantic-ai-slim[openai]`. Clef, Clairic and native image generation need
only `pydantic-ai-slim`; importing their adapters does not import the OpenAI SDK.

Create a [Cloudflare API token with Workers AI access](https://developers.cloudflare.com/workers-ai/get-started/rest-api/)
and set the token and account ID:

```bash
export CLOUDFLARE_API_TOKEN='your-api-token'
export CLOUDFLARE_ACCOUNT_ID='your-account-id'
```

## Chat and vision

```python {test="skip - needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN" gateway_toggle="skip"}
from pydantic_ai import Agent

agent = Agent('cloudflare:@cf/meta/llama-4-scout-17b-16e-instruct')
result = agent.run_sync('Explain how a shipping delay affects an order.')
print(result.output)
```

Cloudflare's [Chat Completions endpoint](https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/)
supports most Workers AI text-generation models. Tool calling, vision and structured-output behavior
depend on the selected model. Profiles are conservative for unlisted models; pass an explicit
`profile` when enabling additional capabilities you have verified.

With `Agent`, `cloudflare:` always selects the chat adapter, `cloudflare-decisions:` the
[decision adapter](#decisions), and `cloudflare-clairic:` the [Clairic adapter](#clairic-extraction-estimates-and-forecasts). `Agent` does not validate catalog tasks; embedding and image IDs
require `Embedder` and `ImageGenerator` respectively.

## Embeddings

```python {test="skip - needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN" gateway_toggle="skip"}
from pydantic_ai import Embedder

embedder = Embedder('cloudflare:@cf/baai/bge-small-en-v1.5')
result = embedder.embed_query_sync('How can I track my order?')
print(len(result.embeddings[0]))
```

`Embedder` uses the OpenAI-compatible embeddings endpoint with the same account credentials.
Model-specific dimension limits are enforced by Workers AI.

## Image generation

```python {test="skip - needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN" gateway_toggle="skip"}
from pydantic_ai import ImageGenerator

generator = ImageGenerator('cloudflare:@cf/black-forest-labs/flux-2-klein-4b')
result = generator.generate_sync(
    'A watercolor illustration of a delivery bicycle.',
    settings={'dimensions': (1024, 1024)},
)
```

FLUX.2 uses multipart requests, including for text-only generation, and accepts up to four reference
images named by their position. Pass binary images or image URLs through `images`; URLs are downloaded
and sent inline. Cloudflare's reference-image size limits apply; the adapter does not resize inputs.
Other JSON image models, including Stable Diffusion XL, accept text prompts through this adapter.
Provider-side uploaded file IDs are unsupported.

[`CloudflareImageGenerationSettings`][pydantic_ai.images.cloudflare.CloudflareImageGenerationSettings]
exposes native steps, seed, guidance and negative-prompt controls. Their
availability and ranges depend on the selected model. `dimensions` maps to width/height except on
FLUX.1 Schnell, which has no size control and rejects geometry settings before making a request.
`aspect_ratio` maps to integer dimensions preserving the requested ratio with the longest edge at most
1024 pixels; model-specific size limits are enforced by Workers AI. Explicit `dimensions` are forwarded unchanged.

The image models accept the following Cloudflare-specific settings:

- `cloudflare_steps` — the number of sampling steps.
- `cloudflare_seed` — a seed for reproducible generation.
- `cloudflare_guidance` — the guidance scale.
- `cloudflare_negative_prompt` — text describing what to avoid.

## Decisions

[`CloudflareDecisionsModel`][pydantic_ai.models.cloudflare_decisions.CloudflareDecisionsModel] runs agents on
[Clef](https://developers.cloudflare.com/workers-ai/models/clef/) and
[Clef Flash](https://developers.cloudflare.com/workers-ai/models/clef-flash/). These are
[decision models](decision.md): they answer yes/no, pick-one, and rubric questions with probabilities.
Use an agent's `output_type` to define those questions.

Select either model with the `cloudflare-decisions:` prefix:

```python {test="skip - needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN" gateway_toggle="skip"}
from pydantic_ai import Agent

agent = Agent(
    'cloudflare-decisions:@cf/cloudflare/clef-flash',
    output_type=bool,
    instructions='Does this report describe an urgent production incident?',
)
result = agent.run_sync('All production API requests return 503. Please help urgently.')
print(result.output)
```

The [Decision models guide](decision.md) explains supported output types, tool routing, confidence,
and fallback to a language model.

## Configure the provider

Pass a [`CloudflareProvider`][pydantic_ai.providers.cloudflare.CloudflareProvider] to set the token,
account ID, or HTTP client explicitly:

```python {gateway_toggle="skip"}
from pydantic_ai.models.cloudflare_decisions import CloudflareDecisionsModel
from pydantic_ai.providers.cloudflare import CloudflareProvider

model = CloudflareDecisionsModel(
    '@cf/cloudflare/clef',
    provider=CloudflareProvider(api_key='your-api-token', account_id='your-account-id'),
)
```

For connection-based configuration, put the account in `base_url` and pass the token as `api_key`.
An explicit `base_url` takes precedence over `account_id` and its environment variable:

```python {gateway_toggle="skip"}
from pydantic_ai.models.cloudflare_decisions import CloudflareDecisionsModel
from pydantic_ai.providers.cloudflare import CloudflareProvider

model = CloudflareDecisionsModel(
    '@cf/cloudflare/clef-flash',
    provider=CloudflareProvider(
        api_key='your-api-token',
        base_url='https://api.cloudflare.com/client/v4/accounts/your-account-id',
    ),
)
```

The provider also accepts a custom `httpx2.AsyncClient` through `http_client`.

## Decision image inputs

Both models accept up to four PNG, JPEG, or WebP images. Pass
[`BinaryContent`][pydantic_ai.messages.BinaryContent] or [`ImageUrl`][pydantic_ai.messages.ImageUrl]
in the prompt; image URLs are downloaded and sent inline. Cloudflare's
[image limits](https://developers.cloudflare.com/workers-ai/models/clef/) apply to the decoded images.

```python {test="skip - needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN" gateway_toggle="skip"}
from pathlib import Path
from typing import Literal

from pydantic_ai import Agent, BinaryContent

agent = Agent(
    'cloudflare-decisions:@cf/cloudflare/clef-flash',
    output_type=Literal['kiwi', 'apple'],
    instructions='Which fruit is shown?',
)
result = agent.run_sync(
    ['Identify this fruit.', BinaryContent(data=Path('fruit.jpg').read_bytes(), media_type='image/jpeg')]
)
print(result.output)
```

## Decision settings and limits

[`DecisionModelSettings`][pydantic_ai.models.decision.DecisionModelSettings] provides the shared decision
thresholds. `timeout`, `extra_headers`, and `extra_body` are forwarded to Workers AI. Generic sampling
settings, including `temperature`, are ignored because Clef rejects them.

Field aliases and route names are mapped to Cloudflare-compatible question IDs when needed; returned answers
retain their original names.

The [model profile](../api/profiles.md) sets these context windows:

| Model ID | Context window |
| --- | --- |
| `@cf/cloudflare/clef` | 65,536 tokens |
| `@cf/cloudflare/clef-flash` | 24,576 tokens |

Both profiles allow up to 255 options in a pick-one question and 10 levels in a rubric. Workers AI accepts
at most 64 questions and four images per request. Requests over those transport limits raise
[`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] before being sent, so a
[`FallbackModel`](overview.md#fallback-model) can take over.

## Clairic extraction, estimates and forecasts {#clairic-extraction-estimates-and-forecasts}

[`CloudflareClairicModel`][pydantic_ai.models.cloudflare_clairic.CloudflareClairicModel] runs
[Clairic](https://developers.cloudflare.com/workers-ai/models/clairic/), Cloudflare's preview model
for typed extraction, estimation and forecasting, and
[Clairic Flash](https://developers.cloudflare.com/workers-ai/models/clairic-flash/), its faster variant.
Cloudflare describes Clairic as in preview and Clairic Flash as in early research preview, so expect their
behavior and limits to change. Select either with the `cloudflare-clairic:` prefix. The adapter uses the same
authentication and [`CloudflareProvider`][pydantic_ai.providers.cloudflare.CloudflareProvider] configuration as the
other Cloudflare adapters, and needs nothing beyond `pydantic-ai-slim`.
Clairic requires structured output, so Pax does not suggest it in its chat model picker.

<!-- test="skip": needs a live Cloudflare account and network access -->
```python {test="skip" gateway_toggle="skip"}
from datetime import date
from typing import Annotated

from pydantic import BaseModel, Field

from pydantic_ai import Agent
from pydantic_ai.models.cloudflare_clairic import ClairicField


class Invoice(BaseModel):
    """Values read from an invoice."""

    invoice_number: str | None
    total: Annotated[float, ClairicField(unit='USD', decimals=2)] = Field(description='Total stated in the invoice')
    due_date: date | None = Field(description='Due date stated in the invoice')
    purchase_order: str | None


agent = Agent('cloudflare-clairic:@cf/cloudflare/clairic', output_type=Invoice)
result = agent.run_sync(
    'Invoice INV-2291, issued 2026-09-02, total $1,080 including shipping, payment due 2026-10-02.'
)
print(result.output)
print(result.response.provider_details)
```

Clairic defaults to native structured output. You can also explicitly use
[`NativeOutput`](../output.md#native-output). Supply one structured output type; function tools,
provider-native tools, tool output, prompted output and free-text generation are unsupported. A streamed run
yields the whole answer as one event.
Use field names and `Field(description=...)` to describe each task.

| Output field | Native Clairic field | Notes |
| --- | --- | --- |
| `str` | `text` | Extracted text, with source spans when available. |
| `bool` | `boolean` | A generated yes or no answer, `None` when nullable and absent. |
| `int` | `number`, `integer=true` | Extract an integer. |
| `float` | `number` | Extract a number. |
| `Literal['a', 'b']` of strings, or a string `Enum` | `enum` with the allowed values | The answer is one of the values; a `Literal` is validated by Pydantic as usual. |
| `date`, `time`, `datetime` | `date`, `time`, `datetime` | Native ISO values validated by Pydantic. No timezone is added to naive timestamps. |
| `timedelta` | `duration`, `unit=seconds` | Native seconds become a Python duration. |
| `Annotated[float, ClairicField(kind='duration', unit='months')]` | `duration` | Numeric duration retains its requested unit, including calendar months and years. |
| `list[str]`, `list[float]`, `list[date]` | `list` with `items=text`, `number`, `date` | Lists normally return `[]` when no values match. |
| `list[int]` | `list` with `items=number`, `integer=true` | A list of integers. |
| `ClairicNumberEstimate` | `estimate` | Numeric point prediction and full distribution. |
| `ClairicDateEstimate` | `estimate` | Date point prediction and full distribution. |
| `ClairicForecast` | `forecast` | Numeric forecast arrays and per-step distributions. |
| Nullable supported fields | Same native field | Native `null` remains `None`; guesses never replace missing values. |
| Fields that do not allow `None` | Same native field with `nullable=false` | Text, number, boolean and enum fields always get an answer; date, time, datetime and duration fields can still return `null`. |

Nested objects other than the distribution types, integer and non-string enums, non-null unions, arbitrary
JSON Schema constraints and nullable list items are unsupported. Clairic's `integer` flag applies to scalar
numbers, numeric durations and number lists; `list[int]` is an integer number list. Cloudflare's `compute` field type is not exposed yet:
[#17824](https://github.com/pydantic/pydantic-ai/issues/17824) tracks it. Unsupported field schemas raise
[`UserError`][pydantic_ai.exceptions.UserError] before HTTP.
A field whose type does not allow `None` is sent with `nullable: false`. Text, number, boolean and enum fields
then always get an answer, so when the input lacks the value the answer is a guess that output validation cannot
tell from a read one. Date, time, datetime and duration fields still answer `null` when the value is absent,
whatever `nullable` says, and validation then rejects the answer. Declare the field `X | None` for information
that may be absent: it keeps Cloudflare's default, which lets Clairic answer `null`.

### Field controls

[`ClairicField`][pydantic_ai.models.cloudflare_clairic.ClairicField] is a frozen marker for `Annotated`
fields. Python result types infer native `type` and list `items`; the marker supplies native controls.
Controls incompatible with the result type fail before HTTP. The marker leaves ordinary Python values
as ordinary values; use the distribution result types for estimates and forecasts.

| Control | Applies to | Meaning |
| --- | --- | --- |
| `kind='duration'` | Numeric durations | Distinguish a numeric duration from a number; other native kinds follow the Python type. |
| `unit` | Numbers, durations, lists, estimates, forecasts | Unit label. Duration units: seconds, minutes, hours, days, weeks, months, years. |
| `integer` | Scalar numbers, numeric durations, number lists | Integer precision; inferred for `int`. |
| `decimals` | Numbers, durations, number lists | Zero to six decimal places. Integer precision permits zero decimal places. |
| `min`, `max` | Estimates, forecasts | Required bounds, with `min < max`. Date estimates take Python `date` bounds. |
| `step` | Estimates, forecasts | Positive grid spacing; dates also accept `'month'` or `'year'`. Numeric date spacing is in days. |
| `scale` | Estimates, forecasts | `'linear'` or `'log'`; log grids require positive numeric bounds. |
| `null_threshold` | Dates, times, datetimes and durations | Probability threshold above which `value` becomes null; greater than zero and at most one. Native default: 0.5. |
| `horizon` | Forecasts | Required number of steps, from one to 64. |
| `interval` | Forecasts | Required: `'step'`, `'minute'`, `'hour'`, `'day'`, `'week'`, `'month'`, `'quarter'`, `'year'`. |

For `timedelta`, the adapter requests seconds. To retain another unit, use a numeric duration.
It does not convert calendar months or years into a fixed number of seconds.

### Estimates and forecasts

Use [`ClairicNumberEstimate`][pydantic_ai.models.cloudflare_clairic.ClairicNumberEstimate],
[`ClairicDateEstimate`][pydantic_ai.models.cloudflare_clairic.ClairicDateEstimate] or
[`ClairicForecast`][pydantic_ai.models.cloudflare_clairic.ClairicForecast] directly as output fields:

<!-- test="skip": needs a live Cloudflare account and network access -->
```python {test="skip" gateway_toggle="skip"}
from datetime import date, timedelta
from typing import Annotated

from pydantic import BaseModel, Field

from pydantic_ai import Agent
from pydantic_ai.models.cloudflare_clairic import (
    ClairicDateEstimate,
    ClairicField,
    ClairicForecast,
    ClairicNumberEstimate,
    CloudflareClairicModelSettings,
)


class Predictions(BaseModel):
    """Payment estimates and a weekly collections forecast."""

    payment_days: Annotated[
        ClairicNumberEstimate, ClairicField(min=0, max=120, step=1)
    ] = Field(description='Days after issue until payment')
    payment_date: Annotated[
        ClairicDateEstimate,
        ClairicField(min=date(2026, 10, 1), max=date(2027, 1, 31), step=1),
    ] = Field(description='Date on which the invoice will be paid')
    collections: Annotated[
        ClairicForecast,
        ClairicField(min=0, max=1000, step=10, horizon=3, interval='week', unit='USD'),
    ] = Field(description='Collections for each of the next three weeks')
    service_duration: timedelta


settings = CloudflareClairicModelSettings(
    cloudflare_clairic_reference_date=date(2026, 10, 19),
    cloudflare_clairic_include_quantiles=True,
    cloudflare_clairic_return_state_text=True,
)
agent = Agent('cloudflare-clairic:@cf/cloudflare/clairic', output_type=Predictions, model_settings=settings)
result = agent.run_sync(
    'Invoice issued 2026-10-01, net 30. Past payment times: 24, 28, 31, 29 and 27 days. '
    'Weekly collections: 100, 120 and 150 USD. Service duration: 90 minutes.'
)
print(result.output.payment_date.value)
print(result.output.payment_date.median)
print(result.output.collections.steps[0].p10)
```

Estimates preserve `value`, `mean`, `median`, `p10`, `p90`, optional `quantiles`, `p_below` and `p_above`.
Date estimates parse dates throughout and may omit tail probabilities. Forecasts preserve independent
`value`, `median`, `p10` and `p90` arrays plus `steps`, each a numeric estimate. Native forecast steps do
not need a `type` discriminator. Point values can differ from medians; the adapter never substitutes
one for the other. Requesting quantiles adds 99 percentiles to each estimate, including forecast steps.
Extra native distribution fields are retained. Raw answers remain available in `provider_details`.

### Uncertainty and source spans

`result.response.provider_details` retains native `answers`, including `value`, `guess`, `p_null`,
`confidence`, `confidences`, `span`, `spans` and complete distributions when returned. It retains native
`usage`, `truncated` and additional provider response fields. `RequestUsage` includes input/output tokens
and additional integer usage counters. Confidence and null probability describe different uncertainties;
a confident guess can accompany a null value. Typed values and uncertainty scores do not guarantee
correct answers, including for text lists. See Cloudflare's
[interpretation guidance](https://developers.cloudflare.com/workers-ai/concepts/extraction-models/).

`field_names` maps native answer IDs to output field aliases. Valid aliases are retained; if an alias
is invalid, all fields receive safe IDs to avoid collisions. Original field names and descriptions
remain in each field's instructions.

Source offsets index `state_text`. The adapter requests that text by default and stores it only when Cloudflare
returns it: a multi-turn state is the whole serialized history, so a response never stores the submitted state
itself. For one user text, the submitted string is the original text. Multipart conversation history is serialized as a JSON
array of role/content entries, including system prompts, assistant text and validation retries. Inspect
`state_text` before applying offsets to documents. `provider_details['truncated']` is `True` when Cloudflare reports a generated answer or list as invalid or incomplete; the finish reason stays `stop`, since `truncated` reports invalid or incomplete output, not an output-token limit.

### Images, PDFs and request settings

Clairic accepts PNG, JPEG and WebP images, and PDFs, inline. Pass
[`BinaryContent`][pydantic_ai.messages.BinaryContent], [`ImageUrl`][pydantic_ai.messages.ImageUrl] or
[`DocumentUrl`][pydantic_ai.messages.DocumentUrl] in the prompt. Cloudflare's
[documented limits](https://developers.cloudflare.com/workers-ai/models/clairic/) apply to both models:
at most 32 images and rendered PDF pages combined, 4 MiB per image or PDF, and a 16 MiB request body. The
client rejects a request with more than 32 images and PDFs before downloading anything, rejects a file over
4 MiB (URLs are downloaded with that limit), and rejects a serialized body over 16 MiB before sending. It
cannot count a PDF's pages, so Cloudflare enforces the page total. Each of these rejections raises
[`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError] before the request is sent, so a
[`FallbackModel`](overview.md#fallback-model) can take over. Image- and PDF-only prompts use an empty
state; mixed text and history include numbered `<image N>` and `<document N>` markers.

[`CloudflareClairicModelSettings`][pydantic_ai.models.cloudflare_clairic.CloudflareClairicModelSettings]
exposes `cloudflare_clairic_reference_date` (Python date or ISO string),
`cloudflare_clairic_include_quantiles` (default false) and `cloudflare_clairic_return_state_text`
(default true). Returned text echoes the submitted state in the response, so a long multi-turn history makes
each response larger; disable it when you do not read spans, and no response stores the state.

Clairic forwards standard `timeout`, `extra_headers` and `extra_body`; generic tuning settings are ignored.
To preserve output validation and span correspondence, `extra_body` cannot replace `model`, `state`,
`fields`, `images`, `documents` or `options`. Other body overrides apply after typed settings, including `reference_date`.
Both models have a 65,536-token context window. A text-only request that does not fit is rejected without
truncating the input. For requests with media, Cloudflare's model pages also say Clairic truncates the text state to
fit the remaining space.
Clairic has no top-level instructions, so the agent's instructions and the output description are repeated in every
field's `instructions`; with many fields, long instructions use that window and the billed input several times over.
