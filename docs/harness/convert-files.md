---
title: Convert Files
description: "Convert images in a format the model rejects, such as HEIC, AVIF, or BMP, into JPEG or PNG before each request."
---

# Convert Files

Convert images in a format the model rejects, such as HEIC, AVIF, BMP, TIFF, or GIF, into JPEG or PNG before each request, so the model reads the image itself instead of the request failing or the image being dropped. Use it on an agent that accepts photos or screenshots from users, or tools that return images, when the model behind it takes only a few image types.

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: Convert Files: send each image in a type the model reads
    accDescr: A user prompt, tool result or capability data carries an image in a format the model's profile does not list. Before each model request, the ConvertFiles capability checks the image's media type against the profile's supported image media types. A listed type is sent as it is. An unlisted type is converted to JPEG or PNG, and the converted copy goes to the model while the message history keeps the original.
    source(["image in a prompt, tool result<br/>or capability data"])
    check{"media type in the<br/>model's profile?"}
    convert["ConvertFiles()<br/>HEIC, HEIF, AVIF to JPEG<br/>others to PNG"]:::capability
    model(["model request"])
    history["message history<br/>keeps the original"]
    source --> check
    check -->|"listed"| model
    check -->|"not listed"| convert
    convert -->|"converted copy"| model
    source --> history
    classDef capability stroke:#E520E9,stroke-width:2px
```

## Usage

Install the `convert-files` extra, which includes Pillow and `pillow-heif`; without them, importing `ConvertFiles` raises an `ImportError` naming the extra.

```bash
pip/uv-add "pydantic-ai-harness[convert-files]"
```

```python
import io

from PIL import Image

from pydantic_ai import Agent, BinaryContent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness import ConvertFiles


def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    part = messages[0].parts[-1]
    assert isinstance(part, UserPromptPart) and not isinstance(part.content, str)
    image = part.content[1]
    assert isinstance(image, BinaryContent)
    return ModelResponse(parts=[TextPart(f'The model received {image.media_type}')])


# A model that reads only JPEG and PNG, so the BMP below is converted.
model = FunctionModel(respond, profile=ModelProfile(supported_image_media_types=frozenset({'image/jpeg', 'image/png'})))
agent = Agent(model, capabilities=[ConvertFiles()])

buffer = io.BytesIO()
Image.new('RGB', (8, 8), 'red').save(buffer, format='BMP')
photo = BinaryContent(buffer.getvalue(), media_type='image/bmp')

result = agent.run_sync(['What is in this image?', photo])
print(result.output)
#> The model received image/png
```

The history keeps the BMP; only the request to the model carries the PNG. A HEIC photo works the same way, and is sent as JPEG.

## What gets converted

Before each model request, `ConvertFiles` looks at the [`ModelProfile`][pydantic_ai.profiles.ModelProfile] of the model that serves that request. Every `BinaryContent` image in a user prompt, a tool result or capability data that can carry files (like a background tool's result, or content from a capability at `'none'` authority) whose media type is not in the profile's `supported_image_media_types` is converted:

- HEIC, HEIF, and AVIF images become JPEG, since a PNG of a phone photo is several times larger. If the profile lists no JPEG, they become PNG.
- Every other image, such as BMP, TIFF, or GIF, becomes PNG. If the profile lists no PNG, it becomes JPEG. A GIF keeps its first frame, and an image in a mode PNG can't hold, such as a CMYK TIFF, becomes RGBA.
- An image whose type the profile lists is sent as it is.
- A profile that lists neither JPEG nor PNG leaves the image as it is.

The conversion applies to the request only. The message history keeps the original image, so a later request served by a model that reads the original type, for example after a fallback, gets the original. A converted tool-result image keeps its `identifier`.

A model whose profile has no `supported_image_media_types` reads any image, so nothing is converted for it. A model with `supports_image_input=False` is skipped too: it needs [`FileUnderstanding`][pydantic_ai.capabilities.FileUnderstanding] or the tool-result note, not a different image type. If an image fails to convert, for example corrupt bytes labelled `image/heic`, it is sent as it was and the run continues.

Only raster formats are decoded: HEIF, AVIF, BMP, TIFF, GIF, JPEG, PNG, and WebP. Pillow identifies a file by its content, not by the media type it is labelled with, so a file in any other format Pillow can open, such as EPS, is left as it is. An image with more than `max_pixels` pixels (width times height, `25_000_000` by default) is sent as it is, without being decoded, and so is one Pillow rejects as a decompression bomb.

## What it does not do

- Files given by URL are not converted: only bytes are, since converting a URL would mean downloading it.
- Audio, video, and documents are not converted.
- Images are not resized. Downscaling large images is planned with [pydantic/pydantic-ai#12403](https://github.com/pydantic/pydantic-ai/issues/12403).

## Composition

With [`FileUnderstanding`][pydantic_ai.capabilities.FileUnderstanding], `ConvertFiles` declares its ordering ahead of `FileUnderstanding`, so images are converted first regardless of which order you list them in `capabilities=[...]`:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import FileUnderstanding
from pydantic_ai_harness import ConvertFiles

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[ConvertFiles(), FileUnderstanding(fallback_subagent_model='{{ openai:medium }}')],
)
```

A converted image is one the model can read, so `FileUnderstanding` leaves it alone instead of replacing it with a text description, while still handling non-image files and images that fail to convert.

With [`ModelFallback`][pydantic_ai.capabilities.ModelFallback], each candidate is judged on its own profile, so one that reads HEIC receives the original and one that doesn't receives a conversion. A [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] has no profile of its own, because which of its models answers is not known when the request is prepared, so `ConvertFiles` leaves its requests alone. Use `ModelFallback` to get per-candidate conversion.

## Caching

History sends the original image on every turn, so converted images are kept in a bounded cache, keyed by a hash of the media type and bytes plus the target type. `max_cached` (default `128`) bounds the entry count and `max_cached_bytes` (default `64 << 20`, 64 MiB) bounds the total cached bytes; setting either to `0` keeps none. An image whose converted bytes exceed `max_cached_bytes` is skipped without evicting existing entries, and older entries are dropped least recently used first until both limits hold. The cache lives on the `ConvertFiles` instance, so one instance shared by several runs shares its cache. It is not used under a durable execution engine; see [Durable execution](#durable-execution).

## Telemetry

Each conversion emits a `convert_file` span with these attributes:

- `pydantic_ai.convert_files.source_media_type` and `pydantic_ai.convert_files.target_media_type`
- `pydantic_ai.convert_files.source_bytes` and `pydantic_ai.convert_files.target_bytes`
- `pydantic_ai.convert_files.cache_hit`: `True` when the converted image came from the cache
- `pydantic_ai.convert_files.outcome`: `converted`, or `failed` when the image could not be converted
- `pydantic_ai.convert_files.error`: why a conversion failed, only when `trace_include_content` is enabled

A failed conversion sends the original, so its span is not marked as an error. The span holds no image content, including when `trace_include_content` is enabled. An image that needs no conversion emits no span.

## Durable execution

Under a durable execution engine, each conversion runs as a durable operation named `convert`, under the capability's `id` (`convert_files` by default). The conversions of one request are scheduled together. The engine records each result once and does not compute it again on replay, so a replay does not depend on the Pillow or codec build, and the work runs in an activity or step rather than in workflow code, so Temporal's workflow task deadline does not apply to it. A recorded operation is part of the run's history, so `id` must stay the same for a run to replay.

The image goes through the engine's payloads as base64, into the operation and back out as the converted image. On [Temporal](temporal.md), the [payload size limit](temporal.md#large-payloads) applies, so an image larger than about 1.5 MB, or one whose converted copy is, fails the operation. History sends the original each turn, so the operation runs again on every request that carries the image, and the instance cache described above is not used: whether an operation is scheduled depends only on the messages, so a replay on another worker makes the same calls.

Outside a durable engine, the conversion runs in a worker thread, so it does not block the event loop.

See the [source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/convert_files/).

## API reference

::: pydantic_ai_harness.ConvertFiles
