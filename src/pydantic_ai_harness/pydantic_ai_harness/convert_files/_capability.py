"""Convert images the model can't read into a type it can, for each request."""

from __future__ import annotations

import hashlib
import io
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, TypeVar

import anyio
import anyio.to_thread
from anyio.lowlevel import RunVar

try:
    from PIL import Image, ImageOps, UnidentifiedImageError
    from pillow_heif import register_heif_opener  # pyright: ignore[reportUnknownVariableType]
except ImportError as _import_error:
    raise ImportError(
        'Pillow and `pillow-heif` are required for `ConvertFiles`. Install `pydantic-ai-harness[convert-files]`.'
    ) from _import_error

from pydantic_ai import BinaryContent, RunContext
from pydantic_ai._utils import gather
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, FileUnderstanding, durable_operation
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelRequestPart, ToolReturnPart, UserPromptPart
from pydantic_ai.tools import AgentDepsT

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext

register_heif_opener()

_PHOTO_SOURCES = frozenset({'image/heic', 'image/heif', 'image/avif'})
"""Photographic formats, converted to JPEG where the model reads it: a PNG of a phone photo is several times larger."""

_DECODABLE_FORMATS = ('HEIF', 'AVIF', 'BMP', 'TIFF', 'GIF', 'JPEG', 'PNG', 'WEBP')
"""The Pillow formats `ConvertFiles` decodes, as raster formats only. Pillow identifies a file by its content, not by
the media type it is labelled with, so without the list a file labelled `image/heic` could be opened by a plugin such
as EPS, which runs Ghostscript on it."""

_JPEG_QUALITY = 90
_PNG_MODES = frozenset({'1', 'L', 'LA', 'I', 'P', 'RGB', 'RGBA'})
# Bound concurrent Pillow decodes per event loop, keeping decoded pixel buffers bounded and
# leaving AnyIO's shared worker threads available for other work.
_MAX_CONCURRENT_CONVERSIONS = 2
_CONVERSION_LIMITER: RunVar[anyio.CapacityLimiter] = RunVar('_CONVERSION_LIMITER')

_T = TypeVar('_T')

_Key = tuple[str, str]
"""The cache key: the digest of an image and the media type it is converted to."""


@dataclass
class ConvertFiles(AbstractCapability[AgentDepsT]):
    """Convert images the model can't read into a type it can, so the model reads the image itself.

    Before each attempt at a request, every image in a user prompt or a tool result whose media type the
    [`ModelProfile`][pydantic_ai.profiles.ModelProfile] of the model serving that attempt leaves out of
    `supported_image_media_types` is converted: to JPEG for a HEIC, HEIF or AVIF photo and to PNG for anything
    else, or to whichever of the two the model reads. The converted image goes out with that request only; the
    message history keeps the original, so a later model that reads the original type gets it.

    A model whose profile lists no image media types reads any image, so nothing is converted for it, and one that
    doesn't read images at all is left to [`FileUnderstanding`][pydantic_ai.capabilities.FileUnderstanding] or the
    tool-result note. An image that fails to convert, such as a corrupt file, one in a format outside the
    raster formats `ConvertFiles` decodes, or one larger than `max_pixels`, is sent as it was. A file given by URL
    is left as it is: only bytes are converted.

    Under a durable execution engine the conversion is a durable operation named `convert`, recorded once per
    request and not recomputed on replay.
    """

    telemetry_namespace = 'convert_files'

    _: KW_ONLY

    max_cached: int = 128
    """How many converted images to keep, most recently used first; `0` keeps none. History sends the original
    again each turn, so the same image would otherwise be converted on every request. Not used under a durable
    execution engine, where the recorded operation takes its place."""

    max_cached_bytes: int = 64 << 20
    """Total bytes of converted images to keep in the cache (64 MiB by default); `0` keeps none. An image larger
    than this is not cached, and older entries are evicted until both `max_cached` and `max_cached_bytes` hold."""

    max_pixels: int = 25_000_000
    """Images with more pixels than this (width times height) are sent as they are, without being decoded."""

    id: str | None = 'convert_files'
    """One per agent by default: two resolve to one through `combine`, which keeps the last."""

    _cache: OrderedDict[_Key, bytes] = field(default_factory=OrderedDict[_Key, bytes], init=False, repr=False)
    _cached_bytes: int = field(default=0, init=False, repr=False)

    def get_ordering(self) -> CapabilityOrdering:
        """Convert before `FileUnderstanding` judges the same profile, so a convertible image isn't described instead."""
        return CapabilityOrdering(wraps=[FileUnderstanding])

    async def prepare_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Convert the images the model serving this attempt can't read, in the request's copy of the messages."""
        try:
            profile = request_context.model.profile
        except NotImplementedError:
            # A `FallbackModel` has no profile of its own; which of its models answers is not known.
            return request_context
        supported = profile.get('supported_image_media_types')
        if supported is None or not profile.get('supports_image_input', True):
            return request_context
        pending: dict[str, tuple[BinaryContent, str]] = {}
        for item in _images(request_context.messages):
            if item.media_type not in supported and (target := _target(item.media_type, supported)) is not None:
                pending[_digest(item)] = (item, target)
        if not pending:
            return request_context
        # Every conversion of the request is scheduled at once, so a durable engine runs them together.
        results = await gather(
            *(self._convert(ctx, digest, item, target) for digest, (item, target) in pending.items())
        )
        converted: dict[str, tuple[bytes, str] | None] = {
            digest: None if data is None else (data, target)
            for (digest, (_, target)), data in zip(pending.items(), results)
        }
        messages = [self._convert_message(message, supported, converted) for message in request_context.messages]
        if all(new is old for new, old in zip(messages, request_context.messages)):
            return request_context
        return replace(request_context, messages=messages)

    def _convert_message(
        self, message: ModelMessage, supported: frozenset[str], converted: dict[str, tuple[bytes, str] | None]
    ) -> ModelMessage:
        if not isinstance(message, ModelRequest):
            return message
        parts = [self._convert_part(part, supported, converted) for part in message.parts]
        if all(new is old for new, old in zip(parts, message.parts)):
            return message
        return replace(message, parts=parts)

    def _convert_part(
        self, part: ModelRequestPart, supported: frozenset[str], converted: dict[str, tuple[bytes, str] | None]
    ) -> ModelRequestPart:
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
            content = _substitute(part.content, supported, converted)
            return part if content is None else replace(part, content=content)
        if isinstance(part, ToolReturnPart) and part.files:
            items = _substitute(part.content_items(), supported, converted)
            if items is None:
                return part
            return replace(part, content=items if isinstance(part.content, (list, tuple)) else items[0])
        return part

    async def _convert(
        self, ctx: RunContext[AgentDepsT], digest: str, item: BinaryContent, target: str
    ) -> bytes | None:
        """`item`'s bytes converted to `target`, or `None` if they could not be converted."""
        key = (digest, target)
        # The instance cache is a shortcut of this worker only. Under a durable engine whether the operation is
        # scheduled must not depend on it, or a replay on another worker would make different calls.
        cached = not ctx.in_durable_context
        data = self._cache.get(key) if cached else None
        with ctx.instrumentation.open_span(
            'convert_file',
            attributes={
                'pydantic_ai.convert_files.source_media_type': item.media_type,
                'pydantic_ai.convert_files.target_media_type': target,
                'pydantic_ai.convert_files.source_bytes': len(item.data),
                'pydantic_ai.convert_files.cache_hit': data is not None,
            },
        ) as span:
            if data is None:
                result = await self._convert_image(item, target)
                if isinstance(result, str):
                    # The original is sent instead, so the span is not an error. The reason can quote the image's
                    # bytes or a path, so it is content.
                    span.set_attribute('pydantic_ai.convert_files.outcome', 'failed')
                    if ctx.trace_include_content:
                        span.set_attribute('pydantic_ai.convert_files.error', result)
                    return None
                data = result.data
                if cached:
                    self._remember(key, data)
            else:
                self._cache.move_to_end(key)
            span.set_attributes(
                {'pydantic_ai.convert_files.outcome': 'converted', 'pydantic_ai.convert_files.target_bytes': len(data)}
            )
        return data

    @durable_operation(name='convert')
    async def _convert_image(self, item: BinaryContent, target: str) -> BinaryContent | str:
        """The converted image, or the reason it could not be converted.

        The error is returned rather than raised so that it is recorded like a result, and the caller sends the
        original. Decoding runs in a worker thread so it never blocks the event loop.
        """
        try:
            data = await anyio.to_thread.run_sync(
                _converted, item.data, target, self.max_pixels, limiter=_conversion_limiter()
            )
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
            return f'{type(e).__name__}: {e}'
        return BinaryContent(data=data, media_type=target, identifier=item.identifier)

    def _remember(self, key: _Key, data: bytes) -> None:
        if self.max_cached <= 0 or self.max_cached_bytes <= 0 or len(data) > self.max_cached_bytes:
            return
        self._cached_bytes -= len(self._cache.pop(key, b''))
        self._cache[key] = data
        self._cached_bytes += len(data)
        while len(self._cache) > self.max_cached or self._cached_bytes > self.max_cached_bytes:
            _, evicted = self._cache.popitem(last=False)
            self._cached_bytes -= len(evicted)


def _digest(item: BinaryContent) -> str:
    return hashlib.sha256(item.media_type.encode() + b'\0' + item.data).hexdigest()


def _images(messages: Sequence[ModelMessage]) -> list[BinaryContent]:
    """The images in the user prompts and tool results of `messages`."""
    return [
        item
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        for item in _content(part)
        if isinstance(item, BinaryContent) and item.is_image
    ]


def _content(part: ModelRequestPart) -> Sequence[object]:
    """The items of a user prompt or tool result that can hold an image."""
    if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
        return part.content
    if isinstance(part, ToolReturnPart) and part.files:
        return part.content_items()
    return ()


def _substitute(
    items: Sequence[_T], supported: frozenset[str], converted: dict[str, tuple[bytes, str] | None]
) -> list[_T | BinaryContent] | None:
    """`items` with their converted images in place, or `None` if none changed."""
    result: list[_T | BinaryContent] = []
    changed = False
    for item in items:
        replacement = None
        if (
            isinstance(item, BinaryContent)
            and item.is_image
            and item.media_type not in supported
            and (done := converted.get(_digest(item))) is not None
        ):
            # Each occurrence keeps its own identifier and metadata: only the bytes are shared, and `replace` would
            # otherwise derive a new identifier from them, while a tool result names the file by it.
            replacement = replace(item, data=done[0], media_type=done[1], identifier=item.identifier)
        changed = changed or replacement is not None
        result.append(item if replacement is None else replacement)
    return result if changed else None


def _target(media_type: str, supported: frozenset[str]) -> str | None:
    """The type to convert an image to: JPEG first for a photo, PNG first for anything else, or `None`."""
    preferred = ('image/jpeg', 'image/png') if media_type in _PHOTO_SOURCES else ('image/png', 'image/jpeg')
    return next((target for target in preferred if target in supported), None)


def _converted(data: bytes, target: str, max_pixels: int) -> bytes:
    with Image.open(io.BytesIO(data), formats=_DECODABLE_FORMATS) as image:
        if image.width * image.height > max_pixels:
            raise ValueError(f'{image.width}x{image.height} image has more than {max_pixels} pixels')
        image.load()
        # Apply EXIF orientation before re-encoding, since the output carries no EXIF metadata.
        # `exif_transpose` returns a fresh copy without `filename`, so `save` won't ask the OS for the cwd.
        with ImageOps.exif_transpose(image) as oriented:
            output = io.BytesIO()
            if target == 'image/jpeg':
                with _to_rgb(oriented) as rgb:
                    rgb.save(output, format='JPEG', quality=_JPEG_QUALITY)
            else:
                # An animated GIF keeps its first frame; a mode PNG can't hold, such as a CMYK TIFF, becomes RGBA.
                (oriented if oriented.mode in _PNG_MODES else oriented.convert('RGBA')).save(output, format='PNG')
            return output.getvalue()


def _conversion_limiter() -> anyio.CapacityLimiter:
    limiter = _CONVERSION_LIMITER.get(None)
    if limiter is None:
        limiter = anyio.CapacityLimiter(_MAX_CONCURRENT_CONVERSIONS)
        _CONVERSION_LIMITER.set(limiter)
    return limiter


def _to_rgb(image: Image.Image) -> Image.Image:
    """Convert `image` to RGB for JPEG, compositing transparent pixels onto white instead of dropping alpha."""
    if image.has_transparency_data:
        with (
            Image.new('RGBA', image.size, 'white') as background,
            image.convert('RGBA') as rgba,
            Image.alpha_composite(background, rgba) as composited,
        ):
            return composited.convert('RGB')
    return image.convert('RGB')
