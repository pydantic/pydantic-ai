"""Convert images the model can't read into a type it can, for each request."""

from __future__ import annotations

import hashlib
import io
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, TypeVar

try:
    from PIL import Image, UnidentifiedImageError
    from pillow_heif import register_heif_opener
except ImportError as _import_error:
    raise ImportError(
        'Pillow and `pillow-heif` are required for `ConvertFiles`. Install `pydantic-ai-harness[convert-files]`.'
    ) from _import_error

from pydantic_ai import BinaryContent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelRequestPart, ToolReturnPart, UserPromptPart
from pydantic_ai.tools import AgentDepsT

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext

register_heif_opener()

_PHOTO_SOURCES = frozenset({'image/heic', 'image/heif', 'image/avif'})
"""Photographic formats, converted to JPEG where the model reads it: a PNG of a phone photo is several times larger."""

_JPEG_QUALITY = 90
_PNG_MODES = frozenset({'1', 'L', 'LA', 'I', 'P', 'RGB', 'RGBA'})

_T = TypeVar('_T')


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
    tool-result note. An image that fails to convert, such as a corrupt file, is sent as it was. A file given by URL
    is left as it is: only bytes are converted.
    """

    _: KW_ONLY

    max_cached: int = 128
    """How many converted images to keep, most recently used first. History sends the original again each turn, so
    the same image would otherwise be converted on every request."""

    id: str | None = 'convert_files'
    """One per agent by default: two resolve to one through `combine`, which keeps the last."""

    _cache: OrderedDict[tuple[str, str], bytes] = field(
        default_factory=OrderedDict[tuple[str, str], bytes], init=False, repr=False
    )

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
        messages = [self._convert_message(ctx, message, supported) for message in request_context.messages]
        if all(new is old for new, old in zip(messages, request_context.messages)):
            return request_context
        return replace(request_context, messages=messages)

    def _convert_message(
        self, ctx: RunContext[AgentDepsT], message: ModelMessage, supported: frozenset[str]
    ) -> ModelMessage:
        if not isinstance(message, ModelRequest):
            return message
        parts = [self._convert_part(ctx, part, supported) for part in message.parts]
        if all(new is old for new, old in zip(parts, message.parts)):
            return message
        return replace(message, parts=parts)

    def _convert_part(
        self, ctx: RunContext[AgentDepsT], part: ModelRequestPart, supported: frozenset[str]
    ) -> ModelRequestPart:
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
            content = self._convert_all(ctx, part.content, supported)
            return part if content is None else replace(part, content=content)
        if isinstance(part, ToolReturnPart) and part.files:
            items = self._convert_all(ctx, part.content_items(), supported)
            if items is None:
                return part
            return replace(part, content=items if isinstance(part.content, list) else items[0])
        return part

    def _convert_all(
        self, ctx: RunContext[AgentDepsT], items: Sequence[_T], supported: frozenset[str]
    ) -> list[_T | BinaryContent] | None:
        """`items` with their images converted, or `None` if none needed it."""
        converted = [self._convert(ctx, item, supported) for item in items]
        return None if all(new is old for new, old in zip(converted, items)) else converted

    def _convert(self, ctx: RunContext[AgentDepsT], item: _T, supported: frozenset[str]) -> _T | BinaryContent:
        if not isinstance(item, BinaryContent) or not item.is_image or item.media_type in supported:
            return item
        target = _target(item.media_type, supported)
        if target is None:
            return item
        key = (hashlib.sha256(item.media_type.encode() + b'\0' + item.data).hexdigest(), target)
        with ctx.tracer.start_as_current_span('convert_file') as span:
            data = self._cache.get(key)
            if span.is_recording():
                span.set_attributes(
                    {
                        'convert_files.source_media_type': item.media_type,
                        'convert_files.target_media_type': target,
                        'convert_files.source_bytes': len(item.data),
                        'convert_files.cache_hit': data is not None,
                    }
                )
            if data is None:
                try:
                    data = _converted(item.data, target)
                except (UnidentifiedImageError, OSError, ValueError) as e:
                    span.record_exception(e)
                    return item
                self._remember(key, data)
            else:
                self._cache.move_to_end(key)
            if span.is_recording():
                span.set_attribute('convert_files.target_bytes', len(data))
        # The identifier is passed on: `replace` would otherwise derive a new one from the converted bytes, and a tool
        # result names the file by it.
        return replace(item, data=data, media_type=target, identifier=item.identifier)

    def _remember(self, key: tuple[str, str], data: bytes) -> None:
        self._cache[key] = data
        while len(self._cache) > self.max_cached:
            self._cache.popitem(last=False)


def _target(media_type: str, supported: frozenset[str]) -> str | None:
    """The type to convert an image to: JPEG first for a photo, PNG first for anything else, or `None`."""
    preferred = ('image/jpeg', 'image/png') if media_type in _PHOTO_SOURCES else ('image/png', 'image/jpeg')
    return next((target for target in preferred if target in supported), None)


def _converted(data: bytes, target: str) -> bytes:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        output = io.BytesIO()
        if target == 'image/jpeg':
            image.convert('RGB').save(output, format='JPEG', quality=_JPEG_QUALITY)
        else:
            # An animated GIF keeps its first frame; a mode PNG can't hold, such as a CMYK TIFF, becomes RGBA.
            # `copy()` also keeps `save` from reading the source's `filename`, which asks the OS for the working directory.
            (image.copy() if image.mode in _PNG_MODES else image.convert('RGBA')).save(output, format='PNG')
        return output.getvalue()
