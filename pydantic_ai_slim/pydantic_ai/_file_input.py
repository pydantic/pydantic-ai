"""Which files a model can be sent, as its profile's file-input flags say."""

from __future__ import annotations as _annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, TypeAlias, get_args

from ._utils import format_inlined_text_file, is_text_like_media_type
from .exceptions import ModelFeature
from .messages import (
    AudioMediaType,
    AudioUrl,
    BinaryContent,
    DataCapabilityPart,
    DocumentMediaType,
    DocumentUrl,
    FileUrl,
    ImageMediaType,
    ImageUrl,
    ModelRequestPart,
    MultiModalContent,
    StructuredContent,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
    VideoMediaType,
    VideoUrl,
)

if TYPE_CHECKING:
    from .profiles import ModelProfile

FileInputKind = Literal['image', 'document', 'audio', 'video']
"""The kinds of file the profile's file-input flags cover."""

KNOWN_IMAGE_MEDIA_TYPES: frozenset[str] = frozenset(get_args(ImageMediaType))
"""Every `ImageMediaType`: JPEG, PNG, GIF and WebP, the baseline that Claude and OpenAI read. Other models read more or fewer."""

KNOWN_AUDIO_MEDIA_TYPES: frozenset[str] = frozenset(get_args(AudioMediaType))
"""Every `AudioMediaType`."""

KNOWN_VIDEO_MEDIA_TYPES: frozenset[str] = frozenset(get_args(VideoMediaType))
"""Every `VideoMediaType`."""

KNOWN_DOCUMENT_MEDIA_TYPES: frozenset[DocumentMediaType] = frozenset(get_args(DocumentMediaType))
"""Every `DocumentMediaType`: the default for `ModelProfile.supported_document_media_types`."""

TEXT_DOCUMENT_MEDIA_TYPES: frozenset[DocumentMediaType] = frozenset(
    media_type for media_type in KNOWN_DOCUMENT_MEDIA_TYPES if is_text_like_media_type(media_type)
)
"""The known document media types that are text, which some adapters inline into the prompt as text."""

SendableFile = ImageUrl | AudioUrl | DocumentUrl | VideoUrl | BinaryContent
"""A file the flags judge. An `UploadedFile` is not one: only the provider it was uploaded to can read it."""


_MEDIA_TYPE_ALIASES = {
    'image/jpg': 'image/jpeg',
    'audio/mp3': 'audio/mpeg',
    'audio/x-wav': 'audio/wav',
    'audio/x-m4a': 'audio/mp4',
    'application/ogg': 'audio/ogg',
}
"""Spellings in common use that providers which read the registered media type also read."""


def registered_media_type(media_type: str) -> str:
    """`media_type` under its registered name when it's one of a few common aliases, such as `image/jpg`."""
    return _MEDIA_TYPE_ALIASES.get(media_type, media_type)


def media_type_supported(media_type: str, supported: frozenset[str]) -> bool:
    """Whether `supported` lists `media_type` as given or under its registered name."""
    return media_type in supported or registered_media_type(media_type) in supported


def unsupported_file_input(item: SendableFile, profile: ModelProfile) -> str | None:
    """What `item` is that the model cannot read, such as `'audio files'` or `'image/heic files'`, or `None`.

    A file is judged by its kind's flag, then by its media type when the profile lists the media types it reads
    for that kind (`supported_image_media_types` and the others): one outside the set can't be read. Without a
    set, a file is judged by its kind alone. Documents are judged by media type only for the types
    `DocumentMediaType` lists. A few common aliases, such as `image/jpg`, count as their registered media type.
    A URL whose media type can't be inferred, or is of another kind, is judged by kind alone. Binary content
    that is neither an image, audio, video nor a document is left to the model adapter.
    """
    supported: frozenset[str] | None
    match item:
        case ImageUrl() | BinaryContent(is_image=True):
            if not profile.get('supports_image_input', True):
                return 'images'
            supported, kind = profile.get('supported_image_media_types'), 'image'
        case AudioUrl() | BinaryContent(is_audio=True):
            if not profile.get('supports_audio_file_input', True):
                return 'audio files'
            supported, kind = profile.get('supported_audio_media_types'), 'audio'
        case VideoUrl() | BinaryContent(is_video=True):
            if not profile.get('supports_video_input', True):
                return 'video'
            supported, kind = profile.get('supported_video_media_types'), 'video'
        case DocumentUrl() | BinaryContent(is_document=True):
            if not profile.get('supports_document_input', True):
                return 'documents'
            supported, kind = profile.get('supported_document_media_types', KNOWN_DOCUMENT_MEDIA_TYPES), 'document'
        case _:
            return None
    media_type = inferred_media_type(item)
    if supported is None or media_type is None:
        return None
    return _unsupported_media_type(media_type, kind, supported)


def file_input_feature(item: SendableFile | UploadedFile) -> ModelFeature:
    """The `ModelFeature` that sending `item` needs, classified by the same kinds as `unsupported_file_input`.

    Binary content that is neither an image, audio, video nor a document counts as a document.
    """
    match item:
        case ImageUrl() | BinaryContent(is_image=True):
            return 'image_input'
        case AudioUrl() | BinaryContent(is_audio=True):
            return 'audio_input'
        case VideoUrl() | BinaryContent(is_video=True):
            return 'video_input'
        case DocumentUrl() | BinaryContent():
            return 'document_input'
        case _:
            return 'uploaded_file_input'


def _unsupported_media_type(media_type: str, kind: FileInputKind, supported: frozenset[str]) -> str | None:
    judged_as = registered_media_type(media_type)
    if kind == 'document':
        if judged_as not in KNOWN_DOCUMENT_MEDIA_TYPES:
            return None
    elif not judged_as.startswith(f'{kind}/'):
        # Of another kind, such as an `ImageUrl` given as a PDF, which the adapter sends as what it downloads as.
        return None
    return None if media_type_supported(media_type, supported) else f'{media_type} files'


def unsupported_file_note(item: SendableFile, unsupported: str) -> str:
    """The text sent in place of a file a tool returned that the model cannot read.

    It names the file the way the tool result would have (`See file <identifier>.`), with its media type
    and, for content held in memory, its size, so the model can tell the user which file it could not read.
    """
    details: list[str] = []
    if media_type := inferred_media_type(item):
        details.append(media_type)
    if isinstance(item, BinaryContent):
        details.append(f'{len(item.data):,} bytes')
    described = f' ({", ".join(details)})' if details else ''
    return f'File {item.identifier}{described} was not sent: this model cannot read {unsupported}.'


def inferred_media_type(item: SendableFile) -> str | None:
    """The media type of `item`, or `None` for a URL whose media type can't be inferred and wasn't given."""
    if isinstance(item, FileUrl):
        try:
            return item.media_type
        except ValueError:
            # A URL whose extension says nothing about its media type, and none was given.
            return None
    return item.media_type


def file_content(part: ModelRequestPart) -> Sequence[object]:
    """The items of `part` that can hold a file for the model, or none when `part` can't hold one.

    That's the content of a user prompt, of a tool result that carries files, and of a `DataCapabilityPart` whose
    content is a sequence of user content rather than text or structured content. A `prepare_model_request` hook sees
    capability parts unrendered, since they're rendered after it runs, so files reach it there: the user content a
    capability with `'none'` authority sent, which `within_ceiling` turns into a `_CapabilityContentPart`, and data
    kinds that carry files, such as a background tool's result.

    A data kind that overrides `model_content` is skipped: the model reads what that method derives from `content`, so
    replacing items in `content` could duplicate, drop or re-wrap what the model sees. No kind in this repository
    overrides it, so for every kind matched here `content` is exactly what the model reads.
    """
    if isinstance(part, ToolReturnPart):
        return part.content_items() if part.files else ()
    # Checked before narrowing, since a narrowed `DataCapabilityPart` has an unknown content type parameter.
    keeps_base_model_content = getattr(type(part), 'model_content', None) is DataCapabilityPart.model_content
    if isinstance(part, UserPromptPart):
        content = part.content
    elif isinstance(part, DataCapabilityPart) and keeps_base_model_content:
        # The base `model_content` returns `content`, so this reads the same items `with_file_content` replaces.
        content = part.model_content()
    else:
        return ()
    return () if isinstance(content, str | StructuredContent) else content


def with_file_content(part: ModelRequestPart, items: Sequence[object]) -> ModelRequestPart:
    """`part` with `items` in place of its `file_content`.

    A data capability part stays a part of the same kind, with its source, attribution, attributes and record id, so
    what replaces a file in it still reaches the model as that kind's data. Its new content is a list of user content,
    which may now hold text where a file was: a kind narrowed to text has no items to replace, and one narrowed to a
    sequence of files only gets the text on this request's copy, which the renderer sends like any other text item.
    """
    if isinstance(part, ToolReturnPart):
        return replace(part, content=list(items) if isinstance(part.content, list | tuple) else items[0])
    return replace(part, content=list(items))


def files_outside_media_types(
    files: Sequence[MultiModalContent], media_types: Sequence[str]
) -> list[MultiModalContent]:
    """The `files` whose media type isn't one of `media_types`."""
    return [
        file
        for file in files
        if (inferred_media_type(file) if isinstance(file, SendableFile) else file.media_type) not in media_types
    ]


NamedToolFiles: TypeAlias = Callable[[ToolReturnPart], Sequence[MultiModalContent]]
"""The files of a tool result that a model's adapter names by identifier in text the model reads."""


InlinesTextFile: TypeAlias = Callable[[BinaryContent | DocumentUrl], bool]
"""Whether a model's adapter inlines a file into the prompt as text, with its frame: `Model._inlines_text_file`."""


def text_file_content(item: object, *, inlines_text_file: InlinesTextFile) -> str | None:
    """The text of file `item` to check for lookalikes, or `None` when it has none to check.

    A file the adapter inlines into the prompt as text (`inlines_text_file`), such as a `+yaml` one, is checked as
    `format_inlined_text_file` frames it, with the identifier and media type the adapter writes there. A document given
    by URL is then a frame with no text in it: its identifier and media type are known before the adapter downloads it,
    and its text only after. Other bytes are checked as their text when `is_text_like_media_type` says they're text.
    """
    if isinstance(item, BinaryContent):
        if inlines_text_file(item):
            text = item.data.decode(errors='replace')
            return format_inlined_text_file(text, media_type=item.media_type, identifier=item.identifier)
        if is_text_like_media_type(item.media_type):
            return item.data.decode(errors='replace')
    elif isinstance(item, DocumentUrl) and inferred_media_type(item) is not None and inlines_text_file(item):
        return format_inlined_text_file('', media_type=item.media_type, identifier=item.identifier)
    return None
