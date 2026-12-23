"""Multimodal input content conversion for AG-UI protocol >= 0.1.15.

This module is lazy-imported only when the caller has verified that
ag-ui-protocol >= 0.1.15 is installed, so these imports will succeed.
"""

from __future__ import annotations

import warnings
from base64 import b64decode
from typing import TYPE_CHECKING, Any, get_args

from ag_ui.core import (
    AudioInputContent,
    DocumentInputContent,
    ImageInputContent,
    InputContentDataSource,
    InputContentUrlSource,
    VideoInputContent,
)

from ..._utils import is_str_dict
from ...messages import (
    AudioUrl,
    BinaryContent,
    DocumentUrl,
    ForceDownloadMode,
    ImageUrl,
    UploadedFile,
    UploadedFileProviderName,
    VideoUrl,
)
from .._utils import client_file_error, custom_file_identifier

if TYPE_CHECKING:
    from ag_ui.core import FileSource
else:
    try:
        from ag_ui.core import FileSource
    except ImportError:  # pragma: lax no cover
        # Only reachable on 0.1.15 to 0.1.22, which no CI lane installs.

        class FileSource:
            """Stub for SDKs without `FileSource`."""


_UPLOADED_FILE_PROVIDERS: dict[str, UploadedFileProviderName] = {
    name: name for name in get_args(UploadedFileProviderName)
}
"""Each provider name `UploadedFile` accepts, keyed by its string so a lookup narrows a client's value to the `Literal`."""

AGUIContentTypes = ImageInputContent | AudioInputContent | VideoInputContent | DocumentInputContent
PydanticAIUrlType = ImageUrl | AudioUrl | VideoUrl | DocumentUrl

_URL_TYPE_MAP: dict[type[PydanticAIUrlType], type[AGUIContentTypes]] = {
    ImageUrl: ImageInputContent,
    AudioUrl: AudioInputContent,
    VideoUrl: VideoInputContent,
    DocumentUrl: DocumentInputContent,
}

_CONTENT_TYPE_MAP: dict[type[AGUIContentTypes], type[PydanticAIUrlType]] = {
    ImageInputContent: ImageUrl,
    AudioInputContent: AudioUrl,
    VideoInputContent: VideoUrl,
    DocumentInputContent: DocumentUrl,
}

# `vendor_metadata`, a custom `identifier` and (for URL types) `force_download` are carried under
# dedicated keys inside the input content's generic `metadata` field, mirroring the keys the
# `UploadedFile` round-trip already uses, so we only ever read back our own values and ignore
# unrelated client metadata.
_VENDOR_METADATA_KEY = 'vendor_metadata'
_FORCE_DOWNLOAD_KEY = 'force_download'
_IDENTIFIER_KEY = 'identifier'


def dump_metadata(
    item: PydanticAIUrlType | BinaryContent,
) -> dict[str, object] | None:
    metadata: dict[str, object] = {}
    if item.vendor_metadata is not None:
        metadata[_VENDOR_METADATA_KEY] = item.vendor_metadata
    if isinstance(item, PydanticAIUrlType) and item.force_download is not False:
        metadata[_FORCE_DOWNLOAD_KEY] = item.force_download
    if (identifier := custom_file_identifier(item)) is not None:
        metadata[_IDENTIFIER_KEY] = identifier
    return metadata or None


def media_url_to_multimodal(
    item: PydanticAIUrlType,
) -> AGUIContentTypes:
    """Convert a media URL to typed multimodal AG-UI input content."""
    try:
        mime_type = item.media_type
    except ValueError:
        mime_type = ''  # read back as `None` below
    source = InputContentUrlSource(type='url', value=item.url, mime_type=mime_type)
    return _URL_TYPE_MAP[type(item)](source=source, metadata=dump_metadata(item))


_MEDIA_PREFIX_TO_CONTENT: dict[str, type] = {
    'image': ImageInputContent,
    'audio': AudioInputContent,
    'video': VideoInputContent,
}


def binary_to_multimodal(
    item: BinaryContent,
) -> AGUIContentTypes:
    """Convert BinaryContent to typed multimodal AG-UI input content based on media type prefix."""
    source = InputContentDataSource(type='data', value=item.base64, mime_type=item.media_type)
    content_cls = _MEDIA_PREFIX_TO_CONTENT.get(item.media_type.split('/', 1)[0], DocumentInputContent)
    return content_cls(source=source, metadata=dump_metadata(item))


def multimodal_input_to_content(
    part: AGUIContentTypes,
) -> PydanticAIUrlType | BinaryContent | UploadedFile | None:
    """Convert typed AG-UI content to Pydantic AI content.

    Unknown `file` providers are skipped with a warning because their handles cannot be resolved.
    """
    source = part.source
    # `metadata` is client-controlled and typed as `Any`; a non-`dict` value is ignored, and a
    # malformed (non-`dict`) `vendor_metadata` inside it is rejected by the validating constructors
    # below, matching the Vercel adapter.
    metadata = part.metadata
    vendor_metadata: dict[str, Any] | None = None
    force_download: ForceDownloadMode = False
    identifier: str | None = None
    if is_str_dict(metadata):
        vendor_metadata = metadata.get(_VENDOR_METADATA_KEY)
        force_download = metadata.get(_FORCE_DOWNLOAD_KEY, False)
        # Anything but a non-empty string counts as no identifier, so the computed one applies.
        restored_identifier = metadata.get(_IDENTIFIER_KEY)
        identifier = restored_identifier if isinstance(restored_identifier, str) and restored_identifier else None
    if isinstance(source, InputContentUrlSource):
        return _CONTENT_TYPE_MAP[type(part)](
            url=source.value,
            media_type=source.mime_type or None,
            force_download=force_download,
            vendor_metadata=vendor_metadata,
            identifier=identifier,
        )
    if isinstance(source, InputContentDataSource):
        try:
            data = b64decode(source.value)
        except ValueError as e:
            raise client_file_error(f'Input content data must be base64-encoded: {e}', source.value) from e
        return BinaryContent.narrow_type(
            BinaryContent(
                data=data,
                media_type=source.mime_type,
                vendor_metadata=vendor_metadata,
                identifier=identifier,
            )
        )
    assert isinstance(source, FileSource)  # url, data and file are the only sources the SDK accepts
    provider_name = _UPLOADED_FILE_PROVIDERS.get(source.provider) if source.provider is not None else None
    if provider_name is None:
        got = 'no provider' if source.provider is None else f'provider {source.provider!r}'
        warnings.warn(
            f'AG-UI file reference {source.value!r} ({got}) was dropped: only file references from providers '
            f'{sorted(_UPLOADED_FILE_PROVIDERS)} can be sent to the model.',
            UserWarning,
            stacklevel=5,
        )
        return None
    return UploadedFile(
        file_id=source.value,
        provider_name=provider_name,
        media_type=source.mime_type,
        vendor_metadata=vendor_metadata,
    )
