"""Helpers for the errors adapters raise for file inputs a model can't take."""

from __future__ import annotations as _annotations

from ..exceptions import ModelFeature
from ..messages import AudioUrl, BinaryContent, DocumentUrl, ImageUrl, VideoUrl


def file_input_feature(item: object) -> ModelFeature:
    """The `ModelFeature` that sending the file `item` needs, by its type and media type."""
    if isinstance(item, ImageUrl):
        return 'image_input'
    if isinstance(item, AudioUrl):
        return 'audio_input'
    if isinstance(item, VideoUrl):
        return 'video_input'
    if isinstance(item, DocumentUrl):
        return 'document_input'
    if isinstance(item, BinaryContent):
        if item.is_image:
            return 'image_input'
        if item.is_audio:
            return 'audio_input'
        if item.is_video:
            return 'video_input'
        return 'document_input'
    return 'file_url_input'
