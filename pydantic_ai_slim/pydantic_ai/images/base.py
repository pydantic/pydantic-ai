import inspect
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from typing_extensions import TypeAliasType

from pydantic_ai._utils import validate_uploaded_file_provider
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import BinaryImage, ImageUrl, UploadedFile
from pydantic_ai.models import _within_request_download_budget  # pyright: ignore[reportPrivateUsage]

from ._validation import validate_image_generation_settings
from .result import ImageGenerationResult
from .settings import ImageGenerationSettings, merge_image_generation_settings

ImageGenerationInput = TypeAliasType('ImageGenerationInput', ImageUrl | BinaryImage | UploadedFile)
"""An image input that can be used as a reference for image generation."""


class ImageGenerationModel(ABC):
    """Abstract base class for image generation models."""

    _settings: ImageGenerationSettings | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Each call gets its own total for the file URLs it downloads, as each `Model` request does.
        generate = cls.__dict__.get('generate')
        if inspect.iscoroutinefunction(generate):
            setattr(cls, 'generate', _within_request_download_budget(generate))

    def __init__(
        self,
        *,
        settings: ImageGenerationSettings | None = None,
    ) -> None:
        """Initialize the model with optional settings.

        Args:
            settings: Model-specific settings that will be used as defaults for this model.
        """
        self._settings = settings

    @property
    def settings(self) -> ImageGenerationSettings | None:
        """Get the default settings for this model."""
        return self._settings

    @property
    def base_url(self) -> str | None:
        """The base URL for the provider API, if available."""
        return None

    @property
    @abstractmethod
    def model_name(self) -> str:
        """The name of the image generation model."""
        raise NotImplementedError()

    @property
    @abstractmethod
    def system(self) -> str:
        """The image generation model provider/system identifier."""
        raise NotImplementedError()

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        images: Sequence[ImageGenerationInput] | None = None,
        settings: ImageGenerationSettings | None = None,
    ) -> ImageGenerationResult:
        """Generate images for the given prompt.

        The result always holds at least one image. An implementation with no image to return raises
        [`ContentFilterError`][pydantic_ai.exceptions.ContentFilterError] when the provider blocked the output, and
        [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior] otherwise, rather than returning an
        empty result.
        """
        raise NotImplementedError

    def _validate_uploaded_file_provider(self, item: UploadedFile) -> None:
        """Raise `UserError` if an `UploadedFile` references a different provider than this model."""
        validate_uploaded_file_provider(item, system=self.system, model_type_name=type(self).__name__)

    def prepare_generate(
        self,
        prompt: str,
        *,
        images: Sequence[ImageGenerationInput] | None = None,
        settings: ImageGenerationSettings | None = None,
    ) -> tuple[str, list[ImageGenerationInput], ImageGenerationSettings]:
        """Prepare the prompt, reference images, and settings for image generation."""
        if not prompt.strip():
            raise UserError('Image generation requires a non-empty prompt')

        prepared_images = list(images or ())
        for image in prepared_images:
            if not isinstance(image, (ImageUrl, BinaryImage, UploadedFile)):
                raise UserError(
                    'Image generation inputs must be `ImageUrl`, `BinaryImage`, or `UploadedFile` instances'
                )
            if isinstance(image, UploadedFile) and not image.media_type.startswith('image/'):
                raise UserError('Image generation `UploadedFile` inputs must have an image media type')

        # Read the property, not the field: wrappers leave `_settings` unset and delegate `settings`
        # to the model they wrap, so the field would drop that model's defaults.
        settings = merge_image_generation_settings(self.settings, settings) or {}
        validate_image_generation_settings(settings)
        return prompt, prepared_images, settings
