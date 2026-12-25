from dataclasses import dataclass

from pydantic_ai.exceptions import UserError

from ._geometry import prefer_provider_value
from .settings import (
    ImageDimensions,
    ImageGenerationAspectRatio,
    ImageGenerationSettings,
)

_GEMINI_31_512_DIMENSIONS: dict[ImageGenerationAspectRatio, ImageDimensions] = {
    '1:1': (512, 512),
    '2:3': (424, 632),
    '3:2': (632, 424),
    '3:4': (448, 600),
    '4:3': (600, 448),
    '4:5': (464, 576),
    '5:4': (576, 464),
    '9:16': (384, 688),
    '16:9': (688, 384),
    '21:9': (784, 336),
}
_GEMINI_31_STANDARD_RATIOS: tuple[ImageGenerationAspectRatio, ...] = tuple(_GEMINI_31_512_DIMENSIONS)
# The extended ratios and 21:9 neither scale uniformly from the 512 tier nor match Google's published
# table, so every tier is listed as observed against the live API.
_GEMINI_31_EXPLICIT_DIMENSIONS: dict[ImageGenerationAspectRatio, dict[str | None, ImageDimensions]] = {
    '21:9': {'512': (784, 336), '1K': (1584, 672), '2K': (3168, 1344), '4K': (6336, 2688)},
    '1:4': {'512': (256, 1024), '1K': (512, 2064), '2K': (1024, 4128), '4K': (2048, 8256)},
    '1:8': {'512': (176, 1456), '1K': (352, 2928), '2K': (704, 5856), '4K': (1408, 11712)},
    '4:1': {'512': (1024, 256), '1K': (2064, 512), '2K': (4128, 1024), '4K': (8256, 2048)},
    '8:1': {'512': (1456, 176), '1K': (2928, 352), '2K': (5856, 704), '4K': (11712, 1408)},
}
_GEMINI_25_DIMENSIONS: dict[ImageGenerationAspectRatio, ImageDimensions] = {
    '1:1': (1024, 1024),
    '2:3': (832, 1248),
    '3:2': (1248, 832),
    '3:4': (864, 1184),
    '4:3': (1184, 864),
    '4:5': (896, 1152),
    '5:4': (1152, 896),
    '9:16': (768, 1344),
    '16:9': (1344, 768),
    '21:9': (1536, 672),
}
# Observed against the live API: no tier scales uniformly from another across every ratio.
_NANO_BANANA_3_DIMENSIONS: dict[ImageGenerationAspectRatio, dict[str | None, ImageDimensions]] = {
    '1:1': {'1K': (1024, 1024), '2K': (2048, 2048), '4K': (4096, 4096), '8K': (8192, 8192)},
    '2:3': {'1K': (832, 1248), '2K': (1664, 2496), '4K': (3328, 4992), '8K': (6656, 9984)},
    '3:2': {'1K': (1248, 832), '2K': (2496, 1664), '4K': (4992, 3328), '8K': (9984, 6656)},
    '3:4': {'1K': (864, 1152), '2K': (1752, 2336), '4K': (3504, 4672), '8K': (7008, 9344)},
    '4:3': {'1K': (1152, 864), '2K': (2336, 1752), '4K': (4672, 3504), '8K': (9344, 7008)},
    '4:5': {'1K': (895, 1120), '2K': (1817, 2272), '4K': (3634, 4544), '8K': (7268, 9088)},
    '5:4': {'1K': (1120, 895), '2K': (2272, 1817), '4K': (4544, 3634), '8K': (9088, 7268)},
    '9:16': {'1K': (756, 1344), '2K': (1530, 2720), '4K': (3060, 5440), '8K': (6120, 10880)},
    '16:9': {'1K': (1344, 756), '2K': (2720, 1530), '4K': (5440, 3060), '8K': (10880, 6120)},
    '21:9': {'1K': (1493, 640), '2K': (3061, 1312), '4K': (6122, 2624), '8K': (12244, 5248)},
    '1:4': {'1K': (512, 2048), '2K': (1024, 4096), '4K': (2048, 8192), '8K': (4096, 16384)},
    '4:1': {'1K': (2048, 512), '2K': (4096, 1024), '4K': (8192, 2048), '8K': (16384, 4096)},
    '1:8': {'1K': (352, 2816), '2K': (704, 5632), '4K': (1408, 11264), '8K': (2816, 22528)},
    '8:1': {'1K': (2816, 352), '2K': (5632, 704), '4K': (11264, 1408), '8K': (22528, 2816)},
}


@dataclass(frozen=True)
class _GoogleImageGeometryProfile:
    dimensions: dict[ImageGenerationAspectRatio, dict[str | None, ImageDimensions]]
    default_size: str | None


_GEMINI_31_FLASH_DIMENSIONS: dict[ImageGenerationAspectRatio, dict[str | None, ImageDimensions]] = {
    ratio: {tier: (width * scale, height * scale) for tier, scale in (('512', 1), ('1K', 2), ('2K', 4), ('4K', 8))}
    for ratio, (width, height) in _GEMINI_31_512_DIMENSIONS.items()
}
_GEMINI_31_FLASH_DIMENSIONS.update(_GEMINI_31_EXPLICIT_DIMENSIONS)
_GEMINI_31_FLASH_PROFILE = _GoogleImageGeometryProfile(
    dimensions=_GEMINI_31_FLASH_DIMENSIONS,
    default_size='1K',
)
_GEMINI_31_PRO_PROFILE = _GoogleImageGeometryProfile(
    dimensions={
        ratio: {
            size: dimensions for size, dimensions in _GEMINI_31_FLASH_PROFILE.dimensions[ratio].items() if size != '512'
        }
        for ratio in _GEMINI_31_STANDARD_RATIOS
    },
    default_size='1K',
)
# Flash Lite serves the same 1K shapes as Flash, and only that tier: Google's documented 512 column
# is rejected by the live API.
_GEMINI_31_FLASH_LITE_PROFILE = _GoogleImageGeometryProfile(
    dimensions={ratio: {'1K': sizes['1K']} for ratio, sizes in _GEMINI_31_FLASH_DIMENSIONS.items()},
    default_size='1K',
)
# Nano Banana 2.1 serves the same shapes as Gemini 3.1 Flash, without the 512 tier.
_NANO_BANANA_21_PROFILE = _GoogleImageGeometryProfile(
    dimensions={
        ratio: {size: dimensions for size, dimensions in sizes.items() if size != '512'}
        for ratio, sizes in _GEMINI_31_FLASH_DIMENSIONS.items()
    },
    default_size='1K',
)
_NANO_BANANA_3_PROFILE = _GoogleImageGeometryProfile(dimensions=_NANO_BANANA_3_DIMENSIONS, default_size='1K')
_GEMINI_25_FLASH_PROFILE = _GoogleImageGeometryProfile(
    dimensions={ratio: {None: dimensions} for ratio, dimensions in _GEMINI_25_DIMENSIONS.items()},
    default_size=None,
)


@dataclass
class _GoogleGeometry:
    aspect_ratio: str | None
    image_size: str | None
    conflicts: list[str]


def resolve_google_geometry(
    model_name: str,
    settings: ImageGenerationSettings,
    *,
    provider_aspect_ratio: str | None,
    provider_size: str | None,
    provider_size_is_set: bool,
) -> _GoogleGeometry:
    """Resolve common and Google-specific geometry to native image config fields."""
    aspect_ratio = provider_aspect_ratio
    image_size = provider_size
    conflicts: list[str] = []

    if dimensions := settings.get('dimensions'):
        mapped_aspect_ratio, mapped_size = resolve_google_dimensions(model_name, dimensions)
        aspect_ratio = prefer_provider_value(
            aspect_ratio, mapped_aspect_ratio, setting_name='dimensions', conflicts=conflicts
        )
        image_size = prefer_provider_value(image_size, mapped_size, setting_name='dimensions', conflicts=conflicts)
    elif common_aspect_ratio := settings.get('aspect_ratio'):
        # Forwarded whether or not the model's geometry profile lists the ratio: the profile records
        # the shapes we can name for `dimensions`, and the API is the authority on what it accepts.
        aspect_ratio = prefer_provider_value(
            aspect_ratio, common_aspect_ratio, setting_name='aspect_ratio', conflicts=conflicts
        )
        profile = _google_image_geometry_profile(model_name)
        if profile is not None and profile.default_size is not None and not provider_size_is_set:
            image_size = profile.default_size

    # A model with no geometry profile is left to the API.
    profile = _google_image_geometry_profile(model_name)
    if image_size == '8K' and profile and not any('8K' in sizes for sizes in profile.dimensions.values()):
        raise UserError(f'Google model {model_name!r} does not support the 8K image size')

    return _GoogleGeometry(aspect_ratio=aspect_ratio, image_size=image_size, conflicts=conflicts)


def resolve_google_dimensions(
    model_name: str, dimensions: ImageDimensions
) -> tuple[ImageGenerationAspectRatio, str | None]:
    """Map exact dimensions to Google-native aspect-ratio and image-size fields."""
    profile = _google_image_geometry_profile(model_name)
    if profile is not None:
        for aspect_ratio, sizes in profile.dimensions.items():
            for image_size, supported_dimensions in sizes.items():
                if supported_dimensions == dimensions:
                    return aspect_ratio, image_size

    raise UserError(f'Google model {model_name!r} does not support `dimensions={dimensions!r}`')


def _google_image_geometry_profile(model_name: str) -> _GoogleImageGeometryProfile | None:
    if 'gemini-nano-banana-2.1' in model_name:
        return _NANO_BANANA_21_PROFILE
    if 'gemini-nano-banana-3' in model_name:
        return _NANO_BANANA_3_PROFILE
    if 'gemini-3.1-flash-lite-image' in model_name:
        return _GEMINI_31_FLASH_LITE_PROFILE
    if 'gemini-3.1-flash-image' in model_name:
        return _GEMINI_31_FLASH_PROFILE
    if 'gemini-3-pro-image' in model_name:
        return _GEMINI_31_PRO_PROFILE
    if 'gemini-2.5-flash-image' in model_name:
        return _GEMINI_25_FLASH_PROFILE
    return None
