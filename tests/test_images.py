from __future__ import annotations

import base64
import json
import os
import re
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast, get_args
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from _pytest.mark import ParameterSet
from dirty_equals import IsBytes
from genai_prices.types import PriceCalculation
from opentelemetry.trace import StatusCode

import pydantic_ai.images as images_module
import pydantic_ai.images._google_geometry as google_geometry
import pydantic_ai.images._media_type as images_media_type
import pydantic_ai.images._openai_geometry as openai_geometry
from pydantic_ai import (
    BinaryImage,
    GeneratedImage,
    ImageGenerationResult,
    ImageGenerator,
    ImageUrl,
    UploadedFile,
)
from pydantic_ai.exceptions import (
    ContentFilterError,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelHTTPError,
    ModelNotFoundError,
    ModelOverloadedError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelServerError,
    ModelTimeoutError,
    ModelUnavailableError,
    UnexpectedModelBehavior,
    UserError,
)
from pydantic_ai.images import (
    ImageGenerationAspectRatio,
    ImageGenerationInput,
    ImageGenerationModel,
    ImageGenerationSettings,
    InstrumentedImageGenerationModel,
    KnownImageGenerationModelName,
    TestImageGenerationModel,
    WrapperImageGenerationModel,
    infer_image_generation_model,
    merge_image_generation_settings,
)
from pydantic_ai.images.cloudflare import CloudflareImageGenerationModel, CloudflareImageGenerationSettings
from pydantic_ai.messages import UploadedFileProviderName
from pydantic_ai.models import override_allow_model_requests
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.providers.cloudflare import CloudflareProvider
from pydantic_ai.usage import RequestUsage

from ._inline_snapshot import snapshot
from .conftest import (
    IsDatetime,
    IsInt,
    IsStr,
    RequestCapture,
    TestEnv,
    caller_client_api_version,
    gave_up_on,
    google_genai_merges_user_agent_spellings,
    google_user_agents,
    try_import,
)

pytestmark = [
    pytest.mark.usefixtures('allow_model_requests'),
]

with try_import() as logfire_imports_successful:
    from logfire.testing import CaptureLogfire

with try_import() as openai_imports_successful:
    from openai import APIConnectionError, APIStatusError, AsyncOpenAI, Omit
    from openai.types.image import Image
    from openai.types.images_response import ImagesResponse, Usage, UsageInputTokensDetails, UsageOutputTokensDetails

    import pydantic_ai.images.openai as openai_images
    from pydantic_ai.images.openai import OpenAIImageGenerationModel, OpenAIImageGenerationSettings
    from pydantic_ai.providers.openai import OpenAIProvider

with try_import() as google_imports_successful:
    from google.auth.exceptions import (
        ReauthFailError as GoogleAuthReauthFailError,
        RefreshError as GoogleAuthRefreshError,
        TransportError as GoogleAuthTransportError,
    )
    from google.genai import Client as GoogleClient, errors as google_errors, types as google_types
    from google.oauth2.credentials import Credentials as GoogleCredentials

    import pydantic_ai.images.google as google_images
    from pydantic_ai.images.google import (
        GoogleImageGenerationModel,
        GoogleImageGenerationSettings,
    )
    from pydantic_ai.providers.google import BaseGoogleProvider, GoogleCloudLocation, GoogleProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider

with try_import() as xai_imports_successful:
    import grpc
    from xai_sdk import AsyncClient as XaiAsyncClient
    from xai_sdk.aio.image import ImageResponse as XaiImageResponse
    from xai_sdk.proto import image_pb2 as xai_image_pb2, usage_pb2 as xai_usage_pb2

    import pydantic_ai.images._xai_geometry as xai_geometry
    import pydantic_ai.images.xai as xai_images
    from pydantic_ai.images.xai import XaiImageGenerationModel, XaiImageGenerationSettings
    from pydantic_ai.providers.xai import XaiProvider
    from tests.models.xai_proto_cassettes import ImageMethodInteraction, XaiProtoCassette, XaiProtoCassetteClient

TINY_PNG = (
    b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01'
    b'\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01'
    b'\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82'
)


async def test_image_generator_with_test_model():
    test_model = TestImageGenerationModel()
    generator = ImageGenerator(test_model)

    result = await generator.generate('tiny robot')

    assert result == snapshot(
        ImageGenerationResult(
            images=[
                GeneratedImage(
                    content=BinaryImage(data=TINY_PNG, media_type='image/png'),
                    output_format='png',
                ),
            ],
            prompt='tiny robot',
            model_name='test',
            provider_name='test',
            timestamp=IsDatetime(),
            usage=RequestUsage(input_tokens=2),
            provider_response_id=IsStr(),
        )
    )
    assert test_model.last_settings == {}


async def test_test_image_generation_model_generates_png():
    result = await TestImageGenerationModel().generate('tiny robot')

    generated_image = result.images[0]
    assert generated_image.content.media_type == 'image/png'
    assert generated_image.content.data.startswith(b'\x89PNG\r\n\x1a\n')
    assert generated_image.output_format == 'png'
    assert result.image == generated_image.content


def test_image_output_format_ignores_non_image_media_type():
    assert images_media_type.output_format_from_media_type('application/octet-stream') is None


@pytest.mark.parametrize(
    'build_target',
    [
        pytest.param(
            lambda: OpenAIImageGenerationModel('gpt-image-2', provider=OpenAIProvider(api_key='test-key')),
            id='openai-model',
            marks=pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed'),
        ),
        pytest.param(
            lambda: GoogleImageGenerationModel('gemini-2.5-flash-image', provider=GoogleProvider(api_key='test-key')),
            id='google-model',
            marks=pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed'),
        ),
        pytest.param(
            lambda: XaiImageGenerationModel('grok-imagine-image', provider=XaiProvider(api_key='test-key')),
            id='xai-model',
            marks=pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed'),
        ),
        pytest.param(
            lambda: ImageGenerator(
                OpenAIImageGenerationModel('gpt-image-2', provider=OpenAIProvider(api_key='test-key'))
            ),
            id='image-generator',
            marks=pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed'),
        ),
    ],
)
async def test_image_generation_blocks_requests_when_disabled(
    build_target: Callable[[], ImageGenerationModel | ImageGenerator],
):
    """Every entry point guards on `ALLOW_MODEL_REQUESTS` before reaching the provider.

    A guard that fires before the request is made can't be exercised through a VCR recording. The
    per-model cases prove each concrete `generate()` guards; the `ImageGenerator` case proves the
    wrapper chain (`ImageGenerator` -> `InstrumentedImageGenerationModel` / `WrapperImageGenerationModel`
    -> concrete model) surfaces the `RuntimeError` rather than swallowing or wrapping it.
    """
    target = build_target()

    with override_allow_model_requests(False):
        with pytest.raises(RuntimeError, match='Model requests are not allowed'):
            await target.generate('a robot')


async def test_test_image_generation_model_is_exempt_from_request_guard():
    """`ALLOW_MODEL_REQUESTS`'s docstring promises `TestImageGenerationModel` is unaffected; pin that promise.

    Without this, adding the guard to `TestImageGenerationModel.generate` would break every user's
    test suite while this file still passed, since nothing else here runs with the flag off.
    """
    generator = ImageGenerator(TestImageGenerationModel())

    with override_allow_model_requests(False):
        result = await generator.generate('a robot')

    assert result.images[0].content.media_type == 'image/png'


def test_images_module_exports_image_generator():
    assert 'ImageGenerator' in images_module.__all__


async def test_image_generator_settings_precedence():
    test_model = TestImageGenerationModel(settings={'dimensions': (1024, 1024), 'extra_body': {'quality': 'high'}})
    generator = ImageGenerator(test_model, settings={'dimensions': (512, 512), 'extra_body': {'quality': 'low'}})

    await generator.generate('tiny robot', settings={'extra_body': {'quality': 'auto'}})

    expected_settings: ImageGenerationSettings = {'dimensions': (512, 512), 'extra_body': {'quality': 'auto'}}
    assert test_model.last_settings == expected_settings


async def test_image_generator_forwards_reference_images():
    test_model = TestImageGenerationModel()
    generator = ImageGenerator(test_model)
    images = (
        ImageUrl('https://example.com/reference.png'),
        BinaryImage(data=TINY_PNG, media_type='image/png'),
        UploadedFile(file_id='file-reference', provider_name='openai', media_type='image/webp'),
    )

    await generator.generate('edit these images', images=images)

    assert test_model.last_images == list(images)


async def test_image_generator_override():
    default_model = TestImageGenerationModel(model_name='default')
    override_model = TestImageGenerationModel(model_name='override')
    generator = ImageGenerator(default_model)

    with generator.override(model=override_model):
        result = await generator.generate('tiny robot')
        assert result.model_name == 'override'

    with generator.override():
        result = await generator.generate('tiny robot')
        assert result.model_name == 'default'


async def test_image_generator_eager_and_deferred_model_inference(monkeypatch: pytest.MonkeyPatch):
    resolved_model = TestImageGenerationModel(model_name='resolved')
    inferred_models: list[object] = []

    def infer_model(model: object) -> TestImageGenerationModel:
        inferred_models.append(model)
        return resolved_model

    monkeypatch.setattr(images_module, 'infer_image_generation_model', infer_model)

    eager_generator = ImageGenerator('test:eager', defer_model_check=False)
    assert eager_generator.model is resolved_model
    assert inferred_models == ['test:eager']

    inferred_models.clear()
    deferred_generator = ImageGenerator('test:deferred')
    assert deferred_generator.model == 'test:deferred'
    assert inferred_models == []

    result = await deferred_generator.generate('tiny robot')
    assert result.model_name == 'resolved'
    assert deferred_generator.model is resolved_model
    assert inferred_models == ['test:deferred']


def test_infer_image_generation_model_requires_provider_prefix():
    with pytest.raises(ValueError, match='provide a provider prefix'):
        infer_image_generation_model('gpt-image-1')


@pytest.mark.parametrize('model', ['anthropic:claude-sonnet-4-5', 'cohere:embed-v4.0'])
def test_infer_image_generation_model_rejects_provider_without_image_support(model: str):
    """The provider resolves before dispatch, so the error names it rather than calling the model unknown."""
    provider_name = model.split(':', maxsplit=1)[0]
    with pytest.raises(UserError, match=f"Provider '{provider_name}' does not support direct image generation"):
        infer_image_generation_model(model, provider_factory=lambda name: MagicMock())


def test_infer_image_generation_model_rejects_unsupported_openai_gateway_route():
    """The gateway route is rejected before the provider resolves, so no gateway credentials are needed."""
    with pytest.raises(UserError) as exc_info:
        infer_image_generation_model('gateway/openai:gpt-image-2', provider_factory=lambda name: MagicMock())

    assert str(exc_info.value) == snapshot(
        "Image generation provider 'gateway/openai' cannot be routed through the Pydantic AI Gateway. The supported gateway route is `gateway/google`."
    )


def test_infer_image_generation_model_rejects_unsupported_xai_gateway_route():
    """`gateway_provider('xai')` raises on its own; the route check runs first so the error names the fix."""
    with pytest.raises(UserError) as exc_info:
        infer_image_generation_model('gateway/xai:grok-imagine-image', provider_factory=lambda name: MagicMock())

    assert str(exc_info.value) == snapshot(
        "Image generation provider 'gateway/xai' cannot be routed through the Pydantic AI Gateway. The supported gateway route is `gateway/google`."
    )


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
def test_infer_image_generation_model_google_cloud(env: TestEnv):
    """`google-cloud:` is Vertex AI, and `system` reports the provider's own name."""
    for name in ('GOOGLE_APPLICATION_CREDENTIALS', 'GOOGLE_CLOUD_PROJECT', 'GOOGLE_CLOUD_LOCATION', 'GEMINI_API_KEY'):
        env.remove(name)
    env.set('GOOGLE_API_KEY', 'mock-api-key')

    model = infer_image_generation_model('google-cloud:gemini-3.1-flash-image')

    assert isinstance(model, GoogleImageGenerationModel)
    assert model.model_name == 'gemini-3.1-flash-image'
    assert model.system == 'google-cloud'


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
def test_infer_image_generation_model_gateway_google(env: TestEnv):
    """The gateway serves Gemini over its Vertex route, so `gateway/google` resolves to `google-cloud`."""
    env.set('PYDANTIC_AI_GATEWAY_API_KEY', 'test-api-key')
    env.set('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.dev/proxy')

    model = infer_image_generation_model('gateway/google:gemini-3.1-flash-image')

    assert isinstance(model, GoogleImageGenerationModel)
    assert model.model_name == 'gemini-3.1-flash-image'
    assert model.system == 'google-cloud'
    assert model.base_url == snapshot('https://gateway.pydantic.dev/proxy/google-vertex')
    # `_map_input_image` branches on the client's transport rather than on `system`, so the route is
    # only proven Vertex-shaped once the flag it actually reads is asserted.
    assert model._is_google_cloud is True  # pyright: ignore[reportPrivateUsage]


async def test_wrapper_image_generation_model_delegates_properties():
    wrapped = TestImageGenerationModel(settings={'dimensions': (1024, 1024)})
    model = WrapperImageGenerationModel(wrapped)

    result = await model.generate('tiny robot')

    assert result.model_name == 'test'
    assert model.model_name == wrapped.model_name
    assert model.system == wrapped.system
    assert model.settings == {'dimensions': (1024, 1024)}
    assert model.base_url is None


def test_wrapper_image_generation_model_deepcopy():
    model = WrapperImageGenerationModel(TestImageGenerationModel(settings={'dimensions': (1024, 1024)}))

    copied = deepcopy(model)

    assert copied is not model
    assert copied.wrapped is not model.wrapped
    assert copied.settings == {'dimensions': (1024, 1024)}


def test_image_generator_sync_forwards_reference_images():
    test_model = TestImageGenerationModel()
    generator = ImageGenerator(test_model)
    image = BinaryImage(data=TINY_PNG, media_type='image/png')

    generator.generate_sync('edit this image', images=[image])

    assert test_model.last_images == [image]


def test_image_generation_cost_is_unavailable_for_unpriced_models():
    """`TestImageGenerationModel` has no pricing data, so `cost()` surfaces `genai-prices`' `LookupError`.

    Models priced per generated image rather than per token are in the same position: there is no
    unit that counts generated images. The token-priced case is covered below.
    """
    result = ImageGenerator(TestImageGenerationModel()).generate_sync('tiny robot')

    with pytest.raises(LookupError, match='Unable to find provider'):
        result.cost()


def test_image_generation_cost_is_calculated_for_token_priced_models():
    """Token-priced image models resolve through `genai-prices` like any other result type.

    Pins that `cost()` is wired to `calc_price` rather than raising unconditionally.
    """
    result = ImageGenerationResult(
        images=[GeneratedImage(content=BinaryImage(data=TINY_PNG, media_type='image/png'))],
        prompt='tiny robot',
        model_name='gpt-image-1',
        provider_name='openai',
        usage=RequestUsage(input_tokens=100, output_tokens=1500),
    )

    price = result.cost()

    assert price.total_price == snapshot(Decimal('0.0605'))


async def test_image_generation_requires_non_empty_prompt():
    with pytest.raises(UserError, match='non-empty prompt'):
        await TestImageGenerationModel().generate('  ')


async def test_image_generation_rejects_non_image_uploaded_file():
    document = UploadedFile(file_id='file-document', provider_name='openai', media_type='application/pdf')

    with pytest.raises(UserError, match='must have an image media type'):
        await TestImageGenerationModel().generate('edit this image', images=[document])


async def test_image_generation_rejects_invalid_input_type():
    invalid_input = cast(ImageGenerationInput, object())

    with pytest.raises(UserError, match='must be `ImageUrl`, `BinaryImage`, or `UploadedFile`'):
        await TestImageGenerationModel().generate('edit this image', images=[invalid_input])


def test_merge_image_generation_settings():
    base: ImageGenerationSettings = {'dimensions': (1024, 1024), 'extra_body': {'provider_option': True}}
    overrides: ImageGenerationSettings = {'aspect_ratio': '16:9'}

    assert merge_image_generation_settings(base, overrides) == snapshot(
        {'dimensions': (1024, 1024), 'extra_body': {'provider_option': True}, 'aspect_ratio': '16:9'}
    )
    assert merge_image_generation_settings(None, overrides) == overrides
    assert merge_image_generation_settings(base, None) == base


async def test_image_generation_dimensions_are_mutually_exclusive():
    settings: ImageGenerationSettings = {'dimensions': (1024, 1024), 'aspect_ratio': '1:1'}

    with pytest.raises(UserError, match='mutually exclusive'):
        await TestImageGenerationModel().generate('tiny robot', settings=settings)


@pytest.mark.parametrize(
    'dimensions',
    [
        (0, 1024),
        (1024, -1),
        cast(tuple[int, int], (1024,)),
        cast(tuple[int, int], (True, 1024)),
        cast(tuple[int, int], [1024, 1024]),
    ],
)
async def test_image_generation_dimensions_must_be_positive_integer_tuple(dimensions: tuple[int, int]):
    with pytest.raises(UserError, match=r'`dimensions` must be a .* tuple of positive integers'):
        await TestImageGenerationModel().generate('tiny robot', settings={'dimensions': dimensions})


def test_known_openai_image_generation_model_names():
    known_names = get_args(KnownImageGenerationModelName.__value__)

    assert {name for name in known_names if name.startswith('openai:')} == {
        'openai:gpt-image-1-mini',
        'openai:gpt-image-1.5',
        'openai:gpt-image-2',
        'openai:gpt-image-2.5-flare',
        'openai:gpt-image-2.6-flare',
        'openai:gpt-image-2.6-sunburst',
    }


def test_known_google_image_generation_model_names():
    known_names = get_args(KnownImageGenerationModelName.__value__)

    assert {name for name in known_names if name.startswith('google:')} == {
        'google:gemini-3-pro-image',
        'google:gemini-3.1-flash-image',
        'google:gemini-3.1-flash-lite-image',
        'google:gemini-nano-banana-2.1',
        'google:gemini-nano-banana-3',
    }


def test_known_google_cloud_image_generation_model_names():
    """Vertex AI serves the same Gemini image models under the `google-cloud:` prefix."""
    known_names = get_args(KnownImageGenerationModelName.__value__)

    assert {name for name in known_names if name.startswith('google-cloud:')} == {
        'google-cloud:gemini-3-pro-image',
        'google-cloud:gemini-3.1-flash-image',
        'google-cloud:gemini-3.1-flash-lite-image',
        'google-cloud:gemini-nano-banana-2.1',
        'google-cloud:gemini-nano-banana-3',
    }


def test_known_xai_image_generation_model_names():
    """Pin the current curated xAI image models."""
    known_names = get_args(KnownImageGenerationModelName.__value__)

    assert {name for name in known_names if name.startswith('xai:')} == {
        'xai:grok-imagine-image',
        'xai:grok-imagine-image-2.0',
        'xai:grok-imagine-image-quality',
    }


def _xai_cassette_response_bytes() -> bytes:
    response = xai_image_pb2.ImageResponse()
    response.images.add().base64 = 'dGlueSByb2JvdA=='
    return response.SerializeToString()


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
@pytest.mark.parametrize('method', ['sample', 'sample_batch'])
async def test_xai_proto_cassette_replay_validates_image_request_with_binary_placeholder(
    method: Literal['sample', 'sample_batch'],
):
    """A data URL replays against a placeholder recording the same kind and byte length."""
    cassette = XaiProtoCassette()
    cassette.interactions.append(
        ImageMethodInteraction(
            method=method,
            response_raw=_xai_cassette_response_bytes(),
            response_count=1,
            request_json={
                '_args': ["'tiny robot'", "'grok-imagine-image'"],
                'image_url': '<data URL len=38>',
                'image_format': 'base64',
            },
        )
    )
    client = XaiProtoCassetteClient(cassette)

    if method == 'sample':
        await client.image.sample(
            'tiny robot',
            'grok-imagine-image',
            image_url='data:image/png;base64,dGlueSByb2JvdA==',
            image_format='base64',
        )
    else:
        responses = await client.image.sample_batch(
            'tiny robot',
            'grok-imagine-image',
            image_url='data:image/png;base64,dGlueSByb2JvdA==',
            image_format='base64',
        )
        assert len(responses) == 1

    assert client.interaction_idx == 1


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_proto_cassette_replay_rejects_different_image_request():
    cassette = XaiProtoCassette()
    cassette.interactions.append(
        ImageMethodInteraction(
            method='sample',
            response_raw=_xai_cassette_response_bytes(),
            response_count=1,
            request_json={'_args': ["'tiny robot'", "'grok-imagine-image'"], 'image_format': 'base64'},
        )
    )
    client = XaiProtoCassetteClient(cassette)

    with pytest.raises(RuntimeError, match='Cassette request mismatch'):
        await client.image.sample('different robot', 'grok-imagine-image', image_format='base64')


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_proto_cassette_replay_rejects_binary_placeholder_of_different_length():
    """A swapped reference image is caught: the placeholder pins byte length, not just the kind."""
    cassette = XaiProtoCassette()
    cassette.interactions.append(
        ImageMethodInteraction(
            method='sample',
            response_raw=_xai_cassette_response_bytes(),
            response_count=1,
            request_json={
                '_args': ["'tiny robot'", "'grok-imagine-image'"],
                'image_url': '<data URL len=131455>',
                'image_format': 'base64',
            },
        )
    )
    client = XaiProtoCassetteClient(cassette)

    with pytest.raises(RuntimeError, match='Cassette request mismatch'):
        await client.image.sample(
            'tiny robot',
            'grok-imagine-image',
            image_url='data:image/png;base64,dGlueSByb2JvdA==',
            image_format='base64',
        )


def test_google_geometry_profiles_conflicts_and_unknown_models():
    geometry = google_geometry.resolve_google_geometry(
        'gemini-3.1-flash-image',
        {'dimensions': (1024, 1024)},
        provider_aspect_ratio='1:1',
        provider_size='2K',
        provider_size_is_set=True,
    )
    assert (geometry.aspect_ratio, geometry.image_size, geometry.conflicts) == snapshot(('1:1', '2K', ['dimensions']))

    # `1:2` is absent from every Gemini geometry profile, yet still reaches the model: our tables say
    # which shapes we can name for `dimensions`, not what the API accepts.
    unprofiled_ratio = google_geometry.resolve_google_geometry(
        'gemini-2.5-flash-image',
        {'aspect_ratio': '1:2'},
        provider_aspect_ratio=None,
        provider_size=None,
        provider_size_is_set=False,
    )
    assert (unprofiled_ratio.aspect_ratio, unprofiled_ratio.image_size) == ('1:2', None)

    unknown_model_ratio = google_geometry.resolve_google_geometry(
        'future-image-model',
        {'aspect_ratio': '1:2'},
        provider_aspect_ratio=None,
        provider_size=None,
        provider_size_is_set=False,
    )
    assert (unknown_model_ratio.aspect_ratio, unknown_model_ratio.image_size) == ('1:2', None)

    tiered_model_ratio = google_geometry.resolve_google_geometry(
        'gemini-3-pro-image',
        {'aspect_ratio': '1:2'},
        provider_aspect_ratio=None,
        provider_size=None,
        provider_size_is_set=False,
    )
    assert (tiered_model_ratio.aspect_ratio, tiered_model_ratio.image_size) == ('1:2', '1K')

    assert google_geometry.resolve_google_dimensions('gemini-3-pro-image', (1024, 1024)) == ('1:1', '1K')
    future_geometry = google_geometry.resolve_google_geometry(
        'future-image-model',
        {},
        provider_aspect_ratio=None,
        provider_size='4K',
        provider_size_is_set=True,
    )
    assert future_geometry.image_size == '4K'
    supported_size = google_geometry.resolve_google_geometry(
        'gemini-3.1-flash-image',
        {},
        provider_aspect_ratio=None,
        provider_size='2K',
        provider_size_is_set=True,
    )
    assert supported_size.image_size == '2K'
    with pytest.raises(UserError, match='does not support'):
        google_geometry.resolve_google_dimensions('future-image-model', (1024, 1024))


@pytest.mark.parametrize(
    ('aspect_ratio', 'tiers'),
    [
        ('1:4', {'512': (256, 1024), '1K': (512, 2064), '2K': (1024, 4128), '4K': (2048, 8256)}),
        ('1:8', {'512': (176, 1456), '1K': (352, 2928), '2K': (704, 5856), '4K': (1408, 11712)}),
        ('4:1', {'512': (1024, 256), '1K': (2064, 512), '2K': (4128, 1024), '4K': (8256, 2048)}),
        ('8:1', {'512': (1456, 176), '1K': (2928, 352), '2K': (5856, 704), '4K': (11712, 1408)}),
        ('21:9', {'512': (784, 336), '1K': (1584, 672), '2K': (3168, 1344), '4K': (6336, 2688)}),
    ],
)
def test_google_extended_ratio_dimensions_match_the_live_api(aspect_ratio: str, tiers: dict[str, tuple[int, int]]):
    """The extended Gemini 3.1 ratios resolve to the shapes the models actually return.

    Google publishes different pixel sizes for most of these rows — `384x3072` for `1:8` at `1K`, where
    the model returns `352x2928` — and the rows do not scale uniformly from the `512` tier the way the
    standard ratios do, so every cell was probed against the live API. `21:9` is here for the same
    reason: its `512` tier is `784x336`, not half of the `1K` shape. Flash Lite returns the same `1K`
    shapes as Flash and serves no other tier: the `512` column Google documents for it is rejected.
    """
    for image_size, dimensions in tiers.items():
        assert google_geometry.resolve_google_dimensions('gemini-3.1-flash-image', dimensions) == (
            aspect_ratio,
            image_size,
        )

    assert google_geometry.resolve_google_dimensions('gemini-3.1-flash-lite-image', tiers['1K']) == (
        aspect_ratio,
        '1K',
    )
    with pytest.raises(UserError, match='does not support'):
        google_geometry.resolve_google_dimensions('gemini-3.1-flash-lite-image', tiers['512'])


@pytest.mark.parametrize(
    'model_name',
    ['gpt-image-2', 'gpt-image-2.5-flare', 'gpt-image-2.5-sunburst', 'gpt-image-2.6-flare', 'gpt-image-2.6-sunburst'],
)
@pytest.mark.parametrize(
    ('dimensions', 'error_message'),
    [
        ((4096, 2048), 'longest edge'),
        ((3072, 992), 'aspect ratio'),
        ((800, 800), 'total pixel count'),
    ],
)
def test_openai_gpt_image_2_rejects_out_of_bounds_dimensions(
    model_name: str, dimensions: tuple[int, int], error_message: str
):
    """GPT Image 2.5 and 2.6 take the GPT Image 2 size limits.

    OpenAI's image generation guide gives GPT Image 2.5 the GPT Image 2 limits. The live Images API
    rejects `1000x1000`, `800x800`, `3856x1296`, `3840x1024` and `3840x2224` for both 2.6 models with
    the same messages as for `gpt-image-2`.
    """
    with pytest.raises(UserError, match=error_message):
        openai_geometry.resolve_openai_dimensions(model_name, dimensions)


def test_openai_geometry_conflicts_and_invalid_compatibility_sizes():
    geometry = openai_geometry.resolve_openai_geometry(
        'gpt-image-2',
        {'dimensions': (1024, 1024)},
        provider_size='1280x720',
    )
    assert geometry.size == '1280x720'
    assert geometry.conflicts == ['dimensions']

    assert not openai_geometry.size_matches_aspect_ratio('invalid', '1:1')
    assert openai_geometry.parse_dimensions('invalidx10') is None
    assert openai_geometry.parse_dimensions('0x10') is None


def test_openai_geometry_reports_a_conflict_for_non_dimensional_provider_size():
    """`openai_size='auto'` names no shape, so any `aspect_ratio` beside it is reported as overridden.

    `'auto'` is OpenAI's own default and a documented `openai_size` value, and it is the one provider
    size that cannot agree with a ratio: `parse_dimensions` returns `None` for it, so the compatibility
    check can only fail. The warning is the honest answer — the ratio really is being dropped.
    """
    geometry = openai_geometry.resolve_openai_geometry(
        'gpt-image-1',
        {'aspect_ratio': '1:1'},
        provider_size='auto',
    )

    assert (geometry.size, geometry.conflicts) == snapshot(('auto', ['aspect_ratio']))


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
def test_xai_geometry_reports_provider_conflicts_with_dimensions():
    geometry = xai_geometry.resolve_xai_geometry(
        'grok-imagine-image',
        {'dimensions': (1024, 1024)},
        provider_aspect_ratio='16:9',
        provider_resolution='2k',
    )

    assert (geometry.aspect_ratio, geometry.resolution, geometry.conflicts) == snapshot(
        ('16:9', '2k', ['dimensions', 'dimensions'])
    )

    matching_geometry = xai_geometry.resolve_xai_geometry(
        'grok-imagine-image',
        {'dimensions': (1024, 1024)},
        provider_aspect_ratio='1:1',
        provider_resolution='1k',
    )
    assert matching_geometry.conflicts == []


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_infer_google_image_generation_model():
    model = infer_image_generation_model(
        'google:gemini-2.5-flash-image',
        provider_factory=lambda _: GoogleProvider(api_key='test-api-key'),
    )

    assert isinstance(model, GoogleImageGenerationModel)
    assert model.model_name == 'gemini-2.5-flash-image'
    assert model.system == 'google'
    assert model.base_url == 'https://generativelanguage.googleapis.com/'


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
def test_google_image_generation_model_infers_string_provider(monkeypatch: pytest.MonkeyPatch):
    provider = GoogleProvider(api_key='test-api-key')
    infer_provider = MagicMock(return_value=provider)
    monkeypatch.setattr(google_images, 'infer_provider', infer_provider)

    model = GoogleImageGenerationModel('gemini-2.5-flash-image')

    assert model.system == 'google'
    infer_provider.assert_called_once_with('google')


@asynccontextmanager
async def _mock_google_provider(
    handle_request: Callable[[httpx2.Request], httpx2.Response],
    *,
    build_provider: Callable[[google_types.HttpOptions], BaseGoogleProvider] | None = None,
) -> AsyncGenerator[BaseGoogleProvider]:
    """A Google provider whose transport is `handle_request`, closed when the block exits.

    `base_url` is pinned so `provider_url` is asserted against a value the test controls rather than
    the SDK's default endpoint. `build_provider` receives the wired `HttpOptions` and returns a
    provider built from a pre-built `client=`, for the constructions where the provider's name and its
    client's transport disagree.
    """
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle_request))
    try:
        if build_provider is None:
            yield GoogleProvider(api_key='test-api-key', base_url='https://example.com', http_client=http_client)
        else:
            yield build_provider(
                google_types.HttpOptions(base_url='https://example.com', httpx_async_client=http_client)
            )
    finally:
        await http_client.aclose()


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_wire_payload_and_response_mapping():
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [
                                {
                                    'inlineData': {'data': 'dGhvdWdodA==', 'mimeType': 'image/png'},
                                    'thought': True,
                                },
                                {
                                    'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'},
                                    'thoughtSignature': 'c2lnbmF0dXJl',
                                },
                            ],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                        'index': 0,
                    },
                    {'finishReason': 'OTHER'},
                ],
                'modelVersion': 'gemini-2.5-flash-image',
                'responseId': 'response-123',
                'usageMetadata': {
                    'candidatesTokenCount': 5,
                    'candidatesTokensDetails': [{'modality': 'IMAGE', 'tokenCount': 5}],
                    'cacheTokensDetails': [{'modality': 'TEXT', 'tokenCount': 2}],
                    'cachedContentTokenCount': 2,
                    'promptTokenCount': 3,
                    'promptTokensDetails': [
                        {'modality': 'TEXT', 'tokenCount': 1},
                        {'modality': 'IMAGE', 'tokenCount': 2},
                        {'modality': 'TEXT'},
                    ],
                    'thoughtsTokenCount': 2,
                    'toolUsePromptTokenCount': 4,
                    'toolUsePromptTokensDetails': [{'modality': 'TEXT', 'tokenCount': 4}],
                    'totalTokenCount': 10,
                },
            },
        )

    settings = GoogleImageGenerationSettings(
        google_image_config={'aspect_ratio': '1:1'},
        extra_headers={'x-test-header': 'test-value'},
    )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        result = await model.generate(
            'replace the subject',
            images=[
                BinaryImage(
                    data=b'first-image',
                    media_type='image/png',
                    vendor_metadata={'media_resolution': {'level': 'MEDIA_RESOLUTION_LOW'}},
                ),
                UploadedFile(
                    file_id='https://generativelanguage.googleapis.com/v1beta/files/file-123',
                    provider_name='google',
                    media_type='image/webp',
                ),
                ImageUrl(
                    'https://generativelanguage.googleapis.com/v1beta/files/file-456',
                    media_type='image/jpeg',
                ),
            ],
            settings=settings,
        )

        conflicting_settings = GoogleImageGenerationSettings(
            aspect_ratio='16:9',
            google_image_config={'aspect_ratio': '1:1'},
        )
        with pytest.warns(
            UserWarning,
            match=r'used provider-specific settings instead of: `aspect_ratio`',
        ):
            await model.generate('conflicting settings', settings=conflicting_settings)

        await model.generate(
            'provider-specific size',
            settings=GoogleImageGenerationSettings(google_image_config={'image_size': '4K'}),
        )

    assert len(requests) == 3
    request = requests[0]
    assert request.method == 'POST'
    assert request.url.path == '/v1beta/models/gemini-2.5-flash-image:generateContent'
    assert request.headers['x-test-header'] == 'test-value'
    assert json.loads(request.content) == snapshot(
        {
            'contents': [
                {
                    'parts': [
                        {'text': 'replace the subject'},
                        {
                            'inlineData': {'data': 'Zmlyc3QtaW1hZ2U=', 'mime_type': 'image/png'},
                            'mediaResolution': {'level': 'MEDIA_RESOLUTION_LOW'},
                        },
                        {
                            'fileData': {
                                'file_uri': 'https://generativelanguage.googleapis.com/v1beta/files/file-123',
                                'mime_type': 'image/webp',
                            }
                        },
                        {
                            'fileData': {
                                'file_uri': 'https://generativelanguage.googleapis.com/v1beta/files/file-456',
                                'mime_type': 'image/jpeg',
                            }
                        },
                    ],
                    'role': 'user',
                }
            ],
            'generationConfig': {
                'imageConfig': {'aspectRatio': '1:1'},
                'responseModalities': ['IMAGE'],
            },
        }
    )
    assert result == snapshot(
        ImageGenerationResult(
            images=[
                GeneratedImage(
                    content=BinaryImage(data=b'hello', media_type='image/png'),
                    output_format='png',
                    provider_details={'has_thought_signature': True},
                )
            ],
            prompt='replace the subject',
            model_name='gemini-2.5-flash-image',
            provider_name='google',
            timestamp=IsDatetime(),
            usage=RequestUsage(
                input_tokens=7,
                cache_read_tokens=2,
                output_tokens=7,
                cache_text_read_tokens=2,
                input_text_tokens=5,
                input_image_tokens=2,
                output_image_tokens=5,
                details={
                    'thoughts_tokens': 2,
                    'cached_content_tokens': 2,
                    'tool_use_prompt_tokens': 4,
                    'text_prompt_tokens': 1,
                    'image_prompt_tokens': 2,
                    'text_cache_tokens': 2,
                    'image_candidates_tokens': 5,
                    'text_tool_use_prompt_tokens': 4,
                },
                output_reasoning_tokens=2,
                input_tool_tokens=4,
                input_text_tool_tokens=4,
            ),
            provider_details={'finish_reason': 'STOP'},
            provider_response_id='response-123',
            provider_url='https://example.com',
        )
    )


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_requires_media_type_for_files_api_url():
    """A Files API `ImageUrl` without an explicit `media_type` fails with actionable guidance.

    Those URIs carry no file extension, so `ImageUrl.media_type` cannot infer one and raises a bare
    `ValueError` naming neither the branch nor the fix — on exactly the input this branch exists for.
    """
    provider = GoogleProvider(api_key='test-api-key')
    model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

    with pytest.raises(UserError, match='carry no file extension'):
        await model.generate(
            'edit this',
            images=[ImageUrl('https://generativelanguage.googleapis.com/v1beta/files/file-789')],
        )


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_resolves_dimensions_and_aspect_ratio():
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [{'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'}}],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                    }
                ]
            },
        )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=provider)
        unknown_model = GoogleImageGenerationModel('future-image-model', provider=provider)

        await model.generate('wide image', settings={'dimensions': (1376, 768)})
        await model.generate('portrait image', settings={'aspect_ratio': '3:4'})
        # No Gemini geometry profile lists `1:2`, and it reaches the wire anyway: the profiles record
        # the shapes we can name for `dimensions`, and Gemini itself judges the ratio it is sent.
        await model.generate('unprofiled ratio', settings={'aspect_ratio': '1:2'})
        await unknown_model.generate('unknown model', settings={'aspect_ratio': '1:2'})
        await model.generate(
            'explicit tier',
            settings=GoogleImageGenerationSettings(aspect_ratio='16:9', google_image_config={'image_size': '4K'}),
        )
        with pytest.raises(UserError, match=r'does not support `dimensions=\(1920, 1080\)`'):
            await model.generate('unsupported dimensions', settings={'dimensions': (1920, 1080)})

    assert [json.loads(request.content)['generationConfig']['imageConfig'] for request in requests] == [
        {'aspectRatio': '16:9', 'imageSize': '1K'},
        {'aspectRatio': '3:4', 'imageSize': '1K'},
        {'aspectRatio': '1:2', 'imageSize': '1K'},
        {'aspectRatio': '1:2'},
        {'imageSize': '4K', 'aspectRatio': '16:9'},
    ]


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_wires_extra_body():
    """The `extra_body` escape hatch is merged into the outgoing `generateContent` request body.

    `ImageGenerationSettings.extra_body` reached the Google adapter but was silently dropped — the resolver
    forwarded only `extra_headers`. `google.genai`'s `HttpOptions.extra_body` recursively merges its dict into
    the request body, so a caller's extra fields must appear on the wire (and must not raise a spurious
    "ignored unsupported settings" warning, since the setting is now honored).

    - `HttpOptions.extra_body` ("Extra parameters to add to the request body"): python-genai
      `google/genai/types.py` `HttpOptions.extra_body`.
    - Merge site: python-genai `google/genai/_api_client.py`
      `_common.recursive_dict_update(request_dict, patched_http_options.extra_body)`.
    """
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [{'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'}}],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                    }
                ]
            },
        )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        await model.generate('a robot', settings={'extra_body': {'labels': {'team': 'growth'}}})

    assert json.loads(requests[0].content)['labels'] == snapshot({'team': 'growth'})


_GOOGLE_IMAGE_RESPONSE = {
    'candidates': [
        {
            'content': {'parts': [{'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'}}], 'role': 'model'},
            'finishReason': 'STOP',
        }
    ]
}


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.parametrize(
    'extra_headers,expected',
    [
        ({'User-Agent': 'support-bot'}, ['google-genai support-bot']),
        ({'user-agent': 'support-bot'}, ['google-genai support-bot']),
        ({'USER-AGENT': 'support-bot'}, ['google-genai support-bot']),
        ({'User-Agent': ''}, ['google-genai']),
    ],
)
async def test_google_image_generation_extra_headers_user_agent_replaces_ours(
    extra_headers: dict[str, str], expected: list[str]
):
    """A user-agent in `extra_headers` replaces ours in any spelling, on the one line google-genai adds its label to.

    google-genai would prefix its label to an empty value, leaving a trailing space that h11 rejects.
    """
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_GOOGLE_IMAGE_RESPONSE)

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)
        await model.generate('a robot', settings={'extra_headers': extra_headers})

    assert google_user_agents(requests[0]) == expected


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.parametrize(
    'extra_headers',
    [
        {'User-Agent': 'per-request-app'},
        {'user-agent': 'per-request-app'},
        {'USER-AGENT': 'per-request-app'},
        {'user-agent': ' per-request-app'},
    ],
)
@pytest.mark.parametrize(
    'client_header,expected',
    [
        ('user-agent', ['google-genai per-request-app']),
        ('User-Agent', ['per-request-app', 'google-genai per-request-app']),
    ],
)
async def test_google_image_generation_extra_headers_user_agent_replaces_user_built_client_user_agent(
    client_header: str, extra_headers: dict[str, str], expected: list[str]
):
    """A user-agent in `extra_headers` replaces the one the user set on their own client, in any spelling.

    Before google-genai 3.4, a client given `User-Agent` sends google-genai's lowercase `user-agent` beside it, which
    no per-request header can remove, so the caller's value goes on both. Without google-genai's label in front, h11
    rejects the surrounding whitespace, so it's stripped.
    """
    if client_header == 'User-Agent' and google_genai_merges_user_agent_spellings():
        expected = ['google-genai per-request-app']
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_GOOGLE_IMAGE_RESPONSE)

    async with _mock_google_provider(
        handle_request,
        build_provider=lambda http_options: GoogleProvider(
            client=GoogleClient(
                api_key='test-api-key',
                http_options=http_options.model_copy(update={'headers': {client_header: 'client-app'}}),
            )
        ),
    ) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)
        await model.generate('a robot', settings={'extra_headers': extra_headers})

    assert google_user_agents(requests[0]) == expected


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_caller_built_client_api_version():
    """A client the caller built without a version generates on `v1beta`, as the provider's own does.

    Not recorded: the claim is about the request path. See `caller_client_api_version`.
    """
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_GOOGLE_IMAGE_RESPONSE)

    async with _mock_google_provider(
        handle_request,
        build_provider=lambda http_options: GoogleProvider(
            client=GoogleClient(api_key='test-api-key', http_options=http_options)
        ),
    ) as provider:
        await GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider).generate('a robot')

    assert [request.url.path for request in requests] == [
        f'/{caller_client_api_version()}/models/gemini-2.5-flash-image:generateContent'
    ]


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_warns_for_unmergeable_extra_body():
    """`extra_body` is typed `object`, and only a string-keyed mapping can be merged into a JSON body.

    Anything else is dropped, and dropping an explicitly-set portable setting without saying so is what
    the xAI sibling already warns about for the same field.
    """
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [{'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'}}],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                    }
                ]
            },
        )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        with pytest.warns(UserWarning, match=r'ignored unsupported settings: `extra_body`'):
            await model.generate('a robot', settings={'extra_body': ['not-a-mapping']})

    assert 'not-a-mapping' not in requests[0].content.decode()


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_downloads_image_url(monkeypatch: pytest.MonkeyPatch):
    download_mock = AsyncMock(return_value={'data': b'downloaded', 'data_type': 'image/webp'})
    monkeypatch.setattr(google_images, '_download_item', download_mock)
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [{'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'}}],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                    }
                ]
            },
        )

    image_url = ImageUrl('https://example.com/reference.png')

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        await model.generate('edit this image', images=[image_url])

    download_mock.assert_awaited_once_with(image_url, data_format='bytes')
    body = json.loads(requests[0].content)
    assert body['contents'][0]['parts'][1] == {'inlineData': {'data': 'ZG93bmxvYWRlZA==', 'mime_type': 'image/webp'}}


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_cloud_image_generation_downloads_files_api_url(monkeypatch: pytest.MonkeyPatch):
    """On the Vertex transport a Files API URL is downloaded and inlined instead of sent as `fileData`.

    Only the Gemini Developer API resolves `generativelanguage.googleapis.com/v1beta/files` URIs, so the
    `fileData` shortcut is keyed on the transport like the `UploadedFile` rejection: forwarding the URL
    would hand Vertex a reference it cannot fetch.

    Built on the disagreeing pair — a Vertex client stored as-is by `GoogleProvider`, which keeps `name`
    `'google'` — so a name-keyed regression fails here. A `GoogleCloudProvider` would agree with its own
    transport and keep passing either way.

    The blob's `mime_type` spelling is google-genai's serialization rather than ours; the coverage is
    that the downloaded `image/webp` wins over the URL's declared `image/png`.

    Not a VCR test because `_download_item` is monkeypatched, so no fetch reaches the wire.
    """
    download_mock = AsyncMock(return_value={'data': b'downloaded', 'data_type': 'image/webp'})
    monkeypatch.setattr(google_images, '_download_item', download_mock)
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [{'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'}}],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                    }
                ]
            },
        )

    image_url = ImageUrl('https://generativelanguage.googleapis.com/v1beta/files/abc123', media_type='image/png')

    async with _mock_google_provider(
        handle_request,
        build_provider=lambda http_options: GoogleProvider(
            client=GoogleClient(vertexai=True, api_key='test-api-key', http_options=http_options)
        ),
    ) as provider:
        model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=provider)
        assert model.system == 'google'

        await model.generate('edit this image', images=[image_url])

    download_mock.assert_awaited_once_with(image_url, data_format='bytes')
    body = json.loads(requests[0].content)
    assert body['contents'][0]['parts'][1] == {'inlineData': {'data': 'ZG93bmxvYWRlZA==', 'mime_type': 'image/webp'}}


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_force_download_beats_files_api_shortcut(monkeypatch: pytest.MonkeyPatch):
    """`force_download=True` inlines a Files API URL that the Gemini transport would otherwise forward.

    The `fileData` shortcut is guarded by three conjuncts, and the other two — the transport and the URL
    prefix — are each pinned both ways by the neighbouring tests, so line coverage stays at 100% while
    this one goes unvisited. Forwarding here would silently drop an explicitly requested download.
    """
    download_mock = AsyncMock(return_value={'data': b'downloaded', 'data_type': 'image/webp'})
    monkeypatch.setattr(google_images, '_download_item', download_mock)
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [{'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'}}],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                    }
                ]
            },
        )

    image_url = ImageUrl(
        'https://generativelanguage.googleapis.com/v1beta/files/abc123',
        media_type='image/png',
        force_download=True,
    )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        await model.generate('edit this image', images=[image_url])

    download_mock.assert_awaited_once_with(image_url, data_format='bytes')
    body = json.loads(requests[0].content)
    assert body['contents'][0]['parts'][1] == snapshot(
        {'inlineData': {'data': 'ZG93bmxvYWRlZA==', 'mime_type': 'image/webp'}}
    )


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.parametrize(
    ('image_bytes', 'expected'),
    [
        pytest.param(b'\xff\xd8\xff\xe0jpeg-bytes', ('image/jpeg', 'jpeg'), id='sniffed-jpeg'),
        pytest.param(b'not-a-recognized-image', ('image/png', 'png'), id='unrecognized-falls-back-to-png'),
    ],
)
async def test_google_image_generation_media_type_without_mime_type(image_bytes: bytes, expected: tuple[str, str]):
    """When `Blob.mime_type` is absent the bytes decide the media type, with PNG only as a last resort.

    `mime_type` is optional on `Blob`, and the Gemini image family is not PNG-only: `gemini-2.5-flash-image`
    returns PNG while `gemini-3-pro-image-preview` returns JPEG (the `test_google_image_generation_vcr`
    cassette records `mimeType: image/jpeg`). An unconditional `image/png` default would therefore hand the
    caller JPEG bytes labelled as PNG. Bytes the sniffer doesn't recognize still fall back to `image/png`.

    Not a VCR test because the live API always sends `mimeType`; the absent-field response can only be
    produced by a stub.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [{'inlineData': {'data': base64.b64encode(image_bytes).decode()}}],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                    }
                ]
            },
        )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        result = await model.generate('a robot')

    generated_image = result.images[0]
    assert generated_image.content.data == image_bytes
    assert (generated_image.content.media_type, generated_image.output_format) == expected


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.parametrize(
    ('uploaded_file', 'error_message'),
    [
        (
            UploadedFile(file_id='file-google', provider_name='google', media_type='image/png'),
            'Google Files API URI.*starting with `https://`',
        ),
        (
            UploadedFile(file_id='https://example.com/file.png', provider_name='openai', media_type='image/png'),
            r"provider_name='openai'.*Expected `provider_name` to be one of \['google', 'google-gla'\]",
        ),
    ],
)
async def test_google_image_generation_rejects_invalid_uploaded_file(uploaded_file: UploadedFile, error_message: str):
    provider = GoogleProvider(api_key='test-api-key')
    model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

    with pytest.raises(UserError, match=error_message):
        await model.generate('edit this image', images=[uploaded_file])


_GEMINI_API_NAME_FAMILY_CASES: list[
    tuple[Callable[[google_types.HttpOptions], BaseGoogleProvider], UploadedFileProviderName, str]
] = [
    (
        lambda http_options: GoogleProvider(
            client=GoogleClient(vertexai=False, api_key='test-api-key', http_options=http_options)
        ),
        'google-gla',
        'google',
    ),
    (
        lambda http_options: GoogleCloudProvider(
            client=GoogleClient(vertexai=False, api_key='test-api-key', http_options=http_options)
        ),
        'google',
        'google-cloud',
    ),
]
"""Constructions whose provider name differs from the one the Gemini Files API stamps on a file.

Built lazily so the module still imports without `google-genai`, and annotated so the builders keep
their parameter type — `pytest.param` erases it.
"""


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.parametrize(
    ('build_provider', 'file_provider_name', 'expected_system'),
    _GEMINI_API_NAME_FAMILY_CASES,
    ids=['pre-v2-name-on-google-provider', 'gemini-api-client-in-google-cloud-provider'],
)
async def test_google_image_generation_accepts_the_gemini_api_provider_name_family(
    build_provider: Callable[[google_types.HttpOptions], BaseGoogleProvider],
    file_provider_name: UploadedFileProviderName,
    expected_system: str,
):
    """Every Gemini Developer API provider name is accepted, not just `system`.

    Matching on `system` alone rejects two files this transport can serve: `'google-gla'`, the pre-v2
    name still carried by persisted message history, and `'google'` — the name a file uploaded through
    the Gemini Files API carries — on a `GoogleCloudProvider` holding a Gemini API client, whose `name`
    stays `'google-cloud'` while the bytes go to the only transport with a Files API. Wider than
    `GoogleModel._matching_provider_names`, which accepts the family only when `system` is in it.

    Not a VCR test because a Files API upload expires, so the acceptance path cannot be recorded stably.
    """
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [{'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'}}],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                    }
                ]
            },
        )

    uploaded_file = UploadedFile(
        file_id='https://generativelanguage.googleapis.com/v1beta/files/abc123',
        provider_name=file_provider_name,
        media_type='image/png',
    )

    async with _mock_google_provider(handle_request, build_provider=build_provider) as provider:
        model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=provider)
        assert model.system == expected_system

        result = await model.generate('edit this image', images=[uploaded_file])

    assert result.images[0].content == BinaryImage(data=b'hello', media_type='image/png')
    # The `fileData` wire shape is pinned by `test_google_image_generation_wire_payload_and_response_mapping`;
    # here the file id reaching the wire is what proves the name was accepted rather than rejected.
    assert uploaded_file.file_id in requests[0].content.decode()


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.parametrize(
    ('provider_factory', 'file_provider_name'),
    [
        pytest.param(
            lambda: GoogleCloudProvider(api_key='test-api-key'),
            'google-cloud',
            id='google-cloud-provider',
        ),
        pytest.param(
            lambda: GoogleCloudProvider(api_key='test-api-key'),
            'google',
            id='gemini-files-api-file-on-vertex',
        ),
        pytest.param(
            lambda: GoogleProvider(client=GoogleClient(vertexai=True, project='test-project', location='us-central1')),
            'google',
            id='vertex-client-in-google-provider',
        ),
    ],
)
async def test_google_cloud_image_generation_rejects_files_api_uploaded_file(
    provider_factory: Callable[[], BaseGoogleProvider], file_provider_name: UploadedFileProviderName
):
    """The Files API is unavailable on Vertex AI, so a Files API `UploadedFile` is rejected instead of forwarded.

    The rejection is keyed on the client's transport rather than on `system`: `GoogleProvider` stores a
    pre-built Vertex client as-is and keeps `name` `'google'`, so a name-keyed check would forward the
    file as a `fileData` part Vertex cannot resolve. It also runs before the `provider_name` check, so a
    file uploaded through the Gemini Files API (`provider_name='google'`) gets this error rather than
    provider-mismatch advice that only leads back to it. A Cloud Storage `gs://` id is the reference
    Vertex does resolve; `test_google_cloud_image_generation_forwards_gcs_references` pins that route.
    """
    model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=provider_factory())
    uploaded_file = UploadedFile(
        file_id='https://generativelanguage.googleapis.com/v1beta/files/abc123',
        provider_name=file_provider_name,
        media_type='image/png',
    )

    with pytest.raises(UserError, match='The Gemini Files API is not available on Google Cloud'):
        await model.generate('edit this image', images=[uploaded_file])


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_cloud_image_generation_forwards_gcs_references(monkeypatch: pytest.MonkeyPatch):
    """On Vertex a Cloud Storage `gs://` reference travels as a `fileData` part, never as inline bytes.

    Vertex has no Files API; Cloud Storage is its file store, and it reads the object server-side —
    the route `GoogleModel._resolve_file` already takes for the conversational API. Both spellings of
    the reference are pinned: an `UploadedFile` whose `file_id` is the URI, and an `ImageUrl` whose URL
    is, with the media type inferred from the object name's extension or taken from an explicit
    `media_type` when there is none. `_download_item` is monkeypatched to prove nothing is fetched — a
    `gs://` URL is not downloadable, so the old inline path could not have served it at all.
    """
    download_mock = AsyncMock(side_effect=AssertionError('a gs:// reference must not be downloaded'))
    monkeypatch.setattr(google_images, '_download_item', download_mock)
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [{'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'}}],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                    }
                ]
            },
        )

    async with _mock_google_provider(
        handle_request,
        build_provider=lambda http_options: GoogleCloudProvider(
            client=GoogleClient(vertexai=True, api_key='test-api-key', http_options=http_options)
        ),
    ) as provider:
        model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=provider)

        await model.generate(
            'composite the logo',
            images=[
                ImageUrl('gs://bucket/brand/logo.png'),
                ImageUrl('gs://bucket/brand/no-extension', media_type='image/webp'),
                UploadedFile(
                    file_id='gs://bucket/brand/product.jpg', provider_name='google-cloud', media_type='image/jpeg'
                ),
                UploadedFile(
                    file_id='gs://bucket/brand/hero.png',
                    provider_name='google-vertex',
                    media_type='image/png',
                    vendor_metadata={'media_resolution': {'level': 'MEDIA_RESOLUTION_HIGH'}},
                ),
            ],
        )

    download_mock.assert_not_awaited()
    body = json.loads(requests[0].content)
    parts = body['contents'][0]['parts'][1:]
    # The nested key spelling is google-genai's serialization, which varies by version and transport
    # (`test_google_cloud_image_generation_downloads_files_api_url` reads both for `inlineData`), so the
    # assertion reads either; the coverage is that every reference is a `fileData` part.
    assert [(part['fileData'].get('fileUri') or part['fileData'].get('file_uri')) for part in parts] == snapshot(
        [
            'gs://bucket/brand/logo.png',
            'gs://bucket/brand/no-extension',
            'gs://bucket/brand/product.jpg',
            'gs://bucket/brand/hero.png',
        ]
    )
    assert [(part['fileData'].get('mimeType') or part['fileData'].get('mime_type')) for part in parts] == snapshot(
        ['image/png', 'image/webp', 'image/jpeg', 'image/png']
    )
    assert [part.get('mediaResolution') for part in parts] == snapshot(
        [None, None, None, {'level': 'MEDIA_RESOLUTION_HIGH'}]
    )
    assert not any('inlineData' in part for part in parts)


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_cloud_image_generation_force_download_on_gcs_url_is_not_downloadable():
    """`force_download=True` takes a `gs://` URL out of the `fileData` shortcut, and then cannot fetch it.

    The Gemini-side counterpart, `test_google_image_generation_force_download_beats_files_api_shortcut`,
    pins that an explicit download wins over the shortcut. Here honouring it is fatal rather than merely
    wasteful: `download_item` speaks only http(s), so the request never reaches the model. Nothing is
    monkeypatched — the real scheme check is what the docs promise, and it runs before any network I/O.
    """
    model = GoogleImageGenerationModel(
        'gemini-3.1-flash-image',
        provider=GoogleCloudProvider(client=GoogleClient(vertexai=True, api_key='test-api-key')),
    )

    with pytest.raises(ValueError, match='URL protocol "gs" is not allowed'):
        await model.generate(
            'composite the logo',
            images=[ImageUrl('gs://bucket/brand/logo.png', force_download=True)],
        )


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_cloud_image_generation_requires_media_type_for_extensionless_gcs_url():
    """A `gs://` `ImageUrl` whose object name carries no extension needs an explicit `media_type`.

    The Files API branch has the same failure mode; both get the guidance instead of the bare
    `ValueError` `ImageUrl.media_type` raises.
    """
    model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=GoogleCloudProvider(api_key='test-api-key'))

    with pytest.raises(UserError, match='cannot be inferred'):
        await model.generate('edit this', images=[ImageUrl('gs://bucket/brand/abc123')])


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_cloud_image_generation_rejects_foreign_uploaded_file():
    """A `gs://` file stamped with another provider's name is rejected with the Vertex name family.

    The family is the Google Cloud one on this transport (`google-cloud`, plus the pre-v2 `google-vertex`),
    not the Gemini API family the same check accepts on the other transport.
    """
    model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=GoogleCloudProvider(api_key='test-api-key'))
    uploaded_file = UploadedFile(file_id='gs://bucket/brand/logo.png', provider_name='openai', media_type='image/png')

    with pytest.raises(UserError, match=r"Expected `provider_name` to be one of \['google-cloud', 'google-vertex'\]"):
        await model.generate('edit this', images=[uploaded_file])


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_gcs_url_is_not_forwarded_on_the_gemini_api(monkeypatch: pytest.MonkeyPatch):
    """The `gs://` shortcut is keyed on the transport: the Gemini Developer API cannot resolve Cloud Storage.

    So the URL takes the download path there, where `_download_item` rejects the scheme, rather than
    being forwarded as a `fileData` part the API would fail on server-side.
    """
    download_mock = AsyncMock(side_effect=ValueError('Unsupported URL scheme: gs'))
    monkeypatch.setattr(google_images, '_download_item', download_mock)
    model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=GoogleProvider(api_key='test-api-key'))
    image_url = ImageUrl('gs://bucket/brand/logo.png')

    with pytest.raises(ValueError, match='Unsupported URL scheme'):
        await model.generate('edit this', images=[image_url])

    download_mock.assert_awaited_once_with(image_url, data_format='bytes')


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_no_image_finish_reason():
    """A benign `NO_IMAGE` no-output raises `UnexpectedModelBehavior` naming the finish reason, not a filter error.

    Gemini can return HTTP 200 with `finishReason=NO_IMAGE` and only text (the "returns text instead of an
    image" soft-failure) when it declines to draw — this is not a safety block. The user must be able to tell
    it apart from a content-moderation block without parsing the raw body, so the finish reason is named in the
    message, and it must NOT surface as `ContentFilterError`.

    - `FinishReason.NO_IMAGE` ("model was expected to generate an image, but none was generated"):
      python-genai `google/genai/types.py` `FinishReason`.
    - ai.google.dev image-generation guide (NO_IMAGE soft failure): https://ai.google.dev/gemini-api/docs/image-generation

    Not a VCR test because a `NO_IMAGE` refusal cannot be provoked on demand, so the response is fixed
    from the finish reason the SDK documents.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {'parts': [{'text': 'Here is a description instead.'}], 'role': 'model'},
                        'finishReason': 'NO_IMAGE',
                    }
                ]
            },
        )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        with pytest.raises(
            UnexpectedModelBehavior, match=r'did not contain any images \(finish_reason: NO_IMAGE\)'
        ) as exc_info:
            await model.generate('tiny robot')

    assert not isinstance(exc_info.value, ContentFilterError)
    assert exc_info.value.body is not None
    assert "'finish_reason': 'NO_IMAGE'" in exc_info.value.body


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_image_safety_finish_reason():
    """An `IMAGE_SAFETY` finish reason raises a typed `ContentFilterError` naming the reason.

    A candidate returned with `finishReason=IMAGE_SAFETY` and no image part is a content-policy refusal, so we
    raise `ContentFilterError` (the images content-moderation error, consistent with the xAI adapter) rather
    than a generic `UnexpectedModelBehavior`, and name the reason in the message.

    - `FinishReason.IMAGE_SAFETY`: python-genai `google/genai/types.py` `FinishReason`.

    Not a VCR test because a moderation block cannot be provoked on demand, so the response is fixed
    from the finish reason the SDK documents.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {'parts': [{'text': 'I cannot create that image.'}], 'role': 'model'},
                        'finishReason': 'IMAGE_SAFETY',
                    }
                ]
            },
        )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        with pytest.raises(ContentFilterError, match=r'content moderation \(reason: IMAGE_SAFETY\)') as exc_info:
            await model.generate('tiny robot')

    assert exc_info.value.body is not None
    assert "'finish_reason': 'IMAGE_SAFETY'" in exc_info.value.body


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.filterwarnings('ignore:MODEL_ARMOR is not a valid FinishReason')
async def test_google_image_generation_model_armor_finish_reason():
    """A `MODEL_ARMOR` finish reason raises `ContentFilterError`, as it does on `GoogleModel`.

    Model Armor is Google Cloud's own screening layer. `google-genai`'s static `FinishReason` enum has
    no member for it and grows one at parse time (with the warning this test ignores), so both adapters
    key the reason by string; `models/google.py::_FINISH_REASON_MAP` maps it to `content_filter`, and
    the image adapter on the same transport must agree rather than raise `UnexpectedModelBehavior`.

    Not a VCR test because provoking a block needs a configured Model Armor template; the live shape is
    recorded in `tests/models/cassettes/test_google/test_google_model_armor_response_template_real_block.yaml`.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={'candidates': [{'content': {'parts': [], 'role': 'model'}, 'finishReason': 'MODEL_ARMOR'}]},
        )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=provider)

        with pytest.raises(ContentFilterError, match=r'content moderation \(reason: MODEL_ARMOR\)') as exc_info:
            await model.generate('tiny robot')

    assert exc_info.value.body is not None
    assert "'finish_reason': 'MODEL_ARMOR'" in exc_info.value.body


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_prompt_blocked():
    """A prompt-level block (empty candidates + `promptFeedback.blockReason`) raises `ContentFilterError`.

    When Gemini blocks the prompt itself it returns no candidates and a `promptFeedback.blockReason`
    (e.g. `PROHIBITED_CONTENT`). This is a content-moderation outcome, so it raises `ContentFilterError`
    naming the block reason, with the block details preserved in the body.

    - `BlockedReason.PROHIBITED_CONTENT`: python-genai `google/genai/types.py` `BlockedReason`.

    Not a VCR test because a prompt-level moderation block cannot be provoked on demand, so the
    response is fixed from the block reason the SDK documents.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                'promptFeedback': {
                    'blockReason': 'PROHIBITED_CONTENT',
                    'blockReasonMessage': 'blocked by safety policy',
                },
            },
        )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        with pytest.raises(ContentFilterError, match=r'content moderation \(reason: PROHIBITED_CONTENT\)') as exc_info:
            await model.generate('tiny robot')

    assert exc_info.value.body is not None
    assert "'block_reason': 'PROHIBITED_CONTENT'" in exc_info.value.body
    assert "'block_reason_message': 'blocked by safety policy'" in exc_info.value.body


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_degenerate_candidates():
    """Degenerate candidates (empty `parts`, or no candidates at all) raise a clean typed error, never `IndexError`.

    A candidate whose `content.parts` is empty, and a response with no candidates, both yield no image. The
    adapter must not index into empty sequences; it raises `UnexpectedModelBehavior` (not `ContentFilterError`,
    since neither carries a moderation signal), naming the finish reason when one is present.

    - Empty `parts` / 200-OK-no-image guard: python-genai response shape `candidates[].content.parts`.

    Not a VCR test because a degenerate response cannot be provoked on demand, so both shapes are
    fixed from the candidate structure the SDK documents.
    """
    degenerate_responses: list[dict[str, object]] = [
        {'candidates': [{'content': {'parts': [], 'role': 'model'}, 'finishReason': 'STOP'}]},
        {'candidates': []},
    ]
    responses = iter(degenerate_responses)

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=next(responses))

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        with pytest.raises(
            UnexpectedModelBehavior, match=r'did not contain any images \(finish_reason: STOP\)'
        ) as empty_parts:
            await model.generate('empty parts')
        with pytest.raises(UnexpectedModelBehavior, match=r'did not contain any images$') as no_candidates:
            await model.generate('no candidates')

    assert not isinstance(empty_parts.value, ContentFilterError)
    assert no_candidates.value.body is None


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_supported_settings_emit_no_warning():
    """A fully-supported Google settings combination emits no warning.

    Over-warning erodes the signal of the warning channel; warnings are reserved for settings a request
    genuinely ignores or overrides. A `google_image_config` aspect ratio, `extra_headers`, and `extra_body`
    are all honored by the adapter, so the call must be silent — the suite's `filterwarnings = ["error"]`
    is what fails this test if it is not.

    - `warn_image_generation_settings` channel: `pydantic_ai/images/_validation.py`.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [{'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'}}],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                    }
                ]
            },
        )

    settings = GoogleImageGenerationSettings(
        extra_headers={'x-team': 'growth'},
        extra_body={'labels': {'team': 'growth'}},
        google_image_config={'aspect_ratio': '16:9'},
    )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-3-pro-image', provider=provider)

        await model.generate('a robot', settings=settings)


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_maps_complete_provider_metadata():
    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'parts': [{'inlineData': {'data': 'aGVsbG8=', 'mimeType': 'image/png'}}],
                            'role': 'model',
                        },
                        'finishReason': 'STOP',
                        'safetyRatings': [{'category': 'HARM_CATEGORY_HATE_SPEECH', 'probability': 'NEGLIGIBLE'}],
                    }
                ],
                'createTime': '2025-01-01T00:00:00Z',
                'promptFeedback': {
                    'blockReason': 'OTHER',
                    'blockReasonMessage': 'provider detail',
                    'safetyRatings': [{'category': 'HARM_CATEGORY_HARASSMENT', 'probability': 'LOW'}],
                },
                'usageMetadata': {'trafficType': 'ON_DEMAND'},
            },
        )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        result = await model.generate('tiny robot')

    # Snapshotted whole so a key the adapter starts or stops emitting shows up here.
    assert result.provider_details == snapshot(
        {
            'finish_reason': 'STOP',
            'block_reason': 'OTHER',
            'block_reason_message': 'provider detail',
            'safety_ratings': [
                {
                    'blocked': None,
                    'category': 'HARM_CATEGORY_HARASSMENT',
                    'overwrittenThreshold': None,
                    'probability': 'LOW',
                    'probabilityScore': None,
                    'severity': None,
                    'severityScore': None,
                }
            ],
            'traffic_type': 'ON_DEMAND',
        }
    )

    response_with_timestamp = google_types.GenerateContentResponse.model_validate(
        {'createTime': '2025-01-01T00:00:00Z'}
    )
    timestamp_details = google_images._response_provider_details(  # pyright: ignore[reportPrivateUsage]
        response_with_timestamp
    )
    assert timestamp_details['timestamp'] == IsDatetime()

    response_without_block_message = google_types.GenerateContentResponse.model_validate(
        {'promptFeedback': {'blockReason': 'OTHER'}}
    )
    block_details = google_images._response_provider_details(  # pyright: ignore[reportPrivateUsage]
        response_without_block_message
    )
    assert block_details == {'block_reason': 'OTHER'}


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_maps_non_http_api_error():
    """A Google `APIError` whose code is below 400 surfaces as `ModelAPIError`, not `ModelHTTPError`.

    Not a VCR test because a sub-400 `APIError` cannot be provoked on demand, so the error is fixed
    from the shape the SDK documents.
    """
    client = AsyncMock()
    client.aio.models.generate_content.side_effect = google_errors.APIError(302, {'error': 'redirect'})
    provider = GoogleProvider(client=cast(GoogleClient, client))
    model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

    with pytest.raises(ModelAPIError, match='redirect'):
        await model.generate('tiny robot')


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.parametrize(
    ('status_code', 'headers', 'error', 'expected_error', 'expected_retry_after'),
    [
        pytest.param(
            400,
            {'retry-after': '12'},
            {'code': 400, 'message': 'invalid image request', 'status': 'INVALID_ARGUMENT'},
            ModelRequestRejectedError,
            12,
            id='retry-after-header',
        ),
        pytest.param(
            429,
            None,
            {
                'code': 429,
                'message': 'Resource has been exhausted',
                'status': 'RESOURCE_EXHAUSTED',
                'details': [{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '14s'}],
            },
            ModelRateLimitError,
            14.0,
            id='retry-info-body',
        ),
        pytest.param(
            429,
            None,
            {
                'code': 429,
                'message': 'You exceeded your current quota, please check your plan and billing details.',
                'status': 'RESOURCE_EXHAUSTED',
                'details': [
                    {
                        '@type': 'type.googleapis.com/google.rpc.QuotaFailure',
                        'violations': [{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}],
                    },
                    {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '14s'},
                ],
            },
            ModelQuotaExceededError,
            14.0,
            id='daily-quota',
        ),
        pytest.param(
            503,
            None,
            {'code': 503, 'message': 'The model is overloaded. Please try again later.', 'status': 'UNAVAILABLE'},
            ModelOverloadedError,
            None,
            id='overloaded',
        ),
        pytest.param(
            400,
            None,
            {
                'code': 400,
                'message': 'API key not valid. Please pass a valid API key.',
                'status': 'INVALID_ARGUMENT',
                'details': [{'@type': 'type.googleapis.com/google.rpc.ErrorInfo', 'reason': 'API_KEY_INVALID'}],
            },
            ModelAuthenticationError,
            None,
            id='api-key-invalid',
        ),
        pytest.param(
            404,
            None,
            {'code': 404, 'message': 'models/gemini-2.5-flash-image is not found.', 'status': 'NOT_FOUND'},
            ModelNotFoundError,
            None,
            id='not-found',
        ),
        pytest.param(
            504,
            None,
            {
                'code': 504,
                'message': 'Deadline expired before operation could complete.',
                'status': 'DEADLINE_EXCEEDED',
            },
            ModelServerError,
            None,
            id='status-without-category',
        ),
        pytest.param(
            502,
            None,
            {'code': 502, 'message': 'Bad Gateway'},
            ModelServerError,
            None,
            id='no-status',
        ),
    ],
)
@pytest.mark.parametrize('gave_up', [False, True])
async def test_google_image_generation_status_error(
    status_code: int,
    headers: dict[str, str] | None,
    error: dict[str, object],
    expected_error: type[
        ModelRateLimitError
        | ModelQuotaExceededError
        | ModelUnavailableError
        | ModelServerError
        | ModelRequestRejectedError
    ],
    expected_retry_after: float | None,
    gave_up: bool,
):
    """A Gemini error status surfaces as its `ModelHTTPError` category, with Gemini's status and the reported wait.

    So does one a retrying transport gave up on, which `google.genai` never sees.

    Not a VCR test because an error status is easy to provoke but its wait is not: a `retry-after` header and a
    structured error body both depend on Google's live quota state, and a recording would pin whatever that happened to
    be. The responses here are fixed from Google's documented error format instead.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status_code, headers=headers, json={'error': error}, request=request)

    async with _mock_google_provider(gave_up_on(handle_request) if gave_up else handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        with pytest.raises(ModelHTTPError) as exc_info:
            await model.generate('tiny robot')

    assert type(exc_info.value) is type(
        ModelHTTPError.for_category(expected_error, status_code=status_code, model_name='gemini-2.5-flash-image')
    )
    assert exc_info.value.status_code == status_code
    assert exc_info.value.provider_error_code == error.get('status')
    assert exc_info.value.body == {'error': error}
    assert exc_info.value.retry_after == expected_retry_after
    assert isinstance(exc_info.value.__cause__, httpx2.HTTPStatusError) is gave_up


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.parametrize(
    ('transport_error', 'expected', 'phase'),
    [
        pytest.param(httpx2.ConnectError, ModelConnectionError, 'connect', id='connect'),
        pytest.param(httpx2.ReadTimeout, ModelTimeoutError, 'read', id='timeout'),
    ],
)
async def test_google_image_generation_transport_error(
    transport_error: type[httpx2.TransportError], expected: type[ModelConnectionError], phase: str
):
    """`google.genai` doesn't wrap connection errors and timeouts, so they surface as their pydantic-ai categories.

    Not a VCR test: the transport raises before any response exists, so there is no response to record.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        raise transport_error('failed', request=request)

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

        with pytest.raises(ModelConnectionError) as exc_info:
            await model.generate('tiny robot')

    assert type(exc_info.value) is expected
    assert exc_info.value.phase == phase
    assert isinstance(exc_info.value.__cause__, transport_error)


def _google_refresh_from_transport() -> GoogleAuthRefreshError:
    """A `RefreshError` wrapping a transport failure as its cause, as Compute Engine credentials raise it."""
    try:
        raise GoogleAuthTransportError('metadata server unreachable')
    except GoogleAuthTransportError as transport_error:
        try:
            raise GoogleAuthRefreshError(transport_error) from transport_error
        except GoogleAuthRefreshError as refresh_error:
            return refresh_error


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.parametrize(
    ('make_error', 'expected'),
    [
        pytest.param(
            lambda: GoogleAuthTransportError('token endpoint unreachable'), ModelConnectionError, id='transport'
        ),
        pytest.param(
            lambda: GoogleAuthRefreshError('token endpoint unreachable', retryable=True),
            ModelConnectionError,
            id='refresh-retryable',
        ),
        pytest.param(_google_refresh_from_transport, ModelConnectionError, id='refresh-from-transport'),
        pytest.param(lambda: GoogleAuthRefreshError('missing token file'), ModelAuthenticationError, id='refresh'),
        pytest.param(
            lambda: GoogleAuthReauthFailError('run `gcloud auth application-default login`'),
            ModelAuthenticationError,
            id='reauth',
        ),
    ],
)
async def test_google_image_generation_credential_refresh_error_is_wrapped(
    make_error: Callable[[], GoogleAuthTransportError | GoogleAuthRefreshError],
    expected: type[ModelConnectionError | ModelAuthenticationError],
):
    """A failed credential refresh raises a `ModelAPIError`, not google-auth's own error (#17379).

    A transport failure or a retryable `RefreshError` is a `ModelConnectionError`; a permanent
    `RefreshError` is a `ModelAuthenticationError`. The error is built in the test, not at collection,
    so the module collects without `google-auth`. `google.genai` refreshes credentials before sending,
    so no request is made and there is nothing to record.
    """
    refresh_error = make_error()

    class FailingCredentials(GoogleCredentials):
        def refresh(self, request: object) -> None:
            raise refresh_error

    credentials = FailingCredentials(
        token=None,
        refresh_token='refresh-token',
        token_uri='http://127.0.0.1:9/token',
        client_id='client-id',
        client_secret='client-secret',
    )
    provider = GoogleCloudProvider(credentials=credentials, project='test-project', location='us-central1')
    model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

    with pytest.raises(ModelAPIError) as exc_info:
        await model.generate('tiny robot')

    assert type(exc_info.value) is expected
    assert exc_info.value.message == f'Failed to retrieve Google credentials (`{type(refresh_error).__name__}`)'
    assert exc_info.value.__cause__ is refresh_error


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.vcr
async def test_google_image_generation_vcr(request_capture: RequestCapture):
    """Live generation with `dimensions=(1024, 1024)`, with the resolved geometry pinned on the wire.

    `dimensions` is a common setting that only `_google_geometry` knows how to turn into Gemini's
    `imageConfig`, so the outbound body is snapshotted from a request hook: the response echoes nothing
    about the requested geometry, and a cassette assertion would keep passing if the config stopped
    being sent at all.
    """
    provider = GoogleProvider(
        api_key=os.getenv('GOOGLE_API_KEY', os.getenv('GEMINI_API_KEY', 'mock-api-key')),
        http_client=request_capture.http_client(timeout=120),
    )
    model = GoogleImageGenerationModel('gemini-3.1-flash-lite-image', provider=provider)

    result = await model.generate(
        'A cat with a cowboy hat, dancing in Rome.',
        settings=GoogleImageGenerationSettings(dimensions=(1024, 1024)),
    )

    assert request_capture.bodies() == snapshot(
        [
            {
                'contents': [{'parts': [{'text': 'A cat with a cowboy hat, dancing in Rome.'}], 'role': 'user'}],
                'generationConfig': {
                    'responseModalities': ['IMAGE'],
                    'imageConfig': {'aspectRatio': '1:1', 'imageSize': '1K'},
                },
            }
        ]
    )

    assert len(result.images) == 1
    generated_image = result.images[0]
    # Gemini returned JPEG for a prompt that never asked for one, so these pin the real format
    # rather than a requested one. A loose `startswith('image/')` would pass even if media-type
    # resolution returned the wrong answer.
    assert generated_image.content.data[:4] == b'\xff\xd8\xff\xe0'
    assert generated_image.content.media_type == 'image/jpeg'
    assert generated_image.output_format == 'jpeg'
    # Gemini image responses carry a ~1.5 MB `thoughtSignature`; asserting it here is what makes
    # that payload load-bearing rather than dead weight in the recording.
    assert generated_image.provider_details == {'has_thought_signature': True}
    assert result.model_name == 'gemini-3.1-flash-lite-image'
    assert result.provider_name == 'google'
    assert result.provider_url == 'https://generativelanguage.googleapis.com/'
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.provider_details == {'finish_reason': 'STOP'}
    assert result.provider_response_id


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.vcr
async def test_google_image_edit_binary_image_vcr(image_content: BinaryImage, request_capture: RequestCapture):
    """Live edit with a provider-native `google_image_config`, pinned on the wire.

    Only `generationConfig` is snapshotted: `contents` carries the reference image as a ~130 KB base64
    blob, which would drown the assertion it belongs to. The hook is what makes the pin meaningful — it
    captures the request the client sent, so dropping `imageConfig` fails here instead of replaying green.
    """
    provider = GoogleProvider(
        api_key=os.getenv('GOOGLE_API_KEY', os.getenv('GEMINI_API_KEY', 'mock-api-key')),
        http_client=request_capture.http_client(timeout=120),
    )
    model = GoogleImageGenerationModel('gemini-3.1-flash-lite-image', provider=provider)

    result = await model.generate(
        'Transform the subject into a dog with a cowboy hat, dancing in Rome.',
        images=[image_content],
        settings=GoogleImageGenerationSettings(google_image_config={'aspect_ratio': '1:1'}),
    )

    assert [body['generationConfig'] for body in request_capture.bodies()] == snapshot(
        [{'responseModalities': ['IMAGE'], 'imageConfig': {'aspectRatio': '1:1'}}]
    )

    assert len(result.images) == 1
    edited_image = result.images[0]
    assert edited_image.content.data[:4] == b'\xff\xd8\xff\xe0'
    assert edited_image.content.media_type == 'image/jpeg'
    assert edited_image.output_format == 'jpeg'
    assert edited_image.provider_details == {'has_thought_signature': True}
    assert result.model_name == 'gemini-3.1-flash-lite-image'
    assert result.provider_name == 'google'
    assert result.provider_url == 'https://generativelanguage.googleapis.com/'
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.provider_details == {'finish_reason': 'STOP'}
    assert result.provider_response_id


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_multi_image_response():
    """A response with two `inlineData` parts surfaces as two `GeneratedImage`s, in part order.

    Live multi-image output is not reliably elicitable through the image-only `responseModalities`
    the adapter requests, so the multi-part loop is pinned with a scripted response; the single-image
    wire behavior is covered by the VCR recordings.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {
                        'content': {
                            'role': 'model',
                            'parts': [
                                {
                                    'inlineData': {
                                        'mimeType': 'image/png',
                                        'data': base64.b64encode(b'red circle bytes').decode(),
                                    }
                                },
                                {
                                    'inlineData': {
                                        'mimeType': 'image/png',
                                        'data': base64.b64encode(b'blue square bytes').decode(),
                                    }
                                },
                            ],
                        },
                        'finishReason': 'STOP',
                    }
                ],
                'modelVersion': 'gemini-3-pro-image',
                'responseId': 'multi-image-response',
                'usageMetadata': {'promptTokenCount': 12, 'candidatesTokenCount': 2240, 'totalTokenCount': 2252},
            },
        )

    async with _mock_google_provider(handle_request) as provider:
        model = GoogleImageGenerationModel('gemini-3-pro-image', provider=provider)

        result = await model.generate('A two-page picture book: a red circle page and a blue square page.')

    assert [image.content.data for image in result.images] == [b'red circle bytes', b'blue square bytes']
    assert [image.content.media_type for image in result.images] == ['image/png', 'image/png']
    assert [image.output_format for image in result.images] == ['png', 'png']
    assert result.model_name == 'gemini-3-pro-image'
    assert result.provider_details == {'finish_reason': 'STOP'}
    assert result.usage.output_tokens == 2240
    assert result.provider_response_id == 'multi-image-response'
    assert result.provider_url == 'https://example.com'


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """The `(width, height)` a JPEG's start-of-frame segment declares.

    The segment carries `length`, `precision`, `height`, `width` after its marker.
    """
    frame = re.search(rb'\xff[\xc0\xc2]', data)
    assert frame is not None
    height = int.from_bytes(data[frame.end() + 3 : frame.end() + 5], 'big')
    width = int.from_bytes(data[frame.end() + 5 : frame.end() + 7], 'big')
    return width, height


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.vcr
async def test_google_flash_lite_extended_aspect_ratio_vcr(request_capture: RequestCapture):
    """Live proof that `1:8` on Flash Lite returns `352x2928`, the shape `_google_geometry` records.

    Google publishes `384x3072` for this row and does not list `1:8` for Flash Lite at all, so the
    table contradicts the documentation on purpose. The unit test over that table can only assert it
    against itself; this recording is what makes the contradiction evidence instead of a typo.
    """
    provider = GoogleProvider(
        api_key=os.getenv('GOOGLE_API_KEY', os.getenv('GEMINI_API_KEY', 'mock-api-key')),
        http_client=request_capture.http_client(timeout=120),
    )
    generator = ImageGenerator(GoogleImageGenerationModel('gemini-3.1-flash-lite-image', provider=provider))

    result = await generator.generate(
        'A single ripe kiwi fruit on a plain white background, product photo.',
        settings={'aspect_ratio': '1:8'},
    )

    assert [body['generationConfig'] for body in request_capture.bodies()] == snapshot(
        [{'responseModalities': ['IMAGE'], 'imageConfig': {'aspectRatio': '1:8', 'imageSize': '1K'}}]
    )

    generated_image = result.images[0].content
    assert generated_image.media_type == 'image/jpeg'
    assert _jpeg_dimensions(generated_image.data) == (352, 2928)


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.vcr
async def test_google_flash_21_9_512_dimensions_vcr(request_capture: RequestCapture):
    """Live proof that `21:9` at the `512` tier returns `784x336`, the shape `_google_geometry` records.

    `21:9` is the one Gemini 3.1 row whose `512` tier is neither half its `1K` shape nor the size
    Google publishes, so it is the row the table can least afford to assert only against itself. The
    request carries the portable `dimensions`, which also pins the mapping back onto `aspectRatio`
    and `imageSize`.
    """
    provider = GoogleProvider(
        api_key=os.getenv('GOOGLE_API_KEY', os.getenv('GEMINI_API_KEY', 'mock-api-key')),
        http_client=request_capture.http_client(timeout=120),
    )
    generator = ImageGenerator(GoogleImageGenerationModel('gemini-3.1-flash-image', provider=provider))

    result = await generator.generate(
        'A single ripe kiwi fruit on a plain white background, product photo.',
        settings={'dimensions': (784, 336)},
    )

    assert [body['generationConfig'] for body in request_capture.bodies()] == snapshot(
        [{'responseModalities': ['IMAGE'], 'imageConfig': {'aspectRatio': '21:9', 'imageSize': '512'}}]
    )

    generated_image = result.images[0].content
    assert generated_image.media_type == 'image/jpeg'
    assert _jpeg_dimensions(generated_image.data) == (784, 336)


@pytest.mark.parametrize(
    ('aspect_ratio', 'nano_banana_21', 'nano_banana_3'),
    [
        # 1K, 2K and 4K for Nano Banana 2.1; 1K, 2K, 4K and 8K for Nano Banana 3.
        ('1:1', '1024x1024 2048x2048 4096x4096', '1024x1024 2048x2048 4096x4096 8192x8192'),
        ('2:3', '848x1264 1696x2528 3392x5056', '832x1248 1664x2496 3328x4992 6656x9984'),
        ('3:2', '1264x848 2528x1696 5056x3392', '1248x832 2496x1664 4992x3328 9984x6656'),
        ('3:4', '896x1200 1792x2400 3584x4800', '864x1152 1752x2336 3504x4672 7008x9344'),
        ('4:3', '1200x896 2400x1792 4800x3584', '1152x864 2336x1752 4672x3504 9344x7008'),
        ('4:5', '928x1152 1856x2304 3712x4608', '895x1120 1817x2272 3634x4544 7268x9088'),
        ('5:4', '1152x928 2304x1856 4608x3712', '1120x895 2272x1817 4544x3634 9088x7268'),
        ('9:16', '768x1376 1536x2752 3072x5504', '756x1344 1530x2720 3060x5440 6120x10880'),
        ('16:9', '1376x768 2752x1536 5504x3072', '1344x756 2720x1530 5440x3060 10880x6120'),
        ('21:9', '1584x672 3168x1344 6336x2688', '1493x640 3061x1312 6122x2624 12244x5248'),
        ('1:4', '512x2064 1024x4128 2048x8256', '512x2048 1024x4096 2048x8192 4096x16384'),
        ('4:1', '2064x512 4128x1024 8256x2048', '2048x512 4096x1024 8192x2048 16384x4096'),
        ('1:8', '352x2928 704x5856 1408x11712', '352x2816 704x5632 1408x11264 2816x22528'),
        ('8:1', '2928x352 5856x704 11712x1408', '2816x352 5632x704 11264x1408 22528x2816'),
    ],
)
def test_google_nano_banana_dimensions(aspect_ratio: str, nano_banana_21: str, nano_banana_3: str):
    """Every Nano Banana shape resolves back to the ratio and size tier the live API returned it for.

    Not a VCR test: a recording per model, ratio and tier would be over a hundred live image requests.
    `test_google_nano_banana_image_generation_vcr` records one shape per model.
    """
    for model_name, shapes in (('gemini-nano-banana-2.1', nano_banana_21), ('gemini-nano-banana-3', nano_banana_3)):
        for image_size, shape in zip(('1K', '2K', '4K', '8K'), shapes.split()):
            width, height = shape.split('x')
            resolved = google_geometry.resolve_google_dimensions(model_name, (int(width), int(height)))
            assert resolved == (aspect_ratio, image_size)


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.parametrize('model_name', ['gemini-nano-banana-3', 'gemini-custom-image'])
async def test_google_8k_image_size_is_sent(allow_model_requests: None, model_name: str):
    """A model with no geometry profile is left to the API. A mock transport: an 8K response is about 29 MB."""
    bodies: list[dict[str, object]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(400, json={'error': {'code': 400, 'message': 'stop here', 'status': 'INVALID_ARGUMENT'}})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = GoogleProvider(api_key='mock-api-key', http_client=http_client)
        model = GoogleImageGenerationModel(model_name, provider=provider)
        with pytest.raises(ModelHTTPError, match='stop here'):
            await ImageGenerator(model).generate(
                'A banana',
                settings=GoogleImageGenerationSettings(aspect_ratio='1:1', google_image_config={'image_size': '8K'}),
            )

    assert bodies[0]['generationConfig'] == snapshot(
        {'responseModalities': ['IMAGE'], 'imageConfig': {'aspectRatio': '1:1', 'imageSize': '8K'}}
    )


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.parametrize('model_name', ['gemini-nano-banana-2.1', 'gemini-3.1-flash-image'])
async def test_google_8k_image_size_raises_on_other_models(model_name: str, allow_model_requests: None):
    """Not a VCR test: the error is raised before any request is sent."""
    model = GoogleImageGenerationModel(model_name, provider=GoogleProvider(api_key='mock-api-key'))

    with pytest.raises(UserError, match='does not support the 8K image size'):
        await ImageGenerator(model).generate(
            'A banana', settings=GoogleImageGenerationSettings(google_image_config={'image_size': '8K'})
        )


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.vcr
@pytest.mark.parametrize(
    ('model_name', 'dimensions'),
    [('gemini-nano-banana-2.1', (1376, 768)), ('gemini-nano-banana-3', (1344, 756))],
)
async def test_google_nano_banana_image_generation_vcr(
    model_name: str, dimensions: tuple[int, int], request_capture: RequestCapture
):
    """The portable `dimensions` map onto each model's own `16:9` shape, which the model then returns."""
    provider = GoogleProvider(
        api_key=os.getenv('GOOGLE_API_KEY', os.getenv('GEMINI_API_KEY', 'mock-api-key')),
        http_client=request_capture.http_client(timeout=120),
    )
    generator = ImageGenerator(GoogleImageGenerationModel(model_name, provider=provider))

    result = await generator.generate(
        'A watercolor of an otter juggling three teapots beside a lighthouse.', settings={'dimensions': dimensions}
    )

    assert [body['generationConfig'] for body in request_capture.bodies()] == snapshot(
        [{'responseModalities': ['IMAGE'], 'imageConfig': {'aspectRatio': '16:9', 'imageSize': '1K'}}]
    )
    assert _jpeg_dimensions(result.images[0].content.data) == dimensions


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.vcr
async def test_google_25_flash_image_generation_vcr(request_capture: RequestCapture):
    """`gemini-2.5-flash-image` accepts the image-only `responseModalities` the adapter always sends.

    It is the oldest family in `KnownImageGenerationModelName` and the only one the other recordings
    do not reach; the repo's other live 2.5 image requests come from `GoogleModel` and ask for
    `[TEXT, IMAGE]`, so nothing showed the image-only request working here. It answers in PNG where
    the 3.1 models answer in JPEG, which is what makes the derived `output_format` worth asserting.
    """
    provider = GoogleProvider(
        api_key=os.getenv('GOOGLE_API_KEY', os.getenv('GEMINI_API_KEY', 'mock-api-key')),
        http_client=request_capture.http_client(timeout=120),
    )
    model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)

    result = await model.generate('A single ripe kiwi fruit on a plain white background, product photo.')

    assert [body['generationConfig'] for body in request_capture.bodies()] == snapshot(
        [{'responseModalities': ['IMAGE']}]
    )

    generated_image = result.images[0]
    assert generated_image.content.data[:8] == b'\x89PNG\r\n\x1a\n'
    assert generated_image.content.media_type == 'image/png'
    assert generated_image.output_format == 'png'
    assert result.model_name == 'gemini-2.5-flash-image'
    assert result.provider_name == 'google'
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0


@pytest.fixture
async def google_cloud_capture_provider(
    vertex_provider_auth: None, request_capture: RequestCapture
) -> GoogleCloudProvider:
    """A Vertex AI provider whose outbound requests land in `request_capture`.

    NOTE: You need to comment out the skip below to rewrite the cassettes locally. `vertex_provider_auth`
    only stubs credentials when `CI` is set, so recording needs `CI` unset and real application-default
    credentials, while playback needs `CI` set for the stub.
    """
    if not os.getenv('CI', False):  # pragma: lax no cover
        pytest.skip('Requires properly configured local google vertex config to pass')

    return GoogleCloudProvider(
        project=os.getenv('GOOGLE_PROJECT', 'pydantic-ai'),
        location=cast('GoogleCloudLocation', os.getenv('GOOGLE_LOCATION', 'global')),
        http_client=request_capture.http_client(timeout=120),
    )


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.vcr
async def test_google_cloud_image_generation_vcr(
    google_cloud_capture_provider: GoogleCloudProvider, request_capture: RequestCapture
):
    """Live Vertex AI generation, proving the `google-cloud:` route reaches a different API than `google:`.

    The Gemini API recordings can't stand in for this one: Vertex authenticates differently and serves
    `generateContent` from its own host, so only a recording made against it shows the adapter working there.
    """
    model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=google_cloud_capture_provider)

    result = await model.generate(
        'A cat with a cowboy hat, dancing in Rome.',
        settings=GoogleImageGenerationSettings(dimensions=(512, 512)),
    )

    assert request_capture.bodies() == snapshot(
        [
            {
                'contents': [{'parts': [{'text': 'A cat with a cowboy hat, dancing in Rome.'}], 'role': 'user'}],
                'generationConfig': {
                    'responseModalities': ['IMAGE'],
                    'imageConfig': {'aspectRatio': '1:1', 'imageSize': '512'},
                },
            }
        ]
    )

    assert len(result.images) == 1
    generated_image = result.images[0]
    # The media type is read off the response's `mimeType`, so the magic bytes are what keep the
    # assertion from certifying the provider's own echo.
    assert generated_image.content.data[:8] == b'\x89PNG\r\n\x1a\n'
    assert generated_image.content.media_type == snapshot('image/png')
    assert generated_image.output_format == snapshot('png')
    assert result.model_name == snapshot('gemini-3.1-flash-image')
    assert result.provider_name == 'google-cloud'
    assert result.provider_url == snapshot('https://aiplatform.googleapis.com/')
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.provider_details == snapshot(
        {'finish_reason': 'STOP', 'timestamp': IsDatetime(), 'traffic_type': 'ON_DEMAND'}
    )
    assert result.provider_response_id


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.vcr
async def test_google_cloud_image_edit_vcr(
    google_cloud_capture_provider: GoogleCloudProvider,
    request_capture: RequestCapture,
    image_content: BinaryImage,
):
    """Live Vertex AI reference edit, with the resolved geometry pinned on the wire.

    Only `generationConfig` is snapshotted: `contents` carries the reference image as a ~130 KB base64
    blob, which would drown the assertion it belongs to.
    """
    model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=google_cloud_capture_provider)

    result = await model.generate(
        'Transform the subject into a dog with a cowboy hat, dancing in Rome.',
        images=[image_content],
        settings=GoogleImageGenerationSettings(dimensions=(512, 512)),
    )

    assert [body['generationConfig'] for body in request_capture.bodies()] == snapshot(
        [{'responseModalities': ['IMAGE'], 'imageConfig': {'aspectRatio': '1:1', 'imageSize': '512'}}]
    )

    assert len(result.images) == 1
    edited_image = result.images[0]
    assert edited_image.content.data[:8] == b'\x89PNG\r\n\x1a\n'
    assert edited_image.content.media_type == snapshot('image/png')
    assert edited_image.output_format == snapshot('png')
    assert result.model_name == snapshot('gemini-3.1-flash-image')
    assert result.provider_name == 'google-cloud'
    assert result.provider_url == snapshot('https://aiplatform.googleapis.com/')
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.provider_details == snapshot(
        {'finish_reason': 'STOP', 'timestamp': IsDatetime(), 'traffic_type': 'ON_DEMAND'}
    )
    assert result.provider_response_id


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
@pytest.mark.vcr
@pytest.mark.parametrize(
    'image',
    [
        pytest.param(ImageUrl('gs://cloud-samples-data/generative-ai/image/scones.jpg'), id='image-url'),
        pytest.param(
            UploadedFile(
                file_id='gs://cloud-samples-data/generative-ai/image/scones.jpg',
                provider_name='google-cloud',
                media_type='image/jpeg',
            ),
            id='uploaded-file',
        ),
    ],
)
async def test_google_cloud_gcs_image_edit_vcr(
    google_cloud_capture_provider: GoogleCloudProvider,
    request_capture: RequestCapture,
    image: ImageUrl | UploadedFile,
):
    """Vertex reads a public GCS reference server-side for both input types."""
    model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=google_cloud_capture_provider)

    result = await model.generate(
        'Turn this photograph of scones into a watercolor painting.',
        images=[image],
        settings=GoogleImageGenerationSettings(dimensions=(512, 512)),
    )

    # Capture the current request too: VCR's default matchers do not compare bodies.
    assert request_capture.bodies() == snapshot(
        [
            {
                'contents': [
                    {
                        'parts': [
                            {'text': 'Turn this photograph of scones into a watercolor painting.'},
                            {
                                'fileData': {
                                    'file_uri': 'gs://cloud-samples-data/generative-ai/image/scones.jpg',
                                    'mime_type': 'image/jpeg',
                                }
                            },
                        ],
                        'role': 'user',
                    }
                ],
                'generationConfig': {
                    'responseModalities': ['IMAGE'],
                    'imageConfig': {'aspectRatio': '1:1', 'imageSize': '512'},
                },
            }
        ]
    )

    assert len(result.images) == 1
    edited_image = result.images[0]
    assert edited_image.content.data[:8] == b'\x89PNG\r\n\x1a\n'
    assert edited_image.content.media_type == 'image/png'
    assert edited_image.output_format == 'png'
    assert result.model_name == 'gemini-3.1-flash-image'
    assert result.provider_name == 'google-cloud'
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0


def _xai_image_responses(*data: bytes, respect_moderation: bool = True) -> list[XaiImageResponse]:
    proto = xai_image_pb2.ImageResponse(
        images=[
            xai_image_pb2.GeneratedImage(
                base64=f'data:image/jpeg;base64,{base64.b64encode(image_data).decode()}',
                respect_moderation=respect_moderation,
            )
            for image_data in data
        ],
        model='grok-imagine-image',
        usage=xai_usage_pb2.SamplingUsage(
            prompt_tokens=7,
            completion_tokens=11,
            total_tokens=18,
            reasoning_tokens=3,
            cached_prompt_text_tokens=2,
            prompt_text_tokens=4,
            prompt_image_tokens=3,
            cost_in_usd_ticks=200_000_000,
        ),
    )
    return [XaiImageResponse(proto, index) for index in range(len(data))]


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_infer_xai_image_generation_model():
    model = infer_image_generation_model(
        'xai:grok-imagine-image',
        provider_factory=lambda _: XaiProvider(xai_client=XaiAsyncClient(api_key='test-api-key')),
    )

    assert isinstance(model, XaiImageGenerationModel)
    assert model.model_name == 'grok-imagine-image'
    assert model.system == 'xai'
    assert model.base_url == 'https://api.x.ai/v1'


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
def test_xai_image_generation_model_infers_string_provider(monkeypatch: pytest.MonkeyPatch):
    provider = XaiProvider(xai_client=XaiAsyncClient(api_key='test-api-key'))
    infer_provider = MagicMock(return_value=provider)
    monkeypatch.setattr(xai_images, 'infer_provider', infer_provider)

    model = XaiImageGenerationModel('grok-imagine-image')

    assert model.system == 'xai'
    infer_provider.assert_called_once_with('xai')


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_sdk_call_and_response_mapping():
    mock_client = AsyncMock()
    responses = _xai_image_responses(b'first-image', b'second-image')
    mock_client.image.sample_batch.return_value = responses
    provider = XaiProvider(xai_client=cast(XaiAsyncClient, mock_client))
    model = XaiImageGenerationModel('grok-imagine-image', provider=provider)
    settings = XaiImageGenerationSettings(xai_n=2, xai_user='user-123', aspect_ratio='1:1', xai_resolution='1k')

    result = await model.generate(
        'replace the subject',
        images=[
            UploadedFile(file_id='file-123', provider_name='xai', media_type='image/jpeg'),
            BinaryImage(data=b'binary-image', media_type='image/png'),
            ImageUrl('https://example.com/reference.webp'),
        ],
        settings=settings,
    )

    mock_client.image.sample_batch.assert_awaited_once_with(
        'replace the subject',
        'grok-imagine-image',
        2,
        image_url=None,
        image_file_id=None,
        image_urls=['data:image/png;base64,YmluYXJ5LWltYWdl', 'https://example.com/reference.webp'],
        image_file_ids=['file-123'],
        user='user-123',
        image_format='base64',
        aspect_ratio='1:1',
        resolution='1k',
    )
    assert result == snapshot(
        ImageGenerationResult(
            images=[
                GeneratedImage(
                    content=BinaryImage(data=b'first-image', media_type='image/jpeg'),
                    output_format='jpeg',
                    provider_details={'respect_moderation': True},
                ),
                GeneratedImage(
                    content=BinaryImage(data=b'second-image', media_type='image/jpeg'),
                    output_format='jpeg',
                    provider_details={'respect_moderation': True},
                ),
            ],
            prompt='replace the subject',
            model_name='grok-imagine-image',
            provider_name='xai',
            timestamp=IsDatetime(),
            usage=RequestUsage(
                input_tokens=7,
                output_tokens=11,
                cache_read_tokens=2,
                details={
                    'reasoning_tokens': 3,
                    'input_text_tokens': 4,
                    'input_image_tokens': 3,
                },
            ),
            provider_details={'cost_in_usd_ticks': 200000000, 'cost_usd': 0.02},
            provider_url='https://api.x.ai/v1',
        )
    )

    mock_client.image.sample.return_value = responses[0]
    conflicting_settings = XaiImageGenerationSettings(
        aspect_ratio='16:9',
        xai_aspect_ratio='1:1',
        xai_resolution='1k',
    )
    with pytest.warns(
        UserWarning,
        match=r'used provider-specific settings instead of: `aspect_ratio`',
    ):
        await model.generate('conflicting settings', settings=conflicting_settings)

    mock_client.image.sample.assert_awaited_once_with(
        'conflicting settings',
        'grok-imagine-image',
        image_url=None,
        image_file_id=None,
        image_urls=None,
        image_file_ids=None,
        user=None,
        image_format='base64',
        aspect_ratio='1:1',
        resolution='1k',
    )

    # `4:5` has no member in the SDK's `ImageAspectRatio` enum, but the provider-specific value is what
    # travels, so the common one is a conflict to warn about rather than a request that cannot be built.
    # The resolution tier still pins to `1k` because a common ratio was asked for.
    mock_client.image.sample.reset_mock()
    with pytest.warns(
        UserWarning,
        match=r'used provider-specific settings instead of: `aspect_ratio`',
    ):
        await model.generate(
            'overridden inexpressible ratio',
            settings=XaiImageGenerationSettings(aspect_ratio='4:5', xai_aspect_ratio='1:1'),
        )

    mock_client.image.sample.assert_awaited_once_with(
        'overridden inexpressible ratio',
        'grok-imagine-image',
        image_url=None,
        image_file_id=None,
        image_urls=None,
        image_file_ids=None,
        user=None,
        image_format='base64',
        aspect_ratio='1:1',
        resolution='1k',
    )

    # Without an override there is nothing to carry `4:5`, so the request cannot be built at all.
    with pytest.raises(
        UserError,
        match=(
            r"The `xai_sdk` `ImageAspectRatio` enum has no member for `aspect_ratio='4:5'`, so the gRPC image "
            r'request cannot carry it\. Supported aspect ratios are: `1:1`, '
        ),
    ):
        await model.generate(
            'inexpressible aspect ratio',
            settings=XaiImageGenerationSettings(aspect_ratio='4:5'),
        )


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_warns_for_settings_its_transport_cannot_carry():
    """xAI's gRPC transport has no body or header escape hatch, so these portable settings warn."""
    mock_client = AsyncMock()
    mock_client.image.sample.return_value = _xai_image_responses(b'image')[0]
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=mock_client),
    )

    with pytest.warns(UserWarning, match=r'ignored unsupported settings: `extra_headers`, `extra_body`'):
        await model.generate(
            'tiny robot',
            settings=XaiImageGenerationSettings(extra_headers={'x-trace': '1'}, extra_body={'seed': 1}),
        )


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
@pytest.mark.parametrize('xai_n', [0, True])
async def test_xai_image_generation_rejects_invalid_count(xai_n: int):
    """Only counts the request cannot express are rejected; xAI owns its own upper bound.

    `xai_n=0` would otherwise be coerced to a single image, silently ignoring what was asked for.
    """
    mock_client = AsyncMock()
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    with pytest.raises(UserError, match='count must be a positive integer'):
        await model.generate('tiny robot', settings=XaiImageGenerationSettings(xai_n=xai_n))

    mock_client.image.sample.assert_not_awaited()
    mock_client.image.sample_batch.assert_not_awaited()


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_forwards_every_reference_image():
    """Reference images are forwarded whatever their count: xAI owns its own limit.

    xAI documents five source images per edit, and `image.sample`'s `image_urls` argument carries no
    count bound, so a client-side ceiling would refuse edits the provider accepts. What an over-limit
    request actually returns is pinned by
    `test_xai_image_generation_over_limit_reference_images_raise_http_400`.

    https://docs.x.ai/developers/model-capabilities/images/multi-image-editing
    """
    mock_client = AsyncMock()
    mock_client.image.sample.return_value = _xai_image_responses(b'image')[0]
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )
    images = [BinaryImage(data=f'reference-{index}'.encode(), media_type='image/png') for index in range(5)]

    await model.generate('edit these images', images=images)

    assert mock_client.image.sample.await_args.kwargs['image_urls'] == [image.data_uri for image in images]


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_over_limit_reference_images_raise_http_400():
    """Six reference images are xAI's own `INVALID_ARGUMENT`, which surfaces as a 400 `ModelHTTPError`.

    Observed live against `grok-imagine-image` with six references: the RPC terminated with
    `StatusCode.INVALID_ARGUMENT` and details `This model supports at most 5 input image(s), but 6 were
    provided.`. The request is rejected before any image is generated, so nothing is billed.

    Not a VCR test because gRPC never reaches the HTTP transport VCR patches, and an `RpcError` carries
    no response proto for the recorder in `tests/models/xai_proto_cassettes.py` to store, so the status
    and detail string are fixed from what the live call returned.
    """

    class TestRpcError(grpc.RpcError):
        def code(self) -> grpc.StatusCode:
            return grpc.StatusCode.INVALID_ARGUMENT

        def details(self) -> str:
            return 'This model supports at most 5 input image(s), but 6 were provided.'

    mock_client = AsyncMock()
    mock_client.image.sample.side_effect = TestRpcError()
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )
    images = [BinaryImage(data=f'reference-{index}'.encode(), media_type='image/png') for index in range(6)]

    with pytest.raises(ModelHTTPError) as exc_info:
        await model.generate('edit these images', images=images)

    # The adapter forwards all six rather than capping them, which is what makes the provider the judge.
    assert len(mock_client.image.sample.await_args.kwargs['image_urls']) == 6
    assert (exc_info.value.status_code, exc_info.value.body) == snapshot(
        (400, 'This model supports at most 5 input image(s), but 6 were provided.')
    )


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
@pytest.mark.parametrize('model_name', ['grok-imagine-image', 'grok-imagine-image-quality'])
@pytest.mark.parametrize(
    ('dimensions', 'aspect_ratio', 'resolution'),
    [
        ((1024, 1024), '1:1', '1k'),
        ((2048, 2048), '1:1', '2k'),
        ((864, 1152), '3:4', '1k'),
        ((1776, 2368), '3:4', '2k'),
        ((1152, 864), '4:3', '1k'),
        ((2368, 1776), '4:3', '2k'),
        ((720, 1280), '9:16', '1k'),
        ((1584, 2816), '9:16', '2k'),
        ((1280, 720), '16:9', '1k'),
        ((2816, 1584), '16:9', '2k'),
        ((832, 1248), '2:3', '1k'),
        ((1664, 2496), '2:3', '2k'),
        ((1248, 832), '3:2', '1k'),
        ((2496, 1664), '3:2', '2k'),
        ((576, 1248), '9:19.5', '1k'),
        ((1344, 2912), '9:19.5', '2k'),
        ((1248, 576), '19.5:9', '1k'),
        ((2912, 1344), '19.5:9', '2k'),
        ((576, 1280), '9:20', '1k'),
        ((1440, 3200), '9:20', '2k'),
        ((1280, 576), '20:9', '1k'),
        ((3200, 1440), '20:9', '2k'),
        ((704, 1408), '1:2', '1k'),
        ((1456, 2912), '1:2', '2k'),
        ((1408, 704), '2:1', '1k'),
        ((2912, 1456), '2:1', '2k'),
    ],
)
async def test_xai_image_generation_resolves_dimensions(
    model_name: str, dimensions: tuple[int, int], aspect_ratio: str, resolution: str
):
    mock_client = AsyncMock()
    mock_client.image.sample.return_value = _xai_image_responses(b'image')[0]
    model = XaiImageGenerationModel(
        model_name,
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    await model.generate('geometric image', settings={'dimensions': dimensions})

    kwargs = mock_client.image.sample.await_args.kwargs
    assert (kwargs['aspect_ratio'], kwargs['resolution']) == (aspect_ratio, resolution)


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_rejects_unsupported_dimensions():
    mock_client = AsyncMock()
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    with pytest.raises(UserError, match=r"model 'grok-imagine-image' does not support `dimensions=\(1920, 1080\)`"):
        await model.generate('unsupported dimensions', settings={'dimensions': (1920, 1080)})
    mock_client.image.sample.assert_not_awaited()


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_maps_common_aspect_ratio_to_canonical_1k_geometry():
    mock_client = AsyncMock()
    mock_client.image.sample.return_value = _xai_image_responses(b'image')[0]
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    await model.generate('wide image', settings={'aspect_ratio': '16:9'})

    kwargs = mock_client.image.sample.await_args.kwargs
    assert (kwargs['aspect_ratio'], kwargs['resolution']) == snapshot(('16:9', '1k'))


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
@pytest.mark.parametrize('model_name', ['future-image-model', 'grok-imagine-image-2.0'])
async def test_xai_image_generation_rejects_dimensions_for_unknown_model(model_name: str):
    """`dimensions` only resolves for the models whose pixel shapes were probed.

    `grok-imagine-image-2.0` is a curated, separately-priced xAI model, but xAI publishes no
    ratio-to-pixel mapping for it and nobody has probed it, so it is deliberately absent from the
    geometry table: claiming the shapes of its siblings would be a guess. `aspect_ratio` and the
    `xai_`-prefixed settings still work, because neither consults that table.
    """
    mock_client = AsyncMock()
    model = XaiImageGenerationModel(
        model_name,
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    with pytest.raises(UserError, match='does not have a known exact-dimensions mapping'):
        await model.generate('unknown geometry', settings={'dimensions': (1024, 1024)})
    mock_client.image.sample.assert_not_awaited()


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
@pytest.mark.parametrize(
    'model_name',
    [
        'grok-imagine-image-quality',
        'grok-imagine-image-2026-03-02',
        'grok-imagine-image-quality-20260403',
        'grok-imagine-image-quality-latest',
        'grok-imagine-image-pro',
    ],
)
async def test_xai_image_generation_resolves_dimensions_for_documented_aliases(model_name: str):
    """Every documented alias resolves `dimensions` to the same wire geometry as the canonical model.

    xAI publishes dated, `-latest` and `-pro` ids as aliases of the two canonical image models, and both
    canonical models share a single geometry table — so an alias needs no geometry data of its own, only
    recognition. The canonical `grok-imagine-image-quality` is the first case here as the baseline the
    aliases must match; without recognition an alias would be rejected as having no known mapping, the
    behavior reserved for genuinely unknown ids.

    - https://docs.x.ai/developers/models/grok-imagine-image
    - https://docs.x.ai/developers/models/grok-imagine-image-quality
    """
    mock_client = AsyncMock()
    mock_client.image.sample.return_value = _xai_image_responses(b'image')[0]
    model = XaiImageGenerationModel(
        model_name,
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    await model.generate('wide image', settings={'dimensions': (1280, 720)})

    kwargs = mock_client.image.sample.await_args.kwargs
    assert (kwargs['aspect_ratio'], kwargs['resolution']) == snapshot(('16:9', '1k'))


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_single_uploaded_file():
    mock_client = AsyncMock()
    mock_client.image.sample.return_value = _xai_image_responses(b'edited-image')[0]
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    await model.generate(
        'edit this image',
        images=[UploadedFile(file_id='file-123', provider_name='xai', media_type='image/jpeg')],
    )

    mock_client.image.sample.assert_awaited_once_with(
        'edit this image',
        'grok-imagine-image',
        image_url=None,
        image_file_id='file-123',
        image_urls=None,
        image_file_ids=None,
        user=None,
        image_format='base64',
        aspect_ratio=None,
        resolution=None,
    )


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_batches_a_single_reference_image():
    """A batch of a single reference still travels as the singular `image_url` argument.

    `_map_input_images` collapses a one-element input to the singular arguments whichever RPC runs, so
    the `xai_n > 1` path reaches `sample_batch` with `image_url` set and `image_urls` unset — the same
    shape `sample` gets — rather than a one-element list.
    """
    mock_client = AsyncMock()
    mock_client.image.sample_batch.return_value = _xai_image_responses(b'first-image', b'second-image')
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )
    reference = BinaryImage(data=b'reference', media_type='image/png')

    result = await model.generate('edit this image', images=[reference], settings=XaiImageGenerationSettings(xai_n=2))

    mock_client.image.sample.assert_not_awaited()
    mock_client.image.sample_batch.assert_awaited_once_with(
        'edit this image',
        'grok-imagine-image',
        2,
        image_url=reference.data_uri,
        image_file_id=None,
        image_urls=None,
        image_file_ids=None,
        user=None,
        image_format='base64',
        aspect_ratio=None,
        resolution=None,
    )
    assert [image.content.data for image in result.images] == [b'first-image', b'second-image']


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_downloads_forced_image_url(monkeypatch: pytest.MonkeyPatch):
    download_mock = AsyncMock(
        return_value={'data': 'data:image/webp;base64,ZG93bmxvYWRlZC1pbWFnZQ==', 'data_type': 'image/webp'}
    )
    monkeypatch.setattr(xai_images, '_download_item', download_mock)
    mock_client = AsyncMock()
    mock_client.image.sample.return_value = _xai_image_responses(b'edited-image')[0]
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )
    image_url = ImageUrl('https://example.com/reference.png', force_download=True)

    await model.generate('edit this image', images=[image_url])

    download_mock.assert_awaited_once_with(image_url, data_format='base64_uri')
    assert mock_client.image.sample.await_args.kwargs['image_url'] == (
        'data:image/webp;base64,ZG93bmxvYWRlZC1pbWFnZQ=='
    )


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_rejects_uploaded_file_provider_mismatch():
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, AsyncMock())),
    )

    with pytest.raises(UserError, match="Expected `provider_name` to be `'xai'`"):
        await model.generate(
            'edit this image',
            images=[UploadedFile(file_id='file-123', provider_name='google', media_type='image/jpeg')],
        )


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_rejects_mixed_inputs_that_would_be_reordered():
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, AsyncMock())),
    )

    with pytest.raises(UserError, match='Place all `UploadedFile` inputs first'):
        await model.generate(
            'edit these images',
            images=[
                ImageUrl('https://example.com/reference.png'),
                UploadedFile(file_id='file-123', provider_name='xai', media_type='image/jpeg'),
            ],
        )


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
@pytest.mark.parametrize('base64_value', ['', 'data:text/plain;base64,aGVsbG8='])
async def test_xai_image_generation_invalid_response(base64_value: str):
    """A non-moderated slot with a missing or non-image payload is unexpected behavior.

    Distinct from silent moderation (`respect_moderation=False`, covered separately): here the SDK
    reports the image respects moderation yet the base64 payload is empty or carries a non-image media
    type, so we surface `UnexpectedModelBehavior` rather than dropping it as a flagged slot.

    Reference: `xai_sdk.aio.image.ImageResponse.base64` raises when the payload is empty.

    Not a VCR test because a malformed slot cannot be provoked on demand, so the payload is fixed
    from the response shape the SDK documents.
    """
    mock_client = AsyncMock()
    proto = xai_image_pb2.ImageResponse(
        images=[xai_image_pb2.GeneratedImage(base64=base64_value, respect_moderation=True)],
        model='grok-imagine-image',
    )
    mock_client.image.sample.return_value = XaiImageResponse(proto, 0)
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    with pytest.raises(UnexpectedModelBehavior, match='did not contain valid base64 image data'):
        await model.generate('tiny robot')


def _xai_moderated_image_responses(*slots: tuple[bytes | None, bool]) -> list[XaiImageResponse]:
    """Build one batch `ImageResponse` list mirroring xAI's silent per-slot moderation.

    Each slot is `(image_bytes_or_None, respect_moderation)`. A moderated slot (`respect_moderation=False`)
    carries an empty `base64` field, exactly as the SDK exposes a flagged image; accessing its `.base64`
    then raises `ValueError` (`xai_sdk.aio.image.ImageResponse.base64`). All slots share one proto, matching
    the real `sample_batch` wire shape (one RPC, one response, positional `images[]`).
    """
    proto = xai_image_pb2.ImageResponse(
        images=[
            xai_image_pb2.GeneratedImage(
                base64=(f'data:image/jpeg;base64,{base64.b64encode(data).decode()}' if data is not None else ''),
                respect_moderation=respect_moderation,
            )
            for data, respect_moderation in slots
        ],
        model='grok-imagine-image',
        usage=xai_usage_pb2.SamplingUsage(
            prompt_tokens=7,
            completion_tokens=11,
            cost_in_usd_ticks=200_000_000,
        ),
    )
    return [XaiImageResponse(proto, index) for index in range(len(slots))]


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_skips_moderated_batch_slots(monkeypatch: pytest.MonkeyPatch):
    """One silently-moderated slot must not discard the rest of a paid batch.

    xAI moderation is silent: the RPC succeeds and a flagged slot returns `respect_moderation=False`
    with an empty payload (`xai_sdk.aio.image.ImageResponse.base64` raises on access). We skip flagged
    slots, return the clean subset, and surface the flagged indices at result level via
    `ImageGenerationResult.provider_details['moderated_image_indices']`, keeping per-image
    `respect_moderation` too.

    References:
    - `xai_sdk.aio.image.ImageResponse.respect_moderation` / `.base64` (silent-moderation semantics).
    """
    decoded_values: list[str] = []
    real_decode = xai_images._decode_data_url  # pyright: ignore[reportPrivateUsage]

    def spy_decode(value: str) -> BinaryImage:
        decoded_values.append(value)
        return real_decode(value)

    monkeypatch.setattr(xai_images, '_decode_data_url', spy_decode)

    mock_client = AsyncMock()
    mock_client.image.sample_batch.return_value = _xai_moderated_image_responses(
        (b'first-image', True),
        (None, False),
        (b'third-image', True),
    )
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    result = await model.generate('tiny robot', settings=XaiImageGenerationSettings(xai_n=3))

    assert [image.content.data for image in result.images] == [b'first-image', b'third-image']
    assert all(image.provider_details == {'respect_moderation': True} for image in result.images)
    assert result.provider_details == snapshot(
        {'cost_in_usd_ticks': 200000000, 'cost_usd': 0.02, 'moderated_image_indices': [1]}
    )
    # Decoding is never attempted on the flagged slot (its `.base64` access would raise).
    assert decoded_values == snapshot(
        ['data:image/jpeg;base64,Zmlyc3QtaW1hZ2U=', 'data:image/jpeg;base64,dGhpcmQtaW1hZ2U=']
    )


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_all_slots_moderated_raises_content_filter():
    """When every slot is moderated there is nothing to return, so raise a content-filter error.

    A fully-moderated batch is not `UnexpectedModelBehavior` (the RPC behaved as designed) — it is a
    content-moderation outcome, so we raise the semantically-correct `ContentFilterError`.

    Reference: `xai_sdk.aio.image.ImageResponse.respect_moderation` (silent moderation, per-slot).

    Not a VCR test because a moderation block cannot be provoked on demand, so the flagged slots are
    fixed from the response shape the SDK documents.
    """
    mock_client = AsyncMock()
    mock_client.image.sample_batch.return_value = _xai_moderated_image_responses(
        (None, False),
        (None, False),
    )
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    with pytest.raises(ContentFilterError, match='content moderation'):
        await model.generate('tiny robot', settings=XaiImageGenerationSettings(xai_n=2))


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_response_without_cost_details():
    mock_client = AsyncMock()
    proto = xai_image_pb2.ImageResponse(
        images=[xai_image_pb2.GeneratedImage(base64='data:image/png;base64,aGVsbG8=', respect_moderation=True)],
        model='grok-imagine-image',
        usage=xai_usage_pb2.SamplingUsage(prompt_tokens=1),
    )
    mock_client.image.sample.return_value = XaiImageResponse(proto, 0)
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    result = await model.generate('tiny robot')

    assert result.provider_details == {}


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_usage_falls_back_to_sdk_totals(monkeypatch: pytest.MonkeyPatch):
    """The SDK's own totals backfill the token counts genai-prices could not derive.

    `extract` is stubbed to the zeroed usage it returns when the model is missing from the pricing
    snapshot, leaving `prompt_tokens`/`completion_tokens` as the only source for the counts.
    """
    monkeypatch.setattr(xai_images.RequestUsage, 'extract', MagicMock(return_value=RequestUsage()))
    mock_client = AsyncMock()
    mock_client.image.sample.return_value = _xai_image_responses(b'first-image')[0]
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    result = await model.generate('tiny robot')

    assert result.usage == RequestUsage(input_tokens=7, output_tokens=11)


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
async def test_xai_image_generation_empty_response():
    """A batch that comes back with no slots at all is unexpected behavior, not a moderation block.

    Not a VCR test because an empty batch cannot be provoked on demand, so the response is fixed
    from the sequence the SDK documents.
    """
    mock_client = AsyncMock()
    mock_client.image.sample_batch.return_value = []
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    with pytest.raises(UnexpectedModelBehavior, match='did not contain any images'):
        await model.generate('tiny robot', settings=XaiImageGenerationSettings(xai_n=2))


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
@pytest.mark.parametrize(
    'status_name,expected_http',
    [
        ('INVALID_ARGUMENT', 400),
        ('UNAUTHENTICATED', 401),
        ('PERMISSION_DENIED', 403),
        ('RESOURCE_EXHAUSTED', 429),
        ('CANCELLED', None),
    ],
)
async def test_xai_image_generation_maps_grpc_status_to_http(status_name: str, expected_http: int | None):
    """gRPC status codes map to their HTTP-equivalent `ModelHTTPError`, or to `ModelAPIError` when unmapped.

    xAI's image path is gRPC, so provider errors arrive as `grpc.StatusCode`, not HTTP codes. A bad
    request (`INVALID_ARGUMENT`) must surface as 400 rather than the generic `ModelAPIError`, and the
    auth (`UNAUTHENTICATED`/`PERMISSION_DENIED`) and rate-limit (`RESOURCE_EXHAUSTED`) codes are pinned
    here too. A status with no HTTP equivalent (`expected_http=None`) keeps the generic `ModelAPIError`,
    still carrying the provider's own detail string.
    Parametrized by enum name because `grpc` is an optional import: enum values in the decorator would
    `NameError` at collection time in environments without the xAI extras.

    Reference: `_GRPC_STATUS_TO_HTTP` in `pydantic_ai.images.xai`.

    Not a VCR test because gRPC never reaches the HTTP transport VCR patches, and the proto cassette
    recorder in `tests/models/xai_proto_cassettes.py` stores request/response protobuf pairs, so an
    `RpcError` — which carries no response proto — has nothing to record. Each status is fixed from the
    codes xAI documents.
    """
    status_code = grpc.StatusCode[status_name]

    class TestRpcError(grpc.RpcError):
        def code(self) -> grpc.StatusCode:
            return status_code

        def details(self) -> str:
            return 'boom'

    mock_client = AsyncMock()
    mock_client.image.sample.side_effect = TestRpcError()
    model = XaiImageGenerationModel(
        'grok-imagine-image',
        provider=XaiProvider(xai_client=cast(XaiAsyncClient, mock_client)),
    )

    if expected_http is None:
        with pytest.raises(ModelAPIError, match='boom'):
            await model.generate('tiny robot')
        return

    with pytest.raises(ModelHTTPError) as exc_info:
        await model.generate('tiny robot')

    assert exc_info.value.status_code == expected_http
    assert exc_info.value.body == 'boom'


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
@pytest.mark.vcr
def test_xai_image_generation_vcr(xai_provider: XaiProvider):
    model = XaiImageGenerationModel('grok-imagine-image', provider=xai_provider)
    generator = ImageGenerator(model)

    result = generator.generate_sync(
        'A cat with a cowboy hat, dancing in Rome.',
        settings=XaiImageGenerationSettings(dimensions=(1024, 1024)),
    )

    assert len(result.images) == 1
    generated_image = result.images[0]
    assert generated_image.content.media_type == 'image/jpeg'
    assert len(generated_image.content.data) > 100
    assert generated_image.output_format == 'jpeg'
    assert generated_image.provider_details == {'respect_moderation': True}
    assert result.model_name == 'grok-imagine-image'
    assert result.provider_name == 'xai'
    assert result.provider_url == 'https://api.x.ai/v1'
    assert result.usage == RequestUsage()
    assert result.provider_details == {'cost_in_usd_ticks': 200000000, 'cost_usd': 0.02}


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
@pytest.mark.vcr
def test_xai_image_generation_batch_vcr(xai_provider: XaiProvider):
    """`xai_n > 1` takes the `sample_batch` path, whose cost is batch-wide rather than per image.

    A batch is a single `GenerateImage` RPC answered by one `ImageResponse` proto holding every image;
    `sample_batch` returns n views over that one proto, so each view's `usage` and `cost_usd` are the
    same batch-wide object. `_map_response` reads the first view, and this cassette is what proves the
    figure it reads is already the whole batch: the recorded `cost_usd` is $0.04 for two images against
    the $0.02 that `test_xai_image_generation_vcr` records for one, so summing across the responses
    would bill double. xAI reports no token counts for image generation, so `usage` stays empty.

    The request repeats that test's `dimensions=(1024, 1024)` rather than naming the tier directly, so
    the two prices are visibly for the same shape and resolution and the comparison needs no detour
    through the geometry table.
    """
    model = XaiImageGenerationModel('grok-imagine-image', provider=xai_provider)
    generator = ImageGenerator(model)

    result = generator.generate_sync(
        'A cat with a cowboy hat, dancing in Rome.',
        settings=XaiImageGenerationSettings(xai_n=2, dimensions=(1024, 1024)),
    )

    assert len(result.images) == 2
    assert [image.content.media_type for image in result.images] == ['image/jpeg', 'image/jpeg']
    assert all(len(image.content.data) > 100 for image in result.images)
    assert result.model_name == 'grok-imagine-image'
    assert result.usage == RequestUsage()
    assert result.provider_details == {'cost_in_usd_ticks': 400000000, 'cost_usd': 0.04}


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
@pytest.mark.vcr
def test_xai_image_generation_unlisted_model_vcr(xai_provider: XaiProvider):
    """`ImageGenerator` completes a real generate() when the model id is supplied as a plain `str`.

    Forward-compat guard: model ids churn faster than `KnownImageGenerationModelName`. Supplying the id
    through a `str`-typed variable — not the `KnownImageGenerationModelName` / `xai_sdk` Literal — proves
    the non-Literal branch of `XaiImageGenerationModelName` runs end-to-end against the live API, so a
    brand-new model id not yet in any Literal still works. Recorded against the real
    `grok-imagine-image-pro` alias, so the `str` annotation and model value both exercise the forward path.

    Live-API note, pinned by the `model_name` assertion below: xAI resolves the requested
    `grok-imagine-image-pro` id to `grok-imagine-image-quality` in the response's `model` field, and
    `result.model_name` reflects the resolved response model (not the requested id).
    """
    model_name: str = 'grok-imagine-image-pro'
    generator = ImageGenerator(XaiImageGenerationModel(model_name, provider=xai_provider))

    result = generator.generate_sync('A cat with a cowboy hat, dancing in Rome.')

    assert len(result.images) == 1
    generated_image = result.images[0]
    assert generated_image.content.media_type == 'image/jpeg'
    assert len(generated_image.content.data) > 100
    assert result.model_name == 'grok-imagine-image-quality'
    assert result.provider_name == 'xai'
    assert result.provider_url == 'https://api.x.ai/v1'


@pytest.mark.skipif(not xai_imports_successful(), reason='xAI SDK not installed')
@pytest.mark.vcr
async def test_xai_image_edit_binary_image_vcr(xai_provider: XaiProvider, image_content: BinaryImage):
    model = XaiImageGenerationModel('grok-imagine-image', provider=xai_provider)

    result = await model.generate(
        'Replace the cat with a dog while preserving the cowboy hat, dancing pose, and Rome setting.',
        images=[image_content],
        settings=XaiImageGenerationSettings(xai_aspect_ratio='1:1', xai_resolution='1k'),
    )

    assert len(result.images) == 1
    edited_image = result.images[0]
    assert edited_image.content.media_type == 'image/jpeg'
    assert len(edited_image.content.data) > 100
    assert edited_image.output_format == 'jpeg'
    assert edited_image.provider_details == {'respect_moderation': True}
    assert result.model_name == 'grok-imagine-image'
    assert result.provider_name == 'xai'
    assert result.provider_url == 'https://api.x.ai/v1'
    assert result.usage == RequestUsage()
    assert result.provider_details == {'cost_in_usd_ticks': 220000000, 'cost_usd': 0.022000000000000002}


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_infer_openai_image_generation_model():
    model = infer_image_generation_model(
        'openai:gpt-image-1',
        provider_factory=lambda _: OpenAIProvider(openai_client=AsyncOpenAI(api_key='test-api-key')),
    )

    assert isinstance(model, OpenAIImageGenerationModel)
    assert model.model_name == 'gpt-image-1'
    assert model.system == 'openai'
    assert model.base_url == 'https://api.openai.com/v1/'


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
def test_openai_image_generation_model_infers_string_provider(monkeypatch: pytest.MonkeyPatch):
    provider = OpenAIProvider(openai_client=AsyncOpenAI(api_key='test-api-key'))
    infer_provider = MagicMock(return_value=provider)
    monkeypatch.setattr(openai_images, 'infer_provider', infer_provider)

    model = OpenAIImageGenerationModel('gpt-image-1')

    assert model.system == 'openai'
    infer_provider.assert_called_once_with('openai')


@pytest.fixture
def openai_mock_client() -> AsyncMock:
    """An `AsyncOpenAI` stand-in carrying the `base_url` the adapter reports as `provider_url`."""
    mock_client = AsyncMock()
    mock_client.base_url = 'https://api.openai.com/v1/'
    return mock_client


def _openai_sent_kwargs(kwargs: Mapping[str, object]) -> dict[str, object]:
    """The subset of a recorded call's keyword arguments the adapter asks the SDK to send.

    The adapter hands the SDK its `omit` sentinel for every unset request parameter, so dropping the
    sentinels leaves the request. They also cannot be snapshotted: `inline_snapshot` deep-copies the
    value it stores, and an `Omit` copy does not compare equal to the original.

    This is the adapter boundary, not the wire. `images.generate` sends the survivors as a JSON body,
    but `images.edit` sends `multipart/form-data`: the SDK extracts `image` into file parts, and its
    form serializer drops any value that stringifies to empty, so one surviving here can still be
    absent from an `images.edit` body.
    """
    return {key: value for key, value in kwargs.items() if not isinstance(value, Omit)}


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_image_generation_response_mapping(openai_mock_client: AsyncMock):
    openai_mock_client.images.generate.return_value = ImagesResponse.model_construct(
        created=123,
        background='opaque',
        data=[
            Image.model_construct(b64_json=base64.b64encode(TINY_PNG).decode(), revised_prompt='A tiny friendly robot')
        ],
        output_format='png',
        quality='low',
        size='1024x1024',
        usage=Usage.model_construct(
            input_tokens=3,
            input_tokens_details=UsageInputTokensDetails.model_construct(text_tokens=3, image_tokens=0),
            output_tokens=5,
            total_tokens=8,
            output_tokens_details=UsageOutputTokensDetails.model_construct(text_tokens=0, image_tokens=5),
        ),
    )
    provider = OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client))
    model = OpenAIImageGenerationModel('gpt-image-1', provider=provider)

    settings = OpenAIImageGenerationSettings(
        openai_n=1,
        openai_size='auto',
        openai_background='opaque',
        openai_moderation='low',
        openai_output_format='png',
        openai_output_compression=80,
        openai_quality='low',
    )
    result = await model.generate('tiny robot', settings=settings)

    assert result == snapshot(
        ImageGenerationResult(
            images=[
                GeneratedImage(
                    content=BinaryImage(data=TINY_PNG, media_type='image/png'),
                    revised_prompt='A tiny friendly robot',
                    output_format='png',
                )
            ],
            prompt='tiny robot',
            model_name='gpt-image-1',
            provider_name='openai',
            timestamp=IsDatetime(),
            usage=RequestUsage(
                input_tokens=3,
                output_tokens=5,
                input_text_tokens=3,
                input_image_tokens=0,
                details={
                    'input_text_tokens': 3,
                    'input_image_tokens': 0,
                    'output_text_tokens': 0,
                    'output_image_tokens': 5,
                },
                output_text_tokens=0,
                output_image_tokens=5,
            ),
            provider_details={'created': 123, 'size': '1024x1024', 'quality': 'low', 'background': 'opaque'},
            provider_url='https://api.openai.com/v1/',
        )
    )
    # Snapshotted whole so a kwarg the adapter starts sending shows up here, and so the absence of
    # `response_format` — which would switch the response away from base64 — is expressed by the payload.
    assert _openai_sent_kwargs(openai_mock_client.images.generate.await_args.kwargs) == snapshot(
        {
            'prompt': 'tiny robot',
            'model': 'gpt-image-1',
            'n': 1,
            'size': 'auto',
            'output_format': 'png',
            'quality': 'low',
            'background': 'opaque',
            'moderation': 'low',
            'output_compression': 80,
            'extra_headers': None,
            'extra_body': None,
        }
    )

    with pytest.warns(UserWarning, match=r'ignored unsupported settings: `input_fidelity`'):
        await model.generate(
            'unsupported settings',
            settings=OpenAIImageGenerationSettings(openai_input_fidelity='high'),
        )

    with pytest.warns(UserWarning, match=r'used provider-specific settings instead of: `aspect_ratio`'):
        await model.generate(
            'conflicting normalized dimensions',
            settings=OpenAIImageGenerationSettings(openai_size='1024x1024', aspect_ratio='3:2'),
        )

    await model.generate(
        'provider-only background',
        settings=OpenAIImageGenerationSettings(openai_background='opaque'),
    )

    await model.generate(
        'valid transparent background',
        settings=OpenAIImageGenerationSettings(openai_background='transparent', openai_output_format='webp'),
    )
    kwargs = openai_mock_client.images.generate.await_args.kwargs
    assert (kwargs['background'], kwargs['output_format']) == snapshot(('transparent', 'webp'))


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize('openai_n', [0, True])
async def test_openai_image_generation_rejects_invalid_count(openai_n: int, openai_mock_client: AsyncMock):
    """Only counts the request cannot express are rejected; OpenAI owns its own upper bound.

    `openai_n=0` would otherwise be omitted from the request, silently ignoring what was asked for.
    """
    model = OpenAIImageGenerationModel(
        'gpt-image-1',
        provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client)),
    )

    with pytest.raises(UserError, match='count must be a positive integer'):
        await model.generate('tiny robot', settings=OpenAIImageGenerationSettings(openai_n=openai_n))

    openai_mock_client.images.generate.assert_not_awaited()


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize(
    ('model_name', 'aspect_ratio', 'expected_error'),
    [
        (
            'gpt-image-1',
            '16:9',
            r"model 'gpt-image-1' does not support `aspect_ratio='16:9'`\. "
            r'Supported aspect ratios are: `1:1`, `2:3`, `3:2`\.',
        ),
        (
            'gpt-image-2',
            '1:4',
            r"model 'gpt-image-2' does not support `aspect_ratio='1:4'`\. "
            r'Supported aspect ratios are: `1:1`, `1:2`, `2:1`, ',
        ),
    ],
)
async def test_openai_image_generation_rejects_unmappable_aspect_ratio(
    model_name: str,
    aspect_ratio: ImageGenerationAspectRatio,
    expected_error: str,
    openai_mock_client: AsyncMock,
):
    """OpenAI takes a size rather than a ratio, so a ratio outside the family's table cannot be sent.

    Pydantic AI performs this mapping itself, so there is no provider left to judge the request:
    dropping the ratio would silently generate — and bill for — the model's default shape instead.
    """
    model = OpenAIImageGenerationModel(
        model_name,
        provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client)),
    )

    with pytest.raises(UserError, match=expected_error):
        await model.generate('unmappable ratio', settings={'aspect_ratio': aspect_ratio})

    openai_mock_client.images.generate.assert_not_awaited()


_JPEG_MAGIC_BYTES = b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01' + b'\x00' * 8
_WEBP_MAGIC_BYTES = b'RIFF\x00\x00\x00\x00WEBPVP8 '


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize(
    ('image_bytes', 'echoed_output_format', 'expected_media_type', 'expected_output_format'),
    [
        pytest.param(TINY_PNG, 'webp', 'image/png', 'png', id='webp-echo-lies-png-bytes-win'),
        pytest.param(TINY_PNG, 'png', 'image/png', 'png', id='png-echo-and-bytes-agree'),
        pytest.param(_JPEG_MAGIC_BYTES, 'jpeg', 'image/jpeg', 'jpeg', id='jpeg-sniffed'),
        pytest.param(_WEBP_MAGIC_BYTES, 'webp', 'image/webp', 'webp', id='webp-sniffed'),
    ],
)
async def test_openai_media_type_reflects_actual_bytes(
    image_bytes: bytes,
    echoed_output_format: str,
    expected_media_type: str,
    expected_output_format: str,
    openai_mock_client: AsyncMock,
):
    """`media_type` and `output_format` come from the returned bytes, not the provider's echo.

    gpt-image-2 silently ignores `output_format='webp'` and returns PNG bytes while the response still
    echoes `output_format: webp`, so trusting the echo makes `GeneratedImage.content.media_type` lie and
    breaks downstream content-type handling. We sniff PNG/JPEG/WebP magic bytes and prefer the sniffed
    type, keeping `content.media_type` and `output_format` consistent with each other.

    https://github.com/openai/openai-node/issues/1850
    """
    openai_mock_client.images.generate.return_value = ImagesResponse.model_construct(
        data=[Image.model_construct(b64_json=base64.b64encode(image_bytes).decode())],
        output_format=echoed_output_format,
    )
    model = OpenAIImageGenerationModel(
        'gpt-image-2',
        provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client)),
    )

    result = await model.generate('a robot')

    image = result.images[0]
    assert image.content.media_type == expected_media_type
    assert image.content.data == image_bytes
    assert image.output_format == expected_output_format


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_image_generation_usage_falls_back_to_sdk_totals(
    monkeypatch: pytest.MonkeyPatch, openai_mock_client: AsyncMock
):
    openai_mock_client.images.generate.return_value = ImagesResponse.model_construct(
        data=[Image.model_construct(b64_json=base64.b64encode(TINY_PNG).decode())],
        usage=Usage.model_construct(
            input_tokens=3,
            input_tokens_details=UsageInputTokensDetails.model_construct(text_tokens=3, image_tokens=0),
            output_tokens=5,
            output_tokens_details=None,
            total_tokens=8,
        ),
    )
    monkeypatch.setattr(openai_images.RequestUsage, 'extract', MagicMock(return_value=RequestUsage()))
    model = OpenAIImageGenerationModel(
        'gpt-image-1',
        provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client)),
    )

    result = await model.generate('tiny robot')

    assert result.usage == RequestUsage(input_tokens=3, output_tokens=5)

    extracted_usage = RequestUsage(input_tokens=9, output_tokens=7)
    monkeypatch.setattr(openai_images.RequestUsage, 'extract', MagicMock(return_value=extracted_usage))

    extracted_result = await model.generate('another tiny robot')

    assert extracted_result.usage == extracted_usage


def _openai_png_response() -> ImagesResponse:
    """A minimal successful response: one PNG image, no usage or echoed settings."""
    return ImagesResponse.model_construct(
        data=[Image.model_construct(b64_json=base64.b64encode(TINY_PNG).decode())], output_format='png'
    )


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize(
    'model_name',
    [
        'gpt-image-2',
        'gpt-image-2-2026-04-21',
        'gpt-image-2.5-flare',
        'gpt-image-2.5-flare-2026-09-08',
        'gpt-image-2.5-sunburst',
        'gpt-image-2.5-sunburst-2026-09-08',
        'gpt-image-2.6-flare',
        'gpt-image-2.6-flare-2026-12-01',
        'gpt-image-2.6-sunburst',
        'gpt-image-2.6-sunburst-2026-12-01',
    ],
)
async def test_openai_gpt_image_2_resolves_dimensions_and_aspect_ratio(model_name: str, openai_mock_client: AsyncMock):
    """OpenAI lists no dated GPT Image 2.6 snapshot yet; the hypothetical dated ids pin the dash-suffix match."""
    openai_mock_client.images.generate.return_value = _openai_png_response()
    model = OpenAIImageGenerationModel(
        model_name,
        provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client)),
    )

    await model.generate('wide image', settings={'dimensions': (2048, 1152)})
    assert openai_mock_client.images.generate.await_args.kwargs['size'] == '2048x1152'

    await model.generate('wide ratio', settings={'aspect_ratio': '16:9'})
    assert openai_mock_client.images.generate.await_args.kwargs['size'] == '1280x720'

    await model.generate(
        'provider size',
        settings=OpenAIImageGenerationSettings(openai_size='2048x1152', aspect_ratio='16:9'),
    )
    assert openai_mock_client.images.generate.await_args.kwargs['size'] == '2048x1152'

    openai_mock_client.images.generate.reset_mock()
    with pytest.raises(UserError, match='height must be multiples of 16'):
        await model.generate('invalid dimensions', settings={'dimensions': (1920, 1080)})
    openai_mock_client.images.generate.assert_not_awaited()

    with pytest.raises(UserError, match='height must be multiples of 16'):
        await model.generate(
            'invalid overridden dimensions',
            settings=OpenAIImageGenerationSettings(dimensions=(1920, 1080), openai_size='1920x1080'),
        )
    openai_mock_client.images.generate.assert_not_awaited()


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize('model_name', ['gpt-image-1', 'gpt-image-1-mini', 'gpt-image-1.5'])
async def test_openai_legacy_resolves_dimensions_and_aspect_ratio(model_name: str, openai_mock_client: AsyncMock):
    """Pins the GPT Image 1.x column of the matrix published in `docs/image-generation.md`.

    The legacy aspect-ratio table was reachable only through its miss path, where an unsupported
    ratio returns `None` and warns — which executes the lookup line, so coverage stayed green while
    every documented hit went unasserted. These go through `generate()` so the resolver, the adapter
    and the outgoing `size` are all on the hook.
    """
    openai_mock_client.images.generate.return_value = _openai_png_response()
    model = OpenAIImageGenerationModel(
        model_name,
        provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client)),
    )

    ratio_cases: list[tuple[ImageGenerationAspectRatio, str]] = [
        ('1:1', '1024x1024'),
        ('2:3', '1024x1536'),
        ('3:2', '1536x1024'),
    ]
    for aspect_ratio, expected_size in ratio_cases:
        ratio_settings: ImageGenerationSettings = {'aspect_ratio': aspect_ratio}
        await model.generate('ratio', settings=ratio_settings)
        assert openai_mock_client.images.generate.await_args.kwargs['size'] == expected_size

    await model.generate('exact', settings={'dimensions': (1024, 1024)})
    assert openai_mock_client.images.generate.await_args.kwargs['size'] == '1024x1024'

    openai_mock_client.images.generate.reset_mock()
    with pytest.raises(UserError, match='Supported exact dimensions'):
        await model.generate('unsupported', settings={'dimensions': (2048, 2048)})
    openai_mock_client.images.generate.assert_not_awaited()


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_unknown_model_forwards_dimensions_but_cannot_map_aspect_ratio(openai_mock_client: AsyncMock):
    """A GPT Image release newer than the installed Pydantic AI keeps `dimensions`, but not `aspect_ratio`.

    `size` is a plain string on the wire, so an unrecognized model's exact shape is OpenAI's to accept
    or reject; measuring it against the frozen GPT Image 1.x table would reject shapes the new model
    supports. A ratio has no wire field at all, so Pydantic AI would have to name a canonical size it
    has no table for, and the request cannot be built.
    """
    openai_mock_client.images.generate.return_value = _openai_png_response()
    model = OpenAIImageGenerationModel(
        'gpt-image-3',
        provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client)),
    )

    await model.generate('future model', settings={'dimensions': (1280, 720)})
    assert openai_mock_client.images.generate.await_args.kwargs['size'] == '1280x720'

    openai_mock_client.images.generate.reset_mock()
    with pytest.raises(
        UserError,
        match=r"Pydantic AI has no `aspect_ratio` mapping for OpenAI model 'gpt-image-3'\. "
        r'Use `openai_size` or `dimensions` to set the output geometry\.',
    ):
        await model.generate('future model', settings={'aspect_ratio': '16:9'})
    openai_mock_client.images.generate.assert_not_awaited()


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize('model_name', ['dall-e-2', 'dall-e-3'])
def test_openai_image_generation_rejects_dalle_models(model_name: str):
    """DALL·E models are in the SDK's `ImageModel` literal but diverge from the GPT Image contract.

    They default to `response_format='url'` where this adapter requires base64 bytes, carry their own
    size sets and quality vocabulary, and cap `n` at 1 for `dall-e-3`. Constructing one used to
    succeed and then fail deep in response mapping with an opaque `UnexpectedModelBehavior`; reject
    it by name at construction instead. Unrecognized future model names still fall through.
    """
    with pytest.raises(UserError, match='is not supported'):
        OpenAIImageGenerationModel(model_name, provider=OpenAIProvider(api_key='test-key'))


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize('model_name', ['gpt-image-2', 'gpt-image-2-2026-04-21'])
async def test_openai_forwards_unvalidated_transparent_background(model_name: str, openai_mock_client: AsyncMock):
    """`openai_background` is forwarded verbatim, whatever the pinned SDK believes about the model.

    The `openai` SDK's `background` docstring says `gpt-image-2` does not support transparent
    backgrounds; OpenAI's image-generation guide says they are available for it in preview. We forward
    the provider-prefixed setting the user opted into rather than guarding on either claim, per the
    `models/` rule that the provider API is the authority on what it currently supports. This pins the
    passthrough, NOT a claim that the request succeeds — the mock returns success, so a real 400 would
    not be caught here.
    """
    openai_mock_client.images.generate.return_value = _openai_png_response()
    model = OpenAIImageGenerationModel(
        model_name,
        provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client)),
    )

    await model.generate('transparent image', settings=OpenAIImageGenerationSettings(openai_background='transparent'))

    assert openai_mock_client.images.generate.await_args.kwargs['background'] == 'transparent'


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_gpt_image_2_forwards_input_fidelity_on_edit(openai_mock_client: AsyncMock):
    openai_mock_client.images.edit.return_value = _openai_png_response()
    model = OpenAIImageGenerationModel(
        'gpt-image-2',
        provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client)),
    )

    await model.generate(
        'edit this image',
        images=[BinaryImage(data=TINY_PNG, media_type='image/png')],
        settings=OpenAIImageGenerationSettings(openai_input_fidelity='high'),
    )

    openai_mock_client.images.edit.assert_awaited_once()
    assert openai_mock_client.images.edit.await_args.kwargs['input_fidelity'] == 'high'


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_gpt_image_2_maps_aspect_ratio_to_size_on_edit(openai_mock_client: AsyncMock):
    """Portable geometry resolves on the edit endpoint, not only on generation.

    `gpt-image-2` takes free-form dimensions, so `aspect_ratio='16:9'` becomes a `size` outside the
    legacy enumeration and has to reach `images.edit` intact.
    """
    openai_mock_client.images.edit.return_value = _openai_png_response()
    model = OpenAIImageGenerationModel(
        'gpt-image-2',
        provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client)),
    )

    await model.generate(
        'widen this image',
        images=[BinaryImage(data=TINY_PNG, media_type='image/png')],
        settings=OpenAIImageGenerationSettings(aspect_ratio='16:9'),
    )

    openai_mock_client.images.generate.assert_not_awaited()
    assert openai_mock_client.images.edit.await_args.kwargs['size'] == snapshot('1280x720')


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_forwards_unvalidated_transparent_background_with_jpeg_edit(openai_mock_client: AsyncMock):
    """Both halves of a documented-incompatible combination are forwarded unmodified.

    OpenAI's API reference states `background='transparent'` requires an output format that
    supports transparency (`png` or `webp`), so pairing it with `jpeg` is documented as invalid.
    As above, this pins that we forward the user's provider-prefixed settings and let the API
    reject them, not that the combination is accepted.
    """
    openai_mock_client.images.edit.return_value = _openai_png_response()
    model = OpenAIImageGenerationModel(
        'gpt-image-1.5',
        provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client)),
    )

    await model.generate(
        'transparent edit',
        images=[BinaryImage(data=TINY_PNG, media_type='image/png')],
        settings=OpenAIImageGenerationSettings(openai_background='transparent', openai_output_format='jpeg'),
    )

    assert openai_mock_client.images.edit.await_args.kwargs['background'] == 'transparent'
    assert openai_mock_client.images.edit.await_args.kwargs['output_format'] == 'jpeg'


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.vcr
async def test_openai_gpt_image_2_generation_vcr(openai_api_key: str, request_capture: RequestCapture):
    """Live generation whose settings are pinned as the client actually sent them.

    The response echoes `size`, `output_format` and `quality` back, so asserting the result alone would
    still pass if those settings stopped reaching the wire — and so would a cassette-body assertion,
    since the recording is frozen. The request hook captures the live outbound body instead.
    """
    provider = OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    model = OpenAIImageGenerationModel('gpt-image-2', provider=provider)

    result = await model.generate(
        'A cat with a cowboy hat, dancing in Rome.',
        settings=OpenAIImageGenerationSettings(
            dimensions=(1280, 720),
            openai_output_format='jpeg',
            openai_output_compression=10,
            openai_quality='low',
        ),
    )

    assert request_capture.bodies() == snapshot(
        [
            {
                'model': 'gpt-image-2',
                'output_compression': 10,
                'output_format': 'jpeg',
                'prompt': 'A cat with a cowboy hat, dancing in Rome.',
                'quality': 'low',
                'size': '1280x720',
            }
        ]
    )

    assert len(result.images) == 1
    generated_image = result.images[0]
    assert generated_image.content.media_type == 'image/jpeg'
    assert len(generated_image.content.data) > 100
    assert generated_image.output_format == 'jpeg'
    assert result.provider_details == snapshot(
        {'created': 1784566911, 'size': '1280x720', 'quality': 'low', 'background': 'opaque'}
    )
    assert result.model_name == 'gpt-image-2'
    assert result.provider_name == 'openai'
    assert result.provider_url == 'https://api.openai.com/v1/'
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.vcr
async def test_openai_gpt_image_2_webp_generation_vcr(openai_api_key: str, request_capture: RequestCapture):
    """gpt-image-2 honors `output_format='webp'` and the media type is sniffed from the real bytes.

    A live regression guard for the sniff success path against a real provider response: the returned
    payload is real WebP (`RIFF....WEBP`), so `content.media_type` and `output_format` both reflect WebP.
    openai-node#1850 documents a historical case where gpt-image-2 downgraded webp to PNG while still
    echoing `output_format: webp`; sniffing the bytes keeps us correct whichever the provider does.

    The request hook is what makes `output_format='webp'` a claim about our own request rather than about
    the recording — the sniff assertions below are only meaningful if webp was really asked for.

    https://github.com/openai/openai-node/issues/1850
    """
    provider = OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    model = OpenAIImageGenerationModel('gpt-image-2', provider=provider)

    result = await model.generate(
        'A small red circle centered on a plain white background.',
        settings=OpenAIImageGenerationSettings(
            dimensions=(1024, 1024), openai_output_format='webp', openai_quality='low'
        ),
    )

    assert request_capture.bodies() == snapshot(
        [
            {
                'model': 'gpt-image-2',
                'output_format': 'webp',
                'prompt': 'A small red circle centered on a plain white background.',
                'quality': 'low',
                'size': '1024x1024',
            }
        ]
    )

    assert len(result.images) == 1
    generated_image = result.images[0]
    assert generated_image.content.data[:4] == b'RIFF'
    assert generated_image.content.data[8:12] == b'WEBP'
    assert generated_image.content.media_type == 'image/webp'
    assert generated_image.output_format == 'webp'
    assert result.provider_details == snapshot(
        {'created': 1784770548, 'size': '1024x1024', 'quality': 'low', 'background': 'opaque'}
    )
    assert result.model_name == 'gpt-image-2'


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.vcr
@pytest.mark.parametrize(
    ('model_name', 'quality'), [('gpt-image-2.6-flare', 'xhigh'), ('gpt-image-2.6-sunburst', 'max')]
)
async def test_openai_gpt_image_2_6_generation_vcr(
    openai_api_key: str,
    request_capture: RequestCapture,
    model_name: str,
    quality: Literal['xhigh', 'max'],
):
    """GPT Image 2.6 maps `aspect_ratio` to a GPT Image 2 size and accepts the `xhigh` and `max` qualities.

    OpenAI rejects both qualities for `gpt-image-2` and `gpt-image-1.5` (`The model 'gpt-image-2' does not
    support quality 'xhigh'.`), so a 2.6 model is what proves they reach the wire and come back echoed.
    """
    provider = OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    model = OpenAIImageGenerationModel(model_name, provider=provider)

    result = await model.generate(
        'A small red circle centered on a plain white background.',
        settings=OpenAIImageGenerationSettings(
            aspect_ratio='16:9',
            openai_output_format='jpeg',
            openai_output_compression=10,
            openai_quality=quality,
        ),
    )

    assert request_capture.bodies() == [
        {
            'model': model_name,
            'output_compression': 10,
            'output_format': 'jpeg',
            'prompt': 'A small red circle centered on a plain white background.',
            'quality': quality,
            'size': '1280x720',
        }
    ]
    assert result.provider_details == {
        'created': IsInt(),
        'size': '1280x720',
        'quality': quality,
        'background': 'opaque',
    }
    assert result.images[0].content.media_type == 'image/jpeg'
    assert result.model_name == model_name
    assert result.usage.output_tokens > 0


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_response_without_image_data(openai_mock_client: AsyncMock):
    """A response with no image, no base64, undecodable base64, or unrecognized bytes raises cleanly.

    Not a VCR test because a malformed response cannot be provoked on demand, so each shape is fixed
    from OpenAI's documented response format.
    """
    provider = OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client))
    model = OpenAIImageGenerationModel('gpt-image-1', provider=provider)

    openai_mock_client.images.generate.return_value = ImagesResponse.model_construct(created=123, data=[])
    with pytest.raises(UnexpectedModelBehavior, match='did not contain any images'):
        await model.generate('tiny robot')

    openai_mock_client.images.generate.return_value = ImagesResponse.model_construct(
        created=123, data=[Image.model_construct(url='https://example.com/a.png')]
    )
    with pytest.raises(UnexpectedModelBehavior, match='base64 image data'):
        await model.generate('tiny robot')

    openai_mock_client.images.generate.return_value = ImagesResponse.model_construct(
        created=123, data=[Image.model_construct(b64_json='!!!!')]
    )
    with pytest.raises(UnexpectedModelBehavior, match='valid base64 image data') as exc_info:
        await model.generate('tiny robot')

    # The error body omits `data` so a failure can't dump megabytes of base64 payload.
    assert exc_info.value.body is not None
    assert '!!!!' not in exc_info.value.body
    assert '"created": 123' in exc_info.value.body

    unrecognized_b64 = base64.b64encode(b'not an image').decode()
    openai_mock_client.images.generate.return_value = ImagesResponse.model_construct(
        created=123, data=[Image.model_construct(b64_json=unrecognized_b64)]
    )
    with pytest.raises(UnexpectedModelBehavior, match='recognized image format') as exc_info:
        await model.generate('tiny robot')

    assert exc_info.value.body is not None
    assert unrecognized_b64 not in exc_info.value.body


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_image_edit_request(openai_mock_client: AsyncMock):
    openai_mock_client.images.edit.return_value = ImagesResponse.model_construct(
        created=456,
        data=[Image.model_construct(b64_json=base64.b64encode(TINY_PNG).decode())],
        output_format='webp',
        quality='high',
        size='1024x1024',
    )
    provider = OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client))
    model = OpenAIImageGenerationModel('gpt-image-1', provider=provider)

    settings = OpenAIImageGenerationSettings(
        openai_n=1,
        extra_headers={'x-test': 'header'},
        extra_body={'provider_option': True},
        openai_size='1024x1024',
        openai_quality='high',
        openai_background='opaque',
        openai_input_fidelity='high',
        openai_moderation='low',
        openai_output_format='webp',
        openai_output_compression=80,
        openai_user='user-123',
    )
    with pytest.warns(UserWarning, match=r'ignored unsupported settings: `moderation`'):
        result = await model.generate(
            'turn these into one image',
            images=[
                BinaryImage(data=TINY_PNG, media_type='image/png'),
                BinaryImage(data=_JPEG_MAGIC_BYTES, media_type='image/jpeg'),
            ],
            settings=settings,
        )

    openai_mock_client.images.generate.assert_not_awaited()
    openai_mock_client.images.edit.assert_awaited_once()
    # Snapshotted whole so a kwarg the adapter starts sending shows up here, and so the absence of
    # `moderation` — dropped on the edit endpoint — is expressed by the payload rather than asserted.
    assert _openai_sent_kwargs(openai_mock_client.images.edit.await_args.kwargs) == snapshot(
        {
            'image': [
                ('image-0.png', IsBytes(), 'image/png'),
                ('image-1.jpg', b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00', 'image/jpeg'),
            ],
            'prompt': 'turn these into one image',
            'model': 'gpt-image-1',
            'n': 1,
            'size': '1024x1024',
            'output_format': 'webp',
            'quality': 'high',
            'background': 'opaque',
            'input_fidelity': 'high',
            'output_compression': 80,
            'user': 'user-123',
            'extra_headers': {'x-test': 'header'},
            'extra_body': {'provider_option': True},
        }
    )
    assert result.images[0].content == BinaryImage(data=TINY_PNG, media_type='image/png')
    # `size` and `quality` are the request parameters OpenAI echoes back, kept as provider detail.
    assert result.provider_details == snapshot({'created': 456, 'size': '1024x1024', 'quality': 'high'})


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_image_edit_wire_payload():
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                'created': 456,
                'data': [{'b64_json': base64.b64encode(TINY_PNG).decode()}],
                'output_format': 'png',
            },
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle_request))
    openai_client = AsyncOpenAI(api_key='test-api-key', base_url='https://example.com/v1', http_client=http_client)
    provider = OpenAIProvider(openai_client=openai_client)
    model = OpenAIImageGenerationModel('gpt-image-1.5', provider=provider)
    settings = OpenAIImageGenerationSettings(
        openai_output_format='png', openai_input_fidelity='high', openai_moderation='low'
    )

    try:
        with pytest.warns(UserWarning, match=r'ignored unsupported settings: `moderation`'):
            await model.generate(
                'replace the subject',
                images=[
                    BinaryImage(data=b'first-image', media_type='image/png'),
                    BinaryImage(data=b'second-image', media_type='image/webp'),
                ],
                settings=settings,
            )
    finally:
        await http_client.aclose()

    assert len(requests) == 1
    request = requests[0]
    assert request.method == 'POST'
    assert request.url.path == '/v1/images/edits'
    assert request.headers['content-type'].startswith('multipart/form-data; boundary=')
    body = request.content
    assert b'name="prompt"' in body
    assert b'replace the subject' in body
    assert b'name="model"' in body
    assert b'gpt-image-1.5' in body
    assert b'name="input_fidelity"' in body
    assert b'high' in body
    assert b'name="output_format"' in body
    assert b'filename="image-0.png"' in body
    assert b'Content-Type: image/png' in body
    assert b'filename="image-1.webp"' in body
    assert b'Content-Type: image/webp' in body
    assert body.index(b'first-image') < body.index(b'second-image')
    assert b'name="moderation"' not in body


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_empty_string_settings_are_forwarded(openai_mock_client: AsyncMock):
    """An explicitly empty `openai_size` / `openai_user` is forwarded, not dropped.

    Both are free-form strings, so a truthiness check cannot tell "unset" from "set to `''`" and would
    drop the value the caller explicitly asked for. Verified live against `gpt-image-2`: OpenAI rejects
    `size=''` with `400 Invalid size ''. Expected WIDTHxHEIGHT`, so omitting it instead would bill a
    silently default-sized image where the provider would have said no; `user=''` it accepts. This pins
    what we send, not what OpenAI does with it — the provider stays the authority on acceptance.

    Generate and edit build their argument lists separately, so each is asserted, at the layer where
    the claim is meaningful for that endpoint:

    - Generate sends JSON, so the value is pinned on the wire, through `MockTransport` under a real
      `AsyncOpenAI`. That keeps the SDK's own `OMIT` handling in the path, which is where an omitted
      argument would actually disappear.
    - Edit sends multipart, and the SDK's form serializer discards any value that stringifies to empty
      — `Querystring._stringify_item` returns no items for a falsy `serialised` — so `size=''` cannot
      reach that wire however the adapter passes it. The SDK call is therefore the last place the value
      exists, and that boundary is what this leg asserts. Pinning its absence from the multipart body
      instead would make the SDK's behavior read as our contract.

    Not a VCR test: the claim is about the request we build, and a cassette does not match on the body,
    so a recording would not pin it. OpenAI also answers `size=''` with a 400, leaving no successful
    exchange for this pair of settings.
    """
    settings = OpenAIImageGenerationSettings(openai_size='', openai_user='')

    openai_mock_client.images.edit.return_value = ImagesResponse.model_construct(
        created=456, data=[Image.model_construct(b64_json=base64.b64encode(TINY_PNG).decode())]
    )
    edit_model = OpenAIImageGenerationModel(
        'gpt-image-2', provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client))
    )
    await edit_model.generate(
        'tiny robot', images=[BinaryImage(data=TINY_PNG, media_type='image/png')], settings=settings
    )
    assert _openai_sent_kwargs(openai_mock_client.images.edit.await_args.kwargs) == snapshot(
        {
            'image': [('image-0.png', IsBytes(), 'image/png')],
            'prompt': 'tiny robot',
            'model': 'gpt-image-2',
            'size': '',
            'user': '',
            'extra_headers': None,
            'extra_body': None,
        }
    )

    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={'created': 456, 'data': [{'b64_json': base64.b64encode(TINY_PNG).decode()}]},
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle_request))
    openai_client = AsyncOpenAI(api_key='test-api-key', base_url='https://example.com/v1', http_client=http_client)
    model = OpenAIImageGenerationModel('gpt-image-2', provider=OpenAIProvider(openai_client=openai_client))

    try:
        await model.generate('tiny robot', settings=settings)
    finally:
        await http_client.aclose()

    assert [request.url.path for request in requests] == ['/v1/images/generations']
    assert json.loads(requests[0].content) == snapshot(
        {'model': 'gpt-image-2', 'prompt': 'tiny robot', 'size': '', 'user': ''}
    )


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.vcr
async def test_openai_image_edit_vcr(openai_api_key: str, assets_path: Path):
    provider = OpenAIProvider(api_key=openai_api_key)
    model = OpenAIImageGenerationModel('gpt-image-1.5', provider=provider)
    reference_image = BinaryImage(data=(assets_path / 'kiwi.jpg').read_bytes(), media_type='image/jpeg')
    settings = OpenAIImageGenerationSettings(
        openai_n=1,
        openai_output_format='jpeg',
        openai_size='1024x1024',
        openai_quality='low',
        openai_input_fidelity='low',
        openai_output_compression=100,
    )

    result = await model.generate(
        'Place this kiwi fruit on a plain white studio background.',
        images=[reference_image],
        settings=settings,
    )

    assert len(result.images) == 1
    generated_image = result.images[0]
    assert generated_image.content.media_type == 'image/jpeg'
    assert len(generated_image.content.data) > 100
    assert generated_image.output_format == 'jpeg'
    assert result.provider_details == snapshot(
        {'created': 1784475110, 'size': '1024x1024', 'quality': 'low', 'background': 'opaque'}
    )
    assert result.prompt == 'Place this kiwi fruit on a plain white studio background.'
    assert result.model_name == 'gpt-image-1.5'
    assert result.provider_name == 'openai'
    assert result.provider_url == 'https://api.openai.com/v1/'
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.provider_details is not None
    assert result.provider_details.get('created')


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_image_edit_downloads_image_url(monkeypatch: pytest.MonkeyPatch, openai_mock_client: AsyncMock):
    download_mock = AsyncMock(return_value={'data': b'downloaded', 'data_type': 'image/webp'})
    monkeypatch.setattr(openai_images, '_download_item', download_mock)

    openai_mock_client.images.edit.return_value = _openai_png_response()
    provider = OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client))
    model = OpenAIImageGenerationModel('gpt-image-1', provider=provider)
    image_url = ImageUrl('https://example.com/reference.png')

    await model.generate('edit this image', images=[image_url])

    download_mock.assert_awaited_once_with(image_url, data_format='bytes')
    assert openai_mock_client.images.edit.await_args.kwargs['image'] == [('image-0.webp', b'downloaded', 'image/webp')]


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize(
    ('uploaded_file', 'error_message'),
    [
        (
            UploadedFile(file_id='file-openai', provider_name='openai', media_type='image/png'),
            'requires file content.*does not accept `UploadedFile.file_id`',
        ),
        (
            UploadedFile(file_id='file-anthropic', provider_name='anthropic', media_type='image/png'),
            "provider_name='anthropic'.*Expected `provider_name` to be `'openai'`",
        ),
    ],
)
async def test_openai_image_edit_rejects_uploaded_file(
    uploaded_file: UploadedFile, error_message: str, openai_mock_client: AsyncMock
):
    provider = OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client))
    model = OpenAIImageGenerationModel('gpt-image-1', provider=provider)

    with pytest.raises(UserError, match=error_message):
        await model.generate('edit this image', images=[uploaded_file])

    openai_mock_client.images.generate.assert_not_awaited()
    openai_mock_client.images.edit.assert_not_awaited()


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_image_edit_rejects_unsupported_image_format(openai_mock_client: AsyncMock):
    provider = OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client))
    model = OpenAIImageGenerationModel('gpt-image-1', provider=provider)

    with pytest.raises(UserError, match=r'only supports PNG, JPEG, or WebP.*image/gif'):
        await model.generate('edit this image', images=[BinaryImage(data=b'gif', media_type='image/gif')])

    openai_mock_client.images.edit.assert_not_awaited()


_OPENAI_IMAGE_STATUS_ERRORS: list[ParameterSet] = [
    pytest.param(
        429,
        {'retry-after': '7'},
        {'message': 'Rate limit reached', 'type': 'requests', 'code': 'rate_limit_exceeded'},
        ModelRateLimitError,
        7.0,
        id='rate-limit',
    ),
    pytest.param(
        429,
        None,
        {'message': 'You exceeded your current quota', 'type': 'insufficient_quota', 'code': 'insufficient_quota'},
        ModelQuotaExceededError,
        None,
        id='quota',
    ),
    pytest.param(
        503,
        None,
        {'message': 'Service Unavailable', 'type': 'server_error', 'code': None},
        ModelUnavailableError,
        None,
        id='unavailable',
    ),
    pytest.param(
        503,
        {'retry-after': '2'},
        {
            'message': 'The server is overloaded, please try again later.',
            'type': 'service_unavailable_error',
            'code': 'server_is_overloaded',
        },
        ModelOverloadedError,
        2.0,
        id='overloaded',
    ),
    pytest.param(
        500,
        None,
        {'message': 'The server had an error', 'type': 'server_error', 'code': None},
        ModelServerError,
        None,
        id='server-error',
    ),
    pytest.param(
        401,
        None,
        {'message': 'Incorrect API key provided', 'type': 'invalid_request_error', 'code': 'invalid_api_key'},
        ModelAuthenticationError,
        None,
        id='invalid-api-key',
    ),
    pytest.param(
        401,
        None,
        # An OpenAI-compatible proxy can forward the upstream error in `metadata.raw`; like `openai`, only the error's
        # `message` is classified.
        {
            'message': 'Incorrect API key provided',
            'type': 'invalid_request_error',
            'code': 'invalid_api_key',
            'metadata': {'raw': "This model's maximum context length is 8192 tokens."},
        },
        ModelAuthenticationError,
        None,
        id='invalid-api-key-metadata-raw-context-window',
    ),
    pytest.param(
        403,
        None,
        {
            'message': 'Your organization must be verified to use the model gpt-image-1',
            'type': 'invalid_request_error',
            'code': None,
        },
        ModelAuthenticationError,
        None,
        id='organization-not-verified',
    ),
    pytest.param(
        404,
        None,
        {'message': 'The model does not exist', 'type': 'invalid_request_error', 'code': 'model_not_found'},
        ModelNotFoundError,
        None,
        id='model-not-found',
    ),
    pytest.param(
        400,
        None,
        {
            'message': "Invalid value: '7x7'. Supported values are: '1024x1024'",
            'type': 'invalid_request_error',
            'code': 'invalid_value',
        },
        ModelRequestRejectedError,
        None,
        id='invalid-value',
    ),
    pytest.param(
        409,
        None,
        {'message': 'conflict', 'type': 'invalid_request_error', 'code': None},
        None,
        None,
        id='no-category',
    ),
]
"""OpenAI image API error statuses, fixed from OpenAI's documented error format, and the category each raises."""


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize('edit', [False, True], ids=['generate', 'edit'])
@pytest.mark.parametrize(
    ('status_code', 'headers', 'error', 'expected_error', 'expected_retry_after'), _OPENAI_IMAGE_STATUS_ERRORS
)
async def test_openai_image_generation_status_error(
    status_code: int,
    headers: dict[str, str] | None,
    error: dict[str, object],
    expected_error: type[
        ModelRateLimitError
        | ModelQuotaExceededError
        | ModelUnavailableError
        | ModelServerError
        | ModelRequestRejectedError
    ]
    | None,
    expected_retry_after: float | None,
    edit: bool,
):
    """An OpenAI error status surfaces as its `ModelHTTPError` category on both endpoints, as it does from embeddings.

    Driven through the real `AsyncOpenAI` over a mock transport, so the SDK unwraps the `error` envelope that
    `provider_error_code` and `provider_error_type` come from. `max_retries=0` keeps the SDK from waiting out the
    `retry-after`. Not a VCR test because most of these statuses cannot be provoked on demand, and a rate limit's wait
    depends on the org's live usage; the responses are fixed from OpenAI's documented error format instead.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status_code, headers=headers, json={'error': error}, request=request)

    client = AsyncOpenAI(
        api_key='test',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle_request)),
    )
    model = OpenAIImageGenerationModel('gpt-image-1', provider=OpenAIProvider(openai_client=client))
    images = [BinaryImage(data=TINY_PNG, media_type='image/png')] if edit else None

    with pytest.raises(ModelHTTPError) as exc_info:
        await model.generate('tiny robot', images=images)

    assert type(exc_info.value) is type(
        ModelHTTPError.for_category(expected_error, status_code=status_code, model_name='gpt-image-1')
    )
    assert exc_info.value.status_code == status_code
    assert exc_info.value.body == error
    assert exc_info.value.provider_error_code == error['code']
    assert exc_info.value.provider_error_type == error['type']
    assert exc_info.value.retry_after == expected_retry_after
    assert isinstance(exc_info.value.__cause__, APIStatusError)


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize('edit', [False, True], ids=['generate', 'edit'])
@pytest.mark.parametrize(
    ('status_code', 'headers', 'error', 'expected_error', 'expected_retry_after'), _OPENAI_IMAGE_STATUS_ERRORS
)
async def test_openai_image_generation_gave_up_status_error(
    status_code: int,
    headers: dict[str, str] | None,
    error: dict[str, object],
    expected_error: type[
        ModelRateLimitError
        | ModelQuotaExceededError
        | ModelUnavailableError
        | ModelServerError
        | ModelRequestRejectedError
    ]
    | None,
    expected_retry_after: float | None,
    edit: bool,
):
    """A status a retrying transport gave up on surfaces as the category `openai` raises for it, on both endpoints.

    The error has the same `provider_error_code`, `provider_error_type` and `retry_after`; its `body` is the whole
    response body, whose `error` envelope `openai` unwraps. Not a VCR test: the transport raises `HTTPStatusError`
    itself, so there is no response to record.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status_code, headers=headers, json={'error': error}, request=request)

    client = AsyncOpenAI(
        api_key='test',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(gave_up_on(handle_request))),
    )
    model = OpenAIImageGenerationModel('gpt-image-1', provider=OpenAIProvider(openai_client=client))
    images = [BinaryImage(data=TINY_PNG, media_type='image/png')] if edit else None

    with pytest.raises(ModelHTTPError) as exc_info:
        await model.generate('tiny robot', images=images)

    assert type(exc_info.value) is type(
        ModelHTTPError.for_category(expected_error, status_code=status_code, model_name='gpt-image-1')
    )
    assert exc_info.value.status_code == status_code
    assert exc_info.value.body == {'error': error}
    assert exc_info.value.provider_error_code == error['code']
    assert exc_info.value.provider_error_type == error['type']
    assert exc_info.value.retry_after == expected_retry_after
    assert isinstance(exc_info.value.__cause__, httpx2.HTTPStatusError)


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize('edit', [False, True], ids=['generate', 'edit'])
@pytest.mark.parametrize(
    ('transport_error', 'expected', 'phase'),
    [
        pytest.param(httpx2.ConnectError, ModelConnectionError, 'connect', id='connect'),
        pytest.param(httpx2.ReadTimeout, ModelTimeoutError, 'read', id='timeout'),
    ],
)
async def test_openai_image_generation_transport_error(
    transport_error: type[httpx2.TransportError], expected: type[ModelConnectionError], phase: str, edit: bool
):
    """A connection failure or timeout surfaces as its pydantic-ai category on both endpoints, as from embeddings.

    Not a VCR test: the transport raises before any response exists, so there is no response to record.
    """

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        raise transport_error('failed', request=request)

    client = AsyncOpenAI(
        api_key='test',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle_request)),
    )
    model = OpenAIImageGenerationModel('gpt-image-1', provider=OpenAIProvider(openai_client=client))
    images = [BinaryImage(data=TINY_PNG, media_type='image/png')] if edit else None

    with pytest.raises(ModelConnectionError) as exc_info:
        await model.generate('tiny robot', images=images)

    assert type(exc_info.value) is expected
    assert exc_info.value.phase == phase
    assert isinstance(exc_info.value.__cause__, APIConnectionError)


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
@pytest.mark.parametrize('gave_up', [False, True], ids=['sdk', 'gave-up'])
async def test_openai_image_generation_moderation_blocked(gave_up: bool):
    """A `moderation_blocked` 400 keeps its structured body and is never auto-retried.

    OpenAI returns HTTP 400 with an `error` object whose `code` is `moderation_blocked`, carrying a
    `moderation_details` object (`moderation_stage`, `categories`). The SDK unwraps that envelope when it
    builds `APIStatusError`, so what the wrapper branches on — and preserves for the caller — is the inner
    object, not the wire's outer `error` key. The structure must survive as data so callers can inspect the
    categories rather than parse a string. A moderation block reflects the prompt, so retrying the identical
    request is wrong; we assert a single attempt.

    See https://developers.openai.com/api/docs/guides/image-generation#content-moderation.

    Driven through the real `AsyncOpenAI` over a mock transport so the SDK builds the exception, which is
    what pins the unwrapped shape. Not a VCR test because provoking a real block means committing a
    policy-violating prompt to the repository, which the recorded request body would carry verbatim. The
    response is fixed from OpenAI's documented error format instead.

    A retrying transport that gave up on the 400 raises it before `openai` sees it; the error object is unwrapped from
    its body the same way.
    """
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            400,
            json={
                'error': {
                    'code': 'moderation_blocked',
                    'type': 'image_generation_user_error',
                    'message': 'Your request was rejected as a result of our safety system.',
                    'moderation_details': {'moderation_stage': 'input', 'categories': ['violence', 'self-harm']},
                }
            },
            request=request,
        )

    http_client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(gave_up_on(handle_request) if gave_up else handle_request)
    )
    openai_client = AsyncOpenAI(api_key='test-api-key', base_url='https://example.com/v1', http_client=http_client)
    model = OpenAIImageGenerationModel('gpt-image-1', provider=OpenAIProvider(openai_client=openai_client))

    try:
        with pytest.raises(ContentFilterError) as exc_info:
            await model.generate('a blocked prompt')
    finally:
        await http_client.aclose()

    assert json.loads(exc_info.value.body or '') == snapshot(
        {
            'code': 'moderation_blocked',
            'type': 'image_generation_user_error',
            'message': 'Your request was rejected as a result of our safety system.',
            'moderation_details': {'moderation_stage': 'input', 'categories': ['violence', 'self-harm']},
        }
    )
    assert len(requests) == 1


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_image_generation_does_not_override_timeout(openai_mock_client: AsyncMock):
    """The adapter never smuggles its own request timeout into the OpenAI SDK call.

    Generations run 30-130s against a ~180s infra ceiling, and users configure timeouts on the client they
    pass in. Injecting a per-request `timeout` would silently override the user's client and truncate long
    generations, so the contract is: we forward no `timeout` for either generate or edit.

    See https://developers.openai.com/api/docs/api-reference/images/create.
    """
    openai_mock_client.images.generate.return_value = _openai_png_response()
    openai_mock_client.images.edit.return_value = _openai_png_response()
    model = OpenAIImageGenerationModel(
        'gpt-image-1', provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client))
    )

    await model.generate('a robot')
    assert 'timeout' not in openai_mock_client.images.generate.await_args.kwargs

    await model.generate('edit this', images=[BinaryImage(data=TINY_PNG, media_type='image/png')])
    assert 'timeout' not in openai_mock_client.images.edit.await_args.kwargs


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_image_generation_tolerates_unknown_response_fields():
    """Unknown top-level and per-image response fields are tolerated (SDK forward compat).

    Providers add response fields without notice; the wrapper must parse successfully and still return the
    images rather than choking on fields it doesn't model. Recorded through the real SDK over a mock
    transport so the SDK's own (extra-allowing) parsing is exercised, not a hand-built response object.
    """
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                'created': 123,
                'output_format': 'png',
                'data': [{'b64_json': base64.b64encode(TINY_PNG).decode(), 'unexpected_image_field': 'ignored'}],
                'unexpected_top_level_field': {'nested': True},
            },
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle_request))
    openai_client = AsyncOpenAI(api_key='test-api-key', base_url='https://example.com/v1', http_client=http_client)
    model = OpenAIImageGenerationModel('gpt-image-1', provider=OpenAIProvider(openai_client=openai_client))

    try:
        result = await model.generate('a robot')
    finally:
        await http_client.aclose()

    assert len(requests) == 1
    assert result.images[0].content == BinaryImage(data=TINY_PNG, media_type='image/png')


@pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')
async def test_openai_image_generation_supported_settings_emit_no_warning(openai_mock_client: AsyncMock):
    """A fully-supported settings combination emits no warning.

    Over-warning erodes the signal of the warning channel; warnings are reserved for settings a request
    genuinely ignores or overrides. Every setting here is supported by `gpt-image-1` generation, so the call
    must be silent — the suite's `filterwarnings = ["error"]` is what fails this test if it is not.
    """
    openai_mock_client.images.generate.return_value = _openai_png_response()
    model = OpenAIImageGenerationModel(
        'gpt-image-1', provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, openai_mock_client))
    )
    settings = OpenAIImageGenerationSettings(
        openai_n=1,
        openai_size='1024x1024',
        openai_quality='high',
        openai_background='opaque',
        openai_moderation='low',
        openai_output_format='png',
    )

    await model.generate('a robot', settings=settings)


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation(capfire: CaptureLogfire):
    reference_url = 'https://example.com/private-reference.png'
    provider_file_id = 'private-provider-file-id'
    generator = ImageGenerator(TestImageGenerationModel(), instrument=True)
    await generator.generate(
        'tiny robot',
        images=[
            ImageUrl(reference_url),
            BinaryImage(data=TINY_PNG, media_type='image/png'),
            UploadedFile(file_id=provider_file_id, provider_name='openai', media_type='image/png'),
        ],
        settings={
            'dimensions': (1024, 1024),
            'extra_headers': {'authorization': 'Bearer test'},
            'extra_body': {'application_data': 'test'},
        },
    )

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'image_generation' in span['name'])

    assert span == snapshot(
        {
            'name': 'image_generation test',
            'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
            'parent': None,
            'start_time': IsInt(),
            'end_time': IsInt(),
            'attributes': {
                'gen_ai.operation.name': 'image_generation',
                'gen_ai.output.type': 'image',
                'gen_ai.provider.name': 'test',
                'gen_ai.request.model': 'test',
                'prompt_length': 10,
                'input_image_count': 3,
                'image_generation_settings': {'dimensions': [1024, 1024]},
                'prompt': 'tiny robot',
                'logfire.json_schema': {
                    'type': 'object',
                    'properties': {
                        'prompt_length': {'type': 'integer'},
                        'input_image_count': {'type': 'integer'},
                        'image_generation_settings': {'type': 'object'},
                        'image_count': {'type': 'integer'},
                        'prompt': {'type': 'string'},
                    },
                },
                'logfire.span_type': 'span',
                'logfire.msg': 'image_generation test',
                'gen_ai.usage.input_tokens': 2,
                'gen_ai.response.model': 'test',
                'image_count': 1,
                'image.0.output_format': 'png',
                'image.0.media_type': 'image/png',
                'gen_ai.response.id': IsStr(),
            },
        }
    )
    # The generated bytes must never reach the span. Assert against what this model actually
    # returns — a constant from another provider's fixtures would pass no matter what we emit.
    assert base64.b64encode(TINY_PNG).decode() not in str(span)
    assert reference_url not in str(span)
    assert provider_file_id not in str(span)
    assert 'operation.cost' not in span['attributes']

    metrics = capfire.get_collected_metrics()
    assert [metric['name'] for metric in metrics] == ['gen_ai.client.token.usage']
    data_points = metrics[0]['data']['data_points']
    assert len(data_points) == 1
    assert data_points[0]['attributes'] == {
        'gen_ai.provider.name': 'test',
        'gen_ai.operation.name': 'image_generation',
        'gen_ai.request.model': 'test',
        'gen_ai.response.model': 'test',
        'gen_ai.token.type': 'input',
    }
    assert data_points[0]['sum'] == 2


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation_omits_empty_recorded_settings(capfire: CaptureLogfire):
    generator = ImageGenerator(
        TestImageGenerationModel(),
        instrument=InstrumentationSettings(include_model_request_parameters=True),
    )
    await generator.generate(
        'tiny robot',
        settings={
            'extra_headers': {'authorization': 'Bearer test'},
            'extra_body': {'application_data': 'test'},
        },
    )

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'image_generation' in span['name'])
    assert 'image_generation_settings' not in span['attributes']


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_instrumentation_never_records_the_google_image_config(capfire: CaptureLogfire):
    """`google_image_config` passes a raw dict through to the provider's request, so it's never recorded.

    Not a VCR test: the in-memory `TestImageGenerationModel` makes no request, and the test reads the exported span.
    """
    generator = ImageGenerator(TestImageGenerationModel(), instrument=InstrumentationSettings(include_content=True))
    settings: GoogleImageGenerationSettings = {'google_image_config': {'aspect_ratio': '16:9'}}
    await generator.generate('tiny robot', settings=settings)

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'image_generation' in span['name'])
    assert 'image_generation_settings' not in span['attributes']
    assert '16:9' not in json.dumps(span['attributes'])


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
@pytest.mark.parametrize('include_model_request_parameters', [True, False])
@pytest.mark.parametrize('include_content', [True, False])
async def test_instrumentation_records_settings_only_with_include_content(
    capfire: CaptureLogfire, include_content: bool, include_model_request_parameters: bool
):
    """A provider setting can carry prompt text, so the settings dict is recorded only with `include_content`.

    Image generation also keeps its `include_model_request_parameters` gate, so the dict needs both flags.

    Not a VCR test: the in-memory `TestImageGenerationModel` makes no request, and the test reads the exported span.
    """
    generator = ImageGenerator(
        TestImageGenerationModel(),
        instrument=InstrumentationSettings(
            include_content=include_content, include_model_request_parameters=include_model_request_parameters
        ),
    )
    settings: CloudflareImageGenerationSettings = {'cloudflare_negative_prompt': 'no robots with red eyes'}
    await generator.generate('tiny robot', settings=settings)

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'image_generation' in span['name'])
    if include_content and include_model_request_parameters:
        assert span['attributes']['image_generation_settings'] == {
            'cloudflare_negative_prompt': 'no robots with red eyes'
        }
    else:
        assert 'image_generation_settings' not in span['attributes']
        assert 'no robots' not in json.dumps(span['attributes'])


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
async def test_instrumentation_records_operational_settings_with_or_without_content(
    capfire: CaptureLogfire, include_content: bool
):
    """An operational setting carries no content, so its `pydantic_ai.request.*` attribute is on the span either way.

    `ImageGenerationSettings` declares no operational setting yet, but the span records one a provider's settings pass.

    Not a VCR test: the in-memory `TestImageGenerationModel` makes no request, and the test reads the exported span.
    """
    generator = ImageGenerator(
        TestImageGenerationModel(), instrument=InstrumentationSettings(include_content=include_content)
    )
    settings = cast(ImageGenerationSettings, {'timeout': 30.0, 'languages': ['en', 'zh-Hans']})
    await generator.generate('tiny robot', settings=settings)

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'image_generation' in span['name'])
    assert span['attributes']['pydantic_ai.request.timeout'] == 30.0
    assert list(span['attributes']['pydantic_ai.request.languages']) == ['en', 'zh-Hans']


@pytest.mark.parametrize(
    'base_url,expected',
    [
        pytest.param('relative/path', {}, id='no_authority'),
        pytest.param('https://example.com/v1', {'server.address': 'example.com'}, id='default_port'),
        pytest.param(
            'https://example.com:8443/v1',
            {'server.address': 'example.com', 'server.port': 8443},
            id='explicit_port',
        ),
        pytest.param('https://example.com:notaport/v1', {}, id='malformed_port'),
    ],
)
def test_instrumentation_server_attributes_tolerate_any_base_url(
    base_url: str, expected: dict[str, str | int], monkeypatch: pytest.MonkeyPatch
):
    """A `base_url` whose authority cannot be interpreted omits the server attributes.

    `ImageGenerationModel.base_url` is an overridable property returning an arbitrary string, and
    `urlparse` defers authority validation to `hostname`/`port`, so a non-numeric port parses fine
    and only raises when the port is read.

    This is the only case-by-case pin on `_instrumentation.server_attributes`, which the embedding
    and chat-model instrumentation share, so deleting it uncovers their authority handling too.
    """
    model = TestImageGenerationModel()
    monkeypatch.setattr(type(model), 'base_url', property(lambda _: base_url))

    assert InstrumentedImageGenerationModel.model_attributes(model) == {
        'gen_ai.provider.name': 'test',
        'gen_ai.request.model': 'test',
        **expected,
    }


async def test_instrumentation_does_not_abort_generation_on_malformed_base_url(monkeypatch: pytest.MonkeyPatch):
    """Attributes are best-effort telemetry, so an uninterpretable `base_url` must not fail the request."""
    model = TestImageGenerationModel()
    monkeypatch.setattr(type(model), 'base_url', property(lambda _: 'https://example.com:notaport/v1'))
    generator = ImageGenerator(model, instrument=True)

    result = await generator.generate('tiny robot')

    assert [image.content.media_type for image in result.images] == ['image/png']


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation_records_complete_response_metrics(
    capfire: CaptureLogfire, monkeypatch: pytest.MonkeyPatch
):
    wrapped = TestImageGenerationModel()
    result = ImageGenerationResult(
        images=[
            GeneratedImage(
                content=BinaryImage(data=TINY_PNG, media_type='image/png'),
                output_format='png',
            )
        ],
        prompt='tiny robot',
        model_name='response-model',
        provider_name='test',
        usage=RequestUsage(output_tokens=3),
    )
    monkeypatch.setattr(wrapped, 'generate', AsyncMock(return_value=result))
    monkeypatch.setattr(type(wrapped), 'base_url', property(lambda _: 'https://example.com/v1'))
    model = InstrumentedImageGenerationModel(wrapped)
    price = cast(PriceCalculation, SimpleNamespace(total_price=Decimal('0.25')))
    monkeypatch.setattr('pydantic_ai.images.instrumented.best_effort_price', MagicMock(return_value=price))

    await model.generate('tiny robot')

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'image_generation' in span['name'])
    # Snapshotted whole so the absent `gen_ai.response.id` — the result carries no provider id — is
    # expressed by the payload, and a new attribute cannot slip in unnoticed.
    assert span['attributes'] == snapshot(
        {
            'gen_ai.operation.name': 'image_generation',
            'gen_ai.output.type': 'image',
            'gen_ai.provider.name': 'test',
            'gen_ai.request.model': 'test',
            'server.address': 'example.com',
            'prompt_length': 10,
            'input_image_count': 0,
            'prompt': 'tiny robot',
            'logfire.json_schema': {
                'type': 'object',
                'properties': {
                    'prompt_length': {'type': 'integer'},
                    'input_image_count': {'type': 'integer'},
                    'image_count': {'type': 'integer'},
                    'prompt': {'type': 'string'},
                },
            },
            'logfire.span_type': 'span',
            'logfire.msg': 'image_generation test',
            'gen_ai.usage.output_tokens': 3,
            'gen_ai.response.model': 'response-model',
            'image_count': 1,
            'image.0.output_format': 'png',
            'image.0.media_type': 'image/png',
            'operation.cost': 0.25,
        }
    )

    metrics = capfire.get_collected_metrics()
    assert [metric['name'] for metric in metrics] == [
        'gen_ai.client.token.usage',
        'operation.cost',
    ]
    assert metrics[0]['data']['data_points'][0]['attributes']['gen_ai.token.type'] == 'output'
    assert metrics[0]['data']['data_points'][0]['sum'] == 3
    assert metrics[1]['data']['data_points'][0]['sum'] == 0.25

    sparse_result = ImageGenerationResult(
        images=[GeneratedImage(content=BinaryImage(data=TINY_PNG, media_type='image/png'))],
        prompt='tiny robot',
        model_name='response-model',
        provider_name='test',
    )
    sparse_attributes = model._response_attributes(  # pyright: ignore[reportPrivateUsage]
        sparse_result, 'response-model', None
    )
    assert 'image.0.output_format' not in sparse_attributes

    with model._instrument('unfinished request', [], None):  # pyright: ignore[reportPrivateUsage]
        pass


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation_does_not_record_metrics_when_generation_fails(capfire: CaptureLogfire):
    wrapped = TestImageGenerationModel()
    wrapped.generate = AsyncMock(side_effect=RuntimeError('generation failed'))
    model = InstrumentedImageGenerationModel(wrapped)

    with pytest.raises(RuntimeError, match='generation failed'):
        await model.generate('tiny robot')

    assert capfire.metrics_reader.get_metrics_data() is None


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrument_all(capfire: CaptureLogfire):
    generator = ImageGenerator(TestImageGenerationModel())
    ImageGenerator.instrument_all()
    try:
        await generator.generate('instrumented globally')
    finally:
        ImageGenerator.instrument_all(False)

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    image_generation_spans = [span for span in spans if 'image_generation' in span['name']]
    assert len(image_generation_spans) == 1
    assert image_generation_spans[0]['attributes']['input_image_count'] == 0
    assert image_generation_spans[0]['attributes']['prompt'] == 'instrumented globally'

    await generator.generate('not instrumented globally')
    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    assert len([span for span in spans if 'image_generation' in span['name']]) == 1


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation_respects_content_and_request_parameter_flags(capfire: CaptureLogfire):
    generator = ImageGenerator(
        TestImageGenerationModel(),
        instrument=InstrumentationSettings(
            include_content=False,
            include_binary_content=False,
            include_model_request_parameters=False,
        ),
    )
    await generator.generate('tiny robot', settings={'dimensions': (1024, 1024)})

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'image_generation' in span['name'])
    # Snapshotted whole because every assertion here is about what the flags keep OUT: neither `prompt`
    # nor `image_generation_settings` may appear, in the attributes or in the JSON schema.
    assert span['attributes'] == snapshot(
        {
            'gen_ai.operation.name': 'image_generation',
            'gen_ai.output.type': 'image',
            'gen_ai.provider.name': 'test',
            'gen_ai.request.model': 'test',
            'prompt_length': 10,
            'input_image_count': 0,
            'logfire.json_schema': {
                'type': 'object',
                'properties': {
                    'prompt_length': {'type': 'integer'},
                    'input_image_count': {'type': 'integer'},
                    'image_count': {'type': 'integer'},
                },
            },
            'logfire.span_type': 'span',
            'logfire.msg': 'image_generation test',
            'gen_ai.usage.input_tokens': 2,
            'gen_ai.response.model': 'test',
            'image_count': 1,
            'image.0.output_format': 'png',
            'image.0.media_type': 'image/png',
            'gen_ai.response.id': IsStr(),
        }
    )
    assert 'data' not in str(span)


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
async def test_instrumentation_exception_honors_include_content(capfire: CaptureLogfire, include_content: bool):
    """A failing image generation follows `include_content` like the agent's spans do.

    A provider error carries its response body in the exception message, so the exception event and
    the ERROR status description on the image generation span are withheld when content capture is off.
    """

    class FailingImageGenerationModel(TestImageGenerationModel):
        async def generate(
            self,
            prompt: str,
            *,
            images: Sequence[ImageGenerationInput] | None = None,
            settings: ImageGenerationSettings | None = None,
        ) -> ImageGenerationResult:
            raise ModelHTTPError(status_code=400, model_name='failing', body='invalid prompt: image-secret')

    generator = ImageGenerator(
        FailingImageGenerationModel(), instrument=InstrumentationSettings(include_content=include_content)
    )
    with pytest.raises(ModelHTTPError):
        await generator.generate('a robot')

    [span] = [span for span in capfire.exporter.exported_spans if span.status.status_code is StatusCode.ERROR]
    [event] = [event for event in span.events if event.name == 'exception']
    attributes = dict(event.attributes or {})
    assert attributes['exception.type'] == 'pydantic_ai.exceptions.ModelHTTPError'
    assert attributes['exception.escaped'] == 'False'
    if include_content:
        assert {'exception.message', 'exception.stacktrace'} <= set(attributes)
        assert 'image-secret' in str(attributes['exception.message'])
        assert span.status.description is not None
    else:
        assert set(attributes) == {'exception.type', 'exception.escaped'}
        assert span.status.description is None
        assert 'image-secret' not in str(capfire.exporter.exported_spans)


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize('edit', [False, True], ids=['generate', 'edit'])
async def test_openai_image_generation_non_json_response_body_raises_model_api_error(edit: bool):
    """A 200 response body that can't be decoded as JSON surfaces as `ModelAPIError`, not the raw decode error.

    A mock transport stands in for a cassette because no real provider returns such a body on demand.
    https://github.com/pydantic/pydantic-ai/issues/9340
    """

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b'   ', headers={'content-type': 'application/json'})

    async with AsyncOpenAI(
        api_key='test',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    ) as client:
        model = OpenAIImageGenerationModel('gpt-image-1', provider=OpenAIProvider(openai_client=client))
        images = [BinaryImage(data=TINY_PNG, media_type='image/png')] if edit else None
        with pytest.raises(ModelAPIError) as exc_info:
            await model.generate('tiny robot', images=images)

    assert isinstance(exc_info.value.__cause__, json.JSONDecodeError)
    assert exc_info.value.message.startswith('Failed to decode response as JSON')


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize('edit', [False, True], ids=['generate', 'edit'])
async def test_openai_image_generation_text_plain_response_body_raises_model_api_error(edit: bool):
    """A 200 response with a `text/plain` body, which the SDK returns as a `str`, raises `ModelAPIError`.

    A mock transport stands in for a cassette because no real provider returns such a body on demand.
    https://github.com/pydantic/pydantic-ai/issues/9579
    """

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b'upstream connect error', headers={'content-type': 'text/plain'})

    async with AsyncOpenAI(
        api_key='test',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    ) as client:
        model = OpenAIImageGenerationModel('gpt-image-1', provider=OpenAIProvider(openai_client=client))
        images = [BinaryImage(data=TINY_PNG, media_type='image/png')] if edit else None
        with pytest.raises(ModelAPIError) as exc_info:
            await model.generate('tiny robot', images=images)

    assert type(exc_info.value) is ModelAPIError
    assert exc_info.value.message == snapshot("Expected a JSON response, got: 'upstream connect error'")


@pytest.mark.skipif(not google_imports_successful(), reason='Google Gen AI SDK not installed')
async def test_google_image_generation_non_json_response_body_raises_model_api_error():
    """A 200 response body that can't be decoded as JSON surfaces as `ModelAPIError`, not the raw decode error.

    A mock transport stands in for a cassette because no real provider returns such a body on demand.
    https://github.com/pydantic/pydantic-ai/issues/9340
    """

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b'   ', headers={'content-type': 'application/json'})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = GoogleProvider(api_key='test-key', http_client=http_client, base_url='http://localhost')
        model = GoogleImageGenerationModel('gemini-2.5-flash-image', provider=provider)
        with pytest.raises(ModelAPIError) as exc_info:
            await model.generate('tiny robot')

    assert isinstance(exc_info.value.__cause__, json.JSONDecodeError)
    assert exc_info.value.message.startswith('Failed to decode response as JSON')


# Cloudflare Workers AI: recorded native image families and their request formats.


@pytest.fixture
def cloudflare_provider(request_capture: RequestCapture) -> CloudflareProvider:
    return CloudflareProvider(
        api_key=os.getenv('CLOUDFLARE_API_TOKEN', 'test-token'),
        account_id=os.getenv('CLOUDFLARE_ACCOUNT_ID', 'test-account'),
        # Image requests go out on this client, not through the OpenAI SDK, so its timeout applies, and a
        # live generation outlasts httpx's 5-second default.
        http_client=request_capture.http_client(timeout=120),
    )


@dataclass
class CloudflareGenerateCase:
    model_name: str
    settings: ImageGenerationSettings
    prompt: str
    multipart: bool
    raw_fragments: tuple[bytes, ...]
    media_type: str


CLOUDFLARE_GENERATE_CASES = [
    CloudflareGenerateCase(
        model_name='@cf/black-forest-labs/flux-1-schnell',
        settings={},
        prompt='A simple blue circle on a white background.',
        multipart=False,
        raw_fragments=(),
        media_type='image/jpeg',
    ),
    CloudflareGenerateCase(
        model_name='@cf/black-forest-labs/flux-2-klein-4b',
        settings={'dimensions': (256, 256)},
        prompt='A simple blue circle on a white background.',
        multipart=True,
        raw_fragments=(b'name="prompt"', b'name="width"'),
        media_type='image/jpeg',
    ),
    CloudflareGenerateCase(
        model_name='@cf/leonardo/lucid-origin',
        settings={'dimensions': (256, 256)},
        prompt='A scenic landscape with rolling green hills and a clear blue sky.',
        multipart=False,
        raw_fragments=(),
        media_type='image/jpeg',
    ),
    CloudflareGenerateCase(
        model_name='@cf/leonardo/phoenix-1.0',
        settings={'dimensions': (256, 256)},
        prompt='A scenic landscape with rolling green hills and a clear blue sky.',
        multipart=False,
        raw_fragments=(),
        media_type='image/jpeg',
    ),
    CloudflareGenerateCase(
        model_name='@cf/stabilityai/stable-diffusion-xl-base-1.0',
        settings={'dimensions': (256, 256)},
        prompt='A simple blue circle on a white background.',
        multipart=False,
        raw_fragments=(),
        media_type='image/png',
    ),
]


@pytest.mark.vcr
@pytest.mark.parametrize('case', CLOUDFLARE_GENERATE_CASES, ids=lambda case: case.model_name)
async def test_cloudflare_generate(
    case: CloudflareGenerateCase, cloudflare_provider: CloudflareProvider, request_capture: RequestCapture
):
    model = infer_image_generation_model(
        f'cloudflare:{case.model_name}', provider_factory=lambda _: cloudflare_provider
    )
    assert isinstance(model, CloudflareImageGenerationModel)
    result = await ImageGenerator(model).generate(case.prompt, settings=case.settings)
    assert result.image.media_type == case.media_type
    assert result.image.data
    assert result.model_name == case.model_name
    assert result.provider_name == 'cloudflare'
    if case.multipart:
        assert request_capture.headers[-1]['content-type'].startswith('multipart/form-data; boundary=')
        for fragment in case.raw_fragments:
            assert fragment in request_capture.raw_bodies[-1]
    else:
        assert request_capture.body()['prompt'] == case.prompt


@pytest.mark.vcr
async def test_cloudflare_edit(
    cloudflare_provider: CloudflareProvider,
    request_capture: RequestCapture,
    image_content: BinaryImage,
):
    model = CloudflareImageGenerationModel('@cf/black-forest-labs/flux-2-klein-4b', provider=cloudflare_provider)
    result = await ImageGenerator(model).generate(
        'Paint the fruit in watercolor.', images=[image_content], settings={'dimensions': (256, 256)}
    )
    assert result.image.data
    assert result.image.media_type == 'image/jpeg'
    assert b'name="input_image_0"' in request_capture.raw_bodies[-1]


# Cloudflare unit tests: synthetic malformed images, errors and request overrides cannot be obtained reliably with VCR.

CLOUDFLARE_PNG = b'\x89PNG\r\n\x1a\nimage-data'


@pytest.mark.parametrize('multipart', [False, True])
async def test_cloudflare_native_image_settings(multipart: bool):
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        request.read()
        requests.append(request)
        return httpx2.Response(
            200,
            json={'result': {'image': base64.b64encode(CLOUDFLARE_PNG).decode()}},
            headers={'cf-ai-req-id': 'image-id'},
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        model = CloudflareImageGenerationModel(
            '@cf/black-forest-labs/flux-2-dev' if multipart else '@cf/leonardo/lucid-origin',
            provider=CloudflareProvider(api_key='token', account_id='account', http_client=client),
        )
        settings: CloudflareImageGenerationSettings = {
            'dimensions': (512, 512),
            'cloudflare_steps': 8,
            'cloudflare_seed': 0,
            'cloudflare_guidance': 2.0,
            'cloudflare_negative_prompt': 'blur',
            'extra_headers': {'authorization': 'Bearer override'},
            'extra_body': {'prompt': 'overridden'},
        }
        result = await model.generate('Original prompt', settings=settings)
        assert result.provider_response_id == 'image-id'
        assert result.image.data == CLOUDFLARE_PNG
        assert result.images[0].output_format == 'png'
        assert requests[0].headers['authorization'] == 'Bearer override'
        assert b'overridden' in requests[0].content
        assert b'num_steps' in requests[0].content if not multipart else b'name="steps"' in requests[0].content


@pytest.mark.parametrize('model_name', ['@cf/black-forest-labs/flux-1-schnell', '@cf/leonardo/lucid-origin'])
async def test_cloudflare_geometry(model_name: str):
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        request.read()
        requests.append(request)
        return httpx2.Response(200, content=CLOUDFLARE_PNG, headers={'content-type': 'image/png'})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        model = CloudflareImageGenerationModel(
            model_name, provider=CloudflareProvider(api_key='token', account_id='account', http_client=client)
        )
        if model_name.endswith('flux-1-schnell'):
            with pytest.raises(UserError, match='aspect_ratio'):
                await model.generate('A landscape', settings={'aspect_ratio': '1:1'})
            with pytest.raises(UserError, match='dimensions'):
                await model.generate('A landscape', settings={'dimensions': (512, 512)})
            assert not requests
        else:
            await model.generate('A landscape', settings={'aspect_ratio': '16:9'})
            assert b'1024' in requests[0].content
            assert b'576' in requests[0].content


@pytest.mark.parametrize(
    'model_name,count', [('@cf/leonardo/lucid-origin', 1), ('@cf/black-forest-labs/flux-2-dev', 5)]
)
async def test_cloudflare_reference_limit(model_name: str, count: int):
    model = CloudflareImageGenerationModel(
        model_name, provider=CloudflareProvider(api_key='token', account_id='account')
    )
    with pytest.raises(UserError, match='reference images'):
        await model.generate('A landscape', images=[BinaryImage(data=CLOUDFLARE_PNG, media_type='image/png')] * count)


async def test_cloudflare_uploaded_reference_rejected():
    model = CloudflareImageGenerationModel(
        '@cf/black-forest-labs/flux-2-dev', provider=CloudflareProvider(api_key='token', account_id='account')
    )
    with pytest.raises(UserError, match='uploaded file IDs'):
        await model.generate(
            'A landscape', images=[UploadedFile(file_id='image-id', provider_name='openai', media_type='image/png')]
        )


@pytest.mark.parametrize('extra_body', [[], {'nested': {'not': 'scalar'}}])
async def test_cloudflare_invalid_image_overrides(extra_body: object):
    model = CloudflareImageGenerationModel(
        '@cf/black-forest-labs/flux-2-dev', provider=CloudflareProvider(api_key='token', account_id='account')
    )
    with pytest.raises(UserError, match=r'extra_body|scalar'):
        await model.generate('A landscape', settings={'extra_body': extra_body})


@pytest.mark.parametrize(
    'body',
    [
        {'result': {}},
        {'result': {'image': 'not base64'}},
        {'result': {'image': ''}},
        {'result': {'image': base64.b64encode(b'not an image').decode()}},
    ],
)
async def test_cloudflare_malformed_image_response(body: dict[str, object]):
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))) as client:
        model = CloudflareImageGenerationModel(
            '@cf/black-forest-labs/flux-1-schnell',
            provider=CloudflareProvider(api_key='token', account_id='account', http_client=client),
        )
        with pytest.raises(UnexpectedModelBehavior, match='Cloudflare'):
            await model.generate('A landscape')


@pytest.mark.parametrize('blocked', [False, True])
async def test_cloudflare_image_api_error(blocked: bool):
    body: dict[str, object] = {
        'errors': [
            {'code': 3030, 'message': 'Input prompt contains NSFW content.' if blocked else 'Invalid image size.'}
        ]
    }
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _: httpx2.Response(400, json=body))) as client:
        model = CloudflareImageGenerationModel(
            '@cf/black-forest-labs/flux-1-schnell',
            provider=CloudflareProvider(api_key='token', account_id='account', http_client=client),
        )
        with pytest.raises(ContentFilterError if blocked else ModelHTTPError):
            await model.generate('A landscape')


async def test_cloudflare_url_reference():
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        request.read()
        requests.append(request)
        return httpx2.Response(200, content=CLOUDFLARE_PNG, headers={'content-type': 'image/png'})

    # The downloader is separately covered against real URLs in shared media tests.
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        model = CloudflareImageGenerationModel(
            '@cf/black-forest-labs/flux-2-klein-4b',
            provider=CloudflareProvider(api_key='token', account_id='account', http_client=client),
        )
        with patch(
            'pydantic_ai.images.cloudflare._download_item',
            AsyncMock(return_value={'data': CLOUDFLARE_PNG, 'data_type': 'image/png'}),
        ):
            await model.generate('A landscape', images=[ImageUrl('https://example.com/image.png')])
        assert b'name="input_image_0"' in requests[0].content
        assert CLOUDFLARE_PNG in requests[0].content


async def test_cloudflare_flux1_steps_sent_as_steps():
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        request.read()
        requests.append(request)
        return httpx2.Response(
            200,
            json={'result': {'image': base64.b64encode(CLOUDFLARE_PNG).decode()}},
            headers={'cf-ai-req-id': 'image-id'},
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        model = CloudflareImageGenerationModel(
            '@cf/black-forest-labs/flux-1-schnell',
            provider=CloudflareProvider(api_key='token', account_id='account', http_client=client),
        )
        settings: CloudflareImageGenerationSettings = {'cloudflare_steps': 8}
        await model.generate('A circle', settings=settings)

    body = json.loads(requests[0].content)
    assert body['steps'] == 8
    assert 'num_steps' not in body


@pytest.mark.parametrize(
    ('url', 'recorded'),
    [
        ('https://user:s3cret@proxy.example/v1/?key=abc', 'https://proxy.example/v1/?key=REDACTED-839e15dc'),
        ('https://proxy.example/v1/', 'https://proxy.example/v1/'),
    ],
)
def test_image_generation_result_records_provider_url_without_credentials(url: str, recorded: str):
    """Unit test: the redaction is shared with `ModelResponse`, whose end-to-end run is covered in
    `test_run_with_credential_in_base_url` in `tests/test_server_state.py`; no recording has a credential in its URL."""
    image = GeneratedImage(content=BinaryImage(data=TINY_PNG, media_type='image/png'))
    result = ImageGenerationResult([image], prompt='a', model_name='m', provider_name='p', provider_url=url)
    assert result.provider_url == recorded
