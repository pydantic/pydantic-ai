"""Vertex-vs-Gemini-API routing, driven by the client's transport rather than the provider name.

Either provider accepts a pre-built `client=` and stores it as-is, so `name` and transport can
disagree in both directions: a Google Cloud client in `GoogleProvider` keeps `name` `'google'`
(#6792), and a Gemini Developer API client in `GoogleCloudProvider` keeps `name` `'google-cloud'`.
`GoogleModel` reads the transport off the client, so both route by where the bytes actually go.

None of these are VCR tests. The routed fields and headers are decided before the request is built,
the cassette serializer does not persist provider request headers, and the default matchers do not
inspect the body — so a recording would replay green through a regression in either direction.
"""

from __future__ import annotations as _annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import httpx2
import pytest
from pytest_mock import MockerFixture

from pydantic_ai import Agent, BinaryImage, UploadedFile
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.exceptions import ModelHTTPError, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    TextPart,
    UploadedFileProviderName,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.native_tools import ImageGenerationTool, WebSearchTool
from pydantic_ai.profiles.google import GoogleModelProfile, GoogleThinkingLevel
from pydantic_ai.tools import ToolDefinition

from ..._inline_snapshot import snapshot
from ...conftest import try_import

with try_import() as imports_successful:
    from google.genai import Client

    from pydantic_ai.models.google import GoogleModel, GoogleModelSettings
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel
    from pydantic_ai.providers import Provider
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='google-genai not installed'),
]


async def test_google_cloud_client_in_google_provider_uses_cloud_service_tier_headers(
    allow_model_requests: None, vertex_client_google_provider: GoogleProvider
) -> None:
    """A Google Cloud client wrapped in `GoogleProvider` gets Cloud service-tier handling (#6792)."""
    m = GoogleModel('gemini-2.5-flash', provider=vertex_client_google_provider)
    assert m.system == 'google'

    _, config = await m._build_content_and_config(  # pyright: ignore[reportPrivateUsage]
        messages=[ModelRequest(parts=[UserPromptPart(content='Hello')])],
        model_settings=GoogleModelSettings(google_cloud_service_tier='pt_only'),
        model_request_parameters=ModelRequestParameters(),
    )

    http_options = config.get('http_options')
    assert http_options is not None
    headers = http_options.get('headers')
    assert headers is not None
    assert headers['X-Vertex-AI-LLM-Request-Type'] == 'dedicated'


async def test_google_cloud_service_tier_is_dropped_on_a_gemini_api_transport(
    allow_model_requests: None, gla_client_google_cloud_provider: GoogleCloudProvider
) -> None:
    """`google_cloud_service_tier` has no Gemini API equivalent, so it is dropped on that transport.

    Newly reachable: a Gemini API client in `GoogleCloudProvider` keeps `system == 'google-cloud'`,
    which used to send Vertex routing headers. Pins that the setting is ignored silently rather than
    raising, and that it does not leak into the Gemini API's own `service_tier` config field.
    """
    m = GoogleModel('gemini-2.5-flash', provider=gla_client_google_cloud_provider)
    assert m.system == 'google-cloud'

    _, config = await m._build_content_and_config(  # pyright: ignore[reportPrivateUsage]
        messages=[ModelRequest(parts=[UserPromptPart(content='Hello')])],
        model_settings=GoogleModelSettings(google_cloud_service_tier='pt_only'),
        model_request_parameters=ModelRequestParameters(),
    )

    http_options = config.get('http_options')
    assert http_options is not None
    headers = http_options.get('headers')
    assert headers is not None
    assert not any(header.startswith('X-Vertex-AI') for header in headers)
    assert 'service_tier' not in config


def test_gemini_api_sets_include_server_side_tool_invocations_on_a_google_cloud_provider(
    gla_client_google_cloud_provider: GoogleCloudProvider,
) -> None:
    """The Gemini Developer API flag is set even when `system` is `'google-cloud'`.

    Newly reachable: a Gemini API client in `GoogleCloudProvider` used to skip the flag because
    `system == 'google-cloud'`. Pins that transport, not name, drives the SET. Twin of
    `test_google_gemini_api_sets_include_server_side_tool_invocations` on the agreeing construction.

    Not a VCR test: the field is decided before the request is sent, and cassette matchers do not
    inspect the body.
    """
    model = GoogleModel('gemini-3-pro-preview', provider=gla_client_google_cloud_provider)
    assert model.system == 'google-cloud'
    params = ModelRequestParameters(function_tools=[ToolDefinition(name='search')], native_tools=[WebSearchTool()])
    _tools, tool_config, _image_config = model._get_tool_config(params, GoogleModelSettings())  # pyright: ignore[reportPrivateUsage]
    assert tool_config is not None
    assert tool_config.get('include_server_side_tool_invocations') is True


async def test_google_cloud_transport_drops_gemini_api_native_tool_parts(
    vertex_client_google_provider: GoogleProvider,
) -> None:
    """Gemini API history's `tool_call`/`tool_response` parts are dropped on a Google Cloud transport.

    Google Cloud has no such parts: the SDK's Vertex converter raises `ValueError` on them, even on the Gemini 3
    models that support tool combination. A Google Cloud client in `GoogleProvider` accepts `'google'` history.
    """
    m = GoogleModel('gemini-3-pro-preview', provider=vertex_client_google_provider)
    assert m.profile.get('google_supports_tool_combination')
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Search the web')]),
        ModelResponse(
            parts=[
                NativeToolCallPart(
                    tool_name=WebSearchTool.kind, args={'queries': ['q']}, tool_call_id='abc', provider_name='google'
                ),
                NativeToolReturnPart(
                    tool_name=WebSearchTool.kind,
                    content={'search_suggestions': '<div></div>'},
                    tool_call_id='abc',
                    provider_name='google',
                ),
                TextPart(content='Found it.'),
            ],
            provider_name='google',
        ),
        ModelRequest(parts=[UserPromptPart(content='Thanks')]),
    ]

    _, contents = await m._map_messages(messages, ModelRequestParameters())  # pyright: ignore[reportPrivateUsage]

    assert contents[1] == {'role': 'model', 'parts': [{'text': 'Found it.'}]}


async def test_count_tokens_forwards_tools_on_a_google_cloud_transport(
    allow_model_requests: None,
    vertex_client_google_provider: GoogleProvider,
    mocker: MockerFixture,
) -> None:
    """Vertex `countTokens` extras follow the client, not `system == 'google'`.

    Twin of `test_google_vertexai_count_tokens_forwards_native_tools` on the agreeing construction.
    Not a VCR test: tools-forwarding is decided before the request is sent.
    """
    m = GoogleModel('gemini-2.5-flash', provider=vertex_client_google_provider)
    assert m.system == 'google'
    fake = mocker.AsyncMock(return_value=SimpleNamespace(total_tokens=1))
    mocker.patch.object(m.client.aio.models, 'count_tokens', fake)

    await m.count_tokens(
        [ModelRequest(parts=[UserPromptPart(content='Hello')])],
        None,
        ModelRequestParameters(native_tools=[WebSearchTool()]),
    )

    config = fake.call_args.kwargs['config']
    assert config.get('tools') == [{'google_search': {}}]


async def test_count_tokens_omits_tools_on_a_gemini_api_transport(
    allow_model_requests: None,
    gla_client_google_cloud_provider: GoogleCloudProvider,
    mocker: MockerFixture,
) -> None:
    """Gemini API `countTokens` does not take Vertex extras, even when `system` is `'google-cloud'`."""
    m = GoogleModel('gemini-2.5-flash', provider=gla_client_google_cloud_provider)
    assert m.system == 'google-cloud'
    fake = mocker.AsyncMock(return_value=SimpleNamespace(total_tokens=1))
    mocker.patch.object(m.client.aio.models, 'count_tokens', fake)

    await m.count_tokens(
        [ModelRequest(parts=[UserPromptPart(content='Hello')])],
        None,
        ModelRequestParameters(native_tools=[WebSearchTool()]),
    )

    config = fake.call_args.kwargs['config']
    assert config.get('tools') is None


GCS_URI = 'gs://bucket/doc.pdf'
FILES_API_URI = 'https://generativelanguage.googleapis.com/v1beta/files/abc'


@dataclass(frozen=True)
class UploadedFileCase:
    """One construction where the provider name and the client's transport disagree."""

    id: str
    provider_fixture: str
    canonical_name: UploadedFileProviderName
    """The name this construction stamps on its own files — also the one used for the rejection."""
    also_accepted: UploadedFileProviderName
    valid_file_id: str
    """A file id the transport can actually serve."""
    rejected_file_id: str
    rejection_match: str


UPLOADED_FILE_CASES = [
    UploadedFileCase(
        id='google_cloud_client_in_google_provider',
        provider_fixture='vertex_client_google_provider',
        canonical_name='google-cloud',
        also_accepted='google',
        valid_file_id=GCS_URI,
        rejected_file_id=FILES_API_URI,
        rejection_match='must use a GCS URI',
    ),
    UploadedFileCase(
        id='gemini_api_client_in_google_cloud_provider',
        provider_fixture='gla_client_google_cloud_provider',
        canonical_name='google',
        also_accepted='google-cloud',
        valid_file_id=FILES_API_URI,
        rejected_file_id=GCS_URI,
        rejection_match='must use a file URI from the Google Files API',
    ),
]


@pytest.mark.parametrize('case', [pytest.param(c, id=c.id) for c in UPLOADED_FILE_CASES])
def test_uploaded_file_validation_follows_the_client_transport(
    request: pytest.FixtureRequest, case: UploadedFileCase
) -> None:
    """`UploadedFile` validation follows the client's transport, not the provider name (#6792).

    Both disagreeing constructions run through one test so the pair cannot drift: each accepts the
    file id its transport can serve and rejects the other's, whichever way `name` points.
    """
    m = GoogleModel('gemini-2.5-flash', provider=request.getfixturevalue(case.provider_fixture))

    for provider_name in (case.canonical_name, case.also_accepted):
        file = UploadedFile(file_id=case.valid_file_id, provider_name=provider_name, media_type='application/pdf')
        assert m._validate_uploaded_file(file) == (case.valid_file_id, 'application/pdf')  # pyright: ignore[reportPrivateUsage]

    wrong_transport_file = UploadedFile(
        file_id=case.rejected_file_id, provider_name=case.canonical_name, media_type='application/pdf'
    )
    with pytest.raises(UserError, match=case.rejection_match):
        m._validate_uploaded_file(wrong_transport_file)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize('vertexai', [True, False])
def test_provider_outside_both_name_families_matches_only_itself(vertexai: bool) -> None:
    """A custom `Provider[Client]` keeps its own name as the only accepted one, on either transport.

    `GoogleModel` accepts any `Provider[Client]`, so a third-party provider can carry a name in
    neither Google family. It has no pre-v2 alias to accept, and inheriting a family's aliases would
    replay another provider's thinking signatures and native tool parts. Its transport branches still
    follow its client — that part is what the two directions above also rely on.
    """

    class MyProxyProvider(Provider[Client]):
        def __init__(self, client: Client) -> None:
            self._client = client

        @property
        def name(self) -> str:
            return 'my-google-proxy'

        @property
        def base_url(self) -> str:
            return 'https://proxy.example.invalid'

        @property
        def client(self) -> Client:
            return self._client

    client = (
        Client(vertexai=True, project='test-project', location='us-central1')
        if vertexai
        else Client(vertexai=False, api_key='mock-api-key')
    )
    m = GoogleModel('gemini-2.5-flash', provider=MyProxyProvider(client))

    assert m.system == 'my-google-proxy'
    assert m.base_url == 'https://proxy.example.invalid'
    assert m._matching_provider_names == frozenset({'my-google-proxy'})  # pyright: ignore[reportPrivateUsage]
    assert m._is_google_cloud is vertexai  # pyright: ignore[reportPrivateUsage]


@dataclass(frozen=True)
class FlashImageThinkingCase:
    """One construction of `gemini-3.1-flash-image`, with the levels it sends for `low` and `medium`."""

    id: str
    make_provider: Callable[[], Provider[Client]]
    expected: tuple[GoogleThinkingLevel, GoogleThinkingLevel]
    profile: GoogleModelProfile | None = None


FLASH_IMAGE_THINKING_CASES = [
    FlashImageThinkingCase(
        id='gemini_api',
        make_provider=lambda: GoogleProvider(api_key='mock-api-key'),
        expected=('MINIMAL', 'HIGH'),
    ),
    FlashImageThinkingCase(
        id='google_cloud',
        make_provider=lambda: GoogleCloudProvider(api_key='mock-api-key'),
        expected=('LOW', 'MEDIUM'),
    ),
    FlashImageThinkingCase(
        id='google_cloud_client_in_google_provider',
        make_provider=lambda: GoogleProvider(
            client=Client(vertexai=True, project='test-project', location='us-central1')
        ),
        expected=('LOW', 'MEDIUM'),
    ),
    FlashImageThinkingCase(
        id='gemini_api_client_in_google_cloud_provider',
        make_provider=lambda: GoogleCloudProvider(client=Client(vertexai=False, api_key='mock-api-key')),
        expected=('MINIMAL', 'HIGH'),
    ),
    FlashImageThinkingCase(
        id='gemini_api_user_levels_win',
        make_provider=lambda: GoogleProvider(api_key='mock-api-key'),
        profile=GoogleModelProfile(google_thinking_levels=frozenset(('LOW', 'MEDIUM', 'HIGH'))),
        expected=('LOW', 'MEDIUM'),
    ),
]


@pytest.mark.parametrize('case', [pytest.param(c, id=c.id) for c in FLASH_IMAGE_THINKING_CASES])
def test_flash_image_thinking_levels_follow_the_client_transport(case: FlashImageThinkingCase) -> None:
    """`gemini-3.1-flash-image` snaps to `minimal, high` only when requests go to the Gemini API.

    The Gemini API rejects `LOW` and `MEDIUM` on this model while Vertex accepts them, so the level set
    follows the client's transport whichever way the provider name points, and a level set already
    on the profile wins. Not a VCR test: the level is decided before the request is built. The
    body-matched cassettes in `tests/test_thinking_wire_contract.py` pin the Gemini API side; Vertex
    accepting `LOW` and `MEDIUM` was verified live but is not recorded.
    """
    m = GoogleModel('gemini-3.1-flash-image', provider=case.make_provider(), profile=case.profile)
    sent = [
        m._translate_thinking(GoogleModelSettings(), ModelRequestParameters(thinking=thinking))  # pyright: ignore[reportPrivateUsage]
        for thinking in ('low', 'medium')
    ]
    assert sent == [{'include_thoughts': True, 'thinking_level': level} for level in case.expected]


@pytest.mark.parametrize(
    ('make_provider', 'profile', 'expected'),
    [
        pytest.param(lambda: GoogleProvider(api_key='mock-api-key'), None, ('LOW', 'XHIGH'), id='gemini_api'),
        pytest.param(lambda: GoogleCloudProvider(api_key='mock-api-key'), None, ('LOW', 'XHIGH'), id='google_cloud'),
        pytest.param(
            lambda: GoogleProvider(client=Client(vertexai=True, project='test-project', location='us-central1')),
            None,
            ('LOW', 'XHIGH'),
            id='google_cloud_client_in_google_provider',
        ),
        pytest.param(
            lambda: GoogleProvider(api_key='mock-api-key'),
            GoogleModelProfile(google_thinking_levels=frozenset(('LOW', 'MEDIUM', 'HIGH'))),
            ('LOW', 'HIGH'),
            id='gemini_api_user_levels_win',
        ),
    ],
)
def test_neon_thinking_levels_on_every_transport(
    make_provider: Callable[[], Provider[Client]],
    profile: GoogleModelProfile | None,
    expected: tuple[GoogleThinkingLevel, GoogleThinkingLevel],
) -> None:
    """`gemini-4-neon` takes `LOW` to `XHIGH` on both the Gemini API and Vertex, which both reject `MINIMAL`.

    So `thinking=False` sends `LOW` and `'xhigh'` sends `XHIGH` on every transport. Not a VCR test: the level is
    decided before the request is built. The body-matched `google-gemini-4-neon-xhigh` cassette in
    `tests/test_thinking_wire_contract.py` pins the Gemini API side.
    """
    m = GoogleModel('gemini-4-neon', provider=make_provider(), profile=profile)
    sent = [
        m._translate_thinking(GoogleModelSettings(), ModelRequestParameters(thinking=thinking))  # pyright: ignore[reportPrivateUsage]
        for thinking in (False, 'xhigh')
    ]
    assert sent == [{'thinking_level': expected[0]}, {'include_thoughts': True, 'thinking_level': expected[1]}]
    if profile is None:
        # The flag derives from the documented level set in `profiles/google.py`, which has no `MINIMAL` for Neon, so
        # it is off on every transport.
        assert m.profile.get('google_supports_minimal_thinking_level') is False


@pytest.mark.parametrize(
    ('make_provider', 'profile', 'expected'),
    [
        pytest.param(
            lambda: GoogleProvider(api_key='mock-api-key'), None, ('MINIMAL', 'MINIMAL', 'XHIGH'), id='gemini_api'
        ),
        pytest.param(
            lambda: GoogleCloudProvider(api_key='mock-api-key'),
            None,
            ('MINIMAL', 'MINIMAL', 'XHIGH'),
            id='google_cloud',
        ),
        pytest.param(
            lambda: GoogleProvider(api_key='mock-api-key'),
            GoogleModelProfile(google_thinking_levels=frozenset(('LOW', 'MEDIUM', 'HIGH'))),
            ('LOW', 'LOW', 'HIGH'),
            id='gemini_api_user_levels_win',
        ),
    ],
)
def test_helium_thinking_levels_on_every_transport(
    make_provider: Callable[[], Provider[Client]],
    profile: GoogleModelProfile | None,
    expected: tuple[GoogleThinkingLevel, GoogleThinkingLevel, GoogleThinkingLevel],
) -> None:
    """`gemini-helium` takes every level from `MINIMAL` to `XHIGH` on both transports.

    So `thinking=False` and `'minimal'` send `MINIMAL` (never downgraded to `LOW`) and `'xhigh'` sends `XHIGH`;
    with user levels of `LOW` to `HIGH`, `'minimal'` snaps to `LOW` like `thinking=False` does.
    Not a VCR test: the level is decided before the request is built, and the level set itself is pinned by
    `tests/profiles/test_google.py::test_model_profile_thinking_levels`.
    """
    m = GoogleModel('gemini-helium', provider=make_provider(), profile=profile)
    sent = [
        m._translate_thinking(GoogleModelSettings(), ModelRequestParameters(thinking=thinking))  # pyright: ignore[reportPrivateUsage]
        for thinking in (False, 'minimal', 'xhigh')
    ]
    assert sent == [
        {'thinking_level': expected[0]},
        {'include_thoughts': True, 'thinking_level': expected[1]},
        {'include_thoughts': True, 'thinking_level': expected[2]},
    ]
    if profile is None:
        assert m.profile.get('google_supports_minimal_thinking_level') is True


@pytest.mark.parametrize(
    ('model_name', 'make_provider', 'expected'),
    [
        pytest.param(
            'gemini-nano-banana-2.1',
            lambda: GoogleProvider(api_key='mock-api-key'),
            ('MINIMAL', 'MEDIUM'),
            id='2.1-gemini_api',
        ),
        pytest.param(
            'gemini-nano-banana-2.1',
            lambda: GoogleCloudProvider(api_key='mock-api-key'),
            ('LOW', 'MEDIUM'),
            id='2.1-google_cloud',
        ),
        pytest.param(
            'gemini-nano-banana-3',
            lambda: GoogleProvider(api_key='mock-api-key'),
            ('MINIMAL', 'MEDIUM'),
            id='3-gemini_api',
        ),
        pytest.param(
            'gemini-nano-banana-3',
            lambda: GoogleCloudProvider(api_key='mock-api-key'),
            ('MINIMAL', 'MEDIUM'),
            id='3-google_cloud',
        ),
    ],
)
def test_nano_banana_thinking_levels_by_transport(
    model_name: str,
    make_provider: Callable[[], Provider[Client]],
    expected: tuple[GoogleThinkingLevel, GoogleThinkingLevel],
) -> None:
    """The Gemini API rejects `LOW` for both models; Vertex rejects it for `gemini-nano-banana-3` only.

    Not a VCR test: the level is decided before the request is built, and Vertex's answers were verified live.
    """
    m = GoogleModel(model_name, provider=make_provider())
    sent = [
        m._translate_thinking(GoogleModelSettings(), ModelRequestParameters(thinking=thinking))  # pyright: ignore[reportPrivateUsage]
        for thinking in ('low', 'medium')
    ]
    assert sent == [{'include_thoughts': True, 'thinking_level': level} for level in expected]


@pytest.mark.parametrize('model_name', ['gemini-nano-banana-2.1', 'gemini-nano-banana-3'])
@pytest.mark.parametrize(
    'make_provider',
    [
        pytest.param(lambda: GoogleProvider(api_key='mock-api-key'), id='gemini_api'),
        pytest.param(lambda: GoogleCloudProvider(api_key='mock-api-key'), id='google_cloud'),
    ],
)
async def test_nano_banana_function_tool_raises(
    allow_model_requests: None, model_name: str, make_provider: Callable[[], Provider[Client]]
) -> None:
    """A function tool on a Nano Banana model fails before any request is sent, so there is nothing to record."""
    agent = Agent(GoogleModel(model_name, provider=make_provider()))

    @agent.tool_plain
    def favorite_color() -> str:
        return 'teal'  # pragma: no cover

    with pytest.raises(UserError, match='Tools are not supported by this model'):
        await agent.run('Call `favorite_color`.')


@pytest.mark.parametrize(
    ('model_class', 'config_key', 'expected'),
    [
        pytest.param(
            'GoogleModel',
            'generationConfig',
            snapshot({'responseModalities': ['IMAGE'], 'imageConfig': {'imageSize': '8K'}}),
            id='GoogleModel',
        ),
        pytest.param(
            'GoogleInteractionsModel',
            'response_format',
            snapshot({'type': 'image', 'image_size': '8K'}),
            id='GoogleInteractionsModel',
        ),
    ],
)
async def test_google_image_generation_8k_size_is_sent(
    allow_model_requests: None, model_class: str, config_key: str, expected: object
) -> None:
    """`'8K'` reaches the wire on both Google model classes, whose SDK literals don't list it yet.

    A mock transport rather than a recording: an 8K response is about 29 MB. Both requests were verified live on
    `gemini-nano-banana-3`.
    """
    bodies: list[dict[str, object]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(400, json={'error': {'code': 400, 'message': 'stop here', 'status': 'INVALID_ARGUMENT'}})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = GoogleProvider(api_key='mock-api-key', http_client=http_client)
        model_classes = {'GoogleModel': GoogleModel, 'GoogleInteractionsModel': GoogleInteractionsModel}
        agent = Agent(
            model_classes[model_class]('gemini-nano-banana-3', provider=provider),
            capabilities=[NativeTool(ImageGenerationTool(size='8K'))],
            output_type=BinaryImage,
        )
        with pytest.raises(ModelHTTPError, match='stop here'):
            await agent.run('A banana on a plate')

    assert bodies[0][config_key] == expected


@pytest.mark.parametrize(
    ('make_provider', 'profile', 'expected'),
    [
        pytest.param(lambda: GoogleProvider(api_key='mock-api-key'), None, 512, id='gemini_api'),
        pytest.param(lambda: GoogleCloudProvider(api_key='mock-api-key'), None, 128, id='google_cloud'),
        pytest.param(
            lambda: GoogleProvider(client=Client(vertexai=True, project='test-project', location='us-central1')),
            None,
            128,
            id='google_cloud_client_in_google_provider',
        ),
        pytest.param(
            lambda: GoogleProvider(api_key='mock-api-key'),
            GoogleModelProfile(google_minimal_thinking_budget=1024),
            1024,
            id='gemini_api_user_budget_wins',
        ),
    ],
)
def test_flash_lite_minimal_thinking_budget_follows_the_client_transport(
    make_provider: Callable[[], Provider[Client]], profile: GoogleModelProfile | None, expected: int
) -> None:
    """`thinking='minimal'` sends 512 on `gemini-2.5-flash-lite` only when requests go to the Gemini API.

    The Gemini API rejects a budget below 512 on this model; Vertex isn't probed, so it keeps 128. Not a VCR test:
    the budget is decided before the request is built. The body-matched `google-gemini-25-flash-lite-minimal-budget`
    cassette in `tests/test_thinking_wire_contract.py` pins the Gemini API side.
    """
    m = GoogleModel('gemini-2.5-flash-lite', provider=make_provider(), profile=profile)
    sent = m._translate_thinking(GoogleModelSettings(), ModelRequestParameters(thinking='minimal'))  # pyright: ignore[reportPrivateUsage]
    assert sent == {'include_thoughts': True, 'thinking_budget': expected}


@pytest.mark.parametrize(
    ('model_name', 'make_provider', 'profile', 'expected'),
    [
        pytest.param('gemini-2.5-flash', lambda: GoogleProvider(api_key='mock-api-key'), None, 128, id='gemini_api'),
        pytest.param(
            'gemini-2.5-flash', lambda: GoogleCloudProvider(api_key='mock-api-key'), None, 0, id='google_cloud'
        ),
        pytest.param(
            'gemini-2.5-flash',
            lambda: GoogleProvider(client=Client(vertexai=True, project='test-project', location='us-central1')),
            None,
            0,
            id='google_cloud_client_in_google_provider',
        ),
        pytest.param(
            'gemini-2.5-flash',
            lambda: GoogleProvider(api_key='mock-api-key'),
            GoogleModelProfile(thinking_always_enabled=False),
            0,
            id='gemini_api_user_profile_wins',
        ),
        pytest.param(
            'gemini-2.5-flash-lite', lambda: GoogleProvider(api_key='mock-api-key'), None, 0, id='gemini_api_flash_lite'
        ),
    ],
)
def test_flash_thinking_off_budget_follows_the_client_transport(
    model_name: str, make_provider: Callable[[], Provider[Client]], profile: GoogleModelProfile | None, expected: int
) -> None:
    """`thinking=False` sends `thinking_budget=128` on `gemini-2.5-flash` only when requests go to the Gemini API.

    From 2026-12-01 the Gemini API routes `gemini-2.5-flash` to `gemini-3.5-flash-lite`, which rejects a budget of 0.
    Vertex AI isn't named in the reroute and `gemini-2.5-flash-lite` isn't rerouted, so both keep 0. Not a VCR test:
    the budget is decided before the request is built. The body-matched `google-gemini-25-flash-false-min-budget`
    cassette in `tests/test_thinking_wire_contract.py` pins the Gemini API side.
    """
    m = GoogleModel(model_name, provider=make_provider(), profile=profile)
    sent = m._translate_thinking(GoogleModelSettings(), ModelRequestParameters(thinking=False))  # pyright: ignore[reportPrivateUsage]
    assert sent == {'thinking_budget': expected}


@pytest.mark.parametrize(
    ('make_provider', 'profile', 'expected'),
    [
        pytest.param(
            lambda: GoogleCloudProvider(api_key='mock-api-key'), None, {'thinking_budget': 0}, id='google_cloud'
        ),
        pytest.param(
            lambda: GoogleProvider(client=Client(vertexai=True, project='test-project', location='us-central1')),
            None,
            {'thinking_budget': 0},
            id='google_cloud_client_in_google_provider',
        ),
        pytest.param(lambda: GoogleProvider(api_key='mock-api-key'), None, {'thinking_level': 'LOW'}, id='gemini_api'),
        pytest.param(
            lambda: GoogleCloudProvider(api_key='mock-api-key'),
            GoogleModelProfile(google_disables_thinking_with_zero_budget=False),
            {'thinking_level': 'LOW'},
            id='google_cloud_user_flag_wins',
        ),
    ],
)
def test_gemini_3_1_pro_thinking_false_follows_the_client_transport(
    make_provider: Callable[[], Provider[Client]], profile: GoogleModelProfile | None, expected: dict[str, object]
) -> None:
    """`thinking=False` turns thinking off on `gemini-3.1-pro-preview` only when requests go to Vertex.

    Vertex accepts `thinking_budget=0` for this model and returns no thoughts, while the Gemini API rejects it, so
    the Gemini API gets the lowest level the model accepts. Not a VCR test: the config is decided before the
    request is built; `test_google_vertex_gemini_3_1_pro_thinking_false_turns_thinking_off` records the Vertex side.
    """
    m = GoogleModel('gemini-3.1-pro-preview', provider=make_provider(), profile=profile)
    sent = m._translate_thinking(GoogleModelSettings(), ModelRequestParameters(thinking=False))  # pyright: ignore[reportPrivateUsage]
    assert sent == expected
    assert m.profile.get('thinking_always_enabled') is ('thinking_level' in expected)
