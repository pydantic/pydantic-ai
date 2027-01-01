from __future__ import annotations as _annotations

import importlib
import inspect
import subprocess
import sys
from importlib.metadata import requires, version
from types import ModuleType

import httpx2
import pytest
from packaging.requirements import Requirement
from packaging.version import Version

import pydantic_ai
from pydantic_ai._http import create_async_httpx2_client

from .conftest import try_import

with try_import() as anthropic_imports_successful:
    from anthropic import AsyncAnthropic

with try_import() as groq_imports_successful:
    from groq import AsyncGroq

with try_import() as cohere_imports_successful:
    from cohere import AsyncClientV2, ChatMessageV2, TextAssistantMessageResponseContentItem, UserChatMessageV2
    from httpx import USE_CLIENT_DEFAULT

with try_import() as openai_imports_successful:
    import openai  # noqa: F401  # pyright: ignore[reportUnusedImport]

with try_import() as huggingface_imports_successful:
    from huggingface_hub import AsyncInferenceClient

with try_import() as google_imports_successful:
    from google.genai import Client as GoogleClient
    from google.genai.types import HttpOptions

with try_import() as mistral_imports_successful:
    from mistralai.client import Mistral

# Runs first in the subprocess below: legacy HTTPX is installed in the test environment, so the
# script has to make it unimportable to stand in for an install that never had it.
_BLOCK_HTTPX = """
import sys


class BlockHttpx:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'httpx' or fullname.startswith('httpx.'):
            raise ImportError('httpx is not installed')


sys.meta_path.insert(0, BlockHttpx())
"""

_HTTPX_FREE_CORE = """
import asyncio
import typing

from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.providers import Provider

assert asyncio.run(Agent('test').run('hello')).output
assert AgentSpec.model_json_schema_with_capabilities()
assert typing.get_type_hints(Provider)


async def stream_function(messages, info):
    for word in ['hello ', 'world']:
        yield word


async def break_out_of_stream():
    async with Agent(FunctionModel(stream_function=stream_function)).run_stream('hello') as result:
        async for _ in result.stream_output():
            break


asyncio.run(break_out_of_stream())
assert not any(name == 'httpx' or name.startswith('httpx.') for name in sys.modules), 'the SDK-less core imported httpx'
# `pydantic_ai.mcp` pulls in `fastmcp` and `mcp`, which used to account for about half of `import pydantic_ai`.
assert not any(
    name in ('pydantic_ai.mcp', 'mcp', 'fastmcp') or name.startswith(('mcp.', 'fastmcp.')) for name in sys.modules
), 'the SDK-less core imported MCP'
"""

_HTTPX_FREE_OPENAI = """
import asyncio
import warnings

import httpx2

from pydantic_ai.providers.gateway import gateway_provider
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.github import GitHubProvider
from pydantic_ai.providers.github_copilot import GitHubCopilotProvider
from pydantic_ai.providers.openai import OpenAIProvider


async def construct_providers():
    async with httpx2.AsyncClient() as client:
        provider = OpenAIProvider(api_key='test', http_client=client)
        assert provider.client._client is client
        OpenAIChatModel('gpt-4o', provider=provider)

        copilot = GitHubCopilotProvider(api_key='test', http_client=client)
        assert copilot.client._client is client

        gateway = gateway_provider(
            'openai', api_key='test', base_url='https://gateway.example.com', http_client=client
        )
        assert gateway.client._client is client


asyncio.run(construct_providers())

# The deprecated GitHub Models provider is not migrated to HTTPX2, so it stays importable but says
# what to install instead of dying on `openai`'s dropped legacy HTTPX dependency.
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    try:
        GitHubProvider(api_key='test')
    except ImportError as exc:
        assert 'Please install `httpx` to use the GitHub Models provider' in str(exc), exc
    else:
        raise AssertionError('`GitHubProvider` built a client without legacy httpx')

assert not any(name == 'httpx' or name.startswith('httpx.') for name in sys.modules), 'OpenAI providers imported httpx'
"""


_HTTPX_FREE_ANTHROPIC = """
import asyncio

import httpx2

from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.gateway import gateway_provider


async def construct_providers():
    async with httpx2.AsyncClient() as client:
        provider = AnthropicProvider(api_key='test', http_client=client)
        assert provider.client._client is client
        AnthropicModel('claude-sonnet-4-6', provider=provider)

        gateway = gateway_provider(
            'anthropic', api_key='test', base_url='https://gateway.example.com', http_client=client
        )
        assert gateway.client._client is client


asyncio.run(construct_providers())

assert not any(name == 'httpx' or name.startswith('httpx.') for name in sys.modules), 'Anthropic providers imported httpx'
"""


_HTTPX_FREE_MISTRAL = """
import asyncio

import httpx2

from pydantic_ai.models.mistral import MistralModel
from pydantic_ai.providers.mistral import MistralProvider


async def construct_provider():
    async with httpx2.AsyncClient() as client:
        provider = MistralProvider(api_key='test', http_client=client)
        assert provider.client.sdk_configuration.async_client is client
        MistralModel('mistral-large-latest', provider=provider)


asyncio.run(construct_provider())

assert not any(name == 'httpx' or name.startswith('httpx.') for name in sys.modules), 'Mistral provider imported httpx'
"""

# google-genai 3 makes legacy HTTPX an extra of its own, so `pydantic-ai-slim[google]` installs without it.
_HTTPX_FREE_GOOGLE = """
import asyncio

import httpx2

from pydantic_ai.messages import ModelRequest
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.google_interactions import GoogleInteractionsModel
from pydantic_ai.providers.google import GoogleProvider

timeouts = []
completed = {'status': 'completed', 'steps': [{'type': 'model_output', 'content': [{'type': 'text', 'text': 'hi'}]}]}


def handle(request):
    timeouts.append(request.extensions['timeout'])
    return httpx2.Response(200, json=completed)


async def request_interaction():
    async with httpx2.AsyncClient(timeout=600, transport=httpx2.MockTransport(handle)) as client:
        provider = GoogleProvider(api_key='test', http_client=client)
        GoogleModel('gemini-3.8-flash', provider=provider)
        model = GoogleInteractionsModel('gemini-3.8-flash', provider=provider)
        await model.request([ModelRequest.user_text_prompt('hello')], {'timeout': 5}, ModelRequestParameters())


asyncio.run(request_interaction())
assert timeouts == [dict.fromkeys(['connect', 'read', 'write', 'pool'], 5)], timeouts

assert not any(name == 'httpx' or name.startswith('httpx.') for name in sys.modules), 'Google models imported httpx'
"""

# The public download boundary, with `_ssrf`'s resolver and client stood in for: it patches module
# globals, so it runs last.
_HTTPX_FREE_SAFE_DOWNLOAD = """
import asyncio

import httpx2

from pydantic_ai import _ssrf


class FailingClient:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def build_request(self, method, url, **kwargs):
        return httpx2.Request(method, url, **kwargs)

    async def send(self, request, **kwargs):
        raise httpx2.ConnectError('Connection failed', request=request)


async def validate_and_resolve_url(url, allow_local):
    return _ssrf.ResolvedUrl(
        resolved_ip='93.184.216.34',
        hostname='example.com',
        port=80,
        is_https=False,
        path='/',
    )


def create_async_httpx2_client(*, timeout):
    return FailingClient()


_ssrf.validate_and_resolve_url = validate_and_resolve_url
_ssrf.create_async_httpx2_client = create_async_httpx2_client


async def main():
    try:
        await _ssrf.safe_download('http://example.com')
    except httpx2.RequestError as error:
        assert type(error) is httpx2.RequestError
    else:
        raise AssertionError('safe_download did not raise the failed request')


asyncio.run(main())
assert not any(name == 'httpx' or name.startswith('httpx.') for name in sys.modules), '`safe_download` imported httpx'
"""


def _google_runs_without_httpx() -> bool:
    """Whether the installed google-genai leaves legacy HTTPX out, as 3.x does, so the httpx-free run can import it."""
    return google_imports_successful() and not any(
        requirement.name == 'httpx' and (requirement.marker is None or requirement.marker.evaluate({'extra': ''}))
        for requirement in map(Requirement, requires('google-genai') or [])
    )


@pytest.fixture(scope='module')
def httpx_free_run() -> subprocess.CompletedProcess[str]:
    """Run every stage in one interpreter, printing each stage's name once it passes.

    Each interpreter spawn cold-imports `pydantic_ai` under coverage, which takes seconds in CI. The
    stages share one: every stage only adds imports, and each re-checks that none of them is HTTPX,
    so the core stage runs first and later stages can't hide what an earlier one imported.
    """
    stages = {'core': _HTTPX_FREE_CORE, 'openai': _HTTPX_FREE_OPENAI}
    if anthropic_imports_successful():
        stages['anthropic'] = _HTTPX_FREE_ANTHROPIC
    if mistral_imports_successful():
        stages['mistral'] = _HTTPX_FREE_MISTRAL
    if _google_runs_without_httpx():
        stages['google'] = _HTTPX_FREE_GOOGLE
    stages['safe_download'] = _HTTPX_FREE_SAFE_DOWNLOAD
    script = _BLOCK_HTTPX + ''.join(f'{code}\nprint({name!r}, flush=True)\n' for name, code in stages.items())
    return subprocess.run([sys.executable, '-W', 'error', '-c', script], capture_output=True, text=True)


def _assert_stage_passed(run: subprocess.CompletedProcess[str], stage: str) -> None:
    assert stage in run.stdout.splitlines(), run.stderr
    # A later stage's traceback is that stage's failure; anything else on stderr is every stage's.
    assert run.returncode != 0 or run.stderr == '', run.stderr


@pytest.mark.xdist_group(name='httpx_free_run')
def test_core_runs_without_httpx(httpx_free_run: subprocess.CompletedProcess[str]) -> None:
    _assert_stage_passed(httpx_free_run, 'core')


@pytest.mark.xdist_group(name='httpx_free_run')
def test_openai_providers_run_without_httpx(httpx_free_run: subprocess.CompletedProcess[str]) -> None:
    _assert_stage_passed(httpx_free_run, 'openai')


@pytest.mark.xdist_group(name='httpx_free_run')
@pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
def test_anthropic_providers_run_without_httpx(httpx_free_run: subprocess.CompletedProcess[str]) -> None:
    _assert_stage_passed(httpx_free_run, 'anthropic')


@pytest.mark.xdist_group(name='httpx_free_run')
@pytest.mark.skipif(not mistral_imports_successful(), reason='mistral not installed')
def test_mistral_provider_runs_without_httpx(httpx_free_run: subprocess.CompletedProcess[str]) -> None:
    _assert_stage_passed(httpx_free_run, 'mistral')


@pytest.mark.xdist_group(name='httpx_free_run')
@pytest.mark.skipif(not _google_runs_without_httpx(), reason='google-genai not installed, or requires legacy httpx')
def test_google_models_run_without_httpx(httpx_free_run: subprocess.CompletedProcess[str]) -> None:
    _assert_stage_passed(httpx_free_run, 'google')


@pytest.mark.xdist_group(name='httpx_free_run')
def test_safe_download_works_without_legacy_httpx(httpx_free_run: subprocess.CompletedProcess[str]) -> None:
    """The public download boundary remains usable when only httpx2 is installed."""
    _assert_stage_passed(httpx_free_run, 'safe_download')


@pytest.mark.subprocess(reason='`httpx2.alias_httpx()` must run before anything imports `httpx`')
def test_imports_when_httpx_is_aliased_to_httpx2() -> None:
    script = """
import warnings

import httpx2

httpx2.alias_httpx()

from pydantic import BaseModel

from pydantic_ai import _ssrf
from pydantic_ai._http import warn_if_legacy_httpx_client
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.settings import ModelSettings

with warnings.catch_warnings():
    warnings.simplefilter('error', PydanticAIDeprecationWarning)
    warn_if_legacy_httpx_client(httpx2.AsyncClient(), consumer='test', stacklevel=1)


class Holder(BaseModel, arbitrary_types_allowed=True):
    settings: ModelSettings


timeout = httpx2.Timeout(1)
assert Holder(settings={'timeout': timeout}).settings.get('timeout') is timeout
"""
    # GitHub Models checks the class of the client it rebuilds when it is entered again.
    github = """
import asyncio

from pydantic_ai.providers.github import GitHubProvider


async def enter_twice():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', PydanticAIDeprecationWarning)
        provider = GitHubProvider(api_key='test')
    for _ in range(2):
        async with provider:
            assert not provider.client._client.is_closed


asyncio.run(enter_twice())
"""
    script += github if openai_imports_successful() else ''
    run = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


async def test_httpx2_client_constructs_without_blocking() -> None:
    """`_http.py` preloads `httpcore2` at import so client construction can't block the event loop.

    The assertion that nothing blocks is the autouse `blockbuster` fixture, which raises `BlockingError`
    on a blocking call inside a scanned library frame — so this test is the regression guard for that
    preload only on the CI lanes that enable BlockBuster. Elsewhere it asserts construction alone.
    """
    async with create_async_httpx2_client() as client:
        assert isinstance(client, httpx2.AsyncClient)


def _fresh_http_module_without_httpcore2(monkeypatch: pytest.MonkeyPatch, platform: str) -> ModuleType:
    """Run `_http.py` again with `httpcore2` unimportable, as it is on Pyodide, and `sys.platform` set to `platform`.

    Only that one module body sees the fake platform: everything it imports is already loaded, and monkeypatch
    puts the original module back in `sys.modules` and on the `pydantic_ai` package afterwards.
    """
    original = sys.modules['pydantic_ai._http']
    monkeypatch.setitem(sys.modules, 'httpcore2', None)
    monkeypatch.delitem(sys.modules, 'pydantic_ai._http')
    monkeypatch.setattr(pydantic_ai, '_http', original)
    monkeypatch.setattr(sys, 'platform', platform)
    return importlib.import_module('pydantic_ai._http')


def test_http_module_imports_on_emscripten_without_httpcore2(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Pyodide httpx2 sends requests through `fetch` and doesn't install `httpcore2`, so `_http.py` must not import it."""
    module = _fresh_http_module_without_httpcore2(monkeypatch, 'emscripten')
    assert module.DEFAULT_HTTP_TIMEOUT == 600


@pytest.mark.parametrize('platform', ['linux', 'darwin', 'win32'])
def test_http_module_still_requires_httpcore2_elsewhere(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    """Skipping the preload is limited to Emscripten: a missing `httpcore2` anywhere else is a broken install."""
    with pytest.raises(ModuleNotFoundError, match='httpcore2'):
        _fresh_http_module_without_httpcore2(monkeypatch, platform)


@pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
async def test_anthropic_accepts_httpx2_client() -> None:
    async with httpx2.AsyncClient() as client:
        anthropic_client = AsyncAnthropic(api_key='test', http_client=client)

        assert anthropic_client._client is client  # pyright: ignore[reportPrivateUsage]


@pytest.mark.skipif(not groq_imports_successful(), reason='groq not installed')
async def test_groq_still_rejects_httpx2_client() -> None:
    async with httpx2.AsyncClient() as client:
        with pytest.raises(TypeError, match=r'Expected an instance of `httpx\.AsyncClient`'):
            AsyncGroq(api_key='test', http_client=client)  # pyright: ignore[reportArgumentType]


@pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed')
async def test_google_accepts_httpx2_client() -> None:
    async with httpx2.AsyncClient() as client:
        google_client = GoogleClient(api_key='test', http_options=HttpOptions(httpx_async_client=client))

        assert google_client._api_client._async_httpx_client is client  # pyright: ignore[reportPrivateUsage]


@pytest.mark.skipif(not mistral_imports_successful(), reason='mistral not installed')
async def test_mistral_accepts_httpx2_client() -> None:
    async with httpx2.AsyncClient() as client:
        mistral_client = Mistral(api_key='test', async_client=client)

        assert mistral_client.sdk_configuration.async_client is client


def _requirement_names(distribution: str) -> set[str]:
    return {Requirement(value).name for value in requires(distribution) or []}


@pytest.mark.skipif(not cohere_imports_successful(), reason='cohere not installed')
async def test_cohere_drives_an_httpx2_client_but_declares_legacy_httpx() -> None:
    """Cohere holds `CohereProvider` back for typing and packaging reasons, and from cohere 7.0.6 for a runtime one.

    Unlike Groq, Cohere never checks the client's type: `httpx_client` is duck-typed all the way down
    to `AsyncClient.request`. Before 7.0.6 an HTTPX2 client both constructs and completes a request.
    From 7.0.6, a client passed without `timeout=` gets legacy HTTPX's `USE_CLIENT_DEFAULT` as each
    request's timeout, which HTTPX2 can't read: 2.17 and later reject it when building the request,
    and earlier versions build a request whose timeouts are that sentinel, which a real transport
    fails on at connect. `CohereProvider` sets no timeout. The same request completes once
    `timeout=` is set. Also blocking the migration: the `pyright: ignore` below — `httpx_client` is
    still annotated `httpx.AsyncClient` — plus Cohere pulling legacy HTTPX into the install
    unconditionally.

    Trips when Cohere widens that annotation, because `reportUnnecessaryTypeIgnoreComment` then fails
    the unused ignore, when it drops the legacy HTTPX requirement, or when it stops handing over legacy
    HTTPX's sentinel: once all three hold, migrate `CohereProvider`. Trips the other way if the request
    stops working, which means the duck-typing broke further and the migration is further off than
    this file records.
    """
    request_timeouts: list[dict[str, object]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        request_timeouts.append(request.extensions['timeout'])
        return httpx2.Response(
            200,
            json={
                'id': 'test-id',
                'finish_reason': 'COMPLETE',
                'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'hello'}]},
            },
        )

    messages: list[ChatMessageV2] = [UserChatMessageV2(content='hello')]
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        cohere_client = AsyncClientV2(api_key='test', httpx_client=client)  # pyright: ignore[reportArgumentType]

        if Version(version('cohere')) < Version('7.0.6'):
            response = await cohere_client.chat(model='command-r', messages=messages)
        # The lock and the lowest-versions job install a cohere below 7.0.6; the latest-versions canary runs this.
        else:  # pragma: lax no cover
            try:
                await cohere_client.chat(model='command-r', messages=messages)
            except TypeError as error:
                assert 'Invalid timeout' in str(error)
            else:
                assert request_timeouts[-1] == dict.fromkeys(['connect', 'read', 'write', 'pool'], USE_CLIENT_DEFAULT)

            timed_client = AsyncClientV2(api_key='test', httpx_client=client, timeout=60)  # pyright: ignore[reportArgumentType]
            response = await timed_client.chat(model='command-r', messages=messages)
            assert request_timeouts[-1] == dict.fromkeys(['connect', 'read', 'write', 'pool'], 60)

    assert response.message.content == [TextAssistantMessageResponseContentItem(text='hello')]
    assert 'httpx' in _requirement_names('cohere')


@pytest.mark.skipif(not huggingface_imports_successful(), reason='huggingface-hub not installed')
def test_huggingface_offers_no_client_injection_and_keeps_legacy_httpx() -> None:
    """HuggingFace has no per-client injection seam to migrate, so it gets no client-acceptance canary.

    `AsyncInferenceClient` takes no client at all: it lazily builds a legacy `httpx.AsyncClient` from
    the process-global `huggingface_hub.set_async_client_factory` hook. That is why
    `HuggingFaceProvider` rejects `http_client` and accepts a whole `hf_client` instead, and why the
    only thing left to pin is the constructor's lack of a seam. Its module-level `from httpx import
    AsyncClient` resolves only because `huggingface-hub` requires legacy HTTPX unconditionally — the
    `huggingface` extra never declares HTTPX itself.

    Trips when `AsyncInferenceClient` grows a client or transport parameter, which is a real injection
    seam to migrate, or when `huggingface-hub` drops legacy HTTPX, which breaks the provider's import
    and means the extra needs its own HTTPX dependency.
    """
    parameters = inspect.signature(AsyncInferenceClient).parameters

    assert [name for name in parameters if 'client' in name or 'transport' in name] == []
    assert 'httpx' in _requirement_names('huggingface-hub')


# MCP gets no canary of its own. `MCPToolset(http_client=...)` never hands the client to an SDK
# constructor — it is wrapped in an `httpx_client_factory` that FastMCP only calls at connect time —
# so there is nothing to assert in-process, and the readiness signal is packaging-level anyway:
# `pydantic_ai.mcp`'s module-level `import httpx` resolves only because `fastmcp-slim[client]` pulls
# legacy HTTPX in transitively. `.github/scripts/check_http_dependencies.py` already asserts exactly
# that, and fails the moment FastMCP drops legacy HTTPX; migrate `mcp.py` then.
