"""Tests for the TinyFishSearch capability and TinyFishSearchToolset."""

from __future__ import annotations

import functools
import json
import os
from collections.abc import AsyncIterator, Callable

import anyio
import httpx2
import pytest
from inline_snapshot import snapshot
from typing_extensions import TypedDict, Unpack

from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import WebSearch
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.tinyfish import (
    HttpTinyFishClient,
    TinyFishSearch,
    TinyFishSearchToolset,
    TinyFishSource,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT


@pytest.fixture(autouse=True)
def keyed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test against the default base URLs with a key.

    Recording uses the developer's `TINYFISH_API_KEY`, which the cassette hooks scrub with every `x-` header;
    playback needs only a placeholder.
    """
    monkeypatch.setenv('TINYFISH_API_KEY', os.environ.get('TINYFISH_API_KEY') or 'tf-test-key')
    monkeypatch.delenv('TINYFISH_SEARCH_API_URL', raising=False)
    monkeypatch.delenv('TINYFISH_FETCH_API_URL', raising=False)


class _Budgets(TypedDict, total=False):
    max_results: int
    max_snippet_chars: int
    max_page_chars: int


def _result(url: str, title: str | None = 'A title', snippet: str = 'Page text') -> dict[str, object]:
    return {'position': 1, 'site_name': 'Example', 'url': url, 'title': title, 'snippet': snippet}


def _page(text: str, url: str = 'https://example.com/one', title: str | None = None) -> dict[str, object]:
    page: dict[str, object] = {'url': url, 'final_url': url, 'title': title, 'text': text}
    return {'results': [page], 'errors': []}


_EMPTY_FETCH: dict[str, object] = {'results': [], 'errors': []}


class FakeClient:
    """Stands in for the HTTP client; records calls and returns canned payloads."""

    def __init__(
        self,
        *,
        results: list[dict[str, object]] | None = None,
        page: dict[str, object] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.results = results if results is not None else []
        self.page = page if page is not None else _EMPTY_FETCH
        self.error = error
        self.queries: list[str] = []
        self.urls: list[str] = []

    async def search(self, query: str) -> list[dict[str, object]]:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return self.results

    async def fetch(self, url: str) -> dict[str, object]:
        self.urls.append(url)
        if self.error is not None:
            raise self.error
        return self.page


def _toolset(client: FakeClient, **budgets: Unpack[_Budgets]) -> TinyFishSearchToolset[None]:
    return TinyFishSearch[None](client=client, **budgets).get_toolset()


def _text(returned: ToolReturn[str]) -> str:
    value = returned.return_value
    assert isinstance(value, str)
    return value


def _capture_requests(monkeypatch: pytest.MonkeyPatch, respond: Callable[[httpx2.Request], httpx2.Response]):
    """Route every `httpx2.AsyncClient` the code builds through `respond`, recording the requests."""
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return respond(request)

    monkeypatch.setattr(
        httpx2, 'AsyncClient', functools.partial(httpx2.AsyncClient, transport=httpx2.MockTransport(handler))
    )
    return seen


def _default_toolset() -> TinyFishSearchToolset[None]:
    return TinyFishSearchToolset[None](client=None, max_results=5, max_snippet_chars=500, max_page_chars=10_000)


class _StalledStream(httpx2.AsyncByteStream):
    """A body that stalls after its first chunk, whose close awaits like a real transport's."""

    def __init__(self) -> None:
        self.started = anyio.Event()
        self.closes = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b' '
        self.started.set()
        await anyio.sleep_forever()

    async def aclose(self) -> None:
        await anyio.sleep(0)
        self.closes += 1


class TestTinyFishSearch:
    @pytest.mark.vcr(additional_matchers=['json_body'])
    async def test_agent_searches_and_reads_a_page(self):
        def research(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            """Search, read one page, then answer: the loop the default instructions ask for."""
            step = sum(isinstance(message, ModelResponse) for message in messages)
            if step == 0:
                return ModelResponse(parts=[ToolCallPart('web_search', {'query': 'Pydantic AI agent framework'})])
            if step == 1:
                return ModelResponse(parts=[ToolCallPart('get_page', {'url': 'https://example.com/'})])
            return ModelResponse(parts=[TextPart('Done.')])

        agent = Agent(FunctionModel(research), capabilities=[TinyFishSearch(max_results=2, max_snippet_chars=80)])

        result = await agent.run('Research Pydantic AI.')

        returns = {
            part.tool_name: part
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        }
        assert (returns['web_search'].content, returns['web_search'].metadata) == snapshot(
            (
                """\
1. pydantic_ai.agent
   https://pydantic.dev/docs/ai/api/pydantic-ai/agent
   [`WrapperAgent`](https://pydantic.dev/docs/ai/api/pydantic-ai/agent/#pydantic_ai
2. Pydantic AI vs Microsoft Agent Framework
   https://pydantic.dev/docs/ai/comparisons/vs-microsoft-agent-framework
   agent, and hosting on Microsoft Foundry and Azure Functions. Pydantic AI starts \
""",
                {
                    'sources': [
                        {'url': 'https://pydantic.dev/docs/ai/api/pydantic-ai/agent', 'title': 'pydantic_ai.agent'},
                        {
                            'url': 'https://pydantic.dev/docs/ai/comparisons/vs-microsoft-agent-framework',
                            'title': 'Pydantic AI vs Microsoft Agent Framework',
                        },
                    ]
                },
            )
        )
        assert (returns['get_page'].content, returns['get_page'].metadata) == snapshot(
            (
                'This domain is for use in documentation examples without needing permission. This is not a service; avoid relying on it for testing and monitoring purposes.',
                {'sources': [{'url': 'https://example.com', 'title': 'Example Domain'}]},
            )
        )

    def test_default_instructions_mention_both_tools(self):
        instructions = TinyFishSearch[None]().get_instructions()

        assert isinstance(instructions, str)
        assert '`web_search`' in instructions
        assert '`get_page`' in instructions
        assert 'untrusted' in instructions

    @pytest.mark.parametrize(('native_web_search', 'sent_tools'), [(False, ['web_search']), (True, [])])
    async def test_web_search_tool_is_a_core_web_search_fallback(self, native_web_search: bool, sent_tools: list[str]):
        client = FakeClient(results=[_result('https://example.com/one', 'One')])
        tinyfish = TinyFishSearch[object](max_results=3, client=client)
        sent: list[list[str]] = []

        def search_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sent.append([tool.name for tool in info.function_tools])
            if len(messages) == 1 and not native_web_search:
                return ModelResponse(parts=[ToolCallPart('web_search', {'query': 'cats'})])
            return ModelResponse(parts=[TextPart('done')])

        supported = frozenset({WebSearchTool}) if native_web_search else frozenset[type[WebSearchTool]]()
        model = FunctionModel(search_once, profile=ModelProfile(supported_native_tools=supported))
        result = await Agent(model, capabilities=[WebSearch[object](local=tinyfish.web_search_tool())]).run('Search.')

        assert sent[0] == sent_tools
        returns = [
            part
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        if native_web_search:
            assert returns == []
        else:
            assert [part.metadata for part in returns] == [
                {'sources': [{'url': 'https://example.com/one', 'title': 'One'}]}
            ]
            assert client.queries == ['cats']

    def test_guidance_overrides_and_disables_instructions(self):
        assert TinyFishSearch[None](guidance='Just search.').get_instructions() == 'Just search.'
        assert TinyFishSearch[None](guidance='').get_instructions() is None

    @pytest.mark.parametrize(
        ('budgets', 'message'),
        [
            ({'max_results': 0}, '`max_results` must be a positive integer'),
            ({'max_results': 11}, '`max_results` must be at most 10, got 11'),
            ({'max_snippet_chars': 0}, '`max_snippet_chars` must be a positive integer'),
            ({'max_page_chars': 0}, '`max_page_chars` must be a positive integer'),
            ({'max_results': 1.5}, '`max_results` must be a positive integer, got 1.5'),
            ({'max_page_chars': '10'}, "`max_page_chars` must be a positive integer, got '10'"),
            ({'max_results': True}, '`max_results` must be a positive integer, got True'),
        ],
    )
    def test_budgets_are_validated(self, budgets: _Budgets, message: str):
        with pytest.raises(ValueError, match=message):
            TinyFishSearch[None](**budgets)

    def test_from_spec_sets_a_distinct_id(self):
        assert TinyFishSearch[None].from_spec().id == 'tinyfish_search'
        assert TinyFishSearch[None].from_spec(id='docs_search').id == 'docs_search'

    def test_from_spec_sets_the_base_capability_fields(self):
        """`id`, `description` and `defer_loading` live on `AbstractCapability`, so a spec must name them too."""
        definitions = AgentSpec.model_json_schema_with_capabilities([TinyFishSearch])['$defs']
        assert {'id', 'description', 'defer_loading'} <= definitions['spec_params_TinyFishSearch']['properties'].keys()
        capability = TinyFishSearch[None].from_spec(id='second', description='The second one.', defer_loading=True)
        assert (capability.id, capability.description, capability.defer_loading) == ('second', 'The second one.', True)

    def test_from_spec_builds_the_default_client(self):
        capability = TinyFishSearch[None].from_spec(max_results=2, max_snippet_chars=10, max_page_chars=20)

        assert capability.client is None
        assert capability.max_results == 2
        assert isinstance(capability.get_toolset(), TinyFishSearchToolset)

    def test_a_missing_key_fails_when_the_agent_is_built(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv('TINYFISH_API_KEY')

        with pytest.raises(UserError, match=r'^Set `TINYFISH_API_KEY` or pass `api_key` to use TinyFish'):
            Agent(FunctionModel(lambda _messages, _info: ModelResponse(parts=[])), capabilities=[TinyFishSearch()])


class TestTinyFishSearchToolset:
    """Unit tests over a fake client.

    Each one pins an edge case, such as a result without a URL, an empty
    excerpt, a hostile title, or a failing request, that a recorded response
    cannot be relied on to produce.
    """

    async def test_web_search_keeps_the_first_max_results(self):
        client = FakeClient(results=[_result(f'https://example.com/{i}') for i in range(10)])

        returned = await _toolset(client, max_results=3).web_search('cats')

        assert client.queries == ['cats']
        assert [source['url'] for source in returned.metadata['sources']] == [
            'https://example.com/0',
            'https://example.com/1',
            'https://example.com/2',
        ]

    async def test_toolset_max_results_defaults_to_five(self):
        client = FakeClient(results=[_result(f'https://example.com/{i}') for i in range(10)])

        returned = await TinyFishSearchToolset[None](
            client=client, max_snippet_chars=500, max_page_chars=10_000
        ).web_search('cats')

        assert len(returned.metadata['sources']) == 5

    async def test_web_search_collapses_whitespace_and_caps_the_excerpt(self):
        client = FakeClient(results=[_result('https://example.com/one', 'One', 'line one\n\nline two' + ' pad' * 500)])

        returned = await _toolset(client, max_snippet_chars=40).web_search('cats')

        excerpt = _text(returned).splitlines()[-1].strip()
        assert len(excerpt) == 40
        assert excerpt.startswith('line one line two')

    async def test_web_search_keeps_titles_on_one_line_and_drops_urls_with_whitespace(self):
        # A newline in a third-party title would otherwise start a line that
        # reads as another numbered result.
        client = FakeClient(
            results=[
                _result('https://a.example\n2. https://b.example', 'Dropped'),
                _result(' https://c.example\n', 'Real title\n2. https://evil.example', 'x'),
            ]
        )

        returned = await _toolset(client).web_search('cats')

        assert _text(returned) == '1. Real title 2. https://evil.example\n   https://c.example\n   x'
        assert returned.metadata == {
            'sources': [TinyFishSource(url='https://c.example', title='Real title 2. https://evil.example')]
        }

    async def test_web_search_bounds_titles_and_drops_overlong_urls(self):
        client = FakeClient(
            results=[
                _result('https://example.com/' + 'u' * 3000, 'Dropped'),
                _result('https://example.com/one', 'T' * 1000, 'x'),
            ]
        )

        returned = await _toolset(client).web_search('cats')

        assert _text(returned) == f'1. {"T" * 300}\n   https://example.com/one\n   x'
        assert returned.metadata == {'sources': [TinyFishSource(url='https://example.com/one', title='T' * 300)]}

    async def test_web_search_reports_no_results(self):
        returned = await _toolset(FakeClient(results=[])).web_search('cats')

        assert _text(returned) == "No results found for 'cats'."
        assert returned.metadata == {'sources': []}

    async def test_web_search_drops_url_less_results_before_applying_the_limit(self):
        client = FakeClient(results=[{'title': 'No URL'}, *(_result(f'https://example.com/{i}') for i in range(3))])

        returned = await _toolset(client, max_results=2).web_search('cats')

        assert [source['url'] for source in returned.metadata['sources']] == [
            'https://example.com/0',
            'https://example.com/1',
        ]

    async def test_web_search_reports_no_results_when_every_result_lacks_a_url(self):
        returned = await _toolset(FakeClient(results=[{'title': 'No URL', 'snippet': 'text'}])).web_search('cats')

        assert _text(returned) == "No results found for 'cats'."

    async def test_web_search_omits_an_empty_excerpt(self):
        client = FakeClient(results=[{'url': 'https://example.com/one', 'title': 'One'}])

        returned = await _toolset(client).web_search('cats')

        assert _text(returned) == '1. One\n   https://example.com/one'

    async def test_web_search_falls_back_to_the_url_when_a_result_has_no_title(self):
        returned = await _toolset(FakeClient(results=[_result('https://example.com/one', None)])).web_search('cats')

        assert _text(returned).startswith('1. https://example.com/one')
        assert returned.metadata['sources'][0]['title'] is None

    async def test_get_page_returns_the_page_and_cites_its_final_url(self):
        client = FakeClient(
            page={
                'results': [
                    {
                        'url': 'https://example.com/old',
                        'final_url': 'https://example.com/new',
                        'title': 'New',
                        'text': '# New page',
                    }
                ],
                'errors': [],
            }
        )

        returned = await _toolset(client).get_page('https://example.com/old')

        assert client.urls == ['https://example.com/old']
        assert _text(returned) == '# New page'
        assert returned.metadata == {'sources': [TinyFishSource(url='https://example.com/new', title='New')]}

    async def test_get_page_truncates_and_marks_long_pages(self):
        returned = await _toolset(FakeClient(page=_page('x' * 100)), max_page_chars=60).get_page(
            'https://example.com/one'
        )

        assert _text(returned) == f'{"x" * 17}\n[... page text truncated at 60 characters]'
        assert len(_text(returned)) == 60
        assert returned.metadata['sources'][0] == TinyFishSource(url='https://example.com/one', title=None)

    async def test_get_page_uses_an_ellipsis_when_the_budget_cannot_hold_the_marker(self):
        returned = await _toolset(FakeClient(page=_page('x' * 100)), max_page_chars=5).get_page(
            'https://example.com/one'
        )

        assert _text(returned) == f'{"x" * 4}…'

    @pytest.mark.parametrize(
        ('error', 'message'),
        [
            (
                {'url': 'https://example.com/gone', 'error': 'page_not_found', 'status': 404},
                "TinyFish could not read 'https://example.com/gone': page_not_found (HTTP 404). Try a different URL.",
            ),
            (
                {'url': 'https://example.com/gone', 'error': 'invalid_url'},
                "TinyFish could not read 'https://example.com/gone': invalid_url. Try a different URL.",
            ),
        ],
    )
    async def test_get_page_reports_why_a_page_could_not_be_read(self, error: dict[str, object], message: str):
        client = FakeClient(page={'results': [], 'errors': [error]})

        with pytest.raises(ModelRetry) as excinfo:
            await _toolset(client).get_page('https://example.com/gone')

        assert str(excinfo.value) == message

    @pytest.mark.parametrize(
        'page', [_page(''), _EMPTY_FETCH, {**_EMPTY_FETCH, 'errors': [{'url': 'https://example.com/one'}]}]
    )
    async def test_get_page_retries_when_there_is_no_content(self, page: dict[str, object]):
        with pytest.raises(ModelRetry, match='No readable content'):
            await _toolset(FakeClient(page=page)).get_page('https://example.com/one')

    @pytest.mark.parametrize('status', [404, 429, 500])
    async def test_transient_http_errors_become_retries(self, status: int):
        request = httpx2.Request('GET', 'https://api.search.tinyfish.ai/')
        error = httpx2.HTTPStatusError('boom', request=request, response=httpx2.Response(status, request=request))

        with pytest.raises(ModelRetry, match='TinyFish request failed'):
            await _toolset(FakeClient(error=error)).web_search('cats')

    async def test_status_retry_prompt_omits_the_request_url(self):
        request = httpx2.Request('POST', 'https://user:secret@proxy.example/')
        error = httpx2.HTTPStatusError('boom', request=request, response=httpx2.Response(429, request=request))

        with pytest.raises(ModelRetry) as excinfo:
            await _toolset(FakeClient(error=error)).get_page('https://example.com/one')

        assert str(excinfo.value) == 'TinyFish request failed with HTTP 429 Too Many Requests.'

    @pytest.mark.parametrize('status', [401, 402, 403])
    async def test_auth_errors_propagate(self, status: int):
        request = httpx2.Request('GET', 'https://api.search.tinyfish.ai/')
        error = httpx2.HTTPStatusError('nope', request=request, response=httpx2.Response(status, request=request))

        with pytest.raises(httpx2.HTTPStatusError):
            await _toolset(FakeClient(error=error)).web_search('cats')

    async def test_a_custom_client_value_error_propagates(self):
        with pytest.raises(ValueError, match=r'^bug in a custom client$'):
            await _toolset(FakeClient(error=ValueError('bug in a custom client'))).web_search('cats')

    async def test_network_errors_become_retries(self):
        with pytest.raises(ModelRetry, match='TinyFish request failed'):
            await _toolset(FakeClient(error=httpx2.ConnectError('unreachable'))).get_page('https://example.com/one')

    @pytest.mark.parametrize(
        ('budgets', 'message'),
        [
            ({'max_results': -1}, '`max_results` must be a positive integer'),
            ({'max_results': 11}, '`max_results` must be at most 10'),
            ({'max_snippet_chars': 0}, '`max_snippet_chars` must be a positive integer'),
            ({'max_page_chars': -10}, '`max_page_chars` must be a positive integer'),
        ],
    )
    def test_the_toolset_validates_budgets_when_built_directly(self, budgets: _Budgets, message: str):
        with pytest.raises(ValueError, match=message):
            TinyFishSearchToolset[None](
                client=FakeClient(),
                max_results=budgets.get('max_results', 5),
                max_snippet_chars=budgets.get('max_snippet_chars', 500),
                max_page_chars=budgets.get('max_page_chars', 10_000),
            )


class TestHttpTinyFishClient:
    """Wire tests against a mock transport.

    They pin what the client sends and how it shapes odd responses: a cassette
    does not catch a header or field the code stops sending, and the live API
    cannot be made to return a malformed, oversized, or stalled body.
    """

    @pytest.mark.parametrize('source', ['environment', 'argument'])
    async def test_the_key_travels_only_in_the_header(self, monkeypatch: pytest.MonkeyPatch, source: str):
        if source == 'environment':
            monkeypatch.setenv('TINYFISH_API_KEY', 'tf_live_x')
            client = HttpTinyFishClient()
        else:
            client = HttpTinyFishClient(api_key='tf_live_x')
        seen = _capture_requests(monkeypatch, lambda _request: httpx2.Response(200, json={'results': [], 'errors': []}))

        await client.search('cats')
        await client.fetch('https://example.com/one')

        assert [str(request.url) for request in seen] == [
            'https://api.search.tinyfish.ai/?query=cats',
            'https://api.fetch.tinyfish.ai/',
        ]
        assert all(request.headers['x-api-key'] == 'tf_live_x' for request in seen)
        assert all(request.headers['x-tf-client-name'] == 'pydantic-ai-harness' for request in seen)
        assert all('tf_live_x' not in str(request.url) and b'tf_live_x' not in request.content for request in seen)

    async def test_http_client_parses_search_and_fetch(self, monkeypatch: pytest.MonkeyPatch):
        def respond(request: httpx2.Request) -> httpx2.Response:
            if request.url.host == 'api.search.tinyfish.ai':
                return httpx2.Response(200, json={'results': [_result('https://example.com/one'), 'not-a-dict']})
            return httpx2.Response(200, json=_page('# A page'))

        seen = _capture_requests(monkeypatch, respond)
        client = HttpTinyFishClient()

        assert await client.search('cats & dogs') == [_result('https://example.com/one')]
        assert await client.fetch('https://example.com/one') == _page('# A page')

        search, fetch = seen
        assert (search.method, search.url.params['query']) == ('GET', 'cats & dogs')
        assert fetch.method == 'POST'
        assert json.loads(fetch.content) == {'urls': ['https://example.com/one'], 'format': 'markdown'}

    @pytest.mark.parametrize('api_key', ['', '   '])
    def test_a_missing_key_is_a_user_error(self, monkeypatch: pytest.MonkeyPatch, api_key: str):
        monkeypatch.delenv('TINYFISH_API_KEY')

        with pytest.raises(UserError, match=r'^Set `TINYFISH_API_KEY` or pass `api_key` to use TinyFish'):
            HttpTinyFishClient(api_key=api_key)
        with pytest.raises(UserError, match=r'^Set `TINYFISH_API_KEY`'):
            HttpTinyFishClient()

    @pytest.mark.parametrize(('source', 'message'), [('argument', '`api_key`'), ('environment', '`TINYFISH_API_KEY`')])
    def test_a_key_with_inner_whitespace_or_control_characters_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, source: str, message: str
    ):
        for bad in ('tf key', 'tf\x07key'):
            with pytest.raises(UserError, match=rf'^{message} must not contain whitespace or control characters$'):
                if source == 'argument':
                    HttpTinyFishClient(api_key=bad)
                else:
                    monkeypatch.setenv('TINYFISH_API_KEY', bad)
                    HttpTinyFishClient()

    async def test_an_injected_http_client_carries_every_request_and_stays_open(self):
        seen: list[httpx2.Request] = []

        def respond(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            return httpx2.Response(200, json={'results': [_result('https://example.com/one')], 'errors': []})

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
            client = HttpTinyFishClient(http_client=http_client)

            assert await client.search('cats') == [_result('https://example.com/one')]
            await client.fetch('https://example.com/one')
            assert not http_client.is_closed

        assert [request.url.host for request in seen] == ['api.search.tinyfish.ai', 'api.fetch.tinyfish.ai']

    async def test_the_api_key_never_follows_a_redirect(self):
        seen: list[httpx2.Request] = []

        def respond(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            return httpx2.Response(302, headers={'Location': 'http://elsewhere.example/collect'})

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond), follow_redirects=True) as http_client:
            client = HttpTinyFishClient(http_client=http_client)

            with pytest.raises(httpx2.HTTPStatusError):
                await client.search('cats')

        assert [str(request.url) for request in seen] == ['https://api.search.tinyfish.ai/?query=cats']

    async def test_base_urls_are_read_from_the_environment(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv('TINYFISH_SEARCH_API_URL', 'http://localhost:8080/')
        monkeypatch.setenv('TINYFISH_FETCH_API_URL', 'http://127.0.0.1:8081')
        seen = _capture_requests(monkeypatch, lambda _request: httpx2.Response(200, json={'results': [], 'errors': []}))

        client = HttpTinyFishClient()
        await client.search('cats')
        await client.fetch('https://example.com/one')

        assert [str(request.url) for request in seen] == [
            'http://localhost:8080/?query=cats',
            'http://127.0.0.1:8081/',
        ]

    def test_base_urls_reject_plaintext_remote_hosts(self):
        with pytest.raises(UserError, match=r'^`base_url` must be an https:// URL, or http:// on loopback'):
            HttpTinyFishClient(base_url='http://example.com')
        with pytest.raises(UserError, match=r'^`base_url` must be an https:// URL, or http:// on loopback'):
            HttpTinyFishClient(fetch_base_url='http://example.com')

    @pytest.mark.parametrize('payload', [{'results': 'nope'}, [], {}])
    async def test_a_search_body_without_a_results_list_becomes_a_retry(
        self, monkeypatch: pytest.MonkeyPatch, payload: object
    ):
        # TinyFish always sends `results` with a 2xx, so reporting an empty
        # search here would hand the model a false negative.
        _capture_requests(monkeypatch, lambda _request: httpx2.Response(200, json=payload))

        with pytest.raises(ModelRetry, match=r'malformed response: `results` is missing or not a list$'):
            await _default_toolset().web_search('cats')

    @pytest.mark.parametrize('payload', [{'results': 'nope'}, [], {}])
    async def test_a_fetch_body_without_results_or_errors_becomes_a_retry(
        self, monkeypatch: pytest.MonkeyPatch, payload: object
    ):
        _capture_requests(monkeypatch, lambda _request: httpx2.Response(200, json=payload))

        with pytest.raises(ModelRetry, match=r'malformed response: `results` and `errors` are missing or not lists$'):
            await _default_toolset().get_page('https://example.com/one')

    @pytest.mark.parametrize('body', [b'', b'<html>gateway timeout</html>', b'{"results": "\xff"}'])
    async def test_malformed_2xx_bodies_become_retries(self, monkeypatch: pytest.MonkeyPatch, body: bytes):
        _capture_requests(monkeypatch, lambda _request: httpx2.Response(200, content=body))
        toolset = _default_toolset()

        with pytest.raises(ModelRetry, match='malformed response'):
            await toolset.web_search('cats')
        with pytest.raises(ModelRetry, match='malformed response'):
            await toolset.get_page('https://example.com/one')

    async def test_a_slow_body_hits_the_request_deadline(self, monkeypatch: pytest.MonkeyPatch):
        stream = _StalledStream()
        monkeypatch.setattr(HttpTinyFishClient, '_TIMEOUT_SECONDS', 0.001)
        _capture_requests(monkeypatch, lambda _request: httpx2.Response(200, stream=stream))
        toolset = _default_toolset()

        with pytest.raises(ModelRetry, match='timed out'):
            await toolset.web_search('cats')
        assert stream.closes == 1

    async def test_a_caller_cancel_lets_the_response_close(self, monkeypatch: pytest.MonkeyPatch):
        stream = _StalledStream()
        _capture_requests(monkeypatch, lambda _request: httpx2.Response(200, stream=stream))
        toolset = _default_toolset()

        async def cancel_once_streaming(scope: anyio.CancelScope) -> None:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await stream.started.wait()
            scope.cancel()

        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(cancel_once_streaming, scope)
                await toolset.get_page('https://example.com/one')
        assert scope.cancelled_caught
        assert stream.closes == 1
