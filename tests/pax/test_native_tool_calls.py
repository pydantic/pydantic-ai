"""Tool calls a provider runs itself show like function tool calls, marked with the provider."""

import io

from inline_snapshot import snapshot
from rich.console import Console

from pydantic_ai.messages import (
    AgentStreamEvent,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai_pax import StreamRenderer
from pydantic_ai_pax.builtin_plugins.web.protocol import EventTranslator, Item, ItemAdded, ToolDone, history_entries
from pydantic_ai_pax.ui.menus.task_view import transcript_blocks
from pydantic_ai_pax.ui.rendering.history import render_history
from pydantic_ai_pax.ui.rendering.native_tool_calls import native_call, native_result
from tests.pax.test_task_view import task

SEARCH = NativeToolCallPart('web_search', {'query': 'pydantic ai'}, 'ws1', provider_name='anthropic')
SEARCH_RESULT = NativeToolReturnPart(
    'web_search',
    [
        {'type': 'web_search_result', 'title': 'Docs', 'url': 'https://ai.pydantic.dev/'},
        {'type': 'web_search_result', 'title': 'Repo', 'url': 'https://github.com/pydantic/pydantic-ai'},
    ],
    'ws1',
    provider_name='anthropic',
)
MCP = NativeToolCallPart(
    'mcp_server:linear',
    {'action': 'call_tool', 'tool_name': 'list_issues', 'tool_args': {'team': 'AI'}},
    'mcp1',
    provider_name='claude-agent',
)
MCP_RESULT = NativeToolReturnPart(
    'mcp_server:linear',
    {'content': [{'type': 'text', 'text': 'no access\nretry later'}], 'is_error': True},
    'mcp1',
    provider_name='claude-agent',
)


def test_mcp_call_names_server_and_tool_with_its_arguments() -> None:
    assert native_call(MCP) == snapshot(
        ToolCallPart(tool_name='linear/list_issues (claude-agent)', args={'team': 'AI'}, tool_call_id='mcp1')
    )


def test_other_results_show_as_the_model_got_them() -> None:
    code = NativeToolReturnPart('code_execution', {'stdout': '4', 'content': [{'type': 'image'}]}, 'c1')
    assert native_result(code).content == '{"stdout":"4","content":[{"type":"image"}]}'
    assert native_result(code).tool_name == 'code_execution (provider)'


def test_results_keep_a_failed_outcome_and_survive_malformed_urls() -> None:
    failed = NativeToolReturnPart('web_search', {'error_code': 'unavailable'}, 'ws2', outcome='failed')
    assert native_result(failed).outcome == 'failed'
    assert native_result(failed).content == '{"error_code":"unavailable"}'
    assert native_result(NativeToolReturnPart('mcp_server:x', {'error': 'boom'}, 'm4')).outcome == 'failed'
    malformed = NativeToolReturnPart('mcp_server:docs', {'structuredContent': {'url': 'http://[oops'}}, 'm2')
    assert native_result(malformed).content == '1 result: link'
    mcp = NativeToolReturnPart(
        'mcp_server:docs', {'content': [{'type': 'text', 'text': 'denied'}], 'structuredContent': {'url': '/x'}}, 'm3'
    )
    assert native_result(mcp).content == 'denied'


def test_deeply_nested_results_do_not_recurse_without_bound() -> None:
    nested: object = {'url': 'https://deep.example/'}
    for _ in range(5000):
        nested = [nested]
    assert native_result(
        NativeToolReturnPart('mcp_server:x', {'url': 'https://a.example/', 'more': nested}, 'm5')
    ).content == ('1 result: a.example')


def test_task_view_lists_native_calls() -> None:
    record = task()
    record.messages = [ModelResponse(parts=[MCP])]
    assert transcript_blocks(record)[-1] == '- `linear/list_issues (claude-agent) {"team":"AI"}`'


async def test_stream_shows_native_calls_and_result_summaries() -> None:
    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output, width=100), stop_loading=lambda: None)
    for index, part in enumerate((SEARCH, SEARCH_RESULT, MCP, MCP_RESULT)):
        await renderer.on_stream_event(PartStartEvent(index=index, part=part))
        await renderer.on_stream_event(PartEndEvent(index=index, part=part))
    await renderer.finish()
    assert output.getvalue() == (
        '● web_search (anthropic) query="pydantic ai"\n'
        '  ⎿ 2 results: ai.pydantic.dev, github.com\n'
        '\n'
        '● linear/list_issues (claude-agent) team="AI"\n'
        '  ⎿ no access\n'
        '\n'
    )


async def test_resumed_history_shows_native_calls() -> None:
    output = io.StringIO()
    console = Console(file=output, width=100)
    messages = [
        ModelRequest(parts=[UserPromptPart('search')]),
        ModelResponse(parts=[SEARCH, SEARCH_RESULT, TextPart('Found it.')]),
    ]
    await render_history(messages, console=console, renderer=StreamRenderer(console, stop_loading=lambda: None))
    assert (
        '● web_search (anthropic) query="pydantic ai"\n  ⎿ 2 results: ai.pydantic.dev, github.com\n'
        in output.getvalue()
    )


async def test_plugin_renderers_see_the_same_native_events_live_and_resumed() -> None:
    seen: list[AgentStreamEvent] = []

    def record(event: AgentStreamEvent) -> None:
        seen.append(event)

    live = StreamRenderer(Console(file=io.StringIO()), stop_loading=lambda: None, renderers=[record], smooth=False)
    for index, part in enumerate((SEARCH, SEARCH_RESULT)):
        await live.on_stream_event(PartStartEvent(index=index, part=part))
        await live.on_stream_event(PartEndEvent(index=index, part=part))
    live_events, seen[:] = list(seen), []
    console = Console(file=io.StringIO())
    resumed = StreamRenderer(console, stop_loading=lambda: None, renderers=[record], smooth=False)
    await render_history([ModelResponse(parts=[SEARCH, SEARCH_RESULT])], console=console, renderer=resumed)
    assert seen == live_events


def test_web_shows_native_calls_live_and_from_history() -> None:
    translate = EventTranslator().translate
    assert translate(PartStartEvent(index=0, part=SEARCH)) == []
    [added] = translate(PartEndEvent(index=0, part=SEARCH))
    assert isinstance(added, ItemAdded)
    assert added.item == snapshot(
        Item(id='ws1', kind='tool', name='web_search (anthropic)', args='{"query":"pydantic ai"}', state='running')
    )
    assert translate(PartStartEvent(index=1, part=MCP_RESULT)) == [
        ToolDone(id='mcp1', text='{"error":"no access\\nretry later"}', state='done')
    ]

    entries = history_entries([ModelResponse(parts=[MCP, MCP_RESULT])])
    assert entries[0] == Item(
        id='mcp1',
        kind='tool',
        name='linear/list_issues (claude-agent)',
        args='{"team":"AI"}',
        text='{"error":"no access\\nretry later"}',
        state='done',
    )
