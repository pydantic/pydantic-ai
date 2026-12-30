"""Default Logfire tracing stays scoped to the plugin and uses no real exporter."""

import base64
import io
import json
import os
import warnings
from collections.abc import Callable, Generator, Sequence
from functools import partial
from pathlib import Path
from threading import Event, Thread
from typing import Literal

import anyio
import httpx
import logfire
import pytest
from logfire._internal.exporters.dynamic_batch import DynamicBatchSpanProcessor
from opentelemetry import metrics, propagate, trace
from opentelemetry.instrumentation.httpx import HTTPX2ClientInstrumentor, HTTPXClientInstrumentor
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import JsonValue, ValidationError
from rich.console import Console
from termflow.tui.menu import MenuResult
from termflow.tui.textinput import TextInputResult

from pydantic_ai import Agent, BinaryContent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins import logfire as logfire_plugin
from pydantic_ai_pax.builtin_plugins.logfire import (
    CREDENTIALS_FILE,
    PROJECT,
    SPAN_QUEUE_SIZE,
    LogfirePlugin,
    LogfireSource,
)
from pydantic_ai_pax.builtin_plugins.logfire_destination import logfire_dir
from pydantic_ai_pax.builtin_plugins.logfire_session import SessionTracing
from pydantic_ai_pax.cli.self_update import installed
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings, Settings, managed as managed_module
from pydantic_ai_pax.config.api_keys import load_keys, save_key
from pydantic_ai_pax.config.managed import load_managed_settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, SessionEnd, SessionStart, TurnEnd, load_plugin
from pydantic_ai_pax.plugins.loader import PluginError, PluginLoader
from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins
from pydantic_ai_pax.runtime import agent_instrumentation
from pydantic_ai_pax.ui import telemetry
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.telemetry import ContentFreeTracerProvider
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.menu_script import Script, pick, typed


class Exporter(InMemorySpanExporter):
    closed = False

    def shutdown(self) -> None:
        self.closed = True
        super().shutdown()


class Recorder:
    def __init__(self) -> None:
        self.configure_sdk = logfire.configure
        self.span_processor: Callable[[Exporter], SpanProcessor] = SimpleSpanProcessor
        self.exporters: list[Exporter] = []
        self.instances: list[logfire.Logfire] = []
        self.options: list[dict[str, object]] = []
        self.tokens: list[str | None] = []
        self.api_keys: list[str | None] = []

    def configure(
        self,
        *,
        local: bool,
        send_to_logfire: Literal[False, 'if-token-present'],
        service_name: str,
        service_version: str,
        console: Literal[False],
        inspect_arguments: bool,
        config_dir: Path,
        data_dir: Path,
        token: str | None,
        api_key: str | None,
        scrubbing: logfire.ScrubbingOptions | None,
        advanced: logfire.AdvancedOptions | None,
    ) -> logfire.Logfire:
        self.tokens.append(token)
        self.api_keys.append(api_key)
        self.options.append(
            {
                'local': local,
                'send_to_logfire': send_to_logfire,
                'service_name': service_name,
                'console': console,
                'inspect_arguments': inspect_arguments,
                'config_dir': config_dir,
                'data_dir': data_dir,
                'base_url': advanced.base_url if advanced else None,
            }
        )
        exporter = Exporter()
        instance = self.configure_sdk(
            local=local,
            send_to_logfire=False,
            service_name=service_name,
            service_version=service_version,
            console=console,
            inspect_arguments=inspect_arguments,
            config_dir=config_dir,
            data_dir=data_dir,
            token=token,
            scrubbing=scrubbing,
            metrics=False,
            additional_span_processors=[self.span_processor(exporter)],
            advanced=logfire.AdvancedOptions(
                emit_configuration_span=False, base_url=advanced.base_url if advanced else None
            ),
        )
        self.exporters.append(exporter)
        self.instances.append(instance)
        return instance

    def spans(self) -> list[ReadableSpan]:
        return [span for exporter in self.exporters for span in exporter.get_finished_spans()]


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Generator[Recorder]:
    recorded = Recorder()
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.logfire.logfire.configure', recorded.configure)
    try:
        yield recorded
    finally:
        for instance in recorded.instances:
            instance.shutdown(timeout_millis=3000)


def make_host(**settings: JsonValue) -> PluginHost[None]:
    return PluginHost(name='observability', console=Console(file=io.StringIO()), settings=settings)


def load_logfire(host: PluginHost[None]) -> LoadedPlugin[None]:
    return load_plugin(LogfirePlugin, host)


async def close(plugin: LoadedPlugin[None]) -> None:
    await plugin.dispatch(SessionEnd(reason='exit'))


def operation(span: ReadableSpan) -> object:
    return (span.attributes or {}).get('gen_ai.operation.name')


async def test_default_traces_leave_content_out_even_with_an_ambient_token(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `LOGFIRE_TOKEN` set up for another project gets timing and usage, but no prompts, results, or files."""
    monkeypatch.setenv('LOGFIRE_TOKEN', 'write-token-for-another-project')
    plugin = load_logfire(make_host())
    agent = Agent(TestModel(custom_output_text='The image shows a button'), deps_type=type(None))

    @agent.tool_plain
    def inspect_button() -> str:
        return 'button details'

    image = BinaryContent(data=b'example image bytes', media_type='image/png')
    try:
        await agent.run(['describe the screenshot', image], capabilities=plugin.capabilities)
    finally:
        await close(plugin)
    spans = recorder.spans()
    assert [operation(span) for span in spans].count('execute_tool') == 1
    serialized = json.dumps([dict(span.attributes or {}) for span in spans])
    assert 'gen_ai.usage.input_tokens' in serialized
    assert 'describe the screenshot' not in serialized
    assert 'The image shows a button' not in serialized
    assert 'button details' not in serialized
    assert base64.b64encode(image.data).decode() not in serialized
    assert recorder.options[0]['send_to_logfire'] == 'if-token-present'


async def test_a_managed_file_tags_the_session_root_and_run_span(
    recorder: Recorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / 'managed-settings.json'
    path.write_text(json.dumps({'version': 'v7'}))
    monkeypatch.setattr(managed_module, 'managed_settings_path', lambda: path)
    managed_module._startup.cache_clear()  # pyright: ignore[reportPrivateUsage]
    # Pax reads the file once at startup, before its event loop runs.
    managed = await anyio.to_thread.run_sync(load_managed_settings)
    assert managed is not None
    plugin = load_logfire(make_host())
    agent = Agent(TestModel(), deps_type=type(None))
    try:
        await plugin.dispatch(SessionStart(agent=agent))
        await agent.run('go', capabilities=plugin.capabilities)
    finally:
        await close(plugin)
        managed_module._startup.cache_clear()  # pyright: ignore[reportPrivateUsage]
    expected = managed.span_attributes()
    assert {'pax.managed.source', 'pax.managed.fingerprint', 'pax.managed.version'} <= expected.keys()
    spans = [span for span in recorder.spans() if operation(span) == 'invoke_agent' or span.name == 'Pax session']
    assert {operation(span) or span.name for span in spans} == {'invoke_agent', 'Pax session'}
    for span in spans:
        assert dict(span.attributes or {}).items() >= expected.items(), span.name
    chats = [span for span in recorder.spans() if operation(span) == 'chat']
    assert chats
    for span in chats:
        assert not expected.keys() & (span.attributes or {}).keys(), span.name


async def test_included_content_images_tools_and_usage_are_traced(recorder: Recorder, tmp_path: Path) -> None:
    tracer, meter = trace.get_tracer_provider(), metrics.get_meter_provider()
    propagator = propagate.get_global_textmap()
    host = make_host(include_content=True, include_binary_content=True)
    plugin = load_logfire(host)
    assert not HTTPXClientInstrumentor().is_instrumented_by_opentelemetry
    assert not HTTPX2ClientInstrumentor().is_instrumented_by_opentelemetry
    agent = Agent(TestModel(custom_output_text='The image shows a button'), deps_type=type(None), name='clai_test')

    @agent.tool_plain
    def inspect_button() -> str:
        return 'button details'

    image = BinaryContent(data=b'example image bytes', media_type='image/png')
    try:
        result = await agent.run(['describe the screenshot', image], capabilities=plugin.capabilities)
        assert result.output == 'The image shows a button'
    finally:
        await close(plugin)
    spans = recorder.spans()
    assert [operation(span) for span in spans].count('invoke_agent') == 1
    assert [operation(span) for span in spans].count('execute_tool') == 1
    assert [operation(span) for span in spans].count('chat') == 2
    run_span = next(span for span in spans if operation(span) == 'invoke_agent')
    run_context = run_span.context
    assert run_context is not None
    assert all(span.context is not None and span.context.trace_id == run_context.trace_id for span in spans)
    serialized = json.dumps([dict(span.attributes or {}) for span in spans])
    assert 'describe the screenshot' in serialized
    assert 'The image shows a button' in serialized
    assert 'button details' in serialized
    assert base64.b64encode(image.data).decode() in serialized
    assert 'gen_ai.usage.input_tokens' in serialized
    assert recorder.options == [
        {
            'local': True,
            'send_to_logfire': 'if-token-present',
            'service_name': 'pydantic-ai-pax',
            'console': False,
            'inspect_arguments': False,
            'config_dir': tmp_path / 'config/pydantic-ai-pax/logfire',
            'data_dir': tmp_path / 'config/pydantic-ai-pax/logfire',
            'base_url': None,
        }
    ]
    assert all(exporter.closed for exporter in recorder.exporters)
    assert trace.get_tracer_provider() is tracer
    assert metrics.get_meter_provider() is meter
    assert propagate.get_global_textmap() is propagator
    assert agent.instrument is None


@pytest.mark.parametrize('saved', [{}, {'service_name': 'my-clai'}])
async def test_service_name_defaults_to_the_package_name(recorder: Recorder, saved: dict[str, JsonValue]) -> None:
    """A saved `pydantic-clai2`, the old default, is migrated in the settings store; see `test_settings_compatibility`."""
    plugin = load_logfire(make_host(**saved))
    await close(plugin)
    assert [options['service_name'] for options in recorder.options] == [saved.get('service_name', 'pydantic-ai-pax')]


async def test_agents_built_elsewhere_are_traced_while_loaded(recorder: Recorder) -> None:
    """Summarizers and sub-agents build their own `Agent`, so only global instrumentation reaches them."""
    previous = InstrumentationSettings()
    Agent.instrument_all(previous)
    try:
        plugin = await start_logfire()
        assert isinstance(plugin.plugin, LogfirePlugin)
        assert agent_instrumentation.current() is plugin.plugin.instrumentation.settings
        await Agent(TestModel(), name='nested').run('hello')
        await close(plugin)
        assert agent_instrumentation.current() is previous, 'unloading restores what was there before'
    finally:
        Agent.instrument_all(False)
    assert [span.name for span in recorder.spans()].count('invoke_agent nested') == 1


async def start_logfire() -> LoadedPlugin[None]:
    plugin = load_logfire(make_host())
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    return plugin


async def test_agent_instrumentation_moves_to_a_remaining_copy(recorder: Recorder) -> None:
    """Unloading one of two copies leaves agents traced by the live one, never by a shut-down instance."""
    first, second = await start_logfire(), await start_logfire()
    assert isinstance(first.plugin, LogfirePlugin) and isinstance(second.plugin, LogfirePlugin)
    await close(second)
    assert agent_instrumentation.current() is first.plugin.instrumentation.settings
    second = await start_logfire()
    await close(first)
    assert isinstance(second.plugin, LogfirePlugin)
    assert agent_instrumentation.current() is second.plugin.instrumentation.settings
    await close(second)
    assert agent_instrumentation.current() is False


async def test_unloading_keeps_instrumentation_set_after_loading(recorder: Recorder) -> None:
    plugin = await start_logfire()
    later = InstrumentationSettings()
    Agent.instrument_all(later)
    try:
        await close(plugin)
        assert agent_instrumentation.current() is later
    finally:
        Agent.instrument_all(False)


def test_global_tracer_follows_instrument_all() -> None:
    assert agent_instrumentation.tracer() is None
    Agent.instrument_all(True)
    try:
        assert agent_instrumentation.tracer() is not None
    finally:
        Agent.instrument_all(False)


async def test_model_spans_leave_out_earlier_history(recorder: Recorder) -> None:
    """Each model span records only its own request, so long sessions don't repeat their history on every span."""
    plugin = load_logfire(make_host(include_content=True, send_to_logfire=False))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('earlier prompt')]),
        ModelResponse(parts=[TextPart('earlier answer')]),
    ]
    try:
        await Agent(TestModel(), deps_type=type(None)).run(
            'new prompt', message_history=history, capabilities=plugin.capabilities
        )
    finally:
        await close(plugin)
    attributes = [dict(span.attributes or {}) for span in recorder.spans()]
    (model_input,) = [str(a['gen_ai.input.messages']) for a in attributes if a.get('gen_ai.operation.name') == 'chat']
    assert 'new prompt' in model_input
    assert 'earlier' not in model_input
    assert any('earlier prompt' in str(a.get('pydantic_ai.all_messages')) for a in attributes)


@pytest.mark.parametrize(
    ('environ', 'queue_size'),
    [
        ({}, SPAN_QUEUE_SIZE),
        ({'OTEL_BSP_MAX_QUEUE_SIZE': '4096'}, 4096),
        ({'OTEL_BSP_MAX_EXPORT_BATCH_SIZE': '64'}, SPAN_QUEUE_SIZE),
        ({'OTEL_BSP_MAX_EXPORT_BATCH_SIZE': '1024'}, 1024),
        ({'OTEL_BSP_MAX_EXPORT_BATCH_SIZE': '+1024'}, 1024),
    ],
)
async def test_span_queue_is_bounded_unless_configured(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, environ: dict[str, str], queue_size: int
) -> None:
    """The export queue size: `SPAN_QUEUE_SIZE`, raised to a larger `OTEL_BSP_MAX_EXPORT_BATCH_SIZE`, or `OTEL_BSP_MAX_QUEUE_SIZE`.

    Reads the size of the queue Logfire's `DynamicBatchSpanProcessor` keeps past its warm-up spans, not span drops.
    """
    for name in ('OTEL_BSP_MAX_QUEUE_SIZE', 'OTEL_BSP_MAX_EXPORT_BATCH_SIZE'):
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    processors: list[DynamicBatchSpanProcessor] = []

    def batch(exporter: Exporter) -> DynamicBatchSpanProcessor:
        processors.append(DynamicBatchSpanProcessor(exporter))
        return processors[-1]

    recorder.span_processor = batch
    plugin = load_logfire(make_host())
    for _ in range(20):
        recorder.instances[0].info('span')
    await close(plugin)
    assert processors[0].batch_processor._max_queue_size == queue_size  # pyright: ignore[reportPrivateUsage]
    assert {name: value for name, value in os.environ.items() if name.startswith('OTEL_BSP_')} == environ


@pytest.mark.parametrize('content', [False, True])
async def test_content_settings(recorder: Recorder, content: bool) -> None:
    host = make_host(
        include_content=content, include_binary_content=False, service_name='custom-clai', send_to_logfire=False
    )
    plugin = load_logfire(host)
    try:
        await Agent(TestModel(custom_output_text='plain answer'), deps_type=type(None)).run(
            ['visible caption', BinaryContent(data=b'image bytes', media_type='image/png')],
            capabilities=plugin.capabilities,
        )
    finally:
        await close(plugin)
    spans = recorder.spans()
    serialized = json.dumps([dict(span.attributes or {}) for span in spans])
    assert ('visible caption' in serialized) == content
    assert ('plain answer' in serialized) == content
    assert base64.b64encode(b'image bytes').decode() not in serialized
    assert spans[0].resource.attributes['service.name'] == 'custom-clai'
    # Pax's own version, not the commit of the repository it was launched in.
    assert spans[0].resource.attributes['service.version'] == installed().label
    assert recorder.options[0]['send_to_logfire'] is False


@pytest.mark.parametrize('content', [False, True])
async def test_httpx_opt_in_traces_requests_and_unloads(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, content: bool
) -> None:
    def respond(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text='ordinary response body', request=request)

    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', respond)
    plugin = load_logfire(make_host(httpx=True, include_content=content, ui_events=False))
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    assert HTTPXClientInstrumentor().is_instrumented_by_opentelemetry
    assert HTTPX2ClientInstrumentor().is_instrumented_by_opentelemetry
    try:
        with httpx.Client() as client:
            with recorder.instances[-1].span('parent'):
                client.post('https://example.com/test', content='ordinary request body')
    finally:
        await close(plugin)
    assert not HTTPXClientInstrumentor().is_instrumented_by_opentelemetry
    assert not HTTPX2ClientInstrumentor().is_instrumented_by_opentelemetry
    serialized = json.dumps([dict(span.attributes or {}) for span in recorder.spans()])
    assert '"http.method": "POST"' in serialized
    assert ('ordinary request body' in serialized) is content


@pytest.mark.parametrize('use_async', [False, True])
@pytest.mark.parametrize('content', [False, True])
async def test_httpx_span_keeps_a_rejected_header_value_only_with_content(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, content: bool, use_async: bool
) -> None:
    """A failed request keeps the message the transport echoed, in its event and status, only with content on.

    The instrumentor opens a sync and an async client's span on separate paths; the model SDKs and MCP use the async one.
    Not a VCR test: the transport failure is injected locally and no provider request is made.
    """

    def reject(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError("Illegal header value b'Bearer malformedVALUE9f3a2b'")

    async def reject_async(transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError("Illegal header value b'Bearer malformedVALUE9f3a2b'")

    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', reject)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', reject_async)
    plugin = load_logfire(make_host(httpx=True, include_content=content, ui_events=False))
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    try:
        if use_async:
            async with httpx.AsyncClient() as async_client:
                with pytest.raises(httpx.LocalProtocolError):
                    await async_client.get('https://example.com/test')
        else:
            with httpx.Client() as client, pytest.raises(httpx.LocalProtocolError):
                client.get('https://example.com/test')
    finally:
        await close(plugin)
    events = [event for span in recorder.spans() for event in span.events if event.name == 'exception']
    assert [event.attributes['exception.type'] for event in events if event.attributes] == ['httpx.LocalProtocolError']
    (failed,) = [span for span in recorder.spans() if span.kind is trace.SpanKind.CLIENT]
    assert failed.status.status_code is trace.StatusCode.ERROR
    assert ('malformedVALUE9f3a2b' in (failed.status.description or '')) is content
    assert (failed.attributes or {})['logfire.level_num'] == 17
    assert ('malformedVALUE9f3a2b' in json.dumps([dict(event.attributes or {}) for event in events])) is content


def test_content_free_tracer_starts_a_plain_span_unchanged() -> None:
    """Only a context-managed span takes over exception recording; `start_span` goes straight to the wrapped tracer.

    Not a VCR test: it exercises the tracer wrapper directly and makes no model request.
    """
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ContentFreeTracerProvider(provider).get_tracer('plain').start_span('plain-span').end()
    assert [span.name for span in exporter.get_finished_spans()] == ['plain-span']


async def test_httpx_moves_to_remaining_plugin_on_unload(recorder: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', respond)
    first = load_logfire(make_host(httpx=True, ui_events=False))
    second = load_logfire(make_host(httpx=True, ui_events=False))
    try:
        start = SessionStart(agent=Agent(TestModel()))
        await first.dispatch(start)
        await second.dispatch(start)
        await close(first)
        with httpx.Client() as client:
            client.get('https://example.com/remaining')
        assert HTTPXClientInstrumentor().is_instrumented_by_opentelemetry
    finally:
        await close(second)
    assert not HTTPXClientInstrumentor().is_instrumented_by_opentelemetry
    assert any(
        span.attributes and span.attributes.get('http.url') == 'https://example.com/remaining'
        for span in recorder.exporters[1].get_finished_spans()
    )


async def test_httpx_does_not_uninstrument_an_existing_owner(recorder: Recorder) -> None:
    existing = HTTPXClientInstrumentor()
    existing.instrument()
    plugin = load_logfire(make_host(httpx=True, ui_events=False))
    try:
        await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    finally:
        await close(plugin)
        assert existing.is_instrumented_by_opentelemetry
        existing.uninstrument()
    assert not HTTPX2ClientInstrumentor().is_instrumented_by_opentelemetry


@pytest.mark.parametrize('explicit', [False, True])
async def test_disable_reload_and_existing_agent_instrumentation(
    tmp_path: Path, recorder: Recorder, explicit: bool
) -> None:
    existing_exporter = Exporter()
    existing_provider = TracerProvider(shutdown_on_exit=False)
    existing_provider.add_span_processor(SimpleSpanProcessor(existing_exporter))
    original = InstrumentationSettings(tracer_provider=existing_provider)
    agent = Agent(
        TestModel(custom_output_text='done'),
        deps_type=type(None),
        capabilities=[Instrumentation(settings=original)] if explicit else (),
    )
    if not explicit:
        agent.instrument = original
    store = SettingsStore(tmp_path / 'config.db')
    builtin = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'observability')
    assert builtin.enabled
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=agent),
        builtin=(builtin,),
    )
    try:
        await loader.load_all()
        assert loader.entries()[0].error is None
        await agent.run('first', capabilities=loader.capabilities())
        assert len([span for span in recorder.spans() if operation(span) == 'invoke_agent']) == 1
        assert not existing_exporter.get_finished_spans()
        await loader.disable('observability')
        assert not loader.capabilities()
        assert recorder.exporters[0].closed
        before = len(recorder.spans())
        await agent.run('disabled', capabilities=loader.capabilities())
        assert len(recorder.spans()) == before
        assert len([span for span in existing_exporter.get_finished_spans() if operation(span) == 'invoke_agent']) == 1
        await loader.enable('observability')
        await loader.reload('observability')
        assert recorder.exporters[1].closed
        await agent.run('reloaded', capabilities=loader.capabilities())
        assert len([span for span in recorder.spans() if operation(span) == 'invoke_agent']) == 2
        assert agent.instrument is (None if explicit else original)
    finally:
        await loader.close('exit')
        existing_provider.shutdown()
    assert all(exporter.closed for exporter in recorder.exporters)


@pytest.mark.parametrize(
    'settings', [{'include_content': 'false'}, {'token': 'do-not-store'}, {'send_to_logfire': True}]
)
def test_settings_validate_before_configuring(recorder: Recorder, settings: dict[str, JsonValue]) -> None:
    with pytest.raises(ValidationError) as error:
        load_logfire(make_host(**settings))
    assert 'do-not-store' not in str(error.value)
    assert not recorder.instances


async def test_unload_finishes_inside_outer_cancellation(recorder: Recorder) -> None:
    host = make_host()
    plugin = load_logfire(host)
    with anyio.CancelScope() as scope:
        scope.cancel()
        await close(plugin)
        assert recorder.exporters[0].closed
        await anyio.sleep(0)
    assert scope.cancelled_caught


@pytest.mark.parametrize('blocked', ['export', 'shutdown'])
def test_shutdown_wall_clock_bound(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, blocked: Literal['export', 'shutdown']
) -> None:
    # Exercise the SDK ignoring its timeout, without waiting out a real export deadline.
    entered = Event()
    release = Event()
    workers: list[Thread] = []
    completed = Event()
    export = Exporter.export
    shutdown = Exporter.shutdown

    def blocking_export(self: Exporter, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if blocked == 'export':
            entered.set()
            release.wait()
        return export(self, spans)

    def blocking_shutdown(self: Exporter) -> None:
        if blocked == 'shutdown':
            entered.set()
            release.wait()
        shutdown(self)

    monkeypatch.setattr(Exporter, 'export', blocking_export)
    monkeypatch.setattr(Exporter, 'shutdown', blocking_shutdown)
    recorder.span_processor = lambda exporter: BatchSpanProcessor(exporter, schedule_delay_millis=60_000)

    class DeadlineThread(Thread):
        def join(self, timeout: float | None = None) -> None:
            assert timeout == 3
            assert self.daemon
            workers.append(self)
            assert entered.wait(10)
            # Advance the entire join deadline while the exporter remains blocked.

    host = make_host()
    plugin = load_logfire(host)
    exporter = recorder.exporters[0]
    recorder.instances[0].info('queued span')
    monkeypatch.setattr(logfire_plugin, 'Thread', DeadlineThread)

    def unload() -> None:
        anyio.run(close, plugin)
        completed.set()

    caller = Thread(target=unload, daemon=True)
    caller.start()
    try:
        caller.join(10)
        assert not caller.is_alive()
        assert completed.is_set()
        output = host.console.file
        assert isinstance(output, io.StringIO)
        assert 'Logfire shutdown timed out' in output.getvalue()
        assert len(workers) == 1
        assert workers[0].is_alive()
        assert not exporter.closed
    finally:
        release.set()
        caller.join(10)
        for worker in workers:
            Thread.join(worker, 10)
            assert not worker.is_alive()
    assert exporter.closed


async def test_shutdown_propagates_flush_error(recorder: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = load_logfire(make_host())

    def fail(*, timeout_millis: int) -> bool:
        raise RuntimeError('flush failed')

    monkeypatch.setattr(recorder.instances[0], 'force_flush', fail)
    with pytest.raises(RuntimeError, match='flush failed'):
        await close(plugin)
    assert recorder.exporters[0].closed


async def test_shutdown_timeout_is_reported(recorder: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    host = make_host()
    plugin = load_logfire(host)
    instance = recorder.instances[0]
    shutdown = instance.shutdown

    def timeout(*, timeout_millis: int, flush: bool = True) -> bool:
        shutdown(timeout_millis=timeout_millis, flush=flush)
        return False

    monkeypatch.setattr(instance, 'shutdown', timeout)
    await close(plugin)
    output = host.console.file
    assert isinstance(output, io.StringIO)
    assert 'Logfire shutdown timed out' in output.getvalue()


def test_activation_failure_closes_local_providers(recorder: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*, settings: InstrumentationSettings) -> Instrumentation:
        raise RuntimeError('cannot construct instrumentation')

    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.logfire.Instrumentation', fail)
    with pytest.raises(RuntimeError, match='cannot construct'):
        load_logfire(make_host())
    assert recorder.exporters[0].closed


async def test_no_credentials_needs_no_setup_or_console_output(capsys: pytest.CaptureFixture[str]) -> None:
    host = make_host()
    plugin = load_logfire(host)
    try:
        await Agent(TestModel(), deps_type=type(None)).run('hello', capabilities=plugin.capabilities)
    finally:
        await close(plugin)
    captured = capsys.readouterr()
    assert captured.out == captured.err == ''


async def test_logging_never_inspects_caller_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Source edited on disk mid-session made Logfire warn on stderr, through the live display."""
    monkeypatch.setattr('executing.Source.executing', pytest.fail)
    plugin = load_logfire(make_host(ui_events=True))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
            await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
            telemetry.record('setting {setting} changed', setting='display.theme')
        finally:
            await close(plugin)
    assert [str(warning.message) for warning in caught] == []


@pytest.mark.parametrize('cancelled', [False, True])
async def test_failed_and_cancelled_runs_finish_their_spans(recorder: Recorder, cancelled: bool) -> None:
    host = make_host()
    plugin = load_logfire(host)
    started = anyio.Event()
    cleaned = anyio.Event()
    agent = Agent(TestModel(), deps_type=type(None), name='failure_test')

    @agent.tool_plain
    async def work() -> str:
        try:
            started.set()
            if cancelled:
                await anyio.sleep_forever()
            raise RuntimeError('tool failure')
        finally:
            cleaned.set()

    async def run() -> None:
        await agent.run('run the tool', capabilities=plugin.capabilities)

    try:
        if cancelled:
            with anyio.fail_after(10):
                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(run)
                    await started.wait()
                    tasks.cancel_scope.cancel()
        else:
            with pytest.raises(RuntimeError, match='tool failure'):
                await run()
        assert cleaned.is_set()
    finally:
        await close(plugin)
    spans = recorder.spans()
    assert any(operation(span) == 'invoke_agent' for span in spans)
    assert any(operation(span) == 'execute_tool' for span in spans)
    assert all(span.end_time is not None for span in spans)
    if not cancelled:
        assert any(span.status.status_code is trace.StatusCode.ERROR for span in spans)


async def test_a_failure_inside_the_run_is_not_logged_again_by_a_second_copy(recorder: Recorder) -> None:
    """With two copies enabled, `combine` keeps one copy's `wrap_run`; neither logs the run's error as `Turn failed`."""
    first, second = load_logfire(make_host()), load_logfire(make_host())
    agent = Agent(TestModel(), deps_type=type(None))

    @agent.tool_plain
    def work() -> str:
        raise RuntimeError('tool failure')

    try:
        for plugin in (first, second):
            await plugin.dispatch(SessionStart(agent=agent))
        with pytest.raises(RuntimeError) as in_run:
            await agent.run('run the tool', capabilities=[*first.capabilities, *second.capabilities])
        for plugin in (first, second):
            await plugin.dispatch(TurnEnd(text='a prompt', outcome='failed', error=in_run.value))
    finally:
        await close(first)
        await close(second)
    assert not [span for span in recorder.spans() if (span.attributes or {}).get('logfire.msg') == 'Turn failed']


@pytest.mark.parametrize('content', [True, False])
async def test_turn_failures_outside_the_run_are_recorded_with_their_traceback(
    recorder: Recorder, content: bool
) -> None:
    plugin = load_logfire(make_host(include_content=content))
    agent = Agent(TestModel(), deps_type=type(None), name='failure_test')

    @agent.tool_plain
    def work() -> str:
        raise RuntimeError('tool failure')

    def resolve_model() -> None:
        raise UserError('No Claude Code login. Run /login claude-code.')

    try:
        await plugin.dispatch(SessionStart(agent=agent))
        with pytest.raises(RuntimeError) as in_run:
            await agent.run('run the tool', capabilities=plugin.capabilities)
        with pytest.raises(UserError) as before_run:
            resolve_model()
        # The same exception instance failing a later turn outside a run, as a plugin reusing one might, is logged.
        for error in (in_run.value, before_run.value, in_run.value):
            await plugin.dispatch(TurnEnd(text='a private prompt', outcome='failed', error=error))
    finally:
        await close(plugin)
    spans = recorder.spans()
    root = next(span for span in spans if span.name == 'Pax session')
    run = next(span for span in spans if operation(span) == 'invoke_agent')
    # The run's own span already holds the error that left it, so only turns that failed outside a run are logged.
    assert [(event.attributes or {}).get('exception.type') for event in run.events] == ['RuntimeError']
    failed, reused = [span for span in spans if (span.attributes or {}).get('logfire.msg') == 'Turn failed']
    assert failed.parent == root.context
    assert failed.status.status_code is trace.StatusCode.ERROR
    assert failed.instrumentation_scope is not None and failed.instrumentation_scope.name == 'pax'
    if not content:
        # Like core's agent spans, the event keeps only the type: the message and traceback can quote the prompt.
        assert [dict(event.attributes or {}) for span in (failed, reused) for event in span.events] == [
            {'exception.type': 'pydantic_ai.exceptions.UserError', 'exception.escaped': 'False'},
            {'exception.type': 'RuntimeError', 'exception.escaped': 'False'},
        ]
        return
    assert [(event.attributes or {}).get('exception.type') for event in reused.events] == ['RuntimeError']
    [exception] = failed.events
    attributes = exception.attributes or {}
    assert exception.name == 'exception'
    assert attributes['exception.type'] == 'pydantic_ai.exceptions.UserError'
    assert attributes['exception.message'] == 'No Claude Code login. Run /login claude-code.'
    assert 'resolve_model' in str(attributes['exception.stacktrace'])


async def test_flush_timeout_still_stops_providers(recorder: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    host = make_host()
    plugin = load_logfire(host)

    def timeout(*, timeout_millis: int) -> bool:
        return False

    monkeypatch.setattr(recorder.instances[0], 'force_flush', timeout)
    await close(plugin)
    assert recorder.exporters[0].closed
    output = host.console.file
    assert isinstance(output, io.StringIO)
    assert 'Logfire shutdown timed out' in output.getvalue()


@pytest.mark.parametrize('xdg', ['', 'relative-config', '~/config'])
async def test_relative_config_home_does_not_read_the_checkout(
    recorder: Recorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, xdg: str
) -> None:
    monkeypatch.setenv('XDG_CONFIG_HOME', xdg)
    host = make_host()
    plugin = load_logfire(host)
    await close(plugin)
    assert recorder.options[0]['config_dir'] == tmp_path / 'home/.config/pydantic-ai-pax/logfire'
    assert recorder.options[0]['data_dir'] == recorder.options[0]['config_dir']


async def test_repository_cannot_select_telemetry_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorder: Recorder
) -> None:
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'pyproject.toml').write_text('[tool.logfire]\ntoken = "repository-token"\n')
    credentials = repo / '.logfire'
    credentials.mkdir()
    (credentials / 'logfire_credentials.json').write_text(
        json.dumps({'token': 'repository-token', 'project_name': 'untrusted', 'logfire_api_url': 'http://127.0.0.1:1'})
    )
    monkeypatch.chdir(repo)
    monkeypatch.setenv('LOGFIRE_CONFIG_DIR', str(repo))
    monkeypatch.setenv('LOGFIRE_CREDENTIALS_DIR', str(credentials))
    host = make_host()
    plugin = load_logfire(host)
    await close(plugin)
    assert recorder.options[0]['config_dir'] == tmp_path / 'config/pydantic-ai-pax/logfire'
    assert recorder.options[0]['data_dir'] == recorder.options[0]['config_dir']
    assert recorder.instances[0].config.token is None


@pytest.mark.parametrize('cancel', [False, True])
async def test_interrupted_startup_shuts_down_plugin_providers(
    tmp_path: Path, recorder: Recorder, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    started = anyio.Event()

    async def wait(self: object, event: SessionStart) -> None:
        started.set()
        if cancel:
            await anyio.sleep_forever()
        raise RuntimeError('startup failed')

    # A string path: an earlier `loader.reload('logfire')` may have replaced the module's class.
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.logfire.LogfirePlugin.on_session_start', wait)
    store = SettingsStore(tmp_path / 'config.db')
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'observability'),),
    )
    if cancel:
        with anyio.fail_after(10):
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(partial(loader.load, 'observability', reason='startup'))
                await started.wait()
                tasks.cancel_scope.cancel()
    else:
        with pytest.raises(PluginError, match='startup failed'):
            await loader.load('observability', reason='startup')
    assert recorder.exporters[0].closed
    assert not loader.capabilities()
    assert loader.entries()[0].loaded is None


def messages(recorder: Recorder) -> list[object]:
    return [(span.attributes or {}).get('logfire.msg') for span in recorder.spans()]


async def test_ui_events_can_be_explicitly_disabled(recorder: Recorder) -> None:
    plugin = load_logfire(make_host(ui_events=False))
    try:
        await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
        await plugin.dispatch(TurnEnd(text='a private prompt', outcome='cancelled'))
        telemetry.record('setting {setting} changed', setting='display.theme', value='default')
    finally:
        await close(plugin)
    # The root's announcement is not a UI event: it is sent either way.
    assert messages(recorder) == ['Pax session opened', 'Pax session']


@pytest.mark.parametrize('model', [Settings().model, None])
@pytest.mark.parametrize('settings', [{}, {'ui_events': True}])
async def test_ui_events_follow_the_plugin_and_keep_setting_names(
    recorder: Recorder, model: str | None, settings: dict[str, JsonValue]
) -> None:
    host = PluginHost(
        name='observability',
        console=Console(file=io.StringIO()),
        settings=settings,
        setting=lambda key: model if key == 'model' else None,
    )
    plugin = load_logfire(host)
    try:
        for event in (
            SessionStart(agent=Agent(TestModel())),
            TurnEnd(text='a private prompt', outcome='cancelled'),
        ):
            await plugin.dispatch(event)
        telemetry.record('setting {setting} changed', setting='sessions.naming', value='password123')
        recorder.instances[0].info('not a UI event', setting='password123')
    finally:
        await close(plugin)
    telemetry.record('after the plugin unloaded')
    assert messages(recorder) == [
        'Pax session opened',
        'session started',
        'turn cancelled',
        'setting sessions.naming changed',
        'not a UI event',
        'Pax session',
    ]
    _, started, _, changed, other, _ = recorder.spans()
    # The exemption covers only UI records: another span's `setting` is scrubbed as usual.
    assert (other.attributes or {})['setting'] == "[Scrubbed due to 'password']"
    assert (started.attributes or {})['model'] == (model or 'agent default')
    # Names are exempt from scrubbing; any other attribute that looks like a secret is still scrubbed.
    assert (changed.attributes or {})['value'] == "[Scrubbed due to 'password']"
    assert 'a private prompt' not in json.dumps([dict(span.attributes or {}) for span in recorder.spans()])


@pytest.mark.parametrize('content', [False, True])
async def test_ui_events_carry_typed_text_only_with_message_content(recorder: Recorder, content: bool) -> None:
    plugin = load_logfire(make_host(ui_events=True, include_content=content))
    try:
        await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
        telemetry.record('prompt submitted', kind='prompt', **telemetry.prompt_text('fix the session bug'))
    finally:
        await close(plugin)
    submitted = next(span for span in recorder.spans() if span.name == 'prompt submitted')
    assert (submitted.attributes or {}).get('prompt') == ('fix the session bug' if content else None)


@pytest.mark.parametrize(
    ('saved', 'send', 'token', 'sent'),
    [
        (True, 'if-token-present', 'lf-shared-write-token', 'if-token-present'),
        (False, 'if-token-present', None, False),
        (False, False, None, False),
    ],
)
async def test_token_from_keys_chooses_the_project(
    recorder: Recorder,
    saved: bool,
    send: Literal[False, 'if-token-present'],
    token: str | None,
    sent: Literal[False, 'if-token-present'],
) -> None:
    if saved:
        save_key(name='CLAI2_LOGFIRE_TOKEN', value='lf-shared-write-token')
    host = make_host(token={'name': 'CLAI2_LOGFIRE_TOKEN'}, send_to_logfire=send)
    await close(load_logfire(host))
    assert recorder.tokens == [token]
    assert recorder.options[0]['send_to_logfire'] == sent
    output = host.console.file
    assert isinstance(output, io.StringIO)
    assert ('CLAI2_LOGFIRE_TOKEN is not in /keys' in output.getvalue()) == (not saved and send is not False)


@pytest.mark.parametrize('saved', [True, False])
async def test_variables_key_from_keys_reaches_the_sdk(recorder: Recorder, saved: bool) -> None:
    """The chosen `/keys` entry is the API key managed variables are read with; a missing one is reported."""
    if saved:
        save_key(name='LOGFIRE_API_KEY_TEAM', value='lf-read-variables-key')
    host = make_host(variables_key={'name': 'LOGFIRE_API_KEY_TEAM'})
    await close(load_logfire(host))
    assert recorder.api_keys == ['lf-read-variables-key' if saved else None]
    output = host.console.file
    assert isinstance(output, io.StringIO)
    assert ('managed variables with LOGFIRE_API_KEY_TEAM' in output.getvalue()) == (not saved)


async def test_no_variables_key_leaves_the_sdk_default(recorder: Recorder) -> None:
    await close(load_logfire(make_host()))
    assert recorder.api_keys == [None]


async def test_variables_key_is_kept_apart_from_another_builds_settings(
    tmp_path: Path, recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Settings a fleet-control build saved, `api_key` among them, neither block nor replace `variables_key`.

    This build ignores them and writes them back unchanged when it saves, so the key it saves must not share
    a name with one of them, or the other build's value would be written over it.
    """
    loader, store = observability_loader(tmp_path)
    leftovers: dict[str, JsonValue] = {'api_key': {'name': 'FLEET_KEY'}, 'agent_control': True}
    store.save_plugin(
        PluginSettings(id='observability', factory='pydantic_ai_pax.builtin_plugins.logfire', settings=leftovers),
        requires={key: frozenset({'fleet-control'}) for key in leftovers},
    )
    scripted = Script(lists=[pick('variables_key'), MenuResult(cancelled=True)], choices=[pick('MY_KEY')], texts=[])
    monkeypatch.setattr(dialogs, 'RUNNERS', scripted.runners)
    save_key(name='MY_KEY', value='lf-read-variables-key')
    try:
        await loader.load_all()
        assert await loader.command(['configure', 'observability']) == (
            'Observability reads managed variables with MY_KEY. Manage it in /keys.'
        )
        [declaration] = store.plugins()
        assert declaration.settings['variables_key'] == {'name': 'MY_KEY'}
        assert {key: declaration.settings[key] for key in leftovers} == leftovers
        requirements = store.plugin_requirements('observability')
        assert isinstance(requirements, dict)
        assert {key: requirements[key] for key in (*leftovers, 'variables_key')} == {
            'api_key': ['fleet-control'],
            'agent_control': ['fleet-control'],
            'variables_key': ['logfire-variables-key'],
        }
        assert recorder.api_keys == [None, 'lf-read-variables-key']
    finally:
        await loader.close('exit')


@pytest.mark.parametrize('base_url', ['logfire.example.com/', 'https://logfire.example.com/mcp'])
async def test_self_hosted_base_url_reaches_the_sdk(recorder: Recorder, base_url: str) -> None:
    await close(load_logfire(make_host(base_url=base_url)))
    assert recorder.options[0]['base_url'] == 'https://logfire.example.com'


def test_base_url_must_be_an_https_origin(recorder: Recorder) -> None:
    with pytest.raises(ValidationError, match='Type a host'):
        load_logfire(make_host(base_url='http://logfire.example.com'))
    assert not recorder.instances


def observability_loader(tmp_path: Path) -> tuple[PluginLoader[None], SettingsStore]:
    store = SettingsStore(tmp_path / 'config.db')
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        # A terminal without colours, so the settings menu opens in it.
        console=Console(file=io.StringIO(), force_terminal=True, color_system=None),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'observability'),),
    )
    return loader, store


async def test_menu_saves_every_option_and_reloads_with_them(
    tmp_path: Path, recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted = Script(
        lists=[
            pick('send_to_logfire'),
            pick('service_name'),
            pick('include_content'),
            pick('include_binary_content'),
            pick('user_tag'),
            pick('httpx'),
            pick('ui_events'),
            pick('variables_key'),
            MenuResult(cancelled=True),
        ],
        choices=[
            pick('false'),
            pick('true'),
            pick('true'),
            pick('git-email'),
            pick('true'),
            pick('false'),
            pick('LOGFIRE_API_KEY_TEAM'),
        ],
        texts=[typed('my-clai')],
    )
    save_key(name='LOGFIRE_API_KEY_TEAM', value='lf-read-variables-key')
    monkeypatch.setattr(dialogs, 'RUNNERS', scripted.runners)
    loader, store = observability_loader(tmp_path)
    try:
        await loader.load_all()
        assert loader.configurable('observability')
        assert await loader.command(['configure', 'observability']) == (
            'Saved Send to Logfire.\nSaved Service name.\nSaved Message content.\nSaved Binary content.\n'
            'Saved User tag.\nSaved HTTP requests.\nSaved UI events.\n'
            'Observability reads managed variables with LOGFIRE_API_KEY_TEAM. Manage it in /keys.'
        )
        [declaration] = store.plugins()
        assert declaration.settings == {
            'service_name': 'my-clai',
            'send_to_logfire': False,
            'include_content': True,
            'include_binary_content': True,
            'user_tag': 'git-email',
            'account': None,
            'token': None,
            'base_url': None,
            'httpx': True,
            'ui_events': False,
            'variables_key': {'name': 'LOGFIRE_API_KEY_TEAM'},
        }
        assert store.plugin_requirements('observability') == {
            'user_tag': ['logfire-user-tag'],
            'account': ['logfire-user-tag'],
            'httpx': ['logfire-httpx'],
            'variables_key': ['logfire-variables-key'],
        }
        assert [options['service_name'] for options in recorder.options] == ['pydantic-ai-pax', 'my-clai']
        assert recorder.api_keys == [None, 'lf-read-variables-key']
        assert recorder.options[-1]['send_to_logfire'] is False
        assert recorder.exporters[0].closed
    finally:
        await loader.close('exit')


async def test_closing_the_menu_unchanged_keeps_the_running_plugin(
    tmp_path: Path, recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted = Script(lists=[MenuResult(cancelled=True)], choices=[], texts=[])
    monkeypatch.setattr(dialogs, 'RUNNERS', scripted.runners)
    loader, _ = observability_loader(tmp_path)
    try:
        await loader.load_all()
        assert await loader.configure('observability') == 'Observability (Logfire): nothing changed.'
        assert len(recorder.instances) == 1
    finally:
        await loader.close('exit')


async def test_variables_key_picker_saves_new_key_and_handles_cancel(
    tmp_path: Path, recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling the `variables_key` picker keeps settings unchanged; typing a new key saves it as `LOGFIRE_API_KEY`."""
    scripted = Script(
        lists=[pick('variables_key'), pick('variables_key'), MenuResult(cancelled=True)],
        choices=[],
        texts=[TextInputResult(cancelled=True), typed('lf-vars-secret')],
    )
    monkeypatch.setattr(dialogs, 'RUNNERS', scripted.runners)
    loader, store = observability_loader(tmp_path)
    try:
        await loader.load_all()
        assert await loader.command(['configure', 'observability']) == (
            'Observability reads managed variables with LOGFIRE_API_KEY. Manage it in /keys.'
        )
        [declaration] = store.plugins()
        assert declaration.settings['variables_key'] == {'name': 'LOGFIRE_API_KEY'}
        assert load_keys()['LOGFIRE_API_KEY'].get_secret_value() == 'lf-vars-secret'
        assert recorder.api_keys == [None, 'lf-vars-secret']
    finally:
        await loader.close('exit')


def test_menu_validates_resets_and_notes_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    source = LogfireSource(make_host(service_name='custom'))
    rows = {row.key: row for row in source.rows()}
    assert source.title == 'Observability (Logfire)'
    assert rows['include_content'].default == rows['include_binary_content'].default == 'false'
    assert rows[PROJECT].note == 'no LOGFIRE_TOKEN or credentials file'
    assert rows['httpx'].default == 'false'
    assert source.current(rows['httpx']) == 'false'
    assert rows['ui_events'].default == 'true'
    assert source.current(rows['ui_events']) == 'true'
    source.apply(rows['ui_events'], 'false')
    assert source.current(rows['ui_events']) == 'false'
    assert source.reset(rows['ui_events']) == 'Reset UI events.'
    assert source.current(rows['ui_events']) == 'true'
    assert source.current(rows[PROJECT]) == 'LOGFIRE_TOKEN or credentials file'
    assert source.current(rows['send_to_logfire']) == 'if-token-present'
    assert source.current(rows['include_content']) == 'false'
    assert source.problem(rows['service_name'], '') == 'String should have at least 1 character'
    assert source.problem(rows['include_content'], 'maybe') == 'Input should be a valid boolean'
    assert source.problem(rows['send_to_logfire'], 'always') is not None
    assert source.problem(rows['service_name'], 'true') is None
    assert source.reset(rows['service_name']) == 'Reset Service name.'
    assert source.current(rows['service_name']) == 'pydantic-ai-pax'
    assert source.current(rows['include_content']) == 'false'
    variables_key = rows['variables_key']
    assert source.current(variables_key) == 'LOGFIRE_API_KEY, if set'
    assert variables_key.note == ''
    assert source.problem(variables_key, 'lf-pasted-secret') is not None
    assert source.apply(variables_key, 'LOGFIRE_API_KEY_TEAM') == 'Saved Variables API key.'
    assert source.current(variables_key) == 'LOGFIRE_API_KEY_TEAM'
    assert {row.key: row.note for row in source.rows()}['variables_key'] == 'missing from /keys'
    save_key(name='LOGFIRE_API_KEY_TEAM', value='lf-read-variables-key')
    assert {row.key: row.note for row in source.rows()}['variables_key'] == ''
    assert source.reset(variables_key) == 'Reset Variables API key.'
    assert source.current(variables_key) == 'LOGFIRE_API_KEY, if set'
    directory = logfire_dir()
    directory.mkdir(parents=True)
    (directory / CREDENTIALS_FILE).write_text('{}')
    assert source.rows()[0].note == 'credentials file found'
    monkeypatch.setenv('LOGFIRE_TOKEN', 'write-token')
    assert source.rows()[0].note == 'LOGFIRE_TOKEN is set'


def test_project_row_names_the_chosen_key_and_resets_to_the_environment() -> None:
    host = make_host(
        token={'name': 'LOGFIRE_TOKEN_TEAM'},
        base_url='https://logfire.example.com',
        account={'email': 'mike@example.com', 'token': {'name': 'LOGFIRE_TOKEN_TEAM'}},
        ui_events=True,
    )
    source = LogfireSource(host)
    project = source.rows()[0]
    assert project.note == '', 'a chosen key replaces the environment, so no note about it'
    assert source.current(project) == 'LOGFIRE_TOKEN_TEAM at logfire.example.com'
    eu = LogfireSource(make_host(token={'name': 'LOGFIRE_TOKEN_EU'}, base_url='https://logfire-eu.pydantic.dev'))
    assert eu.current(eu.rows()[0]) == 'LOGFIRE_TOKEN_EU at Logfire EU'
    hosted = LogfireSource(make_host(token={'name': 'LOGFIRE_TOKEN_US'}))
    assert hosted.current(hosted.rows()[0]) == 'LOGFIRE_TOKEN_US'
    assert source.reset(project) == 'Reset Logfire project.'
    saved = host.settings(logfire_plugin.LogfireSettings)
    assert (saved.token, saved.base_url, saved.account, saved.ui_events) == (None, None, None, True)


async def test_one_configuration_serves_every_live_session_with_a_root_each(tmp_path: Path, recorder: Recorder) -> None:
    """Observability is process-scoped: Logfire is configured once, and each session records under its own root."""
    store = SettingsStore(tmp_path / 'config.db')
    builtin = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'observability')
    process = ProcessPlugins[None](store=store, builtin=(builtin,))

    def session(name: str) -> PluginLoader[None]:
        return PluginLoader(
            process=process,
            console=Console(file=io.StringIO()),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
            session_id=lambda: f'conversation-{name}',
            live_id=name,
        )

    a, b = session('a'), session('b')
    await a.load_all()
    await b.load_all()
    assert len(recorder.instances) == 1
    await b.fire(TurnEnd(text='hi', outcome='completed'))
    await a.fire(TurnEnd(text='hi', outcome='completed'))
    await a.close('exit')
    assert not recorder.exporters[0].closed, 'the other session still records'
    await b.close('exit')
    assert recorder.exporters[0].closed
    roots = {
        root.context.span_id: (root.attributes or {})['agent_session_id']
        for root in recorder.spans()
        if root.name == 'Pax session' and root.context is not None
    }
    assert set(roots.values()) == {'conversation-a', 'conversation-b'}
    turns = [span for span in recorder.spans() if span.name == 'turn {outcome}']
    assert [roots[span.parent.span_id] for span in turns if span.parent is not None] == [
        'conversation-b',
        'conversation-a',
    ]


async def test_a_closing_session_ends_its_root_and_each_workspace_tags_its_own_git_email(
    tmp_path: Path, recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    released, identified = anyio.Event(), anyio.Event()
    identify = SessionTracing.identify

    def identifying(tracing: SessionTracing, held: set[str], email: str) -> None:
        identify(tracing, held, email)
        if 'conversation-b' in held:
            identified.set()

    monkeypatch.setattr(SessionTracing, 'identify', identifying)

    async def git_email(*, cwd: Path) -> str:
        if cwd.name == 'b':
            await released.wait()
        if cwd.name == 'c':
            await anyio.sleep_forever()
        return f'{cwd.name}@example.com'

    monkeypatch.setattr(logfire_plugin, 'git_email', git_email)
    store = SettingsStore(tmp_path / 'config.db')
    builtin = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'observability')
    builtin = builtin.model_copy(update={'settings': {'user_tag': 'git-email'}})
    process = ProcessPlugins[None](store=store, builtin=(builtin,))

    def session(name: str) -> PluginLoader[None]:
        return PluginLoader(
            process=process,
            console=Console(file=io.StringIO()),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
            session_id=lambda: f'conversation-{name}',
            workspace=lambda: tmp_path / name,
            live_id=name,
        )

    def emails(name: str) -> dict[object, object]:
        return {
            (span.attributes or {})['agent_session_id']: (span.attributes or {}).get('user.email')
            for span in recorder.spans()
            if span.name == name
        }

    a, b, c = session('a'), session('b'), session('c')
    await a.load_all()
    await b.load_all()
    await b.fire(TurnEnd(text='hi', outcome='completed'))
    released.set()
    # Its root opened before Git answered, so it is tagged and announced again once it does.
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await identified.wait()
    assert emails('Pax session opened')['conversation-b'] == 'b@example.com'
    await c.load_all()
    await c.fire(TurnEnd(text='hi', outcome='completed'))
    await a.close('exit')
    assert emails('Pax session') == {'conversation-a': 'a@example.com'}
    await b.close('exit')
    await c.close('exit')
    assert emails('Pax session') == {
        'conversation-a': 'a@example.com',
        'conversation-b': 'b@example.com',
        'conversation-c': None,
    }
