from __future__ import annotations

import asyncio
import io
import logging
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, cast

import anyio.pytest_plugin
import httpx2
import pytest
from cassetter import Body, Cassette, RecordMode, WsFrame
from coverage.python import get_python_source

import pydantic_ai.models

from . import conftest, main_module_guard
from .conftest import (
    BLOCKBUSTER_EXEMPTIONS,
    RequestCapture,
    check_vcr_cassette_usage,
    drop_root_log_handlers_on_closed_streams,
)

if TYPE_CHECKING:
    from blockbuster import BlockBuster, BlockingError

pytest_plugins = ['pytester']


@pytest.mark.parametrize(
    'content_encoding, content',
    [
        ('identity', b'{"answer":true}'),
        pytest.param(
            'zstd',
            bytes.fromhex('28b52ffd200f7900007b22616e73776572223a747275657d'),
            marks=pytest.mark.skipif(sys.version_info < (3, 14), reason='stdlib zstd requires Python 3.14+'),
        ),
    ],
)
async def test_request_capture_decodes_content_encoding(
    request_capture: RequestCapture, content_encoding: str, content: bytes
) -> None:
    await request_capture.client.event_hooks['request'][0](
        httpx2.Request(
            'POST', 'https://example.com/questions', content=content, headers={'content-encoding': content_encoding}
        )
    )

    assert request_capture.raw_bodies == [content]
    assert request_capture.body('/questions') == {'answer': True}


@pytest.fixture
def blockbuster_enabled() -> bool:
    """Test the root fixture directly without activating its shared instance for this module."""
    return False


@pytest.fixture
def blockbuster_types() -> tuple[type[BlockBuster], type[BlockingError]]:
    if os.getenv('BLOCKBUSTER_ENABLED') == 'false':
        pytest.skip('BlockBuster is disabled in this CI lane')

    from blockbuster import BlockBuster, BlockingError

    return BlockBuster, BlockingError


def _blocking_stat() -> None:
    os.stat(__file__)


def _recorded_cassette(*uris: str) -> Cassette:
    cassette = Cassette('fake.yaml', record_mode=RecordMode.NONE)
    for uri in uris:
        cassette.record('POST', uri, {}, b'{}', 200, {}, b'{}')
    return cassette


def test_check_vcr_cassette_usage_allows_loaded_unused_cassette_by_default() -> None:
    cassette = Cassette('fake.yaml', record_mode=RecordMode.NONE)

    check_vcr_cassette_usage(cassette, strict_usage=False)


def test_check_vcr_cassette_usage_reports_unused_interactions() -> None:
    cassette = _recorded_cassette('https://example.com/one', 'https://example.com/two')
    cassette.play('POST', 'https://example.com/one', {}, b'{}')

    with pytest.raises(pytest.fail.Exception, match=r'unused HTTP indexes: \[1\]$'):
        check_vcr_cassette_usage(cassette, strict_usage=False)


def test_check_vcr_cassette_usage_numbers_each_protocol_separately() -> None:
    """HTTP, gRPC and WebSocket interactions are numbered separately, and only HTTP has play counts."""
    cassette = _recorded_cassette('https://example.com/one', 'https://example.com/two')
    cassette.record_ws('wss://example.com/ws', {}, [WsFrame('recv', 'text', Body('text', 'hi'), 0)])
    cassette.record_grpc(
        method='/pkg.Svc/Call', metadata={}, request_body=Body('binary', b'\x01'), response_body=Body('binary', b'\x02')
    )
    cassette.play('POST', 'https://example.com/one', {}, b'{}')
    cassette.play('POST', 'https://example.com/two', {}, b'{}')
    cassette.play_ws('wss://example.com/ws')

    with pytest.raises(pytest.fail.Exception, match=r'did not play all interactions: unused gRPC indexes: \[0\]$'):
        check_vcr_cassette_usage(cassette, strict_usage=False)


def test_check_vcr_cassette_usage_allows_fully_used_cassette() -> None:
    cassette = _recorded_cassette('https://example.com/one', 'https://example.com/two')
    cassette.play('POST', 'https://example.com/one', {}, b'{}')
    cassette.play('POST', 'https://example.com/two', {}, b'{}')

    check_vcr_cassette_usage(cassette, strict_usage=False)


async def test_blockbuster_exemption_contract(
    blockbuster_types: tuple[type[BlockBuster], type[BlockingError]],
) -> None:
    """The detector catches unapproved calls while coverage's source reads stay exempt."""
    BlockBuster, BlockingError = blockbuster_types
    bb = BlockBuster(['tests.test_conftest'])
    for func, filename, functions in BLOCKBUSTER_EXEMPTIONS:
        bb.functions[func].can_block_in(filename, functions)

    try:
        bb.activate()
        with pytest.raises(BlockingError):
            _blocking_stat()

        # `blockbuster` exempts coverage's source reads itself, so this read must not raise.
        assert get_python_source(__file__) is not None
    finally:
        bb.deactivate()


def test_blockbuster_does_not_activate_when_configuration_fails(
    blockbuster_types: tuple[type[BlockBuster], type[BlockingError]],
) -> None:
    stat = os.stat
    buffered_read = io.BufferedReader.read

    with pytest.raises(KeyError):
        conftest._configure_blockbuster([('missing', 'test_conftest.py', 'test')])  # pyright: ignore[reportPrivateUsage]

    assert os.stat is stat
    assert io.BufferedReader.read is buffered_read


def test_blockbuster_disabled_when_explicitly_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('BLOCKBUSTER_ENABLED', 'false')
    stat = os.stat
    fixture = conftest.blockbuster._fixture_function(True, ())  # pyright: ignore[reportPrivateUsage]

    assert next(fixture) is None
    assert os.stat is stat
    with pytest.raises(StopIteration):
        next(fixture)


def test_function_model_prefix_check_disabled_when_explicitly_configured(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed: list[bool] = []

    @contextmanager
    def fake_install() -> Generator[None]:
        installed.append(True)
        yield

    monkeypatch.setattr(conftest, 'install_session_recorder', fake_install)
    monkeypatch.setenv('FUNCTION_MODEL_PREFIX_CHECK', 'false')

    session_fixture = conftest._install_function_model_recorder._fixture_function(request)  # pyright: ignore[reportPrivateUsage]
    assert next(session_fixture) is None
    with pytest.raises(StopIteration):
        next(session_fixture)
    assert installed == []

    fixture = conftest.fail_function_model_prefix_violations._fixture_function(request, None)  # pyright: ignore[reportPrivateUsage]
    assert next(fixture) is None
    with pytest.raises(StopIteration):
        next(fixture)

    monkeypatch.delenv('FUNCTION_MODEL_PREFIX_CHECK', raising=False)

    def _has_benchmark_marker(_name: str) -> object:
        return object()

    benchmark_only_request = cast(
        pytest.FixtureRequest,
        SimpleNamespace(session=SimpleNamespace(items=[SimpleNamespace(get_closest_marker=_has_benchmark_marker)])),
    )
    benchmark_fixture = conftest._install_function_model_recorder._fixture_function(benchmark_only_request)  # pyright: ignore[reportPrivateUsage]
    assert next(benchmark_fixture) is None
    with pytest.raises(StopIteration):
        next(benchmark_fixture)
    assert installed == []

    enabled_fixture = conftest._install_function_model_recorder._fixture_function(request)  # pyright: ignore[reportPrivateUsage]
    assert next(enabled_fixture) is None
    with pytest.raises(StopIteration):
        next(enabled_fixture)
    assert installed == [True]


@pytest.mark.subprocess(reason='asserts what a fresh interpreter imports')
def test_disabled_blockbuster_does_not_import_instrumentation() -> None:
    subprocess.run(
        [
            sys.executable,
            '-c',
            'import builtins, sys; before = builtins.dir; import tests.test_conftest; '
            'assert list(tests.test_conftest.conftest.blockbuster._fixture_function(True, ())) == [None]; '
            'assert builtins.dir is before; '
            "assert 'blockbuster' not in sys.modules; "
            "assert 'forbiddenfruit' not in sys.modules",
        ],
        check=True,
        env={**os.environ, 'BLOCKBUSTER_ENABLED': 'false'},
    )


def test_configured_blockbusters_are_cached_per_exclusion_set(
    blockbuster_types: tuple[type[BlockBuster], type[BlockingError]],
) -> None:
    BlockBuster, _ = blockbuster_types
    default = conftest._configured_blockbuster(())  # pyright: ignore[reportPrivateUsage]
    same_default = conftest._configured_blockbuster(())  # pyright: ignore[reportPrivateUsage]
    excluding_clai = conftest._configured_blockbuster(('clai',))  # pyright: ignore[reportPrivateUsage]

    assert isinstance(default, BlockBuster)
    assert default is same_default
    assert default is not excluding_clai
    assert not default.functions['os.stat'].activated
    assert not excluding_clai.functions['os.stat'].activated


def test_blockbuster_deactivates_when_a_test_fails(
    blockbuster_types: tuple[type[BlockBuster], type[BlockingError]],
) -> None:
    BlockBuster, _ = blockbuster_types
    bb = BlockBuster(['tests.test_conftest'])
    stat = os.stat

    with pytest.raises(RuntimeError), conftest._activated_blockbuster(bb):  # pyright: ignore[reportPrivateUsage]
        assert bb.functions['os.stat'].activated
        raise RuntimeError

    assert os.stat is stat


def test_blockbuster_deactivates_when_activation_fails(
    monkeypatch: pytest.MonkeyPatch,
    blockbuster_types: tuple[type[BlockBuster], type[BlockingError]],
) -> None:
    BlockBuster, _ = blockbuster_types
    bb = BlockBuster(['tests.test_conftest'])
    stat = os.stat

    def fail_after_partial_activation() -> None:
        bb.functions['os.stat'].activate()
        raise RuntimeError

    monkeypatch.setattr(bb, 'activate', fail_after_partial_activation)

    with pytest.raises(RuntimeError), conftest._activated_blockbuster(bb):  # pyright: ignore[reportPrivateUsage]
        pass

    assert os.stat is stat


def test_drop_root_log_handlers_on_closed_streams() -> None:
    closed = io.StringIO()
    closed.close()
    on_closed, on_open, streamless = logging.StreamHandler(closed), logging.StreamHandler(), logging.NullHandler()
    for handler in (on_closed, on_open, streamless):
        logging.root.addHandler(handler)
    try:
        drop_root_log_handlers_on_closed_streams()

        assert on_closed not in logging.root.handlers
        assert on_open in logging.root.handlers
        assert streamless in logging.root.handlers
    finally:
        for handler in (on_closed, on_open, streamless):
            logging.root.removeHandler(handler)


def _teardown_after(item: pytest.Item, change: Callable[[], None]) -> None:
    """Run `main_module_guard`'s teardown wrapper for `item` around `change`, as pytest would after a test."""
    teardown = main_module_guard.pytest_runtest_teardown(item)
    next(teardown)
    change()
    with pytest.raises(StopIteration):
        teardown.send(None)


def _set_up() -> pytest.Item:
    """An item `main_module_guard`'s setup wrapper ran for, so it found the current `__main__` and its spec."""
    item = cast(pytest.Item, SimpleNamespace(stash=pytest.Stash()))
    setup = main_module_guard.pytest_runtest_setup(item)
    next(setup)
    with pytest.raises(StopIteration):
        setup.send(None)
    return item


def test_main_module_guard_passes_a_test_that_leaves_main_as_it_found_it() -> None:
    _teardown_after(_set_up(), lambda: None)


def test_main_module_guard_passes_a_test_whose_fixtures_put_main_back() -> None:
    """A swap a fixture undoes as it's torn down, as `monkeypatch.setitem` does, is undone before the check."""
    main = sys.modules['__main__']
    item = _set_up()

    def swap_and_put_back() -> None:
        sys.modules['__main__'] = ModuleType('__main__')
        sys.modules['__main__'] = main

    _teardown_after(item, swap_and_put_back)


def test_main_module_guard_restores_main_when_a_fixture_teardown_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """The teardown's own error is the one reported, but what the test left is still put back."""
    main = sys.modules['__main__']
    monkeypatch.setitem(sys.modules, '__main__', main)
    item = _set_up()
    teardown = main_module_guard.pytest_runtest_teardown(item)
    next(teardown)
    sys.modules['__main__'] = ModuleType('__main__')

    with pytest.raises(RuntimeError, match='finalizer failed'):
        teardown.throw(RuntimeError('finalizer failed'))
    assert sys.modules['__main__'] is main


def test_main_module_guard_fails_and_restores_a_test_that_leaves_main_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    main = sys.modules['__main__']
    monkeypatch.setitem(sys.modules, '__main__', main)
    item = _set_up()

    def replace_main() -> None:
        sys.modules['__main__'] = ModuleType('__main__')

    with pytest.raises(pytest.fail.Exception, match=r'left `sys.modules\["__main__"\]` changed'):
        _teardown_after(item, replace_main)
    assert sys.modules['__main__'] is main


def test_main_module_guard_fails_and_restores_a_test_that_leaves_main_spec_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = sys.modules['__main__']
    spec = main.__spec__
    monkeypatch.setattr(main, '__spec__', spec)
    item = _set_up()

    def name_main_spec() -> None:
        main.__spec__ = ModuleSpec('__main__', None)

    with pytest.raises(pytest.fail.Exception, match=r"ModuleSpec\(name='__main__'"):
        _teardown_after(item, name_main_spec)
    assert main.__spec__ is spec


def test_main_module_guard_fails_and_removes_a_main_the_test_added(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, '__main__', sys.modules['__main__'])
    item = cast(pytest.Item, SimpleNamespace(stash=pytest.Stash()))
    item.stash[main_module_guard._FOUND] = (None, None)  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(pytest.fail.Exception, match='where it found None'):
        _teardown_after(item, lambda: None)
    assert '__main__' not in sys.modules


def test_the_suite_runs_with_the_main_module_guard(request: pytest.FixtureRequest) -> None:
    assert request.config.pluginmanager.has_plugin(main_module_guard.PLUGIN_NAME)


@dataclass
class _ServerProcess:
    returncode: int | None

    def poll(self) -> int | None:
        return self.returncode


@dataclass
class _HarnessServer:
    """Stands in for `SubprocessASGIServer`: the harness registers it as the default server before starting it."""

    server_process: _ServerProcess | None
    stopped: bool = False

    def stop(self) -> None:
        self.stopped = True


@dataclass
class _Harness:
    """Stands in for `prefect_test_harness`, whose server exits during startup on each of its first `failures` starts."""

    instances: dict[str | None, object]
    failures: int
    exit_code: int | None = 1
    registers: bool = True
    """Whether a start registers its server before failing; one that fails earlier leaves the previous default."""
    launches: bool = True
    """Whether a registered server got as far as launching its process."""
    servers: list[_HarnessServer] = field(default_factory=list[_HarnessServer])
    defaults: list[object | None] = field(default_factory=list[object | None])
    """The default server registered as each start began."""
    entered: int = 0

    @contextmanager
    def __call__(self, server_startup_timeout: int | None = 30) -> Generator[None]:
        displaced = len(self.servers) < self.failures
        server = _HarnessServer(_ServerProcess(self.exit_code if displaced else None) if self.launches else None)
        self.defaults.append(self.instances.get(None))
        self.servers.append(server)
        if self.registers:
            self.instances[None] = server
        if displaced:
            raise RuntimeError("Client error '404 Not Found' for url '.../api/health'")
        self.entered += 1
        yield


def _harness(
    monkeypatch: pytest.MonkeyPatch,
    failures: int,
    exit_code: int | None = 1,
    *,
    has_default: bool = True,
    registers: bool = True,
    launches: bool = True,
) -> _Harness:
    pytest.importorskip('prefect')
    import prefect.testing.utilities
    from prefect.server.api.server import SubprocessASGIServer

    # A default server registered before the harness, as a Prefect test that started its own can leave.
    instances: dict[str | None, object] = {None: object()} if has_default else {}
    monkeypatch.setattr(SubprocessASGIServer, '_instances', instances)
    harness = _Harness(instances, failures, exit_code, registers=registers, launches=launches)
    monkeypatch.setattr(prefect.testing.utilities, 'prefect_test_harness', harness)
    return harness


@pytest.mark.parametrize('has_default', [True, False])
def test_prefect_harness_starts_again_when_its_server_was_displaced(
    monkeypatch: pytest.MonkeyPatch, has_default: bool
) -> None:
    # Another server took the harness's port before uvicorn bound it, so uvicorn exited and the health check
    # reached the other server (#19810).
    harness = _harness(monkeypatch, failures=1, has_default=has_default)

    with conftest._started_prefect_harness():  # pyright: ignore[reportPrivateUsage]
        assert harness.entered == 1

    first, second = harness.servers
    assert first.stopped and not second.stopped
    # The failed start's server doesn't stay registered as the default: the previous default, or none, is restored.
    assert (harness.defaults[0] is not None) is has_default
    assert harness.defaults[1] is harness.defaults[0]
    assert harness.instances[None] is second


def test_prefect_harness_failure_with_its_server_running_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    # A server still starting when the harness gives up is slow, not displaced: starting another wouldn't help.
    harness = _harness(monkeypatch, failures=1, exit_code=None)

    with pytest.raises(RuntimeError), conftest._started_prefect_harness():  # pyright: ignore[reportPrivateUsage]
        pass

    assert len(harness.servers) == 1


@pytest.mark.parametrize(
    ('has_default', 'registers', 'launches'),
    [(True, False, True), (False, False, True), (True, True, False)],
    ids=['unregistered-with-default', 'unregistered-without-default', 'not-launched'],
)
def test_prefect_harness_failure_without_a_server_process_is_raised(
    monkeypatch: pytest.MonkeyPatch, has_default: bool, registers: bool, launches: bool
) -> None:
    # A start that failed before registering its server, or before launching its process, has no exited process to
    # blame a displaced port on: the failure is raised after one attempt, and no server is stopped.
    harness = _harness(monkeypatch, failures=1, has_default=has_default, registers=registers, launches=launches)
    previous_default = harness.instances.get(None)

    with pytest.raises(RuntimeError), conftest._started_prefect_harness():  # pyright: ignore[reportPrivateUsage]
        pass

    [server] = harness.servers
    assert not server.stopped
    if not registers:
        assert harness.instances.get(None) is previous_default


def test_prefect_harness_gives_up_after_its_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _harness(monkeypatch, failures=3)

    with pytest.raises(RuntimeError), conftest._started_prefect_harness():  # pyright: ignore[reportPrivateUsage]
        pass

    assert len(harness.servers) == 3
    assert harness.entered == 0
    assert [server.stopped for server in harness.servers] == [True, True, False]
    assert harness.instances[None] is harness.servers[-1]


def test_shard_ignore_file_skips_listed_paths(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--shard-ignore-file` wires through `pytest_addoption`/`_configure_shard_ignore`/`pytest_ignore_collect` in O(1)."""
    # Disable third-party plugins and only load the shard-ignore hooks (not the full suite plugin set in
    # `tests.conftest.pytest_configure`) so the nested session cannot write to `GITHUB_STEP_SUMMARY` or unfreeze
    # the outer session's GC heap.
    monkeypatch.setenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1')
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    pytester.makeconftest(
        'from tests.conftest import (\n'
        '    _configure_shard_ignore as pytest_configure,\n'
        '    pytest_addoption,\n'
        '    pytest_ignore_collect,\n'
        ')\n'
    )
    pytester.makepyfile(
        test_kept='def test_ok(): pass\n',
        test_skipped='raise RuntimeError("must not be imported")\n',
    )
    sub = pytester.mkpydir('sub_skipped')
    (sub / 'test_nested.py').write_text('raise RuntimeError("must not be imported")\n', encoding='utf-8')
    ignore_file = pytester.path / 'shard-ignore.txt'
    ignore_file.write_text('test_skipped.py\n\n  sub_skipped  \n', encoding='utf-8')

    result = pytester.runpytest_inprocess(
        '--collect-only', '-p', 'no:cacheprovider', f'--shard-ignore-file={ignore_file}'
    )
    assert result.ret == pytest.ExitCode.OK
    result.stdout.fnmatch_lines(['*<Function test_ok>*'])
    assert 'test_skipped' not in result.stdout.str()
    assert 'sub_skipped' not in result.stdout.str()


def test_close_httpx_clients_skips_plain_sync_tests_and_closes_tracked_clients(
    request: pytest.FixtureRequest,
) -> None:
    """Plain sync tests do not attach `close_httpx_clients`, and `track_httpx_clients` closes their clients."""
    assert 'close_httpx_clients' not in request.node.fixturenames
    assert 'anyio_backend' not in request.node.fixturenames

    # Exercise `track_httpx_clients`'s sync cleanup directly on an unclosed client without disturbing the session loop.
    loop_before = asyncio.get_event_loop()
    gen = conftest.track_httpx_clients._fixture_function(None)  # pyright: ignore[reportPrivateUsage]
    cache = next(gen)
    client = pydantic_ai.models.create_async_http_client()
    assert not client.is_closed
    assert client in cache.values()
    with pytest.raises(StopIteration):
        next(gen)
    assert client.is_closed
    assert asyncio.get_event_loop() is loop_before


async def test_close_httpx_clients_attaches_to_async_tests(request: pytest.FixtureRequest) -> None:
    """Async tests attach `close_httpx_clients` so tracked clients close inside the active event loop."""
    assert 'close_httpx_clients' in request.node.fixturenames
    assert 'anyio_backend' in request.node.fixturenames


_FIXTURES_OF_EVERY_TEST = {
    # `tests/conftest.py`
    'blockbuster',
    'blockbuster_enabled',
    'blockbuster_excluded_modules',
    'clear_huggingface_provider_cache',
    'fail_cache_prefix_violations',
    'fail_function_model_prefix_violations',
    'fail_partially_used_vcr_cassettes',
    'fresh_cache_mark_store',
    'no_instrumentation_by_default',
    'no_root_log_handlers_on_closed_streams',
    'prices_as_of_a_fixed_date',
    'track_httpx_clients',
    *(['fresh_logfire'] if hasattr(conftest, 'fresh_logfire') else []),  # only defined where `logfire` is installed
    # `tests/gc_isolation.py`
    '_finalize_this_tests_garbage',
    # pytest and its plugins
    'cassette',
    # `devtools` stopped shipping a pytest plugin in 0.13; the lowest-versions CI legs install an older one, which pytest
    # loads before it collects this module. `find_spec` would import `devtools`, and with it part of `sqlalchemy`.
    *(['insert_assert_maybe_fail'] if 'devtools.pytest_plugin' in sys.modules else []),
    'monkeypatch',
    'snapshot_check',
    'vcr',
}


def _assert_per_test_fixtures(request: pytest.FixtureRequest, expected: set[str]) -> None:
    """Compare the fixtures set up again for each test, which leaves out those a module or the session shares.

    `class` scope counts, because pytest sets such a fixture up again for each test outside a class.
    """
    fixture_defs = request._fixture_defs  # pyright: ignore[reportPrivateUsage]
    actual = {name for name, fixture_def in fixture_defs.items() if fixture_def.scope in ('function', 'class')}
    assert actual == expected, (
        f'Every test now sets up {sorted(actual - expected)} and no longer sets up {sorted(expected - actual)}. '
        'The whole suite pays for a fixture listed here, on every CI leg. Instead of adding one, let the tests that '
        'need it request it, give it `session` or `module` scope, or use a hook; see "Test cost" in `tests/AGENTS.md`. '
        'If you removed one, remove it from `_FIXTURES_OF_EVERY_TEST`.'
    )


def test_fixtures_every_sync_test_sets_up(request: pytest.FixtureRequest) -> None:
    """A sync test sets up a known set of fixtures, and none of them on an event loop.

    AnyIO only runs a fixture on its event loop when the test's fixtures include `anyio_backend`, and
    `pytest_collection_modifyitems` in `tests/conftest.py` adds that to every test with an async fixture.
    """
    assert 'anyio_backend' not in request.fixturenames, (
        'An async autouse fixture makes every sync test set up fixtures on an event loop. Let the tests that need it '
        'request it, or make it a sync fixture with `session` or `module` scope; see "Test cost" in `tests/AGENTS.md`.'
    )
    _assert_per_test_fixtures(request, _FIXTURES_OF_EVERY_TEST)


async def test_fixtures_every_async_test_sets_up(request: pytest.FixtureRequest) -> None:
    """An async test also closes its HTTP clients on its own event loop."""
    _assert_per_test_fixtures(request, _FIXTURES_OF_EVERY_TEST | {'close_httpx_clients'})


@pytest.fixture
async def _sample_async_fixture() -> AsyncIterator[int]:
    client = pydantic_ai.models.create_async_http_client()
    yield 42
    # `close_httpx_clients` is inserted before test fixtures so tracked clients stay open during fixture teardown.
    assert not client.is_closed


def test_sync_test_with_async_fixture_attaches_close_httpx_clients(
    _sample_async_fixture: int, request: pytest.FixtureRequest
) -> None:
    """Sync tests using an async fixture without explicit `anyio_backend` still receive `close_httpx_clients`."""
    assert _sample_async_fixture == 42
    assert 'close_httpx_clients' in request.node.fixturenames
    assert 'anyio_backend' in request.node.fixturenames
    assert request.node.fixturenames.index('_finalize_this_tests_garbage') < request.node.fixturenames.index(
        'close_httpx_clients'
    )
    assert request.node.fixturenames.index('close_httpx_clients') < request.node.fixturenames.index(
        '_sample_async_fixture'
    )

    # Also exercise `pytest_collection_modifyitems` skipping non-Function items and already-attached items.
    conftest.pytest_collection_modifyitems([cast(pytest.Item, SimpleNamespace()), request.node])


def test_fresh_logfire_skips_redundant_shutdown_and_resets_otel_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fresh_logfire` skips redundant `shutdown()` calls when unchanged and still isolates OTel context."""
    logfire = pytest.importorskip('logfire')
    from opentelemetry import context as otel_context

    shutdown_calls = 0
    original_shutdown = logfire.shutdown

    def counting_shutdown(*, flush: bool = True) -> bool:
        nonlocal shutdown_calls
        shutdown_calls += 1
        return original_shutdown(flush=flush)

    monkeypatch.setattr(logfire, 'shutdown', counting_shutdown)
    logfire.configure(send_to_logfire=False, console=False)

    # First run after `configure` shuts down once; second run with unchanged providers skips shutdown.
    gen1 = conftest.fresh_logfire._fixture_function()  # pyright: ignore[reportPrivateUsage]
    next(gen1)
    with pytest.raises(StopIteration):
        next(gen1)
    assert shutdown_calls == 1

    gen2 = conftest.fresh_logfire._fixture_function()  # pyright: ignore[reportPrivateUsage]
    next(gen2)
    # Leak an OTel context value during the test and verify teardown clears it.
    otel_context.attach(otel_context.set_value('leaked_key', 'leaked_value'))
    assert otel_context.get_value('leaked_key') == 'leaked_value'
    with pytest.raises(StopIteration):
        next(gen2)
    assert shutdown_calls == 1
    assert not otel_context.get_current()

    # Pre-existing OTel context is shielded inside the fixture and restored on teardown.
    outer_token = otel_context.attach(otel_context.set_value('outer_key', 'outer_value'))
    try:
        gen3 = conftest.fresh_logfire._fixture_function()  # pyright: ignore[reportPrivateUsage]
        next(gen3)
        assert not otel_context.get_current()
        with pytest.raises(StopIteration):
            next(gen3)
        assert otel_context.get_value('outer_key') == 'outer_value'
    finally:
        otel_context.detach(outer_token)


def test_pytest_runtest_setup_restores_session_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """`pytest_runtest_setup` restores `_session_event_loop` only when AnyIO has no active runner."""
    original_loop = asyncio.get_event_loop()
    session_loop = asyncio.new_event_loop()
    other_loop = asyncio.new_event_loop()
    try:
        monkeypatch.setattr(conftest, '_session_event_loop', session_loop)
        monkeypatch.setattr(anyio.pytest_plugin, '_current_runner', None)
        asyncio.set_event_loop(None)
        conftest.pytest_runtest_setup()
        assert asyncio.get_event_loop() is session_loop

        # Active AnyIO runner: keep the runner's current loop untouched.
        monkeypatch.setattr(anyio.pytest_plugin, '_current_runner', object())
        asyncio.set_event_loop(other_loop)
        conftest.pytest_runtest_setup()
        assert asyncio.get_event_loop() is other_loop

        # No session loop recorded yet: leave the current loop untouched.
        monkeypatch.setattr(conftest, '_session_event_loop', None)
        monkeypatch.setattr(anyio.pytest_plugin, '_current_runner', None)
        asyncio.set_event_loop(other_loop)
        conftest.pytest_runtest_setup()
        assert asyncio.get_event_loop() is other_loop
    finally:
        asyncio.set_event_loop(original_loop)
        session_loop.close()
        other_loop.close()


def test_configure_deprecated_model_warning_filters_skips_when_recording() -> None:
    """Session-level deprecated-model warning filters are installed only for playback, not recording."""
    lines: list[tuple[str, str]] = []

    def make_config(record_mode: str | None) -> pytest.Config:
        def getoption(name: str, default: str | None = None) -> str | None:
            return record_mode if name == 'record_mode' else default  # pragma: no branch

        def addinivalue_line(name: str, line: str) -> None:
            lines.append((name, line))

        return cast(pytest.Config, SimpleNamespace(getoption=getoption, addinivalue_line=addinivalue_line))

    conftest._configure_deprecated_model_warning_filters(make_config('rewrite'))  # pyright: ignore[reportPrivateUsage]
    assert lines == []

    conftest._configure_deprecated_model_warning_filters(make_config('none'))  # pyright: ignore[reportPrivateUsage]
    assert lines == [('filterwarnings', line) for line in conftest.deprecated_model_warning_filters('none')]


def test_test_env_preserves_original_value_across_multiple_updates(monkeypatch: pytest.MonkeyPatch) -> None:
    """`TestEnv` keeps the initial value of a variable when modified multiple times before `reset()`."""
    unset_var = 'PYDANTIC_AI_TEST_ENV_UNSET_VAR'
    existing_var = 'PYDANTIC_AI_TEST_ENV_EXISTING_VAR'
    monkeypatch.delenv(unset_var, raising=False)
    monkeypatch.setenv(existing_var, 'original')

    # Unset variable: set then remove must leave it unset after reset().
    env = conftest.TestEnv()
    env.set(unset_var, 'temp')
    env.remove(unset_var)
    env.reset()
    assert unset_var not in os.environ

    # Unset variable: remove then set must leave it unset after reset().
    env = conftest.TestEnv()
    env.remove(unset_var)
    env.set(unset_var, 'temp')
    env.reset()
    assert unset_var not in os.environ

    # Existing variable: set twice must restore the original value after reset().
    env = conftest.TestEnv()
    env.set(existing_var, 'first')
    env.set(existing_var, 'second')
    env.reset()
    assert os.environ[existing_var] == 'original'

    # Existing variable: remove then set must restore the original value after reset().
    env = conftest.TestEnv()
    env.remove(existing_var)
    env.set(existing_var, 'replacement')
    env.reset()
    assert os.environ[existing_var] == 'original'
