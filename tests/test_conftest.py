from __future__ import annotations

import io
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, cast

import httpx2
import pytest
from cassetter import Body, Cassette, RecordMode, WsFrame
from coverage.python import get_python_source

from . import conftest, main_module_guard
from .conftest import (
    BLOCKBUSTER_EXEMPTIONS,
    RequestCapture,
    check_vcr_cassette_usage,
    drop_root_log_handlers_on_closed_streams,
)

if TYPE_CHECKING:
    from blockbuster import BlockBuster, BlockingError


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
