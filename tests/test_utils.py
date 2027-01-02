from __future__ import annotations as _annotations

import asyncio
import contextlib
import contextvars
import copy
import functools
import importlib.util
import itertools
import os
import re
import sys
import threading
import warnings
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib.metadata import distributions
from types import AsyncGeneratorType, ModuleType, SimpleNamespace
from typing import Any, Literal, cast

import anyio
import pytest

import pydantic_ai._utils as utils_module
from pydantic_ai import Agent, UserError
from pydantic_ai._json_schema import InlineDefsJsonSchemaTransformer, resolve_json_pointer
from pydantic_ai._utils import (
    UNSET,
    PeekableAsyncStream,
    ScopedTask,
    await_maybe,
    check_object_json_schema,
    dataclasses_no_defaults_repr,
    estimate_string_tokens,
    format_inlined_text_file,
    get_first_param_type,
    group_by_temporal,
    has_yaml_structured_suffix,
    is_async_callable,
    is_google_files_api_url,
    is_provider_file_url,
    is_str_dict,
    is_youtube_url,
    json_nesting_exceeds,
    merge_json_schema_defs,
    replace_no_init,
    run_in_executor,
    strip_markdown_fences,
    using_thread_executor,
)
from pydantic_ai.models.test import TestModel
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ._inline_snapshot import snapshot
from ._regex_steps import Scan, StepCounter
from .conftest import no_leaked_tasks, undrivable_event_loop
from .models.mock_async_stream import MockAsyncStream
from .realtime.simulation._loop import SimulatedLoop


@pytest.mark.parametrize(
    'url,expected',
    [
        pytest.param('https://generativelanguage.googleapis.com/v1beta/files/abc123', True, id='file'),
        pytest.param('https://generativelanguage.googleapis.com/v1beta/files', True, id='bare-prefix'),
        # Current prefix behavior, not a URL-validity requirement.
        pytest.param('https://generativelanguage.googleapis.com/v1beta/filesOther', True, id='prefix-only'),
        pytest.param(
            'https://generativelanguage.googleapis.com/v1beta/files/abc?alt=media#ref', True, id='query-fragment'
        ),
        pytest.param('', False, id='empty'),
        pytest.param('http://generativelanguage.googleapis.com/v1beta/files/abc123', False, id='http'),
        pytest.param('https://generativelanguage.googleapis.com/v1/files/abc123', False, id='other-version'),
        pytest.param('https://generativelanguage.googleapis.com/v1beta/file/abc123', False, id='other-path'),
        pytest.param('https://GENERATIVELANGUAGE.googleapis.com/v1beta/files/abc123', False, id='case-sensitive'),
        pytest.param('https://generativelanguage.googleapis.com.evil/v1beta/files/abc123', False, id='other-host'),
        pytest.param('https://generativelanguage.googleapis.com:443/v1beta/files/abc123', False, id='explicit-port'),
        pytest.param(' https://generativelanguage.googleapis.com/v1beta/files/abc123', False, id='leading-space'),
        pytest.param('gs://bucket/file.png', False, id='cloud-storage'),
    ],
)
def test_is_google_files_api_url(url: str, expected: bool):
    """Pin classification directly: cassette matching alone does not protect prefix edge cases."""
    assert is_google_files_api_url(url) is expected


@pytest.mark.parametrize(
    'url,expected',
    [
        pytest.param('https://generativelanguage.googleapis.com/v1beta/files/abc123', True, id='files-v1beta'),
        pytest.param('https://generativelanguage.googleapis.com/v1/files/abc123', True, id='files-v1'),
        pytest.param('https://GENERATIVELANGUAGE.googleapis.com/v1beta/files/abc123', True, id='files-upper-host'),
        pytest.param('https://generativelanguage%2Egoogleapis.com/v1beta/files/abc123', True, id='files-encoded-dot'),
        pytest.param('https://generativelanguage.googleapis.com./files/abc123', True, id='files-trailing-dot'),
        pytest.param('https://user@generativelanguage.googleapis.com/files/abc123', True, id='files-userinfo'),
        pytest.param('files/abc123', True, id='bare-files-name'),
        pytest.param('https://storage.googleapis.com/bucket/key.pdf', True, id='storage'),
        pytest.param('https://bucket.storage.googleapis.com/key.pdf', True, id='storage-subdomain'),
        pytest.param('gs://bucket/key.pdf', True, id='gs'),
        pytest.param('s3://bucket/key.pdf', True, id='s3'),
        pytest.param('', True, id='empty'),
        pytest.param('https:///files/abc123', True, id='no-host'),
        pytest.param('https://example.com\\@generativelanguage.googleapis.com/files/abc123', True, id='backslash'),
        pytest.param('https://[generativelanguage.googleapis.com/files/abc123', True, id='unparseable'),
        pytest.param(
            'https://\uff47enerativelanguage.googleapis.com/v1beta/files/abc123', True, id='files-full-width-letter'
        ),
        pytest.param('https://storage.googleapis.com\u3002/bucket/key.pdf', True, id='storage-ideographic-full-stop'),
        pytest.param('https://a..b/report.pdf', True, id='no-idna-form'),
        pytest.param('https://' + '.'.join(['a' * 60] * 5) + '/report.pdf', True, id='host-longer-than-a-dns-name'),
        pytest.param('https://' + '%61' * 2000 + '.example/report.pdf', True, id='encoded-host-longer-than-a-dns-name'),
        pytest.param('https://b\u00fccher.example/report.pdf', False, id='public-idn'),
        pytest.param('https://example.com/report.pdf', False, id='public'),
        pytest.param('http://example.com/report.pdf', False, id='public-http'),
        pytest.param('https://generativelanguage.googleapis.com.example.com/files/abc123', False, id='lookalike'),
        pytest.param('https://www.youtube.com/watch?v=lCdaVNyHtjU', False, id='youtube'),
    ],
)
def test_is_provider_file_url(url: str, expected: bool):
    """Pin classification directly: the URL forms here (IDNA hosts, encoded dots, over-long hosts, URLs that fail to parse) reach no recorded request."""
    assert is_provider_file_url(url) is expected


@pytest.mark.parametrize(
    'url,expected',
    [
        pytest.param('https://www.youtube.com/watch?v=lCdaVNyHtjU', True, id='youtube'),
        pytest.param('https://youtube.com/watch?v=lCdaVNyHtjU', True, id='youtube-bare'),
        pytest.param('https://youtu.be/lCdaVNyHtjU', True, id='youtube-short'),
        pytest.param('http://music.youtube.com/watch?v=lCdaVNyHtjU', True, id='youtube-subdomain'),
        pytest.param('https://YOUTU.BE./lCdaVNyHtjU', True, id='youtube-upper-trailing-dot'),
        pytest.param('https://www%2Eyoutube.com/watch?v=lCdaVNyHtjU', True, id='youtube-encoded-dot'),
        pytest.param('https://www.\uff59outube.com/watch?v=lCdaVNyHtjU', True, id='youtube-full-width-letter'),
        pytest.param('https://www.youtube.com.example.com/watch?v=lCdaVNyHtjU', False, id='lookalike'),
        pytest.param('https://notyoutube.com/watch?v=lCdaVNyHtjU', False, id='suffix-lookalike'),
        pytest.param('https://example.com/youtube.com/video.mp4', False, id='public'),
        pytest.param('youtube.com/watch?v=lCdaVNyHtjU', False, id='schemeless'),
        pytest.param('https://[youtube.com/watch', False, id='unparseable'),
    ],
)
def test_is_youtube_url(url: str, expected: bool):
    """Pin classification directly: the host forms here (IDNA hosts, encoded dots, lookalikes, URLs that fail to parse) reach no recorded request.

    Hosts are compared like `is_provider_file_url`'s; a URL whose host can't be compared is left to that check.
    """
    assert is_youtube_url(url) is expected


async def test_await_maybe():
    async def _coro() -> int:
        return 1

    # A plain (non-awaitable) value is returned unchanged.
    assert await await_maybe(1) == 1
    # A coroutine (however it was produced — e.g. a plain `def` returning one) is awaited.
    assert await await_maybe(_coro()) == 1


def test_get_first_param_type_annotation_type_error():
    """An annotation that can't be evaluated at all stays a silent `None`, unlike an unresolvable name."""

    def function(value: int) -> None:
        pass

    # Not every resolution failure is a `NameError`: this one raises `TypeError` when evaluated.
    function.__annotations__['value'] = 'int | 5'

    assert get_first_param_type(function) is None


_VIRTUAL_CLOCK = ('asyncio', {'loop_factory': SimulatedLoop})


@pytest.mark.parametrize(
    'anyio_backend,interval,expected',
    [
        pytest.param(_VIRTUAL_CLOCK, None, snapshot([[1], [2], [3]]), id='None'),
        pytest.param('asyncio', 0, snapshot([[1], [2], [3]]), id='0'),
        pytest.param(_VIRTUAL_CLOCK, 0.025, snapshot([[1], [2], [3]]), id='0.025'),
        pytest.param(_VIRTUAL_CLOCK, 0.075, snapshot([[1, 2], [3]]), id='0.075'),
        pytest.param(_VIRTUAL_CLOCK, 0.25, snapshot([[1, 2, 3]]), id='0.25'),
    ],
)
async def test_group_by_temporal(interval: float | None, expected: list[list[int]], monkeypatch: pytest.MonkeyPatch):
    """Items 50 ms apart group by the window that opens on each group's first item.

    The window's deadline is soft, so an item due exactly on it may join either group. Every case but `0` runs on a
    virtual clock that the window reads too, so items arrive exactly when the producer says, and each window ends at
    least 25 ms from any arrival: asyncio runs every timer due within its clock's resolution of now together, and
    that resolution is 15.6 ms on Windows before Python 3.13. `0` stays on the real clock: a zero window polls with
    a zero timeout, which never lets a virtual clock move.
    """
    # The window reads the loop's clock: on the real loop that is `time.monotonic()` already.
    monkeypatch.setattr('pydantic_ai._utils.time', SimpleNamespace(monotonic=asyncio.get_running_loop().time))

    async def yield_groups() -> AsyncIterator[int]:
        yield 1
        await asyncio.sleep(0.05)
        yield 2
        await asyncio.sleep(0.05)
        yield 3
        await asyncio.sleep(0.05)

    async with group_by_temporal(yield_groups(), soft_max_interval=interval) as groups_iter:
        groups: list[list[int]] = [g async for g in groups_iter]
        assert groups == expected


def test_group_by_temporal_first_window_starts_on_first_item(monkeypatch: pytest.MonkeyPatch):
    """The debounce window must start when the first item arrives, not when iteration begins.

    Regression test for #5946. A slow first item — e.g. the latency before a model's first
    streamed token — used to have its window measured from iteration start, so the window
    elapsed before the item arrived and it was emitted in a group of its own. Here the first
    item is delayed well past the window, yet must still group with a second item that arrives
    within the window of the first: correct output is `[[1, 2]]`, the bug produced `[[1], [2]]`.

    The test moves a virtual clock itself, and the window reads it, so the items arrive exactly when it
    says. On the real clock, a busy runner (a GC pass, the coverage tracer, a descheduled CPU) can hold the
    producer up past the window and split the group just as the bug did.
    """
    interval = 0.05

    async def yield_groups() -> AsyncIterator[int]:
        await asyncio.sleep(interval * 3)  # first item arrives long after iteration started
        yield 1
        await asyncio.sleep(interval / 5)  # second item arrives well within the first item's window
        yield 2

    async def collect() -> list[list[int]]:
        async with group_by_temporal(yield_groups(), soft_max_interval=interval) as groups_iter:
            return [g async for g in groups_iter]

    with contextlib.closing(SimulatedLoop()) as loop:
        monkeypatch.setattr('pydantic_ai._utils.time', SimpleNamespace(monotonic=loop.time))
        groups = loop.create_task(collect())
        loop.run_until_idle()
        loop.advance_clock(interval * 3)
        loop.run_until_idle()
        loop.advance_clock(interval / 5)
        loop.run_until_idle()
        assert groups.result() == [[1, 2]]


@pytest.mark.parametrize('interval', [None, 0.1])
async def test_group_by_temporal_closes_groups_on_early_exit(interval: float | None):
    """Leaving `group_by_temporal` closes the groups iterator it handed out, even when the consumer broke out early.

    Left open, that iterator is closed by the garbage collector instead, in a detached `aclose()` task that can still be
    pending when the caller expects its tasks to be done. Through `stream_text()` or `stream_response()` that depends on
    when the collector happens to run, so the contract is pinned here: the iterator is held, so only `group_by_temporal`
    can close it.
    """

    async def items() -> AsyncIterator[int]:
        yield 1
        yield 2

    async with group_by_temporal(items(), soft_max_interval=interval) as groups_iter:
        async for _ in groups_iter:  # pragma: no branch
            break
    assert isinstance(groups_iter, AsyncGeneratorType)
    assert groups_iter.ag_frame is None


def test_check_object_json_schema():
    object_schema = {'type': 'object', 'properties': {'a': {'type': 'string'}}}
    assert check_object_json_schema(object_schema) == object_schema

    assert check_object_json_schema(
        {
            '$defs': {
                'JsonModel': {
                    'properties': {
                        'type': {'title': 'Type', 'type': 'string'},
                        'items': {'anyOf': [{'type': 'string'}, {'type': 'null'}]},
                    },
                    'required': ['type', 'items'],
                    'title': 'JsonModel',
                    'type': 'object',
                }
            },
            '$ref': '#/$defs/JsonModel',
        }
    ) == {
        'properties': {
            'items': {'anyOf': [{'type': 'string'}, {'type': 'null'}]},
            'type': {'title': 'Type', 'type': 'string'},
        },
        'required': ['type', 'items'],
        'title': 'JsonModel',
        'type': 'object',
    }

    # Can't remove the recursive ref here:
    assert check_object_json_schema(
        {
            '$defs': {
                'JsonModel': {
                    'properties': {
                        'type': {'title': 'Type', 'type': 'string'},
                        'items': {'anyOf': [{'$ref': '#/$defs/JsonModel'}, {'type': 'null'}]},
                    },
                    'required': ['type', 'items'],
                    'title': 'JsonModel',
                    'type': 'object',
                }
            },
            '$ref': '#/$defs/JsonModel',
        }
    ) == {
        '$defs': {
            'JsonModel': {
                'properties': {
                    'items': {'anyOf': [{'$ref': '#/$defs/JsonModel'}, {'type': 'null'}]},
                    'type': {'title': 'Type', 'type': 'string'},
                },
                'required': ['type', 'items'],
                'title': 'JsonModel',
                'type': 'object',
            }
        },
        '$ref': '#/$defs/JsonModel',
    }

    array_schema = {'type': 'array', 'items': {'type': 'string'}}
    with pytest.raises(UserError, match=r'^Schema must be an object$'):
        check_object_json_schema(array_schema)


@pytest.mark.parametrize('peek_first', [True, False])
async def test_peekable_async_stream(peek_first: bool):
    async_stream = MockAsyncStream(iter([1, 2, 3]))
    peekable_async_stream: PeekableAsyncStream[int, MockAsyncStream[int]] = PeekableAsyncStream(async_stream)

    items: list[int] = []

    # We need to both peek before starting the stream, and not, to achieve full coverage
    if peek_first:
        assert not await peekable_async_stream.is_exhausted()
        assert await peekable_async_stream.peek() == 1

    async for item in peekable_async_stream:
        items.append(item)

        # The next line is included mostly for the sake of achieving coverage
        assert await peekable_async_stream.peek() == (item + 1 if item < 3 else UNSET)

    assert await peekable_async_stream.is_exhausted()
    assert await peekable_async_stream.peek() is UNSET
    assert items == [1, 2, 3]


async def test_peekable_async_stream_aclose_before_iteration():
    class AsyncIteratorNoClose:
        def __aiter__(self) -> AsyncIteratorNoClose:
            return self  # pragma: no cover

        async def __anext__(self) -> int:
            raise StopAsyncIteration  # pragma: no cover

    peekable_async_stream: PeekableAsyncStream[int, AsyncIteratorNoClose] = PeekableAsyncStream(AsyncIteratorNoClose())
    await peekable_async_stream.aclose()

    assert await peekable_async_stream.is_exhausted()


@pytest.mark.parametrize('peek_pull', [False, True])
async def test_peekable_async_stream_aclose_cancels_in_flight_pull(peek_pull: bool):
    """Closing independently of a stalled pull must finalize the source without cancelling its consumer."""
    pull_started = anyio.Event()
    finalized = anyio.Event()
    followup_ran = anyio.Event()

    async def source() -> AsyncIterator[int]:
        try:
            yield 1
            pull_started.set()
            await asyncio.sleep(30)
        finally:
            finalized.set()

    stream: PeekableAsyncStream[int, AsyncIterator[int]] = PeekableAsyncStream(source())
    assert await anext(stream) == 1

    async def consume() -> None:
        if peek_pull:
            assert await stream.peek() is UNSET
        else:
            with pytest.raises(StopAsyncIteration):
                await anext(stream)
        followup_ran.set()

    pull = asyncio.create_task(consume())
    await pull_started.wait()

    with anyio.fail_after(5):
        await stream.aclose()
        await finalized.wait()
        await pull

    assert followup_ran.is_set()
    assert not pull.cancelled()


async def test_peekable_async_stream_aclose_cancels_all_in_flight_pulls():
    pull_started = anyio.Event()
    source_closed = anyio.Event()
    peek_done = anyio.Event()
    next_done = anyio.Event()

    async def source() -> AsyncIterator[int]:
        try:
            pull_started.set()
            await anyio.sleep_forever()
            yield 1  # pragma: no cover
        finally:
            source_closed.set()

    stream: PeekableAsyncStream[int, AsyncIterator[int]] = PeekableAsyncStream(source())

    async def peek() -> None:
        assert await stream.peek() is UNSET
        peek_done.set()

    async def pull() -> None:
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        next_done.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(peek)
        await pull_started.wait()
        task_group.start_soon(pull)
        await anyio.sleep(0)
        assert len(stream._pull_scopes) == 2  # pyright: ignore[reportPrivateUsage]
        with anyio.fail_after(1):
            await stream.aclose()
            await source_closed.wait()
            await peek_done.wait()
            await next_done.wait()


def test_run_until_complete_cleans_up_own_task_on_interrupt():
    """A `KeyboardInterrupt` during `run_until_complete` must drive our own coroutine's cleanup
    (closing model streams and HTTP connections via its `async with`/`finally` blocks) and leave no
    pending task, without cancelling other tasks on the caller-owned loop.

    This is a unit test rather than a public-API/VCR test because it requires a real interrupt to
    arrive mid-`run_until_complete` while the coroutine is suspended, which can't be triggered
    reliably through the public API; we simulate the interrupt by patching the loop.
    """
    cleaned: list[str] = []

    async def coro() -> None:
        try:
            await asyncio.Event().wait()  # suspends forever
        finally:
            cleaned.append('cleaned')

    loop = utils_module.get_event_loop()

    # An unrelated task on the (caller-owned) loop that must survive: the reporter's `all_tasks()`
    # sledgehammer would cancel this, ours must not.
    async def bystander() -> None:
        await asyncio.Event().wait()

    bystander_task = loop.create_task(bystander())

    real_run_until_complete = loop.run_until_complete
    calls = 0

    def interrupt_once(future: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Let our task (and the bystander) start and suspend, then simulate Ctrl-C reaching the
            # caller of `run_until_complete`.
            loop.call_soon(loop.stop)
            loop.run_forever()
            raise KeyboardInterrupt
        return real_run_until_complete(future)

    with no_leaked_tasks(loop), pytest.MonkeyPatch.context() as mp:
        mp.setattr(loop, 'run_until_complete', interrupt_once)
        with pytest.raises(KeyboardInterrupt):
            utils_module.run_until_complete(coro())

    assert cleaned == ['cleaned']  # our coroutine's cleanup ran
    assert not bystander_task.cancelled()  # the unrelated task was left alone

    bystander_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        loop.run_until_complete(bystander_task)


def test_run_until_complete_interrupt_keeps_existing_context():
    """An interrupt that already has a `__context__` keeps it, rather than getting the cleanup's exception.

    This is the case when `run_sync()` is interrupted while the caller is handling another exception:
    the interrupt's traceback still shows that exception, at the cost of the run state not being
    reachable from it.

    A unit test for the same reason as `test_run_until_complete_cleans_up_own_task_on_interrupt`;
    `test_run_sync_keyboard_interrupt_carries_run_state` covers chaining the cleanup's exception.
    """

    async def coro() -> None:
        await asyncio.Event().wait()  # suspends forever

    loop = utils_module.get_event_loop()
    real_run_until_complete = loop.run_until_complete
    calls = 0

    def interrupt_while_handling_error(future: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            loop.call_soon(loop.stop)
            loop.run_forever()
            try:
                raise ValueError('being handled')
            except ValueError:
                raise KeyboardInterrupt
        return real_run_until_complete(future)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(loop, 'run_until_complete', interrupt_while_handling_error)
        with pytest.raises(KeyboardInterrupt) as exc_info:
            utils_module.run_until_complete(coro())

    assert isinstance(exc_info.value.__context__, ValueError)
    assert not exc_info.value.__suppress_context__


def test_run_sync_on_undrivable_event_loop():
    """`run_sync()` on an event loop that can't be driven by the caller raises a clear `UserError`.

    Temporal's workflow event loop is like this: it never implements `run_until_complete()`. Before this was
    detected, `agent.run_sync()` inside a workflow raised the bare `NotImplementedError` CPython's abstract
    method raises, which Temporal doesn't recognize as a deterministic failure, so it retried the workflow
    task forever and the caller hung. See https://github.com/pydantic/pydantic-ai/issues/6899.
    """
    agent = Agent(TestModel())

    with undrivable_event_loop():
        with pytest.raises(UserError) as exc_info:
            agent.run_sync('Hello')

    assert str(exc_info.value) == snapshot(
        'The current event loop (UndrivableEventLoop) does not implement `run_until_complete()`, which synchronous methods need in order to run their asynchronous implementation. This is the case inside a Temporal workflow, whose event loop can only be driven by Temporal itself. Use the asynchronous method instead, e.g. `await agent.run()` rather than `agent.run_sync()`.'
    )


def test_run_sync_propagates_not_implemented_error_from_tool():
    """A `NotImplementedError` raised by user code must not be relabelled as an event loop `UserError`."""
    agent = Agent(TestModel())

    @agent.tool_plain
    def my_tool() -> str:
        raise NotImplementedError('Not implemented by the user')

    with pytest.raises(NotImplementedError) as exc_info:
        agent.run_sync('Hello')

    assert type(exc_info.value) is NotImplementedError
    assert str(exc_info.value) == snapshot('Not implemented by the user')


def test_package_versions(capsys: pytest.CaptureFixture[str]):
    if os.getenv('CI'):
        with capsys.disabled():  # pragma: lax no cover
            print('\npackage versions:')
            packages = sorted((package.metadata['Name'], package.version) for package in distributions())
            for name, version in packages:
                print(f'{name:30} {version}')


async def test_run_in_executor_with_contextvars() -> None:
    ctx_var = contextvars.ContextVar('test_var', default='default')
    ctx_var.set('original_value')

    result = await run_in_executor(ctx_var.get)
    assert result == ctx_var.get()

    ctx_var.set('new_value')
    result = await run_in_executor(ctx_var.get)
    assert result == ctx_var.get()

    # show that the old version did not work
    old_result = asyncio.get_running_loop().run_in_executor(None, ctx_var.get)
    assert old_result != ctx_var.get()


async def test_run_in_executor_with_disable_threads() -> None:
    from pydantic_ai._utils import disable_threads

    calls: list[str] = []

    def sync_func() -> str:
        calls.append('called')
        return 'result'

    # Without disable_threads, should use threading
    result = await run_in_executor(sync_func)
    assert result == 'result'
    assert calls == ['called']

    # With disable_threads enabled, should execute directly
    calls.clear()
    with disable_threads():
        result = await run_in_executor(sync_func)
        assert result == 'result'
        assert calls == ['called']


async def test_run_in_executor_with_custom_executor() -> None:
    main_thread = threading.current_thread()

    def sync_func() -> threading.Thread:
        return threading.current_thread()

    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix='custom-pool')
    try:
        with using_thread_executor(executor):
            result = await run_in_executor(sync_func)
            assert result is not main_thread
            assert result.name.startswith('custom-pool')
    finally:
        executor.shutdown(wait=True)


async def test_run_in_executor_custom_executor_preserves_context_vars() -> None:
    ctx_var = contextvars.ContextVar('test_var', default='default')
    ctx_var.set('custom_value')

    executor = ThreadPoolExecutor(max_workers=2)
    try:
        with using_thread_executor(executor):
            result = await run_in_executor(ctx_var.get)
            assert result == 'custom_value'
    finally:
        executor.shutdown(wait=True)


async def test_disable_threads_takes_priority_over_custom_executor() -> None:
    from pydantic_ai._utils import disable_threads

    main_thread = threading.current_thread()

    def check_thread() -> threading.Thread:
        return threading.current_thread()

    executor = ThreadPoolExecutor(max_workers=2)
    try:
        with using_thread_executor(executor):
            with disable_threads():
                result = await run_in_executor(check_thread)
                assert result is main_thread
    finally:
        executor.shutdown(wait=True)


def _load_utils_module_for_current_platform() -> ModuleType:
    """Execute `pydantic_ai._utils` into a private module object under the current `sys.platform`.

    `_disable_threads` evaluates its default at import time, so the platform tests below need the module
    executed under a patched platform. Loading a separate copy keeps the shared module untouched: reloading
    it in place rebinds module-level singletons such as `UNSET`, which breaks every later test that compares
    against the identity imported at collection time.
    """
    spec = importlib.util.find_spec(utils_module.__name__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def test_disable_threads_defaults_false_on_non_emscripten(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'linux')
    platform_utils = _load_utils_module_for_current_platform()
    main_thread = threading.current_thread()

    def check_thread() -> threading.Thread:
        return threading.current_thread()

    result = await platform_utils.run_in_executor(check_thread)
    assert result is not main_thread
    assert utils_module.UNSET is UNSET


async def test_run_in_executor_runs_inline_by_default_on_emscripten(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'emscripten')
    platform_utils = _load_utils_module_for_current_platform()
    main_thread = threading.current_thread()

    def check_thread() -> threading.Thread:
        return threading.current_thread()

    result = await platform_utils.run_in_executor(check_thread)
    assert result is main_thread
    assert utils_module.UNSET is UNSET


def test_is_async_callable():
    def sync_func(): ...  # pragma: no branch

    assert is_async_callable(sync_func) is False

    async def async_func(): ...  # pragma: no branch

    assert is_async_callable(async_func) is True

    class AsyncCallable:
        async def __call__(self): ...  # pragma: no branch

    partial_async_callable = functools.partial(AsyncCallable())
    assert is_async_callable(partial_async_callable) is True


def test_merge_json_schema_defs():
    foo_bar_schema = {
        '$defs': {
            'Bar': {
                'description': 'Bar description',
                'properties': {'bar': {'type': 'string'}},
                'required': ['bar'],
                'title': 'Bar',
                'type': 'object',
            },
            'Foo': {
                'description': 'Foo description',
                'properties': {'foo': {'type': 'string'}},
                'required': ['foo'],
                'title': 'Foo',
                'type': 'object',
            },
        },
        'properties': {'foo': {'$ref': '#/$defs/Foo'}, 'bar': {'$ref': '#/$defs/Bar'}},
        'required': ['foo', 'bar'],
        'type': 'object',
        'title': 'FooBar',
    }

    foo_bar_baz_schema = {
        '$defs': {
            'Baz': {
                'description': 'Baz description',
                'properties': {'baz': {'type': 'string'}},
                'required': ['baz'],
                'title': 'Baz',
                'type': 'object',
            },
            'Foo': {
                'description': 'Foo description. Note that this is different from the Foo in foo_bar_schema!',
                'properties': {'foo': {'type': 'int'}},
                'required': ['foo'],
                'title': 'Foo',
                'type': 'object',
            },
            'Bar': {
                'description': 'Bar description',
                'properties': {'bar': {'type': 'string'}},
                'required': ['bar'],
                'title': 'Bar',
                'type': 'object',
            },
        },
        'properties': {'foo': {'$ref': '#/$defs/Foo'}, 'baz': {'$ref': '#/$defs/Baz'}, 'bar': {'$ref': '#/$defs/Bar'}},
        'required': ['foo', 'baz', 'bar'],
        'type': 'object',
        'title': 'FooBarBaz',
    }

    # A schema with no title that will cause numeric suffixes
    no_title_schema = {
        '$defs': {
            'Foo': {
                'description': 'Another different Foo',
                'properties': {'foo': {'type': 'boolean'}},
                'required': ['foo'],
                'title': 'Foo',
                'type': 'object',
            },
            'Bar': {
                'description': 'Another different Bar',
                'properties': {'bar': {'type': 'number'}},
                'required': ['bar'],
                'title': 'Bar',
                'type': 'object',
            },
        },
        'properties': {'foo': {'$ref': '#/$defs/Foo'}, 'bar': {'$ref': '#/$defs/Bar'}},
        'required': ['foo', 'bar'],
        'type': 'object',
    }

    # Another schema with no title that will cause more numeric suffixes
    another_no_title_schema = {
        '$defs': {
            'Foo': {
                'description': 'Yet another different Foo',
                'properties': {'foo': {'type': 'array'}},
                'required': ['foo'],
                'title': 'Foo',
                'type': 'object',
            },
            'Bar': {
                'description': 'Yet another different Bar',
                'properties': {'bar': {'type': 'object'}},
                'required': ['bar'],
                'title': 'Bar',
                'type': 'object',
            },
        },
        'properties': {'foo': {'$ref': '#/$defs/Foo'}, 'bar': {'$ref': '#/$defs/Bar'}},
        'required': ['foo', 'bar'],
        'type': 'object',
    }

    # Schema with nested properties, array items, prefixItems, and anyOf/oneOf
    complex_schema = {
        '$defs': {
            'Nested': {
                'description': 'A nested type',
                'properties': {'nested': {'type': 'string'}},
                'required': ['nested'],
                'title': 'Nested',
                'type': 'object',
            },
            'ArrayItem': {
                'description': 'An array item type',
                'properties': {'item': {'type': 'string'}},
                'required': ['item'],
                'title': 'ArrayItem',
                'type': 'object',
            },
            'UnionType': {
                'description': 'A union type',
                'properties': {'union': {'type': 'string'}},
                'required': ['union'],
                'title': 'UnionType',
                'type': 'object',
            },
        },
        'properties': {
            'nested_props': {
                'type': 'object',
                'properties': {
                    'deep_nested': {'$ref': '#/$defs/Nested'},
                },
            },
            'array_with_items': {
                'type': 'array',
                'items': {'$ref': '#/$defs/ArrayItem'},
            },
            'array_with_prefix': {
                'type': 'array',
                'prefixItems': [
                    {'$ref': '#/$defs/ArrayItem'},
                    {'$ref': '#/$defs/Nested'},
                ],
            },
            'union_anyOf': {
                'anyOf': [
                    {'$ref': '#/$defs/UnionType'},
                    {'$ref': '#/$defs/Nested'},
                ],
            },
            'union_oneOf': {
                'oneOf': [
                    {'$ref': '#/$defs/UnionType'},
                    {'$ref': '#/$defs/ArrayItem'},
                ],
            },
        },
        'type': 'object',
        'title': 'ComplexSchema',
    }

    schemas = [foo_bar_schema, foo_bar_baz_schema, no_title_schema, another_no_title_schema, complex_schema]
    rewritten_schemas, all_defs = merge_json_schema_defs(schemas)
    assert all_defs == snapshot(
        {
            'Bar': {
                'description': 'Bar description',
                'properties': {'bar': {'type': 'string'}},
                'required': ['bar'],
                'title': 'Bar',
                'type': 'object',
            },
            'Foo': {
                'description': 'Foo description',
                'properties': {'foo': {'type': 'string'}},
                'required': ['foo'],
                'title': 'Foo',
                'type': 'object',
            },
            'Baz': {
                'description': 'Baz description',
                'properties': {'baz': {'type': 'string'}},
                'required': ['baz'],
                'title': 'Baz',
                'type': 'object',
            },
            'FooBarBaz_Foo_1': {
                'description': 'Foo description. Note that this is different from the Foo in foo_bar_schema!',
                'properties': {'foo': {'type': 'int'}},
                'required': ['foo'],
                'title': 'Foo',
                'type': 'object',
            },
            'Foo_1': {
                'description': 'Another different Foo',
                'properties': {'foo': {'type': 'boolean'}},
                'required': ['foo'],
                'title': 'Foo',
                'type': 'object',
            },
            'Bar_1': {
                'description': 'Another different Bar',
                'properties': {'bar': {'type': 'number'}},
                'required': ['bar'],
                'title': 'Bar',
                'type': 'object',
            },
            'Foo_2': {
                'description': 'Yet another different Foo',
                'properties': {'foo': {'type': 'array'}},
                'required': ['foo'],
                'title': 'Foo',
                'type': 'object',
            },
            'Bar_2': {
                'description': 'Yet another different Bar',
                'properties': {'bar': {'type': 'object'}},
                'required': ['bar'],
                'title': 'Bar',
                'type': 'object',
            },
            'Nested': {
                'description': 'A nested type',
                'properties': {'nested': {'type': 'string'}},
                'required': ['nested'],
                'title': 'Nested',
                'type': 'object',
            },
            'ArrayItem': {
                'description': 'An array item type',
                'properties': {'item': {'type': 'string'}},
                'required': ['item'],
                'title': 'ArrayItem',
                'type': 'object',
            },
            'UnionType': {
                'description': 'A union type',
                'properties': {'union': {'type': 'string'}},
                'required': ['union'],
                'title': 'UnionType',
                'type': 'object',
            },
        }
    )
    assert rewritten_schemas == snapshot(
        [
            {
                'properties': {'foo': {'$ref': '#/$defs/Foo'}, 'bar': {'$ref': '#/$defs/Bar'}},
                'required': ['foo', 'bar'],
                'type': 'object',
                'title': 'FooBar',
            },
            {
                'properties': {
                    'foo': {'$ref': '#/$defs/FooBarBaz_Foo_1'},
                    'baz': {'$ref': '#/$defs/Baz'},
                    'bar': {'$ref': '#/$defs/Bar'},
                },
                'required': ['foo', 'baz', 'bar'],
                'type': 'object',
                'title': 'FooBarBaz',
            },
            {
                'properties': {'foo': {'$ref': '#/$defs/Foo_1'}, 'bar': {'$ref': '#/$defs/Bar_1'}},
                'required': ['foo', 'bar'],
                'type': 'object',
            },
            {
                'properties': {'foo': {'$ref': '#/$defs/Foo_2'}, 'bar': {'$ref': '#/$defs/Bar_2'}},
                'required': ['foo', 'bar'],
                'type': 'object',
            },
            {
                'properties': {
                    'nested_props': {
                        'type': 'object',
                        'properties': {
                            'deep_nested': {'$ref': '#/$defs/Nested'},
                        },
                    },
                    'array_with_items': {
                        'type': 'array',
                        'items': {'$ref': '#/$defs/ArrayItem'},
                    },
                    'array_with_prefix': {
                        'type': 'array',
                        'prefixItems': [
                            {'$ref': '#/$defs/ArrayItem'},
                            {'$ref': '#/$defs/Nested'},
                        ],
                    },
                    'union_anyOf': {
                        'anyOf': [
                            {'$ref': '#/$defs/UnionType'},
                            {'$ref': '#/$defs/Nested'},
                        ],
                    },
                    'union_oneOf': {
                        'oneOf': [
                            {'$ref': '#/$defs/UnionType'},
                            {'$ref': '#/$defs/ArrayItem'},
                        ],
                    },
                },
                'type': 'object',
                'title': 'ComplexSchema',
            },
        ]
    )


def test_merge_json_schema_defs_internal_refs_in_renamed_defs():
    """When defs are renamed due to collisions, internal $refs within those defs must also be updated."""
    schema_a = {
        '$defs': {
            'Inner': {'type': 'object', 'properties': {'x': {'type': 'string'}}},
            'Outer': {
                'type': 'object',
                'properties': {'inner': {'$ref': '#/$defs/Inner'}, 'extra_a': {'type': 'string'}},
            },
        },
        'properties': {'outer': {'$ref': '#/$defs/Outer'}},
        'type': 'object',
        'title': 'SchemaA',
    }
    schema_b = {
        '$defs': {
            'Inner': {'type': 'object', 'properties': {'x': {'type': 'integer'}}},
            'Outer': {
                'type': 'object',
                'properties': {'inner': {'$ref': '#/$defs/Inner'}, 'extra_b': {'type': 'number'}},
            },
        },
        'properties': {'outer': {'$ref': '#/$defs/Outer'}},
        'type': 'object',
        'title': 'SchemaB',
    }

    rewritten_schemas, all_defs = merge_json_schema_defs([schema_a, schema_b])

    # SchemaB's Outer was renamed to SchemaB_Outer_1, and its internal $ref to Inner
    # must now point to SchemaB_Inner_1 (not the original Inner from SchemaA)
    assert all_defs == snapshot(
        {
            'Inner': {'type': 'object', 'properties': {'x': {'type': 'string'}}},
            'Outer': {
                'type': 'object',
                'properties': {'inner': {'$ref': '#/$defs/Inner'}, 'extra_a': {'type': 'string'}},
            },
            'SchemaB_Inner_1': {'type': 'object', 'properties': {'x': {'type': 'integer'}}},
            'SchemaB_Outer_1': {
                'type': 'object',
                'properties': {'inner': {'$ref': '#/$defs/SchemaB_Inner_1'}, 'extra_b': {'type': 'number'}},
            },
        }
    )
    assert rewritten_schemas == snapshot(
        [
            {
                'properties': {'outer': {'$ref': '#/$defs/Outer'}},
                'type': 'object',
                'title': 'SchemaA',
            },
            {
                'properties': {'outer': {'$ref': '#/$defs/SchemaB_Outer_1'}},
                'type': 'object',
                'title': 'SchemaB',
            },
        ]
    )


def test_merge_json_schema_defs_renamed_def_keeps_percent_from_title():
    """A renamed definition keeps a `%` from its `title` in its name, as written, and its `$ref` still resolves and inlines.

    Providers match a `$ref` to a name as written, so the name is not changed; a resolver looks the name up as written
    before it percent-decodes it.

    Unit test: `merge_json_schema_defs` writes the key and the `$ref` before any request is built.
    """

    def schema(title: str, item_type: str) -> dict[str, Any]:
        return {
            '$defs': {'Item': {'type': 'object', 'properties': {'v': {'type': item_type}}}},
            'properties': {'item': {'$ref': '#/$defs/Item'}},
            'type': 'object',
            'title': title,
        }

    rewritten_schemas, all_defs = merge_json_schema_defs(
        [schema('First', 'string'), schema('10%Cash', 'integer'), schema('Plain', 'number')]
    )

    assert sorted(all_defs) == snapshot(['10%Cash_Item_1', 'Item', 'Plain_Item_1'])
    assert [s['properties']['item']['$ref'] for s in rewritten_schemas] == snapshot(
        ['#/$defs/Item', '#/$defs/10%Cash_Item_1', '#/$defs/Plain_Item_1']
    )
    for rewritten in rewritten_schemas:
        ref = rewritten['properties']['item']['$ref']
        assert resolve_json_pointer({'$defs': all_defs}, ref) == all_defs[ref.removeprefix('#/$defs/')]

    inlined = InlineDefsJsonSchemaTransformer({'anyOf': rewritten_schemas, '$defs': all_defs}).walk()
    assert [member['properties']['item']['properties']['v']['type'] for member in inlined['anyOf']] == snapshot(
        ['string', 'integer', 'number']
    )


def test_merge_json_schema_defs_non_renamed_def_refs_renamed_def():
    """A non-renamed def that references a renamed def must also have its $refs updated."""
    schema_a = {
        '$defs': {
            'Inner': {'type': 'object', 'properties': {'x': {'type': 'string'}}},
        },
        'properties': {'inner': {'$ref': '#/$defs/Inner'}},
        'type': 'object',
        'title': 'SchemaA',
    }
    schema_b = {
        '$defs': {
            'Inner': {'type': 'object', 'properties': {'x': {'type': 'integer'}}},
            'Wrapper': {'type': 'object', 'properties': {'inner': {'$ref': '#/$defs/Inner'}}},
        },
        'properties': {'wrapper': {'$ref': '#/$defs/Wrapper'}},
        'type': 'object',
        'title': 'SchemaB',
    }

    rewritten_schemas, all_defs = merge_json_schema_defs([schema_a, schema_b])

    # Wrapper is new (no collision), but its $ref to Inner must be rewritten
    # to SchemaB_Inner_1 because SchemaB's Inner was renamed
    assert all_defs == snapshot(
        {
            'Inner': {'type': 'object', 'properties': {'x': {'type': 'string'}}},
            'SchemaB_Inner_1': {'type': 'object', 'properties': {'x': {'type': 'integer'}}},
            'Wrapper': {
                'type': 'object',
                'properties': {'inner': {'$ref': '#/$defs/SchemaB_Inner_1'}},
            },
        }
    )
    assert rewritten_schemas == snapshot(
        [
            {
                'properties': {'inner': {'$ref': '#/$defs/Inner'}},
                'type': 'object',
                'title': 'SchemaA',
            },
            {
                'properties': {'wrapper': {'$ref': '#/$defs/Wrapper'}},
                'type': 'object',
                'title': 'SchemaB',
            },
        ]
    )


def test_merge_json_schema_defs_additional_properties_allof_not():
    """$refs under additionalProperties, allOf, and not must be rewritten during merge."""
    schema_a = {
        '$defs': {
            'Value': {'type': 'object', 'properties': {'v': {'type': 'string'}}},
            'Base': {'type': 'object', 'properties': {'b': {'type': 'string'}}},
            'Excluded': {'type': 'object', 'properties': {'e': {'type': 'string'}}},
        },
        'properties': {
            'map': {'type': 'object', 'additionalProperties': {'$ref': '#/$defs/Value'}},
            'composed': {'allOf': [{'$ref': '#/$defs/Base'}, {'$ref': '#/$defs/Value'}]},
            'excluded': {'not': {'$ref': '#/$defs/Excluded'}},
        },
        'type': 'object',
        'title': 'SchemaA',
    }
    schema_b = {
        '$defs': {
            'Value': {'type': 'object', 'properties': {'v': {'type': 'integer'}}},
            'Base': {'type': 'object', 'properties': {'b': {'type': 'integer'}}},
            'Excluded': {'type': 'object', 'properties': {'e': {'type': 'integer'}}},
        },
        'properties': {
            'map': {'type': 'object', 'additionalProperties': {'$ref': '#/$defs/Value'}},
            'composed': {'allOf': [{'$ref': '#/$defs/Base'}, {'$ref': '#/$defs/Value'}]},
            'excluded': {'not': {'$ref': '#/$defs/Excluded'}},
        },
        'type': 'object',
        'title': 'SchemaB',
    }

    rewritten_schemas, _ = merge_json_schema_defs([schema_a, schema_b])

    # SchemaB's refs should all be rewritten to the renamed defs
    assert rewritten_schemas[1] == snapshot(
        {
            'properties': {
                'map': {'type': 'object', 'additionalProperties': {'$ref': '#/$defs/SchemaB_Value_1'}},
                'composed': {'allOf': [{'$ref': '#/$defs/SchemaB_Base_1'}, {'$ref': '#/$defs/SchemaB_Value_1'}]},
                'excluded': {'not': {'$ref': '#/$defs/SchemaB_Excluded_1'}},
            },
            'type': 'object',
            'title': 'SchemaB',
        }
    )


def test_merge_json_schema_defs_pattern_properties_property_names():
    """$refs under patternProperties and propertyNames must be rewritten during merge."""
    schema_a = {
        '$defs': {
            'Key': {'enum': ['a', 'b'], 'type': 'string'},
            'Value': {'type': 'object', 'properties': {'v': {'type': 'string'}}},
        },
        'properties': {
            'by_key': {'type': 'object', 'propertyNames': {'$ref': '#/$defs/Key'}},
            'by_pattern': {'type': 'object', 'patternProperties': {'^x_': {'$ref': '#/$defs/Value'}}},
        },
        'type': 'object',
        'title': 'SchemaA',
    }
    schema_b = {
        '$defs': {
            'Key': {'enum': ['c', 'd'], 'type': 'string'},
            'Value': {'type': 'object', 'properties': {'v': {'type': 'integer'}}},
        },
        'properties': {
            'by_key': {'type': 'object', 'propertyNames': {'$ref': '#/$defs/Key'}},
            'by_pattern': {'type': 'object', 'patternProperties': {'^x_': {'$ref': '#/$defs/Value'}, '^y_': True}},
        },
        'type': 'object',
        'title': 'SchemaB',
    }

    rewritten_schemas, _ = merge_json_schema_defs([schema_a, schema_b])

    # SchemaB's refs should all be rewritten to the renamed defs
    assert rewritten_schemas[1] == snapshot(
        {
            'properties': {
                'by_key': {'type': 'object', 'propertyNames': {'$ref': '#/$defs/SchemaB_Key_1'}},
                'by_pattern': {
                    'type': 'object',
                    'patternProperties': {'^x_': {'$ref': '#/$defs/SchemaB_Value_1'}, '^y_': True},
                },
            },
            'type': 'object',
            'title': 'SchemaB',
        }
    )


@pytest.mark.parametrize(
    'body, expected_body',
    [
        ({'contains': {'$ref': '#/$defs/Item'}}, {'contains': {'$ref': '#/$defs/SchemaB_Item_1'}}),
        ({'if': {'$ref': '#/$defs/Item'}}, {'if': {'$ref': '#/$defs/SchemaB_Item_1'}}),
        ({'then': {'$ref': '#/$defs/Item'}}, {'then': {'$ref': '#/$defs/SchemaB_Item_1'}}),
        ({'else': {'$ref': '#/$defs/Item'}}, {'else': {'$ref': '#/$defs/SchemaB_Item_1'}}),
        (
            {'dependentSchemas': {'trigger': {'$ref': '#/$defs/Item'}, 'allowed': True, 'denied': False}},
            {'dependentSchemas': {'trigger': {'$ref': '#/$defs/SchemaB_Item_1'}, 'allowed': True, 'denied': False}},
        ),
        (
            {'items': [{'$ref': '#/$defs/Item'}, True, False]},
            {'items': [{'$ref': '#/$defs/SchemaB_Item_1'}, True, False]},
        ),
    ],
    ids=['contains', 'if', 'then', 'else', 'dependentSchemas', 'tuple-items'],
)
def test_merge_json_schema_defs_nested_subschemas(body: dict[str, Any], expected_body: dict[str, Any]):
    """Pin ref rewriting directly, including shared defs that transitively depend on a renamed def."""
    schema_a = {
        **body,
        'title': 'SchemaA',
        'properties': {'payload': {'$ref': '#/$defs/Wrapper'}},
        '$defs': {'Item': {'type': 'integer'}, 'Wrapper': copy.deepcopy(body)},
    }
    schema_b: dict[str, Any] = copy.deepcopy(schema_a)
    schema_b['title'] = 'SchemaB'
    schema_b['$defs']['Item'] = {'type': 'string'}
    originals = copy.deepcopy([schema_a, schema_b])

    rewritten, defs = merge_json_schema_defs([schema_a, schema_b])

    assert rewritten[1] == {
        **expected_body,
        'title': 'SchemaB',
        'properties': {'payload': {'$ref': '#/$defs/SchemaB_Wrapper_1'}},
    }
    assert defs['SchemaB_Wrapper_1'] == expected_body
    assert [schema_a, schema_b] == originals


def test_merge_json_schema_defs_structurally_equal_with_different_ref_targets():
    """Defs that are structurally equal but whose $refs resolve to different types need separate copies."""
    schema_a = {
        '$defs': {
            'Inner': {'type': 'object', 'properties': {'x': {'type': 'string'}}},
            'Wrapper': {'type': 'object', 'properties': {'inner': {'$ref': '#/$defs/Inner'}}},
        },
        'properties': {'wrapper': {'$ref': '#/$defs/Wrapper'}},
        'type': 'object',
        'title': 'SchemaA',
    }
    schema_b = {
        '$defs': {
            'Inner': {'type': 'object', 'properties': {'x': {'type': 'integer'}}},
            'Wrapper': {'type': 'object', 'properties': {'inner': {'$ref': '#/$defs/Inner'}}},
        },
        'properties': {'wrapper': {'$ref': '#/$defs/Wrapper'}},
        'type': 'object',
        'title': 'SchemaB',
    }

    rewritten_schemas, all_defs = merge_json_schema_defs([schema_a, schema_b])

    # Both Wrappers are structurally identical ({$ref: Inner}), but their Inner
    # defs differ, so SchemaB needs its own Wrapper copy with updated refs.
    assert all_defs == snapshot(
        {
            'Inner': {'type': 'object', 'properties': {'x': {'type': 'string'}}},
            'Wrapper': {'type': 'object', 'properties': {'inner': {'$ref': '#/$defs/Inner'}}},
            'SchemaB_Inner_1': {'type': 'object', 'properties': {'x': {'type': 'integer'}}},
            'SchemaB_Wrapper_1': {
                'type': 'object',
                'properties': {'inner': {'$ref': '#/$defs/SchemaB_Inner_1'}},
            },
        }
    )
    assert rewritten_schemas == snapshot(
        [
            {
                'properties': {'wrapper': {'$ref': '#/$defs/Wrapper'}},
                'type': 'object',
                'title': 'SchemaA',
            },
            {
                'properties': {'wrapper': {'$ref': '#/$defs/SchemaB_Wrapper_1'}},
                'type': 'object',
                'title': 'SchemaB',
            },
        ]
    )


def _chain_schema(
    names: tuple[str, str, str, str],
    value_type: str,
    *,
    defs_layout: Literal['sorted', 'chain'],
    title: str,
) -> dict[str, Any]:
    d1, d2, d3, leaf = names
    chain_defs = {
        d1: {'type': 'object', 'properties': {'next': {'$ref': f'#/$defs/{d2}'}}},
        d2: {'type': 'object', 'properties': {'next': {'$ref': f'#/$defs/{d3}'}}},
        d3: {'type': 'object', 'properties': {'next': {'$ref': f'#/$defs/{leaf}'}}},
        leaf: {'type': 'object', 'properties': {'value': {'type': value_type}}},
    }
    if defs_layout == 'sorted':
        chain_defs = {name: chain_defs[name] for name in sorted(chain_defs)}

    return {
        '$defs': chain_defs,
        'title': title,
        'type': 'object',
        'properties': {'root': {'$ref': f'#/$defs/{d1}'}},
    }


def _assert_all_json_schema_refs_resolve(value: Any, defs: dict[str, dict[str, Any]]) -> None:
    if is_str_dict(value):
        if ref := value.get('$ref'):
            assert str(ref).removeprefix('#/$defs/') in defs
        for nested in value.values():
            _assert_all_json_schema_refs_resolve(nested, defs)
    elif isinstance(value, list):
        for nested in cast(list[Any], value):
            _assert_all_json_schema_refs_resolve(nested, defs)


def _resolve_branch_leaf_value_type(branch: dict[str, Any], defs: dict[str, dict[str, Any]]) -> str:
    """Follow `$ref`s from a merged branch down to its leaf model's `value` field."""
    node: dict[str, Any] = branch
    while True:
        props: dict[str, Any] = node.get('properties', {})
        next_props = [prop for prop in props.values() if '$ref' in prop]
        if not next_props:
            return str(node['properties']['value']['type'])
        node = defs[str(next_props[0]['$ref']).removeprefix('#/$defs/')]


@pytest.mark.parametrize('names', list(itertools.permutations(('A', 'B', 'C', 'D'))))
@pytest.mark.parametrize('defs_layout', ['sorted', 'chain'])
def test_merge_json_schema_defs_transitive_rename_all_orderings(
    names: tuple[str, str, str, str], defs_layout: Literal['sorted', 'chain']
) -> None:
    """Every 4-level chain ordering keeps branch types; too many cases to run through `Agent.output_json_schema()`."""
    schemas = [
        _chain_schema(names, 'string', defs_layout=defs_layout, title='StringRoot'),
        _chain_schema(names, 'integer', defs_layout=defs_layout, title='IntegerRoot'),
    ]
    original_schemas = copy.deepcopy(schemas)

    rewritten_schemas, all_defs = merge_json_schema_defs(schemas)

    assert _resolve_branch_leaf_value_type(rewritten_schemas[0], all_defs) == 'string'
    assert _resolve_branch_leaf_value_type(rewritten_schemas[1], all_defs) == 'integer'
    _assert_all_json_schema_refs_resolve(rewritten_schemas, all_defs)
    _assert_all_json_schema_refs_resolve(all_defs, all_defs)
    assert schemas == original_schemas


def test_merge_json_schema_defs_transitive_rename_snapshot():
    """Pins the names for one previously broken ordering; the Agent-level test covers the user-facing path."""
    names = ('A', 'C', 'B', 'D')
    schemas = [
        _chain_schema(names, 'string', defs_layout='sorted', title='StringRoot'),
        _chain_schema(names, 'integer', defs_layout='sorted', title='IntegerRoot'),
    ]

    rewritten_schemas, all_defs = merge_json_schema_defs(schemas)

    assert (all_defs, rewritten_schemas) == snapshot(
        (
            {
                'A': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/C'}}},
                'B': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/D'}}},
                'C': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/B'}}},
                'D': {'type': 'object', 'properties': {'value': {'type': 'string'}}},
                'IntegerRoot_D_1': {'type': 'object', 'properties': {'value': {'type': 'integer'}}},
                'IntegerRoot_B_1': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/IntegerRoot_D_1'}}},
                'IntegerRoot_C_1': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/IntegerRoot_B_1'}}},
                'IntegerRoot_A_1': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/IntegerRoot_C_1'}}},
            },
            [
                {'title': 'StringRoot', 'type': 'object', 'properties': {'root': {'$ref': '#/$defs/A'}}},
                {'title': 'IntegerRoot', 'type': 'object', 'properties': {'root': {'$ref': '#/$defs/IntegerRoot_A_1'}}},
            ],
        )
    )


def test_merge_json_schema_defs_shared_chain_not_renamed_for_unrelated_collision():
    """Shared defs that do not reach a renamed def are reused, not copied; a merge-level detail of the def names."""
    shared_defs = {
        'SharedRoot': {'type': 'object', 'properties': {'leaf': {'$ref': '#/$defs/SharedLeaf'}}},
        'SharedLeaf': {'type': 'object', 'properties': {'value': {'type': 'boolean'}}},
    }
    schemas = [
        {
            '$defs': {
                **shared_defs,
                'Collision': {'type': 'object', 'properties': {'value': {'type': 'string'}}},
            },
            'title': 'First',
            'properties': {'shared': {'$ref': '#/$defs/SharedRoot'}},
        },
        {
            '$defs': {
                **shared_defs,
                'Collision': {'type': 'object', 'properties': {'value': {'type': 'integer'}}},
            },
            'title': 'Second',
            'properties': {'shared': {'$ref': '#/$defs/SharedRoot'}},
        },
    ]

    rewritten_schemas, all_defs = merge_json_schema_defs(schemas)

    assert (all_defs, rewritten_schemas) == snapshot(
        (
            {
                'SharedRoot': {'type': 'object', 'properties': {'leaf': {'$ref': '#/$defs/SharedLeaf'}}},
                'SharedLeaf': {'type': 'object', 'properties': {'value': {'type': 'boolean'}}},
                'Collision': {'type': 'object', 'properties': {'value': {'type': 'string'}}},
                'Second_Collision_1': {'type': 'object', 'properties': {'value': {'type': 'integer'}}},
            },
            [
                {'title': 'First', 'properties': {'shared': {'$ref': '#/$defs/SharedRoot'}}},
                {'title': 'Second', 'properties': {'shared': {'$ref': '#/$defs/SharedRoot'}}},
            ],
        )
    )


def test_strip_markdown_fences():
    assert strip_markdown_fences('{"foo": "bar"}') == '{"foo": "bar"}'
    assert strip_markdown_fences('```json\n{"foo": "bar"}\n```') == '{"foo": "bar"}'
    assert strip_markdown_fences('```json\r\n{"foo": "bar"}\r\n```') == '{"foo": "bar"}'
    assert strip_markdown_fences('```json\n{\n  "foo": "bar"\n}') == '{\n  "foo": "bar"\n}'
    assert strip_markdown_fences('```json\n{"foo": "ba', allow_partial=True) == '{"foo": "ba'
    assert strip_markdown_fences('```json\r\n{"foo": "ba', allow_partial=True) == '{"foo": "ba'
    assert strip_markdown_fences('```json\n{"foo": "ba') == '```json\n{"foo": "ba'
    assert (
        strip_markdown_fences('```json\n{"a": 1\n```json\n{"b": 2', allow_partial=True)
        == '```json\n{"a": 1\n```json\n{"b": 2'
    )
    assert (
        strip_markdown_fences('{"foo": "```json\\n{"foo": "bar"}\\n```"}')
        == '{"foo": "```json\\n{"foo": "bar"}\\n```"}'
    )
    assert (
        strip_markdown_fences('Here is some beautiful JSON:\n\n```\n{"foo": "bar"}\n``` Nice right?')
        == '{"foo": "bar"}'
    )
    assert strip_markdown_fences('No JSON to be found') == 'No JSON to be found'
    # Content after closing fence with braces should not be captured (issue #4397)
    assert strip_markdown_fences('```json\n{"a": 1}\n```\nContext: {"b": 2}') == '{"a": 1}'
    assert (
        strip_markdown_fences('```json\n{"result": "pass"}\n```\nThis matches schema {"type": "object"}')
        == '{"result": "pass"}'
    )
    # Nested JSON objects should still be fully captured
    assert strip_markdown_fences('```json\n{"nested": {"key": "value"}}\n```') == '{"nested": {"key": "value"}}'
    assert strip_markdown_fences('```json\n{"a": {"b": {"c": 1}}}\n```') == '{"a": {"b": {"c": 1}}}'


@pytest.mark.parametrize(
    'opening',
    [
        '```json\n  ',
        '```json\n\t',
        '```json\n\n',
        '```json\r\n\r\n  ',
        '```c++\n',
        '```JSON-LD\n',
        '```application/json\n',
        '```json title="a"\n',
    ],
)
def test_strip_markdown_fences_indented_json_and_info_strings(opening: str):
    """Not a VCR test: a recording can't make a model pick each of these fence shapes."""
    assert strip_markdown_fences(opening + '{"a": 1}\n```') == '{"a": 1}'
    assert strip_markdown_fences(opening + '{"a": "b', allow_partial=True) == '{"a": "b'


def test_strip_markdown_fences_prefers_plain_opening():
    """An earlier block with a looser opening doesn't take over from a plain `json` block.

    Not a VCR test: a recording can't make a model answer with these two blocks.
    """
    for earlier in ('```c++\n{ return; }\n```', '```\n  {x}\n```'):
        assert strip_markdown_fences(earlier + '\n```json\n{"a": 1}\n```') == '{"a": 1}'
        assert strip_markdown_fences(earlier + '\n```json\n{"a": "b', allow_partial=True) == '{"a": "b'


def test_strip_markdown_fences_leaves_unfenced_json_with_backticks():
    """Not a VCR test: a recording can't make a model put leading whitespace and backticks in its JSON."""
    text = '\n{"items": [{"m": "```"},\n{"m": "b"}]}'
    assert strip_markdown_fences(text) == text
    assert strip_markdown_fences(text, allow_partial=True) == text


@pytest.mark.parametrize('opening', ['```json\n', '```json\n  ', '```JSON-LD\n'])
def test_strip_markdown_fences_partial_json_with_backticks(opening: str):
    """Not a VCR test: a recording can't make a model cut its stream right after backticks in a string."""
    partial = '{"a": "x",\n"items": [{"m": "```"},\n{"m": "b'
    assert strip_markdown_fences(opening + partial, allow_partial=True) == partial


def test_strip_markdown_fences_prefers_indented_json_block():
    """Not a VCR test: a recording can't make a model put an indented `json` block after another language's."""
    earlier = '```c++\n{"a": 0}\n```\n'
    for opening in (
        '```json\n  ',
        '```JSON\n\n',
        '```application/json\n',
        '```JSON-LD\n',
        '```jsonc\n',
        '```json title="a"\n',
        '```json \n',
    ):
        assert strip_markdown_fences(earlier + opening + '{"a": 1}\n```') == '{"a": 1}'
        assert strip_markdown_fences(earlier + opening + '{"a": "b', allow_partial=True) == '{"a": "b'


@pytest.mark.parametrize('opening', ['```c++\n', '```\n  '])
def test_strip_markdown_fences_ignores_json_fence_inside_string(opening: str):
    """Not a VCR test: a recording can't make a model end a line of a JSON string with a `json` fence."""
    obj = '{"items": [{"m": "```json"},\n{"m": "b"}]}'
    assert strip_markdown_fences(f'{opening}{obj}\n```') == obj


class _StepCountingPattern:
    """Stands in for a compiled pattern, adding the steps each `search` or `match` takes to `calls`."""

    def __init__(self, pattern: re.Pattern[str], calls: list[int]) -> None:
        self._pattern = pattern
        self._counter = StepCounter(pattern.pattern, pattern.flags)
        self._calls = calls

    def search(self, text: str, pos: int = 0) -> re.Match[str] | None:
        return self._count(self._counter.search(text, 1_000_000, pos), self._pattern.search(text, pos))

    def match(self, text: str, pos: int = 0) -> re.Match[str] | None:
        return self._count(self._counter.match(text, 1_000_000, pos), self._pattern.match(text, pos))

    def finditer(self, text: str) -> Iterator[re.Match[str]]:
        match = self.search(text)
        while match:
            yield match
            match = self.search(text, match.end())

    def _count(self, scan: Scan, match: re.Match[str] | None) -> re.Match[str] | None:
        assert scan.spans == ([match.span()] if match else [])
        self._calls.append(scan.steps)
        return match


@pytest.mark.parametrize('fragment', ['```\n{', '```c++\n  {', '`', '```a', '```\n\n'])
@pytest.mark.parametrize('allow_partial', [False, True])
def test_strip_markdown_fences_is_linear_in_unclosed_fences(
    monkeypatch: pytest.MonkeyPatch, allow_partial: bool, fragment: str
):
    """Each doubling of the repeated fragment adds fewer than three times the regex steps the previous doubling added.

    The steps are counted rather than timed, so the result is the same on any runner.
    """
    calls: list[int] = []
    for name in (
        '_MARKDOWN_PLAIN_FENCE_OPENING_PATTERN',
        '_MARKDOWN_FENCE_OPENING_PATTERN',
        '_MARKDOWN_FENCES_PATTERN',
    ):
        pattern: re.Pattern[str] = getattr(utils_module, name)
        assert isinstance(pattern, re.Pattern)
        monkeypatch.setattr(utils_module, name, _StepCountingPattern(pattern, calls))

    steps: list[int] = []
    for n in (32, 64, 128):
        text = 'x' + fragment * n
        # A repeated looser opening doesn't count as a second one, so it reads as a single stream in progress.
        expected = text[text.index('{') :] if allow_partial and fragment == '```c++\n  {' else text
        assert strip_markdown_fences(text, allow_partial=allow_partial) == expected
        steps.append(sum(calls))
        calls.clear()

    assert steps[2] - steps[1] < 3 * (steps[1] - steps[0])


class _AmbiguousBool:
    """Mimics the result of a numpy array comparison: its truth value is ambiguous."""

    def __bool__(self) -> bool:
        raise ValueError('The truth value of an array with more than one element is ambiguous.')


class _ArrayLike:
    """Mimics a numpy array: `!=` returns a value whose `bool()` raises, instead of a plain bool."""

    def __ne__(self, other: object) -> Any:
        return _AmbiguousBool()

    def __repr__(self) -> str:
        return 'ArrayLike()'


@dataclass(repr=False)
class _HasRequiredField:
    content: Any

    __repr__ = dataclasses_no_defaults_repr


@dataclass(repr=False)
class _HasDefaultField:
    content: Any = None

    __repr__ = dataclasses_no_defaults_repr


class _CountingIntListFactory:
    """A `default_factory` that records how many times it is called, to prove `repr()` never calls it."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> list[int]:
        self.calls += 1
        return []


_items_factory = _CountingIntListFactory()


@dataclass(repr=False)
class _HasMixedFields:
    required: int
    flag: bool = False
    items: list[int] = field(default_factory=_items_factory)

    __repr__ = dataclasses_no_defaults_repr


def test_dataclasses_no_defaults_repr_non_bool_ne():
    """repr() must not raise when a field holds a value whose `!=` returns a non-bool (e.g. a numpy array).

    Regression test for #6415: `repr()` of message parts crashed with `ValueError` when a field
    such as `ToolReturnPart.content` held a numpy array. Covers both branches of the helper: a
    required field (no default) and a field with an explicit default that holds such a value.

    This is a plain unit test rather than a public-API/VCR test because it exercises the pure
    `dataclasses_no_defaults_repr` helper in memory and makes no model or network requests.
    """
    # Required field: value is always shown, and the ambiguous `!=` result must not be evaluated.
    assert repr(_HasRequiredField(content=_ArrayLike())) == '_HasRequiredField(content=ArrayLike())'
    # Explicit-default field holding the same value: the guarded comparison falls back to showing it.
    assert repr(_HasDefaultField(content=_ArrayLike())) == '_HasDefaultField(content=ArrayLike())'


def test_dataclasses_no_defaults_repr_omits_defaults():
    """Fields equal to an explicit default are omitted; differing and factory-backed fields are shown.

    Also asserts `repr()` never calls the `default_factory`: some factories are impure (e.g. `uuid7()`,
    `now_utc()`), so materializing them during `repr()` would consume randomness/time or mutate state.

    This is a plain unit test rather than a public-API/VCR test because it exercises the pure
    `dataclasses_no_defaults_repr` helper in memory and makes no model or network requests.
    """
    # `flag` equals its default and is omitted; `items` has only a `default_factory` so it is always shown.
    instance = _HasMixedFields(required=1)
    _items_factory.calls = 0  # reset the count incurred while constructing the instance above
    assert repr(instance) == '_HasMixedFields(required=1, items=[])'
    assert _items_factory.calls == 0  # repr must not invoke the default_factory

    # `flag` differs from its default and is shown.
    instance = _HasMixedFields(required=1, flag=True)
    _items_factory.calls = 0
    assert repr(instance) == '_HasMixedFields(required=1, flag=True, items=[])'
    assert _items_factory.calls == 0


def test_format_inlined_text_file() -> None:
    result = format_inlined_text_file('hello\nworld', media_type='text/plain', identifier='abc123')
    assert result == (
        '-----BEGIN FILE id="abc123" type="text/plain"-----\nhello\nworld\n-----END FILE id="abc123"-----'
    )
    assert 'text/plain' in result
    assert 'abc123' in result


def test_has_yaml_structured_suffix() -> None:
    """`+yaml` types match with or without parameters (RFC 2045); bare YAML and other suffixes don't.

    This is a plain unit test rather than a public-API/VCR test because it exercises the pure media-type
    predicate directly.
    """
    assert has_yaml_structured_suffix('application/openapi+yaml') is True
    assert has_yaml_structured_suffix('application/openapi+yaml; charset=utf-8') is True
    assert has_yaml_structured_suffix('application/yaml') is False
    assert has_yaml_structured_suffix('application/ld+json') is False


def test_replace_no_init() -> None:
    """`replace_no_init` swaps declared fields on a copy without touching `__init__`.

    Unit test rather than public-API driven because the misuse branch (an unknown field
    name) is unreachable through the capability call sites that use the helper.
    """

    @dataclass
    class Config:
        name: str
        tags: list[str] = field(default_factory=list[str])

    original = Config(name='a', tags=['x'])
    replaced = replace_no_init(original, name='b')

    assert replaced is not original
    assert (replaced.name, original.name) == ('b', 'a')
    assert replaced.tags is original.tags, 'unchanged fields are carried over by reference, matching `replace`'

    with pytest.raises(TypeError, match=r'Invalid field name\(s\) for Config: nom, tag'):
        replace_no_init(original, nom='b', tag=['y'])

    @dataclass(frozen=True)
    class FrozenConfig:
        name: str

    frozen = FrozenConfig(name='a')
    replaced_frozen = replace_no_init(frozen, name='b')
    assert (replaced_frozen.name, frozen.name) == ('b', 'a'), 'frozen instances are supported, like `replace`'

    class SelfCopyingConfig(Config):
        def __copy__(self) -> SelfCopyingConfig:
            return self

    self_copying = SelfCopyingConfig(name='a')
    with pytest.raises(TypeError, match='its `__copy__` does not return a new instance'):
        replace_no_init(self_copying, name='b')
    assert self_copying.name == 'a', 'the original must not be mutated in place'


async def test_scoped_task_result_raises_task_error_without_awaiter_cancellation_as_context() -> None:
    # Directly on `ScopedTask`: its callers in the run set the run error's `__context__` themselves. `result()` reads
    # the task's outcome outside the `except` block that caught the awaiter's cancellation, so the task's error doesn't
    # get that cancellation as its context.
    started = asyncio.Event()

    async def body() -> int:
        started.set()
        with contextlib.suppress(asyncio.CancelledError):
            await anyio.sleep_forever()
        raise ValueError('boom')

    awaiter = asyncio.create_task(ScopedTask(body()).result())
    async with asyncio.timeout(READINESS_WAIT_TIMEOUT):
        await started.wait()
        awaiter.cancel('stop')
        await asyncio.wait((awaiter,))
    with pytest.raises(ValueError, match='boom') as exc_info:
        awaiter.result()
    assert exc_info.value.__context__ is None


def _run_sync() -> None:
    Agent(TestModel()).run_sync('hello')


def _run_stream_sync() -> None:
    with Agent(TestModel()).run_stream_sync('hello') as result:
        result.get_output()


@pytest.mark.skipif(sys.version_info >= (3, 14), reason='Python 3.14 raises instead of warning, which is handled')
@pytest.mark.parametrize(
    'entry_point',
    [
        pytest.param(_run_sync, id='run_sync'),
        pytest.param(_run_stream_sync, id='run_stream_sync'),
    ],
)
def test_sync_entry_point_does_not_warn_about_a_missing_event_loop(
    fresh_event_loop_policy: None, entry_point: Callable[[], None]
):
    """On Python 3.12 and 3.13, a sync run in a script used to warn `There is no current event loop` (#1196).

    The warning fires when the policy has never had a loop set, as in a fresh interpreter's main thread, which the
    `fresh_event_loop_policy` fixture recreates.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        entry_point()


@pytest.mark.parametrize(
    ('text', 'exceeds'),
    [
        ('{"a": [1, {"b": 2}]}', False),
        ('{"a": [[[1]]]}', True),
        ('{"a": "[[[[ \\" {{{{"}', False),
        ('[{}, {}, {}]', False),
    ],
)
def test_json_nesting_exceeds(text: str, exceeds: bool):
    """Brackets inside strings, escaped quotes included, don't count."""
    assert json_nesting_exceeds(text, 3) is exceeds


@pytest.mark.parametrize(
    ('text', 'tokens'),
    [('hello', 1), ('hello,', 2), (':hello', 2), ('"hello"', 3), ('Hello world.', 3)],
)
def test_estimate_string_tokens_counts_boundary_punctuation(text: str, tokens: int):
    """Punctuation at either end counts as one more token: users snapshot these test-model usage estimates.

    Not a VCR test: the estimate is computed locally, with no provider request.
    """
    assert estimate_string_tokens(text) == tokens
