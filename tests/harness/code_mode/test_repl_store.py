"""Tests for `CodeMode(repl_store=...)`, which keeps the `run_code` REPL across agent runs."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import anyio
import pytest

from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.in_flight import InFlightRegistry
from pydantic_ai.messages import (
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.code_mode import CodeMode, CodeModeReplStore, CodeModeToolset, FileReplStore
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.code_mode.repl_store import MemoryReplStore

from .._recording_durability import RecordingDurability


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def _reply(messages: list[ModelMessage], scripts: Mapping[str, Mapping[str, object]]) -> ModelResponse:
    """Answer a scripted prompt with its `run_code` arguments, then report what `run_code` returned."""
    request = messages[-1]
    assert isinstance(request, ModelRequest)
    part = request.parts[-1]
    if isinstance(part, UserPromptPart):
        assert isinstance(part.content, str)
        args = scripts.get(part.content)
        if args is None:
            return ModelResponse(parts=[TextPart('no code')])
        return ModelResponse(parts=[ToolCallPart('run_code', dict(args))])
    assert isinstance(part, ToolReturnPart)
    if part.outcome == 'retried':
        return ModelResponse(parts=[TextPart(f'retry: {part.content}')])
    return ModelResponse(parts=[TextPart(str(part.content))])


def scripted(scripts: Mapping[str, Mapping[str, object]]) -> FunctionModel:
    """A model that runs `scripts[prompt]` and replies with the result, streaming its arguments in small chunks."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _reply(messages, scripts)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        [part] = _reply(messages, scripts).parts
        if isinstance(part, TextPart):
            yield part.content
            return
        assert isinstance(part, ToolCallPart)
        yield {0: DeltaToolCall(name='run_code')}
        args = json.dumps(part.args)
        for offset in range(0, len(args), 8):
            yield {0: DeltaToolCall(json_args=args[offset : offset + 8])}
            await asyncio.sleep(0)

    return FunctionModel(respond, stream_function=stream)


SCRIPTS: Mapping[str, Mapping[str, object]] = {
    'set': {'code': 'x = await add(a=40, b=1)'},
    'get': {'code': 'x + 1'},
}


def truncated(state: bytes) -> bytes:
    return state[:-10]


def foreign(state: bytes) -> bytes:
    return b'not a monty dump'


def with_record(record: bytes | None) -> Callable[[bytes], bytes]:
    """Replace a saved state's file record line with `record`, or cut the state off before it when `None`."""

    def damage(state: bytes) -> bytes:
        header, limits, _record, dump = state.split(b'\n', 3)
        prefix = header + b'\n' + limits + b'\n'
        return prefix + b'[]' if record is None else prefix + record + b'\n' + dump

    return damage


def agent_with(
    store: CodeModeReplStore[None], scripts: Mapping[str, Mapping[str, object]] = SCRIPTS, *, eager: bool = False
) -> Agent[None, str]:
    agent = Agent(scripted(scripts), deps_type=type(None), capabilities=[CodeMode[None](repl_store=store, eager=eager)])
    agent.tool_plain(add)
    return agent


def snippet_agent(store: CodeModeReplStore[None], snippets: Sequence[Mapping[str, object]]) -> Agent[None, str]:
    """An agent whose run makes each of `snippets` its own `run_code` call in turn, then answers `done`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        done = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        if done == len(snippets):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('run_code', dict(snippets[done]))])

    agent = Agent(FunctionModel(respond), deps_type=type(None), capabilities=[CodeMode[None](repl_store=store)])
    agent.tool_plain(add)
    return agent


def picture() -> ImageUrl:
    """Return a picture."""
    return ImageUrl('https://example.com/picture.png', media_type='image/png')


def kept_file_agent(store: CodeModeReplStore[None]) -> tuple[Agent[None, str], list[object]]:
    """An agent whose `keep` run keeps a tool's file in the REPL and whose `return` run returns it.

    Also returns the `run_code` results the model was sent.
    """
    seen: list[object] = []
    scripts = {'keep': {'code': 'p = await picture()'}, 'return': {'code': 'p'}}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        part = messages[-1].parts[-1]
        if isinstance(part, ToolReturnPart):
            seen.append(part.content)
        return _reply(messages, scripts)

    agent = Agent(FunctionModel(respond), deps_type=type(None), capabilities=[CodeMode[None](repl_store=store)])
    agent.tool_plain(picture)
    return agent, seen


class TestCodeModeReplStore:
    @pytest.mark.parametrize('eager', [False, True])
    async def test_state_carries_over_to_the_next_run(self, eager: bool) -> None:
        store = MemoryReplStore()
        agent = agent_with(store, eager=eager)

        await agent.run('set', conversation_id='c1')
        # The restored names would fail the type check a fresh REPL's first snippet gets.
        assert (await agent.run('get', conversation_id='c1')).output == '42'

        fresh = (await agent.run('get', conversation_id='c2')).output
        assert fresh.startswith('retry: Type error') and '`x` used when not defined' in fresh
        assert store.loads == ['c1', 'c1', 'c2']

    async def test_a_file_kept_in_the_repl_is_returned_as_a_file_in_the_next_run(self) -> None:
        store = MemoryReplStore()
        agent, seen = kept_file_agent(store)

        await agent.run('keep', conversation_id='c1')
        await agent.run('return', conversation_id='c1')

        assert seen[-1] == ImageUrl('https://example.com/picture.png', media_type='image/png')

    async def test_a_state_saved_without_a_file_record_returns_its_files_as_data(self) -> None:
        store = MemoryReplStore()
        agent, seen = kept_file_agent(store)
        await agent.run('keep', conversation_id='c1')
        # A state saved before the file record was kept: the v1 header, and no record line.
        header, limits, _record, dump = store.states['c1'].split(b'\n', 3)
        assert header + b'\n' == b'pydantic-ai-harness code-mode REPL v2\n'
        store.states['c1'] = b'pydantic-ai-harness code-mode REPL v1\n' + limits + b'\n' + dump

        await agent.run('return', conversation_id='c1')

        assert isinstance(seen[-1], dict) and seen[-1]['kind'] == 'image-url'

    async def test_streamed_statements_run_in_the_restored_repl(self) -> None:
        store = MemoryReplStore()
        scripts = {**SCRIPTS, 'stream': {'code': 'y = x + 1\nz = await add(a=y, b=0)\nz'}}
        agent = agent_with(store, scripts, eager=True)

        await agent.run('set', conversation_id='c1')
        assert (await agent.run('stream', conversation_id='c1')).output == '42'

    async def test_run_without_run_code_leaves_the_saved_state(self) -> None:
        store = MemoryReplStore()
        agent = agent_with(store)

        await agent.run('set', conversation_id='c1')
        saved = dict(store.states)
        assert (await agent.run('chat', conversation_id='c1')).output == 'no code'

        assert store.states == saved
        assert store.saves == [('c1', True)]
        assert (await agent.run('get', conversation_id='c1')).output == '42'

    async def test_restart_replaces_the_saved_state(self) -> None:
        store = MemoryReplStore()
        scripts = {**SCRIPTS, 'restart': {'code': 'y = 1', 'restart': True}}
        agent = agent_with(store, scripts)

        await agent.run('set', conversation_id='c1')
        await agent.run('restart', conversation_id='c1')

        assert store.loads == ['c1']
        missing = (await agent.run('get', conversation_id='c1')).output
        assert missing.startswith('retry: Runtime error') and "name 'x' is not defined" in missing

    async def test_restart_without_new_state_forgets_the_saved_state(self) -> None:
        store = MemoryReplStore()
        scripts = {**SCRIPTS, 'restart': {'code': 'await add(a="bad", b=1)', 'restart': True}}
        agent = agent_with(store, scripts)

        await agent.run('set', conversation_id='c1')
        assert (await agent.run('restart', conversation_id='c1')).output.startswith('retry: Type error')

        assert store.states == {}
        assert store.saves == [('c1', True), ('c1', False)]

    @pytest.mark.parametrize(
        ('damage', 'warning'),
        [
            pytest.param(truncated, 'could not restore the saved REPL state', id='truncated'),
            pytest.param(foreign, 'saved in another format', id='foreign'),
            pytest.param(with_record(b'['), 'saved in another format', id='record_not_json'),
            pytest.param(with_record(b'{}'), 'saved in another format', id='record_not_a_list'),
            pytest.param(with_record(b'[1]'), 'saved in another format', id='record_not_digests'),
            pytest.param(with_record(None), 'saved in another format', id='record_without_dump'),
        ],
    )
    async def test_unloadable_state_starts_a_fresh_repl(
        self, damage: Callable[[bytes], bytes], warning: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        store = MemoryReplStore()
        scripts = {**SCRIPTS, 'bad': {'code': 'await add(a="bad", b=1)'}, 'fresh': {'code': 'x = 1\nx'}}
        agent = agent_with(store, scripts)
        await agent.run('set', conversation_id='c1')
        store.states['c1'] = damage(store.states['c1'])

        with caplog.at_level(logging.WARNING):
            # The fresh REPL's first snippet is type-checked, as in a run without saved state.
            assert (await agent.run('bad', conversation_id='c1')).output.startswith('retry: Type error')
            assert (await agent.run('fresh', conversation_id='c1')).output == '1'

        assert warning in caplog.text
        assert (await agent.run('get', conversation_id='c1')).output == '2'

    async def test_state_saved_under_other_limits_starts_fresh(self, caplog: pytest.LogCaptureFixture) -> None:
        """A restored REPL would keep the limits it was saved under, so changed limits start a fresh one."""
        store = MemoryReplStore()
        await agent_with(store).run('set', conversation_id='c1')
        stricter = Agent(
            scripted(SCRIPTS),
            deps_type=type(None),
            capabilities=[CodeMode[None](repl_store=store, resource_limits={'max_suspensions': 10})],
        )
        stricter.tool_plain(add)

        with caplog.at_level(logging.WARNING):
            output = (await stricter.run('get', conversation_id='c1')).output

        assert output.startswith('retry: Type error') and '`x` used when not defined' in output
        assert 'under other resource limits' in caplog.text

    async def test_cancelled_run_still_saves(self) -> None:
        store = MemoryReplStore()
        returned = anyio.Event()

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if isinstance(messages[-1].parts[-1], ToolReturnPart):
                returned.set()
                await anyio.sleep_forever()
            return _reply(messages, SCRIPTS)

        agent = Agent(FunctionModel(respond), deps_type=type(None), capabilities=[CodeMode[None](repl_store=store)])
        agent.tool_plain(add)

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(lambda: agent.run('set', conversation_id='c1'))
            await returned.wait()
            tasks.cancel_scope.cancel()

        assert store.saves == [('c1', True)]

    async def test_durable_execution_does_not_use_the_store(self) -> None:
        store = MemoryReplStore()
        agent = Agent(
            scripted(SCRIPTS),
            name='durable',
            deps_type=type(None),
            capabilities=[CodeMode[None](repl_store=store), RecordingDurability()],
        )
        agent.tool_plain(add)

        await agent.run('set', conversation_id='c1')

        assert (store.loads, store.saves) == ([], [])

    @pytest.mark.parametrize(
        ('load_error', 'save_error', 'warning'),
        [
            pytest.param(OSError('disk unavailable'), None, 'could not load the saved REPL state', id='load'),
            pytest.param(None, OSError('disk full'), 'could not save the REPL state', id='save'),
        ],
    )
    async def test_store_errors_do_not_fail_the_run(
        self,
        load_error: OSError | None,
        save_error: OSError | None,
        warning: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        store = MemoryReplStore(load_error=load_error, save_error=save_error)
        agent = agent_with(store, {'fresh': {'code': 'x = 1\nx'}})

        with caplog.at_level(logging.WARNING):
            assert (await agent.run('fresh', conversation_id='c1')).output == '1'

        assert warning in caplog.text and str(load_error or save_error) in caplog.text

    async def test_failed_load_does_not_overwrite_the_stored_state(self) -> None:
        """A store that cannot be read for one run still holds the state for the next, and is read once per run."""
        store = MemoryReplStore()
        agent = agent_with(store)
        await agent.run('set', conversation_id='c1')
        stored = dict(store.states)

        store.load_error = OSError('disk unavailable')
        failing = snippet_agent(store, [{'code': 'y = 1'}, {'code': 'y + 1'}])
        assert (await failing.run('two snippets', conversation_id='c1')).output == 'done'
        store.load_error = None

        assert store.states == stored
        assert store.saves == [('c1', True)]
        assert (await agent.run('get', conversation_id='c1')).output == '42'
        assert store.loads == ['c1', 'c1', 'c1']

    @pytest.mark.parametrize(
        ('restart_code', 'saves', 'output'),
        [
            pytest.param('z = 2', [('c1', True), ('c1', True)], "name 'x' is not defined", id='replaced'),
            pytest.param(
                'await add(a="bad", b=1)', [('c1', True), ('c1', False)], '`x` used when not defined', id='forgotten'
            ),
        ],
    )
    async def test_restart_after_failed_load_discards_the_stored_state(
        self, restart_code: str, saves: list[tuple[str, bool]], output: str
    ) -> None:
        """`restart: true` discards the stored state on purpose, so a failed `load` before it does not stop that."""
        store = MemoryReplStore()
        agent = agent_with(store)
        await agent.run('set', conversation_id='c1')

        store.load_error = OSError('disk unavailable')
        restarting = snippet_agent(store, [{'code': 'y = 1'}, {'code': restart_code, 'restart': True}])
        assert (await restarting.run('restart', conversation_id='c1')).output == 'done'
        store.load_error = None

        assert store.saves == saves
        assert output in (await agent.run('get', conversation_id='c1')).output

    async def test_a_save_past_the_timeout_is_abandoned(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A save still running when the timeout passes is abandoned, so a store that stops responding keeps nothing.

        The store hangs because the dump alone may finish before the cancellation reaches it.
        """
        monkeypatch.setattr('pydantic_ai_harness.code_mode._repl_store.SAVE_TIMEOUT_SECONDS', 0)
        store = MemoryReplStore(save_hangs=True)
        agent = agent_with(store)

        with caplog.at_level(logging.WARNING):
            await agent.run('set', conversation_id='c1')

        assert (store.saves, store.states) == ([], {})
        assert 'stopped saving the REPL state' in caplog.text

    async def test_a_repl_still_feeding_at_exit_is_not_saved(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A nested tool that ignores cancellation keeps its eager statement running past teardown."""
        monkeypatch.setattr('pydantic_ai_harness.code_mode._eager.CANCEL_TIMEOUT_SECONDS', 0)
        started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def stubborn() -> str:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release.wait()
            finished.set()
            return 'late'

        class ReleasingToolset(FunctionToolset[None]):
            """Lets the stubborn tool go on exit, which teardown reaches only after giving up on its pump."""

            async def __aexit__(self, *args: Any) -> bool | None:
                release.set()
                return await super().__aexit__(*args)

        store = MemoryReplStore()
        capability = CodeMode[None](eager=True, repl_store=store)
        root = capability.get_wrapper_toolset(ReleasingToolset(tools=[Tool(stubborn)]))
        assert isinstance(root, CodeModeToolset)
        ctx = RunContext[None](
            deps=None, model=TestModel(), usage=RunUsage(), conversation_id='c1', _in_flight=InFlightRegistry([])
        )
        async with root:
            ctx.tool_manager = await ToolManager(toolset=root).for_run_step(ctx)
            code = 'x = await stubborn()\nx\n'
            start = PartStartEvent(index=0, part=ToolCallPart('run_code', {'code': code}, tool_call_id='c1'))

            async def events() -> AsyncIterator[PartStartEvent]:
                yield start

            async for _ in capability.wrap_run_event_stream(ctx, stream=events()):
                pass
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            # A run closes its registry before its toolsets exit, which cancels the pump. Releasing the tool only once
            # teardown gave up on it needs a hand-built run, so close the registry the way the run does.
            await ctx.in_flight._aclose(raise_callback_errors=False)  # pyright: ignore[reportPrivateUsage]

        await asyncio.wait_for(finished.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert store.loads == ['c1']
        assert store.saves == []

    async def test_a_pump_abandoned_but_finished_before_exit_is_saved(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A pump given up on after a late restart doesn't block the save once its tool has finished."""
        monkeypatch.setattr('pydantic_ai_harness.code_mode._eager.CANCEL_TIMEOUT_SECONDS', 0)
        started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
        calls: list[str] = []

        async def stubborn() -> str:
            calls.append('stubborn')
            if len(calls) > 1:
                return 'again'
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # Swallow the cancellation and keep working until the test releases the tool.
                await release.wait()
            finished.set()
            return 'late'

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
                yield 'done'
                return
            args = json.dumps({'code': 'await stubborn()\nx = 1\nx', 'restart': True})
            code_end = args.index(', "restart"')
            yield {0: DeltaToolCall(name='run_code', json_args=args[:code_end])}
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            # The late restart discards the running pump, which ignores the cancellation and is abandoned.
            yield {0: DeltaToolCall(json_args=args[code_end:])}

        class ReleaseOnDispatch(AbstractCapability[None]):
            """Lets the stubborn tool go once the streamed call is dispatched, after its pump was abandoned."""

            async def before_tool_execute(
                self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                if tool_def.name == 'run_code':
                    release.set()
                return args

        store = MemoryReplStore()
        agent = Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            capabilities=[CodeMode[None](eager=True, repl_store=store), ReleaseOnDispatch()],
        )
        agent.tool_plain(stubborn)

        assert (await agent.run('go', conversation_id='c1')).output == 'done'
        assert finished.is_set()
        assert calls == ['stubborn', 'stubborn']
        assert store.saves == [('c1', True)]


FILE_SCRIPTS: Mapping[str, Mapping[str, object]] = {
    **SCRIPTS,
    'bump': {'code': 'x = x + 100'},
    'forget': {'code': 'await add(a="bad", b=1)', 'restart': True},
}


def context(conversation_id: str | None) -> RunContext[None]:
    return RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), conversation_id=conversation_id)


class TestFileReplStore:
    async def test_state_carries_over_to_the_next_run_and_process(self, tmp_path: Path) -> None:
        agent = agent_with(FileReplStore(str(tmp_path)), FILE_SCRIPTS)

        await agent.run('set', conversation_id='c1')
        assert (await agent.run('get', conversation_id='c1')).output == '42'
        fresh = (await agent.run('get', conversation_id='c2')).output
        assert fresh.startswith('retry: Type error') and '`x` used when not defined' in fresh

        saved = tmp_path / 'c1.bin'
        assert saved.read_bytes().startswith(b'pydantic-ai-harness code-mode REPL v2\n')
        assert saved.stat().st_mode & 0o777 == 0o600
        # A new store on the same directory, as after a restart, restores the state.
        restarted = agent_with(FileReplStore(tmp_path), FILE_SCRIPTS)
        assert (await restarted.run('get', conversation_id='c1')).output == '42'

    async def test_restart_without_new_state_removes_the_file(self, tmp_path: Path) -> None:
        agent = agent_with(FileReplStore(tmp_path), FILE_SCRIPTS)
        await agent.run('set', conversation_id='c1')

        assert (await agent.run('forget', conversation_id='c1')).output.startswith('retry: Type error')

        assert list(tmp_path.iterdir()) == []

    async def test_oversized_state_is_not_saved(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """An oversized state also removes the conversation's previous one, which no longer matches its REPL."""
        await agent_with(FileReplStore(tmp_path), FILE_SCRIPTS).run('set', conversation_id='c1')
        capped = agent_with(FileReplStore(tmp_path, max_bytes=10), FILE_SCRIPTS)

        with caplog.at_level(logging.WARNING):
            await capped.run('bump', conversation_id='c1')

        assert 'over the 10 byte limit' in caplog.text
        assert list(tmp_path.iterdir()) == []

    async def test_copy_and_delete(self, tmp_path: Path) -> None:
        store = FileReplStore(tmp_path)
        agent = agent_with(store, FILE_SCRIPTS)
        await agent.run('set', conversation_id='c1')

        await store.copy(source='c1', target='c2')
        await agent.run('bump', conversation_id='c2')
        assert (await agent.run('get', conversation_id='c1')).output == '42'
        assert (await agent.run('get', conversation_id='c2')).output == '142'

        await store.delete('c1')
        assert not (tmp_path / 'c1.bin').exists()
        # Copying from a conversation without a REPL clears what the target had.
        await store.copy(source='c1', target='c2')
        assert list(tmp_path.iterdir()) == []

    async def test_ids_that_cannot_name_a_file_are_not_kept(self, tmp_path: Path) -> None:
        store = FileReplStore(tmp_path / 'states')
        for conversation_id in ('../escape', 'C1', None):
            await store.save(context(conversation_id), b'state')
            assert await store.load(context(conversation_id)) is None
        await store.copy(source='c1', target='../escape')
        await store.copy(source='../escape', target='c1')
        await store.delete('../escape')

        assert list(tmp_path.iterdir()) == []

    async def test_file_errors_other_than_load_are_logged_not_raised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        (tmp_path / 'file').write_text('not a directory')
        blocked = FileReplStore(tmp_path / 'file')
        unreadable = FileReplStore(tmp_path / 'dir')
        (tmp_path / 'dir' / 'c1.bin').mkdir(parents=True)
        store = FileReplStore(tmp_path / 'states')
        await store.save(context('c1'), b'state')

        def no_links(source: Path, target: Path, *, follow_symlinks: bool = True) -> None:
            raise OSError('hard links are not supported')

        monkeypatch.setattr(os, 'link', no_links)
        with caplog.at_level(logging.WARNING):
            await blocked.save(context('c1'), b'state')
            await unreadable.delete('c1')
            await store.copy(source='c1', target='c2')
        # `load` raises instead, so `CodeMode` doesn't save over a state it could not read.
        with pytest.raises(IsADirectoryError):
            await unreadable.load(context('c1'))

        assert 'Could not save the REPL state' in caplog.text
        assert 'Could not delete the REPL state' in caplog.text
        assert 'hard links are not supported' in caplog.text
        assert not (tmp_path / 'states' / 'c2.bin').exists()

    async def test_a_failed_write_keeps_the_saved_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Writes replace the file atomically, so an interrupted one leaves the previous state and no partial file."""
        store = FileReplStore(tmp_path)
        await store.save(context('c1'), b'saved')

        def interrupted(source: str, target: Path) -> None:
            raise OSError('interrupted')

        monkeypatch.setattr(os, 'replace', interrupted)
        with caplog.at_level(logging.WARNING):
            await store.save(context('c1'), b'newer')

        assert 'Could not save the REPL state' in caplog.text
        assert [path.name for path in tmp_path.iterdir()] == ['c1.bin']
        assert await store.load(context('c1')) == b'saved'

    async def test_a_write_in_flight_does_not_outlive_a_delete(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A save `CodeMode` abandoned to its thread may land after the delete; the delete still wins."""
        store = FileReplStore(tmp_path)
        replace_file = os.replace

        def deleted_meanwhile(source: str, target: Path) -> None:
            anyio.from_thread.run(store.delete, 'c1')
            replace_file(source, target)

        monkeypatch.setattr(os, 'replace', deleted_meanwhile)
        await store.save(context('c1'), b'state')

        assert list(tmp_path.iterdir()) == []

    async def test_a_symlinked_directory_is_refused(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """Monty does not authenticate a state, so nothing in a directory someone could swap is read or changed."""
        real = tmp_path / 'real'
        real.mkdir()
        (real / 'c1.bin').write_bytes(b'planted')
        (tmp_path / 'linked').symlink_to(real)
        linked = FileReplStore(tmp_path / 'linked')

        with pytest.raises(PermissionError, match='is a symbolic link; refusing to use it'):
            await linked.load(context('c1'))
        with caplog.at_level(logging.WARNING):
            await linked.save(context('c2'), b'state')
            await linked.save(context('c1'), None)
            await linked.copy(source='c1', target='c2')
            await linked.copy(source='c2', target='c1')
            await linked.delete('c1')

        assert caplog.text.count('is a symbolic link; refusing to use it') == 5
        assert [path.name for path in real.iterdir()] == ['c1.bin']
        assert (real / 'c1.bin').read_bytes() == b'planted'

    async def test_copy_and_delete_in_a_missing_directory_do_nothing(self, tmp_path: Path) -> None:
        store = FileReplStore(tmp_path / 'states')

        await store.copy(source='c1', target='c2')
        await store.delete('c1')

        assert list(tmp_path.iterdir()) == []

    async def test_a_shared_directory_is_made_owner_only(self, tmp_path: Path) -> None:
        shared = tmp_path / 'shared'
        shared.mkdir()
        shared.chmod(0o777)
        (shared / 'c1.bin').write_bytes(b'state')
        (shared / 'c1.bin').chmod(0o644)  # This user's file, which no one else can write: it still loads.
        store = FileReplStore(shared)

        assert await store.load(context('c1')) == b'state'
        assert shared.stat().st_mode & 0o777 == 0o700
        shared.chmod(0o770)
        await store.save(context('c1'), b'newer')
        assert shared.stat().st_mode & 0o777 == 0o700

    async def test_without_posix_owners_a_writable_state_still_loads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """On Windows a writable file reports mode `0o666` and there is no `geteuid`: the state still loads."""
        states = tmp_path / 'states'
        states.mkdir(mode=0o700)
        (states / 'c1.bin').write_bytes(b'state')
        (states / 'c1.bin').chmod(0o666)
        monkeypatch.delattr(os, 'geteuid')

        assert await FileReplStore(states).load(context('c1')) == b'state'

    @pytest.mark.parametrize('plant', ['symlink', 'writable by others'])
    async def test_a_state_file_this_store_did_not_write_is_refused(
        self, tmp_path: Path, plant: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Tightening the directory can't say who wrote a file already in it, so the file itself is checked."""
        states = tmp_path / 'states'
        states.mkdir(mode=0o700)
        elsewhere = tmp_path / 'elsewhere.bin'
        elsewhere.write_bytes(b'planted')
        if plant == 'symlink':
            (states / 'c1.bin').symlink_to(elsewhere)
        else:
            (states / 'c1.bin').write_bytes(b'planted')
            (states / 'c1.bin').chmod(0o622)
        store = FileReplStore(states)

        # `O_NOFOLLOW` refuses a symlink with `ELOOP`; the owner and mode check refuses the rest.
        with pytest.raises(OSError):
            await store.load(context('c1'))
        with caplog.at_level(logging.WARNING):
            await store.copy(source='c1', target='c2')

        assert 'refusing to copy it' in caplog.text
        assert not (states / 'c2.bin').exists()
        assert elsewhere.read_bytes() == b'planted'

    async def test_a_run_that_could_not_load_the_state_does_not_save_over_it(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A refused `load` raises, so `CodeMode` starts fresh and leaves the file for whoever can fix it.

        Not VCR: a scripted `FunctionModel` drives `run_code`; what matters is the store's file, not a provider.
        """
        states = tmp_path / 'states'
        states.mkdir(mode=0o700)
        (states / 'c1.bin').write_bytes(b'kept')
        (states / 'c1.bin').chmod(0o622)

        with caplog.at_level(logging.WARNING):
            await agent_with(FileReplStore(states), FILE_SCRIPTS).run('set', conversation_id='c1')

        assert 'could not load the saved REPL state' in caplog.text and 'refusing to load it' in caplog.text
        assert (states / 'c1.bin').read_bytes() == b'kept'

    async def test_the_state_is_opened_in_binary_mode(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Not VCR: no HTTP; Linux has no text-mode descriptors, so the `O_BINARY` flag Windows needs is checked."""
        store = FileReplStore(tmp_path)
        await store.save(context('c1'), b'state\r\n\x1a')
        sentinel = 1 << 30
        open_file = os.open
        flags: list[int] = []

        def capture(path: Path, flag: int, *args: Any, **kwargs: Any) -> int:
            flags.append(flag)
            return open_file(path, flag & ~sentinel, *args, **kwargs)

        monkeypatch.setattr(os, 'O_BINARY', sentinel, raising=False)
        monkeypatch.setattr(os, 'open', capture)

        assert await store.load(context('c1')) == b'state\r\n\x1a'
        assert len(flags) == 1 and flags[0] & sentinel

    @pytest.mark.skipif(not hasattr(os, 'mkfifo'), reason='needs FIFOs')
    async def test_a_fifo_is_refused_without_blocking(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        states = tmp_path / 'states'
        states.mkdir(mode=0o700)
        os.mkfifo(states / 'c1.bin', 0o600)
        store = FileReplStore(states)

        with caplog.at_level(logging.WARNING), anyio.fail_after(READINESS_WAIT_TIMEOUT):
            with pytest.raises(PermissionError, match='refusing to load it'):
                await store.load(context('c1'))
            await store.copy(source='c1', target='c2')

        assert 'refusing to copy it' in caplog.text
        assert not (states / 'c2.bin').exists()
