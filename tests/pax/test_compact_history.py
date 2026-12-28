"""`Conversation.compact_history()` on `Session` and `Transcript`: compaction through the conversation's own agent, committing only when a capability compacts.

Not VCR tests: cassettes record the requests sent, not the running guard, the model enter/close lifecycle, or whether the compacted history was persisted.
"""

from collections.abc import AsyncIterator
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent, CompactionRunResult
from pydantic_ai.capabilities import NativeCompaction
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import CompactionPart, ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_harness.sub_agents import DelegationTasks
from pydantic_ai_pax import Session
from pydantic_ai_pax.plugins import Conversation, Transcript
from pydantic_ai_pax.runtime.session import StockAgent
from tests._timeouts import READINESS_WAIT_TIMEOUT

REPLY = 'hi, ' + 'here is what I found. ' * 10
"""Long enough that a short summary of it makes the history smaller."""


def two_turns() -> list[ModelMessage]:
    """Two request/response pairs, the second prompt long enough that summarizing it saves tokens."""
    return [
        ModelRequest.user_text_prompt('hello there'),
        ModelResponse(parts=[TextPart(REPLY)]),
        ModelRequest.user_text_prompt('and again'),
        ModelResponse(parts=[TextPart('yo')]),
    ]


class _NativeCompactingModel(TestModel):
    """Test model supporting on-demand native compaction and recording its request context and lifecycle."""

    def __init__(self, *, summary: str = 'native gist', fail: Exception | None = None) -> None:
        super().__init__(
            profile=ModelProfile(
                context_window=1000,
                supports_compaction_on_demand=True,
                compaction_instructions='replaces_prompt',
            )
        )
        self.summary = summary
        self.fail = fail
        self.enters = 0
        self.exits = 0
        self.compact_contexts: list[ModelRequestContext] = []
        self.compact_instructions: list[str | None] = []

    async def __aenter__(self) -> '_NativeCompactingModel':
        self.enters += 1
        return self

    async def __aexit__(self, *args: object) -> None:
        self.exits += 1

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        self.compact_contexts.append(request_context)
        self.compact_instructions.append(instructions)
        if self.fail is not None:
            raise self.fail
        return ModelResponse(
            parts=[CompactionPart(content=self.summary, provider_name='test')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )


async def test_session_compact_history_uses_agent_instructions_tools_settings_and_persists(tmp_path: Path) -> None:
    """Not a VCR test: a cassette records the request sent, not the instructions, tools and settings the session bound or whether the compacted history was persisted."""
    native_model = _NativeCompactingModel(summary='auth decisions')
    agent = Agent(native_model, instructions='App rules.')

    pings: list[None] = []

    @agent.tool_plain
    def ping() -> str:
        pings.append(None)
        return 'pong'

    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(agent, deps=None, conversations=store, workspace=tmp_path)
    session.instructions = 'User rule.'
    session.model_settings = ModelSettings(temperature=0.2)
    usage_changes = 0

    def on_usage_changed() -> None:
        nonlocal usage_changes
        usage_changes += 1

    session.on_usage_changed = on_usage_changed
    replaced: list[None] = []

    async def on_history_replaced() -> None:
        replaced.append(None)

    session.on_history_replaced = on_history_replaced
    # Call the tool while the history is fresh so it is covered; TestModel only calls tools on a fresh history.
    await session.prompt('call ping')
    assert pings == [None]
    session.replace_messages(two_turns())
    conversation: Conversation = session

    result = await conversation.compact_history(
        focus='keep auth', reason='cache_expiry', capabilities=[NativeCompaction()]
    )

    assert isinstance(result, CompactionRunResult)
    assert len(result.compactions) == 1
    assert result.compactions[0].handler == 'native'
    assert result.compactions[0].reason == 'cache_expiry'
    assert len(native_model.compact_contexts) == 1
    ctx = native_model.compact_contexts[0]
    assert [tool.name for tool in ctx.model_request_parameters.function_tools] == ['ping']
    instructions = '\n'.join(part.content for part in ctx.model_request_parameters.instruction_parts or ())
    assert 'App rules.' in instructions and 'User rule.' in instructions
    assert ctx.model_settings is not None and ctx.model_settings.get('temperature') == 0.2
    assert native_model.compact_instructions == ['keep auth']
    assert session.messages == result.all_messages()
    assert any(isinstance(part, CompactionPart) for message in session.messages for part in message.parts)
    assert usage_changes == len(replaced) == 1, 'the turn only added to the history; the compaction replaced it'

    restored = Session(agent, deps=None, conversations=store, workspace=tmp_path)
    await restored.resume(session.conversation_id)
    assert restored.messages == session.messages


async def test_session_compact_history_leaves_history_untouched_when_not_compacted(tmp_path: Path) -> None:
    """Not a VCR test: a cassette records the request sent, not that a no-op compaction leaves the stored history and revision untouched."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(TestModel()), deps=None, conversations=store, workspace=tmp_path)
    await session.prompt('hello')
    before = session.messages
    before_revision = session.summary.revision
    usage_calls: list[None] = []
    session.on_usage_changed = lambda: usage_calls.append(None)

    result = await session.compact_history(capabilities=[NativeCompaction()])

    assert result.compactions == []
    assert result.all_messages() == before
    assert session.messages == before
    assert session.summary.revision == before_revision
    assert usage_calls == []


async def test_session_compact_history_guards_running_and_resolves_stock_agent_models() -> None:
    """Not a VCR test: a cassette records the request sent, not the pre-request running guard or stock-agent model resolution."""
    started = anyio.Event()
    release = anyio.Event()

    async def hold(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await release.wait()
        yield 'done'

    busy = Session(Agent(FunctionModel(stream_function=hold)), deps=None)

    async def call_while_running() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await started.wait()
        try:
            with pytest.raises(RuntimeError, match='Cannot compact a running conversation'):
                await busy.compact_history(capabilities=[NativeCompaction()])
        finally:
            release.set()

    async with anyio.create_task_group() as tg:
        tg.start_soon(busy.prompt, 'wait')
        tg.start_soon(call_while_running)

    resolved = _NativeCompactingModel(summary='stock gist')
    stock = Session(
        StockAgent(None, deps_type=type(None), output_type=str, capabilities=()),
        deps=None,
    )
    stock.model = 'custom:native'
    stock.resolve_model = lambda name: resolved if name == 'custom:native' else name
    stock.instructions = 'Stock rule.'
    stock.saved_context_window = lambda name: 64_000
    stock.model_defaults = lambda name: ModelSettings(max_tokens=256)
    stock.replace_messages(two_turns())

    async with DelegationTasks().opened() as stock.delegations:
        result = await stock.compact_history(capabilities=[NativeCompaction()])
    stock.delegations = None

    assert len(result.compactions) == 1
    assert (resolved.enters, resolved.exits) == (1, 1)
    ctx = resolved.compact_contexts[0]
    assert ctx.model.context_window == 64_000
    assert ctx.model_settings is not None and ctx.model_settings.get('max_tokens') == 256
    instructions = '\n'.join(part.content for part in ctx.model_request_parameters.instruction_parts or ())
    assert instructions.count('Stock rule.') == 1

    failing = _NativeCompactingModel(fail=ModelHTTPError(status_code=503, model_name='down', body=None))
    stock.resolve_model = lambda name: failing if name == 'custom:native' else name
    before_failure = stock.messages
    with pytest.raises(ModelHTTPError):
        await stock.compact_history(capabilities=[NativeCompaction()])
    assert stock.messages == before_failure
    assert not stock.running
    assert (failing.enters, failing.exits) == (1, 1)


async def test_transcript_compact_history_compacts_closes_model_and_skips_commit_on_noop() -> None:
    """Not a VCR test: a cassette records the request sent, not whether the model was entered and closed or that a no-op skips the commit."""
    native_model = _NativeCompactingModel(summary='transcript gist')
    transcript = Transcript(messages=two_turns(), model=native_model, conversation_id='conv-123')
    conversation: Conversation = transcript

    result = await conversation.compact_history(focus='keep db', capabilities=[NativeCompaction()])

    assert isinstance(result, CompactionRunResult)
    assert len(result.compactions) == 1
    assert result.conversation_id == 'conv-123'
    assert native_model.compact_instructions == ['keep db']
    assert (native_model.enters, native_model.exits) == (1, 1)
    assert transcript.messages == result.all_messages()

    before = two_turns()
    plain = Transcript(messages=before, model=TestModel())
    noop = await plain.compact_history(capabilities=[NativeCompaction()])
    assert noop.compactions == []
    assert plain.messages == before
