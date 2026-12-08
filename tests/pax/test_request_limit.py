"""`run.request_limit` ends a turn with an answer: the last request the limit allows is made to answer."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability, LocalWorkspace, WrapperCapability
from pydantic_ai.exceptions import ModelRetry, UsageLimitExceeded
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.usage import UsageLimits
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.compaction import SummarizingCompaction
from pydantic_ai_harness.wrap_up_at_limits import DEFAULT_WRAP_UP_PROMPT, WrapUpAtLimits, wrapped_up_by
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.cli import headless
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.session import Session
from tests.function_model_prefix import REQUEST_SCOPED_PROMPT_DROPPED


@dataclass
class Sent:
    """What one model request carried: its system notes, its `tool_choice`, and its prompt and tool results."""

    notes: list[str]
    tool_choice: object
    parts: list[tuple[str, str]]


def _sent(message: ModelMessage, info: AgentInfo) -> Sent:
    assert isinstance(message, ModelRequest)
    texts = [
        (part.part_kind, str(part.content))
        for part in message.parts
        if isinstance(part, UserPromptPart | ToolReturnPart)
    ]
    return Sent(
        # How `FunctionModel` renders a request-scoped system prompt, such as the wrap-up.
        notes=[
            text.removeprefix('<system>').removesuffix('</system>') for _, text in texts if text.startswith('<system>')
        ],
        tool_choice=(info.model_settings or {}).get('tool_choice'),
        # Without what differs between runs, such as timestamps and tool call IDs.
        parts=[(kind, text) for kind, text in texts if not text.startswith('<system>')],
    )


def _busy_model(sent: list[Sent], tool: str, *, calls: int = 100) -> FunctionModel:
    """A model that calls `tool` `calls` times, then answers; or answers as soon as tools are unavailable."""

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        # Request-scoped prompts are in the request just sent only.
        sent.append(_sent(messages[-1], info))
        if sent[-1].tool_choice == 'none' or len(sent) > calls:
            yield 'what I found so far'
        else:
            yield {0: DeltaToolCall(name=tool, json_args='{"path": "notes.txt"}')}

    return FunctionModel(stream_function=respond)


def _busy_agent(sent: list[Sent], *, calls: int = 100) -> Agent[None, str]:
    """Your own agent (`--agent`), with a tool of its own."""
    agent = Agent(_busy_model(sent, 'look', calls=calls), deps_type=type(None))

    @agent.tool_plain
    def look(path: str) -> str:
        return f'more to look at in {path}'

    return agent


@pytest.mark.parametrize('supplied', [False, True])
async def test_headless_run_at_the_request_limit_ends_with_an_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], supplied: bool
) -> None:
    """`pax -p` on the stock agent and on your own `--agent`, which Pax runs under the same limit."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'notes.txt').write_text('Notes.')
    sent: list[Sent] = []
    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(_busy_model(sent, 'read_file')))
    assert (
        await headless.run_headless(
            text='look around',
            settings=Settings(model=None, request_limit=3, code_mode=False),
            store=SettingsStore(tmp_path / 'config.db'),
            project=ProjectSettings(),
            agent=_busy_agent(sent) if supplied else None,
        )
        == 0
    )
    assert capsys.readouterr().out == 'what I found so far\n'
    assert [(request.notes, request.tool_choice) for request in sent] == [
        ([], None),
        ([], None),
        ([DEFAULT_WRAP_UP_PROMPT], 'none'),
    ]


async def test_only_the_last_request_changes() -> None:
    """The requests before the last are what they are without a limit; the last answers."""
    unlimited: list[Sent] = []
    result = await Session(_busy_agent(unlimited, calls=3), deps=None).prompt('look around')
    assert result.output == 'what I found so far'
    limited: list[Sent] = []
    session = Session(_busy_agent(limited, calls=3), deps=None, usage_limits=UsageLimits(request_limit=3))
    result = await session.prompt('look around')
    assert result.output == 'what I found so far'
    assert wrapped_up_by(result.new_messages()) == 'request_limit'
    assert len(unlimited) == 4
    assert limited[:2] == unlimited[:2]
    assert limited[2:] == [Sent(notes=[DEFAULT_WRAP_UP_PROMPT], tool_choice='none', parts=unlimited[2].parts)]


# The next turn's requests leave out the wrap-up prompt the turn before ended on.
@pytest.mark.moves_cache_prefix(reason=REQUEST_SCOPED_PROMPT_DROPPED)
async def test_session_follows_a_changed_request_limit() -> None:
    sent: list[Sent] = []
    session = Session(_busy_agent(sent), deps=None, usage_limits=UsageLimits(request_limit=2))
    result = await session.prompt('look around')
    assert result.output == 'what I found so far'
    assert len(sent) == 2
    # What `/set run.request_limit` does between turns.
    session.usage_limits = UsageLimits(request_limit=1)
    result = await session.prompt('once more')
    assert result.output == 'what I found so far'
    assert wrapped_up_by(result.new_messages()) == 'request_limit'
    assert [(request.notes, request.tool_choice) for request in sent[2:]] == [([DEFAULT_WRAP_UP_PROMPT], 'none')]


async def test_no_usage_limits_add_nothing() -> None:
    """A host that passes no `usage_limits` still has its turn stopped by core's default limit, as before."""
    sent: list[Sent] = []
    with pytest.raises(UsageLimitExceeded):
        await Session(_busy_agent(sent), deps=None).prompt('look around')
    assert len(sent) == UsageLimits().request_limit
    assert all(request.notes == [] and request.tool_choice is None for request in sent)


async def test_session_keeps_configured_wrap_up_at_limits() -> None:
    """An agent or plugin with its own `WrapUpAtLimits` keeps its configuration under `usage_limits`."""
    agent_sent: list[Sent] = []
    agent = Agent(
        _busy_model(agent_sent, 'look'),
        deps_type=type(None),
        capabilities=[WrapUpAtLimits[None](prompt='Custom wrap up.')],
    )

    @agent.tool_plain
    def look(path: str) -> str:
        return f'more to look at in {path}'

    result = await Session(agent, deps=None, usage_limits=UsageLimits(request_limit=2)).prompt('look around')
    assert result.output == 'what I found so far'
    assert wrapped_up_by(result.new_messages()) == 'request_limit'
    assert [(request.notes, request.tool_choice) for request in agent_sent] == [
        ([], None),
        (['Custom wrap up.'], 'none'),
    ]

    plugin_sent: list[Sent] = []
    result = await Session(
        _busy_agent(plugin_sent),
        deps=None,
        plugins=[WrapUpAtLimits[None](prompt='Plugin wrap up.')],
        usage_limits=UsageLimits(request_limit=2),
    ).prompt('look around')
    assert result.output == 'what I found so far'
    assert wrapped_up_by(result.new_messages()) == 'request_limit'
    assert [(request.notes, request.tool_choice) for request in plugin_sent] == [
        ([], None),
        (['Plugin wrap up.'], 'none'),
    ]


async def test_session_wrap_up_keeps_group_plugin_workspace_override(tmp_path: Path) -> None:
    """Appending `WrapUpAtLimits` must not flatten a `CombinedCapability` plugin that overrides `get_workspace`."""
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()
    host_dir = tmp_path / 'host'
    host_dir.mkdir()
    working_dirs: list[str] = []

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            working_dirs.append(await ctx.workspace.working_dir())

    class SandboxGroup(CombinedCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return LocalWorkspaceBackend(sandbox)

    sent: list[Sent] = []
    agent = Agent(_busy_model(sent, 'look'), deps_type=type(None), capabilities=[LocalWorkspace(host_dir)])

    @agent.tool_plain
    def look(path: str) -> str:
        return f'more to look at in {path}'

    session = Session(
        agent,
        deps=None,
        workspace=tmp_path,
        plugins=[SandboxGroup([Probe()])],
        usage_limits=UsageLimits(request_limit=2),
    )
    result = await session.prompt('look around')
    assert result.output == 'what I found so far'
    assert wrapped_up_by(result.new_messages()) == 'request_limit'
    assert working_dirs == [str(sandbox.resolve())]


async def test_session_wrap_up_keeps_group_plugin_hook_override() -> None:
    """Appending `WrapUpAtLimits` must not flatten a `CombinedCapability` plugin that overrides a hook."""
    blocked: list[str] = []

    class GuardGroup(CombinedCapability[None]):
        async def before_tool_execute(
            self,
            ctx: RunContext[None],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: dict[str, object],
        ) -> dict[str, object]:
            blocked.append(call.tool_name)
            raise ModelRetry('denied by group')

    sent: list[Sent] = []
    session = Session(
        _busy_agent(sent),
        deps=None,
        plugins=[GuardGroup([AbstractCapability[None]()])],
        usage_limits=UsageLimits(request_limit=2),
    )
    result = await session.prompt('look around')
    assert result.output == 'what I found so far'
    assert wrapped_up_by(result.new_messages()) == 'request_limit'
    assert blocked == ['look']


async def test_session_wrap_up_keeps_factory_wrapped_wrap_up_guard() -> None:
    """A late-bound factory returning a `WrapperCapability` around `WrapUpAtLimits` is not replaced."""
    checked: list[str] = []

    class GuardedWrapUp(WrapperCapability[None]):
        async def before_tool_execute(
            self,
            ctx: RunContext[None],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: dict[str, object],
        ) -> dict[str, object]:
            checked.append(call.tool_name)
            return args

    def factory(ctx: RunContext[None]) -> AbstractCapability[None]:
        return GuardedWrapUp(WrapUpAtLimits[None](prompt='Factory wrap up.'))

    sent: list[Sent] = []
    agent = Agent(_busy_model(sent, 'look'), deps_type=type(None), capabilities=[factory])

    @agent.tool_plain
    def look(path: str) -> str:
        return f'more to look at in {path}'

    result = await Session(agent, deps=None, usage_limits=UsageLimits(request_limit=2)).prompt('look around')
    assert result.output == 'what I found so far'
    assert wrapped_up_by(result.new_messages()) == 'request_limit'
    assert checked == ['look']
    assert [(request.notes, request.tool_choice) for request in sent] == [
        ([], None),
        (['Factory wrap up.'], 'none'),
    ]


async def test_fallback_wrap_up_runs_after_compaction_without_coder() -> None:
    """Without `coder`, `_FallbackWrapUp` still runs after compaction spends the penultimate request."""
    summarized = False

    def summarize(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal summarized
        assert not info.function_tools
        summarized = True
        return ModelResponse(parts=[TextPart('summary of earlier work')])

    async def respond_streamed(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (info.model_settings or {}).get('tool_choice') == 'none':
            yield 'wrapped up after compaction'
            return
        yield {0: DeltaToolCall('look', '{"path": "notes.txt"}')}

    agent = Agent(
        FunctionModel(summarize, stream_function=respond_streamed),
        deps_type=type(None),
        capabilities=[SummarizingCompaction(max_tokens=1, keep_tokens=0)],
    )

    @agent.tool_plain
    def look(path: str) -> str:
        return 'x' * 200

    result = await Session(agent, deps=None, usage_limits=UsageLimits(request_limit=3)).prompt('go')
    assert summarized
    assert result.output == 'wrapped up after compaction'
    assert wrapped_up_by(result.new_messages()) == 'request_limit'


async def test_unflattened_group_does_not_replace_agent_guard_with_same_id() -> None:
    """Wrapping a non-deferred `CombinedCapability` plugin must not register its `id` and replace an agent guard."""
    guarded: list[str] = []

    class MyGroup(CombinedCapability[None]):
        pass

    class AgentGuard(WrapperCapability[None]):
        async def before_tool_execute(
            self,
            ctx: RunContext[None],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: dict[str, object],
        ) -> dict[str, object]:
            guarded.append(call.tool_name)
            raise ModelRetry('denied by agent guard')

    sent: list[Sent] = []
    agent = Agent(
        _busy_model(sent, 'look'),
        deps_type=type(None),
        capabilities=[AgentGuard(MyGroup([AbstractCapability[None]()], id='shared_group'))],
    )

    @agent.tool_plain
    def look(path: str) -> str:
        return f'more to look at in {path}'

    session = Session(
        agent,
        deps=None,
        plugins=[MyGroup([AbstractCapability[None]()], id='shared_group')],
        usage_limits=UsageLimits(request_limit=2),
    )
    result = await session.prompt('look around')
    assert result.output == 'what I found so far'
    assert wrapped_up_by(result.new_messages()) == 'request_limit'
    assert guarded == ['look']
