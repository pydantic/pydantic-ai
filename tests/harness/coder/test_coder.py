import copy
import importlib
import json
import os
import re
import subprocess
import sys
import warnings
from collections.abc import AsyncIterator
from pathlib import Path
from typing import NoReturn

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    LocalWorkspace,
    ModelFallback,
    PrefixTools,
    local_workspace,
)
from pydantic_ai.capabilities.abstract import leaf_capabilities
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UsageLimitExceeded, UserError
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage, UsageLimits
from pydantic_ai.workspaces import LocalWorkspaceBackend, ReadOnlyWorkspace, Workspace, WorkspaceRef
from pydantic_ai_harness import coder
from pydantic_ai_harness.coder import FILE_TOOL_NAMES, Coder, coder_agent
from pydantic_ai_harness.compaction import ClearToolResults, CompactOnRequest, SummarizingCompaction
from pydantic_ai_harness.detect_loops import DetectLoops, LoopNudgePart
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.repo_context import RepoContext
from pydantic_ai_harness.shell import Shell
from pydantic_ai_harness.sub_agents import DynamicAgents, SubAgents, TaskControl
from pydantic_ai_harness.tool_output_limits import ToolOutputLimits
from pydantic_ai_harness.wrap_up_at_limits import WrapUpAtLimits, wrapped_up_by
from tests.harness._strict_requests import PROVIDERS, capturing_model, strict_tools
from tests.harness._tool_calls import call_tools


def test_coder_agent_is_model_less_and_composed() -> None:
    assert isinstance(coder_agent, Agent)
    assert coder_agent.model is None
    assert coder_agent.name == 'coder'


async def test_bundled_coder_agent_supplies_import_time_working_directory() -> None:
    result = await coder_agent.run('go', model=TestModel(call_tools=[], custom_output_text='done'))

    assert result.output == 'done'
    assert await result.workspace.working_dir() == Path.cwd().resolve().as_posix()


async def test_bundled_coder_agent_continues_its_local_ref_from_history() -> None:
    first = await coder_agent.run('go', model=TestModel(call_tools=[], custom_output_text='done'))
    assert first.workspace.ref == WorkspaceRef(provider='local', id=str(Path.cwd()))

    second = await coder_agent.run(
        'again', model=TestModel(call_tools=[], custom_output_text='done'), message_history=first.all_messages()
    )

    assert second.workspace.ref == first.workspace.ref


async def test_bundled_coder_agent_declines_a_local_ref_for_another_directory(tmp_path: Path) -> None:
    with pytest.raises(UserError, match="none of the agent's workspace capabilities recognized it"):
        await coder_agent.run(
            'go',
            model=TestModel(call_tools=[], custom_output_text='done'),
            workspace=WorkspaceRef(provider='local', id=str(tmp_path)),
        )


async def test_bundled_coder_agent_preserves_explicit_workspace_identity(tmp_path: Path) -> None:
    backend = LocalWorkspaceBackend(working_dir=tmp_path)
    workspace = ReadOnlyWorkspace(Workspace(backend))
    result = await coder_agent.run('go', model=TestModel(call_tools=[], custom_output_text='done'), workspace=workspace)

    assert result.workspace is workspace


def _posix_only(*_: object, **__: object) -> NoReturn:
    raise NotImplementedError('LocalWorkspaceBackend requires a POSIX host.')


async def test_coder_agent_imports_on_a_non_posix_host(monkeypatch: pytest.MonkeyPatch) -> None:
    # `LocalWorkspace` refuses a non-POSIX host when constructed; the bundled agent must still import there.
    import pydantic_ai_harness.coder._agent as module

    monkeypatch.setattr(local_workspace, 'LocalWorkspaceBackend', _posix_only)
    try:
        agent = importlib.reload(module).coder_agent
    finally:
        monkeypatch.undo()
        importlib.reload(module)
    assert not any(isinstance(item, LocalWorkspace) for item in agent.root_capability.capabilities)
    with pytest.raises(UserError, match='`Coder` needs a workspace'):
        await agent.run('go', model=TestModel(call_tools=[]))


@pytest.mark.subprocess(reason='asserts what a fresh interpreter imports')
def test_coder_agent_export_is_lazy() -> None:
    # A fresh interpreter, so neither `pydantic_ai_harness` nor `pydantic_ai_harness.coder` can import the
    # bundled agent without the test seeing it. Re-importing the package in this process instead would
    # define its typed tool parts a second time, leaving the tool kind registry pointing at classes the
    # restored modules no longer hold, which breaks pickling those parts in every later test.
    code = 'import sys, pydantic_ai_harness.coder; print("pydantic_ai_harness.coder._agent" in sys.modules)'
    env: dict[str, str] = {key: value for key, value in os.environ.items() if not key.startswith('COVERAGE_')}
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True, env=env)
    assert result.stdout.strip() == 'False'


def test_coder_unknown_export() -> None:
    with pytest.raises(AttributeError, match='has no attribute'):
        coder.__getattr__('missing')


def test_coder_uses_a_given_repo_context_in_place_of_the_bundled_one() -> None:
    mine = RepoContext[object](expose_inventory_tool=False)
    coder = Coder[object](repo_context=mine)
    names = [type(capability).__name__ for capability in coder.capabilities]
    assert names.index('RepoContext') == 5
    assert [capability for capability in coder.capabilities if isinstance(capability, RepoContext)] == [mine]


async def test_coder_uses_a_given_sub_agents_in_place_of_the_bundled_one(tmp_path: Path) -> None:
    mine = SubAgents[object](
        include_self=True,
        tool_name='spawn_worker',
        task_control=TaskControl(),
        dynamic_agents=DynamicAgents(),
    )
    coder = Coder[object](sub_agents=mine)
    names = [type(capability).__name__ for capability in coder.capabilities]
    assert names.index('SubAgents') == 6
    assert [capability for capability in coder.capabilities if isinstance(capability, SubAgents)] == [mine]
    with pytest.raises(ValueError, match='Pass `agent_folders` and `task_control` on the `SubAgents` instance'):
        Coder[object](sub_agents=mine, agent_folders='agents')
    with pytest.raises(ValueError, match='Pass `agent_folders` and `task_control` on the `SubAgents` instance'):
        Coder[object](sub_agents=mine, task_control=TaskControl())
    sent = await _sent_tools(tmp_path, coder)
    assert {name: tool.strict for name, tool in sent.items()} == {
        **dict.fromkeys({*FILE_TOOL_NAMES, 'shell', 'spawn_worker', *CONTROL_TOOLS, 'create_agent'}, False),
        'strict_tool': True,
        'inferred_tool': None,
    }


@pytest.mark.parametrize('delegates_unprompted', [False, True])
async def test_coder_custom_sub_agents_keeps_delegation_guidance(tmp_path: Path, delegates_unprompted: bool) -> None:
    model = TestModel(call_tools=[], profile={'delegates_unprompted': delegates_unprompted})
    coder = Coder[object](
        repo_context=False,
        sub_agents=SubAgents[object](include_self=True, tool_name='spawn_worker'),
    )
    await Agent[object](model, capabilities=[LocalWorkspace(tmp_path), coder]).run('go')
    assert model.last_model_request_parameters is not None
    parts = model.last_model_request_parameters.instruction_parts or []
    text = '\n'.join(part.content for part in parts)
    assert ("Don't spawn sub-agents with `spawn_worker`" in text) is delegates_unprompted


def test_coder_members_and_parameters() -> None:
    coder = Coder(instructions='Custom instructions')
    assert [type(capability).__name__ for capability in coder.capabilities] == [
        # `DetectLoops` orders itself outermost.
        'DetectLoops',
        'RequireWorkspace',
        '_CoderGuidance',
        'FileSystem',
        'Shell',
        'RepoContext',
        'SubAgents',
        'FallbackWindowThreshold',
        'ClearToolResults',
        '_BoundToolOutputs',
        'RepairToolArguments',
        '_ReportExhaustedRetries',
        'WrapUpAtLimits',
        '_DefaultCaching',
        '_SetToolStrict',
    ]
    files = next(item for item in coder.capabilities if isinstance(item, FileSystem))
    assert (files.root_dir, files.content_hashes, files.tools, files.max_image_side) == (
        None,
        False,
        FILE_TOOL_NAMES,
        1024,
    )
    shell = next(item for item in coder.capabilities if isinstance(item, Shell))
    assert (shell.tools, shell.denied_commands, shell.allow_interactive) == (['shell'], [], True)
    assert (shell.env, shell.denied_env_patterns) == (None, [])
    guidance = next(item for item in coder.capabilities if type(item).__name__ == '_CoderGuidance')
    assert guidance.id == 'coder_instructions'
    repo = next(item for item in coder.capabilities if isinstance(item, RepoContext))
    assert repo == RepoContext[object](walk_up='repo_root')
    delegation = next(item for item in coder.capabilities if isinstance(item, SubAgents))
    assert (delegation.include_self, delegation.agents, delegation.agent_folders) == (True, (), None)
    limits = next(item for item in coder.capabilities if isinstance(item, ToolOutputLimits))
    assert limits.id == 'coder_tool_output_limits'
    loops = next(item for item in coder.capabilities if isinstance(item, DetectLoops))
    assert (loops.action, loops.repeated_call_threshold) == ('nudge', None)
    assert isinstance(coder.for_agent(Agent(TestModel())), Coder)


def test_coder_max_image_side_none_sends_images_at_full_size(monkeypatch: pytest.MonkeyPatch) -> None:
    # Without Pillow, only the default downscaling needs it.
    monkeypatch.setitem(sys.modules, 'PIL', None)
    with pytest.raises(ImportError, match='needs Pillow'):
        Coder()
    coder = Coder(max_image_side=None)
    files = next(item for item in coder.capabilities if isinstance(item, FileSystem))
    assert files.max_image_side is None


def test_bound_tool_outputs_sharing_an_id_raise_instead_of_merging() -> None:
    limits = next(item for item in Coder().capabilities if isinstance(item, ToolOutputLimits))
    with pytest.raises(UserError, match="'coder_tool_output_limits' is used by multiple capabilities"):
        Agent(TestModel(), capabilities=[limits, copy.copy(limits)])


async def test_no_workspace_fails_the_run_naming_coder() -> None:
    with pytest.raises(UserError, match='`Coder` needs a workspace') as raised:
        await Agent(TestModel(), capabilities=[Coder()]).run('go')
    assert 'from pydantic_ai.capabilities import LocalWorkspace' in str(raised.value)
    assert '- LocalWorkspace: .' in str(raised.value)


CODER_DEFAULT_TOOLS = ['delegate_task', 'edit_file', 'grep', 'list_files', 'read_file', 'shell', 'write_file']


async def _offered_tools(tmp_path: Path, *capabilities: AbstractCapability[None]) -> list[str]:
    model = TestModel(call_tools=[])
    await Agent(model, deps_type=type(None), capabilities=[LocalWorkspace(tmp_path), *capabilities]).run('go')
    assert model.last_model_request_parameters is not None
    return sorted(tool.name for tool in model.last_model_request_parameters.function_tools)


async def test_a_shell_beside_coder_restricts_coders_shell(tmp_path: Path) -> None:
    """https://github.com/pydantic/pydantic-ai/issues/14515: it used to add `run_command` beside an unrestricted `shell`."""
    assert await _offered_tools(tmp_path, Coder(), Shell(allowed_commands=['pytest'])) == CODER_DEFAULT_TOOLS

    capabilities: list[AbstractCapability[None]] = [LocalWorkspace(tmp_path), Coder(), Shell(allowed_commands=['echo'])]
    denied, allowed = await call_tools(capabilities, [('shell', {'command': 'ls'}), ('shell', {'command': 'echo hi'})])
    assert "Command 'ls' is not in the allowed list." in denied
    assert 'hi' in allowed


@pytest.mark.parametrize('placement', ['before', 'after'])
async def test_a_shell_before_or_after_coder_narrows_it(tmp_path: Path, placement: str) -> None:
    shell = Shell(allowed_commands=['pytest'])
    capabilities = [shell, Coder()] if placement == 'before' else [Coder(), shell]
    assert await _offered_tools(tmp_path, *capabilities) == CODER_DEFAULT_TOOLS


def test_a_shell_with_secrets_beside_coder_raises_unless_it_registers_shell() -> None:
    """`shell` logs its output unmasked to a log the model can read, so it can't receive secrets meant for masking tools."""
    with pytest.raises(UserError, match=r'persistent `shell` tool .* `secret_env`'):
        Agent(TestModel(), deps_type=type(None), capabilities=[Coder[None](), Shell(secret_env={'TOKEN': 'x'})])
    Agent(
        TestModel(),
        deps_type=type(None),
        capabilities=[Coder[None](), Shell(tools=['shell'], secret_env={'TOKEN': 'x'})],
    )


def test_a_wrapped_shell_beside_coder_raises() -> None:
    """`PrefixTools` keeps the wrapped `Shell`'s id, and a wrapper and a `Shell` can't be combined."""
    with pytest.raises(UserError, match="Capability id 'shell' is used by capabilities of different types"):
        Agent(
            TestModel(),
            deps_type=type(None),
            capabilities=[Coder[None](), PrefixTools(Shell(allowed_commands=['pytest']), prefix='p')],
        )


async def test_a_run_level_shell_replaces_coders_whole(tmp_path: Path) -> None:
    """A known limit: a capability passed for a run replaces its agent-level namesake rather than combining with it."""
    model = TestModel(call_tools=[])
    agent = Agent(model, deps_type=type(None), capabilities=[LocalWorkspace(tmp_path), Coder[None]()])
    await agent.run('go', capabilities=[Shell(allowed_commands=['pytest'])])
    assert model.last_model_request_parameters is not None
    tools = {tool.name for tool in model.last_model_request_parameters.function_tools}
    assert 'shell' not in tools and {'run_command', 'start_command'} <= tools


def test_combining_keeps_the_lowest_authority() -> None:
    """The combined leaf keeps the lowest authority either one was lowered to.

    `with_authority` only ever lowers, so it leaves a capability already at that authority equal to itself, and
    changes one above it: neither leaf enqueues anything a run would show the authority on.
    """
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[Coder[None](), Shell().with_authority('none')])
    [shell] = [leaf for leaf in leaf_capabilities(agent.root_capability) if isinstance(leaf, Shell)]
    assert shell.with_authority('none') == shell
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[FileSystem().with_authority('user'), Coder[None]()])
    [files] = [leaf for leaf in leaf_capabilities(agent.root_capability) if isinstance(leaf, FileSystem)]
    assert files.with_authority('user') == files
    assert files.with_authority('none') != files


async def test_a_file_system_beside_coder_restricts_coders_file_tools(tmp_path: Path) -> None:
    """https://github.com/pydantic/pydantic-ai/issues/14515: it used to fail on the `read_file` name."""
    assert await _offered_tools(tmp_path, Coder(), FileSystem(allowed_patterns=['src/**'])) == CODER_DEFAULT_TOOLS

    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'app.py').write_text('print(1)\n')
    (tmp_path / 'README.md').write_text('Hello.\n')
    capabilities: list[AbstractCapability[None]] = [
        LocalWorkspace(tmp_path),
        Coder(),
        FileSystem(allowed_patterns=['src/**']),
    ]
    denied, allowed = await call_tools(
        capabilities, [('read_file', {'path': 'README.md'}), ('read_file', {'path': 'src/app.py'})]
    )
    assert 'does not match any allowed pattern' in denied
    assert 'print(1)' in allowed


def test_what_coder_widens_only_through_its_own_parameters() -> None:
    """`Coder(unrestricted_filesystem=True)` widens its own `FileSystem`; one added beside it can only narrow."""
    unrestricted = Agent(TestModel(), capabilities=[Coder(unrestricted_filesystem=True), FileSystem(root_dir='/')])
    [files] = [leaf for leaf in leaf_capabilities(unrestricted.root_capability) if isinstance(leaf, FileSystem)]
    assert files.root_dir == '/'
    narrowed = Agent(TestModel(), capabilities=[Coder(), FileSystem(root_dir='/')])
    [files] = [leaf for leaf in leaf_capabilities(narrowed.root_capability) if isinstance(leaf, FileSystem)]
    assert files.root_dir is None
    protected = Agent(TestModel(), capabilities=[Coder(), FileSystem(read_only_patterns=['docs/**'])])
    [files] = [leaf for leaf in leaf_capabilities(protected.root_capability) if isinstance(leaf, FileSystem)]
    assert '**/.git' in files.read_only_patterns and 'docs/**' in files.read_only_patterns


def test_a_shell_stating_the_default_timeout_beside_coder_lowers_coders() -> None:
    """`30.0` is `Shell`'s class default, but it was passed, so it narrows `Coder`'s 270 seconds."""
    agent = Agent(TestModel(), capabilities=[Coder(), Shell(default_timeout=30.0)])
    [shell] = [leaf for leaf in leaf_capabilities(agent.root_capability) if isinstance(leaf, Shell)]
    assert (shell.default_timeout, list(shell.tools)) == (30.0, ['shell'])


def _deferred_coder(*extra: AbstractCapability[None]) -> CombinedCapability[None]:
    return CombinedCapability[None]([Coder[None](), *extra], id='coding', description='Coding.', defer_loading=True)


def test_a_shell_beside_a_deferred_coder_raises_naming_both_and_the_remedies() -> None:
    """`Coder`'s `Shell` can't be reconfigured when `coding` loads, so it isn't combined with one outside it."""
    with pytest.raises(UserError) as raised:
        Agent(TestModel(), deps_type=type(None), capabilities=[_deferred_coder(), Shell(allowed_commands=['pytest'])])
    message = str(raised.value)
    assert "`Shell` inside deferred capability 'coding' and `Shell` (always on) share the id 'shell'" in message
    assert 'give one of them its own `id`' in message and 'in the same deferred capability' in message


def test_shells_in_two_deferred_groups_raise_before_comparing_their_lists() -> None:
    """The lists overlap, so only loading at different times stops the combination, and it's what the error says."""
    first = CombinedCapability[None]([Shell(allowed_commands=['pytest', 'ls'])], id='tests', defer_loading=True)
    second = CombinedCapability[None]([Shell(allowed_commands=['ls', 'git'])], id='vcs', defer_loading=True)
    with pytest.raises(
        UserError, match="inside deferred capability 'tests' and `Shell` inside deferred capability 'vcs'"
    ):
        Agent(TestModel(), deps_type=type(None), capabilities=[first, second])


def test_a_shell_with_its_own_id_leaves_a_deferred_coders_shell_alone() -> None:
    agent = Agent(
        TestModel(),
        deps_type=type(None),
        capabilities=[_deferred_coder(), Shell(id='pytest_shell', allowed_commands=['pytest'])],
    )
    shells = {leaf.id: leaf for leaf in leaf_capabilities(agent.root_capability) if isinstance(leaf, Shell)}
    assert (list(shells['shell'].tools), list(shells['shell'].allowed_commands)) == (['shell'], [])
    assert list(shells['pytest_shell'].allowed_commands) == ['pytest']


def test_a_shell_inside_the_deferred_group_narrows_its_coder() -> None:
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[_deferred_coder(Shell(allowed_commands=['pytest']))])
    [shell] = [leaf for leaf in leaf_capabilities(agent.root_capability) if isinstance(leaf, Shell)]
    assert (list(shell.tools), list(shell.allowed_commands)) == (['shell'], ['pytest'])


@pytest.mark.parametrize(
    ('shell', 'field'),
    [(Shell(max_file_bytes=1_000_000), 'max_file_bytes'), (Shell(persist_cwd=True), 'persist_cwd')],
)
def test_a_shell_option_coders_shell_tool_cannot_apply_raises(shell: Shell[None], field: str) -> None:
    with pytest.raises(UserError, match=f'does not support `{field}`'):
        Agent(TestModel(), deps_type=type(None), capabilities=[Coder[None](), shell])


_LARGE_OUTPUT = '\n'.join(f'line {i} needle' if i == 7000 else f'line {i}' for i in range(12_000))
"""A tool result over `Coder`'s 64,000-character limit."""

_SPILL_HANDLE = re.compile(r"stored to handle '([^']+)'")


def _dump_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('dump', {})])
    return ModelResponse(parts=[TextPart('done')])


def _dump_agent(capability: AbstractCapability[object]) -> Agent[object]:
    agent = Agent[object](FunctionModel(_dump_then_finish), capabilities=[capability])

    @agent.tool_plain
    def dump() -> str:
        return _LARGE_OUTPUT

    return agent


def _dump_return(messages: list[ModelMessage]) -> str:
    content = next(
        part.content
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'dump'
    )
    assert isinstance(content, str)
    return content


@pytest.mark.parametrize('prefix', [None, 'repo'])
async def test_coder_spills_a_large_tool_result_to_the_workspace(tmp_path: Path, prefix: str | None) -> None:
    coder = Coder[object](repo_context=False, sub_agents=False)
    bound = coder if prefix is None else PrefixTools[object](coder, prefix=prefix)
    read_file, grep = (name if prefix is None else f'{prefix}_{name}' for name in ('read_file', 'grep'))
    agent = _dump_agent(bound)
    first = await agent.run('dump it', workspace=LocalWorkspaceBackend(working_dir=tmp_path))

    [spill] = [path for path in (tmp_path / '.pydantic-ai-harness' / 'tool-output').rglob('*') if path.is_file()]
    assert spill.read_text() == _LARGE_OUTPUT
    marker = _dump_return(first.all_messages())
    assert marker.startswith(
        f"[Tool output too large ({len(_LARGE_OUTPUT):,} chars); stored to handle '{spill}'. "
        f"Read it with {read_file}(path='{spill}').]\nline 0\n"
    )
    assert len(marker) < 2_000

    def follow_the_marker(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returns:
            return ModelResponse(parts=[TextPart('\n---\n'.join(part.model_response_str() for part in returns))])
        match = _SPILL_HANDLE.search(_dump_return(messages))
        assert match is not None
        handle = match.group(1)
        return ModelResponse(
            parts=[
                ToolCallPart(read_file, {'path': handle, 'offset': 11_999, 'limit': 2}),
                ToolCallPart(grep, {'pattern': 'needle', 'path': handle, 'literal': True}),
            ]
        )

    # A later run continues from the stored history: the marker it holds still leads to the spill.
    second = await agent.run(
        'read it back',
        message_history=first.all_messages(),
        model=FunctionModel(follow_the_marker),
        workspace=LocalWorkspaceBackend(working_dir=tmp_path),
    )
    read, found = second.output.split('\n---\n')
    assert read.endswith(' | 12000 lines]\n 11999\tline 11998\n 12000\tline 11999\n')
    assert found.endswith(':7001:line 7000 needle')


async def test_coder_truncates_a_large_tool_result_it_cannot_spill(tmp_path: Path) -> None:
    agent = _dump_agent(Coder[object](repo_context=False, sub_agents=False))
    workspace = ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(working_dir=tmp_path)))
    with pytest.warns(UserWarning, match="could not spill a 'dump' result"):
        result = await agent.run('dump it', workspace=workspace)

    truncated = _dump_return(result.all_messages())
    assert len(truncated) == 64_000
    assert truncated.startswith('line 0\n')
    assert truncated.endswith('\nline 11999')
    assert 'rerun the original tool for the full output' in truncated
    assert not (tmp_path / '.pydantic-ai-harness').exists()


async def test_coder_read_file_returns_a_large_image_as_a_file(tmp_path: Path) -> None:
    image = b'\x89PNG\r\n\x1a\n' + b'x' * 100_000
    (tmp_path / 'large.png').write_bytes(image)
    requests: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append(messages.copy())
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='read_file', args={'path': 'large.png'})])
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent[object](
        FunctionModel(respond), capabilities=[LocalWorkspace(tmp_path), Coder[object](repo_context=False)]
    )
    result = await agent.run('read large.png')

    # The follow-up request is what the model receives; history is what later requests replay.
    for messages in (requests[1], result.all_messages()):
        tool_return = messages[2].parts[0]
        assert isinstance(tool_return, ToolReturnPart)
        assert tool_return.content == [
            '[large.png | image/png | 100008 bytes]\n',
            BinaryContent(data=image, media_type='image/png'),
        ]


CONTROL_TOOLS = {'list_tasks', 'check_task', 'message_task', 'answer_task', 'cancel_task'}
CODER_TOOLS = {*FILE_TOOL_NAMES, 'shell', 'delegate_task', *CONTROL_TOOLS}


async def _sent_tools(tmp_path: Path, coder: Coder[object]) -> dict[str, ToolDefinition]:
    model = TestModel(call_tools=[])
    agent = Agent[object](model, capabilities=[LocalWorkspace(tmp_path), coder])

    @agent.tool_plain(strict=True)
    def strict_tool() -> str:
        return 'ok'  # pragma: no cover

    @agent.tool_plain
    def inferred_tool() -> str:
        return 'ok'  # pragma: no cover

    await agent.run('go')
    assert model.last_model_request_parameters is not None
    return {tool.name: tool for tool in model.last_model_request_parameters.function_tools}


async def test_coder_tools_are_not_strict_by_default(tmp_path: Path) -> None:
    sent = await _sent_tools(tmp_path, Coder[object]())

    assert set(sent) == CODER_TOOLS - CONTROL_TOOLS | {'strict_tool', 'inferred_tool'}
    assert {name: tool.strict for name, tool in sent.items()} == {
        **dict.fromkeys(CODER_TOOLS - CONTROL_TOOLS, False),
        'strict_tool': True,
        'inferred_tool': None,
    }


@pytest.mark.parametrize('strict', [False, True, None])
async def test_coder_strict_applies_to_its_own_tools_only(tmp_path: Path, strict: bool | None) -> None:
    sent = await _sent_tools(tmp_path, Coder[object](strict=strict, task_control=TaskControl()))

    assert {name: tool.strict for name, tool in sent.items()} == {
        **dict.fromkeys(CODER_TOOLS, strict),
        'strict_tool': True,
        'inferred_tool': None,
    }


@pytest.mark.parametrize('strict', [False, True, None])
async def test_coder_strict_reaches_the_delegates_ask_parent(tmp_path: Path, strict: bool | None) -> None:
    delegate_tools: dict[str, bool | None] = {}

    def delegate(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 'Run it'})])

    async def run_delegated(_: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        delegate_tools.update((tool.name, tool.strict) for tool in info.function_tools)
        yield 'done'

    coder = Coder[object](strict=strict, task_control=TaskControl(), repo_context=False)
    model = FunctionModel(delegate, stream_function=run_delegated)
    await Agent[object](model, capabilities=[LocalWorkspace(tmp_path), coder]).run('go')

    assert 'ask_parent' in delegate_tools
    assert set(delegate_tools.values()) == {strict}


@pytest.mark.parametrize('provider', PROVIDERS)
async def test_coder_tools_reach_each_provider_non_strict(
    tmp_path: Path, provider: str, allow_model_requests: None
) -> None:
    bodies: list[dict[str, object]] = []
    agent = Agent[object](capturing_model(provider, bodies), capabilities=[LocalWorkspace(tmp_path), Coder[object]()])

    with pytest.raises(ModelHTTPError):
        await agent.run('go')

    assert strict_tools(provider, bodies[0]) == dict.fromkeys(CODER_TOOLS - CONTROL_TOOLS, False)


def test_coder_loads_from_agent_spec() -> None:
    Agent.from_spec({'model': 'test', 'capabilities': ['Coder']}, custom_capability_types=[Coder])


def _coder_members(coder: Coder[object]) -> list[str]:
    return [type(capability).__name__ for capability in coder.capabilities]


@pytest.mark.parametrize(
    ('coder', 'missing'),
    [(Coder[object](detect_loops=False), 'DetectLoops'), (Coder[object](wrap_up_at_limits=False), 'WrapUpAtLimits')],
)
def test_coder_safety_capabilities_turn_off(coder: Coder[object], missing: str) -> None:
    default = _coder_members(Coder[object]())
    assert {'DetectLoops', 'WrapUpAtLimits'} <= set(default)

    assert _coder_members(coder) == [name for name in default if name != missing]


def test_coder_uses_given_safety_capabilities_in_place_of_the_bundled_ones() -> None:
    loops = DetectLoops[object](action='error')
    wrap_up = WrapUpAtLimits[object](prompt='Answer now.')
    coder = Coder[object](detect_loops=loops, wrap_up_at_limits=wrap_up)

    assert [item for item in coder.capabilities if isinstance(item, DetectLoops)] == [loops]
    assert [item for item in coder.capabilities if isinstance(item, WrapUpAtLimits)] == [wrap_up]


_SCRIPT: list[tuple[str, dict[str, str]]] = [
    ('write_file', {'path': 'b.txt', 'content': 'one\n'}),
    ('edit_file', {'path': 'b.txt', 'old_text': 'one', 'new_text': 'two'}),
    ('read_file', {'path': 'a.txt'}),
]
"""Three different tool calls and then a final answer: no loop, and well inside every limit."""

_VOLATILE_FIELDS = re.compile(r'"(timestamp|request_timestamp|duration|run_id|conversation_id)":"[^"]*"')
"""What differs between two runs whatever their capabilities do."""


async def _sent_requests(tmp_path: Path, coder: Coder[object], *, stream: bool) -> list[dict[str, object]]:
    """Every request a non-triggering run sends: its messages, instructions, tools and settings."""
    (tmp_path / 'a.txt').write_text('hello\n')
    sent: list[dict[str, object]] = []

    def record(messages: list[ModelMessage], info: AgentInfo) -> int:
        sent.append(
            {
                'messages': _VOLATILE_FIELDS.sub('', ModelMessagesTypeAdapter.dump_json(messages).decode()),
                'instructions': info.instructions,
                'tools': [tool.name for tool in info.function_tools],
                'model_settings': info.model_settings,
            }
        )
        return sum(isinstance(message, ModelResponse) for message in messages)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = record(messages, info)
        if step < len(_SCRIPT):
            name, args = _SCRIPT[step]
            return ModelResponse(parts=[ToolCallPart(name, args, tool_call_id=f'call_{step}')])
        return ModelResponse(parts=[TextPart('done')])

    async def respond_streamed(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        step = record(messages, info)
        if step < len(_SCRIPT):
            name, args = _SCRIPT[step]
            yield {0: DeltaToolCall(name, json.dumps(args), tool_call_id=f'call_{step}')}
        else:
            yield 'done'

    agent = Agent[object](
        FunctionModel(respond, stream_function=respond_streamed), capabilities=[LocalWorkspace(tmp_path), coder]
    )
    if stream:
        async with agent.run_stream('go', usage_limits=UsageLimits(request_limit=10)) as result:
            assert await result.get_output() == 'done'
    else:
        result = await agent.run('go', usage_limits=UsageLimits(request_limit=10))
        assert result.output == 'done'
    return sent


@pytest.mark.parametrize('stream', [False, True])
async def test_coder_safety_capabilities_leave_a_run_that_does_not_trigger_them_unchanged(
    tmp_path: Path, stream: bool
) -> None:
    # The same directory for both runs, since the instructions name it.
    with_them = await _sent_requests(tmp_path, Coder[object](repo_context=False), stream=stream)
    without = await _sent_requests(
        tmp_path, Coder[object](repo_context=False, detect_loops=False, wrap_up_at_limits=False), stream=stream
    )

    assert len(with_them) == len(_SCRIPT) + 1
    assert with_them == without


def _repeat_read_file(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # The model sees the nudge as the application's text; history keeps it as a `LoopNudgePart`.
    if any(
        isinstance(part, UserPromptPart) and 'Change your approach' in str(part.content)
        for message in messages
        for part in message.parts
    ):
        return ModelResponse(parts=[TextPart('changed approach')])
    return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'a.txt'})])


async def test_coder_nudges_a_looping_model_by_default(tmp_path: Path) -> None:
    (tmp_path / 'a.txt').write_text('hello\n')
    agent = Agent[object](
        FunctionModel(_repeat_read_file), capabilities=[LocalWorkspace(tmp_path), Coder[object](repo_context=False)]
    )

    result = await agent.run('go')

    assert result.output == 'changed approach'
    nudges = [part for message in result.all_messages() for part in message.parts if isinstance(part, LoopNudgePart)]
    assert [nudge.pattern for nudge in nudges] == ['repeated_result']


async def test_coder_without_detect_loops_runs_into_the_request_limit(tmp_path: Path) -> None:
    (tmp_path / 'a.txt').write_text('hello\n')
    coder = Coder[object](repo_context=False, detect_loops=False, wrap_up_at_limits=False)
    agent = Agent[object](FunctionModel(_repeat_read_file), capabilities=[LocalWorkspace(tmp_path), coder])

    with pytest.raises(UsageLimitExceeded):
        await agent.run('go', usage_limits=UsageLimits(request_limit=6))


async def test_coder_edit_and_rerun_cycles_do_not_trigger_detect_loops(tmp_path: Path) -> None:
    # Five edit-then-check cycles put five identical `read_file` calls in the 10-call window, each
    # returning new content: `repeated_call_threshold=None` keeps `Coder` from nudging on progress.
    def respond(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        step = sum(isinstance(message, ModelResponse) for message in messages)
        if step >= 10:
            return ModelResponse(parts=[TextPart('done')])
        if step % 2 == 0:
            return ModelResponse(parts=[ToolCallPart('write_file', {'path': 'b.txt', 'content': f'v{step // 2}\n'})])
        return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'b.txt'})])

    agent = Agent[object](
        FunctionModel(respond), capabilities=[LocalWorkspace(tmp_path), Coder[object](repo_context=False)]
    )
    result = await agent.run('go', usage_limits=UsageLimits(request_limit=15))

    assert result.output == 'done'
    assert not [part for message in result.all_messages() for part in message.parts if isinstance(part, LoopNudgePart)]


def _keep_working(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if (info.model_settings or {}).get('tool_choice') == 'none':
        return ModelResponse(parts=[TextPart('out of budget, here is what I have')])
    step = sum(isinstance(message, ModelResponse) for message in messages)
    return ModelResponse(parts=[ToolCallPart('write_file', {'path': f'{step}.txt', 'content': 'x'})])


async def test_coder_wraps_up_at_the_request_limit_by_default(tmp_path: Path) -> None:
    agent = Agent[object](
        FunctionModel(_keep_working), capabilities=[LocalWorkspace(tmp_path), Coder[object](repo_context=False)]
    )

    result = await agent.run('go', usage_limits=UsageLimits(request_limit=3))

    assert result.output == 'out of budget, here is what I have'
    assert wrapped_up_by(result.new_messages()) == 'request_limit'


async def test_coder_without_wrap_up_at_limits_raises_at_the_request_limit(tmp_path: Path) -> None:
    coder = Coder[object](repo_context=False, wrap_up_at_limits=False)
    agent = Agent[object](FunctionModel(_keep_working), capabilities=[LocalWorkspace(tmp_path), coder])

    with pytest.raises(UsageLimitExceeded):
        await agent.run('go', usage_limits=UsageLimits(request_limit=3))


async def test_coder_raises_when_request_limit_is_spent_inside_a_delegate(tmp_path: Path) -> None:
    child_wrapped_up = False

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal child_wrapped_up
        first_prompt = messages[0].parts[0]
        if isinstance(first_prompt, UserPromptPart) and first_prompt.content == 'go':
            return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 'Do work'})])
        if (info.model_settings or {}).get('tool_choice') == 'none':
            child_wrapped_up = True
            return ModelResponse(parts=[TextPart('child wrapped up')])
        step = sum(isinstance(message, ModelResponse) for message in messages)
        return ModelResponse(parts=[ToolCallPart('write_file', {'path': f'{step}.txt', 'content': 'x'})])

    agent = Agent[object](
        FunctionModel(respond),
        capabilities=[LocalWorkspace(tmp_path), Coder[object](repo_context=False)],
    )

    with pytest.raises(UsageLimitExceeded):
        await agent.run('go', usage_limits=UsageLimits(request_limit=3))
    assert child_wrapped_up


@pytest.fixture
def cleared_for(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The model of each attempt Coder's `ClearToolResults` was asked to compact for, which Coder's threshold is for."""
    models: list[str] = []
    compact_history = ClearToolResults.compact_history

    async def recording(
        self: ClearToolResults[object], ctx: RunContext[object], request: CompactionRequest
    ) -> CompactionResult | None:
        models.append(request.conversation_request.model.model_name)
        return await compact_history(self, ctx, request)

    monkeypatch.setattr(ClearToolResults, 'compact_history', recording)
    return models


def _lookup_then_answer(input_tokens: int, *, window: int | None, name: str = 'primary') -> FunctionModel:
    """A model that calls `lookup`, reporting `input_tokens`, then answers; its profile knows `window`, if given."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart('lookup', {})], usage=RequestUsage(input_tokens=input_tokens))
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(respond, model_name=name, profile=ModelProfile(context_window=window))


def _coder_agent(model: FunctionModel, workspace: Path, *capabilities: AbstractCapability[object]) -> Agent[object]:
    agent = Agent[object](
        model, capabilities=[LocalWorkspace(workspace), *capabilities, Coder[object](repo_context=False)]
    )

    @agent.tool_plain
    def lookup() -> str:
        return 'found'

    return agent


@pytest.mark.parametrize(
    ('window', 'input_tokens', 'compacts'),
    [
        pytest.param(None, 135_000, False, id='unknown-window-under-70%-of-200k'),
        pytest.param(None, 145_000, True, id='unknown-window-past-70%-of-200k'),
        pytest.param(100_000, 65_000, False, id='known-window-under-70%'),
        pytest.param(100_000, 75_000, True, id='known-window-past-70%'),
    ],
)
async def test_coder_compacts_past_70_percent_of_the_window_or_of_200k(
    tmp_path: Path, window: int | None, input_tokens: int, compacts: bool, cleared_for: list[str]
) -> None:
    """Coder compacts at 70% of the model's window, or of 200k for a model that doesn't know its own, without warning."""
    agent = _coder_agent(_lookup_then_answer(input_tokens, window=window), tmp_path)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = await agent.run('go')

    assert result.output == 'done'
    assert cleared_for == (['primary'] if compacts else [])


async def test_coder_measures_each_fallback_candidate_against_its_own_window(
    tmp_path: Path, cleared_for: list[str]
) -> None:
    """Under `ModelFallback`, a candidate without a window is measured against 200k, one with a window against it."""
    calls = 0

    def unknown(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[ToolCallPart('lookup', {})], usage=RequestUsage(input_tokens=75_000))
        raise ModelAPIError(model_name='unknown', message='rate limited')

    agent = _coder_agent(
        FunctionModel(unknown, model_name='unknown'),
        tmp_path,
        ModelFallback(_lookup_then_answer(0, window=100_000, name='known')),
    )

    result = await agent.run('go')

    assert result.output == 'done'
    # 75k is under 70% of 200k, the unknown model's stand-in window, and past 70% of the known model's 100k.
    assert cleared_for == ['known']


@pytest.mark.parametrize(
    'input_tokens',
    [
        pytest.param(60_000, id='past-the-users-threshold-only'),
        pytest.param(145_000, id='past-both-thresholds'),
    ],
)
async def test_coder_threshold_and_a_users_threshold_both_request(
    tmp_path: Path, input_tokens: int, cleared_for: list[str]
) -> None:
    """A `CompactionThreshold` next to Coder isn't combined with Coder's: either asks, and the attempt compacts once."""
    agent = _coder_agent(_lookup_then_answer(input_tokens, window=None), tmp_path, CompactionThreshold(tokens=50_000))

    result = await agent.run('go')

    assert result.output == 'done'
    assert cleared_for == ['primary']


@pytest.mark.parametrize(
    ('ask', 'summarizes'),
    [
        pytest.param(False, False, id='coders-threshold'),
        pytest.param(True, True, id='model-requested'),
    ],
)
async def test_coder_threshold_compacts_only_with_its_own_clear_tool_results(
    tmp_path: Path, ask: bool, summarizes: bool
) -> None:
    """Coder's 70% threshold is for its bundled `ClearToolResults`: with nothing to clear, a summarizer next to it
    isn't run. The model asking with `compact_context` is a request for any capability, so the summarizer serves it."""
    summaries: list[str] = []

    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        summaries.append('called')
        return ModelResponse(parts=[TextPart('Summary.')])

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            tool = 'compact_context' if ask else 'lookup'
            # Past 70% of the 200k Coder measures a model without a known window against.
            return ModelResponse(parts=[ToolCallPart(tool, {})], usage=RequestUsage(input_tokens=145_000))
        return ModelResponse(parts=[TextPart('done')])

    agent = _coder_agent(
        FunctionModel(respond),
        tmp_path,
        SummarizingCompaction[object](FunctionModel(summarize), keep_messages=1),
        CompactOnRequest[object](),
    )

    # An earlier turn long enough that a summary of it is smaller.
    earlier = [ModelRequest(parts=[UserPromptPart('earlier ' * 2_000)]), ModelResponse(parts=[TextPart('ok')])]
    result = await agent.run('go', message_history=earlier)

    assert result.output == 'done'
    assert summaries == (['called'] if summarizes else [])
    assert [record.handler for record in result.compactions] == (['summarizing'] if summarizes else [])
