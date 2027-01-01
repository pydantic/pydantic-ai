"""Named folder selection, compatibility, and the opt-in `report_stale_files` setting of Pax's Coder wrapper."""

import io
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import anyio
import pytest
from pydantic import JsonValue, ValidationError
from rich.console import Console
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, Egress, EgressProxy, LocalWorkspace
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.network import Network
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage, UsageLimits
from pydantic_ai_harness.coder import MAX_IMAGE_SIDE, Coder
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.report_stale_files import ReportStaleFiles, StaleFilesState
from pydantic_ai_harness.sub_agents import SubAgents
from pydantic_ai_harness.wrap_up_at_limits import WrapUpAtLimits, WrapUpPart, wrapped_up_by
from pydantic_ai_pax import Session
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin, CoderSettings, CoderSource, DelegateModel
from pydantic_ai_pax.builtin_plugins.compaction import CompactionPlugin
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, SessionStart, collect
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.tasks import specialists
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu, run_flow_async
from tests.pax.dialog_script import Back, ScriptedDialogs, Type
from tests.pax.menu_script import Script, pick, typed


def test_named_folders_and_explicit_paths_preserve_precedence() -> None:
    settings = CoderSettings(agent_folders=['agents', 'global', './custom', '~/other', '/shared', 'agents'])
    assert settings.folders(home=Path('/home/tester')) == [
        '.agents/agents',
        '.claude/agents',
        '.codex/agents',
        '.agents/global',
        '.claude/global',
        '.codex/global',
        './custom',
        '/home/tester/other',
        '/shared',
        '/home/tester/.agents/agents',
        '/home/tester/.claude/agents',
        '/home/tester/.codex/agents',
        '/home/tester/.agents/global',
        '/home/tester/.claude/global',
        '/home/tester/.codex/global',
    ]
    assert CoderSettings().folders(home=Path('/home/tester')) == []


@pytest.mark.parametrize('value', ['', ' ', ' global', 'global ', 'bad\x00path'])
def test_reject_invalid_folder_selections(value: str) -> None:
    with pytest.raises(ValidationError, match='Agent folders'):
        CoderSettings(agent_folders=[value])


def coder_host(*, terminal: bool = False, **settings: JsonValue) -> PluginHost[object]:
    console = Console(file=io.StringIO(), force_terminal=terminal)
    return PluginHost(name='coder', console=console, settings=dict(settings))


def test_settings_source_validates_saves_and_resets() -> None:
    host = coder_host(sub_agents=False, instructions='Keep this guidance.')
    source = CoderSource(host)
    (
        unrestricted,
        sub_agents,
        _task_control,
        folders,
        _skill_folders,
        skills,
        _sub_agent_models,
        _review_agent,
        _verify,
        conversation_search,
        _cache,
        stale,
        _instructions,
    ) = source.rows()
    assert source.current(conversation_search) == 'true'
    assert (source.current(skills), skills.display(source.current(skills))) == ('[]', 'All on')
    assert source.current(unrestricted) == 'false'
    assert source.apply(unrestricted, 'true') == 'Saved Unrestricted filesystem.'
    assert host.settings(CoderSettings).unrestricted_filesystem is True
    assert source.current(sub_agents) == 'false'
    assert source.current(folders) == '[]'
    assert source.problem(folders, '["agents", " bad"]') is not None
    assert source.problem(folders, 'not json') is not None
    assert source.problem(folders, '["agents", "global"]') is None
    assert source.apply(folders, '["agents", "global"]') == 'Saved Agent folders.'
    assert source.apply(sub_agents, 'true') == 'Saved Sub-agents.'
    saved = host.settings(CoderSettings)
    assert saved.agent_folders == ['agents', 'global']
    assert saved.sub_agents is True
    assert saved.instructions == 'Keep this guidance.'
    assert source.reset(folders) == 'Reset Agent folders.'
    assert host.settings(CoderSettings).agent_folders == []
    assert source.reset(folders) == 'Reset Agent folders.'
    assert (stale.label, source.current(stale)) == ('Stale file notices', 'false')
    assert source.apply(stale, 'true') == 'Saved Stale file notices.'
    assert host.settings(CoderSettings).report_stale_files is True


def test_menu_edits_save_only_chosen_settings() -> None:
    saved: list[dict[str, JsonValue]] = []
    host = PluginHost[object](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={'unrestricted_filesystem': True, 'sub_agents': True},
        save_settings=saved.append,
    )
    source = CoderSource(host)
    source.apply(source.rows()[1], 'false')
    assert saved[-1] == {'unrestricted_filesystem': True, 'sub_agents': False}
    source.reset(source.rows()[1])
    assert saved[-1] == {'unrestricted_filesystem': True}


async def test_enter_on_skill_folders_turned_off_keeps_them_off() -> None:
    """The editor opens holding `[]`, so Enter keeps skills off."""
    saved: list[dict[str, JsonValue]] = []
    host = PluginHost[object](
        name='coder', console=Console(file=io.StringIO()), settings={'skill_folders': []}, save_settings=saved.append
    )
    menu = FieldMenu(CoderSource(host))
    skill_folders = menu.row_for('skill_folders')
    assert skill_folders is not None
    editor = menu.build_editor(skill_folders)
    assert (editor.text, editor._placeholder) == (  # pyright: ignore[reportPrivateUsage]
        '[]',
        'empty resets to ["~/.agents/skills", "~/.claude/skills", ".agents/skills", ".claude/skills"]',
    )
    script = Script(
        lists=[pick('skill_folders'), pick('skill_folders'), MenuResult(cancelled=True)],
        choices=[],
        texts=[typed('[]'), typed('')],
    )
    assert await run_flow_async(menu, script.runners) == ['Reset Skill folders.']
    assert saved == [{}]
    assert menu.initial(skill_folders) == '', 'a setting at its default opens empty'


async def test_configure_outside_a_terminal_explains_how(monkeypatch: pytest.MonkeyPatch) -> None:
    assert 'from a terminal' in await CoderPlugin[object].from_host(coder_host()).configure()


@pytest.mark.parametrize(
    ('script', 'shown', 'saves'),
    [
        (
            Script(
                [pick('agent_folders'), pick('sub_agents'), MenuResult(cancelled=True)],
                [pick('name'), pick('close'), pick('false')],
                [typed('agents')],
            ),
            'Agent folder saved.\nSaved Sub-agents.',
            [{'agent_folders': ['agents']}, {'agent_folders': ['agents'], 'sub_agents': False}],
        ),
        (Script([MenuResult(cancelled=True)], [], []), 'Coder settings: nothing changed.', []),
    ],
)
async def test_configure_shows_the_declared_menu_in_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: Script, shown: str, saves: list[dict[str, JsonValue]]
) -> None:
    """The **Agent folders** row opens the folder list through the terminal's dialogs; other rows edit a value."""
    monkeypatch.chdir(tmp_path)
    saved: list[dict[str, JsonValue]] = []
    host = PluginHost[object](
        name='coder', console=Console(file=io.StringIO(), force_terminal=True), settings={}, save_settings=saved.append
    )
    monkeypatch.setattr(dialogs, 'RUNNERS', script.runners)
    assert await CoderPlugin[object].from_host(host).configure() == shown
    assert saved == saves


@pytest.mark.parametrize('unrestricted', [False, True])
async def test_unrestricted_filesystem_setting_controls_paths_outside_the_project(
    tmp_path: Path, unrestricted: bool
) -> None:
    project, outside = tmp_path / 'project', tmp_path / 'outside.txt'
    project.mkdir()
    outside.write_text('reachable-content')
    settings: dict[str, JsonValue] = {
        'unrestricted_filesystem': unrestricted,
        'repo_context': False,
        'sub_agents': False,
    }
    host = PluginHost[None](name='coder', console=Console(file=io.StringIO()), settings=settings)
    plugin = CoderPlugin[None].from_host(host)
    await plugin.prepare()
    loaded = collect(plugin)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('read_file', {'path': str(outside)})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(respond), deps_type=type(None))
    result = await agent.run('read it', capabilities=[*loaded.capabilities, LocalWorkspace(project)])
    returns = [
        str(part.content)
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert any('reachable-content' in content for content in returns) is unrestricted


@pytest.mark.parametrize('factory', ['pydantic_ai_harness:Coder', 'pydantic_ai_harness.coder:Coder'])
@pytest.mark.parametrize('folders', [[], ['agents', 'global']])
async def test_old_coder_declarations_load_without_rewriting_preferences(
    tmp_path: Path, factory: str, folders: list[str]
) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    settings: dict[str, JsonValue] = {'repo_context': False, 'sub_agents': True, 'instructions': 'Keep this guidance.'}
    if folders:
        settings['agent_folders'] = cast(JsonValue, folders)
    declaration = PluginSettings(id='coder', factory=factory, settings=settings)
    store.save_plugin(declaration)
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )
    await loader.load_all()
    coder, *_skills = loader.capabilities()
    assert isinstance(coder, Coder)
    (delegation,) = [
        capability for capability in cast(Coder[None], coder).capabilities if isinstance(capability, SubAgents)
    ]
    assert delegation.agent_folders == (CoderSettings(agent_folders=folders).folders(home=Path.home()) or None)
    assert delegation.untrusted_agents == 'ask'
    assert store.plugins() == [declaration]
    await loader.unload('coder')


async def test_coder_and_compaction_plugins_wrap_up_instead_of_summarizing_with_the_penultimate_request(
    tmp_path: Path,
) -> None:
    # Compaction runs after `WrapUpAtLimits` decided the request isn't the last. A summary there would spend the
    # request the run needs to wrap up, so the summary is declined (the chain truncates instead), and the run wraps
    # up at its third and last request.
    coder_plugin = CoderPlugin[None].from_host(
        PluginHost[None](
            name='coder',
            console=Console(file=io.StringIO()),
            settings={'repo_context': False, 'sub_agents': False, 'skill_folders': []},
        )
    )
    await coder_plugin.prepare()
    compaction_plugin = CompactionPlugin.from_host(
        PluginHost[None](
            name='compaction',
            console=Console(file=io.StringIO()),
            settings={'strategy': 'summarization', 'threshold_tokens': 1, 'protected_tokens': 0},
        )
    )
    await compaction_plugin.prepare()
    capabilities = [
        *collect(coder_plugin).capabilities,
        *collect(compaction_plugin).capabilities,
        LocalWorkspace(tmp_path),
    ]

    def summarize(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError('summarized with the penultimate request')  # pragma: no cover

    async def respond_streamed(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (info.model_settings or {}).get('tool_choice') == 'none':
            yield 'wrapped up after compaction'
            return
        step = sum(isinstance(message, ModelResponse) for message in messages)
        yield {0: DeltaToolCall('write_file', json.dumps({'path': f'{step}.txt', 'content': 'x' * 200}))}

    agent = Agent(
        FunctionModel(summarize, stream_function=respond_streamed), deps_type=type(None), capabilities=capabilities
    )
    result = await agent.run('go', usage_limits=UsageLimits(request_limit=3))

    assert result.output == 'wrapped up after compaction'
    assert result.usage.requests == 3
    assert wrapped_up_by(result.new_messages()) == 'request_limit'


async def test_coder_plugin_combines_with_plain_wrap_up_at_limits(tmp_path: Path) -> None:
    coder_plugin = CoderPlugin[None].from_host(
        PluginHost[None](
            name='coder',
            console=Console(file=io.StringIO()),
            settings={'repo_context': False, 'sub_agents': False, 'skill_folders': []},
        )
    )
    await coder_plugin.prepare()
    capabilities = [
        *collect(coder_plugin).capabilities,
        WrapUpAtLimits[None](prompt='Custom wrap up.'),
        LocalWorkspace(tmp_path),
    ]
    agent = Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=capabilities)

    combined = await agent.run('go', usage_limits=UsageLimits(request_limit=1))
    combined_parts = [
        part
        for msg in combined.new_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, WrapUpPart)
    ]
    assert [(part.content, part.limit) for part in combined_parts] == [('Custom wrap up.', 'request_limit')]

    overridden = await agent.run(
        'go',
        capabilities=[WrapUpAtLimits[None](prompt='Run override.')],
        usage_limits=UsageLimits(request_limit=1),
    )
    overridden_parts = [
        part
        for msg in overridden.new_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, WrapUpPart)
    ]
    assert [(part.content, part.limit) for part in overridden_parts] == [('Run override.', 'request_limit')]


CHANGED = 'Changed:\n- `notes.txt`'


def coder_capabilities(**settings: JsonValue) -> list[AgentCapability[None]]:
    """What the `coder` plugin binds with `settings`, without skills or delegation."""
    host = PluginHost[None](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={'repo_context': False, 'sub_agents': False, 'skill_folders': [], **settings},
    )
    return list(collect(CoderPlugin[None].from_host(host)).capabilities)


def notices(messages: list[ModelMessage]) -> list[list[str | None]]:
    """The stale-file statements each model request carried, one list per request: `None` for a withdrawal."""
    requests: list[list[str | None]] = [[]]
    for message in messages:
        if isinstance(message, ModelResponse):
            requests.append([])
        else:
            requests[-1].extend(part.text for part in message.parts if isinstance(part, StaleFilesState))
    return requests[:-1]


def reads_then_answers(call: ToolCallPart) -> FunctionModel:
    """A model that makes `call` at the start of each prompt, then answers."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if any(isinstance(part, UserPromptPart) for part in messages[-1].parts):
            yield {0: DeltaToolCall(name=call.tool_name, json_args=call.args_as_json_str())}
        else:
            yield 'done'

    return FunctionModel(stream_function=stream)


def test_report_stale_files_is_off_by_default() -> None:
    assert CoderSettings().report_stale_files is False
    assert not any(isinstance(capability, ReportStaleFiles) for capability in coder_capabilities())
    on = coder_capabilities(report_stale_files=True)
    assert sum(isinstance(capability, ReportStaleFiles) for capability in on) == 1


@pytest.mark.parametrize('enabled', [False, True])
async def test_a_stale_file_edited_between_prompts_is_named_on_the_next_request(tmp_path: Path, enabled: bool) -> None:
    """The user edits a file the model read; the next prompt's request says so, only with the setting on."""
    notes = tmp_path / 'notes.txt'
    notes.write_text('first draft\n')
    session = Session(
        create_stock_agent(reads_then_answers(ToolCallPart('read_file', {'path': 'notes.txt'}))),
        deps=None,
        workspace=tmp_path,
        plugins=coder_capabilities(report_stale_files=enabled),
    )
    await session.prompt('read the notes')
    notes.write_text('edited by the user\n')
    await session.prompt('and now?')
    # Each prompt makes a request that reads and one that answers. On the second prompt, the re-read withdraws the
    # statement, which reaches the model in the user turn, so the model reads once more before it answers.
    assert notices(session.messages) == ([[], [], [CHANGED], [None], []] if enabled else [[], [], [], []])


async def test_a_stale_file_edited_during_a_run_is_named_until_read_again(tmp_path: Path) -> None:
    notes = tmp_path / 'notes.txt'
    notes.write_text('first draft\n')
    read = {0: DeltaToolCall(name='read_file', json_args=json.dumps({'path': 'notes.txt'}))}

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        if answered == 1:
            # The user edits the file while the model works on something else.
            await anyio.Path(notes).write_text('edited by the user\n')
            yield {0: DeltaToolCall(name='list_files', json_args='{}')}
        elif answered in (0, 2):
            yield read
        else:
            yield 'done'

    session = Session(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        workspace=tmp_path,
        plugins=coder_capabilities(report_stale_files=True),
    )
    await session.prompt('read the notes')
    assert notices(session.messages) == [[], [], [CHANGED], [None]]


async def test_stale_file_reads_inside_run_code_are_recorded(tmp_path: Path) -> None:
    """With code mode, `read_file` called from `run_code` is recorded like a direct call."""
    pytest.importorskip('pydantic_monty')
    from pydantic_ai_pax.runtime.speculation import SpeculationCounters
    from pydantic_ai_pax.runtime.speculative_mode import speculative_capabilities

    notes = tmp_path / 'notes.txt'
    notes.write_text('first draft\n')
    capabilities = coder_capabilities(report_stale_files=True)
    model = reads_then_answers(ToolCallPart('run_code', {'code': 'await read_file(path="notes.txt")'}))
    session = Session(
        create_stock_agent(model),
        deps=None,
        workspace=tmp_path,
        plugins=[*capabilities, *speculative_capabilities(SpeculationCounters(), capabilities, speculate=False)],
    )
    await session.prompt('read the notes')
    notes.write_text('edited by the user\n')
    await session.prompt('and now?')
    assert notices(session.messages) == [[], [], [CHANGED], [None], []]


def test_a_delegate_model_saves_only_the_fields_chosen() -> None:
    assert DelegateModel(model='openai:gpt-5', description='Fast').model_dump() == {
        'model': 'openai:gpt-5',
        'description': 'Fast',
    }


@dataclass
class _ReportedInput(AbstractCapability[None]):
    """Has the responses report these input tokens in turn, as a provider would."""

    tokens: list[int]

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        response.usage = RequestUsage(input_tokens=self.tokens.pop(0) if self.tokens else 0)
        return response


async def test_coder_plugin_threshold_leaves_the_compaction_plugins_summary_to_its_own_threshold(
    tmp_path: Path,
) -> None:
    """Coder's 70% threshold is for its own `ClearToolResults`; the compaction plugin's summary waits for its 85%."""
    coder_plugin = CoderPlugin[None].from_host(
        PluginHost[None](
            name='coder',
            console=Console(file=io.StringIO()),
            settings={'repo_context': False, 'sub_agents': False, 'skill_folders': []},
        )
    )
    await coder_plugin.prepare()
    compaction_plugin = CompactionPlugin.from_host(
        PluginHost[None](
            name='compaction',
            console=Console(file=io.StringIO()),
            settings={'strategy': 'summarization', 'protected_tokens': 0},
        )
    )
    await compaction_plugin.prepare()
    responses = 0
    summarized_after: list[int] = []

    def summarize(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        summarized_after.append(responses)
        return ModelResponse(parts=[TextPart('Summary.')])

    async def respond_streamed(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal responses
        responses += 1
        if responses == 3:
            yield 'done'
            return
        yield {0: DeltaToolCall('write_file', json.dumps({'path': f'{responses}.txt', 'content': 'x'}))}

    agent = Agent(
        FunctionModel(summarize, stream_function=respond_streamed, profile=ModelProfile(context_window=100_000)),
        deps_type=type(None),
        capabilities=[
            *collect(coder_plugin).capabilities,
            *collect(compaction_plugin).capabilities,
            LocalWorkspace(tmp_path),
            # Past Coder's 70% after the first response, and past the compaction plugin's 85% after the second.
            _ReportedInput([75_000, 90_000]),
        ],
    )
    result = await agent.run('go')

    assert result.output == 'done'
    assert summarized_after == [2]


def test_menu_rows_cover_every_setting() -> None:
    keys = {row.key for row in CoderSource(coder_host()).rows()}
    assert keys == CoderSettings.model_fields.keys() - {'workspace', 'repo_context'}


async def test_reset_restores_the_shipped_defaults(tmp_path: Path) -> None:
    (shipped,) = [plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder']
    loader: PluginLoader[None] = PluginLoader(
        store=SettingsStore(tmp_path / 'config.db'),
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(shipped,),
        project=(shipped.model_copy(update={'settings': {**shipped.settings, 'agent_folders': ['repo']}}),),
    )
    await loader.load_all()
    menu = loader.settings_menu('coder')
    assert menu is not None
    source = menu.source
    assert source.current(next(row for row in source.rows() if row.key == 'agent_folders')) == '["repo"]', (
        "the repository's declaration is the one loaded"
    )
    rows = {row.key: row for row in source.rows()}
    for key, edited in (('unrestricted_filesystem', 'false'), ('agent_folders', '[]'), ('sub_agents', 'true')):
        row = rows[key]
        shipped_value = json.dumps(shipped.settings[key])
        assert row.default == shipped_value
        source.apply(row, edited)
        source.reset(row)
        assert source.current(row) == shipped_value
    await loader.unload('coder')


def test_review_downsizes_images_like_the_other_specialists() -> None:
    plugin = CoderPlugin[object].from_host(coder_host(review_agent=True, skill_folders=[]))
    coder, *_ = plugin.get_capabilities()
    assert isinstance(coder, Coder)
    capabilities = cast(Coder[object], coder).capabilities
    (delegation,) = [capability for capability in capabilities if isinstance(capability, SubAgents)]
    (review,) = delegation.agents
    (file_system,) = [c for c in review.agent.root_capability.capabilities if isinstance(c, FileSystem)]
    assert file_system.max_image_side == MAX_IMAGE_SIDE


async def test_pax_specialists_and_review_inherit_parent_egress(tmp_path: Path) -> None:
    """Pax's built-in `Explore`, `Plan`, and `Review` sub-agents inherit the parent run's `Egress` proxy."""
    plugin = CoderPlugin[object].from_host(coder_host(review_agent=True, skill_folders=[]))
    coder, *_ = plugin.get_capabilities()
    assert isinstance(coder, Coder)
    capabilities = cast(Coder[object], coder).capabilities
    (delegation,) = [capability for capability in capabilities if isinstance(capability, SubAgents)]
    (review,) = delegation.agents
    built_ins = [*specialists().values(), review]
    names = [sub_agent.resolved_name for sub_agent in built_ins]
    assert names == ['Explore', 'Plan', 'Review']

    seen_networks: list[Network] = []

    class _RecordNetwork(AbstractCapability[object]):
        async def before_run(self, ctx: RunContext[object]) -> None:
            seen_networks.append(ctx.network)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(m, ModelRequest) and any(isinstance(p, ToolReturnPart) for p in m.parts) for m in messages):
            return ModelResponse(parts=[TextPart('done')])
        if not any(tool.name == 'delegate_task' for tool in info.function_tools):
            return ModelResponse(parts=[TextPart('ok')])
        return ModelResponse(
            parts=[ToolCallPart('delegate_task', {'agent_name': name, 'task': 'check'}) for name in names]
        )

    async def stream_respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'ok'

    proxy = EgressProxy('http://127.0.0.1:4750')
    agent = Agent(
        FunctionModel(respond, stream_function=stream_respond),
        deps_type=object,
        capabilities=[
            Egress(proxy),
            LocalWorkspace[object](tmp_path),
            SubAgents[object](agents=built_ins, agent_folders=None, shared_capabilities=[_RecordNetwork()]),
        ],
    )
    result = await agent.run('go')

    assert result.output == 'done'
    all_parts = [part for msg in result.all_messages() for part in msg.parts]
    tool_returns = [part for part in all_parts if isinstance(part, ToolReturnPart)]
    assert [(part.tool_name, part.outcome) for part in tool_returns] == [('delegate_task', 'success')] * 3
    assert seen_networks == [Network(proxy=proxy)] * 3


async def test_instructions_are_edited_over_several_lines() -> None:
    host = coder_host(instructions='Keep it short.')
    menu = CoderPlugin[object].from_host(host).settings_menu()
    assert menu is not None
    edit = menu.actions['instructions']
    guidance = 'Run the tests.\nThen run the linter.'
    asked = ScriptedDialogs([Type(text=guidance)])
    assert await edit(asked) == ['Saved Instructions.']
    (shown,) = asked.asked
    assert (shown.kind, shown.initial, shown.multiline) == ('text', 'Keep it short.', True)
    assert host.settings(CoderSettings).instructions == guidance, 'several lines round-trip unchanged'
    [row] = [row for row in menu.source.rows() if row.key == 'instructions']
    assert menu.source.current(row) == 'Run the tests. …'
    unchanged = ScriptedDialogs([Type(text=guidance)])
    assert await edit(unchanged) == [] and unchanged.asked[0].initial == guidance
    assert await edit(ScriptedDialogs([Back()])) == []
    assert await edit(ScriptedDialogs([Type(text='')])) == ['Reset Instructions.']
    assert host.settings(CoderSettings).instructions is None
    fresh = ScriptedDialogs([Type(text='Be brief.')])
    assert await edit(fresh) == ['Saved Instructions.']
    assert fresh.asked[0].initial == '', 'unset instructions open an empty editor'


async def test_another_factory_under_the_coder_id_gets_no_built_in_defaults(tmp_path: Path) -> None:
    (shipped,) = [plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder']
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(PluginSettings(id='coder', factory='pydantic_ai_pax.builtin_plugins.repo_context'))
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(shipped,),
    )
    await loader.load_all()
    (entry,) = loader.entries()
    assert entry.loaded is not None and entry.declaration.factory != shipped.factory
    assert entry.loaded.host.default_settings == {}
    await loader.unload('coder')
