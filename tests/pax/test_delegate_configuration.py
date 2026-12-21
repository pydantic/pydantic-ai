"""Configured model menus give Review an independent model and policy workspace."""

from __future__ import annotations

import io
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
from pydantic import JsonValue, ValidationError
from rich.console import Console

from pydantic_ai import Agent, RunContext
from pydantic_ai.exceptions import ModelQuotaExceededError, ModelRetry
from pydantic_ai.messages import (
    Authority,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    WindowsWorkspaceBackend,
    Workspace,
)
from pydantic_ai_harness.bubblewrap_sandbox import BubblewrapWorkspace
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.sub_agents import DelegationTasks, DelegationWorkspaceRequest, SubAgents
from pydantic_ai_pax import open_stock_agent
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin, CoderSettings, CoderSource
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.accounts import Account
from pydantic_ai_pax.models.chains import settings_model
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import ModelProvider, PluginHost
from pydantic_ai_pax.runtime.model_cooldowns import ModelCooldowns
from pydantic_ai_pax.runtime.session import ClampOversizedParts
from pydantic_ai_pax.runtime.tasks import review_workspace
from pydantic_ai_pax.ui.menus.model_picker import build_model_picker
from tests.pax.menu_script import make_context
from tests.pax.pretend_windows import pretend_windows


async def test_review_uses_stock_model_services(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved: list[str] = []
    settings: list[ModelSettings] = []

    async def child(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        settings.append(ModelSettings(**(info.model_settings or {})))
        yield 'reviewed'

    async def resolve(self: object, name: str) -> Model | str:
        resolved.append(name)
        return FunctionModel(stream_function=child, model_name=name)

    async def parent(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            yield 'parent done'
        else:
            yield {
                0: DeltaToolCall(
                    name='delegate_task', json_args='{"agent_name":"Review","model":"custom","task":"inspect"}'
                )
            }

    monkeypatch.setattr(ModelResolver, 'resolve', resolve)
    async with open_stock_agent(
        workspace=tmp_path,
        model=FunctionModel(stream_function=parent),
        plugin_settings={
            'coder': {
                'review_agent': True,
                'repo_context': False,
                'agent_folders': [],
                'skill_folders': [],
                'delegate_models': {'custom': {'model': 'fixture:gpt-6'}},
            }
        },
    ) as agent:
        result = await agent.run('inspect')
    assert result.output == 'parent done'
    assert resolved == ['fixture:gpt-6']
    assert settings[0].get('service_tier') == 'default'
    assert settings[0].get('openai_reasoning_effort') == 'medium'


@pytest.mark.parametrize('reference', ['fixture@work:light', 'chain:review-light'])
async def test_review_resolves_models_settings_and_policy_directory(tmp_path: Path, reference: str) -> None:
    candidate, policy = tmp_path / 'candidate', tmp_path / 'policy'
    candidate.mkdir()
    policy.mkdir()
    (candidate / 'AGENTS.md').write_text('CANDIDATE_POLICY_MUST_NOT_REACH_REVIEW')
    (policy / 'AGENTS.md').write_text('AUTHORITATIVE_POLICY')
    (policy / 'evidence.txt').write_text('immutable evidence')
    calls: list[tuple[str, str]] = []
    child_messages: list[ModelMessage] = []

    async def review(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        child_messages[:] = messages
        assert info.instructions is not None and 'AUTHORITATIVE_POLICY' in info.instructions
        assert 'CANDIDATE_POLICY_MUST_NOT_REACH_REVIEW' not in info.instructions
        tools = {tool.name for tool in info.function_tools}
        assert 'read_file' in tools
        assert not tools & {'shell', 'unsafe', 'delegate_task', 'run_code', 'ask_parent', 'write_file', 'edit_file'}
        assert info.model_settings is not None
        assert info.model_request_parameters.thinking == 'high'
        assert info.model_settings.get('temperature') == 0.25
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield {0: DeltaToolCall(name='read_file', json_args='{"path":"evidence.txt"}')}
        else:
            yield 'review complete'

    child = FunctionModel(stream_function=review, profile=ModelProfile(supports_thinking=True))
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='review-light', models=['fixture@work:light'])
    store.save_model_settings(reference, {'thinking': 'medium', 'temperature': 0.25})
    console = Console(file=io.StringIO())

    def on_account(name: str, profile: str) -> FunctionModel:
        calls.append((name, profile))
        return child

    provider = ModelProvider(prefix='fixture', resolve=lambda name: child, resolve_profile=on_account)
    resolver = ModelResolver(console=console, store=store, plugins=lambda: {'fixture': provider})
    from pydantic_ai_pax.cli.command_context import CommandContext

    context = CommandContext(
        settings=Settings(),
        store=store,
        apply_setting=lambda key, value: None,
        settings_model=lambda name: settings_model(store.chains(), name),
    )
    settings: dict[str, JsonValue] = {
        'repo_context': False,
        'skill_folders': [],
        'review_agent': True,
        'delegate_models': {'review-light': {'model': reference, 'settings': {'thinking': 'high'}}},
    }
    host = PluginHost[object](
        name='coder',
        console=console,
        settings=settings,
        directory=lambda: candidate,
        resolve_model=resolver.resolve,
        model_settings=context.model_settings,
    )
    plugin = CoderPlugin[object].from_host(host)

    def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'delegate_task',
                        {
                            'agent_name': 'Review',
                            'task': 'review supplied evidence',
                            'model': 'review-light',
                            'working_directory': '../policy',
                        },
                    )
                ]
            )
        return ModelResponse(parts=[TextPart('parent finished')])

    agent = Agent(FunctionModel(parent), deps_type=object, capabilities=plugin.get_capabilities())

    @agent.tool_plain
    def unsafe() -> str:
        raise AssertionError('Review must not inherit this tool')  # pragma: no cover

    async with DelegationTasks().opened() as owner:
        with owner.bind():
            # `policy` is outside the session's directory, so the operator names it for its `AGENTS.md` to stay
            # instructions in Review.
            workspace = AuthorityWorkspace(
                Workspace(LocalWorkspaceBackend(candidate)),
                authority={str(policy): 'operator'},
            )
            result = await agent.run('PRIVATE_PARENT_PROMPT', workspace=workspace)
        (record,) = owner.records.values()
        assert record.working_directory == str(policy)
        assert record.resumable is False and record.model == 'review-light'
        assert record.output == 'review complete'
    assert result.output == 'parent finished'
    assert calls and set(calls) == {('light', 'work')}
    assert all('PRIVATE_PARENT_PROMPT' not in str(message.parts) for message in child_messages)
    returns = [part for message in child_messages for part in message.parts if isinstance(part, ToolReturnPart)]
    assert 'immutable evidence' in str(returns[-1].content)


@pytest.mark.parametrize('name', ['self', 'Explore', 'Plan', 'disk-agent'])
async def test_directory_override_is_review_only(tmp_path: Path, name: str) -> None:
    ctx = RunContext(
        deps=object(), model=TestModel(), usage=RunUsage(), workspace=Workspace(LocalWorkspaceBackend(tmp_path))
    )
    with pytest.raises(ModelRetry, match='Only Review'):
        await review_workspace(ctx, DelegationWorkspaceRequest(agent_name=name, directory=str(tmp_path)))


@pytest.mark.parametrize('directory', ['', 'missing', 'file', 'bad\x00path'])
async def test_review_rejects_invalid_directories(tmp_path: Path, directory: str) -> None:
    (tmp_path / 'file').write_text('not a directory')
    ctx = RunContext(
        deps=object(), model=TestModel(), usage=RunUsage(), workspace=Workspace(LocalWorkspaceBackend(tmp_path))
    )
    with pytest.raises(ModelRetry, match='directory'):
        await review_workspace(ctx, DelegationWorkspaceRequest(agent_name='Review', directory=directory))


async def test_review_rejects_missing_parent_workspace_and_keeps_read_only(tmp_path: Path) -> None:
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage())
    with pytest.raises(ModelRetry, match='local parent workspace'):
        await review_workspace(ctx, DelegationWorkspaceRequest(agent_name='Review', directory=str(tmp_path)))
    ctx.workspace = ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)))
    assert await (
        await review_workspace(ctx, DelegationWorkspaceRequest(agent_name='Review', directory='.'))
    ).working_dir() == str(tmp_path)


async def test_review_keeps_a_windows_parents_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    picked = tmp_path / 'picked'
    picked.mkdir()
    pretend_windows(monkeypatch)
    ctx = RunContext(
        deps=object(),
        model=TestModel(),
        usage=RunUsage(),
        workspace=ReadOnlyWorkspace(Workspace(WindowsWorkspaceBackend(tmp_path))),
    )
    review = await review_workspace(ctx, DelegationWorkspaceRequest(agent_name='Review', directory=str(picked)))
    assert isinstance(review.backend, WindowsWorkspaceBackend)
    assert await review.working_dir() == str(picked)


@pytest.mark.parametrize('read_only', [False, True])
@pytest.mark.parametrize('authority', ['operator', 'user', 'none'])
async def test_review_workspace_has_at_most_the_parents_authority(
    tmp_path: Path, authority: Authority, read_only: bool
) -> None:
    """The model picks Review's directory, so its files carry no more authority than the parent's own."""
    project, picked = tmp_path / 'project', tmp_path / 'picked'
    project.mkdir()
    picked.mkdir()
    parent: Workspace = Workspace(LocalWorkspaceBackend(project))
    if authority != 'operator':
        parent = AuthorityWorkspace(parent, authority=authority)
    if read_only:
        parent = ReadOnlyWorkspace(parent)
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage(), workspace=parent)
    review = await review_workspace(ctx, DelegationWorkspaceRequest(agent_name='Review', directory=str(picked)))
    assert (await review.working_dir(), review.authority) == (str(picked), authority)


@pytest.mark.parametrize('read_only', [False, True])
async def test_review_rejects_sandbox_wrappers_over_local_backends(tmp_path: Path, read_only: bool) -> None:
    project, hidden = tmp_path / 'project', tmp_path / 'hidden'
    project.mkdir()
    hidden.mkdir()
    parent: Workspace = BubblewrapWorkspace(
        Workspace(LocalWorkspaceBackend(project)), bwrap_args=['--tmpfs', str(hidden)]
    )
    if read_only:
        parent = ReadOnlyWorkspace(parent)
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage(), workspace=parent)
    with pytest.raises(ModelRetry, match='policy wrappers'):
        await review_workspace(ctx, DelegationWorkspaceRequest(agent_name='Review', directory=str(hidden)))


@pytest.mark.parametrize('sub_agents', [False, True])
@pytest.mark.parametrize('menu', [False, True])
@pytest.mark.parametrize('review_agent', [False, True])
async def test_model_menu_and_review_are_independent(
    tmp_path: Path, sub_agents: bool, menu: bool, review_agent: bool
) -> None:
    settings: dict[str, JsonValue] = {
        'repo_context': False,
        'skill_folders': [],
        'sub_agents': sub_agents,
        'review_agent': review_agent,
        'delegate_models': {'custom': {'model': 'fixture:model'}} if menu else {},
    }
    host = PluginHost[object](name='coder', console=Console(file=io.StringIO()), settings=settings)

    def inspect(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        delegation = [tool for tool in info.function_tools if tool.name == 'delegate_task']
        assert bool(delegation) is sub_agents
        if delegation:
            properties = delegation[0].parameters_json_schema['properties']
            assert ('model' in properties) is menu
            assert ('working_directory' in properties) is review_agent
            assert info.instructions is not None
            assert ('- Review:' in info.instructions) is review_agent
        return ModelResponse(parts=[TextPart('checked')])

    agent = Agent(
        FunctionModel(inspect), deps_type=object, capabilities=CoderPlugin[object].from_host(host).get_capabilities()
    )
    await agent.run('inspect', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))


def test_delegate_menu_settings_validate_save_and_reset() -> None:
    host = PluginHost[object](name='coder', console=Console(file=io.StringIO()), settings={})
    source = CoderSource(host)
    row = next(row for row in source.rows() if row.key == 'sub_agent_models')
    assert source.current(row) == '{}'
    assert source.problem(row, '{"review-light":{"model":"chain:review-light","settings":{"thinking":"high"}}}') is None
    source.apply(row, '{"review-light":{"model":"chain:review-light","settings":{"thinking":"high"}}}')
    assert host.settings(CoderSettings).sub_agent_models['review-light'].model == 'chain:review-light'
    review = next(row for row in source.rows() if row.key == 'review_agent')
    assert source.current(review) == 'false'
    source.apply(review, 'true')
    source.reset(row)
    assert host.settings(CoderSettings).sub_agent_models == {}
    assert host.settings(CoderSettings).review_agent is True
    source.reset(review)
    assert host.settings(CoderSettings).review_agent is False
    for value in (
        '{"":{"model":"fixture:light"}}',
        '{"light":{"model":"unqualified"}}',
        '{"light":{"model":"fixture:"}}',
        '{"light":{"model":"fixture:light","settings":{"thinking":"invalid"}}}',
        '{"light":{"model":"fixture:light","settings":{"base_url":"https://gateway.example/v1"}}}',
        '{"light":{"model":"fixture:light","settings":{"api_key":"TEAM_KEY"}}}',
    ):
        assert source.problem(row, value) is not None
    both = (
        '{"light":{"model":"fixture:light","settings":{"base_url":"https://gateway.example/v1","api_key":"TEAM_KEY"}}}'
    )
    assert 'Set api_key and base_url in /model settings' in (source.problem(row, both) or '')
    with pytest.raises(ValidationError):
        CoderSettings.model_validate({'delegate_models': {'light': {'model': 'fixture:light', 'unexpected': True}}})


def test_settings_saved_under_the_old_names_still_load() -> None:
    """`delegate_models` and `session_recall` load as `sub_agent_models` and `conversation_search`, and save back under
    the old keys, which older builds read. Local settings validation: no model request, so no VCR."""
    settings = CoderSettings.model_validate(
        {'delegate_models': {'light': {'model': 'fixture:light'}}, 'session_recall': False}
    )
    assert settings.sub_agent_models['light'].model == 'fixture:light'
    assert settings.conversation_search is False
    assert {'sub_agent_models', 'conversation_search'} <= settings.model_fields_set
    assert settings.model_dump() == {'delegate_models': {'light': {'model': 'fixture:light'}}, 'session_recall': False}


async def test_plugin_host_model_defaults_without_session() -> None:
    host = PluginHost[object](name='standalone', console=Console(file=io.StringIO()), settings={})
    assert await host.resolve_model('test') == 'test'
    assert host.model_settings('test') is None


async def test_two_sessions_keep_their_delegate_models(tmp_path: Path) -> None:
    import anyio

    def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'delegate_task',
                        {
                            'agent_name': 'Review',
                            'task': 'inspect',
                            'model': 'review-light',
                        },
                    )
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    async def run(label: str) -> None:
        selected = TestModel(call_tools=[], custom_output_text=label)

        async def resolve(name: str) -> TestModel:
            assert name == 'fixture:light'
            return selected

        settings: dict[str, JsonValue] = {
            'repo_context': False,
            'skill_folders': [],
            'review_agent': True,
            'delegate_models': {'review-light': {'model': 'fixture:light'}},
        }
        host = PluginHost[object](
            name='coder', console=Console(file=io.StringIO()), settings=settings, resolve_model=resolve
        )
        agent = Agent(
            FunctionModel(parent), deps_type=object, capabilities=CoderPlugin[object].from_host(host).get_capabilities()
        )
        await agent.run('go', conversation_id=label, workspace=Workspace(LocalWorkspaceBackend(tmp_path)))

    async with DelegationTasks().opened() as owner:
        with owner.bind():
            async with anyio.create_task_group() as group:
                group.start_soon(run, 'first')
                group.start_soon(run, 'second')
        assert {record.conversation_id: record.output for record in owner.records.values()} == {
            'first': 'first',
            'second': 'second',
        }


def _saved_models_host(
    tmp_path: Path,
    saved: list[str],
    *,
    active: str | None,
    delegate_models: dict[str, JsonValue] | None = None,
    sub_agents: bool = True,
    setting: Callable[[str], JsonValue] | None = None,
) -> tuple[PluginHost[object], list[str]]:
    store = SettingsStore(tmp_path / 'config.db')
    for name in saved:
        store.add_model(name=name)
    resolved: list[str] = []

    async def resolve(name: str) -> Model | str:
        resolved.append(name)
        return TestModel(call_tools=[], custom_output_text=f'ran on {name}')

    async def default_model_name() -> str | None:
        return active

    settings: dict[str, JsonValue] = {
        'repo_context': False,
        'skill_folders': [],
        'agent_folders': [],
        'sub_agents': sub_agents,
    }
    if delegate_models is not None:
        settings['delegate_models'] = delegate_models
    host = PluginHost[object](
        name='coder',
        console=Console(file=io.StringIO()),
        settings=settings,
        settings_database=store.path,
        resolve_model=resolve,
        default_model_name=default_model_name,
        setting=setting,
    )
    return host, resolved


async def _stock_agent(host: PluginHost[object], parent: FunctionModel) -> Agent[object, str]:
    plugin = CoderPlugin[object].from_host(host)
    await plugin.prepare()
    return Agent(parent, deps_type=object, capabilities=plugin.get_capabilities())


async def test_delegation_offers_the_other_saved_models_by_their_model_names(tmp_path: Path) -> None:
    host, resolved = _saved_models_host(
        tmp_path, ['fixture:light', 'fixture:deep', 'chain:cheap'], active='fixture:deep'
    )
    schemas: list[JsonValue] = []
    tool_return: list[str] = []

    def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        delegation = next(tool for tool in info.function_tools if tool.name == 'delegate_task')
        schemas.append(delegation.parameters_json_schema['properties']['model'])
        assert info.instructions is not None and 'chain:cheap' in info.instructions
        if len(messages) == 1:
            args = {'agent_name': 'self', 'task': 'inspect', 'model': 'fixture:light'}
            return ModelResponse(parts=[ToolCallPart('delegate_task', args)])
        tool_return.extend(
            str(part.content) for message in messages for part in message.parts if isinstance(part, ToolReturnPart)
        )
        return ModelResponse(parts=[TextPart('done')])

    agent = await _stock_agent(host, FunctionModel(parent))
    async with DelegationTasks().opened() as owner:
        with owner.bind():
            await agent.run('go', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))
    assert resolved == ['fixture:light']
    assert any('ran on fixture:light' in text for text in tool_return)
    # Name order, the same on every run, so the schema (and the prompt cache) moves only when the saved models do.
    assert schemas[0] == schemas[-1]
    assert "'enum': ['chain:cheap', 'fixture:deep', 'fixture:light']" in str(schemas[0])


@pytest.mark.parametrize('saved', [[], ['fixture:only']])
async def test_delegation_keeps_inheriting_without_another_saved_model(tmp_path: Path, saved: list[str]) -> None:
    host, _ = _saved_models_host(tmp_path, saved, active='fixture:only')

    def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        delegation = next(tool for tool in info.function_tools if tool.name == 'delegate_task')
        assert 'model' not in delegation.parameters_json_schema['properties']
        return ModelResponse(parts=[TextPart('checked')])

    agent = await _stock_agent(host, FunctionModel(parent))
    await agent.run('inspect', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))


async def test_a_configured_menu_replaces_the_saved_models(tmp_path: Path) -> None:
    host, _ = _saved_models_host(
        tmp_path, ['fixture:light', 'fixture:deep'], active=None, delegate_models={'quick': {'model': 'fixture:light'}}
    )

    def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        delegation = next(tool for tool in info.function_tools if tool.name == 'delegate_task')
        assert 'quick' in str(delegation.parameters_json_schema['properties']['model'])
        assert 'fixture:deep' not in str(delegation.parameters_json_schema['properties']['model'])
        return ModelResponse(parts=[TextPart('checked')])

    agent = await _stock_agent(host, FunctionModel(parent))
    await agent.run('inspect', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))


@pytest.mark.parametrize('delegates_unprompted', [False, True])
async def test_saved_models_delegation_keeps_unprompted_delegation_rule(
    tmp_path: Path, delegates_unprompted: bool
) -> None:
    host, _ = _saved_models_host(tmp_path, ['fixture:light', 'fixture:deep'], active='fixture:deep')
    instructions: list[str] = []

    def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        delegation = next(tool for tool in info.function_tools if tool.name == 'delegate_task')
        assert 'model' in delegation.parameters_json_schema['properties']
        instructions.append(info.instructions or '')
        return ModelResponse(parts=[TextPart('checked')])

    model = FunctionModel(parent, profile=ModelProfile(delegates_unprompted=delegates_unprompted))
    agent = await _stock_agent(host, model)
    await agent.run('inspect', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))
    assert ("Don't spawn sub-agents with `delegate_task`" in instructions[0]) is delegates_unprompted


async def test_saved_models_filter_skips_invalid_rows(tmp_path: Path) -> None:
    # Invalid stored rows (empty, padded, control chars) are dropped rather than breaking `coder` load.
    host, _ = _saved_models_host(
        tmp_path,
        ['', '  padded  ', 'bad\x00name', 'fixture:light', 'fixture:deep'],
        active='fixture:deep',
        setting=lambda key: None,
    )

    def inspect(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        delegation = next(tool for tool in info.function_tools if tool.name == 'delegate_task')
        assert "'enum': ['fixture:deep', 'fixture:light']" in str(
            delegation.parameters_json_schema['properties']['model']
        )
        return ModelResponse(parts=[TextPart('checked')])

    agent = await _stock_agent(host, FunctionModel(inspect))
    await agent.run('inspect', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))


async def test_saved_models_uses_session_model_setting_over_default_model_name(tmp_path: Path) -> None:
    # When `setting('model')` names the only saved model (for example `pax -m fixture:only` with no saved override),
    # no model enum is added even if `default_model_name()` is `None`.
    host, _ = _saved_models_host(tmp_path, ['fixture:only'], active=None, setting=lambda key: 'fixture:only')

    def inspect(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        delegation = next(tool for tool in info.function_tools if tool.name == 'delegate_task')
        assert 'model' not in delegation.parameters_json_schema['properties']
        return ModelResponse(parts=[TextPart('checked')])

    agent = await _stock_agent(host, FunctionModel(inspect))
    await agent.run('inspect', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))


async def test_saved_models_do_not_enable_delegation_when_sub_agents_disabled(tmp_path: Path) -> None:
    host, _ = _saved_models_host(tmp_path, ['fixture:light', 'fixture:deep'], active='fixture:deep', sub_agents=False)

    def inspect(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert not any(tool.name == 'delegate_task' for tool in info.function_tools)
        return ModelResponse(parts=[TextPart('checked')])

    agent = await _stock_agent(host, FunctionModel(inspect))
    await agent.run('inspect', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))


@pytest.mark.parametrize('cache_notices', [True, False])
def test_delegates_clamp_oversized_parts(cache_notices: bool) -> None:
    """Not a VCR test: it pins the capabilities delegates share, and no request is sent."""
    settings: dict[str, JsonValue] = {
        'repo_context': False,
        'skill_folders': [],
        'sub_agents': True,
        'cache_notices': cache_notices,
    }
    host = PluginHost[None](name='coder', console=Console(file=io.StringIO()), settings=settings)
    capabilities = [cap for cap in CoderPlugin[None].from_host(host).get_capabilities() if not callable(cap)]
    (coder,) = [cap for cap in capabilities if isinstance(cap, Coder)]
    (delegation,) = [cap for cap in coder.capabilities if isinstance(cap, SubAgents)]
    assert any(isinstance(cap, ClampOversizedParts) for cap in delegation.shared_capabilities)


async def test_saved_models_expands_signed_in_provider_profiles_and_skips_signed_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Signed-in provider profiles expand bare saved models, keep already-qualified ones, and ignore signed-out profiles.

    Not a VCR test: inspects the `delegate_task` schema produced from local account and settings metadata.
    """
    host, _ = _saved_models_host(
        tmp_path,
        [
            'claude-code:claude-opus-5-5',
            'claude-code@work:claude-sonnet-4-5',
            'openai-codex:gpt-5.4',
        ],
        active='openai-codex:gpt-5.4',
    )

    def fake_accounts(_store: SettingsStore) -> list[Account]:
        return [
            Account(provider='claude-code', profile='work', label=None, plugin_login='claude', signed_in=True),
            Account(provider='claude-code', profile='expired', label=None, plugin_login='claude', signed_in=False),
            Account(provider='claude-code', profile=None, label=None, plugin_login='claude', signed_in=True),
        ]

    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.coder.configured_accounts', fake_accounts)
    enum_values: list[str] = []

    def inspect(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        delegation = next(tool for tool in info.function_tools if tool.name == 'delegate_task')
        enum_values.extend(delegation.parameters_json_schema['properties']['model']['enum'])
        return ModelResponse(parts=[TextPart('checked')])

    agent = await _stock_agent(host, FunctionModel(inspect))
    await agent.run('inspect', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))
    assert 'claude-code@work:claude-opus-5-5' in enum_values
    assert 'claude-code@work:claude-sonnet-4-5' in enum_values
    assert enum_values.count('claude-code@work:claude-sonnet-4-5') == 1
    assert 'claude-code@expired:claude-opus-5-5' not in enum_values


async def test_quota_cooldown_marks_picker_rejects_exhausted_aliases_and_persists_across_reload(
    tmp_path: Path,
) -> None:
    """Quota cooldowns persist across store reload, mark `/model`, reject exhausted models/aliases, and expire on reset.

    Not a VCR test: exercises local `ModelCooldowns`, `SettingsStore`, `build_model_picker`, and in-process delegation.
    """
    now = [10_000.0]
    context, _ = make_context(tmp_path)
    store = context.store
    store.add_model(name='openai-codex:gpt-5.4')
    store.add_model(name='anthropic:claude-opus-5-5')
    cooldowns = ModelCooldowns(store=store, clock=lambda: now[0])
    context.cooldowns = cooldowns

    # Non-quota errors, missing model IDs, and already-passed `resets_at` do not start a cooldown.
    assert cooldowns.record_error(None, RuntimeError('boom')) is None
    assert cooldowns.record_error('openai-codex:gpt-5.4', RuntimeError('boom')) is None
    past_err = ModelQuotaExceededError('openai-codex:gpt-5.4', 'usage limit reached', body={'resets_at': 9_000.0})
    assert cooldowns.record_error('openai-codex:gpt-5.4', past_err) is None
    assert cooldowns.remaining('openai-codex:gpt-5.4') is None

    # A future quota error persists to the store and shows in the `/model` picker; default fallback applies when no reset is given.
    quota_err = ModelQuotaExceededError('openai-codex:gpt-5.4', 'usage limit reached', body={'resets_in_seconds': 7200})
    assert cooldowns.record_error('openai-codex:gpt-5.4', quota_err) == pytest.approx(17_200.0)
    fallback_err = ModelQuotaExceededError('google:gemini-2.5-pro', 'usage limit reached')
    assert cooldowns.record_error('google:gemini-2.5-pro', fallback_err) == pytest.approx(10_900.0)
    assert cooldowns.active() == {
        'openai-codex:gpt-5.4': pytest.approx(7200.0),
        'google:gemini-2.5-pro': pytest.approx(900.0),
    }

    picker = build_model_picker(context, focus='openai-codex:gpt-5.4')
    assert picker.highlighted is not None
    assert 'quota exhausted, resets in 2 hours' in picker.highlighted.label

    # `bind_store` loads active entries and prunes already-expired ones; `clear` removes stored entries.
    store.save_model_cooldown('stale:model', 5_000.0)
    reloaded_cooldowns = ModelCooldowns(clock=lambda: now[0])
    reloaded_cooldowns.bind_store(store)
    reloaded_cooldowns.bind_store(store)
    assert reloaded_cooldowns.remaining('stale:model') is None
    assert reloaded_cooldowns.status_label('openai-codex:gpt-5.4') == 'quota exhausted, resets in 2 hours'
    reloaded_cooldowns.clear(None)
    reloaded_cooldowns.clear('google:gemini-2.5-pro')
    assert reloaded_cooldowns.remaining('google:gemini-2.5-pro') is None
    assert 'google:gemini-2.5-pro' not in store.model_cooldowns()

    resolved: list[str] = []

    async def resolve(name: str) -> Model | str:
        resolved.append(name)
        return TestModel(call_tools=[], custom_output_text=f'ran on {name}')

    host = PluginHost[object](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={
            'repo_context': False,
            'skill_folders': [],
            'agent_folders': [],
            'sub_agents': True,
            'delegate_models': {
                'fast': {'model': 'openai-codex:gpt-5.4'},
                'safe': {'model': 'anthropic:claude-opus-5-5'},
            },
        },
        settings_database=store.path,
        resolve_model=resolve,
        default_model_name=lambda: _async_val('anthropic:claude-opus-5-5'),
        model_cooldowns=reloaded_cooldowns,
    )

    seen_instructions: list[str] = []
    tool_outputs: list[str] = []

    def parent_for_aliases(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_instructions.append(info.instructions or '')
        returns = [str(part.content) for m in messages for part in m.parts if isinstance(part, ToolReturnPart)]
        tool_outputs[:] = returns
        if not returns:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 't1', 'model': 'fast'})]
            )
        if len(returns) == 1:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 't2', 'model': 'safe'})]
            )
        return ModelResponse(parts=[TextPart('done')])

    agent = await _stock_agent(host, FunctionModel(parent_for_aliases))
    async with DelegationTasks().opened() as owner:
        with owner.bind():
            result = await agent.run('go', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))
    assert result.output == 'done'
    assert any('- `fast` (quota exhausted, resets in 2 hours)' in instr for instr in seen_instructions)
    assert any(
        "Model 'openai-codex:gpt-5.4' is unavailable" in msg and 'Try one of: safe.' in msg for msg in tool_outputs
    )
    assert resolved == ['anthropic:claude-opus-5-5']

    # Once the clock advances past `resets_at`, both `remaining()` and `active()` prune expired rows from the store.
    reloaded_cooldowns.record_error(
        'extra:model', ModelQuotaExceededError('extra:model', 'limit', body={'resets_in_seconds': 100})
    )
    now[0] = 20_000.0
    assert reloaded_cooldowns.remaining('extra:model') is None
    assert reloaded_cooldowns.active() == {}
    assert store.model_cooldowns() == {}
    # Also exercise `active()` with a non-expired model remaining in memory.
    reloaded_cooldowns.record_error(
        'extra:model', ModelQuotaExceededError('extra:model', 'limit', body={'resets_in_seconds': 100})
    )
    assert reloaded_cooldowns.active() == {'extra:model': pytest.approx(100.0)}
    reloaded_cooldowns.clear('extra:model')

    # Also exercise expiry on an in-memory `ModelCooldowns` without a backing store.
    memory_clock = [100.0]
    memory_only = ModelCooldowns(clock=lambda: memory_clock[0])
    memory_only.record_error('a:m', ModelQuotaExceededError('a:m', 'limit', body={'resets_in_seconds': 10}))
    memory_only.record_error('b:m', ModelQuotaExceededError('b:m', 'limit', body={'resets_in_seconds': 10}))
    memory_clock[0] = 200.0
    assert memory_only.remaining('a:m') is None
    assert memory_only.active() == {}

    def parent_after_reset(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 't3', 'model': 'fast'})]
            )
        return ModelResponse(parts=[TextPart('recovered')])

    agent_after = await _stock_agent(host, FunctionModel(parent_after_reset))
    async with DelegationTasks().opened() as owner:
        with owner.bind():
            after = await agent_after.run('go again', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))
    assert after.output == 'recovered'
    assert resolved == ['anthropic:claude-opus-5-5', 'openai-codex:gpt-5.4']


async def _async_val(value: str) -> str:
    return value
