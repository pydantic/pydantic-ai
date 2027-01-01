"""Configured model menus give Review an independent model and policy workspace."""

from __future__ import annotations

import io
import sqlite3
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
from pydantic import JsonValue, ValidationError
from rich.console import Console

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.exceptions import ModelQuotaExceededError, ModelRetry, UserError
from pydantic_ai.messages import Authority, ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model, ModelRequestContext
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
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin, CoderSettings, CoderSource
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import SETTING_FIELDS, AccountSettings, PluginSettings, Settings, api_keys, credential_store
from pydantic_ai_pax.config.api_keys import KeyReference
from pydantic_ai_pax.config.settings_store import SettingsStore, StoredAccount
from pydantic_ai_pax.models import compatible, key_profiles, openrouter
from pydantic_ai_pax.models.chains import settings_model
from pydantic_ai_pax.models.connections import save_token_connection
from pydantic_ai_pax.models.resolver import ModelResolver, fallback_model, model_has_credentials
from pydantic_ai_pax.plugins import ModelProvider, NoSettings, Plugin, PluginHost, SessionStart
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.runtime.model_cooldowns import CooldownModel, ModelCooldowns
from pydantic_ai_pax.runtime.session import (
    ClampOversizedParts,
    InheritedSelectionFallback,
    ModelDefaults,
    RetryOversizedParts,
    Session,
    SessionModels,
)
from pydantic_ai_pax.runtime.tasks import review_workspace, specialists
from pydantic_ai_pax.ui.menus.model_picker import build_model_picker
from tests.pax.menu_script import make_context, preview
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
    assert await host.expand_model('test') == ('test',)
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
        if name.startswith('chain:'):
            store.save_chain(name=name.removeprefix('chain:'), models=['fixture:light', 'fixture:deep'])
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
    assert any(isinstance(cap, RetryOversizedParts) for cap in delegation.shared_capabilities)


async def test_delegation_hides_saved_models_for_signed_out_accounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saved models whose subscription, connection, profile, `/keys` entry or chain member lacks credentials are omitted.

    Not a VCR test: exercises local `FunctionModel` tool-schema assembly and saved-model filtering against an
    isolated settings database and credential store without making provider requests.
    """
    monkeypatch.delenv('GITHUB_COPILOT_API_KEY', raising=False)
    monkeypatch.delenv('GITHUB_COPILOT_API_TOKEN', raising=False)
    monkeypatch.delenv('COPILOT_GITHUB_TOKEN', raising=False)
    credential_store.save_credentials(account='openai-codex@signed-in', value='tok')
    credential_store.save_credentials(account='openai-codex@backup', value='tok')

    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='dead', models=['openai-codex:gpt-unavailable', 'github-copilot:claude-sonnet-4'])
    store.save_chain(name='mixed', models=['openai-codex:gpt-unavailable', 'openai-codex@signed-in:gpt-ok'])
    store.save_chain(name='live', models=['openai-codex@signed-in:gpt-ok', 'openai-codex@backup:gpt-ok'])
    api_keys.save_key(name='WORK_KEY', value='work')
    api_keys.save_key(name='OR_KEY', value='or')
    store.save_model_settings('openai@work:gpt-keyed', {'api_key': 'WORK_KEY'})
    store.save_model_settings('openai@work:gpt-stale-key', {'api_key': 'DELETED_KEY'})
    store.save_model_settings('openrouter:keyed-conn', {'api_key': 'OR_KEY'})
    store.save_model_settings('openai-compatible:keyed-no-conn', {'api_key': 'OR_KEY'})
    store.save_model_settings('openai-compatible:keyed-url', {'api_key': 'OR_KEY', 'base_url': 'https://llm.test/v1'})
    store.save_model_settings('openai-codex@*:gpt-pooled-keyed', {'api_key': 'WORK_KEY'})
    store.add_account(StoredAccount(provider='claude-code', profile='work', plugin_login='claude'))
    for name in (
        'fixture:active',
        'fixture:other',
        'bare-alias',
        'chain:live',
        'chain:cfg-live',
        'openai-codex:gpt-unavailable',
        'openai-codex@signed-out:gpt-nope',
        'openai-codex@signed-in:gpt-ok',
        'openai-codex@*:gpt-pooled-ok',
        'openai-codex@*:gpt-pooled-keyed',
        'claude-code@work:sonnet',
        'claude-code@home:sonnet',
        'github-copilot:claude-sonnet-4',
        'github-copilot@*:claude-sonnet-4',
        'openrouter:missing-conn',
        'openrouter:keyed-conn',
        'openrouter@default:keyed-conn',
        'openai-compatible:keyed-no-conn',
        'openai-compatible:keyed-url',
        'openai@work:gpt-5',
        'openai@work:gpt-keyed',
        'openai@work:gpt-stale-key',
        'openai@bad profile:gpt-5',
    ):
        store.add_model(name=name)

    async def offered_enum(settings_map: dict[str, JsonValue] | None = None) -> list[str]:
        overrides = settings_map or {}

        def read_setting(key: str) -> JsonValue:
            assert key in SETTING_FIELDS, f'not a Pax setting: {key}'
            if key in overrides:
                return overrides[key]
            raise KeyError(key)

        host = PluginHost[object](
            name='coder',
            console=Console(file=io.StringIO()),
            settings={'repo_context': False, 'skill_folders': [], 'agent_folders': []},
            settings_database=store.path,
            default_model_name=lambda: _async_value('fixture:active'),
            setting=read_setting,
        )
        schemas: list[dict[str, JsonValue]] = []

        def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            delegation = next(tool for tool in info.function_tools if tool.name == 'delegate_task')
            schemas.append(delegation.parameters_json_schema['properties']['model'])
            return ModelResponse(parts=[TextPart('done')])

        agent = await _stock_agent(host, FunctionModel(parent))
        await agent.run('go', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))
        assert len(schemas) == 1
        enum = schemas[0]['enum']
        assert isinstance(enum, list)
        return [item for item in enum if isinstance(item, str)]

    assert await offered_enum() == [
        'bare-alias',
        'chain:live',
        'claude-code@work:sonnet',
        'fixture:active',
        'fixture:other',
        'openai-codex@*:gpt-pooled-ok',
        'openai-codex@signed-in:gpt-ok',
        'openai-compatible:keyed-url',
        'openai@work:gpt-keyed',
        'openrouter:keyed-conn',
        'openrouter@default:keyed-conn',
    ]

    # With `accounts.pool` enabled and 2+ signed-in named accounts, unprofiled `openai-codex:` becomes runnable,
    # and a Copilot environment token unlocks the default `github-copilot:` profile.
    monkeypatch.setenv('GITHUB_COPILOT_API_KEY', 'env-copilot-token')
    pooled_and_env = await offered_enum({'accounts.pool': True})
    assert 'openai-codex:gpt-unavailable' in pooled_and_env
    assert 'github-copilot:claude-sonnet-4' in pooled_and_env
    assert 'openrouter:missing-conn' not in pooled_and_env
    assert 'openai@work:gpt-5' not in pooled_and_env

    # With `accounts.pool` + `accounts.list` listing a signed-out account, unprofiled models stay excluded.
    listed_signed_out = await offered_enum(
        {'accounts.pool': True, 'accounts.list': [{'account': 'openai-codex@signed-out'}]}
    )
    assert 'openai-codex:gpt-unavailable' not in listed_signed_out
    assert 'openai-codex@*:gpt-pooled-ok' not in listed_signed_out

    # Listing only a signed-in account runs an unprofiled model on it, though the default account is signed out.
    listed_signed_in = await offered_enum(
        {'accounts.pool': True, 'accounts.list': [{'account': 'openai-codex@signed-in'}]}
    )
    assert 'openai-codex:gpt-unavailable' in listed_signed_in

    # A configured chain replaces a saved one of the same name.
    configured = await offered_enum(
        {
            'models.chains': {
                'cfg-live': ['fixture:other', 'fixture:active'],
                'live': ['openai-codex@signed-out:gpt-nope', 'fixture:other'],
            }
        }
    )
    assert 'chain:cfg-live' in configured
    assert 'chain:live' not in configured


def test_delegate_model_credentials_fail_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A model the resolver refuses before building is not offered, nor is one behind an unreadable key store.

    That is an empty chain, a chain or `@*` name with a saved `api_key` or chain `base_url`, and a key saved
    for a provider that takes none. Not a VCR test: checks the local credential predicate without provider
    requests.
    """
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('openai@work:gpt-keyed', {'api_key': 'WORK_KEY'})
    assert not model_has_credentials(store, 'openai@work:gpt-keyed')
    api_keys.save_key(name='WORK_KEY', value='work')
    assert model_has_credentials(store, 'openai@work:gpt-keyed')
    assert not model_has_credentials(store, 'chain:empty', chains={'empty': []})

    chains = {'pair': ['fixture:a', 'fixture:b']}
    assert model_has_credentials(store, 'chain:pair', chains=chains)
    store.save_model_settings('chain:pair', {'base_url': 'https://llm.test/v1'})
    assert not model_has_credentials(store, 'chain:pair', chains=chains)

    credential_store.save_credentials(account='openai-codex@one', value='tok')
    assert model_has_credentials(store, 'openai-codex@*:gpt-x')
    store.save_model_settings('openai-codex@*:gpt-x', {'api_key': 'WORK_KEY'})
    assert not model_has_credentials(store, 'openai-codex@*:gpt-x')

    store.save_model_settings('openai-codex@one:gpt-x', {'api_key': 'WORK_KEY'})
    assert not model_has_credentials(store, 'openai-codex@one:gpt-x')

    def locked() -> dict[str, object]:
        raise UserError('Cannot lock API keys.')

    monkeypatch.setattr(api_keys, 'load_keys', locked)
    assert not model_has_credentials(store, 'openai@work:gpt-keyed')


def test_delegate_model_credentials_follow_pooling_and_plugin_logins(tmp_path: Path) -> None:
    """A pooled unprofiled name needs two signed-in accounts, and a plugin `/login` account counts as signed in.

    Not a VCR test: checks the local credential predicate without provider requests.
    """
    store = SettingsStore(tmp_path / 'config.db')
    credential_store.save_credentials(account='openai-codex@signed-in', value='tok')
    # With one signed-in account the resolver runs the name on the signed-out default account.
    assert not model_has_credentials(store, 'openai-codex:gpt-x', pool_accounts=True)
    credential_store.save_credentials(account='openai-codex@backup', value='tok')
    assert model_has_credentials(store, 'openai-codex:gpt-x', pool_accounts=True)

    assert not model_has_credentials(store, 'claude-code@work:sonnet')
    store.add_account(StoredAccount(provider='claude-code', profile='work', plugin_login='claude'))
    assert model_has_credentials(store, 'claude-code@work:sonnet')
    store.add_account(StoredAccount(provider='openai-codex', profile='plugin', plugin_login='codex'))
    assert model_has_credentials(store, 'openai-codex@plugin:gpt-x')


def test_delegate_pool_follows_each_members_saved_settings(tmp_path: Path) -> None:
    """A pool is offered only while the resolver would keep a member, given each one's own saved `base_url` or `api_key`.

    The resolver skips a plugin account it refuses and fails on any other. Not a VCR test: checks the local
    credential predicate without provider requests.
    """
    store = SettingsStore(tmp_path / 'config.db')
    store.add_account(StoredAccount(provider='claude-code', profile='work', plugin_login='claude'))
    assert model_has_credentials(store, 'claude-code@*:sonnet')
    store.save_model_settings('claude-code@work:sonnet', {'base_url': 'https://llm.test/v1'})
    assert not model_has_credentials(store, 'claude-code@*:sonnet')
    store.add_account(StoredAccount(provider='claude-code', profile='home', plugin_login='claude'))
    assert model_has_credentials(store, 'claude-code@*:sonnet')
    store.save_model_settings('claude-code@home:sonnet', {'api_key': 'WORK_KEY'})
    assert not model_has_credentials(store, 'claude-code@*:sonnet')
    # A plain name's saved key is the default account's, not the pooled ones'.
    store.save_model_settings('claude-code:opus', {'api_key': 'WORK_KEY'})
    assert not model_has_credentials(store, 'claude-code:opus')
    assert model_has_credentials(store, 'claude-code:opus', pool_accounts=True)

    credential_store.save_credentials(account='openai-codex@one', value='tok')
    credential_store.save_credentials(account='openai-codex@two', value='tok')
    assert model_has_credentials(store, 'openai-codex@*:gpt-x')
    store.save_model_settings('openai-codex@one:gpt-x', {'api_key': 'WORK_KEY'})
    assert not model_has_credentials(store, 'openai-codex@*:gpt-x')


async def _async_value(value: str | None) -> str | None:
    return value


@pytest.mark.parametrize(
    ('agent_name', 'with_options', 'override'),
    [
        ('Explore', False, False),
        ('Explore', True, False),
        ('self', False, False),
        ('Explore', False, True),
        ('self', False, True),
    ],
)
async def test_specialist_delegates_inherit_parent_fallback_chain_on_quota_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent_name: str, with_options: bool, override: bool
) -> None:
    """When the parent runs on a fallback chain, delegates inheriting its model fall back on quota errors.

    With `override`, the turn runs on another chain than the session's, and the delegate follows the turn's chain.

    Not a VCR test: local `FunctionModel` streams drive the quota failure and fallback chain without provider requests.
    """
    primary_calls = 0
    backup_calls = 0
    parent_step = 0

    async def primary_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal primary_calls, parent_step
        primary_calls += 1
        if messages[0].parts and 'delegate now' in str(messages[0].parts[0]):
            parent_step += 1
            if parent_step == 1:
                yield {
                    0: DeltaToolCall(name='delegate_task', json_args=f'{{"agent_name":"{agent_name}","task":"check"}}')
                }
            else:
                yield 'parent finished'
            return
        raise ModelQuotaExceededError(message='usage limit reached', model_name='fixture:primary')

    async def backup_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal backup_calls
        backup_calls += 1
        yield 'explored on backup'

    primary = FunctionModel(stream_function=primary_stream, model_name='fixture:primary')
    backup = FunctionModel(stream_function=backup_stream, model_name='fixture:backup')
    # The session chain's other model: the turn's override must keep the delegate off it.
    other = TestModel(custom_output_text='explored on the session chain')
    models: dict[str, Model] = {'fixture:primary': primary, 'fixture:backup': backup, 'fixture:other': other}
    chains = {
        'chain:primary-then-backup': ['fixture:primary', 'fixture:backup'],
        'chain:primary-then-other': ['fixture:primary', 'fixture:other'],
    }

    async def resolve_model(name: str) -> Model | str:
        return models[name]

    host = PluginHost[None](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={
            'repo_context': False,
            'skill_folders': [],
            'agent_folders': [],
            **({'sub_agent_models': {'alt': {'model': 'fixture:backup'}}} if with_options else {}),
        },
        resolve_model=resolve_model,
    )
    plugin = CoderPlugin[None].from_host(host)
    await plugin.prepare()

    session = Session[None, str](
        create_stock_agent(None),
        deps=None,
        workspace=tmp_path,
        plugins=plugin.get_capabilities(),
    )
    session.model = 'chain:primary-then-other' if override else 'chain:primary-then-backup'
    session.resolve_model = resolve_model
    session.expand_model = lambda name: chains.get(name, [name])
    # The fallbacks that act in the delegated task: only the turn's chain, never the session's beside it.
    in_child: set[tuple[object, ...]] = set()
    prepare = ModelFallback.prepare_model_request

    async def record(
        self: ModelFallback[object], ctx: RunContext[object], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if DelegationTasks.child_id() is not None:
            in_child.add(tuple(self.models))
        return await prepare(self, ctx, request_context)

    monkeypatch.setattr(ModelFallback, 'prepare_model_request', record)
    async with DelegationTasks(agents=specialists()).opened() as owner:
        session.delegations = owner
        result = await session.prompt('delegate now', model='chain:primary-then-backup' if override else None)
    assert in_child == {('fixture:primary', 'fixture:backup')}

    assert result.output == 'parent finished'
    assert primary_calls == 3
    assert backup_calls == 1
    assert any(
        'explored on backup' in str(part.content)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )


async def test_delegate_without_options_or_fallback_keeps_model_defaults_off(tmp_path: Path) -> None:
    """Without model options or an active fallback chain, delegates run without `SessionModels` or `ModelDefaults`.

    Not a VCR test: inspects capability wiring on a local `CoderPlugin` with no provider requests.
    """
    host = PluginHost[None](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={'repo_context': False, 'skill_folders': [], 'agent_folders': []},
    )
    plugin = CoderPlugin[None].from_host(host)
    await plugin.prepare()
    capabilities = [cap for cap in plugin.get_capabilities() if not callable(cap)]
    (coder,) = [cap for cap in capabilities if isinstance(cap, Coder)]
    (delegation,) = [cap for cap in coder.capabilities if isinstance(cap, SubAgents)]
    assert not any(isinstance(cap, (SessionModels, ModelDefaults)) for cap in delegation.shared_capabilities)
    assert any(isinstance(cap, InheritedSelectionFallback) for cap in delegation.shared_capabilities)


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
            'claude-code:claude-sonnet-4-5',
            'claude-code@work:claude-sonnet-4-5',
        ],
        active='claude-code@work:claude-haiku-4-5',
    )
    store = SettingsStore(tmp_path / 'config.db')
    store.add_account(StoredAccount(provider='claude-code', profile='work', plugin_login='claude'))
    store.add_account(StoredAccount(provider='claude-code', profile='expired'))
    store.add_account(StoredAccount(provider='claude-code', profile=None, plugin_login='claude'))
    # A login only the credential store holds is not looked up, so reading the menu saves no account.
    credential_store.save_credentials(account='claude-code@unsaved', value='tok')
    saved_accounts = store.accounts()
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
    assert 'claude-code@unsaved:claude-opus-5-5' not in enum_values
    assert 'claude-code@work:claude-haiku-4-5' in enum_values
    assert store.accounts() == saved_accounts


def test_cooldowns_keep_working_when_the_settings_database_is_locked(tmp_path: Path) -> None:
    """A locked `config.db` is logged and skipped: recording and clearing a cooldown never raise.

    Not a VCR test: exercises `ModelCooldowns` against a `SettingsStore` whose writes fail.
    """

    class LockedStore(SettingsStore):
        def model_cooldowns(self) -> dict[str, float]:
            raise sqlite3.OperationalError('database is locked')

        def save_model_cooldown(self, model: str, resets_at: float) -> None:
            raise sqlite3.OperationalError('database is locked')

        def clear_model_cooldown(self, model: str) -> None:
            raise sqlite3.OperationalError('database is locked')

    cooldowns = ModelCooldowns(store=LockedStore(tmp_path / 'config.db'), clock=lambda: 1_000.0)
    exc = ModelQuotaExceededError('a:m', 'limit', body={'resets_in_seconds': 60})
    assert cooldowns.record_error('a:m', exc) == pytest.approx(1_060.0)
    assert cooldowns.notice_label('a:m') == 'quota exhausted until 1970-01-01 00:17:40 UTC'
    cooldowns.clear('a:m')
    assert cooldowns.remaining('a:m') is None

    # A reset time a provider reported out of `datetime`'s range still yields a notice.
    far = ModelQuotaExceededError('b:m', 'limit', body={'resets_in_seconds': 1e15})
    cooldowns.record_error('b:m', far)
    assert cooldowns.notice_label('b:m') == 'quota exhausted'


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
    assert 'Warning: quota exhausted, resets in 2 hours.' in ' '.join(preview(picker, picker.highlighted).split())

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

    exhausted: set[str] = set()

    async def out_of_quota(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ModelQuotaExceededError('anthropic:claude-opus-5-5', 'usage limit', body={'resets_in_seconds': 600})
        yield ''  # pragma: no cover

    async def resolve(name: str) -> Model | str:
        resolved.append(name)
        if name in exhausted:
            return FunctionModel(stream_function=out_of_quota, model_name=name)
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
        default_model_name=lambda: _async_value('anthropic:claude-opus-5-5'),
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
    notices = {instr for instr in seen_instructions if '- `fast` (quota exhausted until ' in instr}
    assert len(notices) == 1
    assert 'resets in' not in next(iter(notices))
    assert any(
        "Model 'openai-codex:gpt-5.4' is unavailable" in msg and 'Try one of: safe.' in msg for msg in tool_outputs
    )
    assert resolved == ['anthropic:claude-opus-5-5']

    # Past `resets_at`, reads drop expired entries from memory without writing; the next load prunes the store.
    reloaded_cooldowns.record_error(
        'extra:model', ModelQuotaExceededError('extra:model', 'limit', body={'resets_in_seconds': 100})
    )
    now[0] = 20_000.0
    assert reloaded_cooldowns.remaining('extra:model') is None
    assert reloaded_cooldowns.active() == {}
    assert set(store.model_cooldowns()) == {'extra:model', 'openai-codex:gpt-5.4'}
    reloaded_cooldowns = ModelCooldowns(store=store, clock=lambda: now[0])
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

    # A delegate whose model runs out of quota puts that model in cooldown.
    exhausted.add('anthropic:claude-opus-5-5')

    def parent_hits_quota(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 't4', 'model': 'safe'})]
            )
        return ModelResponse(parts=[TextPart('noted')])

    agent_quota = await _stock_agent(host, FunctionModel(parent_hits_quota))
    async with DelegationTasks().opened() as owner:
        with owner.bind():
            await agent_quota.run('go once more', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))
    assert reloaded_cooldowns.remaining('anthropic:claude-opus-5-5') == pytest.approx(600.0)


@pytest.mark.filterwarnings("ignore:`Coder` can't read model-specific instructions from `FallbackModel`:UserWarning")
async def test_a_chain_out_of_quota_is_refused_and_skips_its_exhausted_models(tmp_path: Path) -> None:
    """A chain cools down model by model: refused while all are out of quota, else run on the others alone.

    Not a VCR test: local `FunctionModel`s drive the quota failures and the delegations.
    """
    now = [1_000.0]
    context, _ = make_context(tmp_path)
    store = context.store
    cooldowns = ModelCooldowns(store=store, clock=lambda: now[0])
    context.cooldowns = cooldowns
    chains = {'chain:review': ['a:x', 'b:y'], 'chain:spare': ['a:x', 'c:z']}
    for name, members in chains.items():
        store.save_chain(name=name.removeprefix('chain:'), models=members)
    resets = {'a:x': 600, 'b:y': 1200}
    resolved: list[str] = []
    asked: list[str] = []

    async def resolve(name: str) -> Model:
        resolved.append(name)

        def exhausted() -> ModelQuotaExceededError:
            return ModelQuotaExceededError('x', 'usage limit', body={'resets_in_seconds': resets[name]})

        def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            asked.append(name)
            raise exhausted()

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            if name in resets:
                raise exhausted()
            yield f'ran on {name}'

        return FunctionModel(answer, stream_function=stream, model_name=name)

    async def expand(name: str) -> list[str]:
        if name == 'chain:gone':
            raise RuntimeError('token refresh failed')
        return chains.get(name, [name])

    models = {'review': 'chain:review', 'spare': 'chain:spare', 'gone': 'chain:gone', 'only': 'b:y'}
    host = PluginHost[object](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={
            'repo_context': False,
            'skill_folders': [],
            'agent_folders': [],
            'sub_agent_models': {key: {'model': model} for key, model in models.items()},
        },
        settings_database=store.path,
        resolve_model=resolve,
        expand_model=expand,
    )
    instructions: list[str] = []
    outputs: list[str] = []

    async def delegate(model: str) -> str:
        def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            instructions.append(info.instructions or '')
            outputs.extend(str(part.content) for part in messages[-1].parts if isinstance(part, ToolReturnPart))
            if len(messages) == 1:
                args = {'agent_name': 'self', 'task': 'go', 'model': model}
                return ModelResponse(parts=[ToolCallPart('delegate_task', args)])
            return ModelResponse(parts=[TextPart('done')])

        agent = await _stock_agent(host, FunctionModel(parent))
        resolved.clear()
        async with DelegationTasks().opened() as owner:
            with owner.bind():
                await agent.run('go', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))
        return outputs[-1]

    assert 'Usage limit reached on every model tried for chain:review' in await delegate('review')
    assert resolved == ['a:x', 'b:y']
    assert cooldowns.active() == {'a:x': 600.0, 'b:y': 1200.0}
    assert '`review`' not in instructions[0]

    refusal = await delegate('review')
    assert "Model 'chain:review' is unavailable (quota exhausted, resets in 10 minutes)" in refusal
    assert 'Try one of: spare, gone.' in refusal
    assert resolved == []
    assert '- `review` (quota exhausted until ' in instructions[-1]
    assert '- `only` (quota exhausted until ' in instructions[-1]
    assert '- `spare` (' not in instructions[-1]
    picker = build_model_picker(context, focus='chain:review')
    assert picker.highlighted is not None and 'resets in 10 minutes' in picker.highlighted.label
    assert 'Warning: quota exhausted' in ' '.join(preview(picker, picker.highlighted).split())

    assert 'ran on c:z' in await delegate('spare')
    assert resolved == ['c:z']

    # Once `a:x` resets, the chain runs on it alone.
    now[0] += 700
    assert 'Usage limit reached' in await delegate('review')
    assert resolved == ['a:x']
    assert (cooldowns.remaining('a:x'), cooldowns.remaining('b:y')) == (600.0, 500.0)

    # A request that doesn't stream records its cooldown too, and a run's later requests skip the exhausted model.
    now[0] += 500
    asked.clear()
    first = CooldownModel(await resolve('b:y'), name='b:y', cooldowns=cooldowns)
    agent = Agent(fallback_model(first, TestModel()))
    agent.tool_plain(name='step')(lambda: 'ok')
    await agent.run('go')
    assert asked == ['b:y']
    assert cooldowns.remaining('b:y') == 1200.0
    with pytest.raises(ModelQuotaExceededError) as refused:
        await Agent(first).run('go')
    assert (asked, refused.value.retry_after) == (['b:y'], 1200.0)

    # With `a:x` alone in cooldown, both of its chains can run, so there's nothing to report.
    cooldowns.clear('b:y')
    assert 'ran on c:z' in await delegate('spare')
    assert cooldowns.remaining('a:x') is not None
    assert 'quota exhausted' not in instructions[-1]


class _AcmeModelPlugin(Plugin[NoSettings, object]):
    def get_model_providers(self) -> list[ModelProvider]:
        return [
            ModelProvider(prefix='acme', models=('fast',), resolve=lambda name: TestModel()),
            ModelProvider(
                prefix='claude-code',
                models=('sonnet',),
                resolve=lambda name: TestModel(),
                resolve_profile=lambda name, profile: TestModel(),
            ),
        ]


async def test_delegation_hides_plugin_models_with_saved_base_url_or_api_key(tmp_path: Path) -> None:
    """Plugin models with a saved `base_url` or `api_key` are omitted.

    A core-provider model keeps its saved `api_key` even when a stale `plugin_login` row names its profile.
    Not a VCR test: local `FunctionModel` tool-schema assembly and the credential predicate against an isolated
    settings database, with no provider requests.
    """
    api_keys.save_key(name='WORK_KEY', value='work-secret')
    store = SettingsStore(tmp_path / 'config.db')
    store.add_account(StoredAccount(provider='claude-code', profile='work', plugin_login='claude'))
    store.add_account(StoredAccount(provider='openai', profile='stale', plugin_login='old-plugin'))
    store.save_model_settings('claude-code@work:sonnet-url', {'base_url': 'https://llm.test/v1'})
    store.save_model_settings('claude-code@work:sonnet-key', {'api_key': 'WORK_KEY'})
    store.save_model_settings('acme:with-url', {'base_url': 'https://llm.test/v1'})
    store.save_model_settings('acme:with-key', {'api_key': 'WORK_KEY'})
    store.save_model_settings('openai@stale:gpt-5', {'api_key': 'WORK_KEY'})
    store.save_chain(name='plugin-url', models=['fixture:active', 'acme:with-url'])
    for name in (
        'fixture:active',
        'claude-code@work:sonnet',
        'claude-code@work:sonnet-url',
        'claude-code@work:sonnet-key',
        'acme:fast',
        'acme:with-url',
        'acme:with-key',
        'chain:plugin-url',
        'openai@stale:gpt-5',
    ):
        store.add_model(name=name)

    loader = SessionPlugins[object](
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent()),
        builtin=(
            PluginSettings(
                id='coder',
                factory='pydantic_ai_pax.builtin_plugins.coder',
                settings={'repo_context': False, 'skill_folders': [], 'agent_folders': [], 'sub_agents': True},
            ),
            PluginSettings(id='acme', factory=f'{__name__}:{_AcmeModelPlugin.__name__}'),
        ),
        default_model_name=lambda: _async_value('fixture:active'),
    )
    await loader.load_all()
    try:

        async def offered_enum() -> list[str]:
            schemas: list[dict[str, JsonValue]] = []

            def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                delegation = next(tool for tool in info.function_tools if tool.name == 'delegate_task')
                schemas.append(delegation.parameters_json_schema['properties']['model'])
                return ModelResponse(parts=[TextPart('done')])

            agent = Agent(FunctionModel(parent), deps_type=object, capabilities=loader.capabilities())
            await agent.run('go', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))
            assert len(schemas) == 1
            enum = schemas[0]['enum']
            assert isinstance(enum, list)
            return [item for item in enum if isinstance(item, str)]

        assert await offered_enum() == [
            'acme:fast',
            'claude-code@work:sonnet',
            'fixture:active',
            'openai@stale:gpt-5',
        ]
    finally:
        await loader.close('exit')


async def test_delegation_hides_accounts_with_deleted_key_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Profiles and connections whose saved token references a deleted `/keys` entry are omitted, read once per account.

    Not a VCR test: exercises local `FunctionModel` tool-schema assembly and saved-model filtering against an
    isolated settings database and credential store without making provider requests.
    """
    api_keys.save_key(name='WORK_KEY', value='work-secret')
    api_keys.save_key(name='OR_KEY', value='or-secret')
    api_keys.save_key(name='COMPAT_KEY', value='compat-secret')
    api_keys.save_key(name='LIVE_KEY', value='live-secret')

    save_token_connection(key_profiles.KeyConnection(token=KeyReference(name='WORK_KEY')), account='openai@work')
    save_token_connection(openrouter.Connection(token=KeyReference(name='OR_KEY')), account='openrouter')
    save_token_connection(
        compatible.Connection(url='https://llm.test/v1', token=KeyReference(name='COMPAT_KEY')),
        account='openai-compatible',
    )

    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('openai-compatible:overridden', {'api_key': 'LIVE_KEY'})
    for name in (
        'fixture:active',
        'openai@work:gpt-5',
        'openai@work:gpt-5-mini',
        'openai@*:gpt-5',
        'openrouter:model-a',
        'openrouter:model-b',
        'openai-compatible:plain',
        'openai-compatible:overridden',
    ):
        store.add_model(name=name)

    async def offered_enum() -> list[str]:
        host = PluginHost[object](
            name='coder',
            console=Console(file=io.StringIO()),
            settings={'repo_context': False, 'skill_folders': [], 'agent_folders': []},
            settings_database=store.path,
            default_model_name=lambda: _async_value('fixture:active'),
        )
        schemas: list[dict[str, JsonValue]] = []

        def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            delegation = next(tool for tool in info.function_tools if tool.name == 'delegate_task')
            schemas.append(delegation.parameters_json_schema['properties']['model'])
            return ModelResponse(parts=[TextPart('done')])

        agent = await _stock_agent(host, FunctionModel(parent))
        await agent.run('go', workspace=Workspace(LocalWorkspaceBackend(tmp_path)))
        assert len(schemas) == 1
        enum = schemas[0]['enum']
        assert isinstance(enum, list)
        return [item for item in enum if isinstance(item, str)]

    reads: list[str] = []
    real_load = credential_store.load_credentials

    def counted_load(*, account: str = 'openai-codex', fallback: Path | None = None) -> str | None:
        reads.append(account)
        return real_load(account=account, fallback=fallback)

    monkeypatch.setattr(credential_store, 'load_credentials', counted_load)

    # Baseline: every key exists, so every saved model is offered, and each distinct account is read at most once.
    assert await offered_enum() == [
        'fixture:active',
        'openai-compatible:overridden',
        'openai-compatible:plain',
        'openai@*:gpt-5',
        'openai@work:gpt-5',
        'openai@work:gpt-5-mini',
        'openrouter:model-a',
        'openrouter:model-b',
    ]
    assert reads.count('openai@work') == 1
    assert reads.count('openrouter') == 1
    assert reads.count('openai-compatible') == 1

    # Deleting the referenced keys hides the profile, pooled profile, and connection models,
    # while keeping a compatible model whose `/model settings` `api_key` overrides the connection's token.
    api_keys.delete_key(name='WORK_KEY')
    api_keys.delete_key(name='OR_KEY')
    api_keys.delete_key(name='COMPAT_KEY')
    reads.clear()

    assert await offered_enum() == [
        'fixture:active',
        'openai-compatible:overridden',
    ]
    assert reads.count('openai@work') == 1
    assert reads.count('openrouter') == 1
    assert reads.count('openai-compatible') == 1

    # A pooled model stays usable when each member's pinned model overrides the deleted account key with a live key.
    store.save_model_settings('openai@work:gpt-5-override', {'api_key': 'LIVE_KEY'})
    assert model_has_credentials(store, 'openai@*:gpt-5-override')
    store.save_model_settings('openai-compatible:pool-overridden', {'api_key': 'LIVE_KEY'})
    assert model_has_credentials(store, 'openai-compatible@*:pool-overridden')

    # Inline (non-`KeyReference`) connections stay usable, hosted default accounts fail closed when their
    # referenced key is deleted, env-backed pooled default accounts stay usable, and unreadable credentials fail closed.
    save_token_connection(compatible.Connection(url='https://llm.test/v1'), account='anthropic-compatible')
    assert model_has_credentials(store, 'anthropic-compatible:claude')

    api_keys.save_key(name='HOSTED_KEY', value='hosted-secret')
    save_token_connection(key_profiles.KeyConnection(token=KeyReference(name='HOSTED_KEY')), account='deepinfra')
    assert model_has_credentials(store, 'deepinfra:model')
    api_keys.delete_key(name='HOSTED_KEY')
    assert not model_has_credentials(store, 'deepinfra:model')

    monkeypatch.setenv('OPENAI_API_KEY', 'env-secret')
    assert model_has_credentials(store, 'openai@*:gpt-5', listed_accounts=[AccountSettings(account='openai')])

    # Unreadable or corrupt credential files fail closed without blocking unrelated models.
    credential_store.credentials_path(account='openai@corrupt').write_bytes(b'\xff\xfe')
    store.add_model(name='openai@corrupt:gpt-5')
    credential_store.credentials_path(account='openai@truncated').write_text('{"token":')
    store.add_model(name='openai@truncated:gpt-5')
    assert await offered_enum() == [
        'fixture:active',
        'openai-compatible:overridden',
    ]

    def unreadable(*, account: str = 'openai-codex', fallback: Path | None = None) -> str | None:
        raise OSError('Permission denied')

    monkeypatch.setattr(credential_store, 'load_credentials', unreadable)
    assert not model_has_credentials(store, 'anthropic-compatible:claude')
