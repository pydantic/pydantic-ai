"""Tests for the PydanticAIDocs capability."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import anyio
import httpx2
import pytest
from pydantic import TypeAdapter

import pydantic_ai
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace, WorkspaceError, WorkspaceUnavailableError
from pydantic_ai_harness.pydantic_ai_docs import PydanticAIDocs, PydanticAIDocsToolset, PydanticAIDocsTopic
from tests.docs_model_aliases import ALIAS_RE, resolve_model_aliases
from tests.harness._recording_durability import FunctionToolsetRejectingDurability
from tests.workspace_fakes import FakeWorkspace, FilesystemOnlyWorkspaceBackend, RunOnlyWorkspaceBackend


def _docs_returns(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'read_pyai_docs' and isinstance(part.content, str)
    ]


def _run_context(workspace: Workspace | None = None) -> RunContext[None]:
    """Minimal `RunContext` for direct toolset invocations."""
    if workspace is None:
        return RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=0)
    return RunContext[None](
        deps=None, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=0, workspace=workspace
    )


async def _call_docs_tool(
    toolset: PydanticAIDocsToolset[object], workspace: Workspace | None, name: str, **tool_args: Any
) -> str:
    ctx = _run_context(workspace=workspace)
    tools = await toolset.get_tools(ctx)
    result = await toolset.call_tool(name, tool_args, ctx, tools[name])
    assert isinstance(result, str)
    return result


@pytest.fixture(autouse=True)
def dev_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin a dev build, which has no release tag, so remote fetches read `main` whatever is installed."""
    monkeypatch.setattr(pydantic_ai, '__version__', '2.69.1.dev17+gc6ea71910b')


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace(LocalWorkspaceBackend(working_dir=tmp_path))


class _FakeClient:
    """Stand-in for `httpx2.AsyncClient` that returns a canned response or raises.

    `text` is the body for every URL, or a body per URL.
    """

    def __init__(
        self,
        *,
        text: str | Mapping[str, str] = '',
        status: int = 200,
        error: httpx2.HTTPError | None = None,
        requested: list[str],
    ) -> None:
        self._text = text
        self._status = status
        self._error = error
        self._requested = requested

    async def __aenter__(self) -> _FakeClient:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def get(self, url: str) -> httpx2.Response:
        self._requested.append(url)
        if self._error is not None:
            raise self._error
        text = self._text if isinstance(self._text, str) else self._text[url]
        return httpx2.Response(self._status, text=text, request=httpx2.Request('GET', url))


def _install_fake_httpx(
    monkeypatch: pytest.MonkeyPatch,
    *,
    text: str | Mapping[str, str] = '',
    status: int = 200,
    error: httpx2.HTTPError | None = None,
) -> list[str]:
    """Replace `httpx2.AsyncClient` with a factory yielding a `_FakeClient`; return the URLs it is asked for."""
    requested: list[str] = []

    def factory(*args: object, **kwargs: object) -> _FakeClient:
        return _FakeClient(text=text, status=status, error=error, requested=requested)

    monkeypatch.setattr(httpx2, 'AsyncClient', factory)
    return requested


# Where each topic's page lives under `docs/` on `pydantic/pydantic-ai:main`.
_UPSTREAM_DOCS_LAYOUT = {
    PydanticAIDocsTopic.capabilities: 'capabilities/overview.md',
    PydanticAIDocsTopic.hooks: 'hooks.md',
    PydanticAIDocsTopic.tools: 'tools.md',
    PydanticAIDocsTopic.tools_advanced: 'tools-advanced.md',
    PydanticAIDocsTopic.toolsets: 'toolsets.md',
    PydanticAIDocsTopic.agent: 'agent.md',
}

_REMOTE_DOCS = 'https://raw.githubusercontent.com/pydantic/pydantic-ai/main/docs'
_ALIASES_JSON = json.dumps({'openai:medium': 'openai:some-model'})
_ALIASED_PAGE = "Agent('{{ openai:medium }}')  # {{ openai:medium.name }}"
_RESOLVED_PAGE = "Agent('openai:some-model')  # some-model"


class TestPydanticAIDocsToolset:
    async def test_local_hit_is_cached(self, tmp_path: Path, workspace: Workspace) -> None:
        (tmp_path / 'hooks.md').write_text('# Hooks local', encoding='utf-8')
        cache: dict[PydanticAIDocsTopic, str] = {}
        toolset = PydanticAIDocsToolset[object](local_docs_path=tmp_path, cache=cache)

        assert (
            await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.hooks)
            == '# Hooks local'
        )
        assert cache[PydanticAIDocsTopic.hooks] == '# Hooks local'

        # Second call serves from cache: removing the file does not change the result.
        (tmp_path / 'hooks.md').unlink()
        assert (
            await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.hooks)
            == '# Hooks local'
        )

    async def test_remote_fallback_without_local_and_caching_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install_fake_httpx(monkeypatch, text='# Capabilities remote')
        toolset = PydanticAIDocsToolset[object](local_docs_path=None, cache=None)

        assert (
            await _call_docs_tool(toolset, None, 'read_pyai_docs', topic=PydanticAIDocsTopic.capabilities)
            == '# Capabilities remote'
        )

    async def test_remote_fallback_when_local_file_missing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, workspace: Workspace
    ) -> None:
        _install_fake_httpx(monkeypatch, text='# Agent remote')
        cache: dict[PydanticAIDocsTopic, str] = {}
        toolset = PydanticAIDocsToolset[object](local_docs_path=tmp_path, cache=cache)

        assert (
            await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.agent)
            == '# Agent remote'
        )
        assert cache[PydanticAIDocsTopic.agent] == '# Agent remote'

    async def test_remote_fallback_when_local_parent_is_not_a_directory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, workspace: Workspace
    ) -> None:
        _install_fake_httpx(monkeypatch, text='# Agent remote')
        local_parent = tmp_path / 'not-a-directory'
        local_parent.write_text('file', encoding='utf-8')
        toolset = PydanticAIDocsToolset[object](local_docs_path=local_parent, cache=None)

        result = await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.agent)

        assert result == '# Agent remote'

    async def test_remote_error_without_local_checkout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install_fake_httpx(monkeypatch, error=httpx2.ConnectError('boom'))
        toolset = PydanticAIDocsToolset[object](local_docs_path=None, cache=None)

        with pytest.raises(RuntimeError, match='no local checkout configured'):
            await _call_docs_tool(toolset, None, 'read_pyai_docs', topic=PydanticAIDocsTopic.tools)

    async def test_remote_error_reports_local_path(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, workspace: Workspace
    ) -> None:
        _install_fake_httpx(monkeypatch, status=404)
        toolset = PydanticAIDocsToolset[object](local_docs_path=tmp_path, cache=None)

        with pytest.raises(RuntimeError, match=str(tmp_path)):
            await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.toolsets)

    def test_tools_advanced_value_coerces_to_member(self) -> None:
        # The LLM passes the enum VALUE; pydantic coerces it back to the member.
        # `tools_advanced` is the one topic whose name != value, so lock the mapping.
        assert PydanticAIDocsTopic.tools_advanced.value == 'tools-advanced'
        assert TypeAdapter(PydanticAIDocsTopic).validate_python('tools-advanced') is PydanticAIDocsTopic.tools_advanced

    async def test_tools_advanced_reads_hyphenated_file(self, tmp_path: Path, workspace: Workspace) -> None:
        (tmp_path / 'tools-advanced.md').write_text('# Tools advanced local', encoding='utf-8')
        toolset = PydanticAIDocsToolset[object](local_docs_path=tmp_path, cache=None)

        assert (
            await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.tools_advanced)
            == '# Tools advanced local'
        )

    @pytest.mark.parametrize('topic', list(PydanticAIDocsTopic))
    async def test_reads_each_topic_from_upstream_docs_layout(
        self, topic: PydanticAIDocsTopic, tmp_path: Path, workspace: Workspace
    ) -> None:
        for other, relative in _UPSTREAM_DOCS_LAYOUT.items():
            page = tmp_path / relative
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text(f'# {other.value} local', encoding='utf-8')
        toolset = PydanticAIDocsToolset[object](local_docs_path=tmp_path, cache=None)

        result = await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=topic)

        assert result == f'# {topic.value} local'

    @pytest.mark.parametrize('topic', list(PydanticAIDocsTopic))
    async def test_fetches_each_topic_from_upstream_docs_layout(
        self, topic: PydanticAIDocsTopic, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        requested = _install_fake_httpx(monkeypatch, text='# remote')
        toolset = PydanticAIDocsToolset[object](local_docs_path=None, cache=None)

        await _call_docs_tool(toolset, None, 'read_pyai_docs', topic=topic)

        assert requested == [
            f'https://raw.githubusercontent.com/pydantic/pydantic-ai/main/docs/{_UPSTREAM_DOCS_LAYOUT[topic]}'
        ]

    @pytest.mark.parametrize(
        ('version', 'ref'),
        [('2.69.0', 'v2.69.0'), ('2.0.0b7', 'v2.0.0b7'), ('2.69.1.dev17+gc6ea71910b', 'main')],
    )
    async def test_fetches_from_the_installed_release_tag(
        self, version: str, ref: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Not a VCR test: the URL depends on the patched installed version, so a fake client records it."""
        monkeypatch.setattr(pydantic_ai, '__version__', version)
        requested = _install_fake_httpx(monkeypatch, text='# remote')
        toolset = PydanticAIDocsToolset[object](local_docs_path=None, cache=None)

        await _call_docs_tool(toolset, None, 'read_pyai_docs', topic=PydanticAIDocsTopic.hooks)

        assert requested == [f'https://raw.githubusercontent.com/pydantic/pydantic-ai/{ref}/docs/hooks.md']

    async def test_resolves_model_aliases_like_the_docs_site(self) -> None:
        # The repository's own docs, so a moved alias file or a changed alias syntax fails here.
        root = Path(__file__).parents[3]
        page = (root / 'docs' / 'agent.md').read_text(encoding='utf-8')
        assert ALIAS_RE.search(page)
        toolset = PydanticAIDocsToolset[object](local_docs_path=Path('docs'), cache=None)
        workspace = Workspace(LocalWorkspaceBackend(working_dir=root))

        result = await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.agent)

        assert result == resolve_model_aliases(page)

    async def test_resolves_model_aliases_from_the_remote_source(self, monkeypatch: pytest.MonkeyPatch) -> None:
        page_url = f'{_REMOTE_DOCS}/agent.md'
        aliases_url = f'{_REMOTE_DOCS}/model_aliases/aliases.json'
        requested = _install_fake_httpx(monkeypatch, text={page_url: _ALIASED_PAGE, aliases_url: _ALIASES_JSON})
        toolset = PydanticAIDocsToolset[object](local_docs_path=None, cache=None)

        result = await _call_docs_tool(toolset, None, 'read_pyai_docs', topic=PydanticAIDocsTopic.agent)

        assert result == _RESOLVED_PAGE
        assert requested == [page_url, aliases_url]

    async def test_leaves_unknown_model_aliases_as_written(self, tmp_path: Path, workspace: Workspace) -> None:
        (tmp_path / 'agent.md').write_text('{{ openai:huge }} or ' + _ALIASED_PAGE, encoding='utf-8')
        (tmp_path / 'model_aliases').mkdir()
        (tmp_path / 'model_aliases' / 'aliases.json').write_text(_ALIASES_JSON, encoding='utf-8')
        toolset = PydanticAIDocsToolset[object](local_docs_path=tmp_path, cache=None)

        result = await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.agent)

        assert result == '{{ openai:huge }} or ' + _RESOLVED_PAGE

    async def test_returns_aliases_as_written_without_the_alias_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, workspace: Workspace
    ) -> None:
        requested = _install_fake_httpx(monkeypatch, error=httpx2.ConnectError('offline'))
        (tmp_path / 'agent.md').write_text(_ALIASED_PAGE, encoding='utf-8')
        toolset = PydanticAIDocsToolset[object](local_docs_path=tmp_path, cache=None)

        result = await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.agent)

        assert result == _ALIASED_PAGE
        assert requested == [f'{_REMOTE_DOCS}/model_aliases/aliases.json']

    async def test_page_without_model_aliases_reads_no_alias_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, workspace: Workspace
    ) -> None:
        # A checkout from before the alias file existed: nothing is fetched to make up for it.
        requested = _install_fake_httpx(monkeypatch)
        (tmp_path / 'agent.md').write_text("Agent('openai:gpt-5')", encoding='utf-8')
        toolset = PydanticAIDocsToolset[object](local_docs_path=tmp_path, cache=None)

        result = await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.agent)

        assert result == "Agent('openai:gpt-5')"
        assert requested == []

    async def test_relative_local_path_uses_workspace_working_dir(self, tmp_path: Path, workspace: Workspace) -> None:
        (tmp_path / 'hooks.md').write_text('# Hooks home', encoding='utf-8')
        toolset = PydanticAIDocsToolset[object](local_docs_path=Path('.'), cache=None)

        assert (
            await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.hooks)
            == '# Hooks home'
        )

    async def test_link_out_of_the_docs_is_fetched_instead(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, workspace: Workspace
    ) -> None:
        """An untrusted checkout can't have a page, a page's folder or the alias file read from outside its docs."""
        page_url = f'{_REMOTE_DOCS}/agent.md'
        overview_url = f'{_REMOTE_DOCS}/capabilities/overview.md'
        aliases_url = f'{_REMOTE_DOCS}/model_aliases/aliases.json'
        requested = _install_fake_httpx(
            monkeypatch, text={page_url: _ALIASED_PAGE, overview_url: '# Remote', aliases_url: _ALIASES_JSON}
        )
        # Shares the docs folder's name as a prefix, which a plain string comparison would let through.
        outside = tmp_path / 'docs-private'
        outside.mkdir()
        (outside / 'secret').write_text('secret', encoding='utf-8')
        (outside / 'overview.md').write_text('secret', encoding='utf-8')
        (outside / 'aliases.json').write_text(json.dumps({'openai:medium': 'openai:secret'}), encoding='utf-8')
        docs = tmp_path / 'docs'
        docs.mkdir()
        (docs / 'agent.md').symlink_to(outside / 'secret')
        (docs / 'capabilities').symlink_to(outside, target_is_directory=True)
        (docs / 'model_aliases').symlink_to(outside, target_is_directory=True)
        toolset = PydanticAIDocsToolset[object](local_docs_path=Path('docs'), cache=None)

        page = await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.agent)
        overview = await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.capabilities)

        assert (page, overview) == (_RESOLVED_PAGE, '# Remote')
        assert requested == [page_url, aliases_url, overview_url]

    async def test_link_inside_the_docs_is_read(self, tmp_path: Path, workspace: Workspace) -> None:
        """A linked docs folder, and a page linked to another file in it, are still read locally."""
        real = tmp_path / 'checkout'
        real.mkdir()
        (real / 'hooks-v2.md').write_text('# Hooks local', encoding='utf-8')
        (real / 'hooks.md').symlink_to('hooks-v2.md')
        (tmp_path / 'docs').symlink_to(real, target_is_directory=True)
        toolset = PydanticAIDocsToolset[object](local_docs_path=Path('docs'), cache=None)

        result = await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.hooks)

        assert result == '# Hooks local'

    async def test_link_past_the_shell_resolution_limit_is_fetched_instead(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Without native `realpath`, resolution runs in the shell, which stops following links after 40."""
        _install_fake_httpx(monkeypatch, text='# Remote')
        (tmp_path / 'secret').write_text('secret', encoding='utf-8')
        docs = tmp_path / 'docs'
        docs.mkdir()
        (docs / 'hooks.md').symlink_to('link-0')
        for index in range(40):
            (docs / f'link-{index}').symlink_to(f'link-{index + 1}')
        (docs / 'link-40').symlink_to(tmp_path / 'secret')
        workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(working_dir=tmp_path)))
        toolset = PydanticAIDocsToolset[object](local_docs_path=docs, cache=None)

        result = await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.hooks)

        assert result == '# Remote'

    @pytest.mark.parametrize(
        ('error', 'expectation'),
        [
            (WorkspaceError('no readlink'), nullcontext()),
            (WorkspaceUnavailableError('gone'), pytest.raises(WorkspaceUnavailableError, match='gone')),
        ],
        ids=['unreadable-link', 'workspace-gone'],
    )
    async def test_failure_to_resolve_links(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        error: WorkspaceError,
        expectation: AbstractContextManager[object],
    ) -> None:
        """A link that can't be read is fetched instead, but a workspace that is gone still raises."""

        class _FailingRealpath(LocalWorkspaceBackend):
            async def realpath(self, path: str) -> str:
                raise error

        _install_fake_httpx(monkeypatch, text='# Remote')
        (tmp_path / 'hooks.md').write_text('# Local', encoding='utf-8')
        workspace = Workspace(_FailingRealpath(working_dir=tmp_path))
        toolset = PydanticAIDocsToolset[object](local_docs_path=tmp_path, cache=None)

        with expectation:
            result = await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.hooks)
            assert result == '# Remote'

    async def test_workspace_that_cannot_resolve_links_is_not_read(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install_fake_httpx(monkeypatch, text='# Remote')
        backend = FilesystemOnlyWorkspaceBackend(FakeWorkspace('files', {'/app/docs/hooks.md': b'# Local'}))
        toolset = PydanticAIDocsToolset[object](local_docs_path=Path('/app/docs'), cache=None)

        result = await _call_docs_tool(toolset, Workspace(backend), 'read_pyai_docs', topic=PydanticAIDocsTopic.hooks)

        assert result == '# Remote'

    async def test_tilde_is_rejected(self, workspace: Workspace) -> None:
        toolset = PydanticAIDocsToolset[object](local_docs_path=Path('~/docs'), cache=None)

        with pytest.raises(UserError, match='do not expand'):
            await _call_docs_tool(toolset, workspace, 'read_pyai_docs', topic=PydanticAIDocsTopic.hooks)


class TestPydanticAIDocsCapability:
    def test_resolved_path_prefers_constructor_arg(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv('PYDANTIC_AI_HARNESS_DOCS_PATH', '/env/ignored')
        assert PydanticAIDocs[object](local_docs_path=tmp_path)._resolved_local_path() == tmp_path  # pyright: ignore[reportPrivateUsage]

    def test_resolved_path_falls_back_to_env(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv('PYDANTIC_AI_HARNESS_DOCS_PATH', str(tmp_path))
        assert PydanticAIDocs[object]()._resolved_local_path() == tmp_path  # pyright: ignore[reportPrivateUsage]

    def test_resolved_path_none_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv('PYDANTIC_AI_HARNESS_DOCS_PATH', raising=False)
        assert PydanticAIDocs[object]()._resolved_local_path() is None  # pyright: ignore[reportPrivateUsage]

    async def test_run_copy_shares_the_registered_toolset(self) -> None:
        """`for_run` builds the toolset before it copies, so the copy shares it even when nothing built it first."""
        capability = PydanticAIDocs[None]()
        run_copy = await capability.for_run(_run_context())

        shared = run_copy.get_toolset()
        assert isinstance(shared, PydanticAIDocsToolset)
        assert capability.get_toolset() is shared

    @pytest.mark.parametrize('tree', ['none', 'construction_time', 'construction_time_copy'])
    async def test_toolset_outside_a_run_copy_caches_nothing(
        self, tree: Literal['none', 'construction_time', 'construction_time_copy'], tmp_path: Path, workspace: Workspace
    ) -> None:
        """Without a run's copy, as when used directly or in a durable worker's tree, no run owns a cache."""
        (tmp_path / 'hooks.md').write_text('# Before', encoding='utf-8')
        capability = PydanticAIDocs[None](local_docs_path=tmp_path)
        toolset = capability._docs_toolset  # pyright: ignore[reportPrivateUsage]
        assert capability.get_toolset() is toolset
        # A copy made outside `for_run`, such as by `with_authority()`, shares the toolset but is no run's copy.
        root = {
            'none': None,
            'construction_time': capability,
            'construction_time_copy': capability.with_authority('none'),
        }
        ctx = replace(_run_context(workspace), root_capability=root[tree])
        tools = await toolset.get_tools(ctx)

        first = await toolset.call_tool('read_pyai_docs', {'topic': 'hooks'}, ctx, tools['read_pyai_docs'])
        (tmp_path / 'hooks.md').write_text('# After', encoding='utf-8')
        second = await toolset.call_tool('read_pyai_docs', {'topic': 'hooks'}, ctx, tools['read_pyai_docs'])

        assert (first, second) == ('# Before', '# After')

    def test_instructions_mention_the_tool(self) -> None:
        instructions = PydanticAIDocs[object]().get_instructions()
        assert isinstance(instructions, str)
        assert 'read_pyai_docs' in instructions

    def test_serialization_name(self) -> None:
        assert PydanticAIDocs.get_serialization_name() == 'PydanticAIDocs'


class TestThroughAgent:
    async def test_tool_returns_local_doc(self, tmp_path: Path) -> None:
        (tmp_path / 'capabilities').mkdir()
        (tmp_path / 'capabilities' / 'overview.md').write_text('# Capabilities doc', encoding='utf-8')

        def call_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('read_pyai_docs', {'topic': 'capabilities'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(call_then_finish), capabilities=[PydanticAIDocs(local_docs_path=tmp_path)])
        backend = LocalWorkspaceBackend(working_dir=tmp_path)
        result = await agent.run('go', workspace=backend)

        assert result.output == 'done'
        returns = [
            part.content
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'read_pyai_docs'
        ]
        assert returns == ['# Capabilities doc']

    async def test_remote_ref_overrides_the_installed_release(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Not a VCR test: the assertion is the requested URL, which a fake client records without network."""
        monkeypatch.setattr(pydantic_ai, '__version__', '2.69.0')
        monkeypatch.delenv('PYDANTIC_AI_HARNESS_DOCS_PATH', raising=False)
        requested = _install_fake_httpx(monkeypatch, text='# remote')

        def call_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('read_pyai_docs', {'topic': 'agent'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(call_then_finish), capabilities=[PydanticAIDocs(remote_ref='main')])

        assert (await agent.run('go')).output == 'done'
        assert requested == [f'{_REMOTE_DOCS}/agent.md']

    async def test_local_path_without_workspace_fails_the_run(self, tmp_path: Path) -> None:
        agent = Agent(TestModel(call_tools=[]), capabilities=[PydanticAIDocs(local_docs_path=tmp_path)])

        with pytest.raises(UserError, match='`PydanticAIDocs` needs a workspace'):
            await agent.run('go')

    async def test_no_local_path_needs_no_workspace(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv('PYDANTIC_AI_HARNESS_DOCS_PATH', raising=False)
        agent = Agent(TestModel(call_tools=[]), capabilities=[PydanticAIDocs()])

        assert (await agent.run('go')).output

    async def test_cache_is_isolated_between_run_workspaces(self, tmp_path: Path) -> None:
        first_root = tmp_path / 'first'
        second_root = tmp_path / 'second'
        for root, content in ((first_root, '# First workspace'), (second_root, '# Second workspace')):
            docs = root / 'docs'
            capabilities = docs / 'capabilities'
            capabilities.mkdir(parents=True)
            (capabilities / 'overview.md').write_text(content, encoding='utf-8')

        def call_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('read_pyai_docs', {'topic': 'capabilities'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(call_then_finish), capabilities=[PydanticAIDocs(local_docs_path=Path('docs'))])

        returned: list[str] = []
        for root in (first_root, second_root):
            backend = LocalWorkspaceBackend(working_dir=root)
            result = await agent.run('go', workspace=backend)
            returned.extend(
                part.content
                for message in result.all_messages()
                for part in message.parts
                if isinstance(part, ToolReturnPart)
                and part.tool_name == 'read_pyai_docs'
                and isinstance(part.content, str)
            )

        assert returned == ['# First workspace', '# Second workspace']

    @pytest.mark.parametrize('cache', [True, False])
    async def test_runs_under_a_durable_engine_that_refuses_runtime_function_toolsets(
        self, cache: bool, tmp_path: Path
    ) -> None:
        """Each run's copy contributes the toolset the engine registered, and still memoizes pages for its run only."""
        hooks = tmp_path / 'docs' / 'hooks.md'
        hooks.parent.mkdir()
        hooks.write_text('# First run', encoding='utf-8')

        def read_twice(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('read_pyai_docs', {'topic': 'hooks'})])
            if len(messages) == 3:
                # With caching, the run's cache serves its second read, so this edit shows only in the next run.
                hooks.write_text('# Second run', encoding='utf-8')
                return ModelResponse(parts=[ToolCallPart('read_pyai_docs', {'topic': 'hooks'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(read_twice),
            name='durable',
            capabilities=[
                LocalWorkspace(tmp_path),
                PydanticAIDocs(local_docs_path=Path('docs'), cache=cache),
                FunctionToolsetRejectingDurability(),
            ],
        )

        first = await agent.run('go')
        second = await agent.run('go')

        assert _docs_returns(first.all_messages()) == ['# First run', '# First run' if cache else '# Second run']
        assert _docs_returns(second.all_messages()) == ['# Second run', '# Second run']

    async def test_concurrent_runs_keep_their_own_cache(self, tmp_path: Path) -> None:
        roots = {'first': tmp_path / 'first', 'second': tmp_path / 'second'}
        for name, root in roots.items():
            (root / 'docs').mkdir(parents=True)
            (root / 'docs' / 'hooks.md').write_text(f'# {name}', encoding='utf-8')
        both_read = anyio.Event()
        reads = 0

        async def read_then_wait(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal reads
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('read_pyai_docs', {'topic': 'hooks'})])
            if len(messages) == 3:
                # Both runs have read and cached their page before either reads it again.
                reads += 1
                if reads == 2:
                    both_read.set()
                await both_read.wait()
                return ModelResponse(parts=[ToolCallPart('read_pyai_docs', {'topic': 'hooks'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(read_then_wait), capabilities=[PydanticAIDocs(local_docs_path=Path('docs'))])
        returned: dict[str, list[str]] = {}

        async def run(name: str) -> None:
            result = await agent.run('go', workspace=LocalWorkspaceBackend(working_dir=roots[name]))
            returned[name] = _docs_returns(result.all_messages())

        async with anyio.create_task_group() as tg:
            tg.start_soon(run, 'first')
            tg.start_soon(run, 'second')

        assert returned == {'first': ['# first', '# first'], 'second': ['# second', '# second']}
