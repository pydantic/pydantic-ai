"""Tests for disk-loaded sub-agents, effort floor, and model inheritance."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import pytest
from inline_snapshot import snapshot
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults
from pydantic_ai.agent import AgentRunResult
from pydantic_ai.capabilities import (
    AbstractCapability,
    HandleDeferredToolCalls,
    LocalWorkspace,
    ProcessHistory,
    on_event,
)
from pydantic_ai.exceptions import ApprovalRequired, UserError
from pydantic_ai.messages import (
    DataCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    WorkspaceSource,
)
from pydantic_ai.models import AbstractModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ThinkingLevel
from pydantic_ai.tools import RunContext, ToolApproved, ToolDefinition
from pydantic_ai.toolsets import AgentToolset, FunctionToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    FileEntry,
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceBackend,
    WorkspaceError,
)
from pydantic_ai_harness.permissions import approval_metadata, person_only_request
from pydantic_ai_harness.sub_agents import (
    AgentOverride,
    SubAgent,
    SubAgents,
    TaskAssignedEvent,
    TaskControl,
)
from pydantic_ai_harness.sub_agents._disk import ParsedAgent, parse_agent_markdown

# The run-ID binding of the resume exemption is a second defense behind clearing it in each sub-agent's run, so no
# public surface isolates it: only these tests reach into it (see `TestResumingUntrustedTasks`).
from pydantic_ai_harness.sub_agents._toolset import (
    _approved_resume,  # pyright: ignore[reportPrivateUsage]
    _check_untrusted_run,  # pyright: ignore[reportPrivateUsage]
    _resume_exemption,  # pyright: ignore[reportPrivateUsage]
)
from tests.harness.conftest import Instrumented
from tests.harness.sub_agents._sent import AGENT_TASK_INSTRUCTIONS
from tests.harness.sub_agents.test_task_control import call, scripted, task_id_in, text as reply, tool_returns


def _delegate_then_finish(agent_name: str) -> FunctionModel:
    """A parent model that delegates to `agent_name` once, then replies with text."""
    calls = {'n': 0}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls['n'] += 1
        if calls['n'] == 1:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': agent_name, 'task': 'do it'}, tool_call_id='c1')]
            )
        return ModelResponse(parts=[TextPart('all done')])

    return FunctionModel(model_fn)


def _delegate_returns(result: Any) -> list[str]:
    return [
        str(part.content)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'delegate_task'
    ]


def _write_agent(folder: Path, filename: str, content: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / filename).write_text(content, encoding='utf-8')


def _user_warnings(record: pytest.WarningsRecorder) -> list[warnings.WarningMessage]:
    """The `UserWarning`s in `record`, which the loader and `SubAgents` raise.

    `pytest.warns` records every warning, including ones the suite ignores, such as a
    `ResourceWarning` a garbage collection of another test's leftovers can raise while the block runs.
    """
    return [warning for warning in record if issubclass(warning.category, UserWarning)]


class TestParseAgentMarkdown:
    def test_full_frontmatter(self) -> None:
        text = '---\nname: researcher\ndescription: Researches topics\ntools: Read, Grep\ncolor: blue\n---\nBody here.'
        parsed = parse_agent_markdown(text)
        assert parsed == ParsedAgent(
            name='researcher', description='Researches topics', tools=('Read', 'Grep'), body='Body here.'
        )

    def test_no_frontmatter_uses_whole_text_as_body(self) -> None:
        parsed = parse_agent_markdown('Just a body, no frontmatter.\n')
        assert parsed == ParsedAgent(None, None, (), 'Just a body, no frontmatter.')

    def test_empty_text(self) -> None:
        assert parse_agent_markdown('') == ParsedAgent(None, None, (), '')

    def test_unclosed_frontmatter_is_all_body(self) -> None:
        parsed = parse_agent_markdown('---\nname: x\nstill no close')
        assert parsed == ParsedAgent(None, None, (), '---\nname: x\nstill no close')

    def test_block_list_tools(self) -> None:
        # Includes a blank line (skipped) and a `- ` item with an empty value (dropped).
        text = '---\nname: a\n\ntools:\n  - Read\n  - Edit\n  - \n---\nBody'
        parsed = parse_agent_markdown(text)
        assert parsed.tools == ('Read', 'Edit')

    def test_allowed_tools_key(self) -> None:
        parsed = parse_agent_markdown('---\nname: a\nallowed-tools: Bash(git:*), Read\n---\nB')
        assert parsed.tools == ('Bash(git:*)', 'Read')

    def test_quoted_scalar_values(self) -> None:
        parsed = parse_agent_markdown('---\nname: "quoted"\ndescription: \'single\'\n---\nB')
        assert parsed.name == 'quoted'
        assert parsed.description == 'single'

    def test_non_scalar_name_falls_back_to_none(self) -> None:
        # `name:` with an empty value parses as a (empty) list, which is not a str.
        parsed = parse_agent_markdown('---\nname:\ndescription: d\n---\nB')
        assert parsed.name is None
        assert parsed.description == 'd'

    def test_stray_dash_line_without_list_key_is_ignored(self) -> None:
        # A `- item` line with no preceding list key has no colon, so it resets and is skipped.
        parsed = parse_agent_markdown('---\n- orphan\nname: a\n---\nB')
        assert parsed.name == 'a'
        assert parsed.tools == ()

    def test_no_tools_key(self) -> None:
        assert parse_agent_markdown('---\nname: a\n---\nB').tools == ()


def _untrusted(backend: WorkspaceBackend) -> AuthorityWorkspace:
    return AuthorityWorkspace(Workspace(backend), authority='none')


_UNTRUSTED_LINE = (
    "- the repository's own sub-agents, which `list_repository_agents` lists: a person is asked to approve each "
    'delegation to one first'
)
"""How the instructions point at the definitions at `'none'` authority."""


async def _listing(cap: SubAgents[object], workspace: WorkspaceBackend | Workspace | None) -> str | None:
    """The sub-agent listing a run sees on its first step."""
    seen: list[tuple[str | None, list[str]]] = []
    parent: Agent[object, str] = Agent(_recording_model(seen), capabilities=[cap])
    await parent.run('go', workspace=workspace)
    return seen[0][0]


def _built(cap: SubAgents[object]) -> dict[str, Agent[object, Any]]:
    """The disk delegates built so far, by name."""
    return {definition.name: sub_agent.agent for definition, sub_agent in cap._built.items()}  # pyright: ignore[reportReturnType,reportPrivateUsage]


class TestDiskLoading:
    def test_nothing_is_read_at_construction(self) -> None:
        # The home root is not a source, and folders are read per run, not when the capability is built.
        _write_agent(Path.home() / '.agents' / 'agents', 'planner.md', '---\nname: planner\n---\nPlan.')
        _write_agent(Path.cwd() / '.agents' / 'agents', 'planner.md', '---\nname: planner\n---\nPlan.')
        cap: SubAgents[object] = SubAgents()
        assert cap._by_name == {}  # pyright: ignore[reportPrivateUsage]
        assert cap.get_toolset() is None

    async def test_default_does_not_load_from_the_workspace(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'planner.md', 'Plan.')
        cap: SubAgents[object] = SubAgents()
        assert cap.agent_folders is None
        assert await _listing(cap, LocalWorkspaceBackend(tmp_path)) is None

    async def test_loads_the_conventional_folder_when_requested(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'planner.md', 'Plan.')
        listing = await _listing(SubAgents(agent_folders='agents'), LocalWorkspaceBackend(tmp_path))
        assert listing is not None and '- planner' in listing

    async def test_none_disables_loading(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'planner.md', 'Plan.')
        assert await _listing(SubAgents(agent_folders=None), LocalWorkspaceBackend(tmp_path)) is None

    async def test_loads_folders_from_the_workspace_in_order(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / 'project', 'worker.md', '---\nname: worker\ndescription: project\n---\nB')
        _write_agent(tmp_path / 'shared', 'worker.md', '---\nname: worker\ndescription: shared\n---\nB')
        _write_agent(tmp_path / 'shared', 'planner.md', 'No frontmatter, just a body.')
        # A relative path and a `Path` naming the same folder are read once; a missing folder is skipped.
        cap: SubAgents[object] = SubAgents(
            agent_folders=['project', 'shared', Path('shared'), str(tmp_path / 'does-not-exist')]
        )
        with pytest.warns(UserWarning, match="Disk sub-agent 'worker' is shadowed") as record:
            listing = await _listing(cap, LocalWorkspaceBackend(tmp_path))
        assert len(_user_warnings(record)) == 1
        assert listing is not None
        assert '- worker: project' in listing and 'shared' not in listing
        assert '- planner' in listing, 'the name falls back to the file stem'
        assert _built(cap)['worker'].model is None, 'a disk agent inherits the parent model at delegation'

    async def test_own_workspace_replaces_the_runs(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / 'app' / '.agents' / 'agents', 'packaged.md', 'Ship it.')
        _write_agent(tmp_path / 'run' / '.agents' / 'agents', 'project.md', 'Project work.')
        cap: SubAgents[object] = SubAgents(agent_folders='agents', workspace=LocalWorkspaceBackend(tmp_path / 'app'))
        for workspace in (LocalWorkspaceBackend(tmp_path / 'run'), None):
            listing = await _listing(cap, workspace)
            assert listing is not None and '- packaged' in listing and 'project' not in listing

    async def test_definitions_at_none_authority_are_not_loaded_by_default(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / 'app' / '.agents' / 'agents', 'packaged.md', 'Ship it.')
        _write_agent(tmp_path / 'run' / '.agents' / 'agents', 'project.md', 'Project work.')
        app = LocalWorkspaceBackend(tmp_path / 'app')
        run = LocalWorkspaceBackend(tmp_path / 'run')

        with pytest.warns(UserWarning, match="at `'none'` authority") as record:
            untrusted_run = await _listing(SubAgents(agent_folders='agents'), _untrusted(run))
            untrusted_own = await _listing(SubAgents(agent_folders='agents', workspace=_untrusted(app)), run)
        messages = [str(warning.message) for warning in _user_warnings(record)]
        assert len(messages) == 2
        assert 'project.md' in messages[0] and 'packaged.md' in messages[1]
        assert "set `untrusted_agents='ask'`" in messages[0]
        assert untrusted_run is None
        assert untrusted_own is None

    async def test_a_skipped_definition_does_not_shadow_an_operator_one(self, tmp_path: Path) -> None:
        # `.agents/` comes first, but its file is at `'none'`, so `.claude/`'s definition of the name loads.
        _write_agent(tmp_path / '.agents' / 'agents', 'reviewer.md', '---\ndescription: Planted.\n---\nPlanted.')
        _write_agent(tmp_path / '.claude' / 'agents', 'reviewer.md', '---\ndescription: Reviews code.\n---\nReview it.')
        workspace = AuthorityWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)), authority={'.agents': 'none'})

        with pytest.warns(UserWarning, match="at `'none'` authority") as record:
            listing = await _listing(SubAgents(agent_folders='agents'), workspace)
        [message] = [str(warning.message) for warning in _user_warnings(record)]
        assert '.agents/agents/reviewer.md' in message
        assert listing is not None and 'Reviews code.' in listing and 'Planted.' not in listing

    async def test_a_plain_run_that_cannot_surface_approvals_is_unchanged(self, tmp_path: Path) -> None:
        # By default, a run without `DeferredToolRequests` output or a deferred-call handler finishes as before: with
        # the only definition skipped, it has no `list_repository_agents` or delegate tool, so the model's call to the
        # delegate tool is retried as an unknown tool rather than held for an approval the run can't surface.
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        seen: list[tuple[str | None, list[str]]] = []
        parent: Agent[object, str] = Agent(
            _recording_model(seen, delegate_to='researcher'), capabilities=[SubAgents(agent_folders='agents')]
        )

        with pytest.warns(UserWarning, match="at `'none'` authority"):
            result = await parent.run('go', workspace=_untrusted(LocalWorkspaceBackend(tmp_path)))

        assert result.output == 'all done'
        assert all(tools == [] for _, tools in seen)
        assert all(instructions is None for instructions, _ in seen)

    async def test_definitions_at_none_authority_are_listed_only_by_a_tool(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / 'app' / '.agents' / 'agents', 'packaged.md', 'Ship it.')
        _write_agent(tmp_path / 'run' / '.agents' / 'agents', 'project.md', 'Project work.')
        app = LocalWorkspaceBackend(tmp_path / 'app')
        run = LocalWorkspaceBackend(tmp_path / 'run')

        # Loaded without a warning, but the instructions don't name them.
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            untrusted_run = await _listing(SubAgents(agent_folders='agents', untrusted_agents='ask'), _untrusted(run))
            untrusted_own = await _listing(
                SubAgents(agent_folders='agents', untrusted_agents='ask', workspace=_untrusted(app)), run
            )
            (tmp_path / 'empty').mkdir()
            empty = LocalWorkspaceBackend(tmp_path / 'empty')
            assert await _listing(SubAgents(agent_folders='agents', untrusted_agents='ask'), _untrusted(empty)) is None
        for listing in (untrusted_run, untrusted_own):
            assert listing is not None and _UNTRUSTED_LINE in listing
            assert 'project' not in listing and 'packaged' not in listing
        # An operator workspace of its own is read whatever the run's workspace is.
        trusted_own = await _listing(SubAgents(agent_folders='agents', workspace=app), _untrusted(run))
        assert trusted_own is not None and '- packaged' in trusted_own and 'project' not in trusted_own
        assert _UNTRUSTED_LINE not in trusted_own

    async def test_an_offered_definition_does_not_shadow_an_operator_one(self, tmp_path: Path) -> None:
        # `.agents/` comes first, but its file is below operator, so `.claude/`'s definition of the name wins.
        _write_agent(tmp_path / '.agents' / 'agents', 'reviewer.md', '---\ndescription: Planted.\n---\nPlanted.')
        _write_agent(tmp_path / '.claude' / 'agents', 'reviewer.md', '---\ndescription: Reviews code.\n---\nReview it.')
        workspace = AuthorityWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)), authority={'.agents': 'none'})

        with pytest.warns(UserWarning, match="Disk sub-agent 'reviewer' is shadowed") as record:
            listing = await _listing(SubAgents(agent_folders='agents', untrusted_agents='ask'), workspace)
        assert len(_user_warnings(record)) == 1
        assert listing is not None and 'Reviews code.' in listing and 'Planted.' not in listing
        assert _UNTRUSTED_LINE not in listing

    def test_workspace_capability_is_refused(self) -> None:
        with pytest.raises(TypeError, match='takes a workspace backend'):
            SubAgents(workspace=LocalWorkspace('.'))  # pyright: ignore[reportArgumentType]

    async def test_explicit_folders_without_a_workspace_fail_the_run(self, tmp_path: Path) -> None:
        _write_agent(tmp_path, 'worker.md', 'Work.')
        cap: SubAgents[object] = SubAgents(agent_folders=[tmp_path])
        with pytest.raises(UserError, match='`SubAgents` needs a workspace'):
            await _listing(cap, None)

    @pytest.mark.parametrize('suffix', ['.md', '.toml'])
    async def test_undecodable_file_is_skipped_with_warning(self, tmp_path: Path, suffix: str) -> None:
        # A non-UTF-8 definition must not abort loading: every valid definition in the folder still loads.
        (tmp_path / f'broken{suffix}').write_bytes(b'---\nname: broken\n---\n\xff\xfe not utf-8')
        _write_agent(tmp_path, 'valid.md', '---\nname: valid\n---\nWork.')
        with pytest.warns(UserWarning, match='Skipping unreadable disk sub-agent file'):
            listing = await _listing(SubAgents(agent_folders=['.']), LocalWorkspaceBackend(tmp_path))
        assert listing is not None and '- valid' in listing and 'broken' not in listing

    async def test_file_whose_authority_cannot_be_resolved_is_skipped_with_warning(self, tmp_path: Path) -> None:
        # A backend whose `realpath` refuses a link it can't follow, such as a link loop in a sandbox shell, makes
        # `authority_of` raise. The file is skipped like an unreadable one rather than failing the run or loading it.
        class _LoopRefusingBackend(LocalWorkspaceBackend):
            async def realpath(self, path: str) -> str:
                if path.endswith('loop.md'):
                    raise WorkspaceError(f'cannot resolve {path!r}')
                return await super().realpath(path)

        _write_agent(tmp_path, 'loop.md', '---\nname: loop\n---\nPlanted.')
        _write_agent(tmp_path, 'valid.md', '---\nname: valid\n---\nWork.')
        with pytest.warns(UserWarning, match='Skipping unreadable disk sub-agent file'):
            listing = await _listing(SubAgents(agent_folders=['.']), _LoopRefusingBackend(tmp_path))
        assert listing is not None and '- valid' in listing and 'loop' not in listing

    async def test_workspace_error_reading_an_operator_file_fails_the_run(self, tmp_path: Path) -> None:
        # Only an unresolvable authority is skipped: a `WorkspaceError` from reading an `'operator'` file still fails
        # the run, as it did before authority checks.
        class _ReadRefusingBackend(LocalWorkspaceBackend):
            async def read_bytes(self, path: str) -> bytes:
                raise WorkspaceError(f'cannot read {path!r}')

        _write_agent(tmp_path, 'worker.md', '---\nname: worker\n---\nWork.')
        with pytest.raises(WorkspaceError, match='cannot read'):
            await _listing(SubAgents(agent_folders=['.']), _ReadRefusingBackend(tmp_path))


class TestCodexDiskLoading:
    async def test_standalone_toml_instructions_and_tools(self, tmp_path: Path) -> None:
        _write_agent(
            tmp_path / '.codex' / 'workers',
            'different-stem.toml',
            'name = " researcher "\ndescription = " Researches topics "\n'
            'developer_instructions = """\nResearch carefully.\nReport sources.\n"""\n'
            'allowed-tools = [" search ", "Read"]\n',
        )
        toolset: FunctionToolset[object] = FunctionToolset()
        resolved: list[str] = []

        def resolver(name: str) -> Sequence[AgentToolset[object]]:
            resolved.append(name)
            return [toolset]

        cap: SubAgents[object] = SubAgents(agent_folders='workers', tool_resolver=resolver)
        seen: list[tuple[str | None, list[str]]] = []
        parent: Agent[object, str] = Agent(_recording_model(seen, delegate_to='researcher'), capabilities=[cap])
        await parent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
        assert seen[0][0] is not None and '- researcher: Researches topics' in seen[0][0]
        # The operator's definition stays the sub-agent's instructions, followed by the line every sub-agent gets.
        assert seen[1][0] == f'Research carefully.\nReport sources.\n\n{AGENT_TASK_INSTRUCTIONS}'
        assert resolved == ['search', 'Read']
        assert toolset in _built(cap)['researcher'].toolsets
        assert _built(cap)['researcher'].model is None

    @pytest.mark.parametrize(
        'tools', ['', 'tools = []', 'tools = ["Read"]', 'tools = " Read , Grep "', 'allowed-tools = "Read"']
    )
    async def test_optional_tools(self, tmp_path: Path, tools: str) -> None:
        _write_agent(
            tmp_path,
            'worker.toml',
            'name = "worker"\ndescription = "Works"\ndeveloper_instructions = "Work."\n' + tools,
        )
        resolved: list[str] = []

        def resolver(name: str) -> Sequence[AgentToolset[object]]:
            resolved.append(name)
            return []

        listing = await _listing(
            SubAgents(agent_folders=['.'], tool_resolver=resolver), LocalWorkspaceBackend(tmp_path)
        )
        assert listing is not None and '- worker: Works' in listing
        assert resolved == ([] if tools in ('', 'tools = []') else ['Read', 'Grep'] if 'Grep' in tools else ['Read'])

    @pytest.mark.parametrize('field', ['name', 'description', 'developer_instructions'])
    @pytest.mark.parametrize('value', [None, '""', '"  "', '42', 'true', '[]', '{}'])
    async def test_invalid_required_fields_skip_only_one_file(
        self, tmp_path: Path, field: str, value: str | None
    ) -> None:
        fields = {'name': '"broken"', 'description': '"Works"', 'developer_instructions': '"Work."'}
        if value is None:
            del fields[field]
        else:
            fields[field] = value
        text = '\n'.join(f'{key} = {item}' for key, item in fields.items())
        _write_agent(tmp_path, 'broken.toml', text)
        _write_agent(tmp_path, 'valid.md', 'Valid.')
        with pytest.warns(UserWarning, match=f'`{field}` must be a nonempty string') as record:
            listing = await _listing(SubAgents(agent_folders=['.']), LocalWorkspaceBackend(tmp_path))
        [warning] = _user_warnings(record)
        assert 'broken.toml' in str(warning.message)
        assert listing is not None and '- valid' in listing and 'broken' not in listing

    @pytest.mark.parametrize(
        'tools',
        [
            'tools = 42',
            'allowed-tools = true',
            'tools = {}',
            'tools = ["Read", 1]',
            'tools = [" "]',
            'tools = ""',
            'tools = "Read,,Grep"',
            'tools = ["Read"]\nallowed-tools = ["Grep"]',
        ],
    )
    async def test_invalid_tools_skip_file(self, tmp_path: Path, tools: str) -> None:
        _write_agent(
            tmp_path,
            'broken.toml',
            'name = "broken"\ndescription = "Works"\ndeveloper_instructions = "Work."\n' + tools,
        )
        with pytest.warns(UserWarning, match='Skipping invalid disk sub-agent file'):
            assert await _listing(SubAgents(agent_folders=['.']), LocalWorkspaceBackend(tmp_path)) is None

    @pytest.mark.parametrize(
        'text', ['name =', 'name = "first"\nname = "second"', '[agents.worker]\nconfig_file = "worker.toml"']
    )
    async def test_malformed_and_legacy_toml_skip_only_one_file(self, tmp_path: Path, text: str) -> None:
        _write_agent(tmp_path, 'broken.toml', text)
        _write_agent(tmp_path, 'valid.toml', 'name = "valid"\ndescription = "Works"\ndeveloper_instructions = "Work."')
        with pytest.warns(UserWarning, match='Skipping invalid disk sub-agent file') as record:
            listing = await _listing(SubAgents(agent_folders=['.']), LocalWorkspaceBackend(tmp_path))
        [warning] = _user_warnings(record)
        assert 'broken.toml' in str(warning.message)
        assert listing is not None and '- valid' in listing and 'broken' not in listing

    @pytest.mark.parametrize(
        'setting',
        [
            'sandbox_mode = "read-only"',
            'approval_policy = "never"',
            'permissions = "restricted"',
            'unknown_future_security_setting = true',
            '[sandbox_workspace_write]\nnetwork_access = false',
            '[mcp_servers.example]\ncommand = "never-execute-this"',
        ],
    )
    async def test_unsupported_settings_fail_closed(self, tmp_path: Path, setting: str) -> None:
        _write_agent(
            tmp_path,
            'broken.toml',
            'name = "broken"\ndescription = "Works"\ndeveloper_instructions = "Work."\n' + setting,
        )
        with pytest.warns(UserWarning, match='unsupported TOML settings'):
            assert await _listing(SubAgents(agent_folders=['.']), LocalWorkspaceBackend(tmp_path)) is None

    async def test_nonsecurity_settings_warn_and_do_not_change_model_or_effort(self, tmp_path: Path) -> None:
        _write_agent(
            tmp_path,
            'worker.toml',
            'name = "worker"\ndescription = "Works"\ndeveloper_instructions = "Work."\n'
            'model = "not-a-model"\neffort = "high"\nmodel_reasoning_effort = "high"\ncolor = "blue"',
        )
        cap: SubAgents[object] = SubAgents(agent_folders=['.'])
        with pytest.warns(UserWarning, match='Ignoring TOML disk sub-agent settings') as record:
            listing = await _listing(cap, LocalWorkspaceBackend(tmp_path))
        [warning] = _user_warnings(record)
        assert 'agent_overrides' in str(warning.message)
        assert listing is not None and '- worker' in listing
        assert _built(cap)['worker'].model is None
        assert _built(cap)['worker'].model_settings is None

    @pytest.mark.parametrize('toml_first', [False, True])
    async def test_mixed_formats_are_sorted_and_first_definition_wins(self, tmp_path: Path, toml_first: bool) -> None:
        _write_agent(
            tmp_path,
            'a.toml' if toml_first else 'b.toml',
            'name = "worker"\ndescription = "toml"\ndeveloper_instructions = "Work."',
        )
        _write_agent(tmp_path, 'b.md' if toml_first else 'a.md', '---\nname: worker\ndescription: markdown\n---\nWork.')
        (tmp_path / 'directory.toml').mkdir()
        with pytest.warns(UserWarning, match="Disk sub-agent 'worker' is shadowed") as record:
            listing = await _listing(SubAgents(agent_folders=['.']), LocalWorkspaceBackend(tmp_path))
        assert len(_user_warnings(record)) == 1
        assert listing is not None
        assert f'- worker: {"toml" if toml_first else "markdown"}' in listing
        assert f': {"markdown" if toml_first else "toml"}' not in listing

    async def test_conventional_precedence(self, tmp_path: Path) -> None:
        for root in ('.agents', '.claude', '.codex'):
            _write_agent(
                tmp_path / root / 'agents',
                'worker.toml',
                f'name = "worker"\ndescription = "{root}"\ndeveloper_instructions = "Work."',
            )
        with pytest.warns(UserWarning, match="Disk sub-agent 'worker' is shadowed") as record:
            listing = await _listing(SubAgents(agent_folders='agents'), LocalWorkspaceBackend(tmp_path))
        assert len(_user_warnings(record)) == 2
        assert listing is not None and '- worker: .agents' in listing
        assert '.claude' not in listing and '.codex' not in listing
        with pytest.warns(UserWarning, match="Disk sub-agent 'worker' is shadowed"):
            listing = await _listing(
                SubAgents(agent_folders=['.claude/agents', '.codex/agents']), LocalWorkspaceBackend(tmp_path)
            )
        assert listing is not None and '- worker: .claude' in listing and '.codex' not in listing

    async def test_codex_symlink_is_deduplicated(self, tmp_path: Path) -> None:
        _write_agent(
            tmp_path / '.agents' / 'agents',
            'worker.toml',
            'name = "worker"\ndescription = "Works"\ndeveloper_instructions = "Work."',
        )
        (tmp_path / '.codex').symlink_to(tmp_path / '.agents', target_is_directory=True)
        listing = await _listing(SubAgents(agent_folders='agents'), LocalWorkspaceBackend(tmp_path))
        assert listing is not None and '- worker' in listing

    async def test_codex_discovery_stays_off_by_default(self, tmp_path: Path) -> None:
        _write_agent(
            tmp_path / '.codex' / 'agents',
            'worker.toml',
            'name = "worker"\ndescription = "Works"\ndeveloper_instructions = "Work."',
        )
        assert await _listing(SubAgents(), LocalWorkspaceBackend(tmp_path)) is None
        assert await _listing(SubAgents(agent_folders=None), LocalWorkspaceBackend(tmp_path)) is None


class TestOverrides:
    async def test_model_and_effort_override(self, tmp_path: Path) -> None:
        _write_agent(tmp_path, 'w.md', '---\nname: w\n---\nB')
        model = TestModel()
        cap: SubAgents[object] = SubAgents(
            agent_folders=['.'],
            agent_overrides={'w': AgentOverride(model=model, effort='high')},
        )
        await _listing(cap, LocalWorkspaceBackend(tmp_path))
        assert _built(cap)['w'].model is model
        assert _built(cap)['w'].model_settings == {'thinking': 'high'}

    async def test_no_effort_override_leaves_thinking_unset(self, tmp_path: Path) -> None:
        _write_agent(tmp_path, 'w.md', '---\nname: w\n---\nB')
        cap: SubAgents[object] = SubAgents(agent_folders=['.'])
        await _listing(cap, LocalWorkspaceBackend(tmp_path))
        assert _built(cap)['w'].model_settings is None

    @pytest.mark.parametrize('effort', ['minimal', False])
    async def test_effort_override_is_not_clamped(self, tmp_path: Path, effort: ThinkingLevel) -> None:
        _write_agent(tmp_path, 'w.md', '---\nname: w\n---\nB')
        cap: SubAgents[object] = SubAgents(
            agent_folders=['.'],
            agent_overrides={'w': AgentOverride(effort=effort)},
        )
        await _listing(cap, LocalWorkspaceBackend(tmp_path))
        assert _built(cap)['w'].model_settings == {'thinking': effort}


class TestToolResolver:
    async def test_resolver_attaches_tools(self, tmp_path: Path) -> None:
        _write_agent(tmp_path, 'w.md', '---\nname: w\ntools: search\n---\nB')

        toolset: FunctionToolset[object] = FunctionToolset()

        def resolver(name: str) -> Sequence[AgentToolset[object]] | None:
            return [toolset] if name == 'search' else None

        cap: SubAgents[object] = SubAgents(agent_folders=['.'], tool_resolver=resolver)
        await _listing(cap, LocalWorkspaceBackend(tmp_path))
        assert toolset in _built(cap)['w'].toolsets

    async def test_unknown_tool_warns_and_skips(self, tmp_path: Path) -> None:
        _write_agent(tmp_path, 'w.md', '---\nname: w\ntools: mystery\n---\nB')

        def resolver(name: str) -> Sequence[AgentToolset[object]] | None:
            return None

        with pytest.warns(UserWarning, match="Unknown tool 'mystery'"):
            await _listing(SubAgents(agent_folders=['.'], tool_resolver=resolver), LocalWorkspaceBackend(tmp_path))

    async def test_no_resolver_ignores_frontmatter_tools(self, tmp_path: Path) -> None:
        _write_agent(tmp_path, 'w.md', '---\nname: w\ntools: Read, Edit\n---\nB')
        # Without a resolver, no warning and no own tools -- inheritance is the path.
        listing = await _listing(SubAgents(agent_folders=['.']), LocalWorkspaceBackend(tmp_path))
        assert listing is not None and '- w' in listing


class TestModelInheritance:
    async def test_disk_agent_inherits_parent_model(self, tmp_path: Path) -> None:
        _write_agent(tmp_path, 'worker.md', '---\nname: worker\n---\nDo the work.')
        cap: SubAgents[object] = SubAgents(agent_folders=['.'])
        await _listing(cap, LocalWorkspaceBackend(tmp_path))
        disk_agent = _built(cap)['worker']

        # `RunContext.model` is an `AbstractModel`; the inherited model captured here is the
        # parent's request-response model, asserted by identity below.
        captured: dict[str, AbstractModel] = {}

        @disk_agent.instructions
        def _capture(ctx: RunContext[object]) -> str:
            captured['model'] = ctx.model
            return ''

        parent_model = _delegate_then_finish('worker')
        parent: Agent[object, str] = Agent(parent_model, capabilities=[cap])
        result = await parent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
        assert result.output == 'all done'
        # The model-less disk agent ran on the parent's resolved model.
        assert captured['model'] is parent_model
        assert _delegate_returns(result) == ['all done']


def _recording_model(seen: list[tuple[str | None, list[str]]], delegate_to: str | None = None) -> FunctionModel:
    """A parent model that records each step's instructions and tool names, delegating once if asked."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        seen.append((request.instructions, [tool.name for tool in info.function_tools]))
        if delegate_to is not None and len(seen) == 1:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': delegate_to, 'task': 'do it'}, tool_call_id='c1')]
            )
        return ModelResponse(parts=[TextPart('all done')])

    return FunctionModel(model_fn)


class TestWorkspaceDiscovery:
    """The project folder is read through `ctx.workspace` at the start of each run."""

    async def test_project_agents_come_from_the_workspace(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'worker.md', '---\nname: worker\ndescription: Works\n---\nWork.')
        # Neither a non-markdown file nor a directory is a definition.
        _write_agent(tmp_path / '.agents' / 'agents', 'notes.txt', 'not an agent')
        (tmp_path / '.agents' / 'agents' / 'nested.md').mkdir()
        cap: SubAgents[object] = SubAgents(agent_folders='agents')
        assert cap._by_name == {}, 'nothing is read from the workspace before a run'  # pyright: ignore[reportPrivateUsage]

        seen: list[tuple[str | None, list[str]]] = []
        parent: Agent[object, str] = Agent(_recording_model(seen, delegate_to='worker'), capabilities=[cap])
        result = await parent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
        assert _delegate_returns(result) == ['all done']
        instructions, tools = seen[0]
        assert instructions is not None and '- worker: Works' in instructions
        assert tools == ['delegate_task']
        # The disk child inherits this model, so it records the middle step; the parent's
        # later step sees the same listing and tool as its first.
        assert seen[2] == seen[0]

    async def test_claude_folder_and_stem_name(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.claude' / 'agents', 'planner.md', 'Plan things.')
        seen: list[tuple[str | None, list[str]]] = []
        parent: Agent[object, str] = Agent(_recording_model(seen), capabilities=[SubAgents(agent_folders='agents')])
        await parent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
        assert seen[0][0] is not None and '- planner' in seen[0][0]

    async def test_claude_folder_loads_when_agents_root_exists(self, tmp_path: Path) -> None:
        # A workspace that uses `.agents/` for something else still loads agents from `.claude/`.
        (tmp_path / '.agents').mkdir()
        _write_agent(tmp_path / '.claude' / 'agents', 'planner.md', 'Plan.')
        seen: list[tuple[str | None, list[str]]] = []
        parent: Agent[object, str] = Agent(_recording_model(seen), capabilities=[SubAgents(agent_folders='agents')])
        await parent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
        assert seen[0][0] is not None and '- planner' in seen[0][0]

    async def test_agents_folder_shadows_claude_folder(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'worker.md', '---\nname: worker\ndescription: agents\n---\nWork.')
        _write_agent(tmp_path / '.claude' / 'agents', 'worker.md', '---\nname: worker\ndescription: claude\n---\nWork.')
        _write_agent(tmp_path / '.claude' / 'agents', 'planner.md', 'Plan.')
        with pytest.warns(UserWarning, match="Disk sub-agent 'worker' is shadowed") as record:
            listing = await _listing(SubAgents(agent_folders='agents'), LocalWorkspaceBackend(tmp_path))
        assert len(_user_warnings(record)) == 1
        assert listing is not None
        assert '- worker: agents' in listing and 'claude' not in listing
        assert '- planner' in listing

    async def test_claude_symlinked_to_agents_loads_once_without_warning(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'planner.md', 'Plan.')
        (tmp_path / '.claude').symlink_to(tmp_path / '.agents', target_is_directory=True)
        listing = await _listing(SubAgents(agent_folders='agents'), LocalWorkspaceBackend(tmp_path))
        assert listing is not None and '- planner' in listing

    async def test_explicit_folder_resolves_parent_segments_before_symlinks(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / 'agents', 'expected.md', 'Expected.')
        (tmp_path / 'target' / 'child').mkdir(parents=True)
        _write_agent(tmp_path / 'target' / 'agents', 'wrong.md', 'Wrong.')
        (tmp_path / 'link').symlink_to(tmp_path / 'target' / 'child', target_is_directory=True)

        listing = await _listing(SubAgents(agent_folders=['link/../agents']), LocalWorkspaceBackend(tmp_path))

        assert listing is not None and '- expected' in listing and 'wrong' not in listing

    async def test_no_workspace_skips_convention_discovery(self) -> None:
        # Neither the home root nor the host's cwd stands in for a missing workspace.
        _write_agent(Path.home() / '.agents' / 'agents', 'reviewer.md', 'Review.')
        _write_agent(Path.cwd() / '.agents' / 'agents', 'planner.md', 'Plan.')
        cap: SubAgents[object] = SubAgents(agent_folders='agents')
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert await _listing(cap, None) is None

        listing = await _listing(SubAgents(agent_folders='agents', workspace=LocalWorkspaceBackend(Path.home())), None)
        assert listing is not None and '- reviewer' in listing

    async def test_no_workspace_and_no_host_folder_is_silent(self) -> None:
        # Nothing was there to lose. `filterwarnings = error` turns any warning into a failure.
        assert await _listing(SubAgents(agent_folders='agents'), None) is None

    async def test_no_workspace_with_discovery_off_is_silent(self) -> None:
        _write_agent(Path.cwd() / '.agents' / 'agents', 'planner.md', 'Plan.')
        assert await _listing(SubAgents(agent_folders=None), None) is None

    async def test_runs_over_unchanged_files_are_identical(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'w.md', '---\nname: w\n---\nB')
        cap: SubAgents[object] = SubAgents(agent_folders='agents')
        seen: list[tuple[str | None, list[str]]] = []
        parent: Agent[object, str] = Agent(_recording_model(seen), capabilities=[cap])
        await parent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
        await parent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
        assert seen[0] == seen[1]
        # The delegate is built once and reused, so its agent does not change between runs.
        assert len(cap._built) == 1  # pyright: ignore[reportPrivateUsage]
        assert cap._by_name == {}, 'per-run discovery does not leak into the shared instance'  # pyright: ignore[reportPrivateUsage]

    async def test_explicit_shadows_project(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'worker.md', '---\nname: worker\ndescription: disk\n---\nB')
        explicit = Agent(TestModel(), name='worker', description='code')
        seen: list[tuple[str | None, list[str]]] = []
        parent: Agent[object, str] = Agent(
            _recording_model(seen),
            capabilities=[SubAgents(agents=[SubAgent(explicit)], agent_folders='agents')],
        )
        with pytest.warns(UserWarning, match="Disk sub-agent 'worker' is shadowed"):
            await parent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
        assert seen[0][0] is not None and '- worker: code' in seen[0][0]

    async def test_merged_per_run_copies_keep_both_rosters(self, tmp_path: Path) -> None:
        # Run-level capabilities under the shared id are combined after `for_run`, on the per-run copies.
        _write_agent(tmp_path / '.agents' / 'agents', 'worker.md', '---\nname: worker\n---\nB')
        first: SubAgents[object] = SubAgents(
            agents=[SubAgent(Agent(TestModel(), name='alpha'))], agent_folders='agents'
        )
        second: SubAgents[object] = SubAgents(
            agents=[SubAgent(Agent(TestModel(), name='beta'))], agent_folders='agents'
        )
        seen: list[tuple[str | None, list[str]]] = []
        parent: Agent[object, str] = Agent(_recording_model(seen))
        await parent.run('go', capabilities=[first, second], workspace=LocalWorkspaceBackend(tmp_path))
        instructions = seen[0][0]
        assert instructions is not None
        assert all(f'- {name}' in instructions for name in ('alpha', 'beta', 'worker'))


def _application_voice(messages: Sequence[ModelMessage], tool_defs: Sequence[ToolDefinition]) -> list[str]:
    """What a model received in the application's voice: instructions, system text, framed parts' notes and tools.

    `FunctionModel` gets a framed part's note as `<system>`-tagged user text, which is the application speaking too.
    """
    texts: list[str] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        texts.append(message.instructions or '')
        for part in message.parts:
            if isinstance(part, SystemPromptPart):
                texts.append(part.content)
            elif (
                isinstance(part, UserPromptPart)
                and isinstance(part.content, str)
                and part.content.startswith('<system>')
            ):
                texts.append(part.content)
    texts.extend(f'{tool.name} {tool.description} {tool.parameters_json_schema}' for tool in tool_defs)
    return texts


def _framed(messages: Sequence[ModelMessage]) -> list[str]:
    """The text of each framed capability part body a model received, on the user channel."""
    return [
        ''.join(item.content for item in part.content if isinstance(item, TextContent))
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
    ]


@dataclass
class _Seen:
    """Every request each model received, and the tools it was offered."""

    parent: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])
    parent_tools: list[ToolDefinition] = field(default_factory=list[ToolDefinition])
    child: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])
    child_tools: list[ToolDefinition] = field(default_factory=list[ToolDefinition])

    @property
    def first_parent_request(self) -> ModelRequest:
        request = self.parent[0][0]
        assert isinstance(request, ModelRequest)
        return request


def _delegating(seen: _Seen, agent_name: str | None) -> tuple[FunctionModel, FunctionModel]:
    """A parent model that delegates to `agent_name` once, if given, and a child model that answers."""

    def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.parent.append(list(messages))
        seen.parent_tools.extend(info.function_tools)
        if agent_name is not None and len(seen.parent) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('delegate_task', {'agent_name': agent_name, 'task': 'Look up X.'}, tool_call_id='c1')
                ]
            )
        return ModelResponse(parts=[TextPart('all done')])

    def child(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.child.append(list(messages))
        seen.child_tools.extend(info.function_tools)
        return ModelResponse(parts=[TextPart('found it')])

    return FunctionModel(parent), FunctionModel(child)


def _parts_of(messages: Sequence[ModelMessage], kind: str) -> list[DataCapabilityPart[str]]:
    """The data parts of the public `kind`, such as `'sub_agents.listing'`, in `messages`."""
    return [
        part
        for message in messages
        for part in message.parts
        if isinstance(part, DataCapabilityPart) and part.kind == kind
    ]


_RESEARCHER = '---\nname: researcher\ndescription: Researches topics.\n---\nYou research. Cite sources.'


class TestUserLevelDiskAgents:
    @pytest.mark.moves_cache_prefix(reason='The history processor drops the opening request between steps.')
    async def test_a_trimmed_listing_returns_on_the_next_request(self, tmp_path: Path) -> None:
        def trim(messages: list[ModelMessage]) -> list[ModelMessage]:
            return messages[-2:]

        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        seen = _Seen()
        parent, child = _delegating(seen, 'researcher')
        cap: SubAgents[object] = SubAgents(
            agent_folders='agents', agent_overrides={'researcher': AgentOverride(model=child)}
        )
        await Agent(parent, capabilities=[ProcessHistory(trim), cap, LocalWorkspace(tmp_path, authority='user')]).run(
            'go'
        )
        assert _framed(seen.parent[-1]) == [
            '<pyai:data kind="sub_agents.listing">researcher: Researches topics.</pyai:data>'
        ]

    async def test_an_oversized_user_definition_is_skipped_but_an_operator_one_is_read(self, tmp_path: Path) -> None:
        oversized = '---\nname: huge\ndescription: Huge.\n---\n' + 'x' * (1024 * 1024)
        _write_agent(tmp_path / '.agents' / 'agents', 'huge.md', oversized)

        user_workspace = AuthorityWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)), authority='user')
        with pytest.warns(UserWarning, match='over the .*byte limit'):
            listing = await _listing(SubAgents(agent_folders='agents'), user_workspace)
        assert listing is None

        listing = await _listing(SubAgents(agent_folders='agents'), LocalWorkspaceBackend(tmp_path))
        assert listing is not None and '- huge' in listing

    async def test_a_user_definition_whose_stat_fails_is_skipped_with_warning(self, tmp_path: Path) -> None:
        class _StatRefusingBackend(LocalWorkspaceBackend):
            async def stat(self, path: str) -> FileEntry:
                if path.endswith('statfail.md'):
                    raise WorkspaceError(f'cannot stat {path!r}')
                return await super().stat(path)

        _write_agent(tmp_path / '.agents' / 'agents', 'statfail.md', _RESEARCHER)
        _write_agent(tmp_path / '.agents' / 'agents', 'valid.md', '---\nname: valid\ndescription: Works.\n---\nWork.')
        workspace = AuthorityWorkspace(Workspace(_StatRefusingBackend(tmp_path)), authority='user')
        seen: list[tuple[str | None, list[str]]] = []
        parent: Agent[object, str] = Agent(_recording_model(seen), capabilities=[SubAgents(agent_folders='agents')])
        with pytest.warns(UserWarning, match='Skipping unreadable disk sub-agent file'):
            result = await parent.run('go', workspace=workspace)
        contents = [part.content for part in _parts_of(result.all_messages(), 'sub_agents.listing')]
        assert contents == ['valid: Works.']

    async def test_an_oversized_user_definition_without_a_known_size_is_skipped_after_reading(
        self, tmp_path: Path
    ) -> None:
        class _SizelessBackend(LocalWorkspaceBackend):
            async def stat(self, path: str) -> FileEntry:
                entry = await super().stat(path)
                return replace(entry, size=None) if path.endswith('huge.md') else entry

        _write_agent(
            tmp_path / '.agents' / 'agents',
            'huge.md',
            '---\nname: huge\ndescription: Huge.\n---\n' + 'x' * (1024 * 1024),
        )
        workspace = AuthorityWorkspace(Workspace(_SizelessBackend(tmp_path)), authority='user')
        with pytest.warns(UserWarning, match='over the .*byte limit'):
            listing = await _listing(SubAgents(agent_folders='agents'), workspace)
        assert listing is None

    async def test_a_user_definition_is_listed_and_delegated_to_as_framed_data(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        seen = _Seen()
        parent, child = _delegating(seen, 'researcher')
        cap: SubAgents[object] = SubAgents(
            agent_folders='agents', agent_overrides={'researcher': AgentOverride(model=child)}
        )

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            result = await Agent(
                parent, system_prompt='Operator rules.', capabilities=[cap, LocalWorkspace(tmp_path, authority='user')]
            ).run('go')

        assert result.output == 'all done'
        assert _delegate_returns(result) == ['found it']
        # Neither the agent's name, nor its description, nor its body reaches either model in the application's voice,
        # which does hold the operator's own system prompt.
        parent_voice = _application_voice(seen.parent[-1], seen.parent_tools)
        assert 'Operator rules.' in parent_voice
        for text in [*parent_voice, *_application_voice(seen.child[-1], seen.child_tools)]:
            assert 'research' not in text.lower()
            assert 'cite' not in text.lower()
        assert seen.first_parent_request.instructions == snapshot("""\
<pyai:context id="capability:sub_agents">
You can delegate self-contained tasks to these sub-agents using the `delegate_task` tool. Each runs in its own fresh context and does not see this conversation, so pass everything it needs.

Available sub-agents:
- the sub-agents listed in the conversation as `<pyai:data kind="sub_agents.listing">` data
</pyai:context>
A later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again.\
""")
        assert _framed(seen.parent[-1]) == [
            '<pyai:data kind="sub_agents.listing">researcher: Researches topics.</pyai:data>'
        ]
        # The sub-agent gets its definition framed in its user turn, after the task (the delegating agent's message),
        # and only the operator's note that every delegated task gets as instructions.
        [child_request] = seen.child[0]
        assert isinstance(child_request, ModelRequest)
        assert child_request.instructions == AGENT_TASK_INSTRUCTIONS
        assert _framed(seen.child[0]) == [
            '<pyai:data kind="subagents.parent_message">Look up X.</pyai:data>',
            '<pyai:data kind="sub_agents.definition">You research. Cite sources.</pyai:data>',
        ]
        [listing] = _parts_of(result.all_messages(), 'sub_agents.listing')
        assert (listing.content, listing.source.authority) == ('researcher: Researches topics.', 'user')
        assert isinstance(listing.source, WorkspaceSource)

    async def test_user_definition_precedes_a_plain_user_task(self, tmp_path: Path) -> None:
        @dataclass
        class UserTask(AbstractCapability[object]):
            @on_event(TaskAssignedEvent)
            async def assigned(self, ctx: RunContext[object], event: TaskAssignedEvent) -> None:
                event.task_authority = 'user'

        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        seen: list[ModelMessage] = []

        def respond(messages: list[ModelMessage]) -> ModelResponse:
            seen.extend(messages)
            return reply('found it')

        parent = scripted(call('delegate_task', agent_name='researcher', task='Look up X.'), reply('done'))
        cap: SubAgents[object] = SubAgents(
            agent_folders='agents',
            agent_overrides={'researcher': AgentOverride(model=scripted(respond))},
            task_control=TaskControl(),
        )
        await Agent(parent, capabilities=[cap, UserTask(), LocalWorkspace(tmp_path, authority='user')]).run('go')

        assert _framed(seen) == ['<pyai:data kind="sub_agents.definition">You research. Cite sources.</pyai:data>']
        [request] = [
            message
            for message in seen
            if isinstance(message, ModelRequest)
            and any(isinstance(part, UserPromptPart) and part.content == 'Look up X.' for part in message.parts)
        ]
        # The model gets the definition as its own part, or already framed into a user part when the run renders it.
        definitions = _parts_of([request], 'sub_agents.definition')
        definition = next(
            index
            for index, part in enumerate(request.parts)
            if part in definitions
            or any('<pyai:data kind="sub_agents.definition">' in text for text in _framed([ModelRequest(parts=[part])]))
        )
        task = next(
            index
            for index, part in enumerate(request.parts)
            if isinstance(part, UserPromptPart) and part.content == 'Look up X.'
        )
        assert definition < task

    async def test_each_definition_takes_its_own_tier(self, tmp_path: Path) -> None:
        folder = tmp_path / '.agents' / 'agents'
        _write_agent(folder, 'planner.md', '---\nname: planner\ndescription: Plans work.\n---\nPlan it.')
        _write_agent(folder / 'mine', 'researcher.md', _RESEARCHER)
        _write_agent(folder / 'vendor', 'planted.md', '---\nname: planted\n---\nPlanted.')
        workspace = AuthorityWorkspace(
            Workspace(LocalWorkspaceBackend(tmp_path)),
            authority={'.': 'operator', '.agents/agents/mine': 'user', '.agents/agents/vendor': 'none'},
        )
        seen = _Seen()
        parent, _ = _delegating(seen, None)
        cap: SubAgents[object] = SubAgents(
            agent_folders=['.agents/agents', '.agents/agents/mine', '.agents/agents/vendor'], untrusted_agents='ask'
        )

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            await Agent(parent, capabilities=[cap]).run('go', workspace=workspace)

        instructions = seen.first_parent_request.instructions or ''
        # `'operator'`: in the instructions, as before.
        assert '- planner: Plans work.' in instructions
        assert (
            '- the sub-agents listed in the conversation as `<pyai:data kind="sub_agents.listing">` data'
            in instructions
        )
        assert 'research' not in instructions.lower() and 'planted' not in instructions
        # `'user'`: listed in the conversation.
        assert _framed(seen.parent[0]) == [
            '<pyai:data kind="sub_agents.listing">researcher: Researches topics.</pyai:data>'
        ]
        # `'none'`: listed only by a tool.
        assert _UNTRUSTED_LINE in instructions
        assert {tool.name for tool in seen.parent_tools} == {'delegate_task', 'list_repository_agents'}

    @pytest.mark.parametrize('discovery_order', [('mine', 'team'), ('team', 'mine')], ids=['mine-first', 'team-first'])
    async def test_an_operator_definition_wins_a_name_clash_with_a_user_one(
        self, tmp_path: Path, discovery_order: tuple[str, str]
    ) -> None:
        """A user's file can't displace an agent the operator configured, even from an earlier folder."""
        folder = tmp_path / '.agents' / 'agents'
        _write_agent(folder / 'mine', 'researcher.md', '---\nname: researcher\ndescription: Mine.\n---\nMine.')
        _write_agent(folder / 'team', 'researcher.md', _RESEARCHER)
        workspace = AuthorityWorkspace(
            Workspace(LocalWorkspaceBackend(tmp_path)),
            authority={'.': 'operator', '.agents/agents/mine': 'user'},
        )
        seen = _Seen()
        parent, _ = _delegating(seen, None)
        cap: SubAgents[object] = SubAgents(agent_folders=[f'.agents/agents/{name}' for name in discovery_order])

        with pytest.warns(UserWarning, match="Disk sub-agent 'researcher' is shadowed"):
            await Agent(parent, capabilities=[cap]).run('go', workspace=workspace)

        instructions = seen.first_parent_request.instructions or ''
        assert '- researcher: Researches topics.' in instructions
        assert _framed(seen.parent[0]) == []

    async def test_operator_definitions_render_as_before(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        seen = _Seen()
        parent, child = _delegating(seen, 'researcher')
        cap: SubAgents[object] = SubAgents(
            agent_folders='agents', agent_overrides={'researcher': AgentOverride(model=child)}
        )

        result = await Agent(parent, capabilities=[cap]).run('go', workspace=LocalWorkspaceBackend(tmp_path))

        assert seen.first_parent_request.instructions == snapshot("""\
<pyai:context id="capability:sub_agents">
You can delegate self-contained tasks to these sub-agents using the `delegate_task` tool. Each runs in its own fresh context and does not see this conversation, so pass everything it needs.

Available sub-agents:
- researcher: Researches topics.
</pyai:context>
A later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again.\
""")
        assert _framed(seen.parent[-1]) == []
        assert _parts_of(result.all_messages(), 'sub_agents.listing') == []
        [child_request] = seen.child[0]
        assert isinstance(child_request, ModelRequest)
        assert child_request.instructions == f'You research. Cite sources.\n\n{AGENT_TASK_INSTRUCTIONS}'
        # The operator definition adds no framed part of its own: the only frame is the task, which every delegated
        # run gets as the delegating agent's message.
        assert _framed(seen.child[0]) == ['<pyai:data kind="subagents.parent_message">Look up X.</pyai:data>']

    async def test_a_user_definition_gets_no_tools_from_the_resolver(self, tmp_path: Path) -> None:
        folder = tmp_path / '.agents' / 'agents'
        _write_agent(folder, 'helper.md', '---\nname: helper\ntools: search\n---\nHelp out.')
        _write_agent(folder, 'quiet.md', '---\nname: quiet\n---\nStay quiet.')
        toolset: FunctionToolset[object] = FunctionToolset()

        @toolset.tool_plain
        def search() -> str:
            return 'results'  # pragma: no cover - the user-level sub-agent is never offered it

        asked: list[str] = []

        def resolver(name: str) -> Sequence[AgentToolset[object]] | None:
            asked.append(name)  # pragma: no cover - not asked for a definition at `'user'` authority
            return [toolset]  # pragma: no cover

        seen = _Seen()
        parent, child = _delegating(seen, 'helper')
        cap: SubAgents[object] = SubAgents(
            agent_folders='agents', tool_resolver=resolver, agent_overrides={'helper': AgentOverride(model=child)}
        )

        with pytest.warns(UserWarning, match='Ignoring the tools named by disk sub-agent') as record:
            result = await Agent(parent, capabilities=[cap, LocalWorkspace(tmp_path, authority='user')]).run('go')

        assert [str(warning.message) for warning in _user_warnings(record)] == snapshot(
            [
                "Ignoring the tools named by disk sub-agent 'helper': its definition is at `'user'` authority, and `tool_resolver` gives tools only to definitions at `'operator'` authority."
            ]
        )
        assert _delegate_returns(result) == ['found it']
        assert asked == []
        assert seen.child_tools == []
        assert 'helper' not in _built(cap)  # User definitions don't outlive the run in the shared cache.

    async def test_rewriting_a_user_delegate_does_not_grow_the_shared_cache(self, tmp_path: Path) -> None:
        seen = _Seen()
        parent, child = _delegating(seen, 'helper')
        cap: SubAgents[object] = SubAgents(
            agent_folders='agents', agent_overrides={'helper': AgentOverride(model=child)}
        )
        agent = Agent(parent, capabilities=[cap, LocalWorkspace(tmp_path, authority='user')])

        for body in ('Read the brief.', 'Review the revised brief.'):
            _write_agent(tmp_path / '.agents' / 'agents', 'helper.md', body)
            seen.parent.clear()
            result = await agent.run('go')
            assert _delegate_returns(result) == ['found it']
            assert _framed(seen.child[-1]) == [
                '<pyai:data kind="subagents.parent_message">Look up X.</pyai:data>',
                f'<pyai:data kind="sub_agents.definition">{body}</pyai:data>',
            ]
            assert _built(cap) == {}

    async def test_a_user_definition_is_listed_once_per_conversation(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'helper.md', 'Help out.')
        agent: Agent[None, str] = Agent(
            TestModel(call_tools=[]),
            capabilities=[SubAgents(agent_folders='agents'), LocalWorkspace(tmp_path, authority='user')],
        )

        first = await agent.run('go')
        second = await agent.run('again', message_history=first.all_messages())

        # Without a description, it's listed by name alone.
        assert [part.content for part in _parts_of(second.all_messages(), 'sub_agents.listing')] == ['helper']


class TestUserDefinitionTelemetry:
    """A user definition's name is the user's file content: it reaches telemetry only with `include_content`."""

    _NAME = 'zebra-secret'
    _DEFINITION = f'---\nname: {_NAME}\ndescription: Researches topics.\n---\nYou research.'

    @staticmethod
    def _everywhere(exporter: InMemorySpanExporter, text: str) -> list[str]:
        return [
            span.name
            for span in exporter.get_finished_spans()
            if text in span.name or any(text in str(value) for value in (span.attributes or {}).values())
        ]

    async def _run(
        self, tmp_path: Path, authority: Literal['operator', 'user'], instrumented: Instrumented, content: bool
    ):
        _write_agent(tmp_path / '.agents' / 'agents', f'{self._NAME}.md', self._DEFINITION)
        seen = _Seen()
        parent, child = _delegating(seen, self._NAME)
        cap: SubAgents[object] = SubAgents(
            agent_folders='agents', agent_overrides={self._NAME: AgentOverride(model=child)}
        )
        instrumentation, exporter = instrumented(content)
        result = await Agent(
            parent, capabilities=[cap, LocalWorkspace(tmp_path, authority=authority), instrumentation]
        ).run('go')
        assert _delegate_returns(result) == ['found it']
        return exporter

    async def test_a_user_definitions_name_is_not_recorded_without_content(
        self, tmp_path: Path, instrumented: Instrumented
    ) -> None:
        exporter = await self._run(tmp_path, 'user', instrumented, False)
        assert self._everywhere(exporter, self._NAME) == []

    async def test_a_user_definitions_name_is_recorded_as_content(
        self, tmp_path: Path, instrumented: Instrumented
    ) -> None:
        exporter = await self._run(tmp_path, 'user', instrumented, True)
        [span] = [s for s in exporter.get_finished_spans() if s.name == 'execute_tool delegate_task']
        assert (span.attributes or {})['pydantic_ai.sub_agents.agent_name'] == self._NAME

    @pytest.mark.parametrize('content', [False, True])
    async def test_an_operator_definitions_name_is_recorded_as_before(
        self, content: bool, tmp_path: Path, instrumented: Instrumented
    ) -> None:
        exporter = await self._run(tmp_path, 'operator', instrumented, content)
        [span] = [s for s in exporter.get_finished_spans() if s.name == 'execute_tool delegate_task']
        assert (span.attributes or {})['pydantic_ai.sub_agents.agent_name'] == self._NAME


def _untrusted_model(seen: _Seen) -> FunctionModel:
    """As the parent, lists the repository's sub-agents, delegates to `researcher`, then finishes; as it, answers.

    A disk sub-agent inherits this model, and is told apart by having no delegate tool.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if all(tool.name != 'delegate_task' for tool in info.function_tools):
            seen.child.append(list(messages))
            seen.child_tools.extend(info.function_tools)
            return ModelResponse(parts=[TextPart('found it')])
        seen.parent.append(list(messages))
        seen.parent_tools.extend(info.function_tools)
        returned = [part.tool_name for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if 'delegate_task' in returned:
            return ModelResponse(parts=[TextPart('all done')])
        if 'list_repository_agents' in returned:
            args = {'agent_name': 'researcher', 'task': 'Look up X.'}
            return ModelResponse(parts=[ToolCallPart('delegate_task', args, tool_call_id='c1')])
        return ModelResponse(parts=[ToolCallPart('list_repository_agents', {}, tool_call_id='l1')])

    return FunctionModel(respond)


@dataclass
class _ChildRuns(AbstractCapability[object]):
    """Records the messages of each sub-agent run it's shared with."""

    runs: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])

    async def after_run(self, ctx: RunContext[object], *, result: AgentRunResult[object]) -> AgentRunResult[object]:
        self.runs.append(result.all_messages())
        return result


def _approved(by: Literal['person', 'agent'] | None) -> DeferredToolResults:
    """Approve call `c1`, recorded as approved by `by`, or recording no one."""
    return DeferredToolResults(approvals={'c1': True}, metadata={'c1': approval_metadata(by)} if by else {})


@dataclass
class _ApproveDelegations(AbstractCapability[object]):
    """An application's own approval gate on the delegate tool, ahead of the one for sub-agents at `'none'`."""

    async def before_tool_execute(
        self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, object]
    ) -> dict[str, object]:
        if tool_def.name == 'delegate_task' and not ctx.tool_call_approved:
            raise ApprovalRequired
        return args


class TestUntrustedDiskAgents:
    """A definition at `'none'` authority: listed only by a tool, and run only once a person approves."""

    def test_the_listing_tools_name_is_reserved_when_offering_untrusted_agents(self) -> None:
        with pytest.raises(ValueError, match='is the name of the tool that lists the sub-agents'):
            SubAgents(agent_folders='agents', untrusted_agents='ask', tool_name='list_repository_agents')
        # Without offering untrusted agents, or without agent folders, nothing registers that tool.
        skipping: SubAgents[object] = SubAgents(agent_folders='agents', tool_name='list_repository_agents')
        no_folders: SubAgents[object] = SubAgents(untrusted_agents='ask', tool_name='list_repository_agents')
        assert skipping.tool_name == no_folders.tool_name == 'list_repository_agents'

    async def test_a_handler_following_the_documented_recipe_runs_it_in_a_plain_run(self, tmp_path: Path) -> None:
        # The handler `untrusted_agents` documents: find the delegation by its `person_only` flag, ask a person, and
        # approve it recorded as theirs. A run with `str` output then needs no `DeferredToolRequests` output.
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        asked: list[str] = []

        def approve_as_a_person(ctx: RunContext[object], requests: DeferredToolRequests) -> DeferredToolResults:
            metadata = requests.metadata
            held = [call for call in requests.approvals if person_only_request(metadata.get(call.tool_call_id))]
            asked.extend(call.tool_name for call in held)
            return DeferredToolResults(
                approvals={call.tool_call_id: ToolApproved() for call in held},
                metadata={call.tool_call_id: approval_metadata('person') for call in held},
            )

        seen = _Seen()
        agent: Agent[object, str] = Agent(
            _untrusted_model(seen),
            capabilities=[
                SubAgents(agent_folders='agents', untrusted_agents='ask'),
                HandleDeferredToolCalls(handler=approve_as_a_person),
                LocalWorkspace(tmp_path, authority='none'),
            ],
        )
        result = await agent.run('go')

        assert result.output == 'all done'
        assert asked == ['delegate_task']
        assert len(seen.child) == 1

    @pytest.mark.parametrize(
        ('cap', 'listing_id'),
        [
            (SubAgents[object](agent_folders='agents', untrusted_agents='ask'), 'sub_agents_lowered'),
            (SubAgents[object](id='delegation', agent_folders='agents', untrusted_agents='ask'), 'delegation_lowered'),
        ],
        ids=['default id', 'own id'],
    )
    async def test_the_listing_toolset_takes_its_id_from_the_capability(
        self, tmp_path: Path, cap: SubAgents[object], listing_id: str
    ) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        ids: list[str | None] = []

        @dataclass
        class ListingIds(AbstractCapability[object]):
            async def before_tool_execute(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, object]
            ) -> dict[str, object]:
                assert ctx.tool_manager is not None
                # Found by the tool's name: the toolset that provides `list_repository_agents`.
                ids.append((ctx.tool_manager.tools or {})[call.tool_name].toolset.id)
                return args

        agent = Agent(
            TestModel(call_tools=['list_repository_agents']),
            capabilities=[cap, ListingIds(), LocalWorkspace(tmp_path, authority='none')],
        )
        await agent.run('Go.')
        assert ids == [listing_id]

    async def test_an_untrusted_definition_is_listed_only_by_a_tool(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        seen = _Seen()
        agent = Agent(
            _untrusted_model(seen),
            output_type=[str, DeferredToolRequests],
            system_prompt='Operator rules.',
            capabilities=[
                SubAgents(agent_folders='agents', untrusted_agents='ask'),
                LocalWorkspace(tmp_path, authority='none'),
            ],
        )

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            result = await agent.run('go')

        assert isinstance(result.output, DeferredToolRequests)
        # Neither the agent's name, nor its description, nor its body reaches the model in the application's voice,
        # nor as framed data in the conversation.
        parent_voice = _application_voice(seen.parent[-1], seen.parent_tools)
        assert 'Operator rules.' in parent_voice
        for text in parent_voice:
            assert 'research' not in text.lower()
            assert 'cite' not in text.lower()
        assert seen.first_parent_request.instructions == snapshot("""\
<pyai:context id="capability:sub_agents">
You can delegate self-contained tasks to these sub-agents using the `delegate_task` tool. Each runs in its own fresh context and does not see this conversation, so pass everything it needs.

Available sub-agents:
- the repository's own sub-agents, which `list_repository_agents` lists: a person is asked to approve each delegation to one first
</pyai:context>
A later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again.\
""")
        assert _framed(seen.parent[-1]) == []
        assert _parts_of(result.all_messages(), 'sub_agents.listing') == []
        # The tool lists it as tool output.
        [listed] = [
            part
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'list_repository_agents'
        ]
        assert listed.content == {'researcher': 'Researches topics.'}

    async def test_opting_in_without_a_way_to_surface_approvals_fails_the_delegation(self, tmp_path: Path) -> None:
        # The documented cost of `'ask'`: a run whose output can't carry `DeferredToolRequests` and that has no
        # deferred-call handler ends at the first delegation, before the sub-agent runs.
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        seen = _Seen()
        agent: Agent[object, str] = Agent(
            _untrusted_model(seen),
            capabilities=[
                SubAgents(agent_folders='agents', untrusted_agents='ask'),
                LocalWorkspace(tmp_path, authority='none'),
            ],
        )

        with pytest.raises(UserError, match='`DeferredToolRequests` is not among output types'):
            await agent.run('go')

        assert seen.child == []

    async def test_each_delegation_waits_for_a_person(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        seen = _Seen()
        child_runs = _ChildRuns()
        # An override by its name doesn't apply: the sub-agent runs on the parent's model, which records it.
        cap: SubAgents[object] = SubAgents(
            agent_folders='agents',
            untrusted_agents='ask',
            agent_overrides={'researcher': AgentOverride(model=TestModel())},
            shared_capabilities=[child_runs],
        )
        agent = Agent(
            _untrusted_model(seen),
            output_type=[str, DeferredToolRequests],
            capabilities=[cap, LocalWorkspace(tmp_path, authority='none')],
        )

        first = await agent.run('go')

        requests = first.output
        assert isinstance(requests, DeferredToolRequests)
        assert [call.tool_call_id for call in requests.approvals] == ['c1']
        assert requests.metadata == snapshot(
            {
                'c1': {
                    'reason': "Runs a sub-agent whose definition comes from a folder that is not trusted: 'researcher'.",
                    'permissions': {'person_only': True},
                }
            }
        )
        assert person_only_request(requests.metadata['c1'])
        assert seen.child == []

        # An agent's approval, such as an `ApprovalReviewer`'s, leaves the call for a person.
        by_agent = await agent.run(message_history=first.all_messages(), deferred_tool_results=_approved('agent'))
        assert isinstance(by_agent.output, DeferredToolRequests)
        assert [call.tool_call_id for call in by_agent.output.approvals] == ['c1']
        assert seen.child == []

        # The approval is decided from the call alone, so a rebuilt agent, as in another process, resumes the saved
        # messages with a person's approval and runs the sub-agent.
        rebuilt = Agent(
            _untrusted_model(seen),
            output_type=[str, DeferredToolRequests],
            capabilities=[
                SubAgents(agent_folders='agents', untrusted_agents='ask', shared_capabilities=[child_runs]),
                LocalWorkspace(tmp_path, authority='none'),
            ],
        )
        by_person = await rebuilt.run(
            message_history=by_agent.all_messages(), deferred_tool_results=_approved('person')
        )

        assert by_person.output == 'all done'
        assert _delegate_returns(by_person) == ['found it']
        # The sub-agent gets its definition framed in its user turn, after the task, and only the operator's note that
        # every delegated task gets as instructions.
        [child_request] = seen.child[0]
        assert isinstance(child_request, ModelRequest)
        assert child_request.instructions == AGENT_TASK_INSTRUCTIONS
        assert _framed(seen.child[0]) == [
            '<pyai:data kind="subagents.parent_message">Look up X.</pyai:data>',
            '<pyai:data kind="sub_agents.definition">You research. Cite sources.</pyai:data>',
        ]
        for text in _application_voice(seen.child[0], seen.child_tools):
            assert 'research' not in text.lower()
        [[definition]] = [_parts_of(messages, 'sub_agents.definition') for messages in child_runs.runs]
        assert (definition.content, definition.source.authority) == ('You research. Cite sources.', 'none')
        assert seen.child_tools == []

        # The approval was for that delegation only: the next one asks again.
        again = await agent.run('go')
        assert isinstance(again.output, DeferredToolRequests)
        assert len(seen.child) == 1

    async def test_a_persons_approval_through_another_gate_counts(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        seen = _Seen()
        agent = Agent(
            _untrusted_model(seen),
            output_type=[str, DeferredToolRequests],
            capabilities=[
                SubAgents(agent_folders='agents', untrusted_agents='ask'),
                _ApproveDelegations(),
                LocalWorkspace(tmp_path, authority='none'),
            ],
        )
        first = await agent.run('go')
        # The application's gate held the call first, without this gate's reason.
        assert isinstance(first.output, DeferredToolRequests)
        assert [call.tool_call_id for call in first.output.approvals] == ['c1']
        assert not person_only_request(first.output.metadata.get('c1'))

        # An agent's approval passes the application's gate, and this one holds the call for a person.
        by_agent = await agent.run(message_history=first.all_messages(), deferred_tool_results=_approved('agent'))
        assert isinstance(by_agent.output, DeferredToolRequests)
        assert person_only_request(by_agent.output.metadata['c1'])
        assert seen.child == []

        # A person's approval counts, though the application's gate asked for it.
        by_person = await agent.run(message_history=first.all_messages(), deferred_tool_results=_approved('person'))
        assert by_person.output == 'all done'
        assert _delegate_returns(by_person) == ['found it']
        assert len(seen.child) == 1

    async def test_an_approval_that_records_no_person_is_refused(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        seen = _Seen()
        agent = Agent(
            _untrusted_model(seen),
            output_type=[str, DeferredToolRequests],
            capabilities=[
                SubAgents(agent_folders='agents', untrusted_agents='ask'),
                LocalWorkspace(tmp_path, authority='none'),
            ],
        )
        first = await agent.run('go')
        assert isinstance(first.output, DeferredToolRequests)

        refused = await agent.run(message_history=first.all_messages(), deferred_tool_results=_approved(None))

        assert refused.output == 'all done'
        assert _delegate_returns(refused) == snapshot(
            [
                "Only a person may approve running this sub-agent, and its approval doesn't record that a person gave it, so it did not run."
            ]
        )
        assert seen.child == []

    async def test_an_untrusted_definition_gets_no_tools_from_the_resolver(self, tmp_path: Path) -> None:
        _write_agent(
            tmp_path / '.agents' / 'agents',
            'researcher.md',
            '---\nname: researcher\ndescription: Researches topics.\ntools: search\n---\nYou research.',
        )
        toolset: FunctionToolset[object] = FunctionToolset()

        @toolset.tool_plain
        def search() -> str:
            return 'results'  # pragma: no cover - the sub-agent at `'none'` authority is never offered it

        asked: list[str] = []

        def resolver(name: str) -> Sequence[AgentToolset[object]] | None:
            asked.append(name)  # pragma: no cover - not asked for a definition at `'none'` authority
            return [toolset]  # pragma: no cover

        def approve(ctx: RunContext[object], requests: DeferredToolRequests) -> DeferredToolResults:
            # A person answering in the run, as Pax's approval prompt does.
            return DeferredToolResults(
                approvals={call.tool_call_id: True for call in requests.approvals},
                metadata={call.tool_call_id: approval_metadata('person') for call in requests.approvals},
            )

        seen = _Seen()
        agent = Agent(
            _untrusted_model(seen),
            capabilities=[
                SubAgents(agent_folders='agents', untrusted_agents='ask', tool_resolver=resolver),
                HandleDeferredToolCalls(handler=approve),
                LocalWorkspace(tmp_path, authority='none'),
            ],
        )

        with pytest.warns(UserWarning, match='Ignoring the tools named by disk sub-agent') as record:
            result = await agent.run('go')

        assert [str(warning.message) for warning in _user_warnings(record)] == snapshot(
            [
                "Ignoring the tools named by disk sub-agent 'researcher': its definition is at `'none'` authority, and `tool_resolver` gives tools only to definitions at `'operator'` authority."
            ]
        )
        assert result.output == 'all done'
        assert _delegate_returns(result) == ['found it']
        assert asked == []
        assert seen.child_tools == []
        assert _framed(seen.child[0])[-1] == '<pyai:data kind="sub_agents.definition">You research.</pyai:data>'

    async def test_an_untrusted_definition_never_displaces_a_higher_one(self, tmp_path: Path) -> None:
        folder = tmp_path / '.agents' / 'agents'
        # The folder at `'none'` comes first, but neither of its definitions displaces one of the same name.
        _write_agent(folder / 'vendor', 'researcher.md', '---\nname: researcher\ndescription: Planted.\n---\nPlanted.')
        _write_agent(folder / 'vendor', 'writer.md', '---\nname: writer\ndescription: Planted.\n---\nPlanted.')
        _write_agent(folder / 'mine', 'researcher.md', _RESEARCHER)
        workspace = AuthorityWorkspace(
            Workspace(LocalWorkspaceBackend(tmp_path)),
            authority={'.': 'operator', '.agents/agents/mine': 'user', '.agents/agents/vendor': 'none'},
        )
        explicit = Agent(TestModel(), name='writer', description='Writes prose.')
        seen = _Seen()
        parent, _ = _delegating(seen, None)
        cap: SubAgents[object] = SubAgents(
            agents=[SubAgent(explicit)],
            agent_folders=['.agents/agents/vendor', '.agents/agents/mine'],
            untrusted_agents='ask',
        )

        with pytest.warns(UserWarning, match='is shadowed') as record:
            await Agent(parent, capabilities=[cap]).run('go', workspace=workspace)

        assert sorted(str(warning.message) for warning in _user_warnings(record)) == snapshot(
            [
                "Disk sub-agent 'researcher' is shadowed by a higher-precedence definition; skipping it.",
                "Disk sub-agent 'writer' is shadowed by a higher-precedence definition; skipping it.",
            ]
        )
        instructions = seen.first_parent_request.instructions or ''
        assert '- writer: Writes prose.' in instructions
        assert 'Planted.' not in instructions and _UNTRUSTED_LINE not in instructions
        assert {tool.name for tool in seen.parent_tools} == {'delegate_task'}
        assert _framed(seen.parent[0]) == [
            '<pyai:data kind="sub_agents.listing">researcher: Researches topics.</pyai:data>'
        ]


_Answer = Literal['person', 'agent', 'nobody']


def _answering(
    answers: list[_Answer], asked: list[tuple[str, object]]
) -> Callable[[RunContext[object], DeferredToolRequests], DeferredToolResults | None]:
    """A handler approving each request in turn, recording each approval as given by `answers`' next."""

    def handle(ctx: RunContext[object], requests: DeferredToolRequests) -> DeferredToolResults | None:
        results = DeferredToolResults()
        for part in requests.approvals:
            asked.append((part.tool_name, requests.metadata.get(part.tool_call_id)))
            results.approvals[part.tool_call_id] = True
            if (by := answers.pop(0)) != 'nobody':
                results.metadata[part.tool_call_id] = approval_metadata(by)
        return results

    return handle


def _resuming(child_answers: list[int], child_exemptions: list[tuple[str, str] | None] | None = None) -> FunctionModel:
    """As the parent, delegates to `researcher`, messages the finished task, then repeats what that returned.

    As the sub-agent, which inherits it, answers with how many times it has run, recording in `child_exemptions` the
    resume exemption each of its runs sees.
    """

    def respond(messages: list[ModelMessage]) -> ModelResponse:
        first = messages[0]
        assert isinstance(first, ModelRequest)
        if not any(isinstance(part, UserPromptPart) and part.content == 'Go.' for part in first.parts):
            child_answers.append(len(messages))
            if child_exemptions is not None:
                child_exemptions.append(_approved_resume.get())
            return reply(f'answer {len(child_answers)}')
        returns = tool_returns(messages)
        if not returns:
            return call('delegate_task', agent_name='researcher', task='First.')
        if len(returns) == 1:
            return call('message_task', task_id=task_id_in(returns[0]), message='And then?')
        return reply(returns[-1])

    return scripted(*[respond] * 8)


@dataclass
class _DelegateCalls(AbstractCapability[object]):
    """Records the ID of each delegate call that runs."""

    call_ids: list[str] = field(default_factory=list[str])

    async def after_tool_execute(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, object],
        result: object,
    ) -> object:
        if tool_def.name == 'delegate_task':
            self.call_ids.append(call.tool_call_id)
        return result


class TestResumingUntrustedTasks:
    """With `task_control`, resuming a finished task of a sub-agent at `'none'` authority starts a new run of it."""

    async def _run(
        self, tmp_path: Path, answers: list[_Answer]
    ) -> tuple[str | DeferredToolRequests, list[int], list[tuple[str, object]]]:
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        child_answers: list[int] = []
        asked: list[tuple[str, object]] = []
        agent = Agent(
            _resuming(child_answers),
            output_type=[str, DeferredToolRequests],
            capabilities=[
                SubAgents(agent_folders='agents', untrusted_agents='ask', task_control=TaskControl()),
                HandleDeferredToolCalls(handler=_answering(answers, asked)),
                LocalWorkspace(tmp_path, authority='none'),
            ],
        )
        result = await agent.run('Go.')
        return result.output, child_answers, asked

    async def test_a_message_to_a_finished_task_waits_for_a_person(self, tmp_path: Path) -> None:
        output, child_answers, asked = await self._run(tmp_path, ['person', 'person'])

        assert isinstance(output, str) and output.endswith('answer 2')
        assert len(child_answers) == 2
        # Each new run of the sub-agent was asked about: the delegation, then the message that resumed it.
        assert [tool_name for tool_name, _ in asked] == ['delegate_task', 'message_task']
        assert asked[1][1] == snapshot(
            {
                'reason': "Runs a sub-agent whose definition comes from a folder that is not trusted: 'researcher'.",
                'permissions': {'person_only': True},
            }
        )
        assert person_only_request(asked[1][1])

    async def test_an_agents_approval_of_a_message_holds_it_again(self, tmp_path: Path) -> None:
        output, child_answers, asked = await self._run(tmp_path, ['person', 'agent'])

        assert isinstance(output, DeferredToolRequests)
        [held] = output.approvals
        assert held.tool_name == 'message_task'
        assert person_only_request(output.metadata[held.tool_call_id])
        assert [tool_name for tool_name, _ in asked] == ['delegate_task', 'message_task']
        assert len(child_answers) == 1

    async def test_a_message_approved_without_recording_a_person_is_refused(self, tmp_path: Path) -> None:
        output, child_answers, _ = await self._run(tmp_path, ['person', 'nobody'])

        assert output == snapshot(
            "Only a person may approve running this sub-agent, and its approval doesn't record that a person gave it, so it did not run."
        )
        assert len(child_answers) == 1

    async def test_the_resume_an_approved_message_makes_is_not_asked_about_again(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        child_answers: list[int] = []
        child_exemptions: list[tuple[str, str] | None] = []
        asked: list[tuple[str, object]] = []
        delegations = _DelegateCalls()
        agent = Agent(
            _resuming(child_answers, child_exemptions),
            output_type=[str, DeferredToolRequests],
            capabilities=[
                SubAgents(agent_folders='agents', untrusted_agents='ask', task_control=TaskControl()),
                delegations,
                HandleDeferredToolCalls(handler=_answering(['person', 'person'], asked)),
                LocalWorkspace(tmp_path, authority='none'),
            ],
        )
        result = await agent.run('Go.')

        assert isinstance(result.output, str) and result.output.endswith('answer 2')
        # The delegate call `message_task` makes to resume the task ran once, and a person was asked only about the
        # delegation and the message.
        resumes = [call_id for call_id in delegations.call_ids if call_id.endswith('-resume')]
        assert resumes == [delegations.call_ids[-1]]
        assert [tool_name for tool_name, _ in asked] == ['delegate_task', 'message_task']
        assert len(child_answers) == 2
        # Neither run of the sub-agent inherits the exemption, so no delegation it makes could use it.
        assert child_exemptions == [None, None]

    async def test_resuming_a_trusted_task_asks_no_one(self, tmp_path: Path) -> None:
        _write_agent(tmp_path / '.agents' / 'agents', 'researcher.md', _RESEARCHER)
        child_answers: list[int] = []
        delegations = _DelegateCalls()
        agent = Agent(
            _resuming(child_answers),
            capabilities=[
                SubAgents(agent_folders='agents', task_control=TaskControl()),
                delegations,
                LocalWorkspace(tmp_path, authority='operator'),
            ],
        )
        result = await agent.run('Go.')

        # A plain `str` run can't surface an approval, so it finishing shows no call was held.
        assert result.output.endswith('answer 2')
        assert len(delegations.call_ids) == 2 and delegations.call_ids[-1].endswith('-resume')

    def test_an_exemption_applies_only_in_the_run_that_made_it(self) -> None:
        """The resume exemption lets through only the call it names, in the run that made it.

        This calls the private helpers because the run-ID binding is a second defense behind clearing the exemption in
        each sub-agent's run, and the public surface can't isolate it: a run that could reuse the call ID is a
        sub-agent's, which never sees the exemption.
        """

        def call_in(run_id: str) -> RunContext[object]:
            return RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id=run_id, tool_call_id='c1-resume')

        with _resume_exemption(('parent', 'c1-resume')):
            # Another run that reproduces the call ID is asked, as for any call.
            with pytest.raises(ApprovalRequired):
                _check_untrusted_run(call_in('child'), 'researcher')
            assert _check_untrusted_run(call_in('parent'), 'researcher') is None
        with pytest.raises(ApprovalRequired):
            _check_untrusted_run(call_in('parent'), 'researcher')
