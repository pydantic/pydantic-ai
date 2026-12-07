"""Rule files: outside `full`, every write to an instruction file, skill or project config asks, never remembered."""

import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from rich.console import Console

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import AgentCapability, LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.deny_unanswered import DEFAULT_MESSAGE
from pydantic_ai_harness.file_system import WRITE_FILE_KIND, FileSystem
from pydantic_ai_harness.permissions import Approver, PermissionDecision, PermissionRequest
from pydantic_ai_harness.shell import Shell
from pydantic_ai_pax.builtin_plugins.ask_user_menu import QuestionMenu, TerminalAnswerer, terminal_approver
from pydantic_ai_pax.config import PermissionMode, Settings
from pydantic_ai_pax.config.project_settings import load_project_settings
from pydantic_ai_pax.plugins import bare_screen
from pydantic_ai_pax.runtime.permissions import (
    APPROVE,
    DENY,
    RULE_FILE_HEADER,
    RULE_FILE_UNANSWERED,
    approval_handler,
    approval_question,
    approval_text,
    proposed_diff,
    session_permissions,
    unattended_only,
)


def _calls(*calls: tuple[str, Mapping[str, object]]) -> FunctionModel:
    """A model that makes `calls` one per step, then answers with every tool result it got last."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(message, ModelResponse) for message in messages)
        if step < len(calls):
            name, args = calls[step]
            return ModelResponse(parts=[ToolCallPart(name, dict(args), tool_call_id=f'call{step}')])
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        return ModelResponse(
            parts=[TextPart(' | '.join(str(part.content) for part in last.parts if isinstance(part, ToolReturnPart)))]
        )

    return FunctionModel(respond)


class _Person:
    def __init__(self, approve: Approver | None = None) -> None:
        self.asked: list[PermissionRequest] = []
        self.approve = approve

    async def __call__(self, request: PermissionRequest) -> PermissionDecision:
        self.asked.append(request)
        return PermissionDecision(approved=True, remember=True) if self.approve is None else await self.approve(request)


async def _run(
    tmp_path: Path,
    mode: PermissionMode,
    *calls: tuple[str, Mapping[str, object]],
    person: _Person | None = None,
    saved: Settings | None = None,
    tools: Sequence[Tool[None]] = (),
) -> str:
    handler: list[AgentCapability[None]] = [] if person is None else [approval_handler(person)]
    permissions = unattended_only(session_permissions(lambda: mode, saved=lambda: saved or Settings()), handler)
    agent = Agent(
        _calls(*calls),
        deps_type=type(None),
        tools=tools,
        capabilities=[LocalWorkspace(tmp_path), FileSystem(), Shell(denied_commands=[]), *permissions, *handler],
    )
    return (await agent.run('go')).output


async def test_auto_asks_every_edit_with_a_diff_against_the_file(tmp_path: Path) -> None:
    (tmp_path / 'AGENTS.md').write_text('old\n')
    person = _Person()
    write = ('write_file', {'path': 'AGENTS.md', 'content': 'new\n'})

    await _run(tmp_path, 'auto', write, write, ('write_file', {'path': 'notes.md', 'content': 'x'}), person=person)

    assert (tmp_path / 'AGENTS.md').read_text() == 'new\n' and (tmp_path / 'notes.md').read_text() == 'x'
    assert len(person.asked) == 2
    request = person.asked[0]
    [question] = approval_question(request).questions
    assert question.header == RULE_FILE_HEADER
    assert [option.label for option in question.options] == [APPROVE, DENY]
    assert question.question.startswith(
        'The agent wants to change `AGENTS.md`, which instructs every future session in this project.'
    )
    diff = proposed_diff(request)
    assert diff is not None and '-old' in diff and '+new' in diff and diff in question.question


@pytest.mark.parametrize('mode', ['full', 'read-only'])
async def test_full_runs_and_read_only_asks_with_the_rule_file_wording(tmp_path: Path, mode: PermissionMode) -> None:
    person = _Person()
    (tmp_path / 'docs').mkdir()

    await _run(tmp_path, mode, ('write_file', {'path': 'docs/CLAUDE.md', 'content': 'x'}), person=person)

    assert (tmp_path / 'docs' / 'CLAUDE.md').read_text() == 'x'
    if mode == 'full':
        assert person.asked == []
    else:
        [request] = person.asked
        assert approval_question(request).questions[0].header == RULE_FILE_HEADER


async def test_a_shell_write_names_the_command_and_its_targets(tmp_path: Path) -> None:
    person = _Person()
    command = 'mkdir -p .agents/skills/a && echo x > .agents/skills/a/SKILL.md'

    await _run(tmp_path, 'auto', ('run_command', {'command': command}), person=person)

    [request] = person.asked
    text = approval_text(request)
    assert '`.agents/skills/a/SKILL.md`, which is a skill the agent can load' in text
    assert command in text and proposed_diff(request) is None


async def test_a_sub_agent_edit_asks(tmp_path: Path) -> None:
    (tmp_path / '.claude' / 'agents').mkdir(parents=True)
    person = _Person()

    await _run(tmp_path, 'auto', ('write_file', {'path': '.claude/agents/r.md', 'content': 'x'}), person=person)

    assert 'which defines a sub-agent the agent can delegate to' in approval_text(person.asked[0])


async def test_a_large_change_shows_the_path_not_a_diff(tmp_path: Path) -> None:
    person = _Person()

    await _run(tmp_path, 'auto', ('write_file', {'path': 'AGENTS.md', 'content': 'x\n' * 60_000}), person=person)

    assert proposed_diff(person.asked[0]) is None
    assert approval_text(person.asked[0]).endswith('```\nAGENTS.md\n```')


async def test_a_config_edit_says_which_keys_widen(tmp_path: Path) -> None:
    person = _Person()
    content = json.dumps({'permissions': 'read-only', 'model': 'test'})

    write = ('write_file', {'path': '.pax/settings.json', 'content': content})
    narrowing = ('write_file', {'path': '.clai/settings.json', 'content': json.dumps({'permissions': 'auto'})})
    for folder in ('.pax', '.clai'):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / 'settings.json').write_text('{}')

    await _run(tmp_path, 'auto', write, narrowing, person=person)

    widening, narrows = (approval_text(request) for request in person.asked)
    assert 'Keys that widen what the agent may do (`model`) still wait for `/project approve`.' in widening
    assert 'This only narrows what the agent may do.' in narrows


async def test_the_terminal_prints_the_whole_rule_file_change_first(tmp_path: Path) -> None:
    """The picker cuts by terminal height too, so the change is printed in full before Approve is offered."""
    content = 'short'
    output = io.StringIO()
    picked: list[tuple[str, ...]] = []

    def pick(menu: QuestionMenu) -> tuple[str, ...]:
        picked.append(tuple(option.label for option in menu.question.options))
        return (APPROVE,)

    answerer = TerminalAnswerer(full_screen=bare_screen, console=Console(file=output, width=1000), runner=pick)
    person = _Person(terminal_approver(answerer))

    await _run(tmp_path, 'auto', ('write_file', {'path': 'AGENTS.md', 'content': content}), person=person)

    assert (tmp_path / 'AGENTS.md').read_text() == content
    assert picked == [(APPROVE, DENY)]
    assert '+short' in output.getvalue()


@pytest.mark.parametrize(
    ('path', 'old', 'new', 'runs'),
    [
        ('AGENTS.md', '', 'x', False),
        ('.pax/settings.json', '{}', json.dumps({'permissions': 'read-only', 'theme': 'default'}), True),
        ('.pax/settings.json', '', '{"theme": "default"}', False),
        ('.pax/settings.json', '{"permissions": "read-only"}', '{"permissions": "full"}', False),
        ('.clai/settings.json', '{"permissions": "read-only"}', '{"model": "x"}', False),
        ('.pax/settings.json', '{}', 'not json', False),
        ('.pax/settings.json', '', '{"permissions": "sometimes"}', False),
        ('.pax/settings.json', '{"model": "x"}', '{"model": "y"}', False),
        ('.pax/settings.json', '{"permissions": "read-only", "theme": "default"}', '{"theme": "default"}', False),
        ('.pax/settings.json', '{"model": "x"}', '{"model": "x", "thinking": false}', True),
        ('.pax/settings.json', '{}', '{"theme": "no-such-theme"}', False),
        ('.pax/settings.json', '{}', '{"hooks": null}', False),
        ('.pax/hooks.py', '', 'x', False),
    ],
)
async def test_with_no_one_to_ask_only_a_narrowing_config_edit_runs(
    tmp_path: Path, path: str, old: str, new: str, runs: bool
) -> None:
    target = tmp_path / path
    target.parent.mkdir(exist_ok=True)
    if old:
        target.write_text(old)
        call = ('edit_file', {'path': path, 'old_text': old, 'new_text': new})
    else:
        call = ('write_file', {'path': path, 'content': new})

    output = await _run(tmp_path, 'auto', call)

    assert (target.exists() and target.read_text() == new) is runs
    if not runs:
        assert output == RULE_FILE_UNANSWERED.format(path=path)


async def test_with_no_one_to_ask_an_edit_that_cannot_apply_is_denied(tmp_path: Path) -> None:
    (tmp_path / '.pax').mkdir()
    (tmp_path / '.pax' / 'settings.json').write_text('{}{}')
    call = ('edit_file', {'path': '.pax/settings.json', 'old_text': '{}', 'new_text': '{"theme": "default"}'})

    assert await _run(tmp_path, 'auto', call) == RULE_FILE_UNANSWERED.format(path='.pax/settings.json')


@pytest.mark.parametrize(
    ('mode', 'saved', 'old', 'new'),
    [
        pytest.param('read-only', Settings(), '{}', '{"theme": "default"}', id='read-only-mode'),
        pytest.param(
            'auto',
            Settings(permissions='full'),
            '{"permissions": "read-only"}',
            '{"permissions": "full"}',
            id='over-the-file',
        ),
    ],
)
async def test_with_no_one_to_ask_a_config_edit_is_denied(
    tmp_path: Path, mode: PermissionMode, saved: Settings, old: str, new: str
) -> None:
    (tmp_path / '.pax').mkdir()
    (tmp_path / '.pax' / 'settings.json').write_text(old)
    call = ('write_file', {'path': '.pax/settings.json', 'content': new})

    output = await _run(tmp_path, mode, call, saved=saved)

    assert (tmp_path / '.pax' / 'settings.json').read_text() == old
    assert output == RULE_FILE_UNANSWERED.format(path='.pax/settings.json')


async def test_with_no_one_to_ask_a_shell_write_is_denied(tmp_path: Path) -> None:
    output = await _run(tmp_path, 'read-only', ('run_command', {'command': 'rm -f AGENTS.md'}))

    assert output == RULE_FILE_UNANSWERED.format(path='AGENTS.md')


async def test_with_no_one_to_ask_a_narrowing_config_edit_keeps_other_approvals(tmp_path: Path) -> None:
    """The unattended exception only lets the rule-file check pass: a tool that requires approval is still denied."""
    (tmp_path / '.pax').mkdir()
    (tmp_path / '.pax' / 'settings.json').write_text('{}')
    saved: list[str] = []

    def save(path: str, content: str) -> None:
        saved.append(path)

    tool = Tool(save, requires_approval=True, tool_kind=WRITE_FILE_KIND)

    output = await _run(
        tmp_path, 'auto', ('save', {'path': '.pax/settings.json', 'content': '{"theme": "default"}'}), tools=[tool]
    )

    assert saved == [] and output == DEFAULT_MESSAGE


async def test_a_preview_reads_nothing_outside_the_working_directory(tmp_path: Path) -> None:
    (tmp_path / 'AGENTS.md').write_text('secret\n')
    work = tmp_path / 'work'
    work.mkdir()
    (work / 'link').symlink_to(tmp_path)
    person = _Person()

    await _run(work, 'auto', ('write_file', {'path': 'link/AGENTS.md', 'content': 'x'}), person=person)

    [request] = person.asked
    assert 'secret' not in approval_text(request)


async def test_an_unreadable_rule_file_is_diffed_as_new(tmp_path: Path) -> None:
    (tmp_path / 'AGENTS.md').write_bytes(b'\xff')
    person = _Person()

    await _run(tmp_path, 'auto', ('write_file', {'path': 'AGENTS.md', 'content': 'x'}), person=person)

    diff = proposed_diff(person.asked[0])
    assert diff is not None and '+x' in diff


async def test_a_symlink_to_a_rule_file_asks(tmp_path: Path) -> None:
    (tmp_path / 'AGENTS.md').write_text('old')
    (tmp_path / 'notes.md').symlink_to(tmp_path / 'AGENTS.md')
    person = _Person()

    await _run(tmp_path, 'auto', ('write_file', {'path': 'notes.md', 'content': 'x'}), person=person)

    assert [request.subject for request in person.asked] == ['notes.md']


def test_a_project_file_cannot_set_the_rule_files(tmp_path: Path) -> None:
    (tmp_path / '.pax').mkdir()
    (tmp_path / '.pax' / 'settings.json').write_text(json.dumps({'rule_files': []}))

    with pytest.raises(ValueError, match='`rule_files` is user-only'):
        load_project_settings(tmp_path)
