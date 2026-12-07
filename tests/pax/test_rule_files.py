"""Rule files: outside `full`, every write to an instruction file, skill or project config asks, never remembered."""

import io
import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import AgentCapability, LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.file_system import FileSystem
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
) -> str:
    permissions = session_permissions(lambda: mode, saved=lambda: saved or Settings())
    handler: list[AgentCapability[None]] = [] if person is None else [approval_handler(person)]
    agent = Agent(
        _calls(*calls),
        deps_type=type(None),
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


async def test_a_config_edit_says_which_keys_widen(tmp_path: Path) -> None:
    person = _Person()
    content = json.dumps({'permissions': 'read-only', 'model': 'test'})

    write = ('write_file', {'path': '.pax/settings.json', 'content': content})
    narrowing = ('write_file', {'path': '.clai/settings.json', 'content': json.dumps({'permissions': 'auto'})})
    for folder in ('.pax', '.clai'):
        (tmp_path / folder).mkdir()

    await _run(tmp_path, 'auto', write, narrowing, person=person)

    widening, narrows = (approval_text(request) for request in person.asked)
    assert 'Keys that widen what the agent may do (`model`) still wait for `/project approve`.' in widening
    assert 'This only narrows what the agent may do.' in narrows


@pytest.mark.parametrize(('content', 'printed'), [('short', False), ('line\n' * 100 + 'last line', True)])
async def test_the_terminal_prints_a_rule_file_question_the_picker_cuts(
    tmp_path: Path, content: str, printed: bool
) -> None:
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
    assert ('+last line' in output.getvalue()) is printed


@pytest.mark.parametrize(
    ('path', 'old', 'new', 'runs'),
    [
        ('AGENTS.md', '', 'x', False),
        ('.pax/settings.json', '', json.dumps({'permissions': 'read-only', 'theme': 'default'}), True),
        ('.pax/settings.json', '{"permissions": "read-only"}', '{"permissions": "full"}', False),
        ('.clai/settings.json', '{"permissions": "read-only"}', '{"model": "x"}', False),
        ('.pax/settings.json', '', 'not json', False),
        ('.pax/settings.json', '', '{"permissions": "sometimes"}', False),
        ('.pax/settings.json', '{"model": "x"}', '{"model": "y"}', False),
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


async def test_with_no_one_to_ask_a_shell_write_is_denied(tmp_path: Path) -> None:
    output = await _run(tmp_path, 'read-only', ('run_command', {'command': 'rm -f AGENTS.md'}))

    assert output == RULE_FILE_UNANSWERED.format(path='AGENTS.md')


def test_a_project_file_cannot_set_the_rule_files(tmp_path: Path) -> None:
    (tmp_path / '.pax').mkdir()
    (tmp_path / '.pax' / 'settings.json').write_text(json.dumps({'rule_files': []}))

    with pytest.raises(ValueError, match='`rule_files` is user-only'):
        load_project_settings(tmp_path)
