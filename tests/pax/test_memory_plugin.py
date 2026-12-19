"""The built-in `memory` plugin keeps the model's notes per project, for later sessions in that project to recall."""

import json
import os
import subprocess
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from uuid import uuid4

import anyio
import pytest
from inline_snapshot import snapshot
from rich.console import Console

from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.memory import MemoryMutation
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.builtin_plugins import memory, memory_import
from pydantic_ai_pax.builtin_plugins.memory import memory_root, project_folder, project_store
from pydantic_ai_pax.builtin_plugins.memory_import import claude_folder
from pydantic_ai_pax.cli import headless
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY

[DECLARATION] = [plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'memory']
[COMPACTION] = [plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'compaction']
MEMORY_TOOLS = {'write_memory', 'read_memory', 'delete_memory', 'search_memory'}
NOTE = '- The parser lives in src/parse.py'
VOLATILE = {'timestamp', 'run_id', 'conversation_id'}


def git(directory: Path, *args: str) -> None:
    subprocess.run(['git', '-C', str(directory), *args], check=True, capture_output=True, timeout=15)


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    repo = tmp_path / 'repo'
    repo.mkdir()
    git(repo, 'init', '--quiet', '--initial-branch=main')
    git(repo, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '--quiet', '--allow-empty', '-m', 'first')
    return repo.resolve()


@dataclass
class Requests:
    """Stands in for every model Pax resolves: saves a note when asked to remember, and keeps what each request sent."""

    sent: list[str] = field(default_factory=list[str])
    tools: list[set[str]] = field(default_factory=list[set[str]])
    snapshots: list[list[str]] = field(default_factory=list[list[str]])

    def resolve(self, name: str) -> Model:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            self.tools.append({tool.name for tool in info.function_tools})
            # A snapshot reaches the model as `<memory>`-framed user text, its notebook under a `MEMORY.md` heading.
            self.snapshots.append(
                [
                    item.content.removeprefix('### MEMORY.md\n\n')
                    for message in messages
                    if isinstance(message, ModelRequest)
                    for part in message.parts
                    if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
                    for item in part.content
                    if isinstance(item, TextContent) and item.content.startswith('### MEMORY.md')
                ]
            )
            dumped = json.loads(ModelMessagesTypeAdapter.dump_json(messages))
            for message in dumped:
                for key in VOLATILE:
                    message.pop(key, None)
                for part in message['parts']:
                    part.pop('timestamp', None)
            self.sent.append(json.dumps(dumped))
            last = messages[-1]
            asked = any(isinstance(part, UserPromptPart) and part.content == 'Remember this' for part in last.parts)
            if asked and not any(isinstance(part, ToolReturnPart) for part in last.parts):
                yield {0: DeltaToolCall(name='write_memory', json_args=json.dumps({'content': NOTE}), tool_call_id='m')}
                return
            yield 'Done'

        return FunctionModel(stream_function=stream, model_name=name)


async def session(
    tmp_path: Path, workspace: Path, *, declarations: list[PluginSettings] | None = None
) -> tuple[SessionRuntime[None, str], Requests]:
    shell = create_shell(
        create_stock_agent(),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model='openai:gpt-6'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[DECLARATION.model_copy(update={'enabled': True})] if declarations is None else declarations,
        project=ProjectSettings(),
        workspace=workspace,
        headless=True,
    )
    requests = Requests()
    shell.session.resolve_model = requests.resolve
    await shell.loader.load_all()
    return shell, requests


async def turns(tmp_path: Path, workspace: Path, *texts: str, **options: list[PluginSettings]) -> Requests:
    shell, requests = await session(tmp_path, workspace, **options)
    try:
        for text in texts:
            ended = await shell.run_turn(TurnStart(text=text), headless=True)
            assert ended.outcome == 'completed', ended.error
    finally:
        await shell.loader.close('exit')
    return requests


def recalled(requests: Requests) -> bool:
    return any(NOTE in snapshot for snapshot in requests.snapshots[-1])


async def test_off_by_default_and_a_note_is_recalled_in_the_next_session(tmp_path: Path, repository: Path) -> None:
    assert not DECLARATION.enabled
    first = await turns(tmp_path, repository, 'Remember this', 'Thanks')
    assert MEMORY_TOOLS <= first.tools[0]
    # Nothing saved yet, so the first run records no snapshot; the next run of the session records the note once,
    # appended to the history, so the request before it is still the prefix of the request after it.
    assert first.snapshots == [[], [], [NOTE]]
    assert first.sent[2].startswith(first.sent[1][:-1])

    saved = memory_root() / str(project_folder(repository)) / 'main' / 'MEMORY.md'
    assert saved.read_text() == NOTE + '\n'
    assert saved.parent.parent.parent.stat().st_mode & 0o777 == 0o700

    # A subfolder of the repository is the same project.
    (repository / 'src').mkdir()
    assert recalled(await turns(tmp_path, repository / 'src', 'Hi'))


def test_runs_in_one_process_share_the_store(tmp_path: Path) -> None:
    """Unit test, not VCR: in-process store caching, with no model request."""
    # `FileMemoryStore` serializes writes with a lock on the instance, so overlapping runs (a `/fork` beside the
    # foreground turn, web UI sessions) must share one.
    assert project_store(tmp_path, 'a') is project_store(tmp_path, 'a')
    assert project_store(tmp_path, 'a') is not project_store(tmp_path, 'b')


async def test_another_project_does_not_see_the_note(tmp_path: Path, repository: Path) -> None:
    await turns(tmp_path, repository, 'Remember this')
    other = tmp_path / 'other'
    other.mkdir()
    requests = await turns(tmp_path, other, 'Hi')
    assert MEMORY_TOOLS <= requests.tools[0]
    assert requests.snapshots == [[]]
    assert project_folder(other) != project_folder(repository)


async def test_worktrees_of_one_repository_share_it(tmp_path: Path, repository: Path) -> None:
    worktree = tmp_path / 'linked'
    git(repository, 'worktree', 'add', '--quiet', '-b', 'side', str(worktree))
    await turns(tmp_path, worktree, 'Remember this')
    assert recalled(await turns(tmp_path, repository, 'Hi'))


async def test_switched_off_it_adds_nothing(tmp_path: Path, repository: Path) -> None:
    await turns(tmp_path, repository, 'Remember this')
    off = await turns(tmp_path / 'off', repository, 'Hi', declarations=[DECLARATION])
    absent = await turns(tmp_path / 'absent', repository, 'Hi', declarations=[])
    assert off.sent == absent.sent
    assert off.tools == absent.tools
    assert not MEMORY_TOOLS & off.tools[0]


async def test_no_memory_in_the_home_folder(tmp_path: Path) -> None:
    home = Path.home()
    home.mkdir(parents=True, exist_ok=True)
    shell, requests = await session(tmp_path, home)
    try:
        assert 'home folder' in await shell.commands.execute_async('/memory')
        ended = await shell.run_turn(TurnStart(text='Hi'), headless=True)
        assert ended.outcome == 'completed', ended.error
    finally:
        await shell.loader.close('exit')
    assert not MEMORY_TOOLS & requests.tools[0]
    assert not memory_root().exists()


async def test_memory_command_names_the_folder(tmp_path: Path, repository: Path) -> None:
    shell, _ = await session(tmp_path, repository)
    try:
        shown = await shell.commands.execute_async('/memory')
    finally:
        await shell.loader.close('exit')
    assert str(memory_root() / str(project_folder(repository)) / 'main') in shown


async def test_not_on_windows(tmp_path: Path, repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, 'supports_local_workspace', lambda: False)
    shell, requests = await session(tmp_path, repository)
    try:
        assert 'Windows' in await shell.commands.execute_async('/memory')
        ended = await shell.run_turn(TurnStart(text='Hi'), headless=True)
        assert ended.outcome == 'completed', ended.error
    finally:
        await shell.loader.close('exit')
    assert not MEMORY_TOOLS & requests.tools[0]


def test_folder_names_read_as_the_project_and_stay_apart(tmp_path: Path) -> None:
    """Unit test, not VCR: memory folder naming, with no model request."""
    named = tmp_path / 'My Repo!'
    unnamed = tmp_path / '+++'
    elsewhere = tmp_path / 'b' / 'My Repo!'
    for folder in (named, unnamed, elsewhere):
        folder.mkdir(parents=True)
    assert str(project_folder(named)).startswith('my-repo-')
    assert str(project_folder(unnamed)).startswith('project-')
    assert project_folder(named) != project_folder(elsewhere)


INDEX = '- [Testing](feedback_testing.md): run the focused test first\n'
TOPIC = '---\nname: testing\n---\nRun `pytest tests/pax/test_memory_plugin.py` before the suite.\n'


@pytest.fixture
def claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repository: Path) -> Path:
    """Claude Code's memory folder for `repository`, under a `CLAUDE_CONFIG_DIR` of the test's own."""
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path / 'claude'))
    folder = claude_folder(repository)
    folder.mkdir(parents=True)
    (folder / 'MEMORY.md').write_text(INDEX)
    (folder / 'feedback_testing.md').write_text(TOPIC)
    return folder


async def commands(tmp_path: Path, workspace: Path, *lines: str) -> list[str]:
    """What each `/memory` line answers in one session, an error as `error: ...`."""
    shell, _ = await session(tmp_path, workspace)
    shown: list[str] = []
    try:
        for line in lines:
            try:
                shown.append(await shell.commands.execute_async(line))
            except ValueError as error:
                shown.append(f'error: {error}')
    finally:
        await shell.loader.close('exit')
    return shown


def pax_file(repository: Path, name: str) -> Path:
    return memory_root() / str(project_folder(repository)) / 'main' / name


def test_claude_code_names_a_project_folder_by_its_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit test, not VCR: the folder name Claude Code gives a project, with no model request."""
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    assert claude_folder(Path('/Users/you/code/bakery.orders')) == (
        tmp_path / 'projects' / '-Users-you-code-bakery-orders' / 'memory'
    )


async def test_import_shows_the_change_and_writes_only_what_you_approve(
    tmp_path: Path, repository: Path, claude: Path
) -> None:
    # Another project's memory stays out.
    other = claude_folder(tmp_path / 'other')
    other.mkdir(parents=True)
    (other / 'MEMORY.md').write_text('- another project\n')
    saved = pax_file(repository, 'MEMORY.md')
    saved.parent.mkdir(parents=True)
    saved.write_text(NOTE + '\n')

    [preview, *_] = shown = await commands(tmp_path, repository, '/memory import', '/memory import approve')
    assert preview.replace(str(claude), 'CLAUDE').replace(str(saved.parent), 'PAX') == snapshot(
        """\
Claude Code memory: CLAUDE
This project's Pax memory: PAX
  changed: MEMORY.md
  new: feedback_testing.md

--- pax/MEMORY.md
+++ pax/MEMORY.md
@@ -1 +1,7 @@
 - The parser lives in src/parse.py
+
+## From Claude Code memory
+
+- [Testing](feedback_testing.md): run the focused test first
+
+## End of Claude Code memory

--- /dev/null
+++ pax/feedback_testing.md
@@ -0,0 +1,4 @@
+---
+name: testing
+---
+Run `pytest tests/pax/test_memory_plugin.py` before the suite.

/memory import approve writes exactly this. Files only Pax has stay; nothing is deleted.\
"""
    )
    assert shown[1] == f'Imported MEMORY.md, feedback_testing.md into {saved.parent}.'
    assert saved.read_text() == f'{NOTE}\n\n## From Claude Code memory\n\n{INDEX}\n## End of Claude Code memory\n'
    assert pax_file(repository, 'feedback_testing.md').read_text() == TOPIC
    assert 'another project' not in saved.read_text()
    # The model gets the imported index with the next prompt.
    assert any('run the focused test first' in note for note in (await turns(tmp_path, repository, 'Hi')).snapshots[0])


async def test_running_it_again_replaces_what_it_imported(tmp_path: Path, repository: Path, claude: Path) -> None:
    await commands(tmp_path, repository, '/memory import', '/memory import approve')
    saved = pax_file(repository, 'MEMORY.md')
    saved.write_text(saved.read_text() + '- A note Pax added after the import\n')
    (claude / 'MEMORY.md').write_text(INDEX + '- [Releases](releases.md): tag from main\n')
    (claude / 'releases.md').write_text('Tag from main.\n')

    preview, approved, again = await commands(
        tmp_path, repository, '/memory import', '/memory import approve', '/memory import'
    )
    assert '  changed: MEMORY.md\n  new: releases.md\n  unchanged: feedback_testing.md\n' in preview
    assert '+- [Releases](releases.md): tag from main\n' in preview
    assert approved.startswith('Imported MEMORY.md, releases.md into ')
    assert saved.read_text() == (
        '## From Claude Code memory\n\n'
        f'{INDEX}- [Releases](releases.md): tag from main\n\n'
        '## End of Claude Code memory\n'
        '- A note Pax added after the import\n'
    )
    assert again.endswith("Nothing to change: Pax's memory already holds this.")


def test_a_lost_closing_heading_keeps_the_notes_after_it() -> None:
    """With the closing heading deleted, the import adds a new section, and the next one replaces only that.

    Not a VCR test: it makes no model request, and a hand-edited `MEMORY.md` is easiest to state directly.
    """
    orphaned = f'{memory_import.BEGIN}\n\n- old import\n- A note Pax added\n'
    once = memory_import.with_section(orphaned, '- first')
    assert once.endswith(f'- A note Pax added\n\n{memory_import.BEGIN}\n\n- first\n\n{memory_import.END}\n')
    assert memory_import.with_section(once, '- second') == once.replace('- first', '- second')


async def test_approval_needs_the_preview_to_still_hold(tmp_path: Path, repository: Path, claude: Path) -> None:
    def edit_claude() -> None:
        (claude / 'feedback_testing.md').write_text('changed\n')

    async def approve_after(edit: Callable[[], None]) -> str:
        shell, _ = await session(tmp_path, repository)
        try:
            await shell.commands.execute_async('/memory import')
            edit()
            with pytest.raises(ValueError) as raised:
                await shell.commands.execute_async('/memory import approve')
            # A refused approval is spent: the next one needs a new preview.
            with pytest.raises(ValueError, match='run /memory import first'):
                await shell.commands.execute_async('/memory import approve')
        finally:
            await shell.loader.close('exit')
        return str(raised.value)

    assert await approve_after(edit_claude) == (
        'Claude Code memory changed since the preview. Run /memory import to see it again.'
    )

    def edit_pax() -> None:
        pax_file(repository, 'MEMORY.md').parent.mkdir(parents=True, exist_ok=True)
        pax_file(repository, 'MEMORY.md').write_text('- written meanwhile\n')

    assert await approve_after(edit_pax) == (
        "Pax's MEMORY.md changed since the preview. Run /memory import to see it again. Nothing written."
    )
    assert pax_file(repository, 'MEMORY.md').read_text() == '- written meanwhile\n'
    assert not pax_file(repository, 'feedback_testing.md').exists()


async def test_approval_refuses_a_file_that_grew_past_the_limit(
    tmp_path: Path, repository: Path, claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exactly at the limit at preview time; after the append, a capped read still matches the preview.
    monkeypatch.setattr(memory_import, 'MAX_CHARS', 200)
    saved = pax_file(repository, 'feedback_testing.md')
    saved.parent.mkdir(parents=True)
    saved.write_text('x' * 199 + '\n')
    shell, _ = await session(tmp_path, repository)
    try:
        await shell.commands.execute_async('/memory import')
        saved.write_text(saved.read_text() + '- appended after the preview\n')
        with pytest.raises(ValueError, match=r"Pax's feedback_testing\.md changed since the preview"):
            await shell.commands.execute_async('/memory import approve')
    finally:
        await shell.loader.close('exit')
    assert saved.read_text().endswith('- appended after the preview\n')
    assert not pax_file(repository, 'MEMORY.md').exists()


@pytest.mark.parametrize(
    ('raced', 'written'),
    [('MEMORY.md', 'Nothing written.'), ('feedback_testing.md', 'Written already: MEMORY.md.')],
)
async def test_a_write_that_loses_a_race_stops_the_import(
    tmp_path: Path, repository: Path, claude: Path, monkeypatch: pytest.MonkeyPatch, raced: str, written: str
) -> None:
    store = project_store(memory_root(), str(project_folder(repository)))
    write = store.write

    async def racing(path: str, content: str, *, expected_version: str | None) -> MemoryMutation:
        if path.endswith(f'/{raced}'):
            await anyio.Path(pax_file(repository, raced)).parent.mkdir(parents=True, exist_ok=True)
            await anyio.Path(pax_file(repository, raced)).write_text('raced\n')
        return await write(path, content, expected_version=expected_version)

    monkeypatch.setattr(store, 'write', racing)
    _, refused = await commands(tmp_path, repository, '/memory import', '/memory import approve')
    assert refused == (f"error: Pax's {raced} changed while importing. Run /memory import to see it again. {written}")
    assert pax_file(repository, raced).read_text() == 'raced\n'
    if raced == 'MEMORY.md':
        assert not pax_file(repository, 'feedback_testing.md').exists()


async def test_files_it_leaves_out(
    tmp_path: Path, repository: Path, claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(memory_import, 'MAX_CHARS', 100)
    (claude / 'MEMORY.md').write_text('- one more note\n')
    (claude / 'feedback_testing.md').unlink()
    (claude / 'large.md').write_text('x' * 101)
    (claude / 'linked.md').symlink_to(tmp_path / 'elsewhere.md')
    (claude / '.hidden.md').write_text('hidden')
    (claude / 'two words.md').write_text('spaced')
    (claude / 'binary.md').write_bytes(b'\xff')
    (claude / 'kept.md').write_text('kept\n')
    (claude / 'big_in_pax.md').write_text('small\n')
    pax_file(repository, 'big_in_pax.md').parent.mkdir(parents=True)
    pax_file(repository, 'big_in_pax.md').write_text('y' * 101)
    pax_file(repository, 'MEMORY.md').write_text('z' * 90)
    [preview] = await commands(tmp_path, repository, '/memory import')
    assert preview.split('\n')[2:11] == snapshot(
        [
            '  new: kept.md',
            '  skipped: .hidden.md (hidden)',
            '  skipped: binary.md (unreadable: UnicodeDecodeError)',
            '  skipped: large.md (over 100 characters)',
            '  skipped: linked.md (not a regular file)',
            '  skipped: MEMORY.md (with the import, the copy in Pax would be over 100 characters)',
            '  skipped: big_in_pax.md (the copy in Pax is over 100 characters)',
            "  skipped: two words.md (a name Pax memory can't hold)",
            '',
        ]
    )


async def test_nothing_to_import(tmp_path: Path, repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path / 'claude'))
    missing, approve = await commands(tmp_path, repository, '/memory import', '/memory import approve')
    assert missing.endswith('Nothing to import: no Markdown files there.')
    assert approve == 'error: Nothing to approve: run /memory import first to see what it would change.'
    claude_folder(repository).mkdir(parents=True)
    [empty] = await commands(tmp_path, repository, '/memory import')
    assert empty.endswith('Nothing to import: no Markdown files there.')


async def test_a_worktree_imports_its_repository_memory(tmp_path: Path, repository: Path, claude: Path) -> None:
    """Claude Code and Pax both keep one memory per repository, shared by its worktrees."""
    worktree = tmp_path / 'linked'
    git(repository, 'worktree', 'add', '--quiet', '-b', 'side', str(worktree))
    await commands(tmp_path, worktree, '/memory import', '/memory import approve')
    assert pax_file(repository, 'feedback_testing.md').read_text() == TOPIC


async def test_memory_command_usage(tmp_path: Path, repository: Path) -> None:
    shell, _ = await session(tmp_path, repository)
    try:
        with pytest.raises(ValueError, match=r'Usage: /memory \[import \[approve\]\]'):
            await shell.commands.execute_async('/memory forget')
        command = shell.commands.get('memory')
        assert command is not None
        assert list(command.complete([])) == ['import']
        assert list(command.complete(['import', ''])) == ['approve']
        assert list(command.complete(['import', 'approve', ''])) == []
    finally:
        await shell.loader.close('exit')


def request_outline(messages: list[ModelMessage]) -> list[str]:
    """What a request holds that a session's continuity rests on, in order: the summary, memory and prompts."""
    outline: list[str] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, CompactionPart):
                outline.append(f'summary: {part.content}')
            elif isinstance(part, UserPromptPart) and isinstance(part.content, str):
                if not part.content.startswith('<system>'):
                    outline.append(f'prompt: {part.content[:20]}')
            elif isinstance(part, UserPromptPart):
                outline.extend(
                    f'memory: {item.content.removeprefix("### MEMORY.md").strip()}'
                    for item in part.content
                    if isinstance(item, TextContent) and item.content.startswith('### MEMORY.md')
                )
    return outline


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_a_resumed_session_knows_its_work_after_automatic_compaction(
    tmp_path: Path, repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After an automatic compaction and `pax -p --resume`, the session still has its open task, owned worktree and
    pending review, and the memory it gets last is the current one, not what the summary recorded."""
    monkeypatch.chdir(repository)
    monkeypatch.setattr(
        headless,
        'STOCK_PLUGINS',
        (
            DECLARATION.model_copy(update={'enabled': True}),
            COMPACTION.model_copy(update={'settings': {'threshold_tokens': 2_000, 'protected_tokens': 0}}),
        ),
    )
    saved = pax_file(repository, 'MEMORY.md')
    saved.parent.mkdir(parents=True)
    saved.write_text('- Owned worktree: ../wt-18403\n- Open task: docs for /memory import\n- Pending review: #18411\n')
    sent: list[list[ModelMessage]] = []

    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('Working on #18403 in ../wt-18403; review #18411 pending.')])

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        sent.append(messages)
        yield 'ok'

    agent = create_stock_agent(FunctionModel(function=summarize, stream_function=answer))
    monkeypatch.setattr(headless, 'create_agent', lambda: agent)
    store = SettingsStore(tmp_path / 'config.db')
    conversation = str(uuid4())

    async def run(text: str, *, session_id: str | None = None, resume: str | None = None) -> None:
        """`pax -p TEXT`, with `--session-id` or `--resume`."""
        settings = Settings(model=None)
        launched = await headless.run_headless(
            text=text, settings=settings, store=store, project=ProjectSettings(), session_id=session_id, resume=resume
        )
        assert launched == 0

    # Each prompt is long enough that the second one fills past the threshold, and summarizing the first saves tokens.
    await run('Read the log: ' + 'log ' * 3_000, session_id=conversation)
    await run('And this one: ' + 'log ' * 3_000, resume=conversation)
    # The review merged meanwhile, and another one waits.
    saved.write_text(
        '- Owned worktree: ../wt-18403\n- Open task: docs for /memory import\n- Pending review: #18450 (#18411 merged)\n'
    )
    await run('What next?', resume=conversation)

    assert request_outline(sent[1]) == snapshot(
        [
            'summary: Working on #18403 in ../wt-18403; review #18411 pending.',
            """\
memory: - Owned worktree: ../wt-18403
- Open task: docs for /memory import
- Pending review: #18411\
""",
            'prompt: And this one: log lo',
        ]
    )
    assert request_outline(sent[2]) == snapshot(
        [
            'summary: Working on #18403 in ../wt-18403; review #18411 pending.',
            """\
memory: - Owned worktree: ../wt-18403
- Open task: docs for /memory import
- Pending review: #18411\
""",
            'prompt: And this one: log lo',
            """\
memory: - Owned worktree: ../wt-18403
- Open task: docs for /memory import
- Pending review: #18450 (#18411 merged)\
""",
            'prompt: What next?',
        ]
    )
