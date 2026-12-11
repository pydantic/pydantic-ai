"""Plugins draw highlights and notes on assistant text already in the live transcript."""

import io
from pathlib import Path
from typing import ClassVar

import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Decoration, Plugin, PluginHost, SessionStart, TranscriptBlock
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.prompt.decoration import underline
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.rendering.rendering import render_markdown
from tests.pax.surface_terminal import SurfaceTerminal

pytestmark = pytest.mark.anyio


class Notes(Plugin):
    hosts: ClassVar[list[PluginHost[None]]] = []

    async def on_session_start(self, event: SessionStart) -> None:
        self.hosts.append(self.host)


class SharedNotes(Notes):
    scope = 'process'


def rows(*, source: str, width: int) -> str:
    return render_markdown(source=source, width=width, thinking=False, colors='truecolor', continuation=None)


def underlined(lines: list[Text]) -> list[str]:
    return [line.plain[span.start : span.end] for line in lines for span in line.spans if span.style == 'underline']


@pytest.mark.parametrize(
    ('source', 'shown', 'selected', 'expected'),
    [
        ('the **migration** plan', ['the migration plan'], '**migration** plan', ['migration plan']),
        ('see [docs](http://x.example/a) now', ['see docs now'], 'docs](http://x.example/a) now', ['docs now']),
        ('one two three', ['one two', 'three'], 'two three', ['two', 'three']),
        ('one two', ['unrelated'], 'two', []),
    ],
)
def test_underline(source: str, shown: list[str], selected: str, expected: list[str]) -> None:
    start = source.index(selected)
    lines = underline([Text(line) for line in shown], source=source, ranges=[(start, start + len(selected))])
    assert underlined(lines) == expected


@pytest.mark.parametrize('plugin', ['Notes', 'SharedNotes'])
async def test_a_decoration_shows_until_the_plugin_removes_it_or_unloads(tmp_path: Path, plugin: str) -> None:
    Notes.hosts.clear()
    terminal = SurfaceTerminal(width=80, height=12)
    surface = PromptSurface(output=terminal, size=lambda: (80, 12))
    surface.full_screen = True
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=surface, force_terminal=True, width=80),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[PluginSettings(id='notes', factory=f'{__name__}:{plugin}')],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    [host] = Notes.hosts
    answer = TextPart('Run the **migration** behind a flag.')
    shell.session.replace_messages([ModelResponse(parts=[answer])])
    block = surface.markdown(render=rows, width=80)
    block.write(rows(source=answer.content, width=80))
    block.extend(answer.content)
    block.part = answer
    [target] = host.transcript_blocks()

    def screen() -> str:
        surface.refresh()
        surface.paint(('> ',))
        return '\n'.join(terminal.lines())

    host.decorate(target, Decoration(highlights=((8, 21),), notes=('reacted',)))
    assert '  reacted' in screen()
    assert '\x1b[1;4mmigration' in ''.join(block.rows(width=80)), 'the selected words are underlined'
    host.decorate(target, None)
    host.decorate(target, None)
    assert 'reacted' not in screen()
    host.decorate(target, Decoration(notes=('again',)))
    assert 'again' in screen()
    await shell.loader.unload('notes')
    assert 'again' not in screen()
    await shell.loader.close('exit')


def test_a_host_without_a_live_transcript_ignores_decorations() -> None:
    output = io.StringIO()
    host = PluginHost[None](name='notes', console=Console(file=output), settings={})
    response = ModelResponse(parts=[TextPart('x')])
    host.decorate(TranscriptBlock(response=response, part_index=0), Decoration(notes=('x',)))
    assert output.getvalue() == ''


def test_a_decoration_lands_on_the_very_part_of_two_equal_answers() -> None:
    transcript = TranscriptBuffer()
    first, second = TextPart('Done.'), TextPart('Done.')
    blocks = [transcript.markdown(render=rows, width=80) for _ in range(2)]
    blocks[0].part, blocks[1].part = first, second
    transcript.decorate('notes', Decoration(notes=('here',)), part=second)
    assert [bool(block.decorations) for block in blocks] == [False, True]
    transcript.decorate('notes', Decoration(notes=('equal',)), part=TextPart('Done.'))
    assert [bool(block.decorations) for block in blocks] == [False, True], 'a copy of both names neither'


def test_a_copy_of_an_answer_with_unique_text_lands_on_it() -> None:
    transcript = TranscriptBuffer()
    only = transcript.markdown(render=rows, width=80)
    only.part = TextPart('Only one.')
    transcript.decorate('notes', Decoration(notes=('copy',)), part=TextPart('Only one.'))
    assert only.decorations['notes'].notes == ('copy',)
