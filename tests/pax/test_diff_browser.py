"""Headless `/diffs` TUI browser interactions, rendering safety, and runtime integration."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import threading
from collections.abc import Generator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from io import StringIO
from pathlib import Path

import pytest
from prompt_toolkit.input import create_pipe_input
from rich.console import Console
from rich.text import Text
from termflow.ansi.utils import visible_length
from termflow.diff import DiffLine
from termflow.tui.completion import CompleteEvent, Document
from termflow.tui.keys import Key
from termflow.tui.layout import truncate

from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, WorkspaceRef
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.diff_review import (
    DiffEntry,
    DiffSnapshot,
    NoteAnchor,
    ReviewBundle,
    ReviewedFile,
    ReviewError,
    ReviewNote,
    checkpoint_ref,
    diff_context_lines,
    format_notes_for_prompt,
    load_review_bundle,
    parse_unified_diff,
    save_checkpoint,
)
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.menus.diff_browser import (
    CloseReview,
    DiffBrowser,
    OpenInEditor,
    _match_in_file,  # pyright: ignore[reportPrivateUsage]
    checkout_file,
    open_diff_browser,
)
from pydantic_ai_pax.ui.menus.menu_worker import without_terminal
from pydantic_ai_pax.ui.prompt.question_input import Paste, TranscriptKey
from pydantic_ai_pax.ui.rendering import theme
from tests.pax.test_live_prompt import editor
from tests.pax.test_web_changes import git


def plain_frame(lines: list[str]) -> str:
    return '\n'.join(Text.from_ansi(line).plain for line in lines)


def sample_bundle(tmp_path: Path, *, with_checkpoint: bool = False) -> ReviewBundle:
    diff_a, _ = parse_unified_diff(
        '--- a/src/weather/forecast.py\n'
        '+++ b/src/weather/forecast.py\n'
        '@@ -10,3 +10,5 @@ def fetch_forecast(city):\n'
        ' def fetch_forecast(city):\n'
        '-    return SAMPLE.get(city, [])\n'
        '+    if city not in SAMPLE:\n'
        '+        return []\n'
        '+    return SAMPLE[city]\n'
    )
    diff_b, _ = parse_unified_diff(
        '--- /dev/null\n+++ b/src/weather/cache.py\n@@ -0,0 +1,2 @@\n+CACHE: dict[str, str] = {}\n+TTL = 60\n'
    )
    file_a = ReviewedFile(
        path='src/weather/forecast.py',
        status='M',
        added=3,
        removed=1,
        lines=diff_a,
        uncommitted=True,
    )
    file_b = ReviewedFile(
        path='src/weather/cache.py',
        status='A',
        added=2,
        removed=0,
        lines=diff_b,
        uncommitted=False,
    )
    file_bin = ReviewedFile(path='assets/logo.png', status='A', note='Binary file.', uncommitted=True)
    file_trunc = ReviewedFile(path='src/weather/long.py', status='M', added=5, removed=0, lines=diff_b, truncated=True)
    since_snap = (
        DiffSnapshot(scope='since_review', files=(file_a,), has_checkpoint=True)
        if with_checkpoint
        else DiffSnapshot(
            scope='since_review',
            note='No review checkpoint yet. Press Ctrl+A to mark the current state as reviewed.',
            has_checkpoint=False,
        )
    )
    return ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(scope='all', files=(file_a, file_b, file_bin, file_trunc), base='main'),
        uncommitted=DiffSnapshot(scope='uncommitted', files=(file_a, file_bin), base='HEAD'),
        since_review=since_snap,
        checkpoint_oid='a' * 40 if with_checkpoint else None,
    )


def make_browser(
    tmp_path: Path,
    *,
    bundle: ReviewBundle | None = None,
    keys: list[str] | None = None,
    with_checkpoint: bool = False,
    refresh_error: str | None = None,
    mark_error: str | None = None,
    editor_cmd: list[str] | None = None,
    ran_editors: list[list[str]] | None = None,
    editor_error: OSError | None = None,
) -> tuple[DiffBrowser, list[str]]:
    current = [bundle or sample_bundle(tmp_path, with_checkpoint=with_checkpoint)]
    events: list[str] = []
    key_iter = iter(keys or [])

    def refresh() -> ReviewBundle:
        events.append('refresh')
        if refresh_error is not None:
            raise ReviewError(refresh_error)
        return current[0]

    def mark_reviewed() -> ReviewBundle:
        events.append('mark_reviewed')
        if mark_error is not None:
            raise ReviewError(mark_error)
        empty_since = DiffSnapshot(scope='since_review', files=(), has_checkpoint=True)
        current[0] = ReviewBundle(
            repo_root=current[0].repo_root,
            all=current[0].all,
            uncommitted=current[0].uncommitted,
            since_review=empty_since,
            checkpoint_oid='b' * 40,
        )
        return current[0]

    def run_editor(cmd: Sequence[str]) -> int:
        if ran_editors is not None:
            ran_editors.append(list(cmd))
        if editor_error is not None:
            raise editor_error
        return 0

    browser = DiffBrowser(
        bundle=current[0],
        refresh=refresh,
        mark_reviewed=mark_reviewed,
        output=StringIO(),
        key_source=lambda: next(key_iter),
        size=lambda: (120, 28),
        editor_cmd=lambda: editor_cmd,
        run_editor=run_editor,
    )
    return browser, events


@pytest.mark.parametrize('width,height', [(120, 30), (80, 24), (50, 14), (24, 10), (12, 5), (1, 4)])
def test_frame_fits_every_terminal_size_and_neutralizes_control_sequences(
    tmp_path: Path, width: int, height: int
) -> None:
    unsafe_diff, _ = parse_unified_diff(
        '--- a/evil\x1b]52;c;bad\x07.py\n+++ b/evil\x1b]52;c;bad\x07.py\n@@ -1 +1 @@\n-old\tval\n+new\x1b[2Jval\ufe0f\ue000\u2028\n'
    )
    unsafe_file = ReviewedFile(path='evil\x1b]52;c;bad\x07.py', status='M', added=1, removed=1, lines=unsafe_diff)
    bundle = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(scope='all', files=(unsafe_file,), base='main', omitted=3),
        uncommitted=DiffSnapshot(scope='uncommitted', files=(unsafe_file,), base='HEAD'),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=False, note='No checkpoint.'),
    )
    browser, _ = make_browser(tmp_path, bundle=bundle)
    # Add a note so wrapped note rendering is tested at every size too.
    browser.handle_key(Key.DOWN)
    browser.handle_key(Key.DOWN)
    browser.handle_key('ctrl-n')
    for ch in 'Check this long review note across narrow panes':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)

    for mode in ('browse', 'note', 'search'):
        if mode == 'note':
            browser.handle_key('ctrl-n')
        elif mode == 'search':
            browser.handle_key(Key.ESCAPE)
            browser.handle_key('/')
        frame = browser.frame(width=width, height=height)
        assert len(frame) <= height
        assert all(visible_length(line) <= max(1, width - 1) for line in frame)
        joined = '\n'.join(frame)
        assert '\x1b]52;' not in joined and '\x07' not in joined and '\x1b[2J' not in joined
        if width >= 80 and mode == 'browse':
            assert 'old→   val' in plain_frame(frame) and 'val\\u{fe0f}' in plain_frame(frame)
            # Above U+00FF at its full width, so U+2028 can't read as the escape `\x20` and the text `28`.
            assert '\\u{fe0f}\\ue000\\u2028' in plain_frame(frame)


@pytest.mark.parametrize('palette', ['default', 'tokyo_night'])
@pytest.mark.parametrize('background', [None, '#FFFFFF'])
def test_theme_and_light_background_rendering(tmp_path: Path, palette: str, background: str | None) -> None:
    browser, _ = make_browser(tmp_path)
    with theme.use(lambda: palette, background=background):
        frame = browser.frame(width=110, height=26)
        renderer = theme.diff_renderer()
        expected_removed = renderer.render_line(
            DiffLine(kind='remove', content='    return SAMPLE.get(city, [])', raw='-    return SAMPLE.get(city, [])'),
            language='python',
        )
        expected_added = renderer.render_line(
            DiffLine(kind='add', content='    if city not in SAMPLE:', raw='+    if city not in SAMPLE:'),
            language='python',
        )
    text = plain_frame(frame)
    assert 'Pax > Diffs' in text
    assert '[All (4)]' in text
    assert 'Uncommitted (2)' in text
    assert 'Since review (-)' in text
    assert 'src/weather/forecast.py' in text
    assert 'Binary file.' in text
    assert '[Diff truncated]' in text
    joined = '\n'.join(frame)
    assert expected_removed and expected_removed in joined
    assert expected_added and expected_added in joined


def test_theme_palettes_and_light_background_produce_distinct_styled_frames(tmp_path: Path) -> None:
    """Switching palettes or dark/light background changes the ANSI styling emitted for diff rows."""
    browser, _ = make_browser(tmp_path)
    with theme.use(lambda: 'default', background=None):
        default_dark = '\n'.join(browser.frame(width=110, height=26))
    with theme.use(lambda: 'default', background='#FFFFFF'):
        default_light = '\n'.join(browser.frame(width=110, height=26))
    with theme.use(lambda: 'tokyo_night', background=None):
        tokyo_dark = '\n'.join(browser.frame(width=110, height=26))
    assert default_dark != default_light
    assert default_dark != tokyo_dark


def test_cycle_scope_clears_render_cache_for_same_path_with_different_lines(tmp_path: Path) -> None:
    """Switching scopes via Ctrl+V never shows cached diff text from the previous scope."""
    all_lines, _ = parse_unified_diff('--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-base = 0\n+all_only_value = 1\n')
    uncommitted_lines, _ = parse_unified_diff(
        '--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-committed = 1\n+uncommitted_only_value = 2\n'
    )
    bundle = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(
            scope='all',
            files=(ReviewedFile(path='a.py', status='M', added=1, removed=1, lines=all_lines, uncommitted=True),),
            base='main',
        ),
        uncommitted=DiffSnapshot(
            scope='uncommitted',
            files=(
                ReviewedFile(path='a.py', status='M', added=1, removed=1, lines=uncommitted_lines, uncommitted=True),
            ),
            base='HEAD',
        ),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
    )
    browser, _ = make_browser(tmp_path, bundle=bundle)
    first_text = plain_frame(browser.frame(width=100, height=20))
    assert 'all_only_value = 1' in first_text
    assert 'uncommitted_only_value = 2' not in first_text

    browser.handle_key('ctrl-v')
    assert browser.scope == 'uncommitted'
    second_text = plain_frame(browser.frame(width=100, height=20))
    assert 'uncommitted_only_value = 2' in second_text
    assert 'all_only_value = 1' not in second_text


def test_old_side_notes_are_disambiguated_by_diff_baseline(tmp_path: Path) -> None:
    """Old-side notes in `all` and `uncommitted` at the same path/line do not collide or overwrite each other."""
    all_lines, _ = parse_unified_diff('--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-from_main = 1\n+current = 3\n')
    uncommitted_lines, _ = parse_unified_diff('--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-from_head = 2\n+current = 3\n')
    bundle = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(
            scope='all',
            files=(ReviewedFile(path='a.py', status='M', added=1, removed=1, lines=all_lines, uncommitted=True),),
            base='main',
            baseline='main-oid',
        ),
        uncommitted=DiffSnapshot(
            scope='uncommitted',
            files=(
                ReviewedFile(path='a.py', status='M', added=1, removed=1, lines=uncommitted_lines, uncommitted=True),
            ),
            base='HEAD',
            baseline='head-oid',
        ),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
    )
    browser, _ = make_browser(tmp_path, bundle=bundle)
    # Row 0: file header, 1: hunk, 2: removed line 1 (`-from_main = 1`).
    browser.handle_key(Key.DOWN)
    browser.handle_key(Key.DOWN)
    browser.handle_key('ctrl-n')
    for ch in 'Main removal note':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)
    assert 'Note: Main removal note' in plain_frame(browser.frame(width=100, height=20))

    # Switch to `uncommitted`: different baseline, so the `all` note does not render on `-from_head = 2`.
    browser.handle_key('ctrl-v')
    assert browser.scope == 'uncommitted'
    assert 'Main removal note' not in plain_frame(browser.frame(width=100, height=20))
    browser.handle_key(Key.HOME)
    browser.handle_key(Key.DOWN)
    browser.handle_key(Key.DOWN)
    browser.handle_key('ctrl-n')
    for ch in 'Head removal note':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)
    assert len(browser.notes) == 2
    uncommitted_text = plain_frame(browser.frame(width=100, height=20))
    assert 'Note: Head removal note' in uncommitted_text
    assert 'Main removal note' not in uncommitted_text

    # Back in `all`, the original note survives intact without the `uncommitted` note.
    browser.handle_key('ctrl-v')
    browser.handle_key('ctrl-v')
    assert browser.scope == 'all'
    all_text = plain_frame(browser.frame(width=100, height=20))
    assert 'Note: Main removal note' in all_text
    assert 'Head removal note' not in all_text


def test_note_on_a_line_sharing_its_context_is_not_kept() -> None:
    """Identical lines sharing a note's context are ambiguous, even when one keeps the note's line number."""
    lines, _ = parse_unified_diff('--- a/x.py\n+++ b/x.py\n@@ -1,0 +10,5 @@\n' + '+x\n' * 5)
    file = ReviewedFile(path='x.py', status='M', added=5, lines=lines)
    at = partial(NoteAnchor, path='x.py', side='new')
    match = partial(_match_in_file, file, line='+x', baseline='')
    assert match(anchor=at(line=11), context=diff_context_lines(lines, 2)) == (False, {at(line=11), at(line=13)})
    assert match(anchor=at(line=12), context=diff_context_lines(lines, 3)) == (True, set())


def test_mark_reviewed_asks_again_when_content_is_not_shown(tmp_path: Path) -> None:
    """Binary-looking files may be source hidden by `-diff`, so Ctrl+A asks again; empty files do not."""

    def bundle(*files: ReviewedFile) -> ReviewBundle:
        return ReviewBundle(
            repo_root=tmp_path,
            all=DiffSnapshot(scope='all', files=files, base='main'),
            uncommitted=DiffSnapshot(scope='uncommitted', files=files, base='HEAD'),
            since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
        )

    hidden, events = make_browser(
        tmp_path, bundle=bundle(ReviewedFile(path='a.py', status='M', note='Binary file.', hides_content=True))
    )
    hidden.handle_key('ctrl-a')
    assert events == [] and 'Press Ctrl+A again' in hidden.notice
    empty_file = ReviewedFile(path='e.py', status='A', note='Empty file.')
    filtered, events = make_browser(
        tmp_path, bundle=bundle(empty_file, ReviewedFile(path='f.py', status='M', note='Mode changed.'))
    )
    filtered.file_query = 'e.py'
    filtered.handle_key('ctrl-a')
    assert events == [] and 'Press Ctrl+A again' in filtered.notice
    empty, events = make_browser(tmp_path, bundle=bundle(empty_file))
    empty.handle_key('ctrl-a')
    assert events == ['mark_reviewed']

    # With a checkpoint, Ctrl+A covers `Since review`, so any other view asks again: `Uncommitted` shows only the
    # uncommitted hunk of a file whose earlier edits were committed since the checkpoint.
    changed = ReviewedFile(path='c.py', status='M', added=2)
    since = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(scope='all', files=(changed,), base='main'),
        uncommitted=DiffSnapshot(scope='uncommitted', files=(replace(changed, added=1),), base='HEAD'),
        since_review=DiffSnapshot(scope='since_review', files=(changed,), has_checkpoint=True),
    )
    for scope in ('uncommitted', 'all'):
        other, events = make_browser(tmp_path, bundle=since)
        other.scope = scope
        other.handle_key('ctrl-a')
        assert events == [] and 'Press Ctrl+A again' in other.notice
    reviewed, events = make_browser(tmp_path, bundle=since)
    reviewed.scope = 'since_review'
    reviewed.handle_key('ctrl-a')
    assert events == ['mark_reviewed']


def test_file_note_shows_above_its_diff_and_cursor_skips_escapes(tmp_path: Path) -> None:
    """A file with a note and a diff shows both; the input cursor counts escaped characters at their shown width."""
    lines, _ = parse_unified_diff('--- a/l.py\n+++ b/l.py\n@@ -1 +1 @@\n-old = 1\n+new = \ufffd\n')
    file = ReviewedFile(path='l.py', status='M', lines=lines, note='Bytes that are not UTF-8 are shown as \ufffd.')
    bundle = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(scope='all', files=(file,), base='main'),
        uncommitted=DiffSnapshot(scope='uncommitted', files=(file,), base='HEAD'),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
    )
    browser, _ = make_browser(tmp_path, bundle=bundle)
    shown = plain_frame(browser.frame(width=100, height=20))
    assert 'shown as \ufffd' in shown and 'new = \ufffd' in shown
    browser.handle_key('ctrl-n')
    for ch in 'a\ufe0fb':
        browser.handle_key(ch)
    browser.handle_key(Key.LEFT)
    assert browser._render_input_line('> ', width=60, role=theme.INFO).endswith('a\\u{fe0f}▌b')  # pyright: ignore[reportPrivateUsage]


def test_reload_reconciles_shifted_and_outdated_notes(tmp_path: Path) -> None:
    """Reloading after edits shifts notes whose context moved and marks unmatched notes outdated instead of mis-anchoring."""
    target = tmp_path / 'src' / 'app.py'
    target.parent.mkdir(parents=True)
    target.write_text('ok = True\n')
    v1_diff, _ = parse_unified_diff(
        '--- a/src/app.py\n'
        '+++ b/src/app.py\n'
        '@@ -10,4 +10,5 @@ def f():\n'
        '-    return 1\n'
        ' def f():\n'
        '+    x = compute()\n'
        '+    return x\n'
        ' # end\n'
    )
    # Version 2: 2 lines inserted above, shifting `+    x = compute()` from line 11 to line 13 with same context.
    v2_diff, _ = parse_unified_diff(
        '--- a/src/app.py\n'
        '+++ b/src/app.py\n'
        '@@ -10,4 +12,5 @@ def f():\n'
        '-    return 1\n'
        ' def f():\n'
        '+    x = compute()\n'
        '+    return x\n'
        ' # end\n'
    )
    # Version 3: line 13 replaced by unrelated code (context no longer matches) and baseline changed.
    v3_diff, _ = parse_unified_diff(
        '--- a/src/app.py\n'
        '+++ b/src/app.py\n'
        '@@ -10,2 +12,3 @@ def f():\n'
        ' def f():\n'
        '+    unrelated = 42\n'
        '+    return unrelated\n'
    )
    # Version 4: line 13 replaced again so a second note added on line 13 also becomes outdated.
    v4_diff, _ = parse_unified_diff(
        '--- a/src/app.py\n'
        '+++ b/src/app.py\n'
        '@@ -10,2 +12,3 @@ def f():\n'
        ' def f():\n'
        '+    final_value = 99\n'
        '+    return final_value\n'
    )

    def make_ver(lines: tuple[DiffEntry, ...], *, baseline: str) -> ReviewBundle:
        f = ReviewedFile(path='src/app.py', status='M', added=2, removed=1, lines=lines, uncommitted=True)
        return ReviewBundle(
            repo_root=tmp_path,
            all=DiffSnapshot(scope='all', files=(f,), base='main', baseline=baseline),
            uncommitted=DiffSnapshot(scope='uncommitted', files=(f,), base='HEAD', baseline='head-1'),
            since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
        )

    empty_bundle = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(scope='all', files=(), base='main', baseline='base-2'),
        uncommitted=DiffSnapshot(scope='uncommitted', files=(), base='HEAD', baseline='head-1'),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
    )
    versions = iter(
        [
            make_ver(v2_diff, baseline='base-1'),
            make_ver(v3_diff, baseline='base-2'),
            make_ver(v4_diff, baseline='base-2'),
            empty_bundle,
        ]
    )
    initial = make_ver(v1_diff, baseline='base-1')
    browser = DiffBrowser(
        bundle=initial,
        refresh=lambda: next(versions),
        mark_reviewed=lambda: initial,
        output=StringIO(),
        editor_cmd=lambda: ['nvim'],
    )
    # Add a file note, a hunk-header note (line 10), an old-side note on `-    return 1` (also line 10),
    # and a new-side note on `+    x = compute()` (line 11).
    browser.handle_key('ctrl-n')
    for ch in 'Top note':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)
    browser.handle_key(Key.DOWN)  # file note
    browser.handle_key(Key.DOWN)  # hunk header (`line=10, side='hunk'`)
    browser.handle_key('ctrl-n')
    for ch in 'Hunk summary note':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)
    browser.handle_key(Key.DOWN)  # hunk note row
    browser.handle_key(Key.DOWN)  # `-    return 1` (`line=10, side='old'`)
    browser.handle_key('ctrl-n')
    for ch in 'Why remove 1?':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)
    browser.handle_key(Key.DOWN)  # remove note row
    browser.handle_key(Key.DOWN)  # context `def f():`
    browser.handle_key(Key.DOWN)  # `+    x = compute()` (`line=11, side='new'`)
    browser.handle_key('ctrl-n')
    for ch in 'Cache compute() so repeated calls stay fast across wraps':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)

    # First reload: `+    x = compute()` shifted from line 11 to line 13; hunk header text changed so its note
    # becomes outdated while `-    return 1` stays live at line 10.
    browser.reload()
    assert NoteAnchor(path='src/app.py', side='new', line=13) in browser.notes
    assert NoteAnchor(path='src/app.py', side='old', line=10, baseline='base-1') in browser.notes
    assert any(
        a.path == 'src/app.py' and a.side == 'hunk' and a.line == 10 and a.baseline == 'base-1' and a.outdated
        for a in browser.notes
    )

    # Second reload: line 13 holds unrelated code and baseline changed -> old (line 10) and new (line 13) also
    # become outdated without colliding with the already-outdated hunk (line 10), and long outdated text wraps cleanly.
    browser.reload()
    outdated_notes = [note for note in browser.ordered_notes() if note.anchor.outdated]
    assert len(outdated_notes) == 3
    rendered = plain_frame(browser.frame(width=100, height=26))
    assert 'Outdated note: Cache compute()' in rendered
    assert 'across wraps' in rendered
    assert 'Outdated note: Why remove 1?' in rendered
    assert 'Outdated note: Hunk summary note' in rendered
    exported = format_notes_for_prompt(browser.ordered_notes())
    assert exported.count('`src/app.py` (outdated):') == 3
    assert '`src/app.py:13`' not in exported

    # Opening editor from an outdated note row omits the stale line number.
    browser.handle_key(Key.HOME)
    browser.handle_key(Key.DOWN)  # file note
    browser.handle_key(Key.DOWN)  # first outdated note
    req = browser.handle_key('ctrl-e')
    assert isinstance(req, OpenInEditor) and req.line is None

    # Adding a second note at `(src/app.py, side='new', line=13)` and reloading again marks it outdated too
    # without overwriting the earlier outdated note from the exact same path, side, and line.
    browser.handle_key('/')
    for ch in 'unrelated = 42':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)
    browser.handle_key('ctrl-n')
    for ch in 'Second note on line 13':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)
    browser.reload()
    closed = browser.handle_key('q')
    assert isinstance(closed, CloseReview)
    assert len(closed.notes) == 5
    exported_texts = [note.text for note in closed.notes]
    assert 'Cache compute() so repeated calls stay fast across wraps' in exported_texts
    assert 'Second note on line 13' in exported_texts

    # Reverting the file back to base content (removed from every snapshot) drops its notes with a status notice
    # so closing does not export stale notes for files with no selectable row.
    assert browser.reload() == 5
    assert browser.notes == {}
    assert browser.notice == 'Dropped 5 notes for files no longer in the diff.'
    reverted_close = browser.handle_key('q')
    assert isinstance(reverted_close, CloseReview) and reverted_close.notes == ()

    # Refreshing via Ctrl+G when a single-note file reverts appends the singular dropped-note notice.
    single_browser = DiffBrowser(
        bundle=initial,
        refresh=lambda: empty_bundle,
        mark_reviewed=lambda: empty_bundle,
        output=StringIO(),
        editor_cmd=lambda: ['nvim'],
    )
    single_browser.handle_key('ctrl-n')
    for ch in 'Revert me':
        single_browser.handle_key(ch)
    single_browser.handle_key(Key.ENTER)
    single_browser.handle_key('ctrl-g')
    assert single_browser.notes == {}
    assert single_browser.notice == 'Refreshed. Dropped 1 note for files no longer in the diff.'

    # A file still changed but omitted past `MAX_FILES` keeps its notes.
    capped = replace(empty_bundle, all=replace(empty_bundle.all, omitted=1, paths=frozenset({'src/app.py'})))
    kept = DiffBrowser(bundle=initial, refresh=lambda: capped, mark_reviewed=lambda: capped, output=StringIO())
    kept.handle_key('ctrl-n')
    kept.handle_key('k')
    kept.handle_key(Key.ENTER)
    assert kept.reload() == 0 and len(kept.notes) == 1


def test_note_input_clips_long_prefix_so_cursor_and_text_stay_visible(tmp_path: Path) -> None:
    """Editing a note on a very long file path clips the prompt prefix so typed text and cursor remain visible."""
    long_path = 'very/deeply/nested/directory/structure/with/a/very_long_module_name.py'
    lines, _ = parse_unified_diff(f'--- a/{long_path}\n+++ b/{long_path}\n@@ -1 +1 @@\n-old = 1\n+new = 2\n')
    file = ReviewedFile(path=long_path, status='M', added=1, removed=1, lines=lines, uncommitted=True)
    bundle = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(scope='all', files=(file,), base='main'),
        uncommitted=DiffSnapshot(scope='uncommitted', files=(file,), base='HEAD'),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
    )
    browser, _ = make_browser(tmp_path, bundle=bundle)
    browser.handle_key(Key.DOWN)
    browser.handle_key(Key.DOWN)
    browser.handle_key(Key.DOWN)
    browser.handle_key('ctrl-n')
    for ch in 'fixme':
        browser.handle_key(ch)
    frame = browser.frame(width=40, height=14)
    assert 'fixme▌' in plain_frame(frame)


def test_navigation_views_and_review_checkpoint_hotkey(tmp_path: Path) -> None:
    checkpointed, _ = make_browser(tmp_path, with_checkpoint=True)
    assert checkpointed.scope == 'since_review'
    cp_frame = plain_frame(checkpointed.frame(width=110, height=24))
    assert '[Since review (1)]' in cp_frame and 'src/weather/forecast.py' in cp_frame

    browser, events = make_browser(tmp_path)
    assert browser.scope == 'all' and browser.focus == 'diff'
    assert browser.selected_path == 'src/weather/forecast.py'

    # Move through diff pane (Down/Up/PgDn/PgUp/Ctrl+D/Ctrl+U/Home/End/[/]).
    browser.handle_key(']')
    assert browser.selected_path == 'src/weather/cache.py'
    browser.handle_key('[')
    assert browser.selected_path == 'src/weather/forecast.py'
    browser.handle_key(Key.END)
    assert browser.selected_path == 'src/weather/long.py'
    browser.handle_key(Key.HOME)
    assert browser.selected_path == 'src/weather/forecast.py'
    browser.handle_key('ctrl-d')
    browser.handle_key('ctrl-u')
    browser.handle_key(Key.PAGE_DOWN)
    browser.handle_key(Key.PAGE_UP)
    browser.handle_key('j')
    browser.handle_key('k')

    # Switch to file list with Tab / Left, move selection, return with Enter / Right.
    browser.handle_key(Key.TAB)
    assert browser.focus == 'files'
    assert 'Enter open diff' in plain_frame([browser.footer(width=140)])
    browser.handle_key(Key.DOWN)
    assert browser.selected_path == 'src/weather/cache.py'
    browser.handle_key(Key.ENTER)
    assert browser.focus == 'diff' and browser.selected_path == 'src/weather/cache.py'
    browser.handle_key(Key.LEFT)
    assert browser.focus == 'files'
    browser.handle_key(Key.END)
    assert browser.selected_path == 'src/weather/long.py'
    browser.handle_key(Key.HOME)
    assert browser.selected_path == 'src/weather/forecast.py'
    browser.handle_key(Key.RIGHT)
    assert browser.focus == 'diff'

    # Cycle views with Ctrl+V: all -> uncommitted -> since_review -> all.
    browser.handle_key('ctrl-v')
    assert browser.scope == 'uncommitted'
    browser.handle_key('ctrl-v')
    assert browser.scope == 'since_review'
    assert 'No review checkpoint yet' in plain_frame(browser.frame(width=110, height=24))
    browser.handle_key('v')
    assert browser.scope == 'all'

    # Bare `a` does not silently overwrite the checkpoint; Ctrl+A marks reviewed and updates Since review to (0).
    browser.handle_key('a')
    assert events == []
    # The view cuts a diff short, so Ctrl+A asks again, and any other key in between cancels it.
    browser.handle_key('ctrl-a')
    assert events == [] and 'Press Ctrl+A again' in browser.notice
    browser.handle_key('a')
    browser.handle_key('ctrl-a')
    assert events == []
    browser.handle_key('ctrl-a')
    assert events == ['mark_reviewed']
    assert browser.notice == 'Marked reviewed.'
    text = plain_frame(browser.frame(width=110, height=24))
    assert 'Since review (0)' in text

    # Render uncommitted view frame so its `vs HEAD` header detail is shown.
    browser.handle_key('ctrl-v')
    assert browser.scope == 'uncommitted'
    assert 'vs HEAD' in plain_frame(browser.frame(width=110, height=24))

    # Viewing empty Since review shows clean empty state.
    browser.handle_key('ctrl-v')
    assert browser.scope == 'since_review'
    assert 'No changes since last review' in plain_frame(browser.frame(width=110, height=24))

    # Refresh with Ctrl+G.
    browser.handle_key('ctrl-g')
    assert events == ['mark_reviewed', 'refresh']
    assert browser.notice == 'Refreshed.'


def test_note_input_edits_like_the_prompt_without_its_history(tmp_path: Path) -> None:
    """The note input takes the prompt's editing keys, while Up, Down and Ctrl+R never recall or search history."""
    browser, _ = make_browser(tmp_path)
    browser.handle_key('/')
    for ch in 'old query':
        browser.handle_key(ch)
    browser.handle_key(Key.ESCAPE)
    browser.handle_key('ctrl-n')
    for ch in 'split helper':
        browser.handle_key(ch)
    browser.handle_key('alt-b')
    for key in (Key.UP, Key.DOWN, 'ctrl-r'):
        browser.handle_key(key)
    assert (browser.input.text, browser.input.cursor, browser.input.search) == ('split helper', 6, None)
    browser.handle_key('ctrl-k')
    assert browser.input.text == 'split '
    for _ in range(4):
        browser.handle_key('ctrl-z')
    assert browser.input.text == '', 'undo stops at the empty note, never reaching the search query'


def test_line_anchored_and_file_notes_crud_and_close_output(tmp_path: Path) -> None:
    browser, _ = make_browser(tmp_path)
    # Row 0 is file header for forecast.py -> Ctrl+N opens a file-level note.
    browser.handle_key('ctrl-n')
    assert browser.mode == 'note'
    for ch in 'Split helper':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)
    assert browser.mode == 'browse'
    assert 'File note: Split helper' in plain_frame(browser.frame(width=110, height=26))

    # Move down to the added line `+    if city not in SAMPLE:` (line 11).
    # Rows: 0 file, 1 file note, 2 hunk, 3 context, 4 remove, 5 add (line 11).
    for _ in range(5):
        browser.handle_key(Key.DOWN)
    browser.handle_key('ctrl-n')
    for ch in 'Raise KeyError instead':
        browser.handle_key(ch)
    # Exercise inline editing keys: Left, Backspace, Delete, Home, End, Ctrl+W, Ctrl+U.
    browser.handle_key(Key.LEFT)
    browser.handle_key(Key.RIGHT)
    browser.handle_key('ctrl-w')
    for ch in 'with city':
        browser.handle_key(ch)
    browser.handle_key(Key.HOME)
    browser.handle_key(Key.END)
    browser.handle_key(Key.BACKSPACE)
    browser.handle_key('y')
    browser.handle_key(Key.LEFT)
    browser.handle_key(Key.DELETE)
    browser.handle_key('y')
    browser.handle_key(Key.ENTER)
    assert browser.notice == 'Saved note on src/weather/forecast.py:11.'
    text = plain_frame(browser.frame(width=110, height=28))
    assert 'Note: Raise KeyError with city' in text
    assert '2 notes' in text

    # Move onto the inline note row, press Enter to edit it, then Escape to cancel unchanged.
    browser.handle_key(Key.DOWN)
    browser.handle_key(Key.ENTER)
    assert browser.mode == 'note' and browser.input.text == 'Raise KeyError with city'
    browser.handle_key('ctrl-u')
    browser.handle_key(Key.ESCAPE)
    assert browser.mode == 'browse'
    assert len(browser.notes) == 2

    # Edit via Ctrl+N and clear to empty to delete the file note.
    browser.handle_key(Key.HOME)
    browser.handle_key('ctrl-n')
    browser.handle_key('ctrl-u')
    browser.handle_key(Key.ENTER)
    assert browser.notice == 'Removed note on src/weather/forecast.py.'
    assert len(browser.notes) == 1

    # Add a second note from the files pane; bare Backspace in browse mode does not drop it,
    # while opening it with Enter and saving empty removes it cleanly.
    browser.handle_key(Key.TAB)
    browser.handle_key(Key.DOWN)
    browser.handle_key('ctrl-n')
    for ch in 'Temp note':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)
    assert len(browser.notes) == 2
    browser.handle_key(Key.ENTER)
    browser.handle_key(Key.DOWN)
    browser.handle_key(Key.BACKSPACE)
    assert len(browser.notes) == 2
    browser.handle_key(Key.ENTER)
    browser.handle_key('ctrl-u')
    browser.handle_key(Key.ENTER)
    assert len(browser.notes) == 1

    # Closing with Esc returns the surviving ReviewNote with path:line and diff context.
    result = browser.handle_key(Key.ESCAPE)
    assert isinstance(result, CloseReview)
    assert len(result.notes) == 1
    [note] = result.notes
    assert note.anchor == NoteAnchor(path='src/weather/forecast.py', side='new', line=11)
    assert note.text == 'Raise KeyError with city'
    assert '+    if city not in SAMPLE:' in note.context


def test_search_filter_in_files_and_diff_panes(tmp_path: Path) -> None:
    browser, _ = make_browser(tmp_path)
    # Diff search with / and Ctrl+S / Ctrl+R.
    browser.handle_key('/')
    assert browser.mode == 'search' and browser.search_target == 'diff'
    for ch in 'SAMPLE':
        browser.handle_key(ch)
    assert 'Search diff: SAMPLE' in plain_frame(browser.frame(width=110, height=26))
    browser.handle_key(Key.ENTER)
    assert browser.mode == 'browse'
    browser.handle_key('ctrl-s')
    assert browser.notice.startswith('Match ')
    browser.handle_key('ctrl-r')
    assert browser.notice.startswith('Match ')

    # Escape clears active search first before closing.
    assert browser.handle_key(Key.ESCAPE) is None
    assert browser.diff_query == '' and browser.notice == 'Cleared search.'
    # Ctrl+S with no search explains how to search.
    browser.handle_key('ctrl-s')
    assert 'No active diff search' in browser.notice

    # Search with no matches.
    browser.handle_key('ctrl-f')
    for ch in 'zzzz_missing':
        browser.handle_key(ch)
    assert 'No matches' in browser.notice
    browser.handle_key(Key.ENTER)
    browser.handle_key('ctrl-s')
    assert 'No matches' in browser.notice
    browser.handle_key(Key.ESCAPE)

    # File filter in files pane.
    browser.handle_key(Key.TAB)
    browser.handle_key('/')
    for ch in 'cache':
        browser.handle_key(ch)
    assert [f.path for f in browser.visible_files] == ['src/weather/cache.py']
    browser.handle_key(Key.DOWN)
    browser.handle_key(Key.ENTER)
    assert [f.path for f in browser.visible_files] == ['src/weather/cache.py']
    # Filter to nothing shows empty message.
    browser.handle_key('/')
    for ch in 'nope':
        browser.handle_key(ch)
    assert 'No files match' in plain_frame(browser.frame(width=110, height=26))
    browser.handle_key(Key.ESCAPE)
    assert len(browser.visible_files) == 4

    # Diff search matches query words that straddle a wrapped multi-line inline note.
    browser.handle_key(Key.TAB)
    browser.handle_key('ctrl-n')
    for ch in 'alpha_wrap_token and some filler words then beta_wrap_token':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)
    browser.frame(width=44, height=20)
    browser.handle_key('/')
    for ch in 'alpha_wrap_token beta_wrap_token':
        browser.handle_key(ch)
    assert browser.notice == ''
    browser.handle_key(Key.ENTER)
    browser.handle_key('ctrl-s')
    assert browser.notice.startswith('Match ')


@pytest.mark.skipif(os.name == 'nt', reason='POSIX symlink fixture')
def test_editor_refuses_paths_outside_the_checkout(tmp_path: Path) -> None:
    root = tmp_path / 'repo'
    (root / 'src').mkdir(parents=True)
    outside = tmp_path / 'outside.py'
    outside.write_text('secret = 1\n')
    (root / 'src' / 'inside.py').write_text('x = 1\n')
    (root / 'src' / 'link.py').symlink_to(outside)
    assert checkout_file(root, 'src/inside.py') == root / 'src' / 'inside.py'
    assert checkout_file(root, 'src/missing.py') == root / 'src' / 'missing.py'
    for path in (
        'src/link.py',
        '../outside.py',
        '/etc/passwd',
        '//server/share/x.py',
        'C:x.py',
        '\\\\server\\share\\x.py',
    ):
        assert checkout_file(root, path) is None, path

    (tmp_path / 'src' / 'weather').mkdir(parents=True)
    checkout = tmp_path / 'checkout'
    (checkout / 'src' / 'weather').mkdir(parents=True)
    (checkout / 'src' / 'weather' / 'cache.py').symlink_to(outside)
    linked, _ = make_browser(checkout, editor_cmd=['nvim'])
    linked.handle_key(']')
    assert linked.handle_key('ctrl-e') is None
    assert 'outside the checkout' in linked.notice

    # A directory (such as a submodule) or a `.code-workspace` file could open as an editor workspace.
    (checkout / 'src' / 'weather' / 'cache.py').unlink()
    (checkout / 'src' / 'weather' / 'cache.py').mkdir()
    workspace, _ = make_browser(checkout, editor_cmd=['code'])
    workspace.handle_key(']')
    assert workspace.handle_key('ctrl-e') is None
    assert 'would open as a workspace' in workspace.notice


def test_pasted_text_never_opens_the_editor(tmp_path: Path) -> None:
    """A multiline paste typed key by key leaves search on its newline; its letters must not start the editor."""
    (tmp_path / 'src' / 'weather').mkdir(parents=True)
    (tmp_path / 'src' / 'weather' / 'forecast.py').write_text('x = 1\n')
    browser, _ = make_browser(tmp_path, editor_cmd=['vim'])
    browser.handle_key('/')
    for key in 'x\ne:!touch pwned\nvenqr':
        assert not isinstance(browser.handle_key(Key.ENTER if key == '\n' else key), OpenInEditor)


def test_open_in_editor_loop_and_error_handling(tmp_path: Path) -> None:
    target = tmp_path / 'src' / 'weather' / 'forecast.py'
    target.parent.mkdir(parents=True)
    target.write_text('x = 1\n')

    # Without an editor configured, Ctrl+E shows a notice and stays in browse mode.
    no_ed, _ = make_browser(tmp_path, editor_cmd=None)
    assert no_ed.handle_key('ctrl-e') is None
    assert 'Set $VISUAL or $EDITOR' in no_ed.notice

    # Deleted / missing file shows a notice.
    missing_ed, _ = make_browser(tmp_path, editor_cmd=['nvim'])
    missing_ed.handle_key(']')  # cache.py does not exist on disk
    assert missing_ed.handle_key('ctrl-e') is None
    assert 'does not exist on disk' in missing_ed.notice

    # With an editor configured and an existing file, run_once() yields OpenInEditor and launch_editor() runs it + reloads.
    ran: list[list[str]] = []
    browser, events = make_browser(
        tmp_path,
        keys=[Key.DOWN, Key.DOWN, Key.DOWN, Key.DOWN, 'ctrl-e', 'q'],
        editor_cmd=['nvim'],
        ran_editors=ran,
    )
    action = browser.run_once()
    assert isinstance(action, OpenInEditor)
    browser.launch_editor(action)
    closed = browser.run_once()
    assert isinstance(closed, CloseReview) and closed.notes == ()
    assert ran == [['nvim', '+11', str(target)]]
    assert events == ['refresh']

    # OSError launching editor stays inside the browser with a notice.
    failing, _ = make_browser(
        tmp_path,
        keys=['ctrl-e', 'ctrl-c'],
        editor_cmd=['missing-editor'],
        editor_error=OSError('No such file'),
    )
    fail_action = failing.run_once()
    assert isinstance(fail_action, OpenInEditor)
    failing.launch_editor(fail_action)
    assert isinstance(failing.run_once(), CloseReview)
    assert 'Could not start editor' in failing.notice

    # Editor that parses `file:line` refuses paths containing `:` with a clear notice.
    failing.launch_editor(OpenInEditor(command=('hx',), path=tmp_path / 'a:2.py', line=7))
    assert "would read the ':'" in failing.notice

    # Refresh / mark_reviewed errors stay inside the notice bar.
    errored, _ = make_browser(tmp_path, refresh_error='git failed', mark_error='cannot write ref')
    errored.handle_key('ctrl-g')
    assert errored.notice == 'git failed'
    errored.handle_key('ctrl-a')
    errored.handle_key('ctrl-a')
    assert errored.notice == 'cannot write ref'
    assert isinstance(errored.handle_key('q'), CloseReview)


def test_empty_views_meta_lines_search_keys_file_scrolling_and_loop_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise empty views, file-list scrolling, meta lines, search shortcuts, note-row editor jump, and loop error recovery."""
    # Empty bundle covers all empty states and no-op navigation / note / editor guards.
    empty_bundle = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(scope='all'),
        uncommitted=DiffSnapshot(scope='uncommitted', base='HEAD'),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=True),
    )
    empty, _ = make_browser(tmp_path, bundle=empty_bundle, editor_cmd=['nvim'])
    assert 'No changes to review.' in plain_frame(empty.frame(width=90, height=16))
    empty.handle_key('ctrl-v')
    assert 'Working tree is clean.' in plain_frame(empty.frame(width=90, height=16))
    empty.handle_key('ctrl-v')
    assert 'No changes since last review.' in plain_frame(empty.frame(width=90, height=16))
    for key in (Key.DOWN, Key.UP, Key.HOME, Key.END, '[', ']', Key.ENTER, 'ctrl-n', Key.BACKSPACE, 'ctrl-e'):
        assert empty.handle_key(key) is None
    assert empty.notice == 'No file selected.'
    empty.handle_key(Key.TAB)
    for key in (Key.DOWN, Key.HOME, 'ctrl-n', Key.ENTER):
        assert empty.handle_key(key) is None
    assert empty.notice == ''

    # Meta line (`\ No newline`) + many files to exercise file-list scrolling up and down + note editing edge cases.
    meta_diff, _ = parse_unified_diff(
        '--- a/f0.py\n+++ b/f0.py\n@@ -1 +1 @@\n-old\n+new\n\\ No newline at end of file\n'
    )
    many_files = tuple(
        ReviewedFile(
            path=f'dir/sub/very_long_file_name_{i}.py',
            status='M',
            added=1,
            removed=1,
            lines=meta_diff,
            uncommitted=(i % 2 == 0),
        )
        for i in range(8)
    )
    many_bundle = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(scope='all', files=many_files, base='main'),
        uncommitted=DiffSnapshot(scope='uncommitted', files=many_files, base='HEAD'),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
    )
    target = tmp_path / many_files[0].path
    target.parent.mkdir(parents=True)
    target.write_text('new')
    browser, _ = make_browser(tmp_path, bundle=many_bundle, editor_cmd=['nvim'])
    # Small width (<24) omits counts, hitting the no-right-column path on a clean committed file.
    browser.frame(width=20, height=12)
    # Small height forces file-list scroll down and back up.
    assert 'No newline at end of file' in plain_frame(browser.frame(width=90, height=10))
    browser.handle_key(Key.TAB)
    for _ in range(7):
        browser.handle_key(Key.DOWN)
    browser.frame(width=90, height=10)
    assert browser.file_scroll > 0
    for _ in range(7):
        browser.handle_key(Key.UP)
    browser.frame(width=90, height=10)
    assert browser.file_scroll == 0

    # Ctrl+E from files pane opens file without line number; Ctrl+E from note row opens at anchored line;
    # Ctrl+E from file header opens without line number.
    req_files = browser.handle_key('ctrl-e')
    assert isinstance(req_files, OpenInEditor) and req_files.line is None
    browser.handle_key(Key.ENTER)
    req_header = browser.handle_key('ctrl-e')
    assert isinstance(req_header, OpenInEditor) and req_header.line is None
    browser.handle_key(Key.DOWN)  # hunk
    browser.handle_key(Key.DOWN)  # remove
    browser.handle_key(Key.DOWN)  # add (line 1)
    browser.handle_key('ctrl-n')
    browser.handle_key(Key.ENTER)  # saving empty note on an unannotated line clears notice cleanly
    assert browser.notice == ''
    # Edge editing keys when cursor is at start / end of buffer (no-ops return False).
    browser.handle_key('ctrl-n')
    for noop in (Key.BACKSPACE, Key.DELETE, 'ctrl-u', 'ctrl-w', Key.TAB):
        browser.handle_key(noop)
    for ch in 'check   note  ':
        browser.handle_key(ch)
    browser.handle_key('ctrl-w')  # deletes trailing spaces + "note"
    browser.handle_key('x')
    browser.handle_key(Key.ENTER)
    # Note on a line followed by `\ No newline at end of file` renders once, never duplicated on the meta row.
    assert plain_frame(browser.frame(width=90, height=18)).count('Note: check   x') == 1
    browser.handle_key(Key.DOWN)  # onto inline note row
    req_note = browser.handle_key('ctrl-e')
    assert isinstance(req_note, OpenInEditor) and req_note.line == 1
    # A note row still shown after its note went starts a new, empty note.
    notes = dict(browser.notes)
    browser.notes.clear()
    browser.handle_key('ctrl-n')
    assert (browser.mode, browser.editing_context, browser.editing_line, browser.input.text) == ('note', (), '', '')
    browser.handle_key(Key.ESCAPE)
    browser.notes.update(notes)

    # Search shortcuts while inside diff search bar: Left (cursor move), Ctrl+S, Ctrl+R, Up, Down, clear, Esc.
    browser.handle_key('/')
    for ch in 'check':
        browser.handle_key(ch)
    browser.handle_key(Key.LEFT)
    browser.handle_key(Key.RIGHT)
    browser.handle_key('ctrl-s')
    browser.handle_key('ctrl-r')
    browser.handle_key(Key.DOWN)
    browser.handle_key(Key.UP)
    browser.handle_key('ctrl-u')  # clear query live
    assert browser.diff_query == ''
    browser.handle_key('a')
    browser.handle_key(Key.ESCAPE)
    assert browser.mode == 'browse' and browser.diff_query == ''

    # Default editor command resolution reads `$VISUAL`/`$EDITOR` and handles unclosed quotes.
    monkeypatch.delenv('VISUAL', raising=False)
    monkeypatch.delenv('EDITOR', raising=False)
    default_browser = DiffBrowser(
        bundle=many_bundle,
        refresh=lambda: many_bundle,
        mark_reviewed=lambda: many_bundle,
        output=StringIO(),
    )
    assert isinstance(default_browser.run_once(), CloseReview)
    assert default_browser.handle_key('ctrl-e') is None
    assert 'Set $VISUAL or $EDITOR' in default_browser.notice
    monkeypatch.setenv('EDITOR', 'nvim')
    req_default = default_browser.handle_key('ctrl-e')
    assert isinstance(req_default, OpenInEditor) and req_default.command == ('nvim',)
    monkeypatch.setenv('EDITOR', '"unclosed')
    assert default_browser.handle_key('ctrl-e') is None
    assert 'Set $VISUAL or $EDITOR' in default_browser.notice

    # Test `loop()` idle key poll (`''`), resize detection, and exception containment.
    sizes = iter([(100, 20), (100, 20), (90, 20), (90, 20)])
    polls = iter(['', 'boom', 'q'])

    def flaky_key() -> str:
        val = next(polls)
        if val == 'boom':
            raise RuntimeError('transient glitch')
        return val

    loop_browser = DiffBrowser(
        bundle=sample_bundle(tmp_path),
        refresh=lambda: sample_bundle(tmp_path),
        mark_reviewed=lambda: sample_bundle(tmp_path),
        output=StringIO(),
        key_source=flaky_key,
        size=lambda: next(sizes, (90, 20)),
    )
    action = loop_browser.loop()
    assert isinstance(action, CloseReview)
    assert loop_browser.notice == 'transient glitch'


async def test_open_diff_browser_and_session_runtime_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/diffs` inserts formatted notes into `LivePrompt`'s draft, preserves existing text, persists checkpoints, and cleans them up on delete."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    git(repo, 'init', '-q', '-b', 'main')
    (repo / 'app.py').write_text('def greet():\n    return "hi"\n')
    git(repo, 'add', '.')
    git(repo, 'commit', '-q', '-m', 'init')
    (repo / 'app.py').write_text('def greet():\n    return "hello"\n')

    # Under `without_terminal`, `/diffs` fails with a helpful message pointing to the web Changes panel.
    with without_terminal('/diffs'):
        with pytest.raises(ValueError, match='Changes panel'):
            await open_diff_browser(repo, conversation_id='c1', persistent=lambda: True, memory_checkpoints={})

    # Non-git directory raises ValueError before opening a browser.
    plain_dir = tmp_path / 'plain'
    plain_dir.mkdir()
    with pytest.raises(ValueError, match='not in a Git repository'):
        await open_diff_browser(plain_dir, conversation_id='c1', persistent=lambda: True, memory_checkpoints={})

    async def failing_load(*args: object, **kwargs: object) -> ReviewBundle:
        raise ReviewError('bad \x1b[2J name')

    with monkeypatch.context() as patch:
        patch.setattr('pydantic_ai_pax.ui.menus.diff_browser.load_review_bundle', failing_load)
        with pytest.raises(ValueError, match=r'bad \\x1b\[2J name'):
            await open_diff_browser(repo, conversation_id='c1', persistent=lambda: True, memory_checkpoints={})

    # Unsaved session (`persistent=lambda: False`) records checkpoint in `memory_checkpoints` and refreshes cleanly.
    mem_checkpoints: dict[str, str] = {}

    def script_unsaved(browser: DiffBrowser) -> tuple[ReviewNote, ...]:
        browser.handle_key('ctrl-a')
        browser.handle_key('ctrl-g')
        result = browser.handle_key(Key.ESCAPE)
        assert isinstance(result, CloseReview)
        return result.notes

    assert (
        await open_diff_browser(
            repo,
            conversation_id='mem-conv',
            persistent=lambda: False,
            memory_checkpoints=mem_checkpoints,
            run=script_unsaved,
        )
        == ()
    )
    assert 'mem-conv' in mem_checkpoints

    # Saved while Ctrl+A's checkpoint write awaits: the checkpoint goes to the ref, which later loads read.
    saved_during = iter([False, False, True])
    assert (
        await open_diff_browser(
            repo,
            conversation_id='race-conv',
            persistent=lambda: next(saved_during, True),
            memory_checkpoints=mem_checkpoints,
            run=script_unsaved,
        )
        == ()
    )
    assert 'race-conv' not in mem_checkpoints
    assert git(repo, 'rev-parse', '--verify', checkpoint_ref('race-conv')).strip()

    # Real `open_diff_browser` scripted to mark reviewed and add a line note.
    def script_review(browser: DiffBrowser) -> tuple[ReviewNote, ...]:
        # Row 0: file header, 1: hunk, 2: context, 3: remove, 4: add (`return "hello"`).
        for _ in range(4):
            browser.handle_key(Key.DOWN)
        browser.handle_key('ctrl-n')
        for ch in 'Use a greeting constant.':
            browser.handle_key(ch)
        browser.handle_key(Key.ENTER)
        browser.handle_key('ctrl-a')
        result = browser.handle_key(Key.ESCAPE)
        assert isinstance(result, CloseReview)
        return result.notes

    notes = await open_diff_browser(
        repo,
        conversation_id='saved-conv',
        persistent=lambda: True,
        memory_checkpoints={},
        run=script_review,
    )
    assert len(notes) == 1
    assert notes[0].anchor == NoteAnchor(path='app.py', side='new', line=2)
    assert git(repo, 'rev-parse', '--verify', checkpoint_ref('saved-conv')).strip()

    # If a file changes while `/diffs` is open, Ctrl+A checkpoints the displayed snapshot so the
    # concurrent edit immediately appears in `Since review` instead of being swallowed.
    def script_concurrent_edit(browser: DiffBrowser) -> tuple[ReviewNote, ...]:
        displayed_oid = browser.bundle.snapshot_oid
        (repo / 'mid_review.py').write_text('created_mid_review = True\n')
        browser.handle_key('ctrl-a')
        assert browser.notice == 'Marked reviewed (1 new change since load).'
        assert git(repo, 'rev-parse', '--verify', checkpoint_ref('concurrent-conv')).strip() == displayed_oid
        assert [f.path for f in browser.bundle.since_review.files] == ['mid_review.py']
        # Pressing Ctrl+A again from `Since review`, which now shows `mid_review.py`, marks it reviewed too.
        browser.scope = 'since_review'
        browser.handle_key('ctrl-a')
        assert browser.notice == 'Marked reviewed.'
        assert browser.bundle.since_review.files == ()
        result = browser.handle_key(Key.ESCAPE)
        assert isinstance(result, CloseReview)
        return result.notes

    assert (
        await open_diff_browser(
            repo,
            conversation_id='concurrent-conv',
            persistent=lambda: True,
            memory_checkpoints={},
            run=script_concurrent_edit,
        )
        == ()
    )
    assert git(repo, 'rev-parse', '--verify', checkpoint_ref('concurrent-conv')).strip()
    (repo / 'mid_review.py').unlink()

    # Wire through the built-in `diffs` plugin with a real `LivePrompt` editor and verify draft insertion.
    store = SettingsStore(tmp_path / 'settings.db')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(PluginSettings(id='diffs', factory='pydantic_ai_pax.builtin_plugins.diffs'),),
        project=ProjectSettings(),
        workspace=repo,
        headless=True,
    )
    try:
        await shell.loader.load_all()

        async def diffs(args: list[str]) -> str:
            return await shell.commands.execute_async(' '.join(['/diffs', *args]))

        assert shell.commands.runs_during_turn('/diffs')
        assert shell.commands.runs_during_turn('/diffs uncommitted')
        assert [c.text for c in shell.commands.get_completions(Document('/diffs '), CompleteEvent())] == [
            'all',
            'uncommitted',
            'since-review',
        ]
        assert [c.text for c in shell.commands.get_completions(Document('/diffs all '), CompleteEvent())] == []
        with pytest.raises(ValueError, match='Usage: /diffs'):
            await diffs(['invalid'])
        sandboxed = ModelResponse(parts=[TextPart('hi')], workspace_ref=WorkspaceRef(provider='e2b', id='sb-1'))
        with monkeypatch.context() as patch:
            patch.setattr(type(shell.session), 'messages', property(lambda _: [sandboxed]))
            with pytest.raises(ValueError, match='works in a sandbox'):
                await diffs([])

        monkeypatch.setattr(
            'pydantic_ai_pax.builtin_plugins.diffs.open_diff_browser',
            partial(open_diff_browser, run=script_review),
        )
        # Headless (no editor): returns the formatted notes directly.
        headless_out = await diffs(['uncommitted'])
        assert '`app.py:2`:' in headless_out and 'Use a greeting constant.' in headless_out

        async def escaping_notes(*args: object, **kwargs: object) -> tuple[ReviewNote, ...]:
            return (ReviewNote(anchor=NoteAnchor(path='e\x1b[2J.py', side='file'), text='x'),)

        with monkeypatch.context() as patch:
            patch.setattr('pydantic_ai_pax.builtin_plugins.diffs.open_diff_browser', escaping_notes)
            assert '\x1b' not in await diffs([])

        async def marker_notes(*args: object, **kwargs: object) -> tuple[ReviewNote, ...]:
            return (ReviewNote(anchor=NoteAnchor(path='[image:0123abcd].py', side='file'), text='x'),)

        with monkeypatch.context() as patch:
            patch.setattr('pydantic_ai_pax.builtin_plugins.diffs.open_diff_browser', marker_notes)
            assert '(image:0123abcd).py' in await diffs([])

        # With LivePrompt: inserts into empty draft and appends to non-empty draft.
        async with editor() as (live, _, _):
            shell.editor = live
            status_msg = await diffs([])
            assert status_msg == 'Added 1 review note to the prompt draft.'
            assert '`app.py:2`:' in live.buffer.text
            assert 'Use a greeting constant.' in live.buffer.text

            live.restore_draft('Please address these:')
            await diffs([])
            assert live.buffer.text.startswith('Please address these:\n\n`app.py:2`:')
            live.append_to_draft('')  # no-op for empty string
            # A `!` shell or `/` command draft never gets notes appended: they print instead.
            live.restore_draft('!ls')
            assert '`app.py:2`:' in await diffs([])
            assert live.buffer.text == '!ls'
            shell.editor = None

        # Before the first prompt saves a conversation, Ctrl+A stays in memory and writes no Git ref,
        # so `/clear` or exiting before prompting never leaks `refs/pax/reviews/...` entries.
        unsaved_id = shell.session.summary.id
        assert shell.session.summary.revision == 0
        await diffs([])
        assert git(repo, 'for-each-ref', checkpoint_ref(unsaved_id)) == ''

        seen_checkpoints: list[str | None] = []

        def inspect_checkpoint(browser: DiffBrowser) -> tuple[ReviewNote, ...]:
            seen_checkpoints.append(browser.bundle.checkpoint_oid)
            return ()

        monkeypatch.setattr(
            'pydantic_ai_pax.builtin_plugins.diffs.open_diff_browser',
            partial(open_diff_browser, run=inspect_checkpoint),
        )
        await diffs([])
        assert seen_checkpoints[-1] is not None
        # `/clear` drops the unsaved in-memory checkpoint without ever creating a ref.
        await shell.commands.execute_async('/clear')
        await diffs([])
        assert seen_checkpoints[-1] is None
        assert git(repo, 'for-each-ref', checkpoint_ref(unsaved_id)) == ''

        # Marking reviewed before the first prompt promotes the checkpoint to a Git ref once the conversation saves.
        saved_id = shell.session.summary.id
        monkeypatch.setattr(
            'pydantic_ai_pax.builtin_plugins.diffs.open_diff_browser',
            partial(open_diff_browser, run=script_review),
        )
        await diffs([])
        assert git(repo, 'for-each-ref', checkpoint_ref(saved_id)) == ''
        monkeypatch.setattr(
            'pydantic_ai_pax.builtin_plugins.diffs.open_diff_browser',
            partial(open_diff_browser, run=inspect_checkpoint),
        )
        await diffs([])
        pending_oid = seen_checkpoints[-1]
        assert pending_oid is not None
        await shell.session.prompt('save me')
        assert git(repo, 'rev-parse', '--verify', checkpoint_ref(saved_id)).strip() == pending_oid

        # Deleting the saved session removes its persisted checkpoint ref.
        await shell.session.clear()
        await shell.sessions.delete(saved_id)
        bundle_after = await load_review_bundle(repo, conversation_id=saved_id, persistent=True)
        assert not bundle_after.since_review.has_checkpoint

        # Reclaiming an unused explicit session ID via clear() or fork() also drops any stale checkpoint ref.
        await save_checkpoint(repo, conversation_id='reused-id', persistent=True, tree_oid=bundle_after.snapshot_oid)
        await shell.session.clear(conversation_id='reused-id')
        reused = await load_review_bundle(repo, conversation_id='reused-id', persistent=True)
        assert not reused.since_review.has_checkpoint

        # Saving a conversation while `/diffs` is already open causes Ctrl+A inside that browser to persist the ref.
        loop = asyncio.get_running_loop()
        mid_id = shell.session.summary.id

        def save_then_mark_reviewed(browser: DiffBrowser) -> tuple[ReviewNote, ...]:
            asyncio.run_coroutine_threadsafe(shell.session.prompt('save while diffs open'), loop).result()
            browser.handle_key('ctrl-a')
            return ()

        monkeypatch.setattr(
            'pydantic_ai_pax.builtin_plugins.diffs.open_diff_browser',
            partial(open_diff_browser, run=save_then_mark_reviewed),
        )
        await diffs([])
        mid_ref = git(repo, 'rev-parse', '--verify', checkpoint_ref(mid_id)).strip()
        assert mid_ref
        reopened = await load_review_bundle(repo, conversation_id=mid_id, persistent=True)
        assert reopened.since_review.has_checkpoint and reopened.checkpoint_oid == mid_ref

        # Forking with an explicit unused ID also drops any leftover checkpoint ref for that ID.
        await save_checkpoint(repo, conversation_id='fork-reused-id', persistent=True, tree_oid=mid_ref)
        await shell.session.fork(conversation_id='fork-reused-id')
        forked = await load_review_bundle(repo, conversation_id='fork-reused-id', persistent=True)
        assert not forked.since_review.has_checkpoint

        # Closing with no notes returns empty string.
        def close_empty(browser: DiffBrowser) -> tuple[ReviewNote, ...]:
            return ()

        monkeypatch.setattr(
            'pydantic_ai_pax.builtin_plugins.diffs.open_diff_browser',
            partial(open_diff_browser, run=close_empty),
        )
        assert await diffs([]) == ''
    finally:
        await shell.close('exit')


def test_long_diff_lines_wrap_in_diff_pane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Long diff lines wrap lazily at draw time, keep the cursor visible, preserve position on resize, and preserve whitespace."""
    tail_old = 'OLD_TAIL_MARKER'
    tail_new = 'NEW_TAIL_MARKER'
    pad = 'x' * 90
    spaced = 'x' + ' ' * 89
    long_diff, _ = parse_unified_diff(
        f'--- a/wide.py\n+++ b/wide.py\n@@ -1 +1 @@\n-{pad}{tail_old}\n+{spaced}{tail_new}\n'
    )
    wide_file = ReviewedFile(path='wide.py', status='M', added=1, removed=1, lines=long_diff)
    bundle = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(scope='all', files=(wide_file,), base='main'),
        uncommitted=DiffSnapshot(scope='uncommitted', files=(wide_file,), base='HEAD'),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
    )
    browser, _ = make_browser(tmp_path, bundle=bundle)

    frame = browser.frame(width=80, height=24)
    text = plain_frame(frame)
    assert tail_old in text
    assert tail_new in text
    rows = text.splitlines()
    start = next(i for i, row in enumerate(rows) if '+ x' in row)
    end = next(i for i, row in enumerate(rows) if tail_new in row)
    column = rows[start].index('+ x')
    assert ''.join(row[column:] for row in rows[start : end + 1]) == '+ ' + spaced + tail_new
    assert all(visible_length(line) <= 79 for line in frame)

    # Move onto the removed long line (row 2), attach a note so resize rebuilds rows, and verify cursor stays pinned.
    browser.handle_key(Key.DOWN)
    browser.handle_key(Key.DOWN)
    assert browser.diff_cursor == 2
    browser.handle_key('ctrl-n')
    for ch in 'check wrap':
        browser.handle_key(ch)
    browser.handle_key(Key.ENTER)
    wider = browser.frame(width=200, height=24)
    assert browser.diff_cursor == 2
    old_rows = [line for line in plain_frame(wider).splitlines() if tail_old in line]
    assert len(old_rows) == 1 and '❯' in old_rows[0]
    assert tail_new in plain_frame(wider)

    # When wrapped lines above the cursor exceed viewport height, draw-time scrolling advances `diff_scroll` so the cursor stays visible.
    tall_lines = '\n'.join(f'+{"y" * 120}_{i}' for i in range(25))
    tall_diff, _ = parse_unified_diff(f'--- /dev/null\n+++ b/tall.py\n@@ -0,0 +1,25 @@\n{tall_lines}\n')
    tall_file = ReviewedFile(path='tall.py', status='A', added=25, removed=0, lines=tall_diff)
    tall_bundle = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(scope='all', files=(tall_file,), base='main'),
        uncommitted=DiffSnapshot(scope='uncommitted', files=(tall_file,), base='HEAD'),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
    )
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.diff_browser._MAX_CACHE_ENTRIES', 2)
    tall_browser, _ = make_browser(tmp_path, bundle=tall_bundle)
    # Advance to row 5 (4th added line) in a short 10-row terminal: wrapped rows above push `diff_scroll` forward.
    for _ in range(5):
        tall_browser.handle_key(Key.DOWN)
    short_frame = tall_browser.frame(width=60, height=10)
    assert tall_browser.diff_scroll > 0
    assert '❯' in plain_frame(short_frame)


def test_bracketed_paste_inserts_in_inputs_and_drops_in_browse(tmp_path: Path) -> None:
    """Bracketed paste inserts literal text in note/search modes (no newline submit) and drops in browse mode."""
    browser, events = make_browser(tmp_path)
    initial_scope_val = browser.scope
    # Browse mode drops Paste completely: none of q/v/n/r fire.
    assert browser.handle_key(Paste(text='qvnr\nq')) is None
    assert browser.mode == 'browse'
    assert browser.scope == initial_scope_val
    assert events == []

    # Note mode inserts multiline paste as literal text and stays in note mode.
    browser.handle_key('ctrl-n')
    assert browser.mode == 'note'
    assert browser.handle_key(Paste(text='line one\nline two\nq')) is None
    assert browser.mode == 'note'
    assert browser.input.text == 'line one line two q'
    browser.handle_key(Key.ENTER)
    assert browser.mode == 'browse'
    assert browser.ordered_notes()[0].text == 'line one line two q'

    # Search mode inserts multiline paste as literal text and stays in search mode.
    browser.handle_key('/')
    assert browser.mode == 'search'
    assert browser.handle_key(Paste(text='SAMPLE\nq')) is None
    assert browser.mode == 'search'
    assert browser.input.text == 'SAMPLE q'
    # Empty/control-only paste is a no-op; TranscriptKey unwraps pageup/pagedown and drops mouse reports.
    assert browser.handle_key(Paste(text='\x00')) is None
    assert browser.input.text == 'SAMPLE q'
    browser.handle_key(Key.ESCAPE)
    assert browser.handle_key(TranscriptKey(key='mouse', data='')) is None
    assert browser.handle_key(TranscriptKey(key='pagedown')) is None
    assert browser.handle_key(TranscriptKey(key='pageup')) is None


def test_escaped_characters_render_distinctly_from_literal_text(tmp_path: Path) -> None:
    """Substituted escapes (`\\xa0`, `\\u{200b}`) render with distinct ANSI styling from literal escape text."""
    ambiguous_diff, _ = parse_unified_diff(
        '--- a/check.py\n+++ b/check.py\n@@ -1,4 +1,4 @@\n'
        '-a = "\\xa0"\n+a = "\xa0"\n'
        '-b = "\\u{200b}"\n+b = "\u200b"\n'
        '-c = "cr"\n+c = "cr"\r\n'
        '-d = "cr\u240d"\n+d = "cr\u240d!"\n'
    )
    ambiguous_file = ReviewedFile(path='check.py', status='M', added=4, removed=4, lines=ambiguous_diff)
    bundle = ReviewBundle(
        repo_root=tmp_path,
        all=DiffSnapshot(scope='all', files=(ambiguous_file,), base='main'),
        uncommitted=DiffSnapshot(scope='uncommitted', files=(ambiguous_file,), base='HEAD'),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
    )
    browser, _ = make_browser(tmp_path, bundle=bundle)
    frame = browser.frame(width=110, height=20)
    # Find the rendered ANSI rows for literal vs real NBSP, ZWSP, and trailing CR marker.
    nbsp_rows = [line for line in frame if '\\xa0' in Text.from_ansi(line).plain]
    zwsp_rows = [line for line in frame if '\\u{200b}' in Text.from_ansi(line).plain]
    cr_marker_rows = [line for line in frame if 'c = "cr"\u240d' in Text.from_ansi(line).plain]
    cr_literal_rows = [line for line in frame if 'd = "cr\u240d"' in Text.from_ansi(line).plain]
    assert len(nbsp_rows) == 2
    assert len(zwsp_rows) == 2
    assert len(cr_marker_rows) == 1
    assert len(cr_literal_rows) == 1

    def reversed_text(row: str) -> str:
        return ''.join(re.findall(r'\x1b\[7m(.*?)\x1b\[27m', row))

    assert [reversed_text(row) for row in nbsp_rows] == ['', r'\xa0']
    assert [reversed_text(row) for row in zwsp_rows] == ['', r'\u{200b}']
    assert reversed_text(cr_marker_rows[0]) == '\u240d'
    assert reversed_text(cr_literal_rows[0]) == ''


@pytest.mark.parametrize('layout', ['checkout', 'removed-worktree-of-bare'])
async def test_cross_repo_session_delete_removes_checkpoint_ref(tmp_path: Path, layout: str) -> None:
    """Deleting a saved session from another repo removes `refs/pax/reviews/<id>` in the deleted session's repo."""
    repo_a = tmp_path / 'repo_a'
    repo_b = tmp_path / 'repo_b'
    for repo in (repo_a, repo_b):
        repo.mkdir()
        git(repo, 'init', '-q', '-b', 'main')
        (repo / 'a.py').write_text('x = 1\n')
        git(repo, 'add', '.')
        git(repo, 'commit', '-q', '-m', 'init')

    # Where `refs/pax/reviews/` lives, which outlasts a removed worktree.
    refs_b = repo_b
    if layout == 'removed-worktree-of-bare':
        refs_b = tmp_path / 'bare.git'
        git(repo_b, 'clone', '-q', '--bare', str(repo_b), str(refs_b))
        repo_b = tmp_path / 'linked'
        git(tmp_path / 'repo_b', '--git-dir', str(refs_b), 'worktree', 'add', '-q', '-b', 'task', str(repo_b))

    store = SettingsStore(tmp_path / 'settings.db')
    # Session saved in repo_b with a review checkpoint ref in repo_b.
    shell_b = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(PluginSettings(id='diffs', factory='pydantic_ai_pax.builtin_plugins.diffs'),),
        project=ProjectSettings(),
        workspace=repo_b,
        headless=True,
    )
    try:
        await shell_b.loader.load_all()
        await shell_b.session.prompt('in repo b')
        saved_b_id = shell_b.session.summary.id
        bundle_b = await load_review_bundle(repo_b, conversation_id=saved_b_id, persistent=True)
        await save_checkpoint(repo_b, conversation_id=saved_b_id, persistent=True, tree_oid=bundle_b.snapshot_oid)
        assert git(repo_b, 'for-each-ref', checkpoint_ref(saved_b_id)).strip()
    finally:
        await shell_b.close('exit')
    if refs_b != repo_b:
        shutil.rmtree(repo_b)

    # Now open a shell in repo_a and delete repo_b's saved session.
    shell_a = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(PluginSettings(id='diffs', factory='pydantic_ai_pax.builtin_plugins.diffs'),),
        project=ProjectSettings(),
        workspace=repo_a,
        headless=True,
    )
    try:
        await shell_a.loader.load_all()
        await shell_a.sessions.delete(saved_b_id)
        assert git(refs_b, 'for-each-ref', checkpoint_ref(saved_b_id)).strip() == ''
    finally:
        await shell_a.close('exit')


async def test_open_diff_browser_detaches_question_input_around_editor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interactive `open_diff_browser` detaches `question_input` while launching an external editor, then reattaches."""
    repo = tmp_path / 'ed_repo'
    repo.mkdir()
    git(repo, 'init', '-q', '-b', 'main')
    (repo / 'app.py').write_text('x = 1\n')
    git(repo, 'add', '.')
    git(repo, 'commit', '-q', '-m', 'init')
    (repo / 'app.py').write_text('x = 2\n')

    events: list[str] = []
    loop_thread = threading.current_thread()
    init_threads: list[threading.Thread] = []
    real_init = DiffBrowser.__init__

    def track_init(self: DiffBrowser, *args: object, **kwargs: object) -> None:
        init_threads.append(threading.current_thread())
        real_init(self, *args, **kwargs)

    @contextmanager
    def fake_question_input() -> Generator[object]:
        events.append('attach')
        try:
            yield lambda: 'q'
        finally:
            events.append('detach')

    actions = iter([OpenInEditor(command=('vi',), path=repo / 'app.py', line=1), CloseReview(notes=())])

    def fake_run_once(self: DiffBrowser) -> CloseReview | OpenInEditor:
        return next(actions)

    def fake_launch(self: DiffBrowser, request: OpenInEditor) -> None:
        events.append(f'edit:{request.path.name}')

    monkeypatch.setattr('pydantic_ai_pax.ui.menus.diff_browser.question_input', fake_question_input)
    monkeypatch.setattr(DiffBrowser, '__init__', track_init)
    monkeypatch.setattr(DiffBrowser, 'run_once', fake_run_once)
    monkeypatch.setattr(DiffBrowser, 'launch_editor', fake_launch)

    notes = await open_diff_browser(repo, conversation_id='ed-1', persistent=lambda: True, memory_checkpoints={})
    assert notes == ()
    assert events == ['attach', 'detach', 'edit:app.py', 'attach', 'detach']
    assert len(init_threads) == 1 and init_threads[0] is not loop_thread


async def test_open_diff_browser_decodes_bracketed_paste_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Production `open_diff_browser` enables bracketed paste and decodes raw ESC[200~…ESC[201~ via `question_input`."""
    repo = tmp_path / 'paste_repo'
    repo.mkdir()
    git(repo, 'init', '-q', '-b', 'main')
    (repo / 'app.py').write_text('x = 1\n')
    git(repo, 'add', '.')
    git(repo, 'commit', '-q', '-m', 'init')
    (repo / 'app.py').write_text('x = 2\n')

    out = StringIO()

    def fake_terminal_session(_output: object = None) -> nullcontext[None]:
        return nullcontext()

    monkeypatch.setattr('pydantic_ai_pax.ui.menus.diff_browser.terminal_session', fake_terminal_session)
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.diff_browser.terminal_size', lambda: (100, 24))
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.diff_browser.sys.stdout', out)
    with create_pipe_input() as pipe:
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.question_input.create_input', lambda: pipe)
        # Browse-mode paste (`qvnr`) is dropped; Ctrl+N + multiline paste + Enter + q saves one note.
        pipe.send_text('\x1b[200~qvnr\x1b[201~\x0e\x1b[200~first\nsecond\x1b[201~\rq')
        notes = await open_diff_browser(
            repo, conversation_id='paste-1', persistent=lambda: False, memory_checkpoints={}
        )

    assert len(notes) == 1
    assert notes[0].text == 'first second'
    painted = out.getvalue()
    assert '\x1b[?2004h' in painted and '\x1b[?2004l' in painted


def test_an_editor_closed_by_stopping_skips_the_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.diff_browser.worker_stopping', lambda: True)
    (tmp_path / 'notes.py').write_text('x = 1\n')
    ran: list[list[str]] = []
    browser, events = make_browser(tmp_path, editor_cmd=['nvim'], ran_editors=ran)
    browser.launch_editor(OpenInEditor(command=('nvim',), path=tmp_path / 'notes.py', line=1))
    assert ran == [['nvim', '+1', str(tmp_path / 'notes.py')]]
    assert events == []


def test_an_editor_that_would_misread_the_file_name_is_not_run(tmp_path: Path) -> None:
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'a:1.py').write_text('')
    colon = ReviewedFile(path='src/a:1.py', status='A', note='Empty file.', uncommitted=True)
    files = DiffSnapshot(scope='all', files=(colon,), base='main')
    bundle = ReviewBundle(
        repo_root=tmp_path,
        all=files,
        uncommitted=replace(files, scope='uncommitted'),
        since_review=DiffSnapshot(scope='since_review', has_checkpoint=False),
    )
    ran: list[list[str]] = []
    browser, _ = make_browser(tmp_path, bundle=bundle, keys=['ctrl-e', 'q'], editor_cmd=['hx'], ran_editors=ran)
    action = browser.run_once()
    assert isinstance(action, OpenInEditor)
    browser.launch_editor(action)
    assert ran == []
    assert "hx would read the ':' in a:1.py as a line number." == browser.notice


def test_note_input_windows_wide_characters_by_cells(tmp_path: Path) -> None:
    browser, _ = make_browser(tmp_path)
    browser.handle_key('ctrl-n')
    for ch in '\u754c' * 30:
        browser.handle_key(ch)
    frame = browser.frame(width=40, height=14)
    status = next(line for line in frame if '\u258c' in line)
    assert visible_length(status) <= 40
    assert Text.from_ansi(status).plain.rstrip().endswith('\u754c\u258c')


def test_a_four_row_frame_keeps_the_footer(tmp_path: Path) -> None:
    """Not a VCR test: frame layout is local rendering with no model request."""
    browser, _ = make_browser(tmp_path)
    assert browser.frame(width=80, height=4)[-1] == truncate(browser.footer(width=79), 79)


def test_the_footer_fits_its_width_in_cells(tmp_path: Path) -> None:
    """Not a VCR test: footer hint layout is local rendering with no model request."""
    browser, _ = make_browser(tmp_path)
    assert 'Esc close' in browser.footer(width=20)
    assert all(visible_length(browser.footer(width=width)) <= width for width in range(1, 120))
