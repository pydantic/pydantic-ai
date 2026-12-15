"""Project/session browser inspired by Code Puppy, using Termflow's terminal and layout primitives.

MenuBuilder's single selectable pane cannot express independently navigable projects
and two-line session cards. This widget keeps the same pure frame/scripted-key seam.
"""

from __future__ import annotations

import sys
import textwrap
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, TextIO

from termflow.ansi.utils import visible_length
from termflow.tui.keys import Key
from termflow.tui.layout import collapsed, split_frame, truncate
from termflow.tui.terminal import terminal_session, terminal_size

from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_pax.runtime.imported_sessions import (
    IMPORT_SOURCES,
    ImportSource,
    imported_from,
    source_label,
    source_of,
)
from pydantic_ai_pax.runtime.project_identity import MISSING, ProjectIdentity, placements, project_identity
from pydantic_ai_pax.ui.control_hints import fit_hints
from pydantic_ai_pax.ui.menus.menu_worker import menu_key
from pydantic_ai_pax.ui.rendering import theme


def plain(text: str, *, multiline: bool = False) -> str:
    """Saved and model-generated text is untrusted terminal content."""
    if not multiline:
        text = ' '.join(text.splitlines())
    return ''.join(c for c in text if c.isprintable() or c == '\n')


def date_label(moment: datetime, *, now: datetime | None = None) -> str:
    """Local calendar buckets that widen with age, so a long history reads as a few headings."""
    day = moment.astimezone().date()
    today = (now or datetime.now(UTC)).astimezone().date()
    if day >= today:
        return 'TODAY'
    if day == today - timedelta(days=1):
        return 'YESTERDAY'
    if day > today - timedelta(days=7):
        return 'LAST 7 DAYS'
    if day > today - timedelta(days=30):
        return 'LAST 30 DAYS'
    return f'{day:%B %Y}'.upper()


OLDER = '\0older'
"""The sidebar row gathering a project's worktrees that are removed or idle."""

ACTIVE = timedelta(days=14)
"""How recently a worktree has a session to be listed on its own, rather than among the older ones."""

SourceFilter = ImportSource | Literal['pax'] | None

_PROJECT_HINTS = ('Enter/Right open project', 'Up/Down move', '/ search', 'f source', 'h archived')
_SESSION_HINTS = (
    'Left/Esc projects',
    'Enter resume',
    'Up/Down move',
    'Right preview',
    '/ search',
    's sort',
    'f source',
    'r rename',
    'd delete',
    'a archive',
    'h archived',
    'm more',
)


def colored(text: str, *, role: str = theme.INFO, bold: bool = False) -> str:
    """Use the shared brand palette, including the 16-color fallback."""
    return f'{theme.sgr(role, bold=bold)}{plain(text)}\x1b[0m'


def _heading(text: str, *, focused: bool) -> str:
    """Use the terminal's own foreground, bold while the pane has focus."""
    return f'\x1b[1m{plain(text)}\x1b[0m' if focused else plain(text)


class SessionBrowser:
    """Pure browsing state plus a thin, injectable terminal loop.

    Callbacks run on the menu thread; the async runner bridges storage operations
    to the application loop. Background updates retain selection by stable ID.
    """

    def __init__(
        self,
        *,
        entries: Sequence[ConversationSummary],
        workspace: str,
        active_id: str,
        refresh: Callable[[str, int, bool], list[ConversationSummary]],
        preview: Callable[[str], str],
        delete: Callable[[ConversationSummary], None],
        rename: Callable[[ConversationSummary, str], None],
        archive: Callable[[ConversationSummary, bool], None],
        importing: Callable[[ConversationSummary], bool] = lambda entry: False,
        changed_since_import: Callable[[ConversationSummary], bool] = lambda entry: False,
        sources: Sequence[ImportSource] = IMPORT_SOURCES,
        output: TextIO | None = None,
        key_source: Callable[[], str] = menu_key,
        size: Callable[[], tuple[int, int]] = terminal_size,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        """Bind an initial catalog and explicit IO operations; `f` lists `sources`' imports on their own too."""
        self.entries = list(entries)
        self.workspace = workspace
        self.active_id = active_id
        self.refresh = refresh
        self.preview = preview
        self.delete = delete
        self.rename = rename
        self.archive = archive
        """Archives (`True`) or unarchives (`False`) a saved session."""
        self.importing = importing
        """Whether an entry is a Claude Code or Codex session that resuming copies into the store."""
        self.changed_since_import = changed_since_import
        """Whether an imported copy's Claude Code or Codex original has changed since it was imported."""
        self.output = output or sys.stdout
        self.key_source = key_source
        self.size = size
        self.now = now
        self.source: SourceFilter = None
        """The one source whose sessions are listed, or `None` for all."""
        self.filters: tuple[SourceFilter, ...] = (None, 'pax', *sources)
        """What `f` cycles through: every session, Pax's own, then each agent's imports."""
        self.older: dict[str, frozenset[str]] = {}
        """Each project's checkout roots that the sidebar gathers into one row, as removed or idle."""
        self.found: dict[str, ProjectIdentity] = {}
        """What Git says of each workspace, read once per opening."""
        self.identities: dict[str, ProjectIdentity] = {}
        self._resolve_projects()
        current = self.identity(workspace).key
        self.project = current if current in self.projects else next(iter(self.projects), '')
        self.checkout = ''
        self.mode = 'projects'
        self.query = ''
        self.buffer = ''
        self.sort = 0
        self.limit = 200
        self.archived = False
        """Whether archived sessions are listed too; `refresh` is told."""
        self.selected_id: str | None = None
        self.notice = ''
        self.preview_text = ''
        self.preview_offset = 0
        self.confirm: ConversationSummary | None = None

    def identity(self, workspace: str) -> ProjectIdentity:
        """Return metadata cached for this browser opening, never reading Git during painting."""
        return self.identities[workspace]

    def _resolve_projects(self) -> None:
        workspaces = dict.fromkeys([self.workspace, *(e.workspace for e in self.entries)])
        if unknown := [workspace for workspace in workspaces if workspace not in self.found]:
            # Each takes a few Git processes; run them side by side so opening waits for the slowest, not the sum.
            with ThreadPoolExecutor() as pool:
                self.found.update(zip(unknown, pool.map(project_identity, unknown)))
        self.identities = placements(self.entries, identities=self.found)
        self._fold()

    @property
    def visible(self) -> list[ConversationSummary]:
        """The sessions the source filter lets through.

        Pax lists its own sessions and the ones imported into it, since an import makes a Pax session; an agent's
        filter lists its sessions, imported or not.
        """
        if self.source is None:
            return self.entries
        if self.source == 'pax':
            return [entry for entry in self.entries if source_of(entry) is None or not self.importing(entry)]
        return [entry for entry in self.entries if source_of(entry) == self.source]

    def select_source(self, source: SourceFilter) -> None:
        """List only `source`'s sessions, or all with `None`, moving off a project that has none of them."""
        self.source = source
        self._fold()
        self._keep_row()

    def source_name(self) -> str:
        """What the source filter lists, for the header and notices."""
        if self.source is None:
            return 'all'
        return 'Pax' if self.source == 'pax' else source_label(self.source)

    def _fold(self) -> None:
        """Gather each project's removed and idle worktrees, when it also has active ones to list on their own."""
        latest: dict[tuple[str, str], datetime] = {}
        removed: set[tuple[str, str]] = set()
        for entry in self.visible:
            place = self.place(entry.workspace)
            latest[place] = max(latest.get(place, entry.updated_at), entry.updated_at)
            if self.identity(entry.workspace).missing:
                removed.add(place)
        cutoff = self.now() - ACTIVE
        older: dict[str, set[str]] = {}
        active: set[str] = set()
        for (project, root), moment in latest.items():
            # The repository's own checkout always keeps its row: only worktrees are gathered.
            main = Path(project).name == '.git' and Path(project).parent == Path(root)
            if not main and ((project, root) in removed or moment < cutoff):
                older.setdefault(project, set()).add(root)
            else:
                active.add(project)
        self.older = {project: frozenset(roots) for project, roots in older.items() if project in active}

    def place(self, workspace: str) -> tuple[str, str]:
        """The sidebar project and checkout root a workspace belongs to; unclaimed deleted folders share one project."""
        identity = self.identity(workspace)
        return identity.key, identity.root

    def checkout_label(self, project: str, root: str) -> str:
        """A checkout's branch or a deleted folder's name, or its path when that is ambiguous."""
        if root == OLDER:
            count = len(self.older.get(project, ()))
            return f'{count} older worktree{"s" if count != 1 else ""}'
        labels: dict[str, str] = {}
        for entry in self.entries:
            identity = self.identity(entry.workspace)
            if self.place(entry.workspace)[0] == project:
                removed = identity.missing and project != MISSING
                labels[identity.root] = f'{identity.checkout} (removed)' if removed else identity.checkout
        label = labels[root]
        return label if list(labels.values()).count(label) == 1 else root

    def project_label(self, project: str) -> str:
        """Disambiguate independent repositories with the same name without merging them."""
        if project == MISSING:
            return 'missing folders'
        identities = [self.identity(e.workspace) for e in self.entries]
        names = {i.key: i.name for i in identities}
        name = names[project]
        return name if list(names.values()).count(name) == 1 else project

    @property
    def projects(self) -> list[str]:
        """Projects in most-recent activity order, without basename identity collisions; missing last."""
        projects = dict.fromkeys(self.place(entry.workspace)[0] for entry in self.visible)
        return sorted(projects, key=lambda project: project == MISSING)

    @property
    def rows(self) -> list[tuple[str, str]]:
        """Sidebar rows: each project, then its checkout roots when it has more than one, older ones gathered last."""
        places = [self.place(entry.workspace) for entry in self.visible]
        rows: list[tuple[str, str]] = []
        for project in self.projects:
            checkouts = list(dict.fromkeys(root for key, root in places if key == project))
            rows.append((project, ''))
            if len(checkouts) > 1:
                older = self.older.get(project, frozenset())
                rows.extend((project, checkout) for checkout in checkouts if checkout not in older)
                if older:
                    rows.append((project, OLDER))
        return rows

    def _in_row(self, entry: ConversationSummary, project: str, checkout: str) -> bool:
        key, root = self.place(entry.workspace)
        if checkout == OLDER:
            return key == project and root in self.older.get(project, ())
        return key == project and checkout in ('', root)

    @property
    def sessions(self) -> list[ConversationSummary]:
        """Search results are global; otherwise show the selected project or checkout."""
        entries = [e for e in self.visible if self.query or self._in_row(e, self.project, self.checkout)]
        if self.sort == 1:
            entries.sort(key=lambda e: e.message_count, reverse=True)
        elif self.sort == 2:
            entries.sort(key=lambda e: e.total_tokens, reverse=True)
        return entries

    @property
    def selected(self) -> ConversationSummary | None:
        """Stable selection survives naming edits and resorting."""
        entries = self.sessions
        return next((e for e in entries if e.id == self.selected_id), entries[0] if entries else None)

    def reload(self) -> None:
        """Refresh cached summaries, including names generated while the browser is idle."""
        selected = self.selected
        self.entries = self.refresh(self.query, self.limit, self.archived)
        self._resolve_projects()
        if selected is not None:
            self.selected_id = selected.id
        self._keep_row()

    def _keep_row(self) -> None:
        """Stay on the selected sidebar row while it is still listed, else on its project, else the first."""
        if self.project not in self.projects:
            self.project = next(iter(self.projects), '')
        if (self.project, self.checkout) not in self.rows:
            self.checkout = ''

    def frame(self, *, width: int, height: int) -> list[str]:
        """Produce a bounded responsive frame without reading storage or a terminal."""
        width, height = max(1, width - 1), max(3, height)
        budget = max(1, height - 5)
        shown = ', archived included' if self.archived else ''
        header = plain(
            f'Pax > Resume session    {len(self.visible)} sessions / {len(self.projects)} projects{shown}'
            f' | Source: {self.source_name()}'
        )
        if self.mode == 'preview':
            preview = self.preview_text[:24_000]
            if len(self.preview_text) > len(preview):
                preview += '\n[Preview truncated to 24,000 characters.]'
            body = [
                line
                for paragraph in plain(preview, multiline=True).splitlines()
                for line in (textwrap.wrap(paragraph, width=width) or [''])
            ] or ['No messages.']
            self.preview_offset = min(self.preview_offset, max(0, len(body) - budget))
            body = body[self.preview_offset : self.preview_offset + budget]
        else:
            left = self._projects_frame(budget=budget)
            pane_width = width if collapsed(width) else width - min(30, max(12, width // 3)) - 3
            right = self._sessions_frame(budget=budget, width=pane_width)
            body = split_frame(
                left,
                right,
                width=width,
                list_width=min(30, max(12, width // 3)),
                focus='left' if self.mode == 'projects' else 'right',
            )[:budget]
        spacer = [''] if height > 3 else []
        rows = [*[header, *spacer, *body, self.notice][: height - 1], self.footer(width=width)]
        return [truncate(line, width) for line in rows]

    def _projects_frame(self, *, budget: int) -> list[str]:
        rows = self.rows
        chosen = (self.project, self.checkout)
        cursor = rows.index(chosen) if chosen in rows else 0
        start = max(0, cursor - budget + 2)
        lines = [_heading('SELECT PROJECT' if self.mode == 'projects' else 'PROJECTS', focused=self.mode == 'projects')]
        for index, _ in enumerate(rows[start : start + budget - 1], start):
            lines.append(self._project_row(rows, index, chosen=chosen))
        return lines

    def _project_row(self, rows: list[tuple[str, str]], index: int, *, chosen: tuple[str, str]) -> str:
        """A sidebar line: a project, or one of its checkouts as a branch under it."""
        project, checkout = rows[index]
        count = sum(self._in_row(e, project, checkout) for e in self.visible)
        marker = '> ' if (project, checkout) == chosen else '  '
        if checkout:
            last = index + 1 == len(rows) or not rows[index + 1][1]
            line = f'{marker}{"└─" if last else "├─"} {self.checkout_label(project, checkout)} ({count})'
        else:
            line = f'{marker}{self.project_label(project)} ({count})'
        if (project, checkout) == chosen:
            return colored(line, role=theme.ACCENT)
        return colored(line, role=theme.MUTED) if checkout else plain(line)

    def _sessions_frame(self, *, budget: int, width: int) -> list[str]:
        selected = self.selected
        entries = self.sessions
        cursor = entries.index(selected) if selected in entries else 0
        # Three lines per card leaves room for a date heading without splitting cards.
        capacity = max(1, (budget - 1) // 3)
        start = max(0, cursor - capacity + 1)
        location = f'Search all projects: {self.query}' if self.query else ''
        if not self.query and self.project:
            location = self.project_label(self.project)
            if self.checkout:
                location += f' / {self.checkout_label(self.project, self.checkout)}'
        lines = [
            _heading(
                f'{"SELECT SESSION" if self.mode == "sessions" else "SESSIONS"}: '
                f'{location} | '
                f'Sort: {("recent", "messages", "tokens")[self.sort]}',
                focused=self.mode == 'sessions',
            )
        ]
        last_day = ''
        now = self.now()
        for entry in entries[start : start + capacity]:
            day = date_label(entry.updated_at, now=now)
            if self.sort == 0 and day != last_day:
                lines.append(colored(day, role=theme.MUTED))
                last_day = day
            lines += self._session_card(entry, selected=selected, day=day, width=width)
        if not entries:
            lines.append('No saved sessions match. Esc goes back.')
        return lines

    def _session_card(
        self, entry: ConversationSummary, *, selected: ConversationSummary | None, day: str, width: int
    ) -> list[str]:
        """A session's two lines: its title and counts, then its subtitle, checkout, and tags."""
        marker = '> ' if entry == selected else '  '
        risk = ' !' if entry.outcome in ('running', 'failed', 'cancelled') else ''
        archived = ' (archived)' if entry.archived_at is not None else ''
        # A time within a day's heading; a date within a wider one.
        when = f'{entry.updated_at.astimezone():%H:%M}' if day in ('TODAY', 'YESTERDAY') else ''
        when = when or f'{entry.updated_at.astimezone():%b %d}'
        title = f'{marker}{when} {entry.title}{risk}{archived}'
        counts = f'{entry.message_count} msgs / {entry.total_tokens:,} tok'
        short = f'{entry.message_count} msgs'
        if len(counts) > width // 2:
            counts = short
        source = imported_from(entry)
        origin = source
        if self.importing(entry):
            counts = short = 'to import'
        elif source is not None:
            changed = ', changed since' if self.changed_since_import(entry) else ''
            origin = f'{source} · imported{changed}'
        # Drop what the import says, then the source label, before they squeeze the title below a third of the row.
        labelled = () if source is None else (f'{origin} · {counts}', f'{origin} · {short}', f'{source} · {short}')
        counts = next((text for text in labelled if len(text) <= width - width // 3), counts)
        title = truncate(plain(title), max(1, width - len(counts) - 1))
        if entry == selected and self.mode == 'sessions':
            title = f'{theme.sgr(theme.ACCENT)}{title}\x1b[0m'
        line = title + ' ' * max(1, width - visible_length(title) - len(counts)) + counts
        return [line, self._session_detail(entry, source=source, width=width)]

    def _session_detail(self, entry: ConversationSummary, *, source: str | None, width: int) -> str:
        # The source shows beside the counts, not as a topic.
        tags = list(entry.tags[1:] if source is not None else entry.tags)
        while tags and len(' '.join(f'#{t}' for t in tags)) > width // 2:
            tags.pop()
        chips = ' '.join(f'#{t}' for t in tags)
        project, root = self.place(entry.workspace)
        location = self.checkout_label(project, root)
        if self.query:
            location = f'{self.project_label(project)}: {location}' if location else entry.workspace
        subtitle = f'[{location}] {entry.subtitle}'.rstrip() if location else entry.subtitle
        detail = truncate(plain(f'  {subtitle}'), max(1, width - len(chips) - 1)).replace('\x1b[0m', '') + ' ' + chips
        return colored(detail, role=theme.MUTED)

    def footer(self, *, width: int = sys.maxsize) -> str:
        """Mode-specific hints fitted to `width`, keeping the close hint, and confirmation of destructive actions."""
        if self.confirm is not None:
            return plain(f'Delete saved session: {self.confirm.title}? y confirm - any other key cancel')
        if self.mode in ('search', 'rename'):
            return plain(f'{self.mode}: {self.buffer} - Enter apply - Esc cancel')
        if self.mode == 'preview':
            return 'Up/Down scroll - Esc back - Ctrl+C close'
        if self.mode == 'projects':
            return fit_hints(_PROJECT_HINTS, width=width, last='Esc/Ctrl+C close')
        return fit_hints(_SESSION_HINTS, width=width, last='Ctrl+C close')

    def handle_key(self, key: str) -> str | None:
        """Return a session ID on selection, an empty string on close, otherwise continue."""
        if key == 'ctrl-c':
            return ''
        if self.confirm is not None:
            return self._confirm_key(key)
        if self.mode in ('search', 'rename'):
            self._text_key(key)
            return None
        match key:
            case Key.ESCAPE | 'q':
                return self._escape_key()
            case Key.UP | Key.DOWN | 'ctrl-p' | 'ctrl-n':
                self._move(-1 if key in (Key.UP, 'ctrl-p') else 1)
            case _ if self.mode == 'preview':
                return None
            case '/':
                self.mode, self.buffer = 'search', self.query
            case 'm':
                self.limit += 200
                self.reload()
            case 'h':
                self.archived = not self.archived
                self.notice = 'Archived sessions are listed.' if self.archived else 'Archived sessions are hidden.'
                self.reload()
            case 'f':
                self.select_source(self.filters[(self.filters.index(self.source) + 1) % len(self.filters)])
                self.notice = f'Listing {self.source_name()} sessions.'
            case _ if self.mode == 'projects':
                if key in (Key.ENTER, Key.RIGHT, Key.TAB):
                    self.mode = 'sessions'
            case _:
                return self._session_key(key)
        return None

    def _escape_key(self) -> str | None:
        if self.mode == 'projects':
            return ''
        if self.mode == 'preview':
            self.mode = 'sessions'
            return None
        if self.query:
            self.query = ''
            self.reload()
        self.mode = 'projects'
        return None

    def _move(self, delta: int) -> None:
        if self.mode == 'preview':
            self.preview_offset = max(0, self.preview_offset + delta)
        elif self.mode == 'projects' and self.projects:
            rows = self.rows
            index = rows.index((self.project, self.checkout))
            self.project, self.checkout = rows[max(0, min(len(rows) - 1, index + delta))]
            self.selected_id = None
        elif self.selected is not None:
            entries = self.sessions
            index = entries.index(self.selected)
            self.selected_id = entries[max(0, min(len(entries) - 1, index + delta))].id

    def _session_key(self, key: str) -> str | None:
        entry = self.selected
        if key in (Key.LEFT, Key.TAB):
            self.mode = 'projects'
        elif key == 's':
            self.sort = (self.sort + 1) % 3
        elif entry is not None:
            if key == Key.ENTER:
                return entry.id
            elif key in (Key.RIGHT, 'e'):
                self.preview_text = self.preview(entry.id)
                self.preview_offset, self.mode = 0, 'preview'
            elif key in ('d', 'r', 'a') and self.importing(entry):
                self.notice = (
                    'Not imported yet. Enter imports and resumes it; then it can be renamed, archived, or deleted.'
                )
            elif key == 'a':
                self._archive_key(entry)
            elif key == 'd':
                if entry.id == self.active_id:
                    self.notice = 'Cannot delete the active session. Use /new first.'
                else:
                    self.confirm = entry
            elif key == 'r':
                self.mode, self.buffer = 'rename', entry.title
        return None

    def _archive_key(self, entry: ConversationSummary) -> None:
        if entry.archived_at is not None:
            self.archive(entry, False)
            self.notice = plain(f'Unarchived {entry.title}.')
        elif entry.id == self.active_id:
            self.notice = 'Cannot archive the active session. Use /new first.'
        else:
            self.archive(entry, True)
            self.notice = plain(f'Archived {entry.title}. h lists archived sessions.')
        self.reload()

    def _confirm_key(self, key: str) -> None:
        entry, self.confirm = self.confirm, None
        if key.lower() != 'y' or entry is None:
            return None
        self.delete(entry)
        self.reload()
        return None

    def _text_key(self, key: str) -> None:
        if key == Key.ESCAPE:
            self.mode = 'sessions'
        elif key == Key.ENTER:
            if self.mode == 'search':
                self.query = self.buffer.strip()
            elif self.selected is not None and self.buffer.strip():
                self.rename(self.selected, self.buffer.strip()[:100])
            self.mode = 'sessions'
            self.reload()
        elif key == Key.BACKSPACE:
            self.buffer = self.buffer[:-1]
        elif len(key) == 1 and key.isprintable() and len(self.buffer) < 200:
            self.buffer += key

    def run(self) -> str:
        """Own the alternate screen until exit, including when the async runner cancels."""
        with terminal_session(self.output):
            return self.loop()

    def loop(self) -> str:
        """Scriptable loop; poll metadata changes even when no keys arrive."""
        refreshed = time.monotonic()
        dirty = True
        previous_size: tuple[int, int] | None = None
        while True:
            size = self.size()
            if dirty or size != previous_size:
                frame = self.frame(width=size[0], height=size[1])
                self.output.write('\x1b[H' + '\r\n'.join(f'{line}\x1b[K' for line in frame) + '\x1b[J')
                self.output.flush()
                previous_size = size
                dirty = False
            try:
                key = self.key_source()
                if key:
                    dirty = True
                    result = self.handle_key(key)
                    if result is not None:
                        return result
                # Only while no key arrives: a held arrow key must never wait on storage.
                if not key and time.monotonic() - refreshed >= 0.5:
                    entries = self.entries
                    try:
                        self.reload()
                    finally:
                        refreshed = time.monotonic()
                    dirty = self.entries != entries
            except Exception as exc:  # noqa: BLE001 -- storage errors stay inside the alternate screen.
                self.notice = plain(str(exc))
                dirty = True
