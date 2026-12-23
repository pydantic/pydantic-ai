"""Exercise the shipped UI and its real HTTP/WebSocket boundary without provider requests."""

import asyncio
import contextlib
import json
import os
import re
import subprocess
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from anyio.from_thread import start_blocking_portal
from playwright.async_api import Browser, Dialog, Error as PlaywrightError, Page, Route, expect

from pydantic_ai import Agent, ModelRetry, models
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_pax.builtin_plugins.web.app import HEADER, ASGIApp, create_app
from pydantic_ai_pax.builtin_plugins.web.protocol import (
    CompactionDone,
    CompactionSkipped,
    Item,
    ItemAdded,
    OrchestratorMessage,
    OrchestratorState,
    TurnEnded,
)
from pydantic_ai_pax.builtin_plugins.web.server import WebServer
from pydantic_ai_pax.plugins import InstallProgress
from pydantic_ai_pax.plugins.menus import Option
from tests.pax.browser.conftest import Serve, open_session
from tests.pax.test_web import TOKEN
from tests.pax.test_web_sessions import Fleet

HOSTILE = """Markdown survived

<script>window.alert('script')</script>
<img src="/missing" onerror="window.alert('image')">
<svg onload="window.alert('svg')"><a href="javascript:alert('svg-link')">SVG link</a></svg>
<iframe srcdoc="<script>alert('frame')</script>"></iframe>
<style>body {display:none}</style><form><input autofocus onfocus="alert('form')"></form>

[JavaScript link](javascript:alert%281%29)
[Data link](data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==)
<a href="javascript:alert(1)" onclick="alert('click')">Raw link</a>
[Safe external](https://example.invalid/guide)
"""

LINES = """One per line
2
3

```
code a
code b
```
"""

MILLION_TOKEN_WINDOW = 1_000_000
"""Beta's model's context window, as `claude-code:` models have."""

LONG_LINES = 200
PREVIEW_LINES = 8
"""`PREVIEW_LINES` in `web-ui/src/components/ToolCard.tsx`: the lines each diff mounts until asked for more."""

WRITE: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart(content='Write notes.py')]),
    ModelResponse(
        parts=[ToolCallPart('write_file', {'path': 'notes.py', 'content': 'first line\nsecond line\n'}, 'write-1')]
    ),
    ModelRequest(parts=[ToolReturnPart('write_file', 'Wrote 23 chars (2 lines) to notes.py.', 'write-1')]),
    ModelResponse(
        parts=[
            ToolCallPart(
                'write_file',
                {'path': 'long.py', 'content': '\n'.join(f'line_{n} = {n}' for n in range(LONG_LINES))},
                'write-2',
            )
        ]
    ),
    ModelRequest(parts=[ToolReturnPart('write_file', 'Wrote long.py.', 'write-2')]),
]


WRITTEN = '\n'.join(f'line_{number} = {number}' for number in range(1, 31))


async def write_forbidden(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    if len(messages) == 1:
        arguments = json.dumps({'path': '/proc/forbidden.py', 'content': WRITTEN})
        yield {0: DeltaToolCall(name='write_file', json_args=arguments, tool_call_id='write-1')}
    else:
        yield 'Could not write it'


def forbidden_writer() -> Agent[None, str]:
    agent = Agent(FunctionModel(stream_function=write_forbidden))

    @agent.tool_plain
    def write_file(path: str, content: str) -> str:
        raise ModelRetry(f'Permission denied: {path}')

    return agent


RUNNING = "Exception: Task '899ff4ce' is still running"
RESUME_RUNNING = (
    "await delegate_task(agent_name='self', task='Report back on the long background task', "
    "resume='899ff4ce', background=False)"
)
FAILING_CELLS = {
    'Resume the task': RESUME_RUNNING,
    'Check, then resume the task': f"print('checking the task')\n{RESUME_RUNNING}",
    'Run broken code': 'x = (1,',
}
"""Each prompt to the `delta` session, and the `run_code` cell its model writes for it."""


async def failing_cells(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    """Code mode's `run_code` fails on a prompt's first request, as resuming a still-running task does."""
    prompts = [part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart)]
    prompt = str(prompts[-1])
    if isinstance(messages[-1].parts[-1], UserPromptPart):
        # A fresh session type-checks the cell, so broken code fails the same way whichever prompt came before.
        cell = json.dumps({'code': FAILING_CELLS[prompt], 'restart': True})
        yield {0: DeltaToolCall(name='run_code', json_args=cell, tool_call_id=f'cell{len(prompts)}')}
    else:
        yield f'Answered: {prompt}'


def failing_agent() -> Agent[None, str]:
    agent = Agent(FunctionModel(stream_function=failing_cells))

    @agent.tool_plain
    async def delegate_task(agent_name: str, task: str, resume: str, background: bool) -> str:
        raise Exception(f"Task '{resume}' is still running")

    return agent


@dataclass
class WebUI:
    url: str
    alpha: str
    beta: str
    lines: str
    gamma: str
    delta: str
    epsilon: str
    busy: str
    """A session another Pax runs: this test process's parent."""
    removed: str
    """Saved in a folder that is gone."""
    saved: str
    """Saved in Gamma's folder, so it opens while Gamma is the default session, and not live until a test opens it."""
    moved: str
    """Saved in Gamma's folder too, and never opened: its tests pretend the folder went."""
    fleet: Fleet


@pytest.fixture(scope='module')
def web_ui(tmp_path_factory: pytest.TempPathFactory, serve: Serve) -> Iterator[WebUI]:
    """Share one process, server, and its live sessions across browser cases."""
    root = tmp_path_factory.mktemp('browser-ui')
    with pytest.MonkeyPatch.context() as patch, start_blocking_portal() as portal:
        patch.setenv('HOME', str(root / 'home'))
        patch.setenv('XDG_CONFIG_HOME', str(root / 'config'))
        patch.setenv('XDG_STATE_HOME', str(root / 'state'))
        patch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)
        fleet = Fleet(
            root=root,
            portal=portal,
            agents={
                'alpha': Agent(TestModel(call_tools=[], custom_output_text=HOSTILE)),
                'beta': Agent(
                    TestModel(
                        call_tools=[],
                        custom_output_text='Beta answer',
                        profile=ModelProfile(context_window=MILLION_TOKEN_WINDOW),
                    )
                ),
                'lines': Agent(TestModel(call_tools=[], custom_output_text=LINES)),
                'gamma': Agent(TestModel(call_tools=[])),
                'delta': failing_agent(),
                'epsilon': forbidden_writer(),
            },
        )
        try:
            alpha = fleet.new('alpha')
            beta = fleet.new('beta')
            lines = fleet.new('lines')
            gamma = fleet.new('gamma')
            delta = fleet.new('delta')
            epsilon = fleet.new('epsilon')
            for name, conversation, title, messages in (
                ('alpha', alpha, 'Browser Alpha', []),
                ('beta', beta, 'Browser Beta', []),
                ('lines', lines, 'Browser Lines', []),
                ('gamma', gamma, 'Browser Gamma', WRITE),
                ('delta', delta, 'Browser Delta', []),
                ('epsilon', epsilon, 'Browser Epsilon', []),
            ):
                portal.call(fleet.runtimes[name].session.commit_messages, messages)
                response = fleet.post(f'/api/sessions/{conversation}/rename', {'title': title})
                assert response.status_code == 204, response.text
            busy = portal.call(
                lambda: fleet.launch.sessions.store.save(
                    summary=ConversationSummary(
                        workspace=str(fleet.folder('beta')),
                        title='Browser Busy',
                        outcome='running',
                        owner_pid=os.getppid(),
                    ),
                    messages=[],
                )
            )
            removed = portal.call(
                lambda: fleet.launch.sessions.store.save(
                    summary=ConversationSummary(workspace=str(root / 'gone'), title='Browser Removed'), messages=[]
                )
            )
            summary = ConversationSummary(workspace=str(fleet.folder('gamma')), title='Browser Saved')
            history: list[ModelMessage] = [
                ModelRequest(parts=[UserPromptPart(content='Saved prompt')]),
                ModelResponse(parts=[TextPart(content='Saved answer')]),
            ]
            saved = portal.call(lambda: fleet.launch.process.conversations.save(summary=summary, messages=history))
            moved_summary = ConversationSummary(workspace=str(fleet.folder('gamma')), title='Browser Moved')
            moved = portal.call(lambda: fleet.launch.process.conversations.save(summary=moved_summary, messages=[]))
            with serve(fleet) as url:
                yield WebUI(
                    url=url,
                    alpha=alpha,
                    beta=beta,
                    lines=lines,
                    gamma=gamma,
                    delta=delta,
                    epsilon=epsilon,
                    busy=busy.id,
                    removed=removed.id,
                    saved=saved.id,
                    moved=moved.id,
                    fleet=fleet,
                )
        finally:
            fleet.exit()


async def test_hostile_markdown_and_external_links(page: Page, web_ui: WebUI) -> None:
    dialogs: list[str] = []

    async def dismiss_dialog(dialog: Dialog) -> None:
        dialogs.append(dialog.message)
        await dialog.dismiss()

    page.on('dialog', dismiss_dialog)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Alpha', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Alpha')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_be_enabled()
    await composer.fill('Render the hostile example')
    async with page.expect_response(f'**/api/sessions/{web_ui.alpha}/input') as sent:
        await composer.press('Enter')
    assert (await sent.value).ok
    markdown = page.locator('.markdown').filter(has_text='Markdown survived').last
    await expect(markdown).to_be_visible()
    assert (
        await markdown.locator(
            'script, iframe, style, form, input, [onclick], [onerror], [onload], [onfocus], '
            'a[href^="javascript:"], a[href^="data:"]'
        ).count()
        == 0
    )
    assert dialogs == []

    link = markdown.get_by_role('link', name='Safe external', exact=True)
    await expect(link).to_have_attribute('target', '_blank')
    await expect(link).to_have_attribute('rel', 'noreferrer noopener')
    requests: list[dict[str, str]] = []

    async def external(route: Route) -> None:
        requests.append(route.request.headers)
        assert TOKEN not in route.request.url
        await route.fulfill(status=200, content_type='text/html', body='<h1>External page</h1>')

    await page.context.route('https://example.invalid/**', external)
    async with page.expect_popup() as popup:
        await link.click()
    opened = await popup.value
    await opened.wait_for_load_state()
    assert await opened.evaluate('window.opener === null')
    assert len(requests) == 1
    assert 'referer' not in requests[0]
    assert 'x-pax-token' not in requests[0] and 'x-clai-token' not in requests[0]


async def test_single_line_breaks_survive_like_the_tui(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Lines', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Lines')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_be_enabled()
    await composer.fill('Print one item per line')
    async with page.expect_response(f'**/api/sessions/{web_ui.lines}/input') as sent:
        await composer.press('Enter')
    assert (await sent.value).ok
    markdown = page.locator('.markdown').filter(has_text='One per line').last
    await expect(markdown).to_be_visible()
    # The answer streams in: wait for its last chunk (this match ignores line breaks), then read it exactly.
    await expect(markdown.locator('pre code')).to_have_text('code a code b')
    assert await markdown.locator('p').inner_text() == 'One per line\n2\n3'
    assert await markdown.locator('pre code').inner_text() == 'code a\ncode b'
    assert await markdown.locator('pre br').count() == 0


async def test_browser_token_host_and_websocket_origin(page: Page, web_ui: WebUI) -> None:
    for path in ('/', '/?token=wrong', '/api/state?token=' + TOKEN):
        response = await page.goto(web_ui.url + path)
        assert response is not None and response.status == 403
    response = await page.goto(web_ui.url + '/assets/app.js')
    assert response is not None and response.status == 200, 'the public build needs no token'

    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await expect(page.get_by_title('Connected', exact=True)).to_be_visible()
    assert await page.evaluate("fetch('/api/state').then(response => response.status)") == 403
    assert (
        await page.evaluate(
            "fetch('/api/state', {headers: {'x-pax-token': 'wrong'}}).then(response => response.status)"
        )
        == 403
    )
    for suffix in ('', '?token=wrong'):
        assert (
            await page.evaluate(
                """suffix => new Promise(resolve => {
              const socket = new WebSocket(`ws://${location.host}/ws${suffix}`);
              socket.onopen = () => { socket.close(); resolve('opened'); };
              socket.onclose = () => resolve('refused');
            })""",
                suffix,
            )
            == 'refused'
        )

    # The same loopback server reached by another hostname supplies a real foreign origin.
    response = await page.goto(web_ui.url.replace('127.0.0.1', 'localhost') + f'/?token={TOKEN}')
    assert response is not None and response.status == 403
    assert (
        await page.evaluate(
            """url => new Promise(resolve => {
          const socket = new WebSocket(url);
          socket.onopen = () => { socket.close(); resolve('opened'); };
          socket.onclose = () => resolve('refused');
        })""",
            web_ui.url.replace('http:', 'ws:') + '/ws?token=' + TOKEN,
        )
        == 'refused'
    )


async def test_sidebar_search_accessible_name(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    search = sidebar.get_by_role('textbox', name='Search sessions', exact=True)
    await expect(search).to_be_visible()
    await expect(sidebar.get_by_role('button', name='Archived', exact=True)).to_be_visible()
    await search.fill('Beta')
    await expect(sidebar.get_by_text('Browser Beta', exact=True)).to_be_visible()
    await expect(sidebar.get_by_text('Browser Alpha', exact=True)).to_have_count(0)


VIEWS = ['sessions', 'projects']
"""The sidebar's two listings, which render different rows and row controls."""
FIELD_VIEWS = [*VIEWS, 'command palette', 'plugin settings', 'filter dialog']
"""The views above, plus the command palette's, the plugin settings' and a long choice dialog's filter fields."""
FILTERED = [Option(value=letter, label=letter) for letter in 'abcdefghi']
"""More options than a choice dialog lists without its Filter field."""

MARK_CONTROLS = """() => {
  const controls = [...document.querySelectorAll('a[href], button, input, select, textarea, summary, [tabindex]')]
    .filter((control) => !control.disabled && control.tabIndex >= 0 && control.type !== 'hidden' && !control.closest('[inert]'))
  controls.forEach((control, index) => control.setAttribute('data-control', String(index)))
  return controls.length
}"""
"""Mark each control the page renders in the Tab order; return how many."""

MARK_PLACEHOLDER_FIELDS = """() => [...document.querySelectorAll('input[placeholder], textarea[placeholder]')]
  .filter((field) => field.placeholder && field.checkVisibility())
  .map((field, index) => {
    field.setAttribute('data-placeholder-field', String(index))
    const labelled = field.id && document.querySelector(`label[for="${CSS.escape(field.id)}"]`)
    return [field.placeholder, field.hasAttribute('aria-label') || field.hasAttribute('aria-labelledby') || Boolean(labelled)]
  })"""
"""Mark each visible field with a placeholder; return its placeholder and whether it has a name of its own."""


async def open_view(page: Page, web_ui: WebUI, view: str) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    await sidebar.get_by_text('Browser Beta', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Beta')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    if view == 'projects':
        await sidebar.get_by_role('button', name='Projects', exact=True).click()
        await expect(sidebar.locator('.project-head').first).to_be_visible()
    elif view == 'command palette':
        await page.keyboard.press('ControlOrMeta+Shift+P')
        await expect(page.get_by_placeholder('Search commands')).to_be_visible()
    elif view == 'plugin settings':
        await page.evaluate("() => { location.hash = '#settings/plugins' }")
        await expect(page.get_by_placeholder('Search plugins')).to_be_visible()


@pytest.mark.parametrize('view', VIEWS)
async def test_tab_reaches_every_control_a_pointer_can(page: Page, web_ui: WebUI, view: str) -> None:
    """A control hidden with `display` until hover takes no focus, so a keyboard cannot reach it (#12217)."""
    await open_view(page, web_ui, view)
    count: int = await page.evaluate(MARK_CONTROLS)
    await page.mouse.move(0, 0)
    reached: set[str] = set()
    for _ in range(2 * count + 2):
        await page.keyboard.press('Tab')
        focused: str = await page.evaluate("() => document.activeElement?.getAttribute('data-control') ?? ''")
        if focused in reached:
            break
        if focused:
            reached.add(focused)
    missed: list[str] = []
    for index in map(str, range(count)):
        if index in reached:
            continue
        control = page.locator(f'[data-control="{index}"]')
        if not await control.count():
            # Re-rendered during the walk; its replacement carries no mark.
            continue
        if not await control.is_visible():
            row = await control.evaluate_handle(
                'control => { let row = control.parentElement; while (row && !row.checkVisibility()) row = row.parentElement; return row }'
            )
            if (element := row.as_element()) is None:
                continue
            await element.hover()
            revealed = await control.is_visible()
            await page.mouse.move(0, 0)
            if not revealed:
                continue
        missed.append(await control.evaluate("c => c.getAttribute('aria-label') || c.title || c.className"))
    assert not missed, f'Tab never focuses these controls a pointer can use; hide one by size or opacity: {missed}'


async def test_each_field_with_a_placeholder_has_an_accessible_name(page: Page, web_ui: WebUI) -> None:
    """A field with no name of its own is named by its placeholder, not by whatever else its wrapping label holds.

    A wrapping label named the session search 'Archived Ctrl K' (#11306), and one holding only an icon left the command
    palette's and the plugin settings' search fields, and a long choice dialog's Filter field, with no name at all.
    """
    judged = 0
    for view in FIELD_VIEWS:
        await open_view(page, web_ui, view)
        asked = None
        if view == 'filter dialog':
            choose = web_ui.fleet.service.dialogs.choose
            asked = web_ui.fleet.portal.start_task_soon(lambda: choose(title='Pick a letter', options=FILTERED))
            await expect(page.get_by_placeholder('Filter')).to_be_visible()
        fields: list[tuple[str, bool]] = await page.evaluate(MARK_PLACEHOLDER_FIELDS)
        for index, (placeholder, named) in enumerate(fields):
            field = page.locator(f'[data-placeholder-field="{index}"]')
            await expect(field).to_have_accessible_name(re.compile(r'\S' if named else rf'^{re.escape(placeholder)}$'))
        judged += len(fields)
        if asked is not None:
            await page.keyboard.press('Escape')
            assert await asyncio.wrap_future(asked) is None
    assert judged, f'no view in {FIELD_VIEWS} has a field with a placeholder: open one that does'


async def test_project_heading_title_is_its_folder(page: Page, web_ui: WebUI) -> None:
    """A repository's heading shows its main checkout's folder, not the Git folder that keys it."""
    session = {
        'id': 's',
        'title': 'Scratch work',
        'workspace': '/x/scratch',
        'updated_at': '2026-01-01T00:00:00Z',
        'created_at': '2026-01-01T00:00:00Z',
        'state': 'ready',
        'owner_pid': None,
        'messages': 2,
        'model': None,
        'current': False,
        'archived': False,
        'openable': True,
    }
    worktree = {'root': '/x/scratch', 'label': 'main', 'current': True, 'missing': False, 'sessions': [session]}

    async def sessions(route: Route) -> None:
        await route.fulfill(
            json=[
                {
                    'key': '/x/scratch/.git',
                    'folder': '/x/scratch',
                    'name': 'scratch',
                    'current': True,
                    'worktrees': [worktree],
                }
            ]
        )

    await page.route('**/api/sessions?*', sessions)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    heading = page.locator('.sidebar .project-title').filter(has_text='scratch')
    await expect(heading).to_have_attribute('title', '/x/scratch')


async def test_imported_session_shows_its_source(page: Page, web_ui: WebUI) -> None:
    """A session imported from Claude Code or Codex says which beside its title; Pax's own say nothing."""

    def entry(session_id: str, title: str, source: str | None) -> dict[str, object]:
        return {
            'id': session_id,
            'title': title,
            'workspace': '/x/scratch',
            'updated_at': '2026-01-01T00:00:00Z',
            'created_at': '2026-01-01T00:00:00Z',
            'state': 'ready',
            'owner_pid': None,
            'messages': 2,
            'model': None,
            'current': False,
            'archived': False,
            'openable': True,
            'source': source,
        }

    worktree = {
        'root': '/x/scratch',
        'label': 'main',
        'current': True,
        'missing': False,
        'sessions': [entry('a', 'Imported work', 'Claude Code'), entry('b', 'Own work', None)],
    }

    async def sessions(route: Route) -> None:
        await route.fulfill(
            json=[
                {
                    'key': '/x/scratch/.git',
                    'folder': '/x/scratch',
                    'name': 'scratch',
                    'current': True,
                    'worktrees': [worktree],
                }
            ]
        )

    await page.route('**/api/sessions?*', sessions)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    imported = page.locator('.sidebar .session').filter(has_text='Imported work')
    await expect(imported.locator('.session-chip')).to_have_text('Claude Code')
    own = page.locator('.sidebar .session').filter(has_text='Own work')
    await expect(own).to_be_visible()
    await expect(own.locator('.session-chip')).to_have_count(0)


async def test_removed_worktrees_fold_after_live_ones_and_archive_as_a_group(page: Page, web_ui: WebUI) -> None:
    """Sessions of removed worktrees wait, closed, in one group after the live ones; a branch archives at once."""

    def sidebar_session(session_id: str, title: str) -> dict[str, object]:
        return {
            'id': session_id,
            'title': title,
            'workspace': f'/wt/{session_id}',
            'updated_at': '2026-01-01T00:00:00Z',
            'created_at': '2026-01-01T00:00:00Z',
            'state': 'ready',
            'owner_pid': None,
            'messages': 2,
            'model': None,
            'current': False,
            'archived': False,
            'openable': True,
        }

    worktrees = [
        {
            'root': '/wt/live',
            'label': 'live',
            'current': False,
            'missing': False,
            'sessions': [sidebar_session('l', 'Live work')],
        },
        {
            'root': '/wt/gone',
            'label': 'gone',
            'current': False,
            'missing': True,
            'sessions': [sidebar_session('g1', 'Gone one'), sidebar_session('g2', 'Gone two')],
        },
    ]

    async def sessions(route: Route) -> None:
        # Another project's removed worktree has the same label; archiving one branch leaves it alone.
        other_gone = {
            'root': '/other/gone',
            'label': 'gone',
            'current': False,
            'missing': True,
            'sessions': [sidebar_session('o1', 'Other gone')],
        }
        other_project = {'key': 'other', 'name': 'other', 'current': False, 'worktrees': [other_gone]}
        await route.fulfill(
            json=[{'key': 'repo', 'name': 'repo', 'current': True, 'worktrees': worktrees}, other_project]
        )

    async def archive(route: Route) -> None:
        await route.fulfill(status=204)

    await page.route('**/api/sessions?*', sessions)
    await page.route('**/api/sessions/archive', archive)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    await sidebar.get_by_role('button', name='Projects', exact=True).click()
    await expect(sidebar.get_by_text('Live work', exact=True)).to_be_visible()
    fold = sidebar.get_by_role('button', name='Removed worktrees (3)', exact=True)
    await expect(fold).to_be_visible()
    await expect(sidebar.get_by_text('Gone one', exact=True)).to_have_count(0)
    await fold.click()
    gone = sidebar.locator('.session').filter(has_text='Gone one')
    await expect(gone).to_be_visible()
    await gone.hover()
    await gone.get_by_role('button', name='Session actions').click()
    async with page.expect_request('**/api/sessions/archive') as request:
        await sidebar.get_by_role('button', name='Archive all in gone').click()
    assert (await request.value).post_data_json == {'ids': ['g1', 'g2']}
    # A search lists only a branch's matching sessions, so it cannot archive all of them.
    await sidebar.get_by_role('textbox', name='Search sessions', exact=True).fill('Gone one')
    await gone.hover()
    await gone.get_by_role('button', name='Session actions').click()
    await expect(sidebar.get_by_role('button', name='Archive all in gone')).to_be_disabled()


async def test_archive_and_delete_follow_what_pax_keeps_open(page: Page, chromium: Browser, web_ui: WebUI) -> None:
    """An idle live session can be archived or deleted; the open one, and one another page shows, cannot."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    await sidebar.get_by_text('Browser Beta', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Beta')
    archive = sidebar.get_by_role('button', name='Archive', exact=True)
    delete = sidebar.get_by_role('button', name='Delete', exact=True)

    async def actions(title: str) -> None:
        await page.keyboard.press('Escape')
        row = sidebar.locator('.session').filter(has_text=title).first
        await row.hover()
        await row.get_by_role('button', name='Session actions').click()

    await actions('Browser Lines')
    await expect(archive).to_be_enabled()
    await expect(delete).to_be_enabled()
    await actions('Browser Beta')
    await expect(archive).to_be_disabled()
    await expect(archive).to_have_attribute('title', 'The open session cannot be archived')
    await expect(delete).to_have_attribute('title', 'The open session cannot be deleted')
    async with await chromium.new_context() as context:
        other = await context.new_page()
        await other.goto(f'{web_ui.url}/?token={TOKEN}')
        await other.locator('.sidebar').get_by_text('Browser Lines', exact=True).click()
        await expect(other.locator('.session.current .session-title')).to_have_text('Browser Lines')
        await actions('Browser Lines')
        await expect(archive).to_be_disabled()
        await expect(delete).to_be_disabled()
        await expect(delete).to_have_attribute(
            'title', re.compile(r'^Pax keeps this session open .* cannot be deleted$')
        )


async def test_row_menus_open_from_the_keyboard_and_by_right_click(page: Page, web_ui: WebUI) -> None:
    """Tab reaches a heading's `…` button, which shows on focus, and right-click opens the same menu."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    await sidebar.get_by_role('button', name='Projects', exact=True).click()
    head = sidebar.locator('.project-head').first
    more = head.locator('.session-more')
    archive_chats = sidebar.get_by_role('button', name='Archive chats')
    await expect(more).to_have_css('opacity', '0')
    await sidebar.get_by_role('textbox', name='Search sessions', exact=True).focus()
    for _ in range(30):
        await page.keyboard.press('Tab')
        if await more.evaluate('button => button === document.activeElement'):
            break
    await expect(more).to_be_focused()
    await expect(more).to_have_css('opacity', '1')
    await page.keyboard.press('Enter')
    await expect(archive_chats).to_be_visible()
    await page.keyboard.press('Escape')
    await expect(archive_chats).to_have_count(0)

    await page.mouse.move(0, 0)
    await head.click(button='right')
    await expect(archive_chats).to_be_visible()
    await page.keyboard.press('Escape')
    await sidebar.locator('.session').first.click(button='right')
    await expect(sidebar.get_by_role('button', name='Rename', exact=True)).to_be_visible()


async def test_a_million_token_window_reads_in_millions(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Beta', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Beta')
    await expect(page.locator('.topbar-status .context')).to_have_text(re.compile(r' / 1M$'))


async def test_session_switch_and_reconnect(page: Page, web_ui: WebUI) -> None:
    # Capture real browser sockets while leaving their transport and handlers intact.
    await page.add_init_script("""
      window.claiTestSockets = [];
      const OriginalWebSocket = window.WebSocket;
      window.WebSocket = class extends OriginalWebSocket {
        constructor(...args) { super(...args); window.claiTestSockets.push(this); }
      };
    """)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Beta', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Beta')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_be_enabled()
    await composer.fill('Only Beta should receive this')
    async with page.expect_response(f'**/api/sessions/{web_ui.beta}/input') as sent:
        await composer.press('Enter')
    assert (await sent.value).ok
    await expect(page.locator('.markdown').filter(has_text='Beta answer')).to_be_visible()
    await page.locator('.sidebar').get_by_text('Browser Alpha', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Alpha')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    await expect(composer).to_be_enabled()
    await expect(page.locator('.markdown').filter(has_text='Beta answer', visible=True)).to_have_count(0)
    await page.clock.install()
    await page.evaluate('window.claiTestSockets[0].close()')
    await expect(page.get_by_title('Reconnecting…', exact=True)).to_be_visible()
    await page.clock.run_for(500)
    await page.clock.resume()
    await expect(page.get_by_title('Connected', exact=True)).to_be_visible()
    assert await page.evaluate('window.claiTestSockets.length') == 2
    await composer.fill('Alpha after reconnect')
    async with page.expect_request(f'**/api/sessions/{web_ui.alpha}/input') as request:
        await composer.press('Enter')
    assert (await request.value).post_data_json == {'text': 'Alpha after reconnect'}
    await expect(page.locator('.markdown').filter(has_text='Markdown survived').last).to_be_visible()
    await expect(page.locator('.markdown').filter(has_text='Beta answer', visible=True)).to_have_count(0)


async def test_a_clai_restarted_as_a_new_version_reloads_the_page(page: Page, web_ui: WebUI) -> None:
    """A page left open across `/update`'s restart loads the new Pax's bundle rather than keep the old one."""
    fleet = web_ui.fleet

    def app(port: int) -> ASGIApp:
        return create_app(service=fleet.service, token=TOKEN, hosts=frozenset({f'127.0.0.1:{port}'}))

    server = fleet.portal.call(lambda: WebServer.serve(app, host='127.0.0.1', port=0))
    port = server.port
    version = fleet.service.version
    try:
        await page.goto(f'http://127.0.0.1:{port}/?token={TOKEN}')
        await expect(page.get_by_title('Connected', exact=True)).to_be_visible()
        await page.evaluate('window.claiTestOldBundle = true')
        fleet.portal.call(server.stop)
        await expect(page.get_by_title('Reconnecting…', exact=True)).to_be_visible()
        fleet.service.version = f'{version}+updated'
        server = fleet.portal.call(lambda: WebServer.serve(app, host='127.0.0.1', port=port))
        await expect(page.get_by_text(f'Updated Pax to {version}+updated.')).to_be_visible()
        await expect(page.get_by_title('Connected', exact=True)).to_be_visible()
        assert await page.evaluate('window.claiTestOldBundle ?? null') is None
    finally:
        fleet.service.version = version
        fleet.portal.call(server.stop)


async def test_file_change_row_folds_its_diff(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Gamma', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Gamma')
    row = page.get_by_role('button', name='Wrote notes.py')
    card = page.locator('.tool').filter(has=row)
    diff = card.get_by_text('second line')
    result = card.get_by_text('Wrote 23 chars (2 lines) to notes.py.')
    await expect(row).to_have_attribute('aria-expanded', 'true')
    await expect(diff).to_be_visible()
    await expect(result).to_be_visible()
    await row.click()
    await expect(row).to_have_attribute('aria-expanded', 'false')
    await expect(diff).to_have_count(0)
    await expect(result).to_have_count(0)
    await row.click()
    await expect(row).to_have_attribute('aria-expanded', 'true')
    await expect(diff).to_be_visible()


async def test_side_panels_replace_each_other(page: Page, web_ui: WebUI) -> None:
    """Changes, Monty, and a plugin's panel share the right-hand column: opening one closes the others."""
    logfire = {
        'plugin': 'observability',
        'id': 'logfire',
        'title': 'Logfire',
        'icon': 'traces',
        'url': None,
        'note': 'Set up Logfire to see traces.',
        'embed': False,
    }
    # Only the shown session's route offers it, so a page asking the legacy default route shows none.
    await page.route('**/api/panels', lambda route: route.fulfill(json=[]))
    await page.route('**/api/sessions/*/panels', lambda route: route.fulfill(json=[logfire]))
    await page.set_viewport_size({'width': 1280, 'height': 800})
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Beta', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Beta')
    changes = page.get_by_role('complementary', name='Changes')
    plugin = page.get_by_role('complementary', name='Logfire')
    monty = page.get_by_role('complementary', name='Monty, the run_code sandbox')
    toggles = page.locator('header .monty-toggle')

    async def only(panel: object) -> None:
        for each in (changes, plugin, monty):
            await expect(each).to_have_count(1 if each is panel else 0)
        await expect(toggles.and_(page.locator('[aria-pressed="true"]'))).to_have_count(1)
        chat = await page.locator('main').bounding_box()
        assert chat is not None and chat['width'] >= 480, chat

    await page.get_by_role('button', name=re.compile(r'^Changes')).click()
    await only(changes)
    await page.get_by_role('button', name=re.compile(r'^Show Logfire')).click()
    await only(plugin)
    await page.get_by_role('button', name=re.compile(r'^Show Monty')).click()
    await only(monty)
    await page.get_by_role('button', name=re.compile(r'^Changes')).click()
    await only(changes)
    await page.keyboard.press('ControlOrMeta+j')
    await only(monty)
    await page.keyboard.press('ControlOrMeta+Shift+L')
    await only(plugin)
    await page.get_by_role('button', name=re.compile(r'^Hide Logfire')).click()
    await expect(toggles.and_(page.locator('[aria-pressed="true"]'))).to_have_count(0)


async def test_a_running_orchestrator_takes_no_message(page: Page, web_ui: WebUI) -> None:
    """The orchestrator refuses a message while its turn runs, so its composer offers only Interrupt and Enter queues nothing."""
    fleet = web_ui.fleet
    item = Item(id='orchestrator-prompt', kind='user', text='Run the workspaces')

    def show(*, running: bool) -> None:
        state = OrchestratorState(enabled=True, running=running, model=None, items=[item], questions=[])
        fleet.portal.call(lambda: fleet.service.hub.publish(OrchestratorMessage(message=state)))

    sent: list[str] = []
    page.on('request', lambda request: sent.append(request.url) if '/api/orchestrator/input' in request.url else None)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.get_by_title('Orchestrator: an agent that runs workspaces for you').click()
    await expect(page.locator('.topbar-title .title')).to_have_text('Orchestrator')
    show(running=True)
    composer = page.get_by_role('combobox', name='Message the orchestrator')
    await expect(composer).to_have_attribute('placeholder', 'The orchestrator is working…')
    await composer.fill('Do more')
    await composer.press('Enter')
    await expect(page.get_by_role('button', name='Interrupt')).to_be_visible()
    await expect(page.get_by_title('Queue for after this turn (Enter)')).to_have_count(0)
    await expect(composer).to_have_value('Do more')

    show(running=False)
    await expect(composer).to_have_attribute('placeholder', 'Ask for more')
    await expect(page.get_by_title('Send (Enter)')).to_be_enabled()
    assert sent == []


async def test_composer_recalls_sent_prompts(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Beta', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Beta')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_be_enabled()
    for prompt in ('Recall the first prompt', 'Recall the second prompt\non two lines'):
        await composer.fill(prompt)
        async with page.expect_response(f'**/api/sessions/{web_ui.beta}/input') as sent:
            await composer.press('Enter')
        assert (await sent.value).ok
        await expect(page.locator('.user-bubble').filter(has_text=prompt.split('\n')[0]).last).to_be_visible()
        await expect(composer).to_have_value('')

    # As in the terminal: Up recalls the newest prompt, moves within its lines first, and Down returns to the draft.
    await composer.fill('unsent draft')
    await composer.press('Shift+ArrowUp')
    await expect(composer).to_have_value('unsent draft')
    await composer.press('End')
    await composer.press('ArrowUp')
    await expect(composer).to_have_value('Recall the second prompt\non two lines')
    await composer.press('ArrowUp')
    await expect(composer).to_have_value('Recall the second prompt\non two lines')
    assert await composer.evaluate('area => area.value.slice(0, area.selectionStart).includes("\\n")') is False
    await composer.press('ArrowUp')
    await expect(composer).to_have_value('Recall the first prompt')
    await composer.press('ArrowDown')
    await expect(composer).to_have_value('Recall the second prompt\non two lines')
    await composer.press('ArrowDown')
    await expect(composer).to_have_value('unsent draft')

    # With command suggestions open, the arrows still pick a suggestion instead of recalling a prompt.
    await composer.fill('/')
    suggestions = page.get_by_role('listbox').get_by_role('option')
    await expect(suggestions.first).to_have_attribute('aria-selected', 'true')
    await composer.press('ArrowDown')
    await expect(suggestions.nth(1)).to_have_attribute('aria-selected', 'true')
    await composer.press('ArrowUp')
    await expect(suggestions.first).to_have_attribute('aria-selected', 'true')
    await expect(composer).to_have_value('/')

    # Completions that arrive after a recall are for the draft it replaced, so they never show over the recalled prompt.
    await composer.fill('')
    await expect(suggestions).to_have_count(0)
    held = asyncio.Event()

    async def hold(route: Route) -> None:
        await held.wait()
        await route.continue_()

    await page.route('**/complete?*', hold)
    async with page.expect_response('**/complete?*') as completed:
        await composer.fill('/')
        await composer.press('ArrowUp')
        await expect(composer).to_have_value('Recall the second prompt\non two lines')
        held.set()
    await (await completed.value).body()
    await page.unroute('**/complete?*', hold)
    # Give the page a task to render what that response set: without the fix, the stale suggestions show by then.
    await page.evaluate('new Promise(resolve => setTimeout(resolve, 50))')
    await expect(suggestions).to_have_count(0)


@pytest.mark.parametrize(
    ('prompt', 'summary', 'traceback', 'rest'),
    [
        pytest.param('Resume the task', RUNNING, True, None, id='traceback'),
        pytest.param(
            'Check, then resume the task',
            RUNNING,
            True,
            '[stdout before error]\nchecking the task\n[/stdout before error]',
            id='printed-then-traceback',
        ),
        pytest.param(
            'Run broken code', 'error[invalid-syntax]: unexpected EOF while parsing', False, None, id='no-traceback'
        ),
    ],
)
async def test_a_failed_tool_leads_with_its_error(
    page: Page, web_ui: WebUI, prompt: str, summary: str, traceback: bool, rest: str | None
) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Delta', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Delta')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_be_enabled()
    await composer.fill(prompt)
    async with page.expect_response(f'**/api/sessions/{web_ui.delta}/input') as sent:
        await composer.press('Enter')
    assert (await sent.value).ok
    await expect(page.locator('.markdown').filter(has_text=f'Answered: {prompt}')).to_be_visible()

    tool = page.locator('.tool.error').last
    row = tool.locator('.tool-row')
    await expect(row.locator('.badge.error')).to_have_text('failed')
    # The collapsed row says why, not only that it failed.
    await expect(row.locator('.error-summary')).to_have_text(summary)

    await row.click()
    body = tool.locator('.tool-body')
    # The exception leads the body.
    await expect(body.locator(':scope > *').first).to_contain_text(summary)
    folded = body.locator('details.traceback')
    if traceback:
        # The traceback is folded, without its `~~~` underline, and holds only the traceback.
        await expect(folded).not_to_have_attribute('open', '')
        await folded.locator('summary').click()
        await expect(folded.locator('pre')).to_contain_text('Traceback (most recent call last):')
        await expect(folded.locator('pre')).not_to_contain_text('~~~')
        await expect(folded.locator('pre')).not_to_contain_text('checking the task')
    else:
        await expect(folded).to_have_count(0)
    others = body.locator(':scope > pre.result:not(.error)')
    if rest is None:
        await expect(others).to_have_count(0)
    else:
        await expect(others).to_have_text(rest)


async def test_file_change_row_mounts_a_diff_preview(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Gamma', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Gamma')
    row = page.get_by_role('button', name='Wrote long.py')
    card = page.locator('.tool').filter(has=row)
    await expect(row).to_have_attribute('aria-expanded', 'true')
    await expect(card.locator('.stats')).to_have_text(f'+{LONG_LINES} −0')
    # Open by default, a long diff mounts only its first lines until the user asks for the rest.
    lines = card.locator('.diff tr')
    await expect(lines).to_have_count(PREVIEW_LINES)
    await card.get_by_role('button', name=f'{LONG_LINES - PREVIEW_LINES} more lines').click()
    await expect(lines).to_have_count(LONG_LINES)
    await expect(card.get_by_role('button', name=f'{LONG_LINES - PREVIEW_LINES} more lines')).to_have_count(0)
    await row.click()
    await expect(lines).to_have_count(0)


async def test_switching_back_to_a_watched_session_shows_it_at_once(page: Page, web_ui: WebUI) -> None:
    """A session shown before stays watched, its transcript kept: showing it again waits on no request or snapshot."""
    await page.add_init_script("""
      window.claiTestSnapshots = [];
      const OriginalWebSocket = window.WebSocket;
      window.WebSocket = class extends OriginalWebSocket {
        constructor(...args) {
          super(...args);
          this.addEventListener('message', (event) => {
            const message = JSON.parse(event.data);
            if (message.type === 'snapshot') window.claiTestSnapshots.push(message.session.id);
          });
        }
      };
    """)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    composer = page.get_by_role('combobox', name='Message Pax')
    for title, conversation in (('Browser Beta', web_ui.beta), ('Browser Alpha', web_ui.alpha)):
        await sidebar.get_by_text(title, exact=True).click()
        await expect(page.locator('.session.current .session-title')).to_have_text(title)
        await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
        await expect(composer).to_be_enabled()
        await composer.fill(f'Keep {title}')
        async with page.expect_response(f'**/api/sessions/{conversation}/input') as sent:
            await composer.press('Enter')
        assert (await sent.value).ok
        await expect(page.locator('.user-bubble').filter(has_text=f'Keep {title}', visible=True)).to_be_visible()
    beta = page.locator('.transcript').filter(has_text='Keep Browser Beta')
    await expect(beta).to_be_hidden()
    await beta.evaluate('element => { element.dataset.kept = "yes" }')
    snapshots = await page.evaluate('window.claiTestSnapshots.length')

    # Opening it again only makes it the default once more, so a slow answer must not hold it up.
    held: list[Route] = []

    async def hold(route: Route) -> None:
        held.append(route)

    await page.route(f'**/api/sessions/{web_ui.beta}/open', hold)
    async with page.expect_request(f'**/api/sessions/{web_ui.beta}/open'):
        await sidebar.get_by_text('Browser Beta', exact=True).click()
    await expect(page.locator('.transcript[data-kept="yes"]')).to_be_visible()
    await expect(page.locator('.transcript').filter(has_text='Keep Browser Alpha')).to_be_hidden()
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    assert await page.evaluate('window.claiTestSnapshots.length') == snapshots, 'it was watched all along'
    [route] = held
    await route.continue_()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Beta')


async def test_a_watched_session_switching_conversation_in_the_background_stays_hidden(
    page: Page, web_ui: WebUI
) -> None:
    """`/new` in a session kept in the background replaces its kept chat; the shown session keeps the main pane."""
    await page.add_init_script("""
      window.claiTestSnapshots = [];
      const OriginalWebSocket = window.WebSocket;
      window.WebSocket = class extends OriginalWebSocket {
        constructor(...args) {
          super(...args);
          this.addEventListener('message', (event) => {
            const message = JSON.parse(event.data);
            if (message.type === 'snapshot') window.claiTestSnapshots.push(message.replaces ?? null);
          });
        }
      };
    """)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    for title in ('Browser Alpha', 'Browser Beta'):
        await sidebar.get_by_text(title, exact=True).click()
        await expect(page.locator('.session.current .session-title')).to_have_text(title)
        await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    async with page.expect_response(f'**/api/sessions/{web_ui.alpha}/input') as sent:
        await page.evaluate(
            """([id, token]) => fetch(`/api/sessions/${id}/input`, {
              method: 'POST', headers: {'x-pax-token': token, 'content-type': 'application/json'},
              body: JSON.stringify({text: '/new'}),
            })""",
            [web_ui.alpha, TOKEN],
        )
    assert (await sent.value).ok
    await page.wait_for_function('id => window.claiTestSnapshots.includes(id)', arg=web_ui.alpha)
    await expect(page.locator('.topbar .title')).to_have_text('Browser Beta')
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Beta')


async def test_failed_write_shows_the_attempt_and_the_error(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Epsilon', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Epsilon')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_be_enabled()
    await composer.fill('Write the forbidden file')
    await composer.press('Enter')
    row = page.locator('.tool-row').filter(has_text='forbidden.py')
    await expect(row.locator('.badge.error')).to_have_text('failed')
    await expect(row).to_have_attribute('aria-expanded', 'false')
    await row.click()
    body = page.locator('.tool').filter(has=row).locator('.tool-body')
    await expect(body.locator('.result.error:first-child')).to_contain_text('Permission denied: /proc/forbidden.py')
    await expect(body.locator('.code-small')).to_have_count(0)
    await expect(body).to_contain_text('line_8 = 8')
    assert '\\n' not in await body.inner_text()


async def test_a_refused_update_shows_no_saved_badge(
    page: Page, web_ui: WebUI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Settings > About refuses Update… while Pax cannot restart; its row must not claim it saved anything."""
    # The launch session installs for every page, so its refusal is the one About shows.
    monkeypatch.setattr(web_ui.fleet.launch, 'restart_refusal', lambda: 'Pax cannot restart now.')
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Beta', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Beta')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    await page.evaluate("location.hash = '#settings/about'")
    settings = page.get_by_role('dialog', name='Settings')
    version = settings.locator('.setting').filter(has=page.locator('.setting-label', has_text='Version'))
    async with page.expect_response(f'**/api/sessions/{web_ui.beta}/commands/update/fields/version/action') as acted:
        await version.get_by_role('button', name='Update Version').click()
    assert (await acted.value).status == 400
    # Read with the toast in one page call: a badge renders with it, and a retry would pass once its timer clears it.
    badge = await page.wait_for_function(
        """() => {
          if (!document.querySelector('.toast.error')?.textContent?.includes('Pax cannot restart now.')) return null
          const row = [...document.querySelectorAll('.setting')]
            .find((setting) => setting.querySelector('.setting-label')?.textContent === 'Version')
          return row.querySelector('.setting-state')?.textContent ?? 'none'
        }"""
    )
    assert await badge.json_value() == 'none'


async def test_settings_about_follows_an_update(page: Page, web_ui: WebUI) -> None:
    """Settings > About, where Update… starts it, shows the install going, then what it updated from and to."""
    await page.add_init_script("""
      window.claiTestSockets = [];
      const OriginalWebSocket = window.WebSocket;
      window.WebSocket = class extends OriginalWebSocket {
        constructor(...args) { super(...args); window.claiTestSockets.push(this); }
      };
    """)
    service = web_ui.fleet.service
    portal = web_ui.fleet.portal
    before = service.version
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.evaluate("location.hash = '#settings/about'")
    settings = page.get_by_role('dialog', name='Settings')
    await expect(settings.locator('.setting-label', has_text='Version')).to_be_visible()
    try:
        portal.call(service.install_progress, InstallProgress(stage='installing', target='0.99.0'))
        progress = settings.get_by_role('status')
        await expect(progress).to_contain_text('Updating Pax to 0.99.0…')
        # A trial click checks nothing covers it, as the window once covered the session's progress, and that the
        # navigation stays usable beside it.
        await progress.click(trial=True)
        await settings.get_by_role('button', name='Back to app').click(trial=True)
        portal.call(service.install_progress, InstallProgress(stage='output', target='0.99.0', text='Resolved 3'))
        await expect(progress).to_contain_text('Resolved 3')
        portal.call(service.install_progress, InstallProgress(stage='restarting', target='0.99.0'))
        await expect(progress).to_contain_text('Restarting Pax…')
        # The new build comes back at the same address; the page loads its bundle, About still open.
        service.version, service.update = '0.99.0', None
        await page.clock.install()
        await page.evaluate('window.claiTestSockets[0].close()')
        await page.clock.run_for(500)
        await page.clock.resume()
        await expect(progress).to_have_count(0)
        await expect(settings).to_contain_text(f'Updated Pax from {before} to 0.99.0.')
    finally:
        service.version, service.update = before, None


async def test_switching_sessions_focuses_the_composer(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    current = page.locator('.session.current .session-title')
    composer = page.get_by_role('combobox', name='Message Pax')
    # Whichever session an earlier case left shown, Gamma shows first, so picking Beta switches.
    await expect(current).to_have_count(1)
    await sidebar.get_by_text('Browser Gamma', exact=True).click()
    await expect(current).to_have_text('Browser Gamma')
    # The row is selected at once; Gamma has shown once no row is still opening.
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    await sidebar.get_by_text('Browser Beta', exact=True).click()
    await expect(current).to_have_text('Browser Beta')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    await expect(composer).to_be_focused()
    # Typing right away lands in the prompt box.
    await page.keyboard.type('typed after switching')
    await expect(composer).to_have_value('typed after switching')
    await composer.fill('')
    # Focus the reader moved elsewhere while the session opened stays put.
    release = asyncio.Event()

    async def hold(route: Route) -> None:
        await release.wait()
        await route.continue_()

    await page.route(f'**/api/sessions/{web_ui.delta}/open', hold)
    await sidebar.get_by_text('Browser Delta', exact=True).click()
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(1)
    # The row picked is the selection at once, while its session still opens, and shows no spinner of its own.
    await expect(current).to_have_text('Browser Delta')
    await expect(page.locator('.session[aria-busy="true"] .spinner')).to_have_count(0)
    search = page.get_by_placeholder('Search sessions')
    await search.focus()
    release.set()
    await expect(current).to_have_text('Browser Delta')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    await expect(search).to_be_focused()
    # A watched session shows at once without opening, and takes focus all the same.
    await sidebar.get_by_text('Browser Gamma', exact=True).click()
    await expect(current).to_have_text('Browser Gamma')
    await expect(composer).to_be_focused()


async def test_at_mentions_pick_files_from_the_session_folder(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    state = await page.request.get(f'{web_ui.url}/api/sessions/{web_ui.lines}/state', headers={HEADER: TOKEN})
    folder = Path((await state.json())['session']['workspace'])
    for name in ('README.md', 'docs/README.md', 'src/package/module.py'):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(name)
    await page.locator('.sidebar').get_by_text('Browser Lines', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Lines')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_be_enabled()
    options = page.get_by_role('listbox').get_by_role('option')
    names = options.locator('.suggestion-name')

    # `@` at the start of the box offers the folder's files, best first, and Enter takes the one selected.
    await composer.fill('@READ')
    await expect(names).to_have_text(['README.md', 'README.md'])
    await expect(options.nth(1).locator('.suggestion-meta')).to_have_text('docs')
    await expect(options.first).to_have_attribute('aria-selected', 'true')
    await composer.press('Enter')
    await expect(composer).to_have_value('@README.md ')
    await expect(options).to_have_count(0)

    # Mid-text too: a folder stays open, offering its own files next, with the folder shown beside each.
    await composer.fill('foo @src/pa')
    await expect(names).to_have_text(['package/', 'module.py'])
    await expect(options.nth(1).locator('.suggestion-meta')).to_have_text('src/package')
    await composer.press('ArrowDown')
    await expect(options.nth(1)).to_have_attribute('aria-selected', 'true')
    await composer.press('ArrowUp')
    await composer.press('Enter')
    await expect(composer).to_have_value('foo @src/package/')
    await expect(names).to_have_text(['module.py'])
    await composer.press('Tab')
    await expect(composer).to_have_value('foo @src/package/module.py ')
    await expect(options).to_have_count(0)

    # A mention typed before more text replaces only itself, the caret stays after it, and the list stays closed.
    await composer.fill('see  and more')
    await composer.evaluate('area => area.setSelectionRange(4, 4)')
    # Entered at once: typed key by key, the list for `@RE` could show first, and Tab waits for the newer one.
    await page.keyboard.insert_text('@REA')
    await expect(names.first).to_have_text('README.md')
    await composer.press('Tab')
    await expect(composer).to_have_value('see @README.md and more')
    assert await composer.evaluate('area => area.selectionStart') == len('see @README.md')
    await expect(options).to_have_count(0)

    # With the caret moved into a mention, the part before it is completed and the rest of the word replaced.
    async with page.expect_response('**/files?*'):
        await composer.fill('@src/pazzz')
    await expect(options).to_have_count(0)
    for _ in 'zzz':
        await composer.press('ArrowLeft')
    await expect(names.first).to_have_text('package/')
    await composer.press('Tab')
    await expect(composer).to_have_value('@src/package/')

    # Moving the caret off the mention closes its list.
    await composer.fill('see @REA')
    await expect(names.first).to_have_text('README.md')
    await composer.press('Home')
    await expect(options).to_have_count(0)
    await composer.press('End')
    await expect(names.first).to_have_text('README.md')

    # Keys pressed before the list catches up with the draft wait for it, instead of taking a stale suggestion.
    await composer.fill('@src/')
    await expect(names).to_have_text(['package/', 'module.py'])
    held = asyncio.Event()

    async def hold(route: Route) -> None:
        await held.wait()
        await route.continue_()

    await page.route('**/files?*', hold)
    await composer.press('m')
    await composer.press('Tab')
    await options.first.click()
    await expect(composer).to_have_value('@src/m')
    held.set()
    await expect(names).to_have_text(['module.py'])
    await page.unroute('**/files?*', hold)
    await composer.press('Tab')
    await expect(composer).to_have_value('@src/package/module.py ')

    # Esc while newer files are on their way keeps the list closed when they arrive.
    await composer.fill('@READ')
    await expect(names.first).to_have_text('README.md')
    late = asyncio.Event()

    async def hold_late(route: Route) -> None:
        await late.wait()
        await route.continue_()

    await page.route('**/files?*', hold_late)
    async with page.expect_response('**/files?*') as arrived:
        await composer.press('M')
        await composer.press('Escape')
        await expect(options).to_have_count(0)
        late.set()
    await (await arrived.value).body()
    await page.unroute('**/files?*', hold_late)
    await composer.press('ArrowLeft')
    await expect(composer).to_have_value('@READM')
    await expect(options).to_have_count(0)

    # A file typed in full is offered first, and Enter sends it instead of swapping it for another of that name.
    await composer.fill('see @README.md')
    await expect(names).to_have_text(['README.md', 'README.md'])
    await expect(options.first.locator('.suggestion-meta')).to_have_count(0)
    async with page.expect_request(f'**/api/sessions/{web_ui.lines}/input') as typed_in_full:
        await composer.press('Enter')
    assert (await typed_in_full.value).post_data_json == {'text': 'see @README.md'}
    # The first message moves the composer from the new-session hero to the bottom bar; type there.
    await expect(page.locator('.user-bubble').filter(has_text='see @README.md')).to_be_visible()
    await expect(composer).to_have_value('')
    # A longer word under the caret is not the file typed in full, so Enter takes the suggestion instead.
    await composer.fill('@README.mdx')
    await composer.press('ArrowLeft')
    await expect(names.first).to_have_text('README.md')
    await composer.press('Enter')
    await expect(composer).to_have_value('@README.md ')

    # Esc closes the list, and Enter then sends the mention as typed, for the agent to read with its tools.
    await composer.fill('read @READ')
    await expect(names.first).to_have_text('README.md')
    await composer.press('Escape')
    await expect(options).to_have_count(0)
    async with page.expect_request(f'**/api/sessions/{web_ui.lines}/input') as sent:
        await composer.press('Enter')
    assert (await sent.value).post_data_json == {'text': 'read @READ'}


async def test_a_session_another_clai_runs_shows_until_forked(page: Page, web_ui: WebUI) -> None:
    """Clicking it shows it read-only and saves nothing; only the banner's button continues it, in a fork."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    # This Pax does not follow sessions' folders, so it continues only those of the session it shows: Beta's.
    await sidebar.get_by_text('Browser Beta', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Beta')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    async with page.expect_response(f'**/api/sessions/{web_ui.busy}') as shown:
        await sidebar.get_by_text('Browser Busy', exact=True).click()
    assert (await shown.value).ok
    banner = page.locator('.preview-banner')
    await expect(banner).to_contain_text(f'Running in another Pax (pid {os.getppid()}).')
    await expect(sidebar.get_by_text('Browser Busy (fork)', exact=True)).to_have_count(0)
    await banner.get_by_role('button', name='Fork to continue here').click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Busy (fork)')
    await expect(banner).to_have_count(0)


async def list_gamma_folder_as_openable(page: Page, web_ui: WebUI) -> None:
    """Opening Gamma makes it the default session, so the sidebar lists the sessions saved in its folder as openable."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Gamma', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Gamma')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    await page.reload()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Gamma')


async def test_a_saved_session_opens_from_its_row_named_at_once(page: Page, web_ui: WebUI) -> None:
    """A saved session's row says it opens live: a click opens it without fetching its transcript first.

    The header names it from the row at once, and never as a new session while its snapshot is on its way.
    """
    await page.add_init_script("""
      window.claiTestTitles = [];
      new MutationObserver(() => {
        const title = document.querySelector('.topbar .title')?.textContent;
        if (title !== undefined && window.claiTestTitles.at(-1) !== title) window.claiTestTitles.push(title);
      }).observe(document, { subtree: true, childList: true, characterData: true });
    """)
    await list_gamma_folder_as_openable(page, web_ui)
    requested: list[str] = []
    page.on('request', lambda request: requested.append(request.url))
    held: list[Route] = []

    async def hold(route: Route) -> None:
        held.append(route)

    await page.route(f'**/api/sessions/{web_ui.saved}/open', hold)
    async with page.expect_request(f'**/api/sessions/{web_ui.saved}/open'):
        await page.locator('.sidebar').get_by_text('Browser Saved', exact=True).click()
    await expect(page.locator('.topbar .title')).to_have_text('Browser Saved')
    await expect(page).to_have_title('Browser Saved · Pax')
    [route] = held
    await route.continue_()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Saved')
    await expect(page.locator('.user-bubble').filter(has_text='Saved prompt', visible=True)).to_be_visible()
    assert f'{web_ui.url}/api/sessions/{web_ui.saved}' not in requested, 'the row said it opens'
    titles = await page.evaluate('window.claiTestTitles')
    assert 'New session' not in titles[titles.index('Browser Saved') :], titles


async def test_a_row_that_says_it_opens_shows_read_only_when_it_no_longer_can(page: Page, web_ui: WebUI) -> None:
    """A row listed before the session's folder went: opening fails, so it shows read-only, as its transcript says."""
    await list_gamma_folder_as_openable(page, web_ui)
    await page.route(
        f'**/api/sessions/{web_ui.moved}/open',
        lambda route: route.fulfill(status=400, json={'detail': 'The folder is gone.'}),
    )
    transcript: dict[str, object] = {
        'id': web_ui.moved,
        'title': 'Browser Moved',
        'workspace': '/gone',
        'items': [],
        'openable': False,
        'missing': True,
        'owner_pid': None,
    }
    await page.route(f'**/api/sessions/{web_ui.moved}', lambda route: route.fulfill(json=transcript))
    # The row says it opens, so the click asks to open it before anything else.
    async with page.expect_request(f'**/api/sessions/{web_ui.moved}/open'):
        await page.locator('.sidebar').get_by_text('Browser Moved', exact=True).click()
    await expect(page.locator('.preview-banner')).to_contain_text('which no longer exists')
    await expect(page.locator('.topbar .title')).to_have_text('Browser Moved')
    await expect(page.get_by_role('alert')).to_have_count(0)


async def test_a_pick_over_a_read_only_view_names_the_picked_session(page: Page, web_ui: WebUI) -> None:
    """While a session opens over a read-only view, the header names the session picked, as the tab title does."""
    await list_gamma_folder_as_openable(page, web_ui)
    await page.route(
        f'**/api/sessions/{web_ui.moved}/open',
        lambda route: route.fulfill(status=400, json={'detail': 'The folder is gone.'}),
    )
    transcript: dict[str, object] = {
        'id': web_ui.moved,
        'title': 'Browser Moved',
        'workspace': '/gone',
        'items': [],
        'openable': False,
        'missing': True,
        'owner_pid': None,
    }
    await page.route(f'**/api/sessions/{web_ui.moved}', lambda route: route.fulfill(json=transcript))
    sidebar = page.locator('.sidebar')
    await sidebar.get_by_text('Browser Moved', exact=True).click()
    await expect(page.locator('.preview-banner')).to_contain_text('which no longer exists')
    held: list[Route] = []

    async def hold(route: Route) -> None:
        held.append(route)

    await page.route(f'**/api/sessions/{web_ui.saved}/open', hold)
    async with page.expect_request(f'**/api/sessions/{web_ui.saved}/open'):
        await sidebar.get_by_text('Browser Saved', exact=True).click()
    await expect(page.locator('.topbar .title')).to_have_text('Browser Saved')
    await expect(page).to_have_title('Browser Saved · Pax')
    [route] = held
    await route.continue_()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Saved')


async def test_the_websocket_opens_before_the_page_renders(page: Page, web_ui: WebUI) -> None:
    """The first snapshot is on its way while React renders the page, not only once it has mounted."""
    await page.add_init_script("""
      window.claiTestRendered = [];
      const OriginalWebSocket = window.WebSocket;
      window.WebSocket = class extends OriginalWebSocket {
        constructor(...args) {
          super(...args);
          window.claiTestRendered.push(document.getElementById('root')?.childElementCount ?? 0);
        }
      };
    """)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await expect(page.get_by_title('Connected', exact=True)).to_be_visible()
    assert await page.evaluate('window.claiTestRendered') == [0]


async def test_opening_a_session_that_resolves_to_the_shown_one_ends_the_wait(page: Page, web_ui: WebUI) -> None:
    """A busy session opens as its fork; when that fork already shows, the click's wait ends with the answer."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    current = page.locator('.session.current .session-title')
    await expect(current).to_have_count(1)
    # The page keeps watching the session it started on and would show it at once, without opening it.
    started = await current.inner_text()
    clicked, clicked_id = (
        ('Browser Lines', web_ui.lines) if started != 'Browser Lines' else ('Browser Epsilon', web_ui.epsilon)
    )
    shown = 'Browser Beta'
    await sidebar.get_by_text(shown, exact=True).click()
    await expect(current).to_have_text(shown)
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)

    async def to_shown(route: Route) -> None:
        await route.fulfill(json={'id': web_ui.beta})

    await page.route(f'**/api/sessions/{clicked_id}/open', to_shown)
    async with page.expect_response(f'**/api/sessions/{clicked_id}/open'):
        await sidebar.get_by_text(clicked, exact=True).click()
    # Well before the 15 second fallback that ends a wait for a session that never shows.
    await expect(page.locator('.opening-overlay')).to_have_count(0, timeout=2_000)
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0, timeout=2_000)
    await expect(current).to_have_text(shown)


async def opened(page: Page, title: str) -> None:
    """Wait for the session picked to be the one shown, not only the row selected."""
    await expect(page.locator('.session.current .session-title')).to_have_text(title)
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)


async def send(page: Page, conversation: str, text: str) -> None:
    """Prompt a session that the page does not show, as another tab or the terminal would."""
    async with page.expect_response(f'**/api/sessions/{conversation}/input') as sent:
        await page.evaluate(
            """([id, token, text]) => fetch(`/api/sessions/${id}/input`, {
              method: 'POST', headers: {'x-pax-token': token, 'content-type': 'application/json'},
              body: JSON.stringify({text}),
            })""",
            [conversation, TOKEN, text],
        )
    assert (await sent.value).ok


async def test_sidebar_rows_keep_their_places(page: Page, web_ui: WebUI) -> None:
    """Activity, renames, and selection move no row: each keeps its height in the list, however far it is scrolled."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    await sidebar.get_by_role('button', name='Projects', exact=True).click()
    await expect(sidebar.get_by_text('Browser Epsilon', exact=True)).to_be_visible()
    await sidebar.get_by_text('Browser Beta', exact=True).click()
    await opened(page, 'Browser Beta')
    rows = sidebar.locator('.session')

    async def places() -> list[tuple[str, float]]:
        return await rows.evaluate_all(
            'rows => rows.map(row => [row.dataset.session, Math.round(row.getBoundingClientRect().top - row.closest(".projects").getBoundingClientRect().top + row.closest(".projects").scrollTop)])'
        )

    before = await places()
    # Projects are listed by name, whichever is current, and removed folders fold away last.
    assert [title for title in await sidebar.locator('.project-name').all_inner_texts()][-1] == 'Removed worktrees (1)'

    # A turn in a session not shown saves it, which used to move its row to the top.
    await send(page, web_ui.gamma, 'Activity elsewhere')
    gamma = sidebar.locator(f'.session[data-session="{web_ui.gamma}"]')
    await expect(gamma).to_have_class(re.compile(r'\bunread\b'))
    assert await places() == before

    response = await page.evaluate(
        """([id, token]) => fetch(`/api/sessions/${id}/rename`, {
          method: 'POST', headers: {'x-pax-token': token, 'content-type': 'application/json'},
          body: JSON.stringify({title: 'Browser Delta renamed'}),
        }).then(response => response.status)""",
        [web_ui.delta, TOKEN],
    )
    assert response == 204
    await expect(sidebar.get_by_text('Browser Delta renamed', exact=True)).to_be_visible()
    assert await places() == before

    await sidebar.get_by_text('Browser Alpha', exact=True).click()
    await opened(page, 'Browser Alpha')
    assert await places() == before
    # Opening the unread session marks it read.
    await gamma.locator('.session-main').click()
    await opened(page, 'Browser Gamma')
    await expect(gamma).not_to_have_class(re.compile(r'\bunread\b'))
    assert await places() == before

    # Recent lists every project's sessions newest created first.
    await sidebar.get_by_role('button', name='Recent', exact=True).click()
    created = [web_ui.removed, web_ui.busy, web_ui.epsilon, web_ui.delta, web_ui.gamma, web_ui.lines]
    listed = [conversation for conversation, _ in await places() if conversation in created]
    assert listed == [web_ui.busy, web_ui.epsilon, web_ui.delta, web_ui.gamma, web_ui.lines], (
        'the removed one is folded away'
    )
    await page.evaluate(
        """([id, token]) => fetch(`/api/sessions/${id}/rename`, {
          method: 'POST', headers: {'x-pax-token': token, 'content-type': 'application/json'},
          body: JSON.stringify({title: 'Browser Delta'}),
        })""",
        [web_ui.delta, TOKEN],
    )
    await expect(sidebar.get_by_text('Browser Delta', exact=True)).to_be_visible()
    await sidebar.get_by_role('button', name='Recent', exact=True).click()
    await expect(sidebar.get_by_role('button', name='Projects', exact=True)).to_have_attribute('aria-pressed', 'true')


async def test_a_session_another_clai_runs_shows_a_ring(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    row = sidebar.locator(f'.session[data-session="{web_ui.busy}"]')
    ring = row.locator('.state.busy')
    await expect(ring).to_have_attribute('title', f'Running in Pax pid {os.getppid()}')
    await expect(row.locator('.spinner')).to_have_count(0)
    # It is running, so the attention view lists it, and the archived view does not.
    await sidebar.get_by_role('button', name=re.compile('^Attention')).click()
    await expect(row).to_be_visible()
    await expect(sidebar.locator('.session').filter(has_text='Browser Beta')).to_have_count(0)
    search = sidebar.get_by_role('textbox', name='Search sessions', exact=True)
    await search.fill('nothing is called this')
    await expect(sidebar.get_by_text('No matching sessions', exact=True)).to_be_visible()
    await search.fill('')
    await sidebar.get_by_role('button', name='Archived', exact=True).click()
    await expect(row).to_have_count(0)
    await sidebar.get_by_role('button', name='Projects', exact=True).click()
    await expect(row).to_be_visible()


async def test_removed_worktrees_fold_away(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    bucket = sidebar.get_by_role('button', name='Removed worktrees (1)', exact=True)
    await expect(bucket).to_have_attribute('aria-expanded', 'false')
    removed = sidebar.get_by_text('Browser Removed', exact=True)
    await expect(removed).to_have_count(0)
    await bucket.click()
    await expect(removed).to_be_visible()
    # What is opened or folded is kept across reloads.
    await page.reload()
    await expect(removed).to_be_visible()
    await bucket.click()
    await expect(removed).to_have_count(0)


async def test_sidebar_keyboard(page: Page, web_ui: WebUI) -> None:
    """Search moves to its results with Down and opens the first with Enter; the arrows move between rows."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    search = sidebar.get_by_role('textbox', name='Search sessions', exact=True)
    await search.fill('Browser Gamma')
    gamma = sidebar.locator(f'.session[data-session="{web_ui.gamma}"] .session-main')
    await expect(sidebar.locator('.session')).to_have_count(1)
    await expect(gamma).to_be_visible()
    await search.press('ArrowDown')
    await expect(gamma).to_be_focused()
    # Up goes back through the project's heading to the search.
    await page.keyboard.press('ArrowUp')
    gamma_project = sidebar.locator('.project', has=page.locator(f'[data-session="{web_ui.gamma}"]'))
    await expect(gamma_project.locator('.project-title')).to_be_focused()
    await page.keyboard.press('ArrowUp')
    await expect(search).to_be_focused()
    await search.fill('Browser Lines')
    lines = sidebar.locator(f'.session[data-session="{web_ui.lines}"] .session-main')
    await expect(sidebar.locator('.session')).to_have_count(1)
    await expect(lines).to_be_visible()
    await search.press('Enter')
    await opened(page, 'Browser Lines')
    # Enter right after typing opens the first result for what was typed, not for the search before.
    await search.fill('Browser Epsilon')
    await search.press('Enter')
    await opened(page, 'Browser Epsilon')
    # So does Enter typed while the list shows no match at all.
    await search.fill('no such session anywhere')
    await expect(sidebar.locator('.session')).to_have_count(0)
    await search.fill('Browser Gamma')
    await search.press('Enter')
    await opened(page, 'Browser Gamma')
    await search.fill('Browser Lines')
    await expect(sidebar.locator('.session')).to_have_count(1)
    await search.fill('')
    await expect(sidebar.get_by_text('Browser Alpha', exact=True)).to_be_visible()
    await lines.focus()
    await page.keyboard.press('ArrowDown')
    await expect(lines).not_to_be_focused()
    await page.keyboard.press('ArrowUp')
    await expect(lines).to_be_focused()
    # Left moves to the project's heading, which Left folds and Right opens again.
    await page.keyboard.press('ArrowLeft')
    heading = sidebar.locator('.project-title:has(.project-name:text-is("lines"))')
    await expect(heading).to_be_focused()
    await page.keyboard.press('ArrowLeft')
    await expect(heading).to_have_attribute('aria-expanded', 'false')
    await page.keyboard.press('ArrowRight')
    await expect(heading).to_have_attribute('aria-expanded', 'true')


@pytest.mark.parametrize(
    'cache',
    [
        pytest.param('{"projects": []}', id='object'),
        pytest.param('[{}]', id='project'),
        pytest.param('[{"key": "k", "name": "n", "worktrees": [{"label": "b", "sessions": [{}, {}]}]}]', id='sessions'),
    ],
)
async def test_sidebar_ignores_saved_state_of_another_shape(page: Page, web_ui: WebUI, cache: str) -> None:
    """A cached list, view, or folding of the wrong shape, as another version might leave, does not break the page."""
    await page.add_init_script(f"""
      localStorage.setItem('pax-sidebar-cache', {json.dumps(cache)});
      localStorage.setItem('pax-sidebar-view', JSON.stringify('nonsense'));
      localStorage.setItem('pax-sidebar-collapsed', JSON.stringify([1, 2]));
    """)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    await expect(sidebar.get_by_role('button', name='Projects', exact=True)).to_have_attribute('aria-pressed', 'true')
    await expect(sidebar.get_by_text('Browser Alpha', exact=True)).to_be_visible()


async def test_the_sidebar_forgets_the_folding_of_projects_it_no_longer_lists(page: Page, web_ui: WebUI) -> None:
    listed = (await (await page.request.get(f'{web_ui.url}/api/sessions', headers={HEADER: TOKEN})).json())[0]['key']
    kept = json.dumps({listed: True}, separators=(',', ':'))
    await page.add_init_script(
        f"localStorage.setItem('pax-sidebar-collapsed', JSON.stringify({{...{kept}, '/gone/project': true}}))"
    )
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await expect(page.locator('.sidebar').get_by_text('Browser Alpha', exact=True)).to_be_visible()
    await page.wait_for_function(f"() => localStorage.getItem('pax-sidebar-collapsed') === {json.dumps(kept)}")


async def test_an_empty_model_menu_says_how_to_add_one(page: Page, web_ui: WebUI) -> None:
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await page.get_by_title('Choose a saved model').click()
    await expect(page.locator('.model-menu')).to_have_text('No saved models. Enter /model to add one.')


async def test_storage_that_refuses_the_move_keeps_its_state_and_the_page_starts(page: Page, web_ui: WebUI) -> None:
    """Full or blocked storage leaves the `clai-*` key where it is instead of stopping the page from loading."""
    await page.add_init_script("""
      localStorage.setItem('clai-probe', 'old');
      const setItem = Storage.prototype.setItem;
      Storage.prototype.setItem = function (key, value) {
        if (key === 'pax-probe') throw new DOMException('full', 'QuotaExceededError');
        return setItem.call(this, key, value);
      };
    """)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await expect(page.locator('.sidebar').get_by_text('Browser Alpha', exact=True)).to_be_visible()
    assert await page.evaluate("() => localStorage.getItem('clai-probe')") == 'old'


async def test_page_state_saved_under_former_names_moves_to_pax_names(page: Page, web_ui: WebUI) -> None:
    """What a page from before the `pax` name kept under `clai-*` keys is read under `pax-*` ones, never over them."""
    await page.add_init_script("""
      for (const storage of [localStorage, sessionStorage]) {
        storage.setItem('clai-probe', 'old');
        storage.setItem('clai-kept', 'old');
        storage.setItem('pax-kept', 'new');
      }
    """)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    keys = ['pax-probe', 'clai-probe', 'pax-kept', 'clai-kept']
    for storage in ('localStorage', 'sessionStorage'):
        stored = await page.evaluate(f'(keys) => keys.map((key) => {storage}.getItem(key))', keys)
        assert stored == ['old', None, 'new', None], storage


def git(*args: str) -> str:
    return subprocess.run(['git', *args], check=True, capture_output=True, text=True).stdout.strip()


async def stay(workspace: str) -> None:
    """A session's relocation that `pax --web` wires, which this test never reaches; only the dialog depends on it."""


async def test_home_folders_show_as_tilde_on_every_platform(page: Page, web_ui: WebUI, tmp_path: Path) -> None:
    """New session shortens a Windows or Linux home folder to `~`, as it does a macOS one."""

    def project(root: str) -> dict[str, object]:
        name = root.replace('\\', '/').rsplit('/', 1)[-1]
        worktree: dict[str, object] = {'root': root, 'label': name, 'current': False, 'missing': False, 'sessions': []}
        return {'key': root, 'folder': root, 'name': name, 'current': False, 'worktrees': [worktree]}

    projects = [project('C:\\Users\\ada\\code\\app'), project('/home/ada/code/site'), project('/Users/ada/code/web')]

    async def listed(route: Route) -> None:
        await route.fulfill(json=projects)

    (tmp_path / 'plain').mkdir()
    opened = await page.request.post(
        f'{web_ui.url}/api/sessions/new', headers={HEADER: TOKEN}, data={'workspace': str(tmp_path / 'plain')}
    )
    assert opened.ok, await opened.text()
    # As under `pax --web`, so New session asks where.
    sessions = web_ui.fleet.runtimes['plain'].sessions
    sessions.relocate = stay
    try:
        await page.route(re.compile(r'/api/sessions\?include_worktrees=true$'), listed)
        await page.goto(f'{web_ui.url}/?token={TOKEN}')
        await page.locator('.sidebar').get_by_role('button', name='New session').click()
        dialog = page.get_by_role('dialog', name='New session')
        await expect(dialog.get_by_text('~\\code\\app', exact=True)).to_be_visible()
        await expect(dialog.get_by_text('~/code/site', exact=True)).to_be_visible()
        await expect(dialog.get_by_text('~/code/web', exact=True)).to_be_visible()
    finally:
        sessions.relocate = None


async def _saved_session(page: Page, web_ui: WebUI, folder: Path, title: str, messages: list[ModelMessage]) -> str:
    """Start a session in `folder`, a new one, saved with `messages` and titled `title`; its conversation ID."""
    folder.mkdir()
    opened = await page.request.post(
        f'{web_ui.url}/api/sessions/new', headers={HEADER: TOKEN}, data={'workspace': str(folder)}
    )
    assert opened.ok, await opened.text()
    conversation: str = (await opened.json())['id']
    web_ui.fleet.portal.call(web_ui.fleet.runtimes[folder.name].session.commit_messages, messages)
    renamed = await page.request.post(
        f'{web_ui.url}/api/sessions/{conversation}/rename', headers={HEADER: TOKEN}, data={'title': title}
    )
    assert renamed.ok, await renamed.text()
    return conversation


async def test_a_windows_path_names_its_file(page: Page, web_ui: WebUI, tmp_path: Path) -> None:
    """A tool card names the file of a Windows path, split at its backslashes."""
    read: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Read app.py')]),
        ModelResponse(parts=[ToolCallPart('read_file', {'path': 'C:\\Users\\ada\\code\\app.py'}, 'read-1')]),
        ModelRequest(parts=[ToolReturnPart('read_file', 'print("app")', 'read-1')]),
    ]
    await _saved_session(page, web_ui, tmp_path / 'windows', 'Browser Windows', read)
    # The page starts on the last session opened.
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await expect(page.get_by_role('button', name='Read app.py')).to_be_visible()


ODD_ID = 'odd ?%#id'
"""An ID with each character that would end or change a path segment unless encoded, except `/`."""


async def test_an_id_with_reserved_characters_reaches_its_route(page: Page, web_ui: WebUI) -> None:
    """Each path segment is encoded, so the server's route for a session gets its whole ID."""

    async def listed(route: Route) -> None:
        response = await route.fetch()
        projects = await response.json()
        sessions = next(tree['sessions'] for project in projects for tree in project['worktrees'] if tree['sessions'])
        sessions.append({**sessions[0], 'id': ODD_ID, 'title': 'Browser Odd', 'current': False, 'openable': False})
        await route.fulfill(response=response, json=projects)

    await page.route(re.compile(r'/api/sessions\?q='), listed)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    async with page.expect_response(lambda response: '/api/sessions/odd' in response.url) as answered:
        await page.locator('.sidebar').get_by_text('Browser Odd', exact=True).click()
    response = await answered.value
    assert response.url.endswith('/api/sessions/odd%20%3F%25%23id')
    assert await response.json() == {'detail': f'No saved session: {ODD_ID}'}


async def test_new_session_checks_out_a_new_worktree(page: Page, web_ui: WebUI, tmp_path: Path) -> None:
    repo = (tmp_path / 'repo').resolve()
    git('init', '-b', 'main', str(repo))
    git(
        '-C',
        str(repo),
        '-c',
        'user.name=Test',
        '-c',
        'user.email=test@example.com',
        'commit',
        '--allow-empty',
        '-m',
        'init',
    )
    opened = await page.request.post(
        f'{web_ui.url}/api/sessions/new', headers={HEADER: TOKEN}, data={'workspace': str(repo)}
    )
    assert opened.ok, await opened.text()
    root = repo / '.worktrees' / 'feature-x'
    # As under `pax --web`, so New session asks where; the fixture's sessions stay where they are.
    runtimes = web_ui.fleet.runtimes
    runtimes['repo'].sessions.relocate = stay
    try:
        await page.goto(f'{web_ui.url}/?token={TOKEN}')
        sidebar = page.locator('.sidebar')
        dialog = page.get_by_role('dialog', name='New session')
        new_worktree = dialog.get_by_role('listbox').get_by_role('button', name='New worktree of repo…')
        # The project's row, not one of its worktrees' rows, which are named `repo · BRANCH`.
        project = dialog.get_by_role('option', name=re.compile(r'^repo(?! ·)\b'))
        await sidebar.get_by_role('button', name='New session').click()
        await expect(project).to_be_visible()
        # A project of one checkout has nothing to unfold.
        await expect(dialog.get_by_role('button', name='Show the worktrees of repo')).to_have_count(0)
        await project.hover()
        await new_worktree.click()
        await dialog.get_by_label('Branch of the new worktree of repo').fill('feature-x')
        await dialog.get_by_label('Base').fill('main')
        # A session that fails to start leaves the worktree made, and trying again starts one in it.
        # Esc while the request runs keeps the form, as the disabled Back button does.
        release = asyncio.Event()

        async def busy(route: Route) -> None:
            await release.wait()
            await route.fulfill(status=409, json={'detail': 'Busy'})

        await page.route('**/api/sessions/new', busy)
        await dialog.get_by_role('button', name='Create and start').click()
        await expect(dialog.get_by_role('button', name='Back')).to_be_disabled()
        await page.keyboard.press('Escape')
        await expect(dialog.get_by_label('Base')).to_be_visible()
        release.set()
        await expect(dialog.get_by_role('alert')).to_have_text('Busy')
        await page.unroute('**/api/sessions/new')
        await dialog.get_by_role('button', name='Create and start').click()
        await expect(dialog).to_have_count(0)
        await expect(page.locator(f'.workspace[title="{root}"]')).to_be_visible()
        assert git('-C', str(root), 'branch', '--show-current') == 'feature-x'
        # The next dialog lists the project once, folded, and its chevron or → unfolds its worktrees, ← folds them.
        runtimes['feature-x'].sessions.relocate = stay
        await page.reload()
        await sidebar.get_by_role('button', name='New session').click()
        await expect(project).to_be_visible()
        feature = dialog.get_by_role('option', name='repo · feature-x')
        await expect(feature).to_have_count(0)
        await dialog.get_by_role('button', name='Show the worktrees of repo').click()
        await expect(feature).to_be_visible()
        await expect(dialog.get_by_role('option', name='repo · main')).to_be_visible()
        await dialog.get_by_role('listbox').focus()
        await expect(project).to_have_attribute('aria-selected', 'true')
        # On a worktree, ← goes up to its project; on the project, it folds them, and the cursor stays put.
        await page.keyboard.press('ArrowDown')
        await expect(project).to_have_attribute('aria-selected', 'false')
        await page.keyboard.press('ArrowLeft')
        await expect(project).to_have_attribute('aria-selected', 'true')
        await expect(feature).to_be_visible()
        await page.keyboard.press('ArrowLeft')
        await expect(feature).to_have_count(0)
        await page.keyboard.press('ArrowRight')
        await expect(feature).to_be_visible()
        await expect(project).to_have_attribute('aria-selected', 'true')
        await expect(project).to_have_accessible_name('repo, 2 worktrees shown, current')
        # On an unfolded project, → steps into its first worktree: the current one, listed first.
        await page.keyboard.press('ArrowRight')
        await expect(feature).to_have_attribute('aria-selected', 'true')
        await expect(feature).to_have_accessible_name('repo · feature-x, current')
        await page.keyboard.press('ArrowLeft')
        await expect(project).to_have_attribute('aria-selected', 'true')
        # It offers no worktree of a folder outside Git, and refuses the same branch inline.
        alpha = dialog.locator('.dialog-option-row').filter(has=page.get_by_role('option', name='alpha'))
        await alpha.hover()
        await expect(alpha.get_by_role('button', name=re.compile('^New worktree'))).to_have_count(0)
        await project.hover()
        await new_worktree.click()
        # Esc goes back to the list, and Esc there closes the dialog.
        await page.keyboard.press('Escape')
        await expect(dialog.get_by_label('Another directory')).to_be_visible()
        await new_worktree.click()
        await dialog.get_by_label('Branch of the new worktree of repo').fill('feature-x')
        await dialog.get_by_role('button', name='Create and start').click()
        await expect(dialog.get_by_role('alert')).to_have_text(
            'Cannot create worktree: branch feature-x already exists. Pick another name.'
        )
        # A typed path lists its repository with the worktrees unfolded.
        await dialog.get_by_role('button', name='Back').click()
        await dialog.get_by_label('Another directory').fill(str(repo))
        await expect(feature).to_be_visible()
        await dialog.get_by_role('button', name='Hide the worktrees of repo').click()
        await expect(feature).to_have_count(0)
    finally:
        for name in ('repo', 'feature-x'):
            if name in runtimes:
                runtimes[name].sessions.relocate = None


async def test_new_worktree_is_of_the_row_chosen_not_the_last_one_hovered(
    page: Page, web_ui: WebUI, tmp_path: Path
) -> None:
    """Moving the pointer from a row to New worktree… crosses other rows, which must not change whose worktree it makes."""
    names = ('north', 'south')
    for name in names:
        repo = (tmp_path / name).resolve()
        git('init', '-b', 'main', str(repo))
        git(
            '-C',
            str(repo),
            '-c',
            'user.name=Test',
            '-c',
            'user.email=test@example.com',
            'commit',
            '--allow-empty',
            '-m',
            'init',
        )
        opened = await page.request.post(
            f'{web_ui.url}/api/sessions/new', headers={HEADER: TOKEN}, data={'workspace': str(repo)}
        )
        assert opened.ok, await opened.text()
        # Saved, so New session lists the folder even when another one is current.
        web_ui.fleet.portal.call(web_ui.fleet.runtimes[name].session.commit_messages, list[ModelMessage]())
        renamed = await page.request.post(
            f'{web_ui.url}/api/sessions/{(await opened.json())["id"]}/rename',
            headers={HEADER: TOKEN},
            data={'title': f'Browser {name.title()}'},
        )
        assert renamed.ok, await renamed.text()
    # A worktree of `north` with the newest session of that repository, which the sidebar lists before `north` itself.
    side = (tmp_path / 'north' / '.worktrees' / 'side').resolve()
    git('-C', str(tmp_path / 'north'), 'worktree', 'add', '-b', 'side', str(side))
    opened = await page.request.post(
        f'{web_ui.url}/api/sessions/new', headers={HEADER: TOKEN}, data={'workspace': str(side)}
    )
    assert opened.ok, await opened.text()
    web_ui.fleet.portal.call(web_ui.fleet.runtimes['side'].session.commit_messages, list[ModelMessage]())
    # The page starts on the last session opened: one in a folder outside Git, so the list's cursor starts on a row
    # without New worktree….
    (tmp_path / 'plain').mkdir()
    opened = await page.request.post(
        f'{web_ui.url}/api/sessions/new', headers={HEADER: TOKEN}, data={'workspace': str(tmp_path / 'plain')}
    )
    assert opened.ok, await opened.text()
    runtimes = web_ui.fleet.runtimes
    for name in ('plain', *names):
        runtimes[name].sessions.relocate = stay
    try:
        await page.goto(f'{web_ui.url}/?token={TOKEN}')
        dialog = page.get_by_role('dialog', name='New session')
        await page.locator('.sidebar').get_by_role('button', name='New session').click()
        rows = {name: dialog.get_by_role('option', name=name) for name in names}
        tops: dict[str, float] = {}
        for name, row in rows.items():
            await expect(row).to_be_visible()
            box = await row.bounding_box()
            assert box is not None
            tops[name] = box['y']
        # A project other than the current one starts in its main checkout.
        await expect(rows['north']).to_have_attribute('title', str((tmp_path / 'north').resolve()))
        # The pointer goes straight down from the upper row, across the lower one, to the dialog's buttons.
        chosen, crossed = sorted(names, key=tops.__getitem__)
        await rows[chosen].hover()
        cancel = await dialog.get_by_role('button', name='Cancel').bounding_box()
        assert cancel is not None
        await page.mouse.move(cancel['x'] + cancel['width'] / 2, cancel['y'] + cancel['height'] / 2, steps=40)
        # Crossing a row leaves the cursor, which the buttons below act on, where it was: on `plain`, outside Git.
        await expect(rows[crossed]).not_to_have_attribute('aria-selected', 'true')
        below = dialog.locator('.dialog-actions')
        await expect(below.get_by_role('button', name=re.compile('^New worktree'))).to_have_count(0)
        await dialog.get_by_role('button', name=f'New worktree of {chosen}…').click(timeout=2_000)
        await expect(dialog.get_by_label(f'Branch of the new worktree of {chosen}')).to_be_visible()
        await expect(dialog.get_by_label(f'Branch of the new worktree of {crossed}')).to_have_count(0)
        # From the keyboard, the button below makes a worktree of the row the arrow keys select.
        await page.keyboard.press('Escape')
        await dialog.get_by_role('listbox').focus()
        for _ in range(await dialog.get_by_role('option').count()):
            if await rows[crossed].get_attribute('aria-selected') == 'true':
                break
            await page.keyboard.press('ArrowDown')
        await expect(rows[crossed]).to_have_attribute('aria-selected', 'true')
        await below.get_by_role('button', name=f'New worktree of {crossed}…').click()
        await expect(dialog.get_by_label(f'Branch of the new worktree of {crossed}')).to_be_visible()
    finally:
        for name in ('plain', *names):
            runtimes[name].sessions.relocate = None


async def _saved_drafts(page: Page) -> dict[str, str]:
    return await page.evaluate(
        """() => {
            const drafts = {};
            for (let i = 0; i < localStorage.length; i++) {
                const key = localStorage.key(i);
                if (!key?.startsWith('pax-draft:')) continue;
                try {
                    const parsed = JSON.parse(localStorage.getItem(key) ?? '');
                    if (parsed && typeof parsed.text === 'string') drafts[key.slice('pax-draft:'.length)] = parsed.text;
                } catch {}
            }
            return drafts;
        }"""
    )


async def _expect_no_saved_drafts(page: Page) -> None:
    """Wait until no draft is saved: an accepted send clears its draft just after the server replies."""
    await page.wait_for_function("() => !Object.keys(localStorage).some((key) => key.startsWith('pax-draft:'))")


async def _seed_drafts(page: Page, entries: list[tuple[str, str, int]]) -> None:
    """Store drafts edited `at` milliseconds after a minute ago."""
    await page.evaluate(
        """entries => {
            const base = Date.now() - 60_000;
            for (const [id, text, at] of entries) {
                localStorage.setItem(`pax-draft:${id}`, JSON.stringify({ at: base + at, text }));
            }
        }""",
        entries,
    )


async def _send_draft(page: Page, session_id: str, text: str, *, fill: bool = False) -> None:
    composer = page.get_by_role('combobox', name='Message Pax')
    if fill:
        await composer.fill(text)
    async with page.expect_response(f'**/api/sessions/{session_id}/input') as sent:
        await composer.press('Enter')
    assert (await sent.value).ok
    await expect(composer).to_have_value('')
    await expect(page.locator('.user-bubble').filter(has_text=text).last).to_be_visible()
    await expect(page.locator('.topbar-status .activity')).to_have_text('ready')


async def test_text_drafts_survive_reload_and_reopen(page: Page, web_ui: WebUI) -> None:
    """Unsent text drafts stay isolated per session across reloads and reopening the address."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Gamma')
    composer = page.get_by_role('combobox', name='Message Pax')
    await composer.fill('  Gamma unsent\nsecond line  ')
    await open_session(page, 'Browser Beta')
    await expect(composer).to_have_value('')
    await composer.fill('Beta draft')

    await page.reload()
    await expect(composer).to_have_value('Beta draft')
    await open_session(page, 'Browser Gamma')
    await expect(composer).to_have_value('  Gamma unsent\nsecond line  ')

    context = page.context
    await page.close()
    reopened = await context.new_page()
    await reopened.goto(f'{web_ui.url}/?token={TOKEN}')
    reopened_composer = reopened.get_by_role('combobox', name='Message Pax')
    await expect(reopened_composer).to_have_value('  Gamma unsent\nsecond line  ')

    # Clearing one session's draft removes only its saved entry.
    await reopened_composer.fill('')
    assert await _saved_drafts(reopened) == {web_ui.beta: 'Beta draft'}
    await reopened.reload()
    await expect(reopened_composer).to_have_value('')
    await open_session(reopened, 'Browser Beta')
    await expect(reopened_composer).to_have_value('Beta draft')


async def test_sent_draft_clears_only_after_ack_and_preserves_newer_edits(page: Page, web_ui: WebUI) -> None:
    """Persisted drafts survive reload while a send is pending, protect newer edits on failure, and clear on ack."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Beta')
    composer = page.get_by_role('combobox', name='Message Pax')
    await composer.fill('in-flight draft')

    # 1. Reloading while the send request is still pending restores the unacknowledged draft.
    hold_abort = asyncio.Event()

    async def stall(route: Route) -> None:
        await hold_abort.wait()
        with contextlib.suppress(PlaywrightError):
            await route.abort()

    await page.route(f'**/api/sessions/{web_ui.beta}/input', stall)
    try:
        async with page.expect_request(f'**/api/sessions/{web_ui.beta}/input'):
            await composer.press('Enter')
        await expect(composer).to_have_value('')
        assert await _saved_drafts(page) == {web_ui.beta: 'in-flight draft'}
        await page.reload()
    finally:
        hold_abort.set()
        await page.unroute(f'**/api/sessions/{web_ui.beta}/input', stall)
    await expect(composer).to_have_value('in-flight draft')

    # 2. Editing while a send is pending keeps the newer draft even if the older request fails with 503.
    release_error = asyncio.Event()

    async def hold_then_reject(route: Route) -> None:
        await release_error.wait()
        await route.fulfill(status=503, json={'detail': 'Rejected'})

    await page.route(f'**/api/sessions/{web_ui.beta}/input', hold_then_reject)
    try:
        async with page.expect_request(f'**/api/sessions/{web_ui.beta}/input'):
            await composer.press('Enter')
        await expect(composer).to_have_value('')
        await composer.fill('newer draft while waiting')
        async with page.expect_response(f'**/api/sessions/{web_ui.beta}/input'):
            release_error.set()
    finally:
        release_error.set()
        await page.unroute(f'**/api/sessions/{web_ui.beta}/input', hold_then_reject)
    await expect(composer).to_have_value('newer draft while waiting')
    await page.reload()
    await expect(composer).to_have_value('newer draft while waiting')

    # 3. A failed send with no newer edit restores the draft; an accepted send clears it.
    async def reject_once(route: Route) -> None:
        await route.fulfill(status=503, json={'detail': 'Rejected'})

    await page.route(f'**/api/sessions/{web_ui.beta}/input', reject_once)
    try:
        async with page.expect_response(f'**/api/sessions/{web_ui.beta}/input'):
            await composer.press('Enter')
    finally:
        await page.unroute(f'**/api/sessions/{web_ui.beta}/input', reject_once)
    await expect(composer).to_have_value('newer draft while waiting')
    await page.reload()
    await expect(composer).to_have_value('newer draft while waiting')

    # 4. Editing while a send is pending keeps the newer draft even after the server accepts the earlier request.
    release_ack = asyncio.Event()

    async def hold_then_continue(route: Route) -> None:
        await release_ack.wait()
        await route.continue_()

    await page.route(f'**/api/sessions/{web_ui.beta}/input', hold_then_continue)
    try:
        async with page.expect_request(f'**/api/sessions/{web_ui.beta}/input'):
            await composer.press('Enter')
        await expect(composer).to_have_value('')
        await composer.fill('newer draft surviving ack')
        async with page.expect_response(f'**/api/sessions/{web_ui.beta}/input') as acked:
            release_ack.set()
        assert (await acked.value).ok
    finally:
        release_ack.set()
        await page.unroute(f'**/api/sessions/{web_ui.beta}/input', hold_then_continue)
    await expect(page.locator('.topbar-status .activity')).to_have_text('ready')
    await expect(composer).to_have_value('newer draft surviving ack')
    assert await _saved_drafts(page) == {web_ui.beta: 'newer draft surviving ack'}
    await page.reload()
    await expect(composer).to_have_value('newer draft surviving ack')

    # 5. An accepted send with no newer edit clears the saved draft.
    await _send_draft(page, web_ui.beta, 'newer draft surviving ack')
    await _expect_no_saved_drafts(page)
    await page.reload()
    await expect(composer).to_have_value('')


async def test_text_drafts_evict_oldest_beyond_limit(page: Page, web_ui: WebUI) -> None:
    """Saved drafts stay bounded to the 50 most recently edited sessions."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Beta')
    seeded = [
        ('seed-0', 'oldest', 1),
        (web_ui.gamma, 'gamma old', 2),
        *[(f'seed-{i}', f'draft {i}', i + 1) for i in range(2, 50)],
    ]
    await _seed_drafts(page, seeded)
    await page.reload()

    await open_session(page, 'Browser Gamma')
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_have_value('gamma old')
    await composer.fill('gamma refreshed')

    await open_session(page, 'Browser Beta')
    await composer.fill('beta newest')

    saved = await _saved_drafts(page)
    assert len(saved) == 50
    assert 'seed-0' not in saved
    assert saved[web_ui.gamma] == 'gamma refreshed'
    assert saved[web_ui.beta] == 'beta newest'


async def test_an_evicted_draft_is_gone_from_the_page_too(page: Page, web_ui: WebUI) -> None:
    """The page's drafts are bounded as saved ones are, so a session whose draft was evicted opens empty."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Beta')
    await _seed_drafts(
        page, [(web_ui.gamma, 'gamma oldest', 1), *[(f'seed-{i}', f'draft {i}', i) for i in range(2, 51)]]
    )
    await page.reload()

    await open_session(page, 'Browser Beta')
    composer = page.get_by_role('combobox', name='Message Pax')
    await composer.fill('beta newest')
    await open_session(page, 'Browser Gamma')
    await expect(composer).to_have_value('')
    assert web_ui.gamma not in await _saved_drafts(page)


async def test_a_pending_send_outlasts_edits_to_more_drafts_than_are_kept(
    page: Page, web_ui: WebUI, tmp_path: Path
) -> None:
    """A send's draft comes back when the send fails, after edits to more than `DRAFT_LIMIT` other drafts meanwhile."""
    conversation = await _saved_session(page, web_ui, tmp_path / 'drafts', 'Browser Drafts', [])
    # The conversation each `/new` replaced, by the one it started.
    await page.add_init_script("""
      window.replaced = {};
      const OriginalWebSocket = window.WebSocket;
      window.WebSocket = class extends OriginalWebSocket {
        constructor(...args) {
          super(...args);
          this.addEventListener('message', (event) => {
            const message = JSON.parse(event.data);
            if (message.type === 'snapshot' && message.replaces) window.replaced[message.replaces] = message.session.id;
          });
        }
      };
    """)
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Beta')
    composer = page.get_by_role('combobox', name='Message Pax')
    await composer.fill('beta pending')
    release = asyncio.Event()

    async def hold_then_reject(route: Route) -> None:
        await release.wait()
        with contextlib.suppress(PlaywrightError):
            await route.fulfill(status=503, json={'detail': 'Rejected'})

    sent = f'**/api/sessions/{web_ui.beta}/input'
    await page.route(sent, hold_then_reject)
    try:
        async with page.expect_request(sent):
            await composer.press('Enter')
        await expect(composer).to_have_value('')
        await open_session(page, 'Browser Drafts')
        await composer.fill('drafts')
        # Each `/new` shows a new conversation, whose draft is another.
        for number in range(51):
            status = await page.evaluate(
                """([id, token]) => fetch(`/api/sessions/${id}/input`, {
                  method: 'POST', headers: {'x-pax-token': token, 'content-type': 'application/json'},
                  body: JSON.stringify({text: '/new'}),
                }).then((response) => response.status)""",
                [conversation, TOKEN],
            )
            assert status == 200
            started = await page.wait_for_function('id => window.replaced[id]', arg=conversation)
            conversation = await started.json_value()
            await expect(composer).to_have_value('')
            await composer.fill(f'draft {number}')
        await open_session(page, 'Browser Beta')
        await expect(composer).to_have_value('')
        async with page.expect_response(sent):
            release.set()
    finally:
        release.set()
        await page.unroute(sent, hold_then_reject)
    await expect(composer).to_have_value('beta pending')


async def test_stale_and_deleted_session_drafts_are_removed(page: Page, web_ui: WebUI) -> None:
    """Drafts untouched for 30 days are dropped on load, and deleting a session drops its draft."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Beta')
    month = 30 * 24 * 60 * 60 * 1000
    hour = 60 * 60 * 1000
    # `stale` is already past 30 days; `expiring` passes them once the open tab's clock moves on an hour.
    await _seed_drafts(
        page, [('stale', 'abandoned', -month), ('expiring', 'old', hour - month), (web_ui.moved, 'moved draft', 0)]
    )
    await page.reload()
    await open_session(page, 'Browser Beta')
    assert await _saved_drafts(page) == {'expiring': 'old', web_ui.moved: 'moved draft'}
    await page.evaluate('hour => { const now = Date.now; Date.now = () => now() + 2 * hour }', hour)
    composer = page.get_by_role('combobox', name='Message Pax')
    await composer.fill('beta edit')
    await composer.fill('')
    assert await _saved_drafts(page) == {web_ui.moved: 'moved draft'}

    async def accept(dialog: Dialog) -> None:
        await dialog.accept()

    async def fake_delete(route: Route) -> None:
        if route.request.method == 'DELETE':
            await route.fulfill(status=204)
        else:
            await route.fallback()

    page.on('dialog', accept)
    await page.route(f'**/api/sessions/{web_ui.moved}', fake_delete)
    try:
        row = page.locator('.sidebar .session').filter(has=page.get_by_text('Browser Moved', exact=True))
        await row.hover()
        await row.get_by_role('button', name='Session actions').click()
        async with page.expect_response(f'**/api/sessions/{web_ui.moved}'):
            await row.get_by_role('menu').get_by_role('button', name='Delete').click()
        await _expect_no_saved_drafts(page)
    finally:
        page.remove_listener('dialog', accept)
        await page.unroute(f'**/api/sessions/{web_ui.moved}', fake_delete)


async def test_corrupt_draft_storage_is_ignored_while_healthy_drafts_persist(page: Page, web_ui: WebUI) -> None:
    """Corrupt saved drafts are ignored without losing healthy drafts or blocking subsequent saves."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Beta')
    await page.evaluate(
        """([betaId, gammaId]) => {
            localStorage.setItem(`pax-draft:${betaId}`, '{not json');
            localStorage.setItem('pax-draft:wrong', '{"wrong": 1}');
            localStorage.setItem('pax-draft:bad-types', '{"at": "bad", "text": 42}');
            localStorage.setItem(`pax-draft:${gammaId}`, JSON.stringify({ at: Date.now(), text: 'Gamma intact' }));
        }""",
        [web_ui.beta, web_ui.gamma],
    )
    await page.reload()

    await open_session(page, 'Browser Beta')
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_have_value('')
    await open_session(page, 'Browser Gamma')
    await expect(composer).to_have_value('Gamma intact')

    await open_session(page, 'Browser Beta')
    await composer.fill('Beta recovered')
    await page.reload()
    await open_session(page, 'Browser Beta')
    await expect(composer).to_have_value('Beta recovered')
    await open_session(page, 'Browser Gamma')
    await expect(composer).to_have_value('Gamma intact')
    assert await _saved_drafts(page) == {web_ui.beta: 'Beta recovered', web_ui.gamma: 'Gamma intact'}
    keys = await page.evaluate('() => Object.keys(localStorage)')
    assert not {'pax-draft:wrong', 'pax-draft:bad-types'} & set(keys), 'corrupt drafts are removed'


@pytest.mark.parametrize('block_reads', [False, True])
async def test_blocked_draft_storage_keeps_in_memory_editing_available(
    page: Page, web_ui: WebUI, block_reads: bool
) -> None:
    """Blocked `localStorage` reads and writes fall back silently to in-memory editing across session switches."""
    if block_reads:
        await page.add_init_script(
            """
            const getItem = Storage.prototype.getItem;
            const setItem = Storage.prototype.setItem;
            const removeItem = Storage.prototype.removeItem;
            window.__readDraft = (id) => getItem.call(localStorage, `pax-draft:${id}`);
            Object.defineProperty(Storage.prototype, 'length', {
                configurable: true,
                get() { throw new DOMException('Blocked', 'SecurityError'); },
            });
            Storage.prototype.key = function() {
                throw new DOMException('Blocked', 'SecurityError');
            };
            Storage.prototype.getItem = function(key) {
                if (key.startsWith('pax-draft:')) throw new DOMException('Blocked', 'SecurityError');
                return getItem.call(this, key);
            };
            Storage.prototype.setItem = function(key, value) {
                if (key.startsWith('pax-draft:')) throw new DOMException('Blocked', 'SecurityError');
                return setItem.call(this, key, value);
            };
            Storage.prototype.removeItem = function(key) {
                if (key.startsWith('pax-draft:')) throw new DOMException('Blocked', 'SecurityError');
                return removeItem.call(this, key);
            };
            """
        )
    else:
        await page.add_init_script(
            """
            const setItem = Storage.prototype.setItem;
            Storage.prototype.setItem = function(key, value) {
                if (key.startsWith('pax-draft:')) throw new DOMException('Full', 'QuotaExceededError');
                return setItem.call(this, key, value);
            };
            """
        )
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Beta')
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_have_value('')
    await composer.fill('in-memory only')
    if block_reads:
        assert await page.evaluate('(id) => window.__readDraft(id)', web_ui.beta) is None
    else:
        assert await _saved_drafts(page) == {}
    await open_session(page, 'Browser Gamma')
    await expect(composer).to_have_value('')
    await open_session(page, 'Browser Beta')
    await expect(composer).to_have_value('in-memory only')
    await composer.fill('')
    await expect(composer).to_have_value('')


async def test_text_drafts_respect_character_budget(page: Page, web_ui: WebUI) -> None:
    """Cumulative drafts over 200,000 chars evict older entries; one oversized draft stays in memory only."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Beta')
    oldest_draft = 'a' * 55_000
    older_draft = 'e' * 55_000
    gamma_draft = 'b' * 90_000
    await _seed_drafts(
        page, [('seed-oldest', oldest_draft, 1), ('seed-older', older_draft, 2), (web_ui.gamma, gamma_draft, 3)]
    )
    await page.reload()

    await open_session(page, 'Browser Beta')
    composer = page.get_by_role('combobox', name='Message Pax')
    beta_draft = 'c' * 60_000
    await composer.fill(beta_draft)
    saved = await _saved_drafts(page)
    assert saved == {web_ui.gamma: gamma_draft, web_ui.beta: beta_draft}
    assert sum(len(text) for text in saved.values()) <= 200_000

    # A single draft over the cap stays editable in memory without evicting Gamma or keeping stale Beta text.
    oversized = 'd' * 200_001
    await composer.fill(oversized)
    assert await _saved_drafts(page) == {web_ui.gamma: gamma_draft}
    await open_session(page, 'Browser Gamma')
    await expect(composer).to_have_value(gamma_draft)
    await open_session(page, 'Browser Beta')
    await expect(composer).to_have_value(oversized)


async def test_concurrent_tabs_preserve_each_others_drafts(page: Page, web_ui: WebUI) -> None:
    """Concurrent editing and sending across tabs must not overwrite another session's saved draft."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Gamma')
    second = await page.context.new_page()
    try:
        await second.goto(f'{web_ui.url}/?token={TOKEN}')
        await open_session(second, 'Browser Beta')

        tab1_composer = page.get_by_role('combobox', name='Message Pax')
        tab2_composer = second.get_by_role('combobox', name='Message Pax')
        await asyncio.gather(
            tab1_composer.fill('Gamma concurrent draft'),
            tab2_composer.fill('Beta concurrent draft'),
        )

        await asyncio.gather(page.reload(), second.reload())
        await open_session(page, 'Browser Gamma')
        await expect(tab1_composer).to_have_value('Gamma concurrent draft')
        await open_session(second, 'Browser Beta')
        await expect(tab2_composer).to_have_value('Beta concurrent draft')

        await _send_draft(second, web_ui.beta, 'Beta concurrent draft')

        await page.reload()
        await open_session(page, 'Browser Gamma')
        await expect(tab1_composer).to_have_value('Gamma concurrent draft')

        # Growing an existing draft in tab 2 keeps `localStorage.length` unchanged, so tab 1 must invalidate its
        # cached total via the `storage` event and prune overflow when its next edit exceeds the 200,000-char cap.
        await open_session(second, 'Browser Beta')
        await tab2_composer.fill('Beta baseline')
        await page.reload()
        await open_session(page, 'Browser Gamma')
        await expect(tab1_composer).to_have_value('Gamma concurrent draft')
        await page.evaluate(
            """() => {
                window.__sawStorage = new Promise(resolve => {
                    window.addEventListener('storage', () => resolve(true), { once: true });
                });
            }"""
        )
        await tab2_composer.fill('b' * 180_000)
        await page.evaluate('() => window.__sawStorage')
        gamma_large = 'g' * 30_000
        await tab1_composer.fill(gamma_large)
        assert await _saved_drafts(page) == {web_ui.gamma: gamma_large}

        # A send that fails after another tab cleared the same draft leaves it cleared in storage.
        await tab1_composer.fill('Gamma to clear')
        await second.reload()
        await open_session(second, 'Browser Gamma')
        await expect(tab2_composer).to_have_value('Gamma to clear')
        release = asyncio.Event()

        async def hold_then_reject(route: Route) -> None:
            await release.wait()
            await route.fulfill(status=503, json={'detail': 'Rejected'})

        await page.route(f'**/api/sessions/{web_ui.gamma}/input', hold_then_reject)
        try:
            async with page.expect_request(f'**/api/sessions/{web_ui.gamma}/input'):
                await tab1_composer.press('Enter')
            await tab2_composer.fill('')
            async with page.expect_response(f'**/api/sessions/{web_ui.gamma}/input'):
                release.set()
        finally:
            release.set()
            await page.unroute(f'**/api/sessions/{web_ui.gamma}/input', hold_then_reject)
        await expect(tab1_composer).to_have_value('Gamma to clear')
        assert web_ui.gamma not in await _saved_drafts(page)
    finally:
        await second.close()


async def test_prompt_recall_preserves_saved_draft_until_edited(page: Page, web_ui: WebUI) -> None:
    """Up recall keeps the saved draft until edited, exits on palette insert, and persists failed recalled sends."""
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Gamma')
    composer = page.get_by_role('combobox', name='Message Pax')

    # Create this test's own latest prompt so it never depends on earlier tests in the shared module fixture.
    anchor = 'Recall anchor prompt'
    await _send_draft(page, web_ui.gamma, anchor, fill=True)

    await composer.fill('unsent wip draft')
    await composer.press('ArrowUp')
    await expect(composer).to_have_value(anchor)
    assert await _saved_drafts(page) == {web_ui.gamma: 'unsent wip draft'}

    await page.reload()
    await expect(composer).to_have_value('unsent wip draft')

    # Inserting a command from the command palette during recall replaces the visible text and exits recall.
    await composer.press('ArrowUp')
    await expect(composer).to_have_value(anchor)
    await page.keyboard.press('ControlOrMeta+Shift+P')
    palette = page.get_by_role('dialog', name='Commands')
    search = palette.get_by_label('Search commands')
    await search.fill('model')
    await expect(palette.locator('#palette-model')).to_have_attribute('aria-selected', 'true')
    await search.press('Tab')
    await expect(palette).to_have_count(0)
    await expect(composer).to_have_value('/model ')
    assert await _saved_drafts(page) == {web_ui.gamma: '/model '}

    # Sending a recalled prompt over an existing draft that fails with 503 persists the retried prompt across reload.
    async def reject_503(route: Route) -> None:
        await route.fulfill(status=503, json={'detail': 'Rejected'})

    await composer.press('ArrowUp')
    await expect(composer).to_have_value(anchor)
    await page.route(f'**/api/sessions/{web_ui.gamma}/input', reject_503)
    try:
        async with page.expect_response(f'**/api/sessions/{web_ui.gamma}/input'):
            await composer.press('Enter')
    finally:
        await page.unroute(f'**/api/sessions/{web_ui.gamma}/input', reject_503)
    await expect(composer).to_have_value(anchor)
    assert await _saved_drafts(page) == {web_ui.gamma: anchor}
    await page.reload()
    await expect(composer).to_have_value(anchor)
    await _send_draft(page, web_ui.gamma, anchor)
    await _expect_no_saved_drafts(page)

    # Editing a recalled prompt turns it into the persisted draft.
    await composer.press('ArrowUp')
    await expect(composer).to_have_value(anchor)
    await composer.press('End')
    await page.keyboard.type(' edited')
    await expect(composer).to_have_value(f'{anchor} edited')
    await page.reload()
    await expect(composer).to_have_value(f'{anchor} edited')


async def _attach_images(page: Page, count: int, first: int = 0) -> None:
    """Drop `count` distinct PNGs, from the `first`th, on the composer and wait for their previews."""
    await page.get_by_role('combobox', name='Message Pax').evaluate(
        """async (area, [first, count]) => {
            const transfer = new DataTransfer();
            for (let i = first; i < first + count; i++) {
                const canvas = new OffscreenCanvas(4, 4);
                const context = canvas.getContext('2d');
                context.fillStyle = `rgb(${i}, 0, 0)`;
                context.fillRect(0, 0, 4, 4);
                const blob = await canvas.convertToBlob({ type: 'image/png' });
                transfer.items.add(new File([blob], `red-${i}.png`, { type: 'image/png' }));
            }
            area.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: transfer }));
        }""",
        [first, count],
    )
    await expect(page.get_by_role('button', name=re.compile(r'^Remove red-'))).to_have_count(count)


async def test_attached_images_close_their_bitmaps(page: Page, web_ui: WebUI) -> None:
    """A decoded image is closed even when it needs no redrawing."""
    await page.add_init_script(
        """{
            const create = window.createImageBitmap;
            window.claiTestBitmaps = [];
            window.createImageBitmap = async (...args) => {
                const bitmap = await create(...args);
                window.claiTestBitmaps.push(bitmap);
                return bitmap;
            };
        }"""
    )
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Beta')
    await _attach_images(page, 1)
    assert await page.evaluate('window.claiTestBitmaps.map(bitmap => bitmap.width)') == [0]
    await page.get_by_role('button', name='Remove red-0.png').click()


async def test_fetched_prompt_images_are_cached_within_a_bound(page: Page, web_ui: WebUI) -> None:
    """The page keeps the 32 most recently shown prompt images, fetching an evicted one again."""
    fetched: list[str] = []
    page.on(
        'request', lambda request: fetched.append(request.url.rsplit('/', 1)[-1]) if '/images/' in request.url else None
    )
    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Beta')
    composer = page.get_by_role('combobox', name='Message Pax')
    prompts = page.locator('.user-images')
    sent = await prompts.count()

    async def show(first: int, count: int) -> list[str]:
        """Send images `first` onwards, and the IDs this fetched."""
        nonlocal sent
        before = len(fetched)
        await _attach_images(page, count, first)
        await composer.press('Enter')
        sent += 1
        await expect(prompts).to_have_count(sent)
        await expect(prompts.last.locator('img')).to_have_count(count)
        return fetched[before:]

    older = await show(0, 16)
    newer = await show(16, 16)
    assert len(set(older + newer)) == 32
    # Showing the older half again fetches nothing, and makes the newer half the least recently shown.
    assert await show(0, 16) == []
    assert len(await show(32, 1)) == 1
    assert await show(0, 16) == []
    # Only images of the newer half were pushed out.
    evicted = await show(16, 16)
    assert evicted
    assert set(evicted) <= set(newer)


async def test_deleting_a_session_drops_its_unsent_draft_and_images(page: Page, web_ui: WebUI) -> None:
    """A deleted session's composer text and images leave the page too, not only its saved draft."""

    async def accept(dialog: Dialog) -> None:
        await dialog.accept()

    async def fake_delete(route: Route) -> None:
        if route.request.method == 'DELETE':
            await route.fulfill(status=204)
        else:
            await route.fallback()

    await page.goto(f'{web_ui.url}/?token={TOKEN}')
    # Moved, saved in Gamma's folder, opens live while Gamma is the default session.
    await open_session(page, 'Browser Gamma')
    await open_session(page, 'Browser Moved')
    composer = page.get_by_role('combobox', name='Message Pax')
    await composer.fill('moved draft')
    await _attach_images(page, 1)
    # Showing five others stops the page watching Moved, so Pax closes it as it archives it, and its row can be deleted.
    for title in ('Browser Beta', 'Browser Gamma', 'Browser Delta', 'Browser Epsilon', 'Browser Lines'):
        await open_session(page, title)
    response = web_ui.fleet.post(f'/api/sessions/{web_ui.moved}/archive')
    assert response.status_code == 204, response.text
    sidebar = page.locator('.sidebar')
    await sidebar.get_by_role('button', name='Archived', exact=True).click()
    page.on('dialog', accept)
    await page.route(f'**/api/sessions/{web_ui.moved}', fake_delete)
    try:
        row = sidebar.locator('.session').filter(has=page.get_by_text('Browser Moved', exact=True))
        await row.hover()
        await row.get_by_role('button', name='Session actions').click()
        async with page.expect_response(f'**/api/sessions/{web_ui.moved}'):
            await row.get_by_role('menu').get_by_role('button', name='Delete').click()
    finally:
        page.remove_listener('dialog', accept)
        await page.unroute(f'**/api/sessions/{web_ui.moved}', fake_delete)
    assert web_ui.fleet.post(f'/api/sessions/{web_ui.moved}/unarchive').status_code == 204
    await sidebar.get_by_role('button', name='Projects', exact=True).click()
    await open_session(page, 'Browser Gamma')
    await open_session(page, 'Browser Moved')
    await expect(composer).to_have_value('')
    await expect(page.get_by_role('button', name=re.compile(r'^Remove red-'))).to_have_count(0)


async def test_compaction_row_folds_its_summary(page: Page, web_ui: WebUI) -> None:
    """Saved compaction markers start collapsed in the web UI and expand their summary on click."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content='Summary of earlier auth work.'), UserPromptPart('continue')]),
        ModelResponse(
            parts=[
                CompactionPart(encrypted_content='opaque-blob', provider_name='openai'),
                TextPart('Continuing now.'),
            ]
        ),
    ]
    summary = ConversationSummary(workspace=str(web_ui.fleet.folder('gamma')), title='Browser Compaction')
    web_ui.fleet.portal.call(lambda: web_ui.fleet.launch.process.conversations.save(summary=summary, messages=history))
    await list_gamma_folder_as_openable(page, web_ui)
    await page.locator('.sidebar').get_by_text('Browser Compaction', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Compaction')

    toggle = page.locator('.compaction button.row-toggle')
    await expect(toggle).to_have_count(1)
    await expect(toggle).to_contain_text('Compacted history (summary)')
    await expect(toggle).to_have_attribute('aria-expanded', 'false')
    await expect(page.locator('.compaction-body')).to_have_count(0)

    await toggle.click()
    await expect(toggle).to_have_attribute('aria-expanded', 'true')
    await expect(page.locator('.compaction-body')).to_contain_text('Summary of earlier auth work.')

    await expect(page.locator('.compaction-row')).to_contain_text('Compacted history (native, openai)')

    # Live compaction events: a running placeholder has no toggle, updates in place on `CompactionDone`,
    # and is removed on `CompactionSkipped`.
    session_id = summary.id
    publish = web_ui.fleet.service.hub.publish_session
    web_ui.fleet.portal.call(
        lambda: publish(
            ItemAdded(
                item=Item(
                    id='live-compaction-done',
                    kind='compaction',
                    name='Compacting history (threshold)...',
                    text='',
                    state='running',
                )
            ),
            session=session_id,
        )
    )
    shimmer = page.locator('.compaction-row .shimmer')
    await expect(shimmer).to_have_count(1)
    await expect(shimmer).to_contain_text('Compacting history (threshold)...')
    await expect(page.locator('.compaction button.row-toggle')).to_have_count(1)

    web_ui.fleet.portal.call(
        lambda: publish(
            CompactionDone(
                id='live-compaction-done',
                name='Compacted 10 messages down to 3 (summary, threshold)',
                text='Live compaction summary details.',
            ),
            session=session_id,
        )
    )
    await expect(shimmer).to_have_count(0)
    live_toggle = page.locator('.compaction button.row-toggle').filter(
        has_text='Compacted 10 messages down to 3 (summary, threshold)'
    )
    await expect(live_toggle).to_have_count(1)
    await live_toggle.click()
    await expect(page.locator('.compaction-body').filter(has_text='Live compaction summary details.')).to_have_count(1)

    web_ui.fleet.portal.call(
        lambda: publish(
            ItemAdded(
                item=Item(
                    id='live-compaction-skip',
                    kind='compaction',
                    name='Compacting history (threshold)...',
                    text='',
                    state='running',
                )
            ),
            session=session_id,
        )
    )
    await expect(shimmer).to_have_count(1)
    web_ui.fleet.portal.call(lambda: publish(CompactionSkipped(id='live-compaction-skip'), session=session_id))
    await expect(shimmer).to_have_count(0)

    web_ui.fleet.portal.call(
        lambda: publish(
            ItemAdded(
                item=Item(
                    id='live-compaction-cancel',
                    kind='compaction',
                    name='Compacting history (threshold)...',
                    text='',
                    state='running',
                )
            ),
            session=session_id,
        )
    )
    await expect(shimmer).to_have_count(1)
    web_ui.fleet.portal.call(lambda: publish(TurnEnded(outcome='cancelled'), session=session_id))
    await expect(shimmer).to_have_count(0)
