"""The Changes panel in the shipped UI: a session's changed files after two turns, by scope, and during a turn."""

import json
import re
import threading
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path

import anyio
import pytest
from anyio.from_thread import start_blocking_portal
from playwright.async_api import Page, Request, expect

from pydantic_ai import Agent, models
from pydantic_ai.messages import ModelMessage, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.file_system import EDIT_FILE_KIND, WRITE_FILE_KIND
from pydantic_ai_pax.builtin_plugins.web import changes as changes_module
from pydantic_ai_pax.builtin_plugins.web.app import HEADER
from tests.pax.browser.conftest import Serve, open_session
from tests.pax.test_web import TOKEN
from tests.pax.test_web_sessions import Fleet

FIRST = 'create a.py and b.py with a hello function each'
SECOND = 'edit a.py to add a docstring, and create c.py'
TURNS: dict[str, list[tuple[str, dict[str, str]]]] = {
    FIRST: [
        ('write_file', {'path': 'a.py', 'content': 'def hello():\n    return "a"\n'}),
        ('write_file', {'path': 'b.py', 'content': 'def hello():\n    return "b"\n'}),
    ],
    SECOND: [
        ('edit_file', {'path': 'a.py', 'old_text': '():\n', 'new_text': '():\n    """Say hello."""\n'}),
        ('write_file', {'path': 'c.py', 'content': 'def hello():\n    return "c"\n'}),
    ],
}
"""The issue's repro: each prompt, and the file tool calls its model makes."""
HOLD = 'run a long shell command'
"""A prompt whose turn runs until the test releases it, as a long shell command's does."""
FOLDS = {'left': 'Browser Fold Left', 'right': 'Browser Fold Right'}
"""Two more sessions, each in a folder of its own, by folder and title."""


async def file_turns(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    last = messages[-1].parts[-1]
    if isinstance(last, UserPromptPart):
        calls = TURNS[str(last.content)]
        yield {
            index: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id=f'turn{len(messages)}-{index}')
            for index, (name, args) in enumerate(calls)
        }
    else:
        yield 'Done'


def file_writer(workspace: Path, released: threading.Event) -> Agent[None, str]:
    """An agent whose `write_file` and `edit_file` change `workspace` as the file system's tools do, of their kinds,
    and whose model answers `HOLD` only once `released` is set."""

    async def turns(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        last = messages[-1].parts[-1]
        if isinstance(last, UserPromptPart) and last.content == HOLD:
            while not released.is_set():
                await anyio.sleep(0.01)
            yield 'Done'
        else:
            async for chunk in file_turns(messages, info):
                yield chunk

    agent = Agent(FunctionModel(stream_function=turns))

    @agent.tool_plain(tool_kind=WRITE_FILE_KIND)
    def write_file(path: str, content: str) -> str:
        (workspace / path).write_text(content)
        return f'Wrote {path}.'

    @agent.tool_plain(tool_kind=EDIT_FILE_KIND)
    def edit_file(path: str, old_text: str, new_text: str) -> str:
        target = workspace / path
        target.write_text(target.read_text().replace(old_text, new_text, 1))
        return f'Edited {path}.'

    return agent


@dataclass
class ChangesUI:
    url: str
    session: str
    released: threading.Event
    other: str
    """The launch session, in a folder of its own, whose turns change nothing."""


@pytest.fixture(scope='module')
def changes_ui(tmp_path_factory: pytest.TempPathFactory, serve: Serve) -> Iterator[ChangesUI]:
    root = tmp_path_factory.mktemp('browser-changes').resolve()
    with pytest.MonkeyPatch.context() as patch, start_blocking_portal() as portal:
        patch.setenv('HOME', str(root / 'home'))
        patch.setenv('XDG_CONFIG_HOME', str(root / 'config'))
        patch.setenv('XDG_STATE_HOME', str(root / 'state'))
        patch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)
        released = threading.Event()
        agents = {name: file_writer(root / name, released) for name in ('work', *FOLDS)} | {
            'home': Agent(TestModel(call_tools=[]))
        }
        fleet = Fleet(root=root, portal=portal, agents=agents)
        try:
            other = fleet.service.default().id
            session = fleet.new('work')
            for name, title in (('work', 'Browser Changes'), *FOLDS.items()):
                conversation = session if name == 'work' else fleet.new(name)
                # Saved, so it can be renamed.
                saved: list[ModelMessage] = []
                portal.call(fleet.runtimes[name].session.commit_messages, saved)
                assert fleet.post(f'/api/sessions/{conversation}/rename', {'title': title}).status_code == 204
            with serve(fleet) as url:
                yield ChangesUI(url=url, session=session, released=released, other=other)
        finally:
            released.set()
            fleet.exit()


async def test_changes_panel_lists_the_files_of_two_turns(page: Page, changes_ui: ChangesUI) -> None:
    await page.goto(f'{changes_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Changes', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Changes')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    composer = page.get_by_role('combobox', name='Message Pax')
    # Opened before the turns, the panel and the header's count each ask again once the session has saved each turn.
    await page.get_by_role('button', name=re.compile(r'^Changes')).click()
    panel = page.get_by_role('complementary', name='Changes')
    files = panel.get_by_role('list', name='Changed files').get_by_role('listitem')
    await panel.get_by_role('tab', name='This session').click()
    for number, prompt in enumerate(TURNS, start=1):
        await expect(composer).to_be_enabled()
        await composer.fill(prompt)
        await composer.press('Enter')
        await expect(page.locator('.markdown').filter(has_text='Done')).to_have_count(number)
        await expect(page.locator('.topbar-status .activity')).to_have_text('ready')

    toggle = page.get_by_role('button', name='Changes: 3 files changed')
    await expect(toggle).to_be_visible()
    await expect(toggle.locator('.changes-count')).to_have_text('3')
    await expect(files).to_have_text(['Aa.py+3 −0', 'Ab.py+2 −0', 'Ac.py+2 −0'])

    await panel.get_by_role('tab', name='Last turn').click()
    await expect(files).to_have_text(['Ma.py+1 −0', 'Ac.py+2 −0'])
    await expect(panel.locator('.changes-summary')).to_contain_text('2 files changed')
    docstring = panel.locator('.changes-file').filter(has_text='a.py').locator('.diff-add')
    await expect(docstring).to_have_count(1)
    await expect(docstring).to_contain_text('"""Say hello."""')

    # Folded by hand in one scope, a file follows its size again in another.
    head = panel.locator('.changes-file-head').filter(has_text='a.py')
    await head.click()
    await expect(head).to_have_attribute('aria-expanded', 'false')
    await panel.get_by_role('tab', name='This session').click()
    await expect(files).to_have_text(['Aa.py+3 −0', 'Ab.py+2 −0', 'Ac.py+2 −0'])
    await expect(head).to_have_attribute('aria-expanded', 'true')

    # Past the most one answer lists, the rest are counted, not listed.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(changes_module, 'MAX_FILES', 1)
        await panel.get_by_role('tab', name='This session').click()
        await panel.get_by_role('button', name='Refresh').click()
        await expect(files).to_have_text(['Aa.py+3 −0'])
        await expect(panel.locator('.changes-summary')).to_contain_text('1 file changed, 2 more not shown')

    # The workspace is not a Git repository, which the Git scopes say.
    await panel.get_by_role('tab', name='Uncommitted').click()
    await expect(panel.locator('.changes-empty')).to_have_text('This workspace is not in a Git repository.')

    # The panel takes the side panel's column, and its shortcut hides it.
    await page.keyboard.press('ControlOrMeta+Shift+E')
    await expect(panel).to_have_count(0)
    await expect(toggle).to_have_attribute('aria-pressed', 'false')


async def test_changes_panel_opened_during_a_turn_loads_at_once(page: Page, changes_ui: ChangesUI) -> None:
    await page.goto(f'{changes_ui.url}/?token={TOKEN}')
    await page.locator('.sidebar').get_by_text('Browser Changes', exact=True).click()
    await expect(page.locator('.session.current .session-title')).to_have_text('Browser Changes')
    await expect(page.locator('.session[aria-busy="true"]')).to_have_count(0)
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_be_enabled()
    await composer.fill(HOLD)
    await composer.press('Enter')
    activity = page.locator('.topbar-status .activity')
    await expect(activity).not_to_have_text('ready')
    try:
        # Opened while the turn runs, the panel shows what is on disk now rather than waiting for the turn to end.
        await page.get_by_role('button', name=re.compile(r'^Changes')).click()
        panel = page.get_by_role('complementary', name='Changes')
        await panel.get_by_role('tab', name='Uncommitted').click()
        await expect(panel.locator('.changes-empty')).to_have_text(
            'This workspace is not in a Git repository.', timeout=2_000
        )
        await panel.get_by_role('tab', name='This session').click()
        await expect(panel.locator('.changes-body')).not_to_have_text('Loading…', timeout=2_000)
        await expect(panel.get_by_role('button', name='Refresh')).to_be_enabled()
        await expect(activity).not_to_have_text('ready')
    finally:
        changes_ui.released.set()
    await expect(activity).to_have_text('ready')


FROZEN_FRAMES = """
let hidden = false
Object.defineProperty(document, 'hidden', { get: () => hidden })
Object.defineProperty(document, 'visibilityState', { get: () => (hidden ? 'hidden' : 'visible') })
const frame = window.requestAnimationFrame.bind(window)
window.framesAsked = 0
window.requestAnimationFrame = (callback) => {
  if (!window.frozen) return frame(callback)
  window.framesAsked += 1
  return 0
}
window.hide = () => {
  hidden = true
  document.dispatchEvent(new Event('visibilitychange'))
}
"""
"""A tab whose frames stop once `frozen` is set, as a background tab's do, and that `hide()` then hides."""


async def post(page: Page, path: str, body: dict[str, str]) -> None:
    status = await page.evaluate(
        """([path, header, token, body]) => fetch(path, {
            method: 'POST',
            headers: { [header]: token, 'content-type': 'application/json' },
            body: JSON.stringify(body),
        }).then((response) => response.status)""",
        [path, HEADER, TOKEN, body],
    )
    assert status in (200, 204)


async def show_changes_session(page: Page, changes_ui: ChangesUI) -> None:
    await page.goto(f'{changes_ui.url}/?token={TOKEN}')
    await open_session(page, 'Browser Changes')


async def test_a_tab_hidden_while_it_waits_for_a_frame_shows_what_arrives(page: Page, changes_ui: ChangesUI) -> None:
    await page.add_init_script(FROZEN_FRAMES)
    await show_changes_session(page, changes_ui)
    await page.evaluate('window.frozen = true')
    renamed = f'/api/sessions/{changes_ui.session}/rename'
    try:
        await post(page, renamed, {'title': 'Browser Changes, renamed while hidden'})
        await page.wait_for_function('window.framesAsked > 0')
        await page.evaluate('window.hide()')
        await expect(page.locator('.session.current .session-title')).to_contain_text('renamed while hidden')
    finally:
        await post(page, renamed, {'title': 'Browser Changes'})


async def test_a_session_saving_in_another_folder_does_not_ask_for_these_changes(
    page: Page, changes_ui: ChangesUI
) -> None:
    asked: list[str] = []

    def changes(request: Request) -> bool:
        return '/changes?' in request.url

    page.on('request', lambda request: asked.append(request.url) if changes(request) else None)
    async with page.expect_request(changes):
        await show_changes_session(page, changes_ui)
    await page.wait_for_load_state('networkidle')
    asked.clear()
    async with page.expect_request(lambda request: '/api/sessions?' in request.url):
        await post(page, f'/api/sessions/{changes_ui.other}/input', {'text': 'save a turn elsewhere'})
    await page.wait_for_load_state('networkidle')
    assert asked == []

    # Nor does renaming a session, which saves no turn.
    async with page.expect_request(lambda request: '/api/sessions?' in request.url):
        await post(page, f'/api/sessions/{changes_ui.other}/rename', {'title': 'Renamed elsewhere'})
    await expect(page.locator('.sidebar').get_by_text('Renamed elsewhere', exact=True)).to_be_visible()
    await page.wait_for_load_state('networkidle')
    assert asked == []


async def test_a_file_folded_in_one_session_follows_its_size_in_another(page: Page, changes_ui: ChangesUI) -> None:
    await page.goto(f'{changes_ui.url}/?token={TOKEN}')
    composer = page.get_by_role('combobox', name='Message Pax')
    for title in FOLDS.values():
        await open_session(page, title)
        await composer.fill(FIRST)
        await composer.press('Enter')
        await expect(page.locator('.markdown:visible').filter(has_text='Done')).to_have_count(1)
        await expect(page.locator('.topbar-status .activity')).to_have_text('ready')
    await page.get_by_role('button', name=re.compile(r'^Changes')).click()
    panel = page.get_by_role('complementary', name='Changes')
    await panel.get_by_role('tab', name='This session').click()
    head = panel.locator('.changes-file-head').filter(has_text='a.py')
    await head.click()
    await expect(head).to_have_attribute('aria-expanded', 'false')

    await open_session(page, FOLDS['left'])
    files = panel.get_by_role('list', name='Changed files').get_by_role('listitem')
    await expect(files).to_have_text(['Aa.py+2 −0', 'Ab.py+2 −0'])
    await expect(head).to_have_attribute('aria-expanded', 'true')
