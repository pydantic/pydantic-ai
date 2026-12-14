"""The shipped UI in a tab hidden while it waits for a frame, and while another session saves its turns."""

from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from anyio.from_thread import start_blocking_portal
from playwright.async_api import Page, Request, expect

from pydantic_ai import Agent, models
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.builtin_plugins.web.app import HEADER
from tests.pax.browser.conftest import Serve
from tests.pax.test_web import TOKEN
from tests.pax.test_web_sessions import Fleet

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


@dataclass
class TabUI:
    url: str
    shown: str
    other: str


@pytest.fixture(scope='module')
def tab_ui(tmp_path_factory: pytest.TempPathFactory, serve: Serve) -> Iterator[TabUI]:
    root = tmp_path_factory.mktemp('browser-tab').resolve()
    with pytest.MonkeyPatch.context() as patch, start_blocking_portal() as portal:
        patch.setenv('HOME', str(root / 'home-dir'))
        patch.setenv('XDG_CONFIG_HOME', str(root / 'config'))
        patch.setenv('XDG_STATE_HOME', str(root / 'state'))
        patch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)
        agents: dict[str, Agent[None, str]] = {
            name: Agent(TestModel(call_tools=[], custom_output_text='Done')) for name in ('home', 'other')
        }
        fleet = Fleet(root=root, portal=portal, agents=agents)
        try:
            home = fleet.service.default().id
            created = fleet.new('other')
            shown = fleet.service.default().id
            with serve(fleet) as url:
                yield TabUI(url=url, shown=shown, other=created if created != shown else home)
        finally:
            fleet.exit()


async def send(page: Page, path: str, text: str) -> None:
    status = await page.evaluate(
        """([path, header, token, text]) => fetch(path, {
            method: 'POST',
            headers: { [header]: token, 'content-type': 'application/json' },
            body: JSON.stringify({ text }),
        }).then((response) => response.status)""",
        [path, HEADER, TOKEN, text],
    )
    assert status == 200


async def test_a_tab_hidden_while_it_waits_for_a_frame_shows_what_arrives(page: Page, tab_ui: TabUI) -> None:
    await page.add_init_script(FROZEN_FRAMES)
    await page.goto(f'{tab_ui.url}/?token={TOKEN}')
    await expect(page.get_by_role('combobox', name='Message Pax')).to_be_enabled()
    await page.evaluate('window.frozen = true')
    await send(page, f'/api/sessions/{tab_ui.shown}/input', 'sent before the tab hid')
    await page.wait_for_function('window.framesAsked > 0')
    await page.evaluate('window.hide()')
    await expect(page.locator('.markdown').filter(has_text='Done')).to_have_count(1)


async def test_only_the_shown_sessions_saves_ask_for_its_changes_again(page: Page, tab_ui: TabUI) -> None:
    asked: list[str] = []

    def changes(request: Request) -> bool:
        return '/changes?' in request.url

    page.on('request', lambda request: asked.append(request.url) if changes(request) else None)
    async with page.expect_request(changes):
        await page.goto(f'{tab_ui.url}/?token={TOKEN}')
    await expect(page.get_by_role('combobox', name='Message Pax')).to_be_enabled()
    await page.wait_for_load_state('networkidle')
    asked.clear()
    async with page.expect_request(lambda request: '/api/sessions?' in request.url):
        await send(page, f'/api/sessions/{tab_ui.other}/input', 'another session saves a turn')
    await page.wait_for_load_state('networkidle')
    assert asked == []
    async with page.expect_request(changes):
        await send(page, f'/api/sessions/{tab_ui.shown}/input', 'the shown session saves a turn')
