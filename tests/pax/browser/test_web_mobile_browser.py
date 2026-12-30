"""The sidebar on a phone: a drawer closed by default, dismissed by its scrim, Esc, and a pick."""

from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from anyio.from_thread import start_blocking_portal
from playwright.async_api import Page, expect

from pydantic_ai import Agent, models
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.test import TestModel
from tests.pax.browser.conftest import Serve
from tests.pax.test_web import TOKEN
from tests.pax.test_web_sessions import Fleet, Gate

PHONE_WIDTH = 390
PHONE_HEIGHT = 844
"""A phone's viewport, well under the 760px breakpoint the layout and the drawer share."""
DESKTOP_WIDTH = 1280
DESKTOP_HEIGHT = 720
"""A desktop's, well over it."""
SHOW = 'button[title^="Show sidebar"]'
"""The topbar's button that opens the drawer, whose title names the shortcut and so varies by platform."""
HOLD = 'run a long shell command'
"""A prompt whose turn runs until the test releases it, as a long shell command's does."""


@dataclass
class MobileUI:
    url: str
    session: str
    """The launch session, in a folder of its own, whose turns hold while told to."""
    other: str
    """A second live session, so picking a row in the drawer changes what the main pane shows."""
    gate: Gate
    """The launch session's model, whose turn waits until `gate.release` is set."""


@pytest.fixture(scope='module')
def mobile_ui(tmp_path_factory: pytest.TempPathFactory, serve: Serve) -> Iterator[MobileUI]:
    root = tmp_path_factory.mktemp('browser-mobile').resolve()
    with pytest.MonkeyPatch.context() as patch, start_blocking_portal() as portal:
        patch.setenv('HOME', str(root / 'home'))
        patch.setenv('XDG_CONFIG_HOME', str(root / 'config'))
        patch.setenv('XDG_STATE_HOME', str(root / 'state'))
        patch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)
        gate = Gate(portal, 'work')
        fleet = Fleet(
            root=root,
            portal=portal,
            agents={'work': gate.agent(), 'more': Agent(TestModel(call_tools=[]))},
        )
        try:
            session = fleet.new('work')
            other = fleet.new('more')
            for name, conversation, title in (('work', session, 'Browser Mobile'), ('more', other, 'Browser More')):
                # Saved, so it can be renamed, which is how a row gets a title of its own.
                saved: list[ModelMessage] = []
                portal.call(fleet.runtimes[name].session.commit_messages, saved)
                response = fleet.post(f'/api/sessions/{conversation}/rename', {'title': title})
                assert response.status_code == 204, response.text
            with serve(fleet) as url:
                yield MobileUI(url=url, session=session, other=other, gate=gate)
        finally:
            portal.call(gate.release.set)
            fleet.exit()


async def pick_on_phone(page: Page, title: str, folder: str) -> None:
    """Show the session `title`, in `folder`, from a phone, where the sidebar is a drawer opened first.

    The pick closes the drawer and unmounts the sidebar with it, so the row it read as current goes with it: the main
    pane's own account of the session, its folder in the hero, is what says the pick landed.
    """
    await page.locator(SHOW).click()
    sidebar = page.locator('.sidebar')
    await sidebar.get_by_text(title, exact=True).click()
    await expect(sidebar).to_have_count(0)
    await expect(page.locator('.hero-project')).to_have_text(folder)
    await expect(page.get_by_role('combobox', name='Message Pax')).to_be_enabled()


async def test_a_phone_opens_with_the_sidebar_closed(page: Page, mobile_ui: MobileUI) -> None:
    await page.set_viewport_size({'width': PHONE_WIDTH, 'height': PHONE_HEIGHT})
    await page.goto(f'{mobile_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    scrim = page.locator('.sidebar-scrim')
    # The issue's repro: nothing of the sidebar covers the page, and only the button that asks for it is there.
    await expect(sidebar).to_have_count(0)
    await expect(scrim).to_have_count(0)
    await expect(page.locator('.main')).to_be_visible()
    await expect(page.locator(SHOW)).to_be_visible()
    composer = page.get_by_role('combobox', name='Message Pax')
    await expect(composer).to_be_visible()
    await expect(composer).to_be_enabled()

    await page.locator(SHOW).click()
    await expect(sidebar).to_be_visible()
    await expect(scrim).to_be_visible()
    # Opened, the drawer leaves a strip of the page showing, which the scrim dims.
    drawer = await sidebar.bounding_box()
    assert drawer is not None and drawer['width'] <= PHONE_WIDTH - 90, drawer
    cover = await scrim.bounding_box()
    assert cover is not None and cover['width'] == PHONE_WIDTH, cover

    # A tap beside the drawer is the scrim's, and closes it.
    await page.mouse.click(PHONE_WIDTH - 20, PHONE_HEIGHT // 2)
    await expect(sidebar).to_have_count(0)
    await expect(scrim).to_have_count(0)


async def test_a_phone_drawer_closes_on_hide_a_pick_and_settings(page: Page, mobile_ui: MobileUI) -> None:
    await page.set_viewport_size({'width': PHONE_WIDTH, 'height': PHONE_HEIGHT})
    await page.goto(f'{mobile_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    await pick_on_phone(page, 'Browser Mobile', 'work')
    await expect(sidebar).to_have_count(0)

    # The drawer's own collapse button.
    await page.locator(SHOW).click()
    await page.get_by_title('Hide sidebar').click()
    await expect(sidebar).to_have_count(0)

    # Another session, which also changes what the main pane shows.
    await pick_on_phone(page, 'Browser More', 'more')
    await expect(sidebar).to_have_count(0)

    # Settings, which opens over the page with the drawer out of the way.
    await page.locator(SHOW).click()
    await expect(sidebar).to_be_visible()
    await page.get_by_role('button', name='Settings').click()
    settings = page.get_by_role('dialog', name='Settings')
    await expect(settings).to_be_visible()
    await expect(sidebar).to_have_count(0)
    await settings.get_by_role('button', name='Back to app').click()
    await expect(settings).to_have_count(0)


async def test_a_phone_drawer_closes_on_escape_instead_of_interrupting_the_turn(
    page: Page, mobile_ui: MobileUI
) -> None:
    sent: list[str] = []
    page.on('request', lambda request: sent.append(request.url) if '/interrupt' in request.url else None)
    await page.set_viewport_size({'width': PHONE_WIDTH, 'height': PHONE_HEIGHT})
    await page.goto(f'{mobile_ui.url}/?token={TOKEN}')
    await pick_on_phone(page, 'Browser Mobile', 'work')
    composer = page.get_by_role('combobox', name='Message Pax')
    await composer.fill(HOLD)
    await composer.press('Enter')
    activity = page.locator('.topbar-status .activity')
    await expect(activity).not_to_have_text('ready')
    try:
        await page.locator(SHOW).click()
        await expect(page.locator('.sidebar')).to_be_visible()
        await page.keyboard.press('Escape')
        # The open drawer takes Esc; the turn it covers keeps running.
        await expect(page.locator('.sidebar')).to_have_count(0)
        await expect(activity).not_to_have_text('ready')
    finally:
        mobile_ui.gate.release.set()
    await expect(activity).to_have_text('ready')
    assert sent == []


async def test_the_phone_breakpoint_moves_the_sidebar_between_drawer_and_column(
    page: Page, mobile_ui: MobileUI
) -> None:
    await page.set_viewport_size({'width': PHONE_WIDTH, 'height': PHONE_HEIGHT})
    await page.goto(f'{mobile_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    scrim = page.locator('.sidebar-scrim')
    show = page.locator(SHOW)
    await expect(sidebar).to_have_count(0)

    # Widened past the breakpoint, the closed drawer leaves the sidebar closed, and the button asks for it there too.
    await page.set_viewport_size({'width': DESKTOP_WIDTH, 'height': DESKTOP_HEIGHT})
    await expect(sidebar).to_have_count(0)
    await expect(scrim).to_have_count(0)
    await show.click()
    # On the desktop it is the page's own column, with no scrim over the page.
    await expect(sidebar).to_be_visible()
    await expect(scrim).to_have_count(0)
    await expect(show).to_have_count(0)

    # Narrowed back, it closes rather than covering the page, and the scrim comes with it.
    await page.set_viewport_size({'width': PHONE_WIDTH, 'height': PHONE_HEIGHT})
    await expect(sidebar).to_have_count(0)
    await expect(scrim).to_have_count(0)

    # Opened as a drawer, a widening window leaves it open as the column, and drops the scrim.
    await show.click()
    await expect(sidebar).to_be_visible()
    await expect(scrim).to_be_visible()
    await page.set_viewport_size({'width': DESKTOP_WIDTH, 'height': DESKTOP_HEIGHT})
    await expect(sidebar).to_be_visible()
    await expect(scrim).to_have_count(0)


async def test_a_desktop_page_keeps_its_sidebar_and_has_no_scrim(page: Page, mobile_ui: MobileUI) -> None:
    await page.set_viewport_size({'width': DESKTOP_WIDTH, 'height': DESKTOP_HEIGHT})
    await page.goto(f'{mobile_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    await expect(sidebar).to_be_visible()
    await expect(page.locator('.sidebar-scrim')).to_have_count(0)
    await expect(page.locator(SHOW)).to_have_count(0)
    # Esc still interrupts here, and never takes the sidebar away.
    await page.keyboard.press('Escape')
    await expect(sidebar).to_be_visible()
