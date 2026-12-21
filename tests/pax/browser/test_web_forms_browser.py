"""A plugin settings form for a self-nested model, and the orchestrator's draft across pane switches."""

from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from anyio.from_thread import start_blocking_portal
from playwright.async_api import Page, expect
from pydantic import BaseModel

from pydantic_ai import Agent, models
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.plugins import Plugin
from tests.pax.browser.conftest import Serve
from tests.pax.test_web import TOKEN
from tests.pax.test_web_sessions import Fleet


class Node(BaseModel):
    name: str = ''
    child: 'Node | None' = None


class NestedSettings(BaseModel):
    tree: Node = Node()


class Nested(Plugin[NestedSettings]):
    """A plugin whose settings model nests itself."""


@dataclass
class FormsUI:
    url: str


@pytest.fixture(scope='module')
def forms_ui(tmp_path_factory: pytest.TempPathFactory, serve: Serve) -> Iterator[FormsUI]:
    root = tmp_path_factory.mktemp('browser-forms').resolve()
    with pytest.MonkeyPatch.context() as patch, start_blocking_portal() as portal:
        patch.setenv('HOME', str(root / 'home'))
        patch.setenv('XDG_CONFIG_HOME', str(root / 'config'))
        patch.setenv('XDG_STATE_HOME', str(root / 'state'))
        patch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)
        builtin = (
            PluginSettings(id='nested', factory=f'{__name__}:Nested'),
            PluginSettings(id='workspaces', factory='pydantic_ai_pax.builtin_plugins.workspaces'),
        )
        fleet = Fleet(root=root, portal=portal, agents={'work': Agent(TestModel(call_tools=[]))}, builtin=builtin)
        try:
            session = fleet.new('work')
            # Saved, so it can be renamed.
            saved: list[ModelMessage] = []
            portal.call(fleet.runtimes['work'].session.commit_messages, saved)
            assert fleet.post(f'/api/sessions/{session}/rename', {'title': 'Browser Forms'}).status_code == 204
            with serve(fleet) as url:
                yield FormsUI(url=url)
        finally:
            fleet.exit()


async def test_a_self_nested_settings_model_edits_its_recurrence_as_json(page: Page, forms_ui: FormsUI) -> None:
    await page.goto(f'{forms_ui.url}/?token={TOKEN}')
    await page.evaluate("() => { location.hash = '#settings/plugins' }")
    await page.locator('.plugin-pick', has_text='nested').click()
    await expect(page.get_by_role('textbox', name='Name')).to_be_visible()
    await expect(page.get_by_role('textbox', name='child')).to_have_attribute('placeholder', 'JSON')


async def test_the_orchestrator_keeps_its_draft_across_a_session_switch(page: Page, forms_ui: FormsUI) -> None:
    await page.goto(f'{forms_ui.url}/?token={TOKEN}')
    sidebar = page.locator('.sidebar')
    await sidebar.get_by_role('button', name='Orchestrator').click()
    composer = page.get_by_role('combobox', name='Message the orchestrator')
    await composer.fill('Split the work in two')
    await sidebar.get_by_text('Browser Forms', exact=True).click()
    await expect(page.get_by_role('combobox', name='Message Pax')).to_be_visible()
    await sidebar.get_by_role('button', name='Orchestrator').click()
    await expect(composer).to_have_value('Split the work in two')
