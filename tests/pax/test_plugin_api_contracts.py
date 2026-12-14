"""The plugin API's documented imports, class checks, and event and summary contracts."""

import io
import re
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

import pytest
from rich.console import Console

from pydantic_ai.models import Model
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax import plugins
from pydantic_ai_pax.commands import CommandOptions
from pydantic_ai_pax.config import api_keys
from pydantic_ai_pax.plugins import (
    HostEvent,
    ModelProvider,
    PanelView,
    Plugin,
    PluginHost,
    PluginLogin,
    SidePanel,
    TurnStart,
    collect,
    loader,
    menus,
    sign_in,
)
from pydantic_ai_pax.plugins.loader import plugin_summary
from pydantic_ai_pax.ui.rendering.spinners import Spinner

PAX = Path(__file__).parents[2] / 'src' / 'pydantic_ai_pax'
_IMPORT = re.compile(r'^from (pydantic_ai_pax[\w.]*) import ([\w, ]+)$', re.MULTILINE)


@pytest.mark.parametrize('guide', ['PLUGINS.md', 'docs/writing-plugins.md'])
def test_documented_imports_resolve(guide: str) -> None:
    for module, names in _IMPORT.findall((PAX / guide).read_text()):
        exec(f'from {module} import {names}', {})


def test_documented_names_are_exported() -> None:
    exported = {
        'NOT_SET': menus.NOT_SET,
        'PluginError': loader.PluginError,
        'PluginSettingsError': loader.PluginSettingsError,
        'SIGNING_IN': sign_in.SIGNING_IN,
        'SUBCOMMANDS': sign_in.SUBCOMMANDS,
        'prompt_api_key': api_keys.prompt_api_key,
        'save_key': api_keys.save_key,
    }
    assert exported.keys() <= set(plugins.__all__)
    assert {name: getattr(plugins, name) for name in exported} == exported
    assert 'NOT_SET' in menus.__all__


def test_command_options_include_ahead() -> None:
    assert 'ahead' in CommandOptions.__optional_keys__


@pytest.mark.parametrize('scope', ['Process', 'global'])
def test_an_unknown_scope_is_refused(scope: str) -> None:
    with pytest.raises(ValueError, match=rf"^Bad.scope must be 'session' or 'process', not '{scope}'.$"):
        type('Bad', (Plugin,), {'scope': scope})


def test_settings_that_are_not_a_model_are_refused() -> None:
    with pytest.raises(TypeError, match=r'^Bad settings must be a pydantic `BaseModel`, not int.$'):

        class Bad(Plugin[int]):  # pyright: ignore[reportInvalidTypeArguments, reportUnusedClass]
            pass


def test_only_turn_start_is_mutable() -> None:
    assert [event for event in get_args(HostEvent) if event.__setattr__ is object.__setattr__] == [TurnStart]


class Contributes(Plugin):
    def get_spinners(self) -> Sequence[Spinner]:
        return (Spinner(name='dots', frames=('.',), interval=0.1),)

    def get_model_providers(self) -> Sequence[ModelProvider]:
        return (ModelProvider(prefix='acme', resolve=self.model),)

    def get_logins(self) -> Sequence[PluginLogin]:
        return (PluginLogin(name='acme', handler=self.sign_in), PluginLogin(name='other', handler=self.sign_in))

    def get_side_panels(self) -> Sequence[SidePanel]:
        return (SidePanel(id='live', title='Live', view=self.view),)

    def model(self, name: str) -> Model:
        return TestModel()  # pragma: no cover

    async def sign_in(self) -> str:
        return ''  # pragma: no cover

    async def view(self) -> PanelView:
        return PanelView()  # pragma: no cover


def test_the_summary_counts_every_contribution() -> None:
    loaded = collect(Contributes.from_host(PluginHost(name='acme', console=Console(file=io.StringIO()), settings={})))
    assert plugin_summary(loaded) == '1 spinner, 1 model provider, 2 logins, 1 side panel'
