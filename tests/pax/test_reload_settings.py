"""`/reload` applies settings saved since the session last applied them, as a restart would."""

import io
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_pax import app
from pydantic_ai_pax.cli import cli
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime
from tests.pax.test_app_edges import inputs


def _model(shell: SessionRuntime[None, str]) -> object:
    return shell.session.model, shell.session.model_chosen


def _request_limit(shell: SessionRuntime[None, str]) -> object:
    assert shell.session.usage_limits is not None
    return shell.session.usage_limits.request_limit


def _thinking(shell: SessionRuntime[None, str]) -> object:
    return shell.context.settings.thinking


@dataclass(frozen=True, kw_only=True)
class Case:
    id: str
    commands: list[str]
    read: Callable[[SessionRuntime[None, str]], object]
    expected: object
    flag: str | None = None
    """The `--model` flag Pax was launched with."""
    project: dict[str, bool] = field(default_factory=dict[str, bool])
    """What the project file sets, all of it safe display keys, which apply without approval."""


CASES = [
    Case(
        id='config-set-applies',
        commands=['/config set model openai:gpt-5'],
        read=_model,
        expected=('openai:gpt-5', True),
    ),
    Case(
        id='config-reset-applies',
        commands=['/set model openai:gpt-5', '/config reset model'],
        read=_model,
        expected=('openai-codex:gpt-6-astra', False),
    ),
    Case(
        id='config-set-request-limit-applies',
        commands=['/config set run.request_limit 7'],
        read=_request_limit,
        expected=7,
    ),
    Case(
        id='launch-flag-beats-saved',
        flag='anthropic:claude-sonnet-4-5',
        commands=['/config set model openai:gpt-5'],
        read=_model,
        expected=('anthropic:claude-sonnet-4-5', True),
    ),
    Case(
        id='set-over-launch-flag-kept',
        flag='anthropic:claude-sonnet-4-5',
        commands=['/set model openai:gpt-5'],
        read=_model,
        expected=('openai:gpt-5', True),
    ),
    Case(
        id='project-beats-saved',
        project={'display.thinking': True},
        commands=['/config set display.thinking false'],
        read=_thinking,
        expected=True,
    ),
    Case(
        id='set-over-project-kept',
        project={'display.thinking': True},
        commands=['/set display.thinking false'],
        read=_thinking,
        expected=False,
    ),
]


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in CASES])
async def test_reload_applies_saved_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: Case) -> None:
    rebuilt: list[SessionRuntime[None, str]] = []

    def rebuild(build: Callable[[], SessionRuntime[None, str]]) -> SessionRuntime[None, str]:
        rebuilt.append(build())
        return rebuilt[-1]

    monkeypatch.setattr(app, 'reload_clai', rebuild)
    inputs(monkeypatch, [*case.commands, '/reload', '/exit'])
    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', 'test')
    project = ProjectSettings(overrides={**case.project})
    settings_for = cli._settings_for(store, model=case.flag, request_limit=None)  # pyright: ignore[reportPrivateUsage]
    settings = settings_for(project)
    await app.chat(
        Agent(TestModel()),
        deps=None,
        usage_limits=UsageLimits(request_limit=settings.request_limit),
        settings=settings,
        settings_for=settings_for,
        console=Console(file=io.StringIO()),
        store=store,
        builtin_plugins=[],
        project=project,
    )
    [shell] = rebuilt
    assert case.read(shell) == case.expected


async def test_reload_keeps_the_settings_a_caller_supplied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without `settings_for`, Pax does not know what a restart would start with, so `/reload` keeps the session's."""
    rebuilt: list[SessionRuntime[None, str]] = []

    def rebuild(build: Callable[[], SessionRuntime[None, str]]) -> SessionRuntime[None, str]:
        rebuilt.append(build())
        return rebuilt[-1]

    monkeypatch.setattr(app, 'reload_clai', rebuild)
    inputs(monkeypatch, ['/config set model openai:gpt-5', '/reload', '/exit'])
    await app.chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model='test'),
        console=Console(file=io.StringIO()),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[],
    )
    [shell] = rebuilt
    assert _model(shell) == ('test', True)
