"""When a terminal session ends, Pax prints the command that resumes it."""

from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import chat
from pydantic_ai_pax.config.settings_store import SettingsStore

from .test_app_edges import inputs


async def test_exit_prints_the_resume_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs(monkeypatch, ['hello', '/exit'])
    output = StringIO()
    database = tmp_path / 'config.db'
    await chat(Agent(TestModel()), deps=None, console=Console(file=output, width=40), store=SettingsStore(database))
    [saved] = await SqliteSessionStore(database=tmp_path / 'sessions.db').listing()
    text = output.getvalue()
    assert f'pax --resume {saved.id} --database {database.resolve()}' in text[text.index('Goodbye.') :].splitlines()
