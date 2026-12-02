"""The built-in `current_time` plugin: today's date in this machine's time zone."""

from __future__ import annotations

import io
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.announce_current_time import AnnounceCurrentTime
from pydantic_ai_pax.builtin_plugins import current_time
from pydantic_ai_pax.builtin_plugins.current_time import CurrentTimePlugin, local_zone
from pydantic_ai_pax.plugins import PluginHost, load_plugin


def test_tz_names_the_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('TZ', ':America/Mexico_City')
    assert local_zone() == ZoneInfo('America/Mexico_City')


def test_the_localtime_link_names_the_zone_when_tz_does_not(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('TZ', 'Not/AZone')
    zone_file = tmp_path / 'usr' / 'share' / 'zoneinfo' / 'Europe' / 'Amsterdam'
    zone_file.parent.mkdir(parents=True)
    zone_file.touch()
    link = tmp_path / 'localtime'
    link.symlink_to(zone_file)
    monkeypatch.setattr(current_time, 'Path', lambda _: link)
    assert local_zone() == ZoneInfo('Europe/Amsterdam')


@pytest.mark.parametrize('target', ['missing', 'not-under-zoneinfo'])
def test_without_a_zone_name_the_current_offset_is_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target: str
) -> None:
    monkeypatch.delenv('TZ', raising=False)
    link = tmp_path / 'localtime'
    if target != 'missing':
        (tmp_path / 'copied').touch()
        link.symlink_to(tmp_path / 'copied')
    monkeypatch.setattr(current_time, 'Path', lambda _: link)
    assert local_zone() == datetime.now().astimezone().tzinfo


async def test_the_model_is_told_today_s_date_in_the_local_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    zone = timezone(timedelta(hours=-6), 'CST')
    monkeypatch.setattr(current_time, 'local_zone', lambda: zone)
    plugin = load_plugin(
        CurrentTimePlugin[None], PluginHost(name='current_time', console=Console(file=io.StringIO()), settings={})
    )
    [capability] = plugin.capabilities
    assert isinstance(capability, AnnounceCurrentTime) and capability.timezone is zone

    seen: list[str | None] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.instructions)
        return ModelResponse(parts=[TextPart('ok')])

    # 03:00 UTC on 12/01 is still 11/30 at UTC-6.
    request = ModelRequest.user_text_prompt('hi')
    request.timestamp = datetime(2026, 12, 1, 3, tzinfo=UTC)
    await Agent(FunctionModel(model), capabilities=[capability]).run(message_history=[request])
    [instructions] = seen
    assert instructions is not None and "Today's date is Monday, 2026-11-30 (CST)." in instructions
