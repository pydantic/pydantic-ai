"""The built-in `current_time` plugin: today's date in this machine's time zone.

Not VCR tests: resolving the zone and building the date instruction are local, with no model request to record.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from rich.console import Console

from pydantic_ai import RunContext
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.announce_current_time import AnnounceCurrentTime
from pydantic_ai_pax.builtin_plugins import current_time
from pydantic_ai_pax.builtin_plugins.current_time import CurrentTimePlugin, local_zone
from pydantic_ai_pax.plugins import PluginHost, prepare_plugin


def _path_to(link: Path) -> Callable[[str], Path]:
    return lambda _: link


def test_tz_names_the_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('TZ', ':America/Mexico_City')
    assert local_zone() == ZoneInfo('America/Mexico_City')


def _link_to_zone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zone_file = tmp_path / 'usr' / 'share' / 'zoneinfo' / 'Europe' / 'Amsterdam'
    zone_file.parent.mkdir(parents=True)
    zone_file.touch()
    link = tmp_path / 'localtime'
    link.symlink_to(zone_file)
    monkeypatch.setattr(current_time, 'Path', _path_to(link))


def test_the_localtime_link_names_the_zone_without_tz(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv('TZ', raising=False)
    _link_to_zone(tmp_path, monkeypatch)
    assert local_zone() == ZoneInfo('Europe/Amsterdam')


@pytest.mark.parametrize('tz', ['JST-9', ':/usr/share/zoneinfo/Asia/Tokyo'])
def test_a_tz_without_a_tzdata_key_overrides_the_localtime_link(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tz: str
) -> None:
    monkeypatch.setenv('TZ', tz)
    _link_to_zone(tmp_path, monkeypatch)
    assert local_zone() == datetime.now().astimezone().tzinfo


@pytest.mark.parametrize('target', ['missing', 'not-under-zoneinfo'])
def test_without_a_zone_name_the_current_offset_is_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target: str
) -> None:
    monkeypatch.delenv('TZ', raising=False)
    link = tmp_path / 'localtime'
    if target != 'missing':
        (tmp_path / 'copied').touch()
        link.symlink_to(tmp_path / 'copied')
    monkeypatch.setattr(current_time, 'Path', _path_to(link))
    assert local_zone() == datetime.now().astimezone().tzinfo


async def test_the_model_is_told_today_s_date_in_the_local_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    zone = timezone(timedelta(hours=-6), 'CST')
    monkeypatch.setattr(current_time, 'local_zone', lambda: zone)
    plugin = await prepare_plugin(
        CurrentTimePlugin[None], PluginHost(name='current_time', console=Console(file=io.StringIO()), settings={})
    )
    [capability] = plugin.capabilities
    assert isinstance(capability, AnnounceCurrentTime) and capability.timezone is zone

    # 03:00 UTC on 12/01 is still 11/30 at UTC-6.
    request = ModelRequest(parts=[], timestamp=datetime(2026, 12, 1, 3, tzinfo=UTC))
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), messages=[request])
    part = capability.get_instructions()(ctx)
    assert part is not None and part.content == "Today's date is Monday, 2026-11-30 (CST)."
