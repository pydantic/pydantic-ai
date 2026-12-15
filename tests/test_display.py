from __future__ import annotations

import asyncio
import errno
import importlib.util
import json
import os
import signal
import sys
import sysconfig
import threading
from collections.abc import Callable
from importlib import metadata
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import anyio
import httpx2
import pytest
from pydantic import BaseModel

import pydantic_ai
import pydantic_ai._display as _display
import pydantic_ai._version_check as _version_check
from pydantic_ai import Agent, ModelMessage, ModelRequest, UserPromptPart, __version__
from pydantic_ai.agent import _registered_capability_count  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.capabilities import AbstractCapability, Instrumentation
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import FunctionToolset
from pydantic_graph import _utils as graph_utils

from ._inline_snapshot import snapshot
from .coding_agent_utils import agent_env_vars_in_scope
from .conftest import try_import
from .continuation_utils import ScriptedContinuationModel, scripted_response
from .version_check_utils import install_transport

with try_import() as imports_successful:
    # What it takes to build a terminal of a known width, which only a POSIX platform has.
    import fcntl
    import struct
    import termios

_find_spec = importlib.util.find_spec
_detect_coding_agent = _display.detect_coding_agent


_CODING_AGENTS = _display._CODING_AGENTS  # pyright: ignore[reportPrivateUsage]
_MIN_TEXT_WIDTH = _display._MIN_TEXT_WIDTH  # pyright: ignore[reportPrivateUsage]
_MIN_WIDTH_FOR_LOGO = _display._MIN_WIDTH_FOR_LOGO  # pyright: ignore[reportPrivateUsage]


def agent_env(env_signal: str) -> tuple[str, str]:
    """A `(name, value)` pair that makes `env_signal` match, whichever of the three forms it is."""
    if env_signal.endswith('*'):
        return f'{env_signal[:-1]}SOMETHING', '1'
    name, _, value = env_signal.partition('=')
    return name, value or '1'


class TTYStream(StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def stderr() -> TTYStream:
    return TTYStream()


@pytest.fixture(autouse=True)
def reset_banner(monkeypatch: pytest.MonkeyPatch):
    def find_spec_without_harness(name: str) -> object | None:
        return None if name == 'pydantic_ai_harness' else _find_spec(name)

    def uvx_not_found(_command: str) -> None:
        return None

    # Process-wide state has to be reset so each test starts at its first run.
    _display._banner_displayed = False  # pyright: ignore[reportPrivateUsage]
    pydantic_ai.BANNER_ENABLED = True
    monkeypatch.delenv('PYDANTIC_AI_NO_BANNER', raising=False)
    # Existing banner tests opt out so none can start a thread, touch a cache, or make a request.
    # Tests for the version check remove this explicitly.
    monkeypatch.setenv('PYDANTIC_AI_NO_VERSION_CHECK', '1')
    # A test that turns the check on gets it on, whatever the developer's shell says.
    monkeypatch.delenv('DO_NOT_TRACK', raising=False)
    monkeypatch.delenv('CI', raising=False)
    # This suite is the one place a test run may show a banner, and the only place that decides
    # whether an agent is watching — the agent running the suite doesn't get to answer that.
    monkeypatch.delenv('PYTEST_VERSION', raising=False)
    # Left in place, the width of the pane the suite happens to run in would decide the layout.
    monkeypatch.delenv('COLUMNS', raising=False)
    for agent_var in agent_env_vars_in_scope():
        monkeypatch.delenv(agent_var, raising=False)
    # Colour is asserted on its own; everywhere else it would only obscure what's being asserted.
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setattr(importlib.util, 'find_spec', find_spec_without_harness)
    # Runtime callers detect `uvx`, but rendering tests must not inspect the test machine's PATH.
    monkeypatch.setattr(_display.shutil, 'which', uvx_not_found)
    yield
    _display._banner_displayed = False  # pyright: ignore[reportPrivateUsage]
    pydantic_ai.BANNER_ENABLED = True


@pytest.fixture
def render(monkeypatch: pytest.MonkeyPatch) -> Callable[..., str]:
    """Render with the version line pinned, so the layout can be asserted without the versions in play."""
    monkeypatch.setattr(_display, '_version_line', lambda: 'HEADING')

    def render_with(**overrides: Any) -> str:
        kwargs: dict[str, Any] = {
            'name': 'support_agent',
            'model': 'openai:gpt-5.6-sol',
            'output_type': str,
            'tools': 2,
            'capabilities': 0,
            'logfire_cli_available': True,
            'color': False,
        }
        kwargs.update(overrides)
        return _display.render_banner(**kwargs)

    return render_with


def display_banner(**overrides: Any) -> None:
    kwargs: dict[str, Any] = {
        'name': 'support_agent',
        'model': 'openai:gpt-5.6-sol',
        'output_type': str,
        'tools': 2,
        'capabilities': 0,
    }
    kwargs.update(overrides)
    _display.display_agent_banner(**kwargs)


def find_anything(name: str) -> object:
    return object()


def summarize(text: str) -> str:  # pragma: no cover
    """An output function, which the banner names without ever calling."""
    return text


_SUPPRESSING_ENV_VARS = frozenset({'PYDANTIC_AI_NO_BANNER', 'CI', 'PYTEST_VERSION'})


def test_render_banner(render: Callable[..., str]):
    assert render() == snapshot("""\
                 HEADING
      / \\
     /   \\       agent: support_agent • model: openai:gpt-5.6-sol • tools: 2 • capabilities: 0
   /___.___\\
  /    |    \\    observability: off — see every model and tool call live, with cost
/      |      \\    set it up free with Pydantic Logfire: uvx logfire-cli wizard --task pydantic-ai
`---.._|_..---'    or use any OpenTelemetry backend: https://pydantic.dev/docs/ai/logfire/#otel

                 goes away once observability is on — or PYDANTIC_AI_NO_BANNER=1\
""")


def test_render_banner_for_an_unnamed_agent(render: Callable[..., str]):
    # An agent with no name of its own drops the `agent:` segment rather than inventing a name.
    assert render(name=None, output_type=list[str], capabilities=3) == snapshot("""\
                 HEADING
      / \\
     /   \\       model: openai:gpt-5.6-sol • output: list[str] • tools: 2 • capabilities: 3
   /___.___\\
  /    |    \\    observability: off — see every model and tool call live, with cost
/      |      \\    set it up free with Pydantic Logfire: uvx logfire-cli wizard --task pydantic-ai
`---.._|_..---'    or use any OpenTelemetry backend: https://pydantic.dev/docs/ai/logfire/#otel

                 goes away once observability is on — or PYDANTIC_AI_NO_BANNER=1\
""")


def test_render_banner_without_observability(render: Callable[..., str]):
    """What `clai` shows: the same banner, minus advice it has already acted on."""
    assert render(observability=False) == snapshot("""\
      / \\
     /   \\       HEADING
   /___.___\\
  /    |    \\    agent: support_agent • model: openai:gpt-5.6-sol • tools: 2 • capabilities: 0
/      |      \\
`---.._|_..---'\
""")


def test_render_banner_wraps_long_details(render: Callable[..., str]):
    """Details too wide for the column continue on the next line rather than overflowing it."""
    assert render(
        name='the-agent-that-has-a-rather-long-name',
        model='bedrock:us.anthropic.claude-fable-5-20260101-v1:0',
        observability=False,
    ) == snapshot("""\
      / \\        HEADING
     /   \\
   /___.___\\     agent: the-agent-that-has-a-rather-long-name
  /    |    \\      model: bedrock:us.anthropic.claude-fable-5-20260101-v1:0 • tools: 2
/      |      \\    capabilities: 0
`---.._|_..---'\
""")


def test_render_banner_elides_a_detail_too_wide_for_the_column(render: Callable[..., str]):
    """A Bedrock ARN is far wider than the banner, and its ends are the part worth keeping."""
    banner = render(
        model='bedrock:arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-fable-5-v1:0',
        observability=False,
    )

    assert banner == snapshot("""\
      / \\        HEADING
     /   \\
   /___.___\\     agent: support_agent
  /    |    \\      model: bedrock:arn:aws:bedrock:us-east-1:12…file/us.anthropic.claude-fable-5-v1:0
/      |      \\    tools: 2 • capabilities: 0
`---.._|_..---'\
""")
    # Both ends survive, so the banner still names a provider and a model rather than an account.
    assert 'bedrock:arn' in banner
    assert 'claude-fable-5-v1:0' in banner
    assert max(map(len, banner.splitlines())) <= 100


def test_render_banner_wraps_a_version_line_too_wide_for_the_column(
    monkeypatch: pytest.MonkeyPatch, render: Callable[..., str]
):
    """A dev install with the harness already overflows, and no version is worth cutting short."""
    monkeypatch.setattr(
        _display,
        '_version_line',
        lambda: 'pydantic-ai v2.35.1.dev17+65fcb1d83 • pydantic-ai-harness v0.7.0 • Python 3.14.3',
    )

    banner = render(observability=False)

    assert banner == snapshot("""\
      / \\
     /   \\       pydantic-ai v2.35.1.dev17+65fcb1d83 • pydantic-ai-harness v0.7.0 • Python 3.14.3
   /___.___\\
  /    |    \\    agent: support_agent • model: openai:gpt-5.6-sol • tools: 2 • capabilities: 0
/      |      \\
`---.._|_..---'\
""")
    assert max(map(len, banner.splitlines())) <= 100


def test_render_banner_leaves_out_a_tool_count_the_caller_could_not_take(render: Callable[..., str]):
    """Saying `tools: 0` beside a session full of MCP tools is worse than not saying it."""
    banner = render(tools=None, observability=False)

    assert banner == snapshot("""\
      / \\
     /   \\       HEADING
   /___.___\\
  /    |    \\    agent: support_agent • model: openai:gpt-5.6-sol • capabilities: 0
/      |      \\
`---.._|_..---'\
""")
    assert 'tools' not in banner


@pytest.mark.parametrize(
    ('logfire_cli_available', 'logfire_destination', 'expected_urls'),
    [
        (True, 'uvx logfire-cli wizard --task pydantic-ai', ['https://pydantic.dev/docs/ai/logfire/#otel']),
        (
            False,
            'https://pydantic.dev/ai-setup.md',
            ['https://pydantic.dev/ai-setup.md', 'https://pydantic.dev/docs/ai/logfire/#otel'],
        ),
    ],
)
def test_the_observability_links_and_command_each_survive_on_one_line(
    render: Callable[..., str], logfire_cli_available: bool, logfire_destination: str, expected_urls: list[str]
):
    """The command must stay pasteable and the URL clickable at every supported width."""
    lines = _display._observability_lines(  # pyright: ignore[reportPrivateUsage]
        _MIN_TEXT_WIDTH, logfire_cli_available=logfire_cli_available
    )
    urls = [word for line in lines for word in line.split() if word.startswith('http')]

    assert urls == expected_urls
    assert max(map(len, lines)) <= _MIN_TEXT_WIDTH
    # Whole, on one line, at every width the banner lays itself out for — which is the whole job of
    # a floor under the text column measured from the copy rather than written down beside it. When
    # a destination continues the sentence on its own line, the extra indent keeps it visually
    # attached to that sentence.
    for width in range(_MIN_TEXT_WIDTH, 121):
        rendered = render(width=width, logfire_cli_available=logfire_cli_available).splitlines()
        for copyable in [logfire_destination, *urls]:
            assert sum(copyable in line for line in rendered) == 1, f'{copyable} was broken at {width} columns'

        text_width, _ = _display._columns(width)  # pyright: ignore[reportPrivateUsage]
        observability_lines = _display._observability_lines(  # pyright: ignore[reportPrivateUsage]
            text_width, logfire_cli_available=logfire_cli_available
        )
        for copyable in [logfire_destination, *urls]:
            copyable_line = next(line for line in observability_lines if copyable in line)
            if copyable_line.strip() == copyable:
                assert copyable_line == f'    {copyable}'


@pytest.mark.parametrize(
    ('uvx_path', 'expected'),
    [('/usr/bin/uvx', 'uvx logfire-cli wizard --task pydantic-ai'), (None, 'https://pydantic.dev/ai-setup.md')],
)
def test_display_banner_detects_uvx(
    monkeypatch: pytest.MonkeyPatch, stderr: TTYStream, uvx_path: str | None, expected: str
):
    def which(_command: str) -> str | None:
        return uvx_path

    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setattr(_display.shutil, 'which', which)

    display_banner()

    assert expected in stderr.getvalue()


def test_the_narrowest_widths_the_banner_lays_itself_out_in():
    """Pinned so that rewording a line into a longer one shows up as the cost in room that it is."""
    assert (_MIN_TEXT_WIDTH, _MIN_WIDTH_FOR_LOGO) == snapshot((46, 63))


def test_render_banner_wraps_the_text_column_to_a_narrow_terminal(render: Callable[..., str]):
    """80 columns is what a split `tmux` pane leaves, and the logo stays where it is beside it."""
    banner = render(width=80)

    assert banner == snapshot("""\
                 HEADING

                 agent: support_agent • model: openai:gpt-5.6-sol • tools: 2
      / \\          capabilities: 0
     /   \\
   /___.___\\     observability: off — see every model and tool call live, with
  /    |    \\      cost
/      |      \\    set it up free with Pydantic Logfire:
`---.._|_..---'      uvx logfire-cli wizard --task pydantic-ai
                   or use any OpenTelemetry backend:
                     https://pydantic.dev/docs/ai/logfire/#otel

                 goes away once observability is on — or PYDANTIC_AI_NO_BANNER=1\
""")
    assert max(map(len, banner.splitlines())) <= 80


def test_render_banner_drops_the_logo_for_a_terminal_with_no_room_for_both(render: Callable[..., str]):
    """Under the floor the words get the whole width: the logo is what the reader can spare."""
    banner = render(width=_MIN_WIDTH_FOR_LOGO - 1)

    assert banner == snapshot("""\
HEADING

agent: support_agent • model: openai:gpt-5.6-sol • tools: 2
  capabilities: 0

observability: off — see every model and tool call live, with
  cost
  set it up free with Pydantic Logfire:
    uvx logfire-cli wizard --task pydantic-ai
  or use any OpenTelemetry backend:
    https://pydantic.dev/docs/ai/logfire/#otel

goes away once observability is on — or
  PYDANTIC_AI_NO_BANNER=1\
""")
    assert _display._LOGO_LINES[-1] not in banner  # pyright: ignore[reportPrivateUsage]
    assert max(map(len, banner.splitlines())) <= _MIN_WIDTH_FOR_LOGO - 1


def test_no_banner_line_outruns_the_terminal_it_was_rendered_for(render: Callable[..., str]):
    """The one thing every width has to deliver: nothing for the terminal itself to break.

    A line the terminal wraps drops its tail in column zero, straight through the logo — which is
    what a banner laid out to a width the user doesn't have does at every size but that one.
    """
    for width in range(_MIN_TEXT_WIDTH, 121):
        banner = render(
            width=width,
            name='the-agent-that-has-a-rather-long-name',
            model='bedrock:us.anthropic.claude-fable-5-20260101-v1:0',
            output_type=list[str],
            capabilities=3,
        )
        assert max(map(len, banner.splitlines())) <= width, f'overflowed at {width} columns'


def test_a_terminal_wider_than_the_banner_has_anything_to_say_reads_the_same(render: Callable[..., str]):
    """Growing the column doesn't grow the copy, so nobody with room to spare sees a change."""
    assert render(width=200) == render(width=120)


def test_render_banner_colors_the_logo_and_identity(monkeypatch: pytest.MonkeyPatch, render: Callable[..., str]):
    """The logo takes `clai`'s magenta, and what identifies the agent takes the green it used."""
    banner = render(color=True, observability=False)

    # Taken off the logo rather than spelled out, so redrawing it doesn't rewrite this assertion.
    assert f'\x1b[35m{_display._LOGO_LINES[0]}\x1b[0m' in banner  # pyright: ignore[reportPrivateUsage]
    assert 'agent: \x1b[32msupport_agent\x1b[0m • model: \x1b[32mopenai:gpt-5.6-sol\x1b[0m' in banner
    # What the agent was given is counted plainly; only its identity is highlighted.
    assert 'tools: 2 • capabilities: 0' in banner


def test_render_banner_with_one_update(render: Callable[..., str]):
    assert render(updates=[('pydantic-ai', '2.46.0')], observability=False) == snapshot("""\
      / \\
     /   \\       HEADING
   /___.___\\       update available: pydantic-ai v2.46.0
  /    |    \\
/      |      \\  agent: support_agent • model: openai:gpt-5.6-sol • tools: 2 • capabilities: 0
`---.._|_..---'\
""")


def test_render_banner_announcing_the_version_check(render: Callable[..., str]):
    """Only a banner with nothing cached yet announces the check, so it never has an update to show too."""
    assert render(announce_version_check=True, observability=False) == snapshot("""\
      / \\        HEADING
     /   \\
   /___.___\\     agent: support_agent • model: openai:gpt-5.6-sol • tools: 2 • capabilities: 0
  /    |    \\
/      |      \\  checks for updates daily from the next run — or PYDANTIC_AI_NO_VERSION_CHECK=1
`---.._|_..---'\
""")


def test_render_banner_announces_the_check_under_the_hide_line(render: Callable[..., str]):
    assert render(announce_version_check=True) == snapshot("""\
                 HEADING

      / \\        agent: support_agent • model: openai:gpt-5.6-sol • tools: 2 • capabilities: 0
     /   \\
   /___.___\\     observability: off — see every model and tool call live, with cost
  /    |    \\      set it up free with Pydantic Logfire: uvx logfire-cli wizard --task pydantic-ai
/      |      \\    or use any OpenTelemetry backend: https://pydantic.dev/docs/ai/logfire/#otel
`---.._|_..---'
                 goes away once observability is on — or PYDANTIC_AI_NO_BANNER=1
                 checks for updates daily from the next run — or PYDANTIC_AI_NO_VERSION_CHECK=1\
""")


def test_render_banner_with_two_colored_updates(render: Callable[..., str]):
    banner = render(
        updates=[('pydantic-ai', '2.46.0'), ('pydantic-ai-harness', '0.8.0')],
        observability=False,
        color=True,
    )

    assert 'update available: \x1b[32mpydantic-ai v2.46.0\x1b[0m' in banner
    assert '• \x1b[32mpydantic-ai-harness v0.8.0\x1b[0m' in banner


def test_render_banner_with_updates_at_a_narrow_width(render: Callable[..., str]):
    banner = render(
        updates=[('pydantic-ai', '2.46.0'), ('pydantic-ai-harness', '0.8.0')],
        observability=False,
        width=_MIN_TEXT_WIDTH,
    )

    assert banner == snapshot("""\
HEADING
  update available: pydantic-ai v2.46.0 •
  pydantic-ai-harness v0.8.0

agent: support_agent
  model: openai:gpt-5.6-sol • tools: 2
  capabilities: 0\
""")
    assert max(map(len, banner.splitlines())) <= _MIN_TEXT_WIDTH


@pytest.mark.parametrize(
    ('output_type', 'expected'),
    [
        pytest.param(int, 'output: int', id='class'),
        pytest.param(list[str], 'output: list[str]', id='parameterized'),
        pytest.param([int, str], 'output: int | str', id='list-of-types'),
        pytest.param(summarize, 'output: summarize', id='output-function'),
        pytest.param(
            list[dict[str, list[tuple[int, str, bytes, float, complex, bool]]]],
            'output: list[dict[str, list[tuple[int, str, byt…',
            id='cut-off-when-too-long',
        ),
    ],
)
def test_render_banner_names_the_output_type(output_type: Any, expected: str, render: Callable[..., str]):
    assert expected in render(output_type=output_type)


def test_display_banner_writes_versions(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    monkeypatch.setattr(sys, 'stderr', stderr)

    display_banner()

    assert stderr.getvalue().split('\n')[0].strip() == snapshot(
        f'pydantic-ai v{__version__} • Python {_display.platform.python_version()}'
    )


def test_display_banner_with_harness(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    def distribution_version(distribution: str) -> str:
        return '1.2.3'

    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setattr(importlib.util, 'find_spec', find_anything)
    monkeypatch.setattr(metadata, 'version', distribution_version)

    display_banner()

    # Asserted on the line rather than on the output, which wraps it once the versions are long
    # enough — as a dev install with the harness already is.
    assert _display._version_line() == (  # pyright: ignore[reportPrivateUsage]
        f'pydantic-ai v{__version__} • pydantic-ai-harness v1.2.3 • Python {_display.platform.python_version()}'
    )
    assert 'pydantic-ai-harness v1.2.3' in stderr.getvalue()


def test_display_banner_with_harness_module_but_no_distribution(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    def missing_distribution(distribution: str) -> str:
        raise metadata.PackageNotFoundError

    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setattr(importlib.util, 'find_spec', find_anything)
    monkeypatch.setattr(metadata, 'version', missing_distribution)

    display_banner()

    assert 'pydantic-ai-harness' not in stderr.getvalue()


def test_displayed_banner_shows_cached_updates_then_starts_the_check(
    monkeypatch: pytest.MonkeyPatch, stderr: TTYStream
):
    started = False
    cache: _version_check.VersionCache = {'checked_at': 0, 'latest': {'pydantic-ai': '2.46.0'}}

    def start_version_check(received: _version_check.VersionCache | None) -> None:
        nonlocal started
        assert received is cache
        started = True

    monkeypatch.delenv('PYDANTIC_AI_NO_VERSION_CHECK')
    monkeypatch.setattr(sys, 'stderr', stderr)
    read_cache = Mock(return_value=cache)
    cached_updates = Mock(return_value=[('pydantic-ai', '2.46.0')])
    monkeypatch.setattr(_version_check, 'read_cache', read_cache)
    monkeypatch.setattr(_version_check, 'cached_updates', cached_updates)
    monkeypatch.setattr(_version_check, 'start_version_check', start_version_check)

    display_banner()

    assert 'update available: pydantic-ai v2.46.0' in stderr.getvalue()
    # The check was announced by an earlier banner, which is what left a cache behind.
    assert 'PYDANTIC_AI_NO_VERSION_CHECK' not in stderr.getvalue()
    read_cache.assert_called_once_with()
    cached_updates.assert_called_once_with(cache)
    assert started is True


def test_first_displayed_banner_announces_the_check(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    monkeypatch.delenv('PYDANTIC_AI_NO_VERSION_CHECK')
    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setattr(_version_check, 'read_cache', Mock(return_value=None))
    start_version_check = Mock()
    monkeypatch.setattr(_version_check, 'start_version_check', start_version_check)

    display_banner()

    assert 'PYDANTIC_AI_NO_VERSION_CHECK=1' in stderr.getvalue()
    start_version_check.assert_called_once_with(None)


async def test_async_agent_run_shows_cached_update_and_starts_due_check(
    monkeypatch: pytest.MonkeyPatch, stderr: TTYStream, tmp_path: Path
):
    """An agent run shows the cached update and starts the due check without blocking the loop.

    Not a VCR test: the update notice is asserted on the rendered banner, which needs the endpoint's
    answer held fixed, and a recording of the live endpoint changes with every release.
    """
    monkeypatch.delenv('PYDANTIC_AI_NO_VERSION_CHECK')
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    # Where the cache lives on Windows, so that no platform's run reaches the real one.
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    monkeypatch.setattr(sys, 'stderr', stderr)
    cache_file = tmp_path / 'pydantic-ai' / 'version-check.json'
    cache_file.parent.mkdir()
    cache_file.write_text(
        json.dumps({'checked_at': 0, 'latest': {'pydantic-ai': '999.0.0'}}),
        encoding='utf-8',
    )
    requests = install_transport(monkeypatch, lambda request: httpx2.Response(200, json={'pypi': {}}))
    cache_reads = 0
    read_cache = _version_check.read_cache

    def record_cache_read() -> _version_check.VersionCache | None:
        nonlocal cache_reads
        cache_reads += 1
        return read_cache()

    monkeypatch.setattr(_version_check, 'read_cache', record_cache_read)
    threads: list[threading.Thread | None] = []
    start_version_check = _version_check.start_version_check

    def record_thread(cache: _version_check.VersionCache | None) -> threading.Thread | None:
        thread = start_version_check(cache)
        threads.append(thread)
        return thread

    monkeypatch.setattr(_version_check, 'start_version_check', record_thread)

    await Agent(TestModel()).run('hello')
    assert len(threads) == 1
    thread = threads[0]
    assert thread is not None
    await anyio.to_thread.run_sync(thread.join)

    assert 'update available: pydantic-ai v999.0.0' in stderr.getvalue()
    assert cache_reads == 1
    assert len(requests) == 1


@pytest.mark.parametrize(
    ('condition', 'value'),
    [
        ('PYDANTIC_AI_NO_BANNER', ''),
        ('CI', ''),
        ('PYTEST_VERSION', ''),
        ('tty', False),
        ('enabled', False),
    ],
)
def test_display_banner_suppressed(
    condition: str, value: str | bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    if condition in _SUPPRESSING_ENV_VARS:
        monkeypatch.setenv(condition, str(value))
    elif condition == 'tty':
        monkeypatch.setattr(sys.stderr, 'isatty', lambda: value)
    else:
        monkeypatch.setattr(pydantic_ai, 'BANNER_ENABLED', value)

    display_banner()

    assert capsys.readouterr().err == ''


@pytest.mark.parametrize(
    ('condition', 'value'),
    [
        ('PYDANTIC_AI_NO_BANNER', ''),
        ('CI', ''),
        ('PYTEST_VERSION', ''),
        ('tty', False),
        ('enabled', False),
    ],
)
def test_a_banner_that_can_never_be_shown_stops_being_offered(
    condition: str, value: str | bool, monkeypatch: pytest.MonkeyPatch
):
    """Otherwise every run in a production process gathers a banner's details all over again."""
    if condition in _SUPPRESSING_ENV_VARS:
        monkeypatch.setenv(condition, str(value))
    elif condition == 'tty':
        monkeypatch.setattr(sys.stderr, 'isatty', lambda: value)
    else:
        monkeypatch.setattr(pydantic_ai, 'BANNER_ENABLED', value)

    display_banner()

    assert _display.banner_pending() is False


@pytest.mark.parametrize(
    ('agent', 'env_signal'),
    [
        pytest.param(agent, env_signal, id=f'{agent}-{env_signal}')
        for agent, signals in _CODING_AGENTS
        for env_signal in signals
    ],
)
def test_every_signal_in_the_table_names_its_agent(agent: str, env_signal: str, monkeypatch: pytest.MonkeyPatch):
    """Each row is a claim about a variable some agent sets; a typo in one would silently stop matching."""
    monkeypatch.setenv(*agent_env(env_signal))

    assert _display.detect_coding_agent() == agent


def test_nothing_in_the_environment_means_no_agent():
    assert _display.detect_coding_agent() is None


@pytest.mark.parametrize(
    ('variable', 'value', 'expected'),
    [
        pytest.param('', '', None, id='none'),
        pytest.param('CODEX_THREAD_ID', '123', 'codex', id='table-name'),
        pytest.param('AI_AGENT', 'my secret project', 'agent', id='raw-name'),
        pytest.param('AI_AGENT', '1', 'agent', id='generic-flag'),
    ],
)
def test_known_coding_agent_reports_only_table_names(
    variable: str, value: str, expected: str | None, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(_display, 'detect_coding_agent', _detect_coding_agent)
    if variable:
        monkeypatch.setenv(variable, value)

    assert _display.known_coding_agent() == expected


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        pytest.param('some-harness', 'some-harness', id='named'),
        pytest.param('1', 'agent', id='flag'),
        pytest.param('TRUE', 'agent', id='flag-uppercase'),
        pytest.param('', None, id='empty-is-not-an-agent'),
    ],
)
@pytest.mark.parametrize('var', _display._NAMED_AGENT_ENV_VARS)  # pyright: ignore[reportPrivateUsage]
def test_an_agent_can_announce_itself_by_name(
    var: str, value: str, expected: str | None, monkeypatch: pytest.MonkeyPatch
):
    """The escape hatch for a harness the table doesn't know, including one built on Pydantic AI."""
    monkeypatch.setenv(var, value)

    assert _display.detect_coding_agent() == expected


def test_the_table_wins_over_a_generic_announcement(monkeypatch: pytest.MonkeyPatch):
    """Crush sets both; the specific name is the more useful of the two."""
    monkeypatch.setenv('CRUSH', '1')
    monkeypatch.setenv('AI_AGENT', 'crush')

    assert _display.detect_coding_agent() == 'crush'


def test_pax_names_itself_even_inside_another_agent(monkeypatch: pytest.MonkeyPatch):
    """Pax sets `AI_AGENT=pax`; when Pax runs inside Claude Code, the agent running the code is Pax.

    Not a VCR test: detection only reads environment variables and makes no model or HTTP request.
    """
    monkeypatch.setenv('CLAUDECODE', '1')
    monkeypatch.setenv('AI_AGENT', 'pax')

    assert _display.detect_coding_agent() == 'pax'
    assert _display.known_coding_agent() == 'pax'


def test_a_value_matched_signal_does_not_match_another_value(monkeypatch: pytest.MonkeyPatch):
    """`REPL_ID` and an interactive `REPLIT_MODE` are a person in the Replit IDE, not an agent."""
    monkeypatch.setenv('REPL_ID', 'abc123')
    monkeypatch.setenv('REPLIT_MODE', 'interactive')

    assert _display.detect_coding_agent() is None


@pytest.mark.parametrize('agent, env_signal', [(agent, signals[0]) for agent, signals in _CODING_AGENTS])
def test_a_coding_agent_reading_stderr_is_shown_the_banner(
    agent: str, env_signal: str, monkeypatch: pytest.MonkeyPatch
):
    """An agent's `stderr` is a pipe it reads back, so the terminal check alone would reach none of them."""
    stderr = StringIO()
    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setenv(*agent_env(env_signal))

    display_banner()

    assert 'agent: support_agent' in stderr.getvalue()


def test_the_banner_an_agent_reads_is_the_one_a_person_would_have(monkeypatch: pytest.MonkeyPatch):
    """Written the same and saying the same thing, so reading along shows what they'd have seen."""
    for_a_terminal = TTYStream()
    monkeypatch.setattr(sys, 'stderr', for_a_terminal)
    display_banner()

    _display._banner_displayed = False  # pyright: ignore[reportPrivateUsage]
    for_an_agent = StringIO()
    monkeypatch.setattr(sys, 'stderr', for_an_agent)
    monkeypatch.setenv('AI_AGENT', 'some-harness')
    display_banner()

    assert for_an_agent.getvalue() == for_a_terminal.getvalue()


def test_the_banner_is_laid_out_for_the_terminal_it_is_written_to(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """`COLUMNS` is the override `shutil` and `rich` both honour, so the banner honours it too."""
    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setenv('COLUMNS', '70')

    display_banner()

    assert max(map(len, stderr.getvalue().splitlines())) <= 70


@pytest.mark.parametrize('columns', ['²', '⅓', '', '0', 'eighty', '-1', ' 70 '])
def test_a_columns_that_is_not_a_width_costs_only_the_measurement(
    columns: str, monkeypatch: pytest.MonkeyPatch, stderr: TTYStream
):
    """`'²'.isdigit()` is True and `int('²')` is not, and the banner is what a raise here would cost.

    A failed measurement lands in the `except` around the whole display, so the user would lose the
    banner outright over a `COLUMNS` nobody can read — rather than get it at the default width.
    """
    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setenv('COLUMNS', columns)

    display_banner()

    assert 'agent: support_agent • model: openai:gpt-5.6-sol • tools: 2 • capabilities: 0' in stderr.getvalue()


@pytest.mark.skipif(not imports_successful(), reason='pseudo-terminals are POSIX-only')
def test_the_banner_asks_the_terminal_itself_how_wide_it_is(monkeypatch: pytest.MonkeyPatch):
    """`COLUMNS` is unset in most shells, so the size has to come from the terminal on the far end.

    The one that matters for a `tmux` pane: nothing in the environment says how wide it is, and the
    banner has to ask the stream it's writing to rather than assume the width it was designed for.
    """
    reader, terminal = os.openpty()
    try:
        with open(terminal, 'w', encoding='utf-8') as stderr:
            fcntl.ioctl(stderr, termios.TIOCSWINSZ, struct.pack('HHHH', 24, 70, 0, 0))
            monkeypatch.setattr(sys, 'stderr', stderr)
            display_banner()

        chunks: list[bytes] = []
        while True:
            try:
                chunk = os.read(reader, 1 << 16)
            except OSError as e:
                if e.errno != errno.EIO:
                    raise
                break
            if not chunk:
                break
            chunks.append(chunk)
        output = b''.join(chunks).decode()
    finally:
        os.close(reader)

    # Laid out for the pane it was written to, rather than for the 100 columns nobody promised.
    assert max(map(len, output.splitlines())) <= 70
    assert _display._LOGO_LINES[-1] in output  # pyright: ignore[reportPrivateUsage]


def test_a_banner_with_no_terminal_to_measure_keeps_the_width_it_was_designed_for(
    monkeypatch: pytest.MonkeyPatch,
):
    """A pipe has no width to report, and the banner guesses at neither a narrow one nor a wide one."""
    stderr = StringIO()
    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setenv('AI_AGENT', 'some-harness')

    display_banner()

    # A narrower layout would have wrapped this, and a wider one would have taken the next line up.
    assert 'agent: support_agent • model: openai:gpt-5.6-sol • tools: 2 • capabilities: 0' in stderr.getvalue()


def test_an_agent_is_not_written_the_colour_codes_a_terminal_gets(monkeypatch: pytest.MonkeyPatch):
    """A pipe renders none of them, so they'd reach the agent — and the user reading along — raw."""
    monkeypatch.delenv('NO_COLOR')
    stderr = StringIO()
    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setenv('AI_AGENT', 'some-harness')

    display_banner()

    assert '\x1b[' not in stderr.getvalue()


def test_an_agent_does_not_override_a_suppressed_banner(monkeypatch: pytest.MonkeyPatch):
    """`CI` and the rest say the output is nobody's to read, whoever started the process."""
    stderr = StringIO()
    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setenv('AI_AGENT', 'some-harness')
    monkeypatch.setenv('CI', '')

    display_banner()

    assert stderr.getvalue() == ''


def test_the_fork_handler_hands_back_a_lock_nobody_holds():
    """Asserted directly as well as through a fork, which runs it in a child that reports no coverage."""
    original = _display._banner_lock  # pyright: ignore[reportPrivateUsage]
    original.acquire()  # the state a `fork` can copy into the child
    try:
        _display._replace_lock_inherited_from_fork()  # pyright: ignore[reportPrivateUsage]
        replacement = _display._banner_lock  # pyright: ignore[reportPrivateUsage]
        assert replacement is not original
        assert not replacement.locked()
    finally:
        original.release()
        _display._banner_lock = original  # pyright: ignore[reportPrivateUsage]


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='fork is POSIX-only')
# Forking while another thread holds the lock is the scenario under test. Python 3.12+ warns about forking a
# multithreaded process; from 3.15, `os.fork()` raises that warning under this suite's `error` filter instead
# of swallowing it.
@pytest.mark.filterwarnings(
    'ignore:This process .* is multi-threaded, use of fork\\(\\) may lead to deadlocks:DeprecationWarning'
)
def test_a_banner_does_not_hang_a_process_forked_mid_claim():
    """`fork` clones one thread, so a lock another was holding is held forever in the child.

    Run in a child of our own rather than with a fake lock, because the bug is in what `fork`
    actually copies: the child inherits the acquired lock with no thread left to release it, and
    its first `claim_banner()` blocks for good.
    """
    held, release = threading.Event(), threading.Event()

    def hold_the_lock() -> None:
        with _display._banner_lock:  # pyright: ignore[reportPrivateUsage]
            held.set()
            release.wait(10)

    threading.Thread(target=hold_the_lock, daemon=True).start()
    assert held.wait(5), 'the holder never got the lock'

    pid = os.fork()
    if pid == 0:  # pragma: no cover  # the child never reports back to coverage
        signal.alarm(5)
        try:
            claimed = _display.claim_banner()
        except BaseException:
            os._exit(42)
        os._exit(0 if claimed else 1)

    try:
        _, status = os.waitpid(pid, 0)
    finally:
        release.set()

    # A blocked child is killed by its own `SIGALRM`; anything else means it got through.
    assert os.waitstatus_to_exitcode(status) == 0


class BrokenStream(TTYStream):
    """A terminal that can't encode the banner, as `LC_ALL=C` gives you."""

    def write(self, s: str) -> int:
        raise UnicodeEncodeError('ascii', s, 0, 1, 'ordinal not in range(128)')


def test_a_banner_that_cannot_be_written_is_dropped(monkeypatch: pytest.MonkeyPatch):
    """A courtesy that fails is not worth an agent run: this used to raise straight through `iter()`."""
    monkeypatch.setattr(sys, 'stderr', BrokenStream())
    agent = Agent(TestModel())

    result = agent.run_sync('hello')

    assert result.output == snapshot('success (no tool calls)')


@pytest.mark.parametrize('watching', [False, True], ids=['unwatched', 'agent-watching'])
def test_a_banner_is_not_written_to_a_stderr_that_is_not_there(
    watching: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """`sys.stderr` is `None` under `pythonw`, where `print(file=None)` would divert to `stdout`.

    An agent reading the output doesn't have to be at a terminal, so it gets past the check that
    used to rule this out; having a reader says nothing about there being somewhere to write.
    """
    monkeypatch.setattr(sys, 'stderr', None)
    if watching:
        monkeypatch.setenv('AI_AGENT', 'some-harness')

    display_banner()

    assert capsys.readouterr().out == ''
    assert _display.banner_pending() is False


def test_a_stderr_that_cannot_be_asked_is_not_a_terminal(monkeypatch: pytest.MonkeyPatch):
    """`isatty()` raises on a closed stream, which is where a long-lived process can leave `stderr`."""

    class ClosedStream(TTYStream):
        def isatty(self) -> bool:
            raise ValueError('I/O operation on closed file')

    monkeypatch.setattr(sys, 'stderr', ClosedStream())

    display_banner()

    assert _display.banner_pending() is False


def test_an_unnameable_harness_is_left_out_of_the_versions(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """`find_spec` raises for a module whose `__spec__` is None, and for what a custom importer hates."""

    def find_spec_that_raises(name: str) -> None:
        raise ValueError(f'{name}.__spec__ is None')

    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setattr(importlib.util, 'find_spec', find_spec_that_raises)
    monkeypatch.setitem(sys.modules, 'logfire', None)

    display_banner()

    assert 'pydantic-ai-harness' not in stderr.getvalue()
    assert f'pydantic-ai v{__version__}' in stderr.getvalue()


def test_display_banner_once_per_process(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    monkeypatch.setattr(sys, 'stderr', stderr)
    display_banner()
    assert stderr.getvalue()

    stderr.seek(0)
    stderr.truncate()
    display_banner(name='second_agent')

    assert stderr.getvalue() == ''


def test_claimed_banner_is_not_displayed(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """How `clai` stops a run from printing a second banner over the answer to the first prompt."""
    start_version_check = Mock()
    monkeypatch.delenv('PYDANTIC_AI_NO_VERSION_CHECK')
    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setattr(_version_check, 'start_version_check', start_version_check)
    assert _display.claim_banner() is True
    assert _display.claim_banner() is False

    display_banner()

    assert stderr.getvalue() == ''
    start_version_check.assert_not_called()


def test_banner_is_shown_by_agent_run(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    monkeypatch.setattr(sys, 'stderr', stderr)
    agent = Agent(TestModel(), name='support_agent')

    agent.run_sync('hello')

    assert 'agent: support_agent • model: test:test • tools: 0 • capabilities: 0' in stderr.getvalue()


_LIBRARY_FILE = '/venv/lib/python3.13/site-packages/some_library/runner.py'

_RUN_SYNC_SOURCE = 'def run(agent):\n    return agent.run_sync("hello")\n'
_RUN_SOURCE = 'async def run(agent):\n    return await agent.run("hello")\n'
_WAIT_FOR_SOURCE = 'import asyncio\nasync def run(agent):\n    return await asyncio.wait_for(agent.run("hello"), 10)\n'
_STREAM_EVENTS_SOURCE = (
    'async def run(agent):\n'
    '    async with agent.run_stream_events("hello") as events:\n'
    '        async for _ in events:\n'
    '            pass\n'
)


def _compiled_as(source: str, filename: str, module: str = 'some_library.runner') -> dict[str, Any]:
    """The namespace of `source` compiled as if it were `module` living at `filename`, like an installed package."""
    namespace: dict[str, Any] = {'__name__': module}
    exec(compile(source, filename, 'exec'), namespace)
    return namespace


@pytest.mark.parametrize(
    'filename',
    [
        _LIBRARY_FILE,
        '/usr/lib/python3/dist-packages/some_library/runner.py',
        # A system Python keeps `site-packages` inside its standard library directory.
        os.path.join(sysconfig.get_paths()['stdlib'], 'site-packages', 'some_library', 'runner.py'),
    ],
)
def test_banner_is_not_shown_for_a_run_an_installed_package_started(
    monkeypatch: pytest.MonkeyPatch, stderr: TTYStream, filename: str
):
    """A library or platform runs agents for its own users, who didn't ask for the banner."""
    monkeypatch.setattr(sys, 'stderr', stderr)
    agent = Agent(TestModel(), name='support_agent')

    _compiled_as(_RUN_SYNC_SOURCE, filename)['run'](agent)
    assert stderr.getvalue() == ''

    # The claim is left for the user's own agent.
    agent.run_sync('hello')
    assert 'agent: support_agent' in stderr.getvalue()


@pytest.mark.parametrize(
    'source',
    [
        pytest.param(_RUN_SOURCE, id='run'),
        # `wait_for` awaits the run in a coroutine of its own, which is part of the caller's chain.
        pytest.param(
            _WAIT_FOR_SOURCE,
            id='wait_for',
            marks=pytest.mark.skipif(
                sys.version_info < (3, 12),
                reason="Before 3.12, `wait_for` runs the run in a task of its own, which keeps today's banner",
            ),
        ),
        # `run_stream_events()` runs the agent in its own task, so the caller's stack is read before it starts.
        pytest.param(_STREAM_EVENTS_SOURCE, id='run_stream_events'),
    ],
)
async def test_banner_is_not_shown_for_an_async_run_an_installed_package_started(
    monkeypatch: pytest.MonkeyPatch, stderr: TTYStream, source: str
):
    """An installed package's coroutine starting a run is on the same stack as the run, like a sync caller."""
    monkeypatch.setattr(sys, 'stderr', stderr)

    await _compiled_as(source, _LIBRARY_FILE)['run'](Agent(TestModel()))

    assert stderr.getvalue() == ''
    assert _display.banner_pending() is True


async def test_banner_is_shown_for_a_run_a_ui_adapter_streams_to_an_installed_server(
    monkeypatch: pytest.MonkeyPatch, stderr: TTYStream
):
    """The web framework pulling a UI adapter's stream is installed, but the app serving it is the user's."""
    monkeypatch.setattr(sys, 'stderr', stderr)
    adapter = _compiled_as(_STREAM_EVENTS_SOURCE, 'pydantic_ai/ui/some_adapter.py', 'pydantic_ai.ui.some_adapter')
    server = _compiled_as(
        'async def respond(stream, agent):\n    await stream(agent)\n',
        '/venv/lib/python3.13/site-packages/some_server/responses.py',
        'some_server.responses',
    )

    await server['respond'](adapter['run'], Agent(TestModel(), name='support_agent'))

    assert 'agent: support_agent' in stderr.getvalue()


def test_banner_is_shown_for_a_run_whose_starter_is_past_an_event_loop(
    monkeypatch: pytest.MonkeyPatch, stderr: TTYStream
):
    """Below a loop the frames are whoever drives it, like `uvicorn` serving the user's app, so the banner stays."""
    monkeypatch.setattr(sys, 'stderr', stderr)
    server = _compiled_as(
        'import asyncio\ndef serve(coroutine):\n    return asyncio.run(coroutine)\n',
        '/venv/lib/python3.13/site-packages/some_server/loop.py',
        'some_server.loop',
    )

    server['serve'](Agent(TestModel(), name='support_agent').run('hello'))

    assert 'agent: support_agent' in stderr.getvalue()


async def test_banner_is_shown_for_a_run_an_anyio_task_group_starts(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """`anyio` runs a task through a frame of its own, which is installed, but the user started the run."""
    monkeypatch.setattr(sys, 'stderr', stderr)

    async with anyio.create_task_group() as tg:
        tg.start_soon(Agent(TestModel(), name='support_agent').run, 'hello')

    assert 'agent: support_agent' in stderr.getvalue()


def test_banner_is_shown_for_a_run_on_its_own_thread(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """Nothing but `threading` sits above a thread's run, which says nothing about who started it."""
    monkeypatch.setattr(sys, 'stderr', stderr)
    # `run_sync` gives a thread without an event loop one that nothing closes. Closed here, as otherwise the garbage
    # collector finds it unclosed in whichever test is running once the thread is gone.
    get_event_loop = graph_utils.get_event_loop
    loops: list[asyncio.AbstractEventLoop] = []

    def recorded_event_loop() -> asyncio.AbstractEventLoop:
        loops.append(get_event_loop())
        return loops[-1]

    monkeypatch.setattr(graph_utils, 'get_event_loop', recorded_event_loop)
    thread = threading.Thread(target=Agent(TestModel(), name='support_agent').run_sync, args=('hello',))

    thread.start()
    thread.join()
    (loop,) = loops
    loop.close()

    assert 'agent: support_agent' in stderr.getvalue()


def test_banner_counts_every_tool_the_model_is_offered(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """Tools reach an agent by more routes than `@agent.tool`, and the run resolves all of them."""

    def double(value: int) -> int:
        return value * 2

    def halve(value: int) -> int:
        return value // 2

    monkeypatch.setattr(sys, 'stderr', stderr)
    agent = Agent(TestModel(), toolsets=[FunctionToolset([double, halve])])

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    agent.run_sync('hello')

    assert 'tools: 3' in stderr.getvalue()


def test_banner_is_shown_by_a_run_that_resumes_a_suspended_turn(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """Resuming a paused turn reaches the first request by its own path, which used to skip this."""
    monkeypatch.setattr(sys, 'stderr', stderr)
    model = ScriptedContinuationModel(
        responses=[scripted_response(texts=['done'], provider_response_id='c2', input_tokens=1, output_tokens=1)]
    )
    agent = Agent(model, name='resumed_agent')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('go')]),
        scripted_response(
            texts=['part one '], state='suspended', provider_response_id='c1', input_tokens=1, output_tokens=1
        ),
    ]

    agent.run_sync(message_history=history)

    assert 'agent: resumed_agent' in stderr.getvalue()


def test_banner_does_not_count_output_tools(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """The output type is reported in its own right, so counting its tool would double-count it."""

    class Answer(BaseModel):
        answer: str

    monkeypatch.setattr(sys, 'stderr', stderr)

    Agent(TestModel(), output_type=Answer).run_sync('hello')

    assert 'output: Answer • tools: 0' in stderr.getvalue()


def test_banner_reports_the_model_the_run_selected(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """A run-level `model=` wins over the agent's own, as the run's first step is what settles it."""
    monkeypatch.setattr(sys, 'stderr', stderr)
    agent = Agent(TestModel())

    agent.run_sync('hello', model=TestModel(custom_output_text='hi'))

    assert 'model: test:test' in stderr.getvalue()


def test_banner_reports_the_run_output_type(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """A run-level `output_type=` overrides what the agent was built with."""
    monkeypatch.setattr(sys, 'stderr', stderr)
    agent = Agent(TestModel())

    agent.run_sync('hello', output_type=int)

    assert 'output: int' in stderr.getvalue()


def test_registered_capabilities_are_counted(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """Only what the user registered — every agent gets infrastructure capabilities injected."""

    class Coder(AbstractCapability[object]):
        pass

    monkeypatch.setattr(sys, 'stderr', stderr)
    agent = Agent(TestModel(), capabilities=[Coder()])

    agent.run_sync('hello')

    assert 'tools: 0 • capabilities: 1' in stderr.getvalue()


def test_run_capabilities_are_counted(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    class Coder(AbstractCapability[object]):
        pass

    monkeypatch.setattr(sys, 'stderr', stderr)
    agent = Agent(TestModel(), capabilities=[Coder()])

    agent.run_sync('hello', capabilities=[Coder()])

    assert 'tools: 0 • capabilities: 2' in stderr.getvalue()


def test_agent_without_capabilities_counts_zero(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """Zero is worth saying: the infrastructure capabilities every agent gets aren't the user's."""
    monkeypatch.setattr(sys, 'stderr', stderr)

    Agent(TestModel()).run_sync('hello')

    assert 'capabilities: 0' in stderr.getvalue()


def test_instrumented_agent_run_is_silent(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    monkeypatch.setattr(sys, 'stderr', stderr)
    agent = Agent(TestModel())
    agent.instrument = True

    agent.run_sync('hello')

    assert stderr.getvalue() == ''


def test_run_instrumented_by_an_explicit_capability_is_silent(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """The banner defers to the `Instrumentation` capability that instruments the run, not just `instrument`."""
    monkeypatch.setattr(sys, 'stderr', stderr)

    Agent(TestModel()).run_sync('hello', capabilities=[Instrumentation()])

    assert stderr.getvalue() == ''


def test_an_instrumented_run_leaves_the_banner_for_another_agent(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """Instrumentation is the agent's, not the process's, so it doesn't speak for the ones after it."""
    monkeypatch.setattr(sys, 'stderr', stderr)
    instrumented = Agent(TestModel())
    instrumented.instrument = True

    instrumented.run_sync('hello')
    assert _display.banner_pending() is True

    Agent(TestModel(), name='uninstrumented_agent').run_sync('hello')
    assert 'agent: uninstrumented_agent' in stderr.getvalue()


def test_a_run_that_has_no_banner_to_show_gathers_nothing(monkeypatch: pytest.MonkeyPatch, stderr: TTYStream):
    """A courtesy nobody will see shouldn't cost every run of every instrumented agent to skip."""
    monkeypatch.setattr(sys, 'stderr', stderr)
    counted = 0

    def counting_count(capability: AbstractCapability[Any]) -> int:
        nonlocal counted
        counted += 1
        return _registered_capability_count(capability)

    monkeypatch.setattr(pydantic_ai.agent, '_registered_capability_count', counting_count)

    instrumented = Agent(TestModel())
    instrumented.instrument = True
    for _ in range(3):
        instrumented.run_sync('hello')
    assert counted == 0

    plain = Agent(TestModel())
    for _ in range(3):
        plain.run_sync('hello')
    # Only the run that actually shows the banner; the claim it spends covers the two after it.
    assert counted == 1
