"""Check startup import boundaries in fresh interpreters, without timing thresholds."""

import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pydantic_ai_pax import warm_imports
from tests._timeouts import READINESS_WAIT_TIMEOUT

pytestmark = pytest.mark.subprocess(reason='asserts what a fresh `pydantic_ai_pax` process imports at startup')


@pytest.mark.parametrize(
    ('args', 'exit_code'),
    [(['--help'], 0), (['--unknown-option'], 2), (['-p', 'hello', '--resume'], 2)],
)
def test_argument_parsing_does_not_load_agent(args: list[str], exit_code: int, tmp_path: Path) -> None:
    script = """
import sys
from pydantic_ai_pax.__main__ import main
try:
    main()
finally:
    assert 'pydantic_ai' not in sys.modules
    assert 'pydantic_ai_pax.app' not in sys.modules
    assert 'pydantic_ai_pax.cli.headless' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, '-c', script, *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=READINESS_WAIT_TIMEOUT,
        check=False,
    )
    assert result.returncode == exit_code, result.stderr
    assert 'AssertionError' not in result.stderr


def test_splash_paints_before_settings_load_pydantic() -> None:
    # Building the first Pydantic model loads every installed Pydantic plugin, Logfire's among them.
    script = """
import sys
import pydantic_ai_pax.ui.rendering.splash
for name in ('pydantic', 'pydantic_ai_pax.config'):
    assert name not in sys.modules, name
"""
    result = subprocess.run(
        [sys.executable, '-c', script], capture_output=True, text=True, timeout=READINESS_WAIT_TIMEOUT, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.slow(
    reason='fresh interpreter builds the Pax app to a ready prompt, then warming imports deferred SDKs and MCP stack'
)
def test_prompt_ready_without_provider_or_model_menu_imports(tmp_path: Path) -> None:
    script = """
import gc
import sys
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from pydantic_ai import models
from pydantic_ai_pax import warm_imports
from pydantic_ai_pax.__main__ import main
models.ALLOW_MODEL_REQUESTS = False
requested = []
start = warm_imports.start
def hold_warming(modules=warm_imports.FIRST_USE_MODULES):
    requested.append(modules)
    return start(())
warm_imports.start = hold_warming
async def read(self, *args, **kwargs):
    completions = self.completer.get_completions(Document('/login ', 7), CompleteEvent())
    assert {item.text for item in completions} == {'openai-codex', 'github-copilot', 'claude-agent'}
    warmed = ('openai', 'anthropic', *warm_imports.FIRST_USE_MODULES)
    for name in (*warmed, 'pydantic_ai_pax.cli.headless'):
        assert name not in sys.modules, name
    # The MCP client stack takes most of a second; the `mcp` and `observability` plugins load without it.
    assert 'pydantic_ai_pax.mcp' in sys.modules and 'pydantic_ai_pax.builtin_plugins.logfire' in sys.modules
    for name in ('fastmcp', 'mcp', 'pydantic_ai.mcp'):
        assert name not in sys.modules, name
    # The HTTPX instrumentors serve an opt-in setting.
    assert 'opentelemetry.instrumentation.httpx' not in sys.modules
    assert requested == [warm_imports.FIRST_USE_MODULES]
    # Startup's imports are frozen out of later collections, and the collector runs again.
    assert gc.isenabled() and gc.get_freeze_count() > 0
    print('PROMPT_READY')
    # Modules that only name provider settings types must not load the SDKs: test modules import them,
    # and loading the Anthropic SDK used to add about half a second to every collecting worker.
    import pydantic_ai_pax.models.model_options
    import pydantic_ai_pax.runtime.speculative_mode
    assert 'openai' not in sys.modules and 'anthropic' not in sys.modules
    start().join()
    for name in warmed:
        assert name in sys.modules, name
    assert 'pydantic_ai_pax.cli.headless' not in sys.modules
    print('WARMED')
    return '/exit'
PromptSession.prompt_async = read
main()
"""
    result = subprocess.run(
        [sys.executable, '-c', script, '-m', 'test'],
        cwd=tmp_path,
        env=dict(os.environ, CLAI_NO_SPLASH='1'),
        capture_output=True,
        text=True,
        timeout=READINESS_WAIT_TIMEOUT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert 'PROMPT_READY' in result.stdout
    assert 'WARMED' in result.stdout


def test_warming_failure_is_logged_not_raised(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger=warm_imports.__name__):
        warm_imports.start(('pydantic_ai_pax._no_such_module', 'pydantic_ai_pax.models.compatible')).join()
    assert 'pydantic_ai_pax.models.compatible' in sys.modules
    assert [record.getMessage() for record in caplog.records] == ['Could not warm pydantic_ai_pax._no_such_module']


def test_stopped_warming_imports_no_further_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: warming makes no model request, so there is nothing to record."""

    imported: list[str] = []

    def import_module(name: str) -> None:
        imported.append(name)
        warming.stop()

    monkeypatch.setattr(warm_imports, 'importlib', SimpleNamespace(import_module=import_module))
    warming = warm_imports.Warming(('first', 'second'))
    warming.start()
    warming.join()
    assert imported == ['first']
