"""Isolate settings and provider access for every Pax test."""

import logging
import os
import sys
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from threading import Thread

import keyring
import pytest
from keyring.errors import PasswordDeleteError
from rich.style import Style

from pydantic_ai import models
from pydantic_ai_pax import warm_imports
from pydantic_ai_pax.config import Settings, credential_store
from pydantic_ai_pax.config.settings_store import SettingsStore
from tests.pax import home
from tests.pax.cli_runner import CliRunner

# Keep browser-only fixtures out of ordinary test collection.
collect_ignore: list[str] = ['browser'] if os.environ.get('PAX_BROWSER_TESTS') != '1' else []


@pytest.fixture(scope='session')
def anyio_backend() -> str:
    """Pax's terminal and cancellation primitives require asyncio.

    Session-scoped like the root override so module-scoped async fixtures can depend on it.
    """
    return 'asyncio'


@dataclass
class FakeGh:
    """The fake `gh`'s state: tokens per host, the next `auth login` outcome, and opened URLs."""

    state: Path
    opened: list[str] = field(default_factory=list[str])

    def sign_in(self, host: str = 'github.com', token: str = 'gho_saved') -> None:
        (self.state / host).write_text(token)

    def next_login(self, mode: str) -> None:
        """`ok`, `fail`, `hang` (after the code), `stubborn` (`hang`, ignoring SIGTERM), `silent` (before it), `early`, `no-token`, `stall-token` (then `auth token` hangs), or `daemon` (`ok`, leaving a child holding the output open; its PID is in `daemon`)."""
        (self.state / 'login').write_text(mode)

    def hang_on_token(self) -> None:
        (self.state / 'token-hang').write_text('')

    def hang_on_api(self) -> None:
        (self.state / 'api-hang').write_text('')

    def calls(self) -> list[str]:
        path = self.state / 'calls'
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture(autouse=True)
def fake_gh(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> FakeGh:
    """Never run the real GitHub CLI or open a browser: either would touch the developer's own login."""
    fake = FakeGh(state=tmp_path_factory.mktemp('fake-gh'))
    monkeypatch.setenv('FAKE_GH_STATE', str(fake.state))
    script = Path(__file__).with_name('fake_gh_cli.py')
    monkeypatch.setattr('pydantic_ai_pax.gh_cli.gh_command', lambda: [sys.executable, str(script)])

    def open_browser(url: str) -> bool:
        fake.opened.append(url)
        return True

    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.github.OPEN_BROWSER', open_browser)
    return fake


@pytest.fixture(autouse=True)
def no_version_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn the version check off: announcing it writes the developer's own cache and marks the worker as announced."""
    monkeypatch.setenv('PYDANTIC_AI_NO_VERSION_CHECK', '1')


@pytest.fixture(autouse=True)
def no_native_clipboard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Copy out through OSC 52 only: the local clipboard command would replace the developer's clipboard."""
    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.text_clipboard.copy_command', lambda: None)
    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.image_input.windows_powershell', lambda: None)


@pytest.fixture(autouse=True)
def finished_import_warming(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Wait for the import warm-up a test starts: left running, it imports during the tests after it on the worker.

    An import that lands while pytester's teardown iterates `sys.modules` fails that test with `dictionary keys changed
    during iteration`.
    """
    started: list[Thread] = []
    start = warm_imports.start

    def start_and_record(modules: Sequence[str] = warm_imports.FIRST_USE_MODULES) -> Thread:
        started.append(thread := start(modules))
        return thread

    monkeypatch.setattr(warm_imports, 'start', start_and_record)
    yield
    for thread in started:
        thread.join()


@pytest.fixture(autouse=True)
def fresh_rich_styles() -> None:
    """Build styles afresh: Rich keeps a cached style's first escape codes, whatever colour system a later console uses."""
    Style.parse.cache_clear()
    Style._add.cache_clear()  # pyright: ignore[reportPrivateUsage] -- `Style + Style` caches its result here.


@pytest.fixture(scope='session')
def runtime_root() -> Iterator[Path]:
    """Clean up after test-scoped OS monkeypatches have been restored."""
    with TemporaryDirectory(prefix='c2-runtime-', dir='/tmp' if os.name == 'posix' else None) as root:
        yield Path(root)


@pytest.fixture(autouse=True)
def runtime_directory(runtime_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep live-control sockets private, short, and outside the developer's real runtime directory."""
    directory = Path(mkdtemp(prefix='r-', dir=runtime_root))
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(directory))
    return directory


@pytest.fixture
def store(tmp_path: Path) -> SettingsStore:
    """A session's settings database, in this test's own folder."""
    return SettingsStore(tmp_path / 'store.db')


@pytest.fixture(autouse=True)
def isolated_environment(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Redirect default databases, including subprocesses, away from user data."""
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'config'))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    # Lets `fake_home()` tell this temporary home from a real one, so a test run without this fixture fails instead.
    monkeypatch.setattr(home, 'isolated_root', tmp_path_factory.getbasetemp())
    # State such as the web UI's orchestrator chat, which `XDG_STATE_HOME` would otherwise keep outside `HOME`.
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    # Away from this repository's own files, such as the Agent Skills the `coder` plugin would load.
    monkeypatch.chdir(tmp_path_factory.mktemp('work'))
    monkeypatch.delenv('PAX_MODEL', raising=False)
    monkeypatch.delenv('CLAI_MODEL', raising=False)
    # Claude Code and Codex sessions are read from the isolated home, never the developer's own.
    monkeypatch.delenv('CLAUDE_CONFIG_DIR', raising=False)
    monkeypatch.delenv('CODEX_HOME', raising=False)
    for name in (
        'LOGFIRE_TOKEN',
        'LOGFIRE_API_KEY',
        'OTEL_EXPORTER_OTLP_ENDPOINT',
        'OTEL_EXPORTER_OTLP_TRACES_ENDPOINT',
        'OTEL_EXPORTER_OTLP_METRICS_ENDPOINT',
        'OTEL_EXPORTER_OTLP_LOGS_ENDPOINT',
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('LOGFIRE_CREDENTIALS_DIR', str(tmp_path / 'logfire'))
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)
    credentials: dict[tuple[str, str], str] = {}

    def get_password(service: str, account: str) -> str | None:
        return credentials.get((service, account))

    def set_password(service: str, account: str, value: str) -> None:
        credentials[service, account] = value

    def delete_password(service: str, account: str) -> None:
        if credentials.pop((service, account), None) is None:
            raise PasswordDeleteError(account)

    monkeypatch.setattr(keyring, 'get_password', get_password)
    monkeypatch.setattr(keyring, 'set_password', set_password)
    monkeypatch.setattr(keyring, 'delete_password', delete_password)
    monkeypatch.setenv('PYTHON_KEYRING_BACKEND', 'keyring.backends.null.Keyring')
    # The encryption key is read once per process; each test gets a fresh keyring, so a fresh read.
    credential_store._stored_key.cache_clear()  # pyright: ignore[reportPrivateUsage]
    credential_store._PLAINTEXT_WARNED.clear()  # pyright: ignore[reportPrivateUsage]
    credential_store._ENCRYPTED_SKIPPED_WARNED.clear()  # pyright: ignore[reportPrivateUsage]
    credential_store._secret_service_lock = None  # pyright: ignore[reportPrivateUsage]
    credential_store._NO_OLDER_ENTRY.clear()  # pyright: ignore[reportPrivateUsage]


_SHIPPED_CODE_MODE_DEFAULT: bool = bool(Settings.model_fields['code_mode'].default)


def set_code_mode_default(value: bool) -> None:
    """Update `Settings.code_mode`'s default only when it changes, avoiding per-test schema rebuilds."""
    setting = Settings.model_fields['code_mode']
    if setting.default != value:
        setting.default = value
        Settings.model_rebuild(force=True)


@pytest.fixture(scope='module', autouse=True)
def _restore_code_mode_default_per_module() -> Iterator[None]:
    """Restore the shipped `code_mode` default between modules so module-scoped fixtures see it."""
    set_code_mode_default(_SHIPPED_CODE_MODE_DEFAULT)
    yield
    set_code_mode_default(_SHIPPED_CODE_MODE_DEFAULT)


@pytest.fixture
def native_tools() -> bool:
    """Default code mode to off, so shells run native tools unless a test turns it on.

    Pax turns code mode on by default, folding tools into `run_code`, but most shell tests script
    native tool calls with `TestModel`. Override this fixture to test the real default.
    """
    return True


@pytest.fixture(autouse=True)
def _apply_code_mode_default(native_tools: bool | None) -> None:
    set_code_mode_default(False if native_tools else _SHIPPED_CODE_MODE_DEFAULT)


def stored_accounts() -> set[str]:
    """Accounts with a saved credential: each is an encrypted file, while the keyring only holds their key."""
    directory = credential_store.credentials_path().parent
    return {path.stem.removeprefix('credentials-') for path in directory.glob('credentials-*.enc')}


@contextmanager
def unconfigured_logging() -> Generator[None]:
    """Logging as the CLI leaves it, with no handler, inside the test body.

    pytest's own root handlers would hide `logging.lastResort`, and it adds them again for the call phase, so a
    fixture cannot remove them; restoring the same list before the call phase ends lets pytest remove its own.
    """
    root = logging.getLogger()
    handlers = root.handlers
    root.handlers = []
    try:
        yield
    finally:
        root.handlers = handlers


@pytest.fixture
def vault(monkeypatch: pytest.MonkeyPatch) -> dict[tuple[str, str], str]:
    """A keyring that also deletes, for tests that sign out."""
    entries: dict[tuple[str, str], str] = {}

    def get(service: str, account: str) -> str | None:
        return entries.get((service, account))

    def set_value(service: str, account: str, value: str) -> None:
        entries[service, account] = value

    def delete(service: str, account: str) -> None:
        if (service, account) not in entries:
            raise PasswordDeleteError('Not found')  # pragma: no cover
        del entries[service, account]

    monkeypatch.setattr(keyring, 'get_password', get)
    monkeypatch.setattr(keyring, 'set_password', set_value)
    monkeypatch.setattr(keyring, 'delete_password', delete)
    return entries


@pytest.fixture
def isolated_git_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep user, system, and CI Git config out of a test's repositories."""
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    monkeypatch.delenv('GIT_CONFIG_COUNT', raising=False)
    monkeypatch.delenv('GIT_CONFIG_PARAMETERS', raising=False)


@pytest.fixture
def run_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> CliRunner:
    """Run `pax` in this process; see `CliRunner`."""
    return CliRunner(monkeypatch=monkeypatch, capsys=capsys)
