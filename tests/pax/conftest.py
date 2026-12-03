"""Isolate settings and provider access for every Pax test."""

import os
import sys
from collections.abc import AsyncGenerator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event, Thread, current_thread, main_thread
from typing import Literal

import anyio
import keyring
import pytest
from anyio.abc import TaskGroup
from keyring.errors import PasswordDeleteError
from rich.style import Style

from pydantic_ai import models
from pydantic_ai_pax import warm_imports
from pydantic_ai_pax.config import Settings, credential_store
from pydantic_ai_pax.runtime.processes import native_executable
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.cli_runner import CliRunner

# Keep browser-only fixtures out of ordinary test collection.
collect_ignore: list[str] = ['browser'] if os.environ.get('CLAI2_BROWSER_TESTS') != '1' else []

NativeCli = Callable[[Literal['git', 'gh']], str]


@dataclass
class HeldWorker:
    """Own a blocked filesystem worker and its completion."""

    started: anyio.Event = field(default_factory=anyio.Event)
    release: Event = field(default_factory=Event)
    finished: Event = field(default_factory=Event)

    def wait(self) -> None:
        try:
            anyio.from_thread.run_sync(self.started.set)
            self.release.wait(READINESS_WAIT_TIMEOUT)
        finally:
            self.finished.set()

    def resolve(self, program: str) -> str:
        self.wait()
        return program

    @asynccontextmanager
    async def task_group(self) -> AsyncGenerator[TaskGroup]:
        try:
            async with anyio.create_task_group() as group:
                try:
                    yield group
                finally:
                    # Release before the group waits for a cancellation-shielded child.
                    self.release.set()
        finally:
            self.release.set()
            with anyio.CancelScope(shield=True):
                assert await anyio.to_thread.run_sync(self.finished.wait, READINESS_WAIT_TIMEOUT)


@pytest.fixture
async def held_worker() -> HeldWorker:
    return HeldWorker()


@pytest.fixture
def threaded_cli() -> NativeCli:
    """Resolve real paths while requiring callers to leave the event loop's thread."""

    def resolve(program: Literal['git', 'gh']) -> str:
        assert current_thread() is not main_thread()
        return native_executable(program, windows=True)

    return resolve


@pytest.fixture
def anyio_backend() -> str:
    """Pax's terminal and cancellation primitives require asyncio."""
    return 'asyncio'


@dataclass
class FakeGh:
    """The fake `gh`'s state: tokens per host, the next `auth login` outcome, and opened URLs."""

    state: Path
    opened: list[str] = field(default_factory=list[str])

    def sign_in(self, host: str = 'github.com', token: str = 'gho_saved') -> None:
        (self.state / host).write_text(token)

    def next_login(self, mode: str) -> None:
        """`ok`, `fail`, `hang` (after the code), `silent` (before it), `early`, `no-token`, or `stall-token` (then `auth token` hangs)."""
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
def no_native_clipboard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Copy out through OSC 52 only: the local clipboard command would replace the developer's clipboard."""
    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.text_clipboard.copy_command', lambda: None)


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


@pytest.fixture(autouse=True)
def isolated_environment(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Redirect default databases, including subprocesses, away from user data."""
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'config'))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    # State such as the web UI's orchestrator chat, which `XDG_STATE_HOME` would otherwise keep outside `HOME`.
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    # Away from this repository's own files, such as the Agent Skills the `coder` plugin would load.
    monkeypatch.chdir(tmp_path_factory.mktemp('work'))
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


@pytest.fixture(autouse=True)
def native_tools() -> Iterator[None]:
    """Default code mode to off, so shells run native tools unless a test turns it on.

    Pax turns code mode on by default, folding tools into `run_code`, but most shell tests script
    native tool calls with `TestModel`. Override this fixture to test the real default.
    """
    setting = Settings.model_fields['code_mode']
    shipped = setting.default
    setting.default = False
    Settings.model_rebuild(force=True)
    try:
        yield
    finally:
        setting.default = shipped
        Settings.model_rebuild(force=True)


def stored_accounts() -> set[str]:
    """Accounts with a saved credential: each is an encrypted file, while the keyring only holds their key."""
    directory = credential_store.credentials_path().parent
    return {path.stem.removeprefix('credentials-') for path in directory.glob('credentials-*.enc')}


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
def run_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> CliRunner:
    """Run `pax` in this process; see `CliRunner`."""
    return CliRunner(monkeypatch=monkeypatch, capsys=capsys)


@pytest.fixture
def native_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Inert native CLI filenames outside the working directory, never launched by the boundary tests.

    The real resolver's filesystem reads also make async boundary tests enforce off-thread lookup.
    """
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    installed = tmp_path / 'installed tools'
    installed.mkdir()
    for program in ('git', 'gh'):
        (installed / f'{program}.exe').touch()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PATH', str(installed))
    return installed
