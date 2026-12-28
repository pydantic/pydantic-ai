"""Large writes to an Agent37 instance, whose commands run on this host.

A cassette cannot hold back, reorder or fail single pieces of a write, so these use MockTransport.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace

import anyio
import httpx2
import pytest

from pydantic_ai.workspaces import Workspace, WorkspaceError, WorkspaceUnavailableError
from pydantic_ai_harness import Agent37Sandbox
from tests.clock_utils import Clock

from .test_agent37_sandbox import Agent37Wire, exec_result, run_locally

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host'),
    # `conditional` because a shell script starts the interpreter, where the cost guard does not see it.
    pytest.mark.subprocess(
        reason='Exec runs the shipped Python supervisor and its children in a temporary directory', conditional=True
    ),
]

PIECE_SIZE = 16 * 1024
DATA = os.urandom(20 * PIECE_SIZE + 5)
PIECES = 21


class Instance:
    """An instance that runs each command here, and hands each piece of a large write to `on_piece`."""

    def __init__(self, directory: Path) -> None:
        self.root = directory / 'instance'
        self.scripts = directory / 'scripts'
        self.scripts.mkdir()
        self.wire = Agent37Wire()
        self.pieces: list[str] = []
        self.gone = False
        self.refuse: Callable[[str], bool] = lambda command: False
        self.on_piece: Callable[[str], Awaitable[httpx2.Response]] = self.run

    async def run(self, command: str) -> httpx2.Response:
        return await run_locally(command, self.scripts)

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        response = await self.wire.handle(request)
        if request.url.host != 'sandbox.agent37.app':
            return response
        command = self.wire.commands()[-1]
        if command.startswith('staging='):
            self.pieces.append(command)
            return await self.on_piece(command)
        if self.gone:
            return httpx2.Response(404)
        if self.refuse(command):
            return httpx2.Response(503, json={'error': 'try_again'})
        return await self.run(command)

    def files(self) -> list[str]:
        return sorted(str(path.relative_to(self.root)) for path in self.root.rglob('*'))


@pytest.fixture
def instance(tmp_path: Path) -> Instance:
    return Instance(tmp_path.resolve())


@pytest.fixture
async def workspace(instance: Instance) -> AsyncIterator[Workspace]:
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(instance.handle)) as client:
        sandbox = Agent37Sandbox(api_key='control-secret', http_client=client, working_dir=str(instance.root))
        workspace = Workspace(sandbox.backend())
        await workspace.working_dir()
        yield workspace


@pytest.fixture
def small_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai_harness.agent37_sandbox._files._PIECE_SIZE', PIECE_SIZE)


def replace_sleep(monkeypatch: pytest.MonkeyPatch, sleep: Callable[[float], Awaitable[None]]) -> None:
    """Replace `anyio.sleep` for the large writes only.

    With anyio before 4.15, `run_locally` polls with the real one, so a fake that never waits would hang it.
    """
    fake = SimpleNamespace(**{**vars(anyio), 'sleep': sleep})
    monkeypatch.setattr('pydantic_ai_harness.agent37_sandbox._files.anyio', fake)


async def test_requests_stay_under_the_body_limit(instance: Instance, workspace: Workspace) -> None:
    data = os.urandom(1024 * 1024)
    await workspace.write_bytes('large.bin', data)
    assert (instance.root / 'large.bin').read_bytes() == data
    assert len(instance.pieces) == 2
    assert max(len(request.content) for request in instance.wire.requests) < 1_000_000


async def test_small_write_sends_no_pieces(instance: Instance, workspace: Workspace) -> None:
    data = os.urandom(96 * 1024)
    await workspace.write_bytes('small.bin', data)
    assert (instance.root / 'small.bin').read_bytes() == data
    assert not instance.pieces
    # Resolve the path, two chunks, then put the file in place, after opening the working directory.
    assert len(instance.wire.commands()) == 5


@pytest.mark.usefixtures('small_pieces')
async def test_pieces_join_in_order_through_a_symlink(instance: Instance, workspace: Workspace) -> None:
    """Pieces land in reverse, at most 8 are open at once, and the link and the target's mode survive."""
    target = instance.root / 'real' / 'script.sh'
    target.parent.mkdir()
    target.write_text('old')
    target.chmod(0o751)
    (instance.root / 'link').symlink_to(target)
    waiting: list[anyio.Event] = []
    most_open = 0

    async def reverse(command: str) -> httpx2.Response:
        nonlocal most_open
        turn = anyio.Event()
        waiting.append(turn)
        most_open = max(most_open, len(waiting))
        if len(waiting) == 8 or len(instance.pieces) == PIECES:
            waiting[-1].set()
        await turn.wait()
        response = await instance.run(command)
        waiting.remove(turn)
        if waiting:
            waiting[-1].set()
        return response

    instance.on_piece = reverse
    await workspace.write_bytes('link', DATA)
    assert target.read_bytes() == DATA
    assert target.stat().st_mode & 0o777 == 0o751
    assert (instance.root / 'link').is_symlink()
    assert instance.files() == ['link', 'real', 'real/script.sh']
    assert len(instance.pieces) == PIECES
    assert most_open == 8


@pytest.mark.usefixtures('small_pieces')
async def test_creates_missing_parents(instance: Instance, workspace: Workspace) -> None:
    await workspace.write_bytes("new/it's here/large.bin", DATA)
    assert (instance.root / 'new' / "it's here" / 'large.bin').read_bytes() == DATA
    assert instance.files() == ['new', "new/it's here", "new/it's here/large.bin"]


@pytest.mark.skipif(sys.platform != 'linux', reason='needs a filesystem that takes any bytes in a name')
@pytest.mark.usefixtures('small_pieces')
async def test_undecodable_directory_name(instance: Instance, workspace: Workspace) -> None:
    directory = os.fsdecode(b'caf\xe9')
    await workspace.write_bytes(f'{directory}/large.bin', DATA)
    assert (instance.root / directory / 'large.bin').read_bytes() == DATA


@pytest.mark.usefixtures('small_pieces')
@pytest.mark.parametrize(
    ('response', 'error'),
    [
        (exec_result(stderr='No space left on device', exit_code=1), WorkspaceError),
        (httpx2.Response(500, json={'error': 'internal'}), WorkspaceError),
        (httpx2.Response(404, json={'error': 'not_found'}), WorkspaceUnavailableError),
    ],
)
async def test_failed_pieces_leave_the_target_alone(
    instance: Instance, workspace: Workspace, response: httpx2.Response, error: type[WorkspaceError]
) -> None:
    """The first piece arrives and the rest of the batch fails at once: one plain error, and nothing left behind."""
    target = instance.root / 'large.bin'
    target.write_text('old')
    batch_open = anyio.Event()

    async def fail(command: str) -> httpx2.Response:
        if len(instance.pieces) == 1:
            await instance.run(command)
        if len(instance.pieces) == 8:
            batch_open.set()
        await batch_open.wait()
        return httpx2.Response(response.status_code, content=response.content)

    instance.on_piece = fail
    with pytest.raises(error) as raised:
        await workspace.write_bytes('large.bin', DATA)
    assert type(raised.value) is error
    assert len(instance.pieces) == 8
    assert target.read_text() == 'old'
    assert instance.files() == ['large.bin']


@pytest.mark.usefixtures('small_pieces')
@pytest.mark.parametrize('keep', [None, 0, 1000], ids=['removed', 'emptied', 'cut'])
async def test_lost_piece_leaves_the_target_alone(instance: Instance, workspace: Workspace, keep: int | None) -> None:
    target = instance.root / 'large.bin'
    target.write_text('old')

    async def lose_one(command: str) -> httpx2.Response:
        response = await instance.run(command)
        if command == instance.pieces[3]:
            (piece,) = [path async for path in anyio.Path(instance.root).glob('.pydantic-ai-*.tmp/00000003')]
            if keep is None:
                await piece.unlink()
            else:
                await anyio.to_thread.run_sync(os.truncate, piece, keep)
        return response

    instance.on_piece = lose_one
    with pytest.raises(WorkspaceError, match='lost part of the data'):
        await workspace.write_bytes('large.bin', DATA)
    assert len(instance.pieces) == PIECES
    assert target.read_text() == 'old'
    assert instance.files() == ['large.bin']


@pytest.mark.usefixtures('small_pieces')
@pytest.mark.parametrize('status', [409, 503])
@pytest.mark.parametrize('refusals', [7, 8])
async def test_refused_piece_is_sent_again(
    monkeypatch: pytest.MonkeyPatch, instance: Instance, workspace: Workspace, status: int, refusals: int
) -> None:
    delays: list[float] = []
    refused = 0

    async def sleep(seconds: float) -> None:
        delays.append(seconds)

    async def refuse_first_piece(command: str) -> httpx2.Response:
        nonlocal refused
        if command == instance.pieces[0] and refused < refusals:
            refused += 1
            return httpx2.Response(status, json={'error': 'try_again'})
        return await instance.run(command)

    replace_sleep(monkeypatch, sleep)
    instance.on_piece = refuse_first_piece
    if refusals == 7:
        await workspace.write_bytes('large.bin', DATA)
        assert (instance.root / 'large.bin').read_bytes() == DATA
    else:
        with pytest.raises(WorkspaceError, match='did not start the command'):
            await workspace.write_bytes('large.bin', DATA)
        assert instance.files() == []
    assert delays == [0.5, 1, 2, 4, 8, 16, 32]


@pytest.mark.usefixtures('small_pieces')
async def test_dead_instance_wins_over_other_failures(instance: Instance, workspace: Workspace) -> None:
    """Of eight failures at once, the one 404 reaches the caller, though a 502 comes first."""
    batch_open = anyio.Event()

    async def die(command: str) -> httpx2.Response:
        number = len(instance.pieces)
        if number == 8:
            batch_open.set()
        await batch_open.wait()
        return httpx2.Response(404 if number == 4 else 502)

    instance.on_piece = die
    with pytest.raises(WorkspaceUnavailableError):
        await workspace.write_bytes('large.bin', DATA)


@pytest.mark.usefixtures('small_pieces')
@pytest.mark.parametrize('fail', [False, True])
async def test_refused_set_up_join_and_cleanup_are_sent_again(
    monkeypatch: pytest.MonkeyPatch, instance: Instance, workspace: Workspace, fail: bool
) -> None:
    """The set-up and the join or cleanup are each refused once, and none of them gets a stop signal."""

    async def no_wait(seconds: float) -> None:
        pass

    async def failing_piece(command: str) -> httpx2.Response:
        return httpx2.Response(500)

    replace_sleep(monkeypatch, no_wait)
    if fail:
        instance.on_piece = failing_piece
    staging_commands = 0

    def refuse_every_other(command: str) -> bool:
        nonlocal staging_commands
        staging_commands += '.tmp' in command
        return '.tmp' in command and staging_commands % 2 == 1

    instance.refuse = refuse_every_other
    if fail:
        with pytest.raises(WorkspaceError):
            await workspace.write_bytes('large.bin', DATA)
        assert instance.files() == []
    else:
        await workspace.write_bytes('large.bin', DATA)
        assert (instance.root / 'large.bin').read_bytes() == DATA
        assert instance.files() == ['large.bin']
    # Set-up, then the join or the cleanup, each sent twice.
    assert staging_commands == 4
    # Working directory, path lookup, and two commands sent twice: a stop would add to these.
    assert len(instance.wire.commands()) - len(instance.pieces) == 6


@pytest.mark.usefixtures('small_pieces')
async def test_failed_cleanup_keeps_the_original_error(instance: Instance, workspace: Workspace) -> None:
    async def lose_instance(command: str) -> httpx2.Response:
        instance.gone = True
        return httpx2.Response(500)

    instance.on_piece = lose_instance
    with pytest.raises(WorkspaceError, match='exec request failed'):
        await workspace.write_bytes('large.bin', DATA)


@pytest.mark.usefixtures('small_pieces')
async def test_refused_cleanup_stops_at_its_timeout(
    monkeypatch: pytest.MonkeyPatch, instance: Instance, workspace: Workspace
) -> None:
    """The timeout cuts the first wait short, so the caller gets the write's own error and the landed piece stays."""
    clock = Clock()
    clock.install(monkeypatch)
    waits: list[float] = []
    landed = anyio.Event()

    async def pass_the_timeout(seconds: float) -> None:
        waits.append(seconds)
        clock.advance()
        await anyio.sleep(seconds)

    async def fail_after_one_piece(command: str) -> httpx2.Response:
        if command == instance.pieces[0]:
            response = await instance.run(command)
            landed.set()
            return response
        await landed.wait()
        return httpx2.Response(500)

    replace_sleep(monkeypatch, pass_the_timeout)
    instance.on_piece = fail_after_one_piece
    instance.refuse = lambda command: '.removed' in command

    with pytest.raises(WorkspaceError, match='exec request failed'):
        await workspace.write_bytes('large.bin', DATA)
    assert waits == [0.5]
    staging, piece = instance.files()
    assert staging.endswith('.tmp')
    assert piece == f'{staging}/00000000'


@pytest.mark.usefixtures('small_pieces')
async def test_cancelled_write_leaves_nothing_even_when_pieces_land_late(
    instance: Instance, workspace: Workspace
) -> None:
    target = instance.root / 'large.bin'
    target.write_text('old')
    first_landed = anyio.Event()
    batch_open = anyio.Event()

    async def hold(command: str) -> httpx2.Response:
        if command == instance.pieces[0]:
            await instance.run(command)
            first_landed.set()
        if len(instance.pieces) == 8:
            batch_open.set()
        return await asyncio.Future[httpx2.Response]()

    instance.on_piece = hold
    async with anyio.create_task_group() as group:
        group.start_soon(workspace.write_bytes, 'large.bin', DATA)
        await first_landed.wait()
        await batch_open.wait()
        group.cancel_scope.cancel()
    for command in instance.pieces:
        await instance.run(command)
    assert target.read_text() == 'old'
    assert instance.files() == ['large.bin']


@pytest.mark.usefixtures('small_pieces')
async def test_target_replaced_by_a_directory_during_the_write(instance: Instance, workspace: Workspace) -> None:
    async def replace(command: str) -> httpx2.Response:
        await anyio.Path(instance.root / 'large.bin').mkdir(exist_ok=True)
        return await instance.run(command)

    instance.on_piece = replace
    with pytest.raises(IsADirectoryError):
        await workspace.write_bytes('large.bin', DATA)
    assert instance.files() == ['large.bin']


@pytest.mark.parametrize(
    ('path', 'error', 'message'),
    [
        ('directory', IsADirectoryError, 'directory'),
        ('fifo', OSError, 'not a regular file'),
        ('file/large.bin', NotADirectoryError, 'large.bin'),
        pytest.param(
            'read-only',
            PermissionError,
            'read-only',
            marks=pytest.mark.skipif(os.name == 'posix' and os.geteuid() == 0, reason='root ignores mode bits'),
        ),
        pytest.param(
            'locked/large.bin',
            PermissionError,
            'large.bin',
            marks=pytest.mark.skipif(os.name == 'posix' and os.geteuid() == 0, reason='root ignores mode bits'),
        ),
    ],
)
async def test_refused_target_uploads_nothing(
    instance: Instance, workspace: Workspace, path: str, error: type[OSError], message: str
) -> None:
    (instance.root / 'directory').mkdir()
    os.mkfifo(instance.root / 'fifo')
    (instance.root / 'file').write_text('old')
    (instance.root / 'read-only').touch(mode=0o444)
    (instance.root / 'locked').mkdir(mode=0o555)
    before = instance.files()
    with pytest.raises(error, match=message):
        await workspace.write_bytes(path, DATA)
    assert not instance.pieces
    assert instance.files() == before
