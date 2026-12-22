"""POSIX kernel-locked liveness files beside a `SqlitePeerNetwork` database for crash cleanup."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import time
from contextlib import suppress
from pathlib import Path
from typing import Literal, TypeAlias, cast

from pydantic_ai.exceptions import UserError

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

SqliteStamp: TypeAlias = tuple[tuple[int, int] | None, tuple[int, int] | None]
ReapedLock: TypeAlias = tuple[str | None, int, str, int]

_LOCK_FILE_RE = re.compile(r'^[0-9a-f]{32}\.lock$')
_MAX_LOCK_BYTES = 65_536
_STALE_EMPTY_SECONDS = 10.0


def _stat_pair(path: Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def sqlite_stamp(db_path: Path) -> SqliteStamp:
    """Cheap `(mtime_ns, size)` snapshot of the SQLite database file and its `-wal` sibling."""
    return _stat_pair(db_path), _stat_pair(Path(f'{db_path}-wal'))


def lock_filename(address: str) -> str:
    """Deterministic lock filename for `address` inside the liveness directory."""
    return f'{hashlib.sha256(address.encode("utf-8")).hexdigest()[:32]}.lock'


def _create_missing_parents(parent: Path) -> None:
    """Create only missing ancestors with 0700 so pre-existing parents keep their original mode."""
    missing: list[Path] = []
    cursor = parent
    while not cursor.exists() and not cursor.is_symlink():
        missing.append(cursor)
        if cursor.parent == cursor:  # pragma: no cover
            break
        cursor = cursor.parent
    if cursor.is_symlink():
        raise UserError(f'Refusing symlink liveness parent directory: {cursor}')
    for folder in reversed(missing):
        try:
            os.mkdir(folder, 0o700)
        except FileExistsError:  # pragma: no cover
            pass
        else:
            os.chmod(folder, 0o700)


def _prepare_parent(parent: Path) -> None:
    """Create missing parent directories as 0700 without modifying permissions on existing directories."""
    if parent.is_symlink():
        raise UserError(f'Refusing symlink liveness parent directory: {parent}')
    if not parent.exists():
        _create_missing_parents(parent)
        return
    st = os.lstat(parent)
    if not stat.S_ISDIR(st.st_mode):
        raise UserError(f'Liveness parent path is not a directory: {parent}')
    if hasattr(os, 'geteuid'):  # pragma: no branch
        is_sticky_root = st.st_uid == 0 and bool(st.st_mode & stat.S_ISVTX)
        if st.st_uid != os.geteuid() and not is_sticky_root:  # pragma: no cover
            raise UserError(f'Liveness parent directory is not owned by current user: {parent}')


def _open_live_dir(live_dir: Path, *, create: bool) -> int | None:
    """Open `live_dir` with `O_DIRECTORY | O_NOFOLLOW`, verifying ownership and tightening to 0700."""
    open_flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    if create:
        _prepare_parent(live_dir.parent)
        try:
            os.mkdir(live_dir, 0o700)
        except FileExistsError:
            pass
    try:
        dir_fd = os.open(live_dir, open_flags)
    except FileNotFoundError:
        if not create:
            return None
        raise UserError(f'Liveness directory could not be opened: {live_dir}') from None  # pragma: no cover
    except OSError as exc:
        if not create:
            return None
        raise UserError(f'Refusing invalid liveness directory {live_dir}: {exc}') from exc
    try:
        st = os.fstat(dir_fd)
        if not stat.S_ISDIR(st.st_mode):  # pragma: no cover
            raise UserError(f'Liveness path is not a directory: {live_dir}')
        if hasattr(os, 'geteuid') and st.st_uid != os.geteuid():  # pragma: no cover
            raise UserError(f'Liveness directory is not owned by current user: {live_dir}')
        if stat.S_IMODE(st.st_mode) & 0o077:
            os.fchmod(dir_fd, 0o700)
        return dir_fd
    # Close descriptor if fstat/fchmod fails unexpectedly.
    except BaseException:  # pragma: no cover
        os.close(dir_fd)
        raise


def _parse_lock_address(raw: bytes) -> str | None:
    try:
        data: object = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    address = cast('dict[str, object]', data).get('address')
    return address if isinstance(address, str) and address else None


class SqliteLiveness:
    """Kernel-locked per-peer liveness files beside a SQLite peer DB for `SIGKILL`/crash cleanup."""

    def __init__(self, db_path: Path) -> None:
        self.live_dir = db_path.parent / f'.{db_path.name}.live'

    @staticmethod
    def supported() -> bool:
        return fcntl is not None

    def _acquire_once(self, dir_fd: int, name: str, address: str) -> tuple[int, int] | Literal['retry'] | None:
        assert fcntl is not None
        flags = os.O_CREAT | os.O_RDWR | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0)
        try:
            fd = os.open(name, flags, 0o600, dir_fd=dir_fd)
        except OSError as exc:
            raise UserError(f'Refusing invalid liveness lock file {self.live_dir / name}: {exc}') from exc
        try:
            fd_stat = os.fstat(fd)
            if not stat.S_ISREG(fd_stat.st_mode):
                raise UserError(f'Refusing non-regular liveness lock file: {self.live_dir / name}')
            if hasattr(os, 'geteuid') and fd_stat.st_uid != os.geteuid():  # pragma: no cover
                raise UserError(f'Liveness lock file is not owned by current user: {self.live_dir / name}')
            if stat.S_IMODE(fd_stat.st_mode) & 0o077:
                os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                path_stat = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            # Race: lock file unlinked between open and flock.
            except FileNotFoundError:  # pragma: no cover
                os.close(fd)
                return 'retry'
            # Race: lock file replaced between open and flock.
            if path_stat.st_ino != fd_stat.st_ino:  # pragma: no cover
                os.close(fd)
                return 'retry'
            payload = json.dumps({'address': address}).encode('utf-8')
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, payload)
            return fd, fd_stat.st_ino
        except BlockingIOError:
            os.close(fd)
            return None
        except BaseException:
            os.close(fd)
            raise

    def acquire(self, address: str) -> tuple[int, int] | None:
        """Hold an exclusive non-blocking flock for `address`; return `(fd, inode)` or `None` if held elsewhere."""
        if fcntl is None:  # pragma: no cover
            return None
        dir_fd = _open_live_dir(self.live_dir, create=True)
        assert dir_fd is not None
        name = lock_filename(address)
        try:
            for _ in range(4):
                result = self._acquire_once(dir_fd, name, address)
                if result != 'retry':  # pragma: no branch
                    return result
            return None  # pragma: no cover
        finally:
            os.close(dir_fd)

    def release(self, address: str, fd: int, inode: int, *, unlink: bool = True) -> None:
        """Close `fd`, optionally unlinking our lockfile first if its inode is unchanged."""
        self.release_reaped(lock_filename(address), fd, inode, unlink=unlink)

    def release_reaped(self, name: str, fd: int, inode: int, *, unlink: bool = True) -> None:
        """Close `fd`, optionally unlinking `name` inside `live_dir` if its inode still matches `inode`."""
        try:
            if unlink:
                dir_fd = _open_live_dir(self.live_dir, create=False)
                if dir_fd is not None:  # pragma: no branch
                    try:
                        with suppress(OSError):
                            if os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_ino == inode:  # pragma: no branch
                                os.unlink(name, dir_fd=dir_fd)
                    finally:
                        os.close(dir_fd)
        finally:
            os.close(fd)

    def lock_dead(self, skip_name: str | None = None) -> list[ReapedLock]:
        """Acquire exclusive locks on stale `.lock` files and return `(address, fd, name, inode)` to unregister.

        Callers keep the lock FDs held while unregistering dead addresses from SQLite, then release
        each entry via `release_reaped(..., unlink=succeeded)` so a failed unregister retains the lock
        file for the next sweep and no newly starting live peer can be unregistered mid-sweep.
        """
        if fcntl is None:  # pragma: no cover
            return []
        dir_fd = _open_live_dir(self.live_dir, create=False)
        if dir_fd is None:
            return []
        reaped: list[ReapedLock] = []
        try:
            try:
                names = os.listdir(dir_fd)
            except OSError:  # pragma: no cover
                return []
            for name in names:
                if not _LOCK_FILE_RE.fullmatch(name) or name == skip_name:
                    continue
                item = self._try_lock_dead_file(dir_fd, name)
                if item is not None:
                    reaped.append(item)
            return reaped
        finally:
            os.close(dir_fd)

    @staticmethod
    def _try_lock_dead_file(dir_fd: int, name: str) -> ReapedLock | None:
        assert fcntl is not None
        flags = os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0)
        try:
            fd = os.open(name, flags, dir_fd=dir_fd)
        except OSError:  # pragma: no cover
            return None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                os.close(fd)
                return None
            if hasattr(os, 'geteuid') and st.st_uid != os.geteuid():  # pragma: no cover
                os.close(fd)
                return None
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                return None
            try:
                if os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_ino != st.st_ino:  # pragma: no cover
                    os.close(fd)
                    return None
            except FileNotFoundError:  # pragma: no cover
                os.close(fd)
                return None
            raw = os.read(fd, _MAX_LOCK_BYTES)
            if not raw:
                # Fresh 0-byte files may belong to a peer that just called os.open(); reap only once stale.
                if time.time() - st.st_mtime <= _STALE_EMPTY_SECONDS:
                    os.close(fd)
                    return None
                return None, fd, name, st.st_ino
            address = _parse_lock_address(raw)
            return address, fd, name, st.st_ino
        except OSError:  # pragma: no cover
            os.close(fd)
            return None
