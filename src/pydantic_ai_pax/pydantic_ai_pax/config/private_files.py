"""Atomically replace a private state file, lock one across processes, and read a regular file without blocking."""

import os
import sqlite3
import stat
from collections.abc import Generator
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4


def write_private(path: Path, value: str, *, replace: bool = True) -> None:
    """Publish a private file atomically, without writing through an existing path.

    A unique staging name with `O_EXCL` refuses a planted symlink instead of following it and keeps
    concurrent writers from sharing a staging file. Mode `0600` applies to the file this call creates.
    `replace=False` raises `FileExistsError` instead of overwriting a file another writer published first.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f'{path.name}.{uuid4().hex}.tmp')
    descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
            file.write(value)
        if replace:
            os.replace(staging, path)
        else:
            os.link(staging, path)
    finally:
        staging.unlink(missing_ok=True)


@contextmanager
def file_lock(path: Path, *, timeout: float = 20) -> Generator[None]:
    """Hold an exclusive cross-process lock on `path`, an SQLite file that holds nothing.

    `sqlite3.Error` if it can't, after waiting up to `timeout` seconds for another holder.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=timeout)) as connection, connection:
        connection.execute('BEGIN IMMEDIATE')
        yield


_OPEN_FLAGS = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0)
"""`O_NONBLOCK` so opening a FIFO a repository ships returns at once instead of waiting for a writer."""


def read_regular_file(path: Path, *, follow_symlinks: bool = True, size: int = -1) -> bytes:
    """The bytes of the regular file at `path`, or its first `size`.

    An `OSError` for anything else, or for a symlink unless `follow_symlinks`.
    """
    flags = _OPEN_FLAGS if follow_symlinks else _OPEN_FLAGS | getattr(os, 'O_NOFOLLOW', 0)
    with os.fdopen(os.open(path, flags), 'rb') as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise OSError(f'{path} is not a regular file')
        return file.read(size)
