"""Keep a store's directory on this machine reachable by its owner only."""

from __future__ import annotations

import os
import stat
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path


def check_private_dir(path: Path, label: str, purpose: str) -> None:
    """Refuse `path` when it is a symlink or another user owns it, then make it owner-only (`0700`).

    `label` names the directory in the error, and `purpose` says what the ownership check refused.
    """
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f'{label} {str(path)!r} is a symbolic link; refusing to use it.')
    geteuid = getattr(os, 'geteuid', None)
    if geteuid is None:
        return
    if st.st_uid != geteuid():
        raise PermissionError(f'{label} {str(path)!r} is not owned by the current user; refusing to {purpose}.')
    if stat.S_IMODE(st.st_mode) & 0o077:
        path.chmod(0o700)


def restrict_private_dir(path: Path, label: str, purpose: str, file: Sequence[str] = ()) -> None:
    """`check_private_dir` through file descriptors, for a directory that others can change while this runs (POSIX).

    With `file`, the parts of a path below `path`, also create that file empty and `0600` when it does not exist, so
    the bytes written afterwards land in an owner-only inode. An existing file keeps its mode, and a file's mode is
    never changed once it holds data. No symlink at `path` or below it is followed.
    """
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_DIRECTORY
    descriptor = os.open(path, flags)
    try:
        st = os.fstat(descriptor)
        if st.st_uid != os.geteuid():
            raise PermissionError(f'{label} {str(path)!r} is not owned by the current user; refusing to {purpose}.')
        if stat.S_IMODE(st.st_mode) & 0o077:
            os.fchmod(descriptor, 0o700)
        for part in file[:-1]:
            with suppress(FileExistsError):
                os.mkdir(part, 0o700, dir_fd=descriptor)
            child = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        if file:
            with suppress(FileExistsError):
                os.close(
                    os.open(file[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=descriptor)
                )
    finally:
        os.close(descriptor)
