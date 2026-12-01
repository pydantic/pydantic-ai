"""Loading a folder's `.env`, once the folder is trusted.

A `.env` holds your settings for a project, such as provider API keys, `CLAI_MODEL`, and endpoints. Pax loads the
nearest one from the folder it starts in, or a parent within the same repository, after you trust that folder, as `runtime/workspace_trust.py`
decides: when it is already saved as trusted, or once you answer Yes at the trust prompt. A run nobody can be asked in,
such as `pax -p`, loads it only for a folder saved as trusted.

A `.env` never changes where Pax keeps its own files, so the variables that locate them (`PATH_VARIABLES`) are read
from your environment only.

Import-light, as the entry point cannot wait for the agent and UI dependencies.
"""

import os
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

PATH_VARIABLES = ('XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'HOME', 'USERPROFILE')
"""What `paths.py` reads, directly or through `Path.home()`, to locate Pax's config and state folders."""


def untrusted_notice() -> str | None:
    """Say that the nearest `.env` is not loaded because its folder is not trusted; `None` when there is no `.env`."""
    try:
        path = find_dotenv(usecwd=True)
    except OSError:  # pragma: no cover -- unreadable folders have no `.env` to mention.
        return None
    if not path:
        return None
    return f'Not loading the `.env` at {path!r}, as its folder is not trusted. Start `pax` there and answer Yes to trust it.'


def _nearest_dotenv_in_scope() -> str:
    """The nearest `.env` from the current folder, in the trust decision that covers it; `''` if none.

    A `.env` above the repository is a parent's own, not covered by this folder's trust, so it is named and skipped.
    """
    from pydantic_ai_pax.runtime.workspace_trust import trust_scope

    path = find_dotenv(usecwd=True)
    if path and trust_scope(Path(path).parent).key != trust_scope(Path.cwd()).key:
        print(
            f"Not loading the `.env` at {path!r}: it is outside the folder's trust, which covers its repository.",
            file=sys.stderr,
        )
        return ''
    return path


def load_project_dotenv() -> None:
    """Load the nearest `.env` from the current folder or a parent in its trust scope, keeping what your environment sets.

    Values for `PATH_VARIABLES` are ignored, with a notice, as Pax's own folders are not the project's to move.
    """
    path = '.env'
    try:
        path = _nearest_dotenv_in_scope()
        # Named pipes must not block automatic startup.
        if Path(path).is_file():
            before = {name: os.environ.get(name) for name in PATH_VARIABLES}
            load_dotenv(path)
            ignored = [name for name in PATH_VARIABLES if os.environ.get(name) != before[name]]
            for name in ignored:
                if (value := before[name]) is None:
                    del os.environ[name]
                else:  # pragma: no cover -- `load_dotenv` keeps a value the environment already sets.
                    os.environ[name] = value
            if ignored:
                print(
                    f"Ignoring {', '.join(ignored)} in the `.env` at {path!r}: it cannot move Pax's own folders. "
                    'Set it in your environment instead.',
                    file=sys.stderr,
                )
    except (OSError, UnicodeDecodeError) as exc:
        print(f'Ignoring `.env` at {path!r}: {exc}', file=sys.stderr)
