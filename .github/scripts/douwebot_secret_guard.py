"""Refuse to publish a douwebot review result that contains the value of a secret the review job can see.

The result reaches the PR as a public artifact and review, which GitHub does not scrub the way it blanks a job
output holding a secret's value. The workflow passes each secret to guard as an env var named `GUARD_<NAME>`;
values shorter than eight characters are ignored, since they match ordinary text by coincidence.

Usage: `python3 -I douwebot_secret_guard.py <result-file>`. The script needs only the standard library, so the
workflow can fetch it from the default branch and run it without the PR's checkout. It never prints a value.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

GUARD_PREFIX = 'GUARD_'
MIN_SECRET_LENGTH = 8


def leaked_secrets(text: str, env: Mapping[str, str]) -> list[str]:
    """Return the names, without the prefix, of the guarded secrets whose value occurs in `text`."""
    return sorted(
        name.removeprefix(GUARD_PREFIX)
        for name, value in env.items()
        if name.startswith(GUARD_PREFIX) and len(value) >= MIN_SECRET_LENGTH and value in text
    )


def main() -> None:
    """Exit non-zero, naming only the secrets, when the result file is unreadable or contains a guarded value."""
    if len(sys.argv) != 2:
        sys.exit('::error::Usage: douwebot_secret_guard.py <result-file>')
    path = Path(sys.argv[1])
    try:
        text = path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as exc:
        sys.exit(f'::error::Cannot read the review result at {path} to check it for secrets: {type(exc).__name__}.')
    hits = leaked_secrets(text, os.environ)
    if hits:
        sys.exit(f'::error::The review result contains the value of {" and ".join(hits)}; not publishing it.')


if __name__ == '__main__':
    main()
