"""Refuse to publish a douwebot review result that contains the value of a secret the review job can see.

The result reaches the PR as a public artifact and review, which GitHub does not scrub the way it blanks a job
output holding a secret's value. The workflow passes each secret to guard as an env var named `GUARD_<NAME>`;
values shorter than eight characters are ignored, since they match ordinary text by coincidence.

Usage: `python3 -I douwebot_secret_guard.py <result-file>`. The script needs only the standard library, so the
workflow can fetch it from the default branch and run it without the PR's checkout. It never prints a value.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

GUARD_PREFIX = 'GUARD_'
MIN_SECRET_LENGTH = 8


def _decoded_strings(value: object) -> list[str]:
    """Every string key and value in a decoded JSON document, as the publisher would post it."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        items = cast('dict[object, object]', value)
        return [s for k, v in items.items() for s in (*_decoded_strings(k), *_decoded_strings(v))]
    if isinstance(value, list):
        return [s for item in cast('list[object]', value) for s in _decoded_strings(item)]
    return []


def leaked_secrets(text: str, env: Mapping[str, str]) -> list[str]:
    """Return the names, without the prefix, of the guarded secrets whose value occurs in `text`.

    `text` is checked as written and, when it is JSON, as decoded: a value the file escapes (a quote, a backslash, or
    any character spelled as a `u` escape) would hide from a raw match, yet the publisher posts it decoded. Text that is
    not JSON is checked raw only, since the publisher rejects it anyway.
    """
    haystacks = [text]
    try:
        haystacks += _decoded_strings(json.loads(text))
    except ValueError:
        pass
    return sorted(
        name.removeprefix(GUARD_PREFIX)
        for name, value in env.items()
        if name.startswith(GUARD_PREFIX)
        and len(value) >= MIN_SECRET_LENGTH
        and any(value in haystack for haystack in haystacks)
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
