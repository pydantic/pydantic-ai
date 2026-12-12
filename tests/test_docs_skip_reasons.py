"""Every skipped docs example has to say why.

`tests/test_examples.py` runs the Python examples in `docs/` with mocked models, so an example that
raises at import or at run time fails CI. `test="skip"` opts a fence out of that, and an opt-out
nobody can read is one nobody can review: it gets copied from a neighbouring fence and nothing fails
when it is wrong.

So a skipped fence carries its reason, either inline or in a comment immediately above it:

    ```python {test="skip - needs a ChatGPT sign-in"}

    <!-- test="skip": run_acp_stdio_sync blocks waiting for an ACP client on stdin -->
    ```python {test="skip"}

As in `tests/test_examples.py`, any `test` value starting with `skip` skips the example.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
DOCS = ROOT / 'docs'

FENCE = re.compile(
    r'^(?:[ \t]*<!--[ \t]*test="skip":(?P<reason>[^\n]*?)-->[ \t]*\n)?'
    r'[ \t]*```[ \t]*(?P<attrs>(?:py|\{\.py)[^\n]*)$',
    re.MULTILINE,
)
"""A Python fence, with the reason comment above it if there is one.

The language is anything `pytest-examples` collects, not just ```python. It takes a fence whose
prefix `startswith(('py', '{.py'))` (`find_examples.py`), so ```py, ```python and the ```{.py ...}
form all run, and ```py alone carries 103 of the fences in `docs/`. Matching only ```python left 36
unexplained skips invisible and let a new one evade the ratchet by changing its tag.

Both parts allow leading whitespace: `tests/test_examples.py` selects indented fences too, the form
inside `=== "..."` tabs and `!!!` admonitions, and anchoring at column zero would make those
invisible here.
"""

SKIP = re.compile(r'\btest="skip(?:[ \t]*-[ \t]*(?P<inline>[^"]*))?[^"]*"')
"""A `test` value the runner skips (any value starting with `skip`), with its `skip - <reason>`."""


def _unexplained_skips(path: Path) -> list[int]:
    """The 1-based line numbers of `test="skip"` fences on this page with no reason."""
    text = path.read_text(encoding='utf-8', errors='replace')
    lines: list[int] = []
    for match in FENCE.finditer(text):
        skip = SKIP.search(match.group('attrs'))
        # `test="skipped"` or an empty `skip - ` or `test="skip":` comment is not a reason.
        if skip and not (skip.group('inline') or '').strip() and not (match.group('reason') or '').strip():
            lines.append(text.count('\n', 0, match.start('attrs')) + 1)
    return lines


DOC_PAGES = sorted(DOCS.rglob('*.md'))


@pytest.mark.parametrize('page', DOC_PAGES, ids=lambda p: p.relative_to(DOCS).as_posix())
def test_skips_say_why(page: Path) -> None:
    found = _unexplained_skips(page)
    assert not found, (
        f'{page.relative_to(DOCS).as_posix()} has `test="skip"` fences with no reason, at line(s) '
        f'{", ".join(str(line) for line in found)}.\n'
        'Say why the example cannot run, inline or in a comment immediately above the fence, for example:\n'
        '    ```python {test="skip - needs a Temporal worker"}\n'
        '    <!-- test="skip": needs a Temporal worker, which the docs test job does not run -->\n'
        'If the example can run, drop `test="skip"` instead. See tests/test_docs_skip_reasons.py.'
    )


def test_unexplained_skips(tmp_path: Path) -> None:
    """No model call, so nothing to record; this pins the reasonless forms no real page has any more."""
    fence = '```python {test="skip"}'
    page = tmp_path / 'page.md'
    page.write_text(
        f'{fence}\n```\n```py {{test="skip - needs a worker"}}\n```\n'
        f'<!-- test="skip": needs a worker -->\n{fence}\n```\n  ```{{.py test="skip - "}}\n```\n'
        f'<!-- test="skip": -->\n{fence}\n```\n',
        encoding='utf-8',
    )
    assert _unexplained_skips(page) == [1, 8, 11]
