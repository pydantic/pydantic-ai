"""Module source for tests of hints that name a `TYPE_CHECKING`-only import.

Such a test compiles its own module, because a test module's `from __future__ import annotations` would turn every
hint into a string that `inspect.signature` never evaluates.
"""

import sys


def lazy_hint_source(source: str) -> str:
    """`source`, loadable on every Python version.

    On 3.14+ its hints stay unevaluated (PEP 649). Below that an unquoted hint is evaluated at definition time, so
    the hints have to be strings there.
    """
    future = '' if sys.version_info >= (3, 14) else 'from __future__ import annotations\n'
    return future + source
