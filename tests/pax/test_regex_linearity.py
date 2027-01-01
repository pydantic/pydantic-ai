"""Check `pydantic_ai_pax` regular expressions for linear-time scanning of repeated adversarial input.

Mirrors `tests/test_regex_linearity.py` and `tests/harness/test_regex_linearity.py` using `PackageScan` and
`linearity_failure`. Calls whose pattern is imported, computed at runtime, or compiled from `bytes` are listed in
`RUNTIME_PATTERNS`, with built-in string patterns checked through `PATTERN_TABLES`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import pydantic_ai_pax
from pydantic_ai_pax.models.github_copilot import _PREFERRED  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.models.profiles import KEY_NAME
from pydantic_ai_pax.ui.prompt.prompt_transcript import _MARKS  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.ui.rendering.tool_output import _KEPT_SEQUENCES  # pyright: ignore[reportPrivateUsage]
from tests._regex_call_sites import PackageScan
from tests._regex_steps import linearity_failure

PATTERN_TABLES: dict[str, dict[str, tuple[str, int]]] = {
    'KEY_NAME': {'KEY_NAME': (KEY_NAME, 0)},
    '_PREFERRED': {str(index): (pattern, 0) for index, pattern in enumerate(_PREFERRED)},
    '_MARKS': {'_MARKS': (_MARKS.pattern, _MARKS.flags)},
    '_KEPT_SEQUENCES': {'_KEPT_SEQUENCES': (_KEPT_SEQUENCES.pattern, _KEPT_SEQUENCES.flags)},
}
"""Built-in string patterns compiled through runtime or cross-module names."""

RUNTIME_PATTERNS: dict[str, tuple[str, ...]] = {
    'builtin_plugins/sandbox/__init__.py::_ConversationSandbox.request_env': (
        '`KEY_NAME` imported from `models.profiles`',
    ),
    'cli/shell_terminal.py::FULL_SCREEN': ('bytes pattern (not modeled by `StepCounter`)',),
    'cli/shell_terminal.py::_ESCAPE': ('bytes pattern (not modeled by `StepCounter`)',),
    'cli/shell_terminal.py::_LINE_END': ('bytes pattern (not modeled by `StepCounter`)',),
    'cli/shell_terminal.py::_SCREEN': ('bytes pattern (not modeled by `StepCounter`)',),
    'cli/shell_terminal.py::_STRING': ('bytes pattern (not modeled by `StepCounter`)',),
    'config/api_keys.py::normalize_name': ('`KEY_NAME` imported from `models.profiles`',),
    'models/github_copilot.py::default_model': ('each family pattern in `_PREFERRED`',),
    'runtime/git_diff.py::_GIT_ESCAPE_RE': ('bytes pattern (not modeled by `StepCounter`)',),
    'ui/prompt/prompt_transcript.py::_MARKS': ('built from `PREVIEW` and `DROP` imported from `rendering`',),
    'ui/rendering/rendering.py::_MARKED_URL_RE': (
        'built from `chr(...)` marker constants `_URL_START` and `_URL_END`',
    ),
    'ui/rendering/tool_output.py::_KEPT_SEQUENCES': ('built from the code points of the sequences it keeps',),
    'ui/stderr_relay.py::_NOTICE': ('bytes pattern (not modeled by `StepCounter`)',),
    'ui/terminal_background.py::_BACKGROUND_REPLY': ('bytes pattern (not modeled by `StepCounter`)',),
    'ui/terminal_background.py::_ANY_BACKGROUND_REPLY': ('bytes pattern (not modeled by `StepCounter`)',),
    'ui/terminal_background.py::_ATTRIBUTES_REPLY': ('bytes pattern (not modeled by `StepCounter`)',),
}
"""Calls whose pattern is not statically resolved by `PackageScan`, keyed by `<file>::<name>`."""


@pytest.fixture(scope='module')
def scan() -> PackageScan:
    return PackageScan(Path(pydantic_ai_pax.__file__).parent)


def test_scanning_is_linear(scan: PackageScan) -> None:
    failures = {
        label: failure
        for label, (pattern, flags, method) in scan.checked_patterns(PATTERN_TABLES).items()
        if (failure := linearity_failure(pattern, flags, method)) is not None
    }
    assert failures == {}


def test_every_runtime_pattern_says_where_it_comes_from(scan: PackageScan) -> None:
    """Each unresolved call has an entry in `RUNTIME_PATTERNS`."""
    assert scan.unresolved() == {location: len(sources) for location, sources in RUNTIME_PATTERNS.items()}


def test_re_functions_are_only_called_directly(scan: PackageScan) -> None:
    """A `from re import compile`, a renamed `re` or `re.compile` passed on would hide calls from the scan above."""
    assert scan.hidden_re_uses() == []
