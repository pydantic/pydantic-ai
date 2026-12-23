"""Check `pydantic_ai_pax` regular expressions for linear-time scanning of repeated adversarial input.

Mirrors `tests/test_regex_linearity.py` and `tests/harness/test_regex_linearity.py` using `PackageScan` and
`linearity_failure`. Calls whose pattern is imported, computed at runtime, or compiled from `bytes` are listed in
`RUNTIME_PATTERNS`, with built-in string patterns checked through `PATTERN_TABLES`. Pre-existing patterns that still
fail are listed in `KNOWN_NONLINEAR` as strict xfails, tracked in https://github.com/pydantic/pydantic-ai/issues/17179.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import pydantic_ai_pax
from pydantic_ai_pax.models.github_copilot import _PREFERRED  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.models.profiles import KEY_NAME
from pydantic_ai_pax.ui.prompt.prompt_transcript import _MARKS  # pyright: ignore[reportPrivateUsage]
from tests._regex_call_sites import PackageScan
from tests._regex_steps import linearity_failure

PATTERN_TABLES: dict[str, dict[str, tuple[str, int]]] = {
    'KEY_NAME': {'KEY_NAME': (KEY_NAME, 0)},
    '_PREFERRED': {str(index): (pattern, 0) for index, pattern in enumerate(_PREFERRED)},
    '_MARKS': {'_MARKS': (_MARKS.pattern, _MARKS.flags)},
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
    'ui/stderr_relay.py::_NOTICE': ('bytes pattern (not modeled by `StepCounter`)',),
    'ui/terminal_background.py::_BACKGROUND_REPLY': ('bytes pattern (not modeled by `StepCounter`)',),
    'ui/terminal_background.py::_ANY_BACKGROUND_REPLY': ('bytes pattern (not modeled by `StepCounter`)',),
    'ui/terminal_background.py::_ATTRIBUTES_REPLY': ('bytes pattern (not modeled by `StepCounter`)',),
}
"""Calls whose pattern is not statically resolved by `PackageScan`, keyed by `<file>::<name>`."""

KNOWN_NONLINEAR: dict[str, str] = {
    'builtin_plugins/workspaces/backend.py::_SCP_URL#2': 'pre-existing `_SCP_URL` shared-name `scan` check',
    'models/github_copilot.py::_version': 'pre-existing dotted-version `re.search` pattern',
    'plugins/git.py::_SCP_URL#2': 'pre-existing `_SCP_URL` shared-name `scan` check',
    'runtime/eager_timing.py::NESTED_CALL#2': 'pre-existing public `NESTED_CALL` `scan` check',
    'ui/rendering/command_syntax.py::_LITERAL': 'pre-existing shell comment lookbehind pattern',
    'ui/rendering/command_syntax.py::_VERSION': 'pre-existing trailing version-suffix pattern',
}
"""Pre-existing `pydantic_ai_pax` patterns that still fail `linearity_failure`, tracked in https://github.com/pydantic/pydantic-ai/issues/17179."""


@pytest.fixture(scope='module')
def scan() -> PackageScan:
    return PackageScan(Path(pydantic_ai_pax.__file__).parent)


def test_scanning_is_linear(scan: PackageScan) -> None:
    checked = scan.checked_patterns(PATTERN_TABLES)
    failures = {
        label: failure
        for label, (pattern, flags, method) in checked.items()
        if (failure := linearity_failure(pattern, flags, method)) is not None
    }
    # Every known nonlinear pattern must still fail (strict xfail semantics) and no other pattern may fail.
    assert set(failures) == set(KNOWN_NONLINEAR), {
        'unexpected': {k: v for k, v in failures.items() if k not in KNOWN_NONLINEAR},
        'fixed_remove_from_KNOWN_NONLINEAR': sorted(set(KNOWN_NONLINEAR) - set(failures)),
    }


def test_every_runtime_pattern_says_where_it_comes_from(scan: PackageScan) -> None:
    """Each unresolved call has an entry in `RUNTIME_PATTERNS`, and every `KNOWN_NONLINEAR` key still exists."""
    assert scan.unresolved() == {location: len(sources) for location, sources in RUNTIME_PATTERNS.items()}
    assert KNOWN_NONLINEAR.keys() <= scan.checked_patterns(PATTERN_TABLES).keys()


def test_re_functions_are_only_called_directly(scan: PackageScan) -> None:
    """A `from re import compile`, a renamed `re` or `re.compile` passed on would hide calls from the scan above."""
    assert scan.hidden_re_uses() == []
