"""Notes in the application's voice that tell the model to follow content another model or a tool wrote say what for.

A capability part's note qualifies content the application didn't write, such as a reminder or a judge's feedback a
second model generated. When a note says to follow that content, it also limits it to the user's task, so the content
can change how the model does what the user asked, never what it does.

The kinds come from the registry and the texts from the source of the modules that declare them, so a new kind, or a
new note next to one, is covered without being listed here.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import re
import sys
from functools import cache
from pathlib import Path

import pytest

from pydantic_ai.messages import CAPABILITY_PART_TYPES, CapabilityPart, CapabilityPartRendering

# Walking the packages imports many modules, which would cost against the collection budget if done at import time (see
# `tests/AGENTS.md`, "Test cost"), so the walk runs in a module fixture, and `capability_cases` is imported there.

_OPTIONAL_PACKAGES = ('pydantic_ai_pax',)
"""Packages that also declare kinds, installed next to the harness or not."""

_FOLLOWS = re.compile(
    r"(?<!not )(?<!n't )\b(?:advice to follow|follow (?:it|them)\b|act on (?:it|them)\b|do what (?:it|they) says?)",
    re.IGNORECASE,
)
"""Wording that tells the model to follow the content a note introduces."""

_SCOPED = re.compile(r"the user's task|unless the user asked", re.IGNORECASE)
"""Wording that limits that content to the user's task."""

_UNSCOPED: dict[str, str] = {
    'pydantic_ai_harness.trajectory_judge._capability._steering_note': (
        "the application's separate line after the judge feedback carries the scope "
        "(`trajectory_judge._capability._JUDGE_FEEDBACK_SCOPE`); a sentence in the feedback's own note lowers how "
        'often some models follow genuine feedback'
    ),
}
"""Texts that may tell the model to follow content without limiting it themselves, each with the reason."""


@cache
def _registered_kinds() -> dict[str, type[CapabilityPart]]:
    from ..capability_cases import CORE_CAPABILITY_PACKAGES, import_package_modules

    # Every package that can declare a capability part kind; walking them imports, and so registers, each kind.
    packages = (*CORE_CAPABILITY_PACKAGES, 'pydantic_ai_harness')
    for _ in import_package_modules(packages, optional=_OPTIONAL_PACKAGES):
        pass
    # The registry is process-global: test modules collected earlier register kinds of their own, so only the walked
    # packages' kinds count, whatever ran first.
    roots = {package_name.split('.')[0] for package_name in (*packages, *_OPTIONAL_PACKAGES)}
    return {kind: cls for kind, cls in sorted(CAPABILITY_PART_TYPES.items()) if cls.__module__.split('.')[0] in roots}


@pytest.fixture(scope='module', autouse=True)
def _walk_the_packages() -> None:
    """Pay for the walk once per worker in setup shared beyond one test, rather than in whichever test runs first."""
    _registered_kinds()


def _data_notes() -> list[tuple[str, str]]:
    """Each registered kind's note, naming its frame as it does for content from a source other than the operator."""
    notes: list[tuple[str, str]] = []
    for kind, cls in _registered_kinds().items():
        # The class's rendering is the default of its `rendering` field, which new instances store.
        factory = next(field.default_factory for field in dataclasses.fields(cls) if field.name == 'rendering')
        assert callable(factory)
        rendering = factory()
        assert isinstance(rendering, CapabilityPartRendering)
        if rendering.note is not None:
            notes.append((kind, rendering.note.replace('{frame}', f'<{rendering.tag}>')))
    return notes


def _module_texts() -> list[tuple[str, str]]:
    """The other texts in each module that declares a kind: module-level strings, and strings its functions build.

    A module-level string is taken as the module holds it, so a note composed from other constants is checked whole;
    a string a function builds, such as a note naming a frame by an id, is taken from source with `{}` for each value.
    """
    texts: dict[str, str] = {}
    for module_name in sorted({cls.__module__ for cls in _registered_kinds().values()}):
        module = sys.modules[module_name]
        for name, value in vars(module).items():
            if isinstance(value, str) and _FOLLOWS.search(value):
                texts.setdefault(value, f'{module.__name__}.{name}')
        tree = ast.parse(Path(inspect.getfile(module)).read_text(encoding='utf-8'))
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            nested = {id(v) for node in ast.walk(function) if isinstance(node, ast.JoinedStr) for v in node.values}
            for node in ast.walk(function):
                text: str
                if isinstance(node, ast.JoinedStr):
                    text = ''.join(str(v.value) if isinstance(v, ast.Constant) else '{}' for v in node.values)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in nested:
                    text = node.value
                else:
                    continue
                if _FOLLOWS.search(text):
                    texts.setdefault(text, f'{module.__name__}.{function.name}')
    return [(where, text) for text, where in texts.items()]


def test_every_kind_is_registered() -> None:
    """The walk registers the kinds the checks below rely on, so an empty registry can't pass them vacuously."""
    assert {
        'system_reminders.generated_reminder',
        'trajectory_judge.feedback',
        'trajectory_judge.scope',
    } <= _registered_kinds().keys()


def test_advisory_notes_are_scoped_to_the_users_task() -> None:
    """A kind's note that tells the model to follow its content also limits that content to the user's task."""
    unscoped = [
        f'{where}: {text}' for where, text in _data_notes() if _FOLLOWS.search(text) and not _SCOPED.search(text)
    ]
    assert not unscoped, (
        "Notes that tell the model to follow content without scoping it to the user's task:\n" + '\n'.join(unscoped)
    )


def test_advisory_instructions_are_scoped_to_the_users_task() -> None:
    """Any other text next to a kind that tells the model to follow content also limits it to the user's task."""
    unscoped = [
        f'{where}: {text}' for where, text in _module_texts() if where not in _UNSCOPED and not _SCOPED.search(text)
    ]
    assert not unscoped, (
        "Texts that tell the model to follow content without scoping it to the user's task:\n" + '\n'.join(unscoped)
    )


def test_unscoped_texts_still_exist() -> None:
    """Each text `_UNSCOPED` lets through is still in the source and still unscoped.

    So the list can't outlive what it excuses.
    """
    assert _UNSCOPED.keys() <= {where for where, text in _module_texts() if not _SCOPED.search(text)}
