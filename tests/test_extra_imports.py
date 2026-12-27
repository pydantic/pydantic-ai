"""Each `pydantic_ai` module imports, when it is imported, only packages that one `pydantic-ai-slim` extra installs.

An extra installs its requirements and theirs, so it stops installing a package once an SDK release drops it:
google-genai 3 dropped legacy HTTPX, and `GoogleInteractionsModel` failed to import on a fresh
`pydantic-ai-slim[google]` install, while every CI environment still had HTTPX through another extra
(https://github.com/pydantic/pydantic-ai/issues/18813). This test reads what each extra installs from the installed
distributions' metadata, so each CI leg checks the SDK versions it installs: the lock, the declared minimums in
`test-lowest-versions`, and the newest releases in the latest-versions canary.

It checks module-level imports outside `if TYPE_CHECKING:` and outside a `try` that carries on when the import fails.
A module passes when an extra that requires one of the packages it imports installs all of them. A module that imports
a package this environment doesn't install is left to an environment that does.

Not a VCR test: it reads the modules' source and the installed distributions' metadata, and sends no request.
"""

from __future__ import annotations

import ast
import sys
import textwrap
from dataclasses import dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, distribution, packages_distributions, requires
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import NormalizedName, canonicalize_name

import pydantic_ai

# What a module's users install beside the extras, with the reason.
INSTALLED_ALONGSIDE: dict[str, tuple[str, str]] = {
    'pydantic_ai.durable_exec.conformance': ('pytest', 'an engine runs the conformance suite in its pytest suite'),
    'pydantic_ai.workspaces.conformance': ('pytest', 'a backend runs the conformance suite in its pytest suite'),
    'pydantic_ai.durable_exec.temporal._replay_safe_tracer_provider': (
        'pydantic-ai-slim[logfire]',
        'only the Temporal `LogfirePlugin` imports it, and it configures Logfire',
    ),
}

# Editable workspace installs list no package files, so their packages are named here.
_WORKSPACE_PACKAGES = {'pydantic_ai': 'pydantic-ai-slim', 'pydantic_graph': 'pydantic-graph'}


@cache
def _requirements(name: str) -> tuple[Requirement, ...] | None:
    try:
        return tuple(map(Requirement, requires(name) or []))
    except PackageNotFoundError:
        return None


@cache
def _installs(requirement: str) -> frozenset[NormalizedName]:
    """The installed distributions that installing `requirement` brings in, itself included."""
    installed: set[NormalizedName] = set()
    pending = [Requirement(requirement)]
    seen: set[tuple[NormalizedName, frozenset[str]]] = set()
    while pending:
        current = pending.pop()
        key = (canonicalize_name(current.name), frozenset(current.extras))
        requirements = _requirements(current.name)
        if key in seen or requirements is None:
            continue
        seen.add(key)
        installed.add(key[0])
        pending.extend(
            r
            for r in requirements
            if r.marker is None or any(r.marker.evaluate({'extra': extra}) for extra in {'', *current.extras})
        )
    return frozenset(installed)


def _imports(statements: list[ast.stmt]) -> set[str]:
    """The absolute imports that importing a module with these top-level statements runs."""
    imports: set[str] = set()
    for statement in statements:
        if isinstance(statement, ast.Import):
            imports.update(alias.name for alias in statement.names)
        elif isinstance(statement, ast.ImportFrom) and statement.level == 0 and statement.module:
            imports.add(statement.module)
        elif isinstance(statement, ast.Try):
            # An optional import catches the failed import and goes on without it.
            optional = any(
                isinstance(name, ast.Name) and name.id in {'ImportError', 'ModuleNotFoundError'}
                for handler in statement.handlers
                if not any(isinstance(node, ast.Raise) for node in ast.walk(handler))
                for name in (handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type])
            )
            if not optional:
                imports |= _imports(statement.body + statement.orelse + statement.finalbody)
        elif isinstance(statement, ast.If):
            test, negated = statement.test, False
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                test, negated = test.operand, True
            if ast.unparse(test) in {'TYPE_CHECKING', 'typing.TYPE_CHECKING'}:
                runtime = statement.body if negated else statement.orelse
            else:
                runtime = statement.body + statement.orelse
            imports |= _imports(runtime)
    return imports


@dataclass
class _Extras:
    names: list[str]
    declares: dict[str, set[NormalizedName]]
    core: frozenset[NormalizedName]

    def missing(
        self, imports: dict[str, frozenset[NormalizedName]], alongside: frozenset[NormalizedName]
    ) -> dict[str, list[str]]:
        """The imported modules each extra that requires one of them leaves out, empty when one leaves out none."""
        needed = {name: dists for name, dists in imports.items() if not dists & (self.core | alongside)}
        missing = {
            extra: sorted(name for name, dists in needed.items() if not dists & _installs(f'pydantic-ai-slim[{extra}]'))
            for extra in self.names
            if any(self.declares[extra] & dists for dists in needed.values())
        }
        return {} if not needed or not all(missing.values()) else missing or {'every extra': sorted(needed)}


def test_each_module_imports_only_what_an_extra_installs():
    names = distribution('pydantic-ai-slim').metadata.get_all('Provides-Extra') or []
    slim_requirements = _requirements('pydantic-ai-slim') or ()
    extras = _Extras(
        names,
        {
            name: {
                canonicalize_name(r.name) for r in slim_requirements if r.marker and r.marker.evaluate({'extra': name})
            }
            for name in names
        },
        _installs('pydantic-ai-slim'),
    )
    package = Path(pydantic_ai.__file__).parent
    module_names = {
        '.'.join(path.relative_to(package.parent).with_suffix('').parts).removesuffix('.__init__'): {
            name
            for name in _imports(ast.parse(path.read_text(encoding='utf-8')).body)
            if name.partition('.')[0] not in sys.stdlib_module_names
        }
        for path in sorted(package.rglob('*.py'))
    }
    # The installed distributions that provide each import, narrowed by subpackage when several share its namespace.
    package_distributions = packages_distributions()
    subpackages: dict[str, set[tuple[str, str]]] = {}
    providers: dict[str, frozenset[NormalizedName]] = {}
    for name in set[str]().union(*module_names.values()):
        top, _, rest = name.partition('.')
        dists = [_WORKSPACE_PACKAGES[top]] if top in _WORKSPACE_PACKAGES else package_distributions.get(top, [])
        subpackage = rest.partition('.')[0]
        if len(dists) > 1 and subpackage:
            for dist in set(dists) - subpackages.keys():
                subpackages[dist] = {
                    (file.parts[0], file.parts[1].partition('.')[0])
                    for file in distribution(dist).files or []
                    if len(file.parts) > 1
                }
            dists = [dist for dist in dists if (top, subpackage) in subpackages[dist]]
        providers[name] = frozenset(map(canonicalize_name, dists))
    module_imports = {module: {name: providers[name] for name in names} for module, names in module_names.items()}
    checked = {module: imports for module, imports in module_imports.items() if all(imports.values())}

    failures = {
        module: missing
        for module, imports in checked.items()
        if (
            missing := extras.missing(
                imports, _installs(INSTALLED_ALONGSIDE[module][0]) if module in INSTALLED_ALONGSIDE else frozenset()
            )
        )
    }
    assert failures == {}, (
        'A module imports a package that no extra requiring its other packages installs. Import it only where the '
        'extra installs it, or list the module in `INSTALLED_ALONGSIDE` if its users always install that package.'
    )

    stale = [
        module
        for module in INSTALLED_ALONGSIDE
        if module not in module_imports or (module in checked and not extras.missing(checked[module], frozenset()))
    ]
    assert stale == [], 'Remove these `INSTALLED_ALONGSIDE` entries: their modules import only what an extra installs.'


@pytest.mark.parametrize(
    'source, expected',
    [
        pytest.param('if TYPE_CHECKING:\n    import a\nelse:\n    import b', {'b'}, id='type-checking'),
        pytest.param('if typing.TYPE_CHECKING:\n    import a', set[str](), id='typing-type-checking'),
        pytest.param('if not TYPE_CHECKING:\n    import a\nelse:\n    import b', {'a'}, id='not-type-checking'),
        pytest.param('if sys.version_info >= (3, 12):\n    import a\nelse:\n    import b', {'a', 'b'}, id='other-if'),
        pytest.param('try:\n    import a\nexcept ImportError:\n    a = None', set[str](), id='optional'),
        pytest.param(
            'try:\n    import a\nexcept ImportError as e:\n    raise ImportError("install a") from e',
            {'a'},
            id='required',
        ),
    ],
)
def test_imports_reads_each_guard_as_it_runs(source: str, expected: set[str]):
    """Which imports the gate counts as running when a module is imported, for each guard modules use."""
    assert _imports(ast.parse(textwrap.dedent(source)).body) == expected
