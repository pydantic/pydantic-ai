"""Every model call goes through an agent run, apart from the call sites listed in `direct_model_call_allowlist.toml`.

A request sent straight to a model skips what an agent run guarantees: the message preparation that renders instruction
changes and capability parts, capability hooks, history processors, merged settings, usage limits, retries,
instrumentation and durable execution. A stored history sent that way can raise a `UserError` in the adapter
(https://github.com/pydantic/pydantic-ai/issues/18546).

This scans the source of Pydantic AI, Pydantic AI Harness and Pax for calls to a model's `request`, `request_stream`,
`count_tokens` and `compact_messages`, and for uses of `pydantic_ai.direct`, and fails on any that aren't in the
allowlist, and on allowlist entries that no longer match a call. Entries are keyed on the enclosing function's
qualified name, so moving code within a function doesn't break them.

Unit tests rather than VCR tests: what is checked is the source itself, and no model is called.
"""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pytest

_REPO_ROOT = Path(__file__).parents[1]
_SOURCE_ROOTS = (
    'pydantic_ai_slim/pydantic_ai',
    'src/pydantic_ai_harness/pydantic_ai_harness',
    'src/pydantic_ai_pax/pydantic_ai_pax',
)
_ALLOWLIST = Path(__file__).parent / 'direct_model_call_allowlist.toml'

_REQUEST_METHODS = frozenset({'request', 'request_stream', 'count_tokens'})
"""Model methods taking `(messages, model_settings, model_request_parameters)`."""
_PACKAGE = 'pydantic_ai'
_DIRECT_MODULE = 'pydantic_ai.direct'
_DIRECT_FUNCTIONS = frozenset(
    {'model_request', 'model_request_sync', 'model_request_stream', 'model_request_stream_sync', 'model_request_batch'}
)
_CANDIDATE = re.compile(r'\.(?:request|request_stream|count_tokens|compact_messages)\s*\(|\bdirect\b')
"""Text a file must contain to be worth parsing."""

_Binding = Literal['direct', 'package'] | None
"""What a name is bound to in a scope: a `pydantic_ai.direct` request function or the module itself, the
`pydantic_ai` package, or anything else."""
_Scope = ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
_Comprehension = ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
_SCOPE_TYPES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


@dataclass(frozen=True)
class DirectCall:
    path: str
    function: str
    line: int
    call: str


@dataclass
class _Finder(ast.NodeVisitor):
    """Finds the direct model calls in one module, named by the qualified name of the function they're in."""

    path: str
    package: str
    """The dotted name of the module's package, to resolve relative imports."""
    calls: list[DirectCall] = field(default_factory=list[DirectCall])
    _scope: list[str] = field(default_factory=list[str])
    _bindings: list[tuple[bool, dict[str, _Binding]]] = field(default_factory=list[tuple[bool, dict[str, _Binding]]])
    """Per enclosing scope, innermost last: whether it's a class body, and the names it binds."""

    def _found(self, node: ast.expr | ast.stmt, call: str) -> None:
        self.calls.append(DirectCall(self.path, '.'.join(self._scope) or '<module>', node.lineno, call))

    def _visit_scope(self, node: _Scope) -> None:
        named = not isinstance(node, ast.Module | ast.Lambda)
        if named:
            self._scope.append(node.name)
        self._bindings.append((isinstance(node, ast.ClassDef), self._bound_in(node)))
        self.generic_visit(node)
        self._bindings.pop()
        if named:
            self._scope.pop()

    visit_Module = visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = _visit_scope

    def _visit_comprehension(self, node: _Comprehension) -> None:
        """A comprehension is its own scope: its targets don't bind in the enclosing function, but its first
        iterable is evaluated there."""
        first = node.generators[0]
        self.visit(first.iter)
        targets = (target for generator in node.generators for target in ast.walk(generator.target))
        self._bindings.append((False, {target.id: None for target in targets if isinstance(target, ast.Name)}))
        for generator in node.generators:
            self.visit(generator.target)
            if generator is not first:
                self.visit(generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        for element in (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,):
            self.visit(element)
        self._bindings.pop()

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _visit_comprehension

    def _binding(self, name: str) -> _Binding:
        """What `name` refers to here, following Python's scoping: a class body's names aren't seen by its methods."""
        for depth, (is_class, bound) in enumerate(reversed(self._bindings)):
            if is_class and depth:
                continue
            if name in bound:
                return bound[name]
        return None

    def _bound_in(self, node: _Scope) -> dict[str, _Binding]:
        """The names `node` binds, so a parameter or assignment shadows a `direct` import from an outer scope."""
        bound: dict[str, _Binding] = {}
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            arguments = node.args
            for arg in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
                bound[arg.arg] = None
            for arg in (arguments.vararg, arguments.kwarg):
                if arg:
                    bound[arg.arg] = None
        declared_elsewhere: set[str] = set()
        for child in _scope_nodes(node):
            if isinstance(child, ast.Global | ast.Nonlocal):
                declared_elsewhere.update(child.names)
            elif isinstance(child, ast.Name) and not isinstance(child.ctx, ast.Load):
                bound.setdefault(child.id, None)
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                bound.setdefault(child.name, None)
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    bound[alias.asname or alias.name.partition('.')[0]] = _import_binding(alias)
            elif isinstance(child, ast.ImportFrom):
                module = self._absolute(child)
                for alias in child.names:
                    if alias.name != '*':
                        bound[alias.asname or alias.name] = _import_from_binding(module, alias.name)
        return {name: binding for name, binding in bound.items() if name not in declared_elsewhere}

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and _is_model_call(func.attr, node):
            self._found(node, ast.unparse(func))
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and self._binding(node.id) == 'direct':
            self._found(node, node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        value = node.value
        if node.attr == 'direct' and isinstance(value, ast.Name) and self._binding(value.id) == 'package':
            self._found(node, ast.unparse(node))
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == _DIRECT_MODULE:
                # `import pydantic_ai.direct` binds `pydantic_ai`, so it's the import that is flagged.
                self._found(node, f'import {alias.name}')

    def _absolute(self, node: ast.ImportFrom) -> str:
        if not node.level:
            return node.module or ''
        base = self.package.split('.')
        base = base[: len(base) - node.level + 1]
        return '.'.join([*base, node.module] if node.module else base)


def _import_binding(alias: ast.alias) -> _Binding:
    if alias.asname:
        return 'direct' if alias.name == _DIRECT_MODULE else 'package' if alias.name == _PACKAGE else None
    # `import pydantic_ai.direct` binds `pydantic_ai`.
    return 'package' if alias.name.partition('.')[0] == _PACKAGE else None


def _import_from_binding(module: str, name: str) -> _Binding:
    if (module == _DIRECT_MODULE and name in _DIRECT_FUNCTIONS) or f'{module}.{name}' == _DIRECT_MODULE:
        return 'direct'
    return None


def _scope_nodes(scope: _Scope) -> Iterator[ast.AST]:
    """The nodes in `scope`'s own body, including nested scopes' definitions but not their bodies."""
    stack: list[ast.AST] = [scope.body] if isinstance(scope, ast.Lambda) else list(scope.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPE_TYPES):
            stack.extend(ast.iter_child_nodes(node))


def _is_model_call(method: str, call: ast.Call) -> bool:
    """Whether a call to `method` passes what a model request takes, so a `history.request(part)` or an HTTP
    client's `request(method, url)` isn't mistaken for one."""
    if method not in _REQUEST_METHODS and method != 'compact_messages':
        return False
    keywords = {keyword.arg for keyword in call.keywords}
    # Unpacking can hide the entire model signature in a forwarding wrapper.
    if None in keywords or any(isinstance(arg, ast.Starred) for arg in call.args):
        return True
    if method == 'compact_messages':
        return bool(call.args) or 'request_context' in keywords
    return len(call.args) >= 3 or 'model_request_parameters' in keywords


def find_direct_calls(source: str, *, path: str, package: str) -> list[DirectCall]:
    finder = _Finder(path, package)
    finder.visit(ast.parse(source))
    return finder.calls


def _direct_calls_in_source() -> list[DirectCall]:
    calls: list[DirectCall] = []
    for root in _SOURCE_ROOTS:
        root_dir = _REPO_ROOT / root
        for path in sorted(root_dir.rglob('*.py')):
            source = path.read_text()
            if _CANDIDATE.search(source):
                package = '.'.join((root_dir.name, *path.relative_to(root_dir).parent.parts))
                calls.extend(find_direct_calls(source, path=path.relative_to(_REPO_ROOT).as_posix(), package=package))
    return calls


def _allowlist() -> dict[tuple[str, str], str]:
    entries = tomllib.loads(_ALLOWLIST.read_text())['allow']
    allowed = {(entry['path'], entry['function']): entry['reason'] for entry in entries}
    assert len(allowed) == len(entries), 'duplicate allowlist entries'
    assert all(reason.strip() for reason in allowed.values()), 'every allowlist entry needs a reason'
    return allowed


def test_no_direct_model_calls():
    allowed = _allowlist()
    calls = _direct_calls_in_source()
    unlisted = [
        f'{call.path}:{call.line} in `{call.function}`: `{call.call}`'
        for call in calls
        if (call.path, call.function) not in allowed
    ]
    assert not unlisted, (
        'Model calls outside an agent run skip message preparation, capability hooks, history processors, usage '
        'limits and instrumentation. Run the request through an `Agent` instead, or, if this call must stay '
        f'direct, add it to `{_ALLOWLIST.name}` with the reason:\n' + '\n'.join(unlisted)
    )
    found = {(call.path, call.function) for call in calls}
    stale = [f'{path} `{function}`' for path, function in allowed if (path, function) not in found]
    assert not stale, f'These `{_ALLOWLIST.name}` entries no longer match a call; remove them:\n' + '\n'.join(stale)


@pytest.mark.parametrize(
    'source, found',
    [
        pytest.param(
            'async def f(model, m, s, p):\n    await model.request(m, s, p)',
            [('f', 'model.request')],
            id='request-positional',
        ),
        pytest.param(
            'class C:\n    def f(self, m):\n        return self.wrapped.count_tokens(m, None, model_request_parameters=p)',
            [('C.f', 'self.wrapped.count_tokens')],
            id='count-tokens-keyword',
        ),
        pytest.param(
            'def f(model, ctx):\n    def g():\n        return model.compact_messages(ctx, instructions=None)',
            [('f.g', 'model.compact_messages')],
            id='compact-messages-nested',
        ),
        pytest.param(
            'async def f(model):\n    async with model.request_stream(m, s, p, ctx): ...',
            [('f', 'model.request_stream')],
            id='request-stream',
        ),
        pytest.param(
            'self.wrapped.request(*args, **kwargs)', [('<module>', 'self.wrapped.request')], id='forward-request'
        ),
        pytest.param('model.request_stream(*args)', [('<module>', 'model.request_stream')], id='forward-positional'),
        pytest.param('model.count_tokens(**kwargs)', [('<module>', 'model.count_tokens')], id='forward-keywords'),
        pytest.param(
            'model.compact_messages(**kwargs)', [('<module>', 'model.compact_messages')], id='forward-compact'
        ),
        pytest.param('model.instructions(*args, **kwargs)', [], id='forward-other-method'),
        pytest.param('history.request(part, at=at)', [], id='history-request'),
        pytest.param('client.request(method, url, content=body)', [], id='http-request'),
        pytest.param('model.compact_messages()', [], id='compact-messages-without-context'),
        pytest.param('model.instructions(m, s, p)', [], id='other-method'),
        pytest.param(
            'from pydantic_ai.direct import model_request as send, StreamedResponseSync\n'
            'async def f(m):\n    return await send("test", m)\n'
            'def g(r: StreamedResponseSync): ...',
            [('f', 'send')],
            id='direct-function',
        ),
        pytest.param(
            'from ..direct import model_request_stream\ndef f():\n    return model_request_stream',
            [('f', 'model_request_stream')],
            id='direct-relative-import',
        ),
        pytest.param(
            'from pydantic_ai import direct\ndef f():\n    return direct.model_request_sync("test", [])',
            [('f', 'direct')],
            id='direct-module',
        ),
        pytest.param('import pydantic_ai.direct', [('<module>', 'import pydantic_ai.direct')], id='import-module'),
        pytest.param('from .models import direct\ndirect()', [], id='other-module-named-direct'),
        pytest.param(
            'import pydantic_ai\nasync def f(m):\n    return await pydantic_ai.direct.model_request("test", m)',
            [('f', 'pydantic_ai.direct')],
            id='package-attribute',
        ),
        pytest.param(
            'import pydantic_ai as pai\ndef f():\n    return pai.direct.model_request_stream',
            [('f', 'pai.direct')],
            id='package-alias-attribute',
        ),
        pytest.param(
            'import pydantic_ai.direct as d\ndef f():\n    return d.model_request_sync("test", [])',
            [('<module>', 'import pydantic_ai.direct'), ('f', 'd')],
            id='direct-module-alias',
        ),
        pytest.param(
            'def f():\n    from pydantic_ai import direct\n    return direct\n'
            'def g(direct):\n    return direct\n'
            'def h():\n    direct = 1\n    return direct',
            [('f', 'direct')],
            id='import-scoped-to-function',
        ),
        pytest.param(
            'from pydantic_ai import direct\n'
            'def f(direct):\n    return direct\n'
            'def g():\n    return [direct for direct in ()]\n'
            'class C:\n    direct = None\n    def m(self):\n        return direct',
            [('C.m', 'direct')],
            id='shadowed-by-local-binding',
        ),
        pytest.param(
            'from os import *\nimport os as direct_os\nfrom pydantic_ai import direct\n'
            'def f(*direct, **kwargs):\n    return direct\n'
            'def g():\n    global direct\n    return (lambda direct: direct)(direct)',
            [('g', 'direct')],
            id='global-lambda-and-star-args',
        ),
        pytest.param('def f(pydantic_ai):\n    return pydantic_ai.direct', [], id='other-name-pydantic-ai'),
        pytest.param(
            'from pydantic_ai import direct\n'
            'def f():\n    names = [direct for direct in ()]\n    return direct.model_request_sync("test", [])\n'
            'def g():\n    return {k: v for direct in direct.x for k, v in direct if direct}\n'
            'def h():\n    return set(direct for direct in ())',
            [('f', 'direct'), ('g', 'direct')],
            id='comprehension-scope',
        ),
    ],
)
def test_find_direct_calls(source: str, found: list[tuple[str, str]]):
    calls = find_direct_calls(source, path='module.py', package='pydantic_ai.capabilities')
    assert [(call.function, call.call) for call in calls] == found


@pytest.mark.parametrize(
    'source', ['model.request(m, s, p)', 'model.request (m, s, p)', 'model.count_tokens\n(m, s, p)']
)
def test_candidate_prefilter_keeps_model_calls(source: str):
    assert _CANDIDATE.search(source)
