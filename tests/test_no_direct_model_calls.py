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
from dataclasses import dataclass, field
from pathlib import Path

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
_DIRECT_MODULE = 'pydantic_ai.direct'
_DIRECT_FUNCTIONS = frozenset(
    {'model_request', 'model_request_sync', 'model_request_stream', 'model_request_stream_sync', 'model_request_batch'}
)
_CANDIDATE = re.compile(r'\.(?:request|request_stream|count_tokens|compact_messages)\(|\bdirect\b')
"""Text a file must contain to be worth parsing."""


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
    _direct_names: set[str] = field(default_factory=set[str])
    """Names bound to a `pydantic_ai.direct` request function, or to the module itself."""

    def _found(self, node: ast.expr | ast.stmt, call: str) -> None:
        self.calls.append(DirectCall(self.path, '.'.join(self._scope) or '<module>', node.lineno, call))

    def _visit_scope(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _visit_scope

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and _is_model_call(func.attr, node):
            self._found(node, ast.unparse(func))
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._direct_names:
            self._found(node, node.id)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == _DIRECT_MODULE:
                # `import pydantic_ai.direct` binds `pydantic_ai`, so it's the import that is flagged.
                self._found(node, f'import {alias.name}')

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = self._absolute(node)
        for alias in node.names:
            if (
                module == _DIRECT_MODULE and alias.name in _DIRECT_FUNCTIONS
            ) or f'{module}.{alias.name}' == _DIRECT_MODULE:
                self._direct_names.add(alias.asname or alias.name)

    def _absolute(self, node: ast.ImportFrom) -> str:
        if not node.level:
            return node.module or ''
        base = self.package.split('.')
        base = base[: len(base) - node.level + 1]
        return '.'.join([*base, node.module] if node.module else base)


def _is_model_call(method: str, call: ast.Call) -> bool:
    """Whether a call to `method` passes what a model request takes, so a `history.request(part)` or an HTTP
    client's `request(method, url)` isn't mistaken for one."""
    positional = len(call.args)
    keywords = {keyword.arg for keyword in call.keywords}
    if method == 'compact_messages':
        return positional >= 1 or 'request_context' in keywords
    return method in _REQUEST_METHODS and (positional >= 3 or 'model_request_parameters' in keywords)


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
    ],
)
def test_find_direct_calls(source: str, found: list[tuple[str, str]]):
    calls = find_direct_calls(source, path='module.py', package='pydantic_ai.capabilities')
    assert [(call.function, call.call) for call in calls] == found
