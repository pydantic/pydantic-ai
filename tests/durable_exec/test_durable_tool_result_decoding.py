"""Every durable engine decodes a recorded tool result through core's file-record-checked validation.

A tool result's content can hold data shaped like a serialized file part. Core tells the two apart by the file record
a tool result writes next to its content (`_RecordsContentFiles`), so a recorded result comes back the same as it was
in process. That holds on an engine only while its decoding goes through that validation unchanged: the tool result
variants carry the record, each engine decodes with core's codecs and the result codecs core binds, and nothing passes
a validation context that rebuilds files the record doesn't hold.

These tests read the engines' source, as the contract manifest's do (`scripts/durable_exec_contract.py`'s `ENGINES`),
so they make no request to record. `FunctionToolset.returns_file_shaped_data`, a scenario in every engine's support
table, checks the round trip itself.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import get_args

from inline_snapshot import snapshot

from pydantic_ai.durable_exec._toolset import CallToolResult
from pydantic_ai.messages import _RecordsContentFiles  # pyright: ignore[reportPrivateUsage]

sys.path.insert(0, str(Path(__file__).parents[2] / 'scripts'))

from durable_exec_contract import ENGINES, REPO_ROOT

_CORE_CODECS = frozenset({'IDENTITY_CODEC', 'JSON_CODEC'})
_VALIDATE_METHODS = frozenset(
    {'validate_python', 'validate_json', 'validate_strings', 'model_validate', 'model_validate_json'}
)


def _engine_modules() -> list[tuple[str, ast.Module]]:
    """Each module of every durable engine, core's shared `durable_exec` modules included, with its path."""
    paths = sorted({path for pattern in ENGINES.values() for path in REPO_ROOT.glob(pattern)})
    assert paths
    return [(str(path.relative_to(REPO_ROOT)), ast.parse(path.read_text(encoding='utf-8'))) for path in paths]


def test_tool_result_variants_carry_the_file_record() -> None:
    """The variants of `CallToolResult` that hold a tool's content validate it against its file record."""
    [union, _] = get_args(CallToolResult)
    recorded = sorted(variant.__name__ for variant in get_args(union) if issubclass(variant, _RecordsContentFiles))
    assert recorded == snapshot(['_ToolContentResult', '_ToolReturn', '_ToolReturnWithRawContent'])


def _keywords(modules: list[tuple[str, ast.Module]], name: str) -> set[tuple[str, str]]:
    """Each module path with the source of each value passed to a keyword argument `name` in it."""
    return {
        (path, ast.unparse(node.value))
        for path, tree in modules
        for node in ast.walk(tree)
        if isinstance(node, ast.keyword) and node.arg == name
    }


def _loads_through_a_core_codec(codec: ast.ClassDef) -> bool:
    """Whether the codec class `codec` loads by calling `load` on one of core's codecs."""
    core_loads = {f'{name}.load' for name in _CORE_CODECS}
    return any(
        isinstance(method, ast.FunctionDef)
        and method.name == 'load'
        and any(isinstance(call, ast.Call) and ast.unparse(call.func) in core_loads for call in ast.walk(method))
        for method in codec.body
    )


def test_engines_decode_with_core_codecs() -> None:
    """An engine's codec is one of core's, or loads through one, and only core binds a durable unit's result codec."""
    modules = [(path, tree) for path, tree in _engine_modules() if not path.endswith('durable_exec/_codec.py')]
    codecs = {
        node.name: node
        for _, tree in modules
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and any(ast.unparse(base) == 'DurabilityCodec' for base in node.bases)
    }
    assert sorted(codecs) == snapshot(['PGTaskCodec'])
    assert [name for name, codec in codecs.items() if not _loads_through_a_core_codec(codec)] == []
    allowed = {*_CORE_CODECS, *(f'{name}()' for name in codecs)}
    assert {(path, codec) for path, codec in _keywords(modules, 'codec') if codec not in allowed} == set()
    assert {path for path, _ in _keywords(modules, 'result_codec')} == {
        'pydantic_ai_slim/pydantic_ai/durable_exec/_base.py'
    }


def _rebuilds_unrecorded_files(node: ast.AST) -> bool:
    """Whether `node` names the option that rebuilds unrecorded files, or validates with a context other than the one
    a tool's arguments are validated with."""
    if isinstance(node, ast.Constant):
        return node.value == 'rebuild_unrecorded_tool_files'
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _VALIDATE_METHODS
        and any(keyword.arg == 'context' for keyword in node.keywords)
        and not ast.unparse(node.func).endswith('args_validator.validate_python')
    )


def test_engines_pass_no_file_rebuilding_context() -> None:
    """No engine validates with a context that rebuilds files a record doesn't hold."""
    found = [
        (path, node) for path, tree in _engine_modules() for node in ast.walk(tree) if _rebuilds_unrecorded_files(node)
    ]
    assert [f'{path}: {ast.unparse(node)}' for path, node in found] == []
