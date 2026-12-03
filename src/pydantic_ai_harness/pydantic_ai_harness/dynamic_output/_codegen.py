"""Compile a JSON Schema into a deterministic, AST-checked Pydantic v2 Python module."""

from __future__ import annotations

import ast
import json
import keyword
import re
from collections.abc import Mapping

_NAME_RE = re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}')

_ALLOWED_IMPORT_MODULES = frozenset(
    {
        '__future__',
        'collections.abc',
        'datetime',
        'decimal',
        'enum',
        'ipaddress',
        'pathlib',
        'pydantic',
        'pydantic.networks',
        'pydantic.types',
        'typing',
        'typing_extensions',
        'uuid',
    }
)
"""Pure typing/data modules permitted in `datamodel-code-generator` output."""

_ALLOWED_CALL_NAMES = frozenset(
    {
        'AnyHttpUrl',
        'AnyUrl',
        'AwareDatetime',
        'ConfigDict',
        'Decimal',
        'EmailStr',
        'Field',
        'FileUrl',
        'FutureDate',
        'FutureDatetime',
        'HttpUrl',
        'IPv4Address',
        'IPv4Interface',
        'IPv4Network',
        'IPv6Address',
        'IPv6Interface',
        'IPv6Network',
        'NaiveDatetime',
        'NameEmail',
        'PastDate',
        'PastDatetime',
        'RootModel',
        'SecretBytes',
        'SecretStr',
        'StringConstraints',
        'TypeAliasType',
        'UUID',
        'cast',
        'conbytes',
        'condecimal',
        'confloat',
        'confrozenset',
        'conint',
        'conlist',
        'conset',
        'constr',
        'date',
        'datetime',
        'time',
        'timedelta',
    }
)
"""Constructor/factory call names permitted inside generated Pydantic model declarations."""

_INSTALL_HINT = (
    '`datamodel-code-generator` is required for `DynamicOutput`. Install `pydantic-ai-harness[dynamic-output]`.'
)


class OutputModelError(Exception):
    """Raised when an authored output schema fails linting, code generation, or loading."""


def _is_word_boundary(name: str, index: int) -> bool:
    prev = name[index - 1]
    if prev.islower() or prev.isdigit():
        return True
    return prev.isupper() and index + 1 < len(name) and name[index + 1].islower()


def _camel_to_snake(name: str) -> str:
    """Convert ASCII `CamelCase`/`PascalCase` to `snake_case` in linear time without regex backtracking."""
    chars: list[str] = []
    for index, ch in enumerate(name):
        if ch == '_':
            if chars and chars[-1] != '_':
                chars.append('_')
            continue
        if ch.isupper() and chars and chars[-1] != '_' and _is_word_boundary(name, index):
            chars.append('_')
        chars.append(ch.lower())
    return ''.join(chars).strip('_')


def normalize_schema_name(name: str) -> tuple[str, str]:
    """Validate `name` and return `(slug, class_name)`.

    `slug` is a lowercase `snake_case` identifier used for versioned filenames (`<slug>.v<version>.py`)
    and manifest keys so PascalCase and snake_case spellings refer to the same schema across filesystems.
    `class_name` is the PascalCase Python class name passed to code generation.
    """
    if not _NAME_RE.fullmatch(name):
        raise ValueError(
            f'Invalid output schema name {name!r}: use at most 64 ASCII letters, digits, and underscores, '
            'starting with a letter.'
        )
    slug = _camel_to_snake(name)
    class_name = ''.join(part.capitalize() for part in slug.split('_') if part)
    if keyword.iskeyword(class_name) or not class_name.isidentifier():
        raise ValueError(f'Invalid output schema name {name!r}: {class_name!r} is not a valid class name.')
    return slug, class_name


def _check_import(stmt: ast.Import | ast.ImportFrom) -> None:
    if isinstance(stmt, ast.Import):
        for alias in stmt.names:
            if alias.name not in _ALLOWED_IMPORT_MODULES:
                raise OutputModelError(f'Generated module imports disallowed module {alias.name!r}.')
        return
    if stmt.level != 0 or stmt.module not in _ALLOWED_IMPORT_MODULES:
        raise OutputModelError(f'Generated module imports from disallowed module {stmt.module!r}.')
    for alias in stmt.names:
        if alias.name == '*' or (alias.name.startswith('__') and stmt.module != '__future__'):
            raise OutputModelError(f'Generated module imports disallowed symbol {alias.name!r}.')


def _is_dunder(name: str) -> bool:
    return name.startswith('__') and name.endswith('__')


def _check_call(node: ast.Call, local_classes: frozenset[str]) -> None:
    allowed = _ALLOWED_CALL_NAMES | local_classes
    func = node.func
    if isinstance(func, ast.Name):
        if func.id not in allowed:
            raise OutputModelError(f'Generated module calls disallowed symbol {func.id!r}.')
    elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.attr in allowed:
        if _is_dunder(func.value.id):
            raise OutputModelError(f'Generated module references disallowed name {func.value.id!r}.')
    else:
        raise OutputModelError('Generated module contains a disallowed call expression.')
    for arg in node.args:
        _check_expr(arg, local_classes)
    for kw in node.keywords:
        if kw.arg is None or _is_dunder(kw.arg):
            raise OutputModelError('Generated module contains disallowed call keyword arguments.')
        _check_expr(kw.value, local_classes)


def _check_dict(node: ast.Dict, local_classes: frozenset[str]) -> None:
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None:
            raise OutputModelError('Generated module contains disallowed dict unpacking.')
        _check_expr(key, local_classes)
        _check_expr(value, local_classes)


def _expr_children(node: ast.expr) -> tuple[ast.expr, ...] | None:
    if isinstance(node, ast.Subscript):
        return (node.value, node.slice)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return (node.left, node.right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return (node.operand,)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return tuple(node.elts)
    return None


def _check_expr(node: ast.expr, local_classes: frozenset[str]) -> None:
    if isinstance(node, ast.Constant):
        return
    if isinstance(node, ast.Name):
        if _is_dunder(node.id):
            raise OutputModelError(f'Generated module references disallowed name {node.id!r}.')
        return
    if isinstance(node, ast.Attribute):
        if _is_dunder(node.attr):
            raise OutputModelError(f'Generated module accesses disallowed attribute {node.attr!r}.')
        _check_expr(node.value, local_classes)
        return
    if isinstance(node, ast.Call):
        _check_call(node, local_classes)
        return
    if isinstance(node, ast.Dict):
        _check_dict(node, local_classes)
        return
    children = _expr_children(node)
    if children is None:
        raise OutputModelError(f'Generated module contains disallowed expression `{type(node).__name__}`.')
    for child in children:
        _check_expr(child, local_classes)


def _check_target_name(target: ast.expr, *, allow_annotations: bool = False) -> None:
    if not isinstance(target, ast.Name):
        raise OutputModelError('Generated module contains a disallowed assignment target.')
    if _is_dunder(target.id) and not (allow_annotations and target.id == '__annotations__'):
        raise OutputModelError('Generated module contains a disallowed assignment target.')


def _check_assignment(
    stmt: ast.Assign | ast.AnnAssign,
    local_classes: frozenset[str],
    *,
    allow_annotations: bool = False,
) -> None:
    if isinstance(stmt, ast.AnnAssign):
        _check_target_name(stmt.target)
        _check_expr(stmt.annotation, local_classes)
        if stmt.value is not None:
            _check_expr(stmt.value, local_classes)
        return
    for target in stmt.targets:
        _check_target_name(target, allow_annotations=allow_annotations)
    _check_expr(stmt.value, local_classes)


def _check_class_def(stmt: ast.ClassDef, local_classes: frozenset[str]) -> None:
    if stmt.decorator_list or stmt.keywords:
        raise OutputModelError(f'Generated class {stmt.name!r} has disallowed decorators or class keywords.')
    for base in stmt.bases:
        _check_expr(base, local_classes)
    for item in stmt.body:
        if isinstance(item, ast.Pass):
            continue
        if isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
            continue
        if isinstance(item, (ast.Assign, ast.AnnAssign)):
            _check_assignment(item, local_classes, allow_annotations=True)
            continue
        raise OutputModelError(f'Generated class {stmt.name!r} contains disallowed statement `{type(item).__name__}`.')


def _is_model_rebuild_call(expr: ast.expr, local_classes: frozenset[str]) -> bool:
    return (
        isinstance(expr, ast.Call)
        and not expr.args
        and not expr.keywords
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == 'model_rebuild'
        and isinstance(expr.func.value, ast.Name)
        and expr.func.value.id in local_classes
    )


def _check_top_level_stmt(stmt: ast.stmt, local_classes: frozenset[str]) -> None:
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        _check_import(stmt)
        return
    if isinstance(stmt, ast.ClassDef):
        _check_class_def(stmt, local_classes)
        return
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
        _check_assignment(stmt, local_classes)
        return
    if isinstance(stmt, ast.Expr):
        if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return
        if _is_model_rebuild_call(stmt.value, local_classes):
            return
    raise OutputModelError(f'Generated module contains disallowed statement `{type(stmt).__name__}`.')


def validate_generated_ast(source: str) -> None:
    """Verify `source` stays within the declarative Pydantic model AST subset before execution.

    Defends against code-generation escaping or extension bugs by rejecting arbitrary imports,
    decorators, functions, dunder attribute access, and non-allowlisted calls before `exec`.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise OutputModelError(f'Generated module has invalid Python syntax: {exc}') from exc

    local_classes = frozenset(stmt.name for stmt in tree.body if isinstance(stmt, ast.ClassDef))
    for stmt in tree.body:
        _check_top_level_stmt(stmt, local_classes)


def generate_pydantic_model(schema: Mapping[str, object], *, class_name: str) -> str:
    """Compile `schema` into a Pydantic v2 Python module defining `class_name`.

    Uses a deterministic `datamodel-code-generator` preset with `untrusted_input=True`,
    Pydantic v2 `BaseModel`, Python 3.11+ typing syntax, `snake_case` field names with
    `populate_by_name=True`, strict local `$ref` resolution with remote references disabled,
    no timestamp header, and built-in formatting. Verifies the generated AST before returning.
    """
    try:
        from datamodel_code_generator import (
            DataModelType,
            Formatter,
            InputFileType,
            PythonVersion,
            generate,
        )
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc

    try:
        schema_json = json.dumps(dict(schema), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise OutputModelError(f'Schema is not valid JSON: {exc}') from exc

    try:
        generated = generate(
            schema_json,
            input_file_type=InputFileType.JsonSchema,
            output_model_type=DataModelType.PydanticV2BaseModel,
            target_python_version=PythonVersion.PY_311,
            class_name=class_name,
            disable_timestamp=True,
            snake_case_field=True,
            allow_population_by_field_name=True,
            field_constraints=True,
            use_annotated=True,
            use_schema_description=True,
            use_field_description=False,
            use_standard_collections=True,
            use_union_operator=True,
            strict_refs=True,
            allow_remote_refs=False,
            untrusted_input=True,
            formatters=[Formatter.BUILTIN],
        )
    except Exception as exc:
        raise OutputModelError(f'Code generation failed for {class_name!r}: {exc}') from exc

    if not isinstance(generated, str) or not generated.strip():
        raise OutputModelError(f'Code generation produced no Python source for {class_name!r}.')

    validate_generated_ast(generated)
    return generated
