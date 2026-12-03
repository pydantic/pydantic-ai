"""Compile a JSON Schema into a deterministic, AST-checked Pydantic v2 Python module."""

from __future__ import annotations

import ast
import json
import keyword
import re
from collections.abc import Mapping
from dataclasses import dataclass

_NAME_RE = re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}')

_ALLOWED_MODULE_EXPORTS: dict[str, frozenset[str]] = {
    '__future__': frozenset({'annotations'}),
    'collections.abc': frozenset({'Mapping', 'Sequence', 'Set'}),
    'datetime': frozenset({'date', 'datetime', 'time', 'timedelta', 'timezone'}),
    'decimal': frozenset({'Decimal'}),
    'enum': frozenset({'Enum', 'IntEnum', 'StrEnum'}),
    'ipaddress': frozenset(
        {'IPv4Address', 'IPv4Interface', 'IPv4Network', 'IPv6Address', 'IPv6Interface', 'IPv6Network'}
    ),
    'pydantic': frozenset(
        {
            'AliasChoices',
            'AnyHttpUrl',
            'AnyUrl',
            'AwareDatetime',
            'Base64Bytes',
            'Base64Encoder',
            'Base64Str',
            'BaseModel',
            'ByteSize',
            'ConfigDict',
            'EmailStr',
            'EncodedBytes',
            'EncodedStr',
            'Field',
            'FileUrl',
            'FutureDate',
            'FutureDatetime',
            'HttpUrl',
            'Json',
            'JsonValue',
            'NaiveDatetime',
            'NameEmail',
            'NegativeFloat',
            'NegativeInt',
            'NonNegativeFloat',
            'NonNegativeInt',
            'NonPositiveFloat',
            'NonPositiveInt',
            'PastDate',
            'PastDatetime',
            'PositiveFloat',
            'PositiveInt',
            'RootModel',
            'SecretBytes',
            'SecretStr',
            'SerializeAsAny',
            'Strict',
            'StrictBool',
            'StrictBytes',
            'StrictFloat',
            'StrictInt',
            'StrictStr',
            'StringConstraints',
            'UUID1',
            'UUID3',
            'UUID4',
            'UUID5',
            'UUID6',
            'UUID7',
            'UUID8',
            'conbytes',
            'condecimal',
            'confloat',
            'confrozenset',
            'conint',
            'conlist',
            'conset',
            'constr',
        }
    ),
    'pydantic.networks': frozenset({'AnyHttpUrl', 'AnyUrl', 'EmailStr', 'FileUrl', 'HttpUrl', 'NameEmail'}),
    'pydantic.types': frozenset(
        {
            'AwareDatetime',
            'Base64Bytes',
            'Base64Str',
            'ByteSize',
            'FutureDate',
            'FutureDatetime',
            'Json',
            'JsonValue',
            'NaiveDatetime',
            'NegativeFloat',
            'NegativeInt',
            'NonNegativeFloat',
            'NonNegativeInt',
            'NonPositiveFloat',
            'NonPositiveInt',
            'PastDate',
            'PastDatetime',
            'PositiveFloat',
            'PositiveInt',
            'SecretBytes',
            'SecretStr',
            'Strict',
            'StrictBool',
            'StrictBytes',
            'StrictFloat',
            'StrictInt',
            'StrictStr',
            'StringConstraints',
            'UUID1',
            'UUID3',
            'UUID4',
            'UUID5',
            'UUID6',
            'UUID7',
            'UUID8',
            'conbytes',
            'condecimal',
            'confloat',
            'confrozenset',
            'conint',
            'conlist',
            'conset',
            'constr',
        }
    ),
    'typing': frozenset(
        {
            'Annotated',
            'Any',
            'ClassVar',
            'Dict',
            'Final',
            'FrozenSet',
            'List',
            'Literal',
            'Mapping',
            'Optional',
            'Sequence',
            'Set',
            'Tuple',
            'TypeAlias',
            'TypeAliasType',
            'Union',
            'cast',
        }
    ),
    'typing_extensions': frozenset({'Annotated', 'Literal', 'TypeAlias', 'TypeAliasType'}),
    'uuid': frozenset({'UUID'}),
}
"""Pure typing/data modules and their allowlisted exports permitted in `datamodel-code-generator` output."""

_SAFE_FACTORY_NAMES = frozenset({'bool', 'bytes', 'dict', 'float', 'frozenset', 'int', 'list', 'set', 'str', 'tuple'})
"""Safe builtin constructors permitted as `default_factory` values alongside module-local classes."""

_DISALLOWED_CALL_KEYWORDS = frozenset(
    {
        'alias_generator',
        'exclude_if',
        'field_title_generator',
        'json_encoders',
        'model_title_generator',
        'schema_generator',
    }
)
"""Callable-accepting Pydantic keyword arguments rejected outright in generated models."""

_SAFE_BUILTIN_NAMES = frozenset(
    {
        'None',
        'True',
        'False',
        'bool',
        'bytes',
        'dict',
        'float',
        'frozenset',
        'int',
        'list',
        'object',
        'set',
        'str',
        'tuple',
    }
)
"""Safe builtin names permitted as bare `ast.Name` loads in generated Pydantic modules."""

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


@dataclass(frozen=True)
class _AstScope:
    allowed_names: frozenset[str]
    local_classes: frozenset[str]
    imported_modules: Mapping[str, str]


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


def _is_dunder(name: str) -> bool:
    return name.startswith('__') and name.endswith('__')


def _check_import(stmt: ast.Import | ast.ImportFrom) -> tuple[set[str], dict[str, str]]:
    if isinstance(stmt, ast.Import):
        modules: dict[str, str] = {}
        for alias in stmt.names:
            if alias.name not in _ALLOWED_MODULE_EXPORTS or ('.' in alias.name and alias.asname is None):
                raise OutputModelError(f'Generated module imports disallowed module {alias.name!r}.')
            modules[alias.asname or alias.name] = alias.name
        return set(), modules
    allowed_exports = _ALLOWED_MODULE_EXPORTS.get(stmt.module or '') if stmt.level == 0 else None
    if allowed_exports is None:
        raise OutputModelError(f'Generated module imports from disallowed module {stmt.module!r}.')
    bound: set[str] = set()
    for alias in stmt.names:
        if alias.name not in allowed_exports:
            raise OutputModelError(f'Generated module imports disallowed symbol {alias.name!r}.')
        bound.add(alias.asname or alias.name)
    return bound, {}


def _collect_top_level_targets(stmt: ast.stmt) -> set[str]:
    if isinstance(stmt, ast.ClassDef):
        return {stmt.name}
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return {stmt.target.id}
    if isinstance(stmt, ast.Assign):
        return {target.id for target in stmt.targets if isinstance(target, ast.Name)}
    return set()


def _collect_scope(tree: ast.Module) -> _AstScope:
    local_classes = frozenset(stmt.name for stmt in tree.body if isinstance(stmt, ast.ClassDef))
    allowed = set(_SAFE_BUILTIN_NAMES)
    imported_modules: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            names, modules = _check_import(stmt)
            allowed.update(names)
            imported_modules.update(modules)
        else:
            allowed.update(_collect_top_level_targets(stmt))
    return _AstScope(
        allowed_names=frozenset(allowed),
        local_classes=local_classes,
        imported_modules=imported_modules,
    )


def _is_named_type(expr: ast.expr, target_name: str) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id == target_name
    return isinstance(expr, ast.Attribute) and expr.attr == target_name


def _check_string_annotation(text: str, scope: _AstScope, *, allow_str_annotation: bool) -> None:
    if not allow_str_annotation:
        raise OutputModelError('Generated module contains nested string annotation.')
    try:
        parsed = ast.parse(text, mode='eval')
    except SyntaxError as exc:
        raise OutputModelError(f'Generated module contains invalid string annotation: {exc}') from exc
    _check_expr(parsed.body, scope, in_annotation=True, allow_str_annotation=False)


def _check_attribute(node: ast.Attribute, scope: _AstScope) -> None:
    if _is_dunder(node.attr) or not isinstance(node.value, ast.Name):
        raise OutputModelError(f'Generated module accesses disallowed attribute {node.attr!r}.')
    base = node.value.id
    if base in scope.local_classes:
        return
    module = scope.imported_modules.get(base)
    if module is not None and node.attr in _ALLOWED_MODULE_EXPORTS[module]:
        return
    raise OutputModelError(f'Generated module accesses disallowed attribute {base}.{node.attr!r}.')


def _check_call_keyword(kw: ast.keyword, scope: _AstScope) -> None:
    if kw.arg is None or _is_dunder(kw.arg) or kw.arg in _DISALLOWED_CALL_KEYWORDS:
        raise OutputModelError(f'Generated module contains disallowed call keyword argument {kw.arg!r}.')
    if kw.arg == 'default_factory':
        if not (isinstance(kw.value, ast.Name) and kw.value.id in (_SAFE_FACTORY_NAMES | scope.local_classes)):
            raise OutputModelError('Generated module `default_factory` must be a safe builtin or local class.')
        return
    if kw.arg == 'json_schema_extra':
        if not (isinstance(kw.value, ast.Dict) or (isinstance(kw.value, ast.Constant) and kw.value.value is None)):
            raise OutputModelError('Generated module `json_schema_extra` must be a dict literal or `None`.')
    _check_expr(kw.value, scope)


def _check_call(node: ast.Call, scope: _AstScope) -> None:
    allowed = _ALLOWED_CALL_NAMES | scope.local_classes
    func = node.func
    if isinstance(func, ast.Name):
        if func.id not in allowed or func.id not in scope.allowed_names:
            raise OutputModelError(f'Generated module calls disallowed symbol {func.id!r}.')
    elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.attr in _ALLOWED_CALL_NAMES:
        module = scope.imported_modules.get(func.value.id)
        if module is None or func.attr not in _ALLOWED_MODULE_EXPORTS[module]:
            raise OutputModelError(f'Generated module calls disallowed attribute {func.value.id}.{func.attr!r}.')
    else:
        raise OutputModelError('Generated module contains a disallowed call expression.')
    for arg in node.args:
        _check_expr(arg, scope)
    for kw in node.keywords:
        _check_call_keyword(kw, scope)


def _check_dict(node: ast.Dict, scope: _AstScope, *, values_in_annotation: bool = False) -> None:
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None:
            raise OutputModelError('Generated module contains disallowed dict unpacking.')
        _check_expr(key, scope)
        _check_expr(value, scope, in_annotation=values_in_annotation)


def _check_subscript(
    node: ast.Subscript,
    scope: _AstScope,
    *,
    in_annotation: bool,
    allow_str_annotation: bool,
) -> None:
    if not in_annotation:
        raise OutputModelError('Generated module contains disallowed subscript outside type annotations.')
    _check_expr(node.value, scope, in_annotation=True, allow_str_annotation=allow_str_annotation)
    if _is_named_type(node.value, 'Literal'):
        _check_expr(node.slice, scope, in_annotation=False)
        return
    if _is_named_type(node.value, 'Annotated') and isinstance(node.slice, ast.Tuple) and node.slice.elts:
        _check_expr(node.slice.elts[0], scope, in_annotation=True, allow_str_annotation=allow_str_annotation)
        for meta in node.slice.elts[1:]:
            _check_expr(meta, scope, in_annotation=False)
        return
    _check_expr(node.slice, scope, in_annotation=True, allow_str_annotation=allow_str_annotation)


def _expr_children(node: ast.expr) -> tuple[ast.expr, ...] | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return (node.left, node.right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return (node.operand,)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return tuple(node.elts)
    return None


def _check_leaf_expr(
    node: ast.Constant | ast.Name | ast.Attribute,
    scope: _AstScope,
    *,
    in_annotation: bool,
    allow_str_annotation: bool,
) -> None:
    if isinstance(node, ast.Constant):
        if in_annotation and isinstance(node.value, str):
            _check_string_annotation(node.value, scope, allow_str_annotation=allow_str_annotation)
        return
    if isinstance(node, ast.Name):
        if _is_dunder(node.id) or node.id not in scope.allowed_names:
            raise OutputModelError(f'Generated module references disallowed name {node.id!r}.')
        return
    _check_attribute(node, scope)


def _check_expr(
    node: ast.expr,
    scope: _AstScope,
    *,
    in_annotation: bool = False,
    allow_str_annotation: bool = True,
) -> None:
    if isinstance(node, (ast.Constant, ast.Name, ast.Attribute)):
        _check_leaf_expr(node, scope, in_annotation=in_annotation, allow_str_annotation=allow_str_annotation)
        return
    if isinstance(node, ast.Subscript):
        _check_subscript(node, scope, in_annotation=in_annotation, allow_str_annotation=allow_str_annotation)
        return
    if isinstance(node, ast.Call):
        _check_call(node, scope)
        return
    if isinstance(node, ast.Dict):
        _check_dict(node, scope)
        return
    children = _expr_children(node)
    if children is None:
        raise OutputModelError(f'Generated module contains disallowed expression `{type(node).__name__}`.')
    for child in children:
        _check_expr(child, scope, in_annotation=in_annotation, allow_str_annotation=allow_str_annotation)


def _check_target_name(target: ast.expr, *, allow_annotations: bool = False) -> str:
    if not isinstance(target, ast.Name):
        raise OutputModelError('Generated module contains a disallowed assignment target.')
    if _is_dunder(target.id) and not (allow_annotations and target.id == '__annotations__'):
        raise OutputModelError('Generated module contains a disallowed assignment target.')
    return target.id


def _check_assignment(
    stmt: ast.Assign | ast.AnnAssign,
    scope: _AstScope,
    *,
    allow_annotations: bool = False,
) -> None:
    if isinstance(stmt, ast.AnnAssign):
        _check_target_name(stmt.target)
        _check_expr(stmt.annotation, scope, in_annotation=True)
        if stmt.value is not None:
            _check_expr(stmt.value, scope)
        return
    target_names = [_check_target_name(target, allow_annotations=allow_annotations) for target in stmt.targets]
    if '__annotations__' in target_names:
        if not isinstance(stmt.value, ast.Dict):
            raise OutputModelError('Generated module `__annotations__` assignment must be a dict literal.')
        _check_dict(stmt.value, scope, values_in_annotation=True)
        return
    _check_expr(stmt.value, scope)


def _check_class_def(stmt: ast.ClassDef, scope: _AstScope) -> None:
    if stmt.decorator_list or stmt.keywords:
        raise OutputModelError(f'Generated class {stmt.name!r} has disallowed decorators or class keywords.')
    for base in stmt.bases:
        _check_expr(base, scope, in_annotation=True)
    for item in stmt.body:
        if isinstance(item, ast.Pass):
            continue
        if isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
            continue
        if isinstance(item, (ast.Assign, ast.AnnAssign)):
            _check_assignment(item, scope, allow_annotations=True)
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


def _check_top_level_stmt(stmt: ast.stmt, scope: _AstScope) -> None:
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return
    if isinstance(stmt, ast.ClassDef):
        _check_class_def(stmt, scope)
        return
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
        _check_assignment(stmt, scope)
        return
    if isinstance(stmt, ast.Expr):
        if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return
        if _is_model_rebuild_call(stmt.value, scope.local_classes):
            return
    raise OutputModelError(f'Generated module contains disallowed statement `{type(stmt).__name__}`.')


def validate_generated_ast(source: str) -> None:
    """Verify `source` stays within the declarative Pydantic model AST subset before execution.

    Defends against code-generation escaping or extension bugs by rejecting arbitrary imports,
    decorators, functions, dunder attribute access, arbitrary bare names, unsafe string
    annotations, and non-allowlisted calls before `exec`.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise OutputModelError(f'Generated module has invalid Python syntax: {exc}') from exc

    scope = _collect_scope(tree)
    for stmt in tree.body:
        _check_top_level_stmt(stmt, scope)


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
    except (TypeError, ValueError, RecursionError) as exc:  # pragma: no cover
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
